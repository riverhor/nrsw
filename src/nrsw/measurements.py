"""Optional field measurements and genuine-reference calibration (Supplement S1.3).

Field boxes use continuous xyxy edge coordinates on the rectified document.
The colour and glyph operators round those edges; the noise operator retains
their subpixel positions. No edit mask or paired unaltered image is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


FAMILY_WIDTHS = {"colour": 5, "clone": 8, "noise": 20}
PEAK_WEIGHTS = (0.50, 0.25, 0.75)


@dataclass
class FieldMeasurements:
    values: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    exterior_min: int
    jpeg_eligible: bool
    residual_rgb: np.ndarray  # Three channels in rectified document coordinates.


def _image_geometry(rgb, corners, size, boxes):
    import cv2

    image = np.asarray(rgb)
    quad = np.asarray(corners, dtype=np.float32)
    dims = np.asarray(size)
    fields = np.asarray(boxes, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Supply a decoded uint8 RGB image")
    if min(image.shape[:2]) < 24:
        raise ValueError(
            "Native measurements require images at least 24 pixels wide and high"
        )
    if dims.shape != (2,) or dims.dtype.kind not in "iu" or np.min(dims) < 2:
        raise ValueError(
            "Rectified size must contain integer width and height of at least two"
        )
    if (
        quad.shape != (4, 2)
        or not np.isfinite(quad).all()
        or not cv2.isContourConvex(quad)
    ):
        raise ValueError("Supply four ordered corners of a convex document")
    if np.any(quad.max(axis=0) < 1) or np.any(
        quad.min(axis=0) >= np.asarray(image.shape[1::-1]) - 1
    ):
        raise ValueError("Document corners must intersect the supplied image")
    if (
        fields.ndim != 2
        or fields.shape[1] != 4
        or not len(fields)
        or not np.isfinite(fields).all()
    ):
        raise ValueError("Supply one or more finite rectified field boxes")
    if (
        np.any(fields[:, :2] < 0)
        or np.any(fields[:, 2:] > dims)
        or np.any(fields[:, 2:] <= fields[:, :2])
    ):
        raise ValueError(
            "Field boxes must have positive area and lie within the rectified document"
        )
    return image, quad, tuple(map(int, dims)), fields


def exterior_minimum(height, width, corners):
    """Smallest exterior block count across the distinct native JPEG grid phases."""
    from ._field_measurements.exterior import _exterior_grid_positions

    counts = [len(y) for y, _ in _exterior_grid_positions(height, width, corners)]
    return min(counts, default=0)


def enroll_measurements(training_exterior_min):
    """Use the augmented route only when every training image supports it."""
    counts = np.asarray(training_exterior_min)
    if (
        counts.ndim != 1
        or not counts.size
        or counts.dtype.kind not in "ui"
        or np.any(counts < 0)
    ):
        raise ValueError("Supply the exterior block counts of all training images")
    return bool(np.all(counts >= 192))


def _noise_fields(rgb, quad, size, field_boxes, transform):
    import cv2
    from ._field_measurements.noise import maps

    feature_maps, x0, y0 = maps(rgb, quad)
    by, bx = np.indices(feature_maps.shape[1:], dtype=np.float32)
    centers = np.stack((bx * 8 + x0 + 3.5, by * 8 + y0 + 3.5), axis=-1)
    coordinates = cv2.perspectiveTransform(centers, transform) / np.asarray(size)
    normalized = field_boxes / np.tile(size, 2)
    values = np.zeros((len(normalized), 20), np.float32)
    valid = np.zeros(len(normalized), bool)
    for j, (left, top, right, bottom) in enumerate(normalized):
        inside = (
            (coordinates[..., 0] >= left)
            & (coordinates[..., 0] <= right)
            & (coordinates[..., 1] >= top)
            & (coordinates[..., 1] <= bottom)
        )
        if inside.any():
            field = feature_maps[:, inside]
            count = min(4, field.shape[1])
            largest = np.partition(field, field.shape[1] - count, axis=1)[:, -count:]
            values[j] = np.column_stack((largest.max(1), largest.mean(1))).ravel()
            valid[j] = True
    return values, valid


def extract_field_measurements(rgb, corners, size, boxes):
    """Measure one decoded photograph from the source raster and its registration.

    ``residual_rgb`` already lies on the supplied rectified canvas. It is the
    input to the separate residual crop encoder even for training images with
    an unsupported query gate. The gate governs use of that score at inference.
    """
    import cv2
    from ._field_measurements import colour, compression, exterior, glyph

    rgb, quad, size, fields = _image_geometry(rgb, corners, size, boxes)
    width, height = size
    target = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    transform = cv2.getPerspectiveTransform(quad, target)
    rounded = np.rint(fields).astype(int)
    c, cm, *_ = colour.field_measurements(rgb, quad, size, rounded)
    glyph_size = (1024, max(1, round(1024 * height / width)))
    gw, gh = glyph_size
    glyph_target = np.float32([[0, 0], [gw - 1, 0], [gw - 1, gh - 1], [0, gh - 1]])
    rectified = cv2.warpPerspective(
        rgb,
        cv2.getPerspectiveTransform(quad, glyph_target),
        glyph_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    candidates, similarities, partners = glyph.match_glyphs(rectified)
    glyph_boxes = np.rint(fields * np.tile(np.asarray(glyph_size) / size, 2)).astype(
        int
    )
    g, gm, *_ = glyph.field_measurements(
        candidates, similarities, partners, glyph_boxes[None]
    )
    n, nm = _noise_fields(rgb, quad, size, fields, transform)
    maps, diagnostic = compression.render(rgb, quad, size, modes=("residual",))
    count = exterior_minimum(*rgb.shape[:2], quad)
    usable = diagnostic["supported"] > 0 and exterior.exterior_support(rgb, quad)
    return FieldMeasurements(
        {"colour": c, "clone": g[0], "noise": n},
        {"colour": cm, "clone": gm[0], "noise": nm},
        count,
        bool(usable),
        maps["residual"],
    )


def _finite_normal_ranks(reference, values):
    ref = np.sort(reference)
    left = np.searchsorted(ref, values, side="left")
    right = np.searchsorted(ref, values, side="right")
    ranks, inverse = np.unique(left + right, return_inverse=True)
    probabilities = (ranks + 1) / (2 * (len(ref) + 1))
    normal = NormalDist()
    return np.array([normal.inv_cdf(float(p)) for p in probabilities])[inverse].reshape(
        values.shape
    )


def _mask(mask, length, name):
    result = np.asarray(mask)
    if result.shape != (length,) or result.dtype != np.bool_:
        raise ValueError(f"{name} must be a boolean vector with {length} entries")
    return result


def rank_measurements(families, valid, genuine_training_mask):
    """Return scaled signed coordinates and a field-level availability mask.

    Arrays for each selected family have shape (images, fields, coordinates).
    Reference ranks use observed fields in genuine fitting images only. Missing
    or unreferenced field coordinates contribute zero. Families are concatenated
    in the published order, including when only a subset is supplied.
    """
    if (
        not families
        or set(families) != set(valid)
        or set(families) - FAMILY_WIDTHS.keys()
    ):
        raise ValueError(
            "Supply matching values and validity masks for the selected measurement families"
        )
    first = np.asarray(next(iter(families.values())))
    if first.ndim != 3:
        raise ValueError(
            "Measurement arrays must have shape (images, fields, coordinates)"
        )
    shape = first.shape[:2]
    genuine = _mask(genuine_training_mask, shape[0], "genuine_training_mask")
    if not genuine.any():
        raise ValueError(
            "Genuine training records are required to fit measurement ranks"
        )
    present = np.zeros(shape, dtype=bool)
    blocks = []
    for name, width in FAMILY_WIDTHS.items():
        if name not in families:
            continue
        values = np.asarray(families[name], dtype=float)
        available = np.asarray(valid[name])
        if (
            values.shape != (*shape, width)
            or available.shape != shape
            or available.dtype != np.bool_
        ):
            raise ValueError(f"Invalid {name} measurement dimensions or validity mask")
        if not np.isfinite(values[available]).all():
            raise ValueError(f"An observed {name} measurement is nonfinite")
        ranked = np.zeros_like(values)
        for field in range(shape[1]):
            observed = available[:, field]
            reference = genuine & observed
            if reference.any():
                for coordinate in range(width):
                    column = values[:, field, coordinate]
                    ranked[observed, field, coordinate] = _finite_normal_ranks(
                        column[reference], column[observed]
                    )
                present[observed, field] = True
        blocks.append(ranked * np.sqrt(2 / (len(families) * width)))
    return np.concatenate(blocks, axis=2), present


def robust_scale(reference, values):
    """Centre on the genuine median, using the supplement's two scale fallbacks."""
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        reference.ndim != 1
        or not reference.size
        or not np.isfinite(reference).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Calibration needs a nonempty finite reference and finite score values"
        )
    median, upper = np.quantile(reference, [0.5, 0.95])
    floor = 1e-12 * max(1.0, float(np.abs(reference).max()))
    scale = upper - median
    if scale <= floor:
        scale = reference.std()
    if scale <= floor:
        return _finite_normal_ranks(reference, values)
    return (values - median) / scale


def calibrate_measurement_scores(
    branch_mean,
    native_peak,
    jpeg_peak,
    jpeg_eligible,
    genuine_calibration_mask,
    peak_weight,
    *,
    enrolled=True,
):
    """Return the NRSW score and local peak using held-out genuine calibration.

    Inputs span the calibration and target rows. On the RGB route, the NRSW
    score is the existing branch mean and the peak is its raw native counterpart.
    Subsequent addition to a receiver always uses the separate genuine-calibration
    standardization described in the main text.
    """
    branch = np.asarray(branch_mean, dtype=float)
    native = np.asarray(native_peak, dtype=float)
    jpeg = np.asarray(jpeg_peak, dtype=float)
    if branch.ndim != 1 or branch.shape != native.shape or jpeg.shape != native.shape:
        raise ValueError("Supply three equally long score vectors")
    if not np.isfinite(branch).all() or not np.isfinite(native).all():
        raise ValueError("Branch means and native peaks must be finite")
    cal = _mask(genuine_calibration_mask, len(native), "genuine_calibration_mask")
    eligible = _mask(jpeg_eligible, len(native), "jpeg_eligible")
    if not enrolled:
        return branch.copy(), native.copy()
    if not np.isfinite(peak_weight) or not 0 <= peak_weight <= 1:
        raise ValueError("Peak weight must be finite and between zero and one")
    peak = robust_scale(native[cal], native)
    shared = cal & eligible
    if shared.sum() >= 4:
        correction = robust_scale(jpeg[shared], jpeg[eligible]) - robust_scale(
            native[shared], native[eligible]
        )
        peak[eligible] += np.maximum(correction, 0.0)
    score = (1.0 - peak_weight) * robust_scale(branch[cal], branch) + peak_weight * peak
    return score, peak


def select_peak_weight(inner_folds):
    """Select the mixing weight from the three inner, held-out training folds.

    Each tuple contains binary labels, branch means and native peaks of a
    separately refitted fold. No outer calibration or evaluation labels enter.
    """
    aucs = []
    for labels, branch, native in inner_folds:
        labels = np.asarray(labels)
        branch = np.asarray(branch, dtype=float)
        native = np.asarray(native, dtype=float)
        if (
            labels.ndim != 1
            or not np.isin(labels, [0, 1]).all()
            or not np.any(labels == 1)
            or not np.any(labels == 0)
        ):
            raise ValueError(
                "Each inner fold must contain genuine and forged documents"
            )
        if branch.shape != labels.shape or native.shape != labels.shape:
            raise ValueError(
                "Each inner score must correspond to one held-out training label"
            )
        forged = labels.astype(bool)
        s = robust_scale(branch[~forged], branch)
        t = robust_scale(native[~forged], native)
        fold_auc = []
        for weight in PEAK_WEIGHTS:
            score = (1.0 - weight) * s + weight * t
            differences = score[forged, None] - score[~forged]
            fold_auc.append(np.mean(differences > 0) + 0.5 * np.mean(differences == 0))
        aucs.append(fold_auc)
    if len(aucs) != 3:
        raise ValueError("The registered protocol uses three inner folds")
    return PEAK_WEIGHTS[int(np.argmax(np.round(np.mean(aucs, axis=0), 12)))]
