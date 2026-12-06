"""Measure local violations of a native 2x chroma-interpolation constraint."""

from functools import lru_cache

import cv2
import numpy as np


FEATURE_NAMES = (
    "log1p_sites",
    "log1p_total_excess",
    "log1p_max_excess",
    "log1p_largest_component",
    "log1p_max_8x8_count",
)


@lru_cache(maxsize=1)
def chroma_inverse():
    # Zero means unreachable or ambiguous. Exclude clipped triples explicitly.
    lut = np.zeros(1 << 24, dtype=np.int32)
    y = np.arange(256, dtype=np.int32)[:, None]
    cb = np.arange(256, dtype=np.int32)[None, :] - 128
    b = y + ((116130 * cb + 32768) >> 16)
    for cr in range(-128, 128):
        r = y + ((91881 * cr + 32768) >> 16)
        g = y + ((-22554 * cb - 46802 * cr + 32768) >> 16)
        keep = (b > 0) & (b < 255) & (g > 0) & (g < 255) & (r > 0) & (r < 255)
        keys = ((r << 16) | (g << 8) | b)[keep]
        codes = np.broadcast_to(1 + (cr + 128) * 256 + cb + 128, keep.shape)[keep]
        # Fixed Cr and unsaturated R determine Y; B is strictly increasing with Cb.
        old = lut[keys]
        lut[keys] = np.where((old == 0) | (old == codes), codes, -1)
    return lut


def decode(rgb):
    k = rgb[..., 0].astype(np.int32) << 16
    k |= rgb[..., 1].astype(np.int32) << 8
    k |= rgb[..., 2]
    code = chroma_inverse()[k] - 1
    return (code & 255).astype(np.int16), (code >> 8).astype(np.int16), code >= 0


def contrasts(cb, cr, ok, axis):
    if axis == "y":
        return tuple(x.T for x in contrasts(cb.T, cr.T, ok.T, "x"))

    def difference(c):
        return -c[:, :-3] + 3 * c[:, 1:-2] - 3 * c[:, 2:-1] + c[:, 3:]

    valid = ok[:, :-3] & ok[:, 1:-2] & ok[:, 2:-1] & ok[:, 3:]
    # Center at site 1, the first central pixel of the four.
    return np.maximum(np.abs(difference(cb)), np.abs(difference(cr))), valid


def exterior(rgb, quad):
    h, w = rgb.shape[:2]
    box = np.r_[quad.min(axis=0) - 8, quad.max(axis=0) + 8]
    ys = np.linspace(8, h - 16, min(32, (h - 16) // 8), dtype=int)
    xs = np.linspace(8, w - 16, min(32, (w - 16) // 8), dtype=int)
    y, x = np.meshgrid(ys, xs, indexing="ij")
    y = y.ravel()
    x = x.ravel()
    selected = (x + 7 < box[0]) | (x > box[2]) | (y + 7 < box[1]) | (y > box[3])
    x = x[selected]
    y = y[selected]
    if not len(x):
        return {}, {}
    coords = np.arange(8)
    samples = rgb[
        y[:, None, None] + coords[None, :, None],
        x[:, None, None] + coords[None, None, :],
    ]
    cb, cr, ok = decode(samples)
    chosen = {}
    diag = {}
    for axis in ("x", "y"):
        cb1, cr1, ok1 = (
            a if axis == "x" else a.transpose(0, 2, 1) for a in (cb, cr, ok)
        )
        a = cb1.reshape(-1, 8)
        b = cr1.reshape(-1, 8)
        v = ok1.reshape(-1, 8)
        diff, valid = contrasts(a, b, v, "x")
        d = (diff > 4).reshape(len(x), 8, 5)
        valid = valid.reshape(len(x), 8, 5)
        # A quartet starts at native offset j and its chosen central pixel at j+1.
        phase = (
            (x if axis == "x" else y)[:, None, None] + np.arange(1, 6)[None, None, :]
        ) % 2
        evidence = [
            (int((valid & (phase == p)).sum()), int((valid & (phase == p) & d).sum()))
            for p in (0, 1)
        ]
        for p in (0, 1):
            if (
                min(evidence[0][0], evidence[1][0]) >= 512
                and evidence[p][1] == 0
                and evidence[1 - p][1] >= 25
            ):
                chosen[axis] = p
        diag[axis] = evidence
    return chosen, diag


def inside_excess(rgb, quad, chosen):
    h, w = rgb.shape[:2]
    lo = np.maximum(0, np.floor(quad.min(axis=0)).astype(int) - 4)
    hi = np.minimum([w, h], np.ceil(quad.max(axis=0)).astype(int) + 5)
    x0, y0 = lo
    x1, y1 = hi
    result = np.zeros((y1 - y0, x1 - x0), np.uint16)
    if not chosen:
        return result, lo
    cb, cr, ok = decode(rgb[y0:y1, x0:x1])
    for axis, phase in chosen.items():
        diff, valid = contrasts(cb, cr, ok, axis)
        phi = (
            (
                (x0 if axis == "x" else y0)
                + np.arange(diff.shape[1 if axis == "x" else 0])
                + 1
            )
            % 2
        ) == phase
        valid &= phi[None, :] if axis == "x" else phi[:, None]
        raw = np.where(valid, np.maximum(diff - 4, 0), 0).astype(np.uint16)
        dest = result[:, 1:-2] if axis == "x" else result[1:-2, :]
        np.maximum(dest, raw, out=dest)
    result[: max(0, 8 - y0), :] = 0
    result[:, : max(0, 8 - x0)] = 0
    result[max(0, h - 8 - y0) :, :] = 0
    result[:, max(0, w - 8 - x0) :] = 0
    return result, lo


def spatial_stats(excess, quad):
    h, w = excess.shape
    x0, y0 = np.maximum(0, np.floor(quad.min(axis=0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(quad.max(axis=0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(5), False
    crop = excess[y0:y1, x0:x1]
    y, x = np.nonzero(crop)
    if not len(x):
        return np.zeros(5), True
    hull = (quad - [x0, y0]).astype(np.float32)
    # Mark integer native-pixel centers that lie on or inside the quadrilateral.
    orient = np.cross(hull[1] - hull[0], hull[2] - hull[1])
    sign = 1 if orient >= 0 else -1
    keep = np.ones(len(x), bool)
    for j in range(4):
        start = hull[j]
        edge = hull[(j + 1) % 4] - start
        keep &= sign * (edge[0] * (y - start[1]) - edge[1] * (x - start[0])) >= -1.0e-4
    x = x[keep]
    y = y[keep]
    if not len(x):
        return np.zeros(5), True
    amount = crop[y, x]
    mark = np.zeros((int(y.max() - y.min() + 1), int(x.max() - x.min() + 1)), np.uint8)
    mark[y - y.min(), x - x.min()] = 1
    _, _, sizes, _ = cv2.connectedComponentsWithStats(mark, connectivity=8)
    counts = cv2.boxFilter(
        mark,
        ddepth=cv2.CV_32F,
        ksize=(8, 8),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return np.log1p(
        np.array(
            [len(x), amount.sum(), amount.max(), sizes[1:, -1].max(), counts.max()],
            float,
        )
    ), True


def field_measurements(rgb, quad, size, boxes):
    chosen, diag = exterior(rgb, quad)
    bad, offset = inside_excess(rgb, quad, chosen)
    result = []
    valid = []
    w, h = size
    rect = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    corners = cv2.getPerspectiveTransform(rect, quad.astype(np.float32))
    for x0, y0, x1, y1 in boxes:
        region = np.array([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], np.float64)
        native = cv2.perspectiveTransform(region, corners)[0] - offset
        z, m = spatial_stats(bad, native)
        result.append(z)
        valid.append(m)
    whole, _ = spatial_stats(bad, quad - offset)
    return np.array(result), np.array(valid), whole, chosen, diag
