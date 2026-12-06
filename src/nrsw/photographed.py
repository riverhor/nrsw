"""Fit and score registered photographs using the training-only measurement rule."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .api import fit, score_rows
from .peak import fit_peak, score_peak
from .schema import FeatureDataset, load_feature_dataset, save_feature_dataset

FAMILIES = ("colour", "clone", "noise")
TRAIN = ("anchor", "bank", "support")


def inner_assignment(roles, groups):
    """Keep each source together and distribute source groups within training roles."""
    assignments = np.full(len(roles), -1)
    for role in TRAIN:
        mask = roles == role
        unique = sorted(set(groups[mask]), key=lambda s: hashlib.sha256(("NRSW-native-inner-v1/" + s).encode()).digest())
        mapping = {group: i % 3 for i, group in enumerate(unique)}
        assignments[mask] = [mapping[g] for g in groups[mask]]
    return assignments


def fit_photographs(frame, extra, historical_mean=None):
    """Refit native peaks and classifiers on each inner train split, then score held-out rows."""
    from .measurements import (calibrate_measurement_scores, enroll_measurements, rank_measurements,
                               select_peak_weight)

    frame.validate()
    if frame.pixel_features is None or frame.pixel_features.shape[-1] != 7:
        raise ValueError("The input frame must contain the seven original native pixel measurements")
    if not np.array_equal(extra["ids"], frame.ids):
        raise ValueError("Auxiliary and RGB feature rows must have identical document IDs and order")
    jpeg = extra["jpeg_features"]
    eligible = extra["jpeg_eligible"]
    exterior = extra["exterior_min"]
    if (jpeg.shape != frame.local_features.shape or not np.isfinite(jpeg).all()
            or eligible.shape != frame.ids.shape or eligible.dtype != np.bool_ or exterior.shape != frame.ids.shape):
        raise ValueError("Invalid auxiliary JPEG or exterior measurements")
    for family, width in zip(FAMILIES, (5, 8, 20)):
        if (extra[family].shape != (*frame.local_features.shape[:2], width)
                or extra[family + "_valid"].shape != frame.local_features.shape[:2]
                or extra[family + "_valid"].dtype != np.bool_):
            raise ValueError(f"Invalid {family} descriptor or availability shape")
    training = np.isin(frame.roles, TRAIN)
    query = np.isin(frame.roles, ("calibration", "evaluation", "inference"))
    if not np.any(query) or not np.any(frame.roles == "calibration"):
        raise ValueError("Provide separate training and genuine calibration records")
    enabled = enroll_measurements(exterior[training])
    local = np.where(eligible[:, None, None], jpeg, frame.local_features) if enabled else frame.local_features
    historical = np.asarray(historical_mean, float) if historical_mean is not None else None
    if historical is not None and enabled:
        historical = np.pad(historical, (0, 33))

    def materialize(train_rows):
        if not enabled:
            return frame
        reference = train_rows & np.isin(frame.roles, ("anchor", "bank"))
        signed, usable = rank_measurements({f: extra[f] for f in FAMILIES},
                                           {f: extra[f + "_valid"] for f in FAMILIES}, reference)
        extractor = {**frame.metadata["extractor"], "measurement_families": list(FAMILIES)}
        return replace(frame, local_features=np.concatenate((local, signed), axis=2),
                       global_mobile=np.pad(frame.global_mobile, ((0, 0), (0, signed.shape[2]))),
                       pixel_features=np.concatenate((frame.pixel_features, signed.clip(min=0), (-signed).clip(min=0)), axis=2),
                       pixel_available=frame.pixel_available | usable,
                       metadata={**frame.metadata, "extractor": extractor})

    def native_scores(train_rows, query_rows):
        material = materialize(train_rows)
        train, held = material.subset(train_rows), material.subset(query_rows)
        head = fit(train, historical_mean=historical)
        _, branch_mean = score_rows(head, held)
        genuine_roles = ("anchor", "bank") if enabled else ("anchor",)
        refs = np.isin(train.roles, genuine_roles) & train.local_valid
        forged = (train.roles == "support") & train.local_valid
        peak = fit_peak(train.local_features[refs], train.local_features[forged], train.candidate_mask[forged])
        return branch_mean, score_peak(peak, held.local_features, complete=held.local_valid)

    weight = 0.0
    if enabled:
        assignment = inner_assignment(frame.roles, frame.groups)
        validation = []
        for fold in range(3):
            held = training & (assignment == fold)
            inner_train = training & (assignment != fold)
            branch, peak = native_scores(inner_train, held)
            validation.append((frame.labels[held], branch, peak))
        weight = select_peak_weight(validation)
    branch, native = native_scores(training, query)
    if enabled:
        reference = training & np.isin(frame.roles, ("anchor", "bank")) & frame.local_valid
        support = training & (frame.roles == "support") & frame.local_valid
        operator = fit_peak(jpeg[reference], jpeg[support], frame.candidate_mask[support])
        j = score_peak(operator, jpeg[query], complete=frame.local_valid[query])
        s, t = calibrate_measurement_scores(branch, native, j, eligible[query],
                                            frame.roles[query] == "calibration", weight, enrolled=True)
    else:
        s, t = branch, native
    return {"ids": frame.ids[query], "roles": frame.roles[query], "S": np.asarray(s), "T": np.asarray(t),
            "branch_mean": branch, "native_peak": native, "enrolled": enabled, "peak_weight": weight}


def extract_photographs(layout_file, manifest_file, destination, options):
    """Measure originals in sensor coordinates; encode RGB and residual crops in registered coordinates."""
    import cv2
    from PIL import Image
    from .encoders import global_mobile_tiles, hash_mobile
    from .extraction import ImageEncoders, decode_image, read_manifest
    from .field_classifiers import ink_descriptor
    from .measurements import extract_field_measurements

    layout = json.loads(Path(layout_file).read_text(encoding="utf-8-sig"))
    order = layout["field_order"]
    size = tuple(layout["image_size"])
    field_boxes = np.asarray([layout["boxes"][field] for field in order], dtype=float)
    if not np.isfinite(field_boxes).all():
        raise ValueError("Field boxes must be finite template coordinates")
    boxes = np.rint(field_boxes).astype(int)
    width, height = size
    if (len(order) < 2 or len(set(order)) != len(order) or boxes.shape != (len(order), 4)
            or boxes.dtype.kind not in "iu" or not (boxes[:, :2] < boxes[:, 2:]).all()
            or np.any(boxes < 0) or np.any(boxes[:, 2:] > size)):
        raise ValueError("Use unique named fields and xyxy boxes inside the rectified image")
    rows = read_manifest(manifest_file, order, layout["layout_id"])
    target = np.asarray([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)], np.float32)
    if destination.exists():
        raise FileExistsError(f"The output folder already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = {k: [] for k in ("global_features", "global_mobile", "local_features", "pixel_features", "pixel_available")}
    aux = {k: [] for k in (*FAMILIES, *(f + "_valid" for f in FAMILIES), "jpeg_features", "jpeg_eligible", "exterior_min")}
    ids = np.asarray([r["id"] for r in rows])
    receipts = []
    with TemporaryDirectory(prefix="nrsw-photos-", dir=destination.parent) as tmp:
        enc = ImageEncoders(**options)
        try:
            for row in rows:
                payload = Path(row["image"]).read_bytes()
                _, digest = decode_image(payload, row.get("sha256") or row.get("image_sha256"))
                # The released corner coordinates and JPEG lattice are in the native decoded frame.
                bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("OpenCV could not decode this registered photograph")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                corners = np.asarray(row["corners"], np.float32)
                if corners.shape != (4, 2) or not np.isfinite(corners).all():
                    raise ValueError("Each image needs four original-pixel corners in TL, TR, BR, BL order")
                transform = cv2.getPerspectiveTransform(corners, target)
                registered = Image.fromarray(cv2.warpPerspective(rgb, transform, size, flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)))
                m = extract_field_measurements(rgb, corners, size, field_boxes)
                def crops(image):
                    return [np.asarray(image.crop(tuple(box)).resize((224, 224), Image.Resampling.BILINEAR)) for box in boxes]
                def mobile_raw(crop_list):
                    output = []
                    for start in range(0, len(crop_list), enc.mobile.batch_size):
                        batch = crop_list[start:start + enc.mobile.batch_size]
                        padded = batch + [batch[-1]] * (enc.mobile.batch_size - len(batch))
                        output.append(enc.mobile.encode_raw(padded)[:len(batch)])
                    return np.concatenate(output)

                fields["global_features"].append(enc.sd.encode([registered])[0])
                fields["global_mobile"].append(hash_mobile(mobile_raw(global_mobile_tiles(registered)).mean(axis=0, keepdims=True))[0])
                fields["local_features"].append(hash_mobile(mobile_raw(crops(registered))))
                aux["jpeg_features"].append(hash_mobile(mobile_raw(crops(Image.fromarray(m.residual_rgb)))))
                for f in FAMILIES:
                    aux[f].append(m.values[f])
                    aux[f + "_valid"].append(m.valid[f])
                aux["jpeg_eligible"].append(m.jpeg_eligible)
                aux["exterior_min"].append(m.exterior_min)
                gray = np.asarray(pil.convert("L"))
                inverse = np.linalg.inv(transform)
                pixels = []
                for x0, y0, x1, y1 in boxes:
                    box = np.array([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], dtype=float)
                    original = cv2.perspectiveTransform(box, inverse)[0]
                    a, b = np.floor(original.min(0)).astype(int)
                    c, d = np.ceil(original.max(0)).astype(int)
                    available = 0 <= a < c <= gray.shape[1] and 0 <= b < d <= gray.shape[0]
                    pixels.append(ink_descriptor(gray[b:d, a:c]) if available else None)
                fields["pixel_features"].append([np.zeros(7) if f is None else f for f in pixels])
                fields["pixel_available"].append([f is not None for f in pixels])
                receipts.append({"id": row["id"], "image_sha256": digest})
            contract = {"registration": "four supplied document corners", "image_size": size, "boxes": field_boxes.tolist(),
                        "mobile": enc.mobile.contract(), "sd": enc.sd.contract()}
        finally:
            enc.close()
        valid = np.ones((len(rows), len(order)), bool)
        frame = FeatureDataset(**{k: np.array(v) for k, v in fields.items()}, local_valid=valid.all(axis=1),
                               field_available=valid, labels=np.array([r["label"] for r in rows]),
                               roles=np.array([r["role"] for r in rows]), groups=np.array([r["group"] for r in rows]),
                               ids=ids, candidate_mask=np.array([[f in r["candidate_fields"] for f in order] for r in rows]),
                               inner_folds=(np.array([-1 if r["inner_fold"] is None else r["inner_fold"] for r in rows])
                                            if any(r["inner_fold"] is not None for r in rows) else None),
                               metadata={"layout_id": layout["layout_id"], "field_order": order, "extractor": contract,
                                         "row_receipts": receipts})
        out = Path(tmp) / "features"
        out.mkdir()
        save_feature_dataset(frame, out / "original.npz")
        np.savez_compressed(out / "measurements.npz", ids=ids, **{k: np.asarray(v) for k, v in aux.items()})
        out.rename(destination)


def add_commands(commands):
    from .vision import add_encoder_options, encoder_options

    def extract(args):
        extract_photographs(args.layout, args.manifest, args.output, encoder_options(args))
        return {"features": str(args.output)}

    def train(args):
        historical = np.load(args.historical_mean, allow_pickle=False) if args.historical_mean else None
        f = load_feature_dataset(args.features / "original.npz")
        with np.load(args.features / "measurements.npz", allow_pickle=False) as file:
            result = fit_photographs(f, dict(file), historical)
        from .reporting import write_json
        rows = [{k: float(result[k][i]) for k in ("S", "T", "native_peak", "branch_mean")}
                | {"id": str(identifier), "role": str(result["roles"][i])} for i, identifier in enumerate(result["ids"])]
        write_json(args.output, {"enrolled": bool(result["enrolled"]), "peak_weight": float(result["peak_weight"]), "rows": rows})
        return {"output": str(args.output), "records": len(rows)}

    measure = commands.add_parser("extract-photographs", help="measure registered fields and exterior compression directly from photographs")
    for key in ("layout", "manifest", "output"):
        measure.add_argument("--" + key, type=Path, required=True)
    add_encoder_options(measure)
    measure.set_defaults(handler=extract)
    fitting = commands.add_parser("fit-photographs", help="fit NRSW on original training roles and return calibration and held-out T and S")
    for key in ("features", "output"):
        fitting.add_argument("--" + key, type=Path, required=True)
    fitting.add_argument("--historical-mean", type=Path)
    fitting.set_defaults(handler=train)
