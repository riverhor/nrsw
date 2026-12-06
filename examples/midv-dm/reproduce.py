"""Reproduce every support draw from publisher photographs, sharing only raw measurements across fits."""
import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from nrsw.photographed import FAMILIES, extract_photographs, fit_photographs
from nrsw.schema import load_feature_dataset
from nrsw.vision import add_encoder_options, encoder_options


def collect_images(dataset, name, info, directory, options):
    out = directory / "extracted"
    unique_boxes = list(dict.fromkeys(tuple(b) for f in info["folds"] for b in f["boxes"].values()))
    if any(f["size"] != info["folds"][0]["size"] for f in info["folds"]):
        raise ValueError("Measurement reuse requires a common rectification size")
    geometry = {"layout_id": name, "image_size": info["folds"][0]["size"],
                "field_order": [f"region-{i}" for i in range(len(unique_boxes))],
                "boxes": {f"region-{i}": b for i, b in enumerate(unique_boxes)}}
    records = []
    for source, corners in info["corners"].items():
        for label, folder, ext in ((0, "authentic", "jpg"), (1, "copy_move", "png")):
            records.append({"image": str((dataset / "images" / folder / name / (source + "." + ext)).resolve()),
                            "id": f"{name}/{source}/{label}", "group": f"{name}/{source}", "role": "inference",
                            "layout_id": name, "sha256": info["sha256"][source][label], "corners": corners})
    directory.mkdir()
    geo, manifest = directory / "geometry.json", directory / "image_manifest.json"
    geo.write_text(json.dumps(geometry), encoding="utf-8")
    manifest.write_text(json.dumps(records), encoding="utf-8")
    extract_photographs(geo, manifest, out, options)
    return unique_boxes, out


def select_fit(frame, extra, boxes, layout, spec):
    groups = []
    roles = []
    labels = []
    for role, members, label in (("anchor", spec["anchor"], 0), ("bank", spec["bank"], 0), ("support", spec["support"], 1),
                                  ("calibration", spec["cal"], 0), ("evaluation", spec["test"], 0), ("evaluation", spec["test"], 1)):
        groups.extend(members)
        roles.extend([role] * len(members))
        labels.extend([label] * len(members))
    tags = dict(zip(spec["support"], spec["tags"], strict=True))
    fields = layout["fields"]
    idx = [boxes.index(tuple(layout["boxes"][f])) for f in fields]
    by_id = {identifier: i for i, identifier in enumerate(frame.ids)}
    rows = [by_id[f"{frame.metadata['layout_id']}/{s}/{y}"] for s, y in zip(groups, labels, strict=True)]
    selected = frame.subset(rows)
    candidates = np.array([[role == "support" and tags[s] == f for f in fields] for s, role in zip(groups, roles, strict=True)])
    packet = replace(selected, roles=np.asarray(roles), labels=np.asarray(labels), candidate_mask=candidates,
                     local_features=selected.local_features[:, idx], field_available=selected.field_available[:, idx],
                     pixel_features=selected.pixel_features[:, idx], pixel_available=selected.pixel_available[:, idx],
                     metadata={**selected.metadata, "field_order": fields,
                               "extractor": {**selected.metadata["extractor"], "boxes": [boxes[i] for i in idx]}})
    data = {k: v[rows] for k, v in extra.items()}
    for family in FAMILIES:
        data[family] = data[family][:, idx]
        data[family + "_valid"] = data[family + "_valid"][:, idx]
    data["jpeg_features"] = data["jpeg_features"][:, idx]
    return packet, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="directory containing images/authentic and images/copy_move")
    parser.add_argument("--output", type=Path, required=True, help="use a new directory")
    parser.add_argument("--layouts", nargs="+", choices=("alb_id", "est_id"), default=["alb_id", "est_id"])
    add_encoder_options(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    folder = Path(__file__).parent
    with gzip.open(folder / "fits.json.gz", "rt", encoding="utf-8") as f:
        info = json.load(f)
    historical = np.load(folder / "coordinate_mean.npy", allow_pickle=False)
    for name in args.layouts:
        local = info[name]
        path = args.output / name
        boxes, features = collect_images(args.images, name, local, path, encoder_options(args))
        frame = load_feature_dataset(features / "original.npz")
        with np.load(features / "measurements.npz", allow_pickle=False) as file:
            extra = dict(file)
        for spec in local["fits"]:
            fold, draw = spec["fold"], spec["draw"]
            data, aux = select_fit(frame, extra, boxes, local["folds"][fold], spec)
            result = fit_photographs(data, aux, historical)
            np.savez_compressed(path / f"scores-{fold}-{draw}.npz", **result)
            print(f"{name}, fold {fold}, draw {draw}: {len(result['T'])} calibration and held-out scores", flush=True)


if __name__ == "__main__":
    main()
