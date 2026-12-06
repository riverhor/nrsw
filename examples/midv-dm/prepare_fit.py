"""Create a public-image manifest for one original photographed-document fit."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Publisher data root containing images/authentic and images/copy_move")
    parser.add_argument("--layout", choices=("alb_id", "est_id"), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--draw", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(Path(__file__).with_name("fits.json.gz"), "rt", encoding="utf-8") as src:
        info = json.load(src)[args.layout]
    spec = info["folds"][args.fold]
    fit = next(r for r in info["fits"] if r["fold"] == args.fold and r["draw"] == args.draw)
    geometry = {"layout_id": args.layout, "field_order": spec["fields"], "image_size": spec["size"], "boxes": spec["boxes"]}
    tags = dict(zip(fit["support"], fit["tags"], strict=True))
    rows = []
    for role, members, label in (("anchor", fit["anchor"], 0), ("bank", fit["bank"], 0), ("support", fit["support"], 1),
                                  ("calibration", fit["cal"], 0), ("evaluation", fit["test"], 0), ("evaluation", fit["test"], 1)):
        for key in members:
            folder, ext = ("copy_move", "png") if label else ("authentic", "jpg")
            path = (args.images / "images" / folder / args.layout / (key + "." + ext)).resolve()
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != info["sha256"][key][label]:
                raise ValueError(f"Original image checksum mismatch: {path}")
            rows.append({"id": f"{args.layout}/{key}/{label}", "group": f"{args.layout}/{key}", "layout_id": args.layout,
                         "image": str(path), "label": label, "role": role, "sha256": digest, "corners": info["corners"][key],
                         "candidate_fields": [tags[key]] if role == "support" else []})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "layout.json").write_text(json.dumps(geometry, indent=2) + "\n", encoding="utf-8")
    (args.output / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
