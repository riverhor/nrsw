"""Rebuild fixed-receiver results and interactive ROC curves from held-out scores."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from roc_math import TARGETS, fit_curve, mean_curve, weights_for_groups

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "cv_budget": ("crossverify_subset", "CrossVerify B subset"),
    "family_a": ("crossverify_a", "CrossVerify A"),
    "family_b": ("crossverify_b", "CrossVerify B"),
    "svk_budget": ("idspace_svk", "IDSpace SVK"),
    "IDNet500": ("idnet", "IDNet"),
    "Certificates": ("certificates", "Completion certificates"),
    "FantasyID": ("fantasyid", "FantasyID"),
    "MIDV-DM": ("midv_dm", "MIDV-DM"),
}
DETECTORS = {
    "FLiD": "Adapted FLiD", "ResNet-18": "ResNet-18", "DINOv3": "DINOv3 classifier",
    "Global only": "Whole-image classifier", "Historical shared core": "Historical shared-core classifier",
    "DINOv2": "DINOv2 patch distance", "IDEAL": "IDEAL", "MobileNet": "Whole-card MobileNet",
    "PSCC-Net": "PSCC-Net", "MVSS-Net": "MVSS-Net", "TruFor": "TruFor",
}
LABEL_IDS = {label: key for key, label in DETECTORS.items()}
ARMS = ("receiver", "nrsw", "plus_peak", "plus_nrsw")
RATE_COLS = ("receiver_fnr_pct", "nrsw_alone_fnr_pct", "receiver_peak_fnr_pct", "receiver_full_fnr_pct")


def read_rows(archive, name):
    return csv.DictReader(archive.read(name).decode("utf-8-sig").splitlines())


def verify_manifest(archive, prefix):
    manifest = json.loads(archive.read(prefix + "SHA256.json"))
    members = {name[len(prefix):] for name in archive.namelist() if name.startswith(prefix) and name.endswith(".npz")}
    if members != set(manifest):
        raise ValueError("Score file manifest disagrees with archive members")
    return manifest


def packet(archive, name, digest):
    contents = archive.read(name)
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Score file checksum mismatch: {name}")
    with np.load(BytesIO(contents), allow_pickle=False) as source:
        # Bootstrap arrays are reserved for the companion inference runner.
        return {key: source[key] for key in source.files if key not in {"draws"}}


def standardize(test, calibration):
    if not np.isfinite(test).all() or not np.isfinite(calibration).all():
        raise ValueError("Scores must be finite")
    if np.ptp(calibration) == 0:
        return np.zeros_like(test)
    return (test - calibration.mean()) / calibration.std()


def detection_at_targets(score, y, weights):
    """Forged detection fractions at the genuine thresholds, including ties."""
    levels, ids = np.unique(score[y == 0], return_inverse=True)
    level_weights = np.bincount(ids, weights=weights[y == 0])[::-1]
    totals = np.cumsum(level_weights)
    detected = []
    forged = score[y == 1]
    for target in TARGETS:
        mass = target * totals[-1]
        pos = np.searchsorted(100 * totals, mass, side="right")
        prior = totals[pos - 1] if pos else 0
        frac = (mass - 100 * prior) / (100 * level_weights[pos])
        cutoff = levels[-pos - 1]
        detected.append((forged > cutoff) + frac * (forged == cutoff))
    return np.array(detected)


def rates_by_fit(folder, evidence, peaks, full_manifest, peak_manifest):
    """Keep folds and supports paired. Give additional layouts equal weight."""
    layouts = defaultdict(lambda: defaultdict(list))
    changes = defaultdict(lambda: defaultdict(list))
    masses = defaultdict(list)
    nfits = images = 0
    for name in sorted(k for k in full_manifest if k.startswith(folder + "/")):
        r = packet(evidence, "inputs/" + name, full_manifest[name])
        t = packet(peaks, name, peak_manifest[name])
        names = [LABEL_IDS.get(name, name) for name in r["names"].tolist()]
        if len(set(names)) != len(names) or not set(names) <= DETECTORS.keys():
            raise ValueError(f"Unknown or duplicate receiver in {name}")
        if "nfits" in r:
            y, groups = r["labels"], r["groups"]
            fold = int(Path(name).stem)
            draws = int(r["nfits"][fold])
            fits = [(r[f"test{j}"], r[f"cal{j}"], t[f"test{j}"], t[f"cal{j}"]) for j in range(draws)]
            layout = folder
            images += len(y)
        else:
            y, groups = r["y"], r["g"]
            fits = [(r["test"], r["cal"], t["test"], t["cal"])]
            layout = name.split("/")[1]
            images += len(y) if Path(name).stem.endswith("_0") else 0
        _, group_ids = np.unique(groups, return_inverse=True)
        y = y.astype(int)
        weights, (genuine, forged) = weights_for_groups(y, group_ids)
        weight = forged / len(fits) if "nfits" in r else (genuine if folder == "FantasyID" else 1)
        for test, cal, pt, pc in fits:
            if len(pt) != len(y) or len(pc) != len(cal) or test.shape != (len(y), len(names) + 1):
                raise ValueError(f"Score roles differ in {name}")
            nfits += 1
            masses[layout].append(weight)
            peak = standardize(pt, pc)
            full = standardize(test[:, -1], cal[:, -1])
            full_curve = fit_curve(test[:, -1], y, weights)
            for i, detector in enumerate(names):
                raw = test[:, i]
                rz = standardize(raw, cal[:, i])
                scores = (raw, test[:, -1], (rz + peak) / 2, (rz + full) / 2)
                receiver_hits = detection_at_targets(raw, y, weights)
                for arm, score in zip(ARMS, scores):
                    curve = full_curve if arm == "nrsw" else fit_curve(score, y, weights)
                    layouts[layout][detector, arm].append(curve)
                    if arm in ("plus_peak", "plus_nrsw"):
                        difference = detection_at_targets(score, y, weights) - receiver_hits
                        gained = np.average(difference.clip(min=0), axis=1, weights=weights[y == 1])
                        lost = np.average((-difference).clip(min=0), axis=1, weights=weights[y == 1])
                        changes[layout][detector, arm].append(100 * np.column_stack((gained, lost)))
    if not layouts:
        raise ValueError("No fits for " + folder)
    by_layout = [{key: mean_curve(c, masses[name]) for key, c in fits.items()} for name, fits in layouts.items()]
    averaged = {key: mean_curve([layout[key] for layout in by_layout], np.ones(len(by_layout)))
                for key in by_layout[0]}
    transitions = {key: np.mean([np.average(block[key], axis=0, weights=masses[layout])
                                 for layout, block in changes.items()], axis=0)
                   for key in next(iter(changes.values()))}
    return averaged, transitions, nfits, images


def display_line(curve):
    grid = np.unique(np.r_[np.arange(151) / 1000, np.arange(31, 201) / 200])
    low, high = curve.sides(grid)
    coords = np.column_stack((np.repeat(grid, 2), np.column_stack((low, high)).ravel()))
    keep = np.r_[True, np.any(coords[1:] != coords[:-1], axis=1)]
    return {"auroc": round(curve.area(), 9), "vertices": np.round(100 * coords[keep], 6).tolist()}


def build(directory):
    settings = []
    output = []
    transitions = []
    with (ZipFile(directory / "NRSW_paired_evidence.zip") as evidence,
          ZipFile(directory / "Released_detector_score_replay.zip") as additions,
          ZipFile(ROOT / "research_results" / "peak_inputs.zip") as peaks):
        manifests = verify_manifest(evidence, "inputs/"), verify_manifest(peaks, "")
        if len(manifests[0]) != 221 or manifests[0].keys() != manifests[1].keys():
            raise ValueError("Full-score and peak packets do not cover the same folds")
        reference = {(r["setting"], r["receiver"], int(r["FPR_pct"]), r["addition"]): r
                     for r in read_rows(additions, "paired_84.csv")}
        better = {(r["setting"], r["receiver"], int(r["FPR_pct"])): r
                  for r in read_rows(evidence, "full_score_constituents.csv")}
        original_changes = {(r["setting"], r["receiver"], int(r["FPR_pct"])): r
                            for r in read_rows(evidence, "paired_forgery_changes.csv")}
        for folder, (public, label) in SETTINGS.items():
            curves, changes, nfits, images = rates_by_fit(folder, evidence, peaks, *manifests)
            detectors = {}
            for detector, display in DETECTORS.items():
                if (detector, "receiver") not in curves:
                    continue
                role = "released" if detector in ("PSCC-Net", "MVSS-Net", "TruFor") else "target"
                roc = {arm: display_line(curves[detector, arm]) for arm in ARMS}
                points = np.array([(1 - curves[detector, arm].sides(TARGETS / 100)[1]) * 100 for arm in ARMS]).T
                rates = {}
                for index, (target, values) in enumerate(zip(TARGETS.tolist(), points)):
                    key = (label, display, target)
                    sr, tr = reference[key + ("S",)], reference[key + ("T",)]
                    br = better[key]
                    expected = list(map(float, (sr["receiver_FNR_pct"], br["S_FNR_pct"],
                                                tr["combined_FNR_pct"], sr["combined_FNR_pct"])))
                    np.testing.assert_allclose(values, expected, atol=1e-7, rtol=0, err_msg=str(key))
                    row = dict(zip(RATE_COLS, map(float, values)))
                    for name, raw in (("peak", tr), ("nrsw", sr)):
                        for suffix, field in (("reduction_pp", "reduction_pp"), ("low95_pp", "sim95_low_pp"),
                                              ("high95_pp", "sim95_high_pp")):
                            row[name + "_" + suffix] = float(raw[field])
                    row["better_reduction_pp"] = min(values[0], values[1]) - values[3]
                    np.testing.assert_allclose(row["better_reduction_pp"], float(br["improvement_over_better_pp"]), atol=1e-7)
                    row["better_low95_pp"] = float(br["sim95_low_pp"])
                    row["better_high95_pp"] = float(br["sim95_high_pp"])
                    row["better_p_adjusted"] = float(br["paired_adjusted_p"])
                    for arm, prefix in (("plus_peak", "peak"), ("plus_nrsw", "nrsw")):
                        gained, lost = changes[detector, arm][index]
                        np.testing.assert_allclose(gained - lost, row[prefix + "_reduction_pp"], atol=1e-7, rtol=0)
                        if arm == "plus_nrsw":
                            original = original_changes[key]
                            np.testing.assert_allclose([gained, lost], [float(original["rescued_vs_R_pp"]),
                                                       float(original["new_misses_vs_R_pp"])], atol=1e-7, rtol=0)
                        transitions.append(dict(setting=public, receiver=detector, addition=prefix, roc_fpr_pct=target,
                                                recovered_pct=round(gained, 9), lost_pct=round(lost, 9),
                                                net_gain_pp=round(gained - lost, 9)))
                    numeric = {k: round(float(v), 9) for k, v in row.items()}
                    output.append(dict(setting=public, family=role, detector=detector, fpr_pct=target, **numeric))
                    rates[str(target)] = numeric
                detectors[detector] = {"label": display, "family": role, "roc": roc, "rates": rates}
            settings.append({"id": public, "label": label, "test_images": images, "fits": nfits, "detectors": detectors})
    if len(output) != 252 or len(reference) != 504 or len(better) != 252:
        raise ValueError("Incomplete published comparisons")
    return output, transitions, {"settings": settings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    rates, changes, contents = build(args.archives)
    for folder in ("research_results", "site"):
        (args.output / folder).mkdir(exist_ok=True, parents=True)
    for name, rows in (("paired_rates.csv", rates), ("detection_changes.csv", changes)):
        with (args.output / "research_results" / name).open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (args.output / "site" / "study-data.js").open("w", encoding="utf-8", newline="\n") as dest:
        dest.write("window.NRSW_STUDY = ")
        json.dump(contents, dest, separators=(",", ":"), allow_nan=False)
        dest.write(";\n")
    print("Verified 84 detector-setting pairs, three ROC targets and four score arms.")
