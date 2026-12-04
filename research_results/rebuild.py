"""Rebuild the published fixed-detector comparisons and the interactive ROC data."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from roc_math import TARGETS, fit_curve, mean_curve, weights_for_groups

ROOT = Path(__file__).resolve().parents[1]
PACKETS = {
    "Full_NRSW_score_replay.zip": {
        "5adca076b7b21f1b35023bce3368c5012e9fb380684595b90286cca877dbf1ef",
        "0a877089c544d05d850e52639b36c074318ea4e240a7aef8aaf9235365ad7499",
    },
    "Paired_score_tests.zip": {
        "d43aa112bb2148bbc3181e78f36e620908cd05c98866555e1a44e5d434cc8b59",
        "7bd759f934b78b303347ce9623a07a66a2247b57d32dad0000b975920742d77c",
    },
}
SETTINGS = {
    "cv_budget": ("crossverify_subset", (3,), 284, "CrossVerify B subset"),
    "family_a": ("crossverify_a", (6,) * 6, 1920, "CrossVerify A"),
    "family_b": ("crossverify_b", (6,) * 6, 1920, "CrossVerify B"),
    "svk_budget": ("idspace_svk", (6,) * 4, 16210, "IDSpace SVK"),
}
DETECTORS = {
    "FLiD": "Adapted FLiD",
    "ResNet-18": "ResNet-18",
    "DINOv3": "DINOv3 classifier",
    "Global only": "Whole-image classifier",
    "Historical shared core": "Historical shared-core classifier",
    "DINOv2": "DINOv2 patch distance",
    "IDEAL": "IDEAL",
    "PSCC-Net": "PSCC-Net",
    "MVSS-Net": "MVSS-Net",
    "TruFor": "TruFor",
}
ARMS = ("receiver", "plus_peak", "plus_nrsw")
RATE_COLS = ("receiver_fnr_pct", "receiver_peak_fnr_pct", "receiver_full_fnr_pct")
COLUMNS = ["setting", "family", "detector", "fpr_pct", *RATE_COLS]
for name in ("peak", "nrsw"):
    COLUMNS.extend(f"{name}_{suffix}" for suffix in ("reduction_pp", "low95_pp", "high95_pp", "p_adjusted"))


def rows(archive, member):
    return csv.DictReader(archive.read(member).decode("utf-8-sig").splitlines())


def load_arrays(archive, member):
    return np.load(BytesIO(archive.read(member)), allow_pickle=False)


def standardize(test, calibration):
    sd = calibration.std(ddof=0)
    if not np.isfinite(test).all() or not np.isfinite(calibration).all() or sd <= 0:
        raise ValueError("The study requires finite scores and positive genuine calibration variance.")
    return (test - calibration.mean()) / sd


def verify_input(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() not in PACKETS[path.name]:
            raise ValueError(f"Unexpected archive digest for {path.name}")


def detection_at_targets(score, labels, weights):
    """Fraction of each tied score level admitted at each interpolated ROC coordinate."""
    order = np.argsort(-score, kind="stable")
    sorted_scores = score[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(score) - 1]
    cumulative = np.r_[0, np.cumsum(weights[order] * (labels[order] == 0))[ends]]
    levels = sorted_scores[ends]
    detection = []
    for target in TARGETS:
        mass = int(target) * cumulative[-1]
        pos = np.searchsorted(100 * cumulative, mass, side="right") - 1
        fraction = (mass - 100 * cumulative[pos]) / (100 * (cumulative[pos + 1] - cumulative[pos]))
        above = score >= levels[pos - 1] if pos else np.zeros(len(score), dtype=bool)
        detection.append(above + fraction * (score == levels[pos]))
    return np.stack(detection)


def setting_curves(archive, nested, setting):
    public, expected_fits, images, _ = SETTINGS[setting]
    separate = defaultdict(list)
    transitions = defaultdict(lambda: np.zeros((len(TARGETS), 2)))
    masses = []
    tested_images = 0
    with ExitStack() as stack:
        primary = stack.enter_context(load_arrays(nested, public + "_scores.npz"))
        forensic = stack.enter_context(load_arrays(nested, f"released_forensics/{public}_forensic_scores.npz"))
        complete = stack.enter_context(load_arrays(archive, setting + "_complete.npz"))
        packets = (primary, forensic)
        names = [p["detectors"].tolist() for p in packets]
        for p in packets:
            np.testing.assert_array_equal(p["fit_counts"], expected_fits)
            if str(p["setting"]) != public:
                raise ValueError("Setting ID mismatch")
        for fold, count in enumerate(expected_fits):
            pre = f"fold{fold}_"
            y, groups = (primary[pre + name] for name in ("labels", "groups"))
            np.testing.assert_array_equal(y, forensic[pre + "labels"])
            np.testing.assert_array_equal(groups, forensic[pre + "groups"])
            weights, (_, forged_sources) = weights_for_groups(y, groups)
            tested_images += len(y)
            for fit in range(count):
                key = f"{pre}fit{fit}_"
                np.testing.assert_array_equal(primary[key + "cal_groups"], forensic[key + "cal_groups"])
                cal = [p[key + "cal"] for p in packets]
                test = [p[key + "test"] for p in packets]
                np.testing.assert_array_equal(cal[0][:, -2:], cal[1][:, -2:])
                np.testing.assert_array_equal(test[0][:, -2:], test[1][:, -2:])
                peak = standardize(test[0][:, -2], cal[0][:, -2])
                full = standardize(complete[key + "test"], complete[key + "cal"])
                if len(full) != len(y) or len(cal[0]) != len(complete[key + "cal"]):
                    raise ValueError("The NRSW and receiver rows do not share the same roles.")
                masses.append(forged_sources / count)
                for family, columns in enumerate(names):
                    for col, detector in enumerate(columns):
                        if detector not in DETECTORS:
                            continue  # Alternate released-model outputs, outside the published roster.
                        r = test[family][:, col]
                        rz = standardize(r, cal[family][:, col])
                        scores = (r, (rz + peak) / 2, (rz + full) / 2)
                        for arm, score in zip(ARMS, scores):
                            separate[detector, arm].append(fit_curve(score, y, weights))
                        if family == 0:
                            delta = detection_at_targets(scores[1], y, weights) - detection_at_targets(r, y, weights)
                            forged_weights = weights[y == 1] / weights[y == 1].sum()
                            shift = delta[:, y == 1]
                            recovered = np.maximum(shift, 0) @ forged_weights
                            lost = np.maximum(-shift, 0) @ forged_weights
                            transitions[detector] += np.column_stack((recovered, lost)) * (100 * forged_sources / count)
    if tested_images != images:
        raise ValueError(f"Unexpected held-out image count in {setting}: {tested_images}")
    averaged = {key: mean_curve(fits, masses) for key, fits in separate.items()}
    return averaged, {key: value / sum(masses) for key, value in transitions.items()}


def build(archive_dir):
    for name in PACKETS:
        verify_input(archive_dir / name)
    with (ZipFile(archive_dir / "Full_NRSW_score_replay.zip") as full,
          ZipFile(archive_dir / "Paired_score_tests.zip") as tests,
          ZipFile(BytesIO(full.read("score_inputs.zip"))) as nested):
        reference = {(r["setting"], r["detector"], int(r["fpr_pct"])): r
                     for r in rows(full, "single_three_scores.csv")}
        inference = {(r["setting"], r["receiver"], int(r["fpr_pct"]), r["contrast"]): r
                     for r in rows(tests, "statistics/adjusted_tests.csv")}
        curves_json, rates, transitions = [], [], []
        for setting, (public, expected_fits, images, label) in SETTINGS.items():
            curves, changes = setting_curves(full, nested, setting)
            detectors = {}
            for detector in DETECTORS:
                if (detector, ARMS[0]) not in curves:
                    if detector != "TruFor" or setting == "cv_budget":
                        raise ValueError(f"Missing receiver {detector} in {setting}")
                    continue
                point = {}
                lines = {}
                for arm in ARMS:
                    c = curves[detector, arm]
                    # Anchor the three paper coordinates on a finer grid in the low-FPR region.
                    # Both sides of each grid point preserve vertical ROC jumps in the display.
                    x = np.unique(np.r_[np.arange(0, 151) / 1000, np.arange(31, 201) / 200])
                    low, high = c.sides(x)
                    xx = np.repeat(x, 2)
                    yy = np.column_stack((low, high)).ravel()
                    keep = np.r_[True, (xx[1:] != xx[:-1]) | (yy[1:] != yy[:-1])]
                    lines[arm] = {"auroc": round(c.area(), 9),
                                  "vertices": np.round(np.column_stack((xx[keep], yy[keep])) * 100, 6).tolist()}
                    point[arm] = (1.0 - c.sides(TARGETS / 100)[1]) * 100
                local_rates = {}
                for idx, target in enumerate(TARGETS.tolist()):
                    row = reference[setting, detector, target]
                    vals = [float(point[arm][idx]) for arm in ARMS]
                    np.testing.assert_allclose(vals, [float(row[k]) for k in RATE_COLS], atol=1e-8, rtol=0)
                    data = dict(zip(COLUMNS[:7], [public, row["family"], detector, target, *vals]))
                    for arm, code, value in (("peak", "peak_vs_receiver", vals[1]), ("nrsw", "NRSW_vs_receiver", vals[2])):
                        inf = inference[public, detector, target, code]
                        if inf["family"] != row["family"]:
                            raise ValueError("Inconsistent simultaneous-inference family")
                        change = vals[0] - value
                        np.testing.assert_allclose(change, float(inf["reduction_pp"]), atol=1e-8, rtol=0)
                        for suffix, number in zip(("reduction_pp", "low95_pp", "high95_pp", "p_adjusted"),
                                                   (change, float(inf["low95_pp"]), float(inf["high95_pp"]), float(inf["p_adjusted"]))):
                            data[f"{arm}_{suffix}"] = number
                    data = {k: round(v, 9) if isinstance(v, float) else v for k, v in data.items()}
                    rates.append(data)
                    if detector in changes:
                        recovered, lost = changes[detector][idx]
                        np.testing.assert_allclose(recovered - lost, vals[0] - vals[1], rtol=0, atol=1e-8)
                        transitions.append(dict(setting=public, receiver=detector, roc_fpr_pct=target,
                                                recovered_pct=round(float(recovered), 9), lost_pct=round(float(lost), 9),
                                                net_gain_pp=round(float(recovered - lost), 9)))
                    local_rates[str(target)] = {k: data[k] for k in COLUMNS[4:]}
                detectors[detector] = {"label": DETECTORS[detector], "family": row["family"], "roc": lines, "rates": local_rates}
            curves_json.append({"id": public, "label": label, "test_images": images, "fits": sum(expected_fits), "detectors": detectors})
    if len(rates) != len(reference) or len(rates) != 111:
        raise ValueError("Expected results for 37 detector–setting pairs at three targets.")
    return rates, transitions, {"settings": curves_json}


def write_outputs(base, rates, transitions, content):
    out = base / "research_results"
    site = base / "site"
    out.mkdir(parents=True, exist_ok=True)
    site.mkdir(parents=True, exist_ok=True)
    with (out / "paired_rates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rates)
    with (out / "detection_changes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(transitions[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(transitions)
    with (site / "study-data.js").open("w", encoding="utf-8", newline="\n") as f:
        f.write("window.NRSW_STUDY = ")
        json.dump(content, f, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        f.write(";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Directory containing the two study ZIPs")
    parser.add_argument("--output", type=Path, default=ROOT, help="Directory for research_results/ and site/")
    args = parser.parse_args()
    write_outputs(args.output, *build(args.archives))
    print("Rebuilt 111 ROC rates per score, the paired inference annotations, and 111 ROC curves.")
