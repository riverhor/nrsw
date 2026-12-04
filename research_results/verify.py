"""Verify the public table, interactive ROC coordinates and reported estimates (standard library only)."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PAIRS = {"crossverify_subset": 10, "crossverify_a": 9, "crossverify_b": 9, "idspace_svk": 9}
TARGETS = (1, 5, 10)


def close(x, y, tol=2e-6):
    if not isclose(float(x), float(y), rel_tol=0, abs_tol=tol):
        raise ValueError(f"Expected {y}, observed {x}")


def verify(root=HERE.parent):
    with (root / "research_results" / "paired_rates.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["setting"], r["detector"], int(r["fpr_pct"])): r for r in rows}
    if len(rows) != len(lookup) or len(lookup) != 111:
        raise ValueError("Expected one row per pair and target.")
    script = (root / "site/study-data.js").read_text(encoding="utf-8")
    data = json.loads(script.removeprefix("window.NRSW_STUDY = ").removesuffix(";\n"))
    counts = Counter()
    for setting in data["settings"]:
        key = setting["id"]
        if len(setting["detectors"]) != PAIRS[key]:
            raise ValueError(f"Unexpected receiver count for {key}")
        for detector, display in setting["detectors"].items():
            for target in TARGETS:
                r = lookup[key, detector, target]
                counts[key, r["family"], target] += 1
                for col, val in display["rates"][str(target)].items():
                    close(r[col], val)
                for arm, column in (("receiver", "receiver_fnr_pct"), ("plus_peak", "receiver_peak_fnr_pct"),
                                    ("plus_nrsw", "receiver_full_fnr_pct")):
                    line = display["roc"][arm]
                    if not 0 <= line["auroc"] <= 1:
                        raise ValueError("Invalid AUROC")
                    endpoint = max(y for x, y in line["vertices"] if x == target)
                    close(100 - endpoint, r[column])
                for prefix, after in (("peak", "receiver_peak_fnr_pct"), ("nrsw", "receiver_full_fnr_pct")):
                    close(float(r["receiver_fnr_pct"]) - float(r[after]), r[prefix + "_reduction_pp"])
                    if not 0 < float(r[prefix + "_p_adjusted"]) <= 1:
                        raise ValueError("Invalid adjusted p")
    for setting, count in PAIRS.items():
        for target in TARGETS:
            if counts[setting, "primary", target] != 7 or counts[setting, "released", target] != count - 7:
                raise ValueError("Detector-family allocation mismatch")
    for target, expected_peak in zip(TARGETS, (35, 37, 37)):
        chosen = [r for r in rows if int(r["fpr_pct"]) == target]
        for prefix, expected in (("peak", expected_peak), ("nrsw", 37)):
            if sum(float(r[prefix + "_reduction_pp"]) > 0 for r in chosen) != expected:
                raise ValueError("Paired improvement counts differ")
    five = [r for r in rows if r["fpr_pct"] == "5"]
    for name, expected, bounds in (("peak", 50.91, (23, 9)), ("nrsw", 78.87, (26, 9))):
        close(round(median(100 * float(r[name + "_reduction_pp"]) / float(r["receiver_fnr_pct"]) for r in five), 2), expected)
        for family, count in zip(("primary", "released"), bounds):
            if sum(float(r[name + "_low95_pp"]) > 0 for r in five if r["family"] == family) != count:
                raise ValueError("Within-setting simultaneous interval counts differ")
    with (root / "research_results" / "detection_changes.csv").open(encoding="utf-8", newline="") as stream:
        seen = set()
        for change in csv.DictReader(stream):
            key = change["setting"], change["receiver"], int(change["roc_fpr_pct"])
            if key in seen or lookup[key]["family"] != "primary":
                raise ValueError("Unexpected detection-weight row")
            seen.add(key)
            close(float(change["recovered_pct"]) - float(change["lost_pct"]), lookup[key]["peak_reduction_pp"])
        if len(seen) != 84:
            raise ValueError("Expected 28 primary pairs at three targets")
    return len(lookup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent, help="Directory containing research_results/ and site/")
    print(f"Verified {verify(parser.parse_args().root)} comparisons for each addition, the ROC display and detection-weight changes.")
