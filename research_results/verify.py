"""Verify the published tables and the four interactive ROC arms using the standard library."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    "crossverify_subset": 10, "crossverify_a": 10, "crossverify_b": 10, "idspace_svk": 10,
    "idnet": 11, "certificates": 11, "fantasyid": 11, "midv_dm": 11,
}
ARMS = {"receiver": "receiver_fnr_pct", "nrsw": "nrsw_alone_fnr_pct",
        "plus_peak": "receiver_peak_fnr_pct", "plus_nrsw": "receiver_full_fnr_pct"}


def close(observed, expected):
    if not isclose(float(observed), float(expected), rel_tol=0, abs_tol=2e-6):
        raise ValueError(f"Expected {expected}, found {observed}")


def read_csv(root, name):
    with (root / "research_results" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(root):
    rows = read_csv(root, "paired_rates.csv")
    lookup = {(r["setting"], r["detector"], int(r["fpr_pct"])): r for r in rows}
    script = (root / "site" / "study-data.js").read_text(encoding="utf-8")
    settings = json.loads(script.removeprefix("window.NRSW_STUDY = ").removesuffix(";\n"))["settings"]
    if {s["id"]: len(s["detectors"]) for s in settings} != PAIRS or len(rows) != len(lookup) or len(rows) != 252:
        raise ValueError("Incomplete or duplicated study setting, detector or FPR")
    for setting in settings:
        s = setting["id"]
        for detector, display in setting["detectors"].items():
            if set(display["roc"]) != ARMS.keys() or set(display["rates"]) != {"1", "5", "10"}:
                raise ValueError("Missing ROC arm or target")
            for target in (1, 5, 10):
                r = lookup[s, detector, target]
                for column, value in display["rates"][str(target)].items():
                    close(r[column], value)
                for arm, column in ARMS.items():
                    curve = display["roc"][arm]
                    if not 0 <= curve["auroc"] <= 1:
                        raise ValueError("Invalid AUROC")
                    vertices = curve["vertices"]
                    if vertices[0] != [0, 0] or vertices[-1] != [100, 100]:
                        raise ValueError("Invalid ROC endpoints")
                    if any(b[0] < a[0] or b[1] < a[1] for a, b in zip(vertices, vertices[1:])):
                        raise ValueError("Nonmonotone ROC")
                    close(100 - max(y for x, y in vertices if x == target), r[column])
                for prefix, after in (("peak", "receiver_peak_fnr_pct"), ("nrsw", "receiver_full_fnr_pct")):
                    close(float(r["receiver_fnr_pct"]) - float(r[after]), r[prefix + "_reduction_pp"])
                better = min(float(r["receiver_fnr_pct"]), float(r["nrsw_alone_fnr_pct"]))
                close(better - float(r["receiver_full_fnr_pct"]), r["better_reduction_pp"])
                for prefix in ("peak", "nrsw", "better"):
                    lo, val, hi = (float(r[prefix + suffix]) for suffix in ("_low95_pp", "_reduction_pp", "_high95_pp"))
                    if lo > val + 1e-7 or val > hi + 1e-7:
                        raise ValueError("Estimate falls outside the reported interval")
                if not 0 < float(r["better_p_adjusted"]) <= 1:
                    raise ValueError("Invalid adjusted p")
    for target, peak in ((1, 81), (5, 83), (10, 84)):
        selected = [r for r in rows if int(r["fpr_pct"]) == target]
        for arm, expected in (("peak", peak), ("nrsw", 84)):
            if sum(float(r[arm + "_reduction_pp"]) > 1e-8 for r in selected) != expected:
                raise ValueError(f"Unexpected improvement count for {arm} at {target}%")
    selected = [r for r in rows if r["fpr_pct"] == "5"]
    for prefix, expected in (("peak", 58.60), ("nrsw", 76.27)):
        value = median(100 * float(r[prefix + "_reduction_pp"]) / float(r["receiver_fnr_pct"]) for r in selected)
        close(round(value, 2), expected)
    inference = Counter("combo" if float(r["better_low95_pp"]) > 0 else
                        "single" if float(r["better_high95_pp"]) < 0 else "unresolved" for r in selected)
    if inference != {"combo": 5, "single": 19, "unresolved": 60}:
        raise ValueError("Better-constituent simultaneous results differ")
    changes = read_csv(root, "detection_changes.csv")
    seen = set()
    for c in changes:
        key = c["setting"], c["receiver"], int(c["roc_fpr_pct"])
        effect = (key, c["addition"])
        if effect in seen:
            raise ValueError("Duplicate detection-weight change")
        close(float(c["recovered_pct"]) - float(c["lost_pct"]), c["net_gain_pp"])
        close(c["net_gain_pp"], lookup[key][c["addition"] + "_reduction_pp"])
        seen.add(effect)
    if len(seen) != 504:
        raise ValueError("Incomplete detection-weight changes")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(f"Verified {verify(parser.parse_args().root)} operating points per arm, paired intervals and detection changes.")
