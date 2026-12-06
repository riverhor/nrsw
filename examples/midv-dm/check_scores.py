"""Compare refitted photograph scores and eleven unchanged detector additions to the published records."""
import argparse
import csv
import gzip
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_results"))
from roc_math import TARGETS, fit_curve, weights_for_groups
from rebuild import DETECTORS, standardize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, required=True, help="output from reproduce.py")
    parser.add_argument("--archives", type=Path, required=True, help="folder containing NRSW_paired_evidence.zip")
    args = parser.parse_args()
    families = {}
    with (gzip.open(Path(__file__).with_name("fits.json.gz"), "rt", encoding="utf8") as f,
          ZipFile(args.archives / "NRSW_paired_evidence.zip") as archive,
          ZipFile(ROOT / "research_results" / "peak_inputs.zip") as peaks):
        study = json.load(f)
        packet_count = records = 0
        max_error = dict(T=0., S=0.)
        for name, info in study.items():
            per_fit = []
            for spec in info["fits"]:
                fold, draw = spec["fold"], spec["draw"]
                key = f"MIDV-DM/{name}/{fold}_{draw}.npz"
                expected_ids = [f"{name}/{s}/0" for s in spec["cal"]]
                expected_ids += [f"{name}/{s}/{label}" for label in (0, 1) for s in spec["test"]]
                with (np.load(args.fits / name / f"scores-{fold}-{draw}.npz", allow_pickle=False) as raw,
                      np.load(BytesIO(archive.read("inputs/" + key)), allow_pickle=False) as ref,
                      np.load(BytesIO(peaks.read(key)), allow_pickle=False) as reference_peak):
                    np.testing.assert_array_equal(raw["ids"], expected_ids)
                    cal = raw["roles"] == "calibration"
                    np.testing.assert_array_equal(np.flatnonzero(cal), np.arange(len(spec["cal"])))
                    for arm, expected in (("T", np.r_[reference_peak["cal"], reference_peak["test"]]),
                                          ("S", np.r_[ref["cal"][:, -1], ref["test"][:, -1]])):
                        diff = np.max(np.abs(raw[arm] - expected))
                        max_error[arm] = max(max_error[arm], diff)
                        np.testing.assert_allclose(raw[arm], expected, rtol=1e-8, atol=1e-8, err_msg=key + " " + arm)
                    labels = ref["y"].astype(int)
                    weights, _ = weights_for_groups(labels, np.unique(ref["g"], return_inverse=True)[1])
                    row = []
                    for i, receiver in enumerate(ref["names"].tolist()):
                        r = standardize(ref["test"][:, i], ref["cal"][:, i])
                        for arm in ("T", "S"):
                            score = (r + standardize(raw[arm][~cal], raw[arm][cal])) / 2
                            curve = fit_curve(score, labels, weights)
                            row.append(100 * (1 - curve.sides(TARGETS / 100)[1]))
                    per_fit.append(row)
                    packet_count += 1
                    records += len(raw["S"])
                    names = ref["names"].tolist()
            families[name] = np.mean(per_fit, axis=0)
    average = np.mean(list(families.values()), axis=0).reshape(len(names), 2, len(TARGETS))
    with (ROOT / "research_results" / "paired_rates.csv").open(encoding="utf8", newline="") as f:
        rates = {(DETECTORS[row["detector"]], int(row["fpr_pct"])): row for row in csv.DictReader(f) if row["setting"] == "midv_dm"}
    for i, name in enumerate(names):
        for j, target in enumerate(TARGETS):
            r = rates[name, target]
            np.testing.assert_allclose(average[i, :, j], [float(r[col]) for col in ("receiver_peak_fnr_pct", "receiver_full_fnr_pct")],
                                       atol=1e-7, rtol=0)
    print(f"{packet_count} refits, {records} calibration and test scores per arm, {len(rates) * 2} paired FNRs.")
    print(f"Largest absolute score differences: T={max_error['T']:.3g}, S={max_error['S']:.3g}.")


if __name__ == "__main__":
    main()
