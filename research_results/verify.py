"""Check published aggregate rates using the Python standard library."""

from collections import Counter
import csv
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
TARGETS = ("1", "5", "10")


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def detector_set(text):
    return frozenset(text.split(" + "))


def verify_peak():
    comparisons = rows("peak_substitution.csv")
    keys = {
        (row["evaluation_condition"], row["fusion_rule"], row["roc_fpr_target_pct"])
        for row in comparisons
    }
    assert len(comparisons) == len(keys) == 27
    assert all(float(row["peak_lower95_pp"]) > 0 for row in comparisons)
    assert all(float(row["peak_vs_weights_lower95_pp"]) > 0 for row in comparisons)
    reductions = [float(row["peak_only_reduction_pp"]) for row in comparisons]
    print(f"Peak-only reductions: {len(reductions)}/27, {min(reductions):.2f} to {max(reductions):.2f} percentage points")


def verify_partners():
    roc_rows = rows("partner_combination_roc_rates.csv")
    rates = {
        (row["evaluation"], detector_set(row["scores"]), row["roc_fpr_target_pct"]):
        float(row["miss_rate_pct"]) for row in roc_rows
    }
    assert len(rates) == len(roc_rows)
    comparisons = rows("paired_score_addition.csv")
    assert len(comparisons) == 2970
    mean = [row for row in comparisons if row["addition"] == "Equal-weight NRSW"]
    assert len(mean) == 990
    for target, expected_lower in zip(TARGETS, (263, 235, 228), strict=True):
        current = [row for row in mean if row["roc_fpr_target_pct"] == target]
        family_sizes = Counter(row["evaluation"] for row in current)
        assert sorted(family_sizes.values()) == [7, 7, 31, 31, 127, 127]
        keys, reductions = set(), []
        for row in current:
            evaluation = row["evaluation"]
            partners = detector_set(row["fixed_partner_scores"])
            key = (evaluation, partners, target)
            assert key not in keys
            keys.add(key)
            expanded = (evaluation, partners | {"NRSW"}, target)
            reduction = float(row["miss_rate_reduction_pp"])
            assert reduction > 0 and isclose(reduction, rates[key] - rates[expanded], abs_tol=1e-8)
            reductions.append(reduction)
        lower_above_zero = sum(float(row["simultaneous95_low_pp"]) > 0 for row in current)
        assert lower_above_zero == expected_lower
        print(
            f"{target}% ROC FPR: {len(current)}/330 decreases, "
            f"{min(reductions):.2f} to {max(reductions):.2f} percentage points, "
            f"{lower_above_zero} positive simultaneous intervals"
        )


if __name__ == "__main__":
    verify_peak()
    verify_partners()
