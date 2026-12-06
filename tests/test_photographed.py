"""The trained photograph score must depend only on its training and genuine calibration roles."""
from dataclasses import replace

import numpy as np
import pytest

from nrsw.photographed import fit_photographs, inner_assignment
from nrsw.schema import FeatureDataset


def test_photograph_fit_and_unseen_labels():
    rng = np.random.default_rng(602)
    roles = np.array(["anchor"] * 12 + ["bank"] * 9 + ["support"] * 9 + ["calibration"] * 8 + ["evaluation"] * 4)
    n, m, d = len(roles), 2, 4
    ids = np.array([str(i) for i in range(n)])
    labels = np.isin(roles, ["support"]).astype(int)
    labels[-2:] = 1
    local = rng.normal(size=(n, m, d))
    tags = np.zeros((n, m), bool)
    supports = np.flatnonzero(roles == "support")
    tags[supports, np.arange(len(supports)) % m] = True
    local[tags] += 2.
    frame = FeatureDataset(rng.normal(size=(n, 3)), local, rng.normal(size=(n, d)), np.ones(n, bool), labels,
                           roles, ids, ids, tags, {"layout_id": "example", "field_order": ["a", "b"],
                           "extractor": {"encoder": "synthetic"}}, pixel_features=rng.uniform(size=(n, m, 7)),
                           pixel_available=np.ones((n, m), bool))
    extra = {"ids": ids, "jpeg_features": local.copy(), "jpeg_eligible": np.ones(n, bool),
             "exterior_min": np.full(n, 192)}
    for family, width in (("colour", 5), ("clone", 8), ("noise", 20)):
        extra[family] = rng.normal(size=(n, m, width))
        extra[family + "_valid"] = np.ones((n, m), dtype=bool)
    original = fit_photographs(frame, extra)
    assert original["enrolled"] and original["peak_weight"] in (.25, .5, .75)
    reversed_labels = labels.copy()
    reversed_labels[roles == "evaluation"] = 1 - reversed_labels[roles == "evaluation"]
    relabelled = fit_photographs(replace(frame, labels=reversed_labels), extra)
    for name in ("S", "T"):
        np.testing.assert_array_equal(original[name], relabelled[name])
    nonenrolled = fit_photographs(frame, {**extra, "exterior_min": np.zeros(n, int)})
    assert not nonenrolled["enrolled"] and nonenrolled["peak_weight"] == 0
    np.testing.assert_array_equal(nonenrolled["S"], nonenrolled["branch_mean"])
    np.testing.assert_array_equal(nonenrolled["T"], nonenrolled["native_peak"])
    with pytest.raises(ValueError, match="identical document IDs"):
        fit_photographs(frame, {**extra, "ids": ids[::-1]})


def test_grouped_inner_assignment():
    role = np.array(["anchor"] * 6 + ["support"] * 3 + ["calibration"])
    groups = np.array(["x", "x", "y", "z", "w", "w", "p", "q", "r", "c"])
    folds = inner_assignment(role, groups)
    assert folds[0] == folds[1] and folds[4] == folds[5]
    assert folds[9] == -1 and set(folds[6:9]) == {0, 1, 2}
