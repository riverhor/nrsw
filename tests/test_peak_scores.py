import json
from dataclasses import replace

import numpy as np
import pytest

import nrsw
from nrsw.cli import main
from nrsw.reporting import trace
from nrsw.schema import ARRAY_NAMES
from _fixtures import example_data


@pytest.mark.parametrize("estimator", ["spectral", "diagonal"])
def test_peak_matches_the_positive_contrast_in_the_genuine_metric(estimator):
    rng = np.random.default_rng(1608)
    normal = rng.normal(size=(11, 3, 4))
    forged = rng.normal(size=(3, 3, 4))
    tags = np.array([[True, False, False], [True, True, False], [False, True, True]])
    forged[tags] += [3.5, -2.5, .25, 1.]
    query = rng.normal(size=(3, 3, 4))
    means = np.mean(normal, axis=0)
    genuine_covariances = [np.cov(normal[:, j], rowvar=False) for j in range(3)]
    genuine = np.zeros((4, 4))
    altered = np.zeros_like(genuine)
    for i, tagged in enumerate(tags):
        for j in np.flatnonzero(tagged):
            delta = forged[i, j] - means[j]
            weight = 1 / (len(forged) * sum(tagged))
            genuine += weight * genuine_covariances[j]
            altered += weight * np.outer(delta, delta)
    kappa = 1 + 1 / len(normal)
    tau = np.trace(genuine) / 4
    if estimator == "diagonal":
        altered = np.diag(np.diag(altered))
        genuine = np.diag(np.diag(genuine))
    metric_eigenvalues, basis = np.linalg.eigh(kappa * genuine + tau * np.eye(4))
    inverse_root = (basis / np.sqrt(metric_eigenvalues)) @ basis.T
    contrast = inverse_root @ (altered - kappa * genuine) @ inverse_root
    modes, directions = np.linalg.eigh(contrast)
    positive_part = (directions * modes.clip(min=0)) @ directions.T
    w = inverse_root @ positive_part @ inverse_root
    target = np.empty((len(query), 3))
    for i, fields in enumerate(query):
        for j, field in enumerate(fields):
            r = field - means[j]
            denom = np.trace(w @ (kappa * genuine_covariances[j] + tau * np.eye(4)))
            target[i, j] = r @ w @ r / denom
    fitted = nrsw.fit_peak(normal, forged, tags, estimator=estimator)
    np.testing.assert_allclose(fitted.evaluate(query)["energy"], target, rtol=1e-12)
    np.testing.assert_allclose(nrsw.score_peak(fitted, query), target.max(axis=1), rtol=1e-12)


@pytest.mark.parametrize("estimator", ["spectral", "diagonal"])
def test_peak_preserves_strength_shared_across_fields_and_masks_missing_rows(estimator):
    rng = np.random.default_rng(32)
    normal = rng.normal(size=(20, 3, 4))
    forged = normal[:5] + [9., 8., -9., 7.]
    tags = np.tile([True, True, False], (len(forged), 1))
    model = nrsw.fit_peak(normal, forged, tags, estimator=estimator)
    shift = np.array([1., 1., -1., 1.])
    # All fields have the same deviation, so subtracting a per-query mean
    # would erase it. Scaling this shift changes energy quadratically.
    query = np.stack([model.means + shift, model.means + 3 * shift, model.means])
    query[-1, 0] = np.nan
    peaks = nrsw.score_peak(model, query, complete=np.array([True, True, False]))
    assert peaks[0] > 0
    np.testing.assert_allclose(peaks[1], 9 * peaks[0], rtol=1e-12)
    assert peaks[-1] == 0
    if estimator == "spectral":
        weights = model.evaluate(query[:2])["alpha"]
        np.testing.assert_allclose(weights[0], weights[1])


def test_zero_signal_and_singleton_and_constant_calibration_components():
    normal = np.zeros((4, 2, 3))
    forged = np.ones((2, 2, 3))
    tags = np.eye(2, dtype=bool)
    for name in ("spectral", "diagonal"):
        model = nrsw.fit_peak(normal, forged, tags, estimator=name)
        np.testing.assert_array_equal(nrsw.score_peak(model, forged), [0., 0.])
        assert nrsw.score_peak(model, forged, complete=np.zeros(2, bool)).tolist() == [0., 0.]
    cal = np.array([[0., 2., .1], [2., 4., .1], [4., 6., .1]])
    query = np.array([[4., 4., 900.], [0., 8., -100.]])
    expected = ((query[:, 0] - 2) + (query[:, 1] - 4)) / np.sqrt(8 / 3) / 3
    np.testing.assert_allclose(nrsw.combine_scores(cal, query), expected)
    np.testing.assert_array_equal(nrsw.combine_scores(cal[:, :1], query[:, :1]), query[:, 0])


def test_peak_cli_and_serving_trace_return_the_same_raw_peak(tmp_path):
    train, cal, test = example_data()
    joined = replace(train, **{key: np.concatenate([getattr(rows, key) for rows in (train, cal, test)])
                               for key in ARRAY_NAMES},
                     pixel_features=None, pixel_available=None, field_available=None)
    path = tmp_path / "features.npz"
    nrsw.save_feature_dataset(joined, path)
    for name in ("spectral", "diagonal"):
        out = tmp_path / f"{name}.json"
        assert main(["peak", "--features", str(path), "--estimator", name, "--output", str(out)]) == 0
        rows = json.loads(out.read_bytes())
        assert rows["genuine_references"] == 24
        assert rows["tagged_forgeries"] == 15
        assert len(rows["rows"]) == len(cal) + len(test)
        assert rows["rows"][len(cal) + 4]["complete"] is False
        assert rows["rows"][len(cal) + 4]["peak"] == 0
    details = trace(nrsw.fit(train), test, None)
    reported = json.loads((tmp_path / "spectral.json").read_bytes())["rows"][len(cal):]
    assert [row["id"] for row in details["examples"]] == [row["id"] for row in reported]
    np.testing.assert_allclose([row["spectral_peak"] for row in details["examples"]],
                               [row["peak"] for row in reported], rtol=1e-12)


def test_combine_cli_keeps_original_ids_and_calibration_units(tmp_path):
    cal = np.array([[0., 2.], [2., 6.]])
    scores = np.array([[1., 8.], [3., 2.]])
    packet = tmp_path / "paired.npz"
    output = tmp_path / "combined.json"
    np.savez(packet, calibration=cal, scores=scores, ids=["sample-B", "sample-A"])
    assert main(["combine", "--scores", str(packet), "--output", str(output)]) == 0
    result = json.loads(output.read_bytes())
    assert result["ids"] == ["sample-B", "sample-A"]
    np.testing.assert_allclose(result["scores"], [1., .5])


def test_trace_records_the_rule_that_produced_each_export():
    train, _, test = example_data()
    model = nrsw.fit(train)
    default = trace(model, test, None)
    assert default["score_rule"] == "mean"
    assert default == trace(model, test, None, score_rule="mean")
    maximum = trace(model, test, None, score_rule="maximum")
    assert maximum["score_rule"] == "maximum"
    assert [r["spectral_peak"] for r in default["examples"]] == [r["spectral_peak"] for r in maximum["examples"]]
    assert any(a["score"] != b["score"] for a, b in zip(default["examples"], maximum["examples"], strict=True))
