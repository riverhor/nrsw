"""Regression tests for native field evidence and the held-out calibration rule."""
import numpy as np
import pytest

from nrsw.measurements import (calibrate_measurement_scores, enroll_measurements,
                               extract_field_measurements, rank_measurements,
                               robust_scale, select_peak_weight)


def test_enrollment_uses_every_training_image():
    assert enroll_measurements([192, 250, 192])
    assert not enroll_measurements([192, 191, 500])
    with pytest.raises(ValueError):
        enroll_measurements([])


def test_rank_reference_ties_missing_values_and_training_roles():
    values = np.repeat(np.array([0., 1., 1., 9., np.nan])[:, None, None], 5, axis=2)
    observed = np.array([True, True, True, True, False])[:, None]
    genuine = np.array([True, True, True, False, False])
    ranked, available = rank_measurements({'colour': values}, {'colour': observed}, genuine)
    # One observation lies below 1 and two are tied. The midrank is 2.5/4.
    np.testing.assert_allclose(ranked[[1, 2], 0, :], .31863936396437514 * np.sqrt(2 / 5))
    np.testing.assert_allclose(ranked[3, 0, :], 1.150349380376008 * np.sqrt(2 / 5))
    np.testing.assert_array_equal(ranked[4], 0.)
    np.testing.assert_array_equal(available, observed)
    observed[:3] = False
    ranked, available = rank_measurements({'colour': values}, {'colour': observed}, genuine)
    assert not np.any(available) and not np.any(ranked)


def test_constant_or_sparse_genuine_calibration():
    assert robust_scale([5., 5.], np.array([4., 5., 6.])).tolist() == pytest.approx([-.9674215661, 0., .9674215661])
    mostly_ties = np.r_[0., np.repeat(5., 29)]
    assert robust_scale(mostly_ties, np.array([6.]))[0] == pytest.approx(1. / mostly_ties.std())


def test_separate_jpeg_peak_requires_four_eligible_calibration_images():
    native = np.arange(7, dtype=float)
    branch = native + 3
    jpeg = np.r_[0., 1., 2., 3., 4., 100., -100.]
    cal = np.array([True] * 5 + [False, False])
    eligible = np.array([True, True, True, False, False, True, True])
    s, t = calibrate_measurement_scores(branch, native, jpeg, eligible, cal, .25)
    baseline = robust_scale(native[cal], native)
    np.testing.assert_allclose(t, baseline)
    eligible[3] = True
    s, t = calibrate_measurement_scores(branch, native, jpeg, eligible, cal, .25)
    np.testing.assert_allclose(t[:5], baseline[:5])
    np.testing.assert_allclose(t[6], baseline[6])
    assert t[5] > baseline[5]
    np.testing.assert_allclose(s, .75 * robust_scale(branch[cal], branch) + .25 * t)
    s, t = calibrate_measurement_scores(branch, native, jpeg, eligible, cal, .25, enrolled=False)
    np.testing.assert_array_equal(s, branch)
    np.testing.assert_array_equal(t, native)


def test_weight_selection_tie_uses_first_fixed_candidate():
    scores = np.arange(5.)
    fold = ([0, 0, 0, 1, 1], scores, scores + 2)
    assert select_peak_weight([fold] * 3) == .5
    with pytest.raises(ValueError, match='three'):
        select_peak_weight([fold])


@pytest.mark.vision
def test_single_flat_image_has_no_compression_support():
    pytest.importorskip('cv2')
    pytest.importorskip('scipy')
    rgb = np.full((128, 160, 3), 128, dtype=np.uint8)
    corners = np.float32([[40, 32], [119, 32], [119, 95], [40, 95]])
    data = extract_field_measurements(rgb, corners, (80, 64), [[5, 5, 30, 20], [32, 5, 60, 20]])
    assert not data.jpeg_eligible
    assert data.residual_rgb.shape == (64, 80, 3) and not np.any(data.residual_rgb)
    assert {name: values.shape for name, values in data.values.items()} == {
        'colour': (2, 5), 'clone': (2, 8), 'noise': (2, 20)}
    assert all(np.isfinite(x).all() for x in data.values.values())
