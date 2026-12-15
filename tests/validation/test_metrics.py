"""Tests for er_sim.validation.metrics: MAE, CRPS, and interval coverage."""

import numpy as np
import pytest

from er_sim.validation.metrics import crps_from_samples, interval_coverage, mae


def test_mae_is_absolute_difference() -> None:
    assert mae(10.0, 7.0) == pytest.approx(3.0)
    assert mae(7.0, 10.0) == pytest.approx(3.0)


def test_crps_is_zero_for_a_perfect_deterministic_forecast() -> None:
    samples = np.full(50, 5.0)
    assert crps_from_samples(samples, actual=5.0) == pytest.approx(0.0)


def test_crps_penalizes_distance_from_actual() -> None:
    samples = np.full(50, 5.0)
    close = crps_from_samples(samples, actual=5.5)
    far = crps_from_samples(samples, actual=10.0)
    assert 0.0 < close < far


def test_interval_coverage_true_when_actual_is_central() -> None:
    samples = np.arange(0.0, 101.0)
    assert interval_coverage(samples, actual=50.0, interval=0.9) is True


def test_interval_coverage_false_when_actual_is_far_outside() -> None:
    samples = np.arange(0.0, 101.0)
    assert interval_coverage(samples, actual=-1000.0, interval=0.9) is False


def test_interval_coverage_rejects_invalid_interval() -> None:
    with pytest.raises(ValueError, match="interval"):
        interval_coverage(np.array([1.0, 2.0, 3.0]), actual=2.0, interval=1.5)
