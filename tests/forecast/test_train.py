"""Tests for er_sim.forecast.train: the training entrypoint."""

import pytest

from er_sim.config import AppConfig
from er_sim.forecast.model import ArrivalForecaster
from er_sim.forecast.train import train_forecaster
from er_sim.sim.arrivals import RateProfile


def test_train_forecaster_returns_fitted_forecaster() -> None:
    forecaster = train_forecaster(AppConfig(), seed=0)
    assert isinstance(forecaster, ArrivalForecaster)
    assert isinstance(forecaster.to_rate_profile(), RateProfile)


def test_train_forecaster_deterministic_with_seed() -> None:
    first = train_forecaster(AppConfig(), seed=5).to_rate_profile()
    second = train_forecaster(AppConfig(), seed=5).to_rate_profile()

    assert first.base_rate_per_hour == pytest.approx(second.base_rate_per_hour)
    assert first.hourly_multipliers == pytest.approx(second.hourly_multipliers)
    assert first.weekday_multipliers == pytest.approx(second.weekday_multipliers)
