"""Tests for er_sim.forecast.model: ArrivalForecaster.

The real correctness check is `test_fit_predict_recovers_known_hourly_pattern`
-- it drives the forecaster against synthetic data with a known seasonal
peak and checks the fitted model's `to_rate_profile()` recovers that peak,
the same way SBC checks `inference/`'s correctness rather than just its shape.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from er_sim.data.synthetic import generate_hourly_arrivals
from er_sim.forecast.model import ArrivalForecaster
from er_sim.sim.arrivals import RateProfile

_PEAK_HOUR = 8
_PEAK_WEEKDAY = 5  # Saturday


def _known_pattern_arrivals(num_hours: int, seed: int) -> pd.DataFrame:
    hourly = tuple(5.0 if h == _PEAK_HOUR else 1.0 for h in range(24))
    weekday = tuple(3.0 if d == _PEAK_WEEKDAY else 1.0 for d in range(7))
    profile = RateProfile(
        base_rate_per_hour=10.0, hourly_multipliers=hourly, weekday_multipliers=weekday
    )
    return generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=num_hours, rng=np.random.default_rng(seed)
    )


def test_predict_raises_before_fit() -> None:
    forecaster = ArrivalForecaster()
    with pytest.raises(RuntimeError, match="before fit"):
        forecaster.predict(pd.Series(pd.to_datetime(["2024-01-01"])))


def test_to_rate_profile_raises_before_fit() -> None:
    forecaster = ArrivalForecaster()
    with pytest.raises(RuntimeError, match="before fit"):
        forecaster.to_rate_profile()


def test_fit_returns_self_for_chaining() -> None:
    arrivals = _known_pattern_arrivals(num_hours=24 * 14, seed=1)
    forecaster = ArrivalForecaster()
    assert forecaster.fit(arrivals) is forecaster


def test_fit_predict_recovers_known_hourly_pattern() -> None:
    arrivals = _known_pattern_arrivals(num_hours=24 * 7 * 26, seed=0)
    forecaster = ArrivalForecaster(random_state=0).fit(arrivals)

    rate_profile = forecaster.to_rate_profile()
    assert isinstance(rate_profile, RateProfile)

    peak_hour = max(range(24), key=lambda h: rate_profile.hourly_multipliers[h])
    assert peak_hour == _PEAK_HOUR

    peak_weekday = max(range(7), key=lambda d: rate_profile.weekday_multipliers[d])
    assert peak_weekday == _PEAK_WEEKDAY
