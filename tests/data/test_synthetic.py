"""Tests for er_sim.data.synthetic: synthetic hourly arrival-count generation."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from er_sim.data.synthetic import generate_hourly_arrivals
from er_sim.sim.arrivals import RateProfile


def test_generate_hourly_arrivals_has_one_row_per_hour() -> None:
    profile = RateProfile(
        base_rate_per_hour=5.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    df = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=48, rng=np.random.default_rng(0)
    )
    assert len(df) == 48
    assert list(df.columns) == ["timestamp", "count"]
    assert (df["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_generate_hourly_arrivals_counts_match_rate_within_tolerance() -> None:
    profile = RateProfile(
        base_rate_per_hour=10.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    df = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=2000, rng=np.random.default_rng(1)
    )
    assert df["count"].mean() == pytest.approx(10.0, rel=0.1)


def test_generate_hourly_arrivals_reflects_hourly_seasonality() -> None:
    hourly = tuple(5.0 if h == 8 else 1.0 for h in range(24))
    profile = RateProfile(
        base_rate_per_hour=10.0, hourly_multipliers=hourly, weekday_multipliers=(1.0,) * 7
    )
    df = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=24 * 50, rng=np.random.default_rng(2)
    )
    mean_by_hour = df.groupby(df["timestamp"].dt.hour)["count"].mean()
    assert mean_by_hour.loc[8] > 3 * mean_by_hour.drop(index=8).max()


def test_generate_hourly_arrivals_aligns_weekday_with_start_date() -> None:
    # 2024-01-01 is a Monday, so offset should be 0 and the profile's own
    # weekday-0 multiplier should apply starting at hour 0.
    weekday = tuple(5.0 if d == 0 else 1.0 for d in range(7))
    profile = RateProfile(
        base_rate_per_hour=10.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=weekday
    )
    df = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=24 * 7 * 20, rng=np.random.default_rng(3)
    )
    mean_by_weekday = df.groupby(df["timestamp"].dt.day_of_week)["count"].mean()
    assert mean_by_weekday.loc[0] > 3 * mean_by_weekday.drop(index=0).max()


def test_generate_hourly_arrivals_deterministic_with_seed() -> None:
    profile = RateProfile(
        base_rate_per_hour=5.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    first = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=48, rng=np.random.default_rng(7)
    )
    second = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=48, rng=np.random.default_rng(7)
    )
    assert (first["count"] == second["count"]).all()
