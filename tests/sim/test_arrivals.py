"""Tests for er_sim.sim.arrivals: RateProfile and thinning-based sampling."""

import numpy as np
import pytest

from er_sim.sim.arrivals import RateProfile, generate_arrival_times


def test_rate_profile_rejects_wrong_hourly_length() -> None:
    with pytest.raises(ValueError, match="hourly_multipliers"):
        RateProfile(
            base_rate_per_hour=1.0, hourly_multipliers=(1.0,) * 23, weekday_multipliers=(1.0,) * 7
        )


def test_rate_profile_rejects_wrong_weekday_length() -> None:
    with pytest.raises(ValueError, match="weekday_multipliers"):
        RateProfile(
            base_rate_per_hour=1.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 6
        )


def test_rate_at_combines_base_hourly_and_weekday_multipliers() -> None:
    hourly = tuple(3.0 if h == 5 else 1.0 for h in range(24))
    weekday = tuple(2.0 if d == 2 else 1.0 for d in range(7))
    profile = RateProfile(
        base_rate_per_hour=2.0, hourly_multipliers=hourly, weekday_multipliers=weekday
    )

    assert profile.rate_at(5) == pytest.approx(2.0 * 3.0 * 1.0)
    # t=53 -> hour 5 of weekday (53 // 24) % 7 == 2
    assert profile.rate_at(53) == pytest.approx(2.0 * 3.0 * 2.0)


def test_max_rate_is_base_times_max_multipliers() -> None:
    hourly = tuple(float(h) for h in range(24))
    weekday = tuple(float(d) for d in range(7))
    profile = RateProfile(
        base_rate_per_hour=2.0, hourly_multipliers=hourly, weekday_multipliers=weekday
    )

    assert profile.max_rate() == pytest.approx(2.0 * 23.0 * 6.0)


def test_generate_arrival_times_empty_when_rate_is_zero() -> None:
    profile = RateProfile(
        base_rate_per_hour=0.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    rng = np.random.default_rng(0)
    assert generate_arrival_times(profile, horizon_hours=24.0, rng=rng) == []


def test_generate_arrival_times_are_sorted_and_within_horizon() -> None:
    profile = RateProfile(
        base_rate_per_hour=5.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    rng = np.random.default_rng(1)
    arrivals = generate_arrival_times(profile, horizon_hours=48.0, rng=rng)

    assert len(arrivals) > 0
    assert arrivals == sorted(arrivals)
    assert all(0.0 <= t < 48.0 for t in arrivals)


def test_generate_arrival_times_count_matches_rate_within_tolerance() -> None:
    profile = RateProfile(
        base_rate_per_hour=10.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    rng = np.random.default_rng(2)
    horizon = 200.0
    arrivals = generate_arrival_times(profile, horizon_hours=horizon, rng=rng)

    expected = 10.0 * horizon
    assert expected * 0.8 < len(arrivals) < expected * 1.2


def test_generate_arrival_times_deterministic_with_seed() -> None:
    profile = RateProfile(
        base_rate_per_hour=5.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )
    first = generate_arrival_times(profile, horizon_hours=48.0, rng=np.random.default_rng(7))
    second = generate_arrival_times(profile, horizon_hours=48.0, rng=np.random.default_rng(7))
    assert first == second
