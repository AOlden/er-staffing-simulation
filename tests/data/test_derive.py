"""Tests for er_sim.data.derive: NHAMCS visits -> RateProfile shape / ESI stats / wait times.

A small hand-built frame (4 visits) with known weights, hours, weekdays, and
ESI levels makes every output hand-computable, which is the real check here
-- not just that the functions run.
"""

import pandas as pd
import pytest

from er_sim.data.derive import derive_esi_probabilities, derive_rate_profile, derive_wait_time_stats
from er_sim.inference.simulator_adapter import SUMMARY_STAT_KEYS
from er_sim.sim.arrivals import RateProfile


@pytest.fixture
def visits() -> pd.DataFrame:
    # VDAYR 2=Mon -> dow 0; VDAYR 7=Sat -> dow 5.
    return pd.DataFrame(
        {
            "ARRTIME": [800, 800, 2000, 2000],
            "VDAYR": [2, 2, 7, 7],
            "WAITTIME": [30, 50, 10, 200],
            "IMMEDR": [2, 3, 1, 5],
            "PATWT": [100.0, 300.0, 50.0, 150.0],
        }
    )


def test_derive_rate_profile_shape_matches_hand_computed_multipliers(visits: pd.DataFrame) -> None:
    profile = derive_rate_profile(visits, base_rate_per_hour=5.0)

    assert isinstance(profile, RateProfile)
    assert profile.base_rate_per_hour == 5.0  # not derived from PATWT -- caller-supplied

    # hour totals: 400 @ h8, 200 @ h20, 0 elsewhere -> mean 600/24=25
    assert profile.hourly_multipliers[8] == pytest.approx(400 / 25)
    assert profile.hourly_multipliers[20] == pytest.approx(200 / 25)
    assert profile.hourly_multipliers[0] == pytest.approx(0.0)

    # weekday totals: 400 @ dow0 (Mon), 200 @ dow5 (Sat), 0 elsewhere -> mean 600/7
    assert profile.weekday_multipliers[0] == pytest.approx(400 / (600 / 7))
    assert profile.weekday_multipliers[5] == pytest.approx(200 / (600 / 7))
    assert profile.weekday_multipliers[1] == pytest.approx(0.0)


def test_derive_esi_probabilities_are_patwt_weighted_and_sum_to_one(visits: pd.DataFrame) -> None:
    probabilities = derive_esi_probabilities(visits)

    assert len(probabilities) == 5
    assert sum(probabilities) == pytest.approx(1.0)
    # weight by ESI: 1->50, 2->100, 3->300, 4->0, 5->150; total 600
    assert probabilities == pytest.approx((50 / 600, 100 / 600, 300 / 600, 0.0, 150 / 600))


def test_derive_wait_time_stats_are_patwt_weighted_by_esi_and_converted_to_hours(
    visits: pd.DataFrame,
) -> None:
    stats = derive_wait_time_stats(visits)

    assert set(stats) == set(SUMMARY_STAT_KEYS)
    # NHAMCS's WAITTIME is in minutes; sim/'s own wait times are in hours
    # (service.py's service-time distributions are parameterized in log-hours), so
    # derive_wait_time_stats converts -- every expected value here is /60 of the
    # raw WAITTIME fixture values.
    expected_mean_wait = (30 * 100 + 50 * 300 + 10 * 50 + 200 * 150) / 600 / 60
    assert stats["mean_wait_time"] == pytest.approx(expected_mean_wait)
    assert stats["mean_wait_esi_1"] == pytest.approx(10.0 / 60)
    assert stats["mean_wait_esi_2"] == pytest.approx(30.0 / 60)
    assert stats["mean_wait_esi_3"] == pytest.approx(50.0 / 60)
    assert stats["mean_wait_esi_4"] == pytest.approx(0.0)  # no ESI-4 visits in the fixture
    assert stats["mean_wait_esi_5"] == pytest.approx(200.0 / 60)
