"""Tests for er_sim.optimize.search_space: staffing-policy search space."""

import optuna
import pytest

from er_sim.config import SimConfig
from er_sim.optimize.search_space import (
    SHIFT_NAMES,
    StaffingPolicy,
    policy_to_sim_config,
    suggest_policy,
)


def test_suggest_policy_stays_within_configured_ranges() -> None:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()

    policy = suggest_policy(trial, num_bays_range=(5, 10), staff_per_shift_range=(2, 4))

    assert 5 <= policy.num_bays <= 10
    assert set(policy.staff_by_shift) == set(SHIFT_NAMES)
    assert all(2 <= count <= 4 for count in policy.staff_by_shift.values())


def test_policy_to_sim_config_sets_num_bays_and_peak_staff() -> None:
    policy = StaffingPolicy(num_bays=7, staff_by_shift={"day": 10, "evening": 6, "night": 4})
    base_sim = SimConfig()

    updated = policy_to_sim_config(policy, base_sim)

    assert updated.num_bays == 7
    assert updated.num_staff == 10  # peak shift (day)
    assert updated.staff_schedule_multipliers is not None
    assert len(updated.staff_schedule_multipliers) == 24
    assert updated.staff_schedule_multipliers[8] == pytest.approx(1.0)  # a day hour
    assert updated.staff_schedule_multipliers[16] == pytest.approx(0.6)  # an evening hour
    assert updated.staff_schedule_multipliers[2] == pytest.approx(0.4)  # a night hour


def test_policy_to_sim_config_preserves_other_sim_fields() -> None:
    policy = StaffingPolicy(num_bays=7, staff_by_shift={"day": 5, "evening": 5, "night": 5})
    base_sim = SimConfig(horizon_hours=48.0)

    updated = policy_to_sim_config(policy, base_sim)

    assert updated.horizon_hours == 48.0
