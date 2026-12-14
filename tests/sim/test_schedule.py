"""Tests for er_sim.sim.schedule: StaffSchedule and the capacity-adjusting process."""

import pytest
import simpy

from er_sim.sim.resources import create_resources
from er_sim.sim.schedule import StaffSchedule, run_schedule


def test_staff_schedule_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="24 entries"):
        StaffSchedule(tuple([1] * 23))


def test_staff_schedule_constant_is_flat_across_hours() -> None:
    schedule = StaffSchedule.constant(5)
    for t in (0.0, 6.5, 23.9, 25.0, 48.0):
        assert schedule.staff_at(t) == 5


def test_staff_schedule_wraps_on_hour_of_day() -> None:
    counts = tuple(h for h in range(24))
    schedule = StaffSchedule(counts)
    assert schedule.staff_at(5.5) == 5
    assert schedule.staff_at(24 + 5.5) == 5  # same hour-of-day, next day


def test_from_multipliers_none_is_constant() -> None:
    schedule = StaffSchedule.from_multipliers(num_staff=7, multipliers=None)
    assert schedule.staff_at(0.0) == 7
    assert schedule.staff_at(12.0) == 7


def test_from_multipliers_scales_and_rounds() -> None:
    multipliers = tuple(0.5 if h == 0 else 1.0 for h in range(24))
    schedule = StaffSchedule.from_multipliers(num_staff=10, multipliers=multipliers)
    assert schedule.staff_at(0.0) == 5
    assert schedule.staff_at(1.0) == 10


def test_from_multipliers_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="24 entries"):
        StaffSchedule.from_multipliers(num_staff=10, multipliers=(1.0,) * 10)


def test_run_schedule_updates_resource_capacity_over_time() -> None:
    hourly_counts = tuple([2, 7] + [2] * 22)
    schedule = StaffSchedule(hourly_counts)

    env = simpy.Environment()
    resources = create_resources(env, num_bays=5, num_staff=1)
    resources.staff._capacity = schedule.staff_at(0.0)
    env.process(run_schedule(env, resources, schedule))

    env.run(until=0.5)
    assert resources.staff.capacity == 2

    env.run(until=1.5)
    assert resources.staff.capacity == 7

    env.run(until=2.5)
    assert resources.staff.capacity == 2
