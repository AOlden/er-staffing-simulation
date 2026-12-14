"""Tests for er_sim.sim.resources: bay and staff resource pools."""

import simpy

from er_sim.sim.resources import create_resources


def test_create_resources_sets_requested_capacities() -> None:
    env = simpy.Environment()
    resources = create_resources(env, num_bays=3, num_staff=2)

    assert resources.bay.capacity == 3
    assert resources.staff.capacity == 2


def test_create_resources_builds_priority_resources() -> None:
    env = simpy.Environment()
    resources = create_resources(env, num_bays=1, num_staff=1)

    assert isinstance(resources.bay, simpy.PriorityResource)
    assert isinstance(resources.staff, simpy.PriorityResource)
