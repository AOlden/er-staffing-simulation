"""SimPy resource pools: treatment bays and staff.

A patient's treatment requires holding both a bay and a staff member for the
service duration. Both are modeled as `simpy.PriorityResource` so a patient's
ESI level (see triage.py) determines queue order whenever bays or staff are
scarce.
"""

from dataclasses import dataclass

import simpy


@dataclass
class ERResources:
    bay: simpy.PriorityResource
    staff: simpy.PriorityResource


def create_resources(env: simpy.Environment, num_bays: int, num_staff: int) -> ERResources:
    """Build the bay and staff resource pools for one simulation run."""
    return ERResources(
        bay=simpy.PriorityResource(env, capacity=num_bays),
        staff=simpy.PriorityResource(env, capacity=num_staff),
    )
