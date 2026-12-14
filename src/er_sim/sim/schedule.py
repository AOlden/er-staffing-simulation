"""Staff shift schedule: a SimPy process that adjusts staff capacity over time.

Staffing levels vary by hour-of-day (e.g. fewer nurses overnight), so the
`ERResources.staff` pool's capacity is scaled on an hourly cadence rather than
held fixed for the whole run. SimPy's `Resource.capacity` is a read-only
property backed by `_capacity`, and even mutating `_capacity` doesn't wake any
process already queued on it -- so after raising capacity this module also
calls the resource's `_trigger_put`. Both are undocumented but standard SimPy
workarounds for dynamic resource capacity (there is no public API for it).
"""

from collections.abc import Generator

import simpy

from er_sim.sim.resources import ERResources


class StaffSchedule:
    """Maps hour-of-day (0-23) to on-duty staff headcount."""

    def __init__(self, hourly_staff_counts: tuple[int, ...]) -> None:
        if len(hourly_staff_counts) != 24:
            raise ValueError("hourly_staff_counts must have exactly 24 entries")
        self.hourly_staff_counts = hourly_staff_counts

    def staff_at(self, t_hours: float) -> int:
        """On-duty headcount at simulation time `t_hours`."""
        hour = int(t_hours % 24)
        return self.hourly_staff_counts[hour]

    @classmethod
    def constant(cls, num_staff: int) -> StaffSchedule:
        """A schedule with the same headcount at every hour (no shift variation)."""
        return cls(tuple([num_staff] * 24))

    @classmethod
    def from_multipliers(
        cls, num_staff: int, multipliers: tuple[float, ...] | None
    ) -> StaffSchedule:
        """Scale `num_staff` by hour-of-day multipliers; `None` means constant."""
        if multipliers is None:
            return cls.constant(num_staff)
        if len(multipliers) != 24:
            raise ValueError("multipliers must have exactly 24 entries")
        return cls(tuple(max(0, round(num_staff * m)) for m in multipliers))


def run_schedule(
    env: simpy.Environment, resources: ERResources, schedule: StaffSchedule
) -> Generator[simpy.Event]:
    """Process: re-check and apply the staff schedule once per simulated hour."""
    while True:
        target = schedule.staff_at(env.now)
        if target != resources.staff.capacity:
            resources.staff._capacity = target
            resources.staff._trigger_put(None)
        yield env.timeout(1.0)
