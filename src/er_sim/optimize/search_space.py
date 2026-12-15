"""Staffing-policy search space: what Optuna is allowed to vary.

A "policy" is the handful of staffing knobs the research plan calls out --
bay count and staff count per shift -- translated into the `SimConfig`
fields `sim/` actually reads (`num_bays`, `num_staff`,
`staff_schedule_multipliers`) by `policy_to_sim_config`. Kept narrow and
explicit (not "every SimConfig field") so the search space matches "staffing
levels," not an arbitrary simulator-tuning search.
"""

from dataclasses import dataclass

import optuna

from er_sim.config import SimConfig

# Three 8-hour shifts covering the day, matching typical ED staffing practice.
SHIFTS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("day", (7, 8, 9, 10, 11, 12, 13, 14)),
    ("evening", (15, 16, 17, 18, 19, 20, 21, 22)),
    ("night", (23, 0, 1, 2, 3, 4, 5, 6)),
)
SHIFT_NAMES: tuple[str, ...] = tuple(name for name, _ in SHIFTS)


@dataclass(frozen=True)
class StaffingPolicy:
    num_bays: int
    staff_by_shift: dict[str, int]


def suggest_policy(
    trial: optuna.Trial,
    num_bays_range: tuple[int, int],
    staff_per_shift_range: tuple[int, int],
) -> StaffingPolicy:
    """Sample one staffing policy from Optuna's suggested ranges for `trial`."""
    num_bays = trial.suggest_int("num_bays", *num_bays_range)
    staff_by_shift = {
        shift_name: trial.suggest_int(f"staff_{shift_name}", *staff_per_shift_range)
        for shift_name in SHIFT_NAMES
    }
    return StaffingPolicy(num_bays=num_bays, staff_by_shift=staff_by_shift)


def policy_to_sim_config(policy: StaffingPolicy, base_sim: SimConfig) -> SimConfig:
    """A copy of `base_sim` with `num_bays`/`num_staff`/`staff_schedule_multipliers` set from
    `policy`.

    `num_staff` becomes the policy's peak shift headcount (the resource pool
    size `sim.schedule.StaffSchedule` scales down from via multipliers
    `<= 1`); every other shift's multiplier is its own headcount relative to
    that peak.
    """
    peak_staff = max(policy.staff_by_shift.values())
    multipliers = [0.0] * 24
    for shift_name, hours in SHIFTS:
        shift_multiplier = policy.staff_by_shift[shift_name] / peak_staff
        for hour in hours:
            multipliers[hour] = shift_multiplier

    return base_sim.model_copy(
        update={
            "num_bays": policy.num_bays,
            "num_staff": peak_staff,
            "staff_schedule_multipliers": tuple(multipliers),
        }
    )
