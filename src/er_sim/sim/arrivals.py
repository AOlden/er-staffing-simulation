"""Non-homogeneous Poisson arrival process for the ER simulator.

Patient arrival rates vary by hour-of-day and weekday, so a plain homogeneous
Poisson process would understate peak-hour congestion. Arrivals are generated
by thinning (Lewis-Shedler): draw candidate times from the fastest homogeneous
Poisson process that dominates the true rate everywhere, then keep each
candidate with probability `rate(t) / max_rate`.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RateProfile:
    """Arrival rate (patients/hour) as a function of simulation time.

    `hourly_multipliers[h]` scales the base rate during hour-of-day `h`
    (0-23); `weekday_multipliers[d]` scales it on weekday `d` (0=Monday ...
    6=Sunday). Simulation time 0.0 is treated as hour 0 of weekday 0.
    """

    base_rate_per_hour: float
    hourly_multipliers: tuple[float, ...]
    weekday_multipliers: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.hourly_multipliers) != 24:
            raise ValueError("hourly_multipliers must have exactly 24 entries")
        if len(self.weekday_multipliers) != 7:
            raise ValueError("weekday_multipliers must have exactly 7 entries")

    def rate_at(self, t_hours: float) -> float:
        """Instantaneous arrival rate (patients/hour) at simulation time `t_hours`."""
        hour = int(t_hours % 24)
        weekday = int((t_hours // 24) % 7)
        hourly = self.hourly_multipliers[hour]
        weekly = self.weekday_multipliers[weekday]
        return self.base_rate_per_hour * hourly * weekly

    def max_rate(self) -> float:
        """Upper bound on `rate_at` over all time; the thinning envelope rate."""
        return (
            self.base_rate_per_hour * max(self.hourly_multipliers) * max(self.weekday_multipliers)
        )


def generate_arrival_times(
    profile: RateProfile, horizon_hours: float, rng: np.random.Generator
) -> list[float]:
    """Sample arrival times in `[0, horizon_hours)` via thinning."""
    lam_max = profile.max_rate()
    if lam_max <= 0:
        return []
    arrivals: list[float] = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t >= horizon_hours:
            break
        if rng.random() < profile.rate_at(t) / lam_max:
            arrivals.append(t)
    return arrivals
