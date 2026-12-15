"""Synthetic hourly arrival counts, standing in for NHAMCS data until Phase 3.

Generates a calendar of hourly patient-arrival counts with a known seasonal
pattern -- the same hour-of-day/weekday shape `sim.arrivals.RateProfile`
already models -- plus Poisson noise, so `forecast/` has something concrete
to train and validate against (recovering a known pattern) before real data
exists.
"""

from datetime import datetime

import numpy as np
import pandas as pd

from er_sim.sim.arrivals import RateProfile


def generate_hourly_arrivals(
    rate_profile: RateProfile,
    start: datetime,
    num_hours: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Hourly synthetic arrival counts over `[start, start + num_hours)`.

    Each hour's count is Poisson-distributed with mean `rate_profile.rate_at(t)`,
    where `t` is hours elapsed since the Monday-midnight of `start`'s week --
    matching `RateProfile.rate_at`'s own convention that simulation time 0.0
    is hour 0 of weekday 0 (Monday), so the generated timestamps' actual
    hour-of-day and weekday line up with the multipliers that produced them.
    """
    timestamps = pd.date_range(start=start, periods=num_hours, freq="h")
    offset = start.weekday() * 24 + start.hour
    t_hours = np.arange(num_hours, dtype=float) + offset
    rates = np.array([rate_profile.rate_at(t) for t in t_hours])
    counts = rng.poisson(rates)
    return pd.DataFrame({"timestamp": timestamps, "count": counts})
