"""Derive forecaster/inference inputs from cleaned NHAMCS ED visits.

Two outputs, matching the implementation plan: (a) an hour-of-day x
day-of-week relative-rate *shape* consumable as a `sim.arrivals.RateProfile`
override, and (b) weighted mean wait times by ESI level in the same shape
`inference.simulator_adapter`'s real `x_obs` would take. NHAMCS has no
date-level granularity to train a timestamped forecaster on (see
`docs/nhamcs_notes.md`), so (a) is a direct shape override rather than
additional training rows for `forecast.model.ArrivalForecaster`.

Every aggregate here is `PATWT`-weighted, since NHAMCS is a weighted sample
survey, not a census -- an unweighted mean would be biased toward whichever
EDs happened to be oversampled.
"""

import numpy as np
import pandas as pd

from er_sim.inference.simulator_adapter import SUMMARY_STAT_KEYS
from er_sim.sim.arrivals import RateProfile


def derive_rate_profile(visits: pd.DataFrame, base_rate_per_hour: float) -> RateProfile:
    """A `RateProfile` whose hourly/weekday *shape* reflects real NHAMCS arrival timing.

    `base_rate_per_hour` is deliberately a parameter, not derived from
    `PATWT`: NHAMCS's weights sum to a *national* estimate (~155M visits/year
    across ~5,000 EDs), not any single modeled ED's arrival rate, so the
    absolute scale has to keep coming from `SimConfig.base_arrival_rate_per_hour`
    as it always has. Only the relative pattern -- which hours/weekdays are
    busier -- is assumed representative of a typical single ED and is what
    gets replaced here.
    """
    hour = visits["ARRTIME"] // 100
    weekday = _nhamcs_weekday_to_dow(visits["VDAYR"])
    weight = visits["PATWT"]

    return RateProfile(
        base_rate_per_hour=base_rate_per_hour,
        hourly_multipliers=_shape_multipliers(_weighted_totals(hour, weight, 24)),
        weekday_multipliers=_shape_multipliers(_weighted_totals(weekday, weight, 7)),
    )


def derive_esi_probabilities(visits: pd.DataFrame) -> tuple[float, float, float, float, float]:
    """PATWT-weighted ESI-level (1-5) probability distribution, summing to 1.0."""
    weight_by_esi = visits.groupby("IMMEDR")["PATWT"].sum().reindex(range(1, 6), fill_value=0.0)
    total = weight_by_esi.sum()
    probabilities = (weight_by_esi / total).tolist()
    return probabilities[0], probabilities[1], probabilities[2], probabilities[3], probabilities[4]


_WAITTIME_MINUTES_TO_HOURS = 1.0 / 60.0


def derive_wait_time_stats(visits: pd.DataFrame) -> dict[str, float]:
    """Weighted mean `WAITTIME` overall and by ESI level, in `SUMMARY_STAT_KEYS` order.

    This is the real counterpart of `inference.simulator_adapter.summary_stats_to_tensor`'s
    `x` -- selecting through `SUMMARY_STAT_KEYS` (rather than building the dict
    directly in that order) guarantees the two stay shape-compatible. NHAMCS's
    `WAITTIME` is in minutes, but `sim/`'s wait times are in hours (`service.py`'s
    service-time distributions are parameterized in log-hours, and `horizon_hours`
    is the simulation clock's own unit) -- converting here, at this one real-data
    ingestion boundary, is what keeps `x_obs` comparable to the simulator's `x`
    everywhere downstream (`inference.calibrate`, `validation.backtest`) without
    every one of those call sites needing its own unit-aware conversion.
    """
    stats = {
        "mean_wait_time": _weighted_mean(visits["WAITTIME"], visits["PATWT"])
        * _WAITTIME_MINUTES_TO_HOURS
    }
    for esi in range(1, 6):
        subset = visits[visits["IMMEDR"] == esi]
        stats[f"mean_wait_esi_{esi}"] = (
            _weighted_mean(subset["WAITTIME"], subset["PATWT"]) * _WAITTIME_MINUTES_TO_HOURS
        )
    return {key: stats[key] for key in SUMMARY_STAT_KEYS}


def _nhamcs_weekday_to_dow(vdayr: pd.Series) -> pd.Series:
    """VDAYR (1=Sunday..7=Saturday) -> RateProfile's convention (0=Monday..6=Sunday)."""
    return (vdayr - 2) % 7


def _weighted_totals(bucket: pd.Series, weight: pd.Series, num_buckets: int) -> np.ndarray:
    totals = weight.groupby(bucket).sum().reindex(range(num_buckets), fill_value=0.0)
    return totals.to_numpy()


def _shape_multipliers(totals: np.ndarray) -> tuple[float, ...]:
    mean = totals.mean()
    if mean <= 0:
        return tuple(1.0 for _ in totals)
    return tuple((totals / mean).tolist())


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    if len(values) == 0:
        return 0.0
    return float(np.average(values, weights=weights))
