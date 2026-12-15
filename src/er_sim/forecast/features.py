"""Calendar feature engineering for the arrival-rate forecaster.

Turns a series of timestamps into the features `forecast.model.ArrivalForecaster`
conditions on: hour-of-day, day-of-week, and month capture the seasonal shape
`sim.arrivals.RateProfile` already models; a holiday flag captures the one
seasonal effect that isn't a direct function of those three.
"""

import pandas as pd

# Fixed-date US federal holidays only (month, day) -- a deliberate
# simplification. Floating-date holidays (Thanksgiving, Labor Day, ...) would
# need a calendar-aware library (e.g. the `holidays` package); add one only if
# the forecaster's accuracy actually needs them.
_FIXED_DATE_US_HOLIDAYS = frozenset({(1, 1), (7, 4), (12, 25)})


def build_calendar_features(timestamps: pd.Series) -> pd.DataFrame:
    """Calendar features for each timestamp: hour, day_of_week (0=Mon), month, is_holiday."""
    ts = pd.to_datetime(timestamps)
    return pd.DataFrame(
        {
            "hour": ts.dt.hour.to_numpy(),
            "day_of_week": ts.dt.day_of_week.to_numpy(),
            "month": ts.dt.month.to_numpy(),
            "is_holiday": [
                1 if (month, day) in _FIXED_DATE_US_HOLIDAYS else 0
                for month, day in zip(ts.dt.month, ts.dt.day, strict=True)
            ],
        }
    )
