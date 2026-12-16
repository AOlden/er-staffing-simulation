"""Arrival-rate forecaster: predicts hourly arrival counts from calendar features.

`ArrivalForecaster` is the one place forecast/ model choice lives, so
`train.py` and the CLI's `forecast` subcommand don't need to know whether
it's backed by scikit-learn or xgboost. `to_rate_profile` is the bridge back
into `sim.arrivals.RateProfile`, letting a forecast trained on calendar data
drive the simulator's arrival process.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from er_sim.forecast.features import build_calendar_features
from er_sim.sim.arrivals import RateProfile

# Arbitrary non-leap-year month to hold fixed when deriving hourly/weekday
# multipliers -- is_holiday is also held fixed at 0, so the grid isolates the
# hour-of-day x day-of-week pattern RateProfile actually models.
_REFERENCE_MONTH = 6


class ArrivalForecaster:
    """Predicts hourly arrival counts from calendar features (hour, weekday, month, holiday).

    Defaults to scikit-learn's `HistGradientBoostingRegressor` so the
    forecaster works without the optional `xgboost` extra installed; pass
    `use_xgboost=True` to use `xgboost.XGBRegressor` instead once that extra
    is installed.
    """

    def __init__(self, use_xgboost: bool = False, random_state: int = 0) -> None:
        self._model: Any
        if use_xgboost:
            from xgboost import XGBRegressor

            self._model = XGBRegressor(random_state=random_state)
        else:
            self._model = HistGradientBoostingRegressor(random_state=random_state)
        self._fitted = False

    def fit(self, arrivals: pd.DataFrame) -> ArrivalForecaster:
        """Fit on a DataFrame with `timestamp` and `count` columns (see `data.synthetic`)."""
        features = build_calendar_features(arrivals["timestamp"])
        self._model.fit(features, arrivals["count"])
        self._fitted = True
        return self

    def predict(self, timestamps: pd.Series) -> np.ndarray:
        """Predicted mean hourly arrival count for each timestamp."""
        if not self._fitted:
            raise RuntimeError("ArrivalForecaster.predict called before fit")
        features = build_calendar_features(timestamps)
        return np.asarray(self._model.predict(features))

    def to_rate_profile(self) -> RateProfile:
        """Convert the fitted model into a `sim.arrivals.RateProfile`.

        Predicts expected arrival counts over every (hour, weekday)
        combination at a fixed reference month, then normalizes that grid
        into RateProfile's base-rate/hourly-multiplier/weekday-multiplier
        shape: the grid's overall mean becomes `base_rate_per_hour`, and each
        axis's multipliers are that axis's marginal mean relative to the
        overall mean.
        """
        if not self._fitted:
            raise RuntimeError("ArrivalForecaster.to_rate_profile called before fit")

        hours = np.arange(24)
        weekdays = np.arange(7)
        grid_hour, grid_weekday = np.meshgrid(hours, weekdays, indexing="ij")
        grid = pd.DataFrame(
            {
                "hour": grid_hour.ravel(),
                "day_of_week": grid_weekday.ravel(),
                "month": _REFERENCE_MONTH,
                "is_holiday": 0,
            }
        )
        predicted = np.clip(np.asarray(self._model.predict(grid)), a_min=1e-6, a_max=None)
        predicted = predicted.reshape(24, 7)

        overall_mean = float(predicted.mean())
        hourly_multipliers = tuple((predicted.mean(axis=1) / overall_mean).tolist())
        weekday_multipliers = tuple((predicted.mean(axis=0) / overall_mean).tolist())

        return RateProfile(
            base_rate_per_hour=overall_mean,
            hourly_multipliers=hourly_multipliers,
            weekday_multipliers=weekday_multipliers,
        )


def save_forecaster(forecaster: ArrivalForecaster, path: Path) -> None:
    """Save a fitted `forecaster` to `path`, loadable with `load_forecaster`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forecaster, path)


def load_forecaster(path: Path) -> ArrivalForecaster:
    """Load a forecaster saved by `save_forecaster`."""
    loaded = joblib.load(path)
    if not isinstance(loaded, ArrivalForecaster):
        raise TypeError(f"{path} does not contain an ArrivalForecaster")
    return loaded
