"""Training entrypoint for the CLI `forecast` subcommand.

Real NHAMCS-derived arrival counts land in Phase 3; until then, training
data comes from `data.synthetic`'s seasonal generator fed by `config.sim`'s
own rate profile, so this module demonstrates the full forecast loop
end-to-end (the same pattern `inference.calibrate` uses for `x_obs` ahead of
Phase 3).
"""

from datetime import datetime

import numpy as np

from er_sim.config import AppConfig
from er_sim.data.synthetic import generate_hourly_arrivals
from er_sim.forecast.model import ArrivalForecaster
from er_sim.sim.arrivals import RateProfile

# ~6 months of hourly synthetic history -- enough for the hour/weekday/month
# pattern to be learnable without the training set growing unwieldy.
TRAINING_PERIOD_HOURS = 24 * 7 * 26
_SYNTHETIC_DATA_START = datetime(2024, 1, 1)


def train_forecaster(config: AppConfig, seed: int | None = None) -> ArrivalForecaster:
    """Fit an `ArrivalForecaster` on synthetic arrivals shaped by `config.sim`."""
    resolved_seed = seed if seed is not None else config.seed
    rng = np.random.default_rng(resolved_seed)

    rate_profile = RateProfile(
        base_rate_per_hour=config.sim.base_arrival_rate_per_hour,
        hourly_multipliers=config.sim.hourly_arrival_multipliers,
        weekday_multipliers=config.sim.weekday_arrival_multipliers,
    )
    arrivals = generate_hourly_arrivals(
        rate_profile, start=_SYNTHETIC_DATA_START, num_hours=TRAINING_PERIOD_HOURS, rng=rng
    )

    forecaster = ArrivalForecaster(
        use_xgboost=config.forecast.use_xgboost, random_state=resolved_seed
    )
    forecaster.fit(arrivals)
    return forecaster
