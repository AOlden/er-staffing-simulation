"""Wraps `sim.runner.run_simulation` as the `theta -> x` callable `sbi` expects.

`theta` is the vector of per-ESI service-time `mu`s for `priors.CALIBRATED_ESI_LEVELS`;
`x` is a fixed-order subset of `SimulationResult.summary_stats()` -- the
observed wait-time signature that service-time parameters actually drive.
"""

from collections.abc import Callable

import numpy as np
import torch

from er_sim.config import AppConfig
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS
from er_sim.sim.results import SimulationResult
from er_sim.sim.runner import run_simulation

SUMMARY_STAT_KEYS = (
    "mean_wait_time",
    "mean_wait_esi_1",
    "mean_wait_esi_2",
    "mean_wait_esi_3",
    "mean_wait_esi_4",
    "mean_wait_esi_5",
)

# `run-sim`'s 24h default horizon gives too few ESI-1/ESI-5 patients (~2-3% and
# ~10% of arrivals) for their per-acuity mean wait to be an identifiable signal
# for SBI -- a week of simulated time, independent of base_config.sim's own
# horizon, gives every acuity level enough patients to calibrate against.
OBSERVATION_HORIZON_HOURS = 24.0 * 7
OBSERVATION_DRAIN_HOURS = 48.0


def theta_to_config(theta: torch.Tensor, base_config: AppConfig) -> AppConfig:
    """A copy of `base_config` with `priors.CALIBRATED_ESI_LEVELS`'s service-time
    `mu`s set from `theta` (other levels unchanged), and its horizon widened to
    `OBSERVATION_HORIZON_HOURS` for a reliable summary signal.
    """
    mus = theta.tolist()
    service_time_by_acuity = dict(base_config.sim.service_time_by_acuity)
    for i, esi in enumerate(CALIBRATED_ESI_LEVELS):
        service_time_by_acuity[esi] = (mus[i], base_config.sim.service_time_by_acuity[esi][1])
    new_sim = base_config.sim.model_copy(
        update={
            "service_time_by_acuity": service_time_by_acuity,
            "horizon_hours": OBSERVATION_HORIZON_HOURS,
            "drain_hours": OBSERVATION_DRAIN_HOURS,
        }
    )
    return base_config.model_copy(update={"sim": new_sim})


def summary_stats_to_tensor(result: SimulationResult) -> torch.Tensor:
    """The fixed-order summary vector `x` that `theta_to_config`'s simulation yields."""
    stats = result.summary_stats()
    return torch.tensor([stats[key] for key in SUMMARY_STAT_KEYS], dtype=torch.float32)


def make_simulator(
    base_config: AppConfig, rng: np.random.Generator
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build the `theta -> x` callable `sbi` calls once per prior-predictive draw.

    Each call draws a fresh seed from `rng`, so repeated calls at the same
    theta are genuinely stochastic (as the ER simulator's noise model
    requires) while the whole sequence of calls stays reproducible from
    `rng`'s own seed.
    """

    def simulate(theta: torch.Tensor) -> torch.Tensor:
        seed = int(rng.integers(0, 2**31 - 1))
        config = theta_to_config(theta, base_config)
        result = run_simulation(config, seed=seed)
        return summary_stats_to_tensor(result)

    return simulate
