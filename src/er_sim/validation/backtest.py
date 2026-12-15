"""Backtest: calibrate on an earlier period, check predicted vs. actual on a held-out one.

Splits an NHAMCS-visit frame by `VMONTH` via `split_by_month` -- the "hold
out months" check the research plan calls for -- using
`data.derive.derive_wait_time_stats` to turn each split into the
`SUMMARY_STAT_KEYS`-shaped stats `inference.calibrate` and `metrics.py` both
expect. See `docs/nhamcs_notes.md` for why `VMONTH` is the axis to split on
despite its own caveats: NHAMCS has no finer date granularity to split by.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from er_sim.config import AppConfig
from er_sim.data.derive import derive_wait_time_stats
from er_sim.inference.calibrate import calibrate
from er_sim.inference.posterior_io import sample_posterior
from er_sim.inference.simulator_adapter import SUMMARY_STAT_KEYS, theta_to_config
from er_sim.sim.runner import run_simulation
from er_sim.validation.metrics import crps_from_samples, interval_coverage, mae


@dataclass(frozen=True)
class BacktestResult:
    """Per-summary-stat predicted-vs-actual comparison on the held-out period."""

    predicted_mean: dict[str, float]
    actual: dict[str, float]
    mae: dict[str, float]
    crps: dict[str, float]
    covered: dict[str, bool]


def split_by_month(visits: pd.DataFrame, holdout_months: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `visits` into (train, holdout) by `VMONTH`, holding out the latest `holdout_months`."""
    months = sorted(visits["VMONTH"].unique())
    if not 0 < holdout_months < len(months):
        raise ValueError(
            f"holdout_months={holdout_months} leaves no training data: "
            f"only {len(months)} distinct month(s) present in `visits`"
        )
    holdout_set = set(months[-holdout_months:])
    is_holdout = visits["VMONTH"].isin(holdout_set)
    train = visits[~is_holdout].reset_index(drop=True)
    holdout = visits[is_holdout].reset_index(drop=True)
    return train, holdout


def backtest(
    train_visits: pd.DataFrame,
    holdout_visits: pd.DataFrame,
    config: AppConfig,
    num_posterior_samples: int = 100,
    interval: float = 0.9,
    seed: int | None = None,
) -> BacktestResult:
    """Calibrate on `train_visits`, then compare posterior-predictive wait times to
    `holdout_visits`.

    Posterior-predictive samples come from running the simulator once per
    posterior draw (the same per-sample-simulate pattern `optimize.objective`
    uses) -- each draw's simulated `SimulationResult.summary_stats()` is one
    sample from the predictive distribution `metrics.py` scores `actual`
    against.
    """
    resolved_seed = seed if seed is not None else config.seed
    rng = np.random.default_rng(resolved_seed)

    train_stats = derive_wait_time_stats(train_visits)
    actual = derive_wait_time_stats(holdout_visits)

    x_obs = torch.tensor([train_stats[key] for key in SUMMARY_STAT_KEYS], dtype=torch.float32)
    posterior = calibrate(config, x_obs, seed=resolved_seed)
    theta_samples = sample_posterior(posterior, n=num_posterior_samples)

    predicted: dict[str, list[float]] = {key: [] for key in SUMMARY_STAT_KEYS}
    for theta in theta_samples:
        sim_config = theta_to_config(theta, config)
        seed_i = int(rng.integers(0, 2**31 - 1))
        result_stats = run_simulation(sim_config, seed=seed_i).summary_stats()
        for key in SUMMARY_STAT_KEYS:
            predicted[key].append(result_stats[key])

    predicted_arrays = {key: np.array(values) for key, values in predicted.items()}
    predicted_mean = {key: float(arr.mean()) for key, arr in predicted_arrays.items()}
    return BacktestResult(
        predicted_mean=predicted_mean,
        actual=actual,
        mae={key: mae(predicted_mean[key], actual[key]) for key in SUMMARY_STAT_KEYS},
        crps={
            key: crps_from_samples(predicted_arrays[key], actual[key]) for key in SUMMARY_STAT_KEYS
        },
        covered={
            key: interval_coverage(predicted_arrays[key], actual[key], interval=interval)
            for key in SUMMARY_STAT_KEYS
        },
    )
