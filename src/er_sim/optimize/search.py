"""Optuna study entrypoint: search staffing policies against posterior samples.

`run_optimization` draws its `posterior_samples` batch once, outside the
study, and reuses it across every trial -- otherwise two trials could score
differently only because of which service-time draws they happened to get,
not because one staffing policy is actually better.
"""

import numpy as np
import optuna
import torch

from er_sim.config import AppConfig
from er_sim.optimize.objective import make_objective


def run_optimization(
    config: AppConfig, posterior_samples: torch.Tensor, seed: int | None = None
) -> optuna.Study:
    """Run an Optuna study minimizing `objective.make_objective`'s wait-time-plus-cost score."""
    resolved_seed = seed if seed is not None else config.seed
    rng = np.random.default_rng(resolved_seed)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=resolved_seed),
        storage=config.optimize.storage_url,
    )
    objective = make_objective(posterior_samples, config, rng)
    study.optimize(objective, n_trials=config.optimize.n_trials, show_progress_bar=False)
    return study
