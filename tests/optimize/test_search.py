"""Tests for er_sim.optimize.search: the Optuna study entrypoint."""

import torch

from er_sim.config import AppConfig, OptimizeConfig
from er_sim.optimize.search import run_optimization
from er_sim.optimize.search_space import SHIFT_NAMES

TINY_OPTIMIZE = OptimizeConfig(n_trials=3, num_bays_range=(4, 6), staff_per_shift_range=(2, 4))
DEFAULT_THETA = torch.tensor([[0.693, 0.262, -0.223]])  # SimConfig's own ESI 2/3/4 defaults


def test_run_optimization_produces_a_completed_study_within_bounds() -> None:
    cfg = AppConfig(optimize=TINY_OPTIMIZE)

    study = run_optimization(cfg, DEFAULT_THETA, seed=0)

    assert len(study.trials) == TINY_OPTIMIZE.n_trials
    best = study.best_trial
    assert 4 <= best.params["num_bays"] <= 6
    for shift_name in SHIFT_NAMES:
        assert 2 <= best.params[f"staff_{shift_name}"] <= 4


def test_run_optimization_is_deterministic_with_seed() -> None:
    cfg = AppConfig(optimize=TINY_OPTIMIZE)

    first = run_optimization(cfg, DEFAULT_THETA, seed=7)
    second = run_optimization(cfg, DEFAULT_THETA, seed=7)

    assert first.best_trial.params == second.best_trial.params
    assert first.best_trial.value == second.best_trial.value
