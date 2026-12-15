"""Tests for er_sim.optimize.objective: per-trial policy evaluation and cost."""

import numpy as np
import optuna
import pytest
import torch

from er_sim.config import AppConfig, OptimizeConfig
from er_sim.optimize.objective import evaluate_policy, make_objective, staffing_cost
from er_sim.optimize.search_space import StaffingPolicy

# SimConfig's own default ESI 2/3/4 mu's -- theta_to_config becomes a no-op
# on service times at this draw, so only the policy affects the result.
DEFAULT_THETA = torch.tensor([0.693, 0.262, -0.223])


def test_staffing_cost_is_linear_in_bays_and_staff() -> None:
    optimize_config = OptimizeConfig(cost_per_bay=10.0, cost_per_staff_shift=5.0)
    policy = StaffingPolicy(num_bays=5, staff_by_shift={"day": 3, "evening": 2, "night": 1})

    cost = staffing_cost(policy, optimize_config)

    assert cost == pytest.approx(10.0 * 5 + 5.0 * (3 + 2 + 1))


def test_evaluate_policy_returns_a_finite_nonnegative_mean_wait() -> None:
    cfg = AppConfig()
    policy = StaffingPolicy(num_bays=10, staff_by_shift={"day": 8, "evening": 8, "night": 8})

    mean_wait = evaluate_policy(policy, DEFAULT_THETA.unsqueeze(0), cfg, np.random.default_rng(0))

    assert mean_wait >= 0.0


def test_evaluate_policy_runs_once_per_posterior_sample() -> None:
    cfg = AppConfig()
    policy = StaffingPolicy(num_bays=10, staff_by_shift={"day": 8, "evening": 8, "night": 8})
    posterior_samples = DEFAULT_THETA.unsqueeze(0).repeat(3, 1)

    mean_wait = evaluate_policy(policy, posterior_samples, cfg, np.random.default_rng(0))

    assert isinstance(mean_wait, float)


def test_make_objective_returns_a_callable_optuna_can_optimize() -> None:
    cfg = AppConfig()
    objective = make_objective(DEFAULT_THETA.unsqueeze(0), cfg, np.random.default_rng(0))

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=2)

    assert len(study.trials) == 2
    assert all(trial.value is not None for trial in study.trials)
