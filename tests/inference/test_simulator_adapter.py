"""Tests for er_sim.inference.simulator_adapter."""

import numpy as np
import pytest
import torch

from er_sim.config import AppConfig
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS, service_time_prior
from er_sim.inference.simulator_adapter import (
    SUMMARY_STAT_KEYS,
    make_simulator,
    summary_stats_to_tensor,
    theta_to_config,
)
from er_sim.sim.runner import run_simulation

UNCALIBRATED_ESI_LEVELS = (1, 5)


def test_theta_to_config_overrides_mu_but_keeps_sigma() -> None:
    base = AppConfig()
    theta = torch.tensor([0.1, 0.2, 0.3])
    cfg = theta_to_config(theta, base)

    for i, esi in enumerate(CALIBRATED_ESI_LEVELS):
        mu, sigma = cfg.sim.service_time_by_acuity[esi]
        assert mu == theta[i].item()
        assert sigma == base.sim.service_time_by_acuity[esi][1]


def test_theta_to_config_leaves_uncalibrated_esi_levels_unchanged() -> None:
    base = AppConfig()
    cfg = theta_to_config(torch.tensor([9.0, 9.0, 9.0]), base)

    for esi in UNCALIBRATED_ESI_LEVELS:
        assert cfg.sim.service_time_by_acuity[esi] == base.sim.service_time_by_acuity[esi]


def test_theta_to_config_does_not_mutate_base_config() -> None:
    base = AppConfig()
    original_mus = dict(base.sim.service_time_by_acuity)
    theta_to_config(torch.tensor([9.0, 9.0, 9.0]), base)
    assert base.sim.service_time_by_acuity == original_mus


def test_summary_stats_to_tensor_matches_key_order() -> None:
    result = run_simulation(AppConfig(), seed=0)
    tensor = summary_stats_to_tensor(result)
    stats = result.summary_stats()

    assert tensor.shape == (len(SUMMARY_STAT_KEYS),)
    for value, key in zip(tensor.tolist(), SUMMARY_STAT_KEYS, strict=True):
        assert value == pytest.approx(stats[key])


def test_make_simulator_returns_correctly_shaped_output() -> None:
    cfg = AppConfig()
    prior = service_time_prior(cfg.sim)
    simulate = make_simulator(cfg, np.random.default_rng(0))

    theta = prior.sample((1,))[0]
    x = simulate(theta)
    assert x.shape == (len(SUMMARY_STAT_KEYS),)


def test_make_simulator_draws_a_fresh_seed_each_call() -> None:
    cfg = AppConfig()
    prior = service_time_prior(cfg.sim)
    simulate = make_simulator(cfg, np.random.default_rng(0))

    theta = prior.sample((1,))[0]
    x1 = simulate(theta)
    x2 = simulate(theta)
    assert not torch.equal(x1, x2)
