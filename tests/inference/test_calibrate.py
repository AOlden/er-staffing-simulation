"""Smoke tests for er_sim.inference.calibrate -- tiny simulation budget, shapes only."""

import numpy as np

from er_sim.config import AppConfig, InferenceConfig
from er_sim.inference.calibrate import calibrate, calibrate_posterior
from er_sim.inference.priors import NUM_SERVICE_TIME_PARAMS, service_time_prior
from er_sim.inference.simulator_adapter import make_simulator, summary_stats_to_tensor
from er_sim.sim.runner import run_simulation

TINY_NUM_SIMULATIONS = 30


def test_calibrate_posterior_produces_correctly_shaped_samples() -> None:
    cfg = AppConfig()
    prior = service_time_prior(cfg.sim)
    simulator = make_simulator(cfg, np.random.default_rng(0))
    posterior = calibrate_posterior(prior, simulator, num_simulations=TINY_NUM_SIMULATIONS, seed=0)

    x_obs = summary_stats_to_tensor(run_simulation(cfg, seed=1))
    samples = posterior.sample((20,), x=x_obs, show_progress_bars=False)
    assert samples.shape == (20, NUM_SERVICE_TIME_PARAMS)


def test_calibrate_binds_x_obs_as_default() -> None:
    cfg = AppConfig(inference=InferenceConfig(num_simulations=TINY_NUM_SIMULATIONS))
    x_obs = summary_stats_to_tensor(run_simulation(cfg, seed=1))
    posterior = calibrate(cfg, x_obs, seed=0)

    samples = posterior.sample((10,), show_progress_bars=False)  # no x= passed
    assert samples.shape == (10, NUM_SERVICE_TIME_PARAMS)
