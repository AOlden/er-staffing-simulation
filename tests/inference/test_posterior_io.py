"""Tests for er_sim.inference.posterior_io: save/load/sample round-trip."""

from pathlib import Path

import torch
from sbi.inference.posteriors.base_posterior import NeuralPosterior

from er_sim.config import AppConfig, InferenceConfig
from er_sim.inference.calibrate import calibrate
from er_sim.inference.posterior_io import load_posterior, sample_posterior, save_posterior
from er_sim.inference.priors import NUM_SERVICE_TIME_PARAMS
from er_sim.inference.simulator_adapter import summary_stats_to_tensor
from er_sim.sim.runner import run_simulation

TINY_NUM_SIMULATIONS = 30


def _tiny_posterior(seed: int = 0) -> NeuralPosterior:
    cfg = AppConfig(inference=InferenceConfig(num_simulations=TINY_NUM_SIMULATIONS))
    x_obs = summary_stats_to_tensor(run_simulation(cfg, seed=1))
    return calibrate(cfg, x_obs, seed=seed)


def test_sample_posterior_shape() -> None:
    samples = sample_posterior(_tiny_posterior(), n=25)
    assert samples.shape == (25, NUM_SERVICE_TIME_PARAMS)


def test_save_and_load_posterior_round_trips(tmp_path: Path) -> None:
    posterior = _tiny_posterior()
    path = tmp_path / "posterior.pkl"
    save_posterior(posterior, path)
    assert path.exists()

    loaded = load_posterior(path)

    torch.manual_seed(0)
    before = sample_posterior(posterior, n=10)
    torch.manual_seed(0)
    after = sample_posterior(loaded, n=10)
    assert torch.allclose(before, after)
