"""Tests for er_sim.inference.priors: the service-time prior."""

import torch

from er_sim.config import SimConfig
from er_sim.inference.priors import (
    CALIBRATED_ESI_LEVELS,
    NUM_SERVICE_TIME_PARAMS,
    service_time_prior,
)


def test_prior_has_expected_dimensionality() -> None:
    prior = service_time_prior(SimConfig())
    sample = prior.sample((1,))
    assert sample.shape == (1, NUM_SERVICE_TIME_PARAMS)


def test_prior_is_centered_on_configured_mus() -> None:
    cfg = SimConfig()
    prior = service_time_prior(cfg, half_width=0.5)
    samples = prior.sample((2000,))
    centers = torch.tensor([cfg.service_time_by_acuity[esi][0] for esi in CALIBRATED_ESI_LEVELS])
    assert torch.allclose(samples.mean(dim=0), centers, atol=0.1)


def test_prior_samples_stay_within_bounds() -> None:
    cfg = SimConfig()
    half_width = 0.75
    prior = service_time_prior(cfg, half_width=half_width)
    samples = prior.sample((500,))
    centers = torch.tensor([cfg.service_time_by_acuity[esi][0] for esi in CALIBRATED_ESI_LEVELS])
    assert torch.all(samples >= centers - half_width - 1e-5)
    assert torch.all(samples <= centers + half_width + 1e-5)
