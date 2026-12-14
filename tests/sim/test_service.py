"""Tests for er_sim.sim.service: lognormal service-time sampling."""

import numpy as np

from er_sim.sim.service import ServiceTimeParams, sample_service_time


def test_sample_service_time_is_always_positive() -> None:
    rng = np.random.default_rng(0)
    params = {esi: ServiceTimeParams(mu=0.5, sigma=0.3) for esi in range(1, 6)}
    for esi in range(1, 6):
        for _ in range(20):
            assert sample_service_time(rng, params, esi) > 0.0


def test_sample_service_time_deterministic_with_seed() -> None:
    params = {1: ServiceTimeParams(mu=0.5, sigma=0.3)}
    first = sample_service_time(np.random.default_rng(3), params, 1)
    second = sample_service_time(np.random.default_rng(3), params, 1)
    assert first == second


def test_higher_acuity_params_yield_longer_service_on_average() -> None:
    params = {
        1: ServiceTimeParams(mu=1.0, sigma=0.4),
        5: ServiceTimeParams(mu=-1.0, sigma=0.4),
    }
    rng = np.random.default_rng(42)
    esi1_mean = np.mean([sample_service_time(rng, params, 1) for _ in range(500)])
    esi5_mean = np.mean([sample_service_time(rng, params, 5) for _ in range(500)])
    assert esi1_mean > esi5_mean
