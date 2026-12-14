"""Slow SBC integration test: the full inference/ stack against the real ER simulator.

Marked `slow` -- excluded from default `pytest` runs (CI's `test` job passes
`-m "not slow"`), exercised by the nightly `slow-tests` job instead. This is
the only test that runs `priors.service_time_prior` and
`simulator_adapter.make_simulator` through the real discrete-event simulator
rather than a cheap toy model, so it also doubles as an end-to-end check of
Phase 1 + Phase 2a wired together.
"""

import numpy as np
import pytest

from er_sim.config import AppConfig
from er_sim.inference.priors import service_time_prior
from er_sim.inference.simulator_adapter import make_simulator
from er_sim.validation.sbc import run_sbc_check

pytestmark = pytest.mark.slow


def test_sbc_ranks_are_uniform_against_the_real_er_simulator() -> None:
    cfg = AppConfig()
    prior = service_time_prior(cfg.sim)
    simulator = make_simulator(cfg, np.random.default_rng(0))

    result = run_sbc_check(
        prior=prior,
        simulator=simulator,
        num_sbc_runs=100,
        num_training_simulations=1000,
        num_posterior_samples=200,
        seed=0,
    )
    assert all(p > 0.01 for p in result.ks_pvalues())
