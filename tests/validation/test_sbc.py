"""Tests for er_sim.validation.sbc against a cheap toy simulator.

Uses a 1-D linear-Gaussian toy problem so what's under test is SBC's own
correctness, not inference/'s behavior on a hard problem. The well-calibrated
case trains and evaluates on the same simulator; the mis-specified case
evaluates SBC ranks using a different (systematically shifted) simulator
than the one the posterior was trained on -- a controlled way to produce a
posterior with wrong coverage and confirm SBC actually detects it.
"""

import torch
from sbi.utils import BoxUniform

from er_sim.validation.sbc import run_sbc_check


def _well_calibrated_simulator(theta: torch.Tensor) -> torch.Tensor:
    return theta + 0.5 * torch.randn(theta.shape)


def _misspecified_simulator(theta: torch.Tensor) -> torch.Tensor:
    return theta + 2.0 + 0.5 * torch.randn(theta.shape)


def _toy_prior() -> torch.distributions.Distribution:
    return BoxUniform(low=torch.tensor([-3.0]), high=torch.tensor([3.0]))


def test_sbc_ranks_are_uniform_for_a_well_calibrated_posterior() -> None:
    result = run_sbc_check(
        prior=_toy_prior(),
        simulator=_well_calibrated_simulator,
        num_sbc_runs=200,
        num_training_simulations=1000,
        num_posterior_samples=200,
        seed=0,
    )
    p_values = result.ks_pvalues()
    assert len(p_values) == 1
    assert p_values[0] > 0.05


def test_sbc_ranks_are_not_uniform_for_a_misspecified_posterior() -> None:
    result = run_sbc_check(
        prior=_toy_prior(),
        simulator=_well_calibrated_simulator,
        num_sbc_runs=200,
        num_training_simulations=1000,
        num_posterior_samples=200,
        seed=0,
        eval_simulator=_misspecified_simulator,
    )
    p_values = result.ks_pvalues()
    assert len(p_values) == 1
    assert p_values[0] < 0.05
