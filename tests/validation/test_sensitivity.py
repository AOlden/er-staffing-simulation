"""Tests for er_sim.validation.sensitivity: OAT sensitivity analysis."""

import pytest
import torch

from er_sim.config import AppConfig
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS
from er_sim.validation.sensitivity import (
    mean_wait_objective,
    run_oat_sensitivity,
    service_time_mu_names,
)


def test_run_oat_sensitivity_ranks_a_no_effect_parameter_lowest() -> None:
    # objective depends only on theta[0]; theta[1] has no effect at all.
    def objective(theta: torch.Tensor) -> float:
        return float(theta[0] ** 2)

    baseline = torch.tensor([1.0, 1.0])
    result = run_oat_sensitivity(
        objective, baseline, relative_step=0.5, parameter_names=("responsive", "no_effect")
    )

    ranked = result.ranked()
    assert ranked[0][0] == "responsive"
    assert ranked[-1][0] == "no_effect"
    assert ranked[-1][1] == 0.0


def test_run_oat_sensitivity_rejects_mismatched_parameter_names() -> None:
    def objective(theta: torch.Tensor) -> float:
        return float(theta.sum())

    with pytest.raises(ValueError, match="parameter_names"):
        run_oat_sensitivity(objective, torch.tensor([1.0, 2.0]), parameter_names=("only_one",))


def test_mean_wait_objective_runs_end_to_end_against_the_real_simulator() -> None:
    cfg = AppConfig()
    baseline = torch.tensor(
        [cfg.sim.service_time_by_acuity[esi][0] for esi in CALIBRATED_ESI_LEVELS]
    )
    objective = mean_wait_objective(cfg, seed=0)

    result = run_oat_sensitivity(objective, baseline, parameter_names=service_time_mu_names())

    assert len(result.parameter_names) == len(CALIBRATED_ESI_LEVELS)
    assert all(value >= 0.0 for value in result.output_range)
