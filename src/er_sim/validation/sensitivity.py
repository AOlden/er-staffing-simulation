"""One-at-a-time (OAT) sensitivity analysis on the calibrated service-time parameters.

The research plan allows either OAT or Sobol (via SALib) sensitivity
analysis. OAT is used here: it needs no extra dependency, and Sobol's full
variance decomposition isn't needed to answer "which calibrated parameter
does the simulator's output actually respond to" -- a local, one-dimension-
at-a-time sweep answers that directly.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from er_sim.config import AppConfig
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS
from er_sim.inference.simulator_adapter import theta_to_config
from er_sim.sim.runner import run_simulation


@dataclass(frozen=True)
class SensitivityResult:
    """Per-parameter OAT sensitivity: how much `objective` swings when that
    parameter alone moves by +/- its step, holding every other parameter at
    `baseline`.
    """

    parameter_names: tuple[str, ...]
    output_range: tuple[float, ...]  # max - min of objective across the +/- sweep, per parameter

    def ranked(self) -> list[tuple[str, float]]:
        """`(name, output_range)` pairs, most- to least-sensitive."""
        pairs = zip(self.parameter_names, self.output_range, strict=True)
        return sorted(pairs, key=lambda pair: -pair[1])


def run_oat_sensitivity(
    objective: Callable[[torch.Tensor], float],
    baseline: torch.Tensor,
    relative_step: float = 0.1,
    parameter_names: tuple[str, ...] | None = None,
) -> SensitivityResult:
    """Sweep each dimension of `baseline` by +/- `relative_step` (relative to its own
    magnitude; an absolute `relative_step` if that magnitude is 0), holding every
    other dimension fixed, and record how much `objective` swings.
    """
    names = parameter_names or tuple(f"theta_{i}" for i in range(len(baseline)))
    if len(names) != len(baseline):
        raise ValueError("parameter_names must have one entry per baseline dimension")

    ranges = []
    for i in range(len(baseline)):
        step = relative_step * abs(float(baseline[i])) or relative_step

        low = baseline.clone()
        low[i] -= step
        high = baseline.clone()
        high[i] += step

        outputs = [objective(low), objective(baseline), objective(high)]
        ranges.append(max(outputs) - min(outputs))

    return SensitivityResult(parameter_names=names, output_range=tuple(ranges))


def service_time_mu_names() -> tuple[str, ...]:
    """Default `parameter_names` for a sweep over `priors.CALIBRATED_ESI_LEVELS`."""
    return tuple(f"mu_esi_{esi}" for esi in CALIBRATED_ESI_LEVELS)


def mean_wait_objective(config: AppConfig, seed: int) -> Callable[[torch.Tensor], float]:
    """An OAT objective: simulated mean wait time when `theta` sets `CALIBRATED_ESI_LEVELS`' mus.

    Fixes `seed` across every call in a sweep so the measured output swing
    reflects the parameter change, not fresh simulation noise between calls.
    """

    def objective(theta: torch.Tensor) -> float:
        sim_config = theta_to_config(theta, config)
        return run_simulation(sim_config, seed=seed).mean_wait_time()

    return objective
