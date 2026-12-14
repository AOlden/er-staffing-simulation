"""Simulation-based calibration (SBC): checks that `inference/`'s posteriors
have correct coverage (Talts et al., https://arxiv.org/abs/1804.06788).

A single amortized posterior is trained once via `inference.calibrate_posterior`
and then evaluated against many fresh `(theta_i, x_i)` prior-predictive draws
-- the standard SBC recipe for an amortized NPE posterior, rather than
retraining per draw. Rank computation reuses `sbi.diagnostics.sbc.run_sbc`
(already validated by the sbi project); this module adds the
`scipy.stats.kstest` rank-uniformity check the research plan calls for.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from sbi.diagnostics.sbc import run_sbc
from scipy import stats

from er_sim.inference.calibrate import calibrate_posterior


@dataclass(frozen=True)
class SBCResult:
    """Per-(SBC-run, theta-dimension) ranks from one SBC evaluation."""

    ranks: torch.Tensor  # shape [num_sbc_runs, theta_dim]
    num_posterior_samples: int

    def ks_pvalues(self) -> list[float]:
        """One KS-test p-value per theta dimension, against uniform ranks.

        A low p-value (e.g. < 0.05) in a dimension indicates the posterior's
        coverage is miscalibrated for that parameter. Ranks are discrete in
        `{0, ..., num_posterior_samples}`; the continuity correction below
        (mid-point + jitter-free rescale into `(0, 1)`) is the standard way
        to run a continuous KS test against them without spurious ties.
        """
        normalized = (self.ranks.numpy() + 0.5) / (self.num_posterior_samples + 1)
        return [
            float(stats.kstest(normalized[:, dim], "uniform").pvalue)
            for dim in range(normalized.shape[1])
        ]


def run_sbc_check(
    prior: torch.distributions.Distribution,
    simulator: Callable[[torch.Tensor], torch.Tensor],
    num_sbc_runs: int,
    num_training_simulations: int,
    num_posterior_samples: int,
    seed: int,
    eval_simulator: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> SBCResult:
    """Train one posterior on `simulator`, then compute SBC ranks over fresh draws.

    `eval_simulator` (defaults to `simulator`) is the generative model used
    to produce the SBC ground-truth pairs; passing a different one than was
    used for training is how a deliberately mis-specified case is tested.
    """
    posterior = calibrate_posterior(prior, simulator, num_training_simulations, seed=seed)
    eval_sim = eval_simulator if eval_simulator is not None else simulator

    torch.manual_seed(seed + 1)
    thetas = prior.sample((num_sbc_runs,))
    xs = torch.stack([eval_sim(thetas[i]) for i in range(num_sbc_runs)])

    ranks, _ = run_sbc(
        thetas, xs, posterior, num_posterior_samples=num_posterior_samples, show_progress_bar=False
    )
    return SBCResult(ranks=ranks, num_posterior_samples=num_posterior_samples)
