"""Train an NPE density estimator and build a posterior over service-time params.

`calibrate_posterior` is the generic `(prior, simulator) -> trained posterior`
glue, kept separate from `calibrate` so `validation/sbc.py` can drive the
exact same training code against a cheap toy simulator in its fast unit
tests, and against the real `simulator_adapter`-wrapped ER simulator in the
slow nightly integration test -- SBC verifies this code path, not a parallel
reimplementation of it.
"""

from collections.abc import Callable

import numpy as np
import torch
from sbi.inference import NPE
from sbi.inference.posteriors.base_posterior import NeuralPosterior

from er_sim.config import AppConfig
from er_sim.inference.priors import service_time_prior
from er_sim.inference.simulator_adapter import make_simulator


def calibrate_posterior(
    prior: torch.distributions.Distribution,
    simulator: Callable[[torch.Tensor], torch.Tensor],
    num_simulations: int,
    seed: int,
    show_progress_bars: bool = False,
) -> NeuralPosterior:
    """Draw `num_simulations` prior-predictive pairs, train NPE, and build a posterior."""
    torch.manual_seed(seed)
    theta = prior.sample((num_simulations,))
    x = torch.stack([simulator(theta[i]) for i in range(num_simulations)])

    inference = NPE(prior=prior, show_progress_bars=show_progress_bars)
    inference.append_simulations(theta, x).train()
    return inference.build_posterior()


def calibrate(config: AppConfig, x_obs: torch.Tensor, seed: int | None = None) -> NeuralPosterior:
    """Calibrate service-time posteriors against observed summary stats `x_obs`.

    The returned posterior has `x_obs` bound as its default conditioning
    value, so `posterior_io.sample_posterior` can draw from it directly.
    """
    resolved_seed = seed if seed is not None else config.seed
    rng = np.random.default_rng(resolved_seed)
    prior = service_time_prior(config.sim)
    simulator = make_simulator(config, rng)
    posterior = calibrate_posterior(
        prior, simulator, config.inference.num_simulations, seed=resolved_seed
    )
    return posterior.set_default_x(x_obs)
