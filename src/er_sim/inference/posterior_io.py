"""Save/load posteriors and draw samples from them.

Thin wrappers around `NeuralPosterior.save`/`.load` (sbi persists its own
class and training state) and `.sample`, kept here so callers (the CLI,
optimize/, dashboard/) depend on one stable module rather than sbi's
posterior API directly.
"""

from pathlib import Path

import torch
from sbi.inference.posteriors.base_posterior import NeuralPosterior
from sbi.inference.posteriors.direct_posterior import DirectPosterior


def save_posterior(posterior: NeuralPosterior, path: Path) -> None:
    """Save `posterior` to `path`, loadable with `load_posterior`."""
    posterior.save(path)


def load_posterior(path: Path) -> NeuralPosterior:
    """Load a posterior saved by `save_posterior`.

    Assumes `DirectPosterior` -- the default `NPE.build_posterior()` produces
    and the only kind `calibrate.py` trains.
    """
    return DirectPosterior.load(path)


def sample_posterior(posterior: NeuralPosterior, n: int) -> torch.Tensor:
    """Draw `n` theta samples from `posterior`'s default (already-bound) `x_obs`."""
    return posterior.sample((n,), show_progress_bars=False)
