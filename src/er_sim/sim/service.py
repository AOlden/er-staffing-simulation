"""Lognormal service-time sampling, parameterized per triage acuity.

Treatment duration varies systematically with how sick the patient is, so
each ESI level gets its own lognormal (mu, sigma), in log-hours, rather than
one shared distribution.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ServiceTimeParams:
    """Lognormal parameters (in log-hours) for one ESI level's service time."""

    mu: float
    sigma: float


def sample_service_time(
    rng: np.random.Generator, params_by_acuity: dict[int, ServiceTimeParams], acuity: int
) -> float:
    """Draw a service duration (hours) for a patient at the given ESI level."""
    params = params_by_acuity[acuity]
    return float(rng.lognormal(mean=params.mu, sigma=params.sigma))
