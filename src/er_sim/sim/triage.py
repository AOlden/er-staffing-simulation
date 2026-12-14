"""Acuity (ESI) assignment for arriving patients.

The Emergency Severity Index runs 1 (most urgent) to 5 (least urgent). ESI
doubles as the priority value passed to `resources.py`'s `PriorityResource`s,
since SimPy already serves lower priority values first -- exactly the
ordering ESI needs, so no separate priority mapping is required.
"""

import numpy as np

ESI_LEVELS = (1, 2, 3, 4, 5)


def assign_acuity(rng: np.random.Generator, esi_probabilities: tuple[float, ...]) -> int:
    """Draw one ESI level (1-5) from the given categorical distribution."""
    return int(rng.choice(ESI_LEVELS, p=esi_probabilities))
