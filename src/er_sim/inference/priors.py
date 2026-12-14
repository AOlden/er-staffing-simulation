"""Prior distribution over the ER simulator's calibratable parameters.

Phase 2a calibrates one free parameter per *common* ESI level (2, 3, and 4 --
~18%, ~45%, and ~25% of arrivals respectively): the lognormal `mu` of that
level's service-time distribution (in log-hours). ESI 1 and 5 are deliberately
left out of calibration and held fixed at `SimConfig`'s defaults -- at only
~2% and ~10% of arrivals, a run's mean wait time for those levels is too
noisy a signal (too few patients per observation window) to identify their
`mu` reliably, which SBC catches directly: calibrating all five levels
produces badly non-uniform ranks for ESI 1 specifically, no matter the
training budget, because the problem genuinely isn't identifiable from this
summary statistic at that patient volume. `sigma` stays fixed at
`SimConfig`'s configured value for every level.
"""

import torch
from sbi.utils import BoxUniform

from er_sim.config import SimConfig

CALIBRATED_ESI_LEVELS = (2, 3, 4)
NUM_SERVICE_TIME_PARAMS = len(CALIBRATED_ESI_LEVELS)


def service_time_prior(
    sim_config: SimConfig, half_width: float = 0.25
) -> torch.distributions.Distribution:
    """A `BoxUniform` prior over `(mu_2, mu_3, mu_4)`, centered on `sim_config`'s defaults.

    `half_width` is in log-hours on either side of each level's configured mu.
    Kept well under ~0.3: at `sim_config`'s default rates/staffing, even the
    prior's worst corner (every mu simultaneously at its +half_width extreme,
    scaling every service time by `exp(half_width)`) should stay below 100%
    staff utilization, so prior-predictive draws don't blow up into divergent
    queues that wreck SBI's training (observed in practice with half_width=1.0).
    """
    centers = torch.tensor(
        [sim_config.service_time_by_acuity[esi][0] for esi in CALIBRATED_ESI_LEVELS],
        dtype=torch.float32,
    )
    return BoxUniform(low=centers - half_width, high=centers + half_width)
