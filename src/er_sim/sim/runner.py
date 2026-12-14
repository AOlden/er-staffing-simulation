"""Single entrypoint downstream code treats as "the simulator".

Every other module (inference/, optimize/, validation/, the CLI's `run-sim`
subcommand) calls `run_simulation(config, seed)` rather than constructing
`ERSimulation` directly, so changes to the simulation's internals never need
to ripple beyond this file.
"""

import numpy as np

from er_sim.config import AppConfig
from er_sim.sim.arrivals import RateProfile
from er_sim.sim.model import ERSimulation
from er_sim.sim.results import SimulationResult
from er_sim.sim.schedule import StaffSchedule
from er_sim.sim.service import ServiceTimeParams


def run_simulation(config: AppConfig, seed: int | None = None) -> SimulationResult:
    """Run the ER simulator once and return its summarized result.

    `seed` overrides `config.seed` when given, matching the CLI's `--seed`.
    """
    sim_cfg = config.sim
    rng = np.random.default_rng(seed if seed is not None else config.seed)

    rate_profile = RateProfile(
        base_rate_per_hour=sim_cfg.base_arrival_rate_per_hour,
        hourly_multipliers=sim_cfg.hourly_arrival_multipliers,
        weekday_multipliers=sim_cfg.weekday_arrival_multipliers,
    )
    staff_schedule = StaffSchedule.from_multipliers(
        num_staff=sim_cfg.num_staff, multipliers=sim_cfg.staff_schedule_multipliers
    )
    service_time_params = {
        esi: ServiceTimeParams(mu=mu, sigma=sigma)
        for esi, (mu, sigma) in sim_cfg.service_time_by_acuity.items()
    }

    simulation = ERSimulation(
        horizon_hours=sim_cfg.horizon_hours,
        drain_hours=sim_cfg.drain_hours,
        num_bays=sim_cfg.num_bays,
        rate_profile=rate_profile,
        staff_schedule=staff_schedule,
        esi_probabilities=sim_cfg.esi_probabilities,
        service_time_params=service_time_params,
        rng=rng,
    )
    patients = simulation.run()
    return SimulationResult(patients=tuple(patients))
