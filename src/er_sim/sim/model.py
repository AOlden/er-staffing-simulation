"""The core ER discrete-event simulation: one SimPy process per patient.

Each patient arrives, is triaged (ESI assigned), queues for a bay and a staff
member held simultaneously (priority-ordered by ESI), is treated for a
lognormal service duration, then departs. `ERSimulation.run()` drives this for
every arrival drawn from the arrival process and staff schedule, returning the
raw per-patient records that `results.py` summarizes.
"""

from collections.abc import Generator
from dataclasses import dataclass

import numpy as np
import simpy

from er_sim.sim.arrivals import RateProfile, generate_arrival_times
from er_sim.sim.resources import create_resources
from er_sim.sim.schedule import StaffSchedule, run_schedule
from er_sim.sim.service import ServiceTimeParams, sample_service_time
from er_sim.sim.triage import assign_acuity


@dataclass(frozen=True)
class PatientRecord:
    """Outcome of one patient's trip through the simulation."""

    patient_id: int
    arrival_time: float
    acuity: int
    wait_time: float
    service_time: float
    departure_time: float


@dataclass
class ERSimulation:
    """One fully-configured ER simulation run."""

    horizon_hours: float
    drain_hours: float
    num_bays: int
    rate_profile: RateProfile
    staff_schedule: StaffSchedule
    esi_probabilities: tuple[float, float, float, float, float]
    service_time_params: dict[int, ServiceTimeParams]
    rng: np.random.Generator

    def run(self) -> list[PatientRecord]:
        """Run the simulation once and return every patient's record.

        `drain_hours` of extra simulated time run past `horizon_hours` so
        patients who arrived near the end of the horizon still get to finish
        treatment rather than being cut off mid-service.
        """
        env = simpy.Environment()

        # simpy.Resource rejects capacity <= 0 in __init__, but an hour with
        # zero on-duty staff is a legitimate schedule -- start at capacity 1
        # and immediately overwrite the backing `_capacity` (capacity itself
        # is a read-only property), which bypasses that constructor-only check.
        resources = create_resources(env, num_bays=self.num_bays, num_staff=1)
        resources.staff._capacity = self.staff_schedule.staff_at(0.0)
        env.process(run_schedule(env, resources, self.staff_schedule))

        arrival_times = generate_arrival_times(self.rate_profile, self.horizon_hours, self.rng)
        records: list[PatientRecord] = []

        def patient_process(patient_id: int, arrival_time: float) -> Generator[simpy.Event]:
            acuity = assign_acuity(self.rng, self.esi_probabilities)
            with (
                resources.bay.request(priority=acuity) as bay_req,
                resources.staff.request(priority=acuity) as staff_req,
            ):
                yield bay_req & staff_req
                wait_time = env.now - arrival_time
                service_time = sample_service_time(self.rng, self.service_time_params, acuity)
                yield env.timeout(service_time)
                records.append(
                    PatientRecord(
                        patient_id=patient_id,
                        arrival_time=arrival_time,
                        acuity=acuity,
                        wait_time=wait_time,
                        service_time=service_time,
                        departure_time=env.now,
                    )
                )

        def arrivals_driver() -> Generator[simpy.Event]:
            for patient_id, arrival_time in enumerate(arrival_times):
                yield env.timeout(arrival_time - env.now)
                env.process(patient_process(patient_id, arrival_time))

        env.process(arrivals_driver())
        env.run(until=self.horizon_hours + self.drain_hours)
        return records
