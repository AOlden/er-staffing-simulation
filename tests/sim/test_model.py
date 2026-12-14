"""Tests for er_sim.sim.model: ERSimulation end-to-end behavior."""

import numpy as np

from er_sim.sim.arrivals import RateProfile, generate_arrival_times
from er_sim.sim.model import ERSimulation
from er_sim.sim.schedule import StaffSchedule
from er_sim.sim.service import ServiceTimeParams

UNIFORM_ESI = (0.2, 0.2, 0.2, 0.2, 0.2)
SERVICE_PARAMS = {esi: ServiceTimeParams(mu=-1.0, sigma=0.3) for esi in range(1, 6)}


def _ample_profile() -> RateProfile:
    return RateProfile(
        base_rate_per_hour=5.0, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )


def test_deterministic_end_to_end_run_loses_no_patients() -> None:
    seed = 123
    horizon_hours = 24.0
    profile = _ample_profile()

    # Arrival generation is the first thing ERSimulation.run() draws from its
    # rng, so replaying it with a freshly-seeded rng reproduces the exact
    # same arrival times to check against, independent of model.py's internals.
    expected_arrivals = generate_arrival_times(profile, horizon_hours, np.random.default_rng(seed))

    simulation = ERSimulation(
        horizon_hours=horizon_hours,
        drain_hours=24.0,
        num_bays=50,
        rate_profile=profile,
        staff_schedule=StaffSchedule.constant(50),
        esi_probabilities=UNIFORM_ESI,
        service_time_params=SERVICE_PARAMS,
        rng=np.random.default_rng(seed),
    )
    records = simulation.run()

    assert len(records) == len(expected_arrivals)
    assert {r.patient_id for r in records} == set(range(len(expected_arrivals)))

    for record in records:
        assert record.wait_time >= 0.0
        assert record.service_time > 0.0
        assert record.arrival_time == expected_arrivals[record.patient_id]
        assert record.departure_time == record.arrival_time + record.wait_time + record.service_time


def test_priority_is_honored_under_contention() -> None:
    # One bay, one staff member, and only ESI 1 (most urgent) and ESI 5 (least
    # urgent) patients, with arrivals near (but below) service capacity so a
    # queue reliably forms without growing unboundedly: ESI 1 patients should
    # cut the queue and see a much shorter average wait than ESI 5 patients.
    only_esi_1_and_5 = (0.5, 0.0, 0.0, 0.0, 0.5)
    # mean service time = exp(mu + sigma^2/2) = exp(-1.0 + 0.045) ~= 0.385h,
    # i.e. ~2.6 patients/h of capacity; 1.8/h keeps utilization high (~0.7) but stable.
    profile = RateProfile(
        base_rate_per_hour=1.8, hourly_multipliers=(1.0,) * 24, weekday_multipliers=(1.0,) * 7
    )

    simulation = ERSimulation(
        horizon_hours=200.0,
        drain_hours=100.0,
        num_bays=1,
        rate_profile=profile,
        staff_schedule=StaffSchedule.constant(1),
        esi_probabilities=only_esi_1_and_5,
        service_time_params=SERVICE_PARAMS,
        rng=np.random.default_rng(99),
    )
    records = simulation.run()

    esi1_waits = [r.wait_time for r in records if r.acuity == 1]
    esi5_waits = [r.wait_time for r in records if r.acuity == 5]
    assert len(esi1_waits) > 20 and len(esi5_waits) > 20
    assert np.mean(esi1_waits) < np.mean(esi5_waits)
