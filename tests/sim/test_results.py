"""Tests for er_sim.sim.results: SimulationResult summary statistics."""

from er_sim.sim.model import PatientRecord
from er_sim.sim.results import SimulationResult


def _patient(patient_id: int, acuity: int, wait_time: float) -> PatientRecord:
    return PatientRecord(
        patient_id=patient_id,
        arrival_time=0.0,
        acuity=acuity,
        wait_time=wait_time,
        service_time=1.0,
        departure_time=1.0 + wait_time,
    )


def test_empty_result_has_zeroed_stats() -> None:
    result = SimulationResult(patients=())
    assert result.num_patients == 0
    assert result.mean_wait_time() == 0.0
    assert result.wait_time_by_acuity() == {}


def test_mean_wait_time_averages_across_patients() -> None:
    result = SimulationResult(patients=(_patient(0, 1, 2.0), _patient(1, 1, 4.0)))
    assert result.mean_wait_time() == 3.0


def test_wait_time_by_acuity_groups_correctly() -> None:
    result = SimulationResult(
        patients=(_patient(0, 1, 2.0), _patient(1, 1, 4.0), _patient(2, 5, 10.0))
    )
    by_acuity = result.wait_time_by_acuity()
    assert by_acuity == {1: 3.0, 5: 10.0}


def test_summary_stats_fills_missing_acuities_with_zero() -> None:
    result = SimulationResult(patients=(_patient(0, 3, 6.0),))
    stats = result.summary_stats()
    assert stats["num_patients"] == 1.0
    assert stats["mean_wait_time"] == 6.0
    assert stats["mean_wait_esi_3"] == 6.0
    for esi in (1, 2, 4, 5):
        assert stats[f"mean_wait_esi_{esi}"] == 0.0
