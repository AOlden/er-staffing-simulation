"""Simulation output: raw patient records plus summary statistics.

`SimulationResult` is the `x` that `inference/` (Phase 2a) calibrates
service-time posteriors against and that `forecast/` (Phase 2b) validates its
rate profile against, so its summary-stat fields are kept simple and stable
rather than tied to any one downstream stage's needs.
"""

from dataclasses import dataclass

import numpy as np

from er_sim.sim.model import PatientRecord


@dataclass(frozen=True)
class SimulationResult:
    patients: tuple[PatientRecord, ...]

    @property
    def num_patients(self) -> int:
        return len(self.patients)

    @property
    def wait_times(self) -> np.ndarray:
        return np.array([p.wait_time for p in self.patients])

    def mean_wait_time(self) -> float:
        if not self.patients:
            return 0.0
        return float(np.mean(self.wait_times))

    def wait_time_by_acuity(self) -> dict[int, float]:
        """Mean wait time grouped by ESI level, for acuities with >=1 patient."""
        by_acuity: dict[int, list[float]] = {}
        for patient in self.patients:
            by_acuity.setdefault(patient.acuity, []).append(patient.wait_time)
        return {acuity: float(np.mean(waits)) for acuity, waits in by_acuity.items()}

    def summary_stats(self) -> dict[str, float]:
        """Flat scalar summary -- the vector `inference/` treats as the sim's `x`."""
        stats = {
            "num_patients": float(self.num_patients),
            "mean_wait_time": self.mean_wait_time(),
        }
        by_acuity = self.wait_time_by_acuity()
        for esi in range(1, 6):
            stats[f"mean_wait_esi_{esi}"] = by_acuity.get(esi, 0.0)
        return stats
