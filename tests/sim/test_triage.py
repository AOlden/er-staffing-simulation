"""Tests for er_sim.sim.triage: ESI acuity assignment."""

import numpy as np

from er_sim.sim.triage import ESI_LEVELS, assign_acuity


def test_assign_acuity_returns_valid_esi_level() -> None:
    rng = np.random.default_rng(0)
    uniform = (0.2, 0.2, 0.2, 0.2, 0.2)
    for _ in range(100):
        assert assign_acuity(rng, uniform) in ESI_LEVELS


def test_assign_acuity_respects_degenerate_distribution() -> None:
    rng = np.random.default_rng(0)
    only_esi_3 = (0.0, 0.0, 1.0, 0.0, 0.0)
    assert all(assign_acuity(rng, only_esi_3) == 3 for _ in range(50))


def test_assign_acuity_deterministic_with_seed() -> None:
    uniform = (0.2, 0.2, 0.2, 0.2, 0.2)
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    first = [assign_acuity(rng_a, uniform) for _ in range(20)]
    second = [assign_acuity(rng_b, uniform) for _ in range(20)]
    assert first == second
