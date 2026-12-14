"""Tests for er_sim.sim.runner: the run_simulation entrypoint."""

from er_sim.config import AppConfig
from er_sim.sim.results import SimulationResult
from er_sim.sim.runner import run_simulation


def test_run_simulation_returns_sane_result() -> None:
    result = run_simulation(AppConfig(), seed=1)
    assert isinstance(result, SimulationResult)
    assert result.num_patients > 0
    assert result.mean_wait_time() >= 0.0


def test_run_simulation_is_reproducible_for_a_fixed_seed() -> None:
    first = run_simulation(AppConfig(), seed=42)
    second = run_simulation(AppConfig(), seed=42)
    assert first.patients == second.patients


def test_run_simulation_seed_argument_overrides_config_seed() -> None:
    cfg = AppConfig(seed=1)
    via_config_seed = run_simulation(AppConfig(seed=2))
    via_override = run_simulation(cfg, seed=2)
    assert via_config_seed.patients == via_override.patients


def test_different_seeds_produce_different_results() -> None:
    first = run_simulation(AppConfig(), seed=1)
    second = run_simulation(AppConfig(), seed=2)
    assert first.patients != second.patients
