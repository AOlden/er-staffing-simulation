"""Tests for er_sim.dashboard.data_access: artifact round-trips + missing-artifact errors.

Mirrors `tests/inference/test_posterior_io.py`'s tiny-posterior pattern for
the one artifact (the posterior) that's expensive to produce; the others
(forecaster, optimize trials, validation results) are cheap enough to build
directly for a fixture.
"""

import dataclasses
import json
from pathlib import Path

import optuna
import pandas as pd
import pytest

from er_sim.config import AppConfig, ArtifactsConfig, InferenceConfig
from er_sim.dashboard.data_access import (
    ArtifactNotFoundError,
    load_cached_forecaster,
    load_cached_optimization,
    load_cached_posterior,
    load_cached_validation,
)
from er_sim.forecast.model import ArrivalForecaster, save_forecaster
from er_sim.inference.calibrate import calibrate
from er_sim.inference.posterior_io import save_posterior
from er_sim.inference.simulator_adapter import summary_stats_to_tensor
from er_sim.optimize.report import best_policy_summary, study_to_dataframe
from er_sim.sim.runner import run_simulation
from er_sim.validation.backtest import BacktestResult
from er_sim.validation.sensitivity import SensitivityResult

TINY_NUM_SIMULATIONS = 30


def _cfg(tmp_path: Path) -> AppConfig:
    return AppConfig(
        artifacts=ArtifactsConfig(
            posterior_path=tmp_path / "posterior.pkl",
            forecaster_path=tmp_path / "forecaster.joblib",
            optimize_trials_path=tmp_path / "trials.csv",
            best_policy_path=tmp_path / "best_policy.json",
            sensitivity_path=tmp_path / "sensitivity.json",
            backtest_path=tmp_path / "backtest.json",
        )
    )


def test_load_cached_posterior_raises_with_helpful_message_when_missing(tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError, match="er-sim calibrate"):
        load_cached_posterior(_cfg(tmp_path))


def test_load_cached_posterior_round_trips(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    inference_cfg = cfg.model_copy(update={"inference": InferenceConfig(num_simulations=30)})
    x_obs = summary_stats_to_tensor(run_simulation(inference_cfg, seed=1))
    posterior = calibrate(inference_cfg, x_obs, seed=0)

    save_posterior(posterior, cfg.artifacts.posterior_path)

    loaded = load_cached_posterior(cfg)
    assert loaded is not None


def test_load_cached_forecaster_raises_with_helpful_message_when_missing(tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError, match="er-sim forecast"):
        load_cached_forecaster(_cfg(tmp_path))


def test_load_cached_forecaster_round_trips(tmp_path: Path) -> None:
    from datetime import datetime

    import numpy as np

    from er_sim.data.synthetic import generate_hourly_arrivals
    from er_sim.sim.arrivals import RateProfile

    profile = RateProfile(
        base_rate_per_hour=5.0,
        hourly_multipliers=tuple(1.0 for _ in range(24)),
        weekday_multipliers=tuple(1.0 for _ in range(7)),
    )
    arrivals = generate_hourly_arrivals(
        profile, start=datetime(2024, 1, 1), num_hours=24 * 14, rng=np.random.default_rng(0)
    )
    forecaster = ArrivalForecaster(random_state=0).fit(arrivals)

    cfg = _cfg(tmp_path)
    save_forecaster(forecaster, cfg.artifacts.forecaster_path)

    loaded = load_cached_forecaster(cfg)
    assert isinstance(loaded, ArrivalForecaster)
    assert loaded.to_rate_profile().base_rate_per_hour > 0


def test_load_cached_optimization_raises_with_helpful_message_when_missing(tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError, match="er-sim optimize"):
        load_cached_optimization(_cfg(tmp_path))


def test_load_cached_optimization_round_trips(tmp_path: Path) -> None:
    def objective(trial: optuna.Trial) -> float:
        return float((trial.suggest_int("x", 0, 10) - 3) ** 2)

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=5)

    cfg = _cfg(tmp_path)
    study_to_dataframe(study).to_csv(cfg.artifacts.optimize_trials_path, index=False)
    best_policy = best_policy_summary(study)
    cfg.artifacts.best_policy_path.write_text(json.dumps(best_policy))

    artifacts = load_cached_optimization(cfg)
    assert isinstance(artifacts.trials, pd.DataFrame)
    assert len(artifacts.trials) == 5
    assert artifacts.best_policy == best_policy


def test_load_cached_validation_raises_with_helpful_message_when_missing(tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError, match="er-sim validate"):
        load_cached_validation(_cfg(tmp_path))


def test_load_cached_validation_round_trips(tmp_path: Path) -> None:
    sensitivity = SensitivityResult(parameter_names=("a", "b"), output_range=(1.0, 5.0))
    backtest_result = BacktestResult(
        predicted_mean={"mean_wait_time": 10.0},
        actual={"mean_wait_time": 12.0},
        mae={"mean_wait_time": 2.0},
        crps={"mean_wait_time": 1.5},
        covered={"mean_wait_time": True},
    )

    cfg = _cfg(tmp_path)
    cfg.artifacts.sensitivity_path.write_text(json.dumps(dataclasses.asdict(sensitivity)))
    cfg.artifacts.backtest_path.write_text(json.dumps(dataclasses.asdict(backtest_result)))

    artifacts = load_cached_validation(cfg)
    assert artifacts.sensitivity == sensitivity
    assert artifacts.backtest == backtest_result
