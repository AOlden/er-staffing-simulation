"""Load pipeline artifacts cached by `calibrate`/`forecast`/`optimize`/`validate`.

Each loader raises `ArtifactNotFoundError` -- naming the CLI command that
produces the missing file -- rather than letting a bare `FileNotFoundError`
surface, so `app.py` can show a specific, actionable message per section
instead of crashing the whole page when one pipeline stage hasn't been run
yet.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sbi.inference.posteriors.base_posterior import NeuralPosterior

from er_sim.config import AppConfig
from er_sim.forecast.model import ArrivalForecaster, load_forecaster
from er_sim.inference.posterior_io import load_posterior
from er_sim.validation.backtest import BacktestResult
from er_sim.validation.sensitivity import SensitivityResult


class ArtifactNotFoundError(RuntimeError):
    """A cached artifact is missing; the message names the command that produces it."""


@dataclass(frozen=True)
class OptimizeArtifacts:
    """`optimize/report.py`'s plain results, as cached by the CLI's `optimize` command."""

    trials: pd.DataFrame
    best_policy: dict[str, float]


@dataclass(frozen=True)
class ValidationArtifacts:
    """Sensitivity and backtest results, as cached by the CLI's `validate` command."""

    sensitivity: SensitivityResult
    backtest: BacktestResult


def _require(path: Path, command: str) -> None:
    if not path.exists():
        raise ArtifactNotFoundError(f"No artifact found at {path} -- run `er-sim {command}` first.")


def load_cached_posterior(config: AppConfig) -> NeuralPosterior:
    """The service-time posterior saved by the CLI's `calibrate` command."""
    path = config.artifacts.posterior_path
    _require(path, "calibrate")
    return load_posterior(path)


def load_cached_forecaster(config: AppConfig) -> ArrivalForecaster:
    """The arrival-rate forecaster saved by the CLI's `forecast` command."""
    path = config.artifacts.forecaster_path
    _require(path, "forecast")
    return load_forecaster(path)


def load_cached_optimization(config: AppConfig) -> OptimizeArtifacts:
    """The Optuna study results saved by the CLI's `optimize` command."""
    trials_path = config.artifacts.optimize_trials_path
    best_policy_path = config.artifacts.best_policy_path
    _require(trials_path, "optimize")
    _require(best_policy_path, "optimize")
    return OptimizeArtifacts(
        trials=pd.read_csv(trials_path),
        best_policy=json.loads(best_policy_path.read_text()),
    )


def load_cached_validation(config: AppConfig) -> ValidationArtifacts:
    """The sensitivity/backtest results saved by the CLI's `validate` command."""
    sensitivity_path = config.artifacts.sensitivity_path
    backtest_path = config.artifacts.backtest_path
    _require(sensitivity_path, "validate")
    _require(backtest_path, "validate")

    sensitivity_data = json.loads(sensitivity_path.read_text())
    sensitivity = SensitivityResult(
        parameter_names=tuple(sensitivity_data["parameter_names"]),
        output_range=tuple(sensitivity_data["output_range"]),
    )
    backtest = BacktestResult(**json.loads(backtest_path.read_text()))
    return ValidationArtifacts(sensitivity=sensitivity, backtest=backtest)
