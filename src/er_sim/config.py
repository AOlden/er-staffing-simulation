"""Typed configuration for every pipeline stage.

Each stage of the pipeline (simulate, calibrate, forecast, optimize, validate,
dashboard) gets its own pydantic model here, nested under one root `AppConfig`. A
single YAML file (see configs/default.yaml) is loaded once via `load_config` and
passed to whichever CLI subcommand needs it, so there is exactly one place that
defines what a valid pipeline configuration looks like and one place that validates
it (rather than every module parsing its own slice of a dict by hand).

The per-stage models below are intentionally minimal placeholders for fields each
stage's module is expected to need; they will grow as each phase in docs/plan.md is
actually implemented. Keeping them here now (rather than inventing them later inside
each module) means `cli.py` and `configs/default.yaml` have something concrete to
validate against from Phase 0 onward, instead of being retrofitted once the modules
exist.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator


class SimConfig(BaseModel):
    """Parameters for the core discrete-event simulator (src/er_sim/sim/).

    Kept as plain, sim-domain-agnostic fields (tuples/dicts of floats) rather
    than importing dataclasses from `sim/` -- `sim/runner.py` is the one place
    that translates these into the domain objects (`RateProfile`,
    `StaffSchedule`, `ServiceTimeParams`) the simulator actually uses.
    """

    horizon_hours: float = 24.0
    drain_hours: float = 24.0
    num_bays: int = 10
    num_staff: int = 8

    base_arrival_rate_per_hour: float = 5.0
    hourly_arrival_multipliers: tuple[float, ...] = (
        0.4,
        0.3,
        0.3,
        0.3,
        0.3,
        0.4,
        0.5,
        0.7,
        0.9,
        1.1,
        1.2,
        1.3,
        1.3,
        1.3,
        1.3,
        1.3,
        1.2,
        1.2,
        1.1,
        1.0,
        0.9,
        0.7,
        0.6,
        0.5,
    )
    weekday_arrival_multipliers: tuple[float, float, float, float, float, float, float] = (
        1.1,
        1.0,
        1.0,
        1.0,
        1.0,
        1.05,
        1.1,
    )

    esi_probabilities: tuple[float, float, float, float, float] = (0.02, 0.18, 0.45, 0.25, 0.10)

    # None = constant staffing; otherwise 24 hour-of-day multipliers on num_staff.
    staff_schedule_multipliers: tuple[float, ...] | None = None

    # ESI level -> (mu, sigma) of a lognormal service time in log-hours.
    service_time_by_acuity: dict[int, tuple[float, float]] = {
        1: (0.916, 0.4),
        2: (0.693, 0.4),
        3: (0.262, 0.35),
        4: (-0.223, 0.3),
        5: (-0.693, 0.3),
    }

    @field_validator("hourly_arrival_multipliers")
    @classmethod
    def _check_hourly_length(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if len(v) != 24:
            raise ValueError("hourly_arrival_multipliers must have exactly 24 entries")
        return v

    @field_validator("staff_schedule_multipliers")
    @classmethod
    def _check_staff_schedule_length(cls, v: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if v is not None and len(v) != 24:
            raise ValueError("staff_schedule_multipliers must have exactly 24 entries")
        return v

    @field_validator("esi_probabilities")
    @classmethod
    def _check_esi_probabilities(
        cls, v: tuple[float, float, float, float, float]
    ) -> tuple[float, float, float, float, float]:
        if abs(sum(v) - 1.0) > 1e-6:
            raise ValueError(f"esi_probabilities must sum to 1.0, got {sum(v)}")
        return v

    @field_validator("service_time_by_acuity")
    @classmethod
    def _check_service_time_acuities(
        cls, v: dict[int, tuple[float, float]]
    ) -> dict[int, tuple[float, float]]:
        if set(v.keys()) != {1, 2, 3, 4, 5}:
            raise ValueError("service_time_by_acuity must have exactly keys 1-5 (ESI levels)")
        return v


class DataConfig(BaseModel):
    """Parameters for data acquisition/loading (src/er_sim/data/)."""

    nhamcs_year: int = 2022
    raw_dir: Path = Path("data/raw")


class ForecastConfig(BaseModel):
    """Parameters for the arrival-rate forecaster (src/er_sim/forecast/)."""

    use_xgboost: bool = False


class InferenceConfig(BaseModel):
    """Parameters for sbi-based calibration of service-time posteriors (src/er_sim/inference/)."""

    num_simulations: int = 1000


class OptimizeConfig(BaseModel):
    """Parameters for the Optuna staffing-policy search (src/er_sim/optimize/)."""

    n_trials: int = 50
    storage_url: str | None = None

    # Staffing-policy search space: Optuna samples within these bounds.
    num_bays_range: tuple[int, int] = (4, 20)
    staff_per_shift_range: tuple[int, int] = (2, 20)

    # How many posterior service-time samples each trial averages its
    # objective over -- a fixed Monte Carlo batch shared by every trial in
    # the study, so trials are only comparable because of their staffing
    # policy, not because of which draws they happened to get.
    num_posterior_samples: int = 20

    # Linear staffing-cost weights, in the same units as mean wait time
    # (hours -- sim/'s own native unit) so they trade off directly against
    # it in the objective.
    cost_per_bay: float = 10.0
    cost_per_staff_shift: float = 5.0


class ValidationConfig(BaseModel):
    """Parameters for backtesting, SBC, and sensitivity analysis (src/er_sim/validation/)."""

    holdout_months: int = 2


class DashboardConfig(BaseModel):
    """Parameters for the Streamlit demo app (src/er_sim/dashboard/)."""

    port: int = 8501


class ArtifactsConfig(BaseModel):
    """Paths where `calibrate`/`forecast`/`optimize`/`validate` cache their results.

    `dashboard/` reads from these paths rather than recomputing anything
    itself -- calibrating a posterior, training the forecaster, and running
    an Optuna study are all expensive, so the dashboard's job is to display
    whatever a prior pipeline run already produced, not to reproduce it.
    """

    posterior_path: Path = Path("artifacts/posterior.pkl")
    forecaster_path: Path = Path("artifacts/forecaster.joblib")
    optimize_trials_path: Path = Path("artifacts/optimize_trials.csv")
    best_policy_path: Path = Path("artifacts/best_policy.json")
    sensitivity_path: Path = Path("artifacts/sensitivity.json")
    backtest_path: Path = Path("artifacts/backtest.json")


class AppConfig(BaseModel):
    """Root configuration object: one `seed` shared by every stage, plus one sub-config per stage.

    A single shared seed (rather than a per-stage seed) is deliberate: it's what lets
    an entire pipeline run be exactly reproduced from one number, which the
    simulation-based-calibration tests in Phase 2a depend on.
    """

    seed: int = 42
    sim: SimConfig = SimConfig()
    data: DataConfig = DataConfig()
    forecast: ForecastConfig = ForecastConfig()
    inference: InferenceConfig = InferenceConfig()
    optimize: OptimizeConfig = OptimizeConfig()
    validation: ValidationConfig = ValidationConfig()
    dashboard: DashboardConfig = DashboardConfig()
    artifacts: ArtifactsConfig = ArtifactsConfig()


def load_config(path: Path) -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    raw = yaml.safe_load(path.read_text())
    return AppConfig.model_validate(raw or {})
