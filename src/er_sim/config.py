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
from pydantic import BaseModel


class SimConfig(BaseModel):
    """Parameters for the core discrete-event simulator (src/er_sim/sim/)."""

    horizon_hours: float = 24.0
    num_bays: int = 10
    num_staff: int = 8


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


class ValidationConfig(BaseModel):
    """Parameters for backtesting, SBC, and sensitivity analysis (src/er_sim/validation/)."""

    holdout_months: int = 2


class DashboardConfig(BaseModel):
    """Parameters for the Streamlit demo app (src/er_sim/dashboard/)."""

    port: int = 8501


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


def load_config(path: Path) -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    raw = yaml.safe_load(path.read_text())
    return AppConfig.model_validate(raw or {})
