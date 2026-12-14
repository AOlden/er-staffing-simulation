"""Command-line entrypoint: one subcommand per pipeline stage.

This is the single place a user (or CI, or a notebook via subprocess) drives the
pipeline from. Each subcommand below corresponds to one phase in docs/plan.md and is
meant to stay a thin wrapper around that phase's module — e.g. `run-sim` will end up
calling `er_sim.sim.runner.run_simulation(...)` and nothing else. Subcommands for
phases that don't exist yet raise a clear NotImplementedError rather than silently
doing nothing, so running `er-sim forecast` before Phase 2b lands fails loudly instead
of looking like it succeeded.
"""

from pathlib import Path

import typer

from er_sim.config import AppConfig, load_config
from er_sim.logging_config import configure_logging
from er_sim.sim.runner import run_simulation

app = typer.Typer(help="er-sim: ER staffing discrete-event simulation pipeline.")


def _load(config: Path, seed: int | None) -> AppConfig:
    configure_logging()
    cfg = load_config(config)
    if seed is not None:
        cfg = cfg.model_copy(update={"seed": seed})
    return cfg


ConfigOption = typer.Option(
    Path("configs/default.yaml"), "--config", help="Path to a pipeline config YAML file."
)
SeedOption = typer.Option(None, "--seed", help="Override the config's seed.")


@app.command("fetch-data")
def fetch_data(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Download/prepare NHAMCS (and optionally Synthea) data. Implemented in Phase 3."""
    _load(config, seed)
    raise NotImplementedError("fetch-data is implemented in Phase 3 (src/er_sim/data/).")


@app.command("run-sim")
def run_sim(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Run the discrete-event ER simulator and print its summary stats."""
    cfg = _load(config, seed)
    result = run_simulation(cfg)
    for key, value in result.summary_stats().items():
        typer.echo(f"{key}: {value:.3f}")


@app.command("forecast")
def forecast(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Train/apply the arrival-rate forecaster. Implemented in Phase 2b."""
    _load(config, seed)
    raise NotImplementedError("forecast is implemented in Phase 2b (src/er_sim/forecast/).")


@app.command("calibrate")
def calibrate(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Infer service-time posteriors with sbi. Implemented in Phase 2a."""
    _load(config, seed)
    raise NotImplementedError("calibrate is implemented in Phase 2a (src/er_sim/inference/).")


@app.command("optimize")
def optimize(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Search staffing policies with Optuna. Implemented in Phase 4."""
    _load(config, seed)
    raise NotImplementedError("optimize is implemented in Phase 4 (src/er_sim/optimize/).")


@app.command("validate")
def validate(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Run backtest/SBC/sensitivity validation. Implemented in Phases 2a and 5."""
    _load(config, seed)
    raise NotImplementedError("validate is implemented in Phases 2a/5 (src/er_sim/validation/).")


@app.command("dashboard")
def dashboard(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Launch the Streamlit demo dashboard. Implemented in Phase 6."""
    _load(config, seed)
    raise NotImplementedError("dashboard is implemented in Phase 6 (src/er_sim/dashboard/).")


if __name__ == "__main__":
    app()
