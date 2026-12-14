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
from er_sim.inference.calibrate import calibrate as calibrate_posterior_against
from er_sim.inference.posterior_io import sample_posterior
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS
from er_sim.inference.simulator_adapter import summary_stats_to_tensor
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
    """Calibrate service-time posteriors with sbi against synthetic ground truth.

    Real observed wait-time data lands in Phase 3; until then, `x_obs` comes
    from running the simulator once at `config`'s own nominal parameters, so
    this command demonstrates the full calibrate loop end-to-end.
    """
    cfg = _load(config, seed)
    x_obs = summary_stats_to_tensor(run_simulation(cfg))
    posterior = calibrate_posterior_against(cfg, x_obs, seed=cfg.seed)
    samples = sample_posterior(posterior, n=1000)
    typer.echo("Posterior mean service-time mu by ESI level (log-hours):")
    for esi, mean_mu in zip(CALIBRATED_ESI_LEVELS, samples.mean(dim=0).tolist(), strict=True):
        typer.echo(f"  ESI {esi}: {mean_mu:.3f}")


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
