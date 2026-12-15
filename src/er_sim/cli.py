"""Command-line entrypoint: one subcommand per pipeline stage.

This is the single place a user (or CI, or a notebook via subprocess) drives the
pipeline from. Each subcommand below corresponds to one phase in docs/plan.md and is
meant to stay a thin wrapper around that phase's module — e.g. `run-sim` calls
`er_sim.sim.runner.run_simulation(...)` and nothing else. Subcommands for phases
that don't exist yet raise a clear NotImplementedError rather than silently doing
nothing, so running them early fails loudly instead of looking like it succeeded.
"""

from pathlib import Path

import typer

from er_sim.config import AppConfig, load_config
from er_sim.data.derive import derive_esi_probabilities, derive_rate_profile, derive_wait_time_stats
from er_sim.data.nhamcs import load as load_nhamcs
from er_sim.forecast.train import train_forecaster
from er_sim.inference.calibrate import calibrate as calibrate_posterior_against
from er_sim.inference.posterior_io import sample_posterior
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS
from er_sim.inference.simulator_adapter import summary_stats_to_tensor
from er_sim.logging_config import configure_logging
from er_sim.optimize.report import best_policy_summary
from er_sim.optimize.search import run_optimization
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
    """Download NHAMCS and print the real arrival-rate shape and wait-time stats it derives.

    NHAMCS has no date-level granularity (see docs/nhamcs_notes.md), so the
    derived rate profile only overrides the *shape* of config.sim's
    hourly/weekday multipliers -- base_arrival_rate_per_hour stays config's
    own value, since NHAMCS's weights are a national total, not this one
    simulated ED's volume.
    """
    cfg = _load(config, seed)
    visits = load_nhamcs(cfg.data.raw_dir)

    rate_profile = derive_rate_profile(
        visits, base_rate_per_hour=cfg.sim.base_arrival_rate_per_hour
    )
    typer.echo("Derived hourly_multipliers:")
    for hour, multiplier in enumerate(rate_profile.hourly_multipliers):
        typer.echo(f"  {hour:02d}:00  {multiplier:.3f}")
    typer.echo("Derived weekday_multipliers (0=Mon):")
    for day, multiplier in enumerate(rate_profile.weekday_multipliers):
        typer.echo(f"  {day}: {multiplier:.3f}")

    typer.echo("Derived esi_probabilities:")
    for esi, probability in enumerate(derive_esi_probabilities(visits), start=1):
        typer.echo(f"  ESI {esi}: {probability:.3f}")

    typer.echo("Derived wait-time stats (minutes):")
    for key, value in derive_wait_time_stats(visits).items():
        typer.echo(f"  {key}: {value:.3f}")


@app.command("run-sim")
def run_sim(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Run the discrete-event ER simulator and print its summary stats."""
    cfg = _load(config, seed)
    result = run_simulation(cfg)
    for key, value in result.summary_stats().items():
        typer.echo(f"{key}: {value:.3f}")


@app.command("forecast")
def forecast(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Train the arrival-rate forecaster on synthetic data and print its rate profile.

    Training data comes from `data.synthetic`, shaped by `config.sim`'s own
    rate profile -- NHAMCS (`fetch-data`) has no date-level granularity to
    train a timestamped forecaster on (see docs/nhamcs_notes.md), so real
    data plugs in as a direct `RateProfile` shape override via
    `data.derive.derive_rate_profile` instead, not as training rows here.
    """
    cfg = _load(config, seed)
    forecaster = train_forecaster(cfg, seed=cfg.seed)
    rate_profile = forecaster.to_rate_profile()
    typer.echo(f"base_rate_per_hour: {rate_profile.base_rate_per_hour:.3f}")
    typer.echo("hourly_multipliers:")
    for hour, multiplier in enumerate(rate_profile.hourly_multipliers):
        typer.echo(f"  {hour:02d}:00  {multiplier:.3f}")
    typer.echo("weekday_multipliers (0=Mon):")
    for day, multiplier in enumerate(rate_profile.weekday_multipliers):
        typer.echo(f"  {day}: {multiplier:.3f}")


@app.command("calibrate")
def calibrate(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Calibrate service-time posteriors with sbi against synthetic ground truth.

    `x_obs` comes from running the simulator once at `config`'s own nominal
    parameters; swap in `data.derive.derive_wait_time_stats`' real NHAMCS
    output (see `fetch-data`) to calibrate against observed wait times
    instead.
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
    """Search staffing policies with Optuna, robust to service-time uncertainty.

    `x_obs`/the posterior come from the same synthetic calibrate loop
    `calibrate` demonstrates; swap in real NHAMCS wait-time stats (see
    `fetch-data`) to calibrate against observed data instead.
    """
    cfg = _load(config, seed)
    x_obs = summary_stats_to_tensor(run_simulation(cfg))
    posterior = calibrate_posterior_against(cfg, x_obs, seed=cfg.seed)
    posterior_samples = sample_posterior(posterior, n=cfg.optimize.num_posterior_samples)

    study = run_optimization(cfg, posterior_samples, seed=cfg.seed)
    typer.echo("Best staffing policy found:")
    for key, value in best_policy_summary(study).items():
        typer.echo(f"  {key}: {value:.3f}")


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
