"""Command-line entrypoint: one subcommand per pipeline stage.

This is the single place a user (or CI, or a notebook via subprocess) drives the
pipeline from. Each subcommand below corresponds to one phase in docs/plan.md and is
meant to stay a thin wrapper around that phase's module — e.g. `run-sim` calls
`er_sim.sim.runner.run_simulation(...)` and nothing else. Subcommands for phases
that don't exist yet raise a clear NotImplementedError rather than silently doing
nothing, so running them early fails loudly instead of looking like it succeeded.
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import typer

from er_sim.config import AppConfig, load_config
from er_sim.data.derive import derive_esi_probabilities, derive_rate_profile, derive_wait_time_stats
from er_sim.data.nhamcs import load as load_nhamcs
from er_sim.forecast.model import save_forecaster
from er_sim.forecast.train import train_forecaster
from er_sim.inference.calibrate import calibrate as calibrate_posterior_against
from er_sim.inference.posterior_io import sample_posterior, save_posterior
from er_sim.inference.priors import CALIBRATED_ESI_LEVELS
from er_sim.inference.simulator_adapter import summary_stats_to_tensor
from er_sim.logging_config import configure_logging
from er_sim.optimize.report import best_policy_summary, study_to_dataframe
from er_sim.optimize.search import run_optimization
from er_sim.sim.runner import run_simulation
from er_sim.validation.backtest import backtest, split_by_month
from er_sim.validation.sensitivity import (
    mean_wait_objective,
    run_oat_sensitivity,
    service_time_mu_names,
)

app = typer.Typer(help="er-sim: ER staffing discrete-event simulation pipeline.")

_DASHBOARD_APP_PATH = Path(__file__).resolve().parent / "dashboard" / "app.py"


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

    typer.echo("Derived wait-time stats (hours -- sim/'s own native unit):")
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

    save_forecaster(forecaster, cfg.artifacts.forecaster_path)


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

    cfg.artifacts.posterior_path.parent.mkdir(parents=True, exist_ok=True)
    save_posterior(posterior, cfg.artifacts.posterior_path)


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
    best_policy = best_policy_summary(study)
    typer.echo("Best staffing policy found:")
    for key, value in best_policy.items():
        typer.echo(f"  {key}: {value:.3f}")

    cfg.artifacts.optimize_trials_path.parent.mkdir(parents=True, exist_ok=True)
    study_to_dataframe(study).to_csv(cfg.artifacts.optimize_trials_path, index=False)
    cfg.artifacts.best_policy_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.artifacts.best_policy_path.write_text(json.dumps(best_policy))


@app.command("validate")
def validate(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Run OAT sensitivity analysis and a real-data backtest.

    SBC (Phase 2a) is exercised by the test suite, not this command --
    checking the posterior's own calibration against simulated ground
    truths isn't something a production run needs to redo. Sensitivity
    runs against `config.sim`'s own baseline parameters; the backtest
    downloads NHAMCS (if not already cached -- see `fetch-data`) and holds
    out `config.validation.holdout_months`.
    """
    cfg = _load(config, seed)

    baseline = torch.tensor(
        [cfg.sim.service_time_by_acuity[esi][0] for esi in CALIBRATED_ESI_LEVELS]
    )
    sensitivity = run_oat_sensitivity(
        mean_wait_objective(cfg, seed=cfg.seed), baseline, parameter_names=service_time_mu_names()
    )
    typer.echo("Sensitivity (mean-wait output range per parameter, most to least sensitive):")
    for name, value in sensitivity.ranked():
        typer.echo(f"  {name}: {value:.3f}")

    visits = load_nhamcs(cfg.data.raw_dir)
    train_visits, holdout_visits = split_by_month(visits, cfg.validation.holdout_months)
    result = backtest(train_visits, holdout_visits, cfg, seed=cfg.seed)
    typer.echo("Backtest (predicted vs. actual, held-out months):")
    for key in result.actual:
        typer.echo(
            f"  {key}: predicted={result.predicted_mean[key]:.3f} actual={result.actual[key]:.3f} "
            f"mae={result.mae[key]:.3f} covered={result.covered[key]}"
        )

    cfg.artifacts.sensitivity_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.artifacts.sensitivity_path.write_text(json.dumps(dataclasses.asdict(sensitivity)))
    cfg.artifacts.backtest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.artifacts.backtest_path.write_text(json.dumps(dataclasses.asdict(result)))


@app.command("dashboard")
def dashboard(config: Path = ConfigOption, seed: int | None = SeedOption) -> None:
    """Launch the Streamlit demo dashboard against whatever artifacts are cached.

    The dashboard script (src/er_sim/dashboard/app.py) reads its own config
    via the ER_SIM_CONFIG env var rather than CLI args, since Streamlit
    re-executes the script on every interaction and that's the one thing
    this command and the script need to agree on across that boundary.
    """
    cfg = _load(config, seed)
    env = os.environ.copy()
    env["ER_SIM_CONFIG"] = str(config)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(_DASHBOARD_APP_PATH),
            "--server.port",
            str(cfg.dashboard.port),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    app()
