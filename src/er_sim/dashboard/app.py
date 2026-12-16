"""Streamlit entrypoint for the er-sim demo dashboard.

Reads its pipeline config path from the `ER_SIM_CONFIG` environment variable
(set by the CLI's `dashboard` command, falling back to the repo's own
default) rather than parsing CLI args itself -- Streamlit re-executes this
script on every interaction, and an env var is the one thing the CLI and
this script need to agree on across that boundary. Each section loads its
own cached artifact independently and shows a warning in its place if that
artifact is missing, rather than letting one unrun pipeline stage crash the
whole page.
"""

import os
from pathlib import Path

import numpy as np
import streamlit as st

from er_sim.config import load_config
from er_sim.dashboard import components
from er_sim.dashboard.data_access import (
    ArtifactNotFoundError,
    OptimizeArtifacts,
    load_cached_forecaster,
    load_cached_optimization,
    load_cached_posterior,
    load_cached_validation,
)
from er_sim.inference.posterior_io import sample_posterior
from er_sim.optimize.search_space import StaffingPolicy

_DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def _config_path() -> Path:
    return Path(os.environ.get("ER_SIM_CONFIG", str(_DEFAULT_CONFIG_PATH)))


st.set_page_config(page_title="er-sim staffing dashboard", layout="wide")
st.title("ER staffing simulation dashboard")

config = load_config(_config_path())
rng = np.random.default_rng(config.seed)

optimize_artifacts: OptimizeArtifacts | None
default_policy: StaffingPolicy | None
try:
    optimize_artifacts = load_cached_optimization(config)
except ArtifactNotFoundError as exc:
    st.sidebar.info(str(exc))
    optimize_artifacts = None
    default_policy = None
else:
    default_policy = components.best_policy_to_staffing_policy(optimize_artifacts.best_policy)

policy = components.render_staffing_controls(config, default_policy=default_policy)

st.header("Staffing policy impact")
try:
    posterior = load_cached_posterior(config)
except ArtifactNotFoundError as exc:
    st.warning(str(exc))
else:
    posterior_samples = sample_posterior(posterior, n=config.optimize.num_posterior_samples)
    mean_waits = components.simulate_policy_under_posterior(policy, posterior_samples, config, rng)
    components.render_wait_time_distribution(mean_waits)

st.header("Arrival forecast")
try:
    forecaster = load_cached_forecaster(config)
except ArtifactNotFoundError as exc:
    st.warning(str(exc))
else:
    components.render_forecast_rate_profile(forecaster.to_rate_profile())

st.header("Optimization results")
if optimize_artifacts is not None:
    components.render_optimize_summary(optimize_artifacts)
else:
    st.warning(
        f"No optimization results found at {config.artifacts.optimize_trials_path} -- "
        "run `er-sim optimize` first."
    )

st.header("Validation")
try:
    validation_artifacts = load_cached_validation(config)
except ArtifactNotFoundError as exc:
    st.warning(str(exc))
else:
    components.render_validation_summary(validation_artifacts)
