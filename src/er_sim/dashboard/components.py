"""Streamlit UI building blocks: sidebar staffing controls and display panels.

Kept separate from `app.py`'s orchestration and `data_access.py`'s artifact
loading so each piece is testable on its own. `simulate_policy_under_posterior`
is a small deviation from that split -- it's computation, not UI or IO -- but
it lives here rather than in a new fourth file because it exists only to
feed `render_wait_time_distribution`: re-running `sim/` once per posterior
sample is cheap (unlike calibrate/optimize, which this dashboard explicitly
never recomputes), so a user dragging the staffing sliders can see its effect
live.
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from er_sim.config import AppConfig
from er_sim.dashboard.data_access import OptimizeArtifacts, ValidationArtifacts
from er_sim.inference.simulator_adapter import theta_to_config
from er_sim.optimize.search_space import SHIFT_NAMES, StaffingPolicy, policy_to_sim_config
from er_sim.sim.arrivals import RateProfile
from er_sim.sim.runner import run_simulation
from er_sim.validation.plots import plot_backtest_comparison, plot_sensitivity_tornado


def _clamp(value: int, bounds: tuple[int, int]) -> int:
    return min(max(value, bounds[0]), bounds[1])


def best_policy_to_staffing_policy(best_policy: dict[str, float]) -> StaffingPolicy:
    """Invert `optimize.report.best_policy_summary`'s flat dict back into a `StaffingPolicy`."""
    return StaffingPolicy(
        num_bays=int(best_policy["num_bays"]),
        staff_by_shift={name: int(best_policy[f"staff_{name}"]) for name in SHIFT_NAMES},
    )


def render_staffing_controls(
    config: AppConfig, default_policy: StaffingPolicy | None = None
) -> StaffingPolicy:
    """Sidebar sliders for a staffing policy, pre-filled from `default_policy` (typically the
    cached study's best trial) when available, else `config.sim`'s own defaults.
    """
    optimize_cfg = config.optimize
    st.sidebar.header("Staffing policy")

    default_bays = default_policy.num_bays if default_policy else config.sim.num_bays
    num_bays = st.sidebar.slider(
        "Number of bays",
        *optimize_cfg.num_bays_range,
        _clamp(default_bays, optimize_cfg.num_bays_range),
    )

    staff_by_shift = {}
    for shift_name in SHIFT_NAMES:
        default_staff = (
            default_policy.staff_by_shift[shift_name] if default_policy else config.sim.num_staff
        )
        staff_by_shift[shift_name] = st.sidebar.slider(
            f"{shift_name.capitalize()} shift staff",
            *optimize_cfg.staff_per_shift_range,
            _clamp(default_staff, optimize_cfg.staff_per_shift_range),
        )

    return StaffingPolicy(num_bays=num_bays, staff_by_shift=staff_by_shift)


def simulate_policy_under_posterior(
    policy: StaffingPolicy,
    posterior_samples: torch.Tensor,
    config: AppConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mean wait time under `policy`, one simulation per posterior service-time draw.

    Mirrors `optimize.objective.evaluate_policy`'s per-sample simulate loop,
    but returns the full per-sample array (for a histogram) instead of its
    mean.
    """
    mean_waits = []
    for theta in posterior_samples:
        sim_config = theta_to_config(theta, config)
        updated_sim = policy_to_sim_config(policy, sim_config.sim)
        full_config = sim_config.model_copy(update={"sim": updated_sim})
        seed = int(rng.integers(0, 2**31 - 1))
        result = run_simulation(full_config, seed=seed)
        mean_waits.append(result.mean_wait_time())
    return np.array(mean_waits)


def render_wait_time_distribution(mean_waits: np.ndarray) -> None:
    """Histogram of `simulate_policy_under_posterior`'s per-sample mean wait times.

    `mean_waits` arrives in `sim/`'s native hours; converted to minutes here, at the
    display boundary, since the hours convention upstream is deliberate and shouldn't
    change with it.
    """
    mean_waits_minutes = mean_waits * 60
    st.subheader("Simulated mean wait time under posterior uncertainty")
    fig, ax = plt.subplots()
    ax.hist(mean_waits_minutes, bins=20)
    ax.set_xlabel("mean wait time (minutes)")
    ax.set_ylabel("posterior samples")
    st.pyplot(fig)

    low, high = np.quantile(mean_waits_minutes, [0.05, 0.95])
    st.caption(
        f"mean: {mean_waits_minutes.mean():.0f} min · 90% interval: [{low:.0f}, {high:.0f}] min"
    )


def render_forecast_rate_profile(rate_profile: RateProfile) -> None:
    """Hourly/weekday multiplier shape from a fitted `ArrivalForecaster`."""
    st.subheader("Forecasted arrival-rate shape")
    st.caption(f"base rate: {rate_profile.base_rate_per_hour:.2f} patients/hour")
    st.line_chart({"hourly multiplier": list(rate_profile.hourly_multipliers)})
    st.bar_chart({"weekday multiplier": list(rate_profile.weekday_multipliers)})


def render_optimize_summary(artifacts: OptimizeArtifacts) -> None:
    """The cached Optuna study's best policy and full trial table."""
    st.subheader("Best staffing policy found by Optuna")
    st.json(artifacts.best_policy)
    st.subheader("All completed trials")
    st.dataframe(artifacts.trials)


def render_validation_summary(artifacts: ValidationArtifacts) -> None:
    """The cached sensitivity and backtest results, reusing `validation.plots`' figures."""
    st.subheader("Sensitivity analysis")
    st.pyplot(plot_sensitivity_tornado(artifacts.sensitivity))

    st.subheader("Backtest: predicted vs. actual")
    st.pyplot(
        plot_backtest_comparison(artifacts.backtest.predicted_mean, artifacts.backtest.actual)
    )
    st.dataframe(
        {
            "mae": artifacts.backtest.mae,
            "crps": artifacts.backtest.crps,
            "covered": artifacts.backtest.covered,
        }
    )
