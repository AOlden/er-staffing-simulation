"""Plots for validation: SBC rank histograms, backtest comparison, sensitivity tornado.

Each function returns a `matplotlib.figure.Figure` rather than calling
`plt.show()` or saving to disk, so notebooks and `dashboard/`
(`st.pyplot(fig)`) can both embed the same figures without this module
knowing which one is asking.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from er_sim.validation.sbc import SBCResult
from er_sim.validation.sensitivity import SensitivityResult


def plot_sbc_rank_histograms(
    result: SBCResult, parameter_names: tuple[str, ...] | None = None
) -> Figure:
    """One rank histogram per theta dimension; a well-calibrated posterior's bars sit flat."""
    ranks = result.ranks.numpy()
    num_dims = ranks.shape[1]
    names = parameter_names or tuple(f"theta_{i}" for i in range(num_dims))

    fig, axes = plt.subplots(1, num_dims, figsize=(4 * num_dims, 3), squeeze=False)
    for dim, name in enumerate(names):
        ax = axes[0][dim]
        ax.hist(ranks[:, dim], bins=20, range=(0, result.num_posterior_samples))
        ax.set_title(name)
        ax.set_xlabel("rank")
    fig.tight_layout()
    return fig


def plot_backtest_comparison(predicted: dict[str, float], actual: dict[str, float]) -> Figure:
    """Grouped bar chart: posterior-predictive mean vs. actual, per summary stat.

    `predicted`/`actual` arrive in `sim/`'s native hours; converted to minutes here, at
    the plotting boundary, since this is display only -- the hours convention upstream
    (sim/inference/validation) is deliberate and shouldn't change with it.
    """
    keys = list(predicted)
    x = np.arange(len(keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6, len(keys)), 4))
    ax.bar(x - width / 2, [predicted[k] * 60 for k in keys], width, label="predicted")
    ax.bar(x + width / 2, [actual[k] * 60 for k in keys], width, label="actual")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=45, ha="right")
    ax.set_ylabel("minutes")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_sensitivity_tornado(result: SensitivityResult) -> Figure:
    """Horizontal bar chart of each parameter's OAT output range, most-sensitive on top.

    `result.ranked()` values arrive in hours; converted to minutes here, at the
    plotting boundary, for the same display-only reason as `plot_backtest_comparison`.
    """
    ranked = result.ranked()
    names = [name for name, _ in ranked]
    values = [value * 60 for _, value in ranked]

    fig, ax = plt.subplots(figsize=(6, max(2, 0.5 * len(names))))
    ax.barh(names[::-1], values[::-1])
    ax.set_xlabel("output range (mean wait, minutes)")
    fig.tight_layout()
    return fig
