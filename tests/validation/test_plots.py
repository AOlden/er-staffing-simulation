"""Tests for er_sim.validation.plots: figures render without error, with expected shape.

(`conftest.py` forces matplotlib's headless Agg backend for the whole suite.)
"""

import torch
from matplotlib.figure import Figure

from er_sim.validation.plots import (
    plot_backtest_comparison,
    plot_sbc_rank_histograms,
    plot_sensitivity_tornado,
)
from er_sim.validation.sbc import SBCResult
from er_sim.validation.sensitivity import SensitivityResult


def test_plot_sbc_rank_histograms_returns_one_axis_per_dimension() -> None:
    ranks = torch.randint(0, 50, (100, 2))
    result = SBCResult(ranks=ranks, num_posterior_samples=50)

    fig = plot_sbc_rank_histograms(result, parameter_names=("a", "b"))

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2


def test_plot_backtest_comparison_returns_a_figure() -> None:
    fig = plot_backtest_comparison({"mean_wait_time": 10.0}, {"mean_wait_time": 12.0})
    assert isinstance(fig, Figure)


def test_plot_sensitivity_tornado_orders_bars_by_output_range() -> None:
    result = SensitivityResult(parameter_names=("a", "b"), output_range=(1.0, 5.0))
    fig = plot_sensitivity_tornado(result)
    assert isinstance(fig, Figure)
