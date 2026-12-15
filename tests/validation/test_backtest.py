"""Tests for er_sim.validation.backtest: split-by-month + predicted-vs-actual scoring.

Uses a tiny `inference.num_simulations` (matching
tests/inference/test_calibrate.py's pattern) to keep NPE training fast --
this is a shape/wiring check, not a calibration-quality check (that's
SBC's job, in test_sbc.py).
"""

import numpy as np
import pandas as pd
import pytest

from er_sim.config import AppConfig, InferenceConfig
from er_sim.inference.simulator_adapter import SUMMARY_STAT_KEYS
from er_sim.validation.backtest import backtest, split_by_month

TINY_NUM_SIMULATIONS = 30


def _synthetic_visits(num_months: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for month in range(1, num_months + 1):
        for esi, base_wait in zip([1, 2, 3, 4, 5], [15.0, 30.0, 45.0, 20.0, 10.0], strict=True):
            for _ in range(20):
                rows.append(
                    {
                        "VMONTH": month,
                        "IMMEDR": esi,
                        "WAITTIME": max(0.0, rng.normal(base_wait, 5.0)),
                        "PATWT": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_split_by_month_holds_out_the_latest_months() -> None:
    visits = _synthetic_visits(4, np.random.default_rng(0))

    train, holdout = split_by_month(visits, holdout_months=1)

    assert set(train["VMONTH"].unique()) == {1, 2, 3}
    assert set(holdout["VMONTH"].unique()) == {4}
    assert len(train) + len(holdout) == len(visits)


def test_split_by_month_rejects_holdout_covering_all_months() -> None:
    visits = _synthetic_visits(2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="holdout_months"):
        split_by_month(visits, holdout_months=2)


def test_backtest_produces_complete_per_stat_results() -> None:
    visits = _synthetic_visits(4, np.random.default_rng(1))
    train, holdout = split_by_month(visits, holdout_months=1)
    cfg = AppConfig(inference=InferenceConfig(num_simulations=TINY_NUM_SIMULATIONS))

    result = backtest(train, holdout, cfg, num_posterior_samples=10, seed=0)

    assert set(result.predicted_mean) == set(SUMMARY_STAT_KEYS)
    assert set(result.actual) == set(SUMMARY_STAT_KEYS)
    assert set(result.mae) == set(SUMMARY_STAT_KEYS)
    assert set(result.crps) == set(SUMMARY_STAT_KEYS)
    assert set(result.covered) == set(SUMMARY_STAT_KEYS)
    assert all(value >= 0.0 for value in result.mae.values())
    assert all(isinstance(value, bool) for value in result.covered.values())
