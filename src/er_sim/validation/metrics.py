"""Shared scalar-forecast metrics: MAE, interval coverage, and CRPS.

Reused by `backtest.py` to score posterior-predictive wait times against
real held-out data. Kept separate from `sbc.py`'s own rank-uniformity
check, which validates the posterior's calibration across many *simulated*
ground truths rather than scoring point accuracy against one real
observation -- a different kind of check, not a special case of this one.
"""

import numpy as np


def mae(predicted: float, actual: float) -> float:
    """Absolute error between a point prediction and the actual value."""
    return abs(predicted - actual)


def crps_from_samples(samples: np.ndarray, actual: float) -> float:
    """CRPS of the empirical predictive distribution formed by `samples`, evaluated at `actual`.

    The standard unbiased sample-based estimator (Gneiting & Raftery 2007,
    eq. 4): `E|X - y| - 0.5*E|X - X'|` for `X`, `X'` iid draws from the
    predictive distribution. Lower is better; 0 is a perfect point forecast.
    """
    term1 = float(np.mean(np.abs(samples - actual)))
    term2 = float(np.mean(np.abs(samples[:, None] - samples[None, :])))
    return term1 - 0.5 * term2


def interval_coverage(samples: np.ndarray, actual: float, interval: float = 0.9) -> bool:
    """Whether `actual` falls inside the central `interval` of `samples`' empirical distribution."""
    if not 0.0 < interval < 1.0:
        raise ValueError(f"interval must be in (0, 1), got {interval}")
    lower_q = (1 - interval) / 2
    upper_q = 1 - lower_q
    lower, upper = np.quantile(samples, [lower_q, upper_q])
    return bool(lower <= actual <= upper)
