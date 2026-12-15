"""Gradient-boosting arrival-rate forecaster.

`train.train_forecaster` is the entrypoint other packages (the CLI, and
eventually `sim/` via the fitted model's `to_rate_profile()`) should call;
`features.py` and `model.py` are the pieces it's built from.
"""
