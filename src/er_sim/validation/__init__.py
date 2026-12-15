"""Correctness and calibration checks for the pipeline's AI components.

`sbc.py` (Phase 2a) verifies `inference/`'s posteriors have correct coverage
across many *simulated* ground truths. `backtest.py` (Phase 5) checks
predicted-vs-actual wait times against real held-out NHAMCS months;
`sensitivity.py` (Phase 5) runs OAT sensitivity on the calibrated
service-time parameters; `metrics.py` holds the scalar metrics `backtest.py`
scores with; `plots.py` renders all three for notebooks/`dashboard/`.
"""
