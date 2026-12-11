"""er_sim: discrete-event simulation of ER staffing with uncertainty-aware calibration.

This package implements the pipeline described in docs/project_plan.md: a SimPy
discrete-event simulator of an emergency department, calibrated with simulation-based
inference (sbi) rather than point estimates, with staffing policy search (Optuna) and
validation (backtest / simulation-based calibration / sensitivity analysis) layered on
top. See docs/plan.md for the phase-by-phase build order.
"""

__version__ = "0.1.0"
