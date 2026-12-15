"""Optuna staffing-policy search, robust to service-time uncertainty.

`search.run_optimization` is the entrypoint other packages (the CLI,
`dashboard/`) should call; `search_space.py` defines what a staffing policy
is and how it maps onto `SimConfig`, `objective.py` is the per-trial
simulate-and-score function it searches over, and `report.py` turns the
resulting `optuna.Study` into a plain results table.
"""
