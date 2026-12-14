"""Simulation-based inference of service-time parameters, via sbi.

`calibrate.calibrate` is the entrypoint other packages (the CLI, optimize/,
dashboard/) should call; `priors.py` and `simulator_adapter.py` are the
ER-sim-specific pieces it's built from, and `posterior_io.py` handles
persisting the result.
"""
