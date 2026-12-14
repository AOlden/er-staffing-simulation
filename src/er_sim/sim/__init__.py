"""Core discrete-event ER simulator.

`runner.run_simulation` is the only entrypoint other packages (inference/,
optimize/, validation/, the CLI) should call; everything else here is an
internal building block assembled by `model.ERSimulation`.
"""
