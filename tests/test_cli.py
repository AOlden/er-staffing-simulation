"""Smoke tests for the er-sim CLI.

These only check that the CLI wires up correctly (help text renders, every pipeline
stage has a registered subcommand) — not that each stage does anything useful yet,
since most stages aren't implemented until later phases (see cli.py's
NotImplementedErrors).
"""

from typer.testing import CliRunner

from er_sim.cli import app

runner = CliRunner()

EXPECTED_SUBCOMMANDS = [
    "fetch-data",
    "run-sim",
    "forecast",
    "calibrate",
    "optimize",
    "validate",
    "dashboard",
]


def test_help_exits_cleanly() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0


def test_all_pipeline_stages_are_registered() -> None:
    result = runner.invoke(app, ["--help"])
    for name in EXPECTED_SUBCOMMANDS:
        assert name in result.output
