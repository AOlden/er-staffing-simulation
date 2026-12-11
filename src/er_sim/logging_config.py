"""Shared logging setup for the er-sim CLI and its subcommands.

Every pipeline stage (simulate, calibrate, optimize, ...) is run as a standalone CLI
invocation, often unattended (e.g. in CI or a scheduled job), so consistent log
formatting with timestamps matters more here than in a typical library. This module
exists so every subcommand configures logging the same way instead of each one calling
logging.basicConfig with slightly different settings.
"""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a single consistent format.

    Safe to call multiple times (e.g. once per CLI invocation) — `force=True` resets
    any handlers a previous call or an imported library may have installed.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
