"""Shared pytest fixtures used across the test suite.

Centralized here (rather than redefined per test module) so that every test gets
reproducibility and config fixtures the same way, which matters a lot once the
simulation-based-calibration tests (Phase 2a) depend on seeding being consistent.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pytest

from er_sim.config import AppConfig

# Headless backend for validation/plots.py's figures -- must be set before any
# `import matplotlib.pyplot`, so it lives here rather than in test_plots.py.
matplotlib.use("Agg")


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded numpy Generator, so tests that draw randomness are deterministic."""
    return np.random.default_rng(42)


@pytest.fixture
def app_config() -> AppConfig:
    """A default AppConfig instance, without touching the filesystem."""
    return AppConfig()


@pytest.fixture
def default_config_path() -> Path:
    """Path to the repo's committed default config, for tests that exercise YAML loading."""
    return Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
