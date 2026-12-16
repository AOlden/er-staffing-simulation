"""Smoke test for the Streamlit dashboard (src/er_sim/dashboard/app.py).

Runs it with no cached artifacts present and checks it renders without
raising -- each section is expected to show a warning naming the CLI
command that would produce its missing artifact, rather than crashing the
whole page (see app.py's per-section try/except).
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

_APP_PATH = Path(__file__).resolve().parents[2] / "src" / "er_sim" / "dashboard" / "app.py"


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A config whose artifact paths all point into an empty `tmp_path`, regardless of
    whatever real artifacts this repo checkout happens to have on disk."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "artifacts:\n"
        f"  posterior_path: {tmp_path / 'posterior.pkl'}\n"
        f"  forecaster_path: {tmp_path / 'forecaster.joblib'}\n"
        f"  optimize_trials_path: {tmp_path / 'trials.csv'}\n"
        f"  best_policy_path: {tmp_path / 'best_policy.json'}\n"
        f"  sensitivity_path: {tmp_path / 'sensitivity.json'}\n"
        f"  backtest_path: {tmp_path / 'backtest.json'}\n"
    )
    monkeypatch.setenv("ER_SIM_CONFIG", str(config_path))
    return config_path


def test_dashboard_renders_without_error_when_no_artifacts_cached(
    isolated_config: Path,
) -> None:
    at = AppTest.from_file(str(_APP_PATH))
    at.run()

    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("er-sim calibrate" in w for w in warnings)
    assert any("er-sim forecast" in w for w in warnings)
    assert any("er-sim optimize" in w for w in warnings)
    assert any("er-sim validate" in w for w in warnings)
