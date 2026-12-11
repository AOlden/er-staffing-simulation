"""Tests that configs/default.yaml stays in sync with src/er_sim/config.py.

The YAML file's values are hand-maintained to mirror the pydantic defaults (see the
comment at the top of config.py); this test is what actually catches the two
drifting apart.
"""

from pathlib import Path

from er_sim.config import AppConfig, load_config


def test_default_yaml_loads_and_validates(default_config_path: Path) -> None:
    cfg = load_config(default_config_path)
    assert isinstance(cfg, AppConfig)


def test_default_yaml_matches_pydantic_defaults(default_config_path: Path) -> None:
    assert load_config(default_config_path) == AppConfig()


def test_missing_fields_fall_back_to_defaults(tmp_path: Path) -> None:
    partial = tmp_path / "partial.yaml"
    partial.write_text("seed: 7\n")
    cfg = load_config(partial)
    assert cfg.seed == 7
    assert cfg.sim == AppConfig().sim
