"""Tests for er_sim.data.nhamcs_schema: NHAMCS ED file column spec and validation."""

import pandas as pd
import pytest

from er_sim.data.nhamcs_schema import COLUMN_SPECS, fwf_colspecs, fwf_names, validate


def _valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "VMONTH": [1, 6],
            "VDAYR": [2, 7],
            "ARRTIME": [800, 1400],
            "WAITTIME": [30, -7],
            "LOV": [90, 120],
            "AGE": [25, 45],
            "IMMEDR": [2, -9],
            "PATWT": [1000.0, 500.0],
            "EDWT": [10.0, 5.0],
        }
    )


def test_fwf_colspecs_and_names_are_aligned() -> None:
    colspecs = fwf_colspecs()
    names = fwf_names()
    assert len(colspecs) == len(names) == len(COLUMN_SPECS)
    for (start0, end), spec in zip(colspecs, COLUMN_SPECS, strict=True):
        assert (start0, end) == (spec.start - 1, spec.end)


def test_validate_passes_on_a_well_formed_frame() -> None:
    validate(_valid_frame())  # no exception


def test_validate_rejects_missing_column() -> None:
    df = _valid_frame().drop(columns=["PATWT"])
    with pytest.raises(ValueError, match="missing expected columns"):
        validate(df)


def test_validate_rejects_vdayr_outside_1_to_7() -> None:
    df = _valid_frame()
    df.loc[0, "VDAYR"] = 9
    with pytest.raises(ValueError, match="VDAYR"):
        validate(df)


def test_validate_rejects_immedr_outside_documented_codes() -> None:
    df = _valid_frame()
    df.loc[0, "IMMEDR"] = 42
    with pytest.raises(ValueError, match="IMMEDR"):
        validate(df)


def test_validate_rejects_non_positive_patwt() -> None:
    df = _valid_frame()
    df.loc[0, "PATWT"] = 0.0
    with pytest.raises(ValueError, match="PATWT"):
        validate(df)
