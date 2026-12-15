"""Explicit schema for the NHAMCS 2022 ED fixed-width micro-data file.

Only the columns this pipeline actually uses are specified here (not
NHAMCS's full ~900-item codebook), against the file-location ranges and
value codes recorded in `docs/nhamcs_notes.md`. `validate` fails loudly on
format drift between CDC data releases instead of letting bad offsets
silently produce garbage downstream.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    start: int  # 1-indexed, inclusive -- matches the codebook's FILE LOCATION column
    end: int  # 1-indexed, inclusive


# Order and positions come from doc22-ed-508.pdf's codebook (Section II.A).
COLUMN_SPECS: tuple[ColumnSpec, ...] = (
    ColumnSpec("VMONTH", 1, 2),
    ColumnSpec("VDAYR", 3, 3),
    ColumnSpec("ARRTIME", 4, 7),
    ColumnSpec("WAITTIME", 8, 11),
    ColumnSpec("LOV", 12, 15),
    ColumnSpec("AGE", 16, 18),
    ColumnSpec("IMMEDR", 67, 68),
    ColumnSpec("PATWT", 2359, 2369),
    ColumnSpec("EDWT", 2370, 2378),
)

VALID_VDAYR = frozenset(range(1, 8))  # 1=Sunday .. 7=Saturday
ESI_IMMEDR_CODES = frozenset({1, 2, 3, 4, 5})  # IMMEDR *is* ESI for this survey
VALID_IMMEDR = ESI_IMMEDR_CODES | {-9, -8, 0, 7}
ARRTIME_MISSING = -9
WAITTIME_MISSING_CODES = frozenset({-9, -7})
LOV_MISSING = -9


def fwf_colspecs() -> list[tuple[int, int]]:
    """0-indexed, end-exclusive colspecs for `pandas.read_fwf`, in `COLUMN_SPECS` order."""
    return [(spec.start - 1, spec.end) for spec in COLUMN_SPECS]


def fwf_names() -> list[str]:
    """Column names in `COLUMN_SPECS` order, matching `fwf_colspecs`."""
    return [spec.name for spec in COLUMN_SPECS]


def validate(df: pd.DataFrame) -> None:
    """Raise `ValueError` if `df` doesn't look like an NHAMCS ED file this pipeline understands."""
    missing = [spec.name for spec in COLUMN_SPECS if spec.name not in df.columns]
    if missing:
        raise ValueError(f"NHAMCS frame is missing expected columns: {missing}")

    bad_vdayr = ~df["VDAYR"].isin(VALID_VDAYR)
    if bad_vdayr.any():
        raise ValueError(f"VDAYR has {int(bad_vdayr.sum())} value(s) outside 1-7")

    bad_immedr = ~df["IMMEDR"].isin(VALID_IMMEDR)
    if bad_immedr.any():
        raise ValueError(
            f"IMMEDR has {int(bad_immedr.sum())} value(s) outside the documented code set"
        )

    if (df["PATWT"] <= 0).any():
        raise ValueError("PATWT has non-positive value(s); visit weights must be > 0")
