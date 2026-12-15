"""Download, load, and clean the NHAMCS 2022 ED micro-data file.

2022 was NHAMCS's final data collection year (see `docs/nhamcs_notes.md`),
so unlike `forecast/`'s or `inference/`'s modules, this isn't designed to
grow multi-year support -- there is no future vintage to add. `load` is the
one entrypoint other code (the CLI, `derive.py`) should call.
"""

import zipfile
from pathlib import Path
from typing import IO
from urllib.request import urlretrieve

import pandas as pd

from er_sim.data.nhamcs_schema import (
    ARRTIME_MISSING,
    ESI_IMMEDR_CODES,
    WAITTIME_MISSING_CODES,
    fwf_colspecs,
    fwf_names,
    validate,
)

NHAMCS_ED_2022_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHAMCS/ed2022.zip"
ARCHIVE_FILENAME = "ed2022.zip"


def download(raw_dir: Path, url: str = NHAMCS_ED_2022_URL) -> Path:
    """Download and cache the ED archive under `raw_dir`; a no-op if already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / ARCHIVE_FILENAME
    if not zip_path.exists():
        urlretrieve(url, zip_path)  # noqa: S310 -- fixed CDC HTTPS URL, not user-controlled
    return zip_path


def parse_fixed_width(source: str | Path | IO[bytes]) -> pd.DataFrame:
    """Parse an NHAMCS ED fixed-width record file (path or file-like) into a validated frame."""
    df = pd.read_fwf(source, colspecs=fwf_colspecs(), names=fwf_names())
    validate(df)
    return df


def load_raw(zip_path: Path) -> pd.DataFrame:
    """Extract and parse the single data member inside the downloaded ED archive."""
    with zipfile.ZipFile(zip_path) as archive:
        member = _find_data_member(archive)
        with archive.open(member) as fileobj:
            return parse_fixed_width(fileobj)


def _find_data_member(archive: zipfile.ZipFile) -> str:
    candidates = [name for name in archive.namelist() if not name.endswith("/")]
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one data file in {archive.filename!r}, found {candidates}"
        )
    return candidates[0]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop visits missing data in the fields this pipeline depends on.

    `AGE`, `LOV`, and `EDWT` are left unfiltered since nothing downstream
    depends on them yet; `derive.py` is the one place that reads this
    cleaned frame.
    """
    clean_df = df[df["ARRTIME"] != ARRTIME_MISSING]
    clean_df = clean_df[~clean_df["WAITTIME"].isin(WAITTIME_MISSING_CODES)]
    clean_df = clean_df[clean_df["IMMEDR"].isin(ESI_IMMEDR_CODES)]
    return clean_df.reset_index(drop=True)


def load(raw_dir: Path) -> pd.DataFrame:
    """Download (if needed), parse, validate, and clean the NHAMCS ED file."""
    zip_path = download(raw_dir)
    return clean(load_raw(zip_path))
