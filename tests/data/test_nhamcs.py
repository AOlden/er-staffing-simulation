"""Tests for er_sim.data.nhamcs: parsing/cleaning the NHAMCS ED fixed-width file.

Uses the small hand-crafted fixtures under tests/data/fixtures/ (one well-formed
sample, one with a malformed VDAYR) -- never the real network file.
"""

import zipfile
from pathlib import Path

import pytest

from er_sim.data.nhamcs import clean, download, load_raw, parse_fixed_width

FIXTURES_DIR = Path(__file__).parent / "fixtures"
EXPECTED_COLUMNS = [
    "VMONTH",
    "VDAYR",
    "ARRTIME",
    "WAITTIME",
    "LOV",
    "AGE",
    "IMMEDR",
    "PATWT",
    "EDWT",
]


def test_parse_fixed_width_reads_expected_columns_and_row_count() -> None:
    df = parse_fixed_width(FIXTURES_DIR / "ed2022_sample.txt")
    assert len(df) == 7
    assert list(df.columns) == EXPECTED_COLUMNS


def test_parse_fixed_width_rejects_invalid_vdayr() -> None:
    with pytest.raises(ValueError, match="VDAYR"):
        parse_fixed_width(FIXTURES_DIR / "ed2022_bad_vdayr.txt")


def test_load_raw_extracts_and_parses_the_zipped_archive() -> None:
    df = load_raw(FIXTURES_DIR / "ed2022_sample.zip")
    assert len(df) == 7
    assert list(df.columns) == EXPECTED_COLUMNS


def test_load_raw_rejects_archive_with_no_data_member(tmp_path: Path) -> None:
    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w"):
        pass
    with pytest.raises(ValueError, match="expected exactly one data file"):
        load_raw(empty_zip)


def test_load_raw_rejects_archive_with_multiple_members(tmp_path: Path) -> None:
    multi_zip = tmp_path / "multi.zip"
    with zipfile.ZipFile(multi_zip, "w") as zf:
        zf.writestr("a", "x")
        zf.writestr("b", "y")
    with pytest.raises(ValueError, match="expected exactly one data file"):
        load_raw(multi_zip)


def test_clean_drops_visits_with_missing_or_non_esi_fields() -> None:
    df = parse_fixed_width(FIXTURES_DIR / "ed2022_sample.txt")
    cleaned = clean(df)

    # Fixture rows 5-7 have a missing ARRTIME, a not-applicable WAITTIME, and
    # a non-ESI IMMEDR respectively -- all three should be dropped.
    assert len(cleaned) == 4
    assert (cleaned["ARRTIME"] != -9).all()
    assert not cleaned["WAITTIME"].isin([-9, -7]).any()
    assert cleaned["IMMEDR"].isin([1, 2, 3, 4, 5]).all()


def test_download_is_a_no_op_when_archive_already_cached(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    cached = raw_dir / "ed2022.zip"
    cached.write_bytes(b"already here")

    result = download(raw_dir, url="https://example.invalid/should-not-be-fetched.zip")

    assert result == cached
    assert cached.read_bytes() == b"already here"
