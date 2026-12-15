"""Tests for er_sim.forecast.features: calendar feature engineering."""

import pandas as pd

from er_sim.forecast.features import build_calendar_features


def test_build_calendar_features_derives_hour_day_month() -> None:
    timestamps = pd.Series(pd.to_datetime(["2024-03-15 09:00", "2024-07-04 00:00"]))
    features = build_calendar_features(timestamps)

    assert list(features.columns) == ["hour", "day_of_week", "month", "is_holiday"]
    assert features.loc[0, "hour"] == 9
    assert features.loc[0, "month"] == 3
    assert features.loc[0, "day_of_week"] == pd.Timestamp("2024-03-15").day_of_week


def test_build_calendar_features_flags_fixed_date_holidays() -> None:
    timestamps = pd.Series(
        pd.to_datetime(
            [
                "2024-01-01 12:00",
                "2024-07-04 12:00",
                "2024-12-25 12:00",
                "2024-03-15 12:00",
            ]
        )
    )
    features = build_calendar_features(timestamps)
    assert list(features["is_holiday"]) == [1, 1, 1, 0]
