from datetime import date, datetime, time, timedelta

import polars as pl
import pytest
from stochasticity_engine.utilities import refine_exposure


def test_excluded_dates():
    occurrences = pl.DataFrame({
        "subject": ["A"],
        "occurred_at": ["2026-01-02 16:00:00"],
    })
    exposure = pl.DataFrame({
        "subject": ["A"],
        "start": ["2026-01-02 15:00:00"],
        "end": ["2026-01-06 10:00:00"],
    })

    result = refine_exposure(
        occurrences, exposure,
        timestamp="occurred_at",
        dimension="subject",
        exclude_weekdays="Sun",
        exclude_dates=[date(2026, 1, 3), "2026-01-05"],
    )

    assert result.rows() == [
        ("A", datetime(2026, 1, 2, 15), datetime(2026, 1, 3)),
        ("A", datetime(2026, 1, 6), datetime(2026, 1, 6, 10)),
    ]


@pytest.fixture(scope="module")
def records():
    origin = datetime(2026, 1, 5)

    occurrences = pl.DataFrame({
        "subject": ["A", "A", "A", "B"],
        "occurred_at": [
            origin + timedelta(hours=9, minutes=30),
            origin + timedelta(hours=13, minutes=45),
            origin + timedelta(hours=15, minutes=30),
            origin + timedelta(hours=9, minutes=30),
        ],
    })
    exposure = pl.DataFrame({
        "subject": ["A", "B"],
        "start": [origin + timedelta(hours=9)] * 2,
        "end": [origin + timedelta(hours=17)] * 2,
    })

    return occurrences, exposure


def test_daily_exposure(records):
    result = refine_exposure(
        *records,
        timestamp="occurred_at",
        dimension="subject",
        daily_hours=[
            ("08:00", "10:00"),
            ("09:45", "12:00"),
            (time(14), time(15)),
            ("18:00", "19:00"),
        ],
    )

    assert result.rows() == [
        ("A", datetime(2026, 1, 5, 9), datetime(2026, 1, 5, 12)),
        (
            "A",
            datetime(2026, 1, 5, 13, 45),
            datetime(2026, 1, 5, 15, 30, 0, 1),
        ),
        ("B", datetime(2026, 1, 5, 9), datetime(2026, 1, 5, 12)),
        ("B", datetime(2026, 1, 5, 14), datetime(2026, 1, 5, 15)),
    ]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"exclude_weekdays": "invalid"},
            "Invalid weekdays",
        ),
        (
            {"exclude_weekdays": "Monday"},
            "Excluded dates contain",
        ),
        (
            {"exclude_dates": ["2026-01-05"]},
            "Excluded dates contain",
        ),
        (
            {"daily_hours": []},
            "daily_hours must not be empty",
        ),
        (
            {"daily_hours": [("17:00", "09:00")]},
            "Daily exposure windows",
        ),
        (
            {"daily_hours": [("09:00", "09:00")]},
            "Daily exposure windows",
        ),
    ],
)
def test_invalid_exposure_options(records, options, message):
    with pytest.raises(ValueError, match=message):
        refine_exposure(
            *records,
            timestamp="occurred_at",
            dimension="subject",
            **options,
        )