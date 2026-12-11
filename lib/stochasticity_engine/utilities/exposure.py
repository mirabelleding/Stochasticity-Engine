from __future__ import annotations

from calendar import day_abbr, day_name
from collections.abc import Iterable, Sequence
from datetime import date, datetime, time, timedelta

import polars as pl
import polars.selectors as cs


def refine_exposure(
    occurrences: pl.DataFrame,
    exposure: pl.DataFrame,
    *,
    timestamp: str,
    dimension: str,
    exclude_weekdays: str | Sequence[str] = (),
    exclude_dates: Iterable[date | str] | None = None,
    daily_hours: Sequence[tuple[time | str, time | str]] | None = None,
) -> pl.DataFrame:
    """
    Refine observation exposure using calendar exclusions and daily windows.

    Parameters
    ----------
    occurrences : polars.DataFrame
        Occurrence records used to preserve observed event coverage.
    exposure : polars.DataFrame
        Dimension-specific exposure with start and end columns. Open ends
        are resolved to the current system time.
    timestamp : str
        Occurrence timestamp column.
    dimension : str
        Dimension column shared by occurrences and exposure.
    exclude_weekdays : str or sequence of str, default=()
        Full or abbreviated weekday names to exclude, case-insensitive.
    exclude_dates : iterable of date or str, or None, default=None
        Calendar dates to exclude; strings use ISO date format.
    daily_hours : sequence of (time, time) or None, default=None
        Daily exposure windows as time objects or ISO time strings. Each
        window must start before it ends. None retains full eligible days.

    Returns
    -------
    polars.DataFrame
        Refined exposure intervals clipped to the original observation span.

    Raises
    ------
    ValueError
        If exclusion or window specifications are invalid, or an excluded
        date or weekday contains an observed occurrence.

    Notes
    -----
    Daily windows are extended to include occurrences within the original
    exposure, then overlapping or adjacent windows are merged within each
    original interval and day. Extensions are reported to the caller.
    """
    occurrences = occurrences.with_columns(
        (cs.by_name(timestamp) & cs.string()).str.to_datetime()
    )

    exposure = exposure.with_columns(
        (cs.by_name("start", "end") & cs.string()).str.to_datetime()
    )

    weekdays = {
        name.lower(): i
        for names in (day_name, day_abbr)
        for i, name in enumerate(names, start=1)
    }

    if isinstance(exclude_weekdays, str):
        exclude_weekdays = (exclude_weekdays,)

    excluded = {day.lower() for day in exclude_weekdays}

    if invalid := excluded - weekdays.keys():
        raise ValueError(f"Invalid weekdays: {sorted(invalid)}.")

    excluded = [weekdays[day] for day in excluded]

    excluded_dates = [
        date.fromisoformat(d) if isinstance(d, str) else d
        for d in (exclude_dates or ())
    ]

    if daily_hours is not None:
        daily_hours = [
            tuple(time.fromisoformat(t)
            if isinstance(
                t,
                str,
            )
            else t for t in window)
            for window in daily_hours
        ]

        if not daily_hours:
            raise ValueError("daily_hours must not be empty.")

        if any(
            start >= end
            for start, end in daily_hours
        ):
            raise ValueError("Daily exposure windows must have start < end.")

    invalid = occurrences.filter(
        pl.col(timestamp).dt.weekday().is_in(excluded)
        | pl.col(timestamp).dt.date().is_in(excluded_dates)
    )

    if not invalid.is_empty():
        raise ValueError(
            f"Excluded dates contain {invalid.height} observed occurrence(s)."
        )

    exposure = (
        exposure
        .with_columns(
            pl.col("end").fill_null(datetime.now())
        )
        .with_columns(
            date=pl.date_ranges(
                pl.col("start").dt.date(),
                pl.col("end").dt.date(),
                interval="1d",
            )
        )
        .explode("date")
        .filter(
            ~pl.col("date").dt.weekday().is_in(excluded)
            & ~pl.col("date").is_in(excluded_dates)
        )
        .with_columns(
            start=pl.max_horizontal(
                pl.col("start"),
                pl.col("date").cast(pl.Datetime),
            ),
            end=pl.min_horizontal(
                pl.col("end"),
                pl.col("date").cast(pl.Datetime).dt.offset_by("1d"),
            ),
        )
        .filter(pl.col("start") < pl.col("end"))
    )

    if daily_hours is None:
        return exposure.drop("date")

    events = {
        key: group[timestamp].sort().to_list()
        for key, group in (
            occurrences
            .with_columns(date=pl.col(timestamp).dt.date())
            .group_by(dimension, "date")
        )
    }

    intervals = []

    for row in exposure.iter_rows(named=True):
        day = row["date"]
        lower, upper = row["start"], row["end"]

        windows = [
            [datetime.combine(day, start), datetime.combine(day, end)]
            for start, end in sorted(daily_hours)
        ]

        for event in events.get((row[dimension], day), []):
            if not lower <= event < upper:
                continue

            if any(
                start <= event < end
                for start, end in windows
            ):
                continue

            window = min(
                windows,
                key=lambda w: max(
                    w[0] - event,
                    event - w[1],
                    timedelta(0),
                ),
            )

            window[0] = min(window[0], event)
            window[1] = max(
                window[1],
                event + timedelta(microseconds=1),
            )

            print(
                f"Extending exposure due to an occurrence"
                "outside daily exposure hours: "
                f"{row[dimension]} at {event}."
            )

        merged = []

        for start, end in sorted(windows):
            start, end = max(start, lower), min(end, upper)

            if start >= end:
                continue

            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)

            else:
                merged.append([start, end])

        intervals.extend(
            {**row, "start": start, "end": end}
            for start, end in merged
        )

    return (
        pl.DataFrame(intervals, schema=exposure.schema)
        .drop("date")
        .sort(dimension, "start")
    )
