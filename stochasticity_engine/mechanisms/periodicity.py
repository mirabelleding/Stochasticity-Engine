from __future__ import annotations

import numpy as np

WEEK_HOURS = 168
HOUR = np.timedelta64(1, "h")


def weekly_hour_index(timestamps: np.ndarray) -> np.ndarray:
    # Unix epoch was Thursday; Monday 00:00 is weekly hour zero.
    return (
        timestamps.astype("datetime64[h]", copy=False)
        .astype(np.int64)
        + 72
    ) % WEEK_HOURS


def calendar_counts(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    n_dimensions: int,
) -> np.ndarray:
    indices = event_dimensions * WEEK_HOURS + weekly_hour_index(timestamps)
    return np.bincount(
        indices,
        minlength=n_dimensions * WEEK_HOURS,
    ).reshape(n_dimensions, 7, 24)


def calendar_exposure(
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
) -> np.ndarray:
    start_hours = starts.astype("datetime64[h]")
    end_hours = ends.astype("datetime64[h]")
    start_bins = weekly_hour_index(start_hours)
    end_bins = weekly_hour_index(end_hours)
    spans = (end_hours - start_hours).astype(np.int64)

    # Count complete interior hours by whole weeks and cyclic range updates.
    weeks, remainder = np.divmod(np.maximum(spans - 1, 0), WEEK_HOURS)
    first = (start_bins + 1) % WEEK_HOURS
    stop = first + remainder

    changes = np.zeros((n_dimensions, WEEK_HOURS), dtype=np.int64)
    np.add.at(changes, (interval_dimensions, first), 1)
    np.add.at(changes, (interval_dimensions, stop % WEEK_HOURS), -1)

    full_weeks = np.bincount(
        interval_dimensions,
        weights=weeks + (stop >= WEEK_HOURS),
        minlength=n_dimensions,
    )
    hours = np.cumsum(changes, axis=1, dtype=np.float64) + full_weeks[:, None]

    # Add the partial boundary hours; same-hour intervals contribute only once.
    np.add.at(
        hours,
        (interval_dimensions, start_bins),
        (np.minimum(ends, start_hours + HOUR) - starts) / HOUR,
    )
    crosses_hour = spans > 0
    np.add.at(
        hours,
        (interval_dimensions[crosses_hour], end_bins[crosses_hour]),
        (ends[crosses_hour] - end_hours[crosses_hour]) / HOUR,
    )

    return hours.reshape(n_dimensions, 7, 24)


def calendar_log_effects(params: np.ndarray) -> np.ndarray:
    # log g(w, h) = a_w + b_h.
    return params[:7, None] + params[None, 7:]
