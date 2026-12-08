from __future__ import annotations

import numpy as np


def changepoint_index(
    timestamps: np.ndarray,
    changepoints: np.ndarray,
) -> np.ndarray:
    # A timestamp at a changepoint belongs to the new regime.
    return np.searchsorted(changepoints, timestamps, side="right")


def split_exposure(
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    changepoints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Only split at changepoints strictly inside each half-open interval.
    first = changepoint_index(starts, changepoints)
    counts = np.searchsorted(changepoints, ends, side="left") - first + 1
    rows = np.repeat(np.arange(len(starts)), counts)
    offsets = np.arange(rows.size) - np.repeat(
        np.cumsum(counts) - counts,
        counts,
    )
    regimes = first[rows] + offsets

    dtype = np.result_type(starts.dtype, ends.dtype, changepoints.dtype)
    segment_starts = starts[rows].astype(dtype, copy=False)
    segment_ends = ends[rows].astype(dtype, copy=False)

    interior_start = offsets > 0
    interior_end = offsets < counts[rows] - 1
    segment_starts[interior_start] = changepoints[regimes[interior_start] - 1]
    segment_ends[interior_end] = changepoints[regimes[interior_end]]

    return segment_starts, segment_ends, interval_dimensions[rows], regimes
