from __future__ import annotations

import numpy as np


def elapsed_hours(timestamps: np.ndarray, origin: np.datetime64) -> np.ndarray:
    # Subtract before converting to floating-point hours.
    return (timestamps - origin) / np.timedelta64(1, "h")


def linear_log_trend(hours: np.ndarray, slope: float) -> np.ndarray:
    # log g(t) = beta * t, with t measured from the observation origin.
    return slope * hours
