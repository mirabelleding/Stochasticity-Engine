from __future__ import annotations

import numpy as np
from scipy.special import exprel


def calendar_weighted_exposure(
    exposure_hours: np.ndarray,
    multiplier: np.ndarray,
) -> np.ndarray:
    # W_d = sum_{w,h} T_{d,w,h} * g(w,h); compensator_d = mu_d * W_d.
    return np.einsum("dwh,wh->d", exposure_hours, multiplier)


def log_linear_integral(
    start_hours: np.ndarray,
    durations: np.ndarray,
    slope: float,
    log_multiplier: np.ndarray | float = 0.0,
) -> np.ndarray:
    # Integral exp(c + beta*t) dt; anchor at the larger endpoint exponent.
    change = slope * durations
    log_peak = (
        log_multiplier
        + slope * start_hours
        + np.maximum(change, 0.0)
    )
    return np.exp(log_peak) * (durations * exprel(-np.abs(change)))
