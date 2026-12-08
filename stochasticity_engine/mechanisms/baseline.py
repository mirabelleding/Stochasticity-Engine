from __future__ import annotations

import numpy as np


def fit_baseline(
    event_counts: np.ndarray,
    exposure_hours: np.ndarray,
) -> np.ndarray:
    # Poisson intensity: lambda_d = N_d / T_d.
    return event_counts / exposure_hours