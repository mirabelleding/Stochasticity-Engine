from __future__ import annotations

import numpy as np
from scipy.special import xlogy


def temporal_log_likelihood(
    intensity: np.ndarray,
    compensator: np.ndarray | float,
    *,
    counts: np.ndarray | None = None,
) -> float:
    # Point-process log-likelihood: sum(log(lambda(t_i))) - integral(lambda).
    log_terms = xlogy(1 if counts is None else counts, intensity)

    return float(log_terms.sum() - np.sum(compensator))