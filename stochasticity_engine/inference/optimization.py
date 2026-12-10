from __future__ import annotations

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import logsumexp

from stochasticity_engine.core.errors import ConvergenceError
from stochasticity_engine.inference.integrated_intensity import (
    calendar_weighted_exposure,
)
from stochasticity_engine.mechanisms.baseline import fit_baseline
from stochasticity_engine.mechanisms.periodicity import calendar_log_effects


def calendar_objective(
    params: np.ndarray,
    totals: np.ndarray,
    observed: np.ndarray,
    log_exposure: np.ndarray,
    regularization: float,
) -> tuple[float, np.ndarray]:
    calendar = calendar_log_effects(params)
    log_weights = log_exposure + calendar
    log_totals = logsumexp(log_weights, axis=(1, 2))

    # Profile likelihood mu_d = N_d / W_d; omit parameter-independent terms.
    loss = (
        totals @ log_totals
        - np.sum(observed * calendar)
        + regularization / 2 * (params @ params)
    )

    # The gradient is expected minus observed counts, plus the L2 penalty.
    expected = (
        np.exp(log_weights - log_totals[:, None, None])
        * totals[:, None, None]
    )
    residual = expected.sum(axis=0) - observed
    gradient = (
        np.r_[residual.sum(axis=1), residual.sum(axis=0)]
        + regularization * params
    )

    return float(loss), gradient


def fit_calendar(
    counts: np.ndarray,
    exposure_hours: np.ndarray,
    regularization: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, OptimizeResult]:
    totals = counts.sum(axis=(1, 2))
    observed = counts.sum(axis=0)
    log_exposure = np.full_like(exposure_hours, -np.inf)
    np.log(exposure_hours, out=log_exposure, where=exposure_hours > 0)

    result = minimize(
        calendar_objective,
        np.zeros(31),
        args=(totals, observed, log_exposure, regularization),
        method="L-BFGS-B",
        jac=True,
    )

    if not result.success or not np.isfinite(result.fun):
        raise ConvergenceError("Calendar Poisson estimation failed:", (result,))

    multiplier = np.exp(calendar_log_effects(result.x))
    rates = fit_baseline(
        totals,
        calendar_weighted_exposure(exposure_hours, multiplier),
    )

    return rates, multiplier, result
