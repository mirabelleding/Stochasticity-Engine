from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.special import xlogy

from stochasticity_engine.core._types import ProfileObjective
from stochasticity_engine.core.errors import ConvergenceError
from stochasticity_engine.mechanisms.baseline import (
    BaselineDesign,
    fit_baseline,
    parameter_slices,
    prepare_baseline_integral,
)
from stochasticity_engine.mechanisms.changepoints import changepoint_index
from stochasticity_engine.mechanisms.periodicity import (
    WEEK_HOURS,
    weekly_hour_index,
)
from stochasticity_engine.mechanisms.trend import elapsed_hours


class DeterministicFit(NamedTuple):
    """
    Fitted deterministic temporal intensity parameters.

    Attributes
    ----------
    rates : numpy.ndarray
        Reference arrival intensities per hour in dimension order.
    params : numpy.ndarray
        Deterministic baseline coefficients in the fitted basis order.
    log_likelihood : float
        Unpenalized temporal log-likelihood.
    origin : numpy.datetime64
        Training temporal origin.
    trend_scale_hours : float
        Training observation span used to normalize elapsed time.
    optimization : scipy.optimize.OptimizeResult or None
        Numerical optimization diagnostics, or None for analytical fits.
    """

    rates: np.ndarray
    params: np.ndarray
    log_likelihood: float
    origin: np.datetime64
    trend_scale_hours: float
    optimization: OptimizeResult | None


def prepare_deterministic(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    regularization: float = 1.0,
    design: BaselineDesign | None = None,
) -> tuple[
    ProfileObjective,
    np.ndarray, np.datetime64, float,
]:
    totals = np.bincount(event_dimensions, minlength=n_dimensions)

    integrate, origin, scale = prepare_baseline_integral(
        starts, ends,
        interval_dimensions, totals,
        calendar=calendar,
        trend=trend,
        changepoints=changepoints,
        design=design,
    )
    n_cuts = 0 if changepoints is None else len(changepoints)
    cal, tr, cp = parameter_slices(calendar, trend, n_cuts)

    if design is not None:
        values, _ = design.matrices(timestamps)
        observed = np.asarray(values.sum(axis=0)).ravel()

    else:
        observed = np.zeros(cp.stop)

        if calendar:
            bins = np.bincount(
                weekly_hour_index(timestamps),
                minlength=WEEK_HOURS,
            ).reshape(7, 24)
            observed[cal] = np.r_[bins.sum(axis=1), bins.sum(axis=0)]

        if trend:
            observed[tr] = elapsed_hours(timestamps, origin).sum() / scale

        if n_cuts:
            regimes = changepoint_index(timestamps, changepoints)
            observed[cp] = np.bincount(regimes, minlength=n_cuts + 1)[1:]

    def evaluate(params: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        # Profile out dimension-specific rates analytically:
        # lambda_d = N_d / Z_d(params).
        log_totals, gradient, _ = integrate(params, None)
        gradient -= observed
        loss = totals @ log_totals - observed @ params

        if design is not None:
            penalty, penalty_gradient = design.penalty(params)
            loss += penalty
            gradient += penalty_gradient

        else:
            gradient[cal] += regularization * params[cal]
            loss += regularization / 2 * (params[cal] @ params[cal])

        return float(loss), gradient, log_totals

    return evaluate, totals, origin, scale


def fit_deterministic(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    calendar: bool = False,
    trend: bool = False,
    changepoints: np.ndarray | None = None,
    regularization: float = 1.0,
    design: BaselineDesign | None = None,
) -> DeterministicFit:
    # A homogeneous Poisson process admits a closed-form MLE,
    # so numerical optimization is unnecessary.
    if (
        design is None
        and not calendar
        and not trend
        and (changepoints is None or not len(changepoints))
    ):
        totals = np.bincount(event_dimensions, minlength=n_dimensions)
        hours = np.bincount(
            interval_dimensions,
            weights=(ends - starts) / np.timedelta64(
                1,
                "h",
            ),
            minlength=n_dimensions,
        )
        rates = fit_baseline(totals, hours)
        ll = np.sum(xlogy(totals, rates) - totals)

        return DeterministicFit(
            rates, np.empty(0), float(ll),
            starts.min(), 1., None,
        )

    evaluate, totals, origin, scale = prepare_deterministic(
        timestamps, event_dimensions,
        starts, ends, interval_dimensions,
        n_dimensions,
        calendar=calendar,
        trend=trend,
        changepoints=changepoints,
        regularization=regularization,
        design=design,
    )
    cal, _, cp = parameter_slices(
        calendar, trend,
        0
        if changepoints is None
        else len(changepoints),
    )
    params = np.zeros(cp.stop if design is None else design.size)
    result = minimize(
        lambda p: evaluate(p)[:2],
        params,
        jac=True,
        method="L-BFGS-B",
    )

    if not result.success or not np.isfinite(result.fun):
        raise ConvergenceError("Deterministic estimation failed:", (result,))

    params = result.x

    loss, _, log_totals = evaluate(params)
    # Restore omitted constants and exclude the L2 penalty from the likelihood.
    ll = xlogy(totals, totals).sum() - totals.sum() - loss
    ll += (
        regularization / 2 * (params[cal] @ params[cal])
        if design is None
        else design.penalty(params)[0]
    )
    rates = np.exp(
        np.log(
            totals,
            where=totals > 0,
            out=np.full(n_dimensions, -np.inf),
        )
        - log_totals
    )

    return DeterministicFit(rates, params, float(ll), origin, scale, result)
