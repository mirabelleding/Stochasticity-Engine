from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from stochasticity_engine.core._types import Objective
from stochasticity_engine.core.errors import ConvergenceError
from stochasticity_engine.mechanisms.baseline import (
    BaselineDesign,
    parameter_slices,
    prepare_baseline_integral,
)
from stochasticity_engine.mechanisms.batch import mean_batch_sizes
from stochasticity_engine.mechanisms.changepoints import changepoint_index
from stochasticity_engine.mechanisms.computation import (
    spectral_radius as _spectral_radius,
)
from stochasticity_engine.mechanisms.computation import (
    spectral_radius_gradient as _spectral_radius_gradient,
)
from stochasticity_engine.mechanisms.excitation import (
    BRANCHING_LIMIT,
    excitation_gradient,
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index
from stochasticity_engine.mechanisms.trend import elapsed_hours


class HawkesFit(NamedTuple):
    """
    Fitted temporal parameters for an exponentially excited process.

    Attributes
    ----------
    rates : numpy.ndarray
        Reference arrival intensities per hour in dimension order.
    params : numpy.ndarray
        Deterministic baseline coefficients in the fitted basis order.
    alpha : numpy.ndarray
        Excitation amplitudes per hour: a dimension vector for self-excitation
        or a target-by-source matrix for cross-excitation.
    beta : float
        Shared excitation decay rate per hour.
    log_likelihood : float
        Unpenalized temporal log-likelihood.
    terminal_excitation : numpy.ndarray
        Dimension-specific excitation at the training observation endpoint.
    origin : numpy.datetime64
        Training temporal origin.
    trend_scale_hours : float
        Training observation span used to normalize elapsed time.
    optimization : scipy.optimize.OptimizeResult
        Numerical optimization diagnostics.
    """

    rates: np.ndarray
    params: np.ndarray
    alpha: np.ndarray
    beta: float
    log_likelihood: float
    terminal_excitation: np.ndarray
    origin: np.datetime64
    trend_scale_hours: float
    optimization: OptimizeResult


def prepare_hawkes(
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
    cross_excitation: bool = False,
    arrival_mask: np.ndarray | None = None,
    regularization: float = 1.0,
    design: BaselineDesign | None = None,
) -> tuple[
    Objective,
    np.ndarray, np.ndarray, np.datetime64, float,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float],
]:
    arrival_dimensions = (
        event_dimensions
        if arrival_mask is None
        else event_dimensions[arrival_mask]
    )
    totals = np.bincount(arrival_dimensions, minlength=n_dimensions)
    integrate, origin, scale = prepare_baseline_integral(
        starts, ends,
        interval_dimensions, totals,
        calendar=calendar,
        trend=trend,
        changepoints=changepoints,
        design=design,
    )
    cal, tr, cp = parameter_slices(
        calendar, trend,
        0
        if changepoints is None
        else len(changepoints),
    )
    zero = np.zeros(cp.stop if design is None else design.size)

    if zero.size:
        log_exposure = np.log(
            np.bincount(
                interval_dimensions,
                weights=(ends - starts) / np.timedelta64(1, "h"),
                minlength=n_dimensions,
            )
        )

    else:
        log_exposure, _, _ = integrate(zero, None)

    # Log-rate offsets use the constant Poisson MLE as a numerical scale.
    log_scale = (
        np.log(
            totals,
            where=totals > 0,
            out=np.full(n_dimensions, -np.inf),
        )
        - log_exposure
    )
    timeline = prepare_excitation(
        timestamps, event_dimensions,
        starts, ends, interval_dimensions,
    )
    shape = (
        (n_dimensions, n_dimensions)
        if cross_excitation
        else (n_dimensions,)
    )
    baseline_end = n_dimensions
    mechanism_end = baseline_end + zero.size

    if design is not None:
        values, _ = design.matrices(timestamps)

    else:
        if calendar:
            weekdays, hours = np.divmod(weekly_hour_index(timestamps), 24)

        if trend:
            times = elapsed_hours(timestamps, origin) / scale

        if cp.start != cp.stop:
            regimes = changepoint_index(timestamps, changepoints)

    def evaluate(vector: np.ndarray) -> tuple[float, np.ndarray]:
        log_rates = log_scale + vector[:baseline_end]
        params = vector[baseline_end:mechanism_end]

        branching = vector[mechanism_end:-1].reshape(shape)
        beta = np.exp(vector[-1])
        alpha = beta * branching

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            event_log = log_rates[event_dimensions].copy()

            if design is not None:
                event_log += values @ params

            else:
                if calendar:
                    event_log += params[cal][weekdays] + params[cal][7 + hours]

                if trend:
                    event_log += params[tr][0] * times

                if cp.start != cp.stop:
                    event_log += np.r_[0., params[cp]][regimes]

            events, integrated, _ = excitation_terms(*timeline, alpha, beta)
            log_intensity = np.logaddexp(event_log, np.log(events))
            _, gradient, compensator = integrate(params, log_rates)

            arrival_log = (
                log_intensity
                if arrival_mask is None
                else log_intensity[arrival_mask]
            )
            loss = compensator.sum() + integrated.sum() - arrival_log.sum()

            if design is not None:
                penalty, penalty_gradient = design.penalty(params)
                loss += penalty

            else:
                loss += regularization / 2 * (params[cal] @ params[cal])

            if arrival_mask is None:
                event_weights = np.exp(-log_intensity)
                responsibility = np.exp(event_log - log_intensity)

            else:
                event_weights = np.zeros_like(log_intensity)
                event_weights[arrival_mask] = np.exp(-arrival_log)

                responsibility = np.zeros_like(log_intensity)
                responsibility[arrival_mask] = np.exp(
                    event_log[arrival_mask] - arrival_log
                )

            if (
                not np.isfinite(loss)
                or not np.all(np.isfinite(event_weights))
            ):
                return np.inf, np.zeros_like(vector)

            baseline_gradient = compensator - np.bincount(
                event_dimensions,
                weights=responsibility,
                minlength=n_dimensions,
            )

            if design is not None:
                gradient += penalty_gradient - values.T @ responsibility

            else:
                if calendar:
                    gradient[cal] -= np.r_[
                        np.bincount(
                            weekdays,
                            weights=responsibility,
                            minlength=7,
                        ),
                        np.bincount(
                            hours,
                            weights=responsibility,
                            minlength=24,
                        ),
                    ]
                    gradient[cal] += regularization * params[cal]

                if trend:
                    gradient[tr] -= responsibility @ times

                if cp.start != cp.stop:
                    gradient[cp] -= np.bincount(
                        regimes,
                        weights=responsibility,
                        minlength=cp.stop - cp.start + 1,
                    )[1:]

            amplitude_gradient, decay_gradient = excitation_gradient(
                *timeline, alpha, beta, event_weights,
            )
            # alpha = beta * branching; include both paths to log(beta).
            decay_gradient += np.sum(amplitude_gradient * alpha)

            full_gradient = np.r_[
                baseline_gradient,
                gradient,
                (beta * amplitude_gradient).ravel(),
                decay_gradient,
            ]

        if not np.all(np.isfinite(full_gradient)):
            return np.inf, np.zeros_like(vector)

        return float(loss), full_gradient

    return evaluate, log_scale, zero, origin, scale, timeline


def fit_hawkes(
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
    cross_excitation: bool = False,
    arrival_mask: np.ndarray | None = None,
    regularization: float = 1.0,
    batch_mean_sizes: np.ndarray | None = None,
    design: BaselineDesign | None = None,
) -> HawkesFit:
    evaluate, log_scale, params, origin, scale, timeline = prepare_hawkes(
        timestamps,
        event_dimensions,
        starts,
        ends,
        interval_dimensions,
        n_dimensions,
        calendar=calendar,
        trend=trend,
        changepoints=changepoints,
        cross_excitation=cross_excitation,
        arrival_mask=arrival_mask,
        regularization=regularization,
        design=design,
    )

    active = np.isfinite(log_scale)
    shape = (
        (n_dimensions, n_dimensions)
        if cross_excitation
        else (n_dimensions,)
    )
    enabled = (
        active[:, None] & active[None, :]
        if cross_excitation
        else active
    )
    mean_sizes = batch_mean_sizes

    if mean_sizes is None:
        mean_sizes = np.ones(n_dimensions)

        if arrival_mask is not None:
            arrivals = np.bincount(
                event_dimensions[arrival_mask],
                minlength=n_dimensions,
            )
            mean_sizes = mean_batch_sizes(event_dimensions, arrivals)
    # A source batch generates E[size] times the per-occurrence offspring.
    branching = (
        (
            enabled * (0.2 / active.sum())
            if cross_excitation
            else active * 0.2
        ) / mean_sizes
    )
    mechanism_end = n_dimensions + params.size
    limit = BRANCHING_LIMIT
    bounds = [
        (-30., 30.) if a else (0., 0.)
        for a in active
    ]
    bounds += [(None, None)] * params.size

    if cross_excitation:
        bounds += [
            (0., None) if a else (0., 0.)
            for a in enabled.ravel()
        ]

    else:
        bounds += [
            (0., limit / size) if a else (0., 0.)
            for a, size in zip(active, mean_sizes)
        ]
    bounds += [(np.log(1 / (365 * 24)), np.log(3600.))]

    # For a nonnegative branching matrix, stationarity requires rho(B) < 1.
    def stability(vector: np.ndarray) -> float:
        matrix = vector[mechanism_end:-1].reshape(shape) * mean_sizes

        return limit - _spectral_radius(matrix)

    def stability_gradient(vector: np.ndarray) -> np.ndarray:
        gradient = np.zeros_like(vector)
        matrix = vector[mechanism_end:-1].reshape(shape) * mean_sizes

        gradient[mechanism_end:-1] = (
            -_spectral_radius_gradient(matrix) * mean_sizes
        ).ravel()

        return gradient

    constraints = (
        ({
            "type": "ineq",
            "fun": stability,
            "jac": stability_gradient,
        },)
        if cross_excitation
        else ()
    )
    method = "SLSQP" if cross_excitation else "L-BFGS-B"
    results, attempts = [], []

    for decay in (1 / 168, 1 / 24, 1.):
        initial = np.r_[
            np.zeros(n_dimensions),
            params,
            branching.ravel(),
            np.log(decay),
        ]
        result = minimize(
            evaluate,
            initial,
            jac=True,
            method=method,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000},
        )

        attempts.append(result)

        if (
            result.success
            and np.isfinite(result.fun)
            and (
                not cross_excitation
                or stability(result.x) >= -1e-8
            )
        ):
            results.append(result)

    if not results:
        raise ConvergenceError(
            "Hawkes estimation failed to find a converged, feasible solution.",
            attempts,
        )

    result = min(results, key=lambda r: r.fun)
    rates = np.exp(log_scale + result.x[:n_dimensions])
    params = result.x[n_dimensions:mechanism_end]
    beta = float(np.exp(result.x[-1]))
    alpha = beta * result.x[mechanism_end:-1].reshape(shape)

    _, _, terminal = excitation_terms(*timeline, alpha, beta)
    penalty = (
        design.penalty(params)[0]
        if design is not None
        else regularization / 2 * (params[:31] @ params[:31]) if calendar
        else 0.
    )

    return HawkesFit(
        rates, params,
        alpha, beta,
        float(-result.fun + penalty),
        terminal,
        origin, scale,
        result,
    )
