from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import approx_fprime
from stochasticity_engine.forecast.simulation import simulate_arrivals
from stochasticity_engine.mechanisms.baseline_design import (
    BaselineDesign,
    prepare_design_integral,
)
from stochasticity_engine.mechanisms.latent_gradient import filter_gradient
from stochasticity_engine.mechanisms.latent_state import (
    filter_states,
    stationary_distribution,
)
from stochasticity_engine.mechanisms.trend import elapsed_hours
from stochasticity_engine.specifications import (
    Calendar,
    ChangePoint,
    LogarithmicTrend,
    PolynomialTrend,
    SaturatingTrend,
)

ORIGIN = np.datetime64("2026-01-31T23:00:00.123456789", "ns")
TRENDS = (
    PolynomialTrend(regularization=1.),
    PolynomialTrend(degree=3, regularization=1.),
    LogarithmicTrend(rate=2., regularization=1.),
    SaturatingTrend(rate=4., regularization=1.),
)


def times(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 3.6e12).astype("timedelta64[ns]")


def make_design(trend, periodicity=None, changepoints=None):
    return BaselineDesign.create(
        times([0]), times([8]), periodicity, trend, changepoints,
    )


def exact_basis(trend, x):
    x = np.asarray(x)

    if isinstance(trend, PolynomialTrend):
        return x[..., None] ** np.arange(1, trend.degree + 1)

    if isinstance(trend, LogarithmicTrend):
        return np.log1p(trend.rate * x)[..., None]

    return -np.expm1(-trend.rate * x)[..., None]


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_basis_accuracy_and_replay(trend):
    design = make_design(trend)
    timestamps = times(np.linspace(0, 25, 811))
    values, slopes = design.matrices(timestamps)
    truth = exact_basis(trend, elapsed_hours(timestamps, ORIGIN) / design.scale)
    np.testing.assert_allclose(values.toarray(), truth, atol=trend.tolerance, rtol=0.)
    assert design.n_parameters == truth.shape[1]

    for indices in (slice(20, 50), slice(400, 420), slice(800, None)):
        subset, derivatives = design.matrices(timestamps[indices])
        np.testing.assert_allclose(subset.toarray(), values[indices].toarray())
        np.testing.assert_allclose(derivatives.toarray(), slopes[indices].toarray())

    edges = design.boundaries(times(0), times(8))
    extended = design.boundaries(times(0), times(25))
    np.testing.assert_array_equal(extended[extended < times(8)], edges)


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_integral_and_regularization(trend):
    design = make_design(trend)
    starts, ends, dims = times([0., 2.]), times([6., 8.]), np.arange(2)
    totals = np.array([3., 5.])
    evaluate, _, _ = prepare_design_integral(design, starts, ends, dims, totals)
    params = np.linspace(-.4, .8, design.size)
    log_totals, gradient, _ = evaluate(params)
    expected = [
        quad(lambda t: np.exp(exact_basis(trend, t / 8) @ params), a, b)[0]
        for a, b in ((0., 6.), (2., 8.))
    ]
    bound = trend.tolerance * np.abs(params).sum()
    np.testing.assert_allclose(np.exp(log_totals), expected, rtol=np.expm1(bound))
    numerical = approx_fprime(params, lambda x: totals @ evaluate(x)[0], 1e-6)
    np.testing.assert_allclose(gradient, numerical, atol=5e-6)
    penalty, derivative = design.penalty(params)
    assert penalty == pytest.approx(trend.regularization / 2 * (params @ params))
    np.testing.assert_allclose(derivative, trend.regularization * params)


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_segment_continuity(trend):
    design = make_design(trend)
    starts, ends, _ = design.segments(times([0]), times([11.25]), np.zeros(1, dtype=int))
    left, slopes = design.matrices(starts)
    right, _ = design.matrices(ends)
    durations = elapsed_hours(ends, starts)
    np.testing.assert_allclose(
        left.toarray() + durations[:, None] * slopes.toarray(),
        right.toarray(),
        atol=1e-12,
    )


def test_nonlinear_with_calendar_and_changepoints():
    knot = times(2.125) + np.timedelta64(1, "ns")
    trend = SaturatingTrend()
    design = make_design(
        trend,
        Calendar(components=("hour", "month"), smoothing=.5),
        ChangePoint([knot], effect="both", regularization=1.),
    )
    edges = design.boundaries(times(0), times(8))
    assert knot in edges
    assert np.datetime64("2026-02-01T00:00", "ns") in edges
    assert design.n_parameters == 23 + 11 + 1 + 2
    before = knot - np.timedelta64(1, "ns")
    values, slopes = design.matrices(np.array([before, knot]))
    np.testing.assert_array_equal(values.toarray()[:, -2], [0., 1.])
    np.testing.assert_allclose(slopes.toarray()[:, -1], [0., 1 / 8])


@pytest.mark.parametrize("trend", (
    PolynomialTrend(tolerance=1e-3),
    LogarithmicTrend(tolerance=1e-3),
    SaturatingTrend(tolerance=1e-3),
))
def test_nonlinear_latent_gradient(trend):
    design = make_design(trend)
    boundaries = np.unique(np.r_[times([0., 3., 8.]), design.boundaries(times(0), times(8))])
    event = np.searchsorted(boundaries, times(3.))
    durations = elapsed_hours(boundaries[1:], boundaries[:-1])
    values, slopes = design.matrices(boundaries)
    q = np.array([[-.3, .3], [.2, -.2]])
    rates = np.array([.3, .8])
    params = np.linspace(.2, .6, design.size)

    def evaluate(x, gradient=False):
        hazards = np.exp(values[:-1] @ x)[:, None] * rates
        local = slopes[:-1] @ x
        emissions = np.zeros((len(boundaries), len(q)))
        emissions[event] = np.log(rates) + (values[event] @ x).item()

        if gradient:
            result = filter_gradient(q, durations, hazards, emissions, slope=local, trend=True)
            derivative = (
                values[:-1].T @ np.sum(hazards * result.hazards, axis=1)
                + slopes[:-1].T @ result.slope
                + values[event].toarray().ravel()
            )

            return result.log_likelihood, derivative

        return filter_states(
            q, stationary_distribution(q), durations, hazards, emissions, slope=local,
        )[0]

    ll, derivative = evaluate(params, gradient=True)
    assert ll == pytest.approx(evaluate(params), abs=1e-7)
    numerical = np.array([
        (evaluate(params + step) - evaluate(params - step)) / 2e-5
        for step in 1e-5 * np.eye(design.size)
    ])
    np.testing.assert_allclose(derivative, numerical, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("trend", (
    PolynomialTrend(tolerance=1e-3),
    LogarithmicTrend(tolerance=1e-3),
    SaturatingTrend(tolerance=1e-3),
))
def test_nonlinear_simulation(trend):
    design = make_design(trend)
    timestamps = np.r_[times(0), design.boundaries(times(0), times(8)), times(8)]
    boundaries = elapsed_hours(timestamps, ORIGIN)
    values, slopes = design.matrices(timestamps)
    params = np.full(design.size, .4)
    baseline = .5 * np.exp(values @ params)[:, None]
    local = slopes[:-1] @ params
    rng = np.random.default_rng(7)
    counts = []

    for _ in range(1500):
        path = simulate_arrivals(
            boundaries, baseline, 0., np.zeros((1, 1)), np.ones(1), np.ones(1),
            np.zeros(1), 0., np.zeros(1), np.ones(1, dtype=np.int64),
            np.ones((1, 1)), 0., rng, 100, interval_slopes=local,
        )
        counts.append(len(path.times))

    expected = quad(lambda t: .5 * np.exp(exact_basis(trend, t / 8) @ params), 0, 8)[0]
    assert np.mean(counts) == pytest.approx(expected, abs=.25)


@pytest.mark.parametrize("factory", (
    lambda: PolynomialTrend(degree=True),
    lambda: PolynomialTrend(degree=1),
    lambda: PolynomialTrend(degree=6),
    lambda: PolynomialTrend(degree=2.5),
    lambda: PolynomialTrend(tolerance=0.),
    lambda: LogarithmicTrend(rate=0.),
    lambda: SaturatingTrend(rate=np.inf),
    lambda: SaturatingTrend(tolerance=np.nan),
    lambda: LogarithmicTrend(regularization=-1.),
))
def test_invalid_nonlinear_specification(factory):
    with pytest.raises(ValueError):
        factory()


def test_nonlinear_mesh_budget():
    design = make_design(PolynomialTrend(degree=5, tolerance=1e-15))

    with pytest.raises(ValueError, match="segment budget"):
        design.boundaries(times(0), times(8))
