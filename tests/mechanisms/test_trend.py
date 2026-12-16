from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import approx_fprime
from stochasticity_engine.core.specifications import (
    Calendar,
    ChangePoint,
    LogarithmicTrend,
    PolynomialTrend,
    SaturatingTrend,
)
from stochasticity_engine.mechanisms.baseline import (
    BaselineDesign,
    prepare_baseline_integral,
    prepare_design_integral,
)
from stochasticity_engine.mechanisms.trend import elapsed_hours

ORIGIN = np.datetime64("2026-01-31T23:00:00.123456789", "ns")
TRENDS = (
    PolynomialTrend(regularization=1.),
    PolynomialTrend(degree=3, regularization=1.),
    LogarithmicTrend(rate=2., regularization=1.),
    SaturatingTrend(rate=4., regularization=1.),
)


def times(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 3.6e12).astype(
        "timedelta64[ns]",
    )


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
    truth = exact_basis(
        trend,
        elapsed_hours(timestamps, ORIGIN) / design.scale,
    )
    np.testing.assert_allclose(
        values.toarray(),
        truth,
        atol=trend.tolerance,
        rtol=0.,
    )
    assert design.n_parameters == truth.shape[1]

    for indices in (slice(20, 50), slice(400, 420), slice(800, None)):
        subset, derivatives = design.matrices(timestamps[indices])
        np.testing.assert_allclose(
            subset.toarray(),
            values[indices].toarray(),
        )
        np.testing.assert_allclose(
            derivatives.toarray(),
            slopes[indices].toarray(),
        )

    edges = design.boundaries(times(0), times(8))
    extended = design.boundaries(times(0), times(25))
    np.testing.assert_array_equal(extended[extended < times(8)], edges)


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_integral_and_regularization(trend):
    design = make_design(trend)
    starts, ends, dims = times([0., 2.]), times([6., 8.]), np.arange(2)
    totals = np.array([3., 5.])
    evaluate, _, _ = prepare_design_integral(
        design,
        starts,
        ends,
        dims,
        totals,
    )
    params = np.linspace(-.4, .8, design.size)
    log_totals, gradient, _ = evaluate(params)
    expected = [
        quad(
            lambda t: np.exp(exact_basis(trend, t / 8) @ params),
            a, b,
        )[0]
        for a, b in ((0., 6.), (2., 8.))
    ]
    bound = trend.tolerance * np.abs(params).sum()
    np.testing.assert_allclose(
        np.exp(log_totals),
        expected,
        rtol=np.expm1(bound),
    )
    numerical = approx_fprime(
        params,
        lambda x: totals @ evaluate(x)[0],
        1e-6,
    )
    np.testing.assert_allclose(gradient, numerical, atol=5e-6)
    penalty, derivative = design.penalty(params)
    assert penalty == pytest.approx(
        trend.regularization / 2 * (params @ params),
    )
    np.testing.assert_allclose(
        derivative,
        trend.regularization * params,
    )


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_segment_continuity(trend):
    design = make_design(trend)
    starts, ends, _ = design.segments(
        times([0]),
        times([11.25]),
        np.zeros(1, dtype=int),
    )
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


def test_nonlinear_mesh_budget():
    design = make_design(PolynomialTrend(degree=5, tolerance=1e-15))

    with pytest.raises(ValueError, match="segment budget"):
        design.boundaries(times(0), times(8))


def integrated_linear(starts, durations, slope, log_multiplier=0.):
    origin = np.datetime64("2026-01-01", "ns")
    hour_ns = 3_600_000_000_000
    a = (
        origin
        + np.rint(np.asarray(starts) * hour_ns)
        .astype("timedelta64[ns]")
    )
    b = (
        a
        + np.rint(np.asarray(durations) * hour_ns)
        .astype("timedelta64[ns]")
    )
    integral, reference, scale = prepare_baseline_integral(
        a, b, np.arange(len(a)), np.zeros(len(a)),
        trend=True,
    )
    offset = (reference - origin) / np.timedelta64(1, "h")
    log_rates = np.broadcast_to(
        np.asarray(log_multiplier) + slope * offset,
        a.shape,
    )

    return integral(
        np.array([slope * scale]), log_rates,
        gradient=False,
    )[2]


def test_elapsed_hours():
    origin = np.datetime64("2026-01-01T00:00:00", "ns")
    times = origin + np.array(
        [0, 1, 1_800_000_000_000],
        dtype="timedelta64[ns]",
    )
    np.testing.assert_allclose(
        elapsed_hours(times, origin),
        [0, 1e-9 / 3600, 0.5],
        atol=0,
    )


@pytest.mark.parametrize(
    "slope",
    [-2., -0.1, -1e-12, 0., 1e-12, 0.1, 2.],
)
def test_log_linear_integral(slope):
    starts = np.array([0., 0.5, 3.])
    durations = np.array([0.25, 2., 1.5])
    multipliers = np.array([-0.7, 0., 0.8])
    expected = [
        quad(lambda t: np.exp(c + slope * t), a, a + dt)[0]
        for a, dt, c in zip(starts, durations, multipliers)
    ]
    np.testing.assert_allclose(
        integrated_linear(
            starts, durations, slope,
            multipliers,
        ),
        expected,
        rtol=1e-12
    )


def test_constant_integral():
    durations = np.array([0.25, 2., 3.])
    np.testing.assert_allclose(
        integrated_linear(np.array([0., 5., 20.]), durations, 0.),
        durations,
        rtol=1e-14,
        atol=0,
    )


def test_tiny_interval():
    duration = np.array([1e-9 / 3600])
    np.testing.assert_allclose(
        integrated_linear(np.array([1.]), duration, 0.1),
        np.exp(0.1) * duration,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("slope, start", [(1000., -1.), (-1000., 0.)])
def test_large_exponent_change(slope, start):
    np.testing.assert_allclose(
        integrated_linear(np.array([start]), np.array([1.]), slope),
        [0.001],
        rtol=1e-12,
    )
