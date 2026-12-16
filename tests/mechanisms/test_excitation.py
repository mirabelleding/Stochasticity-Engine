from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from stochasticity_engine.inference.deterministic import prepare_deterministic
from stochasticity_engine.mechanisms.excitation import (
    excitation_gradient,
    excitation_terms,
    prepare_excitation,
)
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index

HAWKES_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def hawkes_timestamps(hours):
    return HAWKES_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


@pytest.fixture
def hawkes_data():
    return (
        hawkes_timestamps([8, 1, 0, 1, 1, 5, 3, 7, 4]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 0]),
        hawkes_timestamps([4, 0, 3, 0, 7, 2, 0]),
        hawkes_timestamps([9, 2, 6, 2, 10, 6, 2]),
        np.array([0, 0, 1, 1, 1, 2, 3]),
        4,
    )


@pytest.mark.parametrize(
    ("cross", "beta"),
    tuple(product((False, True), (1e-8, 0.1, 1., 50.))),
)
def test_excitation_gradient(hawkes_data, cross, beta):
    timeline = prepare_excitation(*hawkes_data[:-1])
    shape = (4, 4) if cross else (4,)
    alpha = np.random.default_rng(3).uniform(0.1, 0.5, shape)
    weights = np.linspace(0.3, 1.5, len(hawkes_data[0]))

    def loss(vector):
        event, integrated, _ = excitation_terms(
            *timeline, vector[:-1].reshape(shape), np.exp(vector[-1]),
        )

        return integrated.sum() - weights @ event

    def gradient(vector):
        amplitude, decay = excitation_gradient(
            *timeline,
            vector[:-1].reshape(shape),
            np.exp(vector[-1]),
            weights,
        )

        return np.r_[amplitude.ravel(), decay]

    vector = np.r_[alpha.ravel(), np.log(beta)]
    # Centered differences check small decay derivatives without cancellation from forward differences.
    for i in range(vector.size):
        step = np.zeros_like(vector)
        step[i] = 1e-5
        expected = (loss(vector + step) - loss(vector - step)) / 2e-5
        assert gradient(vector)[i] == pytest.approx(
            expected,
            abs=2e-8,
            rel=2e-5,
        )


HOUR = np.timedelta64(1, "h")
EXCITATION_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def excitation_timestamps(hours):
    return EXCITATION_ORIGIN + np.rint(np.asarray(hours) * 60).astype(
        "timedelta64[m]",
    )


def reference(times, event_d, starts, ends, interval_d, alpha, beta):
    matrix = np.diag(alpha) if alpha.ndim == 1 else alpha
    n = len(matrix)
    event = np.zeros(len(times))
    integral = np.zeros(n)
    terminal = np.zeros(n)

    for i, (t, d) in enumerate(zip(times, event_d)):
        past = times < t
        event[i] = np.sum(
            (
                matrix[d, event_d[past]]
                * np.exp(-beta * ((t - times[past]) / HOUR))
            ),
        )

    for a, b, d in zip(starts, ends, interval_d):
        for t, source in zip(times, event_d):
            left = max(a, t)

            if left < b:
                integral[d] += (
                    matrix[d, source] * np.exp(-beta * ((left - t) / HOUR))
                    * (-np.expm1(-beta * ((b - left) / HOUR)) / beta)
                )

    for t, source in zip(times, event_d):
        terminal += matrix[:, source] * np.exp(
            -beta * ((ends.max() - t) / HOUR),
        )

    return event, integral, terminal


@pytest.fixture
def excitation_data():
    # Unsorted intervals; adjacent intervals, gaps, and a dimension without events.
    return (
        excitation_timestamps([8, 1, 0, 1, 1, 5, 3, 7, 4]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 0]),
        excitation_timestamps([4, 0, 3, 0, 7, 2, 0]),
        excitation_timestamps([9, 2, 6, 2, 10, 6, 2]),
        np.array([0, 0, 1, 1, 1, 2, 3]),
    )


@pytest.mark.parametrize(
    ("cross", "beta"),
    tuple(product((False, True), (1e-8, 0.1, 1., 50.))),
)
def test_analytical_reference(excitation_data, cross, beta):
    matrix = np.array([
        [0.4, 0.1, 0.2, 0.3],
        [0.6, 0.3, 0.1, 0.1],
        [0.2, 0.5, 0.1, 0.3],
        [0.8, 0.2, 0.1, 0.4],
    ])
    alpha = matrix if cross else np.diag(matrix).copy()
    actual = excitation_terms(
        *prepare_excitation(*excitation_data), alpha, beta,
    )
    expected = reference(*excitation_data, alpha, beta)

    for result, target in zip(actual, expected):
        np.testing.assert_allclose(
            result,
            target,
            rtol=1e-12,
            atol=1e-14,
        )


def test_simultaneous_arrivals():
    times = excitation_timestamps([0, 1, 1, 1, 2])
    dims = np.array([0, 0, 1, 0, 1])
    alpha = np.array([[0.5, 0.3], [0.2, 0.4]])
    event, _, _ = excitation_terms(
        *prepare_excitation(
            times, dims,
            excitation_timestamps([0, 0]),
            excitation_timestamps([3, 3]),
            np.array([0, 1]),
        ),
        alpha, 1.,
    )
    decay = np.exp(-1.)
    np.testing.assert_allclose(
        event,
        [
            0., 0.5 * decay, 0.2 * decay, 0.5 * decay,
            0.2 * decay**2 + (2 * 0.2 + 0.4) * decay,
        ],
    )


def test_exposure_gap():
    event, integral, terminal = excitation_terms(
        *prepare_excitation(
            excitation_timestamps([0, 4]), np.array([0, 0]),
                            excitation_timestamps(
                                [0, 4],
                            ),
                            excitation_timestamps(
                                [1, 5],
                            ),
                            np.array([0, 0])),
        np.array([0.5]), 1.,
    )
    d = np.exp(-4.)
    np.testing.assert_allclose(event, [0., 0.5*d])
    np.testing.assert_allclose(integral, [0.5*(2+d)*(-np.expm1(-1.))])
    np.testing.assert_allclose(terminal, [0.5*(1+d)*np.exp(-1.)])


def test_adjacent_exposure_intervals():
    times, dims = (
        excitation_timestamps([0, 1, 2]),
        np.zeros(3, dtype=np.int64),
    )
    alpha = np.array([0.3])
    whole = excitation_terms(
        *prepare_excitation(
            times, dims,
            excitation_timestamps([0]),
            excitation_timestamps([3]),
            np.array([0]),
        ),
        alpha,
        0.5,
    )
    split = excitation_terms(
        *prepare_excitation(
            times, dims,
            excitation_timestamps([0, 1, 2]),
            excitation_timestamps([1, 2, 3]),
            dims,
        ),
        alpha,
        0.5,
    )

    for a, b in zip(whole, split):
        np.testing.assert_allclose(a, b)


def test_cross_excitation_without_target_events():
    # Dimension 1 receives excitation during exposure even with no arrivals of its own.
    _, integral, terminal = excitation_terms(
        *prepare_excitation(
            excitation_timestamps([0]),
            np.array([0]),
            excitation_timestamps([0, 1]),
            excitation_timestamps([1, 2]),
            np.array([0, 1]),
        ),
        np.array([[0., 0.], [0.7, 0.]]), 1.,
    )
    np.testing.assert_allclose(
        integral,
        [0., 0.7 * (np.exp(-1.) - np.exp(-2.))],
    )
    np.testing.assert_allclose(terminal, [0., 0.7*np.exp(-2.)])


def test_diagonal_equivalence(excitation_data):
    prepared = prepare_excitation(*excitation_data)
    alpha = np.array([0.4, 0.3, 0.1, 0.2])
    diagonal = excitation_terms(*prepared, alpha, 0.8)
    matrix = excitation_terms(*prepared, np.diag(alpha), 0.8)

    for a, b in zip(diagonal, matrix):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("cross", (False, True))
def test_zero_excitation(excitation_data, cross):
    alpha = np.zeros((4, 4) if cross else 4)
    event, integral, terminal = excitation_terms(
        *prepare_excitation(*excitation_data), alpha, 1.,
    )
    np.testing.assert_array_equal(
        event,
        np.zeros(len(excitation_data[0])),
    )
    np.testing.assert_array_equal(integral, np.zeros(4))
    np.testing.assert_array_equal(terminal, np.zeros(4))


@pytest.mark.parametrize("unit", ("ms", "us", "ns"))
def test_timestamp_precision(unit):
    start = np.datetime64("2026-01-05T00:00", unit)
    step = np.timedelta64(1, unit)
    times = np.array([start, start + step])
    dims = np.array([0, 0])
    excitation_data = (
        times, dims,
        np.array([start]),
        np.array([start + 2 * step]),
        np.array([0]),
    )
    beta = float(HOUR / step)
    alpha = np.array([0.6])
    actual = excitation_terms(
        *prepare_excitation(*excitation_data), alpha, beta,
    )
    expected = reference(*excitation_data, alpha, beta)
    assert actual[0][1] == pytest.approx(0.6*np.exp(-1.))

    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0.)


def test_nanosecond_gap_after_long_span():
    # Absolute float hours would collapse the two late timestamps into a tie.
    start = np.datetime64("1900-01-01", "ns")
    late = np.datetime64("2100-01-01", "ns")
    ns = np.timedelta64(1, "ns")
    excitation_data = (np.array(
        [late, late+ns],
    ), np.array([0, 0]), np.array([start]),
            np.array([late+2*ns]), np.array([0]))
    event, integral, _ = excitation_terms(
        *prepare_excitation(*excitation_data),
        np.array([0.5]),
        float(HOUR/ns),
    )
    assert event[1] == pytest.approx(0.5*np.exp(-1.))
    assert integral[0] == pytest.approx(
        0.5*((-np.expm1(-2.))+(-np.expm1(-1.)))/(HOUR/ns),
        rel=1e-12,
        abs=0.,
    )


def test_signed_epoch_crossing():
    start = np.datetime64("1969-12-31T23:00", "h")
    times = start + np.arange(2).astype("timedelta64[h]")
    excitation_data = (
        times,
        np.array([0, 0]),
        np.array([start]),
        np.array([start+2*HOUR]),
        np.array([0]),
    )
    actual = excitation_terms(
        *prepare_excitation(*excitation_data),
        np.array([0.5]),
        1.,
    )
    expected = reference(*excitation_data, np.array([0.5]), 1.)

    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b)


def test_composition_with_deterministic_baseline(excitation_data):
    t, ed, a, b, d = excitation_data
    cuts = excitation_timestamps([3.5])
    evaluate, _, origin, scale = prepare_deterministic(
        *excitation_data, 4,
        calendar=True,
        trend=True,
        changepoints=cuts,
    )
    params = np.linspace(-0.3, 0.4, 33)
    _, _, log_weight = evaluate(params)
    bins = weekly_hour_index(t)
    event_log = (
        (
            params[bins//24] + params[7+bins%24]
            + params[31]*((t-origin)/HOUR)/scale
        )
        + params[32]*(t>=cuts[0])
    )
    rates = np.array([0.5, 0.6, 0.25, 0.15])
    matrix = np.full((4, 4), 0.05)
    beta = 0.8
    event, integral, _ = excitation_terms(
        *prepare_excitation(*excitation_data), matrix, beta,
    )
    ll = np.log(
        rates[ed] * np.exp(event_log) + event,
    ).sum() - (rates * np.exp(log_weight) + integral).sum()

    hours = (t-origin)/HOUR
    origin_bin = weekly_hour_index(np.array([origin]))[0]
    cut = (cuts[0]-origin)/HOUR

    def intensity(x, dim):
        h = (int(np.floor(x)) + origin_bin) % 168
        effect = (
            params[h // 24] + params[7 + h % 24]
            + params[31] * x / scale
            + params[32] * (x >= cut)
        )
        past = hours < x

        return (
            rates[dim] * np.exp(effect)
            + np.sum(
                matrix[dim, ed[past]] * np.exp(-beta * (x - hours[past]))
            )
        )

    integrated = 0.

    for start, end, dim in zip(
        (a - origin) / HOUR,
        (b - origin) / HOUR,
        d,
    ):
        points = np.unique(np.r_[
            np.arange(np.floor(start) + 1, end), hours, cut,
        ])
        integrated += quad(
            lambda x: intensity(x, dim),
            start, end,
            points=points[(points > start) & (points < end)],
        )[0]

    expected = (
        sum(
            np.log(intensity(x, dim))
            for x, dim in zip(hours, ed)
        )
        - integrated
    )
    assert ll == pytest.approx(expected, rel=1e-11)
