from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.optimize import approx_fprime, check_grad
from stochasticity_engine import (
    Calendar,
    ChangePoint,
    LogarithmicTrend,
    PiecewiseLinearTrend,
    PolynomialTrend,
    SaturatingTrend,
)
from stochasticity_engine.evaluation.likelihood import History
from stochasticity_engine.inference.deterministic import fit_deterministic
from stochasticity_engine.inference.hawkes import fit_hawkes, prepare_hawkes
from stochasticity_engine.mechanisms.baseline import BaselineDesign
from stochasticity_engine.mechanisms.batch import prepare_batches
from stochasticity_engine.mechanisms.computation import (
    spectral_radius as _spectral_radius,
)
from stochasticity_engine.mechanisms.excitation import (
    excitation_terms,
    prepare_excitation,
)

EXTENDED_ORIGIN = np.datetime64("2026-01-31T23:00", "us")


def extended_times(hours):
    return EXTENDED_ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def extended_history(hours, start, end):
    return History(
        extended_times(hours), np.zeros(len(hours), dtype=np.int64),
        extended_times([start]),
        extended_times([end]),
        np.zeros(
            1,
            dtype=np.int64,
        ),
        {},
    )


@pytest.mark.parametrize("cross", (False, True))
def test_hawkes_extended_gradient(cross):
    training = extended_history([1, 2, 3, 6], 0, 8)

    calendar = Calendar(
        components=("month",),
        regularization=.3,
        smoothing=.2,
    )
    trend = PiecewiseLinearTrend(
        knots=extended_times([4]),
        regularization=.5,
    )
    cuts = ChangePoint(
        extended_times([2]),
        effect="both",
        regularization=.8,
    )

    design = BaselineDesign.create(
        training.starts,
        training.ends,
        calendar,
        trend,
        cuts,
    )
    evaluate, _, _, _, _, _ = prepare_hawkes(
        *training[:5], 1,
        cross_excitation=cross,
        design=design,
    )
    params = np.random.default_rng(7).normal(0., .2, design.size)

    vector = np.r_[0., params, .15, np.log(.4)]
    numerical = approx_fprime(
        vector,
        lambda x: evaluate(x)[0], 1e-6,
    )
    np.testing.assert_allclose(
        evaluate(vector)[1],
        numerical,
        atol=1e-5,
        rtol=1e-5,
    )


HAWKES_ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def timestamps(hours):
    return (
        HAWKES_ORIGIN
        + np.rint(
            np.asarray(hours) * 60
        ).astype("timedelta64[m]")
    )


@pytest.fixture
def hawkes_data():
    return (
        timestamps([8, 1, 0, 1, 1, 5, 3, 7, 4]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 0]),
        timestamps([4, 0, 3, 0, 7, 2, 0]),
        timestamps([9, 2, 6, 2, 10, 6, 2]),
        np.array([0, 0, 1, 1, 1, 2, 3]),
        4,
    )


@pytest.mark.parametrize(
    ("calendar", "trend", "cuts", "cross"),
    tuple(product((False, True), repeat=4)),
)
def test_joint_gradient(hawkes_data, calendar, trend, cuts, cross):
    evaluate, _, params, _, _, _ = prepare_hawkes(
        *hawkes_data,
        calendar=calendar,
        trend=trend,
        changepoints=timestamps([3.5]) if cuts else None,
        cross_excitation=cross,
    )
    rng = np.random.default_rng(8)
    vector = np.r_[
        rng.normal(0, 0.3, 4 + params.size),
        rng.uniform(0.03, 0.2, 16 if cross else 4),
        np.log(0.7),
    ]
    assert check_grad(
            lambda p: evaluate(p)[0],
            lambda p: evaluate(p)[1], vector
        ) < 2e-5


@pytest.mark.parametrize("cross", (False, True))
def test_zero_excitation_matches_poisson(hawkes_data, cross):
    fitted = fit_deterministic(
        *hawkes_data,
        calendar=True,
        trend=True,
        changepoints=timestamps([3.5]),
    )

    evaluate, log_scale, _, _, _, _ = prepare_hawkes(
        *hawkes_data,
        calendar=True,
        trend=True,
        changepoints=timestamps([3.5]),
        cross_excitation=cross,
    )

    offsets = np.zeros(4)
    active = fitted.rates > 0
    offsets[active] = np.log(fitted.rates[active]) - log_scale[active]
    vector = np.r_[offsets, fitted.params, np.zeros(16 if cross else 4), 0.]
    loss, _ = evaluate(vector)

    assert loss == pytest.approx(
        (
            -fitted.log_likelihood
            + 0.5 * (fitted.params[:31] @ fitted.params[:31])
        ),
    )


@pytest.mark.parametrize("cross", (False, True))
def test_fit(hawkes_data, cross):
    fitted = fit_hawkes(*hawkes_data, cross_excitation=cross)

    assert fitted.optimization.success
    assert fitted.beta > 0
    assert np.all(fitted.alpha >= 0)
    assert np.all(fitted.rates[2:] == 0)

    branching = fitted.alpha / fitted.beta
    radius = np.max(
        np.abs(np.linalg.eigvals(branching)),
    ) if cross else branching.max()

    assert radius < 1
    assert fitted.log_likelihood >= fit_deterministic(
        *hawkes_data,
    ).log_likelihood - 1e-6

    event, integral, terminal = excitation_terms(
        *prepare_excitation(*hawkes_data[:-1]), fitted.alpha, fitted.beta,
    )

    hours = np.bincount(
        hawkes_data[4],
        weights=(hawkes_data[3]-hawkes_data[2])/np.timedelta64(1, "h"),
        minlength=4,
    )

    expected = np.log(
        fitted.rates[hawkes_data[1]] + event,
    ).sum() - fitted.rates @ hours - integral.sum()

    assert fitted.log_likelihood == pytest.approx(expected)
    np.testing.assert_allclose(fitted.terminal_excitation, terminal)


@pytest.mark.intensive
def test_composed_fit(hawkes_data):
    # Use a regularized calendar model with no unpenalized regime separation.
    result = fit_hawkes(*hawkes_data, calendar=True, trend=True)

    assert result.optimization.success
    assert result.params.size == 32
    assert np.isfinite(result.log_likelihood)

    poisson = fit_deterministic(*hawkes_data, calendar=True, trend=True)
    assert (
        result.optimization.fun
        <= (
            (
                -poisson.log_likelihood
                + 0.5 * (poisson.params[:31] @ poisson.params[:31])
            )
            + 1e-5
        )
    )


@pytest.mark.intensive
def test_fit_all_mechanisms(hawkes_data):
    result = fit_hawkes(
        *hawkes_data,
        calendar=True,
        trend=True,
        changepoints=timestamps([3.5]),
        cross_excitation=True,
    )
    assert result.optimization.success
    assert result.params.size == 33
    assert _spectral_radius(result.alpha / result.beta) < 1
    assert np.isfinite(result.log_likelihood)


NONLINEAR_ORIGIN = np.datetime64("2026-02-01T00:00", "us")
TRENDS = (
    PolynomialTrend(regularization=2.),
    LogarithmicTrend(regularization=2.),
    SaturatingTrend(regularization=2.),
)


def nonlinear_times(hours):
    return NONLINEAR_ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


def nonlinear_history(hours, start, end):
    return History(
        nonlinear_times(hours), np.zeros(len(hours), dtype=np.int64),
        nonlinear_times([start]),
        nonlinear_times([end]),
        np.zeros(
            1,
            dtype=np.int64,
        ),
        {},
    )


@pytest.mark.parametrize("trend", TRENDS)
def test_nonlinear_hawkes_gradient(trend):
    training = nonlinear_history([1, 2, 3, 6], 0, 8)
    calendar = Calendar(
        components=("month",),
        regularization=.3,
        smoothing=.2,
    )
    design = BaselineDesign.create(
        training.starts,
        training.ends,
        calendar,
        trend, None,
    )

    evaluate, _, _, _, _, _ = prepare_hawkes(
        *training[:5], 1,
        design=design,
    )
    params = np.random.default_rng(7).normal(0., .2, design.size)
    vector = np.r_[0., params, .15, np.log(.4)]
    numerical = approx_fprime(
        vector,
        lambda x: evaluate(x)[0], 1e-6
    )

    np.testing.assert_allclose(
        evaluate(vector)[1],
        numerical,
        atol=1e-5,
        rtol=1e-5,
    )


BATCH_ORIGIN = np.datetime64("2026-01-05T00:00", "h")


@pytest.fixture
def batch_data():
    times = BATCH_ORIGIN + np.array(
        [5, 1, 1, 3, 1, 5, 6, 5, 2, 2],
        dtype="timedelta64[h]",
    )
    dims = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1])

    starts = BATCH_ORIGIN + np.array([0, 0, 0], dtype="timedelta64[h]")
    ends = BATCH_ORIGIN + np.array([8, 8, 8], dtype="timedelta64[h]")

    return times, dims, starts, ends, np.arange(3), 3


@pytest.mark.parametrize(
    ("calendar", "trend", "cuts", "cross"),
    tuple(product((False, True), repeat=4)),
)
def test_batch_gradient(batch_data, calendar, trend, cuts, cross):
    mask, _ = prepare_batches(*batch_data[:2])
    evaluate, _, params, _, _, _ = prepare_hawkes(
        *batch_data,
        calendar=calendar,
        trend=trend,
        changepoints=BATCH_ORIGIN + np.array(
            [4],
            dtype="timedelta64[h]",
        ) if cuts
        else None,
        cross_excitation=cross,
        arrival_mask=mask,
    )
    rng = np.random.default_rng(4)

    vector = np.r_[
        rng.normal(
            0,
            0.2,
            3 + params.size,
        ),
        rng.uniform(
            0.02,
            0.1,
            9 if cross else 3,
        ),
        np.log(0.7),
    ]

    assert check_grad(
        lambda p: evaluate(p)[0],
        lambda p: evaluate(p)[1],
        vector,
    ) < 2e-5


def test_all_true_mask_equivalence(batch_data):
    a, *_ = prepare_hawkes(*batch_data)

    b, *_ = prepare_hawkes(
        *batch_data,
        arrival_mask=np.ones(len(batch_data[0]), dtype=bool),
    )

    vector = np.r_[np.zeros(3), [0.2, 0.3, 0], 0.]
    loss_a, grad_a = a(vector)
    loss_b, grad_b = b(vector)

    assert loss_a == loss_b
    np.testing.assert_array_equal(grad_a, grad_b)
