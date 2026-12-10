from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import check_grad
from stochasticity_engine.core.parameters import parameter_slices
from stochasticity_engine.inference.deterministic import (
    _weekly_segments,
    fit_deterministic,
    prepare_deterministic,
)
from stochasticity_engine.inference.optimization import fit_calendar
from stochasticity_engine.mechanisms.periodicity import (
    calendar_counts,
    calendar_exposure,
)

ORIGIN = np.datetime64("2026-01-05T00:00", "m")
HOUR = np.timedelta64(1, "h")


def timestamps(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 60).astype("timedelta64[m]")


@pytest.fixture
def data():
    a, b = timestamps([0.25, 172, 2, 0]), timestamps([170.5, 181, 205.25, 9])
    t = timestamps([1, 9, 169, 175, 175, 8, 70, 171, 201])
    return t, np.array([0, 0, 0, 0, 0, 1, 1, 1, 1]), a, b, np.array([0, 0, 1, 2]), 3


@pytest.mark.parametrize(
    ("calendar", "trend", "cuts"),
    tuple(product((False, True), repeat=3)),
)
def test_composed_integral_and_gradient(data, calendar, trend, cuts):
    changepoints = timestamps([24.5, 168.25]) if cuts else None
    changepoints = timestamps([24.5, 168.25]) if cuts else None
    evaluate, totals, origin, scale = prepare_deterministic(
        *data, calendar=calendar, trend=trend, changepoints=changepoints,
    )
    cal, tr, cp = parameter_slices(calendar, trend, 2 if cuts else 0)
    params = np.random.default_rng(17).normal(0, 0.25, cp.stop)
    t, _, a, b, interval_d, n = data
    cuts_hours = [] if not cuts else list((changepoints - origin) / HOUR)
    calendar_origin = float((origin - ORIGIN) / HOUR)

    def log_effect(x):
        hour = int(np.floor(x + calendar_origin)) % 168
        value = (params[cal][hour // 24] + params[cal][7 + hour % 24]) if calendar else 0.
        if trend:
            value += params[tr][0] * x / scale
        if cuts:
            value += np.r_[0., params[cp]][np.searchsorted(cuts_hours, x, side="right")]
        return value

    reference = np.zeros(n)
    for start, end, dim in zip((a-origin)/HOUR, (b-origin)/HOUR, interval_d):
        points = list(np.arange(np.floor(start + calendar_origin)+1, end + calendar_origin) - calendar_origin) if calendar else []
        points += [x for x in cuts_hours if start < x < end]
        reference[dim] += quad(lambda x: np.exp(log_effect(x)), start, end,
                               points=sorted(set(points)), limit=400)[0]
    loss, grad, log_totals = evaluate(params)
    np.testing.assert_allclose(np.exp(log_totals), reference, rtol=1e-10)
    expected_loss = totals @ np.log(reference) - sum(log_effect(x) for x in (t-origin)/HOUR) + .5 * (params[cal] @ params[cal])
    assert loss == pytest.approx(expected_loss)
    if params.size:
        assert check_grad(lambda p: evaluate(p)[0], lambda p: evaluate(p)[1], params) < 2e-5
        zero = np.zeros_like(params)
        assert check_grad(lambda p: evaluate(p)[0], lambda p: evaluate(p)[1], zero) < 2e-5
    np.testing.assert_allclose(evaluate(params)[2], log_totals)


def test_constant_fit(data):
    result = fit_deterministic(*data)
    hours = np.bincount(data[4], weights=(data[3]-data[2])/HOUR, minlength=3)
    counts = np.bincount(data[1], minlength=3)
    np.testing.assert_allclose(result.rates, counts / hours)
    assert result.optimization is None
    assert result.params.size == 0
    assert result.log_likelihood == pytest.approx(np.sum(counts[:2] * np.log(result.rates[:2]) - counts[:2]))


def test_calendar_equivalence(data):
    t, ed, a, b, d, n = data
    rates, multiplier, old = fit_calendar(calendar_counts(t, ed, n), calendar_exposure(a, b, d, n))
    new = fit_deterministic(*data, calendar=True)
    np.testing.assert_allclose(new.rates, rates, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(new.params, old.x, atol=1e-6)
    assert new.rates[2] == 0


def test_combined_fit(data):
    result = fit_deterministic(*data, calendar=True, trend=True, changepoints=timestamps([24.5,168.25]))
    assert result.optimization.success
    assert result.params.size == 34
    assert result.rates[2] == 0
    assert np.isfinite(result.log_likelihood)
    assert result.log_likelihood >= fit_deterministic(*data).log_likelihood


@pytest.mark.parametrize("slope", [-20., -1e-9, 0., 1e-9, 20.])
def test_long_repeated_week(slope):
    a = timestamps([0.25])
    b = timestamps([168*520+0.75])
    starts, durations, repetitions, rows = _weekly_segments(a, b)
    assert len(starts) <= 170
    assert durations @ repetitions == pytest.approx(float((b-a)[0]/HOUR))
    evaluate, _, _, scale = prepare_deterministic(a, np.array([0]), a, b, np.array([0]), 1, calendar=True, trend=True)
    params = np.r_[np.zeros(31), slope]
    _, grad, weights = evaluate(params)
    expected = quad(lambda x: np.exp(slope*x/scale), 0, scale)[0]
    expected_mean = quad(lambda x: x/scale*np.exp(slope*x/scale), 0, scale)[0] / expected
    assert np.exp(weights[0]) == pytest.approx(expected, rel=1e-11)
    assert grad[-1] == pytest.approx(expected_mean, rel=1e-10)


def test_nanosecond_boundaries():
    start = np.array(["2026-01-05T00:59:59.999999999"], dtype="datetime64[ns]")
    end = start + np.timedelta64(2, "ns")
    evaluate, _, _, _ = prepare_deterministic(start, np.array([0]), start, end, np.array([0]), 1, calendar=True, trend=True)
    p = np.zeros(32)
    p[8] = np.log(2.)
    _, _, w = evaluate(p)
    np.testing.assert_allclose(np.exp(w), [3e-9/3600], rtol=1e-12, atol=0)
