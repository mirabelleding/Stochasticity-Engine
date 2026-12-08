import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.stats import poisson
from stochasticity_engine import TemporalPointProcess
from stochasticity_engine.forecast.prediction import (
    expected_intensity,
    predict_process,
    prepare_future,
    simulate_process,
)
from stochasticity_engine.inference.deterministic import DeterministicFit
from stochasticity_engine.inference.hawkes import HawkesFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.inference.process import MarkDistribution, ProcessFit
from stochasticity_engine.mechanisms.batch import BatchFit

ORIGIN = np.datetime64("2026-01-05T00:00:00", "ns")
END = ORIGIN + np.timedelta64(4, "h")


def fitted(temporal, *, batch=None, marks=None):
    return ProcessFit(
        tuple(range(len(temporal.rates))), ORIGIN, 10, 10,
        temporal, marks or {}, batch, 0.,
    )


def deterministic(rates, params=()):
    return DeterministicFit(
        np.array(rates, dtype=float), np.asarray(params, dtype=float),
        0., ORIGIN - np.timedelta64(10, "h"), 10., None,
    )


def test_poisson_forecast():
    result = predict_process(
        fitted(deterministic([.5, 1.])), ORIGIN, END,
        n_simulations=20_000, seed=7,
    )
    expected = poisson.pmf(result.pmf["count"], 6.)
    np.testing.assert_allclose(result.pmf, expected, atol=.007)
    np.testing.assert_allclose(result.cdf, 1 - np.exp(-1.5 * np.arange(5)), atol=.007)
    np.testing.assert_allclose(result.intensity, np.tile([.5, 1.], (5, 1)))
    np.testing.assert_allclose(result.hourly_pmf.sum("count"), 1.)
    assert result.pmf.sum() == pytest.approx(1.)


def test_compound_poisson_and_marks():
    model = fitted(
        deterministic([1.]),
        batch=BatchFit(np.array([3]), np.ones((1, 1)), 0.),
        marks={"mark": MarkDistribution(("a", "b"), np.array([[.2, .8]]))},
    )
    result = predict_process(model, ORIGIN, END, n_simulations=20_000, seed=9)
    counts = result.pmf["count"].values
    assert np.all(counts % 3 == 0)
    np.testing.assert_allclose(result.pmf, poisson.pmf(counts // 3, 4), atol=.008)
    np.testing.assert_allclose(result.intensity, 3.)
    np.testing.assert_allclose(result.arrival_intensity, 1.)
    np.testing.assert_allclose(result.mark_distribution["mark"], [[.2, .8]])
    times, dims, marks = simulate_process(model, ORIGIN, END, seed=2)
    assert len(times) > 0
    assert len(times) == len(dims) == len(marks["mark"])
    assert np.all(np.unique(times, return_counts=True)[1] == 3)


@pytest.mark.parametrize("cross", (False, True))
def test_hawkes_mean_and_gap(cross):
    alpha = np.array([[.2, .1], [.05, .3]]) if cross else np.array([.2, .3])
    temporal = HawkesFit(
        np.array([.7, .4]), np.empty(0), alpha, .8, 0.,
        np.array([.4, .1]), ORIGIN, 1., None,
    )
    model = fitted(temporal, batch=BatchFit(np.array([2]), np.ones((2, 1)), 0.))
    future = prepare_future(model, ORIGIN + np.timedelta64(2, "h"), END)
    a = alpha if cross else np.diag(alpha)

    def derivative(_, h):
        return 2 * a @ (temporal.rates + h) - temporal.beta * h

    reference = solve_ivp(
        derivative, (0., 4.), temporal.terminal_excitation,
        t_eval=[2., 3., 4.], rtol=1e-11, atol=1e-13,
    ).y.T + temporal.rates
    np.testing.assert_allclose(expected_intensity(future), reference, rtol=1e-9)


def test_latent_trend_expected_intensity():
    q = np.array([[-.2, .2], [.3, -.3]])
    rates = np.array([.5, .8])
    multipliers = np.array([1., 3.])
    alpha = np.array([[.2, .1], [.1, .3]])
    initial = np.array([.3, .7])
    temporal = LatentFit(
        rates, np.array([.4]), q, multipliers, (), alpha, .9,
        np.array([.1, .2]), 0., 0., np.array([ORIGIN]),
        initial[None], ORIGIN - np.timedelta64(10, "h"), 10., None,
    )
    future = prepare_future(fitted(temporal), ORIGIN, END, trend=True)

    def derivative(t, state):
        p, h = state[:2], state[2:]
        baseline = rates * np.exp(.4 + .04 * t) * (p @ multipliers)
        return np.r_[p @ q, alpha @ (baseline + h) - .9 * h]

    reference = solve_ivp(
        derivative, (0., 4.), np.r_[initial, temporal.terminal_excitation],
        t_eval=np.arange(5.), rtol=1e-11, atol=1e-13,
    ).y.T
    expected = (
        rates * np.exp(.4 + .04 * np.arange(5.))[:, None]
        * (reference[:, :2] @ multipliers)[:, None]
        + reference[:, 2:]
    )
    np.testing.assert_allclose(expected_intensity(future), expected, rtol=1e-9)


def test_calendar_and_last_regime():
    params = np.zeros(32)
    params[7] = np.log(2.)
    params[-1] = np.log(3.)
    future = prepare_future(
        fitted(deterministic([1.], params)), ORIGIN, END, calendar=True,
    )
    np.testing.assert_allclose(expected_intensity(future).ravel(), [6., 3., 3., 3., 3.])


def test_zero_intensity_and_empty_marks():
    model = fitted(
        deterministic([0.]),
        marks={"mark": MarkDistribution(("x",), np.zeros((1, 1)))},
    )
    result = predict_process(model, ORIGIN, END, n_simulations=5, seed=1)
    assert result.pmf.sel(count=0) == 1.
    assert (result.cdf == 0.).all()
    assert np.isnan(result.mark_distribution["mark"]).all()
    times, dims, marks = simulate_process(model, ORIGIN, END, seed=1)
    assert len(times) == len(dims) == len(marks["mark"]) == 0


def test_seed_and_window():
    model = fitted(deterministic([5.]))
    start = ORIGIN + np.timedelta64(1, "h")
    one, dims, _ = simulate_process(model, start, END, seed=42)
    two, _, _ = simulate_process(model, start, END, seed=42)
    np.testing.assert_array_equal(one, two)
    assert np.all((one >= start) & (one < END))
    assert np.all(dims == 0)


@pytest.mark.parametrize("start,end", (
    (ORIGIN - np.timedelta64(1, "ns"), END),
    (END, END),
    ("NaT", END),
    ("2026-01-05T00:00:00Z", END),
))
def test_invalid_windows(start, end):
    with pytest.raises(ValueError):
        predict_process(fitted(deterministic([1.])), start, end)


def test_simulation_limit():
    with pytest.raises(RuntimeError, match="max_arrivals"):
        simulate_process(fitted(deterministic([100.])), ORIGIN, END, seed=1, max_arrivals=1)


def test_public_api():
    pl = pytest.importorskip("polars")
    from stochasticity_engine import BatchArrival

    model = TemporalPointProcess(
        {"time": ["2026-01-04 22:00", "2026-01-04 22:00", "2026-01-04 23:00"],
         "subject": ["a", "a", "a"], "mark": ["x", "y", "x"]},
        {"subject": ["a"], "start": ["2026-01-04 21:00"], "end": ["2026-01-05 00:00"]},
        timestamp="time", dimension="subject", marks="mark", batch=BatchArrival(),
    ).fit()
    forecast = model.predict(ORIGIN, END, n_simulations=20, seed=1)
    assert forecast.pmf.sum() == pytest.approx(1.)
    simulation = model.simulate(ORIGIN, END, seed=1)
    assert isinstance(simulation, pl.DataFrame)
    assert simulation.columns == ["time", "subject", "mark"]
    assert simulation.schema["mark"] == model.inputs.occurrences.schema["mark"]


def test_latent_first_arrival_mark_distribution():
    q = np.array([[-.2, .2], [.3, -.3]])
    initial = np.array([.8, .2])
    rates, multipliers = np.array([.5]), np.array([1., 4.])
    temporal = LatentFit(
        rates, np.empty(0), q, multipliers, (), None, None, None,
        0., 0., np.array([ORIGIN]), initial[None], ORIGIN, 1., None,
    )
    probabilities = np.array([[[1., 0.]], [[0., 1.]]])
    model = fitted(temporal, marks={"mark": MarkDistribution(("a", "b"), probabilities)})
    forecast = predict_process(model, ORIGIN, END, n_simulations=30_000, seed=12)
    hazard = rates[0] * multipliers
    killed = q - np.diag(hazard)
    mass = np.linalg.solve(killed.T, initial @ (expm(killed * 4.) - np.eye(2))) * hazard
    np.testing.assert_allclose(forecast.cdf[-1], mass.sum(), atol=.008)
    np.testing.assert_allclose(
        forecast.mark_distribution["mark"].values[0],
        mass / mass.sum(), atol=.008,
    )


def test_composed_simulation_mean():
    q = np.array([[-.2, .2], [.3, -.3]])
    params = np.zeros(32)
    params[7] = np.log(2.)
    params[-1] = .1
    temporal = LatentFit(
        np.array([.5, .8]), params, q, np.array([1., 2.]), (),
        np.array([[.1, .05], [.02, .1]]), .8, np.array([.1, .2]),
        0., 0., np.array([ORIGIN]), np.array([[.6, .4]]),
        ORIGIN - np.timedelta64(10, "h"), 10., None,
    )
    model = fitted(
        temporal,
        batch=BatchFit(np.array([1, 2]), np.array([[.4, .6], [.8, .2]]), 0.),
    )
    forecast = predict_process(
        model, ORIGIN, END, calendar=True, trend=True,
        n_simulations=30_000, seed=13,
    )
    future = prepare_future(model, ORIGIN, END, calendar=True, trend=True)
    p = np.array([.6, .4])
    h = temporal.terminal_excitation.copy()
    mean = 0.
    branching = temporal.alpha * future.mean_sizes

    for i in range(4):
        def derivative(t, vector):
            p, h = vector[:2], vector[2:4]
            intensity = (
                future.baseline[i] * np.exp(future.slope * t)
                * (p @ temporal.multipliers) + h
            )

            return np.r_[p @ q, branching @ intensity - temporal.beta * h,
                         intensity @ future.mean_sizes]

        solution = solve_ivp(
            derivative, (0., 1.), np.r_[p, h, mean],
            rtol=1e-10, atol=1e-12,
        ).y[:, -1]
        p, h, mean = solution[:2], solution[2:4], solution[-1]

    observed = float((forecast.pmf * forecast.pmf["count"]).sum())
    assert observed == pytest.approx(mean, rel=.02)
