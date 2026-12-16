from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import expm
from stochasticity_engine import (
    BatchArrival,
    Calendar,
    ChangePoint,
    LinearTrend,
)
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.metrics import parameter_count
from stochasticity_engine.inference.deterministic import (
    DeterministicFit,
    fit_deterministic,
)
from stochasticity_engine.inference.fit import (
    MarkData,
    MarkDistribution,
    ProcessFit,
    fit_process,
)
from stochasticity_engine.inference.hawkes import HawkesFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.mechanisms.latent import stationary_distribution
from stochasticity_engine.mechanisms.periodicity import weekly_hour_index

ORIGIN = np.datetime64("2026-01-05T00:00", "m")


def times(hours):
    return ORIGIN + np.rint(np.asarray(hours) * 60).astype("timedelta64[m]")


def history(events, start, end, marks=None):
    return History(
        times(events), np.zeros(len(events), dtype=int),
        times([start]), times([end]), np.array([0]),
        {} if marks is None else {"mark": np.array(marks, dtype=int)},
    )


def fit(training, **options):
    return fit_process(
        *training[:5], (None,),
        {name: MarkData(
            ("a", "b"),
            codes,
        ) for name, codes in training.marks.items()},
        **options,
    )


def test_empty_test_history():
    training = history([1, 2, 3, 4], 0, 8)
    fitted = fit(training, batch=BatchArrival())
    score = evaluate_history(fitted, training, history([], 10, 12))
    assert score.log_likelihood == pytest.approx(-1.)
    assert score.n_occurrences == score.n_arrivals == 0


def test_batch_and_independent_mark_likelihood():
    training = history([1, 1, 3, 4], 0, 6, [0, 1, 0, 0])
    fitted = fit(training, batch=BatchArrival())
    score = evaluate_history(
        fitted, training,
        history([7, 7, 8], 6, 10, [1, 0, 0]),
    )
    assert score.n_arrivals == 2
    assert score.temporal_log_likelihood == pytest.approx(2 * np.log(.5) - 2)
    assert score.mark_log_likelihood == pytest.approx(
        np.log(.25) + 2 * np.log(.75),
    )
    assert score.batch_log_likelihood == pytest.approx(
        np.log(1 / 3) + np.log(2 / 3),
    )
    assert parameter_count(fitted) == 3


@pytest.mark.parametrize(
    ("events", "marks"),
    [([7], [-1]), ([7, 7, 7], [0, 0, 0])],
)
def test_unseen_support(events, marks):
    training = history([1, 1, 3, 4], 0, 6, [0, 1, 0, 0])
    fitted = fit(training, batch=BatchArrival())
    score = evaluate_history(fitted, training, history(events, 6, 10, marks))
    assert np.isneginf(score.log_likelihood)
    assert np.isfinite(score.temporal_log_likelihood)


def test_trend_uses_fitted_time_scale():
    training = history([1, 2], 0, 4)
    temporal = DeterministicFit(
        np.array([.4]),
        np.array([.8]),
        0., ORIGIN, 4.,
        None,
    )
    fitted = ProcessFit((None,), times(4), 2, 2, temporal, {}, None, 0.)
    score = evaluate_history(fitted, training, history([7], 6, 8), trend=True)
    integral = .4 * (np.exp(.2 * 8) - np.exp(.2 * 6)) / .2
    assert score.log_likelihood == pytest.approx(np.log(.4) + .2 * 7 - integral)


def test_hawkes_carries_history_across_gap():
    training = history([1, 3], 0, 4)
    temporal = HawkesFit(
        np.array([.5]), np.empty(0), np.array([.2]), .4,
        0., np.array([0.]), ORIGIN, 1., None,
    )
    fitted = ProcessFit((None,), times(4), 2, 2, temporal, {}, None, 0.)
    score = evaluate_history(fitted, training, history([7], 6, 8))
    event_rate = .5 + .2 * np.exp(-.4 * (7 - np.array([1, 3]))).sum()
    integral = 1. + .2 / .4 * (
        np.exp(
            -.4 * (6 - np.array([1, 3])),
        ) - np.exp(
            -.4 * (8 - np.array([1, 3])),
        )
    ).sum() + .2 / .4 * (1 - np.exp(-.4))
    assert score.log_likelihood == pytest.approx(np.log(event_rate) - integral)


def test_latent_score_conditions_on_training_marks():
    training = history([1], 0, 2, [1])
    out_of_sample = history([5], 4, 6, [0])
    q = np.array([[-.1, .1], [.2, -.2]])
    rates = np.array([.4])
    multipliers = np.array([1., 4.])
    probs = np.array([[[.9, .1]], [[.1, .9]]])
    temporal = LatentFit(
        rates, np.empty(0), q, multipliers, (probs,), None, None, None,
        0., 0., times([0, 2]), np.zeros((2, 2)), ORIGIN, 1., None,
    )
    fitted = ProcessFit(
        (None,), times(2), 1, 1, temporal,
        {"mark": MarkDistribution(("a", "b"), probs)}, None, 0.,
    )
    score = evaluate_history(
        fitted, training, out_of_sample,
        modulate_baseline=True,
    )
    hazard = rates[0] * multipliers
    killed = expm(q - np.diag(hazard))
    mass = stationary_distribution(q) @ killed
    mass *= hazard * probs[:, 0, 1]
    mass = mass @ killed
    posterior = mass / mass.sum()
    before = posterior @ expm(q * 2) @ killed
    arrival = before * hazard
    temporal_ll = np.log((arrival @ killed).sum())
    joint_ll = np.log(((arrival * probs[:, 0, 0]) @ killed).sum())

    assert score.temporal_log_likelihood == pytest.approx(temporal_ll)
    assert score.log_likelihood == pytest.approx(joint_ll)
    assert score.mark_log_likelihood == pytest.approx(joint_ll - temporal_ll)
    assert parameter_count(fitted, modulate_baseline=True) == 6

    unknown = evaluate_history(fitted, training, history([5], 4, 6, [-1]))

    assert unknown.temporal_log_likelihood == pytest.approx(temporal_ll)
    assert np.isneginf(unknown.mark_log_likelihood)
    assert np.isneginf(unknown.log_likelihood)


@pytest.mark.parametrize(
    ("calendar", "trend", "cuts"),
    tuple(product((False, True), repeat=3)),
)
def test_deterministic_score_matches_full_fixed_parameter_likelihood(
    calendar,
    trend,
    cuts,
):
    training = history([1, 2, 4, 5, 7], 0, 8)
    cut = times([4]) if cuts else None
    options = {
        "periodicity": Calendar() if calendar else None,
        "trend": LinearTrend() if trend else None,
        "changepoints": ChangePoint(tuple(cut)) if cuts else None,
    }
    fitted = fit(training, **options)
    score = evaluate_history(
        fitted, training, history([9, 12], 8, 16),
        calendar=calendar,
        trend=trend,
        changepoints=cut,
    )
    params = fitted.temporal.params

    def rate(hour, calendar_hour):
        effect = 0.

        if calendar:
            weekday, h = divmod(
                int(weekly_hour_index(times(calendar_hour))),
                24,
            )
            effect += params[weekday] + params[7 + h]

        if trend:
            effect += (
                params[31 if calendar else 0] * hour
                / fitted.temporal.trend_scale_hours
            )

        if cuts:
            effect += params[-1]

        return fitted.temporal.rates[0] * np.exp(effect)

    integral = sum(
        quad(lambda hour: rate(hour, h), h, h + 1)[0]
        for h in range(8, 16)
    )
    expected = np.log([rate(9, 9), rate(12, 12)]).sum() - integral

    assert score.log_likelihood == pytest.approx(expected)
    assert score.mark_log_likelihood == 0.
    assert parameter_count(
        fitted,
        calendar=calendar,
    ) == 1 + 29 * calendar + trend + cuts


@pytest.mark.parametrize("has_event", (False, True))
def test_zero_rate_out_of_sample(has_event):
    origin = np.datetime64("2026-01-05T00:00", "h")
    starts = np.repeat(origin, 2)
    ends = starts + np.timedelta64(2, "h")
    training = History(
        np.array([origin + np.timedelta64(1, "h")]), np.array([0]),
        starts, ends, np.arange(2), {},
    )
    temporal = fit_deterministic(*training[:5], 2)
    fitted = ProcessFit(("a", "b"), ends[0], 1, 1, temporal, {}, None, 0.)
    events = np.array([ends[0]]) if has_event else np.empty(
        0,
        dtype="datetime64[h]",
    )
    dimensions = np.array([1]) if has_event else np.empty(0, dtype=int)
    testing = History(
        events, dimensions, ends,
        ends + np.timedelta64(2, "h"),
        np.arange(2),
        {},
    )
    score = evaluate_history(fitted, training, testing)

    if has_event:
        assert np.isneginf(score.temporal_log_likelihood)
        assert np.isneginf(score.log_likelihood)

    else:
        assert score.temporal_log_likelihood == pytest.approx(-1.)
