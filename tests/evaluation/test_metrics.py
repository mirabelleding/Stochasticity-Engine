from __future__ import annotations

import numpy as np
import pytest
from stochasticity_engine import Evaluation
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.metrics import evaluate_fit
from stochasticity_engine.inference.fit import MarkData, fit_process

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


def test_poisson_score_and_metrics():
    training = history([1, 2, 3, 4], 0, 8)
    fitted = fit(training)
    score = evaluate_history(fitted, training, history([10, 11], 8, 12))

    assert score.log_likelihood == pytest.approx(2 * np.log(.5) - 2)
    assert score.n_occurrences == score.n_arrivals == 2
    assert score.exposure_hours == 4

    metrics = evaluate_fit(fitted, 8.)

    assert isinstance(metrics, Evaluation)
    assert isinstance(score, Evaluation)
    assert metrics.n_parameters == score.n_parameters == 1
    assert metrics.exposure_hours == 8.
    assert score.aic is None
    assert score.bic is None
    assert metrics.aic == pytest.approx(2 - 2 * fitted.log_likelihood)
    assert metrics.bic == pytest.approx(np.log(4) - 2 * fitted.log_likelihood)
