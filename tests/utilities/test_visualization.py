from __future__ import annotations

import numpy as np
import pytest
from stochasticity_engine.evaluation.summary import build_summary
from stochasticity_engine.inference.fit import MarkDistribution, ProcessFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.mechanisms.batch import BatchFit

ORIGIN = np.datetime64("2026-01-05T00:00", "us")
END = ORIGIN + np.timedelta64(10, "h")


def test_composed_summary_plot_smoke(summary):
    pytest.importorskip("plotly")
    params = np.r_[np.zeros(31), .2, -.3]
    q = np.array([[-.1, .1], [.2, -.2]])
    alpha = np.array([[.1, .2], [.3, .1]])
    probabilities = np.array([
        [[.2, .8], [.3, .7]],
        [[.6, .4], [.1, .9]],
    ])
    temporal = LatentFit(
        np.array([.4, .8]), params, q, np.array([1., 2.]),
        (probabilities,), alpha, 1., np.zeros(2), -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 10., None,
    )
    batch = BatchFit(
        np.array([1, 2]),
        np.array([[0., 1.], [1., 0.]]),
        0.,
    )
    marks = {"score": MarkDistribution(("1", "2"), probabilities)}
    result = summary(
        temporal,
        batch=batch,
        marks=marks,
        calendar=True,
        trend=True,
        changepoints=(ORIGIN + np.timedelta64(5, "h"),),
        modulate_baseline=True,
    )
    figures = result.plot(show=False)

    assert figures
    assert all(figure.to_json() for figure in figures.values())


@pytest.mark.parametrize("modulate_marks", (
    True,
))
def test_univariate_summary_plot_smoke(modulate_marks):
    pytest.importorskip("plotly")
    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = (
        np.array([[[.2, .8]], [[.6, .4]]])
        if modulate_marks
        else np.array([[.2, .8]])
    )
    temporal = LatentFit(
        np.array([.4]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), np.array([.1]), 1., np.zeros(1), -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[.5, .5]]), 0.)
    fitted = ProcessFit(
        (None,), END, 6, 4, temporal,
        {"score": MarkDistribution(("1", "2"), probabilities)},
        batch, 0.,
    )
    result = build_summary(
        fitted,
        observation_start=ORIGIN,
        event_counts=np.array([6]),
        arrival_counts=np.array([4]),
        exposure_hours=np.array([10.]),
        modulate_baseline=True,
    )
    figures = result.plot(show=False)

    assert figures
    assert all(figure.to_json() for figure in figures.values())


def test_forecast_plot_smoke(forecast_output):
    pytest.importorskip("plotly")
    figures = forecast_output.plot(show=False)

    assert figures
    assert all(figure.to_json() for figure in figures.values())

    with pytest.raises(ValueError, match="Unknown plots"):
        forecast_output.plot("unknown", show=False)
