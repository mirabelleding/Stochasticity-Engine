from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import TemporalPointProcess
from stochasticity_engine.core.outputs import ModelSummary
from stochasticity_engine.evaluation.summary import build_summary
from stochasticity_engine.inference.deterministic import DeterministicFit
from stochasticity_engine.inference.fit import MarkDistribution, ProcessFit
from stochasticity_engine.inference.hawkes import HawkesFit
from stochasticity_engine.inference.latent import LatentFit
from stochasticity_engine.mechanisms.batch import BatchFit

ORIGIN = np.datetime64("2026-01-05T00:00", "us")
END = ORIGIN + np.timedelta64(10, "h")


def test_public_summary(poisson_model):
    model = TemporalPointProcess(
        poisson_model.inputs.occurrences, poisson_model.inputs.exposure,
        timestamp="time",
        marks="score",
    )

    with pytest.raises(RuntimeError, match="fit"):
        model.summary()

    result = poisson_model.summary()
    assert result.tables["Baseline Parameters"]["occurrences"].item() == 4
    assert "Model Statistics" in repr(result)
    assert result._repr_html_()


def test_calendar_tables_preserve_numeric_precision(summary):

    coefficients = np.arange(31) / 13
    temporal = DeterministicFit(
        np.array([.8, .8]), coefficients, -12., ORIGIN, 1., None,
    )
    result = summary(temporal, calendar=True)
    tables = result.tables
    weekday = tables["Weekday Effects"]
    hourly = tables["Hourly Effects"]

    assert weekday.shape == (2, 8)
    assert hourly.shape == (2, 25)
    assert weekday["parameter"].to_list() == ["coefficient", "multiplier"]
    assert hourly["parameter"].to_list() == ["coefficient", "multiplier"]
    assert weekday.schema["Tue"] == pl.Float64
    assert hourly.schema["00:00"] == pl.Float64
    assert weekday["Tue"][0] == coefficients[1]
    assert hourly["23:00"][1] == np.exp(coefficients[-1])

    for name in ("Model Statistics", "Optimization Diagnostics"):
        table = tables[name]
        assert table.columns == ["statistic", "value"]
        assert table.schema["value"] == pl.Object
        assert dict(table.iter_rows()) == result.sections[name]


@pytest.mark.parametrize("cross", (False, True))
def test_excitation_table_layout(cross, summary):
    alpha = (
        np.array([[.1, .2], [.3, .1]])
        if cross
        else np.array([.1, .2])
    )
    temporal = HawkesFit(
        np.array([.4, .8]), np.empty(0), alpha, 1.,
        -10., np.zeros(2), ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    table = summary(temporal, batch=batch).tables["Excitation Parameters"]
    expected = alpha * [2., 1.]
    effective = table.filter(
        table["parameter"] == "offspring_arrivals_per_arrival",
    )

    if cross:
        assert (
            table.columns
            == ["parameter", "target", "source: a", "source: b"]
        )
        assert effective["target"].to_list() == ["a", "b"]
        np.testing.assert_allclose(
            effective.select("source: a", "source: b").to_numpy(),
            expected,
        )

    else:
        assert table.columns == ["parameter", "source: a", "source: b"]
        np.testing.assert_allclose(
            effective.select("source: a", "source: b").to_numpy()[0],
            expected,
        )


def test_grouped_latent_mark_and_batch_tables(summary):

    q = np.array([[-.1, .1], [.2, -.2]])
    probabilities = np.array([
        [[.2, .8], [.3, .7]],
        [[.6, .4], [.1, .9]],
    ])
    temporal = LatentFit(
        np.array([.4, .8]), np.empty(0), q, np.array([1., 2.]),
        (probabilities,), None, None, None, -12., -10.,
        np.array([ORIGIN, END]), np.array([[.5, .5], [.3, .7]]),
        ORIGIN, 1., None,
    )
    batch = BatchFit(np.array([1, 2]), np.array([[0., 1.], [1., 0.]]), 0.)
    result = summary(
        temporal,
        batch=batch,
        modulate_baseline=True,
        marks={"score": MarkDistribution(("1", "2"), probabilities)},
    )
    tables = result.tables
    marks = tables["Mark Distribution: score"]
    assert marks.columns == [
        "state",
        "dimension",
        "estimated",
        "category: 1",
        "category: 2",
    ]
    assert marks["state"].to_list() == [0, 0, 1, 1]
    assert marks["dimension"].to_list() == ["a", "b", "a", "b"]
    assert marks.schema["category: 1"] == pl.Float64
    np.testing.assert_allclose(
        marks.select(
            "category: 1", "category: 2",
        ).to_numpy(),
        probabilities.reshape(
            4, 2,
        ),
    )
    rates = tables["Latent Baseline Rates"]
    assert rates.columns == ["state", "dimension: a", "dimension: b"]
    np.testing.assert_allclose(
        rates.select(
            "dimension: a", "dimension: b",
        ).to_numpy(),
        [[.4, .8], [.8, 1.6]],
    )
    batches = tables["Batch Distribution"]
    assert batches.columns == [
        "dimension",
        "estimated",
        "batch_size: 1",
        "batch_size: 2",
    ]
    np.testing.assert_allclose(
        batches.select(
            "batch_size: 1", "batch_size: 2",
        ).to_numpy(),
        batch.probabilities,
    )


def test_unestimated_distribution_table(summary):
    temporal = DeterministicFit(
        np.array([.8, 0.]), np.empty(0), -12., ORIGIN, 1., None,
    )
    probabilities = np.array([[.3, .7], [0., 0.]])
    result = summary(
        temporal,
        marks={"score": MarkDistribution(
            ("state", "estimated"),
            probabilities,
        )},
    )
    table = result.tables["Mark Distribution: score"]
    assert table.columns == [
        "dimension",
        "estimated",
        "category: state",
        "category: estimated",
    ]
    assert table["estimated"].to_list() == [True, False]
    np.testing.assert_allclose(
        table.select(
            "category: state", "category: estimated",
        ).to_numpy(),
        probabilities,
    )


@pytest.mark.parametrize("modulate_marks", (False, True))
def test_univariate_summary_tables(modulate_marks):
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
        {"score": MarkDistribution(("1", "2"), probabilities)}, batch, 0.,
    )
    result = build_summary(
        fitted,
        observation_start=ORIGIN,
        event_counts=np.array([6]),
        arrival_counts=np.array([4]),
        exposure_hours=np.array([10.]),
        modulate_baseline=True,
    )
    tables = result.tables
    assert "dimension" not in tables["Baseline Parameters"].columns
    assert tables["Excitation Parameters"].columns == ["parameter", "value"]
    np.testing.assert_allclose(
        tables["Excitation Parameters"]["value"].to_numpy(),
        [.1, .1, .15],
    )
    assert (
        tables["Latent Baseline Rates"].columns
        == ["state", "baseline_arrival_rate"]
    )
    np.testing.assert_allclose(
        tables["Latent Baseline Rates"]["baseline_arrival_rate"].to_numpy(),
        [.4, .8],
    )
    marks = tables["Mark Distribution: score"]
    assert marks.columns == [
        *(["state"] if modulate_marks else []),
        "estimated", "category: 1", "category: 2",
    ]
    np.testing.assert_allclose(
        marks.select(
            "category: 1", "category: 2",
        ).to_numpy(),
        probabilities.reshape(
            -1,
            2,
        ),
    )
    assert (
        tables["Batch Distribution"].columns
        == ["estimated", "batch_size: 1", "batch_size: 2"]
    )
    assert result.sections["Baseline Parameters"]["dimension"] == [None]


def test_summary_html_escapes_section_name():
    result = ModelSummary({"<script>": {"value": 1}})
    html = result._repr_html_()

    assert "&lt;script&gt;" in html and "<script>" not in html


def test_shared_poisson_output(poisson_model):
    assert poisson_model.evaluate().n_occurrences == 4
    assert poisson_model.summary()._repr_html_()
