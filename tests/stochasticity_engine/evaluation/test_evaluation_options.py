from itertools import product

import numpy as np
import pytest
from stochasticity_engine import (
    Calendar,
    MarkovChain,
    ModelOptimizer,
    TemporalPointProcess,
    chronological_split,
)
from stochasticity_engine.evaluation.likelihood import History, evaluate_history
from stochasticity_engine.evaluation.validation import occurrence_cutoff
from stochasticity_engine.inference.process import MarkData, fit_process
from stochasticity_engine.mechanisms.marks import fit_categorical

ORIGIN = np.datetime64("2026-01-05T00:00", "us")


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


@pytest.mark.parametrize(
    ("hours", "size", "cut"),
    [
        ([0, 1, 2, 100, 101], .4, 100),
        ([101, 100, 2, 0, 1], .4, 100),
        ([1, 2, 3, 3, 3, 10], .5, 3),
        ([1, 1, 1, 10], .99, 10),
        ([1, 2, 2, 3], .5, 2),
    ],
)
def test_occurrence_cutoff(hours, size, cut):
    assert occurrence_cutoff(times(hours), size) == times(cut)


@pytest.mark.parametrize("size", [0., 1., -.2, 1.1, np.nan, np.inf, True, "0.2"])
def test_invalid_test_size(size):
    with pytest.raises(ValueError, match="test_size"):
        occurrence_cutoff(times([1, 2]), size)


def test_single_timestamp_cannot_split():
    with pytest.raises(ValueError, match="distinct timestamps"):
        occurrence_cutoff(times([1, 1]), .5)


@pytest.mark.parametrize("smoothing", [0., .5, 1.])
def test_categorical_smoothing(smoothing):
    codes = np.array([0, 0, 1])
    dimensions = np.zeros(3, dtype=int)
    probabilities, ll = fit_categorical(
        codes, dimensions, 2, 3, smoothing=smoothing,
    )
    expected = (np.array([2., 1., 0.]) + smoothing) / (3 + 3 * smoothing)
    np.testing.assert_allclose(probabilities[0], expected)
    np.testing.assert_allclose(
        probabilities[1],
        np.full(3, 1 / 3) if smoothing else np.zeros(3),
    )
    assert ll == pytest.approx(2 * np.log(expected[0]) + np.log(expected[1]))


@pytest.mark.parametrize(("latent", "smoothing"), tuple(product((False, True), (0., .5))))
def test_process_smoothing(latent, smoothing):
    train = History(
        times([1, 2, 3, 5, 6, 7]), np.zeros(6, dtype=int),
        times([0]), times([8]), np.array([0]),
        {"mark": np.array([0, 0, 0, 1, 1, 1])},
    )
    test = History(
        times([9]), np.array([0]),
        times([8]), times([10]), np.array([0]), {"mark": np.array([2])},
    )
    fitted = fit_process(
        *train[:5], (None,), {"mark": MarkData(("a", "b", "c"), train.marks["mark"])},
        latent=MarkovChain() if latent else None,
        mark_smoothing=smoothing,
    )
    expected = (np.array([3., 3., 0.]) + smoothing) / (6 + 3 * smoothing)
    np.testing.assert_allclose(fitted.marks["mark"].probabilities[0], expected)
    score = evaluate_history(fitted, train, test)

    reused = evaluate_history(fitted, train, test, reuse_training=True)
    np.testing.assert_allclose(reused[:8], score[:8], rtol=1e-8, atol=1e-8)

    if smoothing:
        assert score.mark_log_likelihood == pytest.approx(np.log(expected[2]))
        assert np.isfinite(score.log_likelihood)

    else:
        assert np.isneginf(score.log_likelihood)

    assert np.isfinite(score.temporal_log_likelihood)


def data():
    pl = pytest.importorskip("polars")

    return (
        pl.DataFrame({"time": times([1, 2, 3, 3, 100, 101]), "mark": [1, 1, 2, 2, 3, 3]}),
        pl.DataFrame({"start": times([0]), "end": times([110])}),
    )


def test_split_by_count():
    occurrences, exposure = data()
    split = chronological_split(
        occurrences, exposure, timestamp="time", marks="mark", test_size=.3,
    )
    assert split.train_occurrences.height == 4
    assert split.test_occurrences.height == 2
    assert split.train_exposure["end"].to_numpy()[0] == times(100)
    assert split.test_exposure["start"].to_numpy()[0] == times(100)

    with pytest.raises(ValueError, match="exactly one"):
        chronological_split(
            occurrences, exposure, cutoff=times(100), test_size=.3, timestamp="time",
        )


def test_explicit_support_and_smoothing():
    occurrences, exposure = data()
    split = chronological_split(
        occurrences, exposure, timestamp="time", marks="mark", test_size=.3,
    )
    model = TemporalPointProcess(
        split.train_occurrences, split.train_exposure,
        timestamp="time", marks="mark",
        mark_support={"mark": range(1, 4)}, mark_smoothing=.5,
    ).fit()
    mark = model.result.marks["mark"]
    assert mark.categories == ("1", "2", "3")
    np.testing.assert_allclose(mark.probabilities[0], [2.5 / 5.5, 2.5 / 5.5, .5 / 5.5])
    score = model.evaluate(split.test_occurrences, split.test_exposure)
    assert score.mark_log_likelihood == pytest.approx(2 * np.log(.5 / 5.5))


@pytest.mark.parametrize("support", [{"unknown": [1]}, {"mark": [1]}, {"mark": [1, 1, 2]}, {"mark": []}])
def test_invalid_support(support):
    occurrences, exposure = data()

    with pytest.raises(ValueError):
        TemporalPointProcess(
            occurrences, exposure, timestamp="time", marks="mark", mark_support=support,
        )


@pytest.mark.parametrize("metric", ["aic", "bic", "out_of_sample_temporal_log_likelihood"])
def test_optimizer_sorting(metric):
    occurrences, exposure = data()
    table = ModelOptimizer(
        occurrences=occurrences, exposure=exposure, timestamp="time", marks="mark",
        mark_support={"mark": range(1, 4)}, mark_smoothing=.5,
        configurations={"Poisson": {}, "Calendar": {"periodicity": Calendar()}},
        test_size=.3, objective=metric,
    ).run().results
    assert table[metric].is_sorted(descending=metric.endswith("log_likelihood"))

    if metric.startswith("out_of_sample_"):
        assert np.isfinite(table["out_of_sample_log_likelihood"].to_numpy()).all()
        assert table["out_of_sample_n_occurrences"].to_list() == [2, 2]

    else:
        assert "out_of_sample_log_likelihood" not in table.columns
        assert table["out_of_sample_evaluate_seconds"].null_count() == table.height
        assert table["n_occurrences"].to_list() == [4, 4]
