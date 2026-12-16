from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from stochasticity_engine.core.inputs import Inputs
from stochasticity_engine.mechanisms.marks import fit_categorical, fit_marks


@pytest.mark.parametrize("smoothing", [0., .5, 1.])
def test_categorical_smoothing(smoothing):
    codes = np.array([0, 0, 1])
    dimensions = np.zeros(3, dtype=int)
    probabilities, ll = fit_categorical(
        codes, dimensions, 2, 3,
        smoothing=smoothing,
    )
    expected = (
        (np.array([2., 1., 0.]) + smoothing)
        / (3 + 3 * smoothing)
    )
    np.testing.assert_allclose(probabilities[0], expected)
    np.testing.assert_allclose(
        probabilities[1],
        np.full(3, 1 / 3) if smoothing else np.zeros(3),
    )
    assert ll == pytest.approx(
        2 * np.log(expected[0]) + np.log(expected[1]),
    )


def test_categorical():
    probabilities, ll = fit_categorical(
        np.array([0, 0, 2, 1, 1]), np.array([0, 0, 0, 1, 1]), 3, 4,
    )
    np.testing.assert_allclose(
        probabilities,
        [[2/3, 0, 1/3, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
    )
    assert ll == pytest.approx(2 * np.log(2/3) + np.log(1/3))


def test_marks_preserve_enum_order():

    inputs = Inputs(pl.DataFrame({
        "time": [
            "2026-01-05 00:00", "2026-01-05 01:00",
            "2026-01-05 02:00",
        ],
        "severity": pl.Series(
            ["high", "low", "high"],
            dtype=pl.Enum(["low", "high", "unused"]),
        ),
        "kind": ["a", "b", "b"],
    }), timestamp="time", marks=("severity", "kind"))
    fitted = fit_marks(inputs, np.zeros(3, dtype=np.int64), 1)
    assert fitted["severity"].categories == ("low", "high", "unused")
    np.testing.assert_allclose(
        fitted["severity"].probabilities,
        [[1/3, 2/3, 0]],
    )
    assert fitted["kind"].categories == ("a", "b")
    assert sum(m.log_likelihood for m in fitted.values()) == pytest.approx(
        2 * (np.log(1/3) + 2*np.log(2/3)),
    )
