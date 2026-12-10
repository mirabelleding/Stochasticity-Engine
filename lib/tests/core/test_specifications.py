from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import numpy as np
import pytest
from stochasticity_engine import ExponentialKernel, MarkovChain
from stochasticity_engine.core.specifications import (
    BatchArrival,
    Calendar,
    ChangePoint,
    LinearTrend,
    LogarithmicTrend,
    PiecewiseLinearTrend,
    PolynomialTrend,
    SaturatingTrend,
)


@pytest.mark.parametrize("factory, options, choices", (
    (
        Calendar,
        {"components": ("invalid",)},
        "'weekday', 'hour', 'weekhour', 'month'",
    ),
    (MarkovChain, {"kind": "invalid"}, "'ctmc'"),
    (MarkovChain, {"modulates": ("invalid",)}, "'baseline', 'marks'"),
    (
        BatchArrival,
        {"distribution": "invalid"},
        "'empirical', 'geometric', 'shifted_poisson'",
    ),
    (
        ChangePoint,
        {"dates": ("2026-01-01",), "effect": "invalid"},
        "'level', 'slope', 'both'",
    ),
))
def test_mechanism_option_errors(factory, options, choices):
    with pytest.raises(ValueError) as exc:
        factory(**options)

    assert "invalid" in str(exc.value)
    assert str(exc.value).splitlines()[1].endswith(f"{choices}.")


@pytest.mark.parametrize("factory", (
    lambda: Calendar(-1.),
    lambda: Calendar(np.nan),
    lambda: ExponentialKernel("yes"),
    lambda: MarkovChain(states=1),
    lambda: MarkovChain(states=2.5),
    lambda: MarkovChain(modulates=()),
    lambda: MarkovChain(modulates=("marks", "marks")),
    lambda: MarkovChain(maxiter=0),
    lambda: MarkovChain(mark_regularization=-1),
    lambda: ChangePoint([]),
    lambda: ChangePoint("2026-01-05"),
    lambda: ChangePoint(["2026-01-05", "2026-01-05"]),
    lambda: ChangePoint(["2026-01-06", "2026-01-05"]),
    lambda: ChangePoint(["2026-01-05T12:00:00Z"]),
    lambda: ChangePoint([datetime(2026, 1, 5, tzinfo=timezone.utc)]),
))
def test_invalid_specification(factory):
    with pytest.raises((ValueError, TypeError)):
        factory()


def test_immutable_specifications():
    specification = MarkovChain(modulates=["baseline", "marks"])
    assert specification.modulates == ("baseline", "marks")

    with pytest.raises(FrozenInstanceError):
        specification.states = 4

    dates = ["2026-01-05T00:00:00.000000001", "2026-01-05T00:00:00.000000002"]
    cuts = ChangePoint(dates)
    assert cuts.dates[1] - cuts.dates[0] == np.timedelta64(1, "ns")
    dates.clear()
    assert len(cuts.dates) == 2


ORIGIN = np.datetime64("2026-01-31T23:00", "m")


def times(hours):
    return ORIGIN + np.asarray(hours, dtype="timedelta64[h]")


@pytest.mark.parametrize("bad", [
    lambda: Calendar(components=("hour", "weekhour")),
    lambda: Calendar(components=()),
    lambda: Calendar(smoothing=-1.),
    lambda: LinearTrend(regularization=-1.),
    lambda: ChangePoint(times([2]), regularization=np.inf),
    lambda: PiecewiseLinearTrend(knots=times([3, 2])),
])
def test_invalid_baseline_specifications(bad):
    with pytest.raises(ValueError):
        bad()


@pytest.mark.parametrize("options", (
    {"support": []},
    {"support": [1, 1]},
    {"support": [0, 1]},
    {"support": [True, 2]},
    {"support": [1.5, 2]},
    {"distribution": "geometric", "support": [1, 2]},
    {"smoothing": -1.},
    {"smoothing": np.inf},
    {"smoothing": np.nan},
))
def test_invalid_batch_specification(options):
    with pytest.raises(ValueError):
        BatchArrival(**options)


@pytest.mark.parametrize("factory", (
    lambda: PolynomialTrend(degree=True),
    lambda: PolynomialTrend(degree=1),
    lambda: PolynomialTrend(degree=6),
    lambda: PolynomialTrend(degree=2.5),
    lambda: PolynomialTrend(tolerance=0.),
    lambda: LogarithmicTrend(rate=0.),
    lambda: SaturatingTrend(rate=np.inf),
    lambda: SaturatingTrend(tolerance=np.nan),
    lambda: LogarithmicTrend(regularization=-1.),
))
def test_invalid_nonlinear_specification(factory):
    with pytest.raises(ValueError):
        factory()
