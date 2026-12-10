import polars as pl
import pytest

from stochasticity_engine import BatchArrival, Calendar, ChangePoint, MarkovChain, ModelOptimizer
from stochasticity_engine.evaluation.optimizer import _objective_directions


@pytest.mark.parametrize("factory, options, choices", (
    (Calendar, {"components": ("invalid",)}, "'weekday', 'hour', 'weekhour', 'month'"),
    (MarkovChain, {"kind": "invalid"}, "'ctmc'"),
    (MarkovChain, {"modulates": ("invalid",)}, "'baseline', 'marks'"),
    (BatchArrival, {"distribution": "invalid"}, "'empirical', 'geometric', 'shifted_poisson'"),
    (ChangePoint, {"dates": ("2026-01-01",), "effect": "invalid"}, "'level', 'slope', 'both'"),
))
def test_mechanism_option_errors(factory, options, choices):
    with pytest.raises(ValueError) as exc:
        factory(**options)

    assert "invalid" in str(exc.value)
    assert str(exc.value).splitlines()[1].endswith(f"{choices}.")


@pytest.mark.parametrize("options, label, choices", (
    ({"method": "invalid"}, "Available methods:", "'grid', 'random', 'bayesian'"),
    ({"objective": "invalid"}, "Available objectives:", ", ".join(map(repr, _objective_directions()))),
))
def test_optimizer_option_errors(options, label, choices):
    with pytest.raises(ValueError) as exc:
        ModelOptimizer(pl.DataFrame(), timestamp="time", configurations=[{}], **options)

    assert "invalid" in str(exc.value)
    assert str(exc.value).splitlines()[1] == f"{label} {choices}."
