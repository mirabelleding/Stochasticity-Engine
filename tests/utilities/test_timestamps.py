from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pytest
from stochasticity_engine.core.specifications import ChangePoint
from stochasticity_engine.forecast.prediction import _timestamp
from stochasticity_engine.utilities.timestamps import to_datetime64


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("value", (
    "NaT", "nat", "NAT", "", None,
    np.datetime64("NaT", "ns"),
))
def test_missing_timestamp(value):
    assert np.isnat(to_datetime64(value))

    with pytest.raises(
        ValueError,
        match="Forecast timestamps cannot be missing",
    ):
        _timestamp(value)

    with pytest.raises(
        ValueError,
        match="Changepoints cannot contain missing timestamps",
    ):
        ChangePoint([value])


@pytest.mark.parametrize("value,unit", (
    (date(2500, 1, 1), "D"),
    (datetime(2026, 1, 1, 1, 2, 3, 456), "us"),
    ("2026-01-01T00:00:00.000000001", "ns"),
    (np.datetime64("2026-01-01", "D"), "D"),
))
def test_timestamp_precision(value, unit):
    timestamp = _timestamp(value)
    cut, = ChangePoint([value]).dates

    assert timestamp == cut == np.datetime64(value)
    assert np.datetime_data(timestamp.dtype)[0] == unit
    assert np.datetime_data(cut.dtype)[0] == unit
