from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from stochasticity_engine.core.inputs import Inputs


def prepare_exposure(inputs: Inputs):
    occurrences, exposure = inputs.occurrences, inputs.exposure
    dimension = inputs.columns_mapping.dimension

    if dimension is None:
        dimensions = (None,)
        event_dimensions = np.zeros(occurrences.height, dtype=np.int64)
        interval_dimensions = np.zeros(exposure.height, dtype=np.int64)
    else:
        labels = exposure[dimension].unique().sort()
        dimensions = tuple(labels.to_list())
        dtype = pl.Enum(labels.cast(pl.String).to_list())

        event_dimensions = (
            occurrences[dimension]
            .cast(pl.String)
            .cast(dtype)
            .to_physical()
            .cast(pl.Int64)
            .to_numpy()
        )

        interval_dimensions = (
            exposure[dimension]
            .cast(pl.String)
            .cast(dtype)
            .to_physical()
            .cast(pl.Int64)
            .to_numpy()
        )

    # Subtract timestamps before converting to floating-point hours.
    interval_hours = (
        (exposure["end"].to_numpy() - exposure["start"].to_numpy())
        / np.timedelta64(1, "h")
    )

    event_counts = np.bincount(
        event_dimensions, minlength=len(dimensions)
    )

    exposure_hours = np.bincount(
        interval_dimensions,
        weights=interval_hours,
        minlength=len(dimensions),
    )

    return (
        dimensions,
        event_dimensions,
        interval_dimensions,
        interval_hours,
        event_counts,
        exposure_hours,
    )
