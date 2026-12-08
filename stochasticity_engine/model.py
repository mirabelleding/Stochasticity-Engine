from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Self

import numpy as np

from stochasticity_engine.inference.process import (
    MarkData,
    ProcessFit,
    fit_process,
)
from stochasticity_engine.specifications import (
    BatchArrival,
    Calendar,
    ChangePoint,
    ExponentialKernel,
    LinearTrend,
    MarkovChain,
)

if TYPE_CHECKING:
    from stochasticity_engine.core._types import RecordsInput


class TemporalPointProcess:
    def __init__(
        self,
        occurrences: RecordsInput,
        exposure: RecordsInput | None = None,
        *,
        timestamp: str,
        dimension: str | None = None,
        marks: str | Sequence[str] | None = None,
        periodicity: Calendar | None = None,
        trend: LinearTrend | None = None,
        excitation: ExponentialKernel | None = None,
        latent: MarkovChain | None = None,
        batch: BatchArrival | None = None,
        changepoints: ChangePoint | None = None,
    ) -> None:
        from stochasticity_engine.core.inputs import Inputs

        for name, value, specification in (
            ("periodicity", periodicity, Calendar),
            ("trend", trend, LinearTrend),
            ("excitation", excitation, ExponentialKernel),
            ("latent", latent, MarkovChain),
            ("batch", batch, BatchArrival),
            ("changepoints", changepoints, ChangePoint),
        ):
            if value is not None and not isinstance(value, specification):
                raise TypeError(f"{name} must be {specification.__name__} or None.")

        if (
            latent is not None
            and "marks" in latent.modulates
            and not marks
        ):
            raise ValueError("Latent mark modulation requires observed marks.")

        self.inputs = Inputs(
            occurrences, exposure,
            timestamp=timestamp, dimension=dimension, marks=marks,
        )
        self.periodicity = periodicity
        self.trend = trend
        self.excitation = excitation
        self.latent = latent
        self.batch = batch
        self.changepoints = changepoints
        self._result: ProcessFit | None = None

    @property
    def result(self) -> ProcessFit:
        if self._result is None:
            raise RuntimeError("Call fit() before accessing the fitted result.")

        return self._result

    def fit(self) -> Self:
        from stochasticity_engine.core.exposure import prepare_exposure

        inputs = self.inputs
        occurrences, exposure = inputs.occurrences, inputs.exposure
        dimensions, event_dimensions, interval_dimensions, _, _, _ = (
            prepare_exposure(inputs)
        )
        mark_data = {}

        for name in inputs.columns_mapping.marks:
            column = occurrences[name]
            mark_data[name] = MarkData(
                tuple(column.dtype.categories.to_list()),
                column.to_physical()
                .to_numpy()
                .astype(np.int64, copy=False),
            )

        self._result = fit_process(
            occurrences[inputs.columns_mapping.timestamp].to_numpy(),
            event_dimensions,
            exposure["start"].to_numpy(), exposure["end"].to_numpy(),
            interval_dimensions, dimensions, mark_data,
            periodicity=self.periodicity,
            trend=self.trend,
            excitation=self.excitation,
            latent=self.latent,
            batch=self.batch,
            changepoints=self.changepoints,
        )

        return self

    def predict(self, start, end):
        raise NotImplementedError("Forecasting is not yet implemented.")

    def simulate(self, start, end):
        raise NotImplementedError("Simulation is not yet implemented.")

    def summary(self):
        raise NotImplementedError("Model summaries are not yet implemented.")

    def plot(self):
        raise NotImplementedError("Plotting is not yet implemented.")
