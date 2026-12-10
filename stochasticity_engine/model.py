from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from typing import Self

import numpy as np
import polars as pl

from stochasticity_engine.analysis.summary import ModelSummary, build_summary
from stochasticity_engine.core._types import RecordsInput
from stochasticity_engine.core.exposure import prepare_exposure
from stochasticity_engine.core.inputs import Inputs
from stochasticity_engine.evaluation.likelihood import evaluate_history
from stochasticity_engine.evaluation.metrics import Evaluation, evaluate_fit
from stochasticity_engine.evaluation.validation import (
    prepare_history,
    prepare_out_of_sample,
)
from stochasticity_engine.forecast.prediction import (
    Forecast,
    Timestamp,
    predict_process,
    simulate_process,
)
from stochasticity_engine.inference.process import (
    MarkData,
    ProcessFit,
    fit_process,
)
from stochasticity_engine.mechanisms.batch import prepare_batches
from stochasticity_engine.mechanisms.marks import encode_mark_support
from stochasticity_engine.specifications import (
    BatchArrival,
    Calendar,
    ChangePoint,
    ExponentialKernel,
    LinearTrend,
    MarkovChain,
)


class TemporalPointProcess:
    def __init__(
        self,
        occurrences: RecordsInput,
        exposure: RecordsInput | None = None,
        *,
        timestamp: str,
        dimension: str | None = None,
        marks: str | Sequence[str] | None = None,
        mark_support: Mapping[str, Sequence[str | int]] | None = None,
        mark_smoothing: float = 0.,
        periodicity: Calendar | None = None,
        trend: LinearTrend | None = None,
        excitation: ExponentialKernel | None = None,
        latent: MarkovChain | None = None,
        batch: BatchArrival | None = None,
        changepoints: ChangePoint | None = None,
    ) -> None:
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

        if (
            isinstance(mark_smoothing, bool)
            or not isinstance(mark_smoothing, Real)
            or not isfinite(mark_smoothing)
            or mark_smoothing < 0
        ):
            raise ValueError("mark_smoothing must be finite and nonnegative.")

        self.inputs = Inputs(
            occurrences, exposure,
            timestamp=timestamp, dimension=dimension, marks=marks,
        )

        if mark_support is not None:
            self.inputs.occurrences = encode_mark_support(
                self.inputs.occurrences, self.inputs.columns_mapping.marks,
                mark_support,
            )

        self.mark_smoothing = float(mark_smoothing)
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
            mark_smoothing=self.mark_smoothing,
        )

        return self

    def predict(
        self,
        start: Timestamp,
        end: Timestamp,
        *,
        n_simulations: int = 1000,
        seed: int | None = None,
        max_arrivals: int = 100_000,
    ) -> Forecast:
        return predict_process(
            self.result, start, end,
            calendar=self.periodicity is not None,
            trend=self.trend is not None,
            n_simulations=n_simulations,
            seed=seed, max_arrivals=max_arrivals,
        )

    def simulate(
        self,
        start: Timestamp,
        end: Timestamp,
        *,
        seed: int | None = None,
        max_arrivals: int = 100_000,
    ) -> pl.DataFrame:
        timestamps, dimensions, marks = simulate_process(
            self.result, start, end,
            calendar=self.periodicity is not None,
            trend=self.trend is not None,
            seed=seed, max_arrivals=max_arrivals,
        )
        mapping = self.inputs.columns_mapping
        schema = self.inputs.occurrences.schema
        columns = [pl.Series(mapping.timestamp, timestamps)]

        if mapping.dimension is not None:
            columns.append(pl.Series(
                mapping.dimension,
                [self.result.dimensions[i] for i in dimensions],
                dtype=schema[mapping.dimension],
            ))

        for name, values in marks.items():
            columns.append(pl.Series(name, values, dtype=schema[name]))

        return pl.DataFrame(columns)

    def evaluate(
        self,
        occurrences: RecordsInput | None = None,
        exposure: RecordsInput | None = None,
    ) -> Evaluation:
        fitted = self.result
        inputs = self.inputs
        calendar = self.periodicity is not None
        modulate_baseline = (
            self.latent is not None
            and "baseline" in self.latent.modulates
        )

        if occurrences is None and exposure is None:
            hours = float(np.sum(
                (inputs.exposure["end"].to_numpy() - inputs.exposure["start"].to_numpy())
                / np.timedelta64(1, "h")
            ))

            return evaluate_fit(
                fitted, hours, calendar=calendar,
                modulate_baseline=modulate_baseline,
            )

        if occurrences is None or exposure is None:
            raise ValueError("Supply both out-of-sample occurrences and exposure.")

        mapping = inputs.columns_mapping
        training = prepare_history(
            inputs.occurrences, inputs.exposure, mapping, fitted,
        )
        out_of_sample = prepare_out_of_sample(
            occurrences, exposure, mapping, fitted, inputs.occurrences,
        )
        cuts = (
            np.asarray(self.changepoints.dates)
            if self.changepoints is not None
            else None
        )

        return evaluate_history(
            fitted, training, out_of_sample,
            calendar=calendar, trend=self.trend is not None,
            changepoints=cuts, modulate_baseline=modulate_baseline,
            reuse_training=True,
        )

    def summary(self) -> ModelSummary:
        fitted = self.result
        inputs = self.inputs
        dimensions, event_dimensions, _, _, event_counts, exposure_hours = (
            prepare_exposure(inputs)
        )
        arrival_counts = event_counts

        if self.batch is not None:
            timestamps = inputs.occurrences[inputs.columns_mapping.timestamp].to_numpy()
            mask, _ = prepare_batches(timestamps, event_dimensions)
            arrival_counts = np.bincount(
                event_dimensions[mask], minlength=len(dimensions),
            )

        return build_summary(
            fitted,
            observation_start=inputs.exposure["start"].to_numpy().min(),
            event_counts=event_counts,
            arrival_counts=arrival_counts,
            exposure_hours=exposure_hours,
            calendar=self.periodicity is not None,
            trend=self.trend is not None,
            changepoints=(
                self.changepoints.dates
                if self.changepoints is not None
                else ()
            ),
            modulate_baseline=(
                self.latent is not None
                and "baseline" in self.latent.modulates
            ),
            mark_smoothing=self.mark_smoothing,
        )
