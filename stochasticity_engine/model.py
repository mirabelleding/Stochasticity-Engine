from __future__ import annotations

from math import isfinite
from numbers import Real
from typing import Self

import numpy as np
import polars as pl

from stochasticity_engine.core._types import (
    MarkColumns,
    MarkSupport,
    RecordsInput,
    Timestamp,
)
from stochasticity_engine.core.inputs import Inputs, prepare_exposure
from stochasticity_engine.core.outputs import Evaluation, Forecast, ModelSummary
from stochasticity_engine.core.specifications import (
    BatchArrival,
    Calendar,
    ChangePoint,
    ExponentialKernel,
    LinearTrend,
    MarkovChain,
)
from stochasticity_engine.evaluation.likelihood import evaluate_history
from stochasticity_engine.evaluation.metrics import evaluate_fit
from stochasticity_engine.evaluation.summary import build_summary
from stochasticity_engine.evaluation.validation import (
    prepare_history,
    prepare_out_of_sample,
)
from stochasticity_engine.forecast.prediction import (
    predict_process,
    simulate_process,
)
from stochasticity_engine.inference.fit import MarkData, ProcessFit, fit_process
from stochasticity_engine.mechanisms.batch import prepare_batches
from stochasticity_engine.mechanisms.marks import encode_mark_support


class TemporalPointProcess:
    """
    Composable temporal point process with optional stochastic mechanisms.

    Parameters
    ----------
    occurrences : RecordsInput
        Observed occurrence records. Accepts a pandas or Polars DataFrame,
        a column mapping or a sequence of record mappings.
    exposure : RecordsInput or None, default=None
        Half-open observation intervals with ``start`` and ``end`` columns
        and the dimension column, if specified. Intervals must not overlap
        within a dimension and must cover every occurrence. If omitted,
        continuous exposure is inferred from the occurrence timestamps.
    timestamp : str
        Name of the occurrence timestamp column.
    dimension : str or None, default=None
        Name of the dimension column. None defines a univariate process.
    marks : str, sequence of str or None, default=None
        Categorical mark column names.
    mark_support : mapping of str to sequence of str or int, or None, default=None
        Explicit category support for selected marks, including unobserved
        categories. Observed values must belong to the supplied support.
    mark_smoothing : float, default=0.
        Nonnegative additive smoothing for independent categorical marks.
    periodicity : Calendar or None, default=None
        Calendar-dependent baseline effects.
    trend : LinearTrend or None, default=None
        Temporal trend specification, including subclasses of LinearTrend.
    excitation : ExponentialKernel or None, default=None
        Historical self- or cross-excitation.
    latent : MarkovChain or None, default=None
        Latent-state modulation of baseline intensity and/or marks.
    batch : BatchArrival or None, default=None
        Batch-size mechanism. Groups occurrences with identical timestamps
        and dimensions into arrivals when enabled.
    changepoints : ChangePoint or None, default=None
        Prespecified structural changes in the deterministic baseline.

    Notes
    -----
    Omitted mechanisms are disabled. With no mechanisms, the temporal
    model is a homogeneous Poisson process for each dimension. Call
    ``fit()`` before accessing fitted results, evaluating or forecasting.
    Numerical intensities are expressed per hour.
    """

    def __init__(
        self,
        occurrences: RecordsInput,
        exposure: RecordsInput | None = None,
        *,
        timestamp: str,
        dimension: str | None = None,
        marks: MarkColumns | None = None,
        mark_support: MarkSupport | None = None,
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
                raise TypeError(
                    f"{name} must be {specification.__name__} or None.",
                )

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
            timestamp=timestamp,
            dimension=dimension,
            marks=marks,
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
        """
        Fitted process representation.

        Raises
        ------
        RuntimeError
            If the model has not been fitted successfully.
        """

        if self._result is None:
            raise RuntimeError("Call fit() before accessing the fitted result.")

        return self._result

    def fit(self) -> Self:
        """
        Estimate the parameters of the configured process.

        Returns
        -------
        Self
            The fitted instance, enabling method chaining.

        Raises
        ------
        ConvergenceError
            If numerical estimation fails to find a valid solution.

        Notes
        -----
        The inference procedure is selected according to the active excitation
        and latent-state mechanisms. The fitted result is retained on the
        instance and reused by subsequent evaluation and forecasting calls.
        """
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
        """
        Forecast occurrence distributions and expected intensities.

        Parameters
        ----------
        start, end : Timestamp
            Timezone-naive boundaries of the half-open forecast interval.
            Start must not precede the fitted observation endpoint, and end
            must be strictly later than start.
        n_simulations : int, default=1000
            Positive number of independent simulated future trajectories.
        seed : int or None, default=None
            Seed for reproducible Monte Carlo simulation.
        max_arrivals : int, default=100_000
            Maximum number of simulated arrivals per trajectory, including
            any intervening interval before the requested forecast start.

        Returns
        -------
        Forecast
            Occurrence count distributions, first-arrival probabilities,
            expected intensities and predictive mark distributions.

        Notes
        -----
        Forecasts assume continuous future exposure across modelled dimensions
        and are conditional on the fitted parameters and observation history.
        Expected intensities are calculated independently of Monte Carlo
        simulation. Parameter estimation uncertainty is not propagated.
        """

        return predict_process(
            self.result, start, end,
            calendar=self.periodicity is not None,
            trend=self.trend is not None,
            n_simulations=n_simulations,
            seed=seed,
            max_arrivals=max_arrivals,
        )

    def simulate(
        self,
        start: Timestamp,
        end: Timestamp,
        *,
        seed: int | None = None,
        max_arrivals: int = 100_000,
    ) -> pl.DataFrame:
        """
        Simulate a single future occurrence trajectory.

        Parameters
        ----------
        start, end : Timestamp
            Timezone-naive boundaries of the half-open simulation interval.
            Start must not precede the fitted observation endpoint, and end
            must be strictly later than start.
        seed : int or None, default=None
            Seed for reproducible simulation.
        max_arrivals : int, default=100_000
            Maximum number of simulated arrivals, including arrivals in any
            intervening interval before the requested start.

        Returns
        -------
        polars.DataFrame
            Simulated occurrence records using the original timestamp,
            dimension and mark column names. Batch arrivals are expanded into
            individual occurrence records.

        Notes
        -----
        Future exposure is assumed continuous. The process evolves from the
        fitted observation endpoint even if the requested interval begins later.
        """
        timestamps, dimensions, marks = simulate_process(
            self.result, start, end,
            calendar=self.periodicity is not None,
            trend=self.trend is not None,
            seed=seed,
            max_arrivals=max_arrivals,
        )

        mapping = self.inputs.columns_mapping
        schema = self.inputs.occurrences.schema
        columns = [pl.Series(mapping.timestamp, timestamps)]

        if mapping.dimension is not None:
            columns.append(
                pl.Series(
                    mapping.dimension,
                    [self.result.dimensions[i] for i in dimensions],
                    dtype=schema[mapping.dimension],
                )
            )

        for name, values in marks.items():
            columns.append(pl.Series(name, values, dtype=schema[name]))

        return pl.DataFrame(columns)

    def evaluate(
        self,
        occurrences: RecordsInput | None = None,
        exposure: RecordsInput | None = None,
    ) -> Evaluation:
        """
        Evaluate the fitted process in or out of sample.

        Parameters
        ----------
        occurrences : RecordsInput or None, default=None
            Held-out occurrences using the training column mapping. If supplied,
            exposure must also be supplied. Empty held-out periods are allowed.
        exposure : RecordsInput or None, default=None
            Held-out exposure intervals following the training observation span.

        Returns
        -------
        Evaluation
            Likelihood contributions, observation counts and exposure duration.
            AIC and BIC are available only for in-sample evaluation.

        Notes
        -----
        If both arguments are omitted, stored training likelihoods are reused.
        Out-of-sample evaluation retains fitted parameters, historical excitation
        and latent-state information without refitting. Unseen dimensions are
        rejected; marks outside the fitted category support have zero probability.
        """
        fitted = self.result
        inputs = self.inputs
        calendar = self.periodicity is not None
        modulate_baseline = (
            self.latent is not None
            and "baseline" in self.latent.modulates
        )

        if occurrences is None and exposure is None:
            hours = float(
                np.sum(
                    (
                        inputs.exposure["end"].to_numpy()
                        - inputs.exposure["start"].to_numpy()
                    ) / np.timedelta64(1, "h")
                )
            )

            return evaluate_fit(
                fitted, hours,
                calendar=calendar,
                modulate_baseline=modulate_baseline,
            )

        if occurrences is None or exposure is None:
            raise ValueError(
                "Supply both out-of-sample occurrences and exposure.",
            )

        mapping = inputs.columns_mapping
        training = prepare_history(
            inputs.occurrences,
            inputs.exposure,
            mapping, fitted,
        )
        out_of_sample = prepare_out_of_sample(
            occurrences, exposure, mapping,
            fitted, inputs.occurrences,
        )
        cuts = (
            np.asarray(self.changepoints.dates)
            if self.changepoints is not None
            else None
        )

        return evaluate_history(
            fitted, training, out_of_sample,
            calendar=calendar,
            trend=self.trend is not None,
            changepoints=cuts,
            modulate_baseline=modulate_baseline,
            reuse_training=True,
        )

    def summary(self) -> ModelSummary:
        """
        Summarize the fitted mechanisms and their estimated parameters.

        Returns
        -------
        ModelSummary
            Structured statistical and parameter summaries, with filtered
            latent-state probabilities when applicable.
        """
        fitted = self.result
        inputs = self.inputs
        dimensions, event_dimensions, _, _, event_counts, exposure_hours = (
            prepare_exposure(inputs)
        )
        arrival_counts = event_counts

        if self.batch is not None:
            timestamps = (
                inputs.occurrences[inputs.columns_mapping.timestamp]
                .to_numpy()
            )

            mask, _ = prepare_batches(timestamps, event_dimensions)
            arrival_counts = np.bincount(
                event_dimensions[mask],
                minlength=len(dimensions),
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
