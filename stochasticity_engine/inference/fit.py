from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stochasticity_engine.core._types import DimensionLabels
from stochasticity_engine.core.specifications import (
    BatchArrival,
    Calendar,
    ChangePoint,
    ExponentialKernel,
    LinearTrend,
    MarkovChain,
)
from stochasticity_engine.inference.deterministic import (
    DeterministicFit,
    fit_deterministic,
)
from stochasticity_engine.inference.hawkes import HawkesFit, fit_hawkes
from stochasticity_engine.inference.latent import LatentFit, fit_latent
from stochasticity_engine.mechanisms.baseline import (
    BaselineDesign,
    extended_baseline,
)
from stochasticity_engine.mechanisms.batch import (
    BatchFit,
    fit_batch_sizes,
    prepare_batches,
)
from stochasticity_engine.mechanisms.marks import fit_categorical


class MarkData(NamedTuple):
    categories: tuple[str, ...]
    codes: np.ndarray


class MarkDistribution(NamedTuple):
    """
    Fitted categorical mark distribution.

    Attributes
    ----------
    categories : tuple of str
        Category labels in probability-array order.
    probabilities : numpy.ndarray
        Probabilities of shape (dimension, category) for independent marks,
        or (state, dimension, category) for latent-state-dependent marks.
    """

    categories: tuple[str, ...]
    probabilities: np.ndarray


class ProcessFit(NamedTuple):
    """
    Common fitted representation of a temporal point process.

    Attributes
    ----------
    dimensions : tuple
        Dimension labels in fitted array order; (None,) for a univariate model.
    observation_end : numpy.datetime64
        Terminal training exposure boundary.
    n_occurrences, n_arrivals : int
        Training counts of individual occurrences and grouped arrivals.
    temporal : DeterministicFit, HawkesFit or LatentFit
        Fitted temporal parameters, likelihood and optimization diagnostics.
        Excitation and latent models additionally retain terminal history.
    marks : dict of str to MarkDistribution
        Fitted categorical mark distributions by column name.
    batch : BatchFit or None
        Fitted batch-size distribution, if enabled.
    mark_log_likelihood : float
        Training categorical mark log-likelihood contribution.
    baseline_design : BaselineDesign or None
        Training-anchored extended deterministic basis, when applicable.
    """

    dimensions: DimensionLabels
    observation_end: np.datetime64
    n_occurrences: int
    n_arrivals: int
    temporal: DeterministicFit | HawkesFit | LatentFit
    marks: dict[str, MarkDistribution]
    batch: BatchFit | None
    mark_log_likelihood: float
    baseline_design: BaselineDesign | None = None

    @property
    def temporal_log_likelihood(self) -> float:
        """Return the unpenalized temporal log-likelihood contribution."""

        return (
            self.temporal.temporal_log_likelihood
            if isinstance(self.temporal, LatentFit)
            else self.temporal.log_likelihood
        )

    @property
    def batch_log_likelihood(self) -> float:
        """Return the batch-size log-likelihood, or zero when disabled."""

        return (
            self.batch.log_likelihood
            if self.batch is not None
            else 0.
        )

    @property
    def log_likelihood(self) -> float:
        """Return the joint unpenalized temporal, mark and batch log-likelihood."""

        return (
            self.temporal_log_likelihood
            + self.mark_log_likelihood
            + self.batch_log_likelihood
        )


def fit_process(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    interval_dimensions: np.ndarray,
    dimensions: DimensionLabels,
    mark_data: dict[str, MarkData],
    *,
    periodicity: Calendar | None = None,
    trend: LinearTrend | None = None,
    excitation: ExponentialKernel | None = None,
    latent: MarkovChain | None = None,
    batch: BatchArrival | None = None,
    changepoints: ChangePoint | None = None,
    mark_smoothing: float = 0.,
) -> ProcessFit:
    n_dimensions = len(dimensions)
    cuts = (
        np.asarray(changepoints.dates)
        if changepoints is not None
        else None
    )

    if (
        cuts is not None
        and (
            cuts[0] <= starts.min()
            or cuts[-1] >= ends.max()
        )
    ):
        raise ValueError("Changepoints must lie inside the observation span.")

    options = {
        "calendar": periodicity is not None,
        "trend": trend is not None,
        "changepoints": cuts,
        "regularization": (
            periodicity.regularization
            if periodicity is not None
            else 0.
        ),
    }
    design = None

    if extended_baseline(periodicity, trend, changepoints):
        design = BaselineDesign.create(
            starts,
            ends,
            periodicity,
            trend,
            changepoints,
        )
        options["design"] = design

    arrival_mask = None
    batch_fit = None
    n_arrivals = len(timestamps)

    # Distinguish batch arrivals from individual occurrences for temporal likelihood
    # evaluation.
    if batch is not None:
        arrival_mask, sizes = prepare_batches(timestamps, event_dimensions)
        batch_fit = fit_batch_sizes(
            sizes,
            event_dimensions[arrival_mask],
            n_dimensions,
            specification=batch,
        )
        n_arrivals = len(sizes)

    mean_sizes = None if batch_fit is None else batch_fit.mean_sizes
    cross_excitation = (
        excitation is not None
        and excitation.cross_excitation
    )
    exposure = starts, ends, interval_dimensions, n_dimensions
    marks = {}
    mark_ll = 0.

    if latent is not None:
        modulate_marks = "marks" in latent.modulates
        temporal = fit_latent(
            timestamps, event_dimensions, *exposure,
            states=latent.states,
            modulate_baseline="baseline" in latent.modulates,
            modulate_marks=modulate_marks,
            mark_codes=tuple(
                m.codes for m in mark_data.values()
            ),
            n_categories=tuple(
                len(m.categories) for m in mark_data.values()
            ),
            excitation=excitation is not None,
            cross_excitation=cross_excitation,
            arrival_mask=arrival_mask,
            batch_mean_sizes=mean_sizes,
            mark_regularization=latent.mark_regularization,
            mark_smoothing=mark_smoothing,
            maxiter=latent.maxiter,
            **options,
        )
        marks = {
            name: MarkDistribution(
                data.categories,
                probabilities if modulate_marks else probabilities[0],
            )
            for (name, data), probabilities in zip(
                mark_data.items(), temporal.mark_probabilities,
            )
        }
        mark_ll = temporal.log_likelihood - temporal.temporal_log_likelihood

    else:
        if excitation is not None:
            temporal = fit_hawkes(
                timestamps,
                event_dimensions,
                *exposure,
                cross_excitation=cross_excitation,
                arrival_mask=arrival_mask,
                batch_mean_sizes=mean_sizes,
                **options,
            )

        else:
            times, dims = (
                (timestamps, event_dimensions)
                if arrival_mask is None
                else (timestamps[arrival_mask], event_dimensions[arrival_mask])
            )
            temporal = fit_deterministic(times, dims, *exposure, **options)

        for name, data in mark_data.items():
            probabilities, ll = fit_categorical(
                data.codes, event_dimensions,
                n_dimensions, len(data.categories),
                smoothing=mark_smoothing,
            )
            marks[name] = MarkDistribution(data.categories, probabilities)
            mark_ll += ll

    return ProcessFit(
        dimensions,
        ends.max(),
        len(timestamps),
        n_arrivals,
        temporal,
        marks,
        batch_fit,
        float(mark_ll),
        design,
    )
