from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.stats import geom, poisson

from stochasticity_engine.core.specifications import BatchArrival
from stochasticity_engine.mechanisms.marks import fit_categorical


class BatchFit(NamedTuple):
    """
    Fitted dimension-specific distribution of arrival multiplicities.

    Attributes
    ----------
    sizes : numpy.ndarray
        Batch sizes represented in the probability array.
    probabilities : numpy.ndarray
        Probabilities with dimension and batch-size axes. For parametric
        distributions, these cover only a finite subset of the support.
    log_likelihood : float
        Training batch-size log-likelihood.
    distribution : str
        Empirical, geometric or shifted Poisson distribution identifier.
    parameter : numpy.ndarray or None
        Dimension-specific geometric success probabilities or Poisson
        excess-count means; None for the empirical distribution.
    """

    # For parametric distributions, these arrays represent a finite subset of the support.
    sizes: np.ndarray
    probabilities: np.ndarray
    log_likelihood: float
    distribution: str = "empirical"
    parameter: np.ndarray | None = None

    @property
    def mean_sizes(self) -> np.ndarray:
        """
        Return expected batch sizes in dimension order using full distribution support.
        """

        if self.distribution == "geometric":
            return 1 / self.parameter

        if self.distribution == "shifted_poisson":
            return 1 + self.parameter

        means = self.probabilities @ self.sizes

        return np.where(means > 0, means, 1.)

    def log_probabilities(
        self,
        sizes: np.ndarray,
        dimensions: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate log probabilities for observed batch sizes.

        Parameters
        ----------
        sizes : numpy.ndarray
            Positive integer batch sizes.
        dimensions : numpy.ndarray
            Corresponding integer dimension indices.

        Returns
        -------
        numpy.ndarray
            Log probabilities for the paired sizes and dimensions. Sizes outside
            the fitted empirical support have log probability -inf.
        """

        if self.distribution == "geometric":
            return geom.logpmf(sizes, self.parameter[dimensions])

        if self.distribution == "shifted_poisson":
            return poisson.logpmf(sizes - 1, self.parameter[dimensions])

        codes = np.minimum(
            np.searchsorted(self.sizes, sizes),
            len(self.sizes) - 1,
        )
        probabilities = np.where(
            self.sizes[codes] == sizes,
            self.probabilities[dimensions, codes], 0.,
        )

        with np.errstate(divide="ignore"):
            return np.log(probabilities)


def prepare_batches(
    timestamps: np.ndarray,
    event_dimensions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Group exact (timestamp, dimension) ties without changing occurrence order.
    order = np.lexsort((event_dimensions, timestamps))
    times, dims = timestamps[order], event_dimensions[order]
    boundaries = np.r_[
        0,
        np.flatnonzero(
            (times[1:] != times[:-1])
            | (dims[1:] != dims[:-1])
        ) + 1,
        order.size,
    ]
    first = order[boundaries[:-1]]
    sizes = np.diff(boundaries)
    mask = np.zeros(order.size, dtype=bool)
    mask[first] = True

    return mask, sizes[np.argsort(first)]


def fit_batch_sizes(
    sizes: np.ndarray,
    arrival_dimensions: np.ndarray,
    n_dimensions: int,
    *,
    specification: BatchArrival = BatchArrival(),
) -> BatchFit:
    distribution, smoothing = specification.distribution, specification.smoothing

    if distribution == "empirical":
        support = (
            np.unique(sizes)
            if specification.support is None
            else np.asarray(specification.support, dtype=np.int64)
        )

        if not np.isin(sizes, support).all():
            raise ValueError(
                "Observed batch sizes outside the specified support.",
            )

        probabilities, ll = fit_categorical(
            np.searchsorted(support, sizes), arrival_dimensions,
            n_dimensions, support.size,
            smoothing=smoothing,
        )

        return BatchFit(support, probabilities, ll)

    counts = np.bincount(arrival_dimensions, minlength=n_dimensions)
    excess = np.bincount(
        arrival_dimensions,
        weights=sizes - 1,
        minlength=n_dimensions,
    )
    # Store a finite subset of the support for summaries without truncating
    # the distribution used for likelihood evaluation and simulation.
    support = np.unique(np.r_[1, sizes])

    if distribution == "geometric":
        # Beta(a, a) posterior mean for the geometric success probability.
        denominator = counts + excess + 2 * smoothing
        parameter = np.divide(
            counts + smoothing, denominator,
            out=np.ones(n_dimensions),
            where=denominator > 0,
        )
        probabilities = geom.pmf(support[None, :], parameter[:, None])
        ll = geom.logpmf(sizes, parameter[arrival_dimensions]).sum()

    else:
        # Gamma(a, rate=a) posterior mean for the Poisson excess count.
        denominator = counts + smoothing
        parameter = np.divide(
            excess + smoothing, denominator,
            out=np.zeros(n_dimensions),
            where=denominator > 0,
        )
        probabilities = poisson.pmf(support[None, :] - 1, parameter[:, None])
        ll = poisson.logpmf(sizes - 1, parameter[arrival_dimensions]).sum()

    return BatchFit(support, probabilities, float(ll), distribution, parameter)


def mean_batch_sizes(
    event_dimensions: np.ndarray,
    arrival_counts: np.ndarray,
) -> np.ndarray:
    occurrences = np.bincount(
        event_dimensions,
        minlength=len(arrival_counts),
    )

    return np.divide(
        occurrences, arrival_counts,
        out=np.ones(len(arrival_counts)),
        where=arrival_counts > 0,
    )
