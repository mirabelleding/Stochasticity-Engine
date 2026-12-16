from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from scipy.optimize import OptimizeResult


class ConvergenceError(RuntimeError):
    """
    Numerical estimation failed to find a converged, feasible finite solution.

    Attributes
    ----------
    attempts : tuple of scipy.optimize.OptimizeResult
        Optimization results for all attempted initializations.
    """

    def __init__(
        self,
        message: str,
        attempts: Sequence[OptimizeResult],
    ) -> None:
        self.attempts = tuple(attempts)
        diagnostics = "; ".join(
            f"Attempt {i}: status={result.get('status')}, "
            f"objective={result.get('fun')}, {result.message}"
            + (
                " (rejected: non-finite or infeasible solution)"
                if result.success
                else ""
            )
            for i, result in enumerate(self.attempts, 1)
        )
        super().__init__(f"{message} {diagnostics}")

    def total(self, key: str) -> int | None:
        """
        Aggregate an optimization counter across attempted initializations.

        Parameters
        ----------
        key : str
            OptimizeResult counter, such as "nit", "nfev" or "njev".

        Returns
        -------
        int or None
            Sum of the counter, or None if any attempt lacks it.
        """
        values = [result.get(key) for result in self.attempts]

        return (
            sum(values)
            if all(v is not None for v in values)
            else None
        )


class ConvergenceWarning(RuntimeWarning):
    """Warn that a candidate model failed to converge during configuration search."""


class NoValidModelError(RuntimeError):
    """
    Configuration search found no fitted model with a finite objective.

    Attributes
    ----------
    results : polars.DataFrame
        Accumulated trial metrics, statuses and diagnostics.
    """

    def __init__(
        self,
        message: str,
        results: pl.DataFrame,
    ) -> None:
        super().__init__(message)
        self.results = results
