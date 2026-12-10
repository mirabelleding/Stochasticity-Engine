from collections.abc import Sequence

import polars as pl
from scipy.optimize import OptimizeResult


class ConvergenceError(RuntimeError):
    def __init__(self, message: str, attempts: Sequence[OptimizeResult]) -> None:
        self.attempts = tuple(attempts)
        diagnostics = "; ".join(
            f"Attempt {i}: status={result.get('status')}, "
            f"objective={result.get('fun')}, {result.message}"
            + (" (rejected: non-finite or infeasible solution)" if result.success else "")
            for i, result in enumerate(self.attempts, 1)
        )
        super().__init__(f"{message} {diagnostics}")

    def total(self, key: str) -> int | None:
        values = [result.get(key) for result in self.attempts]

        return sum(values) if all(v is not None for v in values) else None


class ConvergenceWarning(RuntimeWarning):
    pass


class NoValidModelError(RuntimeError):
    def __init__(
        self,
        message: str,
        results: pl.DataFrame,
    ) -> None:
        super().__init__(message)
        self.results = results