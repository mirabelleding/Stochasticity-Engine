from __future__ import annotations

from multiprocessing import get_context
from multiprocessing.connection import Connection
from time import perf_counter
from typing import TypeAlias

from stochasticity_engine.core._types import (
    Configuration,
    EvaluationData,
    ModelOptions,
    TrialDiagnostics,
)
from stochasticity_engine.core.errors import ConvergenceError
from stochasticity_engine.core.outputs import Evaluation
from stochasticity_engine.model import TemporalPointProcess

TrialResult: TypeAlias = tuple[
    TemporalPointProcess | None, TrialDiagnostics,
    Evaluation | None, Evaluation | None,
]
TrialArguments: TypeAlias = tuple[
    type[TemporalPointProcess], EvaluationData,
    ModelOptions, Configuration, bool,
]


class TrialTimeout(TimeoutError):
    pass


def _fit_trial(
    model_type: type[TemporalPointProcess],
    data: EvaluationData,
    options: ModelOptions,
    config: Configuration,
    out_of_sample: bool,
) -> TrialResult:
    occurrences, exposure, test_occurrences, test_exposure = data
    t = perf_counter()

    model = model_type(
        occurrences, exposure,
        **options, **config,
    )
    diagnostics: TrialDiagnostics = {
        "initialization_seconds": perf_counter() - t,
    }
    t = perf_counter()

    try:
        model.fit()

    except ConvergenceError as exc:
        diagnostics.update({
            "status": "failed",
            "fit_seconds": perf_counter() - t,
            "iterations": exc.total("nit"),
            "objective_evaluations": exc.total("nfev"),
            "gradient_evaluations": exc.total("njev"),
            "converged": False,
            "message": str(exc),
        })

        return None, diagnostics, None, None

    diagnostics["fit_seconds"] = perf_counter() - t
    t = perf_counter()

    training = model.evaluate()
    diagnostics["evaluate_seconds"] = perf_counter() - t
    testing = None

    if out_of_sample:
        t = perf_counter()
        testing = model.evaluate(
            test_occurrences, test_exposure
        )
        diagnostics["out_of_sample_evaluate_seconds"] = perf_counter() - t

    result = model.result.temporal.optimization
    diagnostics.update({
        "status": "completed",
        "iterations": (
            None if result is None
            else result.get("nit")
        ),
        "objective_evaluations": (
            None if result is None
            else result.get("nfev")
        ),
        "gradient_evaluations": (
            None if result is None
            else result.get("njev")
        ),
        "converged": (
            None if result is None
            else bool(result.success)
        ),
        "message": (
            None if result is None
            else str(result.message)
        ),
    })

    return model, diagnostics, training, testing


def _worker(
    connection: Connection,
    args: TrialArguments,
) -> None:
    with connection:
        try:
            payload = _fit_trial(*args)

        except Exception as exc:
            connection.send((False, exc))

        else:
            connection.send((True, payload))


def execute_trial(
    model_type: type[TemporalPointProcess],
    data: EvaluationData,
    options: ModelOptions,
    config: Configuration,
    out_of_sample: bool,
    *,
    timeout: float | None,
) -> TrialResult:
    args: TrialArguments = (
        model_type, data, options,
        config, out_of_sample
    )

    if timeout is None:
        return _fit_trial(*args)

    # Isolate each trial in a child process to permit forced termination.
    # Use spawn to avoid fork-related deadlocks in multithreaded native libraries.
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, args))
    started = False
    deadline = perf_counter() + timeout

    try:
        process.start()
        started = True
        # Close the parent's sending endpoint so worker exit can produce EOF.
        sender.close()

        if not receiver.poll(max(0., deadline - perf_counter())):
            raise TrialTimeout(f"Trial exceeded {timeout:g} seconds.")

        try:
            success, payload = receiver.recv()

        except EOFError as exc:
            raise RuntimeError("Trial worker exited without a result.") from exc

        if not success:
            raise payload

        return payload

    finally:
        receiver.close()
        sender.close()

        if started:
            # Allow a brief termination grace period before escalating to kill().
            if process.is_alive():
                process.terminate()

            process.join(timeout=1.)

            if process.is_alive():
                process.kill()
                process.join()

        process.close()
