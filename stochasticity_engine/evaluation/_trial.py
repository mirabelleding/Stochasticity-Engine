from __future__ import annotations

from multiprocessing import get_context
from time import perf_counter

from stochasticity_engine.core.errors import ConvergenceError


class TrialTimeout(TimeoutError):
    pass


def _fit_trial(model_type, data, options, config, out_of_sample):
    occurrences, exposure, test_occurrences, test_exposure = data
    t = perf_counter()
    model = model_type(occurrences, exposure, **options, **config)
    diagnostics = {"initialization_seconds": perf_counter() - t}
    t = perf_counter()

    try:
        model.fit()

    except ConvergenceError as exc:
        diagnostics.update({
            "status": "failed", "fit_seconds": perf_counter() - t,
            "iterations": exc.total("nit"),
            "objective_evaluations": exc.total("nfev"),
            "gradient_evaluations": exc.total("njev"),
            "converged": False, "message": str(exc),
        })

        return None, diagnostics, None, None

    diagnostics["fit_seconds"] = perf_counter() - t
    t = perf_counter()
    training = model.evaluate()
    diagnostics["evaluate_seconds"] = perf_counter() - t
    testing = None

    if out_of_sample:
        t = perf_counter()
        testing = model.evaluate(test_occurrences, test_exposure)
        diagnostics["out_of_sample_evaluate_seconds"] = perf_counter() - t

    result = model.result.temporal.optimization
    diagnostics.update({
        "status": "completed",
        "iterations": None if result is None else result.get("nit"),
        "objective_evaluations": None if result is None else result.get("nfev"),
        "gradient_evaluations": None if result is None else result.get("njev"),
        "converged": None if result is None else bool(result.success),
        "message": None if result is None else str(result.message),
    })

    return model, diagnostics, training, testing


def _worker(connection, args):
    with connection:
        try:
            payload = _fit_trial(*args)

        except Exception as exc:
            connection.send((False, exc))

        else:
            connection.send((True, payload))


def execute_trial(model_type, data, options, config, out_of_sample, *, timeout):
    args = model_type, data, options, config, out_of_sample

    if timeout is None:
        return _fit_trial(*args)

    # Spawn is safe with Polars and native numerical libraries on macOS.
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, args))
    started = False
    deadline = perf_counter() + timeout

    try:
        process.start()
        started = True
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
            if process.is_alive():
                process.terminate()

            process.join(timeout=1.)

            if process.is_alive():
                process.kill()
                process.join()

        process.close()
