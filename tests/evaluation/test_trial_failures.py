from __future__ import annotations

from unittest.mock import Mock, call

import numpy as np
import polars as pl
import pytest
from stochasticity_engine import TemporalPointProcess
from stochasticity_engine.evaluation import _trial
from stochasticity_engine.evaluation._trial import (
    TrialTimeout,
    execute_trial,
)


@pytest.fixture
def arguments():
    origin = np.datetime64("2026-01-05", "us")
    occurrences = pl.DataFrame({
        "time": origin + np.arange(1, 3) * np.timedelta64(1, "h"),
    })
    exposure = pl.DataFrame({
        "start": np.array([origin]),
        "end": np.array([origin + np.timedelta64(4, "h")]),
    })
    options = {
        "timestamp": "time",
    }

    return (
        TemporalPointProcess,
        (occurrences, exposure, None, None),
        options, {}, False,
    )


class InvalidModel(TemporalPointProcess):
    def fit(self):
        raise ValueError("Invalid worker model")


def test_worker_propagates_exception(arguments):
    _, *options = arguments

    with pytest.raises(ValueError, match="Invalid worker model"):
        execute_trial(InvalidModel, *options, timeout=120.)


@pytest.fixture
def worker(monkeypatch):
    context = Mock()
    receiver, sender = Mock(), Mock()
    process = context.Process.return_value
    context.Pipe.return_value = receiver, sender
    monkeypatch.setattr(
        _trial, "get_context", Mock(return_value=context),
    )

    return receiver, sender, process


def test_worker_start_failure_closes_resources(arguments, worker):
    receiver, sender, process = worker
    process.start.side_effect = OSError("Cannot spawn worker")

    with pytest.raises(OSError, match="Cannot spawn worker"):
        execute_trial(*arguments, timeout=120.)

    receiver.close.assert_called_once_with()
    sender.close.assert_called_once_with()
    process.join.assert_not_called()
    process.terminate.assert_not_called()
    process.kill.assert_not_called()
    process.close.assert_called_once_with()


def test_worker_exit_without_result(arguments, worker):
    receiver, sender, process = worker
    receiver.poll.return_value = True
    receiver.recv.side_effect = EOFError
    process.is_alive.return_value = False

    with pytest.raises(
        RuntimeError, match="exited without a result",
    ) as exc:
        execute_trial(*arguments, timeout=120.)

    assert isinstance(exc.value.__cause__, EOFError)
    receiver.close.assert_called_once_with()
    sender.close.assert_called()
    process.join.assert_called_once_with(timeout=1.)
    process.terminate.assert_not_called()
    process.kill.assert_not_called()
    process.close.assert_called_once_with()


def test_timeout_escalates_to_kill(arguments, worker):
    receiver, sender, process = worker
    receiver.poll.return_value = False
    process.is_alive.side_effect = [True, True]

    with pytest.raises(TrialTimeout, match="exceeded"):
        execute_trial(*arguments, timeout=.1)

    assert process.method_calls == [
        call.start(),
        call.is_alive(),
        call.terminate(),
        call.join(timeout=1.),
        call.is_alive(),
        call.kill(),
        call.join(),
        call.close(),
    ]
    receiver.recv.assert_not_called()
    receiver.close.assert_called_once_with()
    sender.close.assert_called()
