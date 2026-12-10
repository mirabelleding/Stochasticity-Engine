from __future__ import annotations

import numpy as np
import pytest
from stochasticity_engine.mechanisms.periodicity import (
    calendar_counts,
    calendar_exposure,
    calendar_log_effects,
    weekly_hour_index,
)


def test_weekly_hour_index():
    times = np.array([
        '1969-12-29T00:00', '1970-01-01T00:00',
        '2026-01-04T23:59', '2026-01-05T00:00',
    ], dtype='datetime64[m]')
    np.testing.assert_array_equal(weekly_hour_index(times), [0, 72, 167, 0])


def test_calendar_counts():
    times = np.array([
        '2026-01-05T09:00', '2026-01-05T09:00',
        '2026-01-05T09:59', '2026-01-11T23:59',
    ], dtype='datetime64[m]')
    counts = calendar_counts(times, np.array([0, 0, 1, 0]), 3)
    expected = np.zeros((3, 7, 24), dtype=int)
    expected[0, 0, 9] = 2
    expected[1, 0, 9] = 1
    expected[0, 6, 23] = 1
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize('start,end,bins', [
    ('2026-01-05T09:15', '2026-01-05T09:45', {9: .5}),
    ('2026-01-05T09:30', '2026-01-05T10:15', {9: .5, 10: .25}),
    ('2026-01-05T09:00', '2026-01-05T10:00', {9: 1}),
    ('2026-01-05T09:30', '2026-01-05T12:00', {9: .5, 10: 1, 11: 1}),
    ('2026-01-11T22:30', '2026-01-12T01:15', {166: .5, 167: 1, 0: 1, 1: .25}),
    ('2026-01-11T23:30', '2026-01-12T00:00', {167: .5}),
])
def test_partial_intervals(start, end, bins):
    expected = np.zeros(168)
    for index, value in bins.items():
        expected[index] = value
    actual = calendar_exposure(
        np.array([start], dtype='datetime64[m]'),
        np.array([end], dtype='datetime64[m]'),
        np.array([0]), 1,
    )
    np.testing.assert_allclose(actual.ravel(), expected)


@pytest.mark.parametrize('weeks', [1, 3, 520])
def test_complete_weeks(weeks):
    starts = np.array(['2026-01-07T10:23'], dtype='datetime64[m]')
    ends = starts + np.timedelta64(7 * weeks, 'D')
    np.testing.assert_allclose(calendar_exposure(starts, ends, np.array([0]), 1), weeks)


def test_nanosecond_boundary():
    starts = np.array(['2026-01-05T09:59:59.999999999'], dtype='datetime64[ns]')
    ends = starts + np.timedelta64(2, 'ns')
    hours = calendar_exposure(starts, ends, np.array([0]), 1)
    np.testing.assert_allclose(hours[0, 0, 9:11], 1 / 3.6e12, atol=0, rtol=1e-12)
    assert np.count_nonzero(hours) == 2


def test_random_intervals_against_hourly_reference():
    rng = np.random.default_rng(77)
    origin = np.datetime64('2026-01-01', 'm')
    starts = origin + rng.integers(0, 60 * 24 * 365, 60).astype('timedelta64[m]')
    ends = starts + rng.integers(1, 60 * 24 * 30, 60).astype('timedelta64[m]')
    dims = rng.integers(0, 4, 60)
    expected = np.zeros((4, 168))
    for start, end, dim in zip(starts, ends, dims):
        current = start
        while current < end:
            boundary = min(end, current.astype('datetime64[h]') + np.timedelta64(1, 'h'))
            index = (int(current.astype('datetime64[h]').astype(np.int64)) + 72) % 168
            expected[dim, index] += (boundary - current) / np.timedelta64(1, 'h')
            current = boundary
    actual = calendar_exposure(starts, ends, dims, 4)
    np.testing.assert_allclose(actual.reshape(4, 168), expected)
    np.testing.assert_allclose(actual.sum(axis=(1, 2)), np.bincount(
        dims, weights=(ends - starts) / np.timedelta64(1, 'h'), minlength=4,
    ))


def test_calendar_log_effects():
    params = np.arange(31, dtype=float)
    values = calendar_log_effects(params)
    assert values.shape == (7, 24)
    assert values[3, 11] == params[3] + params[18]
