from __future__ import annotations

from datetime import date

import numpy as np


def to_datetime64(value: str | date | np.datetime64) -> np.datetime64:
    if isinstance(value, np.datetime64):
        return value

    if (
        value is None
        or isinstance(value, str) and value.lower() in ("", "nat")
    ):
        return np.datetime64("NaT", "ns")

    return np.datetime64(value)
