from __future__ import annotations

import os
from datetime import datetime

import pandas as pd


def listed_expiry_near(
    as_of: pd.Timestamp,
    target_dte: int = 30,
    min_dte: int = 7,
    max_dte: int = 45,
) -> tuple[pd.Timestamp, int]:
    """
  Pick a real listed weekly expiry (Friday) near target DTE.
  SPXW/NVDA weeklies typically expire Friday.
  """
    as_of = pd.Timestamp(as_of).normalize()
    candidates = []
    for days_ahead in range(min_dte, max_dte + 1):
        exp = as_of + pd.Timedelta(days=days_ahead)
        if exp.weekday() == 4:  # Friday
            candidates.append((exp, days_ahead))
    if not candidates:
        exp = as_of + pd.Timedelta(days=target_dte)
        return exp, target_dte
    best = min(candidates, key=lambda x: abs(x[1] - target_dte))
    return best[0], best[1]


def expiry_dte_on(as_of: pd.Timestamp, expiry: pd.Timestamp) -> int:
    return max((pd.Timestamp(expiry).normalize() - pd.Timestamp(as_of).normalize()).days, 0)
