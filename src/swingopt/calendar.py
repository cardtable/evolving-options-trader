from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_calendar(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["date", "type", "time_et", "impact"])
    return pd.read_csv(p, parse_dates=["date"])


def events_in_window(
    calendar: pd.DataFrame,
    date: pd.Timestamp,
    forward_days: int = 7,
) -> list[dict]:
    """Macro events from today through forward_days (for swing holding period)."""
    if calendar.empty:
        return []

    start = pd.Timestamp(date).normalize()
    end = start + pd.Timedelta(days=forward_days)
    rows = calendar[(calendar["date"] >= start) & (calendar["date"] <= end)]

    events = []
    for _, row in rows.iterrows():
        ev_date = pd.Timestamp(row["date"]).normalize()
        days_until = (ev_date - start).days
        events.append(
            {
                "type": str(row.get("type", "UNKNOWN")).upper(),
                "time_et": str(row.get("time_et", "08:30")),
                "days_until": days_until,
                "impact": str(row.get("impact", "medium")).lower(),
            }
        )
    return events


def fit_event_weights(calendar: pd.DataFrame, daily_sigma: pd.Series) -> dict[str, float]:
    if calendar.empty or daily_sigma.empty:
        return {
            "CPI": 1.4,
            "NFP": 1.3,
            "FOMC": 1.5,
            "PPI": 1.2,
            "GDP": 1.15,
            "RETAIL_SALES": 1.1,
            "ISM": 1.05,
            "UNKNOWN": 1.0,
        }

    base = float(daily_sigma.mean())
    weights: dict[str, list[float]] = {}
    for _, row in calendar.iterrows():
        d = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        if d not in daily_sigma.index:
            continue
        etype = str(row.get("type", "UNKNOWN")).upper()
        weights.setdefault(etype, []).append(float(daily_sigma.loc[d]))

    result = {etype: float(sum(v) / len(v) / base) for etype, v in weights.items() if base}
    for default in ("CPI", "NFP", "FOMC", "PPI", "GDP", "RETAIL_SALES", "ISM", "UNKNOWN"):
        result.setdefault(default, 1.0)
    return result


def generate_sample_calendar(start: str, end: str) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    rows = []
    for d in dates:
        if d.day <= 7 and d.weekday() == 4:
            rows.append({"date": d, "type": "NFP", "time_et": "08:30", "impact": "high"})
        if d.day in (10, 11, 12, 13, 14, 15) and d.weekday() == 2:
            rows.append({"date": d, "type": "CPI", "time_et": "08:30", "impact": "high"})
        if d.day in (25, 26, 27, 28) and d.weekday() == 2:
            rows.append({"date": d, "type": "FOMC", "time_et": "14:00", "impact": "high"})
    return pd.DataFrame(rows)
