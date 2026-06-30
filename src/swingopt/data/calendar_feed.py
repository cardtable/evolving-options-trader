from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import pandas as pd
import requests


def fetch_forex_factory_calendar(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """
    Fetch US high-impact macro events from free FF calendar JSON.
    Falls back to empty DataFrame on network failure.
    """
    rows: list[dict] = []
    try:
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        events = resp.json()
        for ev in events:
            country = ev.get("country", "")
            if country not in ("USD", "US", "USA"):
                continue
            impact = str(ev.get("impact", "")).lower()
            if "high" not in impact and impact not in ("3", "red"):
                continue
            title = str(ev.get("title", "")).upper()
            etype = _map_event_type(title)
            dt_str = ev.get("date")
            if not dt_str:
                continue
            dt = pd.Timestamp(dt_str)
            if start <= dt.normalize() <= end:
                rows.append({
                    "date": dt.normalize(),
                    "type": etype,
                    "time_et": dt.strftime("%H:%M"),
                    "impact": "high",
                    "title": ev.get("title", ""),
                })
    except Exception:
        pass
    if not rows:
        return pd.DataFrame(columns=["date", "type", "time_et", "impact"])
    return pd.DataFrame(rows)


def _map_event_type(title: str) -> str:
    for key in ("CPI", "NFP", "FOMC", "PPI", "GDP", "RETAIL SALES", "ISM"):
        if key.replace(" ", "_") in title.replace(" ", "_") or key in title:
            if key == "RETAIL SALES":
                return "RETAIL_SALES"
            return key.replace(" ", "_")
    return "UNKNOWN"


def merge_calendar(existing: pd.DataFrame, fetched: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return fetched
    if fetched.empty:
        return existing
    combined = pd.concat([existing, fetched], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    return combined.drop_duplicates(subset=["date", "type"], keep="last").sort_values("date")
