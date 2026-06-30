from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import pandas as pd
import requests


class PolygonOptionsClient:
    """Historical options quotes via Polygon.io (requires POLYGON_API_KEY)."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY", "")
        self.base = "https://api.polygon.io"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get(self, path: str, params: dict | None = None) -> dict:
        params = params or {}
        params["apiKey"] = self.api_key
        r = requests.get(f"{self.base}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def option_ticker(self, underlying: str, expiry: pd.Timestamp, strike: float, option_type: str) -> str:
        """OCC symbol for Polygon: O:SPXW250117C00690000"""
        u = underlying.replace("^", "").replace("SPXW", "SPXW")[:4]
        if underlying in ("^SPX", "SPXW", "SPX"):
            u = "SPXW"
        exp = pd.Timestamp(expiry).strftime("%y%m%d")
        cp = "C" if option_type == "call" else "P"
        strike_int = int(round(strike * 1000))
        return f"O:{u}{exp}{cp}{strike_int:08d}"

    def spread_mid_on_date(
        self,
        underlying: str,
        expiry: pd.Timestamp,
        short_k: float,
        long_k: float,
        option_type: str,
        date: pd.Timestamp,
    ) -> float | None:
        if not self.available:
            return None
        d = pd.Timestamp(date).strftime("%Y-%m-%d")
        try:
            short_t = self.option_ticker(underlying, expiry, short_k, option_type)
            long_t = self.option_ticker(underlying, expiry, long_k, option_type)
            short_q = self._day_close(short_t, d)
            long_q = self._day_close(long_t, d)
            if short_q is None or long_q is None:
                return None
            return max(short_q - long_q, 0.0)
        except Exception:
            return None

    def _day_close(self, option_ticker: str, date: str) -> float | None:
        data = self._get(
            f"/v2/aggs/ticker/{option_ticker}/range/1/day/{date}/{date}",
            {"adjusted": "true", "limit": 1},
        )
        results = data.get("results") or []
        if not results:
            return None
        return float(results[0].get("c", 0))


def get_mark(
    polygon: PolygonOptionsClient | None,
    underlying: str,
    expiry: pd.Timestamp,
    short_k: float,
    long_k: float,
    option_type: str,
    date: pd.Timestamp,
    spot: float,
    dte: int,
    vol: float,
) -> tuple[float, str]:
    """Return (mark, source) — polygon if available else black-scholes."""
    from swingopt.pricing import vertical_spread_mark

    if polygon and polygon.available:
        mid = polygon.spread_mid_on_date(underlying, expiry, short_k, long_k, option_type, date)
        if mid is not None and mid >= 0:
            return mid, "polygon"
    return vertical_spread_mark(spot, short_k, long_k, dte, vol, option_type), "black_scholes"
