from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf


def fetch_options_chain(symbol: str, target_dte: int = 30, min_dte: int = 7, max_dte: int = 45) -> dict:
    ticker = yf.Ticker(symbol)
    expiries = ticker.options
    if not expiries:
        return {"calls": pd.DataFrame(), "puts": pd.DataFrame(), "expiry": None, "spot": np.nan, "dte": None}

    today = pd.Timestamp.today().normalize()
    best_expiry = expiries[0]
    best_dist = 9999
    best_dte = 0

    for exp in expiries:
        exp_dt = pd.Timestamp(exp)
        dte = (exp_dt - today).days
        if min_dte <= dte <= max_dte:
            dist = abs(dte - target_dte)
            if dist < best_dist:
                best_dist = dist
                best_expiry = exp
                best_dte = dte

    chain = ticker.option_chain(best_expiry)
    hist = ticker.history(period="1d")
    spot = float(ticker.fast_info.get("lastPrice") or hist["Close"].iloc[-1])

    return {
        "calls": chain.calls,
        "puts": chain.puts,
        "expiry": best_expiry,
        "spot": spot,
        "dte": best_dte,
        "expiries": list(expiries),
    }


def atm_spread_metrics(chain: dict, spot: float, width: int = 3) -> dict:
    spreads, volumes = [], []
    for df in (chain.get("calls", pd.DataFrame()), chain.get("puts", pd.DataFrame())):
        if df.empty:
            continue
        df = df.copy()
        df["dist"] = (df["strike"] - spot).abs()
        near = df.nsmallest(width * 2 + 1, "dist")
        for _, row in near.iterrows():
            bid, ask = row.get("bid", 0), row.get("ask", 0)
            mid = (bid + ask) / 2
            if mid > 0:
                spreads.append((ask - bid) / mid)
            volumes.append(row.get("volume", 0) or 0)

    if not spreads:
        return {"spread_pct": 0.06, "volume": 500.0}

    return {"spread_pct": float(np.median(spreads)), "volume": float(np.sum(volumes) or 500)}
