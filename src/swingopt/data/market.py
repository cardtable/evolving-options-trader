from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf


def fetch_daily_bars(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start, end=end, auto_adjust=True)
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.rename(columns=str.lower)


def fetch_vix_daily(start: str, end: str | None = None) -> pd.Series:
    df = fetch_daily_bars("^VIX", start, end)
    if df.empty:
        return pd.Series(dtype=float)
    return df["close"].rename("vix")


def compute_atr_pct(daily: pd.DataFrame, window: int = 14) -> pd.Series:
    high, low, close = daily["high"], daily["low"], daily["close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return (tr.rolling(window).mean() / close).rename("atr_pct")


def compute_momentum(daily: pd.DataFrame, days: int = 5) -> pd.Series:
    return daily["close"].pct_change(days).rename("momentum")


def estimate_iv_proxy(daily: pd.DataFrame) -> pd.Series:
    rets = daily["close"].pct_change()
    rv = rets.rolling(20).std() * np.sqrt(252)
    return (rv * 1.1).clip(0.08, 0.80).rename("iv_proxy")


def realized_vol_20d(daily: pd.DataFrame) -> pd.Series:
    rets = daily["close"].pct_change()
    return (rets.rolling(20).std() * np.sqrt(252)).rename("realized_vol")
