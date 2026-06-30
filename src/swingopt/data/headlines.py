from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


def load_headlines_for_date(headlines_dir: str | Path, date: pd.Timestamp) -> list[str]:
    p = Path(headlines_dir) / f"{date.strftime('%Y-%m-%d')}.json"
    if p.exists():
        data = json.loads(p.read_text())
        return [h["text"] for h in data.get("headlines", [])]
    return []


def fetch_yfinance_headlines(symbol: str, max_items: int = 20) -> list[dict]:
    news = yf.Ticker(symbol).news or []
    headlines = []
    for item in news[:max_items]:
        title = item.get("title") or item.get("content", {}).get("title", "")
        pub = item.get("providerPublishTime") or item.get("content", {}).get("pubDate")
        if title:
            headlines.append({"text": title, "published": pub})
    return headlines


def headlines_with_decay(
    headlines: list[dict],
    as_of: datetime,
    decay_hours: float = 24.0,
) -> list[tuple[str, float]]:
    weighted = []
    for h in headlines:
        text = h.get("text", "")
        if not text:
            continue
        pub = h.get("published")
        if pub is None:
            weight = 0.5
        else:
            pub_dt = datetime.utcfromtimestamp(pub) if isinstance(pub, (int, float)) else pd.Timestamp(pub).to_pydatetime()
            age_h = max((as_of - pub_dt).total_seconds() / 3600, 0.0)
            weight = float(np.exp(-age_h / decay_hours))
        weighted.append((text, weight))
    return weighted


def save_headlines(headlines_dir: str | Path, date: pd.Timestamp, headlines: list[dict]) -> None:
    p = Path(headlines_dir)
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{date.strftime('%Y-%m-%d')}.json").write_text(json.dumps({"headlines": headlines}, indent=2))
