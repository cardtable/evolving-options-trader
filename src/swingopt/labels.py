from __future__ import annotations

import numpy as np
import pandas as pd

from swingopt.constants import REGIMES


def _log_return(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    return float(np.log(a / b))


def compute_forward_stats(
    daily: pd.DataFrame,
    entry_idx: int,
    forward_days: int,
    iv_col: str = "iv_proxy",
) -> dict[str, float] | None:
    """Forward-looking stats over the next N trading days from entry_idx."""
    if entry_idx + forward_days >= len(daily):
        return None

    entry = daily.iloc[entry_idx]
    window = daily.iloc[entry_idx + 1 : entry_idx + 1 + forward_days]

    c0 = float(entry["close"])
    c1 = float(window["close"].iloc[-1])
    r = _log_return(c1, c0)

    rets = window["close"].pct_change().dropna()
    sigma = float(np.sqrt((rets**2).sum())) if len(rets) else 0.0

    h = float(window["high"].max())
    l = float(window["low"].min())
    hl = _log_return(h, l)

    iv0 = float(entry.get(iv_col, 0.2))
    iv1 = float(window[iv_col].iloc[-1]) if iv_col in window.columns else iv0
    delta_iv = (iv1 - iv0) / iv0 if iv0 > 0 else 0.0

    atr_pct = float(entry.get("atr_pct", 0.01))
    em = atr_pct * np.sqrt(forward_days)

    return {"r": r, "h": hl, "sigma": sigma, "delta_iv": delta_iv, "em": max(em, 0.005)}


def label_from_stats(
    stats: dict[str, float],
    sigma_hist_mean: float,
    sigma_hist_std: float,
    thresholds: dict,
) -> str:
    """Mutually exclusive forward regime label from market data only."""
    trend_pct = thresholds.get("trend_pct", 0.02)
    iv_crush_pct = thresholds.get("iv_crush_pct", -0.10)
    iv_crush_max_return = thresholds.get("iv_crush_max_return", 0.01)
    vol_mult = thresholds.get("vol_spike_sigma_mult", 1.5)
    atr_mult = thresholds.get("range_spike_atr_mult", 2.5)

    sigma_cut = sigma_hist_mean + vol_mult * max(sigma_hist_std, 1e-9)

    if stats["sigma"] > sigma_cut or stats["h"] > atr_mult * stats["em"]:
        return "VOL_SPIKE"
    if stats["r"] > trend_pct:
        return "TREND_UP"
    if stats["r"] < -trend_pct:
        return "TREND_DOWN"
    if stats["delta_iv"] < iv_crush_pct and abs(stats["r"]) < iv_crush_max_return:
        return "IV_CRUSH"
    return "RANGE"


def label_history(daily: pd.DataFrame, thresholds: dict, iv_col: str = "iv_proxy") -> pd.Series:
    """Label each day by forward window outcome (no lookahead in features)."""
    forward_days = thresholds.get("forward_days", 10)
    stats_rows = []
    valid_dates = []

    for i in range(len(daily)):
        stats = compute_forward_stats(daily, i, forward_days, iv_col)
        if stats is None:
            continue
        stats_rows.append(stats)
        valid_dates.append(daily.index[i].strftime("%Y-%m-%d"))

    if not stats_rows:
        return pd.Series(dtype=str)

    stats_df = pd.DataFrame(stats_rows, index=valid_dates)
    sigma_mean = stats_df["sigma"].mean()
    sigma_std = stats_df["sigma"].std(ddof=0)

    labels = [
        label_from_stats(row.to_dict(), sigma_mean, sigma_std, thresholds)
        for _, row in stats_df.iterrows()
    ]
    return pd.Series(labels, index=stats_df.index, name="regime")


def confusion_matrix_report(y_true: list[str], y_pred: list[str]) -> dict:
    idx = {r: i for i, r in enumerate(REGIMES)}
    n = len(REGIMES)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1

    report = {"matrix": cm, "labels": list(REGIMES), "per_class": {}}
    for i, regime in enumerate(REGIMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        report["per_class"][regime] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": int(cm[i, :].sum()),
        }

    supported = [v["f1"] for v in report["per_class"].values() if v["support"] > 0]
    report["macro_f1"] = float(np.mean(supported)) if supported else 0.0
    return report
