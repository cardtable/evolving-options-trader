from __future__ import annotations

import numpy as np
import pandas as pd


def logistic_squash(z: float) -> float:
    z = float(np.clip(z, -500, 500))
    return float(1.0 / (1.0 + np.exp(-z)))


def compute_meii(
    events: list[dict],
    event_weights: dict[str, float],
    decay_days: float = 3.0,
) -> float:
    """Macro Event Intensity — events in next week, decay by days until event."""
    if not events:
        return logistic_squash(-1.0)

    total = 0.0
    for ev in events:
        days_until = ev.get("days_until", 0)
        if days_until < 0:
            continue
        etype = ev.get("type", "UNKNOWN")
        w = event_weights.get(etype, event_weights.get("UNKNOWN", 0.5))
        total += w * np.exp(-(days_until**2) / (2 * decay_days**2))

    return logistic_squash(total)


def compute_rvri(
    vix: float,
    atr_pct: float,
    vix_mu: float,
    vix_sd: float,
    atr_mu: float,
    atr_sd: float,
) -> float:
    z_vix = (vix - vix_mu) / max(vix_sd, 1e-9)
    z_atr = (atr_pct - atr_mu) / max(atr_sd, 1e-9)
    return 0.5 * (logistic_squash(z_vix) + logistic_squash(z_atr))


def compute_ivri(iv: float, iv_history: pd.Series, window: int = 252) -> float:
    """IV Rank — percentile of current IV vs trailing window, in (0, 1)."""
    hist = iv_history.dropna().tail(window)
    if len(hist) < 20:
        return 0.5
    rank = float((hist < iv).sum() / len(hist))
    return rank


def compute_tsti(vix: float, realized_vol: float, tsti_mu: float, tsti_sd: float) -> float:
    """Term structure proxy: VIX / realized vol ratio, z-scored."""
    ratio = vix / max(realized_vol, 0.05)
    z = (ratio - tsti_mu) / max(tsti_sd, 1e-9)
    return logistic_squash(z)


def compute_pdi(momentum: float, abs_mom_mu: float, abs_mom_sd: float) -> tuple[float, int]:
    """Price drift index from N-day momentum."""
    z = (abs(momentum) - abs_mom_mu) / max(abs_mom_sd, 1e-9)
    sign = 1 if momentum >= 0 else -1
    return logistic_squash(z), sign


def compute_lsi(
    spread_pct: float,
    volume: float,
    spr_mu: float,
    spr_sd: float,
    vol_mu: float,
    vol_sd: float,
) -> float:
    z_spr = (spread_pct - spr_mu) / max(spr_sd, 1e-9)
    z_vol = (np.log(max(volume, 1.0)) - vol_mu) / max(vol_sd, 1e-9)
    return 0.5 * (logistic_squash(z_spr) + logistic_squash(-z_vol))


def fit_index_normalizers(history: pd.DataFrame) -> dict[str, float]:
    stats: dict[str, float] = {}
    for col in ("vix", "atr_pct", "abs_momentum", "spread_pct", "log_volume", "tsti"):
        if col in history.columns:
            stats[f"{col}_mu"] = float(history[col].mean())
            stats[f"{col}_sd"] = float(history[col].std(ddof=0)) or 1.0
    return stats


def build_index_row(
    events: list[dict],
    event_weights: dict[str, float],
    vix: float,
    atr_pct: float,
    momentum: float,
    spread_pct: float,
    volume: float,
    iv: float,
    iv_history: pd.Series,
    realized_vol: float,
    norm: dict[str, float],
    meii_decay_days: float = 3.0,
    iv_rank_window: int = 252,
) -> dict[str, float]:
    meii = compute_meii(events, event_weights, meii_decay_days)
    rvri = compute_rvri(
        vix,
        atr_pct,
        norm.get("vix_mu", 20.0),
        norm.get("vix_sd", 5.0),
        norm.get("atr_pct_mu", 0.01),
        norm.get("atr_pct_sd", 0.005),
    )
    ivri = compute_ivri(iv, iv_history, iv_rank_window)
    tsti = compute_tsti(
        vix,
        realized_vol,
        norm.get("tsti_mu", 1.2),
        norm.get("tsti_sd", 0.3),
    )
    pdi, pdi_sign = compute_pdi(
        momentum,
        norm.get("abs_momentum_mu", 0.01),
        norm.get("abs_momentum_sd", 0.02),
    )
    lsi = compute_lsi(
        spread_pct,
        volume,
        norm.get("spread_pct_mu", 0.05),
        norm.get("spread_pct_sd", 0.02),
        norm.get("log_volume_mu", 12.0),
        norm.get("log_volume_sd", 1.0),
    )
    return {
        "MEII": meii,
        "RVRI": rvri,
        "IVRI": ivri,
        "TSTI": tsti,
        "PDI": pdi,
        "PDI_sign": float(pdi_sign),
        "LSI": lsi,
    }
