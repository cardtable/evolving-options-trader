from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from swingopt.execution_rules import dollar_pnl, stop_loss_hit, take_profit_hit
from swingopt.pricing import (
    apply_entry_slippage,
    apply_exit_slippage,
    short_strike_breached,
    strike_for_delta,
    vertical_credit,
    vertical_spread_mark,
)


@dataclass
class StrategyParams:
    strategy: str
    short_delta: float = 0.20
    wing_width: float = 5.0
    entry_dte: int = 30
    profit_target: float = 0.50
    stop_mult: float = 2.0
    manage_at_dte: int = 21
    max_hold_days: int = 35
    size_mult: float = 1.0
    expiry: str | None = None


@dataclass
class SimConfig:
    commission_per_contract: float = 0.65
    slippage_per_leg: float = 0.05
    slippage_pct: float = 0.03
    contract_multiplier: int = 100
    gap_slippage_pct: float = 0.005


def _build_legs(spot: float, vol: float, params: StrategyParams, cfg: SimConfig, strategy: str) -> list[dict]:
    legs = []
    slip = cfg.slippage_pct
    if strategy in ("PUT_CREDIT_SPREAD", "IRON_CONDOR"):
        sk, lk = strike_for_delta(spot, params.short_delta, params.entry_dte, vol, "put", params.wing_width)
        mid = vertical_credit(spot, sk, lk, params.entry_dte, vol, "put")
        legs.append({"side": "put", "short_strike": sk, "long_strike": lk, "credit": apply_entry_slippage(mid, slip)})
    if strategy in ("CALL_CREDIT_SPREAD", "IRON_CONDOR"):
        sk, lk = strike_for_delta(spot, params.short_delta, params.entry_dte, vol, "call", params.wing_width)
        mid = vertical_credit(spot, sk, lk, params.entry_dte, vol, "call")
        legs.append({"side": "call", "short_strike": sk, "long_strike": lk, "credit": apply_entry_slippage(mid, slip)})
    return legs


def simulate_on_daily(
    daily: pd.DataFrame,
    entry_idx: int,
    params: StrategyParams,
    cfg: SimConfig,
    strategy: str,
) -> dict:
    if entry_idx >= len(daily) - 1:
        return {"pnl": 0.0, "exit_reason": "NO_DATA", "entered": False}

    row = daily.iloc[entry_idx]
    spot = float(row["open"])
    vol = float(row.get("realized_vol", row.get("iv_proxy", 0.2)))
    legs = _build_legs(spot, vol, params, cfg, strategy)
    if not legs:
        return {"pnl": 0.0, "exit_reason": "NO_TRADE", "entered": False}

    total_credit = sum(l["credit"] for l in legs)
    n_legs = len(legs)
    mini_cfg = {
        "simulation": {
            "contract_multiplier": cfg.contract_multiplier,
            "commission_per_contract": cfg.commission_per_contract,
            "default_profit_target": params.profit_target,
            "default_stop_mult": params.stop_mult,
        }
    }

    exit_reason = "MAX_HOLD"
    exit_pnl_share = 0.0
    hold_days = 0

    for j in range(entry_idx + 1, min(entry_idx + 1 + params.max_hold_days, len(daily))):
        hold_days += 1
        day = daily.iloc[j]
        dte_rem = max(params.entry_dte - hold_days, 0)
        vol_d = max(float(day.get("realized_vol", vol)), 0.05)

        leg_pnls = []
        breach = False
        for leg in legs:
            prices = [float(day["low"]), float(day["close"])] if leg["side"] == "put" else [float(day["high"]), float(day["close"])]
            worst = float("inf")
            for p in prices:
                mark = vertical_spread_mark(p, leg["short_strike"], leg["long_strike"], dte_rem, vol_d, leg["side"])
                worst = min(worst, leg["credit"] - apply_exit_slippage(mark, cfg.slippage_pct))
                if short_strike_breached(p, leg["short_strike"], leg["side"]):
                    breach = True
            leg_pnls.append(worst)

        pnl_share = sum(leg_pnls) if strategy == "IRON_CONDOR" else leg_pnls[0]
        if take_profit_hit(pnl_share, total_credit, mini_cfg, n_legs):
            exit_pnl_share, exit_reason = pnl_share, "TAKE_PROFIT"
            break
        if stop_loss_hit(pnl_share, total_credit, mini_cfg, n_legs) or breach:
            exit_pnl_share = pnl_share
            exit_reason = "STOP_LOSS" if stop_loss_hit(pnl_share, total_credit, mini_cfg, n_legs) else "STRIKE_BREACH"
            break
        if dte_rem <= params.manage_at_dte:
            exit_pnl_share, exit_reason = pnl_share, "MANAGE_DTE"
            break
        exit_pnl_share = pnl_share

    return {
        "pnl": float(dollar_pnl(exit_pnl_share, mini_cfg, n_legs)),
        "exit_reason": exit_reason,
        "entered": True,
        "hold_days": hold_days,
        "entry_credit": float(total_credit),
    }


def run_strategy_sim(strategy: str, daily: pd.DataFrame, entry_idx: int, params: StrategyParams, cfg: SimConfig, **_) -> dict:
    if strategy == "NO_TRADE":
        return {"pnl": 0.0, "exit_reason": "NO_TRADE", "entered": False}
    return simulate_on_daily(daily, entry_idx, params, cfg, strategy)
