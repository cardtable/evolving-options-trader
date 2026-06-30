from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from swingopt.constants import REGIMES
from swingopt.simulation.engine import SimConfig, StrategyParams, run_strategy_sim


DEFAULT_CANDIDATES: dict[str, list[dict]] = {
    "RANGE": [
        {"strategy": "IRON_CONDOR", "short_delta": 0.20, "wing_width": 5.0},
        {"strategy": "PUT_CREDIT_SPREAD", "short_delta": 0.25, "wing_width": 5.0},
    ],
    "IV_CRUSH": [
        {"strategy": "IRON_CONDOR", "short_delta": 0.22, "wing_width": 5.0},
        {"strategy": "PUT_CREDIT_SPREAD", "short_delta": 0.25, "wing_width": 5.0},
    ],
    "TREND_UP": [
        {"strategy": "PUT_CREDIT_SPREAD", "short_delta": 0.20, "wing_width": 5.0},
        {"strategy": "NO_TRADE", "short_delta": 0.0, "wing_width": 0.0},
    ],
    "TREND_DOWN": [
        {"strategy": "CALL_CREDIT_SPREAD", "short_delta": 0.20, "wing_width": 5.0},
        {"strategy": "NO_TRADE", "short_delta": 0.0, "wing_width": 0.0},
    ],
    "VOL_SPIKE": [
        {"strategy": "NO_TRADE", "short_delta": 0.0, "wing_width": 0.0},
    ],
}


def _params_from_dict(d: dict, sim_cfg: dict, dte_cfg: dict) -> StrategyParams:
    if d.get("strategy") == "NO_TRADE":
        return StrategyParams(strategy="NO_TRADE", size_mult=0.0)
    return StrategyParams(
        strategy=d["strategy"],
        short_delta=d.get("short_delta", 0.20),
        wing_width=d.get("wing_width", 5.0),
        entry_dte=sim_cfg.get("entry_dte", dte_cfg.get("target", 30)),
        profit_target=sim_cfg.get("default_profit_target", 0.50),
        stop_mult=sim_cfg.get("default_stop_mult", 2.0),
        manage_at_dte=sim_cfg.get("manage_at_dte", dte_cfg.get("manage_at", 21)),
        max_hold_days=sim_cfg.get("max_hold_days", 35),
        size_mult=d.get("size_mult", 1.0),
    )


def utility(pnls: list[float], lam: float = 0.5, mu: float = 0.3) -> float:
    if not pnls:
        return -1e9
    arr = np.array(pnls)
    cum = np.cumsum(arr)
    max_dd = float(np.max(np.maximum.accumulate(cum) - cum)) if len(cum) else 0.0
    return float(arr.mean() - lam * arr.std(ddof=0) - mu * max_dd)


def build_strategy_table(
    regime_entries: dict[str, list[int]],
    daily: pd.DataFrame,
    sim_cfg: dict,
    dte_cfg: dict,
    utility_lambda: float = 0.5,
    utility_mu: float = 0.3,
) -> dict[str, dict]:
    cfg = SimConfig(
        commission_per_contract=sim_cfg.get("commission_per_contract", 0.65),
        slippage_per_leg=sim_cfg.get("slippage_per_leg", 0.05),
        contract_multiplier=sim_cfg.get("contract_multiplier", 100),
        gap_slippage_pct=sim_cfg.get("gap_slippage_pct", 0.005),
    )
    table = {}
    for regime in REGIMES:
        indices = regime_entries.get(regime, [])
        candidates = DEFAULT_CANDIDATES.get(regime, [{"strategy": "NO_TRADE"}])
        best_u, best_entry = -1e18, {"strategy": "NO_TRADE"}

        for cand in candidates:
            pnls = []
            params = _params_from_dict(cand, sim_cfg, dte_cfg)
            for idx in indices:
                res = run_strategy_sim(cand["strategy"], daily, idx, params, cfg)
                if res.get("entered") or cand["strategy"] == "NO_TRADE":
                    pnls.append(res["pnl"])
            u = utility(pnls, utility_lambda, utility_mu)
            if u > best_u:
                best_u = u
                best_entry = {**cand, "utility": u, "n_trades": len(pnls)}

        table[regime] = best_entry
    return table


def save_strategy_table(table: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=2))


def load_strategy_table(path: Path) -> dict:
    return json.loads(path.read_text())


def table_to_params(entry: dict, sim_cfg: dict, dte_cfg: dict) -> StrategyParams:
    return _params_from_dict(entry, sim_cfg, dte_cfg)
