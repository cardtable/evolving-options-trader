from __future__ import annotations

import copy
import json
from pathlib import Path

from swingopt.config import load_config

STRATEGIES = ["NO_TRADE", "PUT_CREDIT_SPREAD", "CALL_CREDIT_SPREAD", "IRON_CONDOR"]
REGIMES = ["RANGE", "TREND_UP", "TREND_DOWN", "IV_CRUSH", "VOL_SPIKE"]


def base_genome(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    return {
        "id": "seed",
        "generation": 0,
        "gates": copy.deepcopy(cfg["gates"]),
        "dte": copy.deepcopy(cfg["dte"]),
        "position": copy.deepcopy(cfg["position"]),
        "simulation": copy.deepcopy(cfg["simulation"]),
        "indices": {
            "momentum_days": cfg["indices"]["momentum_days"],
            "iv_rank_window": cfg["indices"]["iv_rank_window"],
            "meii_decay_days": cfg["indices"]["meii_decay_days"],
        },
        "backtest": copy.deepcopy(cfg.get("backtest", {})),
        "strategy_map": {r: "AUTO" for r in REGIMES},
        "wing_width_mult": 1.0,
        "vol_floor": cfg["simulation"].get("vol_floor", 0.15),
    }


def genome_to_config(genome: dict, base_config: dict | None = None) -> dict:
    cfg = copy.deepcopy(base_config or load_config())
    cfg["gates"] = {**cfg["gates"], **genome["gates"]}
    cfg["dte"] = {**cfg["dte"], **genome["dte"]}
    cfg["position"] = {**cfg["position"], **genome["position"]}
    cfg["simulation"] = {**cfg["simulation"], **genome["simulation"]}
    cfg["simulation"]["vol_floor"] = genome.get("vol_floor", 0.15)
    for k, v in genome.get("indices", {}).items():
        cfg["indices"][k] = v
    cfg["backtest"] = {**cfg.get("backtest", {}), **genome.get("backtest", {})}
    cfg["strategy_map"] = genome.get("strategy_map", {})
    cfg["wing_width_mult"] = genome.get("wing_width_mult", 1.0)
    cfg["evolution_genome_id"] = genome.get("id", "unknown")
    return cfg


def load_genome(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def save_genome(genome: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(genome, indent=2, default=str))


def genome_summary(genome: dict) -> str:
    g = genome.get("gates", {})
    d = genome.get("dte", {})
    p = genome.get("position", {})
    s = genome.get("simulation", {})
    sm = genome.get("strategy_map", {})
    active = {k: v for k, v in sm.items() if v != "AUTO"}
    return (
        f"conf≥{g.get('min_confidence', 0):.0%} iv≥{g.get('min_iv_rank_for_short_premium', 0):.0%} "
        f"dte={d.get('target')}/{d.get('manage_at')} δ={p.get('short_delta', 0):.2f} "
        f"pt={s.get('default_profit_target', 0):.0%} stop={s.get('default_stop_mult', 0):.1f}x "
        f"slip={s.get('slippage_pct', 0):.0%} min$={s.get('min_credit_per_contract_dollars', 0):.1f} "
        f"vol≥{genome.get('vol_floor', 0):.2f} wing×{genome.get('wing_width_mult', 1):.2f}"
        + (f" strategies={active}" if active else "")
    )
