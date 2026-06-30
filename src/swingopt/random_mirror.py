from __future__ import annotations

import copy
import random

from swingopt.evolution.genome import REGIMES, STRATEGIES, genome_to_config


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def sample_random_trial_config(base_config: dict, rng: random.Random) -> dict:
    """Sample one full execution config (evolution ranges) for a random-mirror trade."""
    g = {
        "id": "random_trial",
        "gates": {
            "min_confidence": rng.uniform(0.25, 0.75),
            "min_iv_rank_for_short_premium": rng.uniform(0.10, 0.70),
            "macro_block_threshold": rng.uniform(0.60, 0.95),
            "liquidity_threshold": rng.uniform(0.55, 0.95),
        },
        "dte": {
            "min": int(rng.randint(5, 21)),
            "max": int(rng.randint(21, 60)),
            "target": int(rng.randint(14, 40)),
            "manage_at": int(rng.randint(7, 28)),
        },
        "position": {"short_delta": rng.uniform(0.10, 0.35), "otm_pct": 0.05},
        "simulation": {
            **copy.deepcopy(base_config.get("simulation", {})),
            "default_profit_target": rng.uniform(0.25, 0.75),
            "default_stop_mult": rng.uniform(1.0, 3.5),
            "slippage_pct": rng.uniform(0.01, 0.08),
            "min_credit_per_contract_dollars": rng.uniform(1.5, 10.0),
        },
        "indices": {
            "momentum_days": int(rng.randint(3, 15)),
            "iv_rank_window": int(rng.randint(126, 504)),
            "meii_decay_days": rng.uniform(1.0, 7.0),
        },
        "backtest": {"walk_forward_retrain_days": int(rng.randint(10, 50))},
        "strategy_map": {r: rng.choice(STRATEGIES + ["AUTO"]) for r in REGIMES},
        "wing_width_mult": rng.uniform(0.5, 2.5),
        "vol_floor": rng.uniform(0.10, 0.45),
    }
    if g["dte"]["min"] >= g["dte"]["max"]:
        g["dte"]["max"] = g["dte"]["min"] + 7
    g["dte"]["target"] = int(_clamp(g["dte"]["target"], g["dte"]["min"], g["dte"]["max"]))
    return genome_to_config(g, base_config)
