from __future__ import annotations

import copy
import random
import uuid

from swingopt.evolution.genome import REGIMES, STRATEGIES, base_genome


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def mutate(genome: dict, rng: random.Random, rate: float = 0.35) -> dict:
    g = copy.deepcopy(genome)
    g["id"] = str(uuid.uuid4())[:8]
    g["parent_id"] = genome.get("id")

    if rng.random() < rate:
        g["gates"]["min_confidence"] = _clamp(g["gates"]["min_confidence"] + rng.uniform(-0.12, 0.12), 0.25, 0.75)
    if rng.random() < rate:
        g["gates"]["min_iv_rank_for_short_premium"] = _clamp(
            g["gates"]["min_iv_rank_for_short_premium"] + rng.uniform(-0.15, 0.15), 0.10, 0.70
        )
    if rng.random() < rate:
        g["gates"]["macro_block_threshold"] = _clamp(g["gates"]["macro_block_threshold"] + rng.uniform(-0.10, 0.10), 0.60, 0.95)
    if rng.random() < rate:
        g["gates"]["liquidity_threshold"] = _clamp(g["gates"]["liquidity_threshold"] + rng.uniform(-0.10, 0.10), 0.55, 0.95)

    if rng.random() < rate:
        g["dte"]["target"] = int(_clamp(g["dte"]["target"] + rng.randint(-7, 7), 14, 40))
    if rng.random() < rate:
        g["dte"]["manage_at"] = int(_clamp(g["dte"]["manage_at"] + rng.randint(-5, 5), 7, 28))
    if rng.random() < rate:
        g["dte"]["min"] = int(_clamp(g["dte"]["min"] + rng.randint(-3, 3), 5, 21))
    if rng.random() < rate:
        g["dte"]["max"] = int(_clamp(g["dte"]["max"] + rng.randint(-5, 5), 21, 60))

    if rng.random() < rate:
        g["position"]["short_delta"] = _clamp(g["position"]["short_delta"] + rng.uniform(-0.08, 0.08), 0.10, 0.35)

    if rng.random() < rate:
        g["simulation"]["default_profit_target"] = _clamp(
            g["simulation"]["default_profit_target"] + rng.uniform(-0.15, 0.15), 0.25, 0.75
        )
    if rng.random() < rate:
        g["simulation"]["default_stop_mult"] = _clamp(
            g["simulation"]["default_stop_mult"] + rng.uniform(-0.5, 0.5), 1.0, 3.5
        )
    if rng.random() < rate:
        g["simulation"]["slippage_pct"] = _clamp(g["simulation"]["slippage_pct"] + rng.uniform(-0.02, 0.02), 0.01, 0.08)
    if rng.random() < rate:
        g["simulation"]["min_credit_per_contract_dollars"] = _clamp(
            g["simulation"].get("min_credit_per_contract_dollars", 2.0) + rng.uniform(-1.0, 2.0), 1.5, 10.0
        )

    if rng.random() < rate:
        g["indices"]["momentum_days"] = int(_clamp(g["indices"]["momentum_days"] + rng.randint(-3, 3), 3, 15))
    if rng.random() < rate:
        g["indices"]["iv_rank_window"] = int(_clamp(g["indices"]["iv_rank_window"] + rng.randint(-40, 40), 126, 504))
    if rng.random() < rate:
        g["indices"]["meii_decay_days"] = _clamp(g["indices"]["meii_decay_days"] + rng.uniform(-1.5, 1.5), 1.0, 7.0)

    if rng.random() < rate:
        g["backtest"]["walk_forward_retrain_days"] = int(
            _clamp(g["backtest"].get("walk_forward_retrain_days", 25) + rng.randint(-10, 10), 10, 50)
        )

    if rng.random() < rate:
        g["wing_width_mult"] = _clamp(g.get("wing_width_mult", 1.0) + rng.uniform(-0.25, 0.35), 0.5, 2.5)
    if rng.random() < rate:
        g["vol_floor"] = _clamp(g.get("vol_floor", 0.15) + rng.uniform(-0.05, 0.10), 0.10, 0.45)

    for regime in REGIMES:
        if rng.random() < rate * 0.6:
            g["strategy_map"][regime] = rng.choice(STRATEGIES + ["AUTO"])

    # Keep DTE ordering valid
    if g["dte"]["min"] >= g["dte"]["max"]:
        g["dte"]["max"] = g["dte"]["min"] + 7
    if g["dte"]["target"] < g["dte"]["min"]:
        g["dte"]["target"] = g["dte"]["min"]
    if g["dte"]["target"] > g["dte"]["max"]:
        g["dte"]["target"] = g["dte"]["max"]
    return g


def crossover(a: dict, b: dict, rng: random.Random) -> dict:
    child = copy.deepcopy(a)
    child["id"] = str(uuid.uuid4())[:8]
    child["parent_ids"] = [a.get("id"), b.get("id")]
    keys = ["gates", "dte", "position", "simulation", "indices", "backtest"]
    for k in keys:
        if rng.random() < 0.5:
            child[k] = copy.deepcopy(b[k])
    if rng.random() < 0.5:
        child["wing_width_mult"] = b.get("wing_width_mult", 1.0)
    if rng.random() < 0.5:
        child["vol_floor"] = b.get("vol_floor", 0.15)
    for regime in REGIMES:
        if rng.random() < 0.5:
            child["strategy_map"][regime] = b["strategy_map"].get(regime, "AUTO")
    return child


def initial_population_from_seed(seed: dict, size: int, rng: random.Random) -> list[dict]:
    import copy

    root = copy.deepcopy(seed)
    root["id"] = seed.get("id", "seed")
    pop = [root]
    while len(pop) < size:
        pop.append(mutate(seed, rng, rate=0.45))
    return pop


def initial_population(size: int, rng: random.Random, config_path: str | None = None) -> list[dict]:
    seed = base_genome(config_path)
    seed["id"] = "seed"
    pop = [seed]
    while len(pop) < size:
        pop.append(mutate(seed, rng, rate=0.85))
    return pop
