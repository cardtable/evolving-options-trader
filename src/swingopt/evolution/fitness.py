from __future__ import annotations

import numpy as np
import pandas as pd

from swingopt.advisory_backtest import evaluate_simulation
from swingopt.evolution.genome import genome_to_config

DEFAULT_CONSTRAINTS = {
    "window_min_trades": {"last_2y": 24, "last_100d": 8, "y3_to_y2": 12},
    "min_total_trades": 36,
    "sample_shrink_k": 10,
    "require_all_windows": True,
}

DEFAULT_ACTIVITY = {
    "min_exposure_rate": 0.50,
    "max_exposure_rate": 0.85,
    "mode": "soft_ramp",
    "enforce_in_windows": ["last_100d", "last_2y"],
}


def fitness_constraints(base_config: dict) -> dict:
    evo = base_config.get("evolution", {})
    raw = evo.get("constraints", {})
    wm = {**DEFAULT_CONSTRAINTS["window_min_trades"], **raw.get("window_min_trades", {})}
    return {
        **DEFAULT_CONSTRAINTS,
        **{k: v for k, v in raw.items() if k != "window_min_trades"},
        "window_min_trades": wm,
    }


def activity_constraints(base_config: dict) -> dict:
    evo = base_config.get("evolution", {})
    return {**DEFAULT_ACTIVITY, **evo.get("activity", {})}


def _score_trades(
    trades: list[dict],
    min_trades: int = 3,
    sample_shrink_k: float = 10,
) -> dict:
    pnls = [t["pnl"] for t in trades]
    if len(pnls) < min_trades:
        return {
            "fitness": -1e6,
            "expectancy": 0.0,
            "total_pnl": 0.0,
            "win_rate": 0.0,
            "trades": len(pnls),
            "max_dd": 0.0,
            "failed_min_trades": True,
        }

    arr = np.array(pnls)
    wins = arr[arr > 0]
    wr = len(wins) / len(arr)
    cum = np.cumsum(arr)
    max_dd = float(np.max(np.maximum.accumulate(cum) - cum)) if len(cum) else 0.0
    raw_expectancy = float(arr.mean())
    shrink = len(arr) / (len(arr) + sample_shrink_k)
    expectancy = raw_expectancy * shrink
    total = float(arr.sum())
    fitness = expectancy - 0.15 * max_dd / max(len(arr), 1) - 0.02 * max(0, 10 - len(arr))
    return {
        "fitness": fitness,
        "expectancy": expectancy,
        "raw_expectancy": raw_expectancy,
        "total_pnl": total,
        "win_rate": float(wr),
        "trades": len(pnls),
        "max_dd": max_dd,
        "failed_min_trades": False,
    }


def _exposure_rate(activity: list[dict], entry_start: str, entry_end: str) -> float:
    days = [a for a in activity if entry_start <= a["date"] <= entry_end]
    if not days:
        return 0.0
    return sum(1 for d in days if d["deployed"]) / len(days)


def _activity_mult(exposure: float, cfg: dict) -> float:
    min_e = float(cfg.get("min_exposure_rate", 0.50))
    max_e = float(cfg.get("max_exposure_rate", 0.85))
    mode = cfg.get("mode", "soft_ramp")

    if mode == "hard_floor" and exposure < min_e:
        return 0.0
    if exposure < min_e:
        return exposure / min_e if min_e > 0 else 0.0
    if exposure > max_e and max_e < 1.0:
        return max(0.7, 1.0 - 0.3 * (exposure - max_e) / (1.0 - max_e))
    return 1.0


def build_weighted_windows(
    daily_index: pd.DatetimeIndex,
    n_days: int = 756,
    base_config: dict | None = None,
) -> list[dict]:
    """Three entry windows: last 2y (0.5), last 100d (0.3), year 3y→2y ago (0.2)."""
    constraints = fitness_constraints(base_config or {})
    wm = constraints["window_min_trades"]
    dates = list(daily_index[-n_days:])
    n = len(dates)
    if n < 300:
        raise ValueError(f"Need ≥300 trading days for multi-window fitness, got {n}")

    i_2y = max(0, n - 504)
    i_100 = max(0, n - 100)
    i_y2 = min(251, n - 1)

    return [
        {
            "name": "last_2y",
            "weight": 0.5,
            "entry_start": pd.Timestamp(dates[i_2y]).strftime("%Y-%m-%d"),
            "entry_end": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
            "min_trades": wm["last_2y"],
        },
        {
            "name": "last_100d",
            "weight": 0.3,
            "entry_start": pd.Timestamp(dates[i_100]).strftime("%Y-%m-%d"),
            "entry_end": pd.Timestamp(dates[-1]).strftime("%Y-%m-%d"),
            "min_trades": wm["last_100d"],
        },
        {
            "name": "y3_to_y2",
            "weight": 0.2,
            "entry_start": pd.Timestamp(dates[0]).strftime("%Y-%m-%d"),
            "entry_end": pd.Timestamp(dates[i_y2]).strftime("%Y-%m-%d"),
            "min_trades": wm["y3_to_y2"],
        },
    ]


def _filter_trades(trades: list[dict], entry_start: str, entry_end: str) -> list[dict]:
    out = []
    for t in trades:
        d = t.get("entry_date", "")
        if entry_start <= d <= entry_end:
            out.append(t)
    return out


def _sym_snapshot(metrics: dict) -> dict:
    """Per-symbol metrics without circular per_symbol nesting (JSON-safe)."""
    return {k: v for k, v in metrics.items() if k != "per_symbol"}


def _failed_genome(reason: str, trades: list[dict], activity: list[dict]) -> dict:
    return {
        "fitness": -1e6,
        "expectancy": 0.0,
        "total_pnl": sum(t["pnl"] for t in trades),
        "win_rate": 0.0,
        "trades": len(trades),
        "max_dd": 0.0,
        "weighted_pnl": 0.0,
        "windows": {},
        "exposure_rate": _exposure_rate(activity, activity[0]["date"], activity[-1]["date"])
        if activity
        else 0.0,
        "failed": True,
        "fail_reason": reason,
    }


def evaluate_genome_multi_window(
    genome: dict,
    base_config: dict,
    symbol: str,
    n_days: int,
    windows: list[dict],
    cache: dict,
) -> dict:
    """One full backtest; fitness = weighted sum of per-window scores with activity constraints."""
    config = genome_to_config(genome, base_config)
    constraints = fitness_constraints(base_config)
    activity_cfg = activity_constraints(base_config)
    shrink_k = float(constraints.get("sample_shrink_k", 10))

    sim = evaluate_simulation(config, symbol, n_days=n_days, daily=cache.get(symbol))
    all_trades = sim["trades"]
    activity = sim["activity"]

    if len(all_trades) < constraints["min_total_trades"]:
        out = _failed_genome(
            f"min_total_trades ({len(all_trades)} < {constraints['min_total_trades']})",
            all_trades,
            activity,
        )
        out["per_symbol"] = {symbol: _sym_snapshot(out)}
        return out

    window_scores: dict[str, dict] = {}
    weighted_fitness = 0.0
    weighted_pnl = 0.0
    enforce_windows = set(activity_cfg.get("enforce_in_windows", ["last_100d", "last_2y"]))

    for w in windows:
        filtered = _filter_trades(all_trades, w["entry_start"], w["entry_end"])
        exposure = _exposure_rate(activity, w["entry_start"], w["entry_end"])
        score = _score_trades(filtered, min_trades=w.get("min_trades", 1), sample_shrink_k=shrink_k)
        score["entry_start"] = w["entry_start"]
        score["entry_end"] = w["entry_end"]
        score["weight"] = w["weight"]
        score["exposure_rate"] = exposure

        if w["name"] in enforce_windows:
            act_mult = _activity_mult(exposure, activity_cfg)
            if activity_cfg.get("mode") == "hard_floor" and act_mult == 0.0:
                score["fitness"] = -1e6
                score["failed_activity"] = True
            else:
                score["fitness"] *= act_mult
                score["activity_mult"] = act_mult

        window_scores[w["name"]] = score

        if constraints["require_all_windows"] and score.get("fitness", -1e6) <= -1e5:
            out = _failed_genome(f"window {w['name']} failed constraints", all_trades, activity)
            out["windows"] = window_scores
            out["per_symbol"] = {symbol: {**_sym_snapshot(out), "windows": window_scores}}
            return out

        weighted_fitness += w["weight"] * score["fitness"]
        weighted_pnl += w["weight"] * score["total_pnl"]

    all_pnls = [t["pnl"] for t in all_trades]
    combined = _score_trades(all_trades, min_trades=2, sample_shrink_k=shrink_k) if all_pnls else _score_trades(
        [], min_trades=2, sample_shrink_k=shrink_k
    )
    combined["fitness"] = weighted_fitness
    combined["weighted_pnl"] = weighted_pnl
    combined["windows"] = window_scores
    combined["exposure_rate"] = _exposure_rate(
        activity,
        windows[0]["entry_start"],
        windows[-1]["entry_end"],
    )
    combined["per_symbol"] = {
        symbol: {
            "fitness": weighted_fitness,
            "expectancy": combined["expectancy"],
            "total_pnl": combined["total_pnl"],
            "win_rate": combined["win_rate"],
            "trades": combined["trades"],
            "max_dd": combined["max_dd"],
            "weighted_pnl": weighted_pnl,
            "exposure_rate": combined["exposure_rate"],
            "windows": window_scores,
        }
    }
    return combined


def evaluate_genome(
    genome: dict,
    base_config: dict,
    symbols: list[str],
    n_days: int,
    val_entry_start: str,
    val_entry_end: str,
    cache: dict,
) -> dict:
    """OOS fitness: only trades entered inside validation window."""
    config = genome_to_config(genome, base_config)
    shrink_k = float(fitness_constraints(base_config).get("sample_shrink_k", 10))
    all_trades: list[dict] = []
    per_symbol: dict[str, dict] = {}

    for symbol in symbols:
        sim = evaluate_simulation(
            config,
            symbol,
            n_days=n_days,
            daily=cache.get(symbol),
            entry_start=val_entry_start,
            entry_end=val_entry_end,
        )
        trades = sim["trades"]
        sym_score = _score_trades(trades, min_trades=2, sample_shrink_k=shrink_k)
        per_symbol[symbol] = sym_score
        all_trades.extend(trades)

    combined = _score_trades(all_trades, min_trades=4, sample_shrink_k=shrink_k)
    sym_fitness = [per_symbol[s]["fitness"] for s in symbols if s in per_symbol]
    combined["fitness"] = float(np.mean(sym_fitness)) if sym_fitness else -1e6
    combined["per_symbol"] = per_symbol
    return combined


def evaluate_genome_test(
    genome: dict,
    base_config: dict,
    symbols: list[str],
    n_days: int,
    test_entry_start: str,
    test_entry_end: str,
    cache: dict,
) -> dict:
    config = genome_to_config(genome, base_config)
    shrink_k = float(fitness_constraints(base_config).get("sample_shrink_k", 10))
    all_trades: list[dict] = []
    per_symbol = {}
    for symbol in symbols:
        sim = evaluate_simulation(
            config,
            symbol,
            n_days=n_days,
            daily=cache.get(symbol),
            entry_start=test_entry_start,
            entry_end=test_entry_end,
        )
        trades = sim["trades"]
        per_symbol[symbol] = _score_trades(trades, min_trades=1, sample_shrink_k=shrink_k)
        all_trades.extend(trades)
    combined = _score_trades(all_trades, min_trades=2, sample_shrink_k=shrink_k)
    combined["per_symbol"] = per_symbol
    return combined
