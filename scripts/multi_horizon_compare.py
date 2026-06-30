#!/usr/bin/env python3
"""Model vs 3 random mirrors across multiple horizons + 1000d interval breakdown."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from swingopt.advisory_backtest import _enhanced_stats, _refresh_calendar, evaluate_simulation
from swingopt.backtest import SYMBOL_ALIASES, prepare_daily
from swingopt.config import load_config

SEEDS_DEFAULT = [42, 123, 456]


def trades_in_window(trades: list[dict], start: str, end: str) -> list[dict]:
    return [t for t in trades if start <= t.get("entry_date", "") <= end]


def _compare_period(model_stats: dict, random_stats: dict[str, dict]) -> dict:
    comparisons = {}
    beats = 0
    for seed, rs in random_stats.items():
        delta = model_stats.get("total_pnl", 0) - rs.get("total_pnl", 0)
        comparisons[seed] = {
            "model_minus_random_pnl": delta,
            "model_beats_random": delta > 0,
        }
        if delta > 0:
            beats += 1
    ranked = [
        {"rank": i + 1, "runner": name, "total_pnl": stats.get("total_pnl", 0), "trades": stats.get("trades_closed", 0), "win_rate": stats.get("win_rate", 0)}
        for i, (name, stats) in enumerate(
            sorted(
                [("model", model_stats)] + [(f"random_{s}", random_stats[s]) for s in random_stats],
                key=lambda x: x[1].get("total_pnl", 0),
                reverse=True,
            )
        )
    ]
    return {
        "model": model_stats,
        "random_mirrors": random_stats,
        "comparisons": comparisons,
        "beats_random_count": beats,
        "beats_all_randoms": beats == len(random_stats),
        "ranking": ranked,
        "model_rank": next(r["rank"] for r in ranked if r["runner"] == "model"),
    }


def _load_daily(symbol: str, n_days: int) -> pd.DataFrame:
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    end = pd.Timestamp.today().normalize()
    calendar_lookback = max(500, int(n_days * 1.45) + 150)
    start = end - pd.Timedelta(days=calendar_lookback)
    end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return prepare_daily(sym, start.strftime("%Y-%m-%d"), end_str)


_WORKER: dict = {}


def _init_worker(config: dict, symbol: str, n_days: int) -> None:
    global _WORKER
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    end = pd.Timestamp.today().normalize()
    calendar_lookback = max(500, int(n_days * 1.45) + 150)
    start = end - pd.Timedelta(days=calendar_lookback)
    _refresh_calendar(config, start, end)
    daily = _load_daily(symbol, n_days)
    _WORKER = {"config": config, "symbol": symbol, "n_days": n_days, "daily": daily}


def _sim_worker(payload: dict) -> dict:
    mirror = payload["mirror_random"]
    full = payload.get("mirror_random_full", False)
    seed = payload.get("seed", 42)
    label = f"random_{seed}" if mirror else "model"
    sim = evaluate_simulation(
        _WORKER["config"],
        _WORKER["symbol"],
        n_days=_WORKER["n_days"],
        daily=_WORKER["daily"],
        mirror_random=mirror,
        mirror_random_full=full,
        random_seed=seed,
    )
    stats = _enhanced_stats(sim["trades"], [])
    stats["label"] = label
    return {"label": label, "seed": seed if mirror else None, "trades": sim["trades"], "stats": stats}


def run_horizon(
    config: dict,
    symbol: str,
    n_days: int,
    seeds: list[int],
    workers: int,
    mirror_random_full: bool = False,
) -> dict:
    payloads = [{"mirror_random": False, "seed": None, "mirror_random_full": False}]
    for s in seeds:
        payloads.append({"mirror_random": True, "seed": s, "mirror_random_full": mirror_random_full})

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(config, symbol, n_days),
    ) as pool:
        results = list(pool.map(_sim_worker, payloads))

    by_label = {r["label"]: r for r in results}
    model_stats = by_label["model"]["stats"]
    random_stats = {str(s): by_label[f"random_{s}"]["stats"] for s in seeds}
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    end = pd.Timestamp.today().normalize()
    calendar_lookback = max(500, int(n_days * 1.45) + 150)
    start = end - pd.Timedelta(days=calendar_lookback)
    _refresh_calendar(config, start, end)
    daily = _load_daily(symbol, n_days)
    dates = list(daily.index[-n_days:])
    return {
        "n_days": n_days,
        "window_start": dates[0].strftime("%Y-%m-%d"),
        "window_end": dates[-1].strftime("%Y-%m-%d"),
        **_compare_period(model_stats, random_stats),
        "model_trades": by_label["model"]["trades"],
        "random_trades": {str(s): by_label[f"random_{s}"]["trades"] for s in seeds},
    }


def run_intervals(
    config: dict,
    symbol: str,
    total_days: int,
    interval_days: int,
    seeds: list[int],
    workers: int,
    mirror_random_full: bool = False,
) -> dict:
    horizon = run_horizon(config, symbol, total_days, seeds, workers, mirror_random_full)
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    daily = _load_daily(symbol, total_days)
    window_dates = list(daily.index[-total_days:])
    n_intervals = total_days // interval_days

    intervals = []
    for i in range(n_intervals):
        chunk = window_dates[i * interval_days : (i + 1) * interval_days]
        start_d = chunk[0].strftime("%Y-%m-%d")
        end_d = chunk[-1].strftime("%Y-%m-%d")
        m_tr = trades_in_window(horizon["model_trades"], start_d, end_d)
        m_stats = _enhanced_stats(m_tr, [])
        random_stats = {}
        comparisons = {}
        beats = 0
        for seed in seeds:
            r_tr = trades_in_window(horizon["random_trades"][str(seed)], start_d, end_d)
            r_stats = _enhanced_stats(r_tr, [])
            random_stats[str(seed)] = r_stats
            delta = m_stats.get("total_pnl", 0) - r_stats.get("total_pnl", 0)
            comparisons[str(seed)] = {"model_minus_random_pnl": delta, "model_beats_random": delta > 0}
            if delta > 0:
                beats += 1
        ranked = sorted(
            [("model", m_stats)] + [(f"random_{s}", random_stats[str(s)]) for s in seeds],
            key=lambda x: x[1].get("total_pnl", 0),
            reverse=True,
        )
        intervals.append({
            "interval": i + 1,
            "entry_start": start_d,
            "entry_end": end_d,
            "model": m_stats,
            "random_mirrors": random_stats,
            "comparisons": comparisons,
            "beats_random_count": beats,
            "beats_all_randoms": beats == len(seeds),
            "ranking": [
                {"rank": j + 1, "runner": name, "total_pnl": st.get("total_pnl", 0), "trades": st.get("trades_closed", 0)}
                for j, (name, st) in enumerate(ranked)
            ],
            "model_rank": next(j + 1 for j, (name, _) in enumerate(ranked) if name == "model"),
        })

    return {
        "total_days": total_days,
        "interval_days": interval_days,
        "n_intervals": n_intervals,
        "full_period": _compare_period(horizon["model"], horizon["random_mirrors"]),
        "summary": {
            "intervals_beating_all_randoms": sum(1 for iv in intervals if iv["beats_all_randoms"]),
            "intervals_model_rank_1": sum(1 for iv in intervals if iv["model_rank"] == 1),
            "model_total_pnl": horizon["model"]["total_pnl"],
            "random_total_pnl": {s: horizon["random_mirrors"][str(s)]["total_pnl"] for s in seeds},
        },
        "intervals": intervals,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-horizon model vs random compare")
    p.add_argument("--config", default="data/models/winner_market_35g/config.yaml")
    p.add_argument("--symbol", default="SPXW")
    p.add_argument("--seeds", default="42,123,456")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument(
        "--mirror-mode",
        choices=["structure", "full"],
        default="full",
        help="structure=random strategy/delta/wing only; full=all evolved params per trade",
    )
    args = p.parse_args(argv)

    config = load_config(args.config)
    config["_config_path"] = args.config
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    genome_id = config.get("evolution_genome_id", "unknown")
    today = pd.Timestamp.today().strftime("%Y%m%d")
    mirror_full = args.mirror_mode == "full"

    horizons = {
        "5y": 1260,
        "3y": 756,
        "100d": 100,
    }

    report = {
        "genome_id": genome_id,
        "config": args.config,
        "symbol": args.symbol,
        "random_seeds": seeds,
        "mirror_mode": args.mirror_mode,
        "horizons": {},
        "intervals_1000d_20x50": None,
    }

    for name, days in horizons.items():
        print(f"\n=== {name} ({days}d) ===", flush=True)
        h = run_horizon(config, args.symbol, days, seeds, args.workers, mirror_full)
        report["horizons"][name] = h
        print(f"  model ${h['model']['total_pnl']:+,.0f} | rank {h['model_rank']}/4 | beats {h['beats_random_count']}/3 randoms", flush=True)
        for r in h["ranking"]:
            print(f"    #{r['rank']} {r['runner']:<12} ${r['total_pnl']:+,.0f}  {r['trades']}t  {r['win_rate']:.1%}", flush=True)

    print(f"\n=== 1000d × 20 intervals (50d each) ===", flush=True)
    iv = run_intervals(config, args.symbol, 1000, 50, seeds, args.workers, mirror_full)
    report["intervals_1000d_20x50"] = iv
    fp = iv["full_period"]
    print(f"  full model ${fp['model']['total_pnl']:+,.0f} | rank {fp['model_rank']}/4 | beats {fp['beats_random_count']}/3", flush=True)
    print(f"  intervals rank #1: {iv['summary']['intervals_model_rank_1']}/20 | beats all 3: {iv['summary']['intervals_beating_all_randoms']}/20", flush=True)
    for iv_row in iv["intervals"]:
        m = iv_row["model"]
        print(
            f"  #{iv_row['interval']:02d} {iv_row['entry_start']}→{iv_row['entry_end']} "
            f"model ${m['total_pnl']:+,.0f} rank {iv_row['model_rank']}/4 beats {iv_row['beats_random_count']}/3",
            flush=True,
        )

    mode_tag = "fullrandom" if mirror_full else "structrandom"
    out = Path(config["paths"]["reports_dir"]) / f"multi_horizon_compare_{genome_id}_{args.symbol}_{mode_tag}_{today}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nReport: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
