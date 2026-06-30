#!/usr/bin/env python3
"""20 × 50d interval model vs 3 random mirrors over last N trading days."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from swingopt.advisory_backtest import _enhanced_stats, _refresh_calendar, evaluate_simulation
from swingopt.backtest import SYMBOL_ALIASES, prepare_daily
from swingopt.config import load_config


def trades_in_window(trades: list[dict], start: str, end: str) -> list[dict]:
    return [t for t in trades if start <= t.get("entry_date", "") <= end]


def compare_interval(
    model_trades: list[dict],
    random_by_seed: dict[int, list[dict]],
    start: str,
    end: str,
    seeds: list[int],
) -> dict:
    m_stats = _enhanced_stats(trades_in_window(model_trades, start, end), [])
    m_stats["label"] = "model"
    randoms: dict[str, dict] = {}
    comparisons: dict[str, dict] = {}
    beats = 0
    for seed in seeds:
        r_stats = _enhanced_stats(trades_in_window(random_by_seed[seed], start, end), [])
        r_stats["label"] = f"random_{seed}"
        randoms[str(seed)] = r_stats
        delta = m_stats.get("total_pnl", 0) - r_stats.get("total_pnl", 0)
        comparisons[str(seed)] = {
            "model_minus_random_pnl": delta,
            "model_beats_random": delta > 0,
        }
        if delta > 0:
            beats += 1
    return {
        "interval": None,
        "entry_start": start,
        "entry_end": end,
        "model": m_stats,
        "random_mirrors": randoms,
        "comparisons": comparisons,
        "beats_random_count": beats,
        "beats_all_randoms": beats == len(seeds),
    }


def run_symbol(
    config: dict,
    symbol: str,
    total_days: int,
    interval_days: int,
    seeds: list[int],
) -> dict:
    n_intervals = total_days // interval_days
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    end = pd.Timestamp.today().normalize()
    calendar_lookback = max(500, int(total_days * 1.45) + 150)
    start = end - pd.Timedelta(days=calendar_lookback)
    end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    _refresh_calendar(config, start, end)
    daily = prepare_daily(sym, start.strftime("%Y-%m-%d"), end_str)

    window_dates = list(daily.index[-total_days:])
    if len(window_dates) < total_days:
        raise RuntimeError(f"{symbol}: only {len(window_dates)} trading days, need {total_days}")

    print(f"{symbol}: model backtest ({total_days}d)...", flush=True)
    model_sim = evaluate_simulation(config, symbol, n_days=total_days, daily=daily)
    random_sims: dict[int, dict] = {}
    for seed in seeds:
        print(f"{symbol}: random mirror seed={seed}...", flush=True)
        random_sims[seed] = evaluate_simulation(
            config, symbol, n_days=total_days, daily=daily, mirror_random=True, random_seed=seed
        )

    intervals = []
    for i in range(n_intervals):
        chunk = window_dates[i * interval_days : (i + 1) * interval_days]
        start_d = chunk[0].strftime("%Y-%m-%d")
        end_d = chunk[-1].strftime("%Y-%m-%d")
        iv = compare_interval(
            model_sim["trades"],
            {s: random_sims[s]["trades"] for s in seeds},
            start_d,
            end_d,
            seeds,
        )
        iv["interval"] = i + 1
        intervals.append(iv)
        m = iv["model"]
        r42 = iv["random_mirrors"][str(seeds[0])]
        print(
            f"  #{i + 1:02d} {start_d} → {end_d} | "
            f"model ${m['total_pnl']:+,.0f} ({m['trades_closed']}t) | "
            f"r{seeds[0]} ${r42['total_pnl']:+,.0f} | beats {iv['beats_random_count']}/{len(seeds)}",
            flush=True,
        )

    full_model = _enhanced_stats(model_sim["trades"], [])
    full_random = {str(s): _enhanced_stats(random_sims[s]["trades"], []) for s in seeds}
    return {
        "mode": "interval_model_vs_random",
        "genome_id": config.get("evolution_genome_id", "unknown"),
        "config": str(config.get("_config_path", "")),
        "symbol": symbol,
        "total_days": total_days,
        "interval_days": interval_days,
        "n_intervals": n_intervals,
        "random_seeds": seeds,
        "window_start": window_dates[0].strftime("%Y-%m-%d"),
        "window_end": window_dates[-1].strftime("%Y-%m-%d"),
        "full_period": {"model": full_model, "random_mirrors": full_random},
        "summary": {
            "intervals_beating_all_randoms": sum(1 for iv in intervals if iv["beats_all_randoms"]),
            "intervals_beating_2plus_randoms": sum(1 for iv in intervals if iv["beats_random_count"] >= 2),
            "model_total_pnl": full_model.get("total_pnl", 0),
            "random_total_pnl": {str(s): full_random[str(s)].get("total_pnl", 0) for s in seeds},
        },
        "intervals": intervals,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Interval model vs random mirror compare")
    p.add_argument("--config", default="data/models/winner_market_20g/config.yaml")
    p.add_argument("--symbols", default="SPXW,VOO")
    p.add_argument("--days", type=int, default=1000)
    p.add_argument("--interval", type=int, default=50)
    p.add_argument("--seeds", default="42,123,456")
    args = p.parse_args(argv)

    config = load_config(args.config)
    config["_config_path"] = args.config
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today().strftime("%Y%m%d")
    n_intervals = args.days // args.interval

    for symbol in symbols:
        result = run_symbol(config, symbol, args.days, args.interval, seeds)
        out = reports_dir / f"interval_compare_{symbol}_{args.days}d_{n_intervals}x{args.interval}_{today}.json"
        out.write_text(json.dumps(result, indent=2, default=str))
        print(f"{symbol} DONE → {out}", flush=True)
        s = result["summary"]
        print(
            f"  full model ${s['model_total_pnl']:+,.0f} | "
            f"beats all 3 randoms in {s['intervals_beating_all_randoms']}/{n_intervals} intervals",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
