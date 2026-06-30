from __future__ import annotations

import argparse
import json
import sys

from swingopt.agents.orchestrator import Orchestrator
from swingopt.config import load_config
from swingopt.constants import PROJECT_NAME
from swingopt.evolution.runner import EvolutionRunner


def _print_report(report: dict) -> None:
    print("=" * 64)
    print(f"{PROJECT_NAME} — {report.get('date')} — {report.get('symbol')}")
    print(f"Horizon: {report.get('target_dte')} DTE")
    print("=" * 64)
    print(f"Spot: ${report.get('spot', 0):.2f}")
    print(f"Trade today? {'YES' if report.get('trade_today') else 'NO'}")
    print(f"Regime: {report.get('predicted_regime')} (confidence={report.get('confidence', 0):.2f})")
    idx = report.get("indices", {})
    if idx:
        print(
            f"Indices: MEII={idx.get('MEII', 0):.3f} RVRI={idx.get('RVRI', 0):.3f} "
            f"IVRI={idx.get('IVRI', 0):.3f} TSTI={idx.get('TSTI', 0):.3f} "
            f"PDI={idx.get('PDI', 0):.3f} LSI={idx.get('LSI', 0):.3f}"
        )
    print(f"Gates: {report.get('gates')}")
    if report.get("strategy"):
        pos = report["strategy"]
        print(f"Strategy: {pos.get('strategy')} | expiry {pos.get('expiry')} ({pos.get('entry_dte')} DTE)")
        for leg in pos.get("legs", []):
            print(f"  {leg['side'].upper()}: ${leg['short_strike']}/${leg['long_strike']} credit ${leg['credit']:.2f}")
    print("-" * 64)
    print(report.get("recommendation", ""))
    print(f"Report: {report.get('report_path', 'n/a')}")


def _print_user_sim(result: dict) -> None:
    print("=" * 72)
    print("USER SIMULATION — Morning advisory + execution on REAL data")
    print("=" * 72)
    for k, v in result.get("assumptions", {}).items():
        print(f"  {k}: {v}")
    print(f"  data: {result.get('data_source')}")
    print(f"  pricing: {result.get('pricing')}")
    print()
    for name, data in result["symbols"].items():
        s = data["stats"]
        print(f"--- {name} ({data['underlying']}) ---")
        print(f"  Advisory days:     {s['advisory_days']}")
        print(f"  Trade signals:       {s.get('trade_signals', 0)}")
        print(f"  No-trade days:       {s.get('no_trade_days', 0)}")
        print(f"  Trades closed:       {s.get('trades_closed', 0)}")
        print(f"  Avg / median hold:   {s.get('avg_hold_days', 0):.1f} / {s.get('median_hold_days', 0):.1f} days")
        flags = s.get("flags", {})
        if flags.get("win_rate_suspicious") or flags.get("hold_time_suspicious"):
            print(f"  ⚠ Sanity flags:      {flags}")
        print(f"  Mark sources:        {s.get('mark_sources', {})}")
        print(f"  Total PnL:           ${s.get('total_pnl', 0):,.2f}")
        if s.get("trades_closed", 0) > 0:
            print(f"  Mean PnL:            ${s.get('mean_pnl', 0):,.2f}")
            print(f"  Win rate:            {s.get('win_rate', 0):.1%}")
            print(f"  Expectancy:          ${s.get('expectancy', 0):,.2f}")
            print(f"  Max drawdown:        ${s.get('max_drawdown', 0):,.2f}")
            print(f"  Exit reasons:        {s.get('exit_reasons', {})}")
        # Sample last advisory
        advs = data.get("advisories", [])
        if advs:
            last = advs[-1]
            print(f"  Last advisory ({last['date']}): {last['summary'][:80]}...")
        print()
    print(f"Full report: {result.get('report_path')}")


def _print_evolution(result: dict) -> None:
    print("=" * 72)
    print("EVOLUTION COMPLETE")
    print("=" * 72)
    splits = result.get("oos_splits", {})
    print(f"OOS validation window: {splits.get('val_entry_start')} → {splits.get('val_entry_end')}")
    print(f"Frozen test window:      {splits.get('test_entry_start')} → {splits.get('test_entry_end')}")
    vb = result.get("validation_best", {})
    print(f"\nWinner (selected on validation): {vb.get('genome_id')} fitness={vb.get('fitness', 0):.2f}")
    genome = vb.get("genome", {})
    print(f"  gates: conf={genome.get('gates', {}).get('min_confidence')} iv={genome.get('gates', {}).get('min_iv_rank_for_short_premium')}")
    print(f"  dte: {genome.get('dte')}")
    print(f"  sim: profit={genome.get('simulation', {}).get('default_profit_target')} stop={genome.get('simulation', {}).get('default_stop_mult')}")
    print(f"  strategy_map: {genome.get('strategy_map')}")
    ft = result.get("frozen_test", {})
    print(f"\nFrozen test (untouched until now):")
    print(f"  PnL=${ft.get('total_pnl', 0):,.2f} trades={ft.get('trades', 0)} win_rate={ft.get('win_rate', 0):.1%} expectancy=${ft.get('expectancy', 0):.2f}")
    if ft.get("per_symbol"):
        for sym, m in ft["per_symbol"].items():
            print(f"    {sym}: pnl=${m.get('total_pnl', 0):,.2f} trades={m.get('trades', 0)} wr={m.get('win_rate', 0):.1%}")
    print(f"\nWinner bot saved:")
    print(f"  {result.get('winner_paths', {}).get('config')}")
    print(f"  {result.get('winner_paths', {}).get('genome')}")
    if result.get("canvas_path"):
        print(f"\nCanvas: {result.get('canvas_path')}")
    if result.get("viz_payload_path"):
        print(f"Viz data: {result.get('viz_payload_path')}")
    print(f"\nLive log: {result.get('live_log')}")
    print(f"Full lineage: {result.get('report_path')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=PROJECT_NAME)
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train classifier and strategy table")
    train_p.add_argument("--start", default="2020-01-01")
    train_p.add_argument("--end", default=None)

    analyze_p = sub.add_parser("analyze", help="Run daily swing analysis")
    analyze_p.add_argument("--date", default=None)
    analyze_p.add_argument("--symbol", default=None, help="Symbol (default: config symbol)")

    sub.add_parser("report", help="Run analysis for today")

    sim_p = sub.add_parser("simulate", help="Backtest user morning advisory (real data, strict gates)")
    sim_p.add_argument("--symbols", default="NVDA,SPXW")
    sim_p.add_argument("--days", type=int, default=100)

    bt_p = sub.add_parser("backtest", help="Alias for simulate")
    bt_p.add_argument("--symbols", default="NVDA,SPXW")
    bt_p.add_argument("--days", type=int, default=100)

    evo_p = sub.add_parser("evolve", help="Evolve bot config (OOS validation, frozen test)")
    evo_p.add_argument("--symbols", default=None)
    evo_p.add_argument("--days", type=int, default=None)
    evo_p.add_argument("--generations", type=int, default=None)
    evo_p.add_argument("--population", type=int, default=None)
    evo_p.add_argument("--seed-genome", default=None, help="Path to genome.json to evolve from")
    evo_p.add_argument("--fitness", default=None, choices=["validation", "multi_window"])
    evo_p.add_argument("--winner-dir", default=None, help="Subdir under model_dir for winner output")
    evo_p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel eval workers (default: all CPU cores, capped at population)",
    )

    paper_p = sub.add_parser("paper", help="Paper shadow journal (no capital)")
    paper_sub = paper_p.add_subparsers(dest="paper_command", required=True)

    paper_run = paper_sub.add_parser("run", help="Morning advisory + open paper positions on signal days")
    paper_run.add_argument("--symbol", default="SPXW")
    paper_run.add_argument("--date", default=None)
    paper_run.add_argument("--shadows", type=int, default=3, help="Random shadow lanes on trade days")
    paper_run.add_argument("--shadow-mode", default="structure", choices=["structure", "full"])

    paper_up = paper_sub.add_parser("update", help="EOD mark-to-market; close positions on exit rules")
    paper_up.add_argument("--symbol", default="SPXW")
    paper_up.add_argument("--date", default=None, help="Through date (default: today)")

    paper_sub.add_parser("status", help="Paper journal stats and open positions")

    cmp_p = sub.add_parser("compare", help="Model vs random-mirror baseline (same entry days)")
    cmp_p.add_argument("--symbols", default="SPXW")
    cmp_p.add_argument("--days", type=int, default=1260)
    cmp_p.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    orch = Orchestrator(load_config(args.config))

    if args.command == "train":
        print(f"Training swing model on {orch.config['symbol']}...")
        result = orch.train(args.start, args.end)
        print(f"Done. macro_f1={result['macro_f1']:.3f}")
        print(f"Models: {result['model_dir']}")
        return 0

    if args.command in ("analyze", "report"):
        report = orch.run_daily(
            args.date if args.command == "analyze" else None,
            symbol=getattr(args, "symbol", None),
        )
        _print_report(report)
        return 0

    if args.command in ("simulate", "backtest"):
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
        print(f"Simulating user at market open (v2 BS pricing) — {symbols} — {args.days} days...")
        result = orch.simulate_user(symbols, args.days)
        _print_user_sim(result)
        return 0

    if args.command == "paper":
        from swingopt.paper_journal import paper_status, run_morning, update_positions

        cfg = load_config(args.config)
        if args.paper_command == "run":
            result = run_morning(
                cfg,
                symbol=args.symbol,
                date=args.date,
                n_shadows=args.shadows,
                shadow_mode=args.shadow_mode,
            )
            report = result["report"]
            _print_report(report)
            if result["opened"]:
                print("-" * 64)
                print("Paper positions opened:")
                for o in result["opened"]:
                    print(f"  {o['lane']}: {o['strategy']}")
            print(f"Journal: {result['journal_path']}")
            return 0
        if args.paper_command == "update":
            result = update_positions(cfg, symbol=args.symbol, through_date=args.date)
            print("=" * 64)
            print(f"Paper EOD update — {args.symbol}")
            print("=" * 64)
            if result["closed"]:
                for t in result["closed"]:
                    print(
                        f"  CLOSED {t['lane']}: {t.get('strategy')} "
                        f"pnl=${t['pnl']:,.2f} reason={t['exit_reason']} hold={t['hold_days']}d"
                    )
            else:
                print("  No closes today.")
            print(f"  Model stats:   {result['stats']['model']}")
            print(f"  Shadow stats:  {result['stats']['shadows']}")
            print(f"Journal: {result['journal_path']}")
            return 0
        if args.paper_command == "status":
            st = paper_status(cfg)
            print("=" * 64)
            print("PAPER SHADOW STATUS")
            print("=" * 64)
            print(f"  Genome:        {st['genome_id']}")
            print(f"  Symbol:        {st['symbol']}")
            print(f"  Started:       {st['started_at']}")
            print(f"  Model open:    {'YES' if st['open_model'] else 'NO'}" + (f" (since {st['model_entry']})" if st['model_entry'] else ""))
            print(f"  Shadows open:  {st['open_shadows']}")
            for lane, stats in sorted(st.get("lane_stats", {}).items()):
                print(f"  {lane}: trades={stats['trades']} pnl=${stats['total_pnl']:,.2f} wr={stats['win_rate']:.1%}")
            print(f"  State:   {st['state_path']}")
            print(f"  Journal: {st['journal_path']}")
            return 0

    if args.command == "compare":
        from swingopt.advisory_backtest import run_model_vs_random

        cfg = load_config(args.config)
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
        for symbol in symbols:
            print(f"Comparing model vs random mirror — {symbol} — {args.days} days...")
            result = run_model_vs_random(cfg, symbol, n_days=args.days, random_seed=args.seed)
            m, r = result["model"], result["random_mirror"]
            c = result["comparison"]
            print("=" * 72)
            print(f"MODEL vs RANDOM MIRROR — {symbol} — {args.days}d")
            print("=" * 72)
            print(f"  Model trades:        {m.get('trades_closed', 0)}")
            print(f"  Random trades:       {r.get('trades_closed', 0)}  (same entry signals)")
            print(f"  Model total PnL:     ${m.get('total_pnl', 0):,.2f}")
            print(f"  Random total PnL:    ${r.get('total_pnl', 0):,.2f}")
            print(f"  Model − Random:      ${c.get('model_minus_random_pnl', 0):,.2f}")
            print(f"  Model beats random:  {'YES' if c.get('model_beats_random') else 'NO'}")
            print(f"  Win rate model:      {m.get('win_rate', 0):.1%}")
            print(f"  Win rate random:     {r.get('win_rate', 0):.1%}")
            print(f"  Expectancy model:    ${m.get('expectancy', 0):,.2f}")
            print(f"  Expectancy random:   ${r.get('expectancy', 0):,.2f}")
            print(f"  Max DD model:        ${m.get('max_drawdown', 0):,.2f}")
            print(f"  Max DD random:       ${r.get('max_drawdown', 0):,.2f}")
            print(f"Full report: {result.get('report_path')}")
        return 0

    if args.command == "evolve":
        cfg = load_config(args.config)
        evo_cfg = cfg.get("evolution", {})
        symbols = [s.strip() for s in (args.symbols or evo_cfg.get("symbols", "NVDA,SPXW")).split(",") if s.strip()]
        runner = EvolutionRunner(
            cfg,
            symbols=symbols,
            n_days=args.days or evo_cfg.get("n_days", 756),
            generations=args.generations or evo_cfg.get("generations", 10),
            population_size=args.population or evo_cfg.get("population_size", 16),
            elite=evo_cfg.get("elite", 3),
            fitness_mode=args.fitness or evo_cfg.get("fitness_mode", "validation"),
            seed_genome_path=args.seed_genome or evo_cfg.get("seed_genome"),
            winner_subdir=args.winner_dir or evo_cfg.get("winner_subdir", "winner"),
            workers=args.workers,
        )
        print(
            f"Evolution: {runner.generations} gens × {runner.population_size} pop × "
            f"{runner.n_days}d × {symbols} | fitness={runner.fitness_mode} | workers={runner.workers}"
        )
        result = runner.run()
        _print_evolution(result)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
