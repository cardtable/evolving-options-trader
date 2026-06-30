from __future__ import annotations

import copy
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from swingopt.backtest import SYMBOL_ALIASES, prepare_daily
from swingopt.evolution.parallel import default_workers, evaluate_population_parallel
from swingopt.calendar import load_calendar
from swingopt.config import load_config
from swingopt.data.calendar_feed import fetch_forex_factory_calendar, merge_calendar
from swingopt.evolution.fitness import (
    activity_constraints,
    build_weighted_windows,
    evaluate_genome,
    evaluate_genome_multi_window,
    evaluate_genome_test,
    fitness_constraints,
)
from swingopt.evolution.genome import genome_summary, genome_to_config, load_genome, save_genome
from swingopt.evolution.mutations import crossover, initial_population, initial_population_from_seed, mutate


class LiveLog:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    def line(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        text = f"[{ts}] {msg}"
        print(text, flush=True)
        with self.path.open("a") as f:
            f.write(text + "\n")


def _prepare_cache(symbols: list[str], n_days: int, log: LiveLog) -> dict:
    end = pd.Timestamp.today().normalize()
    lookback = max(500, int(n_days * 1.45) + 150)
    start = end - pd.Timedelta(days=lookback)
    end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cache = {}
    for symbol in symbols:
        sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
        log.line(f"LOAD DATA {symbol} ({sym}) {start.date()} → {end.date()}")
        cache[symbol] = prepare_daily(sym, start.strftime("%Y-%m-%d"), end_str)
        log.line(f"  → {len(cache[symbol])} bars loaded")
    return cache


def _date_splits(daily_index: pd.DatetimeIndex, n_days: int, val_frac: float, test_frac: float) -> dict:
    dates = list(daily_index[-n_days:])
    n = len(dates)
    n_test = max(int(n * test_frac), 30)
    n_val = max(int(n * val_frac), 40)
    n_train = n - n_val - n_test
    train_end = dates[n_train - 1].strftime("%Y-%m-%d") if n_train > 0 else dates[0].strftime("%Y-%m-%d")
    val_start = dates[n_train].strftime("%Y-%m-%d")
    val_end = dates[n_train + n_val - 1].strftime("%Y-%m-%d")
    test_start = dates[n_train + n_val].strftime("%Y-%m-%d")
    test_end = dates[-1].strftime("%Y-%m-%d")
    return {
        "val_entry_start": val_start,
        "val_entry_end": val_end,
        "test_entry_start": test_start,
        "test_entry_end": test_end,
        "train_end": train_end,
        "n_train_days": n_train,
        "n_val_days": n_val,
        "n_test_days": n_test,
    }


class EvolutionRunner:
    def __init__(
        self,
        config: dict,
        symbols: list[str] | None = None,
        n_days: int = 756,
        generations: int = 10,
        population_size: int = 16,
        elite: int = 3,
        seed: int = 42,
        verbose: bool = True,
        fitness_mode: str = "validation",
        seed_genome_path: str | None = None,
        winner_subdir: str = "winner",
        workers: int | None = None,
    ):
        self.base_config = config
        self.symbols = symbols or ["NVDA", "SPXW"]
        self.n_days = n_days
        self.generations = generations
        self.population_size = population_size
        self.elite = elite
        self.rng = random.Random(seed)
        self.verbose = verbose
        self.fitness_mode = fitness_mode
        self.seed_genome_path = seed_genome_path
        self.winner_subdir = winner_subdir
        self.workers = workers if workers is not None else default_workers(population_size)
        self.out_dir = Path(config["paths"].get("evolution_dir", "data/evolution"))
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.out_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        log = LiveLog(self.out_dir / "live.log")

        cmd = (
            f"swingopt evolve --generations {self.generations} "
            f"--population {self.population_size} --days {self.n_days} "
            f"--symbols {','.join(self.symbols)}"
        )
        log.line("=" * 72)
        log.line(f"COMMAND: {cmd}")
        log.line(
            f"RUN ID: {run_id} | symbols={self.symbols} | pop={self.population_size} "
            f"| elite={self.elite} | workers={self.workers}"
        )
        log.line("=" * 72)

        end = pd.Timestamp.today().normalize()
        start = end - pd.Timedelta(days=max(500, int(self.n_days * 1.45) + 150))
        cal_path = Path(self.base_config["paths"]["calendar_file"])
        log.line("REFRESH macro calendar (Forex Factory)")
        existing = load_calendar(cal_path) if cal_path.exists() else pd.DataFrame()
        merged = merge_calendar(existing, fetch_forex_factory_calendar(start, end))
        if not merged.empty:
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(cal_path, index=False)

        cache = _prepare_cache(self.symbols, self.n_days, log)
        ref_daily = cache[self.symbols[0]]
        windows: list[dict] = []
        splits: dict = {}

        if self.fitness_mode == "multi_window":
            windows = build_weighted_windows(ref_daily.index, self.n_days, self.base_config)
            constraints = fitness_constraints(self.base_config)
            activity_cfg = activity_constraints(self.base_config)
            log.line("FITNESS = weighted multi-window + activity constraints (fitness only, no forced trades)")
            for w in windows:
                log.line(
                    f"  {w['name']} weight={w['weight']:.0%} "
                    f"entries {w['entry_start']}→{w['entry_end']} min_trades={w['min_trades']}"
                )
            log.line(
                f"  global min_total_trades={constraints['min_total_trades']} "
                f"shrink_k={constraints['sample_shrink_k']} require_all_windows={constraints['require_all_windows']}"
            )
            log.line(
                f"  activity min_exposure={activity_cfg['min_exposure_rate']:.0%} "
                f"max_exposure={activity_cfg['max_exposure_rate']:.0%} "
                f"mode={activity_cfg['mode']} windows={activity_cfg['enforce_in_windows']}"
            )
        else:
            splits = _date_splits(ref_daily.index, self.n_days, val_frac=0.20, test_frac=0.15)
            log.line(
                f"OOS SPLIT  train≤{splits['train_end']} | "
                f"VAL {splits['val_entry_start']}→{splits['val_entry_end']} ({splits['n_val_days']}d) | "
                f"TEST {splits['test_entry_start']}→{splits['test_entry_end']} ({splits['n_test_days']}d) [frozen]"
            )
            log.line("FITNESS = validation-window trades only (OOS discipline)")
        log.line("-" * 72)

        if self.seed_genome_path:
            seed_g = load_genome(self.seed_genome_path)
            population = initial_population_from_seed(seed_g, self.population_size, self.rng)
            log.line(f"INIT from seed {seed_g.get('id')} @ {self.seed_genome_path}")
        else:
            population = initial_population(self.population_size, self.rng)
            log.line(f"INIT population={len(population)} (1 seed + {len(population)-1} mutations)")
        for g in population[:3]:
            log.line(f"  · {g['id']}: {genome_summary(g)}")
        if len(population) > 3:
            log.line(f"  · ... +{len(population)-3} more")

        lineage: list[dict] = []
        best_genome = population[0]
        best_fitness = -1e18
        eval_ctx = {
            "base_config": self.base_config,
            "symbols": self.symbols,
            "n_days": self.n_days,
            "windows": windows,
            "splits": splits,
            "cache": cache,
            "fitness_mode": self.fitness_mode,
        }

        for gen in range(1, self.generations + 1):
            log.line("")
            log.line(f"▶ GENERATION {gen}/{self.generations}")
            if self.workers > 1:
                log.line(f"  PARALLEL EVAL {len(population)} genomes × {self.workers} workers")
                scored = evaluate_population_parallel(
                    population, gen, eval_ctx, self.workers
                )
            else:
                scored = []
                for gi, g in enumerate(population, start=1):
                    g["generation"] = gen
                    if self.fitness_mode == "multi_window":
                        metrics = evaluate_genome_multi_window(
                            g, self.base_config, self.symbols[0], self.n_days, windows, cache
                        )
                    else:
                        metrics = evaluate_genome(
                            g,
                            self.base_config,
                            self.symbols,
                            self.n_days,
                            splits["val_entry_start"],
                            splits["val_entry_end"],
                            cache,
                        )
                    scored.append((metrics["fitness"], g, metrics))

            for gi, (_, g, metrics) in enumerate(scored, start=1):
                log.line(f"  EVAL {gi}/{len(population)} genome={g['id']}")
                log.line(f"    params: {genome_summary(g)}")
                if self.fitness_mode == "multi_window":
                    log.line(f"    backtest: {self.n_days}d × {self.symbols[0]} | weighted windows")
                    ws = metrics.get("windows", {})
                    parts = [
                        f"{k}({ws[k]['weight']:.0%})=${ws[k]['total_pnl']:+.0f}/{ws[k]['trades']}t"
                        f"/exp{ws[k].get('exposure_rate', 0):.0%}"
                        for k in ws
                    ]
                    fail = metrics.get("fail_reason", "")
                    log.line(
                        f"    → fitness={metrics['fitness']:.2f} weighted_pnl=${metrics.get('weighted_pnl', 0):+.0f} "
                        f"trades={metrics.get('trades', 0)} exp={metrics.get('exposure_rate', 0):.0%}"
                        f"{' FAIL:' + fail if fail else ''} | {' | '.join(parts)}"
                    )
                else:
                    log.line(
                        f"    backtest: {self.n_days}d × {self.symbols} "
                        f"| val entries {splits['val_entry_start']}→{splits['val_entry_end']}"
                    )
                    ps = metrics.get("per_symbol", {})
                    sym_parts = [
                        f"{s}: ${ps[s].get('total_pnl', 0):+.0f} ({ps[s].get('trades', 0)}t {ps[s].get('win_rate', 0):.0%}wr)"
                        for s in self.symbols if s in ps
                    ]
                    log.line(
                        f"    → fitness={metrics['fitness']:.2f} pnl=${metrics.get('total_pnl', 0):+.0f} "
                        f"trades={metrics.get('trades', 0)} wr={metrics.get('win_rate', 0):.0%} "
                        f"| {' | '.join(sym_parts)}"
                    )

            scored.sort(key=lambda x: x[0], reverse=True)
            gen_best_f, gen_best_g, gen_best_m = scored[0]
            if gen_best_f > best_fitness:
                best_fitness = gen_best_f
                best_genome = copy.deepcopy(gen_best_g)
                log.line(f"  ★ NEW GLOBAL BEST: {gen_best_g['id']} fitness={gen_best_f:.2f}")

            log.line(f"  RANK gen {gen} top 5:")
            for rank, (f, g, m) in enumerate(scored[:5], start=1):
                log.line(
                    f"    #{rank} {g['id']} fit={f:.2f} pnl=${m.get('total_pnl', 0):+.0f} "
                    f"trades={m.get('trades', 0)} wr={m.get('win_rate', 0):.0%}"
                )

            gen_record = {
                "generation": gen,
                "best_id": gen_best_g["id"],
                "best_fitness": gen_best_f,
                "best_metrics": gen_best_m,
                "top5": [{"id": g["id"], "fitness": f, "metrics": m} for f, g, m in scored[:5]],
            }
            lineage.append(gen_record)
            (run_dir / f"gen_{gen:02d}_leaderboard.json").write_text(
                json.dumps(gen_record, indent=2, default=str)
            )
            winners_dir = run_dir / "winners"
            winners_dir.mkdir(parents=True, exist_ok=True)
            save_genome(gen_best_g, winners_dir / f"gen_{gen:02d}_best_{gen_best_g['id']}.json")
            for rank, (f, g, m) in enumerate(scored[:5], start=1):
                save_genome(g, winners_dir / f"gen_{gen:02d}_rank{rank}_{g['id']}.json")

            if gen == self.generations:
                break

            log.line(f"  BREED gen {gen} → {gen + 1}: keep elite {self.elite}, fill with crossover/mutation")
            next_pop = []
            for rank, (_, g, _) in enumerate(scored[: self.elite], start=1):
                next_pop.append(copy.deepcopy(g))
                log.line(f"    ELITE #{rank} → {g['id']}")
            while len(next_pop) < self.population_size:
                if self.rng.random() < 0.5 and len(scored) >= 2:
                    a = self.rng.choice(scored[:8])[1]
                    b = self.rng.choice(scored[:8])[1]
                    child = crossover(a, b, self.rng)
                    log.line(f"    CROSS {a['id']} × {b['id']} → {child['id']}")
                else:
                    parent = self.rng.choice(scored[:6])[1]
                    child = mutate(parent, self.rng, rate=0.45)
                    log.line(f"    MUTATE {parent['id']} → {child['id']}")
                log.line(f"      child: {genome_summary(child)}")
                child["generation"] = gen + 1
                next_pop.append(child)
            population = next_pop

        log.line("")
        test_metrics: dict = {}
        if self.fitness_mode == "multi_window":
            log.line("▶ FINAL WINDOW SCORES (winner)")
            w100 = next(w for w in windows if w["name"] == "last_100d")
            test_metrics = evaluate_genome_test(
                best_genome,
                self.base_config,
                self.symbols,
                self.n_days,
                w100["entry_start"],
                w100["entry_end"],
                cache,
            )
            for w in windows:
                log.line(f"  {w['name']}: see evolution_report.json windows breakdown")
            log.line(
                f"  last_100d recap: pnl=${test_metrics.get('total_pnl', 0):+.0f} "
                f"trades={test_metrics.get('trades', 0)} wr={test_metrics.get('win_rate', 0):.0%}"
            )
        else:
            log.line("▶ FROZEN TEST (winner only, untouched data)")
            log.line(f"  winner={best_genome['id']} | test {splits['test_entry_start']}→{splits['test_entry_end']}")
            test_metrics = evaluate_genome_test(
                best_genome,
                self.base_config,
                self.symbols,
                self.n_days,
                splits["test_entry_start"],
                splits["test_entry_end"],
                cache,
            )
            log.line(
                f"  TEST RESULT pnl=${test_metrics.get('total_pnl', 0):+.0f} "
                f"trades={test_metrics.get('trades', 0)} wr={test_metrics.get('win_rate', 0):.0%} "
                f"expectancy=${test_metrics.get('expectancy', 0):+.2f}"
            )

        winner_config = genome_to_config(best_genome, self.base_config)
        winner_dir = Path(self.base_config["paths"]["model_dir"]) / self.winner_subdir
        winner_dir.mkdir(parents=True, exist_ok=True)
        save_genome(best_genome, winner_dir / "genome.json")
        (winner_dir / "config.yaml").write_text(yaml.safe_dump(winner_config, sort_keys=False))

        result = {
            "run_id": run_id,
            "symbols": self.symbols,
            "n_days": self.n_days,
            "generations": self.generations,
            "population_size": self.population_size,
            "oos_splits": splits,
            "fitness_windows": windows,
            "fitness_mode": self.fitness_mode,
            "fitness_constraints": fitness_constraints(self.base_config),
            "activity_constraints": activity_constraints(self.base_config),
            "seed_genome": self.seed_genome_path,
            "validation_best": {
                "genome_id": best_genome["id"],
                "fitness": best_fitness,
                "genome": best_genome,
            },
            "frozen_test": test_metrics,
            "lineage": lineage,
            "winner_paths": {
                "genome": str(winner_dir / "genome.json"),
                "config": str(winner_dir / "config.yaml"),
            },
            "live_log": str(self.out_dir / "live.log"),
            "assumptions": {
                "selection_on": (
                    "weighted multi-window + activity/trade-count constraints"
                    if self.fitness_mode == "multi_window"
                    else "validation entry window only (OOS discipline)"
                ),
                "forced_trades": "never — activity constraints are fitness-only",
                "frozen_test": "last_100d recap" if self.fitness_mode == "multi_window" else "touched once on final winner",
                "sim_v3": "net-dollar take-profit, min credit gate, vol floor",
            },
        }
        (run_dir / "evolution_report.json").write_text(json.dumps(result, indent=2, default=str))
        result["report_path"] = str(run_dir / "evolution_report.json")

        from swingopt.evolution.viz import export_viz_payload, write_evolution_canvas

        viz_path = export_viz_payload(result, run_dir)
        result["viz_payload_path"] = str(viz_path)
        canvas_dir = Path.home() / ".cursor/projects/Users-damonkim-nvda/canvases"
        canvas_dir.mkdir(parents=True, exist_ok=True)
        canvas_file = canvas_dir / f"evolution_{run_id}.canvas.tsx"
        write_evolution_canvas(viz_path, canvas_file)
        result["canvas_path"] = str(canvas_file)
        (run_dir / "canvas_path.txt").write_text(str(canvas_file))

        log.line("=" * 72)
        log.line("EVOLUTION COMPLETE")
        log.line(f"  winner: {best_genome['id']} fitness={best_fitness:.2f}")
        log.line(f"  config: {winner_dir / 'config.yaml'}")
        log.line(f"  report: {run_dir / 'evolution_report.json'}")
        log.line(f"  viz: {viz_path}")
        log.line(f"  canvas: {canvas_file}")
        log.line(f"  winners: {run_dir / 'winners'}")
        log.line(f"  live log: {self.out_dir / 'live.log'}")
        log.line("=" * 72)
        return result
