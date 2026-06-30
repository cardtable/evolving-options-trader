from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor

from swingopt.evolution.fitness import evaluate_genome, evaluate_genome_multi_window

_CTX: dict = {}


def default_workers(population_size: int) -> int:
    cpus = os.cpu_count() or 4
    return max(1, min(population_size, cpus))


def _init_worker(ctx: dict) -> None:
    global _CTX
    _CTX = ctx


def _eval_genome_worker(payload: dict) -> dict:
    genome = copy.deepcopy(payload["genome"])
    genome["generation"] = payload["generation"]
    ctx = _CTX
    if ctx["fitness_mode"] == "multi_window":
        metrics = evaluate_genome_multi_window(
            genome,
            ctx["base_config"],
            ctx["symbols"][0],
            ctx["n_days"],
            ctx["windows"],
            ctx["cache"],
        )
    else:
        splits = ctx["splits"]
        metrics = evaluate_genome(
            genome,
            ctx["base_config"],
            ctx["symbols"],
            ctx["n_days"],
            splits["val_entry_start"],
            splits["val_entry_end"],
            ctx["cache"],
        )
    return {
        "gi": payload["gi"],
        "genome": genome,
        "metrics": metrics,
    }


def evaluate_population_parallel(
    population: list[dict],
    generation: int,
    ctx: dict,
    workers: int,
) -> list[tuple[float, dict, dict]]:
    payloads = [
        {"gi": gi, "generation": generation, "genome": g}
        for gi, g in enumerate(population, start=1)
    ]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(ctx,),
    ) as pool:
        results = list(pool.map(_eval_genome_worker, payloads))
    results.sort(key=lambda r: r["gi"])
    return [(r["metrics"]["fitness"], r["genome"], r["metrics"]) for r in results]
