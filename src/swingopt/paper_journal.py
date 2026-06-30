from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from swingopt.advisory_backtest import _random_spread_position
from swingopt.agents.orchestrator import Orchestrator, load_disk_artifacts
from swingopt.backtest import SYMBOL_ALIASES, prepare_daily, profile_for
from swingopt.data.polygon_options import PolygonOptionsClient
from swingopt.pipeline import OpenPosition, execute_position_on_real_bars
from swingopt.random_mirror import sample_random_trial_config


def paper_dir(config: dict) -> Path:
    base = Path(config.get("paths", {}).get("paper_dir", "data/paper"))
    if not base.is_absolute():
        root = Path(config.get("paths", {}).get("reports_dir", "data/reports")).resolve().parent.parent
        base = root / base
    base.mkdir(parents=True, exist_ok=True)
    return base


def _state_path(config: dict) -> Path:
    return paper_dir(config) / "state.json"


def _journal_path(config: dict) -> Path:
    return paper_dir(config) / "shadow_journal.jsonl"


def _load_state(config: dict) -> dict:
    path = _state_path(config)
    if path.exists():
        return json.loads(path.read_text())
    genome_id = config.get("evolution_genome_id", "unknown")
    return {
        "genome_id": genome_id,
        "symbol": None,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "open": {"model": None, "shadows": []},
        "closed": [],
    }


def _save_state(config: dict, state: dict) -> None:
    _state_path(config).write_text(json.dumps(state, indent=2, default=str))


def _append_journal(config: dict, entry: dict) -> str:
    path = _journal_path(config)
    line = json.dumps(entry, default=str)
    with path.open("a") as f:
        f.write(line + "\n")
    return str(path)


def _position_record(pos: OpenPosition, lane: str, shadow_seed: int | None = None) -> dict:
    rec = {
        "lane": lane,
        "symbol": pos.symbol,
        "underlying": pos.underlying,
        "entry_date": pos.entry_date,
        "entry_idx": pos.entry_idx,
        "entry_spot": pos.entry_spot,
        "entry_dte": pos.entry_dte,
        "expiry": pos.expiry,
        "position": pos.position,
        "stop_loss": pos.stop_loss,
        "take_profit": pos.take_profit,
        "entry_credits": pos.entry_credits,
        "execution_config": pos.execution_config,
    }
    if shadow_seed is not None:
        rec["shadow_seed"] = shadow_seed
    return rec


def _open_position_from_record(rec: dict) -> OpenPosition:
    return OpenPosition(
        symbol=rec["symbol"],
        underlying=rec["underlying"],
        entry_date=rec["entry_date"],
        entry_idx=rec["entry_idx"],
        entry_spot=rec["entry_spot"],
        entry_dte=rec["entry_dte"],
        expiry=rec["expiry"],
        position=rec["position"],
        stop_loss=rec["stop_loss"],
        take_profit=rec["take_profit"],
        advisory=None,
        entry_credits=rec["entry_credits"],
        execution_config=rec.get("execution_config"),
    )


def _summarize_stats(closed: list[dict]) -> dict:
    if not closed:
        return {"trades": 0, "total_pnl": 0.0, "win_rate": 0.0}
    pnls = [float(t["pnl"]) for t in closed]
    wins = sum(1 for p in pnls if p > 0)
    return {
        "trades": len(closed),
        "total_pnl": round(sum(pnls), 2),
        "win_rate": round(wins / len(closed), 4),
        "mean_pnl": round(sum(pnls) / len(pnls), 2),
    }


def run_morning(
    config: dict,
    symbol: str = "SPXW",
    date: str | None = None,
    n_shadows: int = 3,
    shadow_mode: str = "structure",
    random_seed: int = 42,
) -> dict:
    """Log morning advisory and open paper positions (model + random shadows) on trade days."""
    orch = Orchestrator(config)
    report = orch.run_daily(date, symbol=symbol)
    state = _load_state(config)
    state["symbol"] = report["symbol"]
    state["genome_id"] = config.get("evolution_genome_id", state.get("genome_id"))

    entry: dict[str, Any] = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "phase": "morning",
        "date": report["date"],
        "symbol": report["symbol"],
        "trade_today": report["trade_today"],
        "regime": report.get("predicted_regime"),
        "confidence": report.get("confidence"),
        "gates": report.get("gates"),
        "indices": report.get("indices"),
        "strategy": report.get("strategy"),
        "report_path": report.get("report_path"),
    }

    opened: list[dict] = []
    if state["open"]["model"] is not None:
        entry["note"] = "Skipped new entry — model position already open"
    elif report["trade_today"] and report.get("strategy"):
        sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
        as_of = pd.Timestamp(report["date"])
        lookback = (as_of - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        end = (as_of + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        daily = prepare_daily(sym, lookback, end)
        idx = daily.index.get_loc(as_of)
        spot = float(daily.iloc[idx]["open"])
        vol = float(daily.iloc[idx].get("realized_vol", daily.iloc[idx].get("iv_proxy", 0.2)))
        prof = profile_for(symbol, spot)
        profile = {"wing_width": prof.wing_width}
        rng = random.Random(random_seed)

        model_pos = OpenPosition(
            symbol=report["symbol"],
            underlying=sym,
            entry_date=report["date"],
            entry_idx=idx,
            entry_spot=spot,
            entry_dte=report["strategy"]["entry_dte"],
            expiry=report["strategy"]["expiry"],
            position=report["strategy"],
            stop_loss=report["stop_loss"],
            take_profit=report["take_profit"],
            advisory=None,
            entry_credits={leg["side"]: leg["credit"] for leg in report["strategy"]["legs"]},
            execution_config=None,
        )
        state["open"]["model"] = _position_record(model_pos, "model")
        opened.append({"lane": "model", "strategy": report["strategy"]["strategy"]})

        shadows: list[dict] = []
        for s in range(n_shadows):
            trial_rng = random.Random(rng.randint(0, 2**31 - 1))
            if shadow_mode == "full":
                trial_cfg = sample_random_trial_config(config, trial_rng)
                trial_profile = {
                    **profile,
                    "wing_width": profile["wing_width"] * trial_cfg.get("wing_width_mult", 1.0),
                }
            else:
                trial_cfg = config
                trial_profile = profile
            position = _random_spread_position(trial_cfg, spot, vol, trial_profile, as_of, trial_rng)
            if position is None:
                continue
            from swingopt.agents.pipeline_agents import LevelsAgent

            sl, tp = LevelsAgent().compute(position, trial_cfg, spot)
            shadow_pos = OpenPosition(
                symbol=report["symbol"],
                underlying=sym,
                entry_date=report["date"],
                entry_idx=idx,
                entry_spot=spot,
                entry_dte=position["entry_dte"],
                expiry=position["expiry"],
                position=position,
                stop_loss=sl,
                take_profit=tp,
                advisory=None,
                entry_credits={leg["side"]: leg["credit"] for leg in position["legs"]},
                execution_config=trial_cfg if shadow_mode == "full" else None,
            )
            rec = _position_record(shadow_pos, f"shadow_{s + 1}", shadow_seed=trial_rng.randint(0, 2**31 - 1))
            shadows.append(rec)
            opened.append({"lane": rec["lane"], "strategy": position["strategy"]})

        state["open"]["shadows"] = shadows
        entry["opened"] = opened
        entry["shadow_mode"] = shadow_mode

    journal_path = _append_journal(config, entry)
    _save_state(config, state)
    return {
        "report": report,
        "opened": opened,
        "journal_path": journal_path,
        "state_path": str(_state_path(config)),
    }


def update_positions(
    config: dict,
    symbol: str = "SPXW",
    through_date: str | None = None,
) -> dict:
    """Mark open paper positions through `through_date` and close on exit rules."""
    state = _load_state(config)
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    through = pd.Timestamp(through_date or datetime.now()).normalize()
    lookback = (through - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
    end = (through + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    daily = prepare_daily(sym, lookback, end)
    if through not in daily.index:
        raise ValueError(f"No market data for {through.date()} ({sym})")

    polygon = PolygonOptionsClient()
    closed_today: list[dict] = []

    def _maybe_close(rec: dict | None, lane: str) -> dict | None:
        if rec is None:
            return None
        pos = _open_position_from_record(rec)
        idx = daily.index.get_loc(through)
        if idx <= pos.entry_idx:
            return rec
        through_slice = daily.iloc[: idx + 1]
        exec_cfg = pos.execution_config or config
        result = execute_position_on_real_bars(through_slice, pos, exec_cfg, polygon)
        if result["exit_reason"] == "END_OF_DATA":
            return rec
        closed = {
            **result,
            "lane": lane,
            "exit_date": through.strftime("%Y-%m-%d"),
            "symbol": pos.symbol,
            "strategy": pos.position.get("strategy"),
            "shadow_seed": rec.get("shadow_seed"),
        }
        closed_today.append(closed)
        state["closed"].append(closed)
        return None

    state["open"]["model"] = _maybe_close(state["open"].get("model"), "model")
    state["open"]["shadows"] = [
        r for r in (_maybe_close(s, s.get("lane", "shadow")) for s in state["open"].get("shadows", [])) if r
    ]

    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "phase": "eod_update",
        "date": through.strftime("%Y-%m-%d"),
        "symbol": symbol,
        "closed": closed_today,
        "stats": {
            "model": _summarize_stats([t for t in state["closed"] if t.get("lane") == "model"]),
            "shadows": _summarize_stats([t for t in state["closed"] if str(t.get("lane", "")).startswith("shadow")]),
        },
        "open_lanes": {
            "model": state["open"]["model"] is not None,
            "shadows": len(state["open"].get("shadows", [])),
        },
    }
    journal_path = _append_journal(config, entry)
    _save_state(config, state)
    return {"closed": closed_today, "stats": entry["stats"], "journal_path": journal_path}


def paper_status(config: dict) -> dict:
    state = _load_state(config)
    closed = state.get("closed", [])
    by_lane: dict[str, list] = {}
    for t in closed:
        by_lane.setdefault(t.get("lane", "unknown"), []).append(t)

    lanes = {lane: _summarize_stats(trades) for lane, trades in by_lane.items()}
    model_open = state["open"].get("model")
    return {
        "genome_id": state.get("genome_id"),
        "symbol": state.get("symbol"),
        "started_at": state.get("started_at"),
        "open_model": model_open is not None,
        "open_shadows": len(state.get("open", {}).get("shadows", [])),
        "model_entry": model_open.get("entry_date") if model_open else None,
        "lane_stats": lanes,
        "state_path": str(_state_path(config)),
        "journal_path": str(_journal_path(config)),
    }
