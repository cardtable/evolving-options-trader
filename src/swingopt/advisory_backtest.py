from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from swingopt.agents.pipeline_agents import CommunicationAgent, LevelsAgent
from swingopt.backtest import SYMBOL_ALIASES, prepare_daily, profile_for, train_on_slice
from swingopt.calendar import load_calendar
from swingopt.data.calendar_feed import fetch_forex_factory_calendar, merge_calendar
from swingopt.data.expiry import listed_expiry_near
from swingopt.data.polygon_options import PolygonOptionsClient
from swingopt.random_mirror import sample_random_trial_config
from swingopt.execution_rules import credit_gate_ok
from swingopt.pipeline import AdvisoryPipeline, OpenPosition, execute_position_on_real_bars
from swingopt.pricing import apply_entry_slippage, strike_for_delta, vertical_credit

_RANDOM_STRATEGIES = ("PUT_CREDIT_SPREAD", "CALL_CREDIT_SPREAD", "IRON_CONDOR")


def _random_spread_position(
    config: dict,
    spot: float,
    vol: float,
    profile: dict,
    as_of: pd.Timestamp,
    rng: random.Random,
    max_tries: int = 12,
) -> dict | None:
    """Random structure (strategy, delta, wing) with same DTE/slippage/credit gates as model."""
    dte_cfg = config["dte"]
    slip = config["simulation"].get("slippage_pct", 0.03)
    vol = max(vol, float(config["simulation"].get("vol_floor", 0.05)))
    expiry, entry_dte = listed_expiry_near(
        pd.Timestamp(as_of), dte_cfg["target"], dte_cfg["min"], dte_cfg["max"]
    )

    for _ in range(max_tries):
        strategy = rng.choice(_RANDOM_STRATEGIES)
        short_delta = rng.uniform(0.12, 0.32)
        wing = profile["wing_width"] * rng.uniform(0.65, 1.45)
        legs: list[dict] = []

        if strategy in ("PUT_CREDIT_SPREAD", "IRON_CONDOR"):
            sk, lk = strike_for_delta(spot, short_delta, entry_dte, vol, "put", wing)
            mid = vertical_credit(spot, sk, lk, entry_dte, vol, "put")
            credit = apply_entry_slippage(mid, slip)
            legs.append({"side": "put", "short_strike": sk, "long_strike": lk, "credit": credit, "credit_mid": mid})

        if strategy in ("CALL_CREDIT_SPREAD", "IRON_CONDOR"):
            sk, lk = strike_for_delta(spot, short_delta, entry_dte, vol, "call", wing)
            mid = vertical_credit(spot, sk, lk, entry_dte, vol, "call")
            credit = apply_entry_slippage(mid, slip)
            legs.append({"side": "call", "short_strike": sk, "long_strike": lk, "credit": credit, "credit_mid": mid})

        total_credit = sum(l["credit"] for l in legs)
        if not credit_gate_ok(total_credit, config, len(legs)):
            continue

        width = wing
        max_loss = (width - legs[0]["credit"]) if len(legs) == 1 else (2 * width - total_credit)
        return {
            "strategy": strategy,
            "entry_dte": entry_dte,
            "expiry": expiry.strftime("%Y-%m-%d"),
            "manage_at_dte": config["dte"]["manage_at"],
            "legs": legs,
            "total_credit_per_share": round(total_credit, 4),
            "max_loss_per_share": round(max_loss, 4),
            "short_delta_target": short_delta,
            "wing_width": wing,
            "pricing": "black_scholes_realized_vol_random_mirror",
        }
    return None


def _exec_config_for_position(config: dict, pos: OpenPosition | None) -> dict:
    if pos is not None and pos.execution_config is not None:
        return pos.execution_config
    return config


def evaluate_simulation(
    config: dict,
    symbol: str,
    n_days: int,
    daily: pd.DataFrame | None = None,
    entry_start: str | None = None,
    entry_end: str | None = None,
    warmup_days: int = 500,
    mirror_random: bool = False,
    mirror_random_full: bool = False,
    random_seed: int = 42,
) -> dict:
    """Lite backtest: closed trades + daily deployed-day activity (fitness only, never forces entries)."""
    cfg = {**config, "backtest_skip_lsi_gate": True}
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    end = pd.Timestamp.today().normalize()
    calendar_lookback = max(warmup_days, int(n_days * 1.45) + 150)
    start = end - pd.Timedelta(days=calendar_lookback)
    end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    if daily is None:
        daily = prepare_daily(sym, start.strftime("%Y-%m-%d"), end_str)
    dates = list(daily.index[-n_days:])

    prof = profile_for(symbol, float(daily["close"].iloc[-40]))
    profile = {"wing_width": prof.wing_width}
    pipeline = AdvisoryPipeline(cfg)
    polygon = PolygonOptionsClient()
    levels = LevelsAgent()
    rng = random.Random(random_seed)
    wf = cfg.get("backtest", {}).get("walk_forward_retrain_days", 25)

    art = None
    last_retrain = None
    open_pos: OpenPosition | None = None
    closed: list[dict] = []
    activity: list[dict] = []

    for i, bt_date in enumerate(dates):
        idx = daily.index.get_loc(bt_date)
        hist = daily.iloc[: idx + 1]

        if art is None or last_retrain is None or (i - last_retrain) >= wf:
            train_hist = hist.iloc[:idx].copy()
            if len(train_hist) < 80:
                continue
            artifacts = train_on_slice(train_hist, cfg, prof)
            art = {
                "classifier": artifacts.classifier,
                "event_weights": artifacts.event_weights,
                "norm": artifacts.norm,
                "strategy_table": artifacts.strategy_table,
                "spread_pct": prof.spread_pct,
            }
            last_retrain = i

        if open_pos is not None and idx > open_pos.entry_idx:
            through = daily.iloc[:idx]
            exec_cfg = _exec_config_for_position(cfg, open_pos)
            check = execute_position_on_real_bars(through, open_pos, exec_cfg, polygon)
            if check["exit_reason"] != "END_OF_DATA":
                closed.append({
                    **check,
                    "exit_date": daily.index[idx - 1].strftime("%Y-%m-%d"),
                    "symbol": prof.display_name,
                })
                open_pos = None

        adv = pipeline.morning_advisory(hist, bt_date, prof.display_name, art, profile, open_pos)

        in_window = True
        if entry_start or entry_end:
            d = bt_date.strftime("%Y-%m-%d")
            if entry_start and d < entry_start:
                in_window = False
            if entry_end and d > entry_end:
                in_window = False

        if open_pos is None and in_window and adv.trade_today:
            spot = float(daily.iloc[idx]["open"])
            vol = float(daily.iloc[idx].get("realized_vol", daily.iloc[idx].get("iv_proxy", 0.2)))
            if mirror_random:
                trial_cfg = sample_random_trial_config(cfg, rng) if mirror_random_full else cfg
                trial_profile = {
                    **profile,
                    "wing_width": profile["wing_width"] * trial_cfg.get("wing_width_mult", 1.0),
                }
                position = _random_spread_position(trial_cfg, spot, vol, trial_profile, bt_date, rng)
                if position is None:
                    continue
                stop_loss, take_profit = levels.compute(position, trial_cfg, spot)
                trade_cfg = trial_cfg if mirror_random_full else None
            elif adv.position:
                trade_cfg = None
                position = adv.position
                stop_loss, take_profit = adv.stop_loss, adv.take_profit
            else:
                continue

            credits = {leg["side"]: leg["credit"] for leg in position["legs"]}
            open_pos = OpenPosition(
                symbol=prof.display_name,
                underlying=sym,
                entry_date=bt_date.strftime("%Y-%m-%d"),
                entry_idx=idx,
                entry_spot=spot,
                entry_dte=position["entry_dte"],
                expiry=position["expiry"],
                position=position,
                stop_loss=stop_loss,
                take_profit=take_profit,
                advisory=adv,
                entry_credits=credits,
                execution_config=trade_cfg,
            )

        activity.append({
            "date": bt_date.strftime("%Y-%m-%d"),
            "deployed": open_pos is not None,
        })

    if open_pos is not None:
        exec_cfg = _exec_config_for_position(cfg, open_pos)
        final = execute_position_on_real_bars(daily, open_pos, exec_cfg, polygon)
        entry_d = open_pos.entry_date
        keep = True
        if entry_start and entry_d < entry_start:
            keep = False
        if entry_end and entry_d > entry_end:
            keep = False
        if keep:
            closed.append({**final, "exit_date": daily.index[-1].strftime("%Y-%m-%d"), "symbol": prof.display_name})

    return {"trades": closed, "activity": activity}


def run_model_vs_random(
    config: dict,
    symbol: str,
    n_days: int = 1260,
    random_seed: int = 42,
) -> dict:
    """Model vs random-mirror on identical entry days (when model signals trade)."""
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    end = pd.Timestamp.today().normalize()
    calendar_lookback = max(500, int(n_days * 1.45) + 150)
    start = end - pd.Timedelta(days=calendar_lookback)
    end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    _refresh_calendar(config, start, end)
    daily = prepare_daily(sym, start.strftime("%Y-%m-%d"), end_str)

    model = evaluate_simulation(config, symbol, n_days=n_days, daily=daily)
    random_m = evaluate_simulation(
        config, symbol, n_days=n_days, daily=daily, mirror_random=True, random_seed=random_seed
    )
    model_stats = _enhanced_stats(model["trades"], [])
    random_stats = _enhanced_stats(random_m["trades"], [])
    model_stats["label"] = "model"
    random_stats["label"] = "random_mirror"

    delta_pnl = model_stats.get("total_pnl", 0) - random_stats.get("total_pnl", 0)
    beats_random = delta_pnl > 0

    result = {
        "mode": "model_vs_random_mirror",
        "symbol": symbol,
        "n_days": n_days,
        "random_seed": random_seed,
        "description": (
            "Random mirror enters on the same days the model signals trade_today, "
            "with random strategy/delta/wing; same stops, DTE, slippage, 1 contract."
        ),
        "model": model_stats,
        "random_mirror": random_stats,
        "comparison": {
            "model_minus_random_pnl": delta_pnl,
            "model_beats_random": beats_random,
            "model_win_rate": model_stats.get("win_rate", 0),
            "random_win_rate": random_stats.get("win_rate", 0),
            "shared_entry_logic": "model trade_today gate",
        },
        "model_trades": model["trades"],
        "random_trades": random_m["trades"],
    }

    out = Path(config["paths"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"model_vs_random_{symbol}_{n_days}d_{pd.Timestamp.today().strftime('%Y%m%d')}.json"
    path.write_text(json.dumps({**result, "model_trades": model["trades"], "random_trades": random_m["trades"]}, indent=2, default=str))
    result["report_path"] = str(path)
    return result


def _enhanced_stats(trades: list[dict], advisories: list[dict]) -> dict:
    pnls = [t["pnl"] for t in trades if "pnl" in t]
    n_adv = len(advisories)
    n_signals = sum(1 for a in advisories if a.get("trade_today"))
    holds = [t.get("hold_days", 0) for t in trades if "pnl" in t]

    base = {
        "advisory_days": n_adv,
        "trade_signals": n_signals,
        "no_trade_days": n_adv - n_signals,
        "trades_closed": len(pnls),
        "avg_hold_days": float(np.mean(holds)) if holds else 0.0,
        "median_hold_days": float(np.median(holds)) if holds else 0.0,
        "sanity": {
            "suspicious_if_win_rate_above": 0.85,
            "suspicious_if_avg_hold_below": 3.0,
        },
    }

    if not pnls:
        return {**base, "total_pnl": 0.0, "win_rate": 0.0, "expectancy": 0.0}

    arr = np.array(pnls)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    wr = len(wins) / len(arr)
    cum = np.cumsum(arr)

    mark_sources = _count(trades, "mark_source")

    return {
        **base,
        "total_pnl": float(arr.sum()),
        "mean_pnl": float(arr.mean()),
        "median_pnl": float(np.median(arr)),
        "win_rate": float(wr),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(np.abs(losses.mean())) if len(losses) else 0.0,
        "expectancy": float(wr * (wins.mean() if len(wins) else 0) - (1 - wr) * (np.abs(losses.mean()) if len(losses) else 0)),
        "max_drawdown": float(np.max(np.maximum.accumulate(cum) - cum)),
        "profit_factor": float(wins.sum() / max(np.abs(losses.sum()), 1e-9)),
        "exit_reasons": _count(trades, "exit_reason"),
        "mark_sources": mark_sources,
        "flags": {
            "win_rate_suspicious": wr > 0.85,
            "hold_time_suspicious": base["avg_hold_days"] < 3.0,
        },
    }


def _count(rows: list, key: str) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        if key in r:
            out[r[key]] = out.get(r[key], 0) + 1
    return out


def _refresh_calendar(config: dict, start: pd.Timestamp, end: pd.Timestamp) -> None:
    path = Path(config["paths"]["calendar_file"])
    existing = load_calendar(path) if path.exists() else pd.DataFrame()
    fetched = fetch_forex_factory_calendar(start, end)
    merged = merge_calendar(existing, fetched)
    if not merged.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(path, index=False)


class UserSimulationBacktest:
    def __init__(self, config: dict):
        cfg = {**config}
        cfg["backtest_skip_lsi_gate"] = True  # no historical option spreads; documented
        self.config = cfg
        self.pipeline = AdvisoryPipeline(cfg)
        self.comm = CommunicationAgent()
        self.polygon = PolygonOptionsClient()

    def run(
        self,
        symbols: list[str],
        n_days: int = 100,
        warmup_days: int = 500,
        walk_forward_retrain_days: int = 25,
    ) -> dict:
        end = pd.Timestamp.today().normalize()
        calendar_lookback = max(warmup_days, int(n_days * 1.45) + 150)
        start = end - pd.Timedelta(days=calendar_lookback)
        end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        _refresh_calendar(self.config, start, end)

        result = {
            "mode": "user_morning_advisory_v2",
            "data_source": "yfinance real daily OHLCV + VIX",
            "pricing": {
                "default": "black_scholes_realized_vol entry_and_exit",
                "polygon_if_key": self.polygon.available,
            },
            "assumptions": {
                "one_position_at_a_time": True,
                "entry_at": "real day open",
                "strikes": "delta-based from BS",
                "expiry": "listed Friday near target DTE",
                "slippage": self.config["simulation"].get("slippage_pct"),
                "strict_gates": True,
                "lsi_gate_skipped": "no historical bid/ask — documented",
                "walk_forward_retrain_days": walk_forward_retrain_days,
            },
            "symbols": {},
        }

        for symbol in symbols:
            sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
            daily = prepare_daily(sym, start.strftime("%Y-%m-%d"), end_str)
            dates = list(daily.index[-n_days:])

            prof = profile_for(symbol, float(daily["close"].iloc[-40]))
            profile = {"wing_width": prof.wing_width}
            art = None
            last_retrain = None

            open_pos: OpenPosition | None = None
            advisories: list[dict] = []
            closed: list[dict] = []

            for i, bt_date in enumerate(dates):
                idx = daily.index.get_loc(bt_date)
                hist = daily.iloc[: idx + 1]

                if art is None or last_retrain is None or (i - last_retrain) >= walk_forward_retrain_days:
                    train_hist = hist.iloc[:idx].copy()
                    if len(train_hist) < 80:
                        continue
                    artifacts = train_on_slice(train_hist, self.config, prof)
                    art = {
                        "classifier": artifacts.classifier,
                        "event_weights": artifacts.event_weights,
                        "norm": artifacts.norm,
                        "strategy_table": artifacts.strategy_table,
                        "spread_pct": prof.spread_pct,
                    }
                    last_retrain = i

                if open_pos is not None and idx > open_pos.entry_idx:
                    through = daily.iloc[:idx]
                    check = execute_position_on_real_bars(through, open_pos, self.config, self.polygon)
                    if check["exit_reason"] != "END_OF_DATA":
                        closed.append({**check, "exit_date": daily.index[idx - 1].strftime("%Y-%m-%d"), "symbol": prof.display_name})
                        open_pos = None

                adv = self.pipeline.morning_advisory(hist, bt_date, prof.display_name, art, profile, open_pos)
                advisories.append({
                    "date": adv.date,
                    "trade_today": adv.trade_today,
                    "hold_existing": adv.hold_existing,
                    "summary": adv.summary,
                    "regime": adv.regime,
                    "confidence": adv.confidence,
                    "gate_reason": adv.gate_reason,
                    "position": adv.position,
                    "stop_loss": adv.stop_loss,
                    "take_profit": adv.take_profit,
                    "user_message": self.comm.format_message(adv),
                })

                if open_pos is None and adv.trade_today and adv.position:
                    credits = {leg["side"]: leg["credit"] for leg in adv.position["legs"]}
                    open_pos = OpenPosition(
                        symbol=prof.display_name,
                        underlying=sym,
                        entry_date=bt_date.strftime("%Y-%m-%d"),
                        entry_idx=idx,
                        entry_spot=float(daily.iloc[idx]["open"]),
                        entry_dte=adv.position["entry_dte"],
                        expiry=adv.position["expiry"],
                        position=adv.position,
                        stop_loss=adv.stop_loss,
                        take_profit=adv.take_profit,
                        advisory=adv,
                        entry_credits=credits,
                    )

            if open_pos is not None:
                final = execute_position_on_real_bars(daily, open_pos, self.config, self.polygon)
                closed.append({**final, "exit_date": daily.index[-1].strftime("%Y-%m-%d"), "symbol": prof.display_name})

            result["symbols"][prof.display_name] = {
                "underlying": sym,
                "stats": _enhanced_stats(closed, advisories),
                "advisories": advisories,
                "closed_trades": closed,
            }

        out = Path(self.config["paths"]["reports_dir"])
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"user_sim_v2_{n_days}d_{pd.Timestamp.today().strftime('%Y%m%d')}.json"
        path.write_text(json.dumps(result, indent=2, default=str))
        result["report_path"] = str(path)
        return result
