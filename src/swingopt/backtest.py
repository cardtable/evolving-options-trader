from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from swingopt.calendar import events_in_window, fit_event_weights, generate_sample_calendar, load_calendar
from swingopt.data.market import (
    compute_atr_pct,
    compute_momentum,
    estimate_iv_proxy,
    fetch_daily_bars,
    fetch_vix_daily,
    realized_vol_20d,
)
from swingopt.indices import build_index_row, fit_index_normalizers
from swingopt.labels import label_history
from swingopt.news.classifier import RegimeClassifier
from swingopt.simulation.engine import SimConfig, run_strategy_sim
from swingopt.strategy_table import build_strategy_table, table_to_params

FALLBACK_STRATEGY = {
    "RANGE": "IRON_CONDOR",
    "TREND_UP": "PUT_CREDIT_SPREAD",
    "TREND_DOWN": "CALL_CREDIT_SPREAD",
    "IV_CRUSH": "PUT_CREDIT_SPREAD",
    "VOL_SPIKE": "IRON_CONDOR",
}

SYMBOL_ALIASES = {
    "SPXW": "^SPX",
    "SPX": "^SPX",
}


@dataclass
class SymbolProfile:
    display_name: str
    wing_width: float
    spread_pct: float


def profile_for(symbol: str, spot: float) -> SymbolProfile:
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    if sym == "^SPX":
        return SymbolProfile("SPXW", wing_width=max(25.0, spot * 0.004), spread_pct=0.04)
    return SymbolProfile(symbol.upper(), wing_width=max(5.0, spot * 0.025), spread_pct=0.07)


@dataclass
class TrainArtifacts:
    classifier: RegimeClassifier
    event_weights: dict[str, float]
    norm: dict[str, float]
    strategy_table: dict
    daily: pd.DataFrame


def prepare_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
    daily = fetch_daily_bars(sym, start, end)
    if daily.empty:
        raise RuntimeError(f"No daily data for {sym}")

    vix = fetch_vix_daily(start, end)
    daily["vix"] = vix.reindex(daily.index).ffill().bfill().fillna(20.0)
    daily["atr_pct"] = compute_atr_pct(daily).bfill().fillna(0.01)
    daily["iv_proxy"] = estimate_iv_proxy(daily)
    daily["realized_vol"] = realized_vol_20d(daily).bfill().fillna(0.15)
    daily["momentum"] = compute_momentum(daily, 5).fillna(0.0)
    daily["tsti"] = daily["vix"] / daily["realized_vol"].clip(0.05)
    return daily


def train_on_slice(daily: pd.DataFrame, config: dict, profile: SymbolProfile) -> TrainArtifacts:
    cal_path = Path(config["paths"]["calendar_file"])
    calendar = load_calendar(cal_path) if cal_path.exists() else pd.DataFrame()
    if calendar.empty:
        start = daily.index[0].strftime("%Y-%m-%d")
        end = daily.index[-1].strftime("%Y-%m-%d")
        generate_sample_calendar(start, end).to_csv(cal_path, index=False)
        calendar = load_calendar(cal_path)

    labels = label_history(daily, config["label_thresholds"])
    if labels.empty:
        raise RuntimeError("Insufficient history for labels")

    fwd_days = config["label_thresholds"]["forward_days"]
    sigma_by_date = {}
    for i in range(len(daily)):
        if i + fwd_days < len(daily):
            w = daily.iloc[i + 1 : i + 1 + fwd_days]
            sigma_by_date[daily.index[i].strftime("%Y-%m-%d")] = float(
                w["close"].pct_change().dropna().std()
            )

    event_weights = fit_event_weights(calendar, pd.Series(sigma_by_date))
    norm = fit_index_normalizers(
        pd.DataFrame(
            {
                "vix": daily["vix"],
                "atr_pct": daily["atr_pct"],
                "abs_momentum": daily["momentum"].abs(),
                "spread_pct": profile.spread_pct,
                "log_volume": np.log(daily["volume"].clip(1)),
                "tsti": daily["tsti"],
            }
        )
    )

    classifier = RegimeClassifier()

    X_rows, y, label_dates = [], [], list(labels.index)
    for d in label_dates:
        dt = pd.Timestamp(d)
        if dt not in daily.index:
            continue
        row = daily.loc[dt]
        events = events_in_window(calendar, dt, forward_days=7)
        idx = build_index_row(
            events,
            event_weights,
            float(row["vix"]),
            float(row["atr_pct"]),
            float(row["momentum"]),
            profile.spread_pct,
            float(row["volume"]),
            float(row["iv_proxy"]),
            daily.loc[:dt, "iv_proxy"],
            float(row["realized_vol"]),
            norm,
            config["indices"]["meii_decay_days"],
            config["indices"]["iv_rank_window"],
        )
        x = classifier.build_feature_vector(idx, events)
        X_rows.append(x)
        y.append(labels.loc[d])

    X = np.nan_to_num(np.vstack(X_rows), nan=0.0)
    train_n = max(int(len(y) * config["training"]["train_frac"]), 50)
    train_n = min(train_n, len(y) - 10)
    classifier.fit(X[:train_n], y[:train_n])

    date_to_idx = {daily.index[i].strftime("%Y-%m-%d"): i for i in range(len(daily))}
    regime_entries: dict[str, list[int]] = {}
    for d in label_dates[:train_n]:
        idx = date_to_idx.get(d)
        if idx is not None:
            regime_entries.setdefault(labels.loc[d], []).append(idx)

    # Override wing width in candidates via custom table build — patch strategy_table candidates
    table = build_strategy_table(
        regime_entries,
        daily,
        config["simulation"],
        config["dte"],
        config["training"]["utility_lambda_std"],
        config["training"]["utility_mu_max_dd"],
    )
    for regime in table:
        if table[regime].get("strategy") != "NO_TRADE":
            table[regime]["wing_width"] = profile.wing_width

    return TrainArtifacts(classifier, event_weights, norm, table, daily)


def apply_gates(indices: dict, conf: float, gates: dict) -> tuple[bool, str]:
    if conf < gates["min_confidence"]:
        return False, f"LOW_CONFIDENCE ({conf:.2f})"
    if indices["LSI"] > gates["liquidity_threshold"]:
        return False, f"LIQUIDITY ({indices['LSI']:.2f})"
    if indices["MEII"] > gates["macro_block_threshold"]:
        return False, f"HIGH_MACRO ({indices['MEII']:.2f})"
    if indices["IVRI"] < gates["min_iv_rank_for_short_premium"]:
        return False, f"IV_LOW ({indices['IVRI']:.2f})"
    return True, "OK"


def compute_stats(trades: list[dict]) -> dict:
    executed = [t for t in trades if t.get("entered")]
    skipped = [t for t in trades if not t.get("entered")]
    pnls = [t["pnl"] for t in executed]

    if not pnls:
        skip_reasons: dict[str, int] = {}
        for t in skipped:
            r = t.get("skip_reason", "UNKNOWN")
            skip_reasons[r] = skip_reasons.get(r, 0) + 1
        return {
            "n_days": len(trades),
            "n_traded": 0,
            "n_skipped": len(skipped),
            "total_pnl": 0.0,
            "win_rate": 0.0,
            "expectancy": 0.0,
            "sharpe_per_trade": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "skip_reasons": skip_reasons,
        }

    arr = np.array(pnls)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    win_rate = len(wins) / len(arr)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(np.abs(losses.mean())) if len(losses) else 0.0
    expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss

    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.max(peak - cum)) if len(cum) else 0.0

    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(np.abs(losses.sum())) if len(losses) else 1e-9
    sharpe = float(arr.mean() / arr.std(ddof=0)) if arr.std(ddof=0) > 0 else 0.0

    skip_reasons: dict[str, int] = {}
    for t in skipped:
        r = t.get("skip_reason", "UNKNOWN")
        skip_reasons[r] = skip_reasons.get(r, 0) + 1

    exit_reasons: dict[str, int] = {}
    for t in executed:
        r = t.get("exit_reason", "UNKNOWN")
        exit_reasons[r] = exit_reasons.get(r, 0) + 1

    n_fallback = sum(1 for t in executed if t.get("fallback"))
    n_gate_override = sum(1 for t in executed if t.get("gate_override"))
    regime_pnl: dict[str, list[float]] = {}
    for t in executed:
        regime_pnl.setdefault(t.get("regime", "?"), []).append(t["pnl"])

    return {
        "n_days": len(trades),
        "n_traded": len(executed),
        "n_skipped": len(skipped),
        "n_fallback_trades": n_fallback,
        "n_gate_overrides": n_gate_override,
        "total_pnl": float(arr.sum()),
        "mean_pnl": float(arr.mean()),
        "median_pnl": float(np.median(arr)),
        "std_pnl": float(arr.std(ddof=0)),
        "win_rate": float(win_rate),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": float(expectancy),
        "sharpe_per_trade": sharpe,
        "max_drawdown": max_dd,
        "profit_factor": gross_profit / gross_loss,
        "avg_hold_days": float(np.mean([t.get("hold_days", 0) for t in executed])),
        "skip_reasons": skip_reasons,
        "exit_reasons": exit_reasons,
        "pnl_by_regime": {str(k): float(np.mean(v)) for k, v in regime_pnl.items()},
    }


class Backtester:
    def __init__(self, config: dict):
        self.config = config

    def run(
        self,
        symbols: list[str],
        n_days: int = 100,
        warmup_calendar_days: int = 500,
        trade_every_day: bool = True,
    ) -> dict:
        end = pd.Timestamp.today().normalize()
        start = (end - pd.Timedelta(days=warmup_calendar_days)).strftime("%Y-%m-%d")
        end_str = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        results: dict = {"symbols": {}, "assumptions": {
            "horizon_dte": f"{self.config['dte']['min']}-{self.config['dte']['max']}",
            "entry_dte": self.config["simulation"]["entry_dte"],
            "profit_target": self.config["simulation"]["default_profit_target"],
            "stop_mult": self.config["simulation"]["default_stop_mult"],
            "pricing": "heuristic (no historical option chains)",
            "spxw_note": "SPXW simulated via ^SPX daily bars",
            "features": "market indices + macro calendar only (no news)",
            "trade_every_day": trade_every_day,
        }}

        for symbol in symbols:
            sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)
            daily = prepare_daily(sym, start, end_str)
            if len(daily) < n_days + 60:
                raise RuntimeError(f"Not enough bars for {sym}: got {len(daily)}")

            # Train on everything before the backtest window
            backtest_dates = daily.index[-n_days:]
            train_end_idx = daily.index.get_loc(backtest_dates[0]) - 1
            train_daily = daily.iloc[: train_end_idx + 1].copy()

            spot = float(train_daily["close"].iloc[-1])
            profile = profile_for(symbol, spot)
            artifacts = train_on_slice(train_daily, self.config, profile)

            cal = load_calendar(self.config["paths"]["calendar_file"])
            gates = self.config["gates"]
            sim_cfg = SimConfig(
                commission_per_contract=self.config["simulation"]["commission_per_contract"],
                slippage_per_leg=self.config["simulation"]["slippage_per_leg"],
                contract_multiplier=self.config["simulation"]["contract_multiplier"],
                gap_slippage_pct=self.config["simulation"]["gap_slippage_pct"],
            )

            trades: list[dict] = []

            for bt_date in backtest_dates:
                entry_idx = daily.index.get_loc(bt_date)
                if entry_idx + 5 >= len(daily):
                    continue

                hist = daily.iloc[: entry_idx + 1]
                row = hist.iloc[-1]
                events = events_in_window(cal, bt_date, forward_days=7)

                indices = build_index_row(
                    events,
                    artifacts.event_weights,
                    float(row["vix"]),
                    float(row["atr_pct"]),
                    float(row["momentum"]),
                    profile.spread_pct,
                    float(row["volume"]),
                    float(row["iv_proxy"]),
                    hist["iv_proxy"],
                    float(row["realized_vol"]),
                    artifacts.norm,
                    self.config["indices"]["meii_decay_days"],
                    self.config["indices"]["iv_rank_window"],
                )

                x = artifacts.classifier.build_feature_vector(indices, events)
                regime, conf = artifacts.classifier.predict(x)
                ok, gate_reason = apply_gates(indices, conf, gates)

                trade: dict = {
                    "date": bt_date.strftime("%Y-%m-%d"),
                    "regime": regime,
                    "confidence": conf,
                    "indices": {k: round(v, 4) for k, v in indices.items()},
                    "entered": False,
                    "pnl": 0.0,
                    "gate_passed": ok,
                }

                strategy_name = None
                gate_blocked = not ok

                if ok:
                    entry = artifacts.strategy_table.get(regime, {"strategy": "NO_TRADE"})
                    if entry.get("strategy") != "NO_TRADE":
                        strategy_name = entry["strategy"]
                    elif trade_every_day:
                        strategy_name = FALLBACK_STRATEGY.get(regime, "IRON_CONDOR")
                        trade["fallback"] = True
                    else:
                        trade["skip_reason"] = f"TABLE_NO_TRADE ({regime})"
                elif trade_every_day:
                    strategy_name = FALLBACK_STRATEGY.get(regime, "IRON_CONDOR")
                    trade["fallback"] = True
                    trade["gate_override"] = gate_reason
                else:
                    trade["skip_reason"] = gate_reason

                if strategy_name is None:
                    trades.append(trade)
                    continue

                entry = {
                    "strategy": strategy_name,
                    "short_delta": 0.20,
                    "wing_width": profile.wing_width,
                }
                params = table_to_params(entry, self.config["simulation"], self.config["dte"])
                sim = run_strategy_sim(strategy_name, daily, entry_idx, params, sim_cfg)

                trade.update({
                    "entered": sim.get("entered", False),
                    "strategy": strategy_name,
                    "pnl": sim.get("pnl", 0.0),
                    "exit_reason": sim.get("exit_reason"),
                    "hold_days": sim.get("hold_days", 0),
                    "entry_credit": sim.get("entry_credit"),
                    "max_loss": sim.get("max_loss"),
                })
                trades.append(trade)

            stats = compute_stats(trades)
            results["symbols"][profile.display_name] = {
                "underlying": sym,
                "stats": stats,
                "trades": trades,
            }

        out_dir = Path(self.config["paths"]["reports_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"backtest_{n_days}d_{pd.Timestamp.today().strftime('%Y%m%d')}.json"

        # Slim trades for JSON (drop full indices on each row for readability in summary)
        slim = json.loads(json.dumps(results, default=str))
        for sym_data in slim["symbols"].values():
            for t in sym_data.get("trades", []):
                t.pop("indices", None)
        out_path.write_text(json.dumps(slim, indent=2))
        results["report_path"] = str(out_path)
        return results
