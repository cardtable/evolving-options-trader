from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from swingopt.advisory_backtest import UserSimulationBacktest
from swingopt.backtest import SYMBOL_ALIASES, prepare_daily, profile_for
from swingopt.news.classifier import RegimeClassifier
from swingopt.pipeline import AdvisoryPipeline
from swingopt.strategy_table import load_strategy_table
from swingopt.training import Trainer


def load_disk_artifacts(config: dict) -> dict:
    model_dir = Path(config["paths"]["model_dir"])
    clf_path = model_dir / "classifier.joblib"
    if not clf_path.exists():
        raise FileNotFoundError(f"No trained model at {clf_path}. Run: swingopt train")
    meta = json.loads((model_dir / "meta.json").read_text())
    return {
        "classifier": RegimeClassifier.load(clf_path),
        "event_weights": meta["event_weights"],
        "norm": meta["index_normalizers"],
        "strategy_table": load_strategy_table(model_dir / "strategy_table.json"),
        "spread_pct": 0.06,
    }


class Orchestrator:
    def __init__(self, config: dict):
        self.config = config
        self.pipeline = AdvisoryPipeline(config)

    def train(self, start: str = "2020-01-01", end: str | None = None) -> dict:
        return Trainer(self.config).run(start, end)

    def run_daily(self, date=None, symbol: str | None = None) -> dict:
        """Live advisory via CommunicationAgent (same path as simulation)."""
        symbol = symbol or self.config["symbol"]
        date = pd.Timestamp(date or datetime.now()).normalize()
        sym = SYMBOL_ALIASES.get(symbol.upper(), symbol)

        lookback = (date - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        end = (date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        daily = prepare_daily(sym, lookback, end)
        if date not in daily.index:
            raise ValueError(f"No market data for {date.date()} ({sym})")

        spot = float(daily.loc[:date]["close"].iloc[-1])
        prof = profile_for(symbol, spot)
        art = load_disk_artifacts(self.config)
        art["spread_pct"] = prof.spread_pct
        profile = {"wing_width": prof.wing_width}

        adv = self.pipeline.morning_advisory(daily, date, prof.display_name, art, profile, None)
        msg = self.pipeline.comm_agent.format_message(adv)

        report = {
            "date": str(date.date()),
            "symbol": prof.display_name,
            "underlying": sym,
            "horizon": "swing",
            "target_dte": f"{self.config['dte']['min']}-{self.config['dte']['max']}",
            "spot": float(daily.loc[date]["open"]),
            "predicted_regime": adv.regime,
            "confidence": adv.confidence,
            "indices": adv.indices,
            "trade_today": adv.trade_today,
            "gates": {
                "action": "PROCEED" if adv.trade_today else "NO_TRADE",
                "reason": adv.gate_reason or ("All gates passed" if adv.trade_today else "No trade"),
            },
            "strategy": adv.position,
            "stop_loss": adv.stop_loss,
            "take_profit": adv.take_profit,
            "management_rules": {
                "profit_target": f"{self.config['simulation']['default_profit_target']:.0%} of credit",
                "stop": f"{self.config['simulation']['default_stop_mult']}x credit",
                "manage_at_dte": self.config["dte"]["manage_at"],
            },
            "recommendation": msg,
            "disclaimer": "Research/simulation only. Not financial advice. No live trading.",
        }

        out_dir = Path(self.config["paths"]["reports_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"report_{prof.display_name}_{date.strftime('%Y-%m-%d')}.json"
        out_path.write_text(json.dumps(report, indent=2, default=str))
        report["report_path"] = str(out_path)
        return report

    def simulate_user(self, symbols: list[str], days: int = 100) -> dict:
        wf = self.config.get("backtest", {}).get("walk_forward_retrain_days", 25)
        return UserSimulationBacktest(self.config).run(symbols, n_days=days, walk_forward_retrain_days=wf)
