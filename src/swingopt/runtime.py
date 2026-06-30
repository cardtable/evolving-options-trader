from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from swingopt.calendar import events_in_window, load_calendar
from swingopt.data.market import (
    compute_atr_pct,
    compute_momentum,
    fetch_daily_bars,
    fetch_vix_daily,
    realized_vol_20d,
)
from swingopt.data.options import atm_spread_metrics, fetch_options_chain
from swingopt.indices import build_index_row
from swingopt.news.classifier import RegimeClassifier
from swingopt.simulation.engine import SimConfig, run_strategy_sim
from swingopt.strategy_table import load_strategy_table, table_to_params


class RuntimeEngine:
    def __init__(self, config: dict):
        self.config = config
        self.model_dir = Path(config["paths"]["model_dir"])
        self.classifier = RegimeClassifier.load(self.model_dir / "classifier.joblib")
        meta = json.loads((self.model_dir / "meta.json").read_text())
        self.event_weights = meta["event_weights"]
        self.norm = meta["index_normalizers"]
        self.strategy_table = load_strategy_table(self.model_dir / "strategy_table.json")

    def analyze(self, date: pd.Timestamp | None = None, symbol: str | None = None) -> dict:
        symbol = symbol or self.config["symbol"]
        date = pd.Timestamp(date or datetime.now()).normalize()
        dte_cfg = self.config["dte"]

        calendar = load_calendar(self.config["paths"]["calendar_file"])
        events = events_in_window(calendar, date, forward_days=7)

        chain = fetch_options_chain(
            symbol,
            target_dte=dte_cfg["target"],
            min_dte=dte_cfg["min"],
            max_dte=dte_cfg["max"],
        )
        spot = chain["spot"]
        selected_dte = chain.get("dte") or dte_cfg["target"]
        liq = atm_spread_metrics(chain, spot)

        lookback = (date - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        daily = fetch_daily_bars(symbol, lookback)
        daily["vix"] = fetch_vix_daily(lookback).reindex(daily.index).ffill().bfill().fillna(20.0)
        daily["atr_pct"] = compute_atr_pct(daily).bfill().fillna(0.01)
        daily["iv_proxy"] = daily["close"].pct_change().rolling(20).std() * (252**0.5) * 1.1
        daily["realized_vol"] = realized_vol_20d(daily).bfill().fillna(0.15)
        daily["momentum"] = compute_momentum(daily, self.config["indices"]["momentum_days"]).fillna(0.0)

        row = daily.iloc[-1]
        indices = build_index_row(
            events,
            self.event_weights,
            float(row["vix"]),
            float(row["atr_pct"]),
            float(row["momentum"]),
            liq["spread_pct"],
            liq["volume"],
            float(row["iv_proxy"]),
            daily["iv_proxy"],
            float(row["realized_vol"]),
            self.norm,
            self.config["indices"]["meii_decay_days"],
            self.config["indices"]["iv_rank_window"],
        )

        x = self.classifier.build_feature_vector(indices, events)
        y_hat, conf = self.classifier.predict(x)
        indices["NSLI"] = conf

        gates = self._apply_gates(indices, conf)
        if gates["action"] != "PROCEED":
            return self._report(date, symbol, indices, y_hat, conf, gates, None, spot, liq, selected_dte)

        table_entry = self.strategy_table.get(y_hat, {"strategy": "NO_TRADE"})
        if table_entry.get("strategy") == "NO_TRADE":
            gates = {"action": "NO_TRADE", "reason": f"TABLE_NO_TRADE for {y_hat}"}
            return self._report(date, symbol, indices, y_hat, conf, gates, None, spot, liq, selected_dte)

        entry_idx = len(daily) - 1
        sim_cfg = SimConfig(
            commission_per_contract=self.config["simulation"]["commission_per_contract"],
            slippage_per_leg=self.config["simulation"]["slippage_per_leg"],
            slippage_pct=self.config["simulation"].get("slippage_pct", 0.03),
            contract_multiplier=self.config["simulation"]["contract_multiplier"],
            gap_slippage_pct=self.config["simulation"]["gap_slippage_pct"],
        )
        params = table_to_params(table_entry, self.config["simulation"], dte_cfg)
        params.entry_dte = selected_dte
        sim = run_strategy_sim(table_entry["strategy"], daily, entry_idx, params, sim_cfg)

        return self._report(
            date, symbol, indices, y_hat, conf, gates, sim, spot, liq, selected_dte, params, table_entry
        )

    def _apply_gates(self, indices: dict, conf: float) -> dict:
        gates = self.config["gates"]
        if conf < gates["min_confidence"]:
            return {"action": "NO_TRADE", "reason": f"LOW_CONFIDENCE ({conf:.2f})"}
        if indices["LSI"] > gates["liquidity_threshold"]:
            return {"action": "NO_TRADE", "reason": f"LIQUIDITY_STRESS (LSI={indices['LSI']:.2f})"}
        if indices["MEII"] > gates["macro_block_threshold"]:
            return {"action": "NO_TRADE", "reason": f"HIGH_MACRO (MEII={indices['MEII']:.2f})"}
        short_premium = indices["IVRI"] < gates["min_iv_rank_for_short_premium"]
        if short_premium:
            return {"action": "NO_TRADE", "reason": f"IV_TOO_LOW (IVRI={indices['IVRI']:.2f})"}
        return {"action": "PROCEED", "reason": "OK"}

    def _report(self, date, symbol, indices, y_hat, conf, gates, sim, spot, liq, dte, params=None, table_entry=None) -> dict:
        report = {
            "date": str(date.date()),
            "symbol": symbol,
            "horizon": "swing",
            "target_dte": f"{self.config['dte']['min']}-{self.config['dte']['max']}",
            "selected_expiry_dte": dte,
            "spot": spot,
            "predicted_regime": y_hat,
            "confidence": conf,
            "indices": indices,
            "gates": gates,
            "liquidity": liq,
            "strategy": table_entry,
            "simulation": sim,
            "management_rules": {
                "profit_target": f"{self.config['simulation']['default_profit_target']:.0%} of credit",
                "stop": f"{self.config['simulation']['default_stop_mult']}x credit",
                "manage_at_dte": self.config["dte"]["manage_at"],
            },
            "params": None
            if params is None
            else {
                "strategy": params.strategy,
                "short_delta": params.short_delta,
                "wing_width": params.wing_width,
                "entry_dte": params.entry_dte,
                "manage_at_dte": params.manage_at_dte,
            },
            "disclaimer": "Research/simulation only. Not financial advice. No live trading.",
        }
        out_dir = Path(self.config["paths"]["reports_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"report_{date.strftime('%Y-%m-%d')}.json"
        out_path.write_text(json.dumps(report, indent=2, default=str))
        report["report_path"] = str(out_path)
        return report
