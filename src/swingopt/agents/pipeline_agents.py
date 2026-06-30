from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from swingopt.calendar import events_in_window, load_calendar
from swingopt.data.market import compute_atr_pct, compute_momentum, realized_vol_20d
from swingopt.indices import build_index_row
from swingopt.data.expiry import listed_expiry_near
from swingopt.pricing import (
    apply_entry_slippage,
    strike_for_delta,
    vertical_credit,
)
from swingopt.execution_rules import credit_gate_ok
from swingopt.strategy_table import DEFAULT_CANDIDATES, table_to_params


REGIME_DEFAULT_STRATEGY = {k: v[0]["strategy"] for k, v in DEFAULT_CANDIDATES.items()}


@dataclass
class UserAdvisory:
    """Exactly what the user sees from the communication agent."""
    date: str
    symbol: str
    trade_today: bool
    summary: str
    hold_existing: bool
    position: dict[str, Any] | None
    stop_loss: dict[str, Any] | None
    take_profit: dict[str, Any] | None
    regime: str | None = None
    confidence: float | None = None
    gate_reason: str | None = None
    indices: dict[str, float] = field(default_factory=dict)


class DataAgent:
    """Fetches real market data available as of market open on `date`."""

    def fetch(self, daily: pd.DataFrame, date: pd.Timestamp, config: dict) -> dict:
        hist = daily.loc[:date]
        if hist.empty:
            raise ValueError(f"No data for {date}")
        row = hist.iloc[-1]
        return {
            "date": date,
            "spot_open": float(row["open"]),
            "spot_close_prev": float(hist["close"].iloc[-1]),
            "volume": float(row.get("volume", 0)),
            "vix": float(row["vix"]),
            "atr_pct": float(row["atr_pct"]),
            "momentum": float(row["momentum"]),
            "iv_proxy": float(row["iv_proxy"]),
            "realized_vol": float(row["realized_vol"]),
            "iv_history": hist["iv_proxy"],
            "events": events_in_window(load_calendar(config["paths"]["calendar_file"]), date, 7),
        }


class RegimeAgent:
    def analyze(self, data: dict, artifacts: dict, config: dict) -> dict:
        indices = build_index_row(
            data["events"],
            artifacts["event_weights"],
            data["vix"],
            data["atr_pct"],
            data["momentum"],
            artifacts.get("spread_pct", 0.06),
            data["volume"],
            data["iv_proxy"],
            data["iv_history"],
            data["realized_vol"],
            artifacts["norm"],
            config["indices"]["meii_decay_days"],
            config["indices"]["iv_rank_window"],
        )
        x = artifacts["classifier"].build_feature_vector(indices, data["events"])
        regime, conf = artifacts["classifier"].predict(x)
        return {"regime": regime, "confidence": conf, "indices": indices}


class GateAgent:
    """Determines if user should trade today (strict rules)."""

    def should_trade(self, regime: dict, config: dict) -> tuple[bool, str]:
        gates = config["gates"]
        idx = regime["indices"]
        conf = regime["confidence"]

        if conf < gates["min_confidence"]:
            return False, f"Confidence {conf:.0%} below minimum {gates['min_confidence']:.0%}"
        if not config.get("backtest_skip_lsi_gate"):
            if idx["LSI"] > gates["liquidity_threshold"]:
                return False, f"Liquidity stress index {idx['LSI']:.2f} too high"
        if idx["MEII"] > gates["macro_block_threshold"]:
            return False, f"Macro intensity {idx['MEII']:.2f} too high — event risk"
        if idx["IVRI"] < gates["min_iv_rank_for_short_premium"]:
            return False, f"IV rank {idx['IVRI']:.0%} too low for short premium"
        return True, "All gates passed"


class StrategyAgent:
    """Selects position structure from trained strategy table."""

    def select(
        self,
        regime: str,
        strategy_table: dict,
        spot: float,
        vol: float,
        profile: dict,
        config: dict,
        as_of: pd.Timestamp | None = None,
    ) -> dict | None:
        entry = strategy_table.get(regime, {"strategy": "NO_TRADE"})
        strategy = entry.get("strategy", "NO_TRADE")
        override = config.get("strategy_map", {}).get(regime, "AUTO")
        if override and override != "AUTO":
            strategy = override
        elif strategy == "NO_TRADE":
            strategy = REGIME_DEFAULT_STRATEGY.get(regime, "NO_TRADE")
        if strategy == "NO_TRADE":
            return None

        dte_cfg = config["dte"]
        as_of = pd.Timestamp(as_of or pd.Timestamp.today())
        expiry, entry_dte = listed_expiry_near(
            as_of, dte_cfg["target"], dte_cfg["min"], dte_cfg["max"]
        )
        wing = profile["wing_width"] * config.get("wing_width_mult", 1.0)
        short_delta = entry.get("short_delta", config["position"].get("short_delta", 0.20))
        slip = config["simulation"].get("slippage_pct", 0.03)
        vol = max(vol, float(config["simulation"].get("vol_floor", 0.05)))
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
        n_legs = len(legs)
        if not credit_gate_ok(total_credit, config, n_legs):
            return None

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
            "pricing": "black_scholes_realized_vol",
        }


class LevelsAgent:
    """Stop loss and take profit from config rules applied to real position."""

    def compute(self, position: dict, config: dict, spot: float) -> tuple[dict, dict]:
        mult = config["simulation"]["contract_multiplier"]
        credit = position["total_credit_per_share"]
        pt_pct = config["simulation"]["default_profit_target"]
        stop_mult = config["simulation"]["default_stop_mult"]

        tp_per_share = credit * pt_pct
        stop_per_share = credit * stop_mult

        tp_dollars = tp_per_share * mult
        stop_dollars = stop_per_share * mult

        underlying_alerts = []
        for leg in position["legs"]:
            underlying_alerts.append({
                "leg": leg["side"],
                "short_strike": leg["short_strike"],
                "note": f"If {leg['side']} side: underlying breaches {leg['short_strike']}",
            })

        stop_loss = {
            "spread_value_stop": round(credit + stop_per_share, 4),
            "max_loss_dollars_per_contract": round(stop_dollars, 2),
            "rule": f"Exit when spread loss reaches {stop_mult}x credit (${stop_dollars:.2f}/contract)",
            "underlying_alerts": underlying_alerts,
        }
        take_profit = {
            "spread_value_target": round(credit - tp_per_share, 4),
            "profit_dollars_per_contract": round(tp_dollars, 2),
            "rule": f"Exit at {pt_pct:.0%} of max profit (${tp_dollars:.2f}/contract)",
            "manage_at_dte": config["dte"]["manage_at"],
        }
        return stop_loss, take_profit


class CommunicationAgent:
    """Only agent that formats user-facing output. No trading logic."""

    def compose(
        self,
        date: str,
        symbol: str,
        trade_today: bool,
        gate_reason: str,
        regime: dict,
        position: dict | None,
        stop_loss: dict | None,
        take_profit: dict | None,
        hold_existing: bool = False,
    ) -> UserAdvisory:
        if hold_existing:
            summary = (
                f"Hold existing position. Monitor stop (${stop_loss['max_loss_dollars_per_contract']:.2f}) "
                f"and target (${take_profit['profit_dollars_per_contract']:.2f})."
            )
        elif not trade_today:
            summary = f"No new trade today. {gate_reason}"
        else:
            pos = position or {}
            summary = (
                f"Trade today: {pos.get('strategy')} on {symbol} at ~${pos.get('entry_spot', 0):.2f}. "
                f"Expiry {pos.get('expiry')} ({pos.get('entry_dte')} DTE). "
                f"Credit ~${pos.get('total_credit_per_share', 0):.2f}/share. "
                f"Stop ${stop_loss['max_loss_dollars_per_contract']:.2f} / "
                f"Target ${take_profit['profit_dollars_per_contract']:.2f} per contract."
            )

        return UserAdvisory(
            date=date,
            symbol=symbol,
            trade_today=trade_today and not hold_existing,
            summary=summary,
            hold_existing=hold_existing,
            position=position,
            stop_loss=stop_loss,
            take_profit=take_profit,
            regime=regime.get("regime"),
            confidence=regime.get("confidence"),
            gate_reason=gate_reason if not trade_today else None,
            indices={k: round(v, 4) for k, v in regime.get("indices", {}).items()},
        )

    def format_message(self, adv: UserAdvisory) -> str:
        lines = [
            f"=== Advisory {adv.date} | {adv.symbol} ===",
            f"1. Trade today? {'YES' if adv.trade_today else 'NO'}"
            + (" (hold existing)" if adv.hold_existing else ""),
            f"   {adv.summary}",
        ]
        if adv.position and (adv.trade_today or adv.hold_existing):
            lines.append(f"2. Position: {adv.position['strategy']}")
            for leg in adv.position["legs"]:
                lines.append(
                    f"   {leg['side'].upper()}: short ${leg['short_strike']} / long ${leg['long_strike']} "
                    f"(credit ${leg['credit']:.2f})"
                )
            lines.append(f"3. Stop loss: {adv.stop_loss['rule']}")
            lines.append(f"   Underlying alerts: {adv.stop_loss['underlying_alerts']}")
            lines.append(f"4. Take profit: {adv.take_profit['rule']}")
            if adv.regime:
                lines.append(f"   Regime: {adv.regime} ({adv.confidence:.0%} confidence)")
        elif not adv.trade_today:
            lines.append(f"2. Position: None")
            lines.append(f"3. Reason: {adv.gate_reason or 'No setup'}")
        lines.append("--- Research only. Not financial advice. ---")
        return "\n".join(lines)
