from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from swingopt.data.expiry import expiry_dte_on
from swingopt.data.polygon_options import PolygonOptionsClient, get_mark
from swingopt.execution_rules import (
    dollar_pnl,
    round_trip_commission,
    stop_loss_hit,
    take_profit_hit,
)
from swingopt.pricing import (
    apply_entry_slippage,
    apply_exit_slippage,
    short_strike_breached,
)


@dataclass
class OpenPosition:
    symbol: str
    underlying: str
    entry_date: str
    entry_idx: int
    entry_spot: float
    entry_dte: int
    expiry: str
    position: dict
    stop_loss: dict
    take_profit: dict
    advisory: object
    entry_credits: dict  # leg side -> credit after slippage
    execution_config: dict | None = None


def execute_position_on_real_bars(
    daily: pd.DataFrame,
    pos: OpenPosition,
    config: dict,
    polygon: PolygonOptionsClient | None = None,
) -> dict:
    """
    Walk real daily OHLC. Marks via Polygon (if key) else BS with each day's realized vol.
    Stops/take-profit on spread PnL; optional short-strike breach on real H/L.
    """
    exec_cfg = pos.execution_config or config
    sim = exec_cfg["simulation"]
    manage_dte = exec_cfg["dte"]["manage_at"]
    slip = sim.get("slippage_pct", 0.03)
    n_legs = len(pos.position["legs"])

    total_entry = sum(pos.entry_credits.values())
    expiry = pd.Timestamp(pos.expiry)
    strategy = pos.position["strategy"]

    exit_reason = "END_OF_DATA"
    exit_pnl_per_share = 0.0
    hold_days = 0
    mark_source = "black_scholes"

    for j in range(pos.entry_idx + 1, len(daily)):
        hold_days += 1
        day = daily.iloc[j]
        as_of = daily.index[j]
        dte_rem = expiry_dte_on(as_of, expiry)
        vol = float(day.get("realized_vol", day.get("iv_proxy", 0.2)))
        vol = max(vol, float(sim.get("vol_floor", 0.05)))

        leg_pnls = []
        breach = False

        for leg in pos.position["legs"]:
            side = leg["side"]
            sk, lk = leg["short_strike"], leg["long_strike"]
            ec = pos.entry_credits[side]

            if side == "put":
                check_prices = [float(day["low"]), float(day["close"])]
            else:
                check_prices = [float(day["high"]), float(day["close"])]

            worst_pnl = float("inf")
            for price in check_prices:
                mark, src = get_mark(
                    polygon, pos.underlying, expiry, sk, lk, side, as_of, price, dte_rem, vol
                )
                mark_source = src
                buy_back = apply_exit_slippage(mark, slip)
                worst_pnl = min(worst_pnl, ec - buy_back)
                if short_strike_breached(price, sk, side):
                    breach = True

            leg_pnls.append(worst_pnl)

        pnl_per_share = sum(leg_pnls) if strategy == "IRON_CONDOR" else leg_pnls[0]

        if take_profit_hit(pnl_per_share, total_entry, exec_cfg, n_legs):
            exit_pnl_per_share = pnl_per_share
            exit_reason = "TAKE_PROFIT"
            break
        if stop_loss_hit(pnl_per_share, total_entry, exec_cfg, n_legs) or breach:
            exit_pnl_per_share = pnl_per_share
            exit_reason = "STOP_LOSS" if stop_loss_hit(pnl_per_share, total_entry, exec_cfg, n_legs) else "STRIKE_BREACH"
            break
        if dte_rem <= manage_dte:
            exit_pnl_per_share = pnl_per_share
            exit_reason = "MANAGE_DTE"
            break
        exit_pnl_per_share = pnl_per_share

    dollar_pnl_val = dollar_pnl(exit_pnl_per_share, exec_cfg, n_legs)
    return {
        "pnl": float(dollar_pnl_val),
        "exit_reason": exit_reason,
        "hold_days": hold_days,
        "entry_date": pos.entry_date,
        "exit_pnl_per_share": float(exit_pnl_per_share),
        "mark_source": mark_source,
    }


class AdvisoryPipeline:
    """Runs specialist agents; only CommunicationAgent speaks to the user."""

    def __init__(self, config: dict):
        self.config = config
        from swingopt.agents.pipeline_agents import (
            CommunicationAgent,
            DataAgent,
            GateAgent,
            LevelsAgent,
            RegimeAgent,
            StrategyAgent,
        )

        self.data_agent = DataAgent()
        self.regime_agent = RegimeAgent()
        self.gate_agent = GateAgent()
        self.strategy_agent = StrategyAgent()
        self.levels_agent = LevelsAgent()
        self.comm_agent = CommunicationAgent()

    def morning_advisory(
        self,
        daily: pd.DataFrame,
        date: pd.Timestamp,
        symbol: str,
        artifacts: dict,
        profile: dict,
        open_position: OpenPosition | None = None,
    ):
        data = self.data_agent.fetch(daily, date, self.config)
        regime = self.regime_agent.analyze(data, artifacts, self.config)

        if open_position is not None:
            return self.comm_agent.compose(
                date.strftime("%Y-%m-%d"),
                symbol,
                trade_today=False,
                gate_reason="",
                regime=regime,
                position=open_position.position,
                stop_loss=open_position.stop_loss,
                take_profit=open_position.take_profit,
                hold_existing=True,
            )

        trade_ok, reason = self.gate_agent.should_trade(regime, self.config)
        if not trade_ok:
            return self.comm_agent.compose(
                date.strftime("%Y-%m-%d"), symbol, False, reason, regime, None, None, None
            )

        spot = data["spot_open"]
        position = self.strategy_agent.select(
            regime["regime"],
            artifacts["strategy_table"],
            spot,
            data["realized_vol"],
            profile,
            self.config,
            as_of=date,
        )
        if position is None:
            return self.comm_agent.compose(
                date.strftime("%Y-%m-%d"),
                symbol,
                False,
                f"No strategy for regime {regime['regime']}",
                regime,
                None,
                None,
                None,
            )

        position["entry_spot"] = spot
        sl, tp = self.levels_agent.compute(position, self.config, spot)
        return self.comm_agent.compose(
            date.strftime("%Y-%m-%d"), symbol, True, reason, regime, position, sl, tp
        )
