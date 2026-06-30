import numpy as np
import pandas as pd

from swingopt.execution_rules import credit_gate_ok, dollar_pnl, take_profit_hit
from swingopt.indices import logistic_squash
from swingopt.pricing import apply_entry_slippage, strike_for_delta, vertical_credit, vertical_spread_mark
from swingopt.simulation.engine import SimConfig, StrategyParams, simulate_on_daily


def test_logistic_squash():
    assert 0.4 < logistic_squash(0) < 0.6


def test_strike_for_delta_put():
    sk, lk = strike_for_delta(100.0, 0.20, 30, 0.25, "put", 5.0)
    assert sk < 100 and lk < sk


def test_net_take_profit_requires_positive_dollars():
    cfg = {
        "simulation": {
            "contract_multiplier": 100,
            "commission_per_contract": 0.65,
            "default_profit_target": 0.50,
            "default_stop_mult": 2.0,
        }
    }
    # Tiny credit: 50% target gross < commission -> not a TP
    assert not take_profit_hit(0.009, 0.02, cfg, 1)
    # Meaningful credit
    assert take_profit_hit(1.1, 2.0, cfg, 1)


def test_credit_gate():
    cfg = {"simulation": {"contract_multiplier": 100, "commission_per_contract": 0.65, "min_credit_per_contract_dollars": 2.0}}
    assert not credit_gate_ok(0.01, cfg, 1)
    assert credit_gate_ok(0.05, cfg, 1)


def test_sim_hold_more_than_one_day():
    idx = pd.date_range("2024-01-02", periods=40, freq="B")
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 40))
    daily = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1e7,
            "iv_proxy": 0.2,
            "realized_vol": 0.2,
        },
        index=idx,
    )
    params = StrategyParams(strategy="PUT_CREDIT_SPREAD", entry_dte=30, wing_width=5.0)
    cfg = SimConfig()
    res = simulate_on_daily(daily, 5, params, cfg, "PUT_CREDIT_SPREAD")
    assert res["entered"]
    assert res["hold_days"] >= 1
