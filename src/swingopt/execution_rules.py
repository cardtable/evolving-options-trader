from __future__ import annotations

"""Shared exit thresholds: net-dollar PnL after commission."""


def round_trip_commission(config: dict, n_legs: int) -> float:
    sim = config["simulation"]
    return sim["commission_per_contract"] * n_legs * 2


def min_credit_per_share(config: dict, n_legs: int) -> float:
    """Minimum entry credit ($/share) so round-trip commission is coverable."""
    sim = config["simulation"]
    mult = sim["contract_multiplier"]
    floor = sim.get("min_credit_per_contract_dollars")
    if floor is None:
        floor = round_trip_commission(config, n_legs) * 1.5
    return floor / mult


def credit_gate_ok(total_credit_per_share: float, config: dict, n_legs: int) -> bool:
    return total_credit_per_share >= min_credit_per_share(config, n_legs)


def dollar_pnl(pnl_per_share: float, config: dict, n_legs: int) -> float:
    return pnl_per_share * config["simulation"]["contract_multiplier"] - round_trip_commission(config, n_legs)


def take_profit_hit(
    pnl_per_share: float,
    total_entry_credit: float,
    config: dict,
    n_legs: int,
) -> bool:
    """Net-positive dollar PnL AND at least profit_target fraction of max credit."""
    sim = config["simulation"]
    mult = sim["contract_multiplier"]
    pt = sim["default_profit_target"]
    net = dollar_pnl(pnl_per_share, config, n_legs)
    target = total_entry_credit * pt * mult
    return net > 0 and net >= target


def stop_loss_hit(
    pnl_per_share: float,
    total_entry_credit: float,
    config: dict,
    n_legs: int,
) -> bool:
    sim = config["simulation"]
    stop_mult = sim["default_stop_mult"]
    net = dollar_pnl(pnl_per_share, config, n_legs)
    stop_dollars = -(total_entry_credit * stop_mult * sim["contract_multiplier"])
    return net <= stop_dollars
