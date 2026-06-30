from __future__ import annotations

import math

from scipy.stats import norm


def _d1d2(S: float, K: float, T: float, r: float, sigma: float) -> tuple[float, float]:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0, 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def bs_option_price(
    spot: float,
    strike: float,
    t_years: float,
    vol: float,
    option_type: str,
    rate: float = 0.05,
) -> float:
    if t_years <= 0:
        if option_type == "put":
            return max(strike - spot, 0.0)
        return max(spot - strike, 0.0)
    d1, d2 = _d1d2(spot, strike, t_years, rate, vol)
    if option_type == "put":
        return strike * math.exp(-rate * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)
    return spot * norm.cdf(d1) - strike * math.exp(-rate * t_years) * norm.cdf(d2)


def bs_delta(spot: float, strike: float, dte: int, vol: float, option_type: str, rate: float = 0.05) -> float:
    t = max(dte, 1) / 365.0
    if t <= 0 or vol <= 0:
        return 0.0
    d1, _ = _d1d2(spot, strike, t, rate, vol)
    if option_type == "put":
        return float(norm.cdf(d1) - 1.0)
    return float(norm.cdf(d1))


def strike_for_delta(
    spot: float,
    target_delta: float,
    dte: int,
    vol: float,
    option_type: str,
    wing_width: float,
) -> tuple[float, float]:
    """Solve short strike for |delta| ≈ target_delta; long strike = wing away."""
    target = -abs(target_delta) if option_type == "put" else abs(target_delta)
    lo, hi = (spot * 0.5, spot * 0.99) if option_type == "put" else (spot * 1.01, spot * 1.5)

    for _ in range(60):
        mid = (lo + hi) / 2
        d = bs_delta(spot, mid, dte, vol, option_type)
        if option_type == "put":
            if d > target:
                lo = mid
            else:
                hi = mid
        else:
            if d < target:
                lo = mid
            else:
                hi = mid

    short_k = round((lo + hi) / 2, 2)
    long_k = round(short_k - wing_width if option_type == "put" else short_k + wing_width, 2)
    return short_k, long_k


def vertical_spread_mark(
    spot: float,
    short_strike: float,
    long_strike: float,
    dte: int,
    vol: float,
    option_type: str,
) -> float:
    """BS mark-to-close for short vertical (same model as entry)."""
    t = max(dte, 0) / 365.0
    short_p = bs_option_price(spot, short_strike, t, vol, option_type)
    long_p = bs_option_price(spot, long_strike, t, vol, option_type)
    width = abs(short_strike - long_strike)
    return float(max(min(short_p - long_p, width), 0.0))


def vertical_credit(
    spot: float,
    short_strike: float,
    long_strike: float,
    dte: int,
    vol: float,
    option_type: str,
) -> float:
    return vertical_spread_mark(spot, short_strike, long_strike, dte, vol, option_type)


def apply_entry_slippage(credit: float, slippage_pct: float) -> float:
    """Sell spread at bid: receive less than mid."""
    return max(credit * (1.0 - slippage_pct), 0.01)


def apply_exit_slippage(mark: float, slippage_pct: float) -> float:
    """Buy to close at ask: pay more than mid."""
    return mark * (1.0 + slippage_pct)


def spread_intrinsic(spot: float, short_k: float, long_k: float, option_type: str) -> float:
    if option_type == "put":
        return max(max(short_k - spot, 0) - max(long_k - spot, 0), 0.0)
    return max(max(spot - short_k, 0) - max(spot - long_k, 0), 0.0)


def short_strike_breached(spot: float, short_k: float, option_type: str) -> bool:
    if option_type == "put":
        return spot <= short_k
    return spot >= short_k


# Deprecated linear decay — do not use for PnL
def spread_mark_legacy(*args, **kwargs) -> float:
    raise NotImplementedError("Use vertical_spread_mark() with BS + real vol")
