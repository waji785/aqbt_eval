"""Transaction-cost, turnover and illustrative capacity sensitivity helpers.

All functions are pure and operate on returns/turnover arrays. No local data
paths, broker APIs or calibration files are assumed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def compound_return(returns: Sequence[float]) -> float:
    """Compounded return: prod(1 + r) - 1."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    return float(np.prod(1.0 + r) - 1.0)


def _as_pair(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    if len(x) != len(y):
        raise ValueError("strategy_returns and benchmark_returns must have equal length")
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _turnover_array(turnover: Any, n: int) -> np.ndarray:
    t = np.asarray(turnover, dtype=float)
    if t.ndim == 0:
        t = np.full(n, float(t))
    if t.ndim != 1 or len(t) != n:
        raise ValueError("turnover must be scalar or have the same length as returns")
    if not np.all(np.isfinite(t)):
        raise ValueError("turnover contains non-finite values")
    if np.any(t < 0):
        raise ValueError("turnover must be non-negative")
    return t


def cost_sensitivity(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    turnover: Any,
    costs: Sequence[float],
) -> List[Dict[str, float]]:
    """Net excess return across a grid of round-trip costs.

    ``turnover`` is the per-period one-way replaced fraction (e.g. 1.0 means
    a full portfolio turnover); each unit pays ``cost`` of round-trip cost.
    """
    raw_s = np.asarray(strategy_returns, dtype=float)
    raw_b = np.asarray(benchmark_returns, dtype=float)
    r, b = _as_pair(raw_s, raw_b)
    mask = np.isfinite(raw_s) & np.isfinite(raw_b)
    t = _turnover_array(turnover, len(raw_s))[mask]
    if len(r) == 0:
        raise ValueError("no overlapping finite returns")
    bm_cum = compound_return(b)
    gross_cum = compound_return(r)
    out: List[Dict[str, float]] = []
    for c in costs:
        c = float(c)
        if c < 0:
            raise ValueError("costs must be non-negative")
        net = r - t * c
        net_cum = compound_return(net)
        out.append({
            "round_trip_cost": c,
            "gross_excess": float(gross_cum - bm_cum),
            "net_strategy": float(net_cum),
            "net_excess": float(net_cum - bm_cum),
            "cost_drag": float(gross_cum - net_cum),
            "mean_period_cost": float(np.mean(t) * c) if len(t) else 0.0,
        })
    return out


def breakeven_cost(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    turnover: Any,
    *,
    lo: float = 0.0,
    hi: float = 0.05,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> Optional[float]:
    """Round-trip cost at which compounded net excess becomes zero.

    Returns None when even a zero-cost strategy does not beat the benchmark.
    """
    raw_s = np.asarray(strategy_returns, dtype=float)
    raw_b = np.asarray(benchmark_returns, dtype=float)
    r, b = _as_pair(raw_s, raw_b)
    mask = np.isfinite(raw_s) & np.isfinite(raw_b)
    t = _turnover_array(turnover, len(raw_s))[mask]
    if len(r) == 0 or np.mean(t) <= 0:
        return None
    bm_cum = compound_return(b)
    f = lambda c: compound_return(r - t * c) - bm_cum
    if f(lo) <= 0:
        return None
    high = float(hi)
    for _ in range(30):
        if f(high) <= 0:
            break
        high *= 2.0
    else:
        return None
    low = float(lo)
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        if f(mid) > 0:
            low = mid
        else:
            high = mid
        if high - low <= tol:
            break
    return float(0.5 * (low + high))


def turnover_summary(turnover: Sequence[float], *, periods_per_year: int = 12,
                     trading_days: int = 252) -> Dict[str, float]:
    """Summary statistics for per-period one-way turnover."""
    t = np.asarray(turnover, dtype=float)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("turnover must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("turnover must be finite and non-negative")
    mean = float(t.mean())
    return {
        "n_periods": int(len(t)),
        "mean": mean,
        "median": float(np.median(t)),
        "p25": float(np.percentile(t, 25)),
        "p75": float(np.percentile(t, 75)),
        "max": float(t.max()),
        "annualized_one_way": mean * float(periods_per_year),
        "annualized_round_trip": mean * float(periods_per_year) * 2.0,
    }


def estimate_round_trip_cost_bps(
    daily_vol: Any,
    adv: Any,
    trade_value: Any,
    *,
    half_spread_bps: float = 5.0,
    impact_coeff: float = 0.3,
) -> Any:
    """Illustrative square-root market-impact round-trip cost in bps.

    Model (per side)::

        cost_side_bps = half_spread_bps + impact_coeff * daily_vol * sqrt(participation) * 10000
        round_trip_bps = 2 * cost_side_bps
        participation = trade_value / adv

    This is a transparent, non-calibrated illustration; not a broker model.
    """
    if half_spread_bps < 0 or impact_coeff < 0:
        raise ValueError("half_spread_bps and impact_coeff must be non-negative")
    scalar = all(np.isscalar(x) for x in (daily_vol, adv, trade_value))
    dv = np.asarray(daily_vol, dtype=float)
    a = np.asarray(adv, dtype=float)
    tv = np.asarray(trade_value, dtype=float)
    dv, a, tv = np.broadcast_arrays(dv, a, tv)
    if np.any(a <= 0):
        raise ValueError("adv must be positive")
    if np.any(tv < 0) or np.any(dv < 0):
        raise ValueError("trade_value and daily_vol must be non-negative")
    participation = tv / a
    side = float(half_spread_bps) + float(impact_coeff) * dv * np.sqrt(participation) * 10000.0
    out = 2.0 * side
    return float(out) if scalar else out


def capacity_for_cost(
    daily_vol: Any,
    adv: Any,
    target_round_trip_bps: float,
    *,
    half_spread_bps: float = 5.0,
    impact_coeff: float = 0.3,
) -> Any:
    """Trade value at which modelled round-trip cost equals the target (bps).

    Returns 0 when the target is below the fixed spread floor. When
    ``impact_coeff * daily_vol == 0`` and target > floor, capacity is infinite.
    """
    if target_round_trip_bps < 0:
        raise ValueError("target_round_trip_bps must be non-negative")
    if half_spread_bps < 0 or impact_coeff < 0:
        raise ValueError("half_spread_bps and impact_coeff must be non-negative")
    scalar = all(np.isscalar(x) for x in (daily_vol, adv))
    dv = np.asarray(daily_vol, dtype=float)
    a = np.asarray(adv, dtype=float)
    dv, a = np.broadcast_arrays(dv, a)
    if np.any(a <= 0) or np.any(dv < 0):
        raise ValueError("adv must be positive and daily_vol non-negative")
    budget_side = float(target_round_trip_bps) / 2.0 - float(half_spread_bps)
    if budget_side <= 0:
        out = np.zeros_like(dv, dtype=float)
    else:
        scale = float(impact_coeff) * dv * 10000.0
        with np.errstate(divide="ignore", invalid="ignore"):
            participation = np.where(scale > 0, (budget_side / scale) ** 2, np.inf)
        out = participation * a
    return float(out) if scalar else out


def capacity_report(
    daily_vol: Sequence[float],
    adv: Sequence[float],
    *,
    target_round_trip_bps: float = 100.0,
    reference_trade_value: float = 10_000_000.0,
    half_spread_bps: float = 5.0,
    impact_coeff: float = 0.3,
) -> Dict[str, Any]:
    """Summarize illustrative costs at a reference trade and target cost capacity."""
    dv = np.asarray(daily_vol, dtype=float)
    a = np.asarray(adv, dtype=float)
    if dv.shape != a.shape or dv.ndim != 1:
        raise ValueError("daily_vol and adv must be equal-length 1-D arrays")
    mask = np.isfinite(dv) & np.isfinite(a) & (a > 0) & (dv >= 0)
    dv, a = dv[mask], a[mask]
    if len(dv) == 0:
        raise ValueError("no valid observations")
    costs = estimate_round_trip_cost_bps(
        dv, a, reference_trade_value,
        half_spread_bps=half_spread_bps, impact_coeff=impact_coeff,
    )
    cap = capacity_for_cost(
        dv, a, target_round_trip_bps,
        half_spread_bps=half_spread_bps, impact_coeff=impact_coeff,
    )
    return {
        "n_assets": int(len(dv)),
        "assumptions": {
            "model": "square-root impact (illustrative, not calibrated)",
            "half_spread_bps": float(half_spread_bps),
            "impact_coeff": float(impact_coeff),
            "reference_trade_value": float(reference_trade_value),
            "target_round_trip_bps": float(target_round_trip_bps),
        },
        "cost_at_reference_trade_bps": {
            "p25": float(np.percentile(costs, 25)),
            "p50": float(np.percentile(costs, 50)),
            "p75": float(np.percentile(costs, 75)),
            "max": float(np.max(costs)),
        },
        "capacity_by_target_cost": {
            "p25": float(np.percentile(cap, 25)),
            "p50": float(np.percentile(cap, 50)),
            "p75": float(np.percentile(cap, 75)),
        },
    }
