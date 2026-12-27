"""Backtest performance metrics with explicit, documented definitions."""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _equity_series(equity: Any) -> pd.Series:
    """Coerce Series/DataFrame to a sorted positive equity Series."""
    if isinstance(equity, pd.Series):
        s = equity.copy()
    elif isinstance(equity, pd.DataFrame):
        cols = {str(c).lower(): c for c in equity.columns}
        cap_col = next((cols[k] for k in ("capital", "equity", "nav", "value") if k in cols), None)
        if cap_col is None:
            raise ValueError("equity DataFrame needs one of columns: capital/equity/nav/value")
        date_col = next((cols[k] for k in ("date", "trade_date", "datetime") if k in cols), None)
        if date_col is not None:
            idx = pd.to_datetime(equity[date_col], errors="coerce")
            s = pd.Series(pd.to_numeric(equity[cap_col], errors="coerce").to_numpy(), index=idx)
        else:
            s = pd.Series(pd.to_numeric(equity[cap_col], errors="coerce").to_numpy())
    else:
        raise TypeError("equity must be a pandas Series or DataFrame")
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[~np.isinf(s.to_numpy(dtype=float))]
    if isinstance(s.index, pd.DatetimeIndex):
        s = s[~s.index.isna()]
        s = s.sort_index()
        s = s[~s.index.duplicated(keep="last")]
    if len(s) < 2:
        raise ValueError("equity series needs at least 2 observations")
    if (s <= 0).any():
        raise ValueError("equity values must be positive")
    return s.astype(float)


def _returns(s: pd.Series) -> pd.Series:
    r = s.pct_change().dropna()
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    return r


def performance_metrics(
    equity: Any,
    benchmark: Any = None,
    *,
    risk_free_rate: float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> Dict[str, Any]:
    """Compute core performance statistics.

    Definitions:

    * annual_return: CAGR using the number of daily returns;
    * annual_vol: sample std (ddof=1) of daily returns * sqrt(trading_days);
    * Sharpe: (mean daily return - daily risk-free) / std * sqrt(trading_days);
    * Sortino: excess mean divided by downside deviation where downside
      deviation = sqrt(mean(min(excess_return, 0)^2));
    * max_drawdown: negative peak-to-trough ratio (e.g. -0.25 means -25%);
    * Calmar: annual_return / abs(max_drawdown);
    * VaR95 / CVaR95: 5th percentile and mean of returns at or below it;
    * profit_factor: sum(positive returns) / abs(sum(negative returns));
    * benchmark stats use aligned dates when both indices are DatetimeIndex,
      otherwise positional alignment over the overlapping tail.

    Undefined ratios are returned as ``None`` so the result is JSON-safe.
    """
    s = _equity_series(equity)
    r = _returns(s)
    n = len(r)
    n_days = len(s)
    if n == 0:
        raise ValueError("not enough observations to compute returns")
    rf_daily = float(risk_free_rate) / float(trading_days)
    excess = r - rf_daily
    total_return = float(s.iloc[-1] / s.iloc[0] - 1.0)
    annual_return = float((1.0 + total_return) ** (trading_days / n) - 1.0) if total_return > -1 else -1.0
    std = float(r.std(ddof=1)) if n > 1 else float("nan")
    if np.isfinite(std) and std < 1e-14:
        std = 0.0
    ann_vol = std * math.sqrt(trading_days) if np.isfinite(std) else float("nan")
    sharpe = float(excess.mean() / std * math.sqrt(trading_days)) if np.isfinite(std) and std > 0 else None
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = float(excess.mean() / downside_dev * math.sqrt(trading_days)) if downside_dev > 0 else None
    cap = s.to_numpy(dtype=float)
    peak = np.maximum.accumulate(cap)
    dd = cap / peak - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0
    calmar = float(annual_return / abs(max_dd)) if max_dd < 0 else None
    var95 = float(np.percentile(r.to_numpy(dtype=float), 5))
    tail = r.to_numpy(dtype=float)
    tail = tail[tail <= var95]
    cvar95 = float(tail.mean()) if len(tail) else var95
    pos = r[r > 0]
    neg = r[r < 0]
    profit_factor = float(pos.sum() / abs(neg.sum())) if len(neg) and neg.sum() < 0 else None
    skew = float(r.skew()) if n >= 3 else None
    if skew is not None and not np.isfinite(skew):
        skew = None
    out: Dict[str, Any] = {
        "n_days": int(n_days),
        "n_returns": int(n),
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_vol": float(ann_vol) if np.isfinite(ann_vol) else None,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "var_95": var95,
        "cvar_95": cvar95,
        "win_rate": float((r > 0).mean()),
        "profit_factor": profit_factor,
        "best_day": float(r.max()),
        "worst_day": float(r.min()),
        "skew": skew,
        "risk_free_rate": float(risk_free_rate),
        "trading_days": int(trading_days),
    }
    if benchmark is not None:
        b = _equity_series(benchmark)
        br = _returns(b)
        if isinstance(r.index, pd.DatetimeIndex) and isinstance(br.index, pd.DatetimeIndex):
            aligned = pd.concat([r.rename("s"), br.rename("b")], axis=1, join="inner").dropna()
        else:
            k = min(len(r), len(br))
            aligned = pd.DataFrame({
                "s": r.iloc[-k:].to_numpy(),
                "b": br.iloc[-k:].to_numpy(),
            })
        if len(aligned) >= 2:
            rs = aligned["s"].to_numpy(dtype=float)
            rb = aligned["b"].to_numpy(dtype=float)
            var_b = float(np.var(rb, ddof=1))
            beta = float(np.cov(rs, rb, ddof=1)[0, 1] / var_b) if var_b > 0 else None
            excess_b = rb - rf_daily
            alpha_annual = (
                float((rs.mean() - rf_daily - beta * excess_b.mean()) * trading_days)
                if beta is not None else None
            )
            active = rs - rb
            active_std = float(np.std(active, ddof=1)) if len(active) > 1 else float("nan")
            te = active_std * math.sqrt(trading_days) if np.isfinite(active_std) else None
            ir = float(active.mean() / active_std * math.sqrt(trading_days)) if np.isfinite(active_std) and active_std > 0 else None
            out.update({
                "benchmark_n_returns": int(len(aligned)),
                "beta": beta,
                "alpha_annual": alpha_annual,
                "tracking_error": float(te) if te is not None else None,
                "information_ratio": ir,
                "correlation": float(np.corrcoef(rs, rb)[0, 1]) if len(rs) > 1 else None,
            })
        else:
            out.update({
                "benchmark_n_returns": int(len(aligned)),
                "beta": None,
                "alpha_annual": None,
                "tracking_error": None,
                "information_ratio": None,
                "correlation": None,
            })
    return out


def monthly_returns_table(equity: Any) -> pd.DataFrame:
    """Year x month table of monthly returns in percent.

    Requires a DatetimeIndex Series (or a DataFrame with a ``Date`` column).
    The first partial month is omitted because there is no prior month-end.
    """
    s = _equity_series(equity)
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError("monthly_returns_table requires a DatetimeIndex or Date column")
    try:
        monthly = s.resample("ME").last().pct_change().dropna() * 100.0
    except ValueError:  # pandas < 2.2 uses 'M'
        monthly = s.resample("M").last().pct_change().dropna() * 100.0
    if monthly.empty:
        return pd.DataFrame()
    frame = monthly.to_frame("return")
    frame["Year"] = frame.index.year
    frame["Month"] = frame.index.month
    return frame.pivot(index="Year", columns="Month", values="return").round(4)
