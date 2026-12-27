"""Statistical evaluation of backtest equity curves.

The central question is not "which window had the highest Sharpe?" but
"is the difference between two strategies distinguishable from noise?".
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Two-sided 95% t critical values for small degrees of freedom.
_T975_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _normal_two_sided_p(t: float) -> float:
    if t is None or not np.isfinite(t):
        return float("nan")
    return float(math.erfc(abs(float(t)) / math.sqrt(2.0)))


def t_critical(alpha: float = 0.05, df: int = 7) -> float:
    """Two-sided t critical value.

    Uses an exact table for alpha=0.05 and df <= 30; for other values uses a
    normal approximation (documented as approximate).
    """
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    if df <= 0:
        return float("nan")
    if abs(alpha - 0.05) < 1e-12:
        if df in _T975_TABLE:
            return _T975_TABLE[df]
        if df > 30:
            return 1.96 + 2.4 / max(df, 1)
    from statistics import NormalDist

    return float(NormalDist().inv_cdf(1.0 - alpha / 2.0))


def _as_equity_frame(equity: Any) -> Tuple[pd.DataFrame, int]:
    """Normalize Series/DataFrame equity input into window/date/capital.

    Returns (frame, duplicates_dropped). Duplicate (window, date) rows keep
    the last row, matching the convention that the close-of-day equity after
    rebalance cost is the final observation for that date.
    """
    if isinstance(equity, pd.Series):
        s = equity.copy()
        s.index = pd.to_datetime(s.index) if isinstance(s.index, pd.DatetimeIndex) else s.index
        df = pd.DataFrame({
            "window": 0,
            "date": s.index if isinstance(s.index, pd.DatetimeIndex) else np.arange(len(s)),
            "capital": s.astype(float).to_numpy(),
        })
        return df, 0
    if not isinstance(equity, pd.DataFrame):
        raise TypeError("equity must be a pandas Series or DataFrame")
    df = equity.copy()
    cols = {str(c).lower(): c for c in df.columns}
    cap_col = next((cols[k] for k in ("capital", "equity", "nav", "value") if k in cols), None)
    if cap_col is None:
        raise ValueError("equity DataFrame needs one of columns: capital/equity/nav/value")
    out = pd.DataFrame({"capital": pd.to_numeric(df[cap_col], errors="coerce")})
    date_col = next((cols[k] for k in ("date", "trade_date", "datetime") if k in cols), None)
    if date_col is not None:
        out["date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        out["date"] = np.arange(len(df))
    window_col = next((cols[k] for k in ("window", "fold", "split") if k in cols), None)
    if window_col is not None:
        out["window"] = df[window_col].to_numpy()
    else:
        out["window"] = 0
    out = out.dropna(subset=["capital"]).copy()
    n0 = len(out)
    out = out.sort_values(["window", "date"]).reset_index(drop=True)
    out = out.drop_duplicates(subset=["window", "date"], keep="last").reset_index(drop=True)
    return out, n0 - len(out)


def daily_returns(equity: Any, *, trading_days: int = TRADING_DAYS) -> pd.DataFrame:
    """Per-window daily returns; returns do not cross window boundaries."""
    df, _ = _as_equity_frame(equity)
    ret = df.groupby("window", sort=False)["capital"].pct_change()
    out = df[["window", "date"]].copy()
    out["ret"] = ret
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["ret"])
    out = out.sort_values(["window", "date"]).reset_index(drop=True)
    return out


def newey_west_se(values: Sequence[float], lag: int = 5) -> float:
    """Newey-West HAC standard error of the mean.

    Bartlett kernel weights; lag is truncated to n-1. Returns NaN for n < 10.
    """
    d = np.asarray(values, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float("nan")
    mu = float(d.mean())
    e = d - mu
    g0 = float(e @ e) / n
    s = g0
    lag = max(0, min(int(lag), n - 1))
    for k in range(1, lag + 1):
        gk = float(e[k:] @ e[:-k]) / n
        s += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    se = math.sqrt(max(s, 1e-18) / n)
    return float(se)


def newey_west_t(values: Sequence[float], lag: int = 5) -> float:
    """Newey-West t statistic for the mean of a daily difference series."""
    d = np.asarray(values, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float("nan")
    se = newey_west_se(d, lag=lag)
    if not np.isfinite(se) or se <= 0:
        return float("nan")
    return float(d.mean() / se)


def paired_daily_test(
    base: Any,
    new: Any,
    *,
    lag: int = 5,
    trading_days: int = TRADING_DAYS,
) -> Dict[str, Any]:
    """Paired test on daily return differences between two strategies.

    The two equity curves are aligned on (window, date). Daily returns are
    computed independently inside each window; the test statistic is the mean
    of ``r_new - r_base`` divided by its Newey-West standard error.
    """
    eb, dup_b = _as_equity_frame(base)
    en, dup_n = _as_equity_frame(new)
    rb = daily_returns(eb, trading_days=trading_days)
    rn = daily_returns(en, trading_days=trading_days)
    merged = rb.merge(rn, on=["window", "date"], suffixes=("_base", "_new"), how="inner")
    if merged.duplicated(subset=["window", "date"]).any():
        raise ValueError("aligned series contains duplicate (window, date) pairs")
    if len(merged) < 2:
        raise ValueError("not enough overlapping daily observations")
    merged["diff"] = merged["ret_new"] - merged["ret_base"]
    d = merged["diff"].to_numpy(dtype=float)
    n = len(d)
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    t_plain = mean_d / (std_d / math.sqrt(n)) if std_d and std_d > 0 else float("nan")
    se_nw = newey_west_se(d, lag=lag)
    t_nw = mean_d / se_nw if np.isfinite(se_nw) and se_nw > 0 else float("nan")
    ir_diff = mean_d / std_d * math.sqrt(trading_days) if std_d and std_d > 0 else 0.0
    return {
        "n_days": int(n),
        "n_windows": int(merged["window"].nunique()),
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ir_diff": float(ir_diff),
        "t_plain": float(t_plain),
        "p_plain": _normal_two_sided_p(t_plain),
        "newey_west_lag": int(lag),
        "newey_west_se": float(se_nw),
        "newey_west_t": float(t_nw),
        "newey_west_p": _normal_two_sided_p(t_nw),
        "pct_days_positive": float(np.mean(d > 0)) if n else float("nan"),
        "duplicates_dropped_base": int(dup_b),
        "duplicates_dropped_new": int(dup_n),
        "significant_5pct": bool(np.isfinite(t_nw) and abs(t_nw) > 1.96),
    }


def window_sharpe_table(
    equity: Any,
    *,
    trading_days: int = TRADING_DAYS,
    risk_free: float = 0.0,
) -> pd.DataFrame:
    """Per-window return and Sharpe statistics (diagnostic, low df)."""
    df, _ = _as_equity_frame(equity)
    rows = []
    rf_daily = risk_free / trading_days
    for window, part in df.groupby("window", sort=False):
        part = part.sort_values("date")
        cap = part["capital"].to_numpy(dtype=float)
        ret = np.diff(cap) / cap[:-1] if len(cap) > 1 else np.array([])
        std = float(np.std(ret, ddof=1)) if len(ret) > 1 else float("nan")
        mean_ex = float(np.mean(ret) - rf_daily) if len(ret) else float("nan")
        if np.isfinite(std) and std < 1e-14:
            std = 0.0
        sharpe = mean_ex / std * math.sqrt(trading_days) if std and std > 0 else float("nan")
        total = cap[-1] / cap[0] - 1.0 if cap[0] > 0 else float("nan")
        rows.append({
            "window": window,
            "n_days": int(len(cap)),
            "n_returns": int(len(ret)),
            "total_return": float(total),
            "mean_daily": float(np.mean(ret)) if len(ret) else float("nan"),
            "std_daily": std,
            "sharpe": float(sharpe),
        })
    return pd.DataFrame(rows)


def window_sharpe_test(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Test whether mean window-level Sharpe difference is distinguishable.

    This is intentionally shown as a low-power diagnostic: with only 8
    windows the t critical value is ~2.365 and the standard error is large.
    """
    d = np.asarray([x for x in deltas if x is not None and np.isfinite(x)], dtype=float)
    n = len(d)
    if n < 2:
        return {
            "n_windows": int(n), "mean": float("nan"), "std": float("nan"),
            "se": float("nan"), "df": max(n - 1, 0), "critical_t": float("nan"),
            "threshold": float("nan"), "t": float("nan"), "p_value": float("nan"),
            "distinguishable": False,
        }
    mean = float(np.mean(d))
    std = float(np.std(d, ddof=1))
    se = std / math.sqrt(n)
    df = n - 1
    crit = t_critical(alpha, df)
    threshold = crit * se
    t = mean / se if se > 0 else float("nan")
    p = _normal_two_sided_p(t)
    return {
        "n_windows": int(n),
        "mean": mean,
        "std": std,
        "se": float(se),
        "df": int(df),
        "alpha": float(alpha),
        "critical_t": float(crit),
        "threshold": float(threshold),
        "t": float(t),
        "p_value": float(p),
        "distinguishable": bool(np.isfinite(t) and abs(mean) > threshold),
    }


def window_sharpe_diagnostic(
    base: Any,
    new: Any,
    *,
    trading_days: int = TRADING_DAYS,
    alpha: float = 0.05,
    risk_free: float = 0.0,
) -> Dict[str, Any]:
    """Compare per-window Sharpe values of two strategies.

    This is the old "average N-window Sharpe" view, kept as a diagnostic and
    contrasted with the paired daily test.
    """
    sb = window_sharpe_table(base, trading_days=trading_days, risk_free=risk_free)
    sn = window_sharpe_table(new, trading_days=trading_days, risk_free=risk_free)
    merged = sb[["window", "sharpe"]].merge(
        sn[["window", "sharpe"]], on="window", suffixes=("_base", "_new"), how="inner",
    )
    merged["delta"] = merged["sharpe_new"] - merged["sharpe_base"]
    test = window_sharpe_test(merged["delta"].tolist(), alpha=alpha)
    return {
        "per_window": merged.to_dict(orient="records"),
        "base_mean_sharpe": float(merged["sharpe_base"].mean()) if len(merged) else float("nan"),
        "new_mean_sharpe": float(merged["sharpe_new"].mean()) if len(merged) else float("nan"),
        "delta_mean": float(merged["delta"].mean()) if len(merged) else float("nan"),
        **test,
    }


def resolution_report(
    base: Any,
    new: Any,
    *,
    lag: int = 5,
    trading_days: int = TRADING_DAYS,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compare the low-power window Sharpe view with the paired daily view."""
    paired = paired_daily_test(base, new, lag=lag, trading_days=trading_days)
    window = window_sharpe_diagnostic(
        base, new, trading_days=trading_days, alpha=alpha,
    )
    return {
        "paired_daily": paired,
        "window_sharpe": window,
        "summary": {
            "paired_significant_5pct": paired["significant_5pct"],
            "window_distinguishable": window["distinguishable"],
            "n_days": paired["n_days"],
            "n_windows": paired["n_windows"],
            "note": (
                "The paired daily test uses all observations and a HAC standard "
                "error; N-window Sharpe averages discard information and have "
                "very low power with small N."
            ),
        },
    }


def multiple_testing_correction(
    p_values: Sequence[float],
    *,
    method: str = "bonferroni",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Multiple-testing adjusted p-values and rejections.

    Supported methods: ``bonferroni`` and ``bh`` (Benjamini-Hochberg FDR).
    NaN p-values are returned as NaN and are not counted in m? They are kept
    in place and excluded from the correction count.
    """
    if method not in ("bonferroni", "bh"):
        raise ValueError("method must be 'bonferroni' or 'bh'")
    p = np.asarray(p_values, dtype=float)
    valid = np.isfinite(p)
    m = int(valid.sum())
    adjusted = np.full(len(p), np.nan, dtype=float)
    if m:
        if method == "bonferroni":
            adjusted[valid] = np.clip(p[valid] * m, 0.0, 1.0)
        else:
            pv = p[valid]
            order = np.argsort(pv)
            ranked = pv[order]
            m_arr = np.arange(1, m + 1, dtype=float)
            raw = ranked * m / m_arr
            # enforce monotonicity from the largest p-value down
            adj_sorted = np.minimum.accumulate(raw[::-1])[::-1]
            adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
            inv = np.empty(m, dtype=float)
            inv[order] = adj_sorted
            adjusted[valid] = inv
    rejected = np.where(np.isfinite(adjusted), adjusted <= alpha, False)
    return {
        "method": method,
        "alpha": float(alpha),
        "n_input": int(len(p)),
        "n_tested": m,
        "adjusted_p_values": adjusted.tolist(),
        "rejected": rejected.tolist(),
        "n_rejected": int(rejected.sum()),
    }
