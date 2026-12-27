"""aqbt-eval: backtest evaluation with statistical discipline."""
from __future__ import annotations

__version__ = "0.1.0"

from .costs import (
    breakeven_cost,
    capacity_for_cost,
    capacity_report,
    compound_return,
    cost_sensitivity,
    estimate_round_trip_cost_bps,
    turnover_summary,
)
from .evaluation import (
    daily_returns,
    multiple_testing_correction,
    newey_west_se,
    newey_west_t,
    paired_daily_test,
    resolution_report,
    t_critical,
    window_sharpe_diagnostic,
    window_sharpe_test,
)
from .fingerprints import (
    compare_fingerprints,
    fingerprint_frame,
    fingerprint_series,
    load_fingerprint,
    save_fingerprint,
)
from .metrics import monthly_returns_table, performance_metrics
from .splits import WalkForwardSplit, walk_forward_splits

__all__ = [
    "__version__",
    # evaluation
    "daily_returns",
    "newey_west_t",
    "newey_west_se",
    "t_critical",
    "paired_daily_test",
    "window_sharpe_diagnostic",
    "window_sharpe_test",
    "resolution_report",
    "multiple_testing_correction",
    # metrics
    "performance_metrics",
    "monthly_returns_table",
    # costs
    "compound_return",
    "cost_sensitivity",
    "breakeven_cost",
    "turnover_summary",
    "estimate_round_trip_cost_bps",
    "capacity_for_cost",
    "capacity_report",
    # splits
    "WalkForwardSplit",
    "walk_forward_splits",
    # fingerprints
    "fingerprint_series",
    "fingerprint_frame",
    "compare_fingerprints",
    "save_fingerprint",
    "load_fingerprint",
]
