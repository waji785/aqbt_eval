"""Command line interface for aqbt-eval."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from . import __version__
from .demo import run_demo
from .evaluation import paired_daily_test
from .fingerprints import fingerprint_series, save_fingerprint
from .metrics import performance_metrics


def _load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() in (".json",):
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            if "records" in data and isinstance(data["records"], list):
                return pd.DataFrame(data["records"])
            if "data" in data and isinstance(data["data"], (list, dict)):
                return pd.DataFrame(data["data"])
            return pd.DataFrame([data])
        raise ValueError("unsupported JSON structure")
    return pd.read_csv(p)


def _safe_json(obj: Any) -> Any:
    import math
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _safe_json(obj.tolist())
    return obj


def _write_json(path: Optional[str], payload: Any) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_safe_json(payload), f, ensure_ascii=False, indent=1)


def cmd_demo(args) -> int:
    result = run_demo(args.out_dir)
    print(f"demo report: {result['html']}")
    print(f"demo json  : {result['json']}")
    p = result["payload"]["resolution"]["paired_daily"]
    w = result["payload"]["resolution"]["window_sharpe"]
    print(
        "paired daily: t_nw=%.3f p=%.4f significant=%s | 8-window: mean=%.3f threshold=%.3f distinguishable=%s"
        % (p["newey_west_t"], p["newey_west_p"], p["significant_5pct"],
           w["delta_mean"], w["threshold"], w["distinguishable"])
    )
    return 0


def cmd_paired(args) -> int:
    base = _load_table(args.base)
    new = _load_table(args.new)
    report = paired_daily_test(base, new, lag=args.lag, trading_days=args.trading_days)
    print(json.dumps(_safe_json(report), ensure_ascii=False, indent=1))
    _write_json(args.json, report)
    return 0


def cmd_metrics(args) -> int:
    equity = _load_table(args.equity)
    benchmark = _load_table(args.benchmark) if args.benchmark else None
    report = performance_metrics(equity, benchmark=benchmark, risk_free_rate=args.risk_free)
    print(json.dumps(_safe_json(report), ensure_ascii=False, indent=1))
    _write_json(args.json, report)
    return 0


def cmd_fingerprint(args) -> int:
    df = _load_table(args.input)
    if args.column:
        if args.column not in df.columns:
            raise ValueError(f"column not found: {args.column}")
        series = pd.to_numeric(df[args.column], errors="coerce").dropna()
    else:
        cols = {str(c).lower(): c for c in df.columns}
        col = next((cols[k] for k in ("capital", "equity", "nav", "value") if k in cols), None)
        if col is None:
            num = df.select_dtypes(include="number")
            if num.empty:
                raise ValueError("no numeric column found; pass --column")
            col = num.columns[-1]
        series = pd.to_numeric(df[col], errors="coerce").dropna()
    fp = fingerprint_series(series.to_numpy(), n_round=args.n_round, tol=args.tol)
    print(json.dumps(_safe_json(fp), ensure_ascii=False, indent=1))
    if args.out:
        save_fingerprint(fp, args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aqbt",
        description="Backtest evaluation toolkit: paired HAC tests, costs/capacity, splits and golden fingerprints.",
    )
    p.add_argument("--version", action="version", version=f"aqbt-eval {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="Run the deterministic synthetic demo")
    d.add_argument("--out-dir", default="demo_output")
    d.set_defaults(func=cmd_demo)

    pt = sub.add_parser("paired-test", help="Paired daily difference test on two equity CSV/JSON files")
    pt.add_argument("--base", required=True)
    pt.add_argument("--new", required=True)
    pt.add_argument("--lag", type=int, default=5)
    pt.add_argument("--trading-days", type=int, default=252)
    pt.add_argument("--json", default="")
    pt.set_defaults(func=cmd_paired)

    m = sub.add_parser("metrics", help="Compute performance metrics for an equity curve")
    m.add_argument("--equity", required=True)
    m.add_argument("--benchmark", default="")
    m.add_argument("--risk-free", type=float, default=0.0)
    m.add_argument("--json", default="")
    m.set_defaults(func=cmd_metrics)

    f = sub.add_parser("fingerprint", help="Fingerprint a numeric column of a CSV/JSON file")
    f.add_argument("--input", required=True)
    f.add_argument("--column", default="")
    f.add_argument("--out", default="")
    f.add_argument("--n-round", type=int, default=8)
    f.add_argument("--tol", type=float, default=0.0)
    f.set_defaults(func=cmd_fingerprint)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except Exception as exc:
        print(f"aqbt: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
