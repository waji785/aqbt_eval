"""Deterministic synthetic demo for aqbt-eval.

The demo intentionally illustrates three evaluation traps:

1. A small average daily edge can be significant with a paired HAC test while
   the low-df "average of 8 window Sharpes" view cannot distinguish it.
2. A positive gross excess can disappear after realistic turnover costs.
3. Golden fingerprints make refactors auditable.
"""
from __future__ import annotations

import html
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .costs import (
    breakeven_cost,
    capacity_report,
    compound_return,
    cost_sensitivity,
    turnover_summary,
)
from .evaluation import multiple_testing_correction, resolution_report
from .fingerprints import compare_fingerprints, fingerprint_frame
from .metrics import performance_metrics
from .splits import splits_frame, walk_forward_splits

SEED = 20261226


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()[:10]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def generate_demo_equities(
    *,
    seed: int = SEED,
    n_windows: int = 8,
    trading_days_per_window: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate two synthetic strategy equity curves across 8 windows.

    Candidate = base + a small per-window alpha profile + daily noise. The
    profile intentionally has high between-window dispersion so the 8-point
    window-Sharpe view has low power while the paired daily test uses all days.
    """
    rng = np.random.default_rng(int(seed))
    n = int(n_windows) * int(trading_days_per_window)
    dates = pd.bdate_range("2016-01-04", periods=n)
    windows = np.repeat(np.arange(1, int(n_windows) + 1), int(trading_days_per_window))
    alpha_profile = np.array([
        0.0010, -0.0002, 0.0009, -0.0003,
        0.0011, -0.0002, 0.0008, -0.0002,
    ])[: int(n_windows)] * 0.3
    base_returns = rng.normal(0.0002, 0.008, n)
    diff = alpha_profile[windows - 1] + rng.normal(0.0, 0.0010, n)
    candidate_returns = base_returns + diff
    base = pd.DataFrame({
        "window": windows,
        "date": dates,
        "capital": 1_000_000.0 * np.cumprod(1.0 + base_returns),
    })
    candidate = pd.DataFrame({
        "window": windows,
        "date": dates,
        "capital": 1_000_000.0 * np.cumprod(1.0 + candidate_returns),
    })
    return base, candidate


def generate_cost_demo(seed: int = 7, periods: int = 96) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    benchmark = rng.normal(0.006, 0.04, int(periods))
    strategy = benchmark + rng.normal(0.0025, 0.006, int(periods))
    turnover = np.clip(rng.normal(1.5, 0.35, int(periods)), 0.2, None)
    costs = [0.0005, 0.0010, 0.0015, 0.0030]
    return {
        "periods": int(periods),
        "strategy_returns": strategy,
        "benchmark_returns": benchmark,
        "turnover": turnover,
        "cost_table": cost_sensitivity(strategy, benchmark, turnover, costs),
        "breakeven_cost": breakeven_cost(strategy, benchmark, turnover),
        "turnover_summary": turnover_summary(turnover, periods_per_year=12),
        "gross_strategy": compound_return(strategy),
        "gross_benchmark": compound_return(benchmark),
    }


def run_demo(out_dir: str | Path = "demo_output") -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    base, candidate = generate_demo_equities()
    resolution = resolution_report(base, candidate, lag=5)
    paired = resolution["paired_daily"]
    window = resolution["window_sharpe"]

    metrics_base = performance_metrics(base)
    metrics_candidate = performance_metrics(candidate, benchmark=base)

    cost_demo = generate_cost_demo()
    rng_capacity = np.random.default_rng(11)
    daily_vol = rng_capacity.uniform(0.018, 0.055, 40)
    adv = np.exp(rng_capacity.normal(np.log(2e8), 0.6, 40))
    capacity = capacity_report(
        daily_vol, adv, target_round_trip_bps=100.0, reference_trade_value=10_000_000.0,
    )

    dates = base["date"].tolist()
    splits = walk_forward_splits(
        dates, train_size=2 * 252, test_size=126, step=126, mode="expanding",
    )
    split_rows = splits_frame(splits).head(4).to_dict(orient="records")

    fp_baseline = fingerprint_frame(candidate[["date", "capital"]], key_cols=["date"])
    fp_same = fingerprint_frame(candidate[["date", "capital"]], key_cols=["date"])
    perturbed = candidate.copy()
    perturbed["capital"] = perturbed["capital"] * 1.01
    fp_perturbed = fingerprint_frame(perturbed[["date", "capital"]], key_cols=["date"])
    fp_exact = compare_fingerprints(fp_same, fp_baseline)
    fp_perturbed_check = compare_fingerprints(fp_perturbed, fp_baseline, rtol=1e-4)

    pvals = [paired["newey_west_p"], 0.014, 0.03, 0.21]
    multiple = multiple_testing_correction(pvals, method="bh", alpha=0.05)

    base_csv = out / "equity_base.csv"
    candidate_csv = out / "equity_candidate.csv"
    base.to_csv(base_csv, index=False)
    candidate.to_csv(candidate_csv, index=False)

    payload: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "demo_seed": SEED,
        "synthetic_only": True,
        "resolution": resolution,
        "metrics": {"base": metrics_base, "candidate": metrics_candidate},
        "costs": {
            "cost_table": cost_demo["cost_table"],
            "breakeven_cost": cost_demo["breakeven_cost"],
            "turnover_summary": cost_demo["turnover_summary"],
            "gross_strategy": cost_demo["gross_strategy"],
            "gross_benchmark": cost_demo["gross_benchmark"],
        },
        "capacity": capacity,
        "splits": {
            "total": len(splits),
            "mode": "expanding",
            "train_size": 2 * 252,
            "test_size": 126,
            "first_rows": split_rows,
        },
        "fingerprints": {
            "baseline": fp_baseline,
            "exact_check": fp_exact,
            "perturbed_check": fp_perturbed_check,
        },
        "multiple_testing_demo": multiple,
    }
    payload = _json_safe(payload)
    json_path = out / "demo_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    html_path = _write_report(out / "demo_report.html", payload)
    return {
        "out_dir": str(out),
        "html": str(html_path),
        "json": str(json_path),
        "equity_base": str(base_csv),
        "equity_candidate": str(candidate_csv),
        "paired_significant": paired["significant_5pct"],
        "window_distinguishable": window["distinguishable"],
        "breakeven_cost": payload["costs"]["breakeven_cost"],
        "payload": payload,
    }


def _fmt(value: Any, pct: bool = False) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "-"
        return f"{float(value) * 100:.2f}%" if pct else f"{float(value):.4f}"
    return html.escape(str(value))


def _table(columns: List[str], rows: List[List[Any]]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{_fmt(c)}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _write_report(path: Path, payload: Dict[str, Any]) -> str:
    res = payload["resolution"]
    paired = res["paired_daily"]
    window = res["window_sharpe"]
    cost = payload["costs"]
    capacity = payload["capacity"]
    metrics = payload["metrics"]
    sections = []

    sections.append(
        "<section><h2>核心结论</h2>"
        "<p class=\"lead\">本 Demo 用合成数据演示：<b>配对日频检验</b>能利用全部日度观测识别小幅平均差异，"
        "而<b>8 个窗口的夏普均值</b>因自由度低、窗口间差异大，无法与噪声区分。</p>"
        "<div class=\"cards\">"
        f"<div class=\"card\"><span>配对 Newey-West t</span><b>{_fmt(paired['newey_west_t'])}</b></div>"
        f"<div class=\"card\"><span>配对 p 值</span><b>{_fmt(paired['newey_west_p'])}</b></div>"
        f"<div class=\"card\"><span>配对日数</span><b>{paired['n_days']}</b></div>"
        f"<div class=\"card\"><span>窗口均值差</span><b>{_fmt(window['delta_mean'])}</b></div>"
        f"<div class=\"card\"><span>8 窗口 95% 阈值</span><b>{_fmt(window['threshold'])}</b></div>"
        f"<div class=\"card\"><span>窗口可区分？</span><b>{'是' if window['distinguishable'] else '否（低功效）'}</b></div>"
        "</div></section>"
    )

    sections.append(
        "<section><h2>配对日频检验（主判据）</h2>"
        + _table(
            ["指标", "值"],
            [
                ["mean_diff", paired["mean_diff"]],
                ["std_diff", paired["std_diff"]],
                ["ir_diff (annualized)", paired["ir_diff"]],
                ["t_plain", paired["t_plain"]],
                ["newey_west_t", paired["newey_west_t"]],
                ["newey_west_p", paired["newey_west_p"]],
                ["pct_days_positive", paired["pct_days_positive"]],
                ["significant_5pct", paired["significant_5pct"]],
            ],
        )
        + "</section>"
    )

    per_window_rows = [
        [r["window"], r["sharpe_base"], r["sharpe_new"], r["delta"]]
        for r in window["per_window"]
    ]
    sections.append(
        "<section><h2>8 窗口夏普诊断（仅作诊断）</h2>"
        f"<p>均值差 = {_fmt(window['delta_mean'])}，标准误 = {_fmt(window['se'])}，"
        f"95% 阈值 = {_fmt(window['threshold'])}，结论："
        f"<b>{'可区分' if window['distinguishable'] else '落在噪声里'}</b>。</p>"
        + _table(["window", "Sharpe base", "Sharpe new", "delta"], per_window_rows)
        + "</section>"
    )

    metric_rows = [
        ["total_return", metrics["base"]["total_return"], metrics["candidate"]["total_return"]],
        ["annual_return", metrics["base"]["annual_return"], metrics["candidate"]["annual_return"]],
        ["annual_vol", metrics["base"]["annual_vol"], metrics["candidate"]["annual_vol"]],
        ["sharpe", metrics["base"]["sharpe"], metrics["candidate"]["sharpe"]],
        ["max_drawdown", metrics["base"]["max_drawdown"], metrics["candidate"]["max_drawdown"]],
        ["benchmark beta", "-", metrics["candidate"].get("beta")],
        ["annual alpha vs base", "-", metrics["candidate"].get("alpha_annual")],
        ["information ratio", "-", metrics["candidate"].get("information_ratio")],
    ]
    sections.append(
        "<section><h2>绩效指标</h2>"
        + _table(["指标", "base", "candidate"], metric_rows)
        + "</section>"
    )

    cost_rows = [
        [row["round_trip_cost"], row["gross_excess"], row["net_excess"], row["cost_drag"]]
        for row in cost["cost_table"]
    ]
    sections.append(
        "<section><h2>成本与换手敏感性</h2>"
        f"<p>合成月度策略的盈亏平衡往返成本约为 <b>{_fmt(cost['breakeven_cost'], pct=False)}</b>"
        f"（即 {_fmt(None if cost['breakeven_cost'] is None else cost['breakeven_cost'] * 10000)} bp）。"
        "当成本高于盈亏平衡点时，毛超额被成本吞噬。</p>"
        + _table(["round_trip_cost", "gross_excess", "net_excess", "cost_drag"], cost_rows)
        + "</section>"
    )

    cap = capacity
    sections.append(
        "<section><h2>容量敏感性（示意模型，非校准）</h2>"
        + _table(
            ["指标", "p25", "p50", "p75"],
            [
                ["参考交易额 1000 万的成本 (bps)",
                 cap["cost_at_reference_trade_bps"]["p25"],
                 cap["cost_at_reference_trade_bps"]["p50"],
                 cap["cost_at_reference_trade_bps"]["p75"]],
                ["往返成本 100bp 的容量 (元)",
                 cap["capacity_by_target_cost"]["p25"],
                 cap["capacity_by_target_cost"]["p50"],
                 cap["capacity_by_target_cost"]["p75"]],
            ],
        )
        + "</section>"
    )

    section_splits = payload["splits"]
    split_rows = [
        [r["split"], r["train_start"], r["train_end"], r["test_start"], r["test_end"]]
        for r in section_splits["first_rows"]
    ]
    sections.append(
        "<section><h2>Walk-forward 切分</h2>"
        f"<p>共 {section_splits['total']} 个 expanding 窗口，训练集严格早于测试集（无重叠）。</p>"
        + _table(["split", "train_start", "train_end", "test_start", "test_end"], split_rows)
        + "</section>"
    )

    fp = payload["fingerprints"]
    sections.append(
        "<section><h2>黄金指纹回归</h2>"
        + _table(
            ["检查", "结果"],
            [
                ["exact same input", fp["exact_check"]["passed"]],
                ["perturbed by 1%", fp["perturbed_check"]["passed"]],
                ["baseline hash", fp["baseline"]["hash"]],
            ],
        )
        + "</section>"
    )

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>aqbt-eval synthetic demo</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:0;background:#f5f7fb;color:#172033;line-height:1.5}}
main{{max-width:1120px;margin:0 auto;padding:28px}}
header{{background:linear-gradient(135deg,#101828,#1d2939);color:#fff;padding:26px 30px;border-radius:16px;margin-bottom:20px}}
h1{{margin:0 0 6px;font-size:25px}} h2{{font-size:18px;margin:0 0 12px}}
section{{background:#fff;border:1px solid #e5e9f0;border-radius:14px;padding:18px 20px;margin-bottom:16px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:8px 10px;border-bottom:1px solid #e5e9f0;text-align:left}}
th{{background:#f9fafb;color:#475467}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:12px}}
.card{{background:#f9fafb;border:1px solid #e5e9f0;border-radius:10px;padding:12px}} .card span{{display:block;color:#667085;font-size:12px}}
.card b{{font-size:19px;display:block;margin-top:4px}} .lead{{color:#475467}} p{{color:#475467}}
</style></head><body><main>
<header><h1>aqbt-eval · 合成回测评估演示</h1>
<p>纯合成数据 · 确定性随机种子 {payload['demo_seed']} · 生成时间 {html.escape(payload['generated_at'])}</p></header>
{''.join(sections)}
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return str(path)
