<div align="center">

# aqbt-eval

**回测评估与统计检验工具包：不再用“8 个窗口的夏普均值”折磨自己的策略判断**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)]()
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen)]()
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/data-synthetic%20only-lightgrey)]()

</div>

---

## 项目简介

`aqbt-eval` 是一个**只做“评估”**的轻量 Python 工具包，关注量化回测里最容易被忽略的问题：

> 你的策略真的变好了，还是只是噪声？

它提供：

```text
配对日频收益差 + Newey-West 推断
    替代低功效的“N 个窗口夏普均值”

统计功效 / 可区分阈值
    告诉你现有窗口数到底能识别多大的差异

多重检验校正
    按年份 / 市场状态反复挑结果时的 Bonferroni / BH 校正

成本与换手敏感性
    毛超额在什么往返成本下变为负？盈亏平衡成本是多少？

示意性容量模型
    基于价差 + 平方根冲击模型的容量敏感性（非校准）

Walk-forward 切分
    rolling / expanding，保证训练集严格早于测试集

黄金指纹回归
    量化代码重构后的产物指纹比对
```

**它不包含：**

- ❌ 行情下载器 / 数据缓存 / 私有数据
- ❌ 选股因子、ML 模型、策略参数
- ❌ 完整组合回测引擎 / 交易执行
- ❌ 任何真实策略业绩或投资建议

Demo 与测试全部使用**合成数据**，可以离线复现。

---

## 为什么做这个项目

在量化研究里，一个常见但危险的判据是：

```text
把 8 个验证窗口的夏普平均一下，看新特征有没有提升
```

这个判据的真实分辨能力远低于直觉：

- 8 个窗口意味着只有 7 个自由度；
- 窗口夏普的标准误很大，95% 阈值经常达到 ±0.6 以上；
- 而很多真实实验的差异只有 0.02–0.2，全部落在噪声里；
- 更糟的是：**判据功效不足时，正结论和负结论都不可信**。

`aqbt-eval` 的核心主张：

1. 用**配对日频收益差**保留全部交易日观测；
2. 用 **Newey-West HAC 标准误**处理日收益自相关；
3. 把 N 窗口夏普降级为**诊断**，而不是接受/拒绝判据；
4. 同时看**成本、换手和容量**；
5. 用 walk-forward 切分与黄金指纹保护研究流程。

---

## 快速开始

```bash
git clone <repo-url>
cd aqbt-eval
python -m pip install -e .
aqbt demo --out-dir demo_output
```

打开：

```text
demo_output/demo_report.html
```

也可以直接看 JSON：

```text
demo_output/demo_report.json
```

Demo 输出文件：

```text
demo_output/
├── demo_report.html        # 自包含 HTML 报告
├── demo_report.json        # 全部评估结果
├── equity_base.csv         # 合成基准策略净值
└── equity_candidate.csv    # 合成候选策略净值
```

### 当前 Demo 的合成结果

固定随机种子 `20261226` 下：

| 视角 | 结果 |
| :-- | :-- |
| 配对日频检验 | Newey-West t ≈ **3.11**，p ≈ **0.0019**，显著 |
| 8 窗口夏普均值差 | ≈ 0.149，95% 阈值 ≈ 0.350，**不可区分** |
| 成本敏感性 | 盈亏平衡往返成本 ≈ **8.8 bp**；15 bp 成本下净超额明显转负 |
| Walk-forward | 12 个 expanding 窗口，训练与测试严格不重叠 |
| 黄金指纹 | 相同输入通过；仅改动 1% 的输入被拒绝 |

> 这些数字来自合成数据，仅用于演示评估方法，不代表任何真实策略表现。

---

## 核心能力

| 模块 | 文件 | 能力 |
| :-- | :-- | :-- |
| 统计评估 | `evaluation.py` | 配对日频检验、Newey-West、窗口夏普诊断与功效、多重检验校正 |
| 绩效指标 | `metrics.py` | 总/年化收益、波动、Sharpe、Sortino、MDD、Calmar、VaR/CVaR、盈亏比、Alpha/Beta/IR |
| 成本容量 | `costs.py` | 成本敏感性、盈亏平衡成本、换手统计、平方根冲击成本与容量反解 |
| Walk-forward | `splits.py` | rolling / expanding 切分、整窗检查、严格 `train_end < test_start` |
| 黄金回归 | `fingerprints.py` | 序列/表格稳定指纹、精确或容差比对、基线读写 |
| Demo / CLI | `demo.py` `cli.py` | 合成 Demo、HTML 报告、`aqbt` 命令行 |

---

## 使用示例

### 1. 配对日频检验：比较两条净值曲线

```python
import pandas as pd
from aqbt_eval import paired_daily_test

base = pd.read_csv("equity_base.csv")       # columns: window, date, capital
new = pd.read_csv("equity_candidate.csv")

report = paired_daily_test(base, new, lag=5, trading_days=252)
print(report["mean_diff"], report["newey_west_t"], report["newey_west_p"])
print(report["significant_5pct"])
```

净值输入支持：

```text
DataFrame：需要 capital / equity / nav / value 之一；
可选 window/fold/split 列表示滚动窗口；
可选 date/trade_date 列。

Series：默认单个窗口。
```

同一个 `(window, date)` 出现重复行时保留最后一行（例如调仓成本扣除后的收盘净值），并在返回结果里记录 `duplicates_dropped_*`。

### 2. 同时看“配对日频”与“8 窗口夏普”

```python
from aqbt_eval import resolution_report

report = resolution_report(base, new, lag=5)
print(report["paired_daily"]["newey_west_t"])
print(report["window_sharpe"]["delta_mean"])
print(report["window_sharpe"]["threshold"])
print(report["summary"])
```

`resolution_report` 会对同一对策略同时给出两种视角，并明确提示 N 窗口视角的功效限制。

### 3. 绩效指标

```python
from aqbt_eval import performance_metrics

metrics = performance_metrics(candidate, benchmark=base, risk_free_rate=0.02)
print(metrics["annual_return"], metrics["sharpe"], metrics["max_drawdown"])
print(metrics["beta"], metrics["alpha_annual"], metrics["information_ratio"])
```

指标定义全部写在函数 docstring 中，避免“净利润/盈亏比/胜率”口径含糊。

### 4. 成本与盈亏平衡成本

```python
from aqbt_eval import cost_sensitivity, breakeven_cost, turnover_summary

turn = turnover_summary(monthly_turnover, periods_per_year=12)
print(turn["annualized_round_trip"])

table = cost_sensitivity(
    monthly_strategy_returns,
    monthly_benchmark_returns,
    monthly_turnover,
    costs=[0.0005, 0.0010, 0.0015, 0.0030],
)
be = breakeven_cost(monthly_strategy_returns, monthly_benchmark_returns, monthly_turnover)
print("breakeven round-trip cost:", be)
```

约定：

```text
net_return_t = strategy_return_t - turnover_t * round_trip_cost
```

`turnover_t` 表示第 `t` 期单边替换的仓位比例；`round_trip_cost` 是每单位换手的往返成本。

### 5. 容量敏感性（示意模型）

```python
from aqbt_eval import capacity_report, estimate_round_trip_cost_bps

report = capacity_report(
    daily_vol,
    adv,
    target_round_trip_bps=100,
    reference_trade_value=10_000_000,
    half_spread_bps=5.0,
    impact_coeff=0.3,
)
print(report["cost_at_reference_trade_bps"])
print(report["capacity_by_target_cost"])
```

模型：

```text
participation = trade_value / ADV
cost_side_bps = half_spread_bps + impact_coeff * daily_vol * sqrt(participation) * 10000
round_trip_bps = 2 * cost_side_bps
```

> 这是一个透明、未校准的示意模型，用于理解成本/容量方向，不是券商撮合模型。

### 6. Walk-forward 切分

```python
from aqbt_eval import walk_forward_splits
from aqbt_eval.splits import splits_frame

splits = walk_forward_splits(
    dates,
    train_size=2 * 252,
    test_size=126,
    step=126,
    mode="expanding",   # 或 "rolling"
)
frame = splits_frame(splits)
print(frame.head())
```

保证每个 split 的 `train_end < test_start`，默认测试窗口不重叠（`step=test_size`）。

### 7. 黄金指纹回归

```python
from aqbt_eval import fingerprint_frame, compare_fingerprints

baseline = fingerprint_frame(df[["date", "capital"]], key_cols=["date"])
current = fingerprint_frame(df_after_refactor[["date", "capital"]], key_cols=["date"])
check = compare_fingerprints(current, baseline)
print(check["passed"], check["differences"])

# 多线程训练/浮点误差允许容差时：
check_tol = compare_fingerprints(current, baseline, rtol=1e-4)
```

---

## CLI

安装后提供 `aqbt`：

```bash
# 合成 Demo + HTML 报告
aqbt demo --out-dir demo_output

# 比较两条净值 CSV / JSON
aqbt paired-test --base equity_base.csv --new equity_new.csv --lag 5 --json paired.json

# 绩效指标
aqbt metrics --equity equity.csv --benchmark benchmark.csv --json metrics.json

# 单列指纹
aqbt fingerprint --input equity.csv --column capital --out fingerprint.json
```

---

## 方法论要点

### 1. 配对日频检验代替 N 窗口夏普均值

对两条策略的日收益差：

```text
d_t = r_new,t - r_base,t
IR_diff = mean(d) / std(d) * sqrt(252)
NW t    = mean(d) / NeweyWestSE(d)
```

相比把所有观测压成 8 个窗口夏普值，配对日频保留了全部时间信息；Newey-West 修正日收益的序列相关。

> 注意：如果滚动测试窗口彼此重叠（策略代码里 `step < test_size`），需额外谨慎解释统计显著性；本项目默认生成非重叠测试窗口。

### 2. N 窗口夏普只作为诊断

对 N 个窗口的夏普差值：

```text
SE = std(delta_sharpes) / sqrt(N)
95% 阈值 = t_{0.975, N-1} * SE
```

N=8 时自由度为 7，临界 t 为 2.365。窗口数少导致 SE 大、阈值宽，很多差异无法识别。

### 3. 多重检验

按年份、市场状态、行业反复寻找显著结果时：

```python
from aqbt_eval import multiple_testing_correction

adj = multiple_testing_correction(p_values, method="bh", alpha=0.05)
print(adj["adjusted_p_values"], adj["rejected"])
```

支持 Bonferroni 与 Benjamini-Hochberg FDR。

### 4. 成本、换手、容量

- 毛超额为正不等于可交易；
- 用换手与往返成本的敏感性表判断盈亏平衡成本；
- 将成本拆成固定价差下限与冲击项，反解目标成本下的容量；
- 明确标记容量模型为“示意模型”，不假装有精确交易成本校准。

### 5. Walk-forward 与黄金回归

- 每个窗口只在训练集上训练，训练截止日严格早于测试开始日；
- 重构量化代码时，用产物指纹比对“行为是否一致”；
- 两者配合，分别防时间泄漏和防重构悄悄改变结果。

完整方法与公式说明见 [`docs/methodology.md`](docs/methodology.md)。

---

## 项目结构

```text
aqbt-eval/
├── README.md
├── pyproject.toml
├── Makefile
├── LICENSE
├── src/aqbt_eval/
│   ├── __init__.py
│   ├── evaluation.py    # 配对检验、NW、窗口诊断、功效、多重检验
│   ├── metrics.py       # 绩效指标
│   ├── costs.py         # 成本/换手/容量模型
│   ├── splits.py        # Walk-forward 切分
│   ├── fingerprints.py  # 黄金指纹
│   ├── demo.py          # 合成 Demo 与 HTML 报告
│   ├── cli.py           # aqbt CLI
│   └── __main__.py
├── tests/
│   ├── test_evaluation.py
│   ├── test_metrics.py
│   ├── test_costs.py
│   ├── test_splits.py
│   ├── test_fingerprints.py
│   └── test_cli_demo.py
├── docs/
│   └── methodology.md
├── examples/
│   └── quickstart.py
└── .github/workflows/ci.yml
```

---

## 测试与 CI

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# 或
make test
```

当前：

```text
Ran 29 tests
OK
```

覆盖：

- Newey-West 公式逐项校验；
- 配对日频检验、重复日期去重、窗口边界；
- 窗口夏普功效与阈值；
- Bonferroni / BH 多重检验；
- 绩效指标已知数值与基准统计；
- 成本敏感性、盈亏平衡成本、换手统计；
- 平方根冲击模型与容量反解；
- rolling / expanding walk-forward 无泄漏；
- 黄金指纹精确/容差比对；
- Demo 合成故事与 CLI 子命令。

GitHub Actions 在 Python 3.10 / 3.12 下运行测试与 Demo，并上传 Demo 报告产物。

---

## 边界与设计取舍

| 不做 | 原因 |
| :-- | :-- |
| 数据下载、供应商 SDK | 评估工具只接收用户自己的净值/收益/换手数据 |
| 因子库、特征工程、ML 模型 | 本项目刻意保持策略无关，不讨论“怎么选股” |
| 完整组合回测引擎 | 只开源评估层；不重新造交易执行引擎 |
| 真实策略/真实数据 | Demo 与测试全部使用合成数据，避免泄露私有研究 |
| 精确撮合/券商成本模型 | 容量模型是透明示意，非校准模型 |
| p 值的精确小样本推断 | Newey-West p 值使用正态近似；小样本应优先看阈值和效应量，必要时自行做 bootstrap/置换检验 |

补充限制：

- 配对检验假设两条净值曲线在同一 `(window, date)` 对齐；若日期/窗口命名不一致，请先统一；
- 窗口数很少时，任何检验功效都有限，不要用“不显著”直接证明“无效果”；
- `tracemalloc` 无关，本项目不测内存；成本模型参数需要用户按自己的执行环境校准；
- 本项目不是投资建议。

---

## 与其他项目的关系

- 姊妹项目 [`aqdata-quality`](../aqdata_quality/) 解决**数据质量与 Point-in-Time 清洗**；
- `aqbt-eval` 解决**回测结果评估与统计纪律**；
- 两个项目都坚持：合成数据 Demo、清晰测试、明确边界、不携带私有策略与数据。

---

## License

MIT。详见 [`LICENSE`](LICENSE)。
