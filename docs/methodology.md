# 方法论说明

本文记录 `aqbt-eval` 的统计与评估口径。所有公式都可以在源码中找到对应实现。

---

## 1. 配对日频检验（主判据）

### 1.1 数据对齐

输入是两条策略的净值曲线，每条曲线可以包含多个滚动窗口：

```text
DataFrame 列：window, date, capital（capital 也接受 equity/nav/value）
```

处理规则：

1. 每个窗口内按日期排序；
2. 同一 `(window, date)` 如有重复，保留最后一行（通常是扣除调仓成本后的当日收盘净值）；
3. 日收益在每个窗口内独立计算：`pct_change` 不跨窗口；
4. 两条曲线在 `(window, date)` 上做 inner join；
5. 配对日收益差：

```text
d_t = r_new,t - r_base,t
```

### 1.2 统计量

```text
mean_diff = mean(d)
std_diff  = std(d, ddof=1)
IR_diff   = mean_diff / std_diff * sqrt(trading_days)

普通 t    = mean_diff / (std_diff / sqrt(n))
Newey-West t = mean_diff / NW_SE(d)
```

有效观测数 `n` 是配对后的交易日数，而不是窗口数。这就是配对日频检验比“N 个窗口夏普均值”功效更高的主要原因。

### 1.3 Newey-West HAC 标准误

对中心化后的序列 `e_t = d_t - mean(d)`：

```text
g_0 = (1/n) * Σ e_t²
g_k = (1/n) * Σ e_t e_{t-k}
S   = g_0 + 2 * Σ_{k=1..L} (1 - k/(L+1)) * g_k
NW_SE = sqrt(S / n)
```

其中 `L` 是滞后阶数（默认 5）。Bartlett 权重保证 `S` 非负定型。

注意：

- `n < 10` 时返回 NaN；
- p 值使用正态近似 `erfc(|t|/sqrt(2))`；
- 滞后阶数可按数据频率和自相关结构调整；
- 强自相关或结构突变下应额外做稳健性检验（bootstrap、置换、分样本）。

---

## 2. N 窗口夏普均值及其功效问题

只做诊断，不作为主判据。

### 2.1 窗口夏普

```text
Sharpe_w = (mean(r_w) - rf_daily) / std(r_w, ddof=1) * sqrt(trading_days)
```

### 2.2 窗口均值差的检验

给定 N 个窗口的夏普差值 `delta_w`：

```text
mean_delta = mean(delta)
se_delta   = std(delta, ddof=1) / sqrt(N)
t          = mean_delta / se_delta
threshold  = t_{1-alpha/2, N-1} * se_delta
```

`N=8` 时自由度 7，双侧 95% 临界值为 2.365。窗口数少 → SE 大 → 阈值宽，因此大量真实差异无法与噪声区分。

Demo 合成数据刻意展示：

- 配对日频能显著识别小幅平均优势；
- 同样的差异在 8 窗口夏普均值下落在噪声区间里。

这是演示统计功效差异，不意味着“配对日频总能得到显著结果”。

---

## 3. 多重检验校正

按年份、行业、市场状态等分组反复寻找显著结果会放大假阳性。`multiple_testing_correction` 支持：

### Bonferroni

```text
p_adj_i = min(1, p_i * m)
```

控制族错误率（FWER），较为保守。

### Benjamini-Hochberg（BH）

将 p 值升序排列：

```text
p_adj_(i) = min(1, min_{j >= i} (p_(j) * m / j))
```

控制错误发现率（FDR）。输入中的 NaN 会被保留为 NaN，且不计入有效检验数 `m`。

---

## 4. 绩效指标

`performance_metrics` 的定义：

| 指标 | 定义 |
| :-- | :-- |
| `total_return` | 期末 / 期初 - 1 |
| `annual_return` | `(1 + total_return)^(trading_days / n_returns) - 1` |
| `annual_vol` | 日收益样本标准差（ddof=1）× `sqrt(trading_days)` |
| `sharpe` | `(mean(r) - rf_daily) / std(r) * sqrt(trading_days)` |
| `sortino` | 超额均值 / 下行偏差 × `sqrt(trading_days)`；下行偏差 = `sqrt(mean(min(excess, 0)^2))` |
| `max_drawdown` | `min(equity / running_max - 1)`，负数 |
| `calmar` | `annual_return / abs(max_drawdown)` |
| `var_95` | 日收益 5% 分位数 |
| `cvar_95` | 日收益 ≤ VaR95 的均值 |
| `win_rate` | 日收益 > 0 的比例 |
| `profit_factor` | 正收益之和 / 负收益绝对值之和（**日收益口径**，非逐笔交易口径） |
| `skew` | 日收益偏度 |
| `beta` | 策略与基准的日收益协方差 / 基准方差 |
| `alpha_annual` | `(mean(r_s - rf_d) - beta * mean(r_b - rf_d)) * trading_days` |
| `tracking_error` | 主动收益标准差 × `sqrt(trading_days)` |
| `information_ratio` | 主动收益均值 / 主动收益标准差 × `sqrt(trading_days)` |
| `correlation` | 策略与基准日收益相关系数 |

说明：

- 当分母为 0 或样本不足时，指标返回 `None`，保证 JSON 可序列化；
- `trade_log` 逐笔统计不在本工具包范围（它只接收净值曲线）；
- 若基准与策略均为 DatetimeIndex，按日期 inner join；否则使用尾部对齐。

---

## 5. 成本与换手敏感性

### 5.1 成本口径

```text
net_return_t = strategy_return_t - turnover_t * round_trip_cost
```

`turnover_t` 是第 t 期的单边换手（被替换的仓位比例，1.0 表示全换仓）。每单位换手支付一次往返成本 `round_trip_cost`。

复合口径：

```text
strategy_net_cum = Π(1 + net_return_t) - 1
benchmark_cum    = Π(1 + benchmark_return_t) - 1
net_excess       = strategy_net_cum - benchmark_cum
cost_drag        = gross_strategy_cum - strategy_net_cum
```

### 5.2 盈亏平衡成本

在 `turnover > 0` 且零成本毛超额 > 0 时，用二分法求解：

```text
Π(1 + r_t - turnover_t * c) - 1 = Π(1 + b_t) - 1
```

无正根（例如零成本也跑不赢基准）时返回 `None`。

### 5.3 换手统计

`turnover_summary` 返回均值、中位数、p25、p75、最大值：

```text
annualized_one_way    = mean_turnover * periods_per_year
annualized_round_trip = annualized_one_way * 2
```

---

## 6. 示意性容量模型

不是券商撮合模型，也没有用真实成交数据校准。

### 6.1 单笔成本

```text
participation = trade_value / ADV
cost_side_bps = half_spread_bps + impact_coeff * daily_vol * sqrt(participation) * 10000
round_trip_bps = 2 * cost_side_bps
```

参数：

- `half_spread_bps`：单边半价差，默认 5bp；
- `impact_coeff`：冲击系数；
- `daily_vol`：日收益波动率（小数，例如 0.03 表示 3%）；
- `adv`：日均成交额；
- `trade_value`：交易金额。

### 6.2 反解容量

给定目标往返成本 `target_round_trip_bps`：

```text
impact_budget_side = target_round_trip_bps / 2 - half_spread_bps
```

若 `impact_budget_side <= 0`，容量为 0；否则：

```text
participation = (impact_budget_side / (impact_coeff * daily_vol * 10000))²
capacity_value = participation * ADV
```

`capacity_report` 对一组股票的参考交易额成本与目标成本容量给出 p25 / p50 / p75。

实际使用时必须用真实价差、成交冲击和参与率约束进行校准。

---

## 7. Walk-forward 切分

`walk_forward_splits(dates, train_size, test_size, step=None, mode=..., require_full_test=True)`：

- `mode="rolling"`：每个 split 训练窗口长度固定为 `train_size`；
- `mode="expanding"`：训练窗口从第一个日期开始不断扩张；
- `step` 默认等于 `test_size`，此时测试窗口不重叠；
- 所有 split 均满足 `train_end < test_start`；
- `require_full_test=True` 时只保留完整测试窗口。

注意：若显式传入 `step < test_size`，测试窗口会重叠，这会改变样本独立性与统计推断；不要把互相重叠的窗口视为独立样本。

---

## 8. 黄金指纹

量化代码重构时，单元测试通常不足以证明“行为完全没变”。黄金指纹把已有产物压缩成稳定摘要：

```text
n / first / last / mean / std / sha256(rounded values)
```

两种比对模式：

- 精确模式（默认）：比较观测数与确定性哈希；
- 容差模式（`rtol` / `atol`）：比较多线程训练中允许有微小浮点误差的摘要。

表格指纹：

- 可选 `key_cols` 先按关键列排序；
- 列按字母序重排；
- 非数值列不参与数值哈希；
- 日期列额外记录 `first` / `last`；
- 数值缺失用固定哨兵值写入哈希。

建议：只在确认基线正确后冻结指纹；基线文件随代码进入版本控制，但要确保基线数据可公开、可复现。

---

## 9. 常见误用

1. 把“不显著”直接当成“没有效果”——可能只是功效不足；
2. 只看 `t_nw` 不看效应量和经济意义；
3. 用重叠窗口或多个分组反复试验却不做多重检验校正；
4. 忽略成本/换手，把毛超额当成可交易收益；
5. 拿未经校准的容量模型当成真实容量承诺；
6. 用合成 Demo 的数值证明真实策略有效——Demo 只演示方法。

---

## 10. 参考文献与概念

- Newey, W. K., & West, K. D. (1987). *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*.
- Benjamini, Y., & Hochberg, Y. (1995). *Controlling the False Discovery Rate*.
- Lo, A. W. (2002). *The Statistics of Sharpe Ratios*.
- Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio*（关于多重检验与选择偏差）。
