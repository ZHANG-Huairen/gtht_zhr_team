# 基于多股票盘口微观结构与双路时序表征的高频收益预测模型研究

作者：翁启睿（队长）、张怀仁、夏斯远

## 摘要

本文研究如何利用五只股票 `A/B/C/D/E` 的 500ms 级盘口、委托和成交数据，预测目标股票 `E` 的未来 5 分钟收益率。考虑到训练样本仅覆盖 5 个交易日，本文不采用重型端到端深度模型，而是构建“手工因子 + 双路 GRU 表征 + LightGBM 回归”的两阶段框架。具体而言，首先围绕 `E` 提取盘口状态、订单流、成交流、多尺度收益率、波动率、滚动状态和形态特征；其次利用 `A-D` 构造板块收益、分歧、广度、相对价值与跟随强度等横截面因子；然后将 `E` 的核心状态序列和板块聚合序列分别输入双路 `GRU` 编码器，经门控融合得到低维潜在表示；最后将手工因子和潜在表示拼接，输入 `LightGBM` 输出预测值。

完整研究中依次验证了 `alpha_only`、`full_v1`、`dual_stream_gru_lgbm`、`tiny_seq_gru_lgbm` 与 `xsy_dual_lgbm` 五条路线。结果表明，真正决定指标上限的首先是与 5 分钟标签对齐的长窗口状态因子，而结构合理的双流序列表征能够在手工因子之上提供额外增益。最终提交版本 `xsy_dual_lgbm` 共使用 `236` 个特征，其中手工因子 `203` 个、潜在特征 `33` 个，离线阶段的 `mean_daily_ic=0.1535`、`oof_ic=0.1164`、`ic_ir=2.6801`，在预测力、稳定性与收益画像之间取得了较好平衡。当前提交目录采用 `main.py + utils.py` 的模块化推理结构；本文中关于训练、验证和参数的说明，来自 notebook、训练脚本和模型元信息的还原。

**关键词：** 高频交易；盘口微观结构；特征工程；GRU；LightGBM；收益预测；信息系数

## 1. 问题定义与数据约束

任务是基于五只股票 `A/B/C/D/E` 的 Tick 级数据预测股票 `E` 的未来 5 分钟收益率。比赛核心指标是跨日平均 `IC`，因此模型应追求稳定的排序能力，而不是只在少数时间片获得极端收益。

训练集结构如下：

| 股票 | 天数 | 单文件行数 | 单文件列数 |
|---|---:|---:|---:|
| A | 5 | 27601 | 33 |
| B | 5 | 27601 | 33 |
| C | 5 | 27601 | 33 |
| D | 5 | 27601 | 33 |
| E | 5 | 27601 | 33 |

这带来三个直接约束：

1. 样本只有 5 天，重型深度模型很难稳定训练。
2. 原始频率是 `500ms`，而标签对应未来 `600` 个 step，即未来 `5min`，特征窗口必须向中长尺度延伸。
3. `A-D` 与 `E` 存在明显联动，因此问题不是单股预测，而是板块环境下的目标股预测。

![数据结构与板块联动](./report_assets/fig_data_constraints.png)

*图 1. 左图为 `E` 的 `Return5min` 跨日分布，右图为 `A-D` 与 `E` 的标签相关性。*

图 1 显示：一是标签跨日分布差异明显，验证必须按天切分；二是 `A-D` 与 `E` 的未来收益存在稳定相关性，板块信息应显式进入模型。

## 2. 策略框架

本项目采用“手工因子为主体、神经网络作增强、树模型做最终融合”的框架。

![策略流程图](../FlowChart.jpeg)

*图 2. 双路时序表征与 LightGBM 的混合框架。*

整体流程分为三层：

1. **人工特征层**：构造 `E` 的微观结构 alpha、`A-D` 的板块 beta、板块状态与相对价值特征。
2. **时序表征层**：将 `E` 的序列输入 `stock encoder`，将板块聚合序列输入 `sector encoder`，再经门控融合得到 `latent embedding`。
3. **回归层**：将手工因子和潜在表示拼接后输入 `LightGBM`，输出最终预测值。

这种设计的原因很直接：手工因子负责稳定、可解释的主信号；双路 `GRU` 只补充短序列动态模式；最终非线性组合交给 `LightGBM` 完成。对本题的小样本条件，这是比纯端到端深度学习更稳妥的路线。

## 3. 特征工程

### 3.1 标签与预处理

训练脚本将 `Return5min` 作为标签列，并在训练矩阵中重命名为 `target`。结合 `horizon_steps = 600` 和 `500ms` 频率，可将预测目标写为：

$$
y_t = \text{股票 }E\text{ 在未来 }600\text{ 个 }500\text{ms bar 内的收益率}
$$

训练脚本与提交脚本采用相同的数据清洗逻辑：

1. 按 `Time` 排序并去重；
2. 将时间列转为整数；
3. 以 `Time` 为键对五只股票做同步对齐；
4. 用时间间隔构造 `session_id`，避免跨段滚动；
5. 对派生特征执行 `inf -> NaN -> 0` 处理，并统一转为 `float32`。

### 3.2 `E` 的微观结构 alpha 因子

围绕目标股票 `E`，本文构造了盘口、流量、收益、波动率和状态五类特征。基础变量包括：

$$
\text{MidPrice}_t=\frac{\text{BidPrice1}_t+\text{AskPrice1}_t}{2},\quad
\text{Spread1}_t=\text{AskPrice1}_t-\text{BidPrice1}_t
$$

$$
\text{OBI}_{L1,t}=
\frac{\text{BidDepth1}_t-\text{AskDepth1}_t}{\text{BidDepth1}_t+\text{AskDepth1}_t}
$$

$$
\text{MicroPrice}_t=
\frac{\text{AskPrice1}_t\cdot \text{BidDepth1}_t+\text{BidPrice1}_t\cdot \text{AskDepth1}_t}
{\text{BidDepth1}_t+\text{AskDepth1}_t}
$$

在此基础上，进一步构造：

- 盘口状态类：`Spread1`、`RelativeSpread1`、`OBI_l1`、`OBI_l5`、`BookSlope`、`LiquidityL1/L5`、`MicroMinusMid`
- 订单流和成交流类：`OrderNumImb`、`OrderVolImb`、`TradeNumImb`、`TradeVolImb`、`TradeAmtImb`、`OrderPressure`
- 多尺度收益与波动率类：在 `2, 10, 20, 60, 120, 240, 360, 600` 个 step 上构造 `RetLast_k`、`RetMid_k`、`RV_k`
- 滚动状态类：对 `Spread1`、`OBI_l1`、`TradeVolImb` 等变量构造滚动均值和 `z-score`
- 形态与 regime 类：斜率、加速度、趋势一致性、波动率比值、持久性、翻转次数、冲击后漂移与反转

### 3.3 `A-D` 的板块与相对价值因子

`A-D` 不是独立预测对象，而是板块环境的载体。相关特征分三层构造：

1. **peer 层**：提取 `A-D` 各自的 `RetMid_k`、`OBI_l1`、`RelativeSpread1`、`OrderVolImb`、`TradeVolImb`
2. **sector 层**：对 `A-D` 求均值、标准差和正收益占比，例如

$$
\text{sector\_mean\_ret}_k=\frac{1}{4}\sum_{i\in\{A,B,C,D\}}\text{RetMid}_{i,k}
$$

3. **relative 层**：构造 `E` 相对板块的偏离与回归，例如

$$
E\_\text{minus\_sector\_ret}_k=
E\_\text{RetLast}_k-\text{sector\_mean\_ret}_k
$$

对应的关键特征包括 `sector_mean_ret_k`、`sector_std_ret_k`、`sector_pos_ret_ratio_k`、`sector_buy_pressure_ratio`、`E_minus_sector_ret_k`、`catchup_signal_k`、`sector_follow_score_k` 等。

### 3.4 因子规模

升级后的 `full_v1` 共使用 `203` 个手工因子：

| 因子家族 | 数量 |
|---|---:|
| alpha(E) | 99 |
| peer(A-D) | 48 |
| sector | 36 |
| relative | 17 |
| fusion | 7 |
| total | 203 |

其中最关键的升级是引入 `240/360/600` 的长窗口状态特征，以及 shape / persistence / regime 因子。这一步直接把特征时间尺度拉到了与 5 分钟标签更一致的范围。

## 4. 模型设计与训练

### 4.1 模型路线

项目中实际对比了五条路线：

| 模型 | 核心结构 | 结论 |
|---|---|---|
| `alpha_only` | `E` 自身手工因子 + LightGBM | 证明只看 `E` 不够 |
| `full_v1` | 升级后的手工因子 + LightGBM | 最强纯手工因子基线 |
| `dual_stream_gru_lgbm` | 手工因子 + 第一版双流 GRU + LightGBM | 收益激进，但 IC 不稳 |
| `tiny_seq_gru_lgbm` | 手工因子 + 轻量 sequence embedding + LightGBM | 中间态方案 |
| `xsy_dual_lgbm` | 手工因子 + xsy 口径双流 GRU + LightGBM | 最终提交版本 |

训练层面对比如下：

| 模型 | 特征数 | mean_ic | std_ic | oof_ic |
|---|---:|---:|---:|---:|
| `full_v1` | 203 | 0.1568 | 0.0880 | 0.1153 |
| `xsy_dual_lgbm` | 236 | 0.1535 | 0.0573 | 0.1164 |
| `tiny_seq_gru_lgbm` | 212 | 0.1305 | 0.0637 | 0.1065 |
| `dual_stream_gru_lgbm` | 212 | 0.1216 | 0.0696 | 0.0991 |

![训练层对比](./report_assets/fig_training_comparison.png)

*图 3. 四模型训练层比较。*

结论很清楚：手工因子是主体；双流结构本身有效，但只有在结构口径合理时才真正有增益。

### 4.2 `xsy_dual_lgbm` 的结构

`xsy_dual_lgbm` 在 `full_v1` 的 `203` 个手工因子基础上，再增加 `33` 个潜在特征。根据 checkpoint 反推出的双流结构如下：

| 组件 | 输入维度 | 隐层/输出维度 |
|---|---:|---:|
| stock_gru | 44 | 64 |
| sector_gru | 31 | 64 |
| gate_fc | 128 | 64 |
| fusion_fc | 64 | 32 |

若记两路隐藏状态为 $h_t^{(s)}$ 和 $h_t^{(m)}$，则门控融合写为：

$$
g_t=\sigma(W_g[h_t^{(s)};h_t^{(m)}]+b_g),\quad
h_t^{(fuse)}=\mathrm{ReLU}\big(W_f(g_t\odot h_t^{(s)}+(1-g_t)\odot h_t^{(m)})+b_f\big)
$$

最终总特征数为：

$$
236=203\text{（手工因子）}+33\text{（潜在特征）}
$$

需要强调的是，神经分支不是主体。它单独的平均验证 IC 约为 `0.0656`，显著弱于最终融合模型，因此其作用是增强而不是替代。

### 4.3 训练与验证设置

所有实验统一采用 `leave-one-day-out` 交叉验证：每次留出 1 天做验证，剩余 4 天训练。这样既符合时间顺序，也更接近真实样本外环境。

`LightGBM` 主体参数如下：

| 参数 | 数值 |
|---|---:|
| objective | huber |
| learning_rate | 0.05 |
| num_leaves | 31 |
| max_depth | 6 |
| min_data_in_leaf | 200 |
| feature_fraction | 0.85 |
| bagging_fraction | 0.8 |
| lambda_l1 | 0.5 |
| lambda_l2 | 5.0 |
| num_boost_round | 600 |
| early_stopping_rounds | 80 |

`xsy` 神经分支的核心参数为：

| 参数 | 数值 |
|---|---:|
| sequence_length | 10 |
| hidden_dim | 64 |
| fusion_dim | 32 |
| epochs | 3 |
| batch_size | 256 |
| learning_rate | 0.004 |
| weight_decay | 1e-4 |
| grad_clip | 5.0 |
| train_sample_stride | 16 |

这里的分工是明确的：`GRU` 负责最近 `5s` 左右的短序列表征，而 `120/240/360/600` 的慢变量主要由手工因子承担。

### 4.4 评价口径

研究阶段统一基于 `OOF` 预测进行诊断。核心指标分三类：

- 主指标：`mean_daily_ic`、`oof_ic`
- 稳定性指标：`daily_ic_std`、`ic_ir`
- 交易画像：`trade_count`、`hit_ratio`、`cumulative_pnl`、`max_drawdown`

其中 pseudo-backtest 的默认阈值为 `0.9 / 0.1`，入场后跳过 `600` 个 bar，以避免与 5 分钟标签重叠。它主要用于检验信号方向性，不单独作为最终选模依据。

## 5. 结果与分析

### 5.1 总体结果

完整回测总览如下：

| 模型 | full_period_ic | mean_daily_ic | daily_ic_std | ic_ir | trade_count | hit_ratio | cumulative_pnl | max_drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_v1` | 0.1153 | 0.1568 | 0.0880 | 1.7810 | 150 | 0.5400 | 0.1032 | -0.0937 |
| `xsy_dual_lgbm` | 0.1164 | 0.1535 | 0.0573 | 2.6801 | 159 | 0.5786 | 0.2250 | -0.1494 |
| `tiny_seq_gru_lgbm` | 0.1065 | 0.1305 | 0.0637 | 2.0497 | 151 | 0.5563 | 0.1109 | -0.0994 |
| `dual_stream_gru_lgbm` | 0.0991 | 0.1216 | 0.0696 | 1.7461 | 180 | 0.5889 | 0.3482 | -0.0844 |

这说明：

1. `full_v1` 是最强纯手工因子基线；
2. `xsy_dual_lgbm` 在 `mean_daily_ic` 只略低于 `full_v1` 的情况下，取得了更高的 `oof_ic` 和显著更高的 `ic_ir`；
3. 第一版 dual 的收益线更激进，但主指标偏弱，不适合作为最终主模型。

### 5.2 分日稳定性

`full_v1` 与 `xsy_dual_lgbm` 的分日 `IC` 如下：

| 验证日 | `full_v1` | `xsy_dual_lgbm` |
|---|---:|---:|
| Day 1 | 0.0358 | 0.0641 |
| Day 2 | 0.3022 | 0.2221 |
| Day 3 | 0.1879 | 0.2068 |
| Day 4 | 0.1441 | 0.1244 |
| Day 5 | 0.1140 | 0.1501 |

`full_v1` 的平均值更高，主要依赖 Day 2 的强表现；`xsy_dual_lgbm` 在 Day 1、Day 3 和 Day 5 更好，跨日波动更小，因此样本外稳定性更强。

### 5.3 重要因子与隐特征

![头部因子比较](./report_assets/fig_top_features.png)

*图 4. 四模型头部重要因子对比。*

头部重要因子稳定集中在以下几类：

- `E_OBI_l1_mean_600`
- `E_RV_600`
- `E_Spread1_mean_600`
- `E_TradeVolImb_mean_600`
- `B/C_RetMid_360/600`
- `E_minus_sector_ret_600`

这说明最终信号主要来自三个方向：`E` 自身的长窗口状态、板块中长周期联动，以及 `E` 相对板块的偏离与回归。另一方面，`xsy_latent_*` 里真正有显著 gain 的只有少数几维，说明神经分支更多在做补充和稳化，而不是主导预测。

### 5.4 时间与 regime 诊断

![四模型回测与诊断比较](./report_assets/fig_backtest_comparison.png)

*图 5. 四模型的分日 IC、分时段 IC、IC 曲线、regime IC 与时间对齐 pseudo PnL。*

主要观察如下：

1. `xsy_dual_lgbm` 的 `cumulative IC` 更平稳，不像第一版 dual 那样依赖少数强时段。
2. 中段交易时段更强，`11:00-11:30` 和 `13:00-13:30` 的 IC 明显高于开盘早段。
3. 强一致性、低价差环境下模型更有效，说明板块共振和流动性条件对信号发挥有明显影响。
4. 第一版 dual 的 `pseudo_pnl` 虽更高，但交易更激进；`xsy_dual_lgbm` 的收益画像更均衡。

为便于直接比较，最终版和手工因子基线的单模型诊断图如下：

![xsy 单模型诊断](../outputs/plots/diagnostics_xsy_dual_lgbm.png)

*图 6. `xsy_dual_lgbm` 单模型诊断图。*

![full_v1 单模型诊断](../outputs/plots/diagnostics_full_v1.png)

*图 7. `full_v1` 单模型诊断图。*

### 5.5 为什么最终选择 `xsy_dual_lgbm`

最终提交 `xsy_dual_lgbm`，原因不是它在每个指标上都第一，而是它最均衡：

1. 与 `full_v1` 的 `mean_daily_ic` 差距很小，仅约 `0.0033`
2. `oof_ic` 更高，整体泛化更强
3. `daily_ic_std` 最低、`ic_ir` 最高，跨日稳定性最好
4. 时间对齐 `pseudo_pnl` 明显高于 `full_v1`
5. 结构上与既定双流思路最一致

因此，它比“只在单一维度更强”的模型更适合作为最终提交版本。

## 6. 提交脚本说明

最终提交代码采用 `main.py + utils.py` 结构，特点如下：

1. 单文件、自包含，不依赖项目中的其他 Python 文件；
2. 内嵌模型参数、特征列表和标准化参数；
3. 执行与训练阶段一致的数据清洗、时间对齐和特征构造；
4. 输出严格遵循示例接口，写为 `Time,Predict` 两列。

换言之，比赛阶段提交的是稳定可运行的推理脚本，训练和评估过程由主工程与 notebook 提供支撑。

## 7. 结论

本文构建了一套面向目标股票 `E` 的高频收益预测框架。研究结果表明：

1. 对齐 5 分钟标签的长窗口状态因子，是提升主指标的关键；
2. `A-D` 提供的板块联动与相对价值信息，是 `E` 可预测性的核心来源之一；
3. 在小样本高频场景下，“手工因子 + 轻量神经表征 + 树模型”的混合方案优于纯端到端深度学习；
4. `xsy_dual_lgbm` 在预测力、稳定性和收益画像之间取得了最均衡的表现，因此被选为最终提交模型。

## 参考文献

[1] Hasbrouck J. Empirical Market Microstructure: The Institutions, Economics, and Econometrics of Securities Trading[M]. New York: Oxford University Press, 2007.  
[2] de Prado M L. Advances in Financial Machine Learning[M]. Hoboken: Wiley, 2018.  
[3] Ke G, Meng Q, Finley T, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree[J]. Advances in Neural Information Processing Systems, 2017, 30: 3146-3154.  
[4] Cho K, van Merrienboer B, Gulcehre C, et al. Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation[EB/OL]. arXiv, 2014.  
[5] Cartea A, Jaimungal S, Penalva J. Algorithmic and High-Frequency Trading[M]. Cambridge: Cambridge University Press, 2015.  
