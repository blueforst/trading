# p25_carry_wide_5y — 阶段五支柱 B（Delta 中性期现资金费率套利）样本外报告

- run_id：`p25_carry_wide_5y`
- 数据：`outputs/p25_dev_carry_5y_panels/panel`，永续 12,377,006 行 / 667 个合约，现货 13,717,804 行 / 473 个现货对
- 面板读取：2020-07-01 00:00 ~ 2026-05-31 23:00 UTC；样本外窗口：2021-03-01 00:00 ~ 2026-05-31 23:00 UTC（1918 天，63 次月初套利池刷新）。样本外起点之前的数据只作指标与 30 日 ADV 预热
- 规则：8H · Top 30 套利池 · 最多 8 对 × 8% · 现货上限 60% · 上市满 180 天
- 成本：永续单边 0.080% / 现货单边 0.100%（压力测试永续 0.05% / 0.08% / 0.10% / 0.15%，现货 = 1.25 ×）+ 真实资金费率

## 样本外表现（基准成本档 + 真实资金费率）

绩效指标在日权益序列（UTC 每日 23:00）上计算，每年按 365 天年化；小时级最大回撤另按逐小时权益计算（含初始权益点）。

| 总收益 | 年化 | 年化波动 | 夏普 | 索提诺 | 最大回撤 | 小时级最大回撤 | Calmar | 日胜率 | realized BTC beta | BTC 日收益相关系数 | 交易日数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25.90% | 4.48% | 1.06% | 4.14 | 1.84 | -1.68% | -3.13% | 2.66 | 34.6% | -0.000 | -0.021 | 1918 |

## 费率压力测试（永续单边 / 现货单边；各档均已扣除真实资金费率）

四档成本：现货单边 = 1.25 × 永续单边。每一档都独立重跑完整账本。Maker 专项档：常规调仓永续 0.03% / 现货 0.075%，紧急平仓（期现脱锚、缺线强平、保证金减半）永续 0.08% / 现货 0.10%。

| 档位 | 永续单边 | 现货单边 | 总收益 | 年化 | 年化波动 | 夏普 | 最大回撤 | Calmar | 已平仓配对数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0500% | 0.0500% | 0.0625% | 26.86% | 4.63% | 1.05% | 4.30 | -1.67% | 2.77 | 73 |
| 0.0800% | 0.0800% | 0.1000% | 25.90% | 4.48% | 1.06% | 4.14 | -1.68% | 2.66 | 73 |
| 0.1000% | 0.1000% | 0.1250% | 24.41% | 4.24% | 1.06% | 3.93 | -1.69% | 2.51 | 73 |
| 0.1500% | 0.1500% | 0.1875% | 22.81% | 3.99% | 1.08% | 3.64 | -1.72% | 2.32 | 73 |
| Maker | 0.0300% | 0.0750% | 26.72% | 4.61% | 1.06% | 4.27 | -1.68% | 2.74 | 73 |

## 逐配对统计与损益来源（基准成本档）

只计已平仓的配对段；净损益 = 基差损益 + 资金费率收支 − 四条腿费用，单位为初始净值，资金费 + 为收入、- 为付息。四腿成交额倍数 = Σ(四条腿成交额 / 成交前一小时权益)。期末持仓净敞口 = 未平仓配对的浮动损益 + 资金费 − 已付费用。

| 项目 | 取值 |
| --- | --- |
| 已平仓配对段数 | 73 |
| 期末未平仓 | 0 |
| 胜率 | 89.0411% |
| 平均持仓小时 | 1536.9452 |
| 中位持仓小时 | 1000.0000 |
| 常规退出 / 期现脱锚 / 缺线强平 | 70 / 0 / 3 |
| 已平仓段内的保证金减半次数 | 46 |
| 平均单配对权重 | 7.5000% |
| 四腿成交额倍数 | 22.9692 |
| 月均单边换手 | 36.4591% |
| 累计基差损益（已平仓） | -1.8123% |
| 累计资金费率收支（已平仓） | 30.1182% |
| 累计现货费用（已平仓） | 1.3378% |
| 累计永续费用（已平仓） | 1.0726% |
| 已平仓累计净损益 | 25.8956% |
| 期末持仓净敞口 | 0.0000% |
| 资金费收入 / 费前损益 | 1.0640 |

## 账户与保证金（基准成本档）

期货保证金率 = Futures_Equity / Perp_Gross_Notional（Futures_Equity = USDT_Cash + 全部永续浮盈）；盘后低于 30% 时下一小时开盘把全部配对减半。现货占用率 = 现货市值 / 总权益。

| 项目 | 取值 |
| --- | --- |
| 全程最低期货保证金率 | 0.2613 |
| 平均期货保证金率（有永续仓位的小时） | 7.0863 |
| 保证金警戒的小时数 | 6 |
| 全程保证金减半次数 | 46 |
| 平均现货占用率 | 15.4955% |
| 最高现货占用率 | 79.3032% |
| 最高永续名义杠杆 | 0.7922 |
| 最低期货保证金权益 | 0.2362 |
| 最低总权益 | 0.9989 |
| 资产负债表恒等式最大误差 | 0.0000 |

## 分年度净值倍数（基准成本档）

倍数 = 区间末权益 / 区间首权益（首年年初取初始权益）；全期 = 各区间连乘。

| 区间 | 天数 | 净值倍数 | 起始日 | 截止日 |
| --- | --- | --- | --- | --- |
| 2021-03~12 | 306 | 1.1538x | 2021-03-01 | 2021-12-31 |
| 2022 | 365 | 1.0015x | 2022-01-01 | 2022-12-31 |
| 2023 | 365 | 1.0378x | 2023-01-01 | 2023-12-31 |
| 2024 | 366 | 1.0639x | 2024-01-01 | 2024-12-31 |
| 2025 | 365 | 0.9864x | 2025-01-01 | 2025-12-31 |
| 2026-01~05 | 151 | 1.0004x | 2026-01-01 | 2026-05-31 |
| 全期 | 1918 | 1.2590x | 2021-03-01 | 2026-05-31 |

## 分年度明细：开仓与持仓、资金费率收支、四腿费用、现货占用率（基准成本档）

开仓段数与平均持仓按开仓时刻所在年度统计；资金费率收支与四腿费用是该年度逐小时流量的合计，单位为初始净值，资金费 + 为收入；现货占用率 = 现货市值 / 总权益，取该年度逐小时的平均与最高。

| 年度 | 开仓段数 | 已平仓段数 | 开仓配对的平均持仓天数 | 资金费率收支 | 四腿费用 | 平均现货占用率 | 最高现货占用率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 28 | 23 | 65.3 | 16.151% | 0.814% | 40.93% | 77.38% |
| 2022 | 0 | 5 | - | 0.206% | 0.042% | 1.96% | 35.40% |
| 2023 | 25 | 17 | 81.0 | 4.840% | 0.744% | 20.00% | 79.30% |
| 2024 | 17 | 22 | 46.4 | 8.434% | 0.679% | 23.67% | 78.34% |
| 2025 | 2 | 5 | 5.4 | 0.444% | 0.096% | 1.02% | 17.87% |
| 2026 | 1 | 1 | 20.7 | 0.044% | 0.034% | 0.98% | 8.25% |

## 逐配对贡献（净损益最高的前 10 个，基准成本档）

只计已平仓的配对段；单位为初始净值，+ 为收入。

| 永续合约 | 交易段数 | 基差损益 | 资金费率收支 | 四腿费用 | 累计净损益 | 胜率 | 平均持仓小时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FET/USDT:USDT | 2 | -0.01% | 2.42% | 0.12% | 2.29% | 100.0% | 2548.0 |
| XRP/USDT:USDT | 1 | -0.03% | 2.12% | 0.04% | 2.05% | 100.0% | 1944.0 |
| SXP/USDT:USDT | 2 | -0.01% | 2.08% | 0.07% | 2.01% | 100.0% | 1524.0 |
| XLM/USDT:USDT | 1 | -0.01% | 1.35% | 0.03% | 1.32% | 100.0% | 1912.0 |
| 1000SHIB/USDT:USDT | 4 | 0.02% | 1.39% | 0.14% | 1.27% | 100.0% | 1814.0 |
| BLZ/USDT:USDT | 1 | -0.01% | 1.27% | 0.04% | 1.22% | 100.0% | 4968.0 |
| STMX/USDT:USDT | 1 | 0.01% | 1.14% | 0.04% | 1.12% | 100.0% | 4816.0 |
| FTM/USDT:USDT | 3 | 0.10% | 1.05% | 0.11% | 1.05% | 100.0% | 1307.3 |
| DOT/USDT:USDT | 1 | -0.01% | 1.07% | 0.03% | 1.04% | 100.0% | 2288.0 |
| LINK/USDT:USDT | 1 | -0.01% | 1.04% | 0.03% | 1.01% | 100.0% | 1912.0 |

## 月度 Top 30 套利池（按 min(ADV) 降序；单位亿美元）

每月只按月初前 30 天历史上 ADV ≥ 0.2 亿（永续）/ 0.1 亿（现货）、永续上市满 180 天、缺线率 ≤ 5%、价格比中位数 ∈ [0.85, 1.15] 筛选，取前 30；掉出套利池的已持仓不强平，只是当月不能新开仓。

| 月初 | 成员（永续合约） | min(ADV_perp, ADV_spot) |
| --- | --- | --- |
| 2021-03 | BTC, ETH, BNB, XRP, ADA, DOGE, DOT, LTC, LINK, BCH, XLM, EOS, SXP, TRX, VET, ATOM, IOST, DASH, NEO, ALGO, ONT, YFI, ETC, ZEC, IOTA, CRV, XTZ, OMG, ZRX, QTUM | 40.4 / 19.5 / 13.8 / 9.0 / 8.6 / 7.6 / 5.1 / 3.4 / 2.5 / 2.2 / 2.1 / 2.1 / 1.6 / 1.5 / 1.1 / 1.1 / 0.9 / 0.9 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 |
| 2021-04 | BTC, ETH, BNB, ADA, XRP, DOT, ENJ, THETA, LTC, VET, SXP, TRX, LINK, UNI, DOGE, EOS, AVAX, ONT, SUSHI, XLM, STORJ, BCH, FTM, ALGO, BAT, ZIL, ATOM, IOST, CRV, NEO | 36.8 / 12.9 / 9.9 / 6.3 / 3.5 / 3.2 / 2.5 / 2.3 / 2.0 / 1.7 / 1.5 / 1.4 / 1.4 / 1.3 / 1.1 / 1.0 / 1.0 / 0.9 / 0.9 / 0.8 / 0.8 / 0.8 / 0.7 / 0.6 / 0.6 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 |
| 2021-05 | BTC, DOGE, BNB, ETH, XRP, ADA, TRX, VET, DOT, LTC, FIL, EOS, BCH, LINK, SXP, XLM, MATIC, SOL, NEO, ETC, THETA, ENJ, UNI, ONT, IOST, QTUM, AVAX, AAVE, ATOM, FTM | 37.9 / 27.6 / 21.1 / 21.0 / 20.2 / 5.8 / 5.3 / 4.8 / 4.2 / 4.2 / 3.9 / 3.4 / 2.8 / 2.7 / 2.4 / 2.3 / 2.1 / 2.0 / 2.0 / 1.9 / 1.9 / 1.6 / 1.5 / 1.5 / 1.1 / 1.1 / 1.0 / 0.9 / 0.9 / 0.9 |
| 2021-06 | BTC, ETH, DOGE, BNB, XRP, ADA, MATIC, ETC, EOS, DOT, LTC, LINK, VET, BCH, TRX, SOL, XLM, SXP, FIL, AAVE, THETA, UNI, SUSHI, ONT, NEO, RLC, QTUM, ZEC, FTM, OMG | 50.8 / 48.8 / 37.2 / 19.2 / 16.1 / 14.8 / 13.3 / 11.2 / 8.0 / 7.7 / 6.4 / 4.6 / 4.4 / 4.4 / 3.3 / 3.2 / 2.8 / 2.2 / 2.2 / 2.0 / 1.9 / 1.8 / 1.7 / 1.6 / 1.6 / 1.5 / 1.5 / 1.4 / 1.4 / 1.2 |
| 2021-07 | BTC, ETH, BNB, DOGE, ADA, MATIC, XRP, DOT, SOL, VET, LINK, FIL, THETA, LTC, ETC, EOS, KSM, TRX, SXP, BCH, RUNE, UNI, XLM, AAVE, FTM, SUSHI, CRV, KAVA, NEO, WAVES | 34.2 / 21.4 / 9.3 / 8.4 / 5.4 / 5.2 / 5.1 / 3.4 / 2.3 / 2.0 / 1.9 / 1.8 / 1.6 / 1.4 / 1.4 / 1.2 / 1.0 / 0.9 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 |
| 2021-08 | BTC, ETH, AXS, BNB, DOGE, XRP, ADA, MATIC, DOT, LINK, THETA, SOL, ETC, SAND, EOS, LUNA_OLD, AAVE, FIL, LTC, VET, RUNE, CHZ, UNI, BCH, ENJ, TRX, SUSHI, COMP, ATOM, SNX | 19.8 / 14.5 / 5.3 / 4.2 / 3.0 / 2.6 / 2.2 / 1.9 / 1.7 / 1.1 / 1.0 / 1.0 / 1.0 / 0.9 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 |
| 2021-09 | BTC, ETH, ADA, DOGE, XRP, BNB, SOL, DOT, AXS, MATIC, LUNA_OLD, AVAX, FIL, LINK, ETC, VET, EOS, LTC, THETA, CHZ, FTM, RUNE, SAND, TRX, ATOM, BCH, UNI, KAVA, SUSHI, SXP | 24.0 / 21.2 / 8.4 / 6.7 / 6.7 / 6.4 / 4.3 / 3.8 / 3.6 / 2.6 / 2.3 / 2.2 / 1.8 / 1.7 / 1.7 / 1.4 / 1.3 / 1.2 / 1.2 / 1.1 / 0.9 / 0.9 / 0.9 / 0.9 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 |
| 2021-10 | BTC, ETH, SOL, ADA, DOT, AVAX, BNB, XRP, FTM, FIL, LUNA_OLD, ATOM, DOGE, LINK, ALGO, MATIC, LTC, TRX, NEAR, AXS, EOS, OMG, XTZ, VET, THETA, SRM, ETC, CELR, COTI, EGLD | 23.4 / 19.1 / 12.3 / 7.3 / 5.9 / 5.8 / 5.3 / 5.3 / 4.6 / 4.2 / 3.4 / 2.9 / 2.8 / 2.4 / 2.3 / 2.3 / 1.9 / 1.7 / 1.6 / 1.5 / 1.5 / 1.4 / 1.4 / 1.3 / 1.3 / 1.2 / 1.2 / 1.2 / 1.1 / 1.1 |
| 2021-11 | BTC, ETH, DOGE, SOL, BNB, DOT, XRP, FTM, MANA, ADA, AXS, FIL, MATIC, LUNA_OLD, AVAX, TRX, LINK, OMG, ONE, ATOM, CHZ, LTC, SAND, VET, THETA, NEAR, EOS, ALGO, ETC, XTZ | 29.0 / 17.6 / 7.3 / 6.3 / 5.4 / 4.9 / 4.7 / 4.5 / 3.5 / 3.2 / 3.2 / 2.7 / 2.6 / 2.4 / 2.1 / 1.8 / 1.7 / 1.6 / 1.5 / 1.3 / 1.3 / 1.3 / 1.2 / 1.1 / 1.1 / 1.0 / 1.0 / 0.9 / 0.9 / 0.8 |
| 2021-12 | BTC, ETH, 1000SHIB, SAND, MANA, BNB, SOL, DOT, LRC, XRP, AVAX, ADA, DOGE, LTC, FIL, OMG, FTM, TRX, CHR, LUNA_OLD, CHZ, ALICE, VET, MATIC, LINK, ENJ, AXS, ALGO, EGLD, ICP | 26.1 / 18.7 / 12.3 / 10.1 / 8.7 / 7.9 / 5.1 / 4.8 / 4.8 / 4.7 / 4.3 / 3.7 / 3.5 / 2.8 / 2.6 / 2.6 / 2.5 / 2.1 / 2.0 / 1.9 / 1.9 / 1.7 / 1.7 / 1.7 / 1.7 / 1.5 / 1.5 / 1.3 / 1.3 / 1.1 |
| 2022-01 | BTC, ETH, LUNA_OLD, BNB, MATIC, SAND, 1000SHIB, SOL, XRP, AVAX, DOT, ADA, DOGE, MANA, FTM, NEAR, FIL, LINK, TRX, LTC, ATOM, CRV, EGLD, EOS, SUSHI, BTT, AXS, ICP, LRC, VET | 19.4 / 16.8 / 5.3 / 5.3 / 4.9 / 4.0 / 3.8 / 3.6 / 3.3 / 3.2 / 2.8 / 2.7 / 2.3 / 2.3 / 1.8 / 1.8 / 1.7 / 1.4 / 1.1 / 1.0 / 1.0 / 1.0 / 0.9 / 0.9 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 |
| 2022-02 | BTC, ETH, FTM, BNB, LUNA_OLD, SOL, ADA, ATOM, DOT, LINK, NEAR, SAND, MATIC, 1000SHIB, XRP, DOGE, AVAX, ICP, CRV, ONE, MANA, FIL, TRX, LTC, THETA, LRC, AXS, ALGO, VET, SUSHI | 16.8 / 13.3 / 4.9 / 4.2 / 4.0 / 2.7 / 2.7 / 2.7 / 2.4 / 2.3 / 2.3 / 2.3 / 2.1 / 2.1 / 1.9 / 1.8 / 1.6 / 1.3 / 1.2 / 1.2 / 1.2 / 0.9 / 0.9 / 0.7 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 |
| 2022-03 | BTC, ETH, 1000SHIB, LUNA_OLD, XRP, BNB, SOL, AVAX, SAND, FTM, ADA, DOT, MATIC, MANA, DOGE, ATOM, NEAR, TRX, LINK, AXS, FIL, LTC, THETA, ICP, ETC, CRV, ONE, EGLD, VET, LRC | 17.6 / 13.9 / 3.4 / 3.3 / 3.3 / 2.9 / 2.8 / 2.1 / 1.9 / 1.9 / 1.7 / 1.6 / 1.5 / 1.5 / 1.1 / 1.1 / 0.9 / 0.9 / 0.9 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 |
| 2022-04 | BTC, ETH, LUNA_OLD, SOL, XRP, BNB, AVAX, FTM, 1000SHIB, GALA, ADA, WAVES, ZIL, ETC, DOT, NEAR, SAND, ATOM, DOGE, RUNE, TRX, MATIC, VET, LRC, LINK, FIL, MANA, AXS, LTC, CHZ | 20.1 / 13.0 / 4.5 / 2.7 / 2.5 / 2.4 / 2.3 / 2.1 / 1.9 / 1.7 / 1.5 / 1.4 / 1.4 / 1.4 / 1.2 / 1.2 / 1.0 / 1.0 / 1.0 / 1.0 / 0.9 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.6 / 0.5 / 0.5 |
| 2022-05 | BTC, ETH, LUNA_OLD, DOGE, SOL, NEAR, BNB, ZIL, 1000SHIB, XRP, AVAX, WAVES, ADA, FTM, DOT, TRX, GALA, ETC, FIL, SAND, RUNE, MATIC, ATOM, AXS, EOS, VET, KNC, MANA, LINK, AAVE | 17.5 / 13.4 / 3.2 / 3.0 / 2.8 / 2.7 / 2.6 / 2.1 / 1.9 / 1.8 / 1.6 / 1.2 / 1.1 / 1.0 / 1.0 / 1.0 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.7 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 |
| 2022-06 | BTC, ETH, BNB, SOL, TRX, XRP, AVAX, ADA, NEAR, 1000SHIB, FTM, DOT, DOGE, GALA, MATIC, SAND, ZIL, WAVES, ATOM, AXS, ENS, MANA, LINK, LTC, RUNE, FIL, ALGO, VET, ETC, CRV | 24.5 / 17.5 / 3.6 / 2.7 / 2.3 / 2.2 / 1.7 / 1.6 / 1.5 / 1.4 / 1.2 / 1.2 / 1.1 / 0.9 / 0.9 / 0.8 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.3 |
| 2022-07 | BTC, ETH, SOL, BNB, ADA, XRP, TRX, AVAX, DOGE, 1000SHIB, UNFI, LINK, WAVES, MATIC, DOT, NEAR, GALA, FTM, SAND, LTC, BEL, PEOPLE, MANA, ATOM, RUNE, FLM, LIT, EGLD, ZIL, VET | 22.1 / 17.5 / 2.3 / 2.0 / 1.5 / 1.4 / 1.2 / 1.0 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 |
| 2022-08 | BTC, ETH, SOL, MATIC, BNB, ETC, ADA, XRP, AVAX, 1000SHIB, DOT, DOGE, SAND, NEAR, RUNE, ATOM, FTM, FIL, TRX, LINK, GALA, WAVES, UNI, UNFI, LTC, AAVE, DYDX, MANA, CRV, AXS | 35.4 / 16.8 / 1.8 / 1.4 / 1.4 / 1.2 / 1.0 / 0.9 / 0.8 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2022-09 | BTC, ETH, ETC, BNB, SOL, 1000SHIB, ADA, CHZ, DOGE, XRP, AVAX, NEAR, MATIC, FIL, DOT, ATOM, LINK, GALA, EOS, FTM, SAND, RUNE, FLOW, LTC, TRX, WAVES, UNFI, ROSE, UNI, MANA | 41.3 / 14.4 / 1.7 / 1.5 / 1.4 / 1.2 / 0.8 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 |
| 2022-10 | BTC, ETH, XRP, ETC, BNB, SOL, CHZ, ATOM, ADA, 1000SHIB, MATIC, LINK, APE, DOT, DOGE, NEAR, AVAX, RVN, LTC, EOS, FIL, TRX, SAND, GMT, FTM, ALGO, HNT, GALA, REEF, CRV | 65.0 / 11.1 / 2.2 / 1.3 / 1.0 / 1.0 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2022-11 | BTC, ETH, DOGE, XRP, BNB, SOL, 1000SHIB, MATIC, ADA, CHZ, ETC, ATOM, LINK, TRX, DOT, AVAX, NEAR, KLAY, APE, LTC, SUSHI, UNI, ENS, GALA, SAND, JASMY, REEF, FIL, GMT, RSR | 48.2 / 7.7 / 1.9 / 1.7 / 0.8 / 0.7 / 0.7 / 0.5 / 0.5 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2022-12 | BTC, ETH, DOGE, BNB, XRP, SOL, MATIC, CHZ, LTC, MASK, LINK, 1000SHIB, ADA, TRX, DOT, APE, ATOM, DYDX, ALGO, NEAR, AVAX, ETC, OP, GALA, FTM, BAND, FIL, SAND, PEOPLE, CRV | 54.6 / 10.1 / 3.1 / 2.1 / 1.6 / 1.5 / 1.5 / 1.2 / 0.9 / 0.7 / 0.7 / 0.6 / 0.5 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 |
| 2023-01 | BTC, ETH, DOGE, XRP, BNB, LTC, MATIC, SOL, LINK, ADA, 1000SHIB, APE, TRX, CHZ, MASK, DOT, FIL, FTM, OP, AXS, ATOM, AVAX, SAND, NEAR, DYDX, XMR | 31.6 / 4.2 / 1.0 / 0.9 / 0.9 / 0.5 / 0.4 / 0.4 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2023-02 | BTC, ETH, SOL, XRP, DOGE, GALA, BNB, MATIC, 1000SHIB, LTC, OP, AVAX, ADA, FTM, NEAR, FIL, SAND, APE, GMT, LINK, DOT, ETC, MANA, AXS, DYDX, TRX, ATOM, MASK, CHZ, WAVES | 54.2 / 7.0 / 1.7 / 1.5 / 1.1 / 1.1 / 1.0 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 |
| 2023-03 | BTC, ETH, MATIC, XRP, SOL, BNB, DOGE, OP, FIL, FTM, 1000SHIB, DYDX, LTC, AVAX, GRT, GALA, LINK, DOT, ADA, SAND, MASK, NEAR, TRX, ATOM, STG, ANKR, CHZ, ETC, INJ, CRV | 71.7 / 7.6 / 1.3 / 1.3 / 1.2 / 1.2 / 1.1 / 1.0 / 1.0 / 0.9 / 0.9 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2023-04 | BTC, ETH, XRP, BNB, SOL, MATIC, LTC, FTM, DOGE, FIL, OP, MASK, LDO, ADA, 1000SHIB, GALA, DYDX, LINK, TRX, AVAX, DOT, ATOM, SNX, EOS, NEAR, GRT, SAND, IMX, ETC, INJ | 74.6 / 11.3 / 2.6 / 1.4 / 1.1 / 1.1 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2023-05 | BTC, ETH, DOGE, XRP, BNB, SOL, LTC, MATIC, ADA, INJ, FTM, APT, GALA, SXP, 1000SHIB, FIL, LINK, AVAX, OP, DYDX, MASK, DOT, ATOM, LINA, LDO, ICX, TRX, CTSI, SAND, NEAR | 15.7 / 9.2 / 1.8 / 1.7 / 1.4 / 0.9 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2023-06 | BTC, ETH, XRP, BNB, LTC, SOL, MATIC, DOGE, ARPA, FTM, LINA, ADA, GALA, APT, OP, TRX, INJ, LDO, AVAX, FIL, 1000SHIB, MASK, LINK, JASMY, ATOM, SAND, DYDX, KAVA, DOT | 11.4 / 6.7 / 1.3 / 0.9 / 0.6 / 0.5 / 0.5 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2023-07 | BTC, ETH, XRP, BNB, LTC, SOL, BCH, MATIC, LINA, DOGE, ADA, OP, APT, FTM, AVAX, TRX, 1000SHIB, MTL, LINK, WAVES, FIL, 1000LUNC, INJ, APE, DOT, SAND, GALA, TOMO, ARPA, EOS | 12.9 / 6.3 / 1.8 / 1.7 / 0.8 / 0.7 / 0.6 / 0.6 / 0.5 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 |
| 2023-08 | BTC, ETH, XRP, SOL, BNB, DOGE, LTC, BCH, MATIC, ADA, LINK, OP, COMP, XLM, AVAX, 1000SHIB, FIL, TRX, FTM, MKR, WAVES, SNX, APT, STMX, INJ, DOT, APE, GALA, AAVE, DYDX | 9.1 / 4.4 / 3.4 / 1.4 / 1.2 / 0.9 / 0.8 / 0.6 / 0.5 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2023-09 | BTC, ETH, XRP, BNB, SOL, 1000SHIB, DOGE, LTC, OP, MATIC, BCH, BLZ, RUNE, LINK, ADA, LPT, HBAR, CRV, APT, TRX, APE, BAKE, UNFI, TOMO, AVAX, DYDX, MKR, GALA, FIL, FTM | 9.1 / 4.1 / 2.0 / 0.9 / 0.7 / 0.6 / 0.5 / 0.5 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2023-10 | BTC, ETH, XRP, BNB, SOL, TRB, LTC, ARB, LINK, DOGE, BCH, PERP, BLZ, MATIC, FLM, UNFI, TRX, OP, RUNE, STORJ, OGN, ADA, 1000SHIB, MKR, APT, APE, FET, STMX | 7.1 / 3.3 / 1.3 / 0.7 / 0.5 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2023-11 | BTC, ETH, XRP, SOL, BNB, LINK, DOGE, MATIC, TRB, ARB, RUNE, AVAX, LTC, BCH, TRX, APT, 1000SHIB, GALA, MINA, OP, ADA, BLZ, SUI, RNDR, INJ, LQTY, CFX, FET, DOT, ATOM | 11.3 / 4.4 / 1.6 / 1.5 / 0.9 / 0.7 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 |
| 2023-12 | BTC, ETH, SOL, XRP, BNB, DOGE, LINK, AVAX, MATIC, RUNE, ARB, DYDX, GALA, ADA, NEAR, RNDR, SUI, FET, DOT, OP, 1000SHIB, LTC, 1000LUNC, ATOM, FIL, TRX, INJ, GMT, TRB, SUSHI | 12.8 / 7.5 / 4.6 / 2.4 / 2.1 / 1.5 / 1.2 / 1.2 / 1.0 / 1.0 / 0.6 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2024-01 | BTC, ETH, SOL, BNB, AVAX, XRP, DOGE, ADA, OP, MATIC, ARB, LINK, 1000LUNC, INJ, NEAR, DOT, RUNE, BAKE, ICP, FIL, 1000SHIB, TRB, ATOM, DYDX, SUI, FTM, STX, RNDR, FET, 1000PEPE | 16.3 / 8.7 / 7.2 / 2.8 / 2.5 / 2.2 / 1.5 / 1.4 / 1.4 / 1.3 / 1.2 / 1.1 / 1.0 / 1.0 / 1.0 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 |
| 2024-02 | BTC, ETH, SOL, BNB, ARB, XRP, SUI, AVAX, OP, PEOPLE, LINK, DOGE, MATIC, INJ, ADA, ICP, ENS, RUNE, NEAR, TRB, FIL, ETC, BLUR, DOT, STX, APT, LTC, TRX, LDO, UMA | 19.9 / 10.4 / 6.1 / 2.6 / 2.2 / 1.9 / 1.3 / 1.1 / 1.0 / 1.0 / 0.9 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 |
| 2024-03 | BTC, ETH, SOL, BNB, XRP, WLD, DOGE, LINK, ARB, AVAX, SUI, FIL, ADA, MATIC, SEI, 1000PEPE, INJ, RNDR, RUNE, OP, 1000SHIB, NEAR, UNI, JASMY, CKB, FET, APT, STX, LTC, DOT | 21.2 / 11.8 / 5.5 / 2.6 / 2.3 / 1.6 / 1.3 / 1.3 / 1.1 / 1.1 / 1.0 / 1.0 / 0.9 / 0.9 / 0.9 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 |
| 2024-04 | BTC, ETH, SOL, 1000SHIB, BNB, DOGE, 1000PEPE, XRP, 1000FLOKI, AVAX, ARB, WLD, NEAR, FET, RUNE, FTM, FIL, ADA, RNDR, MATIC, GALA, SUI, LTC, BCH, LINK, OP, APT, DOT, SEI, INJ | 37.3 / 20.8 / 13.1 / 7.5 / 7.3 / 7.2 / 7.0 / 4.7 / 3.2 / 2.9 / 2.3 / 2.2 / 2.2 / 2.0 / 1.8 / 1.7 / 1.6 / 1.5 / 1.5 / 1.4 / 1.4 / 1.4 / 1.4 / 1.4 / 1.2 / 1.2 / 1.2 / 1.1 / 1.0 / 0.9 |
| 2024-05 | BTC, ETH, SOL, DOGE, BNB, 1000PEPE, XRP, 1000SHIB, NEAR, BCH, AVAX, ARB, LTC, RUNE, WLD, FET, ADA, FTM, FIL, 1000FLOKI, CKB, PENDLE, SUI, LINK, MATIC, RNDR, OP, HBAR, APT, GALA | 26.3 / 13.9 / 9.0 / 4.0 / 3.6 / 3.4 / 2.6 / 1.8 / 1.3 / 1.2 / 1.0 / 1.0 / 1.0 / 1.0 / 0.9 / 0.8 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 |
| 2024-06 | BTC, ETH, SOL, 1000PEPE, DOGE, BNB, XRP, 1000SHIB, 1000BONK, 1000FLOKI, PEOPLE, RNDR, WLD, ARB, NEAR, RUNE, TRB, AVAX, LINK, ORDI, FET, OP, FTM, AR, SUI, GALA, ADA, ETC, MATIC, ARKM | 18.8 / 12.5 / 6.0 / 5.8 / 2.4 / 1.9 / 1.5 / 1.5 / 1.3 / 1.2 / 1.1 / 1.0 / 1.0 / 1.0 / 1.0 / 0.9 / 0.8 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 |
| 2024-07 | BTC, ETH, SOL, 1000PEPE, BNB, PEOPLE, XRP, 1000FLOKI, DOGE, ORDI, 1000BONK, 1000SHIB, JASMY, FET, WLD, NEAR, AVAX, ARB, HIGH, INJ, RNDR, CRV, RUNE, FTM, ADA, FIL, LINK, ENS, LDO, 1000SATS | 15.3 / 9.0 / 4.1 / 3.5 / 2.0 / 1.4 / 1.3 / 1.1 / 1.0 / 0.9 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 |
| 2024-08 | BTC, ETH, SOL, 1000PEPE, XRP, WIF, BNB, DOGE, 1000SATS, 1000BONK, WLD, PEOPLE, 1000SHIB, 1000FLOKI, AVAX, NEAR, ORDI, RUNE, ARB, FET, ADA, ENS, TRX, LINK, TIA, MATIC, BNX, FTM, JUP, OP | 18.3 / 9.4 / 5.5 / 3.2 / 2.2 / 1.7 / 1.4 / 1.1 / 0.9 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2024-09 | BTC, ETH, SOL, 1000PEPE, XRP, BNB, WIF, 1000SATS, DOGE, TRX, TON, SUI, 1000FLOKI, FET, RUNE, AVAX, NEAR, 1000SHIB, ORDI, MATIC, 1000BONK, AAVE, ARB, PEOPLE, CRV, ADA, WLD, FTM, TIA, LTC | 19.0 / 10.4 / 6.7 / 2.5 / 1.9 / 1.7 / 1.7 / 1.0 / 0.9 / 0.8 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2024-10 | BTC, ETH, SOL, 1000PEPE, BNB, SUI, WIF, XRP, FET, DOGE, 1000SATS, NEAR, FTM, 1000SHIB, AVAX, SEI, AAVE, ORDI, BOME, 1000FLOKI, TON, TRX, WLD, PEOPLE, RUNE, TIA, 1000BONK, CKB, ARB, ENA | 14.6 / 6.5 / 4.1 / 1.8 / 1.4 / 1.3 / 1.3 / 1.3 / 0.8 / 0.8 / 0.7 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2024-11 | BTC, ETH, SOL, 1000PEPE, SUI, DOGE, WIF, XRP, BNB, BOME, WLD, 1000SHIB, APT, TAO, SEI, FET, RUNE, ENA, APE, FTM, 1000BONK, PEOPLE, NEAR, 1000FLOKI, SAGA, AVAX, 1000SATS, TIA, TRX, ARB | 15.7 / 7.1 / 4.9 / 2.4 / 2.1 / 2.0 / 1.7 / 1.2 / 1.2 / 0.8 / 0.7 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 |
| 2024-12 | BTC, ETH, DOGE, SOL, XRP, 1000PEPE, BNB, ADA, SUI, 1000SHIB, WIF, XLM, 1000BONK, WLD, AVAX, 1000FLOKI, NEAR, DOT, HBAR, BOME, FET, ARB, TRX, LTC, FTM, APT, ENA, SEI, TIA, LINK | 38.8 / 19.3 / 18.1 / 11.7 / 9.0 / 8.7 / 3.8 / 3.6 / 3.3 / 2.9 / 2.6 / 2.5 / 2.0 / 1.6 / 1.6 / 1.4 / 1.2 / 1.1 / 1.1 / 1.1 / 1.1 / 1.1 / 1.0 / 1.0 / 1.0 / 1.0 / 1.0 / 0.9 / 0.9 / 0.9 |
| 2025-01 | BTC, ETH, XRP, DOGE, SOL, 1000PEPE, BNB, SUI, TRX, ADA, HBAR, LINK, 1000SHIB, AVAX, ENA, WLD, LTC, WIF, XLM, AAVE, CRV, DOT, FTM, UNI, NEAR, ARB, 1000FLOKI, SAND, 1000BONK, APT | 33.0 / 19.9 / 15.9 / 10.9 / 9.0 / 6.5 / 4.4 / 3.8 / 3.7 / 3.3 / 3.1 / 2.7 / 2.1 / 1.8 / 1.7 / 1.6 / 1.6 / 1.5 / 1.4 / 1.4 / 1.3 / 1.3 / 1.3 / 1.3 / 1.1 / 1.1 / 1.1 / 1.0 / 1.0 / 1.0 |
| 2025-02 | BTC, ETH, SOL, XRP, DOGE, SUI, 1000PEPE, ADA, BNB, TRX, ENA, HBAR, LINK, LTC, WIF, WLD, XLM, AVAX, RUNE, 1000SHIB, AAVE, JUP, 1000BONK, TAO, FET, ARB, APT, NEAR, GALA, DOT | 28.6 / 16.0 / 13.4 / 11.1 / 6.6 / 3.3 / 3.3 / 2.4 / 2.0 / 1.9 / 1.7 / 1.6 / 1.5 / 1.2 / 1.2 / 1.2 / 1.1 / 0.9 / 0.9 / 0.9 / 0.8 / 0.8 / 0.8 / 0.8 / 0.6 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 |
| 2025-03 | BTC, ETH, XRP, SOL, DOGE, BNB, SUI, 1000PEPE, LTC, TRX, ADA, RUNE, LINK, ENA, WIF, HBAR, OM, BNX, TAO, AVAX, CAKE, APT, WLD, AAVE, JUP, 1000SHIB, NEAR, DOT, LDO, XLM | 26.6 / 18.7 / 8.4 / 8.2 / 3.5 / 3.0 / 2.9 / 2.2 / 1.9 / 1.6 / 1.6 / 1.1 / 1.1 / 1.0 / 1.0 / 0.8 / 0.8 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 |
| 2025-04 | BTC, ETH, XRP, SOL, ADA, BNB, DOGE, 1000PEPE, SUI, TRX, LTC, LINK, ENA, HBAR, AVAX, WIF, CAKE, AUCTION, AAVE, RUNE, NEAR, TAO, WLD, 1000SHIB, TON, DOT, BCH, RARE, APT, XLM | 23.4 / 11.7 / 6.3 / 6.0 / 2.9 / 2.2 / 2.1 / 1.7 / 1.7 / 1.2 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2025-05 | BTC, ETH, SOL, XRP, SUI, DOGE, 1000PEPE, BNB, TRX, ADA, OM, LINK, AVAX, EOS, ENA, WIF, LTC, TAO, CRV, HBAR, 1000BONK, WLD, NEAR, AAVE, TON, 1000SHIB, FET, RENDER, DOT, APT | 22.4 / 11.0 / 5.7 / 4.2 / 2.3 / 1.7 / 1.6 / 1.4 / 1.0 / 0.9 / 0.8 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2025-06 | BTC, ETH, SOL, 1000PEPE, XRP, DOGE, SUI, BNB, TRX, WIF, ADA, PNUT, NEIRO, ENA, WLD, AVAX, LINK, LTC, 1000BONK, UNI, AAVE, ETHFI, TAO, 1000SHIB, NEAR, ARB, HBAR, FET, OM, PEOPLE | 21.6 / 17.3 / 5.6 / 3.9 / 3.5 / 2.9 / 2.9 / 1.7 / 1.3 / 1.0 / 1.0 / 0.9 / 0.9 / 0.8 / 0.6 / 0.6 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2025-07 | BTC, ETH, SOL, XRP, 1000PEPE, DOGE, SUI, TRX, BNB, UNI, ADA, WIF, ENA, AAVE, SEI, VIRTUAL, AVAX, LINK, NEIRO, TAO, WLD, BCH, LTC, ARB, PNUT, PENGU, ETHFI, FET, APT, NEAR | 15.0 / 13.7 / 4.4 / 2.4 / 2.1 / 1.4 / 1.3 / 0.9 / 0.9 / 0.8 / 0.7 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2025-08 | ETH, BTC, XRP, SOL, DOGE, 1000PEPE, SUI, BNB, PENGU, TRX, ENA, 1000BONK, ADA, UNI, HBAR, XLM, WIF, LTC, LINK, AVAX, TRUMP, SEI, AAVE, 1000FLOKI, CRV, NEIRO, WLD, CFX, ARB, PNUT | 21.2 / 18.3 / 7.7 / 6.2 / 3.5 / 2.5 / 2.2 / 1.9 / 1.7 / 1.6 / 1.5 / 1.5 / 1.5 / 1.0 / 0.9 / 0.9 / 0.8 / 0.7 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 |
| 2025-09 | ETH, BTC, SOL, XRP, DOGE, BNB, ADA, LINK, ENA, SUI, TRX, 1000PEPE, PENGU, UNI, LTC, ARB, AVAX, BIO, 1000BONK, AAVE, HBAR, TRUMP, SEI, XLM, LDO, WIF, CRV, WLD, DOT, BCH | 28.7 / 17.1 / 8.6 / 4.7 / 3.1 / 1.9 / 1.9 / 1.9 / 1.9 / 1.8 / 1.7 / 1.3 / 0.8 / 0.8 / 0.8 / 0.7 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 |
| 2025-10 | ETH, BTC, SOL, DOGE, XRP, BNB, AVAX, WLD, SUI, ENA, TRX, 1000PEPE, ADA, LINK, PENGU, ARB, LTC, NEAR, 1000BONK, UNI, TRUMP, HBAR, SEI, AAVE, DOT, BCH, ETHFI, EIGEN, ONDO, WIF | 17.4 / 14.1 / 8.5 / 3.8 / 3.2 / 2.7 / 1.3 / 1.2 / 1.2 / 1.2 / 1.1 / 1.0 / 1.0 / 0.9 / 0.6 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 |
| 2025-11 | BTC, ETH, SOL, BNB, XRP, DOGE, ZEC, SUI, ADA, TRX, LINK, AVAX, ENA, 1000PEPE, LTC, TAO, CAKE, TRUMP, PAXG, FORM, PENGU, WLD, NEAR, WAL, HBAR, APT, UNI, ZEN, AAVE, ARB | 26.5 / 22.7 / 8.6 / 8.1 / 4.0 / 3.5 / 2.1 / 1.5 / 1.2 / 1.1 / 1.0 / 1.0 / 0.9 / 0.9 / 0.9 / 0.8 / 0.8 / 0.7 / 0.6 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.4 / 0.3 |
| 2025-12 | BTC, ETH, ZEC, SOL, XRP, BNB, DOGE, DASH, ICP, TRX, SUI, ZEN, UNI, FIL, LTC, ADA, TAO, STRK, LINK, NEAR, TRUMP, AVAX, PUMP, ENA, 1000PEPE, ZK, VIRTUAL, FET, HBAR, TNSR | 25.0 / 19.0 / 6.7 / 6.1 / 3.6 / 2.8 / 1.9 / 1.0 / 1.0 / 1.0 / 1.0 / 0.8 / 0.8 / 0.7 / 0.7 / 0.7 / 0.7 / 0.7 / 0.7 / 0.7 / 0.6 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 |
| 2026-01 | BTC, ETH, SOL, ZEC, XRP, BNB, DOGE, SUI, TRX, ADA, LINK, AVAX, BCH, PAXG, 1000PEPE, 1000LUNC, UNI, ENA, LTC, NEAR, TAO, AAVE, PENGU, PUMP, HBAR, WIF, DOT, WLD, FIL, DASH | 13.6 / 11.2 / 4.0 / 2.1 / 1.6 / 1.6 / 0.8 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2026-02 | BTC, ETH, SOL, XRP, BNB, ZEC, DOGE, PAXG, SUI, 1000PEPE, TRX, DASH, ADA, LTC, BCH, LINK, AVAX, PUMP, ENA, AXS, TAO, NEAR, 1000BONK, ICP, UNI, PENGU, WLD, VIRTUAL, HBAR, WIF | 14.5 / 11.2 / 3.8 / 2.3 / 1.3 / 1.2 / 1.2 / 0.9 / 0.8 / 0.8 / 0.6 / 0.5 / 0.5 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 |
| 2026-03 | BTC, ETH, SOL, XRP, BNB, PAXG, DOGE, ZEC, SUI, TRX, ADA, 1000PEPE, LINK, AVAX, LTC, WLFI, BCH, UNI, TAO, NEAR, PUMP, ENA, AAVE, HBAR, ZRO, FIL, DOT, ARB, TRUMP, BERA | 21.3 / 14.9 / 3.9 / 2.9 / 1.5 / 1.2 / 1.2 / 0.7 / 0.6 / 0.5 / 0.5 / 0.5 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2026-04 | BTC, ETH, SOL, XRP, DOGE, PAXG, BNB, TAO, ZEC, TRX, ADA, 1000PEPE, SUI, LINK, NEAR, AVAX, TRUMP, LTC, FET, ASTER, WLD, ENA, BCH, PUMP, UNI, XPL, AAVE, BANANAS31, DOT, FIL | 15.9 / 8.5 / 2.8 / 1.7 / 0.9 / 0.8 / 0.8 / 0.6 / 0.5 / 0.4 / 0.4 / 0.4 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |
| 2026-05 | BTC, ETH, SOL, XRP, DOGE, ZEC, BNB, TAO, 1000PEPE, STO, BARD, TRX, ADA, PAXG, TON, SUI, AVAX, LINK, ORDI, ENJ, AAVE, PENGU, NEAR, GIGGLE, ENA, LTC, TRUMP, BIO, FET, WLD | 11.6 / 6.4 / 2.2 / 1.2 / 0.9 / 0.7 / 0.7 / 0.6 / 0.4 / 0.4 / 0.3 / 0.3 / 0.3 / 0.3 / 0.3 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.2 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.1 |

## 利润集中度审计（配对，全部已平仓记录，基准成本档）

占比的分母是全部已平仓净损益（或盈利标的净损益合计）；净损益合计不为正时占比记为 -。

| 项目 | 取值 |
| --- | --- |
| 已平仓标的数 / 记录数 | 50 / 73 |
| 已平仓累计净损益 | 25.90% |
| 盈利标的净损益合计 / 亏损标的净损益合计 | 27.77% / -1.88% |
| 净利最大的配对 | FET/USDT:USDT（2 段，累计净损益 2.29%） |
| 最大单配对占全部净利 | 8.85% |
| 最大单配对占盈利标的净利合计 | 8.25% |
| 前 5 个配对占盈利标的净利合计 | 32.18% |
| 净利最大的单笔 | FET/USDT:USDT · 2.11% · 占全部净利 8.16% |
| 前 5 笔占全部净利 | 32.01% |
| 开仓时距上市天数：最小 / 中位 | 191 / 393 |

## Gate 3（基准成本档，docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）

| 门槛 | 结果 | 备注 |
| --- | --- | --- |
| 3 年样本外净夏普 ≥ 1.5 | 通过 | 净夏普 4.14 |
| 最大回撤 ≤ 20% | 通过 | 最大回撤 -1.68% |
| Gate 3（上两项同时满足） | 通过 | 单支柱套利只作对照，Gate 3 的判定对象是 P1 / P2 |
