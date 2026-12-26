# configs/carry — 期现资金费率套利（支柱 B）配置索引

全部运行都经 `uv run python scripts/run_phase5_carry.py --config configs/carry/<名称>.yaml --run-id <名称>` 启动；正式实验只跑一次，常数以各自的规格书 / 登记为准，看到结果后不改。

## 历史配置（阶段五 / 阶段七；只读复查用，不要再跑）

| 配置（`configs/carry/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p5_carry_y1_baseline` | 阶段五支柱 B 单支柱基线：每月初因果刷新的 Top 15 成熟配对套利池 + 现货多头 / 1× 永续空头，最多同时持有 5 对 × 12% = 60% 现货，账户级期货保证金上限 2.2×、保证金率 < 30% 自动减半（`docs/PHASE5_DUAL_PILLAR_SPEC.md` 3.1 / 3.2 / 第 5 节）。 |
| `p7_carry_y2_broad` | 阶段七受控实验 Y2：宽池、低门槛、高滞回——相对 Y1 只改 `docs/PHASE7_RISK_PARITY_SPEC.md` 2.2 列出的常数（Top 30、永续 / 现货 ADV 门槛 3,000 万 / 1,500 万、入场 0.08 / 0.08、离场 0.02、最短持仓 168 小时、6 对 × 10%、停牌腿定价 `basis_anchored`）。 |

## 本轮验证（阶段二十五 Track 3：Carry 扩容跨 5 年双时代验真；各只跑一次）

登记在 `docs/PHASE25_REGISTER.md` 第 3.4 节与 `docs/phase25_matrix.yaml` 的 `track3_carry_5y`。三场共用 `scripts/build_p25_carry_5y_panels.py` 导出到 `outputs/p25_dev_carry_5y_panels/` 的纯开发窗面板（2020-07-01 ~ 2026-05-31 23:00 UTC，导出口径与 `p23_dev_t3_panels` 逐项相同，审计落 `reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json`），样本外窗是完整 5 年 2021-03-01 ~ 2026-05-31（与独立 AI 线 21 折开发验证窗同窗）；入库的只有 `summary.{json,md}` 与 `config_snapshot.yaml`；各成本档的逐小时账本（基准档 `hourly_ledger.csv`，其余档 `hourly_ledger_<费率>.csv`）与逐配对记录留在本机 `outputs/<运行名>/`（不入库），三段指标（完整 5 年 / 早期 2021-03 ~ 2023-11 / 近期 2023-12 ~ 2026-05，各档账本按段起点重新基化）与触发判定 K_CARRY 由 `scripts/compare_phase25.py --carry-report` 只写一次到 `reports/carry/phase25_carry_5y/{segments.md,segments.json,trigger.json}`。下表的数字都是 0.08% 基准档。

| 配置（`configs/carry/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p25_carry_base_5y` | 现役 `T3_ASVOL` 的 Carry 参照（`configs/portfolio/p23_ref_t3_dev.yaml` 的 carry 段逐字相同：月度 Top 15 成熟配对池、最多 5 对 × 9% = 45% 现货、入场 0.15 / 0.15、离场 0.05），只把窗拉长到 5 年。完整 5 年累计净收益 +25.04%（年化 +4.34%）、净夏普 6.36、最大回撤 -0.16%、最低保证金率 28.36%、保证金减半 10 次；早期段 +15.40%、近期段 +8.35%（2026-12-26 实测三场并行各约 5 分钟）。 |
| `p25_carry_wide_5y` | 纯广度与配额扩容（不动利率门槛）：月度 Top 30 套利池、永续 / 现货 ADV 门槛 2,000 万 / 1,000 万、最多 8 对 × 7.5% = 60% 现货。完整 5 年 +25.90%（对基准 +0.85 个百分点）、净夏普 4.14、最大回撤 -1.68%、最低保证金率 26.13%；早期段 +17.66% 高于基准，近期段 +7.00% 低于基准，0.15% 压力档全期 +22.81% 低于基准的 +23.59% → K_CARRY 不过线（近期段、全期提升 ≥ 3 个百分点、保证金率与压力档三条未过）。 |
| `p25_carry_econ_5y` | 广度扩容 + 成本回本门槛（13 天回本）：币池与配额同 `p25_carry_wide_5y`，入场降到 0.10 / 0.10、离场降到 0.03。完整 5 年 +32.87%（对基准 +7.83 个百分点）、净夏普 5.43、最大回撤 -1.56%；早期段 +20.29%、近期段 +10.46%、0.15% 压力档 +26.65% 都高于基准，但最低保证金率 25.04% < 40% → K_CARRY 不过线（只差这一条；基准 `p25_carry_base_5y` 自己的最低保证金率也只有 28.36%，这条门槛对现役配比本身就不成立，是否修订留研发团队裁定）。 |
