# TASK_BRIEF_PHASE8.md — 阶段八工程实施与验收任务书（交接给 GLM）

> **基线提交**：`410bc9e`（`625 passed`）
> **数据前提**：**零新增数据下载**，直接复用本地 `data/panel/`、`data/spot_panel/`、`data/metrics_panel/`。
> **核心铁律**：
> 1. 严禁修改锁定共享底座：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py` 以及 `src/meta_ai/`、`src/carry/`；
> 2. 所有新增功能开关（`require_spot_delta_confirm`、`spot_matched_only`、`btc_eth_timing_mode`、`require_spot_absorb` 等）必须默认关闭，确保阶段四~七全部已入库实验逐元素零回归；
> 3. **严格保持 AST 四分支隔离**：`src/cta/` 与 `src/oi_rev/` 读取 `data/spot_panel/` 时**严禁 import `src/carry/`**，请各自用轻量 Polars 读取逻辑与 `1000*` 乘数匹配实现（保持 `tests/test_phase6_tri_pillar.py` 的 AST 隔离测试全绿）；
> 4. **零事后调参**：严格按 `PHASE8_AUDIT_AND_MICRO_SPEC.md` 锁定常数跑完 P0 体检与 6 场受控实验，跑完即收工并如实汇报（无论假说通过还是被否定）。

---

## 1. 需要新增与更新的文件清单

### A. Part A：P0 法务体检模块（`src/portfolio/audit_p0.py` + `scripts/run_phase8_p0_audit.py`）
- 实现四项 P0 体检并落盘 `reports/portfolio/phase8_p0_audit/p0_audit.{md,json}`：
  1. **P0-01（资金费顺序差额）**：核对 `C1 / O2 / T3` 在结算小时内发生开仓/平仓/硬止损的样本，对比顺序 A（现引擎）与顺序 B（保守结算边界）的资金费差额与 `ΔSharpe`；
  2. **P0-02（事件聚类与 Leave-Top-K-Events-Out 重放）**：按相邻入场 `≤ 24h` 聚类统计 `O2` 与 `T3·OI_Rev` 的独立事件数与 Top-10 事件，分别屏蔽 Top-1 / Top-2 / Top-3 事件完整重放 `O2` 与 `T3`；
  3. **P0-03（纯对照）**：跑 `configs/portfolio/p8_ctrl_p1_cta09.yaml` 与 `configs/portfolio/p8_ctrl_t2_pillar_svol.yaml`；
  4. **P0-04（小时级回撤拆解）**：补列 `P1 / T2 / T3 / T4 / T5` 的小时级最大回撤、峰谷与恢复时间、最差单小时与滚动 24H 收益、谷底保证金率及三支柱亏损贡献。

### B. Part B：P1 微观结构增强（向后兼容，默认关闭）
1. **`src/cta/`（清单 #06）**：
   - 支持可选 `data.spot_panel_dir`、`universe.require_spot_match: bool = False`、`rules.require_spot_delta_confirm: bool = False`；
   - 严格因果计算 4H `spot_delta_ratio`（含 `1000*` 乘数匹配与当月初价格比 `[0.85, 1.15]` 校验）；
   - 新增现货确认 vs 仅永续背离分组诊断（24H 净收益、止损率、胜率、盈亏比、前 5% 大盈利保留率）；
   - 配置：`configs/cta/p8_cta_s0_spot_matched.yaml`、`configs/cta/p8_cta_s1_spot_confirm.yaml`。
2. **`src/oi_rev/`（清单 #08）**：
   - 支持两种可选模式（默认关闭）：
     - `rules.timing_mode: "per_coin" | "btc_eth_breadth"`（默认 `"per_coin"`）：当 `"btc_eth_breadth"` 且 `flush_breadth_t >= 2` 时，向 `BTC/USDT:USDT` 与 `ETH/USDT:USDT` 发开仓信号（单币上限 `0.30`，总杠杆上限 `0.90`）；
     - `rules.require_spot_absorb: bool = False`：要求触发 4H 柱满足现货 `spot_delta_ratio > 0.0`；
   - 配置：`configs/oi_rev/p8_oirev_m1_btc_eth_timing.yaml`、`configs/oi_rev/p8_oirev_m2_spot_absorb.yaml`。
3. **阶段八总对比脚本（`src/portfolio/compare_p8.py` + `scripts/compare_phase8.py`）**：
   - 只读入库 `reports/` 汇总，输出 `reports/portfolio/phase8_micro_audit/comparison.{md,json}`（含清单第 14 条一页对照表与每项的「继续验证 / 证据不足 / 停止」判定）。

### C. 单元测试（`tests/test_phase8_audit_micro.py`）
覆盖以下必测项：
1. P0-01 结算小时资金费双顺序手算核对；
2. P0-02 `≤ 24h` 单链事件聚类手算 + 屏蔽事件重放确实阻断该时段开仓；
3. P0-04 小时级最大回撤、最差小时、恢复天数与支柱贡献恒等式手算；
4. #06 现货 4H `spot_delta_ratio` 因果计算与 `1000*` 乘数映射测试 + 默认关闭时与 `C1` 逐位一致；
5. #08 `btc_eth_breadth`（`breadth >= 2` 才触发）与 `require_spot_absorb` 手算测试 + 默认关闭时与 `O2` 逐位一致；
6. 3 个截断点的未来扰动防泄露测试（覆盖 `S1 / M1 / M2`，误差为 0）+ AST 四分支隔离复核 + `--smoke-test` 冒烟。

---

## 2. 执行步骤与收工交付

1. 将 `PHASE8_AUDIT_AND_MICRO_SPEC.md` 与 `TASK_BRIEF_PHASE8.md` 原样复制到 `docs/` 入库。
2. 完成代码、配置与 `tests/test_phase8_audit_micro.py`，确保 `uv run pytest -q` 全绿、`uvx ruff check --select F,E9,B` 活跃代码 0 告警、全部 `--smoke-test` 通过。
3. 一次性跑完 P0 体检脚本、6 场受控实验（`P1_09 / T2_PSVOL / S0 / S1 / M1 / M2`）与 `scripts/compare_phase8.py`。
4. 更新 `PROGRESS.md`、`README.md`（按 P0-05 将 `2023-12 ~ 2026-11` 正式标注为「历史研究对照窗」），重点汇报 P0 四项体检结果与 #06/#08 两项预登记假说的明确裁决。
5. 提交 Git commit，将最新仓库打包交回研发团队验收。
