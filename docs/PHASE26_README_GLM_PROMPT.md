# 给 GLM 的 Phase 26 12 小时满配自治执行指令（v2.0）

研发团队已完成对 Phase 25（`feat/p25-orthogonal-pillars-qv3` @ `6ab5e5f`）的终审验收，结果 **全票通过**，并对你 `PHASE25_REGISTER.md` 第 8 节 6 项事项作出书面裁定：
1. 批准将 `feat/p25-orthogonal-pillars-qv3`（`6ab5e5f`）合入 `main`；
2. `K_CARRY` ⑤ `≥ 40%` 确系我方事前写高，Phase 25 原结果不改判，本轮 Track 1 用自洽门槛验证不碰 Top-30 的干净版 `Carry 10%`；
3. 短周期 8H/4H **正式否决、不另立项降门槛**；流动性参与度硬帽维持默认关闭；`N_eff = 2.9957` 仅作试验池分散度观察；`segments.md` 原始键名保留；统一 P0 基线不改代码默认。

本轮（Phase 26 · **12 小时预算，实际规划墙钟 ~9.0 小时，留足 3 小时缓冲**）全面覆盖 **5 大高杠杆任务**（含 2 场慢周期单时点 GPU 训练 ~2.5h + 全纯 CPU 6.5h）。**每完一轨立即提交并 push 到 `origin/feat/p26-slow-statarb-carry`**。所有口径已在 `PHASE26_TASK_SPEC.md`（v2.0）与 `phase26_matrix.yaml` 中事前锁死，**请全程自治跑完，无需中途停机等确认**。

---

## 执行红线

1. **封存与锁定区零越界**：绝不读 `2026-06-01+` 一个字节；锁定目录（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）**0 改动**。
2. **AST 隔离防踩坑**：新建 `src/stat_arb/` 只依赖标准库、`numpy`、`polars`、`src.config`、`src.judge`；严禁在 `src/stat_arb/`、`src/indep_ai/`、`src/portfolio/`、`src/carry/` 任何文件（**含 docstring 与注释！**）中出现 `src.joint` 或 `src.data_ext` 字面量。
3. **内存并发与游离 HEAD**：Track 4 联合运行最多 2 进程并发（5 年大窗推荐串行，防 64 GB 内存 OOM）；正式 Gate 1 v4 与全量档务必在 **游离 HEAD 干净检出** 上运行。
4. **严禁凑数与调参**：Track 1 / 2 / 3 未过独立门槛的一律不进 `Q_v3`；所有新开关默认关闭、全关零回归；新汇总沿用相对仓根路径与 `p26_` 阶段标签。

---

## 逐步自治执行顺序（每步提交 + 推送远端）

### Step 0 · 合入 Phase 25 并建分支（~10 分钟）
1. 将 `feat/p25-orthogonal-pillars-qv3`（`6ab5e5f`）合入 `main` 并推送 `origin/main`。
2. 从最新 `main` 切出 `feat/p26-slow-statarb-carry`，落盘 `docs/PHASE26_REGISTER.md`（登记规格书 v2.0 原件与 Phase 25 研发裁定），提交并 push。

### Step 1 · Track 1 干净版 Carry 10% 成本回本线（纯 CPU ~20 分钟）
1. 直接复用 `outputs/p25_dev_carry_5y_panels`（不重导）与 `p25_carry_base_5y`，纯配置跑 `p26_carry_t15_econ10`（Top-15 / 45% / 10%）与 `p26_carry_t20_econ10`（Top-20 / 48% / 10%）。
2. 输出完整 5 年 / 早期（`21-03~23-11`）/ 近期（`23-12~26-05`）三段指标，按 `K_CARRY26` 写出 `reports/carry/phase26_carry_5y/trigger.json`，提交并 push。

### Step 2 · Track 2 慢周期 72H & 168H 完整异构 AI 矩阵（CPU 40m + GPU 2.5h）
1. 不改锁定 `dataset.py` / `models_mlp.py`，同步 `p26_` 至 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`。
2. 先跑 4 场纯 CPU LightGBM（`p26_h72_lgbm_28`、`p26_h72_lgbm_pm`、`p26_h168_lgbm_28`、`p26_h168_lgbm_pm`，各 ~9m），提交并 push。
3. 依次跑 **2 场必跑单时点 `utc00` 成本感知 MLP**（`p26_h72_mlp_28`、`p26_h168_mlp_28`，各 `--workers 3`、`fold_cache: true`，各约 75 分钟；单场若前 2 折外推 > 2.5h 则止损保留折缓存）。
4. 跑 2 场零重训异构融合（`p26_h72_blend_28`、`p26_h168_blend_28`）与 6 个零重训 D / 步长 / `R0_DEF` 格；按 `K_SLOW` 写出 `reports/indep_ai/phase26_slow/trigger.json`，更新 `dsr_audit`，提交并 push。

### Step 3 · Track 3 无监督统计套利 `src/stat_arb/`（纯 CPU ~90 分钟）
1. 实现独立子包 `src/stat_arb/`，支持 3 类零搜参无监督信号：`pca_z`（滚动 168h 零截距 OLS + 前 $K$ 特征组合累计残差 Z-score）、`pca_ou`（AR(1) 半衰期 6–72h 过滤 + 平稳平衡态 s-score）、`vol_mr`（72h 波动率调整特质反转基准），统一均值回归状态机（`±1.50 / ±0.50`、168h 超时平仓、`±10%` 净敞口、5 档成本 + 1H 触价回退 Maker）。
2. 编写并通过 `tests/test_phase26_statarb.py`（零未来泄漏 `0.0`、零截距特质偏离与 OU 半衰期解析验算、净敞口上限、账务恒等式 ≤ `1e-12`、AST 隔离）。
3. 跑完 5 场 5 年回测（`p26_statarb_pca1_24h`、`p26_statarb_pca3_24h`、`p26_statarb_pca3_8h`、`p26_statarb_ou_pca3_24h`、`p26_statarb_vol_mr_24h`）+ 最佳场 `p26_statarb_best_reg`（+ `R0_DEF`），按 `K_STATARB` 写出 `reports/stat_arb/phase26_statarb/trigger.json`，提交并 push。

### Step 4 · Track 4 完整 5 年全牛熊 `Q_v2` 大考 + 双窗 `Q_v3` + `1k ~ 1M U` 容量审计（纯 CPU ~2.3 小时）
1. **Track 4A（必跑 5 年全历史大考，`2021-03 ~ 2026-05`，1,918 天，串行防 OOM）**：
   - 跑 `p26_t3_5y`（并输出早期 `2021-03~2023-11` 分支柱因果 Pack M 三分位只读复核表 `reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.{md,json}`）；
   - 跑 `p26_q_base_a3_5y`（5 年 `Q1_GUARD` 原型）与 `p26_q_v2_5y`（5 年现役 `Q_v2` + 触价 Maker），提交并 push。
2. **Track 4B（条件 `Q_v3` 双窗验真）**：
   - 在 `src/joint/quad_pipeline.py` 放宽 `extra_ai_legs` 允许异周期（`hold_hours` 不同）共用 Top-20 币池；仅当 `K_STATARB` 过线时接入默认关闭的 `statarb_leg`（全关零回归，补单测）。
   - 严格按 `K_CARRY26 / K_SLOW / K_STATARB` 过线情况跑命中的近期 `p26_q3_*`、`p26_q3_best_mk` 以及 **5 年全历史 `p26_q3_best_5y`**，提交并 push。
3. **Track 4C（必跑容量审计）**：
   - 对现役最强联合原型（晋级 `Q_v3` 或 `p24_q_regd_10_net`）核算 `1k / 10k / 100k / 500k / 1M USDT` 五档参与度与平方根冲击拖拽（$Y = 0.50$），落盘 `reports/joint/phase26_slow_statarb_carry/capacity_audit.{md,json}`，提交并 push。

### Step 5 · 横向对比、一次性游离 HEAD Gate 1 v4 与全量收口（~85 分钟）
1. 实现 `src/joint/compare_p26.py` + `scripts/compare_phase26.py` + `tests/test_phase26_compare.py`（入库复现用例申请 `production_rule_sources` 夹具），同步 `JOINT_MODULES` / `JOINT_ALLOWED`（含 `src.stat_arb`）/ `P26_JOINT_CONFIGS` 与配置索引 `README.md`。
2. **先提交全部代码、配置与测试**，切换到 **游离 HEAD 干净检出**，一次性跑 Gate 1 v4（`outputs/_gate1/p26.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）。
3. 用正式 Gate 1 记录生成 `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}`，跑一次全量档测试确认全部入库复现用例通过，补完 `docs/PHASE26_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p26-slow-statarb-carry`。
