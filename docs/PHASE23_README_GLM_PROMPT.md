# Phase 23 · GLM 执行指令（可直接复制给 GLM）

请严格按以下顺序执行，全程不得触碰锁定区与既有数据集实现（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`），不得读取或导出 `2026-06-01` 起的封存盲测集与 `2026-12-01` 起的实盘前瞻封存区一个字节，保持 `src/indep_ai/` 与 `src/data_ext/` / `src/joint/` 的双向 AST 隔离；所有正式实验**零调参、各只跑一次**，所有新行为开关代码默认值必须为关闭。

---

## Step 0：合并 `fix/p22-engineering-hardening` 到 `main` 并落盘事前登记

1. 先检查并清理本机是否残留任何未注销的 `p22fix_*` 计划任务（`Get-ScheduledTask`），确保本机空闲无干扰负载。
2. 研发团队已审毕 `origin/fix/p22-engineering-hardening`（`f789fb14d36b6f55ac39ac406e448871ab9a035e`），批准合入 `main`：
   - 切回 `main`，用 `--no-ff` 合入 `origin/fix/p22-engineering-hardening`（`f789fb14d`）；
   - 跑日常快速回归 `uv run pytest -m "not slow and not historical" -n 3 --dist loadgroup -q` 与 `uvx ruff check`（仅锁定区 `src/judge/` 既有 6 条 B905）；
   - 确认无误后 `git push origin main`。
3. 从新 `main` 切出研究分支 `feat/p23-batch2-orthogonal-alpha`。
4. 将本任务包的 `PHASE23_TASK_SPEC.md`、`phase23_matrix.yaml`、`PHASE23_README_GLM_PROMPT.md` 原件落入 `docs/`，并在编写任何业务代码之前先落盘事前登记 `docs/PHASE23_REGISTER.md`（逐项抄录研发团队裁决、全部锁定公式、实验矩阵、条件触发规则、停止条件与验收口径；开工后只在文末追加，严禁改写登记项），提交并推送一次登记基线。

---

## Step 1：合规底座补齐与 Pack P 机械 Pre-Check（CPU，约 15 分钟）

1. **Batch 2 发布完整性前置核验**：执行 `uv run python scripts/data_ext/ingest_batch2.py --check-publication`，必须退出码 `0` 且不改写原盘文件才继续（非 0 立即停止汇报）。
2. **适配器导出两套物理封存开发面板**（仅修改 `src/joint/data_ext_adapter.py`，新增入口 `scripts/build_p23_dev_panels.py`，支持 `--smoke-test`）：
   - `outputs/p23_dev_t3_panels/{panel,spot_panel,metrics_panel}/`（`2022-11-01 ~ 2026-05-31 23:00 UTC`，每表落盘前后均断言 `max(timestamp) < DEV_SEALED_FROM`；审计入库 `reports/joint/phase23_dev_panels/t3_adapter_audit.json`）；
   - `outputs/p23_dev_batch2_panel/{per_symbol_1h.parquet,market_1h.parquet}`（`2020-01-01 ~ 2026-05-31 23:00 UTC`；源 1 溢价取自 Batch 1 月度归档 + REST 回补并核对与 `aux_panel` 共有行最大绝对差 `0`；不补 2 个缺失归档；市场级特征严格按 `available_time <= t` 对齐，DefiLlama 含 T−1 主列与 T−2 对照列，Deribit `2021-03-24` 前留 `NaN` + `dvol_avail = 0.0`；落盘前后断言 `max(timestamp) < DEV_SEALED_FROM`；审计入库 `reports/joint/phase23_dev_panels/batch2_adapter_audit.json`）。**绝不改写 `outputs/p13a_dev_panels/`**。
3. **补跑唯一一场纯开发窗 `T3_ASVOL`（`p23_ref_t3_dev`）**：
   - 新增配置 `configs/portfolio/p23_ref_t3_dev.yaml`（与 `p9_ctrl_t3_acct_svol.yaml` 规则常数逐字一致，仅面板目录改指 `outputs/p23_dev_t3_panels/`、`end` 与 `oos_end` 设为 `2026-05-31 23:00:00`）；
   - 运行一次 `uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p23_ref_t3_dev.yaml --run-id p23_ref_t3_dev`；
   - 核验账务恒等式误差 `< 1e-9` 且 `outputs/p23_ref_t3_dev/daily_nav.csv` 完整日期向量严格为 `2023-12-01 ~ 2026-05-31`（913 天）后，将其三件文件（`config_snapshot.yaml` / `summary.json` / `daily_nav.csv`）的 `(size, sha256)` 登记入 `src/indep_ai/compare_p9.py:RULE_DEV_SOURCES["p23_ref_t3_dev"]`（不改动历史 `p9_ctrl_t3_acct_svol`）。
4. **只读 Pre-Check（锁定 Pack P 维数）**：
   - 新增 `src/indep_ai/batch2_features.py`（AST 隔离，不导入 `src.data_ext` / `src.joint`）与只读入口 `scripts/check_phase23_pack_p.py` → 产出 `reports/indep_ai/phase23_orthogonal_alpha/pack_p_precheck.{md,json}`；
   - 按规格书第 3.2(A) 节机械判定 `prem_range_rel_hl` 的 `max |ρ| ≤ 0.45`：通过则 `Pack P` 锁 3 维，否则自动剔除锁 2 维，并追加写入 `docs/PHASE23_REGISTER.md`。

---

## Step 2：Track 0 · 因果 Regime 风险缩放（零重训，CPU 约 10 分钟）

1. 在 `src/indep_ai/backtester.py` 新增默认关闭开关 `trading.regime_scale_mode`（`"off"` / `"defensive"` / `"symmetric"`；关闭时与 Phase 22-FIX 逐字节一致），严格按规格书第 3.2(B) 节实现 365 天滚动 / 90 天冷启动因果经验百分位与乘性波动目标缩放（位于硬敞口上限与保守订单复核之前）。
2. 先写未来扰动测试（篡改 `t+1` 及之后的宏观/期权/稳定币记录，断言 `t` 时刻缩放系数与订单误差为 `0`）与关闭零回归测试并跑通。
3. 在真实开发面板上零重训运行 6 个主格（`G2-0-new`、`D-G3F3`、`R2-db03` × `R0_DEF` / `R0_SYM`，显式开 `trading.execution_watch: true`）+ 2 个 DefiLlama **T−2 滞后敏感性**格（`D-G3F3` × 两模式）+ **全窗事后分位 vs 因果滚动分位衰减审计**。
4. 按 `phase23_matrix.yaml` 中的 `promotion_rule` 自动记录 Track 0 是否放行进 Track 2。

---

## Step 3：Track 1 · 精简正交扩维受控训练（`strict_v2` + `FOLD_CACHE_FORMAT=3`）

1. 在 `src/indep_ai/pipeline.py` 接入默认关闭的 `window.batch2_feature_groups`（调用 `batch2_features.py` 在 `SampleTable` 上追加列，**零改动 `src/indep_ai/dataset.py`**；将特征组名、Batch 2 面板摘要与 `batch2_features.py` 源码哈希并入 `FOLD_CACHE_FORMAT = 3` 折缓存指纹与复用签名）。
2. 先用合成面板跑通 `--smoke-test` 与未来扰动单测，再在真实开发面板上做 1 组 2 种子静默干跑（不落盘、不看绩效）确认无崩溃与显存正常。
3. 正式训练（**零调参、各只跑一次**；全部 6 份配置显式开启 `boundary_version: strict_v2`、统一 P0 执行基线、`trading.execution_watch: true`、`run.fold_cache: true`、`diagnostics.training_curves: true`）：
   - **CPU LightGBM 3 场**（`db03` 评估档）：`p23_lgbm_base_v2`、`p23_lgbm_p`、`p23_lgbm_pm`；
   - **GPU 六时点成本感知 MLP 3 场**（`p22_r1_six` 骨架，`λ_g=0.03, λ_f=0.30`，`--workers 3` **顺序逐场跑，训练期间本卡不同时跑测试或其他训练**）：`p23_mlp_base_v2`、`p23_mlp_p`、`p23_mlp_pm`；每场同步用 `--reuse-preds ... --reuse-alt` 产 `R2` 评估（零重训），并在同 `db03` 档补跑零重训 **D 路径（`resize_fraction = 0.5`）** 与 **1,000U（5U / 10U）** 离散复核。

---

## Step 4：Track 2 · 异构预测级融合（零重训，CPU 约 10 分钟）

1. 新增 `src/indep_ai/blend.py`（严格按规格书第 3.2(C) 节实现同组单时点截面标准化 50/50 融合，校验双源预测 SHA-256 与对齐），写完单元测试并验证零泄露。
2. 跑必跑 2 场：`p23_blend_base_v2_r1`（`L0_v2` + `M0_v2` R1）、`p23_blend_base_v2_r2`（`L0_v2` + `M0_v2` R2），每场均出 `db03` 的 A 路径、D 路径及 1,000U（5U / 10U）离散复核。
3. 严格按 `phase23_matrix.yaml` 的 `conditional_cells` 判定是否触发 `p23_blend_b2_r1` / `p23_blend_b2_r2` 与 `p23_blend_regime`——**未达触发条件严禁补跑，达触发条件必须跑齐**。

---

## Step 5：横向对比、Gate 1 v4 正式记录与推送

1. 新增 `src/indep_ai/compare_p23.py` 与 `scripts/compare_phase23.py`（复用 Phase 22-FIX 的 Gate 1 v4 校验机制），生成 `reports/indep_ai/phase23_orthogonal_alpha/comparison.{md,json}`：
   - 首页四问直答：① 因果 Regime 缩放是否有效及因果衰减幅度；② Batch 2 正交特征在 LGBM 与 MLP 上各自带来多少增量、`N_eff` 是否突破 `2.78`；③ 异构预测级融合是否同时击穿夏普、极差与 6 相位下限；④ 哪些候选进入复核名单（双参照 G2 六项 + `p23_ref_t3_dev` 合规相关性 + 第 7 项 DSR + 1,000U 可执行性）；
   - 全量配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 `20261215` × 90%）、三段时代、三大崩盘、6 相位、五档成本 + Maker、全覆盖事后敞口观测表、DSR 试验池披露。
2. 同步重生成 `reports/indep_ai/dsr_audit/summary.{md,json}`（不打开任何非开发窗汇总）。
3. 新增 `tests/test_phase23_orthogonal_alpha.py`（覆盖 `prem_range_rel_hl` / `batch2_features` / `regime_scale` / `blend` 的未来扰动反泄露、关闭逐字节零回归、封存断言、AST 隔离、`RULE_DEV_SOURCES` 校验、条件触发逻辑与对比脚本）；更新 `INDEP_MODULES`、`AGENTS.md`、`PROGRESS.md` 与 `configs/indep_ai/README.md`。
4. **Gate 1 v4 闭环防死锁顺序**：
   - 先完成全部代码与文档提交（除最终对比报告的 Gate 1 依据外），确保工作树干净；
   - 在最终候选提交上执行一次未修改的正式 Gate 1 v4 记录（`-m "not historical" -n 3 --dist loadgroup -q -p no:cacheprovider`，`0 failed / 0 error / 0 skip`，Ruff 仅锁定区 6 条 B905），用 `--gate-1 passed --test-record <记录>` 生成最终 `comparison.{md,json}` 并确认 `tests/` 全量档（`-n 3 --dist loadgroup -q`）无新增失败；
   - 注销所有计划任务，推送 `git push -u origin feat/p23-batch2-orthogonal-alpha`，回传分支、完整 SHA、报告链接、复现命令及首页四问实测结论。
