# Phase 31A 并行执行指令（直接发给第二个 GLM 会话 · 纯 CPU ~3.5 小时）

本任务设计为 **100% 纯 CPU、零 GPU、零文件冲突**，可以**立刻与正在收尾的 Phase 30 并行启动**！请严格遵守下方「并行隔离铁律」，再按 Step 0 → Track 1 → Track 2 → Track 3 顺序自主跑完。详细公式、参数与门槛见随任务附带的 `PHASE31A_TASK_SPEC.md` 与 `phase31a_matrix.yaml`。

---

## 并行隔离铁律（务必第一时间检查，违背任一条立即停止）

1. **绝不触碰 Phase 30 正在使用的主工作目录！** 在主仓库根目录执行一次：
   ```bash
   git worktree add ../trading_p31a -b feat/p31a-alpha-attrib-and-new-pillars origin/main
   ```
   此后本会话的一切编辑、运行、测试、提交、推送**全部在 `../trading_p31a` 目录内完成**。
2. **强制 0% GPU + 限制 CPU 线程 ≤ 4**（避免抢占 Phase 30 的 GPU 与 Gate 1 CPU 资源）：运行所有 Python / pytest 命令时统一带环境变量：
   ```bash
   CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
   ```
3. **只读共享本地面板，写入严格隔离**：通过 `--outputs-root <主仓库绝对路径>/outputs` 只读既有本地面板与 `p23_*` / `p28_*` 历史预测；本轮新缓存/明细只写到 `<outputs-root>/p31a_*`，**严禁写入或删除 `p30_*` 与 `_gate1/p30.json`**。
4. **零修改任何既有文件（保证与 Phase 30 合并 `main` 零冲突）**：
   - 本轮**只新增文件**（`src/alpha_lab/`、`scripts/run_phase31a_*.py`、`scripts/compare_phase31a.py`、`configs/alpha_lab/`、`reports/alpha_lab/`、`tests/test_phase31a_*.py`、`docs/PHASE31A_*`）；
   - **本轮禁止编辑任何既有 `src/*`、`tests/*`、`AGENTS.md`、`PROGRESS.md`**（等 Phase 30 验收合入 `main` 后再统一补记汇总文档）。
5. **红线不变**：封存盲测集（`2026-06-01+`）与前瞻封存区（`2026-12-01+`）100% 零字节读取；零外网下载；`src/alpha_lab/` 严禁导入 `src.data_ext`、`src.paper`，严禁在源码中出现 `basis_ls` / `stat_arb` / `macro_timing` 字样；`src/alpha_lab/pillars_*.py` 不导入 `src.indep_ai`。

---

## 执行步骤（Step 0 → Step 4）

### Step 0：建独立 worktree + 原件与事前登记入库（~10 分钟）
1. 在 `../trading_p31a` 确认起点为 `origin/main`（`fd5bf35`，已含 Phase 29 `Q_v3`）。
2. 将 `PHASE31A_TASK_SPEC.md`、`phase31a_matrix.yaml`、`PHASE31A_README_GLM_PROMPT.md` 逐字入库至 `docs/`，并在任何业务代码之前落盘事前登记 `docs/PHASE31A_REGISTER.md`（抄录锁定公式、16 个残差探针、8 个新支柱常数、硬准入门槛 `K_NEW_PILLAR31A` 与工程口径；开工后只追加）。提交并推送 `feat/p31a-alpha-attrib-and-new-pillars`。

### Step 1（Track 1）：AI 收益来源归因 + 16 探针残差法医审计（~0.8 小时 CPU）
1. 实现 `src/alpha_lab/attribution.py` 与 `src/alpha_lab/residuals.py`（及入口 `scripts/run_phase31a_attrib.py`）：
   - **解剖 A（账本盈利行为拆解）**：对 `BL_28_R1`、`REGIME_D`、`MH_7030` 拆解多空腿价差/资金费/手续费、持仓天数生命周期（Day 1 / 2–3 / 4–7 / 8+）、市值/ADV 层级（Tier 1–3）与 6 种大盘状态（含 V 型逼空反转日）；
   - **解剖 B（28 维 5 大行为族归因）**：计算 `F_MOM_REV / F_VOL_RANGE / F_FUNDING / F_VOLUME / F_ORDERFLOW` 对 `p23_lgbm_base_v2`、`p23_mlp_base_v2`、`BL_28_R1`、`MH_7030` 预测的截面 Spearman 与 Drop-one-group $\Delta R^2$，并用截面岭回归投影拆解「各行为族线性暴露 PnL vs 纯非线性交互 PnL」；
   - **解剖 C（16 探针遗漏信息残差扫描）**：严格因果构建 G1（K 线路径形态 5 项）、G2（跨币种领涨滞后 4 项）、G3（OI 与多空结构 4 项）、G4（基差与隐波交互 3 项）共 16 个探针，计算其对 `BL_28_R1` 与 `MH_7030` 样本外标准化残差 $e^{(z)}_{i,t}$ 及最惨 10% 错单日残差的 RankIC / ICIR / t-stat / 双时代符号一致性 / 与现役预测相关度 `|ρ|`，生成「Phase 31B 架构决策矩阵」。
   - 预留 `--extra-run` 选项便于后续 1 分钟补扫 Phase 30 模型。
2. 编写 `tests/test_phase31a_attrib.py`（含 16 探针篡改 `≥ t` 未来行情零变化单测、账本拆解加总严格等于总净利单测、封存 `< 2026-06-01` 断言）。
3. 跑完 Track 1，结果落盘 `reports/alpha_lab/phase31a_scout/attrib.{json,md}` 与 `residuals.{json,md}`，提交并推送。

### Step 2（Track 2）：四类全新独立盈利机制 × 8 候选 5 年零调参盲筛（~1.8 小时 CPU）
1. 实现严格隔离的 `src/alpha_lab/pillars_engine.py` 与 `src/alpha_lab/pillars_strategies.py`（仅依赖 `src.config` / `src.data` / `src.judge` 与本包自身，不导入 `src.indep_ai` / `src.data_ext`）及入口 `scripts/run_phase31a_pillars.py`：
   - 统一 5 年开发窗 `2021-03-01 ~ 2026-05-31`（1,918 天）、逐小时账本、真实资金费、4 档 Taker + 1H 触价回退 Maker、缺线 24H 强平、账务恒等式误差 `≤ 1e-13`；
   - 完整实现并事前锁定 8 个零调参候选（`configs/alpha_lab/p31a_*.yaml`）：
     - N1 领涨滞后扩散：`p31a_n1_leadlag_catchup`、`p31a_n1_leadlag_overreact`
     - N2 8H 资金费结算微结构：`p31a_n2_settle_post_rev`、`p31a_n2_settle_pre_drift`（严禁在 `T_settle` 前读取 `T_settle` 结算费率！）
     - N3 波动率压缩 / 隐波溢价：`p31a_n3_vol_squeeze_bo`、`p31a_n3_iv_rv_prem`
     - N4 BTC vs 山寨篮子跨层级轮动：`p31a_n4_btc_alt_dvol`、`p31a_n4_btc_alt_mom`
2. 编写 `tests/test_phase31a_pillars.py`（覆盖 8 个策略各自篡改未来行情零变化、N2 资金费结算时序防泄漏边界、账务恒等式 `≤ 1e-13`、触价 Maker 逻辑）。
3. 串行跑完 8 场 5 年回测（各只跑一次、零调参），落盘 `reports/alpha_lab/phase31a_pillars/runs/<id>/summary.{json,md}`，并按 `K_NEW_PILLAR31A` 机械生成 `reports/alpha_lab/phase31a_pillars/trigger.{json,md}`（与 `p29_q3_best_5y` / `REGIME_D` / `p26_t3_5y` 对齐算 `|ρ|`）。提交并推送。

### Step 3（Track 3）：汇总决策报告与隔离/质量验证（~0.4 小时 CPU）
1. 实现 `src/alpha_lab/compare_p31a.py` 与 `scripts/compare_phase31a.py`，生成主决策报告 `reports/alpha_lab/phase31a_scout/report.{md,json}`（汇总 ① AI 盈利行为与行为族归因、② 16 探针残差审计与 Phase 31B 架构决策矩阵、③ 8 支柱 `K_NEW_PILLAR31A` 盲筛与正交相关矩阵、④ 封存零越界核验）。
2. 编写 `tests/test_phase31a_isolation.py`（检查 `src/alpha_lab/` 双向 AST 隔离、禁止导入 `data_ext` / `paper`、使用 `assert_gfm_tables` 对 Phase 31A 全部 `.md` 逐表断言、扫描全部新 JSON 确认最晚日期 `≤ 2026-05-31`）。
3. 在 `../trading_p31a` 中以 4 线程上限跑通快速隔离与专项测试套件 + Ruff 清零：
   ```bash
   CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 \
     uv run pytest tests/test_phase31a_*.py tests/test_data_ext_isolation.py tests/test_phase9_indep_ai.py -q
   uv run ruff check src/alpha_lab scripts/run_phase31a_*.py scripts/compare_phase31a.py tests/test_phase31a_*.py
   ```
   *(注：为不与正在收尾的 Phase 30 争抢 CPU，本轮不在并行期间重复跑 35 分钟的全量回归档；待 Phase 30 合入 `main` 后再统一合并与全量回归。)*
4. 补录 `docs/PHASE31A_REGISTER.md` 文末追加，提交并推送 `feat/p31a-alpha-attrib-and-new-pillars`（**不合并 `main`**），汇报收工。
