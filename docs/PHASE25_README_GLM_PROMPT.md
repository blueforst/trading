# 给 GLM 的 Phase 25 8 小时自治执行指令

研发团队已完成对 Phase 24（`feat/p24-joint-v2-and-cs-attn` @ `444f699`）的终审验收，结果 **全票通过**，并对你 `PHASE24_REGISTER.md` 追加 10 的 6 项事项作出书面裁定：
1. 工程口径 K3 / K4 / K5 / K9 / K11 / K18 勘误 / K19 **全部确认通过**；
2. 正式确立 `p24_q_regd_10_net` 为新一代 **开发期四支柱主力原型 `Q_v2`**，**盲测集（`2026-06-01+`）继续严格封存、本轮不解封**；
3. `p24_cap_28_a` 仅作对照组存档；Track 0 训练内剥离 `execution_watch` 确立为常设规范；`cost_aware.py` 折缓存退役沿用预批；
4. 历史汇总路径与 `stage` 标签**不回改**，仅从 Phase 25 新产出开始统一写相对仓根路径并按运行名前缀取 `stage` 标签。

本轮（Phase 25）按 **8 小时窗口（纯 CPU 主线约 5.0h；若 Track 1 触发条件轻量 GPU 训练则约 6.4h）** 安排，且**每完一轨立即提交并 push 到远端**，防止 5 小时额度中断造成返工。所有口径已在 `PHASE25_TASK_SPEC.md` 与 `phase25_matrix.yaml` 事前锁死，**请全程自治跑完，无需中途停机等确认**。

---

## 执行红线与防踩坑清单（继承 Phase 24 实战经验）

1. **封存与锁定区零越界**：绝不读 `2026-06-01+` 一个字节；锁定文件（含 `src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`src/data/`、`src/judge/`、`src/paper/`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）**0 改动**。
2. **AST 字面量红线**：严禁在 `src/indep_ai/`、`src/portfolio/`、`src/carry/` 任何文件（**含 docstring 与注释！**）中出现 `src.joint` 或 `src.data_ext` 字面量。
3. **内存并发限制**：Track 4 联合运行在建世界阶段 **至多 2 个进程并发**（或直接串行，单场仅 5–8 分钟），严防 64 GB 内存 OOM。
4. **游离 HEAD 跑 Gate 1 v4**：正式 Gate 1 v4 与全量档务必在 **游离 HEAD 干净检出** 上运行，规避 linked worktree 下 `test_git_commit_is_read_from_dot_git` 环境失败。
5. **严禁调参硬凑**：Track 1 / 2 / 3 未过独立门槛的一律不进 Track 4 联合账户；所有开关默认关闭、全关零回归。

---

## 逐步自治执行顺序（每步提交 + 推送远端）

### Step 0 · 合入 Phase 24 并建分支（~15 分钟）
1. 将 `feat/p24-joint-v2-and-cs-attn`（`444f699`）合入 `main` 并推送 `origin/main`。
2. 从最新 `main` 切出 `feat/p25-orthogonal-pillars-qv3`，落盘 `docs/PHASE25_REGISTER.md`（并实现 Phase 25 新汇总的相对路径与前缀 `stage` 口径，不改历史汇总），提交并 push。

### Step 1 · Track 1 中市值永续 AI（Rank 21–55，纯 CPU ~55 分钟）
1. 在 `src/indep_ai/universe.py` 新增默认字段 `rank_min: int = 1`（`pool_shortfall` 目标席位 `top_n - rank_min + 1`），在 `backtester.py` 新增默认关闭的 `max_adv_participation` / `reference_capital_usd`（注意保持既有 `TradingRules` 字段序锁！），写单测验证全关零回归、交集严格为 0 与 ADV 上限截断。
2. 跑只读预检 `reports/indep_ai/phase25_midcap/midcap_universe_audit.{md,json}`（断言每月与 Top-20 交集 = 0）。
3. 跑 2 场纯 CPU LightGBM（`p25_mid_lgbm_28`、`p25_mid_lgbm_pm`，各 ~10m）+ 4 个零重训 D / Regime 叠加格 + `Mid_LGBM_best` 的 `1,000 U` `u5/u10` 离散格；按 `K_MID`（主裁判用 `0.10%` 滑点档！）写出 `reports/indep_ai/phase25_midcap/trigger.json`，提交并 push。

### Step 2 · Track 2 短周期 AI（8H / 4H，Top-20，纯 CPU ~45 分钟）
1. 零魔改复用现有 `window.hold_hours` 与 `trading.decision_hours`（若 6 相位重放仅限 `decision_hours == 24`，对 `< 24` 干净标注跳过，不破 24H 逻辑），保持 `entry_thresh: 0.0020` / `exit_thresh: 0.0004` 成本门槛锁死。
2. 跑 3 场纯 CPU LightGBM（`p25_h8_lgbm_28`、`p25_h8_lgbm_pm`、`p25_h4_lgbm_pm`）+ 2 个最佳场 D / Regime 叠加格；按 `K_SHORT` 写出 `reports/indep_ai/phase25_short/trigger.json`，提交并 push。

### Step 3 · Track 3 5 年 Carry 扩容双时代验真（纯 CPU ~35 分钟）
1. 经 `src/joint/data_ext_adapter.py` 只读导出 5 年纯开发面板 `outputs/p25_dev_carry_5y_panels`（`2020-07-01 ~ 2026-05-31 23:00 UTC`，强断言 `< 2026-06-01`），审计落盘 `reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json`。
2. 跑 3 场 5 年单支柱 Carry（`p25_carry_base_5y`、`p25_carry_wide_5y`、`p25_carry_econ_5y`），独立拆报 Early (`2021-03~2023-11`)、Recent (`2023-12~2026-05`) 与 5 年全期；按 `K_CARRY` 双时代判据写出 `reports/carry/phase25_carry_5y/trigger.json`，提交并 push。

### Step 4 · *(条件触发)* 中市值轻量 GPU 异构补强（0 或 ~80 分钟）
- **仅当 Step 1 的 `K_MID` 通过时执行**：跑 `p25_mid_mlp_28`（单时点 `utc00` 成本感知、`--workers 3`、`fold_cache: true`，`p25_` 登记进 `test_phase16_cost_training.py`；若前 2 折外推墙钟 > 2.5h 则止损保留折缓存并改用 `Mid_LGBM_best`）+ 零重训 `p25_mid_blend_28` 与 `p25_mid_blend_reg_d`，更新 `dsr_audit`，提交并 push。
- 若 `K_MID` 未通过：跳过本步，直接进入 Step 5（同时更新 `dsr_audit` 纳入 Step 1 & 2 全部新运行）。

### Step 5 · Track 4 多支柱联合统一账户 `Q_v3`（纯 CPU ~65 分钟）
1. 在 `src/joint/quad_pillar.py` / `quad_pipeline.py` 实现默认关闭的 `extra_ai_legs: []`（共享 `2.2×` 保证金池、`all_perp_deleverage`、`internal_netting` 与 `bar_touch_fallback`，恒等式误差 ≤ `1e-13`），编写并通过 `tests/test_phase25_joint_v3.py`（断言全关与 Phase 24 `QuadAccount` 逐位零回归）。
2. 严格按 `K_MID / K_SHORT / K_CARRY` 的过线结果串行（或 ≤ 2 进程）跑命中的 `p25_q3_*` 联合运行及胜出场的 `bar_touch_fallback` 触价 Maker 核验（无一轨过线则记零运行证伪出口），提交并 push。

### Step 6 · 横向对比、一次性 Gate 1 v4 与全量收口（~85 分钟）
1. 实现 `src/joint/compare_p25.py` + `scripts/compare_phase25.py` + `tests/test_phase25_compare.py`（入库复现用例申请 `production_rule_sources` 夹具），补齐 `configs/*/README.md` 配置索引、同步 `dsr.PHASES` / `JOINT_MODULES` / `P25_JOINT_CONFIGS`。
2. **先提交全部代码、配置与测试**，切换到 **游离 HEAD 干净检出**，一次性跑正式 Gate 1 v4（`outputs/_gate1/p25.json`，要求 0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）。
3. 用正式 Gate 1 记录生成 `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`，跑一次全量档测试确认 Phase 23 / 24 / 25 入库复现用例全通，补完 `docs/PHASE25_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p25-orthogonal-pillars-qv3`。
