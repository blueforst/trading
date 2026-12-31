# Phase 34 执行指令（发给 GLM · 15 小时预算 · 先合 Phase 33 再开 Phase 34）

请严格按以下顺序执行，**零调参、每场正式实验只跑一次、遇任何规格书或契约门禁失败立刻 fail-closed 停止并在登记中如实记录，严禁凑数或放宽阈值**。

---

## 一、先收口 Phase 33（Step 0 前置）

Phase 33 二次返工（`origin/feat/p33-smallcap-perp-maker @ 55cca2d`）已通过研发团队终验 **PASS**。请先执行合并：
1. `git checkout main && git pull --ff-only origin main`（确认起点 `d3f35b2`）；
2. `git merge --no-ff feat/p33-smallcap-perp-maker`（指向 `55cca2d`，不改任何代码与报告）；
3. 校验 `git diff 55cca2d..HEAD` 为空后推送 `git push origin main`；
4. 从新 `main` 切出本轮分支：`git checkout -b feat/p34-smallcap-exec-orth-paperv2`。

---

## 二、铁律与不可逾越的红线（与 Phase 33 V2 同等严苛）

1. **封存区 100% 零读取**：`2026-06-01+` 盲测区、`2026-12-01+` 实盘前瞻区、`outputs/paper_q1_guard/` 与 `reports/paper/` **一个字节都不读、不写**；全程**零外网请求**。
2. **锁定层 0 字节改动**：`src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/`、`src/paper/`、历史已入库 `comparison.{md,json}` 与已落盘历史格 `summary.json` 严禁改动。五分支 AST 隔离不可破坏（`src/indep_ai/` 严禁导入 `src/alpha_lab/` 或 `src/joint/`）。
3. **默认关闭 + 零回归**：所有新开关默认关闭；全关时历史测试与黄金摘要逐字节复现；`src/joint/quad_pipeline.py` 写 `summary.json` 补齐 `newline="\n"`（仅影响新运行）。
4. **工程可靠性零妥协（吸取 Phase 33 两次返工教训）**：
   - **GPU 训练前强制过逐位门禁**：用 `TRADING_FAST_FIT=0` vs `=1` 对 `36d + cs_residual` 与 `36d + cs_vol_orth` 各跑 1 对（折 10 种子 42 × 2 轮），采用 V2-P0-3 同款显式契约（完整 5 个 summary hash 键 + 完整 7 元 pkl 载荷 + 有限正耗时 + 先判后印），落盘 `reports/joint/phase34_smallcap_orth_paperv2/fast_fit_parity_p34.json`；**不是 `ALL IDENTICAL` 严禁启动正式 GPU 训练！**
   - **零重训格强制原子落盘**：全部经 `write_cell_atomic`（写格锁 + `_source.json` 明细清单 + `_complete.json` 三件套与明细 SHA-256），横向对比 `compare_p34.py` 强制 `verify_landed_cell(..., require_details=True)` + 登记方案全量核验 + 完整日历封存核验 + `write_report` 版本指针 `comparison.version.json`。
   - **严禁假测试与吞参数替身**：所有测试替身必须与真函数严格同签名（禁止 `*extra`），每条主功能必须有**真实入口 + 故障注入 + 因果反泄漏**用例。
5. **只推送分支、不合并 `main`**：完成后推送 `origin/feat/p34-smallcap-exec-orth-paperv2`，等待研发团队独立红队终验。

---

## 三、分步执行路线（严格按序，预计总耗时 14.0 ~ 14.7 小时 ≤ 15 小时）

### Step 0 · 原件入库与开工登记（~0.3h）
1. 将研发团队下发的三份原件入库为 `docs/PHASE34_TASK_SPEC.md`、`docs/phase34_matrix.yaml`、`docs/PHASE34_README_GLM_PROMPT.md`；
2. `src/indep_ai/dsr.py` 的 `PHASES` 追加 `("p34_", "阶段三十四")` 并同步 `tests/test_phase23_compare.py` 尾部断言；
3. `src/joint/quad_pipeline.py` 写 `summary.json` 补 `newline="\n"`；
4. 开工前落盘 `docs/PHASE34_REGISTER.md`（锁定 `K34-0 ~ K34-9`、矩阵对象、参数闭式与全部门禁阈值）。

### Track 1 · 千 U 实盘执行破壁（~2.3h · 纯 CPU）
1. **Track 1A（`src/indep_ai/backtester.py` + `execution.py` + `cells.py`）**：
   - 新增默认关闭开关 `TradingRules.affordability_mode`（`None / "skip_unaffordable" / "skip_and_reallocate"`）；
   - 严格保持完整 Top-20 截面去均值（保留 BTC/ETH 锚点），在 `bt._phase10_decision` 内以两遍精确因果 `map_targets`（自动计入 `s_vol` / 防守档 `regime=0.50` / `net_cap` / 联合层 `ai_scale=0.60`）结合严格因果上一有效收盘价 `P_j(i-1)`、当前权益 `equity_dec` 与逐币 `SymbolFilter(min_notional, qty_step)` 判定最小有效下单额 $M_j(i)$；
   - 跳过不可成交空仓开仓（`STAY`）、降级不可成交反手为纯平旧仓（`EXIT`）、抑制碎单同向调仓（`HOLD`），**绝不拦截任何平仓/减仓/退池**；`skip_and_reallocate` 仅向同侧活跃合约等比再分配跳过预算并硬截顶 `max_single_weight`；
   - 写 `tests/test_phase34_smallcap_exec.py` 并过检；
   - 跑 Track 1A 5 个零重训格（`p34_exec_base`, `p34_exec_ex_btc1`, `p34_exec_skip_u`, `p34_exec_realloc_u`, `p34_exec_sifo_skip_u`，其中 `skip_u` / `realloc_u` 登记含 `10000 U` 恢复档）全部经 `write_cell_atomic` 落盘。
2. **Track 1B（`src/joint/quad_pillar.py` + `quad_pipeline.py` + 8 场联合矩阵）**：
   - 透传 `ai.trading.affordability_mode`（默认 `None` 零回归，`AiLeg.on_decided` 与独立 AI 线单源复用 `bt._phase10_decision`）；
   - 按 `phase34_matrix.yaml` 机械选出 Track 1A 的主模式（6 场）与次模式（2 场），不重跑 Phase 33 的 16 场，跑 **8 场纯永续 `Q_v3_perp` 受限矩阵**落盘 `reports/joint/phase34_smallcap_orth_paperv2/exec_matrix.json`（带独占锁 + 累计 `conservative_equity` 恒等式 `<= 1e-9`）。

### Track 2 · 第二代正交 AI 架构：36d 内生结构 × `cs_vol_orth`（~6.8h ~ 7.5h · CPU + GPU）
1. **代码与单测（~1.0h）**：
   - 新建 `src/indep_ai/xsec_struct.py` 实现 8 维严格因果内生结构特征（`xlag_corr_btc_168h`, `xlag_btc_beta_resid_24h`, `xlag_btc_lead4h_gap`, `xlag_eth_lead4h_gap`, `path_lower_wick_24h`, `path_efficiency_24h`, `basis_24h_mean`, `basis_72h_z`），接入 `window.xsec_struct_features: bool = False`（默认关；开启时显式配置 `data.aux_panel_dir: outputs/p13a_dev_panels/aux_panel`）与 `world_fingerprint`；
   - `src/indep_ai/dataset.py` 新增 `window.label_mode: "cs_vol_orth"` 与 `SampleTable.y_vol_orth`（同决策时点截面去 `vol_168h` 线性投影，`y_fit` 返回 `y_vol_orth`，不改 `y` 与 `y_residual`）；
   - 写 `tests/test_phase34_orth_arch.py`（核验 8 列与 `alpha_lab/residuals.py` 误差 `<= 1e-12`、篡改未来 K 线 0 变化、`cs_vol_orth` 零均值且零 `vol_168h` 协方差、36d `mlp_multitask` 闭式参数量 **`10,405`** 核验、指纹隔离）并全部过检。
2. **前置逐位门禁（~0.2h · GPU）**：
   - 对 `mlp_36d_res` 与 `mlp_36d_vorth` 跑 `TRADING_FAST_FIT=0 vs 1` 折 10 种子 42 × 2 轮逐位对账，落盘 `fast_fit_parity_p34.json`；两对均 `ALL IDENTICAL` 才进入正式训练。
3. **正式训练（零调参，21 折 × 9 种子，每场只跑一次）**：
   - CPU 3 场 LGBM（总 ~0.45h）：`p34_lgbm_36d_res`、`p34_lgbm_28d_vorth`、`p34_lgbm_36d_vorth`；
   - GPU 2 场 6 相位 `cost_aware` MLP（`TRADING_FAST_FIT=1 --workers 3`，RTX 3060 每场 ~2.4h，总 ~4.8h，闭式 `10,405` 参数）：`p34_mlp_36d_res`、`p34_mlp_36d_vorth`（开 `fold_cache: true`，计划任务/后台防中断安全续跑）。
4. **零重训融合格与条件联合（~0.5h ~ 1.2h · CPU）**：
   - 经 `write_cell_atomic` 落盘 4 个融合格：`p34_blend_36d_res_regd`、`p34_blend_36d_vorth_regd`、`p34_blend_regd_vorth_7030`、`p34_blend_36d_res_vorth_7030`；
   - 仅当 `K_ORTH34` 分支 A 或分支 B 机械过线时，触发 Track 2C 4 场纯永续联合复核（否则 0 运行并如实记「未触发」）。

### Track 3 · 独立隔离离线模拟盘 `src/paper_v2/`（~2.2h · 纯 CPU）
1. 新建 `src/paper_v2/`（`config_v2.py` / `freeze_v2.py` / `shadow_ledger_v2.py` / `reporter_v2.py` / `runner_v2.py`）、`scripts/run_paper_v2.py`、`configs/paper_v2/{q_v3_perp_k1000,q_v3_k2000}.yaml`；
2. 完整实现动态腿集合（3 支柱纯永续 / 4 支柱）、逐币 `minNotional/qtyStep` 离散执行、`0.08%` Taker 与 `0.02%` VIP0 `bar_touch_fallback` Maker 双影子账本（恒等式 `<= 1e-10`）、`lgbm / mlp_multitask / blend` 冻结契约与 Schema v2 哈希链 `ledger_v2.jsonl`、`--smoke-test`、`--replay-booked`、`--verify-chain`；
3. 写 `tests/test_phase34_paper_v2.py`（AST/正则安全边界全扫 + 离线 3/4 支柱端到端冒烟 + 篡改与幂等测试），确认 `src/paper/` 与 `outputs/paper_q1_guard/` **0 字节触碰**。

### Track 4 · 横向对比、Gate 1 v4 与收口推送（~2.4h · 纯 CPU）
1. 实现 `src/joint/compare_p34.py` + `scripts/compare_phase34.py`（全部 3 份新测试入 `CRITICAL_GLOBS`），同步更新 `reports/indep_ai/dsr_audit/summary.{md,json}`；
2. 冻结代码提交后，在**干净游离 HEAD worktree** 上实跑 Gate 1 v4（`outputs/_gate1/p34.json`，要求 `0 failed / 0 skipped`，Ruff 维持基线 6 条 `src/judge/` B905），并以 `--gate-1 passed --test-record outputs/_gate1/p34.json` 正式生成 `reports/joint/phase34_smallcap_orth_paperv2/comparison.{md,json,version.json}`；
3. 跑完**全量 `uv run pytest -q`**（退出码 0，如实记录 passed 与 historical skipped 计数）；
4. 更新 `docs/PHASE34_REGISTER.md`、`docs/PHASE34_SUMMARY.md`、`PROGRESS.md`（严格 `< 1,000` 行）、`AGENTS.md`，推送 `origin/feat/p34-smallcap-exec-orth-paperv2`（**不合并 `main`**），反馈最终提交链与一页结论等待研发团队红队验收。
