# Phase 34 零信任红队终验返工单（`REWORK` · 不准合入 `main`）

- **审计对象**：`origin/feat/p34-smallcap-exec-orth-paperv2 @ 9a07e51`（冻结提交 `42b1f98`，分支起点 `main = ff2ddf2`）
- **终验裁定**：**REWORK（发回返工，禁止合入 `main`）**
- **预计返工耗时**：**约 1.5 ~ 2.0 小时（纯 CPU 重放 + ~5 分钟 GPU 干净重录 parity；Track 2 五场训练与四个融合格已独立过检，零 GPU 重训！）**

---

## 0. 独立红队已放行部分（严禁重训、零字节不动）

经研发团队在隔离镜像内独立实测 + 故障注入验证，以下产物**已确认完全过关，本次返工不得重训或篡改**：

1. **Step 0 合并与封存边界**：`main = ff2ddf2` 树与 `55cca2d` 零字节差；`src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/`、`src/paper/`、`reports/paper/`、`outputs/paper_q1_guard/` 均 0 字节改动；盲测区（`2026-06-01+`）与实盘前瞻区（`2026-12-01+`）零越界。
2. **Track 2 算法与训练产物（100% 干净、零泄漏，禁止重训）**：
   - 5 份训练配置 `p34_{lgbm,mlp}_*.yaml` 相对 `p23_{lgbm,mlp}_base_v2.yaml` 均为严格单变量对照，MLP 闭式参数量精确 `10,405`；
   - `src/indep_ai/xsec_struct.py` 8 维特征与 `src/alpha_lab/residuals.py::build_probes` 同输入最大误差 **`0.00e+00`**，篡改未来 `>= t` OHLCV 与 `premium_close` 输出 **`0.0`** 比特变化；
   - `src/indep_ai/dataset.py::vol_orth_labels` 截面 `|mean| = 8.67e-18 < 1e-12`、`|cov(y_orth, vol_168h)| = 1.59e-13 < 1e-10`，跨时间戳 0 比特干扰，原始 `y` / `y_residual` 未被篡改；
   - **因此 5 场训练运行（`p34_lgbm_36d_res` / `p34_lgbm_28d_vorth` / `p34_lgbm_36d_vorth` / `p34_mlp_36d_res` / `p34_mlp_36d_vorth`）与 4 个融合格（`reports/indep_ai/phase34_orth_ai/runs/*`）全部原样保留，零重训！**
3. **Track 1A 对照格**：`p34_exec_base` 与 `p34_exec_ex_btc1` 未开 `affordability_mode`，不受下述 P0-1 影响，原样保留（返工后须再次断言与 Phase 33 `p33_ai_base_sc` 逐位一致）。

---

## 1. 必须彻底修复的 P0 阻塞缺陷（全部已由独立脚本复现铁证）

### P0-1 · Track 1A / 1B `src/indep_ai/backtester.py::_AffordGuard` 与实际发单权重脱节（3 处顺序漏洞）

**红队复现事实**：
- 入库数据直接暴露该缺陷：`p34_exec_sifo_skip_u`（`open_fraction=0.5` + `affordability_mode="skip_unaffordable"`）在 `\$1k` 下仍有 **175 笔 `OPEN` 拒单（`\$9,389`，其中 BTC 被拒 137 笔 / `\$9,010`）**，总拒单占比反而飙至 `5.22%`（中位 `4.56%`）；`p34_exec_skip_u` / `p34_exec_realloc_u` 仍有 **117 ~ 130 笔 `RESIZE` 拒单（`\$4,524 ~ \$4,644`，占全部剩余拒单名义 73% ~ 78%）+ 40 ~ 55 笔 `OPEN` 拒单**；联合矩阵 `t34_recent_perp_k2000_binance_usdm_realloc` 的 AI 被拒名义占比反超 Phase 33 基准（`5.68%` vs `5.47%`）。
- 研发团队最小合成复现均已 100% 实锤：
  - `open_fraction=0.5` + `skip_unaffordable`（`\$1k`, BTC `\$50k`, `M=\$100`, 折前 `\$150`, 折后 `\$75`）→ `n_rejected_min_notional = 5`（`\$252.7`）；
  - `resize_fraction=0.5` + `skip_unaffordable`（`\$2k`, BTC ADD `+\$140` 折半成 `+\$70 < \$100`）→ `n_rejected_min_notional = 4`（`\$202.8`）。

**代码根因（`src/indep_ai/backtester.py` lines 1998–2079）**：
1. **`_adjust_order_weight` 发生在守卫之后（line 2049–2050）**：`afford.judge`（line 1998）与 `afford.settle`（line 2005）拿**未乘 `open_fraction` / `resize_fraction` / `selloff_open_fraction`** 的权重和 `M_j(i)` 比较；放行后第 2050 行立刻把实际发单权重砍半，导致发单名义跌破 `M_j(i)` 撞上 `DiscreteExecution` 拒单！
2. **`HOLD / KEPT` 死区触发的 `RESIZE` 100% 绕过守卫（line 2034 & 2046）**：`resize = kind in (HOLD, KEPT) and j in book and abs(weight - book[j]) > rules.rebalance_deadband` 在 `afford.judge` / `afford.settle` 期间 `kind` 仍是 `HOLD / KEPT`，`affordability_judgement` 直接 `continue` 放过，随后第 2046–2050 行将其转为 `label = RESIZE`（并乘 `resize_fraction=0.5`）直接送去拒单！
3. **`order_risk_review`（line 2010–2025）发生在 `afford.settle` 之后**：风险复核把 `OPEN / RESIZE` 压缩到低于 `M_j(i)` 后不再复判，直接发往交易所被拒（导致无 `open_fraction` 的 `skip_u` / `realloc_u` 仍有 `40 ~ 55` 笔 `OPEN` 拒单）！

**强制修复方案**：
1. 在 `affordability_judgement`（Pass 1 `judge` 与 Pass 2 `settle` 共用）中，**按真实发单权重判定**：
   - 将有效动作集合扩展为：
     - `OPEN`：用 `w_emit = _adjust_order_weight(rules, OPEN, w_final, 0.0, selloff_active=selloff_active)`（当 `open_fraction` 或 `selloff_active and selloff_open_fraction` 开启时）判定 `|w_emit| * E_i < M_j(i)`；
     - `REVERSE`：新腿仍以 `|w_final| * E_i < M_j(i)` 判定（反手降级为纯平旧仓 `EXIT`，绝不拦截平旧仓）；
     - `RESIZE` **以及** `HOLD / KEPT` 越过 `rebalance_deadband` 触发的调仓（即 `kind == RESIZE` 或 `kind in (HOLD, KEPT) and j in book and abs(w_final - book[j]) > rules.rebalance_deadband`）：先判断是否为同向**减仓**（`book_j != 0 and w_final * book_j > 0 and |w_final| < |book_j|`，减仓在交易所 `reduce_exempt` 下不因 `minNotional` 被拒，仅当 `step` 截零时可能 `rounded_to_zero`，保持不阻断必要减仓或按与 `DiscreteExecution` 一致的减仓豁免规则清晰登记！）；对**同向加仓**（及非减仓 `RESIZE`），用 `w_emit = _adjust_order_weight(rules, RESIZE, w_final, book_j)` 判定实际增量 `|w_emit - book_j| * E_i < M_j(i)`，不达标则改写为 `book_j / HOLD`（同时记录到 `afford.events`）。
   - `EXIT / EXIT_POOL / EXIT_FLIP / STAY` 与减仓平仓路径**无条件放行**。
2. 在 `review_orders`（line 2010–2025）之后增加**复核后终检（`afford.settle_reviewed`）**：若 `reviewed[j]` 的 `item.label` 是风险增加型指令（`OPEN` / `REVERSE` / 同向加仓 `RESIZE`）且复核压缩后的实际发单名义 `< M_j(i)`，单次抑制为不发单（`REVERSE` 降级为纯平旧仓 `EXIT`，不重跑 `review_orders`——抑制风险增加单只会进一步降低总/净敞口，严格保持风险复核可行性！），计入 `afford.counts["n_post_review_suppress"]`。
3. **强制新增回归单测（`tests/test_phase34_smallcap_exec.py`）**：
   - 上述红队复现场景 1（`open_fraction=0.5` + `skip_unaffordable`）：断言修复前 BTC 被拒 `> 0`，修复后 BTC `n_rejected_min_notional == 0`；
   - 上述红队复现场景 2（`resize_fraction=0.5` + `skip_unaffordable`）：断言修复后 BTC 加仓 `RESIZE` 被守卫拦截、`n_rejected_min_notional == 0`；
   - `HOLD / KEPT` 死区触发加仓 `RESIZE` 场景：断言进入守卫拦截，不再绕过；
   - `order_risk_review` 压缩 `OPEN` 跌破 `M_j(i)` 场景：断言由 `settle_reviewed` 拦截，`n_rejected_min_notional == 0`；
   - `affordability_mode=None` 全关时与历史结果 **0 比特差异**。
4. **仅重跑受影响的 Track 1 纯 CPU 产物**（先删旧格目录或走原子替换，严禁残留半成品）：
   - Track 1A 仅重跑 **3 格**（`p34_exec_skip_u`、`p34_exec_realloc_u`、`p34_exec_sifo_skip_u`；`p34_exec_base` 与 `p34_exec_ex_btc1` 不重跑）；
   - 按新 Track 1A 结果机械重选主/次模式，重跑 Track 1B **8 场**纯永续联合矩阵（覆写落盘 `exec_matrix.json`，并核验累计 `conservative_equity` 恒等式 `<= 1e-9`）。

---

### P0-2 · Track 3 `src/paper_v2/` 四处真实工程缺陷（全部已红队复现）

1. **P0-2a（空头预算再分配 100% 死代码 — `src/paper_v2/shadow_ledger_v2.py` line 178）**：
   - 现状：`freed = sum(order.target_weight for order, _ in skipped if order.target_weight * side > 0.0)`；当 `side == -1.0` 时 `freed < 0`，下一行 `if not pool or freed <= 0.0: continue` 导致空头侧跳过预算**永远 0 分配**！
   - 修复：改为 `freed = sum(abs(order.target_weight) for order, _ in skipped if order.target_weight * side > 0.0)`。
2. **P0-2b（跨支柱预算串联污染 — `src/paper_v2/shadow_ledger_v2.py` line 176–182）**：
   - 现状：`apply_affordability` 把 `cta / carry / oi / ai` 所有腿混在同一个 `pool` 里再分配，跳过 CTA BTC（`+0.08`）把预算错加到 AI SOL（`+0.05 → +0.13`）上！
   - 修复：按 `(order.leg, side)` **分腿独立同侧再分配**（每条腿各自使用本腿封顶权重，严禁跨支柱串流！）。
3. **P0-2c（加仓增量口径错位 + 非因果参考价 — `src/paper_v2/shadow_ledger_v2.py` lines 168–172 & 259）**：
   - 现状：同向加仓检查总目标名义 `abs(order.target_weight) * equity` 漏检小额加仓碎单（如持有 `+0.19` 加到 `+0.20` 的 `+\$10` 碎单被放行）；且 `ShadowLedgerV2.on_hour` 第 259 行用 `bars[symbol].open` 当参考价而非严格因果的上一小时有效收盘价 `last_close`；
   - 修复：
     - 新开仓（`current == 0`）检查 `abs(order.target_weight) * equity < floor`，同向加仓（`current != 0` 且同号 `|target| > |current|`）检查实际增量 `abs(order.target_weight - current) * equity < floor`；
     - `ShadowLedgerV2` 维护全币种最近有效历史收盘价 `prev_close[symbol]`（仅由 `< hour` 已闭合小时更新），传给 `apply_affordability` 作严格因果 `price_of`（无历史收盘价时返回 `NaN` / 无法判定、保持原流程，**绝不读 `bars[symbol].open`**）。
4. **P0-2d（Carry 回退撮合时点错位 + `safe_workspace` 相对路径崩溃 + `legacy_paper_untouched` 漏查已提交 `reports/paper`）**：
   - `src/paper_v2/shadow_ledger_v2.py` lines 292 / 301 / 326：当 `MODE_VIP0` 未击穿回退（`not maker`，永续按 `bar.close` 成交）时，Carry 现货配对腿也应按同时点 `bar.spot_close` 成交并同口径计入 `spot_pnl`（保持会计恒等式误差 `<= 1e-10`）；
   - `src/paper_v2/config_v2.py` line 128：`safe_workspace` 对相对路径必须先拼 `root` 再 `.resolve()`（`resolved = (root / path).resolve() if not path.is_absolute() else path.resolve()`），禁止依赖 `os.getcwd()`；
   - `scripts/compare_phase34.py` line 57：`legacy_paper_untouched` 的 `git diff --stat base` 与 `git diff --stat HEAD` 必须同时检查 `"src/paper"` 与 `"reports/paper"`（目前只查了 `src/paper`，漏查已提交的 `reports/paper` 改动！）。
5. **强制新增回归单测（`tests/test_phase34_paper_v2.py`）**：
   - 空头侧 `skip_and_reallocate` 实测（BTC `-0.08` 被跳过 → 同腿同侧 SOL `-0.06` 增至 `-0.14`）；
   - 跨支柱隔离实测（跳过 CTA BTC `+0.08` → AI SOL 权重 0 变化）；
   - 同向加仓碎单（`+0.19 → +0.20` 仅 `+\$10 < \$180`）被拦 + 篡改当前小时 `bars[sym].open` 对 `apply_affordability` 裁决 0 变化（因果反泄漏）；
   - `MODE_VIP0` Carry 未击穿回退时永续与现货同时按 `close / spot_close` 成交且恒等式 `<= 1e-10`；
   - `monkeypatch.chdir(tmp_path)` 跨工作目录调用 `safe_workspace(Path("outputs/_paper_v2/q_v3_perp_k1000"), root=REPO_ROOT)` 通过；
   - 临时 git 仓里**已提交修改 `reports/paper/x.md`** 时 `legacy_paper_untouched` 返回 `ok == False`！

---

## 2. 必须修复的 P1 / P2 工程缺陷

1. **P1-1 · `src/joint/compare_p34.py::_answers` 硬编码文案与运算符优先级 Bug**：
   - Line 1394：删除硬编码 `（都不过线）`，按 `ga['p34_exec_skip_u']['passed']` 与 `ga['p34_exec_realloc_u']['passed']` 动态渲染（两都过 / 仅其一过 / 都不过线）；
   - Lines 1410–1413：`run_line` 运算符优先级错误导致 `t2["diagnostics"]` 为 `None` 时整段 LGBM/MLP 夏普、六时点、LOYO 读数被清空成空串——须把括号正确套在仅 diagnostics 尾部片段上；
   - Line 1449：Q4 文案按 `t2c['triggered']` 动态渲染，不得写死 `现役 AI 路线不变`；
   - 在单测中注入「`skip_u` 过线 5/5」与「`diagnostics=None`」断言 `_answers` 输出正确！
2. **P1-2 · 在干净工作树重录 `fast_fit_parity_p34.json`（~5 分钟 GPU）**：
   - 原 `fast_fit_parity_p34.json` 录自修复 `xsec_struct.py` 内存缺陷之前（`head = 31b5341, dirty_tracked = true, world_seconds_b = 144.8s`）；
   - 请在修复全部代码并**提交干净冻结 commit** 后（或重录前先提交代码变动），在干净工作树（`dirty_tracked: false`）上重跑 `scripts/run_phase34_fast_fit_record.py`，确认新 `xsec_struct.py` 下的两对 `mlp_36d_res` / `mlp_36d_vorth` 均为 `ALL IDENTICAL`（`world_seconds` 约 25s，`dirty_tracked: false`）后落盘入库。
3. **P2 · CPU-only 环境下可选 `torch` 依赖优雅跳过**：
   - `tests/test_phase34_orth_arch.py` 与 `tests/test_phase34_paper_v2.py` 中依赖 `torch` 的 5 条单测（`test_switch_on_registers_...` 中涉及 `models_mlp.build_mlp` 的断言、`test_smoke_runs_carry_...`、`test_fast_fit_zero_vs_one_...`、`test_freeze_contract_...`、`test_frozen_prediction_...`）参照 `test_phase9_indep_ai.py` / `test_phase16_cost_training.py` 补齐 `pytest.importorskip("torch")`（带本地 RTX 3060 + torch 的 Gate 1 环境仍 100% 实跑、`0 skipped`！）。

---

## 3. 返工验收闭环顺序（严格按序）

1. 先按 P0-1 / P0-2 / P1-1 / P2 写好全部**失败证明单测**，再修复代码使新旧单测全绿；
2. 仅重跑 Track 1A 受影响的 3 格（`p34_exec_skip_u`、`p34_exec_realloc_u`、`p34_exec_sifo_skip_u`，经 `write_cell_atomic` 落盘，保留 `p34_exec_base` 与 `p34_exec_ex_btc1` 不动），机械重选主/次模式后重跑 Track 1B 8 场联合矩阵（`exec_matrix.json`）；
3. **不重训 Track 2 任何一场模型，不重跑 Track 2 任何融合格**；在干净代码提交后重录 `fast_fit_parity_p34.json`（断言 `dirty_tracked == False` 且 `verdict == "ALL IDENTICAL"`），连同 Track 1 新产物提交为**返工冻结提交**（确保 `.exec_matrix.lock` 不被跟踪）；
4. 在主检出游离到该**返工冻结提交**上跑 Gate 1 v4（`outputs/_gate1/p34.json`：`0 failed / 0 error / 0 skipped`，Ruff 维持基线 6 条 B905），并以 `--gate-1 passed --test-record outputs/_gate1/p34.json` 重新生成 `reports/joint/phase34_smallcap_orth_paperv2/comparison.{md,json,version.json}`；
5. 跑完**全量 `uv run pytest -q`**（退出码 0，如实记录 passed 与历史跳过数）；
6. 追加更新 `docs/PHASE34_REGISTER.md`（追加 6 · 返工记录，不改既有原文）、更新 `docs/PHASE34_SUMMARY.md`、`PROGRESS.md`（严格 `< 1,000` 行）、`AGENTS.md`，推送至 `origin/feat/p34-smallcap-exec-orth-paperv2`（**不合并 `main`**），反馈最终提交链与修复前后对比数字等待二次终验。
