# Phase 33 二次退回返工单（`PHASE33_REWORK_TICKET_V2` · 撤回合入，修复后再合）

- **审计对象**：`origin/feat/p33-smallcap-perp-maker`（冻结 `55c73bff`，正式报告 `5218100`，收口 `7f13da10`）
- **研发团队裁定**：**REJECT #2（暂缓合入 `main`，`main` 维持 `d3f35b22`）**
- **定位说明**：本轮研究结论（保留 `Q_v3`、Track 2 五候选 `0/5`、`K_SMALLCAP_JOINT33` `2/5`、保守 `0/24`）**完全有效且无需重训任何模型、无需重跑 Track 2 十格与 Track 1B 16 场矩阵**；但工程复验查实 **4 项 P0 合并阻断（含 1 处新训练入口直接 `TypeError` 崩溃）+ 4 项 P1 可靠性缺口 + 2 处交付文案错误 + 1 处跨平台单测容差问题**，必须在当前分支修净并补齐真实入口复现用例后再合入 `main`。
- **预计返工耗时**：**约 1.5 ~ 2.0 小时纯 CPU**（零 GPU、零重训、无需重跑 `filter_matrix.json`；仅修代码 + 补全真实入口/故障注入单测 + 重生 `comparison_p32fix` 与 `comparison` + 重跑 Detached-HEAD Gate 1 v4 与全量 `pytest`）。
- **硬红线不变**：封存区（`2026-06-01+` / `2026-12-01+` / `outputs/paper_*`）零读取；`src/{cta,carry,oi_rev,judge,paper}/`、历史 `comparison.{md,json}` 与 Track 2 十格 `summary.json` 零改写。

---

## 一、四项 P0 合并阻断（必改）

### V2-P0-1 · `pipeline.py` 新训练入口直接 `TypeError` + 指纹只按 3 种子分组校 + `"None"` 绕过
- **定位**：[`src/indep_ai/pipeline.py`](file:///home/antigravity/blueforst/trading/src/indep_ai/pipeline.py) L1752, L2537–2549, L4141–4148, L4197–4199, L4227–4239
- **已查实缺陷**：
  1. `L4147` 调用 `world_fingerprint(world, sub, read_only, params.feature_importance)` 传入 **4 个位置参数**，但 `L1752` 定义为 `world_fingerprint(world, params, flags=())`（最多 3 个参数）——**所有开启 `fold_cache: true` 的新训练在首折之前直接抛 `TypeError`**！改为 `world_fingerprint(world, sub, flags=(read_only, params.feature_importance))`；
  2. `L4197–4199` 与 `L4237` 只按 3 种子小组循环调用 `assert_member_fingerprints`——如果 g1 全是 `AAA`、g2 全是 `BBB`、g3 全是 `CCC`，三组分别通过，9 种子混指纹不被拦截！必须在集成组装前对**每个模型的全部预期种子（全 9 种子）**做一次全局一致断言，并校验等于启动时锁定的 `fingerprints[kind]`；
  3. `L2546` 写成 `str((marks[seed] or {}).get("fingerprint"))`，把缺失值 `None` 强转成字符串 `"None"`，导致全部成员缺 `fingerprint` 键或为空串 `""` 时仍通过！必须严格校验 `isinstance(fp, str) and bool(fp.strip())`（禁止空串/非字符串/缺失），并在启用 `fold_cache` 的新训练下强制 `fp == expected_fingerprint`（关闭缓存或合法 `--reuse-preds` 单独放行并单测）。
- **强制验收测试**：
  - 在 `55c73bff` 上复现旧故障（注意：测试替身严禁再用 `*extra` 吞参数！）；
  - 用真实 **`run_indep_ai` 入口**、最小合成数据和**非 `smoke_` 运行名** + `fold_cache=True` 真实跑到首折并落盘，再做一次断点续跑，**覆盖单进程与多进程（`workers > 1`）**；
  - 故障注入：3 组分别给 `AAA / BBB / CCC` 必须抛 `RuntimeError`；全部缺 `fingerprint` 或 `""` 必须抛 `RuntimeError`。

---

### V2-P0-2 · `run_phase32_cells.py` / `compare_p32.py` 退化核对未绑定输入摘要 + 列交集静默放行 + 首次启动死锁
- **定位**：[`scripts/run_phase32_cells.py`](file:///home/antigravity/blueforst/trading/scripts/run_phase32_cells.py) L116–127, L161–193；[`src/joint/compare_p32.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p32.py) L900–909
- **已查实缺陷**：
  1. 重试 `--track 1b`、点名单格 `--cells ...` 或 `compare_p32` 正式报告入口只检查旧 `tranche1_check.json` 的 `verdict == "IDENTICAL"`，未绑定双方 `summary.json` 及全部 `fills_*.csv` / `ledger_*.csv` 的 SHA-256——篡改基线 g1 的夏普后重试和出报告均静默放行；
  2. `run_phase32_cells.py:116–127` 仅比对两表**列名交集**，删除候选成交表的 `price` 列仍判 `IDENTICAL`；
  3. 空目录首次运行 `--track 1a` 时，入口在生成 `p32_tranche1_check` 之前就因 `tranche1_check.json` 缺失直接 `SystemExit(2)`，造成首次建格死锁。
- **修复要求**：
  1. `check_tranche1` 核验双方**完整列集合**（至少断言基线全部列都在候选中齐全，缺任一列直接判 `DIFFERENT`）并将双方 `summary.json` 与全部逐组 `fills` / `ledger` 的 SHA-256 写入 `tranche1_check.json`；
  2. 重试、点名单格与 `compare_p32.check_tranche1_record` 必须验证当前磁盘上双方全部文件的 SHA-256 与记录严格一致（或直接重跑核对），任何基线或候选变动立刻非零阻断；
  3. 空目录首次启动时：允许先单独落地 `p32_tranche1_check` 并立刻执行 `_degradation_gate()`，在核对 `IDENTICAL` 通过前严禁运行任何其余格。

---

### V2-P0-3 · `run_phase32_fast_fit_record.py` 将两份同样残缺的空结果写成 `ALL IDENTICAL` 且退出 0
- **定位**：[`scripts/run_phase32_fast_fit_record.py`](file:///home/antigravity/blueforst/trading/scripts/run_phase32_fast_fit_record.py) L84–110, L151–181
- **已查实缺陷**：
  1. 两条路径的 `summary` 只留一个 `hashes["42"]["10"]["rows"]`、删掉耗时 `mode_b_seconds / mode_c_seconds`、`pkl` 两侧全写 `{}`，程序依然打印三次 `ALL IDENTICAL`、退出 `0` 并写入含 `null` 耗时的正式记录；
  2. 即使计时门失败退出 `1`，之前也已经先打印了三次 `ALL IDENTICAL` 成功字样。
- **修复要求**：
  1. 按模型与路径显式声明 `summary` 必需哈希键集合与 `pkl` 必需非空载荷键集合（空字典 `{}`、两侧同缺必需键一律判 `INCOMPLETE`，严禁标 `ALL IDENTICAL`）；
  2. 强校验 `mode_b_seconds` 与 `mode_c_seconds` 为有限正数（`None / NaN / <= 0` 直接入 `problems`）；
  3. 所有校验全部完成后再决定输出与落盘；有任一问题时先报 `FAIL-CLOSED` 并退出 `1`（不打印误导性成功摘要、不覆写旧记录）。

---

### V2-P0-4 · `compare_p33.py` 删掉不利证据可把候选从 FAIL 翻成 PASS + 矩阵键与内容互换无校验
- **定位**：[`src/joint/compare_p33.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p33.py) L132–170, L215–230, L245–259, L328–363
- **已查实缺陷**：
  1. 对 `p33_ai_ex_top5` 删掉 `1000 U` 档并删掉三组的 `20 UTC` 后，封存核验仍通过，检查项从 9 缩成 6、最差时点从 `0.2` 变成 `1.5`，候选直接翻盘成 **PASS**！
  2. 把 `filter_matrix.json` 里同窗口、同资金档的 `q3` 与 `perp` 整份记录互换（保留原字典键），`_matrix_problems` 返回零问题！
- **修复要求**：
  1. `_gate_t2` / `_seal_check` / `_t2_facts` 必须从**登记方案 `ce.p33_find_cell(cell_id)`** 读取每格必需的 `capitals`、`tiers`、`GROUPS = ("g1", "g2", "g3")`、`HOURS = ("0", "4", "8", "12", "16", "20")`（只有明确登记只跑 `$2k` 的 `p33_ai_short80_regd` 允许不含 `$1k`）；缺任一登记资金档、组、费率档或时点直接抛 `ValueError`（严禁跳过 `None` 继续算最差时点或缩减检查项数！）；
  2. `_matrix_problems` 强校验每条记录的内部字段与外层字典键 `rid` 严格一致：`rec["id"] == rid`、`run_id_of(rec["window"], rec["strategy"], rec["capital"], rec["profile"]) == rid`、`rec["carry_enabled"] == (rec["strategy"] != "perp")`，且纯永续 `perp` 档所有 `carry_pnl == 0.0`（含 `vip0`）；任一错配直接拒绝生成报告并保留旧正式报告。

---

## 二、四项 P1 可靠性补齐（必改）

1. **`V2-P1-1` · 明细校验、中断恢复与报告诚实口径**（[`src/indep_ai/cells.py`](file:///home/antigravity/blueforst/trading/src/indep_ai/cells.py) L919–932；[`src/joint/compare_p32.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p32.py) L881–889；[`src/joint/compare_p33.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p33.py) L4, L733–738）：
   - `write_cell_atomic` 在原子切换之前把明细清单（`details` + `detail_dir`）同步写进 `_source.json`；`recover_cell` 持有同一把写格锁、核对 `_source.json` 里的明细摘要并写回 `_complete.json`（杜绝中断恢复后丢失明细校验！）；
   - `verify_landed_cell` 区分「带明细哈希并通过校验」与「历史格标记不含 `details`」；[`comparison.md`](file:///home/antigravity/blueforst/trading/reports/joint/phase33_smallcap_perp/comparison.md) 第 4 行**严禁在 10 个 Track 2 完成标记实际不含 `details` 的情况下宣称「含明细」**——要么按可信落盘明细补记并验真（或明确如实写明「三件套通过 SHA-256，历史 Track 2 标记无明细清单，依赖明细的 `worst_short` 诊断标注未核验明细哈希」）。
2. **`V2-P1-2` · 预测相关键集对称相等 + 并列平均秩**（[`src/joint/compare_p32.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p32.py) L585–662）：
   - `_aligned_order` 必须先断言 `len(probe) == len(other)` 且 `set(probe) == set(other)`（拒绝右侧独有键的不对称漏报）；
   - `prediction_corr_18` 改用同文件已有的 `_avg_ranks`（替代随输入顺序波动的 `_rank`），补一条并列值 `[1, 1, 1, 2]` 调序后相关严格不变的回归测试。
3. **`V2-P1-3` · `compare_p32` 完整必需清单 + 报告双文件一致发布**（[`src/joint/compare_p32.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p32.py) L951–961, L1048–1058；[`src/indep_ai/eval_common.py`](file:///home/antigravity/blueforst/trading/src/indep_ai/eval_common.py) L386–396）：
   - `compare_p32.build_p32_report(..., strict=True)` 将登记的 `ASYM`、`TCN`、全部必跑派生格与 `FAST_FIT` 记录纳入强制校验（缺任一或无效即抛错，不得静默回退为空字典 `{}`）；
   - `eval_common.write_report` 在同目录发布锁下写入，并将统一 `report_version` / 对应 `json_sha256` 写入配对元信息或以单次原子版本指针提交，避免第二次 `os.replace` 失败留下新 JSON + 旧 Markdown 撕裂态。
4. **`V2-P1-4` · 资不抵债边界解耦**（[`src/joint/quad_pillar.py`](file:///home/antigravity/blueforst/trading/src/joint/quad_pillar.py) L1003–1030；[`src/joint/compare_p33.py`](file:///home/antigravity/blueforst/trading/src/joint/compare_p33.py) L372–379）：
   - `conservative_equity` 里 `metrics(series)` 必须按**传入序列自身**判断 `bool(np.any(series <= 0.0))`，禁止修正序列破产时顺带把正常的 `original` 指标也置空；
   - `_conservative_med` 与胜负判定明确处理破产组：任一组破产即记录 `any_insolvent: True` 且该格不能靠仅剩幸存组算夏普赢下胜负（同时补齐 2 组破产 + 1 组 2.0 时的回归用例）。

---

## 三、两处交付文案订正 + 一处跨平台单测容差修复

1. **[`docs/PHASE33_SUMMARY.md`](file:///home/antigravity/blueforst/trading/docs/PHASE33_SUMMARY.md#L66)**：将误写的 `M3 / CTRL / sqgate 三组约 -176 / -201 / -210 bp` 更正为 **`REGIME_D` 基线 `g1 / g2 / g3` 分别为 `-176.3 / -201.2 / -210.4 bp`**（删除「三个策略」的错误标注）。
2. **[`src/joint/p32fix.py`](file:///home/antigravity/blueforst/trading/src/joint/p32fix.py#L115-L120) & [`comparison_p32fix.md`](file:///home/antigravity/blueforst/trading/reports/joint/phase32_arch_breakthrough/comparison_p32fix.md#L66-L68)**：修订 5 不能只印两句定义，必须实际计算并列示触发日上「**日收益率差直接相加（bp）**」与「**乘日初净值的初始净值贡献（bp）**」的对照表（写明对象、分组与单位），重跑 `scripts/build_p32fix.py` 刷新 `comparison_p32fix.{md,json}`。
3. **[`tests/test_phase33_smallcap.py`](file:///home/antigravity/blueforst/trading/tests/test_phase33_smallcap.py#L342)**：`_held_at` 将精确零比较 `.filter(pl.col("net") != 0.0)` 改为 `.filter(pl.col("net").abs() > bt.QTY_TOLERANCE)`，修复 Linux Polars 下 `BTC` 已平仓 1-ULP 尾差 `-1.73e-18` 导致的跨平台误报。

---

## 四、强制复验与交付顺序

1. **先在冻结提交 `55c73bff` 上复现上述全部故障样例**（保留完整正例对照，证明阻断不会误杀正常输入），记录旧代码失败签名；
2. 完成全部修复与真实入口回归测试（必须覆盖：`run_indep_ai` 真实开缓存新训练 + 续跑单/多进程、基线篡改后直接重试、`FAST_FIT` 双空载荷、删 `$1k` / 删 `20 UTC` 候选与互换矩阵、中断恢复后篡改 CSV、并列值调序相关不变、资不抵债不污染 `original` 与不靠幸存组判胜）；
3. 重生 `reports/joint/phase32_arch_breakthrough/comparison_p32fix.{md,json}` 与 `reports/joint/phase33_smallcap_perp/comparison.{md,json}`（核对 42 项 AI 候选、联合 `2/5`、保守 `0/24` 一致性）；
4. 在干净临时 **detached-HEAD worktree** 上重跑 **Gate 1 v4**（`0 failed / 0 skipped`，Ruff 维持基线 6 条 B905），并以新冻结提交的测试记录生成最终 `comparison.{md,json}`；再跑完**全量 `uv run pytest -q`**；
5. 更新 `docs/PHASE33_REGISTER.md`（追加返工 2 核验记录）、`docs/PHASE33_SUMMARY.md`、`PROGRESS.md`（`< 1,000` 行），推送至 `origin/feat/p33-smallcap-perp-maker`（**不合并 `main`**），交研发团队终验。
