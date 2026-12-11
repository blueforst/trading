# TASK_BRIEF_PHASE4_STAGE2.md — 阶段四 Stage 2（纯规则 CTA v2 + AI Meta-Labeling 双分支并行）工程任务书

- **适用基线提交**：`994ab1e`（仓库已整理，`260 passed`）
- **规格书**：同包 `PHASE4_STAGE2_SPEC.md`（请与本任务书一并原样归位到 `docs/`）
- **核心纪律**：
  1. **严禁改动锁定共享底座**（`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py`）。
  2. **严格遵守分支隔离**：`src/cta/` 与 `src/meta_ai/` **互不导入**；AI 分支通过文件接口（读取 `trades.csv`、输出 `meta_multipliers.parquet` 给 `run_phase4_cta.py --entry-multipliers` 回放）完成统一账本对齐。
  3. **零搜参、零事后调参**：全部规则常数、特征公式、HMM 超参、LightGBM 超参、阈值（`0.38` / `0.30~0.55`）均由规格书事前锁定；跑完 5 场受控实验 + 汇总对比即收工，**看到样本外结果后严禁自行调参重跑或追加实验**。

## 1. 需要实现的模块与文件清单

### 1.1 分支一：纯规则 CTA v2（向后兼容 Stage 1）
- `src/cta/signals.py`：
  - `aggregate_bars` 同步聚合 `taker_buy_quote_volume`；
  - `add_indicators` 新增严格因果列 `delta_ratio`、`er_20`、`dist_ema20_atr`（全量保留原有列与数值，Stage 1 测试零变化）。
- `src/cta/backtester.py` & `src/cta/pipeline.py` & `scripts/run_phase4_cta.py`：
  - `SizingParams` 新增可选 `vol_target_ann: float | None = None`、`vol_lookback_days: int = 30`、`vol_min_days: int = 20`、`vol_scale_min: float = 0.25`、`vol_scale_max: float = 1.0`（默认 `None` 时行为逐字节不变）；
  - `RuleParams` 新增可选 `cooldown_bars: int = 0`、`require_delta_confirm: bool = False`、`min_er_20: float | None = None`、`max_extension_atr: float | None = None`、`partial_tp_r: float | None = None`、`partial_tp_frac: float = 0.5`、`move_stop_to_be: bool = True`，并将 `crowd_multiplier` 校验放宽至 `[0.0, 1.0]`；
  - `run_phase4_cta.py` 新增可选 `--entry-multipliers <path>`（读取 `(symbol, signal_time, side, meta_mult)` Parquet）与 `--no-reports`（仅用于导出 `2023-01-01` 起的 AI 训练候选池 `outputs/p4_cta_ls_fguard_fulltrain/trades.csv`，不污染 `reports/cta/`）。
- 4 份锁定配置（全部放入 `configs/cta/`）：
  1. `p4s2_cta_r1_slow.yaml`
  2. `p4s2_cta_r2_micro.yaml`
  3. `p4s2_cta_r3_partial_tp.yaml`
  4. `p4_cta_ls_fguard_fulltrain.yaml`（仅 `oos_start: "2023-01-01"`，供分支二提取预热期+OOS 候选池，不入库 reports）

### 1.2 分支二：AI Meta-Labeling + 因果前向 HMM（`src/meta_ai/`）
- `src/meta_ai/hmm.py`：纯 NumPy 实现 2-态对角协方差高斯 HMM（EM 拟合 + 按 `er_20` 均值排序防标签翻转 + **严格 Forward-Only 前向过滤递推**，严禁 Viterbi/Smoother）。
- `src/meta_ai/features.py`：从 1H 面板与 `data/macro/macro_daily.parquet` 独立计算 16 个正交因果特征（见规格书 3.2）。
- `src/meta_ai/train.py`：12 折季度 Purged Expanding Walk-Forward（训练集严格要求 `exit_time < T_k`）+ 锁定超参 LightGBM 训练与 OOS 概率预测、AUC/Brier/校准分箱/特征重要性统计。
- `src/meta_ai/pipeline.py` & `scripts/run_phase4_meta_ai.py`：端到端生成 `outputs/<run_id>/meta_multipliers.parquet` 与 `reports/meta_ai/<run_id>/ai_diagnostics.json` / `.md`（支持 `--smoke-test` 在合成面板上 10 秒内跑通）。
- 2 份锁定配置（放入 `configs/meta_ai/`）：
  1. `p4s2_ai_a1_filter.yaml`（硬过滤 `p >= 0.38`）
  2. `p4s2_ai_a2_sizing.yaml`（连续缩放 `clip((p - 0.30) / 0.25, 0, 1)`）
- 2 份用于统一账本回放的配套 CTA 回放配置（或直接复用 `p4_cta_ls_fguard.yaml` + `vol_target_ann: 0.18` 配合 `--entry-multipliers` 输出至 `reports/meta_ai/p4s2_ai_a1_filter/` 与 `reports/meta_ai/p4s2_ai_a2_sizing/`）。

### 1.3 双分支横向对比脚本
- `scripts/compare_phase4_s2.py`（逻辑放在 `src/cta/compare_s2.py` 或独立对比模块，只读已落盘 JSON，不重跑、不调参）：
  - 汇总 `P4-Run3`（基线）、`R1`、`R2`、`R3`、`A1`、`A2`、`BTC 买入持有`，输出 `reports/cta/phase4_stage2_dual_branch/comparison.md` 与 `comparison.json`，按规格书第 4 节执行 Gate 1 / 300 笔最低交易线 / Gate 3 / 双分支优胜裁决。

## 2. 必须编写的单元测试（`pytest` 全绿）

1. **`tests/test_phase4_cta_s2.py`**：
   - **Stage 1 零破坏回归**：默认参数下原有信号、账本与指标逐字节不变；
   - **因果组合波动率缩放**：篡改 $t$ 当日及之后的权益/行情，验证 $s_{\text{vol}}(t)$ 逐位不变，且始终落在 `[0.25, 1.0]`；
   - **新指标零前视**：3 个 cutoff 篡改未来 1H 行情，`delta_ratio / er_20 / dist_ema20_atr` 逐位不变；
   - **冷静期、微观结构过滤、`crowd_multiplier=0.0`、分批止盈 + 推保本**的手算闭环测试（含盘中同时触及止损与止盈时保守优先判止损、以及分批止盈账务现金恒等式误差 `< 1e-12`）；
   - **`--entry-multipliers` 钩子测试**（`0.0` 跳过、`0.5` 减半、`1.0` 原样）。
2. **`tests/test_phase4_meta_ai.py`**：
   - **分支隔离静态断言**：扫描 `src/cta/` 与 `src/meta_ai/` AST，断言两边互无跨分支 import；
   - **16 个特征零前视扰动测试**：篡改 `cutoff` 之后全部 1H 行情、成交量、资金费率与宏观日线，断言 `cutoff` 之前特征逐位不变；
   - **HMM 前向过滤零前视 + 防标签翻转测试**：篡改 `cutoff` 之后 BTC 行情，断言截止 `cutoff` 的 `hmm_chop_prob` 逐位不变；打乱初始值，断言低 `er_20` 状态永远编号为 `0`；
   - **Purged Walk-Forward 严防跨折泄漏测试**：人工构造跨越 $T_k$ 边界的未平仓交易，断言其绝对不会出现在第 $k$ 折训练集中；
   - **`run_phase4_meta_ai.py --smoke-test`** 端到端冒烟通过。

## 3. 执行顺序与收工清单

1. 完成代码、配置与全部单元测试，确保 `uv run pytest -q` 全绿、`uvx ruff check --select F,E9,B` 活跃代码零告警。
2. 先跑冒烟：`run_phase4_cta.py --smoke-test` 与 `run_phase4_meta_ai.py --smoke-test`。
3. 在真实 3 年面板上依次跑完：
   - 分支一：`p4s2_cta_r1_slow`、`p4s2_cta_r2_micro`、`p4s2_cta_r3_partial_tp`；
   - 导出全期候选池：`p4_cta_ls_fguard_fulltrain`（`--no-reports`）；
   - 分支二：`p4s2_ai_a1_filter`、`p4s2_ai_a2_sizing`（训练生成 `meta_multipliers.parquet` + 统一账本回放）；
   - 生成双分支横向对比报告：`scripts/compare_phase4_s2.py`。
4. 更新 `PROGRESS.md`（记录 5 场受控实验完整指标、AI 诊断表、测试数与客观问题拆解），确认 `outputs/` 未入库、仅汇总写入 `reports/`，单次清晰提交并推送（如 `feat(phase4): implement stage-2 dual-branch CTA v2 and AI meta-labeling`），**立刻收工等待研发团队裁决**。
