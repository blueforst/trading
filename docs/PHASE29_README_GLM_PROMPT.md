# 给 GLM 的 Phase 29 15 小时跨市场正交支柱旗舰自治执行指令（v1.0）

研发团队已完成对 Phase 28（`feat/p28-multiscale-native` @ `325dce8`）的终审验收，结果 **全票通过**（10.6 小时一气呵成、一次性游离 HEAD Gate 1 v4 干净通过），并对你 `PHASE28_REGISTER.md` 全部待确认事项作出正式书面裁定：
1. 批准将 `feat/p28-multiscale-native`（`325dce8`）合入 `main`；
2. 全部认可 `K28-1 ~ K28-17` 及追加 1–3 口径（含多周期主键对齐不核对跨度各异的 `y_true`、`head_24h` 门控权重 `[1, 0, 0]` 定义）；
3. 认可 `dsr.scan_dev_runs` 延续只扫 `reports/indep_ai/` 一级目录的既有口径，不回改历史试验池。

本轮（Phase 29 · **15 小时旗舰预算，全纯 CPU + 稳健限速网络采集，实际规划墙钟 ~10.6 小时，预留 ~4.4 小时缓冲**）彻底跳出 1H OHLCV 红海，全面开拓 **Batch 3 四大全新免费跨市场数据源** + **全新纯规则 BTC/ETH 宏观衍生品支柱 `src/macro_timing/`** + **跨双时代组合杠铃** + **Batch 3 跨市场 AI Regime 升级与双窗 `Q_v3` 大考**。**每完一轨立即提交并 push 到 `origin/feat/p29-cross-market-orthogonal`**，所有口径已在 `PHASE29_TASK_SPEC.md` 与 `phase29_matrix.yaml` 事前锁死，**请全程自治跑完，无需中途停机等确认**。

---

## 执行红线与防踩坑铁律

1. **封存与锁定区零越界**：绝不读或落盘 `2026-06-01+` 的一个字节（Batch 3 外部接口响应里 `≥ 2026-06-01` 的记录**必须在内存中立即丢弃、经 `assert_before_seal` 后才落盘**！）；锁定目录（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）**0 改动**。
2. **AST 隔离铁律**：全仓库**仍然只有 `src/joint/data_ext_adapter.py` 允许导入 `src.data_ext`**；新建纯规则子包 `src/macro_timing/` 只依赖标准库、`numpy`、`polars`、`src.config`、`src.judge`，严禁在 `src/macro_timing/`、`src/indep_ai/`、`src/portfolio/`、`src/carry/`、`src/stat_arb/` 任何文件（**含 docstring 与注释！**）出现 `src.joint` 或 `src.data_ext` 字面量。
3. **外网弹性与因果滞后铁律**：FRED 强制 `T−2` 自然日滞后（`available_time = obs_date + 2d`）、DefiLlama 强制 `T−1` 滞后，全部序列经 `max(available_time − t) ≤ 0` 硬断言；单一外网接口重试失败时标记 `UNAVAILABLE`、列置 NaN 优雅降级，绝不阻塞其余源和后续轨道。
4. **内存、Classic 公平与 Gate 1 护栏**：所有联合运行**严格串行**（最多 1 联合进程，Classic `spot_collateral_ratio: 0.0`）；全部新开关默认关闭、全关逐字节零回归；新增全部入库复现用例**直接写标准 `@pytest.mark.historical` 装饰器** + `production_rule_sources` 夹具，在**游离 HEAD 干净检出**上一次性通过 Gate 1 v4 与全量套。

---

## 逐步自治执行顺序（每步提交 + 推送远端）

### Step 0 · 合入 Phase 28 并建分支（~15 分钟）
1. 将 `feat/p28-multiscale-native`（`325dce8`）以 `--no-ff` 合入 `main` 并推送 `origin/main`。
2. 从最新 `main` 切出 `feat/p29-cross-market-orthogonal`，落盘 `docs/PHASE29_REGISTER.md`（登记规格书 v1.0、参数矩阵与 Phase 28 研发裁定），同步 `p29_` 至 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`，提交并 push。

### Step 1 · Track 1 Batch 3 四大全新免费跨市场数据源采集与因果审计（~2.5–3.5 小时）
1. 实现 `src/data_ext/batch3.py`、`scripts/data_ext/ingest_batch3.py`、`scripts/data_ext/audit_batch3.py` 及 `src/joint/data_ext_adapter.py::build_p29_dev_batch3_panel`：
   - 源 1：`fred_macro_1d`（FRED CSV：`VIXCLS / DGS10 / DGS2 / DTWEXBGS / BAMLH0A0HYM2 / NASDAQCOM`，`T−2` 滞后 + `T−3` 对照）；
   - 源 2：`binance_cm_quarterly_1h`（沿用 `vision.py` S3 列举 `futures/cm/monthly/klines/` 全部 `BTCUSD_YYMMDD / ETHUSD_YYMMDD`，`DTE ∈ [14, 180]` 年化基差与期限斜率）；
   - 源 3：`deribit_perp_funding_1h`（Deribit `BTC-PERPETUAL / ETH-PERPETUAL` 2020–2026-05 小时资金费，计算与 Binance 资金费剪刀差）；
   - 源 4：`defillama_onchain_1d`（全网 / Ethereum / Solana TVL 与 DEX 现货量，`T−1` 滞后 + `T−2` 对照）。
2. 编写并通过 `tests/test_phase29_batch3.py`（封存线 `SealBreach` 拒收、各源因果滞后 `max(available_time − t) ≤ 0`、季度合约 `DTE` 筛选与年化基差解析验算、单源不可用优雅降级）。
3. 执行全量采集（SQLite 断点续传，限速遵守 `configs/data_ext.yaml`）→ 导出 `outputs/p29_dev_batch3_panel/macro_1h.parquet` → 产出只读审计 `reports/data_ext/batch3_audit.{md,json}`，提交并 push。

### Step 2 · Track 2 全新纯规则正交支柱 D `src/macro_timing/`（~2.0 小时 CPU）
1. 实现独立纯规则子包 `src/macro_timing/`（只交易 BTC/ETH 永续，20d 波动率倒数定仓 `12%` 年化、50/50 风险平价、`5%` 死区、5 档成本 + 1H 触价 Maker，零 ML 零搜参）与 `scripts/run_phase29_macro_timing.py`。
2. 编写并通过 `tests/test_phase29_macro_timing.py`（零未来泄漏 `0.0`、365 日因果分位解析验算、温和基差上限变换、追踪止损与账务恒等式 ≤ `1e-12`、AST 隔离）。
3. 跑完 4 场 5 年全史回测（`p29_macro_liq_ls`、`p29_macro_liq_lo`、`p29_macro_deriv_curve`、`p29_macro_hybrid_trend`，含 6 相位与 FRED `T−2 vs T−3` 滞后敏感性），按 `K_MACRO29` 写出 `reports/macro_timing/phase29_macro/trigger.json`，提交并 push。

### Step 3 · Track 3 跨双时代组合层杠铃 + TradFi 压力防御（~1.5 小时 CPU）
1. 在 `src/portfolio/` 及 CTA / OI 引擎新增默认关闭的零参数体制开关：`cta_inverse_r_scale`（$m_{\text{cta}} = \text{clip}(1.50 - R_t, 0.50, 1.00)$）、`oi_dvol_gate_min_pct`（`0.33`）、`tradfi_guard`（`clip(0.50 + S_tradfi, 0.50, 1.00)`）。编写并通过 `tests/test_phase29_barbell.py`（全关逐字节零回归、零未来泄漏 `0.0`、高/低分位行为断言）。
2. 在 `outputs/p25_dev_carry_5y_panels` 上串行跑完 4 场 5 年 `T3` 对照（`p29_t3_barbell_cta`、`p29_t3_barbell_oi`、`p29_t3_barbell_both`、`p29_t3_tradfi_guard`），按 `K_BARBELL29` 写出 `reports/portfolio/phase29_barbell/trigger.json`，提交并 push。

### Step 4 · Track 4 Batch 3 升级 AI 线 + 5 支柱双窗 `Q_v3` 联合大考与容量审计（~2.5 小时 CPU）
1. **Track 4A**：扩展 `batch2_features.py`（或新建 `batch3_features.py` 只读 `outputs/p29_dev_batch3_panel/macro_1h.parquet`，硬断言封存与 AST 隔离）支持 `R1_B3`（8 指标因果防御缩放）与 4 维 Batch 3 核心跨市场特征；跑完 `p29_ai_r1b3_24h`、`p29_ai_r1b3_mh7030` 与纯 CPU `p29_lgbm_b3_24h`（~14m），按 `K_AI29` 写出 `reports/indep_ai/phase29_b3/trigger.json`，更新 `dsr_audit`，提交并 push。
2. **Track 4B & 4C**：仅当 `K_MACRO29` 过线时在 `src/joint/quad_pillar.py` 接入默认关闭的第 5 支柱 `macro_leg`（预算 `0.50×`，补全单测与零回归断言）；严格按 `K_MACRO29 / K_BARBELL29 / K_AI29` 机械结果串行跑命中的 Classic（`spot_collateral_ratio: 0.0`）联合运行（`p29_q3_macro / barbell / r1b3 / full` + `p29_q3_best_mk` + 5 年 `p29_q3_best_5y`）与 `capacity_audit.{md,json}`，提交并 push。

### Step 5 · 全景横向对比、锁同步与一次性游离 HEAD Gate 1 v4（~1.8 小时）
1. 实现 `src/joint/compare_p29.py` + `scripts/compare_phase29.py` + `tests/test_phase29_compare.py`（直接写 `@pytest.mark.historical` + `production_rule_sources` 夹具），同步 `JOINT_MODULES` / `JOINT_ALLOWED`（含 `src.macro_timing`）/ `P29_JOINT_CONFIGS` 与全部 `configs/*/README.md`。
2. **先提交全部代码、配置与测试**，切换到 **游离 HEAD 干净检出**，一次性跑 Gate 1 v4（`outputs/_gate1/p29.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）。
3. 用正式 Gate 1 记录生成 `reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}` 与 `capacity_audit.{md,json}`，在游离 HEAD 上跑全量档测试确认全部通过，补完 `docs/PHASE29_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p29-cross-market-orthogonal`。
