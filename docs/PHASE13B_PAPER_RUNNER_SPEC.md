# Phase 13-B 规格书：`Q1_GUARD` 只读前瞻模拟盘与分批 Maker 盘口观测运行器

## 1. 目标与边界

Phase 12-B 已在 2021–2022 早期历史盲测与 2023–2026 研究对照窗双重验证 **`Q1_GUARD`** 为当前唯一总冠军（早期盲测 `1.18` Sharpe / Maker `1.35` / MDD `-13.54%` / 最低保证金率 `38.23%` / 最高杠杆 `2.62×`）。

本规格书定义一套 **100% 只读、零私钥、零实盘下单接口** 的模拟盘运行器（`src/paper/`），用于：
1. 在永久封存的 **`2026-12-01 00:00 UTC` 起真实前瞻行情**上，首次以真实前瞻方式连续追踪 `Q1_GUARD` 的净值、回撤、保证金率、杠杆与全永续腿降杠杆触发情况；
2. 同步对比 **双影子账本（Taker 基准 vs 分批被动 Maker 模拟）**，并在每次实时运行时抓取 Binance 公开 `bookTicker` 盘口价差，量化 \$10,000 小资金账户的真实挂单成交率与手续费节约；
3. 为未来接入实盘执行层前，先跑满 1–2 个月无事故、零偏差、可审计的真实模拟运行记录。

---

## 2. 铁律：安全与架构边界

1. **零私钥、零下单、纯公开只读（AST 单元测试强制锁定）**：
   - `src/paper/` 全目录严禁出现任何私钥/鉴权字段（`X-MBX-APIKEY`、`API_KEY`、`API_SECRET`、`hmac`）或私有交易接口（`/fapi/v1/order`、`/api/v3/order`、`/fapi/v2/account`、`/fapi/v2/positionRisk`）。
   - 仅允许访问 Binance 公开只读行情接口：
     - 永续公开 REST（`https://fapi.binance.com`）：`/fapi/v1/klines`、`/fapi/v1/markPriceKlines`、`/fapi/v1/fundingRate`、`/fapi/v1/ticker/bookTicker`、`/futures/data/openInterestHist`、`/futures/data/takerlongshortRatio`、`/futures/data/topLongShortAccountRatio`、`/futures/data/topLongShortPositionRatio`、`/futures/data/globalLongShortAccountRatio`。
     - 现货公开 REST（`https://api.binance.com`）：`/api/v3/klines`、`/api/v3/ticker/bookTicker`。
2. **零重训与零数据污染**：
   - `Q1_GUARD` 模拟盘所用的 AI 线预测器**必须冻结在 `<= 2026-11-30 23:00 UTC` 训练完成的 9 种子 LightGBM 模型权重**（由现有 `A3` 最后一个有效训练折 `fit <= 2026-11-30` 导出并固化到 `outputs/paper_q1_guard/frozen_models/`，附 SHA-256 校验和）。**严禁使用 `2026-12-01` 及之后的任何行情重训或早停模型。**
   - 模拟盘缓存、冻结模型与运行账本全部落盘到 `outputs/paper_q1_guard/`（被 `.gitignore` 忽略），**绝不修改 `data/` 或 `data_ext/`**。
3. **策略源码零改动**：
   - 复用 `configs/joint/p12b_quad_q1_guard.yaml` 的全部策略与风控常数，不修改 `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/indep_ai/`、`src/data/`、`src/judge/` 任何逻辑。

---

## 3. 模块架构与核心功能

新增包 `src/paper/` 与入口脚本 `scripts/run_paper_q1_guard.py`：

1. **`src/paper/market_feed.py`（只读行情增量同步 + 实时 `bookTicker` 采样）**：
   - **历史预热对接**：从本地 `data_ext/`（经只读适配）加载 `2026-01-01 ~ 2026-11-30` 预热行情（满足 CTA/Carry/OI_Rev/AI 全部指标与 180 天上市门槛预热）。
   - **前瞻增量拉取**：从 `2026-12-01 00:00 UTC` 到当前最新已闭合 UTC 整点，通过 Binance 公开 REST 增量拉取永续 1H K 线、现货 1H K 线、Mark 1H K 线、资金费率与小时 metrics，落盘至 `outputs/paper_q1_guard/market_cache/`，支持断点续传与幂等重跑。
   - **实时盘口快照（`--live-bookticker` 模式）**：每次定时执行时，抓取当前持仓池 + 候选池全部永续与现货标的的 `bookTicker`（`bidPrice`, `bidQty`, `askPrice`, `askQty`, `ts_utc`），追加至 `outputs/paper_q1_guard/bookticker_snapshots.jsonl`，用于统计真实买卖价差（bps）与一档深度（USDT）。

2. **`src/paper/model_freeze.py`（AI 冻结权重导出与校验）**：
   - 仅使用 `<= 2026-11-30 23:00 UTC` 的历史数据（最后 30 天作 `val`，留 24h Purge）一次性训练并冻结 `A3` 的 9 种子（3×3 集成组）LightGBM 模型到 `outputs/paper_q1_guard/frozen_models/`，写入 `manifest.json`（含 `train_end_utc`、`config_sha256`、`model_sha256`、`git_commit`）。
   - 推理前必须校验 `train_end_utc < 2026-12-01T00:00:00+00:00` 及哈希一致，否则拒绝启动。

3. **`src/paper/shadow_ledger.py`（双影子账本引擎，初始虚拟权益 10,000 USDT）**：
   - 在同一套 `Q1_GUARD` 因果目标仓位序列上，并行维护两条完全独立的虚拟账本：
     - **账本 A（`baseline_taker`）**：与回测基准完全对齐——按决策下一小时开盘价即时成交，永续单边 `0.08%`、现货单边 `0.10%`，实算资金费率与保证金率，触发 `Perp_Gross / Futures_Equity > 2.50` 或 `margin_ratio < 30%` 时下一小时开盘四条永续腿等比降杠杆至 `2.00×`（Taker 费率）。
     - **账本 B（`staggered_maker_sim`）**：模拟 \$10,000 小资金在决策整点后的 **1 小时窗口内分批被动挂单（Post-Only Maker）**：
       - **挂单价**：有实时 `bookTicker` 时取真实 `bidPrice`（买）/ `askPrice`（卖），历史追赶回放（`--catchup-from 2026-12-01`）时取决策小时开盘价 `open[t]` 作为被动挂单基准价；
       - **保守成交判定**：在该小时 K 线内，若买单满足 `low[t] < limit_price`（严格穿透，不占等号便宜）或卖单满足 `high[t] > limit_price`，视为被动 Maker 成交，按永续 `0.03%` / 现货 `0.075%` 计费；
       - **未成交兜底**：若该小时未穿透挂单价，则在该小时收盘（`close[t]`）强制转市价 Taker 补齐（永续 `0.08%` / 现货 `0.10%`），真实计入追价滑点 `|close[t] - open[t]|`；
       - **紧急风控单**：全永续腿降杠杆、止损与缺线强平一律强制走 Taker（永续 `0.08%` / 现货 `0.10%`），绝不用 Maker 乐观假设。

4. **`src/paper/reporter.py`（不可篡改日志 + 状态看板）**：
   - 逐小时追加 `outputs/paper_q1_guard/ledger.jsonl`（每条记录带 `utc_ts`、`git_commit`、`config_sha256`、双账本权益、保证金率、总永续杠杆、各腿净暴露、成交明细与 Maker 成交率）。
   - 生成入库汇总报告 `reports/paper/q1_guard_status.md` 与 `reports/paper/q1_guard_catchup_summary.json`，展示：
     - 区间覆盖（`2026-12-01 00:00 UTC ~ 最新闭合小时`）与数据完整性检查；
     - 双账本绩效对比（累计净收益、最大回撤、最低保证金率、最高盘后杠杆、降杠杆触发次数、总手续费、Maker 成交率、未成交追价成本净效应）；
     - 四条腿（CTA / Carry / OI_Rev / AI）分腿 PnL 归因与当前虚拟持仓明细；
     - 实时 `bookTicker` 价差统计（永续/现货一档价差中位数 bps 与一档深度 USDT）；
     - 告警栏（若 `max_lev > 2.2×`、`min_margin < 35%` 或行情缺口 `> 2h` 高亮标出）。

---

## 4. 命令行接口与首次验收运行

入口脚本 `scripts/run_paper_q1_guard.py` 需支持：
- `--freeze-models`：一次性基于 `<= 2026-11-30` 冻结 `A3` 9 种子模型。
- `--catchup-from 2026-12-01`：拉取 `2026-12-01 00:00 UTC` 至当前最新闭合小时的公开行情，跑完首次真实前瞻回放，并生成 `reports/paper/q1_guard_status.md`。
- `--once --live-bookticker`：单次增量同步 + 实时 `bookTicker` 采样 + 推进账本，便于用户后续挂入 Windows Task Scheduler 每小时自动运行。
- `--smoke-test`：使用合成行情离线跑通全流程（零外网请求），供 `pytest` 自动化验证。

---

## 5. 单元测试要求（`tests/test_phase13b_paper_runner.py`）

1. **安全红线 AST/正则扫描**：扫描 `src/paper/` 与 `scripts/run_paper_q1_guard.py`，断言零私钥/鉴权字符串、零下单端点。
2. **模型封存时间校验**：构造 `train_end_utc >= 2026-12-01` 的伪造 manifest，断言加载器直接报错拒绝。
3. **Maker 保守成交与未成交追价核算**：验证 `low < limit` 才判买单 Maker 成交、未成交按 `close` + Taker 费率补齐、紧急降杠杆强制走 Taker、账本现金/保证金/权益恒等式误差 `<= 1e-10`。
4. **幂等性验证**：同一小时连续运行两次 `--once` 不产生重复成交或重复日志行。
5. **离线烟雾测试**：`--smoke-test` 全程零外网调用顺利生成 status 报告。
