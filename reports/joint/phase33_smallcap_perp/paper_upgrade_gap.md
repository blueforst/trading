# Phase 33 Track 3 · 前瞻模拟盘（`src/paper/`）升级差异盘点

> 阶段三十三任务（K33-9）只读源码盘点。对象：冻结冠军 `Q1_GUARD` 的只读前瞻模拟盘 5 个模块共 2,973 行。
> 本轮**不修改** `src/paper/` 任何文件、不运行网络请求、不跑测试；**未读取任何 `outputs/paper_*` 账本**，也未读取 `outputs/` 下任何文件。

## 1. 文档目的与范围

Phase 33 在独立 AI 线与联合层上新增了若干执行与配置能力：千 U 币安逐币交易所过滤器（`minNotional` / `qtyStep`）、纯永续 3 支柱（`carry.enabled: false`）、`0.02%` VIP0 触价 Maker 档，以及 AI 腿的 `exclude_top_adv_k` / `short_weight_scale` 等新开关。`src/paper/` 是阶段十三-B 按 `Q1_GUARD`（四支柱：CTA + Carry + OI_Rev + AI）写的应用层，其常量、费率、持仓与账本视图都按那时的 13 号规格书锁定，尚未对接上述新成果。

本文做的是**静态差异清单**：逐模块列明现状、与 Phase 33 成果的差距、建议改动与风险，供研发团队决定是否立项升级，不构成代码改动、也不构成任何绩效结论。

## 2. 逐模块清单

| 文件 | 行数 | 核心职责 | 关键函数 / 类（file:line） | 与 Phase 33 相关能力现状 |
|:---|---:|:---|:---|:---|
| `src/paper/market_feed.py` | 888 | 预热对接（经 `src/joint/data_ext_adapter` 一次性导出）；Binance 公开只读 REST 前瞻增量同步（K 线 / 标记价 / 资金费 / 5m metrics）；`bookTicker` 采样 | `RestClient.get_json` (`market_feed.py:168`)、`perp_panel_rows` (`:285`)、`forward_candidates` (`:374`)、`load_markets` (`:739`)、`book_ticker` (`:783`)、`append_snapshots` (`:809`)、`limit_lookup` (`:826`) | 不涉及下单 / 过滤器；**不支持** `minNotional` / `qtyStep`（无交易所过滤器接口，也无 `exchangeInfo` 白名单）；不涉及费率；只提供行情与盘口，`limit_lookup` 给影子账本供挂单价 |
| `src/paper/model_freeze.py` | 344 | `A3` 的 9 个 LightGBM 种子在 `≤ 2026-11-30 23:00 UTC` 上一次性训练冻结；每次运行校验清单并只做前瞻推理 | `FreezePlan` / `freeze_plan` (`:111`)、`train_and_freeze` (`:138`)、`load_frozen` (`:213`)、`paper_ai_inputs` (`:254`)、`feature_skew_check` (`:289`) | 硬绑定 `A3` 的 LightGBM 线（`:115` 非 LGBM 直接拒绝）与 `configs/joint/p12b_quad_q1_guard.yaml`（`:44`）；冻结校验：`sealed_from` / `train_end_utc` / `label_horizon_end_utc` / `config_sha256` / `source_config_sha256` / 每个模型文件 SHA-256；**未纳入** `boundary_version`、`exclude_top_adv_k`、`short_weight_scale` 等新 AI 开关的契约声明 |
| `src/paper/runner.py` | 707 | 命令行编排：冻结 → 校验 → 预热 → 前瞻同步 → 就绪判定 → 双账本回放 → 哈希链日志 → 汇总看板 | `PaperParams` / `load_paper_params` (`:85` / `:111`)、`paper_windows` (`:140`)、`replay_unit` (`:170`)、`hour_records` (`:205`)、`account_summaries` (`:274`)、`replay_and_report` (`:354`)、`run_paper` (`:544`)、`run_smoke` (`:633`) | 只配 `Q1_GUARD`（`:59`）；`replay_unit` 强制 `guard` 全永续腿降杠杆（`:179`）、费率取 `cost.fee_perp_one_way` 基准档 (`:182`)；`LEG_KEYS` 与 `account_summaries` 写死四条腿 (`:72`、`:274`)，无纯永续 / `carry.enabled: false` 分支；无 config_snapshot 扩展；`hour_records` 早于 AI 腿与 Maker 档改造 |
| `src/paper/shadow_ledger.py` | 500 | 账本 A 统一订单流重建（CTA / OI_Rev 持仓段对账）；账本 B（分批被动 Maker 模拟） | `Bars` (`:76`)、`order_stream` (`:246`)、`Fees` (`:267`)、`Guard` (`:282`)、`simulate` (`:349`)、`fees_from` (`:491`) | Maker 费率来自 `cost.maker_cost`（`:495`），非 `0.02%` VIP0 触价档；买卖挂单价仅来自 `bookTicker` 或小时开盘价 (`:422`)，无「触价回退」模型；成交数量为连续浮点，**不支持** `qtyStep` / `minNotional` 取整与拒单；除现货外四条腿写死在 `("cta","carry","oi","ai")` (`:457`)，Carry 腿为 `perp+spot` 配对 |
| `src/paper/reporter.py` | 534 | 逐小时哈希链 `ledger.jsonl`（`hash = SHA-256(记录 + prev_hash)`）；入库状态看板与汇总 JSON | `record_hash` (`:81`)、`verify_chain` (`:100`)、`update_ledger` (`:120`)、`baseline_view` (`:146`)、`account_block` (`:165`)、`open_positions` (`:246`)、`collect_alerts` (`:297`)、`status_markdown` (`:423`) | `VIEW` / `_BASELINE_MAP` 写死四腿与四腿费用 / 已实现 / 资金费列 (`:38`、`:47`、`:61`)；`open_positions` 同样遍历 `cta / oi / carry / ai` (`:252`、`:264`、`:272`)；哈希链写 `_dump(记录) + prev_hash` 的 SHA-256，未与冻结清单哈希绑定；看板文案与「四支柱」「0.08% / 0.10%」口径写死 (`:461`、`:466`) |

### 2.1 调用链与数据流（静态阅读结论）

- `run_paper`（`runner.py:544`）→ `freeze.load_frozen`（`model_freeze.py:213`）→ `feed.ensure_warmup` → `sync_months` → `feed.sync_readiness` → `replay_and_report`（`runner.py:354`）。
- `replay_and_report` 先经 `feed.load_markets` 合并「预热 + 前瞻」面板，再用 `quad_pipeline.load_quad_params` 载入 `configs/joint/p12b_quad_q1_guard.yaml`，`quad_pillar.quad_level` 产出一遍四支柱回放（账本 A）。
- 账本 A 的成交由 `sl.order_stream`（`shadow_ledger.py:246`）重建为统一 `Order` 流，再交 `sl.simulate`（`shadow_ledger.py:349`）按「被动挂单优先、未穿透转 Taker」重放（账本 B）；`replay_unit`（`runner.py:170`）逐小时对齐时间戳并核对两账本恒等式。
- 两条账本 → `rp.baseline_view` / `rp.shadow_view` → `hour_records` → `rp.update_ledger` 写哈希链 `ledger.jsonl`；同一份汇总 JSON 再经 `rp.status_markdown` 渲染出入库看板。
- 关键含义：`shadow_ledger` 的「四条腿」假设与 `reporter.VIEW` 的列结构决定了下游所有账本（含 `ledger.jsonl` 的哈希链），因此 Phase 33 的过滤器、纯永续与 Maker 档改动都绕不开这两处。

## 3. 差异清单（升级项）

### 3.1 P0 · 交易所过滤器（`minNotional` / `qtyStep`，千 U 下 BTC 100 U / 0.001 等）

| 条目 | 现状 | 差距 | 建议改动 | 风险 |
|:---|:---|:---|:---|:---|
| 场内过滤器数据来源 | `market_feed` 只拉 K 线 / 标记价 / 资金费 / metrics / 盘口，无 `exchangeInfo` 白名单路径（`ALLOWED_PATHS` 见 `market_feed.py:64`） | 无逐币 `minNotional`、`qtyStep`、`minQty`、`tickSize`，无法判断千 U 账户下单是否合法 | 新增只读 `GET /fapi/v1/exchangeInfo`（及现货 `/api/v3/exchangeInfo`）缓存，按 `(symbol, month)` 冻结落盘；或在配置侧登记离线快照 | 白名单安全边界（`tests/test_phase13b_paper_runner.py` 强制锁定）需同步评审；过滤器随交易所调整需按月快照 |
| 数量取整与最小名义门槛 | `shadow_ledger.simulate` 直接以 `order.qty` 连续数量成交（`shadow_ledger.py:378`），无取整 | 1,000 U 账户下 0.001 步长、100 U 最小名义会让部分订单被拒或缩量 | 在 `Order` 生成（`order_stream`, `shadow_ledger.py:246`）与 `simulate` 入口做「目标名义 ÷ 开盘价 → 步长向下取整 → 最小名义 / 只减仓豁免 → 成交后复核」；拒单 / 缩量明细入账本 | 与账本 A 的连续数量不再一一对应，`simulate` 的恒等式（`:476`）与 `replay_unit` 的权益差核对（`runner.py:197`）需要放宽口径或拆成「理想 / 受限」两条影子 |
| 最小名义 / 豁免 | 无 | 反手新腿在极低资金下可能被压到 0，需与 `reduce_exempt` 等规则一致 | 过滤器参数进 `configs/paper/paper_q1_guard.yaml`（`PAPER_KEYS`, `runner.py:65`）而非写死 | 新键会被 `_section` 的「未约定键报错」拦截（`runner.py:79`），须同步允许键表 |

### 3.2 P1 · VIP0 `0.02%` 触价 Maker 档与 Taker `0.08%` 双影子账本

| 条目 | 现状 | 差距 | 建议改动 | 风险 |
|:---|:---|:---|:---|:---|
| 账本 A 费率 | 基准档取 `cost.fee_perp_one_way`（`runner.py:182`），永续 0.08% / 现货 0.10% | 已是 Taker 档，可原样保留 | 无需改动，仅在看板标注「Taker 0.08%」 | 无 |
| 账本 B Maker 费率 | `fees_from` 取 `cost.maker_cost`（`shadow_ledger.py:495`），非 `0.02%` VIP0 | 没有 `0.02%` VIP0 触价 Maker 档的费率与触发条件 | 在 `Fees`（`shadow_ledger.py:267`）新增 `perp_maker_vip0 = 0.0002` 档位并可切换；`configs/paper/` 增加档位键 | 需确认 `0.02%` 只适用于永续腿、现货腿是否同步；与联合层成本模型（`src/joint/quad_pillar.py`）的档位命名要一致 |
| 触价回退撮合 | 被动成交判定为 `low < 挂单价`（买）/ `high > 挂单价`（卖）的严格穿透（`shadow_ledger.py:424`）；未穿透则收盘价转 Taker（`:431`） | 无 Phase 24/33 的 `1H 触价回退 Maker` 模型（`bar_touch_fallback`），挂单价也仅来自盘口或开盘价（`:422`） | 在 `simulate` 的成交分支接入与联合层同口径的触价回退：同一小时内触价即按挂单价 Maker 成交，否则回退收盘价 Taker；记录 `how` 枚举扩展 | 方法学变更会改变账本 B 的 Maker 成交率与「手续费节约」历史序列；`reporter` 的文案与 `shadow_attribution` 归因需同步 |

### 3.3 P1 · 纯永续三支柱（`carry.enabled: false`）与四支柱账户口径

| 条目 | 现状 | 差距 | 建议改动 | 风险 |
|:---|:---|:---|:---|:---|
| 腿集合写死 | `runner.LEG_KEYS`（`runner.py:72`）、`shadow_ledger.simulate` 的 `("cta","carry","oi","ai")`（`shadow_ledger.py:457`）、`reporter.VIEW` 与 `_BASELINE_MAP` / `A_*_COLUMNS`（`reporter.py:38`、`:47`、`:61`）、`open_positions` 的遍历（`reporter.py:252`）都假定四支柱 | 无法表达 `carry.enabled: false` 的纯永续三支柱账户（CTA + OI_Rev + AI） | 把腿集合改为由配置推导的元组；Carry 关闭时 `carry_*` 列为 0 或从 `VIEW` 里省略（需保留旧 `ledger.jsonl` 的哈希链兼容） | 已入账 `ledger.jsonl` 的列结构一旦变，逐小时重算与 `update_ledger` 的哈希比对立不住（`reporter.py:130`）；应新开账本文件或版本化 schema，而不是原地改 `VIEW` |
| 保证金警戒的前提 | `replay_unit` 强制 `paper.guard is not None`（`runner.py:179`），`shadow_ledger.Guard`（`:282`）下全永续腿降杠杆 | 纯永续账户没有 Carry 的现货多头，总/净敞口与保证金率的计算基准变化 | `paper_windows`（`runner.py:140`）不再对 `tri.carry` 做 `fix()`；`Guard` 需在「只有永续腿」下重算 `perp_gross / futures_equity` 的分母 | 保证金率门槛 `0.30` 与触发线 `2.50` 是在含 Carry 现货 `spot_mv` 的口径下定的（`shadow_ledger.py:460`），去掉现货后需重新核对阈值 |
| 看板与文案 | `status_markdown` 写死四支柱、四条腿归因表与「Carry 一腿配对」的持仓说明（`reporter.py:466`、`:474`） | 无法展示三支柱 | 摘要 JSON 增加 `legs_enabled` 字段，Markdown 表按实际腿渲染 | 入库看板 `reports/paper/q1_guard_status.md` 是「唯一来源 JSON」的纯函数（`reporter.py:14`），改动需保证 JSON 与 Markdown 同源 |

### 3.4 P2 · 新 TradingRules 开关的 config_snapshot / 冻结校验

| 条目 | 现状 | 差距 | 建议改动 | 风险 |
|:---|:---|:---|:---|:---|
| AI 配置哈希 | `model_freeze.load_frozen` 用 `ai_settings(cfg)` 的规范串哈希（`model_freeze.py:231`、`canonical` `:59`）并校验 `source_config_sha256`（`:234`） | `ai_settings` 会把联合层专有键（`enabled / reuse_preds / execution_delay_hours`）剥离（`model_freeze.py:89`）；新开关 `exclude_top_adv_k`、`short_weight_scale` 若落在 `ai` 段，要么被剥离导致「改了不校验」，要么未被登记进 `qd.AI_SECTION_KEYS` 时混进哈希 | 明确新开关归属：策略级开关进 `ai` 段哈希（并补黄金测试），执行级开关进 `qd.AI_SECTION_KEYS`；`configs/paper/` 增 `config_snapshot.yaml`（generated_at / git_commit / 生效配置） | 改 `AI_SECTION_KEYS` 会让既有冻结清单的 `config_sha256` 全部失配（`model_freeze.py:232` 直接拒绝启动）；需版本化 manifest 或重新冻结 |
| paper 运行参数快照 | `PaperParams`（`runner.py:85`）只解析固定键，汇总里只存 `config_sha256` | 没有与联合层「`config_snapshot.yaml`」同款的运行参数快照；新键（过滤器、费率档、腿开关）无处登记与复盘 | 在 `run_paper` 内生成与 `reports/paper/` 同源的 snapshot 文件（只读、不联网），并把 `config_snapshot` 哈希写进汇总 `strategy` 段 | `_section` 的严格键白名单（`runner.py:75`）要求同步扩充；历史 `ledger.jsonl` 不携带这些字段，修改汇总不破坏哈希链 |

### 3.5 P2 · AI 腿预测来源变更（Track 2A / 2B 候选进 Track 3）时 `model_freeze` 的契约

| 条目 | 现状 | 差距 | 建议改动 | 风险 |
|:---|:---|:---|:---|:---|
| 模型族绑定 | `freeze_plan` 只接受 `model_kind == LGBM`（`model_freeze.py:115`），训练函数写死 `tr.fit_predict_lgbm`（`:165`） | Track 2A / 2B 若晋级为 `mlp_single`、`mlp_multitask` 或融合预测，冻结管线不支持 | 把 `freeze_plan` / `train_and_freeze` 抽象成按 `model_kind` 分派；融合候选需要「成员预测哈希 + 加权方式」进清单 | 不同模型族的 `val_loss` / `best_epoch` 语义不同（`model_freeze.py:172`），manifest 落盘格式需版本化 |
| 冻结来源配置 | `SOURCE_CONFIG = "configs/joint/p12b_quad_q1_guard.yaml"` 写死（`model_freeze.py:44`），配置哈希与文件哈希双双校验（`:232`、`:234`） | 换候选 = 换联合配置，现有 manifest 的 `source_config_sha256` 校验会直接拒绝（`model_freeze.py:235`） | 新候选必须**新目录**冻结（`frozen_models_<candidate>/`）并替换 `SOURCE_CONFIG` 为可配置项；旧目录不覆盖（`train_and_freeze` 的 file-exists 保护保留） | 「同目录重冻」被 `:144` 拒绝是特性，不是缺陷；需要防呆的是新配置误用旧 manifest |
| 推理期输入契约 | `paper_ai_inputs`（`model_freeze.py:254`）以 `frozen.settings` 的 28 维表格特征与 `ds.build_samples` 造样本 | 若 AI 腿引入 Batch 2 扩维特征（阶段二十三 Track 1）或 Pure-perp 新规则，输入宽度与特征分组改变，冻结模型输入维度对不上 | 在 `paper_ai_inputs` 内按 `frozen.settings` 的特征组重建输入列，并在 `load_frozen` 时断言特征列清单与训练一致 | 面向前瞻窗口的 5m / 扩展特征需要 `market_feed` 对应的数据源与覆盖率；缺列时应明确失败而非静默补零 |
| 一致性体检 | `feature_skew_check`（`model_freeze.py:289`）只在封存前 7 天比较训练 / 模拟盘特征 | 换模型族后体检只覆盖表格特征，不覆盖新增开关（如 `short_weight_scale` 影响的是交易映射而非特征） | 体检增加「交易映射回放对比」的最小断言（同一段样本上两套权重缩放规则的差异），或至少把映射开关写进 manifest 的 `config_sha256` | 体检窗口取 `seal - 1 day` 之前，若数据右端切到新的封存边界需同步改窗口参数 |

## 4. 建议实施顺序（仅建议，未落盘改动）

1. **先做 P0 过滤器与 P1 账本 schema 版本化**（3.1、3.3）：触目惊心的差异都在 `shadow_ledger.simulate` 与 `reporter.VIEW` 两处，且两者共享「四条腿写死」的假设；应当先决定「新开一条 `ledger_v2.jsonl` 还是原地扩展」。
2. **再补 0.02% VIP0 触价 Maker 档**（3.2），并核对 `src/joint/` 已有档位命名。
3. **新 AI 候选进 Track 3 前先冻结契约**（3.4、3.5）：`config_snapshot` + `model_kind` 分派 + manifest schema 版本化，**不重写**历史冻结目录。

## 5. 只读边界声明与未读取封存区声明

- **只读边界**：本轮只 `Read` 了 `src/paper/` 下 5 个模块（`market_feed.py` / `model_freeze.py` / `runner.py` / `shadow_ledger.py` / `reporter.py`）与 `src/paper/__init__.py`，仅用 `wc -l` 统计行数、`ls` 列出目录；**未修改** `src/paper/` 任何文件，未运行测试、未发起任何网络请求、未写除本文件外的任何文件。
- **未读取封存区**：**未打开** `outputs/` 下任何文件（含 `outputs/paper_q1_guard/` 的 `ledger.jsonl` 与 `market_cache/`），**未读取** `2026-06-01` 及之后的盲测封存数据与 `2026-12-01` 起的实盘前瞻封存区文件；本文所有函数与行号引用均来自源码静态阅读。
- **配套文件**：本轮工作目录另有 `reports/joint/phase33_smallcap_perp/filter_matrix.json`（未改动、未读取）。
