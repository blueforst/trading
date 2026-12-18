# crypto_xs_quant

Binance U 本位永续合约主流币 CTA 与多分支量化系统：**纯规则 CTA**（分支一，Stage 1 基线 + Stage 2 v2 + 阶段五的离散成熟币 C1 / 连续缓冲带 C2）、**AI Meta-Labeling / 体制识别**（分支二，Stage 2 已实现）、**Delta 中性期现资金费率套利**（支柱 B）与 **OI 爆仓出清 / 拥挤反转**（支柱 C），四者共用同一份数据面板、同一套锁定的裁判口径与同一个样本外窗口，彼此只通过组合层或文件衔接、互不导入；三根策略支柱在**统一账户组合层**里共用同一份现金与保证金池联合回放（阶段五双支柱 P1 / P2，阶段六三支柱 T1 / T2，阶段七风险平价三支柱 T3 / T4 / T5）；阶段九新增与纯规则线完全解耦的**独立 AI 线**（`src/indep_ai/`：月度成熟 Top-20 币池 + 168h 因果窗口 + 24H 含资金费标签，B1 / B2 / B3 三组表格模型与 N1 / N2 / N3 三档因果 TCN 共用同一套交易映射与账本），并用一场纯对照 T3_ASVOL 补齐「`s_vol_source` × T3 定仓参数」的 2×2 归因；阶段十二-A 新增**联合统一账户层**（`src/joint/`），把 `T3_ASVOL` 与独立 AI 线的 `A3` 放进同一份现金与保证金池做四支柱联合回放（`Q1` / `Q2`，正式检验 Gate 3）；阶段十二-B 新增**数据适配器**（`src/joint/data_ext_adapter.py`，把 `data_ext/` 只读转换成回测面板）、两个默认关闭的实盘工程开关（全永续腿保证金警戒降杠杆、AI 腿延迟成交压测）与**零调参终极历史盲测**（主计分窗 `2021-02-01 ~ 2022-10-31`，五个锁死的候选，先预检锁再开箱）。

- 工程铁律与提交规范：[`AGENTS.md`](AGENTS.md)
- 阶段十规格与任务书（独立 AI 线 Round 1.5：交易映射修复 Group M + 横截面残差标签对照 Group R + 三条预登记裁决）：[`docs/PHASE10_AI_R15_SPEC.md`](docs/PHASE10_AI_R15_SPEC.md) / [`docs/TASK_BRIEF_PHASE10.md`](docs/TASK_BRIEF_PHASE10.md)
- 阶段十一规格与任务书（纯规则线 P0 审计 + 独立 AI 线双路归因：`R_B2` 预测集成 × 资金费过滤 2×2、`R_N3` 对 `R_N2`、7 项 AI 有效基线与逐组结论）：[`docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md`](docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md) / [`docs/TASK_BRIEF_PHASE11.md`](docs/TASK_BRIEF_PHASE11.md)
- 阶段十二-A 规格与任务书（联合统一账户层：`T3_ASVOL` + `A3` 的四支柱联合回放与 Gate 3；独立 AI 线 `R_N2` 零重训复活检验 `N2_F` / `N2_ZF`）：[`docs/PHASE12A_QUAD_AND_TCN_SPEC.md`](docs/PHASE12A_QUAD_AND_TCN_SPEC.md) / [`docs/TASK_BRIEF_PHASE12A.md`](docs/TASK_BRIEF_PHASE12A.md)
- 阶段十二-B 规格书、任务书与修订（数据适配器 + 实盘风控补丁与延迟压测 + 终极历史盲测；修订 01 是入库当日、任何盲测窗盈亏解封之前生效的 5 条修订）：[`docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md`](docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md) / [`docs/TASK_BRIEF_PHASE12B.md`](docs/TASK_BRIEF_PHASE12B.md) / [`docs/PHASE12B_AMENDMENT_01.md`](docs/PHASE12B_AMENDMENT_01.md)
- 阶段九规格与任务书（独立 AI 线首轮：12 折样本盘点 + B1 / B2 / B3 / N1 / N2 / N3 六组锁定模型 + 纯对照 T3_ASVOL 的 2×2 归因）：[`docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md`](docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md) / [`docs/TASK_BRIEF_PHASE9.md`](docs/TASK_BRIEF_PHASE9.md)
- 阶段八规格与任务书（P0 深度体检 + 微观结构受控实验 #06 现货订单流 S0 / S1、#08 去杠杆冲击后的择时 M1 / 选币 M2，外加纯对照 P1_09 / T2_PSVOL）：[`docs/PHASE8_AUDIT_AND_MICRO_SPEC.md`](docs/PHASE8_AUDIT_AND_MICRO_SPEC.md) / [`docs/TASK_BRIEF_PHASE8.md`](docs/TASK_BRIEF_PHASE8.md)
- 阶段七规格与任务书（风险平价三支柱精修：大盘体制门控做空 C3、宽池期现套利 Y2、独立波动率定仓 T3 / T4 / T5）：[`docs/PHASE7_RISK_PARITY_SPEC.md`](docs/PHASE7_RISK_PARITY_SPEC.md) / [`docs/TASK_BRIEF_PHASE7.md`](docs/TASK_BRIEF_PHASE7.md)
- 阶段六规格与任务书（OI 爆仓出清 / 拥挤反转 + 三支柱统一账户组合）：[`docs/PHASE6_TRI_PILLAR_SPEC.md`](docs/PHASE6_TRI_PILLAR_SPEC.md) / [`docs/TASK_BRIEF_PHASE6.md`](docs/TASK_BRIEF_PHASE6.md)
- 阶段五规格与任务书（成熟主流币 CTA + 期现套利双支柱组合）：[`docs/PHASE5_DUAL_PILLAR_SPEC.md`](docs/PHASE5_DUAL_PILLAR_SPEC.md) / [`docs/TASK_BRIEF_PHASE5.md`](docs/TASK_BRIEF_PHASE5.md)
- 阶段四 Stage 1 规格与任务书（Top 10 主流币多周期趋势跟随 CTA）：[`docs/PHASE4_CTA_SPEC.md`](docs/PHASE4_CTA_SPEC.md) / [`docs/TASK_BRIEF_PHASE4.md`](docs/TASK_BRIEF_PHASE4.md)
- 阶段四 Stage 2 规格与任务书（纯规则 CTA v2 + AI Meta-Labeling 双分支并行）：[`docs/PHASE4_STAGE2_SPEC.md`](docs/PHASE4_STAGE2_SPEC.md) / [`docs/TASK_BRIEF_PHASE4_STAGE2.md`](docs/TASK_BRIEF_PHASE4_STAGE2.md)
- 仓库整理任务书：[`docs/TASK_BRIEF_REPO_CLEANUP.md`](docs/TASK_BRIEF_REPO_CLEANUP.md)
- 研发进度日志：[`PROGRESS.md`](PROGRESS.md)
- 路线 A（24H 山寨币横截面多空，已归档）：日志与旧规格书在 [`archive/route_a_xs/`](archive/route_a_xs/)，完整代码在 Git Tag `archive/route-a-final`

## 仓库结构

```
AGENTS.md / README.md / PROGRESS.md
configs/
  base.yaml            共享数据底座配置（面板 + 宏观日线），各分支共用
  spot.yaml            现货数据底座配置（候选主流币的 Binance Spot 1H 归档与 data/spot_panel/）
  metrics.yaml         metrics 数据底座配置（候选成熟币的 Binance Vision 永续 5 分钟 metrics 日度归档与 data/metrics_panel/）
  data_ext.yaml        数据扩展底座配置（全市场 Binance 归档 / REST 下载的资源上限、时间范围与落盘目录 data_ext/；不含任何策略参数）
  cta/                 分支一：纯规则 CTA 的锁定配置（Stage 1：p4_cta_long_short / long_only / ls_fguard；Stage 2：p4s2_cta_r1_slow / r2_micro / r3_partial_tp，以及只供分支二取候选池的 p4_cta_ls_fguard_fulltrain；阶段五：p5_cta_c1_mature_r2 / p5_cta_c2_continuous；阶段七：p7_cta_c3_asym_short；阶段八：p8_cta_s0_spot_matched / p8_cta_s1_spot_confirm）
  meta_ai/             分支二：AI 分支锁定配置（p4s2_ai_a1_filter / p4s2_ai_a2_sizing，同时声明回放用的 CTA 参数）
  carry/               支柱 B：期现套利锁定配置（阶段五 p5_carry_y1_baseline；阶段七 p7_carry_y2_broad 宽池低门槛高滞回）
  oi_rev/              支柱 C：OI 爆仓出清 / 拥挤反转锁定配置（p6_oirev_o1_baseline 多空双向 / p6_oirev_o2_long_only 纯多头；阶段八：p8_oirev_m1_btc_eth_timing / p8_oirev_m2_spot_absorb）
  portfolio/           统一账户组合层配置（阶段五 p5_port_p1_carry_c1 / p5_port_p2_carry_c2 双支柱；阶段六 p6_port_t1_tri_pillar_o1 / p6_port_t2_tri_pillar_o2 三支柱；阶段七 p7_port_t3_rp_base / p7_port_t4_rp_full / p7_port_t5_rp_long_cta 风险平价三支柱；阶段八纯对照 p8_ctrl_p1_cta09 / p8_ctrl_t2_pillar_svol；阶段九纯对照 p9_ctrl_t3_acct_svol；同时声明各条腿的参数）
  indep_ai/            独立 AI 线锁定配置（阶段九 p9_ai_b1_ridge / p9_ai_b2_lgbm / p9_ai_b3_catboost / p9_ai_n1_tcn30k / p9_ai_n2_tcn100k / p9_ai_n3_tcn300k；六份只在 run.name 与 model 段不同；阶段十 p10_ai_m_b1_ridge / p10_ai_m_b2_lgbm / p10_ai_m_b3_catboost / p10_ai_m_n2_tcn100k 与 p10_ai_r_b2_lgbm / p10_ai_r_b3_catboost / p10_ai_r_n2_tcn100k 共七份，除 run.name、window.label_mode 与 5 个映射开关外与阶段九同名配置逐键相同；阶段十一 p11_ai_rb2_seeds_ext / p11_ai_a0_rb2_ctrl / p11_ai_a1_rb2_ens / p11_ai_a2_rb2_fund / p11_ai_a3_rb2_ens_fund / p11_ai_r_n3_tcn300k 共六份，除 run.name 与 run.seeds / run.ensemble_groups / trading.funding_filter_24h_cap（R_N3 只多改 model.params.channels）外与各自的阶段十父配置逐键相同；阶段十二-A p12a_ai_n2_fund / p12a_ai_n2_zscore_fund 两份，除 run.name 与资金费过滤、cs_zscore 开关外与 R_N2 逐键相同；阶段十二-B p12b_blind_b_a3_seeds / p12b_blind_b_a3 两份，除 run.name、数据窗口与折外与 A3 逐键相同，前者另去掉 run.ensemble_groups 供逐种子训练一次）
  joint/               联合统一账户层配置（阶段十二-A：p12a_quad_q0_rule_only 不挂 AI 腿的零回归自检、p12a_quad_q1_ai06 AI 腿 0.60×、p12a_quad_q2_ai10 AI 腿 1.00×；规则三腿的七段与 T3_ASVOL 逐字符相同；阶段十二-B：p12b_quad_q1_vfix / p12b_quad_q1_guard / p12b_quad_q2_guard / p12b_quad_q1_lag1h / p12b_quad_q2_lag1h 实验块 1，p12b_sens_{q1,q2}_{fund,metrics,both} 数据修订变体，p12b_blind_t3 / p12b_blind_q1 / p12b_blind_q1_guard / p12b_blind_q2_guard 盲测候选，p12b_blind_registry 盲测的事前登记）
src/
  config.py            共享配置加载
  data/                共享数据底座：数据接入（ingest）、面板构建（panel_builder）、宏观日线（macro）、合成数据（synthetic）
  data_ext/            数据扩展底座（独立数据工程线）：全市场 Binance Vision 归档与 REST 的下载（discover / vision / http / ingest / rest）、构建（build / funding）、质检与回补（audit / quality / backfill）、报告（report）与只读入口（reader）；只依赖共享底座，不导入也不被任何策略分支或组合层导入（阶段十二-B 起唯一的例外是联合层的只读适配器 joint/data_ext_adapter.py）
  judge/               锁定裁判层：币池、标签、Purged 切分、组合、回测账本、指标（逻辑不得修改）
  cta/                 分支一：月度币池、4H 信号（含阶段七可选的 BTC 慢速 EMA 体制与阶段八可选的现货 4H 主动买卖失衡）、逐小时账本（离散突破，可按 BTC 体制门控新开空单、可要求现货订单流同向确认；continuous.py 是阶段五的连续预测 + 惰性缓冲带模式）、端到端编排、横向对比（compare.py 管 Stage 1，compare_s2.py 管 Stage 2 双分支）；读 data/spot_panel/ 时自己实现匹配逻辑，不导入 carry
  meta_ai/             分支二：因果前向 2 态高斯 HMM（hmm）、16 个因果特征（features）、Purged Walk-Forward + LightGBM（train）、端到端编排（pipeline）
  carry/               支柱 B：现货数据接入与面板（spot_data）、月度套利池（universe）、年化资金费率与基差（signals）、Delta 中性引擎与账户（backtester，停牌腿可选基差锚定定价）、编排（pipeline / metrics / report）；只依赖共享底座
  oi_rev/              支柱 C：metrics 归档下载 / 聚合 / 体检（metrics_data）、月度 Top 20 币池（universe）、4H 特征与两套入场机制（signals）、逐小时账本（backtester，阶段八可选「纯大盘择时」或「现货承接过滤」两种互斥模式）、编排（pipeline / metrics / report）；只依赖共享底座，读 data/spot_panel/ 时不导入 carry
  portfolio/           统一账户组合层：同一份现金与保证金池里联合回放各支柱（dual_pillar 双支柱、tri_pillar 三支柱，可按各支柱自身的归因日收益定仓）、编排（pipeline / tri_pipeline）、横向对比（compare_p5 / compare_p6 / compare_p7 / compare_p8）、阶段八 P0 深度体检（audit_p0）、阶段十一 `T3_ASVOL` 的 P0 审计（audit_p11）；只有这一层可以调用 cta、carry 与 oi_rev，不得导入 meta_ai 与 indep_ai
  joint/               联合统一账户层（阶段十二-A）：四支柱统一账户 quad_pillar（三支柱账户 + 第 4 条 AI 腿、2.2 × Futures_Equity 永续名义硬约束、四腿归因）、编排 quad_pipeline（复用 A3 的样本外预测 → 5 档成本 × 3 个集成组 → 双冲击压力重放 → 零回归自检）、单场汇总 report、横向对比 compare_p12a；仓库里唯一可以同时调用 portfolio/ 与 indep_ai/ 的包；阶段十二-B：data_ext_adapter（data_ext → 回测面板的只读适配器，全仓库唯一允许导入 data_ext/ 的模块）、p12b_pipeline（盲测：预检锁 → 训练一次 → 每个候选回放一次）、compare_p12b（修订 3 + 实验块 1 + 盲测主计分窗、三个极端窗口与判决，只读）；quad_pillar / quad_pipeline 里新增默认关闭的 all_perp_deleverage 与 execution_delay_hours
  indep_ai/            独立 AI 线：稠密面板与月度成熟 Top-20 币池（universe）、168h 因果窗口特征与 24H 含资金费标签（阶段十可改用单时间戳横截面残差标签）、12 折 Purged 切分与样本盘点（dataset）、岭回归 / LightGBM / CatBoost（models_tree）与因果 TCN（models_tcn，torch 惰性导入）、成本感知滞后死区交易映射与逐小时净仓位账本（backtester；阶段十的 4 个映射开关与阶段十一的资金费过滤、原始预测等权集成开关都默认关闭）、编排与 3 种子汇总（pipeline / report；阶段十的 --reuse-preds 预测复用校验）、横向对比（compare_p9，阶段九 / 阶段十 / 阶段十一三张，只读入库汇总与本地逐日净值）；只依赖共享底座，不导入也不读取任何规则分支与组合层的代码、信号、成交或仓位产物，也不导入 joint/（阶段十二-A 的 cs_zscore 映射开关默认关闭）
scripts/
  build_panel.py       构建全市场 1H 面板（可选 --ingest 先拉取 / 增量更新）
  build_spot.py        拉取候选主流币 Binance Spot 1H 归档并构建现货面板（可选 --smoke-test 离线冒烟）
  build_metrics.py     拉取候选成熟币 Binance Vision 永续 metrics 日度归档并构建 1H 面板（--ingest 断点续传，--smoke-test 离线冒烟）
  build_macro.py       拉取宏观日线（QQQ / DXY / VIX）并计算防前视对齐的状态
  data_ext/            数据扩展底座入口：discover.py（列举归档桶、建立全市场标的注册表）、ingest.py（全市场归档断点续传下载）、tail.py（当前月尾巴与资金费率历史走 REST）、build.py（归档 → 按月分区 Parquet 与资金费率结算表）、audit.py（现有 metrics 面板对原始归档的只读审计）、report.py（质检 + REST 回补归档空洞 + 覆盖 / 质量 / 用法三份报告）
  run_phase4_cta.py    纯规则 CTA 入口（支持 --smoke-test、--entry-multipliers、--no-reports；阶段五的 C1 / C2、阶段七的 C3 与阶段八的 S0 / S1 也走这里）
  compare_cta.py       Stage 1 三场 CTA 横向对比
  run_phase4_meta_ai.py  AI Meta-Labeling 入口：候选池 → 训练 → 乘数表 → 调用分支一命令行回放（支持 --smoke-test）
  compare_phase4_s2.py Stage 2 双分支横向对比
  run_phase5_carry.py      期现套利单支柱入口（支持 --smoke-test；阶段七的 Y2 也走这里）
  run_phase5_portfolio.py  统一账户双支柱入口（支持 --smoke-test；阶段八的纯对照 P1_09 也走这里）
  compare_phase5.py        阶段五横向对比（R2 / C1 / C2 / Y1 / P1 / P2 + BTC 买入持有，只读入库汇总）
  run_phase6_oirev.py      支柱 C 单支柱入口（O1 / O2 与阶段八的 M1 / M2，支持 --smoke-test）
  run_phase6_tri_pillar.py 统一账户三支柱入口（T1 / T2、阶段七的 T3 / T4 / T5 与阶段八的纯对照 T2_PSVOL，支持 --smoke-test）
  compare_phase6.py        阶段六横向对比（C1 / Y1 / P1 / O1 / O2 / T1 / T2 + BTC 买入持有，只读入库汇总）
  compare_phase7.py        阶段七横向对比（C1 / C3 / Y1 / Y2 / O2 / P1 / T2 / T3 / T4 / T5 + BTC 买入持有，只读入库汇总）
  run_phase8_p0_audit.py   阶段八 P0 深度体检（资金费结算顺序、事件聚类与逐次剔除重放、纯对照桥接、小时级回撤拆解；支持 --smoke-test）
  compare_phase8.py        阶段八微观结构实验对照与预登记裁决（S0 / S1 / M1 / M2 + 纯对照 P1_09 / T2_PSVOL，只读入库汇总与 P0 体检汇总）
  run_phase9_sample_inventory.py  阶段九 12 折样本盘点入口（只读本地 data/panel/；支持 --smoke-test）
  run_phase9_indep_ai.py  阶段九独立 AI 线入口：一组模型 × 3 个固定种子 × 12 折滚动训练 + 5 档成本完整重放（支持 --smoke-test；阶段十起支持 --reuse-preds 复用某次运行已校验的样本外预测并跳过训练；阶段十一起支持多源 --reuse-preds、只读诊断 --read-only-diagnostics 与强制空仓的只读重放 --flat-window-replay）
  compare_phase9.py       阶段九横向对比（纯规则 2×2 归因 + 独立 AI 线六模型对照与预登记裁决，只读入库汇总与本地逐日净值）
  compare_phase10.py      阶段十横向对比（Group M / Group R 七场 + 阶段九参照 + 纯规则 T3_ASVOL / T3 的互补性，只读入库汇总与本地逐日净值）
  run_phase11_rule_audit.py 阶段十一任务一：现役最优纯规则 T3_ASVOL 的 P0 深度审计（5 档基准复现核对、OI 事件屏蔽的完整统一账户重放、CTA / Carry 利润来源；支持 --smoke-test）
  compare_phase11.py      阶段十一横向对比（R_B2 预测集成 × 资金费过滤 2×2、R_N3 对 R_N2、7 项 AI 有效基线与逐组结论、三项只读诊断，只读入库汇总与本地明细）
  run_phase12a_quad.py    阶段十二-A 联合统一账户入口：T3_ASVOL + A3 的四支柱逐小时联合回放 × 5 档成本 × 3 个集成组 + 双冲击压力重放（支持 --smoke-test；--ai-flat-window 起日/止日 是只读压力重放的 AI 强制空仓窗口）
  compare_phase12a.py     阶段十二-A 横向对比（Gate 3 裁决、配对区块重采样、四腿归因、双冲击压力表、TCN 零重训复活与相关性，只读入库汇总与本地明细）
  build_p12b_ext_panels.py  阶段十二-B 数据导出：data_ext → 三套 1H 回测面板（只读；僵尸行剔除、同名复用断层拆分、与现有 data/panel 的重叠窗核验、旧窗数据修订变体、适配器审计；支持 --smoke-test）
  run_phase12b_blind.py    阶段十二-B 盲测流水线：preflight（只看币池与样本数、写预检锁）/ train（B_A3 的 9 个种子只训练一次）/ replay（五个候选各回放一次）/ status（支持 --smoke-test：合成行情跑进临时工作区）
  compare_phase12b.py      阶段十二-B 横向对比（旧窗数据修订敏感性、实验块 1、盲测主计分窗 × 5 档成本、三个极端窗口与判决；只读入库汇总、预检锁与本地账本）
tests/                 防泄露闸门、裁判层账务、数据层、CTA 信号与撮合、AI 分支（HMM / 特征 / Walk-Forward / 分支隔离）、期现套利、统一账户账务、连续缓冲带、metrics 数据底座与支柱 C、三支柱账务、对比报告、阶段七风险平价（门控 / 停牌定价 / 独立波动率定仓 / 已入库汇总逐字节回归）、阶段八（P0 体检手算、现货订单流、大盘择时与现货承接、零前视、预登记裁决、已入库汇总逐字节回归）、阶段九（AST 五分支隔离、12 折 Purged 边界与未来扰动、TCN 参数量与因果性、净仓位账本手算、对比与预登记裁决、已入库汇总逐字节回归）、阶段十（默认关闭零回归黄金值、残差标签与 4 个映射开关的手算与未来扰动、--reuse-preds 两道闸、三条预登记裁决与配对区块重采样、已入库汇总逐字节回归）、阶段十一（默认关闭零回归黄金值、资金费过滤的因果与符号、原始预测等权集成、多源 --reuse-preds、规则审计冒烟、对比在伪造入库树上的手算对照与拒绝路径、已入库汇总逐字节回归）、阶段十二-A（Q0 ≡ T3_ASVOL 零回归、四腿账务与独立计费、2.2× 约束、未来扰动、cs_zscore 真值表与因果性、AST 隔离与红线日期、对比在伪造入库树上的手算对照与拒绝路径、已入库汇总逐字节回归、数据扩展底座（只依赖共享底座与锁定区零改动、归档解析、断点续传、资金费率结算表、构建与读取、质检与报告）、阶段十二-B（适配器的僵尸行剔除 / 复用断层拆分 / 严格因果 / 乘数方向、两个开关默认关闭零回归与降杠杆 / 延迟成交行为、AST 隔离、盲测登记核对、可行性与顺延、截窗指标与归因恒等式、判决门槛、冒烟全链路、旧窗小节在伪造入库树上的读取）
reports/               运行汇总（随代码入库）：cta/<run_id>/、meta_ai/<run_id>/、carry/<run_id>/、oi_rev/<run_id>/、portfolio/<run_id>/、indep_ai/<run_id>/；横向对比在 cta/phase4_cta_baseline/、cta/phase4_stage2_dual_branch/、portfolio/phase5_dual_pillar/、portfolio/phase6_tri_pillar/、portfolio/phase7_risk_parity/、portfolio/phase8_micro_audit/；P0 深度体检在 portfolio/phase8_p0_audit/；阶段九的纯规则 2×2 在 portfolio/phase9_rule_2x2/、AI 线首轮对照在 indep_ai/phase9_ai_round1/、12 折样本盘点在 indep_ai/phase9_sample_inventory/；阶段十 Round 1.5 的对照与裁决在 indep_ai/phase10_ai_r15/；阶段十一的 T3_ASVOL P0 审计在 portfolio/phase11_t3_asvol_audit/、双路归因的对比与逐组结论在 indep_ai/phase11_dual_audit/；阶段十二-A 的联合账户汇总在 joint/<run_id>/、对比在 joint/phase12a_quad_and_tcn/；阶段十二-B 的旧窗实验与盲测联合层汇总在 joint/p12b_*/、适配器审计 / 盲测预检与锁 / 对比与判决在 joint/phase12b_blind_and_risk/、B_A3 的两个独立 AI 线运行在 indep_ai/p12b_blind_b_a3*/；health/ 下是面板、现货面板、metrics 面板与宏观数据体检；数据扩展底座的覆盖 / 质量 / 用法报告在 data_ext/
archive/route_a_xs/    路线 A 只读归档：完整日志、旧规格书与任务书、两份最终对比矩阵
docs/                  现行规格书与任务书
data/ outputs/         本地数据与实验明细（不入库）
data_ext/              数据扩展底座的落盘目录（全市场原始归档与清洗后 Parquet，不入库；不改写 data/ 下的任何面板）
```

## 环境初始化

```bash
uv sync --extra ingest --extra macro   # 安装依赖（含 kline_data 下载依赖与 yfinance；只跑回测用 uv sync 即可）
uv run pytest -m "not slow" -q         # 日常快速回归（阶段十七-ENG 起：约 40 ~ 50 秒，排除标了 @pytest.mark.slow 的重型端到端 / 历史复现 / 训练用例）
uv run pytest -q                       # 收工 Gate 1 全量验收（必须全量：含防泄露闸门、CTA 与 AI 分支的零前视扰动测试与全部已入库复现）
uv sync --extra indep_ai               # 阶段九：另装 torch（CUDA 轮子）与 catboost（惰性导入）；只跑 B1 / B2 时不需要（不装时全量测试里 B3 与三档 TCN 的冒烟测试会跳过）
```

测试分层（阶段十七-ENG 修复 5）：`pyproject.toml` 注册了 `slow` marker，按基线全量 `pytest --durations` 实测给重型用例（单函数合计 ≥ 0.5 秒）打 `@pytest.mark.slow`，没有删减或弱化任何一条测试；收工 Gate 1 仍以全量 `uv run pytest -q` 为准。

静态检查（阶段十七-ENG 补充）：`pyproject.toml` 新增 `[tool.ruff]`（`target-version = "py310"`、`[tool.ruff.lint] select = ["F", "E9", "B"]`），不带参数的 `uvx ruff check` 与收工 Gate 1 的 `uvx ruff check --select F,E9,B src/ scripts/ tests/` 同口径；当前只剩锁定裁判层 `src/judge/` 既有 6 条 B905（锁定文件不改，不在配置里豁免）。同一轮把全量 pytest 的告警逐条修掉（Polars `is_in` / `assert_frame_equal` 弃用、`FoldCache.load` 未关闭句柄、pytest-asyncio 默认 loop scope），`filterwarnings` 去掉大范围 `ignore::DeprecationWarning` 并改为按错误拦截 `RuntimeWarning` / `UserWarning`，全量不加过滤也为 0 告警。

## 数据构建

```bash
uv run --extra ingest python scripts/build_panel.py --ingest   # 拉取 Binance UM 1H 数据并构建按月分区面板（断点续传）
uv run python scripts/build_panel.py                           # 只用本地已有数据重建面板
uv run --extra ingest python scripts/build_spot.py --ingest    # 阶段五：拉取候选主流币的 Binance Spot 1H 归档并构建 data/spot_panel/（直连不通时加 --proxy http://127.0.0.1:7897）
uv run python scripts/build_spot.py                            # 只用本地已有归档重建现货面板与体检汇总
uv run python scripts/build_metrics.py --ingest                # 阶段六：拉取候选成熟币的 Binance Vision 永续 5 分钟 metrics 日度归档并构建 data/metrics_panel/（断点续传；直连不通时加 --proxy）
uv run python scripts/build_metrics.py                         # 只用本地已有归档重建 metrics 面板与体检汇总
uv run --extra macro python scripts/build_macro.py --proxy http://127.0.0.1:7897   # 拉取宏观日线；Yahoo 直连不通时走本机代理
uv run --extra macro python scripts/build_macro.py --rebuild-only                   # 不联网：只用已落盘的日线重算状态与体检
# 数据扩展底座（独立数据工程线）：全市场（含已下架）数据落盘到 data_ext/，不接入任何策略分支，也不改写 data/ 下的面板
uv run --extra ingest python scripts/data_ext/discover.py --proxy http://127.0.0.1:7897  # 列举归档桶，建立全市场标的注册表与归档清单（只发列举请求）
uv run --extra ingest python scripts/data_ext/ingest.py --proxy http://127.0.0.1:7897    # 归档断点续传下载（--root 指定落盘根目录；直连不通时加 --proxy）；每次都会报出「下载之后又被 Binance 重写」的归档数，--refresh-updated 才更新，--verify 给老状态库补记内容身份
uv run --extra ingest python scripts/data_ext/tail.py --proxy http://127.0.0.1:7897      # 当前月未入归档的尾巴与资金费率历史走官方 REST
uv run --extra ingest python scripts/data_ext/build.py                                  # 归档 → 按月分区 Parquet 与原始资金费率结算表（默认只构建有新下载的分区）
uv run --extra ingest python scripts/data_ext/audit.py --main-repo-root .                # 现有 metrics 1H 面板对主仓库原始归档的只读审计（任务 1，约 10 分钟）
uv run --extra ingest python scripts/data_ext/report.py --proxy http://127.0.0.1:7897    # 质检 + REST 回补归档空洞 + 覆盖 / 质量 / 用法三份报告（汇总入库在 reports/data_ext/；--no-backfill 完全不联网）
```

数据配方（下载起始日、合约类型、宏观对齐口径）只在 `configs/base.yaml` 声明。体检汇总入库在 `reports/health/`，明细在 `outputs/`（不入库）。数据扩展底座的采集范围与资源上限只在 `configs/data_ext.yaml` 声明，三份报告在 `reports/data_ext/`（每个数据集的状态只取六种口径之一，接口可访问不等于已下载）；它不接入任何策略分支，策略分支要用须先经研发团队决定并入共享底座。Binance 会事后重写历史归档（2026-12 实测：一批 metrics 日度归档在下载 40 分钟后被重写，取值与标签的对应关系都变了）：data_ext 落盘的是下载当时的版本，`ingest.py` 每次都会报出「本地下载之后又被重写」的归档数并默认不换版本，`--refresh-updated` 才换成桶里的新版本（会改变历史取值，先经研发团队确认）。

## Phase 4 CTA：运行与对比

```bash
uv run python scripts/run_phase4_cta.py --smoke-test                                                    # 合成面板冒烟（无需本地数据，约 3 秒）
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_long_short.yaml --run-id p4_cta_long_short   # P4-Run1 多空双向（本地 CPU 约 50 秒）
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_long_only.yaml --run-id p4_cta_long_only     # P4-Run2 纯多头
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_ls_fguard.yaml --run-id p4_cta_ls_fguard     # P4-Run3 多空 + 资金费率防拥挤
uv run python scripts/compare_cta.py --gate1 passed --gate1-note "uv run pytest -q → <测试数> passed"             # 三场 CTA + BTC 买入持有 + 路线 A 最优 Exp E
```

- 明细（逐小时账本、逐笔交易、币池、信号表）写入 `outputs/<run_id>/`，不入库；运行汇总写入 `reports/cta/<run_id>/`，随代码入库。
- 横向对比写入 `reports/cta/phase4_cta_baseline/`；历史参照 Exp E 照录路线 A 的归档快照 `archive/route_a_xs/reports/phase3_v2_ablation/comparison.json`，快照不存在时自动跳过（`--no-exp-e` 可主动不带）。

## Phase 4 Stage 2：双分支并行（纯规则 CTA v2 + AI Meta-Labeling）

两个分支只通过文件衔接：分支一导出候选池 `trades.csv` → 分支二训练并写出 `meta_multipliers.parquet` → 分支一用 `--entry-multipliers` 在同一套账本上回放。`src/cta/` 与 `src/meta_ai/` 互不导入（`tests/test_phase4_meta_ai.py` 有 AST 静态断言）。

```bash
# 分支一：三场受控实验（相对 Stage 1 基线 P4-Run3，变更项见 docs/PHASE4_STAGE2_SPEC.md 2.3）
uv run python scripts/run_phase4_cta.py --config configs/cta/p4s2_cta_r1_slow.yaml --run-id p4s2_cta_r1_slow               # R1（本地 CPU 约 50 秒）
uv run python scripts/run_phase4_cta.py --config configs/cta/p4s2_cta_r2_micro.yaml --run-id p4s2_cta_r2_micro             # R2
uv run python scripts/run_phase4_cta.py --config configs/cta/p4s2_cta_r3_partial_tp.yaml --run-id p4s2_cta_r3_partial_tp   # R3

# 分支二：先导出全期候选池（只写 outputs/），再训练 + 回放
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_ls_fguard_fulltrain.yaml --run-id p4_cta_ls_fguard_fulltrain --no-reports
uv run python scripts/run_phase4_meta_ai.py --config configs/meta_ai/p4s2_ai_a1_filter.yaml --run-id p4s2_ai_a1_filter     # A1（训练约 25 秒 + 回放约 50 秒）
uv run python scripts/run_phase4_meta_ai.py --config configs/meta_ai/p4s2_ai_a2_sizing.yaml --run-id p4s2_ai_a2_sizing    # A2

# 双分支横向对比：六场实验 + BTC 买入持有
uv run python scripts/compare_phase4_s2.py --gate1 passed --gate1-note "uv run pytest -q → <测试数> passed"

# 冒烟（合成面板，无需本地数据）
uv run python scripts/run_phase4_meta_ai.py --smoke-test   # 导出候选池 → 训练 → 回放，数秒，只写临时目录
```

- 分支二的明细（乘数表、样本外预测、回放账本）在 `outputs/<run_id>/`，不入库；诊断汇总 `ai_diagnostics.md` / `.json` 与回放的 `summary.md` / `.json` 写入 `reports/meta_ai/<run_id>/`，随代码入库。
- 横向对比写入 `reports/cta/phase4_stage2_dual_branch/comparison.md` / `.json`：核心指标、四档成本压力测试与夏普弹性、分年度净值倍数、AI 专项诊断（逐折 AUC / Brier、校准分箱、被跳过 / 放行、肥尾审计、特征重要性）、门槛与双分支裁决。
- 两个分支的全部规则常数、特征公式与超参都由规格书事前锁定，脚本不提供调参入口；实验结论见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 5：成熟主流币 CTA + 期现资金费率套利双支柱组合

阶段五在分支一上加了两样东西：上市满 180 天的成熟主流币币池（C1，相对阶段四 R2 只改这一项）与连续预测 + ±15% 惰性缓冲带模式（C2，`rules.mode: continuous`）；新增支柱 B（Delta 中性期现套利 Y1：做空永续、按乘数 1:1 买入现货，赚资金费率）；再用统一账户把 Carry 与 CTA 放进同一份现金与保证金池联合回放（P1 / P2）。默认规则模式仍是 `discrete`，阶段四的配置与结果不受影响。

```bash
# 冒烟（合成面板，无需本地数据）：五个入口都支持
uv run python scripts/build_spot.py --smoke-test
uv run python scripts/run_phase5_carry.py --smoke-test --config configs/carry/p5_carry_y1_baseline.yaml
uv run python scripts/run_phase5_portfolio.py --smoke-test --config configs/portfolio/p5_port_p1_carry_c1.yaml

# 五场受控实验（需要先构建 data/panel 与 data/spot_panel；本地 CPU 单场约 1 ~ 5 分钟）
uv run python scripts/run_phase4_cta.py --config configs/cta/p5_cta_c1_mature_r2.yaml --run-id p5_cta_c1_mature_r2       # C1 离散 + 成熟币池
uv run python scripts/run_phase4_cta.py --config configs/cta/p5_cta_c2_continuous.yaml --run-id p5_cta_c2_continuous     # C2 连续缓冲带
uv run python scripts/run_phase5_carry.py --config configs/carry/p5_carry_y1_baseline.yaml --run-id p5_carry_y1_baseline   # Y1 期现套利单支柱
uv run python scripts/run_phase5_portfolio.py --config configs/portfolio/p5_port_p1_carry_c1.yaml --run-id p5_port_p1_carry_c1   # P1 统一账户 Carry + C1
uv run python scripts/run_phase5_portfolio.py --config configs/portfolio/p5_port_p2_carry_c2.yaml --run-id p5_port_p2_carry_c2   # P2 统一账户 Carry + C2

# 横向对比：只读已落盘的汇总，不重跑任何实验；--r2-trades 给出时用 R2 的本地逐笔文件补算它的利润集中度审计
uv run python scripts/compare_phase5.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed" --r2-trades outputs/p4s2_cta_r2_micro/trades.csv
```

- 运行汇总写入 `reports/cta/<run_id>/`（C1 / C2）、`reports/carry/<run_id>/`（Y1）与 `reports/portfolio/<run_id>/`（P1 / P2），随代码入库；明细（逐小时账本、逐笔交易、连续模式的 `fills.csv`、逐配对记录、四条腿的成交、月度币池）在 `outputs/<run_id>/`，不入库。
- 横向对比写入 `reports/portfolio/phase5_dual_pillar/comparison.md` / `.json`：核心指标、统一账户诊断（两支柱归因、资金费、手续费、现货占用、保证金率）、四档成本压力测试与小资金 Maker 调仓专项档、分年度净值倍数、分年度两支柱贡献与相关性、单币 / 单笔利润集中度审计、Gate 3 判定。
- 诚实账务：买入现货的本金从统一账户的 USDT 现金实扣，四条腿各自全额扣费，统一账户逐小时执行期货保证金上限与保证金率警戒减半；组合结果是联合回放的账本，不是两条策略收益率的事后线性相加（有测试锁定恒等式与零前视）。
- 全部常数由 `docs/PHASE5_DUAL_PILLAR_SPEC.md` 事前锁定，脚本不提供调参入口；实验结论、真实数据上才发现并修复的问题、以及等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 6：OI 爆仓出清 / 拥挤反转 + 三支柱统一账户组合

阶段六新增**支柱 C**（`src/oi_rev/`）：数据底座是 Binance Vision 的永续 5 分钟 metrics 日度归档（币本位持仓量、持仓名义、多空比、主动买卖量比），按 `[H:00, H:55]` 严格因果聚合成 1H 面板；在每月初因果刷新的 Top 20 成熟币池上用 4H 柱做反转——机制 A 做多「价格跌离 EMA20 且持仓量骤降」的爆仓出清，机制 B 做空「价格远离 EMA20、持仓量骤增、资金费率分位偏高」的拥挤过热。再用统一账户把 Carry、CTA（C1，总杠杆上限 0.90）与 OI 反转腿（总杠杆上限 0.60）放进同一份现金与保证金池联合回放（T1 / T2）。不挂 OI 腿时账户与阶段五的双支柱逐位相同。

```bash
# 冒烟（合成数据，无需本地数据）
uv run python scripts/build_metrics.py --smoke-test
uv run python scripts/run_phase6_oirev.py --smoke-test
uv run python scripts/run_phase6_tri_pillar.py --smoke-test

# 四场受控实验（需要先构建 data/panel、data/spot_panel 与 data/metrics_panel）
uv run python scripts/run_phase6_oirev.py --config configs/oi_rev/p6_oirev_o1_baseline.yaml --run-id p6_oirev_o1_baseline       # O1 多空双向
uv run python scripts/run_phase6_oirev.py --config configs/oi_rev/p6_oirev_o2_long_only.yaml --run-id p6_oirev_o2_long_only   # O2 纯多头
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p6_port_t1_tri_pillar_o1.yaml --run-id p6_port_t1_tri_pillar_o1   # T1 三支柱（OI 腿 = O1）
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p6_port_t2_tri_pillar_o2.yaml --run-id p6_port_t2_tri_pillar_o2   # T2 三支柱（OI 腿 = O2）

# 横向对比：只读已落盘的汇总，不重跑任何实验
uv run python scripts/compare_phase6.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/oi_rev/<run_id>/`（O1 / O2）与 `reports/portfolio/<run_id>/`（T1 / T2），随代码入库；metrics 面板体检汇总写入 `reports/health/metrics_health/`；明细（逐小时账本、逐笔记录、币池截面、4H 信号表）在 `outputs/<run_id>/`，不入库。
- 横向对比写入 `reports/portfolio/phase6_tri_pillar/comparison.md` / `.json`：metrics 面板体检摘要、七场实验（C1 / Y1 / P1 / O1 / O2 / T1 / T2）核心指标与 BTC 买入持有参照、统一账户三支柱归因与 3×3 日收益相关系数矩阵、分年度三支柱贡献、四档成本压力测试与 Maker 专项档、O1 对 O2 的独立质量（笔数、胜率、盈亏比、三种离场占比、多空分腿、集中度、2025 / 2026 两个年度）、Gate 3 判定。
- 全部常数由 `docs/PHASE6_TRI_PILLAR_SPEC.md` 事前锁定，脚本不提供调参入口；实验结论、真实数据上才发现并修复的问题、以及等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 7：风险平价三支柱精修（C3 / Y2 / T3 / T4 / T5）

阶段七**不下载任何新数据**，在三个新开关默认关闭的前提下给已有支柱加了三项可选增强，再用 5 场受控消融逐层验证边际贡献：

- **大盘体制门控做空**（分支一，`cta.rules.short_btc_regime_gate`，默认 `false`）：4H 信号层对 BTC 收盘价算严格因果的慢速 EMA（`short_btc_ema_bars`，默认 120），门控开启时只有刚闭合的 4H 柱上 `BTC 收盘 < EMA` 才允许新开空单；BTC 当根缺失或均线在预热期不放行，已持有的空单不强平，多单规则不变。C3 = C1 + 门控。
- **停牌腿基差锚定定价**（支柱 B，`carry.rules.suspended_perp_pricing`，默认 `last_close`）：`basis_anchored` 下永续腿停牌而现货腿有效时，盯市、减半与强平价按 `现货价 × M × (1 + 最后有效基差)` 估算。Y2 = Y1 放宽到 Top 30、更低的 ADV 与开仓门槛、7 天最短持仓、6 × 10% 仓位，并启用基差锚定。
- **独立波动率定仓**（统一账户组合层，`portfolio.s_vol_source`，默认 `account`）：`pillar` 模式下 CTA 与 OI 反转腿各自用「本支柱当日损益 / 前一日收盘总权益」的归因日收益计算 `s_vol`，CTA 的高波动不再压低 OI 腿的仓位；两条腿的 `s_vol` 历史落盘成 `cta_vol_scale_history.csv` / `oi_vol_scale_history.csv`。T3 = Carry（Y1）+ CTA（C1，目标波动 10%）+ OI_Rev（O2，目标波动 10%）；T4 再换上 Y2 与 C3；T5 把 CTA 换成纯多头。

```bash
# 冒烟（合成数据，无需本地数据）
uv run python scripts/run_phase4_cta.py --smoke-test --config configs/cta/p7_cta_c3_asym_short.yaml
uv run python scripts/run_phase5_carry.py --smoke-test --config configs/carry/p7_carry_y2_broad.yaml
uv run python scripts/run_phase6_tri_pillar.py --smoke-test --config configs/portfolio/p7_port_t4_rp_full.yaml

# 五场受控实验（需要先构建 data/panel、data/spot_panel 与 data/metrics_panel）
uv run python scripts/run_phase4_cta.py --config configs/cta/p7_cta_c3_asym_short.yaml --run-id p7_cta_c3_asym_short                   # C3
uv run python scripts/run_phase5_carry.py --config configs/carry/p7_carry_y2_broad.yaml --run-id p7_carry_y2_broad                      # Y2
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p7_port_t3_rp_base.yaml --run-id p7_port_t3_rp_base         # T3
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p7_port_t4_rp_full.yaml --run-id p7_port_t4_rp_full         # T4
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p7_port_t5_rp_long_cta.yaml --run-id p7_port_t5_rp_long_cta   # T5

# 横向对比：只读已落盘的汇总，不重跑任何实验；--t2-ledger / --y1-dir 给出时用本地明细补算 T2† 的 s_vol 诊断与 Y1† 的分年度明细
uv run python scripts/compare_phase7.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed" \
    --t2-ledger outputs/p6_port_t2_tri_pillar_o2/hourly_ledger.csv --y1-dir outputs/p5_carry_y1_baseline
```

- 运行汇总写入 `reports/cta/<run_id>/`（C3）、`reports/carry/<run_id>/`（Y2）与 `reports/portfolio/<run_id>/`（T3 / T4 / T5），随代码入库；明细在 `outputs/<run_id>/`，不入库。
- 横向对比写入 `reports/portfolio/phase7_risk_parity/comparison.md` / `.json`：十场实验（C1 / C3 / Y1 / Y2 / O2 / P1 / T2 / T3 / T4 / T5）核心指标与 BTC 买入持有参照、五组受控差异（由各场运行配置快照逐键比较得出）、(a) 单支柱升级（C3 对 C1 的多空分腿与门控计数、Y2 对 Y1 的活动度与分年度明细）、(b) 纯风险平价的边际贡献（T3 对 T2 的各腿 `s_vol`、平均权重与波动贡献占比）、(c) 完整三支柱对比（分年度贡献、3×3 日收益相关系数矩阵、保证金与集中度）、(d) 四档成本压力测试、Maker 专项档与 Gate 3 判定。
- 三个开关默认关闭：阶段四 ~ 六已入库实验的汇总、配置快照与报告由当前代码逐字节复现（有测试锁定）；全部常数由 `docs/PHASE7_RISK_PARITY_SPEC.md` 事前锁定，脚本不提供调参入口。实验结论与等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 8：P0 深度体检 + 微观结构受控实验（S0 / S1 / M1 / M2 + 纯对照 P1_09 / T2_PSVOL）

阶段八**不下载任何新数据**，先对已入库的三支柱体系做四项 P0 体检，再用四项默认关闭的可选增强做两组受控实验。样本外窗口 2023-12-01 ~ 2026-11-30 已被前七个阶段反复检视，按 P0-05 在阶段八的全部报告（六场实验的单场汇总、体检汇总、对比汇总）与进度记录里标注为**「历史研究对照窗」**：该窗口上的结论只是研究对照，不视为未见样本外的证据；假说的最终裁决须留待 2026-12 之后的新增前向数据。单场汇总的抬头按 `run_id` 的阶段号（≥ 8）与样本外窗口自动注明，不需要在配置里另写。

- **P0 深度体检**（`scripts/run_phase8_p0_audit.py` → `reports/portfolio/phase8_p0_audit/`）：P0-01 结算小时资金费的双顺序重算（现引擎的顺序 A 对保守结算边界的顺序 B，C1 / O2 / T3；另把引擎没有入账的结算——持仓跨过 K 线无效的结算小时——列成附带发现表，两个引擎的既有行为，体检不改动引擎）；P0-02 `≤ 24h` 单链事件聚类与逐次剔除 Top-1 / 2 / 3 事件的重放（O2 与 T3 的 OI_Rev 腿）；P0-03 两场纯对照的归因桥接（P1 → P1_09 → T2 → T2_PSVOL → T3）；P0-04 五个统一账户实验的小时级最大回撤拆解（峰谷与恢复、最差单小时与滚动 24 小时、谷底保证金率、各支柱亏损贡献）。
- **#06 现货主动订单流**（分支一）：`universe.require_spot_match`（币池只收「当月初之前 30 天与现货的价格比中位数落在 `[0.85, 1.15]`」的成熟币，同名 / `1000*` / `1000000*` 乘数匹配）与 `rules.require_spot_delta_confirm`（入场上另要求信号柱的现货 4H 主动买卖失衡 `spot_delta_ratio` 与方向同号）。S0 = C1 + 可匹配币池；S1 = S0 + 现货确认。汇总多出「现货同向确认组 vs 仅永续背离组」分组诊断与前 5% 大盈利交易的保留率。
- **#08 去杠杆冲击后的收益来源**（支柱 C，两种模式互斥）：`rules.timing_mode: btc_eth_breadth`（M1：当月币池内同步出清 ≥ 2 个时不在山寨币上开仓，改向 BTC / ETH 发开仓指令，各自按自己那根柱的 ATR 定仓与止损，单币上限 0.30）与 `rules.require_spot_absorb`（M2：机制 A 另要求触发柱 `spot_delta_ratio > 0`）。
- **纯对照**：P1_09 = P1 只把 CTA 总杠杆上限 1.0 → 0.90（不挂 OI 腿）；T2_PSVOL = T2 只把 `portfolio.s_vol_source` 改成 `pillar`。两场只用来拆 T2 → T3 的增量，不是候选策略，不裁决。

```bash
# 冒烟（合成数据，无需本地数据，只写 outputs/）
uv run python scripts/run_phase4_cta.py --smoke-test --no-save --config configs/cta/p8_cta_s1_spot_confirm.yaml
uv run python scripts/run_phase6_oirev.py --smoke-test --no-save --config configs/oi_rev/p8_oirev_m2_spot_absorb.yaml
uv run python scripts/run_phase8_p0_audit.py --smoke-test                      # 写 outputs/phase8_p0_audit_smoke/

# 六场受控实验（需要先构建 data/panel、data/spot_panel 与 data/metrics_panel）
uv run python scripts/run_phase4_cta.py --config configs/cta/p8_cta_s0_spot_matched.yaml --run-id p8_cta_s0_spot_matched               # S0
uv run python scripts/run_phase4_cta.py --config configs/cta/p8_cta_s1_spot_confirm.yaml --run-id p8_cta_s1_spot_confirm             # S1
uv run python scripts/run_phase6_oirev.py --config configs/oi_rev/p8_oirev_m1_btc_eth_timing.yaml --run-id p8_oirev_m1_btc_eth_timing   # M1
uv run python scripts/run_phase6_oirev.py --config configs/oi_rev/p8_oirev_m2_spot_absorb.yaml --run-id p8_oirev_m2_spot_absorb         # M2
uv run python scripts/run_phase5_portfolio.py --config configs/portfolio/p8_ctrl_p1_cta09.yaml --run-id p8_ctrl_p1_cta09                   # P1_09
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p8_ctrl_t2_pillar_svol.yaml --run-id p8_ctrl_t2_pillar_svol     # T2_PSVOL

# P0 体检（在进程内重跑基准成本档并与入库汇总核对，再做逐次剔除重放），最后出对比与预登记裁决
uv run python scripts/run_phase8_p0_audit.py
uv run python scripts/compare_phase8.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/cta/<run_id>/`（S0 / S1）、`reports/oi_rev/<run_id>/`（M1 / M2）与 `reports/portfolio/<run_id>/`（P1_09 / T2_PSVOL）；体检汇总在 `reports/portfolio/phase8_p0_audit/p0_audit.md` / `.json`，对比与裁决在 `reports/portfolio/phase8_micro_audit/comparison.md` / `.json`，都随代码入库；明细在 `outputs/<run_id>/` 与 `outputs/phase8_p0_audit/`，不入库。
- 四个开关默认关闭：阶段四 ~ 七已入库实验的汇总、配置快照与报告由当前代码逐字节复现（有测试锁定）；`src/cta/` 与 `src/oi_rev/` 读 `data/spot_panel/` 时各自实现匹配逻辑，不导入 `src/carry/`（AST 隔离测试锁定）。
- 全部常数由 `docs/PHASE8_AUDIT_AND_MICRO_SPEC.md` 事前锁定，裁决判据在看结果之前写进 `src/portfolio/compare_p8.py`，脚本不提供调参入口。P0 四项体检结果、#06 / #08 的预登记裁决与等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 9：独立 AI 线首轮（B1 / B2 / B3 / N1 / N2 / N3）+ 纯规则 2×2 归因（T3_ASVOL）

阶段九**不下载任何新数据**（只读本地 `data/panel/`），做两件互相独立的事。样本外窗口 2023-12-01 ~ 2026-11-30 仍是 P0-05 的**「历史研究对照窗」**：阶段九全部正式报告（12 折样本盘点、六场单场汇总、两张对比汇总）的抬头都自动注明，结论只是研究对照，假说的最终裁决留待 2026-12 之后的新增前向数据。

- **Part A · 纯规则 2×2 对照补齐**：只新增一份配置 `configs/portfolio/p9_ctrl_t3_acct_svol.yaml`（相对 `p7_port_t3_rp_base.yaml` 只改 `run.name` 与 `portfolio.s_vol_source: account`），走阶段六的三支柱入口跑一次得到 T3_ASVOL。它与已入库的 T2 / T2_PSVOL / T3 组成「`s_vol_source`（account / pillar）× T3 定仓参数（T2 / T3）」的 2×2：行差是换 T3 参数的增量，列差是改用 pillar 定仓的增量，交互项是两个列差之差。T3_ASVOL 是纯对照，只做归因、不裁决。
- **Part B · 独立 AI 线**（新分支 `src/indep_ai/`，第五个策略分支）：每月初按严格因果口径刷新的成熟 Top-20 币池，4H 决策时钟，每个样本是一段 168h 因果窗口（6 通道序列 `[6, 168]` + 28 维表格特征），标签是 24H 含资金费收益（训练时截断 ±25%）；12 折严格 Purged 滚动切分（每折测试 3 个月、验证 30 天，拟合 / 验证 / 测试两两之间各留 24h 隔离带，拟合起点固定为 2023-05-01）。六组锁定模型（B1 岭回归 / B2 LightGBM / B3 CatBoost / N1–N3 因果 TCN，C = 30 / 56 / 96）各跑 3 个固定种子 `[42, 1024, 2026]`，**共用同一套成本感知滞后死区交易映射**（开仓 / 反手门槛 ±0.20%、维持门槛 ±0.04%、调仓防抖死区 0.03、单币波动率定仓、账户总杠杆上限 1.00、缺线 24h 强平）与逐小时净仓位账本（5 档成本完整独立重放 + 6 相位日频敏感性）。分支只依赖共享底座，**不导入也不读取任何规则分支 / 组合层的代码、信号、成交或仓位产物**（AST 五分支隔离测试双向锁定）；全部常数由规格书事前锁定，脚本不提供调参入口，每组正式实验只跑一次。

```bash
# 冒烟（合成面板，无需本地数据，只写 outputs/；B3 与 N1–N3 的冒烟需要 uv sync --extra indep_ai，没有 GPU 时 TCN 自动用 CPU）
uv run python scripts/run_phase9_sample_inventory.py --smoke-test
uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p9_ai_n2_tcn100k.yaml   # 六份配置都能冒烟（TCN 只训 2 轮）

# Part A：纯对照 T3_ASVOL（本地约 3 分钟；共享底座与规则分支一行不改）
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p9_ctrl_t3_acct_svol.yaml --run-id p9_ctrl_t3_acct_svol

# Part B（严格按顺序，每步只跑一次）：12 折样本盘点 → B1 → B2 → B3 → N1 → N2 → N3（需要 uv sync --extra indep_ai；耗时为本机实测）
uv run python scripts/run_phase9_sample_inventory.py                                              # 约 11 秒
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_b1_ridge.yaml --run-id p9_ai_b1_ridge       # 约 1.5 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_b2_lgbm.yaml --run-id p9_ai_b2_lgbm           # 约 1.6 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_b3_catboost.yaml --run-id p9_ai_b3_catboost   # 约 2 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_n1_tcn30k.yaml --run-id p9_ai_n1_tcn30k       # 约 92 分钟（RTX 3060 6GB；无 GPU 时自动用 CPU，会慢很多）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_n2_tcn100k.yaml --run-id p9_ai_n2_tcn100k     # 约 83 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_n3_tcn300k.yaml --run-id p9_ai_n3_tcn300k     # 约 132 分钟

# 横向对比与预登记裁决：只读入库汇总与各场本地逐日净值，不重跑、不调参
uv run python scripts/compare_phase9.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/portfolio/p9_ctrl_t3_acct_svol/`（T3_ASVOL）与 `reports/indep_ai/<run_id>/`（六组模型），样本盘点写入 `reports/indep_ai/phase9_sample_inventory/`，都随代码入库；明细（样本外预测、基准档逐小时账本与成交明细、TCN 权重 `*.pt`）在 `outputs/<run_id>/`，不入库。
- 单场汇总：基准档主表（中位种子的全部指标 + 3 种子的中位数与 `[min, max]`）、5 档成本压力测试、6 相位日频敏感性、分年度净值倍数、全局与逐折 RankIC / ICIR / RMSE、逐折 `best_epoch` 与「第 1 轮即最优」的折数、实际参数量与训练耗时 / 显存 / 内存峰值、单币集中度与 24H 冲击日聚类、账本恒等式与执行统计。
- 横向对比写入 `reports/portfolio/phase9_rule_2x2/comparison.md` / `.json`（四格核心指标、行差 / 列差 / 交互项、 pillar 风险贡献）与 `reports/indep_ai/phase9_ai_round1/comparison.md` / `.json`（六组模型在 5 档成本下的对照、共同日期 10 天区块重采样的净夏普差与 90% 置信区间、与 T3 的日收益相关系数矩阵、T3 亏损日 / 最差月份 / 最大回撤区间 / 2024 Q2 里的同期表现、三条预登记裁决与下一轮方向）。
- 全部常数与裁决判据由 `docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md` 事前锁定（判据在看结果之前写进 `src/indep_ai/compare_p9.py`）。首轮结果、真实数据上才发现并修复的问题、以及等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 10：独立 AI 线 Round 1.5（交易映射修复 Group M + 横截面残差标签对照 Group R）

阶段十**不下载任何新数据**（只读本地 `data/panel/` 与阶段九 N2 已落盘的样本外预测），零搜参。样本外窗口 2023-12-01 ~ 2026-11-30 仍是 P0-05 的**「历史研究对照窗」**：七场单场汇总与对比汇总的抬头都自动注明，结论只是研究对照。

- **5 个默认关闭的开关**（全关 = 阶段九原行为；阶段九六场的汇总、快照与两张对比由当前代码逐字节复现）：`window.label_mode`（`absolute` 原口径 / `cs_residual` 单时间戳横截面残差标签）；`trading.signal_mode`（`raw` / `cs_demean` 预测单时点去均值）、`trading.weight_state_mode`（`target` / `mtm` 状态机读盯市权重）、`trading.net_exposure_cap`（净敞口上限）、`trading.portfolio_vol_target_ann`（组合波动目标，含回看 / 最少天数 / 缩放上下限）。映射开启后每天只在 00:00 UTC 决策一次，目标权重按「净敞口上限 → 组合波动缩放 → 总名义杠杆上限」执行。
- **Group M**（`p10_ai_m_*`）：只改交易映射，模型 / 标签 / 数据 / 切分与阶段九同名配置逐键相同；`M_N2` 用 `--reuse-preds` 复用阶段九 N2 已落盘的样本外预测（`data / universe / folds / window / model / seeds` 六段配置逐键一致、三个种子的预测文件完整才放行，否则报错退出），没有重新训练。**Group R**（`p10_ai_r_*`）：在 Group M 之上只把训练标签换成残差标签。
- 七份配置除 `run.name`、`window.label_mode` 与 5 个映射开关外与阶段九同名配置逐键相同（测试锁定）；七场正式实验各只跑一次，三条预登记裁决的判据在看结果之前写进 `src/indep_ai/compare_p9.py`。

```bash
# 冒烟（合成面板，无需本地数据，只写 outputs/；七份配置都能冒烟，TCN 只训 2 轮；需要 uv sync --extra indep_ai）
uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p10_ai_m_n2_tcn100k.yaml
uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p10_ai_r_b2_lgbm.yaml

# 正式（严格按顺序，每步只跑一次；耗时为本机实测）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_m_b1_ridge.yaml --run-id p10_ai_m_b1_ridge                 # 约 1.3 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_m_b2_lgbm.yaml --run-id p10_ai_m_b2_lgbm                 # 约 1.4 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_m_b3_catboost.yaml --run-id p10_ai_m_b3_catboost         # 约 1.8 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_m_n2_tcn100k.yaml --run-id p10_ai_m_n2_tcn100k --reuse-preds outputs/p9_ai_n2_tcn100k   # 约 1.2 分钟（不训练）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_r_b2_lgbm.yaml --run-id p10_ai_r_b2_lgbm                 # 约 1.4 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_r_b3_catboost.yaml --run-id p10_ai_r_b3_catboost         # 约 1.8 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_r_n2_tcn100k.yaml --run-id p10_ai_r_n2_tcn100k         # 约 91 分钟（RTX 3060 6GB；训练期间不要在这张卡上跑别的任务）

# 横向对比与预登记裁决：只读入库汇总与纯规则两场的本地逐日净值，不重跑、不调参
uv run python scripts/compare_phase10.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/indep_ai/<run_id>/`（七场），对比与裁决写入 `reports/indep_ai/phase10_ai_r15/comparison.md` / `.json`（七场与阶段九四场参照的同台对照、映射修复前后、空仓期、三条预登记裁决、与 `T3_ASVOL` / `T3` 的日收益相关系数与参照区间表现；只有模型通过有效基线时才给出 50/50 事前等波动拼合诊断），都随代码入库；明细在 `outputs/<run_id>/`，不入库。
- 结果（只是历史研究对照窗上的研究对照）：映射修复把年化波动从 36% ~ 63% 压到 13% ~ 17%、盯市名义杠杆最高从 1.5 ~ 2.9 倍压到 1.1 ~ 1.3 倍、月均换手降到约 1/2 ~ 1/5、回撤明显变浅，但树模型三组的净夏普同步下降（`B3` 0.64 → `M_B3` 0.09），TCN 由 -0.76 回到 -0.47、仍为负；残差标签三场的净夏普都高于对应的 Group M（+0.23 / +0.24 / +0.73），不过区块重采样的 90% 区间都含 0；预登记裁决为「映射修复未完全有效、Round 1.5 有效基线不成立（0 / 7 场）」。数字、通读时才修掉的问题与等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 11：纯规则线 P0 审计（`T3_ASVOL`）+ 独立 AI 线双路归因（`R_B2` 预测集成 × 资金费过滤 2×2、`R_N3` 对 `R_N2`）

阶段十一**不下载任何新数据**（只读本地 `data/panel/`、`data/spot_panel/`、`data/metrics_panel/` 与已落盘的样本外预测），零搜参。样本外窗口 2023-12-01 ~ 2026-11-30 仍是 P0-05 的**「历史研究对照窗」**：审计汇总、单场汇总与对比汇总的抬头都注明，结论只是研究对照。

- **任务一 · `T3_ASVOL` P0 深度审计**（`scripts/run_phase11_rule_audit.py` → `reports/portfolio/phase11_t3_asvol_audit/`）：5 档成本的基准复现核对、规格书「应约」参考值核对、OI 事件聚类与逐次剔除的完整统一账户重放（自身窗口与共用阶段八 `T3` 窗口；被屏蔽时段内仍有开仓或账务恒等式不成立即报错）、研究警戒参考、CTA / Carry 的利润来源。
- **2 个默认关闭的开关**（全关 = 阶段十原行为；基线提交上的 51 个黄金值由当前代码逐个复现）：`trading.funding_filter_24h_cap`（开仓决策时点之前 24h 的方向资金费负担达到阈值时空仓新开被拦截、反手降级为只平旧仓；只作开仓风控，不改训练标签）与 `run.ensemble_groups`（`run.seeds` 分成互不重叠的几组，各组把原始预测等权平均后再送去均值与状态机，每组只有一条账本）。`A0` ~ `A3` 是「预测集成 × 资金费过滤」的 2×2；`R_N3` 只把 `R_N2` 的因果 TCN 通道从 56 加到 96。
- **只读诊断与只读附录**（命令行开关，不写进任何配置；不改正式账本、不进入任何裁决与计分）：`--read-only-diagnostics`、`--flat-window-replay 起日/止日`、多源 `--reuse-preds DIR[,DIR...]`。`A1` / `A3` 的重复是 3 个集成组，与单模型种子分栏计分（类比评价）。
- 每场正式实验只跑一次；逐组「继续 / 证据不足 / 停止」的映射规则在看结果之前写进 `src/indep_ai/compare_p9.py`。

```bash
# 冒烟（合成行情 / 合成面板，无需本地数据，只写 outputs/；AI 线需要 uv sync --extra indep_ai）
uv run python scripts/run_phase11_rule_audit.py --smoke-test
uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p11_ai_a3_rb2_ens_fund.yaml

# 正式（严格按顺序，每步只跑一次；耗时为本机实测）
uv run python scripts/run_phase11_rule_audit.py                                         # 任务一审计，约 3 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_rb2_seeds_ext.yaml   # R_B2 新增 6 个种子的预测生成，约 2.7 分钟（不单独计分）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_a0_rb2_ctrl.yaml --reuse-preds outputs/p10_ai_r_b2_lgbm --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22   # A0，约 1.3 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_a1_rb2_ens.yaml --reuse-preds outputs/p10_ai_r_b2_lgbm,outputs/p11_ai_rb2_seeds_ext --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22   # A1，约 1.4 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_a2_rb2_fund.yaml --reuse-preds outputs/p10_ai_r_b2_lgbm --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22   # A2，约 1.3 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_a3_rb2_ens_fund.yaml --reuse-preds outputs/p10_ai_r_b2_lgbm,outputs/p11_ai_rb2_seeds_ext --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22   # A3，约 1.4 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_r_n2_tcn100k.yaml --run-id p11_diag_r_n2_appendix --reuse-preds outputs/p10_ai_r_n2_tcn100k --flat-window-replay 2026-08-19/2026-08-22 --no-reports   # R_N2 的只读附录重放，约 1.3 分钟（不写 reports/）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_r_n3_tcn300k.yaml --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22   # R_N3，约 2 小时 35 分（RTX 3060 6GB 单卡独占；训练期间不要在这张卡上跑别的任务）

# 横向对比与逐组结论：只读入库汇总与本地明细，不重跑、不调参
uv run python scripts/compare_phase11.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/portfolio/phase11_t3_asvol_audit/`（审计）与 `reports/indep_ai/<run_id>/`（阶段十一的五场 AI 运行；`R_N2` 沿用阶段十的入库汇总，它的只读附录重放只留在 `outputs/`），对比与逐组结论写入 `reports/indep_ai/phase11_dual_audit/comparison.md` / `.json`，都随代码入库；明细在 `outputs/<run_id>/`，不入库。
- 结果（只是历史研究对照窗上的研究对照）：`T3_ASVOL` 去掉自身最大的 1 / 2 / 3 个 OI 事件后净夏普 1.26 → 1.15 / 1.05 / 0.97（共用阶段八 `T3` 窗口下 1.07 / 0.99），没有跌破研究警戒参考；OI_Rev 的净利有 88% 来自前 3 个事件，CTA 的净利集中在前 5 大币种，Carry 近两年基本不开仓。AI 侧：预测集成把 3 个重复的净夏普极差由 0.59 收窄到 0.51、最差重复由 0.14 抬到 0.38（中位净夏普 0.48 → 0.61，增量的区间跨 0）；资金费过滤让三个种子的净损益都上升（+8.08% / +8.80% / +4.49%），资金费拖累来自 ≥ 8 bps 的尾部持仓而不是日常持仓；`A3` 的叠加交互不显著（两组配对区间都跨 0）；7 项 AI 有效基线 3 / 6 组成立（`A1` / `A2` / `A3` 继续，`A0` / `R_N2` / `R_N3` 只差夏普一项、证据不足，基准档中位净夏普 0.48 / 0.26 / 0.34）；`R_N3` 不保留（0.10% 档净夏普没有提高、RankIC 没有提高）；AI 的收益高度集中在少数冲击日。数字、通读时才修掉的问题与等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 12-A：联合统一账户层（`T3_ASVOL` + `A3` 的四支柱联合回放，Gate 3）+ 独立 AI 线 `R_N2` 零重训复活检验（`N2_F` / `N2_ZF`）

阶段十二-A**不下载任何新数据、零 GPU 重训**（只读本地 `data/panel/`、`data/spot_panel/`、`data/metrics_panel/` 与已落盘的样本外预测；全部在 CPU 上），零搜参。样本外窗口 2023-12-01 ~ 2026-11-30 仍是 P0-05 的**「历史研究对照窗」**：单场汇总与对比汇总的抬头都注明，结论只是研究对照、不构成验收。

- **任务一 · 联合统一账户层**（`src/joint/`，仓库里唯一可以同时调用 `src/portfolio/` 与 `src/indep_ai/` 的包）：把 `T3_ASVOL`（CTA + Carry + OI_Rev，1.0× 原锁定配置）与独立 AI 线的 `A3`（复用本地样本外预测的 3 个集成组 g1 / g2 / g3）放进同一份现金与保证金池做四支柱逐小时联合回放——共享 `2.2 × Futures_Equity` 永续名义硬约束（超限只等比缩减 AI 当次新开 / 加仓，平仓 / 减仓与 Carry 永不拦截）、四腿保守独立计费、30% 保证金警戒只减半 Carry、`s_vol_ai` 读 AI 腿自身归因日收益。`Q0`（`ai.enabled: false`）是零回归闸门，必须与 `T3_ASVOL` 逐小时逐位一致；`Q1`（AI 腿 0.60×）与 `Q2`（1.00×）各跑 5 档成本 × 3 个集成组，正式检验 Gate 3（0.08% 基准档净夏普 ≥ 1.50 且日线最大回撤 ≤ 20%，按跨集成组中位数判定）。
- **任务二 · `R_N2` 零重训复活检验**：复用 `outputs/p10_ai_r_n2_tcn100k` 的样本外预测（`--reuse-preds`，六段签名校验），`N2_F` 只开 8 bps 资金费过滤，`N2_ZF` 另开新增的默认关闭开关 `trading.signal_mode: cs_zscore`（同一决策时点的币池有效预测做横截面 Z-score；开仓 / 反手门槛 `entry_thresh: 1.0`、平仓门槛 `exit_thresh: 0.25`）。按既有 7 项 AI 有效基线独立评分，并输出与 `A3` / `T3_ASVOL` 的日收益相关系数矩阵。
- **只读压力重放与配对检验**（窗口只来自命令行与已公布的阶段十一审计，不写进任何配置；不改正式账本、不进入任何计分）：`--ai-flat-window 起日/止日`（AI 腿强制空仓）、`T3_ASVOL` 自身前 2 大 OI 事件的屏蔽、两者同时；`Q1 − T3_ASVOL`、`Q2 − T3_ASVOL` 的 10 天循环区块重采样。
- 架构边界：五个既有分支与 `src/portfolio/` 都不得反向导入 `src/joint/`（AST 测试双向锁定，`tests/test_phase9_indep_ai.py` 的 `FIVE_BRANCH_RULES` 不变）。每场正式实验只跑一次；全部常数取自规格书。

```bash
# 冒烟（合成面板，无需本地数据，只写 outputs/；AI 线需要 uv sync --extra indep_ai）
uv run python scripts/run_phase12a_quad.py --smoke-test
uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p12a_ai_n2_zscore_fund.yaml

# 正式（严格按顺序，每步只跑一次；耗时为本机实测）
uv run python scripts/run_phase12a_quad.py --config configs/joint/p12a_quad_q0_rule_only.yaml --run-id p12a_quad_q0_rule_only   # Q0 零回归自检，约 3 分钟
uv run python scripts/run_phase12a_quad.py --config configs/joint/p12a_quad_q1_ai06.yaml --run-id p12a_quad_q1_ai06 --ai-flat-window 2026-08-19/2026-08-22   # Q1（AI 腿 0.60×），约 6.5 分钟
uv run python scripts/run_phase12a_quad.py --config configs/joint/p12a_quad_q2_ai10.yaml --run-id p12a_quad_q2_ai10 --ai-flat-window 2026-08-19/2026-08-22   # Q2（AI 腿 1.00×），约 6.7 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p12a_ai_n2_fund.yaml --reuse-preds outputs/p10_ai_r_n2_tcn100k --flat-window-replay 2026-08-19/2026-08-22   # N2_F（零重训），约 2 分钟
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p12a_ai_n2_zscore_fund.yaml --reuse-preds outputs/p10_ai_r_n2_tcn100k --flat-window-replay 2026-08-19/2026-08-22   # N2_ZF（零重训），约 1.5 分钟

# 横向对比：只读入库汇总与本地明细，不重跑、不调参
uv run python scripts/compare_phase12a.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/joint/<run_id>/`（`Q0` / `Q1` / `Q2`）与 `reports/indep_ai/<run_id>/`（`N2_F` / `N2_ZF`），对比写入 `reports/joint/phase12a_quad_and_tcn/comparison.md` / `.json`，都随代码入库；明细（逐小时账本、成交）在 `outputs/<run_id>/`，不入库。
- 结果（只是历史研究对照窗上的研究对照）：`Q0` 与 `T3_ASVOL` 逐小时逐位一致（最大偏差 0.00e+00）。`Q1`（AI 腿 0.60×）净夏普 1.55 [1.33, 1.77]、净年化 24.51%、日线最大回撤 -11.25%；`Q2`（1.00×）1.65 [1.39, 1.70]、28.69%、-10.07%——Gate 3 按跨集成组中位数通过，但集成组 g1 两场都不过、相对 `T3_ASVOL` 的 90% 配对区块重采样区间（+0.29 [-0.20, +0.75] / +0.39 [-0.40, +1.06]）都含 0；同时屏蔽 AI 腿最强的 4 天与 `T3_ASVOL` 前 2 大 OI 事件后净夏普 1.24 [1.00, 1.48] / 1.36 [1.09, 1.39]。挂上 AI 腿后全程最低期货保证金率跌破 30%（29.48% / 29.62%，`T3_ASVOL` 是 42.77%）。TCN 侧：`N2_F` / `N2_ZF` 的净夏普 0.19 / 0.17（`R_N2` 0.26），7 项基线各 6 / 7——零重训复活不成立；`cs_zscore` 把盯市名义杠杆最高从 0.77 抬到 1.19，但月均单边换手翻到约 3.2 倍、费用吞掉了收益。数字、通读时才修掉的问题与等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。

## Phase 12-B：数据适配器 + 实盘风控补丁与延迟压测 + 终极历史盲测（`B_T3` / `B_A3` / `B_Q1` / `B_Q1G` / `B_Q2G`）

阶段十二-B 不训练新的模型架构、不用 GPU（`B_A3` 的 9 个种子是 LightGBM，在 CPU 上约 1.7 分钟），零搜参。样本外 `2023-12 ~ 2026-11` 上的实验块 1 与修订 3 仍是 P0-05 的**「历史研究对照窗」**，结论只是研究对照、不构成验收；**盲测窗**（主计分窗 `2021-02-01 ~ 2022-10-31`，回放到 `2022-11-30`，最后一段只供 FTX 补充观察）是事前锁定、从未检视、从未调参的早期历史数据。实验块 3（`2026-12-01` 起的前向观测）按修订 5 未执行，`2026-12-01` 起的数据封存。

- **数据适配器**（`src/joint/data_ext_adapter.py`，全仓库唯一允许导入 `src.data_ext` 的模块）：把 `data_ext/` 只读转换成三套 1H 面板（永续、现货、metrics）。剔除退市僵尸行只看每一行自己的 `volume > 0`（不用任何事后信息做事前截断；被剔除的行即缺线，由各引擎既有的 `stale_hours` 保护处理），资金费按每条结算自身的 `calc_time` 挂小时，同名复用断层（现货跨 >= 24 小时缺口后价格向上跳变 > 5 倍）在缺口之前改名为 `<BASE>_OLD`；与现有 `data/panel` 的重叠窗核验 OHLCV / `mark_close` / 资金费逐列零偏差后才放行。不改写 `data/` 下的任何面板。
- **两个默认关闭的开关**（`src/joint/quad_pillar.py`、`quad_pipeline.py`）：`margin_guard_mode: all_perp_deleverage`（盘后全账户 `Perp_Gross / Futures_Equity > 2.5×` 或保证金率 < 30% 时，下一小时开盘把四条永续腿按同一系数等比减到 2.0× 以内，全部按紧急 Taker 费率计费，取代原先只减半 Carry 的动作）与 `execution_delay_hours: 1`（AI 腿排队指令最早在「决策时刻 + 1 小时」的 1H open 成交的只读压测）。全关时走阶段十二-A 原代码路径。
- **旧窗数据修订敏感性（修订 3）**：只改输入、不改任何参数——原版 / 仅补入 723 个仅 REST 才有的非零资金费结算小时 / 仅把 36,812 行被 Binance 重写的 metrics 换成 data_ext 的取值并另加 569 行 / 两者叠加，四个变体各跑 `Q1` 与 `Q2` 一遍（AI 腿复用已入库的 A3 预测）。
- **盲测流水线**（`src/joint/p12b_pipeline.py`、`compare_p12b.py`；事前登记 `configs/joint/p12b_blind_registry.yaml`）：预检只盘点逐月的币池人数、现货匹配与 AI 逐折样本数（**不看任何盈亏**），按登记的门槛定出可执行起点与主计分窗并写成预检锁；之后训练一次、五个候选各回放一次，预检之后登记 / 配置 / 面板有任何一字节改动或候选已经跑过即报错。判决只用 0.08% 基准档、主计分窗与事前锁死的门槛，三个四支柱候选各判各的、阶段判决以主候选 `B_Q1` 为准。
- 架构边界不变：五个策略分支与 `src/portfolio/` 仍然零导入 `src/data_ext` 与 `src/joint/`（AST 测试双向锁定）。

```bash
# 冒烟（合成行情，不读本地面板、不写 reports/；AI 线需要 uv sync --extra indep_ai）
uv run python scripts/run_phase12b_blind.py --smoke-test
uv run python scripts/build_p12b_ext_panels.py --smoke-test

# 正式（严格按顺序；预检、训练与每个候选都只做一次，耗时为本机实测）
uv run python scripts/build_p12b_ext_panels.py                                               # data_ext → 面板 + 重叠窗核验 + 修订变体 + 适配器审计，约 3.4 分钟
uv run python scripts/run_phase12a_quad.py --config configs/joint/p12b_sens_q1_fund.yaml --run-id p12b_sens_q1_fund --no-stress   # 修订 3 的六个变体（fund / metrics / both × Q1 / Q2），各约 4 分钟
uv run python scripts/run_phase12a_quad.py --config configs/joint/p12b_quad_q1_vfix.yaml --run-id p12b_quad_q1_vfix --no-stress   # 实验块 1：Q1_VFIX，约 4 分钟；Q1_GUARD / Q2_GUARD 同理
uv run python scripts/run_phase12a_quad.py --config configs/joint/p12b_quad_q1_lag1h.yaml --run-id p12b_quad_q1_lag1h --no-stress --base-only   # Q1_LAG1H（只跑基准档），约 2.6 分钟；Q2_LAG1H 同理
uv run python scripts/run_phase12b_blind.py preflight                                         # 盲测预检：只看人数、不看盈亏，写预检锁（已有锁即拒绝）
uv run python scripts/run_phase12b_blind.py train                                             # B_A3 的 9 个种子只训练一次，约 1.7 分钟
uv run python scripts/run_phase12b_blind.py replay all                                        # 五个候选各回放一次，合计约 5 分钟

# 横向对比：只读入库汇总、预检锁与本地账本，不重跑、不调参
uv run python scripts/compare_phase12b.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
```

- 运行汇总写入 `reports/joint/<run_id>/`（修订 3、实验块 1 与四个联合层盲测候选）、`reports/indep_ai/<run_id>/`（`B_A3` 的训练运行与集成运行），适配器审计、盲测预检与锁、对比与判决写入 `reports/joint/phase12b_blind_and_risk/`，都随代码入库；明细（逐小时账本、成交、样本外预测）与导出的面板在 `outputs/`，不入库。
- 结果：修订 3 没有任何变体翻转 `Q1` / `Q2` 的 Gate 3 判定（`orig` 对已入库 12-A 汇总的最大偏差 0.00e+00）。实验块 1（历史研究对照窗）：`all_perp_deleverage` 把盘后 `Perp_Gross / Futures_Equity` 最高值从 3.40× / 3.39× 压到 2.70× / 2.61×、最低期货保证金率从 29.43% / 29.47% 抬到 37.07% / 38.38%，净夏普 1.55 → 1.58 / 1.65 → 1.61；延迟 1 小时成交没有让夏普变差（1.55 → 1.61 / 1.65 → 1.68）。**盲测阶段判决：Conditional Pass（条件通过）**（主候选 `B_Q1` 净夏普 1.04 [0.92, 1.06]，没有高于单跑 `B_T3` 的 1.09；`B_Q1G` 强通过 1.18 [0.94, 1.19]；`B_Q2G` 条件通过 0.87 [0.63, 1.02]；生存底线未触发，`B_A3` 净收益 +7.79%）。主计分窗里 2021 年 OI_Rev 的币池只有 BTC 一个成员，GUARD 在三个极端窗口里都没有触发。数字、通读时才修掉的问题与等待研发团队确认的口径见 [`PROGRESS.md`](PROGRESS.md)。
