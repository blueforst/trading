"""【独立 AI 线】阶段九建立的第五个独立分支：完全独立于纯规则线的成本感知 AI 主线
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md Part B；阶段十 Round 1.5 的交易映射修复与横截面残差标签对照见
docs/PHASE10_AI_R15_SPEC.md）。

分支隔离：本包只依赖共享底座（``src/config.py``、``src/data/``、``src/judge/``），**绝不导入** ``src/cta/``、
``src/carry/``、``src/oi_rev/``、``src/meta_ai/``、``src/portfolio/``（经 ``tests/test_phase9_indep_ai.py`` 的 AST
静态测试锁定）。模型与回测代码不读取任何规则分支的信号、成交或仓位文件；只有横向对比模块 ``compare_p9``
会读取各分支**已入库的汇总文件**来出对照表。

模块
----
* :mod:`src.indep_ai.universe`：稠密面板数组与每月初严格因果刷新的成熟 Top-20 币池；
* :mod:`src.indep_ai.dataset`：4H 决策时钟、168h 因果特征（6 通道序列 + 28 维表格）、24H 含资金费标签
  （``window.label_mode``：绝对收益或单时间戳横截面残差）、12 折 Purged 切分与样本盘点；
* :mod:`src.indep_ai.models_tree` / :mod:`src.indep_ai.models_tcn`：B1 / B2 / B3 与 N1 / N2 / N3（重依赖惰性导入）；
* :mod:`src.indep_ai.models_mlp`：阶段十四-G2 的 G2-S / G2-P 轻量单任务 / 多任务 MLP（``torch`` 惰性导入）；
* :mod:`src.indep_ai.grid_5m` / :mod:`src.indep_ai.models_tcn_dual`：阶段十五-B 第二批的严格 5 分钟时间网格（288 槽窗口与
  S0 / S1 / S2 三种分钟分支视图）与双分支因果 TCN（``torch`` 惰性导入）；
* :mod:`src.indep_ai.backtester`：成本感知滞后死区交易映射与逐小时净仓位账本（阶段十的 4 个映射开关默认关闭）；
* :mod:`src.indep_ai.report` / :mod:`src.indep_ai.pipeline`：报告渲染与端到端流水线（含 ``--reuse-preds`` 预测复用校验）；
* :mod:`src.indep_ai.compare_p9`：只读入库汇总的横向对比（阶段九与阶段十；阶段十的 ``build_p10_comparison`` 与阶段九
  的对比同住本模块，因为阶段九的隔离测试把本包的模块集合精确锁死，此后只在任务书点名新模型时新增模块）。
* :mod:`src.indep_ai.turnover`：阶段十六 Step 1 的换手归因引擎（带只读决策追踪的重放、与入库汇总及本地明细对账、成交拆腿与触发归因、
  精确口径的持仓段与不反手对照的配对统计）；
* :mod:`src.indep_ai.cost_aware`：阶段十六 Step 2 的交易成本感知训练（M0 骨架的多任务 MLP 在拟合段上按 20 个自然日的时间块逐块一步：
  监督项保留 4H 五头样本，交易项 = 每块经原始逐小时回测器精确回放得到的费用与含资金费损益，经事先登记的平滑代理把梯度只回传到
  决策驱动的成交数量上；账户状态逐块连续、梯度每块截断；样本外绩效只来自原始回测器的独立重放）；
* :mod:`src.indep_ai.compare_p16`：阶段十六的横向对比与报告（换手归因、交易成本感知训练；按研发团队约定，新阶段的对比逻辑新建独立模块，
  不再往 ``compare_p9`` 里追加）；
* :mod:`src.indep_ai.eval_common`：阶段十七-ENG 从 ``compare_p9`` 抽出的与具体阶段无关的公共底座（入库汇总读取与完整性校验、循环区块配对
  Bootstrap、G2 六项核心门槛的纯函数判定 ``g2_core_checks``、统计与跨组汇总、Markdown 表格工具）；受同一条双向 AST 隔离约束、不导入
  ``compare_p9``，后者把这里的名字全部显式 re-export；
* :mod:`src.indep_ai.compare_p17`：阶段十七-ENG 缩放后死区修复（``trading.deadband_post_scale``）的零重训验证报告。
* :mod:`src.indep_ai.order_review`：阶段十八 P0 的订单复核（``trading.order_risk_review``，默认关闭）——账户级约束之后检查最后一版有效订单：
  先压缩会加重违规的新增，再让可成交仓位做必要减仓（``risk_reduce``），冻结仓位不动；只有纯函数；
* :mod:`src.indep_ai.exposure_audit`：阶段十八 P0 的执行敞口历史审计与订单复核新基线的三路径对照（只读：四组固定预测在旧死区 / 缩放后死区 /
  缩放后死区 + 订单复核三条路径上带敞口追踪重放，逐条先对账再统计；合成世界可注入）。
* :mod:`src.indep_ai.decision_reward`：阶段十九 第 3 节的 24H 双路径增量价值奖励引擎（同一账户接受 / 拒绝一笔可选新腿的两条 24H 路径）；
* :mod:`src.indep_ai.train_schedule`：阶段十八 P1 的训练安排（三个开关默认关闭：主标签跨度 ``model.params.label_horizon_hours``、小批量的样本次序
  ``model.params.sample_order``、时间块的块序 ``model.params.cost_aware.shuffle_chunks``）；解析进 :class:`TrainSchedule`，不进 ``MlpParams`` /
  ``CostAwareParams`` 的锁定常数；只有纯函数。
* :mod:`src.indep_ai.compare_p18`：阶段十八 P1 的横向对比与实验报告（训练安排 / 主动调仓频率 / 预测跨度；首页四问、登记对照的配对 Bootstrap、
  原 G2 六项核心门槛的两套参照、防空仓清单与同风险对照、条件触发的 D 批）；只读入库汇总与本地明细，不重跑、不调参。
* :mod:`src.indep_ai.compare_p19`：阶段十九的横向对比与实验报告（P0 放行核对、P1-A / P1-B 登记对照的配对 Bootstrap、P2 增量拒单、
  G2 六项核心门槛两套参照）；只读入库汇总与 P0 重放，不重跑、不调参。
* :mod:`src.indep_ai.compare_p20`：阶段二十的横向对比与实验报告（`C2-fix` 降换手与压极差：Stage 1 零训练执行档帕累托、Stage 2 的
  `lambda_fee` × 执行档 3 × 2、训练侧梯度诊断、登记对照的配对 Bootstrap、G2 六项核心门槛两套参照、防空仓清单与稳健性复核）；
  只读 11 场入库汇总、Phase 19 的 P0 重放与本地明细，不重跑、不调参。
* :mod:`src.indep_ai.compare_p21`：阶段二十一的横向对比与实验报告（梯度平衡治本：降 `lambda_gross` 的四场训练 × 四场 `db06` 零重训交叉重放、
  梯度诊断对比表、16 组登记对照的配对 Bootstrap、G2 六项核心门槛两套参照 + 第七项观察门槛 `DSR(N_eff) ≥ 0.95`、6 相位下限与稳健性复核）；
  只读 8 场入库汇总、Phase 20 锚点、Phase 19 的 P0 重放、本地明细与 21 折开发池的入库汇总，不重跑、不调参。
* :mod:`src.indep_ai.compare_p22`：阶段二十二的横向对比与实验报告（千 U 永续合约执行与 AI 稳定性修复：首页四问——种子差异在哪一步被放大、
  统一账户分批执行扣费后改善了多少、1,000 U 实际有多少订单受阻、多时点奖励与选轮各自的增量；78 个格 + P1 三场入库运行的对照总览、主检验与
  诊断配对的 Bootstrap、受限对连续、G2 六项核心门槛两套参照 + 第七项观察门槛 + 6 相位下限、B / C / D 与 P1 的细节、逐折与稳健性复核）；
  只读 78 个格的入库汇总与配置快照、A 路径与 P1 的入库汇总、Phase 19 的 P0 重放、P0-A 的诊断汇总、本地明细与 21 折开发池的入库汇总，不重跑、不调参。
* :mod:`src.indep_ai.compare_p23`：阶段二十三的横向对比与实验报告（Batch 2 正交扩维、因果 Regime 缩放与异构预测融合：首页四问——因果 Regime 缩放是否
  有效及因果衰减、Batch 2 特征在 LGBM 与 MLP 上各自的增量与 `N_eff`、异构融合能否同时击穿夏普 / 极差 / 6 相位下限、哪些候选进复核名单；Track 0 的
  K6、Track 1 / 2 的登记对照配对 Bootstrap、G2 六项核心门槛两套参照 + 第七项观察门槛、零重训叠加与 1,000 U 受限格、训练诊断与稳健性复核）；
  只读九场入库运行、融合场、Track 0 / 1 / 2 的零重训格、参照、衰减审计与 21 折开发池的入库汇总，不重跑、不调参；入口 ``scripts/compare_phase23.py``。
* :mod:`src.indep_ai.cells`：阶段二十二全部格的运行库（格清单 ``docs/phase22_matrix.yaml`` 的定义、规则构造、零训练重放、受限成交统计与落盘；入口
  ``scripts/run_phase22_cells.py``）。
* :mod:`src.indep_ai.blend`：阶段二十三 Track 2 的异构预测级融合（两个源运行的同组预测在每个决策时点的截面上各做 Z-score 后 50 / 50 融合；
  纯单时间戳横截面算子、零可调常数；入口是 ``run_phase9_indep_ai.py --blend-preds DIR_A DIR_B``）；只有纯函数。
* :mod:`src.indep_ai.batch2_features`：阶段二十三的 Batch 2 开发特征面板只读加载（硬断言 ``max(timestamp) < DEV_SEALED_FROM``）、特征组
  拼接（``window.batch2_feature_groups``，默认关闭；列追加在样本表的 28 维之后，``dataset.py`` 零改动）与 Track 0 的因果 Regime 缩放序列
  （同一 UTC 小时历史上的严格因果滚动经验百分位）；另含 Pack P 机械 Pre-Check 用的只读统计（Spearman / Newey-West / 逐日截面秩相关）。
* :mod:`src.indep_ai.batch3_features`：阶段二十九 Track 4A 的 Batch 3 开发宏面板只读加载（硬断言 ``max(timestamp) < DEV_SEALED_FROM``）、
  ``b3_core`` 4 列特征组拼接与 ``R1_B3`` 因果 Regime 缩放序列（8 指标与 R0_DEF 同一算式）；面板由联合层数据适配器导出，本模块不导入下层任何模块。
* :mod:`src.indep_ai.execution`：阶段二十二 P0-B 的千 U 账户离散数量成交引擎（``trading.min_notional`` / ``qty_step`` / ``margin_rate`` 任一给出时接管
  回测器的「开盘成交」这一步：拆腿、步长取整、最小名义与 reduceOnly 豁免 / 不豁免敏感性格、保证金、成交之后复核；默认关闭 = 连续数量账本逐位不变）。
* :mod:`src.indep_ai.divergence`：阶段二十二 P0-A 的只读诊断（预测分歧怎样变成收益分歧：四条对象三个集成组的复算、分叉段与首次不同的环节、回测器只读钩子上的同一时点 2 × 2、逐折剔除与分叉实例）；零重训、不改任何交易。
* :mod:`src.indep_ai.dsr`：Deflated Sharpe Ratio（Bailey & López de Prado 2014）评估与 21 折开发池的只读试验统计——全部在非年化的日频夏普口径下
  （:func:`probabilistic_sharpe_ratio` 含偏度 / Pearson 峰度与 Mertens 标准误、:func:`expected_max_sharpe`、:func:`effective_num_trials`
  取日收益相关矩阵特征值的有效秩 ``N_eff = (Σλ)² / Σλ²``、:func:`deflated_sharpe_ratio`）；:func:`summarize_dev_trial_pool` 只读扫描入库汇总
  （每场先读 ``config_snapshot.yaml`` 认定 21 折开发窗，认定了才打开 ``summary.json``；Phase 9 ~ 12 的旧汇总一个字节都不打开），输出
  ``n_raw`` / ``n_eff`` / ``sr_var_daily`` 与纳入清单；:func:`build_dsr_audit` 是 Phase 9 ~ 22 的只读历史体检报告（入口
  ``scripts/audit_dsr_history.py``)。评估函数经 :mod:`src.indep_ai.eval_common` re-export。
* :mod:`src.indep_ai.capital_blend`：阶段二十四 Track 1A 的双腿资金级融合（两条腿各 50% 风险预算、各自独立的信号状态机读同一批冻结的组级预测，
  同一小时开盘做账户内净额抵消、只对净变动收手续费；n = 1 时与单账户回测逐字节相同；格落盘在 :mod:`src.indep_ai.cells`，入口
  ``scripts/run_phase24_cells.py``）。
* :mod:`src.indep_ai.models_cs_attn`：阶段二十四 Track 1B 的横截面注意力多任务网络 ``mlp_cs_attn``（同一决策时点的入池合约作为一个无序集合，
  1 层 pre-LN 多头自注意力 + 与 ``M0`` 相同的 5 个任务头，31,781 个可训练参数；``torch`` 只在构网与预测的函数里惰性导入）。
* :mod:`src.indep_ai.multi_horizon`：阶段二十八 Track 1 的零重训信号层大小周期结合（截面标准化加权融合与门控分数，纯函数）；
* :mod:`src.indep_ai.multiscale_features`：阶段二十八 Track 2 的 14 维跨尺度长周期特征（只读稠密面板 ``[t − 1440h, t − 1h]``，纯函数）；
* :mod:`src.indep_ai.models_multiscale`：阶段二十八 Track 3 的原生多尺度多头网络 ``mlp_multiscale``（Pre-LN 瓶颈残差主干 + 24 / 72 / 168H 三头 +
  ``head_24h`` / ``scale_gate`` 两种融合；``torch`` 只在构网与预测的函数里惰性导入）；
* :mod:`src.indep_ai.models_asym_ls`：阶段三十二 Track 2 的多空解耦 + 路径 / 终点双挤空头网络 ``mlp_asym_ls``（共享 28→96 → 多头 / 空头两个 96→48 分支，
  ŷ_dir = s_L − s_S，挤空头挂在空头分支隐表示上；路径 / 终点双挤空标签、非对称右尾主损失与零重训的 M3 / CTRL 因果门控；``torch`` 惰性导入）；
* :mod:`src.indep_ai.models_tcn_ca`：阶段三十二 Track 3 的成本感知滚动 4H 因果序列 TCN ``tcn_ca``（``table.seq`` [6, 168] 聚合成 [6, 42] 滚动因果 4H 柱、
  Conv1d(6, 24, 1) + 4 个因果扩张残差块 + 读出 5 头，零 28 维表格列；``torch`` 惰性导入）。
* :mod:`src.indep_ai.xsec_struct`：阶段三十四 Track 2 开关 A 的 8 维纯内生跨币 / 路径 / 基差结构特征（相对 BTC / ETH 的 168H Beta、
  残差与 4H 领涨差、24H 下影线与路径效率、24H 基差均值与 72H 基差 Z；与阶段三十一-A 残差扫描包的 ``residuals.py::build_probes`` 同式，列追加在样本表之后；纯函数）；
* :mod:`src.indep_ai.models_film_ctx`：阶段三十 Track 3 的体制内化 FiLM × 跨币种截面上下文 MLP ``mlp_film_ctx``（M0 骨架 + 全零初始化的截面
  上下文残差 ``cs_alpha[96]`` + FiLM ``Linear(5 → 128)``，恰 10,501 个参数；5 维市场上下文 ``c_t`` 只用同一决策时点的原始特征；
  ``torch`` 只在构网与预测的函数里惰性导入）。
"""

__all__ = ["backtester", "batch2_features", "batch3_features", "blend", "capital_blend", "cells", "compare_p16", "compare_p17", "compare_p18", "compare_p19", "compare_p20", "compare_p21",
           "compare_p22", "compare_p23", "compare_p9", "cost_aware", "cs_loss", "dataset", "decision_reward", "divergence", "dsr", "eval_common", "exchange_filters", "execution",
           "exposure_audit", "grid_5m", "models_asym_ls", "models_cs_attn", "models_film_ctx", "models_mlp", "models_multiscale", "models_tcn", "models_tcn_ca", "models_tcn_dual", "models_tree",
           "multi_horizon", "multiscale_features",
           "order_review", "pipeline",
           "reject_model",
           "report", "train_schedule", "turnover", "universe", "xsec_struct"]
