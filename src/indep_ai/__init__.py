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
"""

__all__ = ["backtester", "compare_p9", "dataset", "grid_5m", "models_mlp", "models_tcn", "models_tcn_dual", "models_tree", "pipeline", "report", "universe"]
