"""【独立 AI 线】阶段九的第五个独立分支：完全独立于纯规则线的成本感知 AI 主线
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md Part B）。

分支隔离：本包只依赖共享底座（``src/config.py``、``src/data/``、``src/judge/``），**绝不导入** ``src/cta/``、
``src/carry/``、``src/oi_rev/``、``src/meta_ai/``、``src/portfolio/``（经 ``tests/test_phase9_indep_ai.py`` 的 AST
静态测试锁定）。模型与回测代码不读取任何规则分支的信号、成交或仓位文件；只有横向对比模块 ``compare_p9``
会读取各分支**已入库的汇总文件**来出对照表。

模块
----
* :mod:`src.indep_ai.universe`：稠密面板数组与每月初严格因果刷新的成熟 Top-20 币池；
* :mod:`src.indep_ai.dataset`：4H 决策时钟、168h 因果特征（6 通道序列 + 28 维表格）、24H 含资金费标签、12 折 Purged 切分与样本盘点；
* :mod:`src.indep_ai.models_tree` / :mod:`src.indep_ai.models_tcn`：B1 / B2 / B3 与 N1 / N2 / N3（重依赖惰性导入）；
* :mod:`src.indep_ai.backtester`：成本感知滞后死区交易映射与逐小时净仓位账本；
* :mod:`src.indep_ai.report` / :mod:`src.indep_ai.pipeline`：报告渲染与端到端流水线；
* :mod:`src.indep_ai.compare_p9`：只读入库汇总的横向对比。
"""

__all__ = ["backtester", "compare_p9", "dataset", "models_tcn", "models_tree", "pipeline", "report", "universe"]
