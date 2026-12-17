"""【纯规则新支柱 · CS_BASIS】阶段十五-A 新建的第六个独立分支：永续截面资金费与期现基差相对价值
（docs/PHASE15A_CS_BASIS_SPEC.md；任务书 docs/TASK_BRIEF_PHASE15.md Step 1）。

分支隔离：本包只依赖共享底座（``src/config.py``、``src/data/``、``src/judge/``），**绝不导入** ``src/cta/``、``src/carry/``、
``src/oi_rev/``、``src/meta_ai/``、``src/indep_ai/``、``src/portfolio/``、``src/joint/``、``src/data_ext``（经
``tests/test_phase15a_basis_ls.py`` 的 AST 静态测试锁定）。全部常数只来自锁定配置 ``configs/basis_ls/*.yaml``，零机器学习训练、
零搜参；每组正式实验只跑一次。

模块
----
* :mod:`src.basis_ls.universe`：稠密面板数组、扩展面板的溢价列与每月初严格因果刷新的成熟 Top-20 永续池（与 ``P13_BASE`` 逐项一致）；
* :mod:`src.basis_ls.signals`：资金费 / 期现基差两个横截面因子（只用已闭合窗口 ``[t − 168h, t − 1h]``）、单时间戳 Winsorize + Z-score、
  等权复合与 20 日已实现波动；
* :mod:`src.basis_ls.backtester`：滞后死区状态机 + 净敞口上限 → 组合波动缩放 → 总杠杆上限的逐小时净仓位账本；
* :mod:`src.basis_ls.pipeline` / :mod:`src.basis_ls.report`：端到端流水线、汇总渲染与落盘；
* :mod:`src.basis_ls.compare`：只读入库汇总与本地明细的横向对比与准入门槛判定（本包唯一出现其他分支 ``reports/`` / ``outputs/`` 路径的模块）。
"""

__all__ = ["backtester", "compare", "pipeline", "report", "signals", "universe"]
