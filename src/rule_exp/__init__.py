"""【纯规则新支柱快筛 · RULE_EXP】阶段十九-R 新建的独立研究包：四条纯规则候选机制的事前锁定、零调参快筛
（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md；脚本入口 ``scripts/run_phase19r_rule_screen.py``）。

四场候选
--------
* ``r19_smart_ls``（R1）：大户 / 全市场多空比背离 ``div = ln(top_ls_pos_ratio) − ln(all_ls_acc_ratio)`` 的 180 柱 4H 因果滚动
  Z-score，``oi_chg_24h > 0`` 才允许开仓，每日 UTC 00 决策的滞后死区状态机 + 逆波动定仓；
* ``r19_resid_mom``（R2）：日收益对 BTC 的 30 日因果滚动 OLS 残差动量（7 日 / 14 日波动率调整等权复合），截面去均值后
  上 / 下四分位开仓、过中位数平仓；
* ``r19_squeeze_flat`` / ``r19_squeeze_pyr``（R3）：低波压缩 + 20 柱唐奇安突破 + ``oi_chg_24h > 0`` 的 ATR 止损突破
  （后者另加保本倒金字塔滚仓）。

分支隔离：本包只依赖共享底座（``src/config.py``、``src/data/``、``src/judge/``），**绝不导入**其他任何策略分支、组合层、联合层与
数据扩展底座（``tests/test_phase19r_rule_screen.py`` 的 AST 静态测试锁定）。行情与 5m metrics 的小时聚合只读已落盘的开发验证面板
``outputs/p13a_dev_panels/{panel,aux_panel}``，零新下载；全部常数只来自 ``configs/rule_exp/*.yaml``，每场只跑一次、零调参。

模块
----
* :mod:`src.rule_exp.world`：稠密面板数组、扩展面板的小时数组与每月初严格因果刷新的成熟币池；
* :mod:`src.rule_exp.signals`：三条机制的严格因果信号表（只用决策时点之前已闭合的数据）；
* :mod:`src.rule_exp.engine`：逐小时净仓位账本（目标状态机族与 ATR 止损突破族共用一套撮合 / 资金费 / 盯市规则）；
* :mod:`src.rule_exp.pipeline` / :mod:`src.rule_exp.report`：端到端流水线、汇总渲染与落盘；
* :mod:`src.rule_exp.compare`：四场的横向对比、六项准入门槛与配对 Bootstrap（本包唯一出现其他分支 ``reports/`` / ``outputs/`` 路径的模块）。
"""

__all__ = ["compare", "engine", "pipeline", "report", "signals", "world"]
