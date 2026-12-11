"""【支柱 B · 期现资金费率套利（Carry）】现货多头 + 1× 永续空头的 Delta 中性套利（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 1、3 节）。

本模块是独立分支，只依赖共享底座（``src.config`` / ``src.data`` / ``src.judge``），**不得导入** ``src.cta`` / ``src.meta_ai`` /
``src.portfolio``；统一账户组合层（``src/portfolio/``）可以调用这里。

* :mod:`src.carry.spot_data`：现货 1H 面板的候选发现、下载、构建与体检；
* :mod:`src.carry.universe`：每月初严格因果刷新的 Top 15 套利池；
* :mod:`src.carry.signals`：逐小时的 7 天 / 3 天年化资金费率与期现基差；
* :mod:`src.carry.backtester`：Delta 中性套利引擎（1:1 币数对冲、现货全额现金扣减、四腿计费、资金费结算、保证金警戒减半）；
* :mod:`src.carry.pipeline`：端到端编排与报告（脚本入口 ``scripts/run_phase5_carry.py``）。
"""
