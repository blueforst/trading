"""【支柱 C · OI 爆仓出清与拥挤反转】币本位持仓量骤降后的均值回归与拥挤过热回调（docs/PHASE6_TRI_PILLAR_SPEC.md 第 3 节）。

本模块是独立分支，只依赖共享底座（``src.config`` / ``src.data`` / ``src.judge``），**不得导入** ``src.cta`` / ``src.carry`` /
``src.meta_ai`` / ``src.portfolio``；统一账户组合层（``src/portfolio/``）可以调用这里。

* :mod:`src.oi_rev.metrics_data`：Binance Vision 永续 5 分钟 metrics 归档的下载、去重、严格因果的 1H 聚合与体检；
* :mod:`src.oi_rev.universe`：每月初严格因果刷新的 Top 20 成熟币池（含 metrics 质量门槛）；
* :mod:`src.oi_rev.signals`：4H 聚合与特征（价格乖离、币本位 OI 变化率、资金费率分位、主动买卖失衡、企稳形态）；
* :mod:`src.oi_rev.backtester`：逐小时事件驱动引擎（均值回归止盈、72h 时间止损、2.5×ATR 硬止损、冷静期、s_vol 缩放）；
* :mod:`src.oi_rev.pipeline`：端到端编排与报告（脚本入口 ``scripts/run_phase6_oirev.py``）。
"""
