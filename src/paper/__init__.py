"""【Q1_GUARD 只读前瞻模拟盘】阶段十三-B（docs/PHASE13B_PAPER_RUNNER_SPEC.md）。

``100%`` 只读、零私钥、零下单接口的前瞻模拟盘运行器：在 ``2026-12-01 00:00 UTC`` 起的真实前瞻行情上追踪总冠军 ``Q1_GUARD``
（CTA + Carry + OI_Rev + AI 四支柱统一账户），并并行维护「Taker 基准 / 分批被动 Maker 模拟」两条影子账本。

模块
----
* :mod:`src.paper.market_feed`：预热对接（经联合层的只读适配器读 ``data_ext/``）、Binance 公开 REST 的前瞻增量同步、实时 ``bookTicker``；
* :mod:`src.paper.model_freeze`：AI 线 ``A3`` 的 9 个 LightGBM 种子在 ``<= 2026-11-30 23:00 UTC`` 的历史上一次性训练并冻结，前瞻只做推理；
* :mod:`src.paper.shadow_ledger`：把一遍基准回放的成交整理成统一的订单流，再按「被动挂单优先、未穿透转 Taker」重放出 Maker 影子账本；
* :mod:`src.paper.reporter`：逐小时哈希链日志 ``ledger.jsonl`` 与入库汇总 ``q1_guard_status.md`` / ``q1_guard_catchup_summary.json``；
* :mod:`src.paper.runner`：编排与命令行步骤（入口脚本 ``scripts/run_paper_q1_guard.py``）。

边界
----
* 策略与风控常数全部来自 ``configs/joint/p12b_quad_q1_guard.yaml``（``T3_ASVOL`` 规则三腿 + ``A3`` AI 腿 + 全永续腿保证金警戒），
  本包不修改任何引擎；本包是 ``src/joint/`` 之上的应用层，任何既有分支、组合层与联合层都不得反向导入这里；
* 不导入 ``src.data_ext``（只经联合层的适配器读预热数据）；``2026-12-01`` 起的数据只在本包里、只以只读前瞻推理的方式被使用；
* 全部产物写 ``outputs/paper_q1_guard/``（不入库），入库的只有 ``reports/paper/`` 下的汇总。
"""
