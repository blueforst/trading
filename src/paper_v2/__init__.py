"""【离线千 U 实盘级只读模拟盘 v2 · 阶段三十四 Track 3】独立隔离包 ``src/paper_v2/``（docs/PHASE34_REGISTER.md 口径 K34-6）。

完全新建、与阶段十三-B 的 ``src/paper/`` 零共享代码：零改动 ``src/paper/``、零读写 ``outputs/paper_*`` 与 ``reports/paper/``、零外网请求。
本包只做**离线**双影子离散执行（账本 A = ``0.08%`` Taker 逐币离散；账本 B = ``0.02%`` VIP0 ``bar_touch_fallback`` 触价回退 Maker 逐币离散）、
模型族无关的冻结契约（``lgbm`` / ``mlp_multitask`` / ``blend``）与 Schema v2 哈希链账本；可以导入 ``src/indep_ai/`` 的纯函数与冻结契约
（``exchange_filters`` / ``backtester`` / ``dataset`` / ``models_*`` / ``blend``），不导入 ``src/paper/``。

模块
----
* :mod:`src.paper_v2.config_v2`：严格白名单配置解析 + 不可变 ``config_snapshot.yaml`` 及其 SHA-256（``legs_enabled`` 由 ``carry.enabled`` 推导）；
* :mod:`src.paper_v2.freeze_v2`：``schema_version: 2`` 的冻结契约（逐成员模型哈希 / 特征列 / 输入宽度 / ``max(train_ts) < sealed_from`` 硬断言；
  同目录拒绝覆写；:func:`load_frozen_v2` 核验全部哈希与特征列契约，不符即 fail-closed）；
* :mod:`src.paper_v2.shadow_ledger_v2`：动态腿集合的统一订单流 + 逐币 ``(min_notional, qty_step)`` 离散成交裁决 + 双影子账本 + 逐小时会计恒等式；
* :mod:`src.paper_v2.reporter_v2`：Schema v2 逐小时哈希链 ``ledger_v2.jsonl``（防篡改、只追加、重算变短即拒）与 ``status_v2.{json,md}`` 同源渲染；
* :mod:`src.paper_v2.runner_v2`：``freeze_v2 → replay → ledger_v2.jsonl → --replay-booked → --verify-chain`` 的离线闭环（入口 ``scripts/run_paper_v2.py``）。
* :mod:`src.paper_v2.safety`：安全边界的唯一登记处（AST 导入 / 正则记号 / 只读行情路径白名单三项全文件扫描；测试硬锁与交付门禁
  ``compare_p34`` 的 ``K_PAPER_V2_34`` ① 都只调用它，登记解释 6.3）。
"""
from __future__ import annotations

__all__ = ["config_v2", "freeze_v2", "reporter_v2", "runner_v2", "safety", "shadow_ledger_v2"]
