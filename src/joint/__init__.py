"""【联合统一账户层 · 阶段十二-A】把现役最优纯规则 ``T3_ASVOL``（CTA + Carry + OI_Rev）与独立 AI 线的 ``A3`` 放进同一份现金与
保证金池做四支柱逐小时联合回放（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 1 节；任务书 docs/TASK_BRIEF_PHASE12A.md）。

本包是仓库里**唯一**可以同时调用 ``src/portfolio/``（规则三支柱的账户、引擎与编排）与 ``src/indep_ai/``（AI 线的交易状态机与
预测复用校验）的顶层包。架构边界（``tests/test_phase12a_quad_and_tcn.py`` 的 AST 静态测试双向锁定）：

* 本包只依赖共享底座、``src/portfolio/``、``src/cta/``、``src/carry/``、``src/oi_rev/`` 与 ``src/indep_ai/``，不碰预留的第四分支（AI Meta-Labeling）；
* 五个既有分支与 ``src/portfolio/`` 都**不得反向导入** ``src/joint/``；``tests/test_phase9_indep_ai.py`` 的
  ``FIVE_BRANCH_RULES`` 保持原样通过；
* ``ai.enabled: false`` 时本包的账户与 ``T3_ASVOL`` 逐小时逐位相同；全部新增开关默认关闭，零新下载、零 GPU 重训。

模块
----
* :mod:`src.joint.quad_pillar`：四支柱统一账户（三支柱账户的子类 + 第 4 条 AI 腿）、``2.2 × Futures_Equity`` 永续名义硬约束
  与四腿归因；
* :mod:`src.joint.quad_pipeline`：端到端编排（复用 ``A3`` 的本地样本外预测 → 5 档成本 × 3 个集成组 → 双冲击压力重放 → 汇总落盘）；
* :mod:`src.joint.report`：单场汇总的小节与 Markdown（含「历史研究对照窗」的抬头标注）；
* :mod:`src.joint.compare_p12a`：只读入库汇总的横向对比（Gate 3 裁决、配对区块重采样、四腿归因、压力表、与 ``N2_F / N2_ZF`` 的相关性）。
"""

__all__ = ["compare_p12a", "quad_pillar", "quad_pipeline", "report"]
