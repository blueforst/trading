"""统一账户组合层（阶段五，研发团队批准）。

把分支一（``src/cta/``）与期现套利支柱（``src/carry/``）放进同一个现金与保证金池里逐小时联合回放
（:mod:`src.portfolio.dual_pillar`），并做阶段五的横向对比（:mod:`src.portfolio.compare_p5`）。
本层可以调用 ``src.cta`` 与 ``src.carry``，但不得导入 ``src.meta_ai``（由 AST 静态测试锁定）。
"""
