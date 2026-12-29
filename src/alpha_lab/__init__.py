"""【Alpha Lab · 阶段 31A】隔离研究包：AI 收益来源归因、遗漏信息残差审计与四类独立新盈利机制。

本包只依赖共享底座（``src.config`` / ``src.data`` / ``src.judge``）、标准库与 ``numpy`` / ``polars`` / ``pyyaml``；
绝不导入 ``src.data_ext`` / ``src.paper`` / 任何策略分支（``pillars_*.py`` 不导入 ``src.indep_ai``）。
"""
from __future__ import annotations

from . import attribution, compare_p31a, pillars_engine, pillars_strategies, residuals

__all__ = ["attribution", "compare_p31a", "pillars_engine", "pillars_strategies", "residuals"]
