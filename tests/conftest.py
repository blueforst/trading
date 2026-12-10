"""pytest 公共夹具。仓库根目录已通过 pyproject 的 ``pythonpath`` 加入 ``sys.path``。"""
from __future__ import annotations

import pytest

from src.data.synthetic import make_synthetic_panel


@pytest.fixture(scope="session")
def small_panel():
    """约 30 个合约 × 100 天的合成 1H 面板（会话级复用）。"""
    return make_synthetic_panel(n_symbols=30, n_hours=24 * 100, seed=1)
