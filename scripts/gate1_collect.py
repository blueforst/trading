"""Gate 1 记录器的收集探针（``scripts/compare_phase22.py --record-tests`` 专用，只随 ``-p`` 显式加载）。

把一次 ``--collect-only`` 采到的**全部**测试 ID 连同各自的标记写进 ``--gate1-collect-dump=<json>``：应收清单与非历史子集出自同一次可信的
收集，不必再按 ``-m`` 各采一遍。记账挂在 ``pytest_itemcollected`` 上——它先于核心的按标记反选（``-m``）与各 conftest 的
``pytest_collection_modifyitems`` 执行，看到的是反选之前的完整清单；另在最后一个 ``pytest_collection_modifyitems``（``trylast``）里记下
全部钩子跑完之后还留在清单里的 ID——两者之差就是收集阶段被 conftest / 插件反选或删掉的那部分。
模块只有 pytest 一个依赖，不导入仓库里的任何东西。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

_ITEMS: list[dict[str, Any]] = []
_SURVIVED: list[str] = []


def pytest_addoption(parser: Any) -> None:
    parser.addoption("--gate1-collect-dump", action="store", default=None, help="把这次收集到的全部测试 ID 与标记写成 JSON（Gate 1 记录器专用）")


def pytest_itemcollected(item: Any) -> None:
    _ITEMS.append({"id": item.nodeid, "markers": sorted({marker.name for marker in item.iter_markers()})})


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[Any]) -> None:
    _SURVIVED.extend(item.nodeid for item in items)


def pytest_sessionfinish(session: Any) -> None:
    target = session.config.getoption("gate1_collect_dump")
    if target:
        Path(target).write_text(json.dumps({"items": _ITEMS, "survived": _SURVIVED}, ensure_ascii=False), encoding="utf-8")
