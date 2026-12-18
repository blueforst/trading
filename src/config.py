"""配置加载与通用取值工具。

所有脚本只读 ``configs/*.yaml``，代码中不硬编码绝对路径或密钥。共享数据底座（面板 / 宏观）的配置是
``configs/base.yaml``，各策略分支的配置在 ``configs/<branch>/``。
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
UTC = timezone.utc
# Phase 13 起的两道时间封存红线（AGENTS.md 第 6 节；docs/PHASE13_AGENTS_PATCH.md）。常量只在这里定义一次，
# 各入口在数据入口处显式传入并断言 max(timestamp) < sealed_from；违反时直接 raise ValueError。
DEV_SEALED_FROM = datetime(2026, 6, 1, tzinfo=UTC)  # 开发与内部验证池的右端之外：2026-06-01 起是新模型的封存盲测集
FORWARD_SEALED_FROM = datetime(2026, 12, 1, tzinfo=UTC)  # 实盘前瞻封存区：只允许已冻结冠军策略的只读前瞻模拟盘读取


def sealed_end(end: datetime | date | None, sealed_from: datetime, name: str = "end") -> datetime:
    """读取右端 ``end`` 换算成 UTC 整点时刻，并断言它严格早于封存起点；越过即 ``ValueError``。

    ``datetime`` 是 ``date`` 的子类，所以先判 ``datetime``：带时分的时间戳原样使用，只给日期时取当天 23:00（含）。
    """
    if end is None:
        raise ValueError(f"{name} 未给出：Phase 13+ 的读取必须显式给出右端，不能无界读取")
    value = end.replace(tzinfo=UTC) if isinstance(end, datetime) and end.tzinfo is None else end
    value = value.astimezone(UTC) if isinstance(value, datetime) else datetime(value.year, value.month, value.day, 23, tzinfo=UTC)
    if value >= sealed_from:
        raise ValueError(
            f"{name} = {value.isoformat()} 越过封存起点 {sealed_from.isoformat()}：此后的数据已封存，不读取（AGENTS.md 第 6 节）"
        )
    return value


def assert_sealed(frame: Any, sealed_from: datetime, name: str, *, column: str = "timestamp") -> None:
    """断言 ``frame``（Polars DataFrame）的 ``max(column)`` 严格早于 ``sealed_from``；越过即 ``ValueError``。

    空表没有任何行可以越界，原样放行（空面板由下游各自报错）。导出面板与读取到的 DataFrame 都要过这一道。
    """
    import polars as pl

    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} 应是 Polars DataFrame，得到 {type(frame).__name__}")
    if frame.height == 0:
        return
    latest = frame[column].max()
    if latest is None:
        return
    latest = latest.replace(tzinfo=UTC) if latest.tzinfo is None else latest.astimezone(UTC)
    if latest >= sealed_from:
        raise ValueError(
            f"{name} 读到了封存起点之后的数据：max({column}) = {latest.isoformat()} >= {sealed_from.isoformat()}（AGENTS.md 第 6 节）"
        )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置为 dict。相对路径依次按“当前工作目录 → 仓库根目录”解析。"""
    if path is None:
        config_path = DEFAULT_CONFIG_PATH
    else:
        candidate = Path(path)
        if candidate.is_absolute():
            config_path = candidate
        else:
            config_path = (Path.cwd() / candidate).resolve()
            if not config_path.exists():
                config_path = (REPO_ROOT / candidate).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件顶层必须是映射: {config_path}")
    return cfg


def resolve_path(p: str | Path) -> Path:
    """把配置里的相对路径解析为相对仓库根目录的绝对路径。"""
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def repo_path_text(p: str | Path) -> str:
    """路径的落盘文本：仓库根目录内的路径记 POSIX 风格的相对路径（与检出位置无关，:func:`resolve_path` 的逆运算），
    仓库之外的原样记绝对路径。

    自阶段十七-ENG 起只用于**新运行**写配置快照（``config_snapshot.yaml`` 的 ``resolved`` 段）与运行汇总里的来源登记：
    已入库的历史快照不改写，它们的绝对路径由测试侧的复现断言归一化后比对。"""
    path = Path(p)
    if not path.is_absolute():
        return str(path)
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def parse_utc(value: Any, *, default: datetime | None = None) -> datetime | None:
    """把 YAML 里的日期 / 日期时间 / ISO 字符串解析为 UTC 的 aware datetime（naive 值按 UTC 处理）。"""
    if value is None:
        return default
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        dt = datetime.fromisoformat(text)
    else:
        raise TypeError(f"无法解析时间为 UTC datetime: {value!r}")
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def get_section(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """按点号路径读取嵌套配置段，缺段时返回 default。"""
    node: Any = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node
