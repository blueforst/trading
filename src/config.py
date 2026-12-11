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
