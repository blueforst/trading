"""落盘小工具：原子写（先写临时文件再改名，磁盘上只会出现完整文件）与限线程的 DuckDB 连接。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import polars as pl


def write_parquet_atomic(frame: pl.DataFrame, path: Path, *, compression: str = "zstd") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.write_parquet(tmp, compression=compression, statistics=True)
    os.replace(tmp, path)
    return path


def write_bytes_atomic(blob: bytes, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    return path


def write_json_atomic(payload: Any, path: Path) -> Path:
    text = json.dumps(payload, ensure_ascii=False, indent=1, default=_json_default)
    return write_bytes_atomic(text.encode("utf-8"), path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, tuple)):
        return list(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (int, float)) and hasattr(value, "item"):
        return value.item()
    return str(value)


def connect(threads: int) -> Any:
    """DuckDB 连接：会话时区固定为 UTC（带 UTC 标记的 TIMESTAMP 在本机时区下会偏移），线程数受限。"""
    import duckdb

    con = duckdb.connect(config={"threads": max(1, int(threads))})
    con.execute("SET TimeZone = 'UTC'")
    return con


def dir_size_bytes(path: Path) -> int:
    """目录下全部文件的大小合计（字节）；目录不存在时为 0。"""
    total = 0
    if not path.exists():
        return 0
    with os.scandir(path) as entries:
        stack = list(entries)
    while stack:
        entry = stack.pop()
        try:
            if entry.is_dir(follow_symlinks=False):
                with os.scandir(entry.path) as children:
                    stack.extend(children)
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


def count_files(path: Path, suffix: str | None = None) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file() and (suffix is None or item.name.endswith(suffix)))
