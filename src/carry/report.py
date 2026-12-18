"""【支柱 B · 报告渲染】终端表格与 Markdown 报告共用的小节模型（与分支一 ``src/cta/pipeline.py`` 的 ``Section`` 同构）。

分支隔离（``src/carry`` 不得导入 ``src/cta``），所以这里独立实现一份；统一账户组合层与阶段五横向对比
（``src/portfolio/``，允许导入 ``src/carry``）复用这里的渲染函数。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rich.console import Console
from rich.table import Table
from ..config import repo_path_text


@dataclass(frozen=True)
class Section:
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


def make_console() -> Console:
    """终端汇总用的输出对象：输出被重定向时按 220 列排版；终端编码不了的字符用 ``?`` 代替而不是抛异常。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    console = Console()
    if not console.is_terminal:
        console.width = 220
    return console


def fmt(value: Any, digits: int = 4, *, pct: bool = False, dash: str = "-") -> str:
    """数值 → 定宽文本；None / NaN / Inf 记作 ``dash``。"""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return dash
    return f"{value:.{digits}%}" if pct else f"{value:.{digits}f}"


def mult(value: Any, digits: int = 2) -> str:
    """倍数：``197.40x``。"""
    text = fmt(value, digits)
    return f"{text}x" if text != "-" else text


def cost_tag(cost: float) -> str:
    return f"{cost:.4%}"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def markdown_report(header: Sequence[str], sections: Sequence[Section]) -> str:
    parts = list(header)
    for section in sections:
        parts += ["", f"## {section.title}", ""]
        if section.note:
            parts += [section.note, ""]
        if section.rows:
            parts.append(md_table(section.header, section.rows))
    parts.append("")
    return "\n".join(parts)


def rich_tables(sections: Sequence[Section]) -> list[Table]:
    tables: list[Table] = []
    for section in sections:
        table = Table(title=section.title, box=None)
        for name in section.header:
            table.add_column(name, justify="right")
        if section.note:
            table.caption = section.note
        for row in section.rows:
            table.add_row(*row)
        tables.append(table)
    return tables


def finite(value: Any) -> float | None:
    """标量 → 有限浮点数；None / NaN / Inf 一律归为 None。"""
    return float(value) if value is not None and math.isfinite(value) else None


def jsonable(obj: Any) -> Any:
    """汇总字典 → 可直接 ``json.dumps`` 的结构（NaN / Inf 记 null，时间记 ISO 串，集合与 numpy 标量转内置类型）。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def yamlable(obj: Any) -> Any:
    """汇总字典 / 参数 → 可直接 ``yaml.safe_dump`` 的结构：路径记字符串，集合排序，NaN / Inf 记 null。"""
    if isinstance(obj, dict):
        return {str(k): yamlable(v) for k, v in obj.items()}
    if isinstance(obj, (frozenset, set)):
        return yamlable(sorted(obj, key=repr))
    if isinstance(obj, (list, tuple)):
        return [yamlable(v) for v in obj]
    if isinstance(obj, np.generic):
        return yamlable(obj.item())
    if isinstance(obj, Path):
        return repo_path_text(obj)  # 阶段十七-ENG：仓内路径记 POSIX 相对路径
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    return obj


__all__ = [
    "Section", "cost_tag", "finite", "fmt", "jsonable", "make_console", "markdown_report", "md_table", "mult", "rich_tables", "yamlable",
]
