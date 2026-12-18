"""复现已入库产物时的路径归一化（阶段十七-ENG 修复 4；测试专用）。

已入库的汇总与配置快照是在 ``E:\\E_workspace\\trading`` 这份检出下生成的，里面嵌着当时的绝对路径；阶段十七-ENG 起新运行把仓内路径
记成 POSIX 相对路径（:func:`src.config.repo_path_text`）。这里把比较双方里「检出目录 + 仓库顶层目录」的绝对路径统一成仓内相对路径
后再逐字节比对，于是「已入库结果逐字节复现」的用例在任意目录、任意 ``git worktree`` 下都与在原目录下得到同一个结论。

认两种前缀，归一之后是同一个仓内相对 POSIX 路径：

* 历史检出目录——盘符之后、仓库顶层目录之前的那一级目录名以 ``trading`` 开头（主检出 ``trading`` 与各 ``trading_wt_*``）；
* 当前检出目录 :data:`src.config.REPO_ROOT`（名字任意的 worktree / 克隆）。

系统临时目录下的伪造入库树（``tmp_path / "reports" / ...``）不在这两种之内，保持原样。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT

TOP_LEVEL = ("outputs", "reports", "data", "configs", "docs", "src", "scripts", "archive", "tests")
_SEP = r"(?:\\\\|\\|/)"  # 路径分隔符：JSON 文本里转义后的两个反斜杠也认
_COMPONENT_CHARS = r"[^\\/\"'`\s|,()\[\]{}<>]"  # 目录名里可以出现的字符
_COMPONENT = _COMPONENT_CHARS + "+"  # 一级目录名
_TOKEN = r"[^\"'`\s|,()\[\]{}<>]*"  # 路径记号到引号 / 空白 / 竖线 / 括号为止
_TOP = "(?:" + "|".join(TOP_LEVEL) + ")"
_PREFIX = rf"(?:[A-Za-z]:{_SEP}(?:{_COMPONENT}{_SEP})*?[Tt]rading{_COMPONENT_CHARS}*{_SEP}|{re.escape(str(REPO_ROOT))}{_SEP})"
# 检出目录之后紧跟一个仓库顶层目录（后面必须紧跟分隔符或结尾，``srcdata`` 这类同前缀的目录名不认）；顶层目录后面可以没有下级
_ABSOLUTE_IN_REPO = re.compile(rf"{_PREFIX}({_TOP}(?:{_SEP}{_TOKEN})?(?![A-Za-z0-9_]))", re.IGNORECASE)


def _relative(match: re.Match[str]) -> str:
    return match.group(1).replace("\\\\", "/").replace("\\", "/")


def normalize_text(text: str) -> str:
    """把文本里指向仓库内的绝对路径（任意检出目录）改写成仓内相对 POSIX 路径；其余字符原样。"""
    return _ABSOLUTE_IN_REPO.sub(_relative, text)


def normalize(obj: Any) -> Any:
    """对读入的汇总 / 快照对象递归做 :func:`normalize_text`（字典的键不动）。"""
    if isinstance(obj, dict):
        return {key: normalize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(normalize(value) for value in obj)
    return normalize_text(obj) if isinstance(obj, str) else obj


def read_normalized(path: str | Path) -> str:
    """读一个文本文件并归一化（换行符统一为 LF）。"""
    return normalize_text(Path(path).read_text(encoding="utf-8").replace("\r\n", "\n"))


def load_normalized(path: str | Path) -> Any:
    """读一个 JSON 文件并归一化。"""
    return normalize(json.loads(Path(path).read_text(encoding="utf-8")))
