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

import pytest
import yaml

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


def write_rule_source(root: Path, run_id: str, *, end: str = "2026-05-31 23:00:00") -> None:
    """给合成树里的一场纯规则实验写入库配置快照：登记的数据右端在开发窗内（缺省 ``2026-05-31 23:00:00``）。

    阶段二十二-FIX P0-2 起 ``compare_p9.load_rule_run`` 在读任何汇总 / 本地逐日净值之前先核验来源（:func:`src.indep_ai.compare_p9.rule_source_verdict`
    只认这份快照登记的数据窗口）：没有它、或登记的右端越过 2026-05-31，一律按封存红线拒绝读取。合成树里的 T3_ASVOL 本来就止于开发窗内。
    返工 05 起另要求来源登记在册且文件身份相符：pytest 临时目录下的合成树由 ``tests/conftest.py`` 的 autouse 夹具在首次核验时登记，真实检出从不自动登记。
    """
    folder = root / "reports/portfolio" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({
        "note": "fixture",
        "config": {"data": {"start": "2022-11-01", "end": end, "oos_start": "2023-12-01", "oos_end": end}},
    }, sort_keys=False), encoding="utf-8")


RULE_RUNS_ALL = ("p6_port_t2_tri_pillar_o2", "p8_ctrl_t2_pillar_svol", "p9_ctrl_t3_acct_svol", "p7_port_t3_rp_base")  # Phase 6 ~ 9 的四场纯规则实验
T3_ONLY = ("p9_ctrl_t3_acct_svol",)


def rule_sources_within_dev_window(*run_ids: str) -> bool:
    """这些纯规则实验是否是可读的可信开发期来源（``compare_p9.rule_source_verdict`` 的判据：快照登记的数据右端不晚于 2026-05-31，且登记在册、
    文件身份相符；只解析配置快照，汇总与净值先比大小、大小相符才读字节算 SHA-256，不解析它们的内容）。"""
    from src.indep_ai import compare_p9 as c9

    return all(c9.rule_source_verdict(REPO_ROOT, run_id)["status"] == "within_dev_window" for run_id in run_ids)


def needs_rule_sources(*run_ids: str):
    """历史报告逐字复现 / 重建用例的装饰器（阶段二十二-FIX P0-2）：打 ``historical`` 标记；只要其中一场纯规则参照的来源越过封存起点
    （或无法核验），用例即 skip 并写明原因——skip 不计入 passed，在验收报告里如实列为「未验证」。"""

    def reason(run_id: str) -> str:
        from src.indep_ai import compare_p9 as c9

        return c9.rule_source_verdict(REPO_ROOT, run_id)["reason"]

    sealed = [run_id for run_id in run_ids if not rule_sources_within_dev_window(run_id)]
    text = "纯规则参照不在开发窗内，按封存红线不读取：" + "；".join(reason(run_id) for run_id in sealed)

    def decorate(obj: Any) -> Any:
        # 两个标记要先后各自贴上去：`pytest.mark.historical(pytest.mark.skipif(...))` 只是 historical 一个标记、skipif 被当成它的参数，
        # 永远不会生效（2026-12-23 全量档里 47 个依赖 T3 的用例因此照常运行并失败）
        return pytest.mark.historical(pytest.mark.skipif(bool(sealed), reason=text)(obj))

    return decorate


def p14_source_refusal(root: Path | str = REPO_ROOT) -> str:
    """阶段十四 ``T3_GUARD`` 对照六个来源里没有通过核验的（逐个写明判词与原因；空串 = 全部通过）。与生产入口
    ``src.joint.compare_p12b.build_p14_t3_guard_comparison`` 用的是同一个函数（``p14_source_verdicts``）：只解析配置快照，
    入库汇总与本地账本一个都不打开。"""
    from src.joint import compare_p12b as cb

    return cb.p14_refusal(cb.p14_source_verdicts(root))


def needs_p14_sources():
    """阶段十四 ``T3_GUARD`` 对照真实归档复现用例的装饰器（阶段二十二-FIX 第三轮独立验收）：打 ``historical`` 标记（日常档与 Gate 1 档都不选它）；
    六个来源里有一个没有通过核验（登记的数据右端越过 ``2026-05-31``、无法核验、没有登记在册或文件身份不符）即 skip 并写明判词——skip 不计入
    passed，在验收记录里如实列为「未验证」。适用范围：只有在六场都是合规开发窗产物的检出上才会真正运行。"""
    text = "T3_GUARD 对照的来源没有通过核验，按封存红线不读取：" + p14_source_refusal()
    return lambda obj: pytest.mark.historical(pytest.mark.skipif(bool(text), reason=text)(obj))


def report_window_verdict(folder: str, root: Path | str = REPO_ROOT) -> str:
    """一个入库运行目录（仓内相对路径，如 ``reports/indep_ai/p9_ai_b1_ridge``）的元数据判词：只解析它自己的 ``config_snapshot.yaml``
    （:func:`src.indep_ai.compare_p9.registered_window`），汇总 / 报告 / 本地明细一个都不打开。返回空串 = 登记的数据右端不晚于 ``2026-05-31``。"""
    from src.indep_ai import compare_p9 as c9

    window = c9.registered_window(Path(root) / folder / "config_snapshot.yaml")
    return "" if window["status"] == "registered" else f"{folder}（{window['status']}：{window['reason']}）"


def needs_dev_window_reports(*folders: str):
    """真实归档复现用例的装饰器（阶段二十二-FIX 第三轮独立验收）：这些入库运行目录（仓内相对路径）是它的正式来源——打 ``historical`` 标记
    （日常档与 Gate 1 档都不选它）；只要有一个来源没有通过元数据核验（没有配置快照、没有登记数据窗口、或登记的数据右端越过 ``2026-05-31``），
    用例即 skip 并写明是哪一个目录、什么判词——skip 不计入 passed，在验收记录里如实列为「未验证（缺合规来源）」。只做元数据核验，不对真实文件
    做任何实时切片。适用范围：只有在这些目录都是合规开发窗产物的检出上才会真正运行；本机入库的阶段四 ~ 十二产物登记到 ``2026-11-30``，
    这类用例在这里一律不读取。"""
    refusals = [verdict for verdict in (report_window_verdict(folder) for folder in folders) if verdict]
    text = "入库产物的来源没有通过元数据核验，按封存红线不读取：" + "；".join(refusals)
    return lambda obj: pytest.mark.historical(pytest.mark.skipif(bool(refusals), reason=text)(obj))
