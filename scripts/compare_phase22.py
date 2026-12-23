#!/usr/bin/env python
"""阶段二十二横向对比与实验报告入口（docs/PHASE22_REGISTER.md 第 6 ~ 7 节）。

只读已落盘的产物：78 个格的入库汇总与配置快照（``reports/indep_ai/phase22_execution_stability/runs/``）、A 路径连续数量与 P1 的入库汇总
（``p21_g03_f03_db06`` / ``p20_t2_db06`` / ``p21_g03_f03`` / ``p22_r1_six`` / ``p22_r2_six``）、Phase 19 的 P0 重放汇总（新基线 G2-0 与 ``C0-seq``）、
``p13a_base`` 的入库汇总、P0-A 的 ``p0a_divergence.json``、各格基准档的本地账本 / 成交明细（防空仓清单，读前交叉核对）、``T3_ASVOL`` 的
本地逐日净值（相关性，来源与物理边界先核验；不合规即记「T3 相关性缺证」）与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、
不改任何阈值，写 ``reports/indep_ai/phase22_execution_stability/comparison.md`` 与 ``.json``。

Gate 1 的测试记录（阶段二十二-FIX P2 → 返工 04）：``--gate-1 passed`` 必须同时给 ``--test-record``——一份由本入口 ``--record-tests`` 在
**当前提交**上实际跑出来的测试记录。一份记录要能支撑 ``passed``，必须同时满足：

* **官方范围**：pytest 参数恰好是 Gate 1 档的选择（``-m "not historical"``）加上不改变测试范围的运行选项（``-n`` / ``--dist loadgroup`` /
  ``-q`` / ``--no-header`` / ``-p no:cacheprovider`` / ``--basetemp`` / ``-o tmp_path_retention_policy=…``）。任何额外的筛选（``-k``、节点 ID、
  ``-x``、``--lf``、别的 ``-m``、``--ignore``、``--deselect`` …）只能产出**诊断记录**（``kind: diagnostic``），永远不能声明 ``passed``；
* **应收 = 实跑**：记录里保存「该提交、官方范围应收的全部测试 ID」（单独一次 ``--collect-only``）与「JUnit XML 里实际完成的测试 ID 及
  结果」，两者必须逐个相同——缺料（中断、停跑、漏跑）、多项都不行；``tests/test_anti_leakage.py`` 的反泄漏用例必须在其中，仓库里每个
  测试文件要么有应收用例、要么整文件都是 ``historical`` 层；
* **退出码为零、无失败 / 错误、确有通过项**；跳过与 xfail 另列，不计入 ``passed``；
* **提交与工作树**：记录登记的提交 = 跑完时的 ``HEAD`` = 消费时的 ``HEAD``；开始、结束两次工作区都干净，消费时工作区也干净；
* **Ruff**：告警逐条对照锁定目录 ``src/judge/`` 既有的 6 条 B905（含文件、行、列）——多一条、少一条、位置变一点都不行。

任何一项不符都拒绝（退出码 2）并说清楚缺的是什么；``failed`` / ``unknown`` 照旧可以只给依据原文（保守方向）。

用法：
    uv run python scripts/compare_phase22.py                                                          # 不声明 Gate 1（unknown）
    uv run python scripts/compare_phase22.py --record-tests outputs/_gate1/p22.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase22.py --gate-1 passed --test-record outputs/_gate1/p22.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p22 as cp  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402

QUESTIONS = ("seed", "budget", "blocked", "reward")
LABELS = (
    "① 种子差异主要在哪一步被放大：",
    "② 统一账户分批执行扣费后改善了多少：",
    "③ 1,000 U 实际有多少订单受阻、哪些仍仅是估算：",
    "④ 多时点奖励与选轮各自带来什么增量：",
)
RECORD_TOOL = "scripts/compare_phase22.py --record-tests"
RECORD_VERSION = 2  # 返工 04 的记录格式：应收 / 实跑测试 ID、三时点的提交与工作树、带位置的 Ruff 基线
CODE_PATHS = ("src", "scripts", "tests", "configs", "pyproject.toml", "uv.lock")  # 工作区是否干净只看代码与配置（报告 / 文档的改动不算）
COUNT_NAMES = ("passed", "failed", "errors", "skipped", "xfailed", "xpassed", "deselected")
COUNT_WORD = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b")
RUFF_FINDING = re.compile(r"^(.+?):(\d+):(\d+): ([A-Z]+[0-9]+) ", re.MULTILINE)
# 锁定目录里既有的 6 条 B905（文件、行、列、规则）：Ruff 的告警必须恰好是这 6 条——对照的是具体位置与数量，不是「src/judge 下随便几条 B905」
RUFF_BASELINE: frozenset[tuple[str, int, int, str]] = frozenset({
    ("src/judge/backtester.py", 69, 16, "B905"), ("src/judge/backtester.py", 70, 16, "B905"), ("src/judge/backtester.py", 91, 62, "B905"),
    ("src/judge/portfolio.py", 224, 58, "B905"), ("src/judge/portfolio.py", 240, 61, "B905"), ("src/judge/portfolio.py", 241, 63, "B905"),
})
GATE_MARKER = "not historical"  # 官方 Gate 1 档的测试范围（AGENTS.md 第 4 节）
ANTI_LEAKAGE = "tests/test_anti_leakage.py"  # 反泄漏用例：必须在应收 / 实跑的 ID 里
# 不改变测试范围、允许与官方范围并列的运行选项：选项名 → 取值校验（None = 无取值的开关）
RUNNER_OPTIONS: dict[str, Callable[[str], bool] | None] = {
    "-n": str.isdigit, "--dist": lambda value: value == "loadgroup", "-q": None, "--no-header": None, "-v": None,
    "-p": lambda value: value == "no:cacheprovider", "--basetemp": lambda value: bool(value),
    "-o": lambda value: value.split("=", 1)[0] in {"tmp_path_retention_policy", "python_hash_seed"},
}
NODEID = re.compile(r"^(tests/.+\.py)::.+$")


def refuse(message: str) -> None:
    """拒绝并退出码 2（与「报告本身生成失败」区分）：原因写到 stderr。"""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def git_head(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def git_dirty(root: Path) -> bool:
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", *CODE_PATHS], capture_output=True, text=True, encoding="utf-8", check=True)
    return bool(status.stdout.strip())


def parse_pytest_summary(text: str) -> dict[str, int]:
    """pytest 输出末尾的汇总行（如 ``12 failed, 2065 passed, 1 skipped in 2204.26s (0:36:44)``，两侧可有 ``=`` 装饰）→ 各项计数。
    末行不是汇总行（进程被杀、收集阶段崩溃）即报错：没有汇总就不能当作通过。"""
    lines = [line.strip().strip("=").strip() for line in text.splitlines() if line.strip()]
    if lines and (words := COUNT_WORD.findall(lines[-1])):
        counts = dict.fromkeys(COUNT_NAMES, 0)
        for number, word in words:
            counts["errors" if word.startswith("error") else word] += int(number)
        return counts
    raise ValueError(f"pytest 输出的末行不是汇总行，不能登记测试记录：{lines[-1][:160] if lines else '（空输出）'}")


def classify_command(args: Sequence[str]) -> tuple[str, list[str]]:
    """pytest 参数是不是官方 Gate 的范围：``("official", [])``，或者 ``("diagnostic", [偏离的原因…])``。"""
    reasons: list[str] = []
    markers = [args[index + 1] for index, arg in enumerate(args[:-1]) if arg == "-m"]
    if "--markers" in args or markers != [GATE_MARKER]:
        reasons.append(f"-m 必须恰好是一个 {GATE_MARKER!r}（收到 {markers!r}）")
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "-m":
            index += 2
        elif arg in RUNNER_OPTIONS:
            check = RUNNER_OPTIONS[arg]
            if check is None:
                index += 1
            else:
                if index + 1 >= len(args) or not check(args[index + 1]):
                    reasons.append(f"{arg} 的取值不被官方范围允许（{args[index + 1] if index + 1 < len(args) else '缺取值'}）")
                index += 2
        elif arg.startswith("-"):
            reasons.append(f"多出的选项 {arg}" + (f" {args[index + 1]}" if index + 1 < len(args) and not args[index + 1].startswith("-") else ""))
            index += 2 if index + 1 < len(args) and not args[index + 1].startswith("-") else 1
        else:
            reasons.append(f"多出的筛选 / 节点 {arg}")
            index += 1
    return ("official" if not reasons else "diagnostic"), reasons


def ruff_findings(text: str) -> list[tuple[str, int, int, str]]:
    """``ruff check --output-format concise`` 的输出 → ``(仓库相对路径, 行, 列, 规则代号)`` 列表。"""
    return [
        (match.group(1).replace("\\", "/").removeprefix("./"), int(match.group(2)), int(match.group(3)), match.group(4))
        for match in RUFF_FINDING.finditer(text)
    ]


def ruff_verdict(findings: Iterable[tuple[str, int, int, str]], baseline: frozenset[tuple[str, int, int, str]] = RUFF_BASELINE) -> str:
    """``"ok"`` = 告警恰好是锁定目录既有的那几条（文件、行、列、规则逐条相同）；多出的叫新增告警，缺的叫基线不符，都不算过。"""
    seen, locked = Counter(findings), Counter(baseline)  # 按多重集对照：同一条告警重复出现也算多出来的
    extra, missing = list((seen - locked).elements()), list((locked - seen).elements())
    if not extra and not missing:
        return "ok"
    parts = [f"新增告警（{len(extra)} 条）：{'、'.join(f'{p}:{line}:{col} {code}' for p, line, col, code in sorted(extra)[:10])}"] if extra else []
    parts += [f"与基线不符（少了 {len(missing)} 条）：{'、'.join(f'{p}:{line}:{col}' for p, line, col, _ in sorted(missing)[:10])}"] if missing else []
    return "；".join(parts)


# pytest 子进程的启动方式（Windows）：标准流给真实的文件 / 空句柄，无窗口、独立进程组。入口从没有控制台的 pythonw 启动（长任务防控制台
# 关闭事件）时，用管道接收输出再由 xdist 控制器给 worker 复制句柄，会以 INTERNALERROR OSError [WinError 6] 崩掉（2026-12-23 实测两次、
# 只传 stdin=DEVNULL 仍会复现）；同一个口径的无窗口启动在本机的并行测试上一直稳定。
DETACHED = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
Runner = Callable[..., Any]
Finding = tuple[str, int, int, str]


def _run_pytest(root: Path, args: Sequence[str], run: Runner) -> tuple[int, str]:
    """在检出上跑一次 pytest，返回 ``(退出码, 全部输出)``。"""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace", newline="\n") as stream:
        done = run([sys.executable, "-m", "pytest", *args], cwd=root, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **DETACHED)
        stream.seek(0)
        return int(done.returncode), stream.read()


def collected_ids(output: str) -> list[str]:
    """``pytest --collect-only -q`` 的输出 → 测试 ID 列表（升序去重）。"""
    ids = sorted({line.strip() for line in output.splitlines() if NODEID.match(line.strip())})
    if not ids:
        raise ValueError(f"collect-only 没有列出任何测试：{output.strip().splitlines()[-1][:160] if output.strip() else '（空输出）'}")
    return ids


def junit_outcomes(root: Path, xml: Path) -> dict[str, str]:
    """JUnit XML → ``{测试 ID: 结果}``。XML 里只有点分的 ``classname``（模块路径 + 类名）与 ``name``：按「仓库里确实存在的 ``.py`` 文件」
    把 ``classname`` 还原成文件路径，拼回 pytest 的测试 ID。"""
    outcomes: dict[str, str] = {}
    for case in ElementTree.parse(xml).getroot().iter("testcase"):
        parts = str(case.get("classname", "")).split(".")
        module, classes = None, []
        for size in range(len(parts), 0, -1):
            candidate = "/".join(parts[:size]) + ".py"
            if (root / candidate).exists():
                module, classes = candidate, parts[size:]
                break
        if module is None:
            raise ValueError(f"JUnit XML 里的 classname 还原不出测试文件：{case.get('classname')!r}")
        tags = {child.tag for child in case}
        skipped = next((str(child.get("type", "")) for child in case if child.tag == "skipped"), "")
        outcome = "error" if "error" in tags else "failed" if "failure" in tags else "xfailed" if "xfail" in skipped else "skipped" if "skipped" in tags else "passed"
        outcomes["::".join([module, *classes, str(case.get("name", ""))])] = outcome
    return outcomes


def _coverage(root: Path, expected: Sequence[str], everything: Sequence[str]) -> dict[str, Any]:
    """应收的 ID 覆盖了什么：反泄漏用例的个数；仓库里每个测试文件要么有应收用例、要么整文件都是 ``historical`` 层（被官方范围排除）。"""
    covered = {nodeid.split("::")[0] for nodeid in expected}
    files = sorted(path.name for path in (root / "tests").glob("test_*.py"))
    historical_only = [name for name in files if f"tests/{name}" not in covered and any(nodeid.startswith(f"tests/{name}::") for nodeid in everything)]
    return {
        "anti_leakage": sum(nodeid.startswith(f"{ANTI_LEAKAGE}::") for nodeid in expected), "historical_only_files": historical_only,
        "files_without_tests": [name for name in files if f"tests/{name}" not in covered and name not in historical_only],
    }


def record_problems(record: Any, *, baseline: frozenset[Finding], head: str, dirty: bool) -> list[str]:
    """一份测试记录撑不撑得起 ``Gate 1 = passed``：返回全部不符项（空列表 = 撑得起）。开始 / 结束时的提交与工作树读记录，
    消费时的提交与工作树由调用方当场查了传进来。"""
    if not isinstance(record, dict) or record.get("tool") != RECORD_TOOL or record.get("record_version") != RECORD_VERSION:
        return [f"不是 {RECORD_TOOL} 产出的第 {RECORD_VERSION} 版测试记录"]
    problems: list[str] = []
    if record.get("kind") != "official":
        problems.append("不是官方范围的记录（诊断记录不能声明 passed）：" + "；".join(record.get("diagnostic_reasons") or ["没有标注范围"]))
    if record.get("commit") != record.get("head_end"):
        problems.append("跑的过程中 HEAD 变了（提交在测试期间被移动）")
    if record.get("commit") != head:
        problems.append(f"记录登记的提交 {str(record.get('commit'))[:12]} 不是当前检出的 HEAD {head[:12]}：代码变了，在当前提交上重新跑一遍再登记")
    if record.get("dirty") or record.get("dirty_end"):
        problems.append("测试是在有未提交代码改动的工作区上跑出来的：先提交，再在干净的检出上重新登记")
    if dirty:
        problems.append("消费这份记录时工作区有未提交的代码改动：记录对应的不是现在检出的代码")
    tested = record["pytest"]
    counts = tested["counts"]
    if tested["exit_code"] != 0:
        problems.append(f"pytest 退出码 {tested['exit_code']}（非零一律拒绝，哪怕汇总行显示全过）")
    if counts["failed"] or counts["errors"]:
        problems.append(f"测试记录里有失败 / 错误（{counts}）")
    if not counts["passed"]:
        problems.append("测试记录里没有通过项")
    if tested["summary_error"]:
        problems.append(tested["summary_error"])
    if tested.get("collection_error"):
        problems.append(f"应收测试清单没有采到：{tested['collection_error']}")
    if tested.get("n_expected"):
        if tested["missing"]:
            problems.append(f"应收 {tested['n_expected']} 个测试里有 {len(tested['missing'])} 个没有完成（缺料）：{tested['missing'][:3]}")
        if tested["extra"]:
            problems.append(f"实跑的测试里有 {len(tested['extra'])} 个不在应收清单里：{tested['extra'][:3]}")
        finished = sum(counts[name] for name in ("passed", "failed", "errors", "skipped", "xfailed"))
        if len(tested["expected_ids"]) != tested["n_expected"] or finished != tested["n_ran"]:
            problems.append(f"汇总行的计数（完成 {finished} 个）与测试 ID 清单（应收 {len(tested['expected_ids'])} / 实跑 {tested['n_ran']} 个）对不上")
        coverage = tested["coverage"]
        if not coverage["anti_leakage"]:
            problems.append("应收清单里没有反泄漏用例（tests/test_anti_leakage.py）")
        if coverage["files_without_tests"]:
            problems.append(f"这些测试文件既没有应收用例、也不属于 historical 层：{coverage['files_without_tests'][:5]}")
    findings = ruff_findings("\n".join(f"{line} x" for line in record["ruff"].get("findings", [])))
    verdict = ruff_verdict(findings, baseline)
    if verdict != "ok":
        problems.append(f"Ruff 告警与锁定目录既有的基线不一致：{verdict}")
    return problems


def record_tests(root: Path, path: Path, pytest_args: Sequence[str], *, run: Runner = subprocess.run, ruff_baseline: frozenset[Finding] = RUFF_BASELINE) -> dict:
    """在当前检出上实际跑一遍 pytest 与 Ruff，把结果连同提交哈希、应收 / 实跑的测试 ID 写成测试记录（JSON）。只登记事实，不做判定——
    ``eligible`` 与 ``ineligible_reasons`` 只是如实写下这份记录能不能用来声明 ``Gate 1 = passed``（判据见 :func:`record_problems`）。"""
    head, dirty = git_head(root), git_dirty(root)
    kind, reasons = classify_command(pytest_args)
    record: dict[str, Any] = {
        "tool": RECORD_TOOL, "record_version": RECORD_VERSION, "kind": kind, "diagnostic_reasons": reasons,
        "commit": head, "dirty": dirty, "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "pytest": _pytest_version(),
                        "workers": next((pytest_args[index + 1] for index, arg in enumerate(pytest_args[:-1]) if arg == "-n"), "1")},
        "pytest": {"command": list(pytest_args)}, "ruff": {},
    }
    expected: list[str] = []
    coverage: dict[str, Any] = {}
    if kind == "official":
        try:
            expected = collected_ids(_run_pytest(root, ["--collect-only", "-q", "--no-header", "-p", "no:cacheprovider", "-m", GATE_MARKER], run)[1])
            coverage = _coverage(root, expected, collected_ids(_run_pytest(root, ["--collect-only", "-q", "--no-header", "-p", "no:cacheprovider"], run)[1]))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            coverage, record["pytest"]["collection_error"] = {}, f"{type(error).__name__}: {error}"
    with tempfile.TemporaryDirectory(prefix="gate1-") as temp:
        xml = Path(temp) / "junit.xml"
        try:
            code, output = _run_pytest(root, [*pytest_args, f"--junitxml={xml}"], run)
        except (OSError, subprocess.SubprocessError) as error:
            code, output = None, f"{type(error).__name__}: {error}"
        try:  # JUnit XML 还在临时目录里的时候就把实跑的测试 ID 与结果读出来
            outcomes = junit_outcomes(root, xml) if xml.exists() else {}
            outcome_error = ""
        except (OSError, ValueError, ElementTree.ParseError) as error:
            outcomes, outcome_error = {}, f"实跑结果（JUnit XML）读不出：{type(error).__name__}: {error}"
    try:
        counts, summary_error = parse_pytest_summary(output), ""
    except ValueError as error:
        counts, summary_error = dict.fromkeys(COUNT_NAMES, 0), str(error)
    ran = sorted(outcomes)
    record["pytest"].update(
        exit_code=code, counts=counts, summary_error=summary_error or outcome_error, tail=output.splitlines()[-3:],
        n_expected=len(expected), n_ran=len(ran), missing=sorted(set(expected) - set(ran)), extra=sorted(set(ran) - set(expected)),
        skipped=[nodeid for nodeid in ran if outcomes[nodeid] == "skipped"], xfailed=[nodeid for nodeid in ran if outcomes[nodeid] == "xfailed"],
        failed=[nodeid for nodeid in ran if outcomes[nodeid] == "failed"], errored=[nodeid for nodeid in ran if outcomes[nodeid] == "error"],
        coverage=coverage, expected_ids=expected, expected_sha256=hashlib.sha256("\n".join(expected).encode("utf-8")).hexdigest(),
    )
    record.update(head_end=git_head(root), dirty_end=git_dirty(root))
    try:
        linted = run(["uvx", "ruff", "check", "--output-format", "concise", "."], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        findings = ruff_findings((linted.stdout or "") + (linted.stderr or ""))
        record["ruff"] = {"status": ruff_verdict(findings, ruff_baseline) if linted.returncode in (0, 1) else "error", "exit_code": linted.returncode,
                          "findings": [f"{p}:{line}:{col}: {code}" for p, line, col, code in findings]}
    except (OSError, ValueError) as error:  # uvx 不在 PATH 上等：Ruff 没有跑，不能当作通过
        record["ruff"] = {"status": "unavailable", "exit_code": None, "findings": [], "error": f"{type(error).__name__}: {error}"}
    ineligible = record_problems(record, baseline=ruff_baseline, head=record["head_end"], dirty=record["dirty_end"])
    record.update(eligible=not ineligible, ineligible_reasons=ineligible)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record


def _pytest_version() -> str:
    import pytest

    return pytest.__version__


def load_test_record(root: Path, path: Path, *, ruff_baseline: frozenset[Finding] = RUFF_BASELINE) -> dict:
    """``--gate-1 passed`` 的依据核验：记录必须由本入口产出、是官方范围、应收 = 实跑、退出码为零且无失败 / 错误、提交与工作树在开始 / 结束 /
    消费三个时点都对得上、Ruff 恰好只有锁定目录既有的告警。任何一项不符都拒绝（退出码 2），并说清楚缺的是什么。"""
    if not path.exists():
        refuse(f"Gate 1 = passed 需要真实测试记录：{path.as_posix()} 不在（先跑 scripts/compare_phase22.py --record-tests）")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        problems = record_problems(record, baseline=ruff_baseline, head=git_head(root), dirty=git_dirty(root))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        problems = [f"{path.as_posix()} 不是 {RECORD_TOOL} 产出的完整测试记录（{type(error).__name__}: {error}）"]
    if problems:
        refuse("测试记录不能用来声明 Gate 1 = passed：\n  - " + "\n  - ".join(problems))
    return record


def gate_note(record: dict) -> str:
    counts, pytest_block, coverage = record["pytest"]["counts"], record["pytest"], record["pytest"]["coverage"]
    skipped = [f"{counts[name]} {name}" for name in ("skipped", "xfailed") if counts[name]]
    assert record["commit"] == record["head_end"]
    return (
        f"uv run pytest {' '.join(pytest_block['command'])} → 应收 {pytest_block['n_expected']} 个测试全部完成：{counts['passed']} passed、"
        f"0 failed、0 error" + (f"（{'、'.join(skipped)}，不计入 passed）" if skipped else "（无跳过）")
        + f"；含反泄漏用例 {coverage['anti_leakage']} 条，{len(coverage['historical_only_files'])} 个测试文件整文件属于 historical 层、不在 Gate 1 档"
        f"；提交 {record['commit'][:12]}（开始、结束与消费时都是这个提交且工作区干净，{record['recorded_at']}）；Ruff 恰好只有锁定目录 src/judge/ 既有的 "
        f"{len(ruff_findings(chr(10).join(f'{line} x' for line in record['ruff']['findings'])))} 条 B905；测试记录 scripts/compare_phase22.py --record-tests 产出"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十二 千 U 永续合约执行与 AI 稳定性修复的横向对比")
    parser.add_argument(
        "--gate-1", choices=("passed", "failed", "unknown"), default="unknown",
        help="Gate 1 的结论；passed 必须同时给 --test-record（在当前提交上按官方范围实际跑出来的测试记录），依据原文由记录自动生成",
    )
    parser.add_argument("--gate-1-note", default="", help="只用于 failed / unknown 的依据原文；passed 不接受手写的依据")
    parser.add_argument("--test-record", type=Path, default=None, help="--record-tests 产出的测试记录（JSON）")
    parser.add_argument("--record-tests", type=Path, default=None, metavar="PATH", help="在当前检出上实际跑 pytest 与 Ruff，把结果写成测试记录（不生成报告）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="--record-tests 时写在 -- 之后、原样传给 pytest 的参数（官方范围：-m \"not historical\" 加运行选项）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = Path(args.root)
    if args.record_tests is not None:
        pytest_args = [arg for arg in args.pytest_args if arg != "--"]
        if not pytest_args:
            refuse("--record-tests 需要给 pytest 的参数（写在 -- 之后）")
        record = record_tests(root, args.record_tests, pytest_args)
        print(
            f"测试记录 {args.record_tests.as_posix()}：{'官方范围' if record['kind'] == 'official' else '诊断记录（不能声明 passed）'}，"
            f"提交 {record['commit'][:12]}（{'有未提交改动' if record['dirty'] else '干净检出'}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}"
        )
        for reason in record["ineligible_reasons"]:
            print(f"  不能用来声明 passed：{reason}")
        return 0
    gate_1, gate_1_note = args.gate_1, args.gate_1_note
    if gate_1 == "passed":
        if args.gate_1_note:
            refuse("Gate 1 = passed 的依据只能来自测试记录（--test-record），不接受手写的 --gate-1-note")
        if args.test_record is None:
            refuse("Gate 1 = passed 需要真实测试记录：先跑 scripts/compare_phase22.py --record-tests，再用 --test-record 指向它")
        gate_1_note = gate_note(load_test_record(root, args.test_record))

    built = cp.build_p22_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp.OUT_DIR))
    data = built["data"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + data["answers"][key])
    decisions = data["decisions"]
    print("建议保留：" + ("、".join(decisions["keep"]) or "没有"))
    print("建议停止：" + ("、".join(decisions["stop"]) or "没有"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
