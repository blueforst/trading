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
* **应收 = 实跑**：记录里保存「该提交、官方范围应收的全部测试 ID」与「JUnit XML 里实际完成的测试 ID 及结果」，两者必须逐个相同——缺料
  （中断、停跑、漏跑）、多项都不行；``tests/test_anti_leakage.py`` 的反泄漏用例必须在其中，仓库里每个测试文件要么有应收用例、要么整文件都是
  ``historical`` 层；
* **应收出自一次可信的收集**（返工复验 C）：pytest 子进程的环境一律去掉会改变选择范围的环境变量（``PYTEST_ADDOPTS`` / ``PYTEST_PLUGINS`` /
  ``PYTEST_DISABLE_PLUGIN_AUTOLOAD``，去掉的原值记进记录），生效配置（插件入口点、ini 的 ``addopts``、仓库自读的 ``PYTEST_*``、决定输出编码的
  变量）一并记下；应收清单由一次带标记的收集（探针 ``scripts/gate1_collect.py``）给出，并与 pytest 自己的反选计数、仓库源码的静态清点（AST，
  不经过 pytest、不受 conftest 与环境的影响）对账；收集异常直接拒绝；
* **必测项逐 ID 实际通过**：``CRITICAL_FILES``（反泄漏、资金、恢复、封存与记录器自身）里的每一个应收 ID 都必须是 ``passed``——跳过 / xfail /
  失败 / 缺料都不算；可选的缺料跳过另列并带原因；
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
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ElementTree
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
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
RECORD_VERSION = 3  # 返工复验 C 的记录格式：净化过的子进程环境与生效配置、单次带标记的可信收集 + 静态对账、必测项逐 ID、跳过原因（此前的 v2 在 067816e）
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
HISTORICAL_MARKER = "historical"  # 官方 Gate 1 档按它排除的标记
COLLECT_PLUGIN = "scripts.gate1_collect"  # 单次可信收集的探针（只随 -p 显式加载，见 scripts/gate1_collect.py）
# 必测项（返工复验 C）：这些测试文件里的每一个应收 ID 都必须**实际通过**——跳过 / xfail / 失败 / 缺料都不行。第一组是反泄漏与封存（反泄漏、封存边界、
# 纯规则来源核验、训练 / 测试标签边界），第二组是资金（账务、B 的风险预算、子仓回分、受限成交、订单复核、敞口观测），第三组是恢复（发布与读回、
# 格落盘状态、折缓存），第四组是记录器与并行测试框架自己。会整文件依赖 torch 的用例集不在其中（没装 torch 的环境里会跳过，它们属于 GPU 链）。
CRITICAL_FILES: tuple[str, ...] = (
    "tests/test_anti_leakage.py", "tests/test_phase17_sealed_boundary.py", "tests/test_phase22_fix.py",
    "tests/test_phase22_fix_boundary.py", "tests/test_phase22_fix_rework_boundary.py",
    "tests/test_judge_accounting.py", "tests/test_phase22_budget.py", "tests/test_phase22_fix_rework_budget.py", "tests/test_phase22_execution.py",
    "tests/test_phase22_fix_execution.py", "tests/test_phase18_order_review.py", "tests/test_phase18_exposure_audit.py", "tests/test_phase22_fix_rework_watch.py",
    "tests/test_phase22_fix_batch2.py", "tests/test_phase22_fix_rework_batch2.py", "tests/test_phase22_fix_rework2_batch2.py",
    "tests/test_phase22_fix_cells.py", "tests/test_phase22_fix_rework_cells.py", "tests/test_phase22_fix_fold_cache.py", "tests/test_phase22_fix_rework_cache.py",
    "tests/test_phase22_fix_gate1.py", "tests/test_phase22_fix_rework2_gate1.py", "tests/test_phase22_fix_harness.py",
)
# 会改变收集范围或插件集合的环境变量：正式记录器给 pytest 子进程的环境里一律去掉，去掉的原值记进记录
SELECTION_ENV: tuple[str, ...] = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD")
# 决定子进程输出编码的变量：有的用例用 UTF-8 解码子进程的输出，它们一变那些用例就跟着变——记进生效配置
LOCALE_ENV: tuple[str, ...] = ("PYTHONUTF8", "PYTHONIOENCODING", "PYTHONLEGACYWINDOWSSTDIO", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE")
PYTEST_OWN: tuple[str, ...] = ("PYTEST_CURRENT_TEST", "PYTEST_VERSION")  # pytest / xdist 进程自己写进环境的运行期变量（另有 PYTEST_XDIST_*）：不是仓库读的配置，不记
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


def child_environment(root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """pytest 子进程的环境与生效配置（返工复验 C）。

    会改变选择范围的环境变量（``PYTEST_ADDOPTS`` 里的 ``-k`` / ``-m`` / ``--deselect`` …、``PYTEST_PLUGINS`` 追加的插件、关掉插件自动加载的
    开关）一律不传给子进程，去掉的原值记进 ``sanitised``；收集探针要能被导入，所以本仓库根目录排在 ``PYTHONPATH`` 最前。另记下：仓库自己读的
    ``PYTEST_*``（worker 上限、显卡锁时限）、决定子进程输出编码的那几个变量（``PYTHONUTF8`` / ``PYTHONIOENCODING`` / ``LANG`` …——有的用例
    用 UTF-8 解码子进程的输出，这些变量一变它们就变）、已安装的 pytest 插件入口点、ini 的 ``addopts``。"""
    env = dict(os.environ)
    removed = {name: env.pop(name) for name in SELECTION_ENV if name in env}
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(_ROOT), *([existing] if existing else [])])
    try:
        plugins: list[str] | None = sorted(entry.name for entry in importlib.metadata.entry_points(group="pytest11"))
    except Exception:  # noqa: BLE001 - 入口点读不出时如实记 None，不猜
        plugins = None
    addopts = None
    ini = root / "pyproject.toml"
    if ini.exists():
        try:
            addopts = tomllib.loads(ini.read_text(encoding="utf-8")).get("tool", {}).get("pytest", {}).get("ini_options", {}).get("addopts")
        except (OSError, ValueError):
            addopts = None
    facts: dict[str, Any] = {
        "sanitised": removed, "plugins": plugins, "addopts": addopts,
        "repo_env": {name: value for name, value in sorted(env.items()) if name.startswith("PYTEST_") and name not in PYTEST_OWN and not name.startswith("PYTEST_XDIST")},
        "locale_env": {name: env[name] for name in LOCALE_ENV if name in env},
    }
    return env, facts


def _run_pytest(root: Path, args: Sequence[str], run: Runner) -> tuple[int, str]:
    """在检出上跑一次 pytest（环境见 :func:`child_environment`），返回 ``(退出码, 全部输出)``。"""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace", newline="\n") as stream:
        done = run(
            [sys.executable, "-m", "pytest", *args], cwd=root, env=child_environment(root)[0], stdout=stream, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, **DETACHED,
        )
        stream.seek(0)
        return int(done.returncode), stream.read()


def junit_outcomes(root: Path, xml: Path, reasons: dict[str, str] | None = None) -> dict[str, str]:
    """JUnit XML → ``{测试 ID: 结果}``。XML 里只有点分的 ``classname``（模块路径 + 类名）与 ``name``：按「仓库里确实存在的 ``.py`` 文件」
    把 ``classname`` 还原成文件路径，拼回 pytest 的测试 ID。给了 ``reasons`` 时另收下每个跳过 / xfail 用例的原因原文（截 200 字）。"""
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
        skipped = next((child for child in case if child.tag == "skipped"), None)
        skip_type = "" if skipped is None else str(skipped.get("type", ""))
        outcome = "error" if "error" in tags else "failed" if "failure" in tags else "xfailed" if "xfail" in skip_type else "skipped" if skipped is not None else "passed"
        nodeid = "::".join([module, *classes, str(case.get("name", ""))])
        outcomes[nodeid] = outcome
        if reasons is not None and skipped is not None:
            reasons[nodeid] = str(skipped.get("message", ""))[:200]
    return outcomes


def _coverage(root: Path, expected: Sequence[str], everything: Sequence[str]) -> dict[str, Any]:
    """应收的 ID 覆盖了什么：反泄漏用例的个数；仓库里每个测试文件要么有应收用例、要么整文件都是 ``historical`` 层。"""
    covered = {nodeid.split("::")[0] for nodeid in expected}
    files = sorted(path.name for path in (root / "tests").glob("test_*.py"))
    historical_only = [name for name in files if f"tests/{name}" not in covered and any(nodeid.startswith(f"tests/{name}::") for nodeid in everything)]
    return {
        "anti_leakage": sum(nodeid.startswith(f"{ANTI_LEAKAGE}::") for nodeid in expected), "historical_only_files": historical_only,
        "files_without_tests": [name for name in files if f"tests/{name}" not in covered and name not in historical_only],
    }


MARK_NAMES = frozenset({"historical", "needs_rule_sources"})  # 装饰器 / pytestmark 指向这两个名字之一 = 给用例打 historical 标记


def _mark_name(expr: ast.AST) -> str:
    """一个装饰器或 pytestmark 的值指向的名字：``pytest.mark.historical`` / ``mark.historical`` / ``historical(...)`` / ``needs_rule_sources(...)``
    → ``historical`` / ``needs_rule_sources``；其余 → 空串。只看结构（属性链最里层的名字 / 被调用者），不看字面量——参数化表里的
    ``"-m", "not historical"`` 这类字符串不算标记（真实仓库里 tests/test_phase22_fix_gate1.py 就有这样一个参数化装饰器）。"""
    if isinstance(expr, ast.Call):
        expr = expr.func
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Name):
        return expr.id
    return ""


def _marked(node: ast.AST) -> bool:
    return any(_mark_name(decorator) in MARK_NAMES for decorator in getattr(node, "decorator_list", []))


def static_scope(root: Path) -> dict[str, tuple[set[str], set[str]]]:
    """仓库源码的静态清点（AST，不导入、不运行，不受环境与 conftest 影响）：``tests/test_*.py`` → （测试函数名，其中带 ``historical`` 标记的函数名）。
    测试函数 = 模块级与 ``Test*`` 类里的 ``test_*``；``historical`` 标记认三种写法：装饰器 ``@pytest.mark.historical`` / ``@historical`` /
    ``@needs_rule_sources``（它给用例打 historical），以及模块级 / 类里的 ``pytestmark`` 里带 historical（这一层整体）。只看结构，不看字面量。"""
    out: dict[str, tuple[set[str], set[str]]] = {}
    for path in sorted((root / "tests").glob("test_*.py")):
        names, marked = set(), set()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # 语法错误的测试文件收集不到任何用例：记成空文件，由收集异常那一路拒绝
            out[f"tests/{path.name}"] = (names, marked)
            continue
        holders: list[list[ast.stmt]] = [tree.body]
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                holders.append(node.body)
        for body in holders:  # 模块级与 Test* 类里的 pytestmark 带 historical = 这一层里的用例全是 historical
            body_marked = any(
                MARK_NAMES & {_mark_name(elt) for elt in node.value.elts} if isinstance(node.value, (ast.List, ast.Tuple)) else _mark_name(node.value) in MARK_NAMES
                for node in body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets)
            )
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    names.add(node.name)
                    if body_marked or _marked(node):
                        marked.add(node.name)
        out[f"tests/{path.name}"] = (names, marked)
    return out


def scope_problems(root: Path, expected: Sequence[str], everything: Sequence[str]) -> list[str]:
    """应收清单对源码静态清点的对账（独立于 pytest 与环境）：每个应收 ID 都对应源码里的一个测试函数；带 ``historical`` 标记的函数不在应收里；
    有收集记录的每个测试文件里，非 historical 的测试函数都在应收里有 ID（至少一个参数化 ID）。返回全部不符（空列表 = 对得上）。"""
    scope, problems, collected_files = static_scope(root), [], {nodeid.split("::")[0] for nodeid in everything}
    by_file: dict[str, set[str]] = {}
    for nodeid in expected:
        parts = nodeid.split("::")
        name = parts[-1].split("[", 1)[0]
        by_file.setdefault(parts[0], set()).add(name)
        if len(parts) < 2 or parts[0] not in scope or name not in scope[parts[0]][0]:
            problems.append(f"应收 ID 对不上源码：{nodeid}")
    for file, (names, marked) in scope.items():
        got = by_file.get(file, set())
        if leaked := sorted(got & marked):
            problems.append(f"带 historical 标记的测试函数出现在应收里：{file}::{leaked[0]}")
        if missing := sorted(names - marked - got) if file in collected_files else []:
            problems.append(f"{file}：源码里有 {len(names - marked)} 个非 historical 测试函数，应收只有 {len(got - marked)} 个 ID（缺 {', '.join(missing[:3])}）")
    return problems


# pytest 9 的收集汇总行（terminal.py）："{n} test(s) collected"、"{选中}/{全部} tests collected ({反选} deselected)"、全被反选时 "no tests collected ({反选} deselected)"
COLLECTED = re.compile(r"^(?:(\d+)(?:/(\d+))? tests? collected|no tests collected)(?: \((\d+) deselected\))?")


def trusted_collection(root: Path, run: Runner) -> dict[str, Any]:
    """一次可信的独立全收集（返工复验 C）：净化过的环境（:func:`child_environment`）、不带缓存插件、带收集探针 :data:`COLLECT_PLUGIN`——
    拿到全部测试 ID 与各自的标记；应收清单（非 historical）与「整文件属于 historical 层」的文件都从这一份清单推出来，再与 pytest 自己的
    反选计数、仓库源码的静态清点（:func:`scope_problems`）对账。任何一处对不上都抛 :class:`ValueError`（调用方记成收集异常、拒绝）。"""
    with tempfile.TemporaryDirectory(prefix="gate1-collect-") as temp:
        dump = Path(temp) / "collected.json"
        code, output = _run_pytest(
            root, ["--collect-only", "-q", "--no-header", "-p", "no:cacheprovider", "-p", COLLECT_PLUGIN, f"--gate1-collect-dump={dump}", "-m", GATE_MARKER], run,
        )
        try:
            dumped = json.loads(dump.read_text(encoding="utf-8")) if dump.exists() else None
        except (OSError, ValueError):
            dumped = None
    last = output.strip().splitlines()[-1][:200] if output.strip() else "（空输出）"
    if code != 0 or not dumped or not dumped.get("items"):
        raise ValueError(f"收集异常（pytest 退出码 {code}，探针{'有' if dumped and dumped.get('items') else '没有'}产出）：{last}")
    everything = sorted({str(item["id"]) for item in dumped["items"]})
    historical = {str(item["id"]) for item in dumped["items"] if HISTORICAL_MARKER in (item.get("markers") or [])}
    expected = sorted(set(everything) - historical)
    summary = COLLECTED.search(last)
    if not summary:
        raise ValueError(f"读不出 pytest 的收集汇总行：{last}")
    selected, total, deselected = (
        (int(summary.group(1)), int(summary.group(2) or summary.group(1)), int(summary.group(3) or 0)) if summary.group(1)
        else (0, int(summary.group(3) or 0), int(summary.group(3) or 0))
    )
    if (selected, total, deselected) != (len(expected), len(everything), len(historical)):
        raise ValueError(f"探针清单与 pytest 自己的反选计数对不上（探针应收 {len(expected)} / 全部 {len(everything)} / 反选 {len(historical)}，汇总行 {last}）")
    dropped = sorted(set(expected) - set(dumped.get("survived") or []))
    if dropped:
        raise ValueError(f"收集阶段有 {len(dropped)} 个应收 ID 被反选或删掉（conftest / 插件在收集钩子里改动了清单）：{dropped[:3]}")
    problems = scope_problems(root, expected, everything)
    if problems:
        raise ValueError(f"应收清单与仓库源码的静态清点对不上（收集到 {len(expected)} 个应收 ID）：{'；'.join(problems[:3])}")
    scope = static_scope(root)
    return {
        "expected": expected, "everything": everything, "coverage": _coverage(root, expected, everything),
        "scope": {
            "ok": True, "files": len(scope), "test_functions": sum(len(names) for names, _ in scope.values()),
            "historical_marked": sum(len(marked) for _, marked in scope.values()),
        },
    }


def critical_not_passed(expected: Sequence[str], outcomes: Mapping[str, str]) -> dict[str, Any]:
    """必测项（:data:`CRITICAL_FILES` 里的文件）的应收 ID 里没有实际通过的：跳过 / xfail / 失败 / 错误 / 缺料都算。"""
    ids = [nodeid for nodeid in expected if nodeid.split("::")[0] in CRITICAL_FILES]
    return {"files": sorted({nodeid.split("::")[0] for nodeid in ids}), "n_ids": len(ids), "not_passed": [nodeid for nodeid in ids if outcomes.get(nodeid) != "passed"]}


def record_problems(record: Any, *, baseline: frozenset[Finding], head: str, dirty: bool) -> list[str]:
    """一份测试记录撑不撑得起 ``Gate 1 = passed``：返回全部不符项（空列表 = 撑得起）。开始 / 结束时的提交与工作树读记录，
    消费时的提交与工作树由调用方当场查了传进来。判定只用记录里的事实（应收 ID 清单、各结果的 ID 清单、必测项清单、静态对账的结论），
    不看记录自报的 ``eligible``。"""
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
    elif not tested.get("n_expected"):
        problems.append("应收清单为空：这份记录没有经过一次可信的收集")
    else:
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
        if (tested.get("scope") or {}).get("ok") is not True:
            problems.append("应收清单没有与仓库源码的静态清点对上账（scope.ok 不为 True）")
        ran = (set(tested["expected_ids"]) - set(tested["missing"])) | set(tested["extra"])
        outcomes = dict.fromkeys(ran, "passed")  # 实跑过、又不在任何非通过清单里的 = 通过
        outcomes.update({
            nodeid: outcome
            for outcome, key in (("failed", "failed"), ("error", "errored"), ("skipped", "skipped"), ("xfailed", "xfailed"))
            for nodeid in tested.get(key) or []
        })
        critical = critical_not_passed(tested["expected_ids"], outcomes)
        if critical["not_passed"]:
            problems.append(f"必测项里有 {len(critical['not_passed'])} 个没有实际通过（跳过 / xfail / 失败 / 缺料都不算）：{critical['not_passed'][:3]}")
        if (tested.get("critical") or {}).get("not_passed") != critical["not_passed"]:
            problems.append("记录里的必测项清单与应收 ID、各结果的清单对不上")
    findings = ruff_findings("\n".join(f"{line} x" for line in record["ruff"].get("findings", [])))
    verdict = ruff_verdict(findings, baseline)
    if verdict != "ok":
        problems.append(f"Ruff 告警与锁定目录既有的基线不一致：{verdict}")
    return problems


def record_tests(root: Path, path: Path, pytest_args: Sequence[str], *, run: Runner = subprocess.run, ruff_baseline: frozenset[Finding] = RUFF_BASELINE) -> dict:
    """在当前检出上实际跑一遍 pytest 与 Ruff，把结果连同提交哈希、应收 / 实跑的测试 ID、必测项与生效配置写成测试记录（JSON）。只登记事实，
    不做判定——``eligible`` 与 ``ineligible_reasons`` 只是如实写下这份记录能不能用来声明 ``Gate 1 = passed``（判据见 :func:`record_problems`）。
    pytest 子进程一律用 :func:`child_environment` 净化过的环境；应收清单只出自一次可信收集（:func:`trusted_collection`），采不到就记收集异常。"""
    head, dirty = git_head(root), git_dirty(root)
    kind, diagnostic = classify_command(pytest_args)
    _env, facts = child_environment(root)
    record: dict[str, Any] = {
        "tool": RECORD_TOOL, "record_version": RECORD_VERSION, "kind": kind, "diagnostic_reasons": diagnostic,
        "commit": head, "dirty": dirty, "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "pytest": _pytest_version(),
                        "workers": next((pytest_args[index + 1] for index, arg in enumerate(pytest_args[:-1]) if arg == "-n"), "1"), **facts},
        "pytest": {"command": list(pytest_args)}, "ruff": {},
    }
    collected: dict[str, Any] = {}
    if kind == "official":
        try:
            collected = trusted_collection(root, run)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            collected, record["pytest"]["collection_error"] = {}, f"{type(error).__name__}: {error}"
    with tempfile.TemporaryDirectory(prefix="gate1-") as temp:
        xml = Path(temp) / "junit.xml"
        try:
            code, output = _run_pytest(root, [*pytest_args, f"--junitxml={xml}"], run)
        except (OSError, subprocess.SubprocessError) as error:
            code, output = None, f"{type(error).__name__}: {error}"
        skip_reasons: dict[str, str] = {}
        try:  # JUnit XML 还在临时目录里的时候就把实跑的测试 ID 与结果读出来
            outcomes = junit_outcomes(root, xml, skip_reasons) if xml.exists() else {}
            outcome_error = ""
        except (OSError, ValueError, ElementTree.ParseError) as error:
            outcomes, outcome_error = {}, f"实跑结果（JUnit XML）读不出：{type(error).__name__}: {error}"
    try:
        counts, summary_error = parse_pytest_summary(output), ""
    except ValueError as error:
        counts, summary_error = dict.fromkeys(COUNT_NAMES, 0), str(error)
    ran, expected = sorted(outcomes), list(collected.get("expected") or [])
    record["pytest"].update(
        exit_code=code, counts=counts, summary_error=summary_error or outcome_error, tail=output.splitlines()[-3:],
        n_expected=len(expected), n_ran=len(ran), missing=sorted(set(expected) - set(ran)), extra=sorted(set(ran) - set(expected)),
        skipped=[nodeid for nodeid in ran if outcomes[nodeid] == "skipped"],
        skipped_reasons={nodeid: skip_reasons[nodeid] for nodeid in ran if outcomes[nodeid] == "skipped"},
        xfailed=[nodeid for nodeid in ran if outcomes[nodeid] == "xfailed"], failed=[nodeid for nodeid in ran if outcomes[nodeid] == "failed"],
        errored=[nodeid for nodeid in ran if outcomes[nodeid] == "error"],
        coverage=collected.get("coverage") or {}, scope=collected.get("scope") or {"ok": False},
        critical=critical_not_passed(expected, outcomes), expected_ids=expected,
        expected_sha256=hashlib.sha256("\n".join(expected).encode("utf-8")).hexdigest(),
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
    """``--gate-1 passed`` 的依据核验：记录必须由本入口产出、是官方范围、应收 = 实跑且出自可信收集、必测项逐 ID 实际通过、退出码为零且无失败 /
    错误、提交与工作树在开始 / 结束 / 消费三个时点都对得上、Ruff 恰好只有锁定目录既有的告警。任何一项不符都拒绝（退出码 2），并说清楚缺的是什么。"""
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
    counts, pytest_block, coverage, environment = record["pytest"]["counts"], record["pytest"], record["pytest"]["coverage"], record["environment"]
    skipped = [f"{counts[name]} {name}" for name in ("skipped", "xfailed") if counts[name]]
    sanitised = environment.get("sanitised") or {}
    assert record["commit"] == record["head_end"]
    return (
        f"uv run pytest {' '.join(pytest_block['command'])} → 应收 {pytest_block['n_expected']} 个测试全部完成：{counts['passed']} passed、"
        f"0 failed、0 error" + (f"（{'、'.join(skipped)}，不计入 passed）" if skipped else "（无跳过）")
        + ("；跳过 / xfail 的原因逐条记在测试记录里" if skipped else "")
        + f"；应收清单出自一次带标记的可信收集，与 pytest 自己的反选计数和仓库源码的静态清点对账一致；其中必测项 "
        f"{pytest_block['critical']['n_ids']} 个 ID（反泄漏、资金、恢复、封存与记录器自身）全部实际通过"
        + f"；含反泄漏用例 {coverage['anti_leakage']} 条，{len(coverage['historical_only_files'])} 个测试文件整文件属于 historical 层、不在 Gate 1 档"
        + f"；提交 {record['commit'][:12]}（开始、结束与消费时都是这个提交且工作区干净，{record['recorded_at']}）"
        + (f"；给 pytest 子进程的环境去掉了会改变选择范围的 {'、'.join(sorted(sanitised))}" if sanitised else "")
        + f"；Ruff 恰好只有锁定目录 src/judge/ 既有的 "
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
