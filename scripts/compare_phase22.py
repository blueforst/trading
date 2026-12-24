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
* **Ruff**：告警逐条对照锁定目录 ``src/judge/`` 既有的 6 条 B905（含文件、行、列）——多一条、少一条、位置变一点都不行；
* **逐项结果可独立重算**（第三轮独立验收 §5）：记录里内嵌脱敏后的 JUnit XML（另在记录旁边留一份 ``*.junit.xml``），消费端只从这份 XML
  重算逐项结果，再核对记录里的每一张清单（应收 / 缺料 / 多跑 / 跳过 / xfail / 失败 / 错误 / 跳过原因 / historical / 覆盖 / 必测）、计数、
  汇总行与 SHA-256 是否都与之相符，并对着当前源码重新清点应收清单与必测范围（必测范围由通配式推出：Phase 22-FIX 家族的测试文件整体在内）。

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
RECORD_VERSION = 4  # 第三轮的记录格式：内嵌脱敏 JUnit XML + 逐项结果 + 汇总行 + historical 清单，消费端全量交叉对账（v3 在 2361867，v2 在 067816e）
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
# tests/landed_paths.py 里每一个给用例打 historical 标记的装饰器（名字以 needs_ 开头）：静态清点（static_scope）只认这份名单里的名字——
# 新增一个这样的装饰器必须同时登记在这里，否则它标记的用例会被当成「非 historical 的测试函数却不在应收里」，应收清单与源码对不上账。
# tests/test_phase22_fix_rework3_gate1.py 逐个核对：landed_paths 里以 needs_ 开头的函数名 ⊆ 这份名单，且每个都真的打上 historical 标记。
NEEDS_DECORATORS: tuple[str, ...] = ("needs_rule_sources", "needs_p14_sources", "needs_dev_window_reports")

# 必测项（返工复验 C → 第三轮）：这些测试文件里的每一个应收 ID 都必须**实际通过**——跳过 / xfail / 失败 / 缺料都不算。第一组是反泄漏与封存（反泄漏、
# 封存边界、纯规则来源核验、训练 / 测试标签边界），第二组是资金（账务、B 的风险预算、子仓回分、受限成交、订单复核、敞口观测），第三组是恢复
# （发布与读回、格落盘状态、折缓存），第四组是记录器与并行测试框架自己。会整文件依赖 torch 的用例集不在其中（没装 torch 的环境里会跳过，它们属于
# GPU 链）。
# 第三轮起必测范围由通配式推出（critical_files）：Phase 22-FIX 家族（tests/test_phase22_fix*.py，含今后新增的文件——来源隔离、恢复、记录器都在
# 这个家族里）整体在内，新增一个这样的测试文件不可能漏登记；确有可以合法跳过的用例的文件要显式写进 CRITICAL_EXEMPT 并写明原因。
CRITICAL_GLOBS: tuple[str, ...] = (
    "tests/test_anti_leakage.py", "tests/test_phase17_sealed_boundary.py", "tests/test_judge_accounting.py",
    "tests/test_phase22_budget.py", "tests/test_phase22_execution.py", "tests/test_phase18_order_review.py", "tests/test_phase18_exposure_audit.py",
    "tests/test_phase22_fix*.py",
)
CRITICAL_EXEMPT: dict[str, str] = {}  # 命中通配式、但有可以合法跳过的用例的测试文件 → 原因（空 = 没有豁免）


def critical_files(root: Path, globs: Sequence[str] = CRITICAL_GLOBS) -> tuple[str, ...]:
    """当前检出里的必测文件（:data:`CRITICAL_GLOBS` 命中的、去掉 :data:`CRITICAL_EXEMPT` 里写明原因的），按路径排序。``globs`` 只给复用本记录器的
    其他阶段入口用（阶段二十三起：本通配式加该阶段自己的测试文件，口径 K13）；缺省就是阶段二十二的现状。"""
    files: set[str] = set()
    for pattern in globs:
        files.update(path.relative_to(root).as_posix() for path in root.glob(pattern) if path.is_file())
    return tuple(sorted(files - set(CRITICAL_EXEMPT)))


CRITICAL_FILES: tuple[str, ...] = critical_files(_ROOT)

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


def desensitise(text: str, root: Path) -> str:
    """把机器相关的绝对路径换成记号后再进记录（账号名与盘上的目录结构不外泄）：检出目录 → ``[repo]``、用户目录 → ``[home]``、系统临时目录 →
    ``[tmp]``；其余字符原样。记号里不用尖括号——这份文本是 XML，要能被消费端重新解析。记录器读结果时读的就是脱敏之后的文本，与消费端重算用的是
    同一份字节。"""
    for raw, token in ((str(root), "[repo]"), (str(Path.home()), "[home]"), (tempfile.gettempdir(), "[tmp]")):
        for variant in {raw, raw.replace("\\", "/")}:
            if variant:
                text = text.replace(variant, token)
    text = re.sub(r"[A-Za-z]:[\\/]Users[\\/]!?[^\\/\s\"'<>()]+", "[home]", text)
    return re.sub(r"/home/[^/\s\"'<>()]+", "[home]", text)


def junit_outcomes(root: Path, xml: Path | str, reasons: dict[str, str] | None = None, *, known: Sequence[str] | None = None) -> dict[str, str]:
    """JUnit XML（文件路径，或已经读出来的 XML 文本）→ ``{测试 ID: 结果}``。XML 里只有点分的 ``classname``（模块路径 + 类名）与 ``name``：按「仓库里
    确实存在的 ``.py`` 文件」把 ``classname`` 还原成文件路径，拼回 pytest 的测试 ID（给了 ``known`` 时另认得出清单里的 ID——消费端的检出目录不一定
    还是记录时的那一个）。同一个测试 ID 在 XML 里只能出现一次。给了 ``reasons`` 时另收下每个跳过 / xfail 用例的原因原文（截 200 字）。"""
    document = ElementTree.parse(xml).getroot() if isinstance(xml, Path) else ElementTree.fromstring(xml)
    known = set(known) if known is not None else None
    outcomes: dict[str, str] = {}
    for case in document.iter("testcase"):
        parts = str(case.get("classname", "")).split(".")
        nodeid = None
        for size in range(len(parts), 0, -1):
            module, classes = "/".join(parts[:size]) + ".py", parts[size:]
            candidate = "::".join([module, *classes, str(case.get("name", ""))])
            if (root is not None and (root / module).is_file()) or (known is not None and candidate in known):
                nodeid = candidate
                break
        if nodeid is None:
            raise ValueError(f"JUnit XML 里的 classname 还原不出测试文件：{case.get('classname')!r}")
        if nodeid in outcomes:
            raise ValueError(f"JUnit XML 里同一个测试 ID 出现了不止一次：{nodeid}")
        tags = {child.tag for child in case}
        skipped = next((child for child in case if child.tag == "skipped"), None)
        skip_type = "" if skipped is None else str(skipped.get("type", ""))
        outcome = "error" if "error" in tags else "failed" if "failure" in tags else "xfailed" if "xfail" in skip_type else "skipped" if skipped is not None else "passed"
        outcomes[nodeid] = outcome
        if reasons is not None and skipped is not None:
            reasons[nodeid] = str(skipped.get("message", ""))[:200]
    return outcomes



def _coverage(root: Path, expected: Sequence[str], everything: Sequence[str]) -> dict[str, Any]:
    """应收的 ID 覆盖了什么（:func:`_coverage_from`，测试文件清点自当前检出）。"""
    return _coverage_from(expected, everything, sorted(path.name for path in (root / "tests").glob("test_*.py")))



MARK_NAMES = frozenset({"historical", *NEEDS_DECORATORS})  # 装饰器 / pytestmark 指向这两个名字之一 = 给用例打 historical 标记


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


def critical_not_passed(
    expected: Sequence[str], outcomes: Mapping[str, str], reasons: Mapping[str, str] | None = None, files: Sequence[str] = CRITICAL_FILES
) -> dict[str, Any]:
    """必测项（:data:`CRITICAL_FILES` 里的文件）的应收 ID 里没有实际通过的：跳过 / xfail / 失败 / 错误 / 缺料都算；``skipped`` 另收下其中因跳过 /
    xfail 而没通过的 ID 与原因原文（缺料、失败、错误不在其中）。"""
    ids = [nodeid for nodeid in expected if nodeid.split("::")[0] in files]
    not_passed = [nodeid for nodeid in ids if outcomes.get(nodeid) != "passed"]
    return {
        "files": sorted({nodeid.split("::")[0] for nodeid in ids}), "n_ids": len(ids), "not_passed": not_passed,
        "skipped": {nodeid: (reasons or {}).get(nodeid, "") for nodeid in not_passed if outcomes.get(nodeid) in ("skipped", "xfailed")},
    }


OUTCOME_NAMES = ("passed", "failed", "errors", "skipped", "xfailed")  # 与 COUNT_NAMES 同名（汇总计数里是 errors）
LIST_OF = {"failed": "failed", "errored": "error", "skipped": "skipped", "xfailed": "xfailed"}  # 记录里的清单名 → 结果名
CRITICAL_KEYS = ("files", "n_ids", "not_passed", "skipped")


def recount(outcomes: Mapping[str, str]) -> dict[str, int]:
    """逐项结果重新数出来的汇总计数（``deselected`` 只在 pytest 的汇总行里有，逐项结果里数不出来）。"""
    counts = dict.fromkeys(COUNT_NAMES, 0)
    for outcome in outcomes.values():
        counts["errors" if outcome == "error" else outcome] += 1
    return counts


def outcome_lists(outcomes: Mapping[str, str]) -> dict[str, list[str]]:
    return {name: sorted(nodeid for nodeid, outcome in outcomes.items() if outcome == code) for name, code in LIST_OF.items()}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _coverage_from(expected: Sequence[str], everything: Sequence[str], files: Sequence[str]) -> dict[str, Any]:
    covered = {nodeid.split("::")[0] for nodeid in expected}
    historical_only = [name for name in files if f"tests/{name}" not in covered and any(nodeid.startswith(f"tests/{name}::") for nodeid in everything)]
    return {
        "anti_leakage": sum(nodeid.startswith(f"{ANTI_LEAKAGE}::") for nodeid in expected), "historical_only_files": historical_only,
        "files_without_tests": [name for name in files if f"tests/{name}" not in covered and name not in historical_only],
    }


def _count_text(counts: Mapping[str, int]) -> str:
    return "、".join(f"{name} {counts[name]}" for name in OUTCOME_NAMES)


def reconciliation_problems(record: dict[str, Any], *, root: Path | None, critical: Sequence[str] | None = None) -> list[str]:
    """「应收 = 实跑」那一半的全量交叉对账（第三轮独立验收 §5）。逐项结果**只**从记录里留档的脱敏 JUnit XML 重算——不再拿「实跑过、又不在任何
    非通过清单里」去推定通过；然后看记录里的每一张清单（应收 / 缺料 / 多跑 / 跳过 / xfail / 失败 / 错误 / 跳过原因 / historical / 覆盖 / 必测）、
    计数、汇总行、各清单的 SHA-256 是不是都与重算结果相符，任何一处对不上都是不符项。给了 ``root``（检出里确实有测试树）时，另对着当前源码把
    应收清单、静态清点与必测范围重新清点一遍（必测范围的通配式 ``critical`` 缺省是阶段二十二的现状）。"""
    globs = CRITICAL_GLOBS if critical is None else critical
    tested = record["pytest"]
    counts = tested["counts"]
    problems: list[str] = []
    expected = tested["expected_ids"]
    if expected != sorted(set(expected)):
        problems.append("应收 ID 清单里有重复、或没有按字典序排好")
    if len(expected) != tested["n_expected"]:
        problems.append(f"应收 ID 清单有 {len(expected)} 个，登记的应收个数却是 {tested['n_expected']}")
    if tested.get("expected_sha256") != _sha256("\n".join(expected)):
        problems.append("应收 ID 清单与登记的 SHA-256 对不上")
    xml = tested.get("junit_xml")
    if not xml:
        return [*problems, "记录里没有留档的 JUnit XML（逐项结果无法独立重算）"]
    reasons: dict[str, str] = {}
    try:
        outcomes = junit_outcomes(root, xml, reasons, known=[*expected, *(tested.get("extra") or [])])
    except (ValueError, ElementTree.ParseError) as error:
        return [*problems, f"记录里留档的 JUnit XML 读不出（逐项结果无法独立重算）：{type(error).__name__}: {error}"]
    if tested.get("junit_sha256") != _sha256(xml):
        problems.append("留档的 JUnit XML 与登记的 SHA-256 对不上（XML 被改过）")
    if tested.get("outcomes") != outcomes:
        problems.append("记录里的逐项结果清单与 JUnit XML 重算的对不上")
    ran = sorted(outcomes)
    if tested["n_ran"] != len(ran):
        problems.append(f"登记的实跑个数（{tested['n_ran']}）与 JUnit XML 里的测试 ID 个数（{len(ran)}）对不上")
    missing, extra = sorted(set(expected) - set(ran)), sorted(set(ran) - set(expected))
    if tested["missing"] != missing:
        problems.append("记录里的缺料清单与应收 ID、JUnit XML 里的测试 ID 对不上")
    elif missing:
        problems.append(f"应收 {len(expected)} 个测试里有 {len(missing)} 个没有完成（缺料）：{missing[:3]}")
    if tested["extra"] != extra:
        problems.append("记录里的「不在应收清单」清单与应收 ID、JUnit XML 里的测试 ID 对不上")
    elif extra:
        problems.append(f"实跑的测试里有 {len(extra)} 个不在应收清单里：{extra[:3]}")
    lists = outcome_lists(outcomes)
    for name, nodeids in lists.items():
        if tested.get(name) != nodeids:
            problems.append(f"记录里的 {name} 清单与 JUnit XML 重算的对不上（重算 {len(nodeids)} 个，记录 {len(tested.get(name) or [])} 个）")
    fresh = recount(outcomes)
    if any(counts[name] != fresh[name] for name in OUTCOME_NAMES):
        problems.append(f"汇总行的计数（{_count_text(counts)}）与 JUnit XML 重算的逐项结果（{_count_text(fresh)}）对不上")
    if not tested.get("summary_line"):
        problems.append("记录里没有 pytest 的汇总行")
    else:
        try:
            if parse_pytest_summary(tested["summary_line"]) != counts:
                problems.append("登记的汇总行与计数对不上")
        except ValueError as error:
            problems.append(f"登记的汇总行不是汇总行：{error}")
    wanted = {nodeid: reasons[nodeid] for nodeid in (*lists["skipped"], *lists["xfailed"]) if nodeid in reasons}
    if tested.get("skipped_reasons") != wanted:
        problems.append("记录里的跳过原因与 JUnit XML 里的对不上（跳过 / xfail 的每一个 ID 都要带原因原文）")
    historical = tested.get("historical_ids")
    everything: list[str] = []
    if historical is None:
        problems.append("记录里没有反选的 historical ID 清单")
    else:
        everything = sorted([*expected, *historical])
        files = sorted(path.name for path in (root / "tests").glob("test_*.py")) if root is not None else []
        coverage = _coverage_from(expected, everything, files)
        # 消费时拿不到测试树（检出的目录结构变了）就只核「反泄漏用例数」；拿得到时连「哪些文件整文件属于 historical 层」「哪些文件没有用例」一起核
        keys = ("anti_leakage", "historical_only_files", "files_without_tests") if root is not None else ("anti_leakage",)
        if any(tested["coverage"].get(key) != coverage[key] for key in keys):
            problems.append("记录里的覆盖情况与应收 / historical ID 清单（或当前检出的测试文件）对不上")
        if tested.get("n_everything") != len(everything) or len(set(everything)) != len(everything):
            problems.append("收集到的全部 ID 个数与应收 + historical 两张清单对不上（或两张清单有重叠）")
        if tested.get("everything_sha256") != _sha256("\n".join(everything)):
            problems.append("收集到的全部 ID 与登记的 SHA-256 对不上")
    coverage = tested["coverage"]
    if not coverage["anti_leakage"]:
        problems.append("应收清单里没有反泄漏用例（tests/test_anti_leakage.py）")
    if coverage["files_without_tests"]:
        problems.append(f"这些测试文件既没有应收用例、也不属于 historical 层：{coverage['files_without_tests'][:5]}")
    scope = tested.get("scope") or {}
    if scope.get("ok") is not True:
        problems.append("应收清单没有与仓库源码的静态清点对上账（scope.ok 不为 True）")
    if root is not None and historical is not None:
        now = static_scope(root)
        if {key: scope.get(key) for key in ("files", "test_functions", "historical_marked")} != {
            "files": len(now), "test_functions": sum(len(names) for names, _ in now.values()), "historical_marked": sum(len(marked) for _, marked in now.values())
        }:
            problems.append("记录里的静态清点与对着当前源码重新清点的结果对不上")
        if faults := scope_problems(root, expected, everything):
            problems.append(f"应收清单与当前源码的静态清点对不上：{'；'.join(faults[:2])}")
    critical = critical_not_passed(expected, outcomes, reasons, critical_files(root if root is not None else _ROOT, globs))
    stored = tested.get("critical") or {}
    if {key: stored.get(key) for key in CRITICAL_KEYS} != critical:
        problems.append("记录里的必测项清单与应收 ID、JUnit XML 重算的逐项结果（或当前检出的必测范围）对不上")
    if critical["not_passed"]:
        problems.append(f"必测项里有 {len(critical['not_passed'])} 个没有实际通过（跳过 / xfail / 失败 / 缺料都不算）：{critical['not_passed'][:3]}")
    return problems


def record_problems(
    record: Any, *, baseline: frozenset[Finding], head: str, dirty: bool, root: Path | None = None, sidecar: Path | None = None,
    tool: str | None = None, critical: Sequence[str] | None = None,
) -> list[str]:
    """一份测试记录撑不撑得起 ``Gate 1 = passed``：返回全部不符项（空列表 = 撑得起）。开始 / 结束时的提交与工作树读记录，消费时的提交与工作树
    由调用方当场查了传进来；``root`` 给出时（检出里确实有测试树）另对着当前源码重新清点，``sidecar`` 给出时（记录旁边留档的 JUnit XML 还在）
    另核对它与记录里内嵌的是同一份。判定只用记录里能相互对账的事实——应收 ID 清单、留档的脱敏 JUnit XML（逐项结果从这里独立重算）、各结果的
    ID 清单、计数与汇总行、必测项清单、静态对账的结论——不看记录自报的 ``eligible``。``tool`` / ``critical``（产出记录的入口名、必测范围的通配式）
    只给复用本记录器的其他阶段入口用，缺省是阶段二十二自己的。"""
    producer = RECORD_TOOL if tool is None else tool
    if not isinstance(record, dict) or record.get("tool") != producer or record.get("record_version") != RECORD_VERSION:
        return [f"不是 {producer} 产出的第 {RECORD_VERSION} 版测试记录"]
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
        problems += reconciliation_problems(record, root=root if root is not None and (root / ANTI_LEAKAGE).is_file() else None, critical=critical)
    if sidecar is not None:
        try:
            if sidecar.read_text(encoding="utf-8") != tested.get("junit_xml"):
                problems.append(f"记录旁边留档的 JUnit XML（{sidecar.name}）与记录里内嵌的不是同一份")
        except OSError as error:
            problems.append(f"记录旁边留档的 JUnit XML（{sidecar.name}）读不出：{type(error).__name__}: {error}")
    findings = ruff_findings("\n".join(f"{line} x" for line in record["ruff"].get("findings", [])))
    verdict = ruff_verdict(findings, baseline)
    if verdict != "ok":
        problems.append(f"Ruff 告警与锁定目录既有的基线不一致：{verdict}")
    return problems


def record_tests(
    root: Path, path: Path, pytest_args: Sequence[str], *, run: Runner = subprocess.run, ruff_baseline: frozenset[Finding] = RUFF_BASELINE,
    tool: str | None = None, critical: Sequence[str] | None = None,
) -> dict:
    """在当前检出上实际跑一遍 pytest 与 Ruff，把结果连同提交哈希、应收 / 实跑的测试 ID、逐项结果、脱敏后的 JUnit XML（内嵌进记录，另在记录旁边
    留一份 ``*.junit.xml``）、必测项与生效配置写成测试记录（JSON）。只登记事实，不做判定——``eligible`` 与 ``ineligible_reasons`` 只是如实写下这份
    记录能不能用来声明 ``Gate 1 = passed``（判据见 :func:`record_problems`）。pytest 子进程一律用 :func:`child_environment` 净化过的环境；
    应收清单只出自一次可信的收集（:func:`trusted_collection`），采不到就记收集异常。``tool`` / ``critical`` 是产出记录的入口名与必测范围的
    通配式（复用本记录器的其他阶段入口给；缺省 = 阶段二十二自己的），记进记录的 ``tool`` 与必测项清单都按它们算。"""
    producer, globs = RECORD_TOOL if tool is None else tool, CRITICAL_GLOBS if critical is None else critical
    head, dirty = git_head(root), git_dirty(root)
    kind, diagnostic = classify_command(pytest_args)
    _env, facts = child_environment(root)
    record: dict[str, Any] = {
        "tool": producer, "record_version": RECORD_VERSION, "kind": kind, "diagnostic_reasons": diagnostic,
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
        junit = ""
        try:  # JUnit XML 还在临时目录里的时候就读出来并脱敏：逐项结果从脱敏后的文本读，消费端重算用的是同一份字节
            junit = desensitise(xml.read_text(encoding="utf-8"), root) if xml.exists() else ""
            outcomes = junit_outcomes(root, junit, skip_reasons) if junit else {}
            outcome_error = ""
        except (OSError, ValueError, ElementTree.ParseError) as error:
            outcomes, outcome_error = {}, f"实跑结果（JUnit XML）读不出：{type(error).__name__}: {error}"
    try:
        counts, summary_error = parse_pytest_summary(output), ""
    except ValueError as error:
        counts, summary_error = dict.fromkeys(COUNT_NAMES, 0), str(error)
    lines = [line.strip().strip("=").strip() for line in output.splitlines() if line.strip()]
    ran, expected = sorted(outcomes), list(collected.get("expected") or [])
    historical_ids = sorted(set(collected.get("everything") or []) - set(expected))
    everything = sorted([*expected, *historical_ids])
    files = critical_files(root, globs)
    record["pytest"].update(
        exit_code=code, counts=counts, summary_error=summary_error or outcome_error, summary_line=lines[-1] if lines else "", tail=output.splitlines()[-3:],
        n_expected=len(expected), n_ran=len(ran), missing=sorted(set(expected) - set(ran)), extra=sorted(set(ran) - set(expected)),
        skipped=[nodeid for nodeid in ran if outcomes[nodeid] == "skipped"],
        skipped_reasons={nodeid: skip_reasons[nodeid] for nodeid in ran if outcomes[nodeid] in ("skipped", "xfailed") and nodeid in skip_reasons},
        xfailed=[nodeid for nodeid in ran if outcomes[nodeid] == "xfailed"], failed=[nodeid for nodeid in ran if outcomes[nodeid] == "failed"],
        errored=[nodeid for nodeid in ran if outcomes[nodeid] == "error"],
        outcomes=dict(sorted(outcomes.items())), junit_xml=junit, junit_sha256=_sha256(junit) if junit else None,
        coverage=collected.get("coverage") or {}, scope=collected.get("scope") or {"ok": False},
        historical_ids=historical_ids, n_everything=len(everything), everything_sha256=_sha256("\n".join(everything)),
        critical=critical_not_passed(expected, outcomes, skip_reasons, files), expected_ids=expected,
        expected_sha256=_sha256("\n".join(expected)),
    )
    record.update(head_end=git_head(root), dirty_end=git_dirty(root))
    try:
        linted = run(["uvx", "ruff", "check", "--output-format", "concise", "."], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        findings = ruff_findings((linted.stdout or "") + (linted.stderr or ""))
        record["ruff"] = {"status": ruff_verdict(findings, ruff_baseline) if linted.returncode in (0, 1) else "error", "exit_code": linted.returncode,
                          "findings": [f"{p}:{line}:{col}: {code}" for p, line, col, code in findings]}
    except (OSError, ValueError) as error:  # uvx 不在 PATH 上等：Ruff 没有跑，不能当作通过
        record["ruff"] = {"status": "unavailable", "exit_code": None, "findings": [], "error": f"{type(error).__name__}: {error}"}
    ineligible = record_problems(
        record, baseline=ruff_baseline, head=record["head_end"], dirty=record["dirty_end"],
        root=root if (root / ANTI_LEAKAGE).is_file() else None, tool=tool, critical=critical,
    )
    record.update(eligible=not ineligible, ineligible_reasons=ineligible)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if junit:  # 留档：与记录里内嵌的是同一份字节，验收方可以拿它独立重算
        path.with_suffix(".junit.xml").write_text(junit, encoding="utf-8", newline="\n")
    return record

def _pytest_version() -> str:
    import pytest

    return pytest.__version__


def load_test_record(
    root: Path, path: Path, *, ruff_baseline: frozenset[Finding] = RUFF_BASELINE, tool: str | None = None, critical: Sequence[str] | None = None,
) -> dict:
    """``--gate-1 passed`` 的依据核验：记录必须由本入口产出、是官方范围、应收 = 实跑且出自可信收集、逐项结果与各张清单 / 计数 / 汇总行 / 必测范围
    全部与留档的脱敏 JUnit XML 重算的结果相符（并对着当前源码重新清点）、退出码为零且无失败 / 错误、提交与工作树在开始 / 结束 / 消费三个时点都
    对得上、Ruff 恰好只有锁定目录既有的告警。任何一项不符都拒绝（退出码 2），并说清楚缺的是什么。``tool`` / ``critical`` 与 :func:`record_tests`
    同义（复用本记录器的其他阶段入口给；缺省 = 阶段二十二自己的）。"""
    producer = RECORD_TOOL if tool is None else tool
    if not path.exists():
        refuse(f"Gate 1 = passed 需要真实测试记录：{path.as_posix()} 不在（先跑 {producer}）")
    sidecar = path.with_suffix(".junit.xml")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        problems = record_problems(
            record, baseline=ruff_baseline, head=git_head(root), dirty=git_dirty(root), sidecar=sidecar if sidecar.exists() else None,
            tool=tool, critical=critical,
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        problems = [f"{path.as_posix()} 不是 {producer} 产出的完整测试记录（{type(error).__name__}: {error}）"]
    if problems:
        refuse("测试记录不能用来声明 Gate 1 = passed：\n  - " + "\n  - ".join(problems))
    return record


def gate_note(record: dict, tool: str | None = None) -> str:
    producer = RECORD_TOOL if tool is None else tool
    counts, pytest_block, coverage, environment = record["pytest"]["counts"], record["pytest"], record["pytest"]["coverage"], record["environment"]
    skipped = [f"{counts[name]} {name}" for name in ("skipped", "xfailed") if counts[name]]
    sanitised = environment.get("sanitised") or {}
    assert record["commit"] == record["head_end"]
    return (
        f"uv run pytest {' '.join(pytest_block['command'])} → 应收 {pytest_block['n_expected']} 个测试全部完成：{counts['passed']} passed、"
        f"0 failed、0 error" + (f"（{'、'.join(skipped)}，不计入 passed）" if skipped else "（无跳过）")
        + ("；跳过 / xfail 的原因逐条记在测试记录里" if skipped else "")
        + f"；应收清单出自一次带标记的可信收集，与 pytest 自己的反选计数和仓库源码的静态清点对账一致；逐项结果由测试记录里留档的脱敏 JUnit XML"
        f"独立重算，与应收 ID、各结果清单、汇总行计数、必测范围逐项相符；其中必测项 "
        f"{pytest_block['critical']['n_ids']} 个 ID（反泄漏、资金、恢复、封存与记录器自身）全部实际通过"
        + f"；含反泄漏用例 {coverage['anti_leakage']} 条，{len(coverage['historical_only_files'])} 个测试文件整文件属于 historical 层、不在 Gate 1 档"
        + f"；提交 {record['commit'][:12]}（开始、结束与消费时都是这个提交且工作区干净，{record['recorded_at']}）"
        + (f"；给 pytest 子进程的环境去掉了会改变选择范围的 {'、'.join(sorted(sanitised))}" if sanitised else "")
        + f"；Ruff 恰好只有锁定目录 src/judge/ 既有的 "
        f"{len(ruff_findings(chr(10).join(f'{line} x' for line in record['ruff']['findings'])))} 条 B905；测试记录 {producer} 产出"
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
