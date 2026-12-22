#!/usr/bin/env python
"""阶段二十二横向对比与实验报告入口（docs/PHASE22_REGISTER.md 第 6 ~ 7 节）。

只读已落盘的产物：78 个格的入库汇总与配置快照（``reports/indep_ai/phase22_execution_stability/runs/``）、A 路径连续数量与 P1 的入库汇总
（``p21_g03_f03_db06`` / ``p20_t2_db06`` / ``p21_g03_f03`` / ``p22_r1_six`` / ``p22_r2_six``）、Phase 19 的 P0 重放汇总（新基线 G2-0 与 ``C0-seq``）、
``p13a_base`` 的入库汇总、P0-A 的 ``p0a_divergence.json``、各格基准档的本地账本 / 成交明细（防空仓清单，读前交叉核对）、``T3_ASVOL`` 的
本地逐日净值（相关性，来源与物理边界先核验；不合规即记「T3 相关性缺证」）与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、
不改任何阈值，写 ``reports/indep_ai/phase22_execution_stability/comparison.md`` 与 ``.json``：首页四问（种子差异在哪一步被放大、统一账户
分批执行扣费后改善了多少、1,000 U 实际有多少订单受阻、多时点奖励与选轮各自的增量）、建议清单、登记对照的配对 Bootstrap、G2 六项两套
参照 + 第七项观察门槛 + 6 相位下限、各路径细节与口径说明。

Gate 1 不再是一句随手传参的结论（阶段二十二-FIX P2）：``--gate-1 passed`` 必须同时给 ``--test-record``——一份由本入口
``--record-tests`` 在**当前提交**上实际跑出来的测试记录（pytest 汇总行、Ruff 结果、提交哈希、工作区是否干净）。记录登记的提交不等于
当前 ``HEAD``、工作区有未提交的代码改动、有失败 / 错误、或 Ruff 有锁定目录 ``src/judge/`` 既有 6 条 B905 之外的告警，一律拒绝声明
``passed``。``failed`` / ``unknown`` 照旧可以只给依据原文（保守方向）。``skipped`` 不计入 ``passed``，依据原文里分开写。

用法：
    uv run python scripts/compare_phase22.py                                   # 不声明 Gate 1（unknown）
    uv run python scripts/compare_phase22.py --record-tests outputs/_gate1.json -- -n 3 --dist loadgroup -m "not historical"
    uv run python scripts/compare_phase22.py --gate-1 passed --test-record outputs/_gate1.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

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
CODE_PATHS = ("src", "scripts", "tests", "configs", "pyproject.toml", "uv.lock")  # 工作区是否干净只看代码与配置（报告 / 文档的改动不算）
COUNT_NAMES = ("passed", "failed", "errors", "skipped", "xfailed", "xpassed", "deselected")
COUNT_WORD = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b")
RUFF_FINDING = re.compile(r"^(.+?):\d+:\d+: ([A-Z]+[0-9]+) ", re.MULTILINE)
RUFF_BASELINE = ("B905", "src/judge/")  # 锁定目录里既有的 6 条 B905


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


def ruff_findings(text: str) -> list[tuple[str, str]]:
    """``ruff check --output-format concise`` 的输出 → ``(仓库相对路径, 规则代号)`` 列表。"""
    return [(match.group(1).replace("\\", "/").removeprefix("./"), match.group(2)) for match in RUFF_FINDING.finditer(text)]


def ruff_verdict(findings: list[tuple[str, str]]) -> str:
    """"ok" = 只有锁定目录里既有的 B905；否则列出其余告警（零新增告警才算过）。"""
    extra = sorted(f"{path}:{code}" for path, code in findings if not (code == RUFF_BASELINE[0] and path.startswith(RUFF_BASELINE[1])))
    return "ok" if not extra else "新增告警：" + "、".join(extra[:10]) + ("…" if len(extra) > 10 else "")


# pytest 子进程的启动方式（Windows）：标准流给真实的文件 / 空句柄，无窗口、独立进程组。入口从没有控制台的 pythonw 启动（长任务防控制台
# 关闭事件）时，用管道接收输出再由 xdist 控制器给 worker 复制句柄，会以 INTERNALERROR OSError [WinError 6] 崩掉（2026-12-23 实测两次、
# 只传 stdin=DEVNULL 仍会复现）；同一个口径的无窗口启动在本机的并行测试上一直稳定。
DETACHED = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}


def record_tests(root: Path, path: Path, pytest_args: list[str], *, run=subprocess.run) -> dict:
    """在当前检出上实际跑一遍 pytest 与 Ruff，把结果连同提交哈希写成测试记录（JSON）。只登记事实，不做判定。"""
    head, dirty = git_head(root), git_dirty(root)
    command = [sys.executable, "-m", "pytest", *pytest_args]
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace", newline="\n") as stream:
        tested = run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **DETACHED)
        stream.seek(0)
        output = stream.read()
    try:
        counts, summary_error = parse_pytest_summary(output), ""
    except ValueError as error:
        counts, summary_error = dict.fromkeys(COUNT_NAMES, 0), str(error)
    try:
        linted = run(["uvx", "ruff", "check", "--output-format", "concise", "."], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        findings = ruff_findings((linted.stdout or "") + (linted.stderr or ""))
        ruff_block = {"status": "error" if linted.returncode not in (0, 1) else ruff_verdict(findings), "exit_code": linted.returncode, "findings": [f"{p}: {c}" for p, c in findings]}
    except (OSError, ValueError) as error:  # uvx 不在 PATH 上等：Ruff 没有跑，不能当作通过
        ruff_block = {"status": "unavailable", "exit_code": None, "findings": [], "error": f"{type(error).__name__}: {error}"}
    record = {
        "tool": RECORD_TOOL, "commit": head, "dirty": dirty, "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pytest": {"command": list(pytest_args), "exit_code": tested.returncode, "counts": counts, "summary_error": summary_error, "tail": output.splitlines()[-3:]},
        "ruff": ruff_block,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record


def load_test_record(root: Path, path: Path) -> dict:
    """``--gate-1 passed`` 的依据核验：记录必须由本入口产出、登记的提交等于当前 ``HEAD``、当时工作区干净、pytest 无失败 / 错误且确有通过项、
    Ruff 只有锁定目录既有告警。任何一项不符都拒绝（退出码 2），并说清楚缺的是什么。"""
    if not path.exists():
        refuse(f"Gate 1 = passed 需要真实测试记录：{path.as_posix()} 不在（先跑 scripts/compare_phase22.py --record-tests）")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        tested, linted, counts = record["pytest"], record["ruff"], dict(record["pytest"]["counts"])
        well_formed = record.get("tool") == RECORD_TOOL and all(name in counts for name in COUNT_NAMES) and "status" in linted and "findings" in linted
    except (ValueError, KeyError, TypeError, AttributeError):
        well_formed = False
    if not well_formed:
        refuse(f"{path.as_posix()} 不是 {RECORD_TOOL} 产出的完整测试记录")
    head = git_head(root)
    if record.get("commit") != head:
        refuse(f"测试记录登记的提交 {str(record.get('commit'))[:12]} 不是当前检出的 HEAD {head[:12]}：代码变了，在当前提交上重新跑一遍再登记")
    if record.get("dirty"):
        refuse("测试记录是在有未提交代码改动的工作区上跑出来的：先提交，再在干净的检出上重新登记")
    if counts["failed"] or counts["errors"] or tested["summary_error"] or not counts["passed"]:
        refuse(f"测试记录里有失败 / 错误或没有通过项（{counts}；{tested['summary_error']}）：不能声明 Gate 1 = passed")
    if linted["status"] != "ok":
        refuse(f"测试记录里的 Ruff 结论不是仅余锁定目录既有告警：{linted['status']}")
    return record


def gate_note(record: dict) -> str:
    counts, pytest_block = record["pytest"]["counts"], record["pytest"]
    skipped = [f"{counts[name]} {name}" for name in ("skipped", "xfailed", "deselected") if counts[name]]
    n_baseline = sum(1 for item in record["ruff"]["findings"] if item.endswith(": B905"))
    return (
        f"uv run pytest {' '.join(pytest_block['command'])} → {counts['passed']} passed、0 failed、0 error"
        + (f"（{'、'.join(skipped)}，不计入 passed）" if skipped else "（无跳过）")
        + f"；提交 {record['commit'][:12]}（干净检出，{record['recorded_at']}）；Ruff 仅锁定目录 src/judge/ 既有 {n_baseline} 条 B905"
        "；测试记录 scripts/compare_phase22.py --record-tests 产出"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十二 千 U 永续合约执行与 AI 稳定性修复的横向对比")
    parser.add_argument(
        "--gate-1", choices=("passed", "failed", "unknown"), default="unknown",
        help="Gate 1 的结论；passed 必须同时给 --test-record（在当前提交上实际跑出来的测试记录），依据原文由记录自动生成",
    )
    parser.add_argument("--gate-1-note", default="", help="只用于 failed / unknown 的依据原文；passed 不接受手写的依据")
    parser.add_argument("--test-record", type=Path, default=None, help="--record-tests 产出的测试记录（JSON）")
    parser.add_argument("--record-tests", type=Path, default=None, metavar="PATH", help="在当前检出上实际跑 pytest 与 Ruff，把结果写成测试记录（不生成报告）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="--record-tests 时写在 -- 之后、原样传给 pytest 的参数")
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
        print(f"测试记录 {args.record_tests.as_posix()}：提交 {record['commit'][:12]}（{'有未提交改动' if record['dirty'] else '干净检出'}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}")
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
