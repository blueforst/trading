#!/usr/bin/env python
"""阶段三十三横向对比与一页决策摘要入口（docs/PHASE33_REGISTER.md 口径 K33-8 / K33-9）。

只读已落盘的产物：Track 1B 的 16 场过滤器矩阵、Track 1A 的四场连续联合运行、Track 2A / 2B 的 10 个零重训格。不重跑训练、不调参、
不改任何阈值；写 reports/joint/phase33_smallcap_perp/comparison.md 与 .json。消费的每一格先过完成标记 + SHA-256 校验（P0-2 fail-closed），
失败即非零退出且不覆盖上一版正式报告。

用法：
    uv run python scripts/compare_phase33.py --record-tests outputs/_gate1/p33_rework2.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase33.py --gate-1 passed --test-record outputs/_gate1/p33_rework2.json
    uv run python scripts/compare_phase33.py --gate-1 unknown --gate-1-note "<依据原文>"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import compare_phase22 as gate  # noqa: E402
from scripts import compare_phase32 as previous  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402
from src.joint import compare_p33 as cp33  # noqa: E402

RECORD_TOOL = "scripts/compare_phase33.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase33_smallcap.py", "tests/test_phase32_hardening.py", "tests/test_phase33_rework2.py")  # 返工 01 / 二次返工 V2：新测试文件进必测范围


def summary_text(data: dict[str, Any]) -> list[str]:
    passed = [cid for cid, g in data["gates"].items() if g["passed"]]
    jg = data["joint_gate"]
    return [
        f"K_SC_AI33 过线候选：{passed or '无'}（共 {len(data['gates'])} 格受检）；p33_tcn_zscore 0.08% 净夏普 {data['tcn_bar']['sharpe']:.4f} → {'过线' if data['tcn_bar']['passed'] else '不过线'}。",
        f"K_SMALLCAP_JOINT33 五项标准：{jg['n_passed']} / {len(jg['criteria'])} 过线（{'PASS' if jg['passed'] else 'FAIL'}）；累计修正保守胜负 Q_v3_perp {jg['conservative']['wins']} 胜 / {jg['conservative']['losses']} 负；封存核验{'零越界' if data['sealed'] else '未通过'}。",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段三十三 千 U 级纯永续实盘化与小资金专属增益的横向对比与一页决策摘要")
    parser.add_argument("--gate-1", choices=("passed", "failed", "unknown"), default="unknown")
    parser.add_argument("--gate-1-note", default="")
    parser.add_argument("--test-record", type=Path, default=None)
    parser.add_argument("--record-tests", type=Path, default=None, metavar="PATH")
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = Path(args.root)
    if args.record_tests is not None:
        pytest_args = [arg for arg in args.pytest_args if arg != "--"]
        if not pytest_args:
            gate.refuse("--record-tests 需要给 pytest 的参数（写在 -- 之后）")
        record = gate.record_tests(root, args.record_tests, pytest_args, tool=RECORD_TOOL, critical=CRITICAL_GLOBS)
        kind_text = "官方范围" if record["kind"] == "official" else "诊断记录（不能声明 passed）"
        tree_text = "有未提交改动" if record["dirty"] else "干净检出"
        print(f"测试记录 {args.record_tests.as_posix()}：{kind_text}，提交 {record['commit'][:12]}（{tree_text}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}")
        for reason in record["ineligible_reasons"]:
            print(f"  不能用来声明 passed：{reason}")
        return 0
    gate_1, gate_1_note = args.gate_1, args.gate_1_note
    if gate_1 == "passed":
        if args.gate_1_note:
            gate.refuse("Gate 1 = passed 的依据只能来自测试记录（--test-record），不接受手写的 --gate-1-note")
        if args.test_record is None:
            gate.refuse(f"Gate 1 = passed 需要真实测试记录：先跑 {RECORD_TOOL}，再用 --test-record 指向它")
        gate_1_note = gate.gate_note(gate.load_test_record(root, args.test_record, tool=RECORD_TOOL, critical=CRITICAL_GLOBS), tool=RECORD_TOOL)
    elif args.test_record is not None:
        gate.refuse("--test-record 只与 --gate-1 passed 同时给；failed / unknown 的依据写在 --gate-1-note")
    built = cp33.build_p33_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp33.OUT_DIR))
    for line in summary_text(built["data"]):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
