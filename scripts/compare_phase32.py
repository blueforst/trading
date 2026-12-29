#!/usr/bin/env python
"""阶段三十二横向对比与一页决策摘要入口（docs/PHASE32_REGISTER.md 第 1 ~ 3 节、规格书第 6 ~ 7 节；口径 K32-8 / K32-11 / K32-12）。

只读已落盘的产物：Track 1A 的多批格与小资金离散格、Track 1B 的暴跌防线格及逐单明细、Track 2 的 ``p32_mlp_asym_ls`` 与派生格、Track 3 的
``p32_tcn_ca`` 与融合格、条件触发的 ``Q_v4`` 联合运行、阶段二十三 / 二十八的入库参照与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、
不调参、不改任何阈值，写 ``reports/joint/phase32_arch_breakthrough/comparison.md`` 与 ``.json``。

Gate 1 的测试记录：复用 ``scripts/compare_phase22.py`` 的记录器与核验器——同一份代码，只换产出记录的入口名与必测范围的通配式（阶段三十一-B 的
必测范围加 ``tests/test_phase32_*.py``）。

用法：
    uv run python scripts/compare_phase32.py --record-tests outputs/_gate1/p32.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase32.py --gate-1 passed --test-record outputs/_gate1/p32.json
    uv run python scripts/compare_phase32.py --gate-1 unknown --gate-1-note "<依据原文>"            # 没有测试记录时只能 unknown / failed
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
from scripts import compare_phase31b as previous  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402
from src.joint import compare_p32 as cp  # noqa: E402

RECORD_TOOL = "scripts/compare_phase32.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase32_*.py")  # 必测范围：阶段三十一-B 的必测范围加本阶段的测试文件


def summary_text(data: dict[str, Any]) -> list[str]:
    """终端里另打印的判决行（全部用报告的 data 插值）。"""
    tranche, selloff, plan = data["tranche"]["gate"], data["selloff"]["gate"], data["track4"]["plan"]
    asym = (data["asym"].get("gate") or {})
    tcn = (data["tcn"].get("gate") or {})
    return [
        f"K_TRANCHE32 过线 {tranche['n_passed']} / 2（Tranche_best {tranche.get('Tranche_best') or '无'}）；K_SELLOFF32 过线 {selloff['n_passed']} / 2（Selloff_best {selloff.get('Selloff_best') or '无'}）；"
        f"K_ASYM32 {'过线' if asym.get('passed') else '不过线' if asym else '未落盘'}（单腿 {asym.get('standalone_passed') or '无'}、融合 {asym.get('blend_passed') or '无'}）；"
        f"K_BLEND3_32 {'过线' if tcn.get('passed') else '不过线' if tcn else '未落盘'}；封存核验{'零越界' if data['sealed'] else '未通过'}。",
        f"Track 4：过线轨 {plan['legs'] or '无'} → {data['track4'].get('verdict') or '待跑'}。",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段三十二 多批分时与暴跌防线、多空解耦与挤空风控、原始序列 TCN 第三家族的横向对比与一页决策摘要")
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
            gate.refuse("--record-tests 需要给 pytest 的参数（写在 -- 之后）")
        record = gate.record_tests(root, args.record_tests, pytest_args, tool=RECORD_TOOL, critical=CRITICAL_GLOBS)
        kind_text = "官方范围" if record["kind"] == "official" else "诊断记录（不能声明 passed）"
        tree_text = "有未提交改动" if record["dirty"] else "干净检出"
        print(
            f"测试记录 {args.record_tests.as_posix()}：{kind_text}，"
            f"提交 {record['commit'][:12]}（{tree_text}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}"
        )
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
    built = cp.build_p32_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp.OUT_DIR))
    for line in summary_text(built["data"]):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
