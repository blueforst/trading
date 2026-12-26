#!/usr/bin/env python
"""阶段二十五横向对比与实验报告入口（docs/PHASE25_REGISTER.md 第 6 节、规格书第 5 节）。

只读已落盘的产物：Track 1 的两场中市值 LightGBM 汇总与六个零重训格、Track 2 的三场短周期 LightGBM 汇总与两个零重训格、Track 3 的三场 5 年 Carry 汇总与
各成本档的逐小时账本、Track 4 条件触发的联合统一账户 Q_v3 运行，以及阶段二十三 / 二十四的入库参照和 21 折开发池的入库汇总（DSR 试验池）。
不重跑训练、不调参、不改任何阈值，写 ``reports/joint/phase25_orthogonal_pillars/comparison.md`` 与 ``.json``。

条件触发（K_MID / K_SHORT / K_CARRY）在报告里按落盘的汇总重算并与落盘的触发判定逐项核对：未触发却落了条件运行、达触发却没有跑齐，都拒绝生成报告。

``--carry-report`` 只做 Track 3 的一步：三场 Carry 落盘之后立刻写 ``reports/carry/phase25_carry_5y/{segments.md,segments.json,trigger.json}``
（只写一次；K_CARRY 的机械判定决定联合运行 ``p25_q3_carry_v2`` 是否触发）。

Gate 1 的测试记录：复用 ``scripts/compare_phase22.py`` 的记录器与核验器——同一份代码，只换产出记录的入口名与必测范围的通配式（阶段二十四的必测范围加
``tests/test_phase25_*.py``）。判据与阶段二十二-FIX 第三轮起相同（官方范围、应收 = 实跑、应收出自可信收集、必测项逐 ID 实际通过、提交与工作树在
开始 / 结束 / 消费三个时点一致、Ruff 恰好只有锁定目录既有的告警、留档的脱敏 JUnit XML 可独立重算）。

用法：
    uv run python scripts/compare_phase25.py --carry-report
    uv run python scripts/compare_phase25.py --gate-1 passed --test-record outputs/_gate1/p25.json
    uv run python scripts/compare_phase25.py --record-tests outputs/_gate1/p25.json -- -m "not historical" -n 3 --dist loadgroup -q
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
from scripts import compare_phase24 as previous  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402
from src.joint import compare_p25 as cp  # noqa: E402

QUESTIONS = ("q1", "q2", "q3", "q4")
LABELS = (
    "① 中市值 Rank 21–55 能否跑出独立超额收益并把 N_eff 推破 2.78：",
    "② Top-20 的 8H / 4H 短周期 AI 能否扛住换手成本并保持低相关：",
    "③ Carry 广度扩容与成本覆盖门槛能否在两个历史周期双双增效：",
    "④ 过线支柱接入 Q_v2 能否相对 p24_q_regd_10_net 收益上升且回撤下降：",
)
RECORD_TOOL = "scripts/compare_phase25.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase25_*.py")  # 必测范围：阶段二十四的必测范围加本阶段的测试文件


def summary_text(data: dict[str, Any]) -> list[str]:
    """终端里另打印的判决行（全部由报告的 data 插值）。"""
    decisions = data["decisions"]
    names = ", ".join
    return [
        "条件触发：" + "；".join(
            f"{gate_name} {'触发' if block['passed'] else '不触发'}（最佳 {block['best']}）" for gate_name, block in decisions["triggers"].items()
        ) + f"；落盘判定与重算一致：{'全部一致' if all(decisions['triggers_consistent'].values()) else '有不一致'}。",
        f"Q_v3 落盘：{names(decisions['q3_runs']) or '零运行'}；晋级门槛（基线 {decisions['q_v3_promotion']['baseline']}，五项都过才算）："
        f"{names(decisions['q_v3_promotion']['passed']) or '没有候选五项全过'}；"
        + "；".join(f"{run_id} {count} / 5" for run_id, count in decisions["q_v3_promotion"]["by_run"].items()),
        f"DSR 试验池 {decisions['neff']['n_runs']} 场：n_raw {decisions['neff']['n_raw']}、N_eff = {float(decisions['neff']['n_eff']):.4f}"
        f"（基线 {decisions['neff']['baseline']:.2f}）→ {'推破' if decisions['neff']['broken'] else '没有推破'}。",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十五 正交新支柱扩张（中市值 / 短周期 / Carry 扩容）与联合统一账户 Q_v3 的横向对比")
    parser.add_argument("--carry-report", action="store_true", help="只写 Track 3 的三段指标与 K_CARRY 判定（三场 Carry 落盘之后跑一次）")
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
        print(
            f"测试记录 {args.record_tests.as_posix()}：{'官方范围' if record['kind'] == 'official' else '诊断记录（不能声明 passed）'}，"
            f"提交 {record['commit'][:12]}（{'有未提交改动' if record['dirty'] else '干净检出'}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}"
        )
        for reason in record["ineligible_reasons"]:
            print(f"  不能用来声明 passed：{reason}")
        return 0
    if args.carry_report:
        seals: list[dict[str, Any]] = []
        data = cp.carry_inputs(root, seals=seals)
        trigger = cp.k_carry_verdict(data, matrix=cp.load_matrix(root))
        written = cp.write_carry_outputs(root, data, trigger)
        print("\n".join(line for line in cp.render_carry_markdown(data, trigger)[:6] if line.strip()))
        print("已写入：" + "、".join(path.relative_to(root).as_posix() for path in written))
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
    built = cp.build_p25_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp.OUT_DIR))
    data = built["data"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + data["answers"][key])
    for line in summary_text(data):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
