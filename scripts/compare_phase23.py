#!/usr/bin/env python
"""阶段二十三横向对比与实验报告入口（docs/PHASE23_REGISTER.md 第 5 ~ 7 节）。

只读已落盘的产物：Track 1 的九场入库汇总（六场新训练 + 三场并行选轮评估，``reports/indep_ai/p23_*/``）、Track 0 / 1 / 2 的零重训格
（``reports/indep_ai/phase23_orthogonal_alpha/runs/``）、融合场的入库汇总、参照的入库汇总与本地逐日净值（``p13a_base``、Phase 19 的 P0 重放、
``p22_r1_six`` / ``p22_r2_six``、纯开发窗的 ``p23_ref_t3_dev``）、Track 0 的衰减审计与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、
不改任何阈值，写 ``reports/indep_ai/phase23_orthogonal_alpha/comparison.md`` 与 ``.json``。

``--plan``（Step 4 的运行清单）：读 Track 0 的 11 格与 Track 1 的九场（先核落盘状态与登记，再看数字），机械判定 K6 与 K7 的两个条件触发，
打印应有的融合场、每场的两个源、Regime 叠加的对象与各自的已落盘情况——不生成报告。未触发严禁补跑，达触发必须跑齐；整份报告对不上即拒绝。

Gate 1 的测试记录（口径 K13）：复用 ``scripts/compare_phase22.py`` 的记录器与核验器——同一份代码，只换产出记录的入口名与必测范围的通配式
（阶段二十二的必测范围加 ``tests/test_phase23_*.py``）。判据与阶段二十二-FIX 第三轮相同（官方范围、应收 = 实跑、应收出自可信收集、必测项逐 ID
实际通过、提交与工作树在开始 / 结束 / 消费三个时点一致、Ruff 恰好只有锁定目录既有的告警、留档的脱敏 JUnit XML 可独立重算）。

用法：
    uv run python scripts/compare_phase23.py --plan
    uv run python scripts/compare_phase23.py --record-tests outputs/_gate1/p23.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase23.py --gate-1 passed --test-record outputs/_gate1/p23.json
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import compare_phase22 as gate  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p23 as cp  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402

QUESTIONS = ("regime", "features", "blend", "review")
LABELS = (
    "① 因果 Regime 缩放是否有效、因果衰减多大：",
    "② Batch 2 正交特征在 LGBM 与 MLP 上各自带来多少增量、N_eff 是否突破：",
    "③ 异构预测级融合能否同时击穿夏普、极差与 6 相位下限：",
    "④ 哪些候选进入复核名单：",
)
RECORD_TOOL = "scripts/compare_phase23.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*gate.CRITICAL_GLOBS, "tests/test_phase23_*.py")  # K13：阶段二十二的必测范围加本阶段的测试文件


def plan_text(plan: Mapping[str, Any]) -> str:
    """``--plan`` 的打印文本：K6、两个条件触发的判定、应有的融合场与 Regime 叠加（全部由 :func:`compare_p23.plan` 的产物插值）。"""
    k6, k7, regime = plan["k6"], plan["k7"], plan["regime"]

    def num(value: Any, signed: bool = False) -> str:
        return "—" if value is None else format(float(value), "+.4f" if signed else ".4f")

    lines = [
        f"Track 0 · K6：放行模式 {', '.join(k6['passed_modes']) or '无'}；胜出模式 {k6['winner'] or '无'}；停止判据{'成立' if k6['stop_rule']['hit'] else '不成立'}。",
        "Track 1 · K7 batch2_blend：" + ("触发" if k7["triggered"] else "不触发") + "（" + "；".join(
            f"{name}：最佳 {block['best']}，对 {block['base']} 的 ΔSharpe {num(block['gain'], True)}，近 10 折 {num(block['recent'])} → {'达标' if block['qualified'] else '不达标'}"
            for name, block in k7["families"].items()
        ) + f"）；融合的两侧：左侧 {k7['left']}、右侧 {k7['right']}。",
        "Track 2 · regime_overlay：" + ("触发" if regime["triggered"] else "不触发")
        + ("（胜出模式 " + str(regime["code"]) + "；胜出融合 = 已跑融合里主评估全期净夏普最高的一场）" if regime["triggered"] else "（Track 0 没有放行，不补跑）") + "。",
        "应有的融合场（每场只跑一次；未触发严禁补跑，达触发必须跑齐）：",
    ]
    for code, run_id in plan["blends"].items():
        left, right = plan["sides"][code]
        lines.append(f"  {code}：{run_id} = {left}（A）+ {right}（B）——{'已落盘' if plan['landed'][run_id] else '未落盘'}")
    if plan["landed_unexpected"]:
        lines.append("  登记之外却已落盘的融合场：" + "、".join(plan["landed_unexpected"]))
    counts = plan["cells"]
    lines.append(
        f"应有的零重训格：Track 0 {counts['track0']} 格、Track 1 {counts['track1']} 格、Track 2 {counts['track2']} 格（每场融合 D 路径 + 1,000 U × 5 U / 10 U × A / D）"
        + (f"、Regime 叠加 {counts['regime_overlay']} 格" if counts["regime_overlay"] else "") + "。"
    )
    lines.append("输入核对：" + ("通过" if plan["inputs"]["sealed"] else "封存核验未通过") + f"（{plan['inputs']['n_seals']} 份输入的封存核验记录）。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十三 Batch 2 正交扩维、因果 Regime 缩放与异构预测融合的横向对比")
    parser.add_argument("--plan", action="store_true", help="只打印条件触发的判定与应有的落盘清单（Step 4 的运行清单），不生成报告")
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
        if args.plan:
            gate.refuse("--record-tests 与 --plan 不能同时给：记录测试时不生成运行清单")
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
    gate_1, gate_1_note = args.gate_1, args.gate_1_note
    if gate_1 == "passed":
        if args.gate_1_note:
            gate.refuse("Gate 1 = passed 的依据只能来自测试记录（--test-record），不接受手写的 --gate-1-note")
        if args.test_record is None:
            gate.refuse(f"Gate 1 = passed 需要真实测试记录：先跑 {RECORD_TOOL}，再用 --test-record 指向它")
        gate_1_note = gate.gate_note(gate.load_test_record(root, args.test_record, tool=RECORD_TOOL, critical=CRITICAL_GLOBS), tool=RECORD_TOOL)
    if args.plan:
        if gate_1 != "unknown" or gate_1_note or args.test_record is not None:
            gate.refuse("--plan 只打印运行清单，不接受 --gate-1 / --gate-1-note / --test-record")
        print(plan_text(cp.plan(root)))
        return 0
    built = cp.build_p23_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp.OUT_DIR))
    data = built["data"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + data["answers"][key])
    for track, label in (("track1", "Track 1"), ("track2", "Track 2")):
        review = data["decisions"]["review_list"][track]
        print(f"{label} 复核名单：对正式参照 {'、'.join(review['vs_registered']) or '无'}；对新基线 {'、'.join(review['vs_new_baseline']) or '无'}；双参照都过 {'、'.join(review['dual_reference']) or '无'}。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
