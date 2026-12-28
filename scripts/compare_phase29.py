#!/usr/bin/env python
"""阶段二十九横向对比与实验报告入口（docs/PHASE29_REGISTER.md 第 5 ~ 7 节、规格书第 5 节；口径 K29-23）。

只读已落盘的产物：Batch 3 审计、Track 2 的四场纯规则宏观 / 衍生品择时支柱 D 与 ``reports/macro_timing/phase29_macro/trigger.json``、Track 3 的四场
杠铃 / TradFi 防御与 ``reports/portfolio/phase29_barbell/trigger.json``、Track 4A 的三个独立 AI 线候选与 ``reports/indep_ai/phase29_b3/trigger.json``、
Track 4B 条件触发的 Q_v3 运行、阶段二十三 / 二十四 / 二十六的入库参照与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、不改任何阈值，
写 ``reports/joint/phase29_cross_market_orthogonal/comparison.md`` 与 ``.json``。

三份 trigger.json 在报告里按落盘的汇总 / 逐日净值重算并逐项核对；条件触发的联合运行未触发却落了盘、达触发却没有跑齐，都拒绝生成报告。
Track 4B 条件场的配置由 ``scripts/run_phase29_track4.py --make-configs`` 按 trigger.json 机械生成。

Gate 1 的测试记录：复用 ``scripts/compare_phase22.py`` 的记录器与核验器——同一份代码，只换产出记录的入口名与必测范围的通配式（阶段二十八的
必测范围加 ``tests/test_phase29_*.py``）。

用法：
    uv run python scripts/compare_phase29.py --record-tests outputs/_gate1/p29.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase29.py --gate-1 passed --test-record outputs/_gate1/p29.json
    uv run python scripts/compare_phase29.py --gate-1 passed --test-record outputs/_gate1/p29.json --capacity-audit   # 同一次构建里另落盘 Track 4C 的容量审计（只写一次）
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
from scripts import compare_phase28 as previous  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402
from src.joint import compare_p29 as cp  # noqa: E402

RECORD_TOOL = "scripts/compare_phase29.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase29_*.py")  # 必测范围：阶段二十八的必测范围加本阶段的测试文件


def summary_text(data: dict[str, Any]) -> list[str]:
    """终端里另打印的判决行（全部用报告的 data 插值）。"""
    decisions = data["decisions"]
    macro, barbell, ai = decisions["K_MACRO29"], decisions["K_BARBELL29"], decisions["K_AI29"]
    passed_all = "、".join(f"`{item['run_id']}`" for item in decisions["q_v3"]["passed_all"]) or "没有"
    by_run = "，".join(f"`{run_id}` {item['n_passed']} / 5" for run_id, item in decisions["q_v3"]["candidates"].items()) or "（近期窗没有候选）"
    cap = decisions["capacity"]
    contrasts = "；".join(f"{name} {verdict}" for name, verdict in decisions["ai_contrasts"].items())
    recent = "；".join(f"{name.split(' − ')[0]} {verdict}" for name, verdict in decisions["q_v3"]["recent"].items())
    return [
        f"K_MACRO29 过线 {sum(1 for r in cp.MACRO_RUNS if data['macro']['trigger']['runs'][r]['passed'])} / 4"
        f"（Macro_best {macro['best'] or '无'}）；K_BARBELL29 过线 {sum(1 for r in cp.BARBELL_RUNS if data['barbell']['trigger']['runs'][r]['passed'])} / 4"
        f"（Barbell_best {barbell['best'] or '无'}）；K_AI29 六项全过 {ai['n_passed']} / {ai['n_candidates']}（AI29_best {(ai['AI29_best'] or {}).get('candidate') or '无'}）；"
        f"落盘判定与重算{'一致' if data['checks']['trigger_consistent'] else '不一致'}；封存核验{'零越界' if data['sealed'] else '未通过'}。",
        f"独立 AI 线三个登记对照（基准档净夏普差）：{contrasts}。",
        f"Q_v3 五条门禁全过：{passed_all}；{by_run}（只描述，不触发盲测解封）；近期窗对 Q_v2 基线：{recent}。",
        f"容量审计对象 `{cap['run_id']}`：" + (f"容量上限 {float(cap['capital_usd']):,.0f} U" if cap["capital_usd"] is not None else "未触顶") + f"——{cap['basis']}",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十九 跨市场正交数据源（Batch 3）、纯规则宏观 / 衍生品择时支柱 D、跨体制组合杠铃、R1_B3 与双窗 Q_v3 条件运行的横向对比")
    parser.add_argument(
        "--gate-1", choices=("passed", "failed", "unknown"), default="unknown",
        help="Gate 1 的结论；passed 必须同时给 --test-record（在当前提交上按官方范围实际跑出来的测试记录），依据原文由记录自动生成",
    )
    parser.add_argument("--gate-1-note", default="", help="只用于 failed / unknown 的依据原文；passed 不接受手写的依据")
    parser.add_argument("--test-record", type=Path, default=None, help="--record-tests 产出的测试记录（JSON）")
    parser.add_argument(
        "--capacity-audit", action="store_true",
        help="生成横向对比的同时落盘 Track 4C 的容量审计 capacity_audit.{md,json}（只写一次；审计对象 = 五条门禁全过的 Q_v3 里近期 0.08% 档净夏普最高的一场，没有则回落到 Q_v2 基线）",
    )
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
    if args.capacity_audit and (existing := cp.capacity_existing(root)):
        raise FileExistsError(f"{cp.OUT_DIR} 里已经有 {existing}：容量审计只写一次（去掉 --capacity-audit 只重生成横向对比）")
    built = cp.build_p29_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp.OUT_DIR))
    data = built["data"]
    if args.capacity_audit:
        print("容量审计已写入：" + "、".join(path.relative_to(root).as_posix() for path in cp.write_capacity_outputs(root, data["track4c"])))
    for item in data["answers"]:
        print(item["q"])
        print(item["a"])
    for line in summary_text(data):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
