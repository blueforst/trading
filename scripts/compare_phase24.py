#!/usr/bin/env python
"""阶段二十四横向对比与实验报告入口（docs/PHASE24_REGISTER.md 第 5 节第 4 条、第 7 节与口径 K23）。

只读已落盘的产物：Track 0 的耗时审计、Track 1A 的六个资金级融合格与触发判定、Track 1B 的两场入库汇总与叠加格、Track 2 的分支柱三分位审计 /
触发判定 / 两场叠加运行、Track 3 的六场必跑联合运行，以及阶段二十三与更早的入库参照和 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、
不改任何阈值，写 ``reports/joint/phase24_joint_v2_and_cs_attn/comparison.md`` 与 ``.json``。

条件触发（K8 / K16）在报告里按落盘的汇总重算并与落盘的触发判定逐项核对：未触发却落了条件联合运行、达触发却没有跑齐，都拒绝生成报告。

Gate 1 的测试记录（口径 K23）：复用 ``scripts/compare_phase22.py`` 的记录器与核验器——同一份代码，只换产出记录的入口名与必测范围的通配式
（阶段二十三的必测范围加 ``tests/test_phase24_*.py``）。判据与阶段二十二-FIX 第三轮相同（官方范围、应收 = 实跑、应收出自可信收集、必测项逐 ID
实际通过、提交与工作树在开始 / 结束 / 消费三个时点一致、Ruff 恰好只有锁定目录既有的告警、留档的脱敏 JUnit XML 可独立重算）。

用法：
    uv run python scripts/compare_phase24.py --gate-1 passed --test-record outputs/_gate1/p24.json
    uv run python scripts/compare_phase24.py --record-tests outputs/_gate1/p24.json -- -m "not historical" -n 3 --dist loadgroup -q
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
from scripts import compare_phase23 as previous  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402
from src.joint import compare_p24 as cp  # noqa: E402

QUESTIONS = ("track1a", "track1b", "track2", "track3")
LABELS = (
    "① 资金级融合能否击败 REGIME_A / REGIME_D 并压平极差：",
    "② 横截面注意力能否跑赢普通 MLP、降低跨家族相关性并推破 N_eff：",
    "③ 外部因果体制叠加能否提升纯规则底座：",
    "④ 四支柱联合统一账户 Q_v2 相对 Q1_GUARD 同构原型的增益与晋级门槛：",
)
RECORD_TOOL = "scripts/compare_phase24.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase24_*.py")  # K23：阶段二十三的必测范围加本阶段的测试文件


def summary_text(data: dict[str, Any]) -> list[str]:
    """终端里另打印的判决行（全部由报告的 data 插值）。"""
    decisions = data["decisions"]
    review_1a, review_1b = decisions["ai_review_list"]["track1a"], decisions["ai_review_list"]["track1b"]
    joint = decisions["joint_promotion"]
    names = ", ".join
    return [
        f"条件触发：Track 1A {'触发' if decisions['track1a_trigger']['passed'] else '不触发'}（Track1A_best = {decisions['track1a_trigger']['best']}）；"
        f"Track 2 {'触发' if decisions['track2_trigger']['passed'] else '不触发'}（Track2_best = {decisions['track2_trigger']['best']}）",
        f"联合账户晋级门槛（基线 {joint['baseline']}，五项都过才算）：{names(joint['passed']) or '没有候选五项全过'}；"
        + "；".join(f"{run_id} {block['n_passed']} / 5" for run_id, block in joint["by_run"].items()),
        f"Track 1A 复核名单：对正式参照 {names(review_1a['vs_registered']) or '无'}；对新基线 {names(review_1a['vs_new_baseline']) or '无'}；双参照都过 {names(review_1a['dual_reference']) or '无'}。",
        f"Track 1B 复核名单：对正式参照 {names(review_1b['vs_registered']) or '无'}；对新基线 {names(review_1b['vs_new_baseline']) or '无'}；双参照都过 {names(review_1b['dual_reference']) or '无'}。",
        f"DSR 试验池 N_eff = {float(decisions['neff']['n_eff']):.4f}（任务书引用的基线 {decisions['neff']['baseline']:.2f}）→ {'推破' if decisions['neff']['broken'] else '没有推破'}。",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十四 联合统一账户 Q_v2、跨支柱内部轧差、规则体制体检与横截面注意力探索的横向对比")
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
    gate_1, gate_1_note = args.gate_1, args.gate_1_note
    if gate_1 == "passed":
        if args.gate_1_note:
            gate.refuse("Gate 1 = passed 的依据只能来自测试记录（--test-record），不接受手写的 --gate-1-note")
        if args.test_record is None:
            gate.refuse(f"Gate 1 = passed 需要真实测试记录：先跑 {RECORD_TOOL}，再用 --test-record 指向它")
        gate_1_note = gate.gate_note(gate.load_test_record(root, args.test_record, tool=RECORD_TOOL, critical=CRITICAL_GLOBS), tool=RECORD_TOOL)
    elif args.test_record is not None:
        gate.refuse("--test-record 只与 --gate-1 passed 同时给；failed / unknown 的依据写在 --gate-1-note")
    built = cp.build_p24_report(root, gate_1=gate_1, gate_1_note=gate_1_note)
    print(ec.write_report(built, root / cp.OUT_DIR))
    data = built["data"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + data["answers"][key])
    for line in summary_text(data):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
