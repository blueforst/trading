"""Phase 31B 收工入口：Gate 1 v4 测试记录（复用阶段二十二-FIX 的记录器，只换入口名与必测范围——口径 K23）与工程线报告的重建核对。

    uv run python scripts/compare_phase31b.py --record-tests outputs/_gate1/p31b.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase31b.py --gate-1 passed --test-record outputs/_gate1/p31b.json
    uv run python scripts/compare_phase31b.py --rebuild-reports      # 由 raw/ 下的基准 JSON 重建 benchmark / profile / ablation，并核对入库件逐字节相同

必测范围 = 阶段三十的必测范围 + 本阶段两个测试文件（``tests/test_phase31b_*.py``、``tests/test_fast_fit_replay.py``）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import compare_phase22 as gate  # noqa: E402
from scripts import compare_phase30 as previous  # noqa: E402
from scripts import report_phase31b_fast_fit as fast_fit  # noqa: E402

RECORD_TOOL = "scripts/compare_phase31b.py --record-tests"
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase31b_*.py", "tests/test_fast_fit_replay.py")


def rebuild_reports(root: Path) -> list[str]:
    """重建三份工程线报告，与入库件逐字节比对（任一不同即抛错）。"""
    names = ("benchmark", "profile", "ablation")
    before = {name: (fast_fit.OUT / f"{name}.md").read_bytes() + (fast_fit.OUT / f"{name}.json").read_bytes() for name in names}
    fast_fit.main()
    changed = [name for name in names if before[name] != (fast_fit.OUT / f"{name}.md").read_bytes() + (fast_fit.OUT / f"{name}.json").read_bytes()]
    if changed:
        raise AssertionError(f"入库的工程线报告与 raw/ 重建结果不一致：{changed}")
    return [f"{name}: 入库件与重建逐字节相同" for name in names]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 31B 训练提速与归因复核的收工入口")
    parser.add_argument("--gate-1", choices=("passed", "failed", "unknown"), default="unknown")
    parser.add_argument("--gate-1-note", default="", help="只用于 failed / unknown 的依据原文；passed 不接受手写的依据")
    parser.add_argument("--test-record", type=Path, default=None, help="--record-tests 产出的测试记录（JSON）")
    parser.add_argument("--record-tests", type=Path, default=None, metavar="PATH", help="在当前检出上实际跑 pytest 与 Ruff，把结果写成测试记录")
    parser.add_argument("--rebuild-reports", action="store_true", help="重建工程线三份报告并与入库件逐字节核对")
    parser.add_argument("--root", default=str(gate.REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="--record-tests 时写在 -- 之后、原样传给 pytest 的参数")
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
        tree_text = "有未提交改动" if record["dirty"] else "干净检出"
        print(f"测试记录 {args.record_tests.as_posix()}：{'官方范围' if record['kind'] == 'official' else '诊断记录（不能声明 passed）'}，提交 {record['commit'][:12]}（{tree_text}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}")
        for reason in record["ineligible_reasons"]:
            print(f"  不能用来声明 passed：{reason}")
        return 0
    if args.gate_1 == "passed":
        if args.gate_1_note:
            gate.refuse("Gate 1 = passed 的依据只能来自测试记录（--test-record），不接受手写的 --gate-1-note")
        if args.test_record is None:
            gate.refuse(f"Gate 1 = passed 需要真实测试记录：先跑 {RECORD_TOOL}，再用 --test-record 指向它")
        print(gate.gate_note(gate.load_test_record(root, args.test_record, tool=RECORD_TOOL, critical=CRITICAL_GLOBS), tool=RECORD_TOOL))
    if args.rebuild_reports:
        for line in rebuild_reports(root):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
