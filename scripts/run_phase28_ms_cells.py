"""【阶段二十八 Track 3】零重训格与 K_AI28 / K_AI28_AUX 触发判定入口（docs/PHASE28_REGISTER.md 第 3.4 / 3.5 节、第 6 节；口径 K28-11 / K28-13）。

用法::

    uv run python scripts/run_phase28_ms_cells.py --list          # 三个格与 19 个候选的落盘状态
    uv run python scripts/run_phase28_ms_cells.py                 # 跑全部来源已入库且未落盘的格 → 19 候选齐备后写 trigger.json
    uv run python scripts/run_phase28_ms_cells.py --cells a,b     # 指定的格（逗号分隔）
    uv run python scripts/run_phase28_ms_cells.py --trigger       # 只做触发判定（19 候选齐备后，只写一次）

每格落盘 ``reports/indep_ai/phase28_multiscale/runs/<格>/`` 的汇总、快照与完成标记，逐单明细留 ``outputs/p28_ms_cells/<格>/``（不入库）；已落盘的格拒绝覆写。
触发判定读 19 个候选的入库汇总（Track 1 的 6 格、Track 2 的 4 场、Track 3 的 3 场 MLP + 3 场融合 + 3 格），⑤ 的参照 ``p23_ref_t3_dev`` 经登记册核验后
读入（来源核验不通过时 ⑤ 不可判定、不算通过）。只读开发面板与 Batch 2 开发面板（读入硬断言封存），不训练、不调参；触发判定只写一次。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402


def _quiet(line: str) -> None:
    return None


def _state(root: Path, cell: ce.Cell27) -> str:
    state = ce.cell_state(ce.p28_ms_summary_path(root, cell).parent)
    return "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")


def show(root: Path, matrix: dict[str, Any]) -> None:
    for cell in ce.p28_ms_cells(root, matrix):
        print(
            f"{cell.id:28s} t3  复用 {cell.prediction_run:26s} {cell.signal_mode:10s} {cell.entry_thresh:g} / {cell.exit_thresh:g}  路径 {cell.path}  "
            f"resize {cell.resize_fraction:g}  {cell.mode:10s} {_state(root, cell)}"
        )
    done = sum(_state(root, cell) == "已落盘" for cell in ce.p28_ms_cells(root, matrix))
    print(f"Phase 28 Track 3 零重训格共 {len(ce.p28_ms_cells(root, matrix))} 个，已完成 {done} 个")
    for name, kind, folder in ce.p28_candidate_order(matrix):
        path = root / folder / name / "summary.json"
        print(f"{name:28s} {kind:6s} {'已落盘' if path.exists() else '未落盘'}")


def land(root: Path, matrix: dict[str, Any], cell: ce.Cell27, worlds: ce.P25Worlds, log) -> str:
    """跑一个未落盘的格；返回 ``ran`` / ``done`` / 跳过原因。"""
    runs = ce.p28_ms_summary_path(root, cell).parent
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        return "done"
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        return f"skip:{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果"
    if not worlds.smoke and not (worlds.source(cell) / "summary.json").exists():
        return "skip:预测来源（融合运行）尚未入库"
    ce.p28_ms_land_cell(root, matrix, cell, worlds, log=log)
    return "ran"


def write_trigger(root: Path, matrix: dict[str, Any]) -> int:
    trigger_path = root / ce.P28_MS_OUT_DIR / ce.P28_MS_TRIGGER_FILE
    if trigger_path.exists():
        print(f"[trigger] K_AI28 判定已存在（{trigger_path.relative_to(root).as_posix()}），不重写")
        return 0
    missing = [name for name, _, folder in ce.p28_candidate_order(matrix) if not (root / folder / name / "summary.json").exists()]
    if missing:
        print(f"[trigger] 候选还没有全部落盘（缺 {len(missing)} 个：{', '.join(missing)}），判定留待之后")
        return 0
    from src.indep_ai import compare_p23 as c23  # ⑤ 的参照：纯开发窗 T3_ASVOL（登记册核验在 rule_reference 里）

    t3, evidence = c23.rule_reference(root)
    trigger = ce.p28_ai28_trigger(root, matrix, None if t3 is None else (t3["dates"], t3["returns"]), evidence)
    ce.p28_ms_write_trigger(root, trigger)
    print(
        f"[trigger] K_AI28：过线 {trigger['n_passed']} / {trigger['n_candidates']}；MH_best = {(trigger['MH_best'] or {}).get('candidate')}；"
        f"MS_best = {(trigger['MS_best'] or {}).get('candidate')}；MS_aux = {(trigger['MS_aux'] or {}).get('candidate')}；"
        f"T3 参照 {trigger['t3_reference']['status']}（{trigger['t3_reference']['reason'] or 'ok'}）→ {trigger_path.relative_to(root).as_posix()}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十八 Track 3：三个零重训格与 K_AI28 / K_AI28_AUX 触发判定")
    parser.add_argument("--list", action="store_true", help="只列格与候选的落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--trigger", action="store_true", help="只做触发判定（19 候选齐备后）")
    parser.add_argument("--no-trigger", action="store_true", help="跑格之后不做触发判定")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = ce.p28_mh_load_matrix(root)
    if args.list:
        show(root, matrix)
        return 0
    if args.trigger:
        return write_trigger(root, matrix)
    worlds, log = ce.P28Worlds(root), (lambda line: print(line, flush=True)) if args.verbose else _quiet
    picked = [ce.p28_ms_find_cell(root, matrix, name.strip()) for name in args.cells.split(",") if name.strip()] if args.cells else ce.p28_ms_cells(root, matrix)
    started, ran = time.perf_counter(), []
    for cell in picked:
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    print(f"跑 {len(ran)} 格（{', '.join(ran) or '无'}），用时 {time.perf_counter() - started:.0f} 秒")
    return 0 if args.no_trigger or args.cells else write_trigger(root, matrix)


if __name__ == "__main__":
    sys.exit(main())
