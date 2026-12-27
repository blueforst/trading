"""【阶段二十七】零重训格入口（docs/PHASE27_REGISTER.md 第 3.2 / 3.3 节、第 6 节；口径 K27-3 / K27-4）。

用法::

    uv run python scripts/run_phase27_cells.py --list                       # 登记的全部格与落盘状态
    uv run python scripts/run_phase27_cells.py --track t1                    # Track 1 的 8 个零重训量纲修复格
    uv run python scripts/run_phase27_cells.py --track t2                    # Track 2 的 4 个零重训格 → 18 候选齐备后写 K_SLOW27 trigger.json
    uv run python scripts/run_phase27_cells.py --cells p27_h168_blend_sqrt_d  # 指定的格（逗号分隔）
    uv run python scripts/run_phase27_cells.py --trigger                     # 只做 K_SLOW27 触发判定（18 候选齐备后，只写一次）

每格落盘 ``reports/indep_ai/phase27_slow/runs/<格>/`` 的汇总、快照与完成标记，逐单明细留 ``outputs/p27_cells/<格>/``（不入库）；已落盘的格拒绝覆写。
训练场 / 融合运行（``p27_h*_lgbm_*`` / ``p27_h*_mlp_*`` / ``p27_h*_blend_*``）由各自的入口落盘，这里只读它们的汇总。只读开发面板与 Batch 2 开发
面板（读入硬断言封存），不训练、不调参；K_SLOW27 触发判定只写一次。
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


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def show(root: Path, matrix: dict[str, Any]) -> None:
    for track, cells in (("t1", ce.p27_track1_cells(matrix)), ("t2", ce.p27_track2_cells(matrix))):
        for cell in cells:
            state = ce.cell_state(ce.p27_summary_path(root, cell).parent)
            label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
            ema = "关" if cell.pred_ema_halflife_days is None else f"{cell.pred_ema_halflife_days:g}d"
            print(
                f"{cell.id:30s} {track}  复用 {cell.prediction_run:24s} {cell.signal_mode:10s} {cell.entry_thresh:g} / {cell.exit_thresh:g}  路径 {cell.path}  "
                f"平滑 {ema:5s} {cell.mode:10s} {label}"
            )
    done = sum(ce.cell_state(ce.p27_summary_path(root, cell).parent)["state"] == ce.STATE_COMPLETED for cell in ce.p27_all_cells(matrix))
    print(f"Phase 27 零重训格共 {len(ce.p27_all_cells(matrix))} 个，已完成 {done} 个")
    for name, kind in ce.p27_candidate_order(matrix):
        if kind != "cell":
            path = root / "reports/indep_ai" / name / "summary.json"
            print(f"{name:30s} run    {'已落盘' if path.exists() else '未落盘'}")


def land(root: Path, matrix: dict[str, Any], cell: ce.Cell27, worlds: ce.P27Worlds, log) -> str:
    """跑一个未落盘的格；返回 ``ran`` / ``done`` / 跳过原因。"""
    runs = ce.p27_summary_path(root, cell).parent
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        return "done"
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        return f"skip:{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果"
    if not worlds.smoke and not (worlds.source(cell) / "summary.json").exists():
        return "skip:预测来源尚未入库"
    ce.p27_land_cell(root, matrix, cell, worlds, log=log)
    return "ran"


def write_trigger(root: Path, matrix: dict[str, Any]) -> int:
    trigger_path = root / ce.P27_OUT_DIR / ce.P27_TRIGGER_FILE
    if trigger_path.exists():
        print(f"[trigger] K_SLOW27 判定已存在（{trigger_path.relative_to(root).as_posix()}），不重写")
        return 0
    try:
        trigger = ce.p27_slow_trigger(root, matrix)
    except FileNotFoundError as error:
        print(f"[trigger] 候选还没有全部落盘（{error}），判定留待之后")
        return 0
    ce.p27_write_trigger(root, trigger)
    if trigger["best"]:
        values = "、".join(f"{key} {_fmt(value)}" for key, value in trigger["candidates"][trigger["best"]["candidate"]].items() if isinstance(value, float))
    else:
        values = "没有同时满足五条且种子组极差达标的候选"
    print(
        f"[trigger] {trigger['gate']}：{'过线' if trigger['passed'] else '未过线'}（过线 {trigger['n_passed']} / {len(trigger['candidates'])}；"
        + (f"Slow_best = {trigger['best']['candidate']}：{values}" if trigger["best"] else values)
        + f"）→ {trigger_path.relative_to(root).as_posix()}",
        flush=True,
    )
    return 0


def run_track(root: Path, matrix: dict[str, Any], track: str, verbose: bool) -> int:
    cells = ce.p27_track1_cells(matrix) if track == "t1" else ce.p27_track2_cells(matrix)
    worlds, log = ce.P27Worlds(root), (lambda line: print(line, flush=True)) if verbose else _quiet
    started, ran = time.perf_counter(), []
    for cell in cells:
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    print(f"跑 {len(ran)} 格（{', '.join(ran) or '无'}），用时 {time.perf_counter() - started:.0f} 秒")
    if track == "t2":
        return write_trigger(root, matrix)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十七：零重训量纲修复格（Track 1 八格、Track 2 四格）与 K_SLOW27 触发判定")
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--track", default="", choices=("", "t1", "t2"), help="t1（Track 1 的 8 格）/ t2（Track 2 的 4 格 + 触发判定）")
    parser.add_argument("--trigger", action="store_true", help="只做 K_SLOW27 触发判定（18 候选齐备后）")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = ce.p27_load_matrix(root)
    if args.list:
        show(root, matrix)
        return 0
    if args.trigger:
        return write_trigger(root, matrix)
    worlds, log = ce.P27Worlds(root), (lambda line: print(line, flush=True)) if args.verbose else _quiet
    if args.cells:
        for name in [item.strip() for item in args.cells.split(",") if item.strip()]:
            print(f"[{name}] {land(root, matrix, ce.p27_find_cell(matrix, name), worlds, log)}", flush=True)
        return 0
    if not args.track:
        raise SystemExit("用 --track t1|t2 指定轨道（或 --list / --cells / --trigger）")
    return run_track(root, matrix, args.track, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
