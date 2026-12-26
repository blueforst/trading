"""【独立 AI 线 · 阶段二十五】零重训格与触发判定入口（docs/PHASE25_REGISTER.md 第 4.1 / 4.2 节与口径 K25-9）。

用法::
    uv run python scripts/run_phase25_cells.py --list                       # 登记的全部格 / 训练场与落盘状态
    uv run python scripts/run_phase25_cells.py --track mid                   # 4 个 D / Regime 格 → Mid_LGBM_best → 2 个 1,000 U 受限格 → trigger.json
    uv run python scripts/run_phase25_cells.py --track short                 # 2 个格（来源 = 0.08% 夏普最高的训练场）→ trigger.json
    uv run python scripts/run_phase25_cells.py --cells p25_mid_28_d          # 指定格
    uv run python scripts/run_phase25_cells.py --track mid --smoke-test      # 合成面板 + 伪造预测，只写 outputs/_p25_cells_smoke/
    uv run python scripts/run_phase25_cells.py --track short --smoke-test --best-run p25_h8_lgbm_pm

每格落盘 ``reports/indep_ai/phase25_{midcap,short}/runs/<格>/`` 的汇总、快照与完成标记；逐单明细留 ``outputs/p25_cells/<格>/``（不入库）。
已落盘的格拒绝覆写；训练场（``p25_mid_lgbm_*`` / ``p25_h{8,4}_lgbm_*``）由 ``scripts/run_phase9_indep_ai.py`` 落盘，这里只读它们的汇总。
只读开发面板（读入硬断言封存），不训练、不调参；触发判定只写一次。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.run_phase23_cells import _fabricate_smoke  # noqa: E402  同构的三组伪造预测（成员字典与 pipeline.load_reused_groups 一致）
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402

SMOKE_DIR = "outputs/_p25_cells_smoke"


def _quiet(line: str) -> None:
    return None


def show(root: Path, matrix: dict[str, Any]) -> None:
    for track in ce.P25_TRACKS:
        cells = [cell for cell in ce.p25_all_cells(matrix) if cell.track == track]
        for cell in cells:
            state = ce.cell_state(ce.p25_summary_path(root, cell).parent)
            label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
            what = "训练场" if cell.id == cell.prediction_run else f"复用 {cell.prediction_run}"
            print(f"{cell.id:28s} {track:5s} {what:34s} 路径 {cell.path} {cell.mode:9s} {label}")
        for item in matrix[ce.P25_SECTION[track]]["mandatory_cells"]:
            if str(item["source"]) == ce.P25_BEST_PLACEHOLDER[track] and not any(c.id == str(item["id"]) for c in cells):
                print(f"{str(item['id']):28s} {track:5s} 来源 {ce.P25_BEST_PLACEHOLDER[track]}（最佳者选定后解析）{'':13s} 路径 {item['path']} 未解析")
    done = sum(
        ce.cell_state(ce.p25_summary_path(root, cell).parent)["state"] == ce.STATE_COMPLETED
        for cell in ce.p25_all_cells(matrix) if cell.id != cell.prediction_run
    )
    print(f"来源已定的格共 {sum(cell.id != cell.prediction_run for cell in ce.p25_all_cells(matrix))} 个，已完成 {done} 个")


def land(root: Path, matrix: dict[str, Any], cell: ce.Cell25, worlds: ce.P25Worlds, log) -> str:
    """跑一个未落盘的格；返回 ``ran`` / ``done`` / 跳过原因。"""
    runs = ce.p25_summary_path(root, cell).parent
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        return "done"
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        return f"skip:{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果"
    if not worlds.smoke and not (worlds.source(cell) / "summary.json").exists():
        return "skip:预测来源尚未入库"
    ce.p25_land_cell(root, matrix, cell, worlds, log=log)
    return "ran"


def run_track(root: Path, matrix: dict[str, Any], track: str, verbose: bool) -> int:
    worlds, log = ce.P25Worlds(root), (lambda line: print(line, flush=True)) if verbose else _quiet
    started, ran = time.perf_counter(), []
    direct = [cell for cell in ce.p25_all_cells(matrix) if cell.track == track and cell.id != cell.prediction_run]
    for cell in direct:
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    try:
        if track == "mid":
            best_info = ce.p25_mid_best(root, matrix)
            best = {ce.P25_BEST_PLACEHOLDER[track]: best_info["cell"]}
        else:
            best_info = ce.p25_short_best_run(root, matrix)
            best = {ce.P25_BEST_PLACEHOLDER[track]: best_info["run"]}
    except FileNotFoundError as error:  # 最佳者还选定不了：来源格 / 训练场没有全部落盘
        print(f"[{track}] 最佳者尚未选定（{error}），依赖它的格与触发判定留待来源全部落盘之后；跑 {len(ran)} 格，用时 {time.perf_counter() - started:.0f} 秒")
        return 0
    print(f"[{track}] {best_info.get('label') or ce.P25_BEST_LABEL[track]} → {best[ce.P25_BEST_PLACEHOLDER[track]]}", flush=True)
    for cell in ce.p25_all_cells(matrix, best=best):
        if cell.track != track or cell.id == cell.prediction_run or cell in direct:
            continue
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    trigger_path = root / ce.P25_OUT_DIR[track] / ce.P25_TRIGGER_FILE
    if trigger_path.exists():
        print(f"[{track}] 触发判定已存在（{trigger_path.relative_to(root).as_posix()}），不重写")
    else:
        trigger = ce.p25_mid_trigger(root, matrix) if track == "mid" else ce.p25_short_trigger(root, matrix)
        ce.p25_write_trigger(root, trigger)
        values = "、".join(f"{key} {value:.4f}" if isinstance(value, float) else f"{key} {value}" for key, value in trigger["values"].items())
        print(f"[{track}] {trigger['gate']}：{'过线' if trigger['passed'] else '未过线'}（{values}）→ {trigger_path.relative_to(root).as_posix()}", flush=True)
    print(f"跑 {len(ran)} 格（{', '.join(ran) or '无'}），用时 {time.perf_counter() - started:.0f} 秒")
    return 0


def smoke(root: Path, matrix: dict[str, Any], track: str, best_run: str, verbose: bool) -> int:
    """合成面板 + 伪造组级预测，把这一轨来源已定的格各跑一遍，全部写进 ``SMOKE_DIR``（不写真实 reports/，不做触发判定）。"""
    best = {} if not best_run else {ce.P25_BEST_PLACEHOLDER[track]: best_run}
    picked = [cell for cell in ce.p25_all_cells(matrix, best=best) if cell.track == track and cell.id != cell.prediction_run]
    if not picked:
        raise SystemExit("没有可冒烟的格（短周期轨的两个格要给 --best-run）")
    params = ai.smoke_params(ce.p25_params(root, picked[0]))
    world = ai.build_world(params, smoke=True)
    fake = root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    worlds = ce.P25Worlds(root, smoke=True, out_root=fake)
    made: set[str] = set()
    log = (lambda line: print(line, flush=True)) if verbose else _quiet
    for cell in picked:
        label = worlds.source(cell).as_posix()
        if label not in made:
            worlds.fabricated[label] = _fabricate_smoke(fake, world, label, seed=29 + len(made))
            made.add(label)
        ce.p25_land_cell(root, matrix, cell, worlds, log=log)
    print(f"冒烟：{len(picked)} 格写入 {fake / ce.P25_RUNS_DIR[track]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十五：零重训格（中市值 6 格、短周期 2 格）与触发判定")
    parser.add_argument("--list", action="store_true", help="只列出格 / 训练场与落盘状态")
    parser.add_argument("--track", default="", choices=("", *ce.P25_TRACKS), help="mid（Track 1）/ short（Track 2）")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID（来源已定，或能由当前已落盘的最佳者解析）")
    parser.add_argument("--best-run", default="", help="冒烟短周期轨时两个格的伪造来源运行名")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板 + 伪造预测走完整条链路")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = ce.p25_load_matrix(root)
    if args.list:
        show(root, matrix)
        return 0
    if not args.track:
        raise SystemExit("用 --track mid|short 指定轨道（或 --list）")
    if args.smoke_test:
        return smoke(root, matrix, args.track, args.best_run.strip(), args.verbose)
    if args.cells:
        worlds = ce.P25Worlds(root)
        log = (lambda line: print(line, flush=True)) if args.verbose else _quiet
        try:
            best = {ce.P25_BEST_PLACEHOLDER[args.track]: (ce.p25_mid_best(root, matrix)["cell"] if args.track == "mid" else ce.p25_short_best_run(root, matrix)["run"])}
        except FileNotFoundError:
            best = {}
        for name in [item.strip() for item in args.cells.split(",") if item.strip()]:
            print(f"[{name}] {land(root, matrix, ce.p25_find_cell(matrix, name, best=best), worlds, log)}", flush=True)
        return 0
    return run_track(root, matrix, args.track, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
