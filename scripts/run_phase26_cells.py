"""【阶段二十六】零重训格入口（docs/PHASE26_REGISTER.md 第 4 节；口径 K26-6 / K26-8）。

用法::

    uv run python scripts/run_phase26_cells.py --list                       # 登记的全部格与落盘状态
    uv run python scripts/run_phase26_cells.py --track slow                 # 6 个 Track 2 格（D 路径 / 调仓日历 / Regime）→ K_SLOW trigger.json
    uv run python scripts/run_phase26_cells.py --track statarb              # p26_statarb_best_reg（来源 = 5 场里 0.08% 净夏普最高的一场 + R0_DEF）
    uv run python scripts/run_phase26_cells.py --cells p26_h72_blend_reg_d  # 指定的 Track 2 格
    uv run python scripts/run_phase26_cells.py --track slow --smoke-test    # 合成面板 + 伪造预测，只写 outputs/_p26_cells_smoke/

Track 2 每格落盘 ``reports/indep_ai/phase26_slow/runs/<格>/`` 的汇总、快照与完成标记，逐单明细留 ``outputs/p26_cells/<格>/``（不入库）；
统计套利格由 ``src/stat_arb`` 自己写出三件套到 ``reports/stat_arb/phase26_statarb/runs/<格>/``，这里补生成依据与完成标记，明细留 ``outputs/<格>/``。
已落盘的格拒绝覆写；训练场 / 融合运行（``p26_h*_lgbm_*`` / ``p26_h*_mlp_*`` / ``p26_h*_blend_*``）与五场统计套利由各自的入口落盘，这里只读它们的汇总。
只读开发面板与 Batch 2 开发面板（读入硬断言封存），不训练、不调参；K_SLOW 触发判定只写一次，K_STATARB 由 ``scripts/compare_phase26.py --statarb-trigger`` 写。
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
from src.config import REPO_ROOT, load_config  # noqa: E402
from src.indep_ai import batch2_features as b2f  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.joint import compare_p26 as c26  # noqa: E402
from src.stat_arb import pipeline as spl  # noqa: E402
from src.stat_arb import universe as su  # noqa: E402

SMOKE_DIR = "outputs/_p26_cells_smoke"


def _quiet(line: str) -> None:
    return None


def _regime_label(cell: ce.Cell26) -> str:
    return "" if cell.mode == b2f.REGIME_OFF else f" / Regime {cell.mode}"


def show(root: Path, matrix: dict[str, Any]) -> None:
    for cell in ce.p26_all_cells(matrix):
        state = ce.cell_state(ce.p26_summary_path(root, cell).parent)
        label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
        print(f"{cell.id:28s} slow    复用 {cell.prediction_run:22s} 路径 {cell.path}  每 {cell.stride} 日  {cell.mode:10s} {label}")
    item = matrix[c26.STATARB_SECTION]["mandatory_cells"][0]
    state = ce.cell_state(root / c26.STATARB_RUNS_DIR / str(item["id"]))
    label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
    print(f"{str(item['id']):28s} statarb 来源 {str(item['source'])}（5 场里 0.08% 净夏普最高的一场）Regime {str(item.get('regime'))} {label}")
    done = sum(ce.cell_state(ce.p26_summary_path(root, cell).parent)["state"] == ce.STATE_COMPLETED for cell in ce.p26_all_cells(matrix))
    print(f"Track 2 零重训格共 {len(ce.p26_all_cells(matrix))} 个，已完成 {done} 个")


def land(root: Path, matrix: dict[str, Any], cell: ce.Cell26, worlds: ce.P26Worlds, log) -> str:
    """跑一个未落盘的 Track 2 格；返回 ``ran`` / ``done`` / 跳过原因。"""
    runs = ce.p26_summary_path(root, cell).parent
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        return "done"
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        return f"skip:{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果"
    if not worlds.smoke and not (worlds.source(cell) / "summary.json").exists():
        return "skip:预测来源尚未入库"
    ce.p26_land_cell(root, matrix, cell, worlds, log=log)
    return "ran"


def _statarb_cell_item(matrix: dict[str, Any]) -> dict[str, Any]:
    item = matrix[c26.STATARB_SECTION]["mandatory_cells"][0]
    if str(item["id"]) != c26.STATARB_BEST_CELL or str(item["source"]) != c26.STATARB_BEST_PLACEHOLDER or str(item.get("regime")) != b2f.REGIME_DEFENSIVE:
        raise SystemExit(f"track3_pca_statarb 的 mandatory_cells 登记变了：{item!r}")
    return item


def statarb_regime_cell(root: Path, matrix: dict[str, Any], *, reports_dir: str, output_dir: str | None = None, verbose: bool = False) -> Path:
    """跑一次 Track 3 的 Regime 叠加格并封存（``reports_dir`` / ``output_dir`` 是仓库相对路径；正式运行用登记路径，排练用临时目录）：
    来源 = ``statarb_best_run``，Regime 乘数 ``R0_DEF`` 在 ``src/stat_arb`` 之外算好、按面板小时轴传入（口径 K26-11）。返回格目录。"""
    cell_id = str(_statarb_cell_item(matrix)["id"])
    best = c26.statarb_best_run(root, matrix)["run"]
    cfg = load_config(root / "configs" / "stat_arb" / f"{best}.yaml")
    cfg["run"]["reports_dir"] = reports_dir
    if output_dir is not None:
        cfg["run"]["output_dir"] = output_dir
    params = spl.load_params(cfg, run_id=cell_id)
    n_hours = int((params.end - params.start) / su.HOUR) + 1
    market = b2f.load_market(b2f.default_panel_dir())
    scale = b2f.regime_scale(market, b2f.REGIME_DEFENSIVE, start=params.start, n_hours=n_hours, defillama_lag=1)
    print(f"[{cell_id}] 来源 {best} + Regime {b2f.REGIME_MODE_LABELS[b2f.REGIME_DEFENSIVE]}（DefiLlama 滞后 1 天；{n_hours:,} 小时里系数小于 1 的 {int((scale.multipliers < 1.0).sum()):,} 小时）", flush=True)
    spl.run_stat_arb(
        cfg, run_id=cell_id, regime=scale.multipliers, regime_code=b2f.REGIME_MODE_LABELS[b2f.REGIME_DEFENSIVE], quiet=not verbose,
        extra={"cell": cell_id, "kind": "cell", "track": "statarb", "source_run": best, "mode": b2f.REGIME_DEFENSIVE, "defillama_lag": 1},
    )
    runs = root / reports_dir / cell_id
    return ce.p26_seal_cell(runs)


def land_statarb(root: Path, matrix: dict[str, Any], verbose: bool) -> int:
    """正式落盘 Track 3 的 Regime 叠加格（已落盘的格拒绝覆写）。"""
    cell_id = str(_statarb_cell_item(matrix)["id"])
    runs = root / c26.STATARB_RUNS_DIR / cell_id
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        print(f"[{cell_id}] done")
        return 0
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        raise SystemExit(f"[{cell_id}] skip:{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果")
    started = time.perf_counter()
    statarb_regime_cell(root, matrix, reports_dir=c26.STATARB_RUNS_DIR, verbose=verbose)
    print(f"[{cell_id}] ran（{time.perf_counter() - started:.0f} 秒）→ {runs.relative_to(root).as_posix()}", flush=True)
    return 0


def run_slow(root: Path, matrix: dict[str, Any], verbose: bool) -> int:
    worlds, log = ce.P26Worlds(root), (lambda line: print(line, flush=True)) if verbose else _quiet
    started, ran = time.perf_counter(), []
    for cell in ce.p26_all_cells(matrix):
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    trigger_path = root / ce.P26_OUT_DIR / ce.P26_TRIGGER_FILE
    if trigger_path.exists():
        print(f"[slow] 触发判定已存在（{trigger_path.relative_to(root).as_posix()}），不重写")
    else:
        try:
            trigger = ce.p26_slow_trigger(root, matrix)
        except FileNotFoundError as error:
            print(f"[slow] 候选还没有全部落盘（{error}），触发判定留待之后；跑 {len(ran)} 格，用时 {time.perf_counter() - started:.0f} 秒")
            return 0
        ce.p26_write_trigger(root, trigger)
        values = "、".join(f"{key} {_fmt(value)}" for key, value in trigger["candidates"][trigger["best"]["candidate"]].items() if isinstance(value, float)) if trigger["best"] else "无过线者"
        print(
            f"[slow] {trigger['gate']}：{'过线' if trigger['passed'] else '未过线'}（过线 {trigger['n_passed']} / {len(trigger['candidates'])}；"
            + (f"Track2_best = {trigger['best']['candidate']}：{values}" if trigger["best"] else "没有同时满足五条且种子组极差达标的候选")
            + f"）→ {trigger_path.relative_to(root).as_posix()}", flush=True,
        )
    print(f"跑 {len(ran)} 格（{', '.join(ran) or '无'}），用时 {time.perf_counter() - started:.0f} 秒")
    return 0


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def smoke(root: Path, matrix: dict[str, Any], verbose: bool) -> int:
    """合成面板 + 伪造组级预测，把 Track 2 的格各跑一遍，全部写进 ``SMOKE_DIR``（不写真实 reports/，不做触发判定）。"""
    picked = ce.p26_all_cells(matrix)
    params = ai.smoke_params(ce.p26_params(root, picked[0]))
    world = ai.build_world(params, smoke=True)
    fake = root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    worlds = ce.P26Worlds(root, smoke=True, out_root=fake)
    made: set[str] = set()
    log = (lambda line: print(line, flush=True)) if verbose else _quiet
    for cell in picked:
        label = worlds.source(cell).as_posix()
        if label not in made:
            worlds.fabricated[label] = _fabricate_smoke(fake, world, label, seed=31 + len(made))
            made.add(label)
        ce.p26_land_cell(root, matrix, cell, worlds, log=log)
        print(f"[{cell.id}] 冒烟落盘 {worlds.out_root / ce.P26_RUNS_DIR / cell.id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十六：零重训格（Track 2 六格、Track 3 统计套利 Regime 叠加格）与 K_SLOW 触发判定")
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--track", default="", choices=("", "slow", "statarb"), help="slow（Track 2）/ statarb（Track 3）")
    parser.add_argument("--cells", default="", help="逗号分隔的 Track 2 格 ID")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板 + 伪造预测走完整条链路（只支持 slow）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = ce.p26_load_matrix(root)
    if args.list:
        show(root, matrix)
        return 0
    if args.smoke_test:
        if args.track != "slow":
            raise SystemExit("--smoke-test 只支持 --track slow")
        return smoke(root, matrix, args.verbose)
    if args.track == "statarb":
        return land_statarb(root, matrix, args.verbose)
    worlds, log = ce.P26Worlds(root), (lambda line: print(line, flush=True)) if args.verbose else _quiet
    if args.cells:
        for name in [item.strip() for item in args.cells.split(",") if item.strip()]:
            print(f"[{name}] {land(root, matrix, ce.p26_find_cell(matrix, name), worlds, log)}", flush=True)
        return 0
    if args.track != "slow":
        raise SystemExit("用 --track slow|statarb 指定轨道（或 --list）")
    return run_slow(root, matrix, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
