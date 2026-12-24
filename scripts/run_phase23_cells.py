"""【独立 AI 线 · 阶段二十三】零重训格入口（Track 0 的 11 格、Track 1 的 30 格、Track 2 融合场的 5 格/场；docs/PHASE23_REGISTER.md K14）。

用法::

    uv run python scripts/run_phase23_cells.py --list                                   # 列出登记的全部格与落盘状态
    uv run python scripts/run_phase23_cells.py --track 0                                # Track 0 的 11 格（基准 3 + 主格 6 + T−2 2）
    uv run python scripts/run_phase23_cells.py --cells p23_r0_def_g2                    # 指定格
    uv run python scripts/run_phase23_cells.py --track 1
    uv run python scripts/run_phase23_cells.py --track 2 --blend-runs p23_blend_base_v2_r1,p23_blend_base_v2_r2 \
        --regime-blend p23_blend_base_v2_r1 --regime-mode defensive            # 融合场各 5 格 + K7 的 regime_overlay 两格
    uv run python scripts/run_phase23_cells.py --track 0 --smoke-test                   # 合成面板 + 伪造预测，只写 outputs/_p23_cells_smoke/

每格落盘 ``reports/indep_ai/phase23_orthogonal_alpha/runs/<格>/{summary.json,summary.md,config_snapshot.yaml}`` 与完成标记；逐单明细留
``outputs/p23_cells/<格>/``（不入库）。已落盘的格拒绝覆写。只读开发面板（``outputs/p13a_dev_panels/panel``）与 Batch 2 市场级面板
（``outputs/p23_dev_batch2_panel/market_1h.parquet``，读入硬断言封存）；不读封存盲测集与实盘前瞻封存区，不训练、不调参。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402

SMOKE_DIR = "outputs/_p23_cells_smoke"
SMOKE_SEEDS = (7, 11, 13)
P23_MATRIX_PATH = "docs/phase23_matrix.yaml"


def load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P23_MATRIX_PATH).read_text(encoding="utf-8"))


def select(matrix: dict[str, Any], args: argparse.Namespace) -> list[ce.Cell23]:
    """按命令行挑格：``--cells`` 精确指定；否则按 ``--track``（Track 2 另给 ``--blend-runs``，K7 触发时再给 ``--regime-blend`` / ``--regime-mode``）。"""
    blends = tuple(name.strip() for name in (args.blend_runs or "").split(",") if name.strip())
    regime_blend, regime_mode = (args.regime_blend or "").strip() or None, (args.regime_mode or "").strip() or None
    cells = ce.p23_all_cells(matrix, blend_runs=blends, regime_blend=regime_blend, regime_mode=regime_mode)
    if args.cells:
        wanted = [name.strip() for name in args.cells.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in {cell.id for cell in cells}]
        if unknown:
            raise SystemExit(f"不在 Phase 23 登记的格清单里：{unknown}")
        return [cell for cell in cells if cell.id in wanted]
    if not args.track:
        raise SystemExit("要么用 --cells 指定格，要么用 --track 指定 Track 0 / 1 / 2")
    picked = [cell for cell in cells if cell.track == args.track]
    if args.track == "2" and not blends:
        raise SystemExit("Track 2 的格来自融合场：用 --blend-runs 给出已落盘的融合运行名")
    return picked


def landed(root: Path, cell: ce.Cell23) -> bool:
    return (root / ce.P23_RUNS_DIR / cell.id / "summary.json").exists()


def show(root: Path, cells: list[ce.Cell23]) -> None:
    for cell in cells:
        state = ce.cell_state(root / ce.P23_RUNS_DIR / cell.id)
        label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
        what = f"regime {cell.anchor}/{cell.mode}/T-{cell.defillama_lag}" if cell.kind == "regime" else f"overlay {cell.prediction_run}{'^alt' if cell.alt else ''}"
        if cell.kind != "regime" and cell.mode != ce.b2f.REGIME_OFF:
            what += f" + {cell.mode}"
        print(f"{cell.id:36s} Track {cell.track}  {what:42s} 路径 {cell.path}  {label}")
    print(f"共 {len(cells)} 格，已完成 {sum(ce.cell_state(root / ce.P23_RUNS_DIR / cell.id)['state'] == ce.STATE_COMPLETED for cell in cells)} 格")


def _fabricate_smoke(fake: Path, world: ai.World, label: str, seed: int) -> dict[str, dict[str, Any]]:
    """合成三组预测（与 pipeline.load_reused_groups 的成员字典同构：rows / pred / fold_ids / member_folds）。"""
    table = world.table
    tests = [ai.split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    hours = table.hour_idx[rows]
    out: dict[str, dict[str, Any]] = {}
    for index in range(3):
        rng = np.random.default_rng(1000 * (1 + seed) + index)
        pred = 0.0035 * np.sin(hours / 37.0 + table.symbol_idx[rows]) + 0.0025 * rng.standard_normal(rows.size)
        out[f"g{index + 1}"] = {
            "rows": rows, "pred": pred.astype(np.float64), "fold_ids": fold_ids,
            "member_folds": {str(s): [{"best_epoch": 1, "n_epochs": 2} for _ in world.folds] for s in range(3)},
        }
    return out


def smoke(root: Path, matrix: dict[str, Any], args: argparse.Namespace, out_root: Path | None = None) -> int:
    """合成面板 + 伪造组级预测，把挑出的 Track 0 / Track 1 格各跑一遍，全部写进 ``SMOKE_DIR``（不写真实 reports/）。"""
    picked = select(matrix, args)  # Track 0 / 1 / 2 的格都可以冒烟：预测一律是伪造的三组
    params = ai.smoke_params(ce.p23_params(root, picked[0]))
    world = ai.build_world(params, smoke=True)
    fake = out_root if out_root is not None else root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    worlds = ce.P23Worlds(root, smoke=True, out_root=fake)
    made: set[str] = set()
    for cell in picked:
        source, alt, label = worlds.source_label(cell, matrix)
        if label not in made:
            worlds.fabricated[label] = _fabricate_smoke(fake, world, label, seed=17 + len(made))
            made.add(label)
    for cell in picked:
        ce.p23_land_cell(root, matrix, cell, worlds, log=lambda line: print(line, flush=True) if args.verbose else None)
    print(f"冒烟：{len(picked)} 格写入 {fake / ce.P23_RUNS_DIR}")
    return 0


def main(argv: list[str] | None = None, *, smoke_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十三：零重训格（Track 0 的 11 格、Track 1 的 30 格、Track 2 融合场的 5 格/场）")
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--track", default="", help="Track 0 / 1 / 2")
    parser.add_argument("--blend-runs", default="", help="已落盘的融合场运行名（逗号分隔）")
    parser.add_argument("--regime-blend", default="", help="K7 的 regime_overlay：胜出融合的运行名（须在 --blend-runs 里，与 --regime-mode 同时给出）")
    parser.add_argument("--regime-mode", default="", help="regime_overlay 叠加的胜出模式：defensive / symmetric（Track 0 的 K6 判定）")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板 + 伪造预测走完整条链路")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = load_matrix(root)
    if args.list:
        blends = tuple(name.strip() for name in (args.blend_runs or "").split(",") if name.strip())
        regime = ((args.regime_blend or "").strip() or None, (args.regime_mode or "").strip() or None)
        cells = select(matrix, args) if (args.cells or args.track) else ce.p23_all_cells(matrix, blend_runs=blends, regime_blend=regime[0], regime_mode=regime[1])
        show(root, cells)
        return 0
    if args.smoke_test:
        return smoke(root, matrix, args, smoke_root)
    cells = select(matrix, args)
    worlds = ce.P23Worlds(root)
    started, ran, skipped = time.perf_counter(), [], []
    for cell in cells:
        runs = root / ce.P23_RUNS_DIR / cell.id
        state = ce.cell_state(runs)
        if state["state"] == ce.STATE_COMPLETED:
            skipped.append((cell.id, "已落盘（完成）"))
            print(f"[{cell.id}] 跳过：已落盘（完成）", flush=True)
            continue
        if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
            skipped.append((cell.id, f"{state['state']}（{state.get('marker')}）"))
            print(f"[{cell.id}] 跳过：{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果", flush=True)
            continue
        if not worlds.smoke and not (ce.p23_prediction_source(root, matrix, cell)[0] / "summary.json").exists():
            skipped.append((cell.id, "预测来源尚未入库"))
            print(f"[{cell.id}] 跳过：预测来源尚未入库", flush=True)
            continue
        ce.p23_land_cell(root, matrix, cell, worlds, log=lambda line: print(line, flush=True) if args.verbose else None)
        ran.append(cell.id)
        print(f"[{cell.id}] 落盘", flush=True)
    for name, reason in skipped:
        print(f"[{name}] 跳过：{reason}")
    print(f"跑 {len(ran)} 格、跳过 {len(skipped)} 格，用时 {time.perf_counter() - started:.0f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
