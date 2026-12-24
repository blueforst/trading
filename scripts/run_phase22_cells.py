"""【独立 AI 线 · 阶段二十二】P0-B / P0-C 的全部格：零训练、每格只重放一次（docs/PHASE22_REGISTER.md 第 3 ~ 4 节、docs/phase22_matrix.yaml）。

用法::

    uv run python scripts/run_phase22_cells.py --list                      # 登记的全部格与落盘状态
    uv run python scripts/run_phase22_cells.py --path A                    # A 路径：受限格（1,000 / 2,000 / 3,000 U × 5 / 10 U，8 bp）、不豁免敏感性格、收益率不变核对
    uv run python scripts/run_phase22_cells.py --cells p22_a_g3f3_k1000_u5  # 指定格
    uv run python scripts/run_phase22_cells.py --path A --smoke-test       # 合成面板 + 伪造的组级预测走完整条链路，只写 outputs/_p22_cells_smoke/
    uv run python scripts/run_phase22_cells.py --path B --smoke-test       # B / C / D 同样可以冒烟（C 另伪造九份单种子的按折完成标记）

每格落盘 ``reports/indep_ai/phase22_execution_stability/runs/<格>/summary.{json,md}`` 与 ``config_snapshot.yaml``；逐单明细留
``outputs/p22_cells/<格>/``。已经落盘的格拒绝覆盖；预测来源尚未入库的格（P1 的 R1 / R2）跳过并如实报告。只读开发面板
（``outputs/p13a_dev_panels/panel``），不读封存盲测集与实盘前瞻封存区，不读写模拟盘账本，不训练、不调参。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

try:
    from scripts import diagnose_phase22_divergence as p0a  # 作为包模块导入（测试里）
except ImportError:  # 直接运行脚本时 scripts/ 不在模块路径上
    import diagnose_phase22_divergence as p0a  # noqa: F401  同目录的 P0-A 入口（只借它的冒烟伪造器）
from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai import pipeline as ai

SMOKE_DIR = "outputs/_p22_cells_smoke"
SMOKE_SEEDS = {"G3F3-db06": (7, 11, 13), "T2-db06": (17, 19, 23), "G2-0-new": (29, 31, 37)}
SMOKE_CODES = tuple(SMOKE_SEEDS)


def select(matrix: dict, args: argparse.Namespace) -> list[ce.Cell]:
    """按命令行挑格：``--cells`` 精确指定；否则取 ``--path`` 下的全部格，``--constrained`` 只取受限格。"""
    cells = ce.all_cells(matrix)
    if args.cells:
        wanted = [name.strip() for name in args.cells.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in {cell.id for cell in cells}]
        if unknown:
            raise SystemExit(f"不在登记的格清单里：{unknown}")
        return [cell for cell in cells if cell.id in wanted]
    if not args.path:
        raise SystemExit("要么用 --cells 指定格，要么用 --path 指定路径（A / B / C / D）")
    return [cell for cell in cells if cell.path == args.path and (not args.constrained or cell.constrained)]


def landed(root: Path, cell: ce.Cell) -> bool:
    return (root / ce.RUNS_DIR / cell.id / "summary.json").exists()


def land_or_recover(root: Path, matrix: dict, cell: ce.Cell, worlds, *, log) -> tuple[str, str]:
    """一格的处置（阶段二十二-FIX P1-3 的状态机 → 返工 03）：返回 ``(动作, 原因)``。

    * ``completed``：跳过；``recoverable``（源结果与登记一致、只缺派生文件）：从验证过的汇总恢复渲染，**不重跑实验**；
    * ``incomplete``：源结果缺 / 不成器、与登记对不上（落盘之后被改过）、标记读不出、没有标记也不在历史产物清单里——只要目录里留有
      汇总或任何标记，一律不覆盖、不重跑，隔离并交研发团队裁定；
    * 目录里什么都没有、预测来源已入库：跑一遍并落盘（先记生成依据，三件套齐全才写完成标记）。
    """
    runs = root / ce.RUNS_DIR / cell.id
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        return "skipped", "已落盘（完成）"
    if state["state"] == ce.STATE_RECOVERABLE:
        ce.recover_cell(root, matrix, runs)
        return "recovered", ("缺 " + "、".join(state["missing"])) if state["missing"] else str(state["marker"])
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        return "skipped", f"{state['state']}（{state.get('marker')}）：不覆盖，须研发团队确认后先移走旧结果"
    if worlds is None or not worlds.ready(cell.obj):
        return "skipped", "预测来源尚未入库"
    ce.land_cell(root, matrix, cell, worlds, log=log)
    return "ran", "落盘"


def show(root: Path, cells: list[ce.Cell]) -> None:
    for cell in cells:
        kind = "受限" if cell.constrained else ("核对" if cell.identity else "连续")
        state = ce.cell_state(root / ce.RUNS_DIR / cell.id)
        label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else f"（缺 {'、'.join(state['missing'])}）")
        print(f"{cell.id:34s} 路径 {cell.path}  {cell.obj:12s} {kind}  {label}")
    print(f"共 {len(cells)} 格，已完成 {sum(ce.cell_state(root / ce.RUNS_DIR / cell.id)['state'] == ce.STATE_COMPLETED for cell in cells)} 格")


def _fabricate_nine(fake: Path, world: ai.World, code: str, matrix: dict) -> None:
    """C 的冒烟伪造：九份单种子预测按 (种子, 折) 写成源训练运行的按折完成标记（带登记的输入指纹），三个种子组的等权平均写成组级预测
    文件——之后的重建、校验与逐位复现全部走真实代码。"""
    table = world.table
    tests = [ai.split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    entry = matrix["objects"][code]
    training = str(entry.get("training") or entry["predictions"])
    folder = fake / training
    (folder / ai.FOLD_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    members: dict[int, dict[str, Any]] = {}
    for index, seed in enumerate(int(seed) for seed in matrix["seeds"]):
        rng = np.random.default_rng(7919 * (1 + seed) + index)
        parts = []
        for k, test in enumerate(tests):
            part = 0.0035 * np.sin(table.hour_idx[test] / 37.0 + table.symbol_idx[test]) + 0.0025 * rng.standard_normal(test.size)
            np.savez(
                folder / ai.FOLD_CACHE_DIR / f"seed{seed}_fold{k:02d}.npz", rows=test, pred=part, row=np.array(json.dumps({"smoke": True})),
                fingerprint=np.array(ce.TRAINING_FINGERPRINTS[training]),
            )
            parts.append(part)
        members[seed] = {"rows": rows, "pred": np.concatenate(parts), "fold_ids": fold_ids, "training": [], "source": None}
    for g, group in enumerate(matrix["groups"]):
        member = ai.ensemble_predictions(table, [members[int(seed)] for seed in group], seeds=[int(seed) for seed in group])
        pl.DataFrame({
            "timestamp": pl.Series([table.start + int(hour) * ai.HOUR for hour in table.hour_idx[member["rows"]]], dtype=pl.Datetime("ms", "UTC")),
            "symbol": [table.symbols[j] for j in table.symbol_idx[member["rows"]]], "fold": member["fold_ids"], "y_true": table.y[member["rows"]],
            "y_hat": member["pred"], "sigma_day": table.sigma_day[member["rows"]],
        }).write_parquet(folder / f"predictions_g{g + 1}.parquet")


def smoke(root: Path, matrix: dict, args: argparse.Namespace, out_root: Path | None = None) -> int:
    """合成面板 + 伪造三条对象的「已入库」组级预测，把挑出的格各跑一遍，全部写进 ``SMOKE_DIR``（不写真实的 reports/）。

    A 路径只跑受限格与核对格；B / C / D 另跑连续数量格（C 先伪造九份单种子的按折完成标记）。``out_root`` 缺省是仓库下的
    ``SMOKE_DIR``；测试并行时每个用例传自己的临时目录（阶段二十二-FIX P2：固定路径在并行 worker 之间互相删目录）。"""
    smoke_params = ai.smoke_params(ce.object_params(root, matrix, SMOKE_CODES[0]))
    world = ai.build_world(smoke_params, smoke=True)
    fake = out_root if out_root is not None else root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    worlds = ce.Worlds(root, matrix, smoke=True, out_root=fake)
    for code in SMOKE_CODES:  # P0-A 的冒烟伪造器：合成预测按正式口径回放后落盘组级预测、账本与成交
        worlds.members[code] = p0a._fabricate(
            fake, world, code, ce.object_rules(root, matrix, code), smoke_params.cost.levels[smoke_params.cost.base_tag], SMOKE_SEEDS[code]
        )
    picked = [
        cell for cell in select(matrix, args) if cell.obj in SMOKE_CODES
        and (cell.constrained or cell.identity or cell.path in ("B", "C", "D"))  # A 路径的连续格直接引用已入库结果，冒烟不跑
    ]
    for code in sorted({cell.obj for cell in picked if cell.path == "C"}):
        _fabricate_nine(fake, world, code, matrix)
    for cell in picked:
        ce.land_cell(root, matrix, cell, worlds, log=lambda line: print(line, flush=True) if args.verbose else None)
    print(f"冒烟：{len(picked)} 格写入 {fake / ce.RUNS_DIR}")
    return 0


def main(argv: list[str] | None = None, *, smoke_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十二：P0-B / P0-C 的全部格（零训练，每格只重放一次）")
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--path", default="", help="路径 A / B / C / D")
    parser.add_argument("--constrained", action="store_true", help="只取受限格")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板 + 伪造预测走完整条链路")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = ce.load_matrix(root)
    if args.list:
        cells = select(matrix, args) if args.cells or args.path else ce.all_cells(matrix)
        show(root, cells)
        return 0
    cells = select(matrix, args)
    if args.smoke_test:
        return smoke(root, matrix, args, smoke_root)
    worlds = ce.Worlds(root, matrix)
    started, ran, recovered, skipped = time.perf_counter(), [], [], []
    for cell in cells:
        action, reason = land_or_recover(
            root, matrix, cell, worlds, log=lambda line: print(line, flush=True) if args.verbose else None
        )
        if action == "ran":
            ran.append(cell.id)
        elif action == "recovered":
            recovered.append(cell.id)
        else:
            skipped.append((cell.id, reason))
        print(f"[{cell.id}] " + {"ran": "落盘", "recovered": "恢复渲染（不重跑实验）"}.get(action, "跳过：" + reason), flush=True)
    for name, reason in skipped:
        print(f"[{name}] 跳过：{reason}")
    print(f"跑 {len(ran)} 格、恢复渲染 {len(recovered)} 格、跳过 {len(skipped)} 格，用时 {time.perf_counter() - started:.0f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
