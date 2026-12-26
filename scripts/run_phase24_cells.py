"""【独立 AI 线 · 阶段二十四 Track 1A】资金级 50 / 50 内部轧差融合的格入口（docs/PHASE24_REGISTER.md 第 4.1 节、口径 K7 / K8）。

用法::

    uv run python scripts/run_phase24_cells.py --list                      # 列出登记的 6 格与落盘状态
    uv run python scripts/run_phase24_cells.py                             # 六格里还没落盘的各跑一次
    uv run python scripts/run_phase24_cells.py --cells p24_cap_b2_a        # 指定格
    uv run python scripts/run_phase24_cells.py --trigger                   # 六格齐了之后写 Track 1A → Track 3 的触发判定
    uv run python scripts/run_phase24_cells.py --smoke-test                # 合成面板 + 伪造预测，只写 outputs/_p24_cells_smoke/
    uv run python scripts/run_phase24_cells.py --blend-cell               # Track 1B 的零重训叠加格 p24_blend_csattn_reg_d（融合场落盘之后各跑一次）

每格落盘 ``reports/indep_ai/phase24_research/runs/<格>/{summary.json,summary.md,config_snapshot.yaml}`` 与完成标记；逐单明细留
``outputs/p24_cells/<格>/``（不入库）。已落盘的格拒绝覆写。只读开发面板（``outputs/p13a_dev_panels/panel``）、两条腿已入库的组级预测
（读入前过六段配置核对与 SHA-256 登记）与 Batch 2 市场级面板；不读封存盲测集与实盘前瞻封存区，不训练、不调参。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import yaml
from pathlib import Path
from typing import Any


_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.run_phase23_cells import _fabricate_smoke  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402

SMOKE_DIR = "outputs/_p24_cells_smoke"


def load_matrix(root: Path) -> dict[str, Any]:
    return ce.load_p24_matrix(root)


def select(matrix: dict[str, Any], args: argparse.Namespace) -> list[ce.Cell24]:
    cells = ce.p24_all_cells(matrix)
    if args.cells:
        wanted = [name.strip() for name in args.cells.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in {cell.id for cell in cells}]
        if unknown:
            raise SystemExit(f"不在 Phase 24 Track 1A 登记的格清单里：{unknown}")
        return [cell for cell in cells if cell.id in wanted]
    return cells


def show(root: Path, cells: list[ce.Cell24]) -> None:
    for cell in cells:
        state = ce.cell_state(root / ce.P24_RUNS_DIR / cell.id)
        label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
        extra = f" + {cell.mode}" if cell.mode != ce.REGIME_OFF else ""
        capital = f" 资金档 {cell.capital:g} U / 最小名义 {cell.min_notional:g} U" if cell.constrained else ""
        print(
            f"{cell.id:24s} 腿 A {cell.leg_a:20s} 腿 B {cell.leg_b:20s} 路径 {cell.path}{extra}{capital}  {label}"
        )
    print(f"共 {len(cells)} 格，已完成 {sum(ce.cell_state(root / ce.P24_RUNS_DIR / cell.id)['state'] == ce.STATE_COMPLETED for cell in cells)} 格")


def smoke(root: Path, matrix: dict[str, Any], args: argparse.Namespace, out_root: Path | None = None) -> int:
    """合成面板 + 伪造组级预测，把挑出的格各跑一遍，全部写进 ``SMOKE_DIR``（不写真实 reports/）。"""
    picked = select(matrix, args)
    params = ai.smoke_params(ce.p24_params(root, picked[0]))
    world = ai.build_world(params, smoke=True)
    fake = out_root if out_root is not None else root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    worlds = ce.P24Worlds(root, smoke=True, out_root=fake)
    made: dict[str, int] = {}
    for cell in picked:
        for run in (cell.leg_a, cell.leg_b):
            label = (root / ce.LOCAL_ROOT / run).as_posix()
            if label not in made:
                made[label] = 17 + len(made)
                worlds.fabricated[label] = _fabricate_smoke(fake, world, label, seed=made[label])
    for cell in picked:
        ce.p24_land_cell(root, matrix, cell, worlds, log=lambda line: print(line, flush=True) if args.verbose else None)
    print(f"冒烟：{len(picked)} 格写入 {fake / ce.P24_RUNS_DIR}")
    return 0


def trigger(root: Path, matrix: dict[str, Any], *, write: bool = True) -> dict[str, Any]:
    """K8 的触发判定：六格全部落盘之后才算；``write`` 时写 ``reports/indep_ai/phase24_research/track1a_trigger.json``（已有则核对一致、不改写）。"""
    verdict = ce.p24_track1a_trigger(root, matrix)
    if write:
        target = root / ce.P24_OUT_DIR / ce.P24_TRIGGER_FILE
        payload = json.dumps(verdict, ensure_ascii=False, indent=1, default=ce._jsonable) + "\n"
        if target.exists():
            if target.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"{target} 已经落盘且与本次判定不一致：触发判定只写一次")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            ce._write_atomic(target, payload)
    return verdict


def land_blend_cell(root: Path, args: argparse.Namespace) -> int:
    """Track 1B 的叠加格 p24_blend_csattn_reg_d：融合场 p24_blend_lgbm_csattn 的组级预测 + R0_DEF + D 路径（零重训、只跑一次）。"""
    matrix23 = yaml.safe_load((root / "docs/phase23_matrix.yaml").read_text(encoding="utf-8"))
    runs = root / ce.P24_RUNS_DIR / ce.P24_BLEND_CELL
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        print(f"[{ce.P24_BLEND_CELL}] 跳过：已落盘（完成）", flush=True)
        return 0
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        raise SystemExit(f"[{ce.P24_BLEND_CELL}] {state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果")
    cell, _ = ce.p24_blend_cell(load_matrix(root))
    if not (root / ce.LOCAL_ROOT / cell.prediction_run / "summary.json").exists():
        raise SystemExit(f"[{ce.P24_BLEND_CELL}] 融合场 {cell.prediction_run} 尚未入库：先跑 p24_blend_lgbm_csattn")
    started = time.perf_counter()
    ce.p24_land_blend_cell(root, matrix23, ce.P23Worlds(root), log=lambda line: print(line, flush=True) if args.verbose else None)
    print(f"[{ce.P24_BLEND_CELL}] 落盘，用时 {time.perf_counter() - started:.0f} 秒", flush=True)
    return 0


def main(argv: list[str] | None = None, *, smoke_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十四 Track 1A：资金级 50 / 50 内部轧差融合的 6 格（零重训）")
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--trigger", action="store_true", help="六格齐了之后写 Track 1A → Track 3 的触发判定（track1a_trigger.json）")
    parser.add_argument("--no-trigger", action="store_true", help="六格跑齐之后不自动写触发判定")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板 + 伪造预测走完整条链路")
    parser.add_argument("--blend-cell", action="store_true", help="Track 1B 的零重训叠加格 p24_blend_csattn_reg_d（融合场 p24_blend_lgbm_csattn 落盘之后）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.blend_cell:
        return land_blend_cell(root, args)
    matrix = load_matrix(root)
    cells = select(matrix, args)
    if args.list:
        show(root, cells)
        return 0
    if args.smoke_test:
        return smoke(root, matrix, args, smoke_root)
    worlds = ce.P24Worlds(root)
    started, ran, skipped = time.perf_counter(), [], []
    for cell in cells:
        runs = root / ce.P24_RUNS_DIR / cell.id
        state = ce.cell_state(runs)
        if state["state"] == ce.STATE_COMPLETED:
            skipped.append((cell.id, "已落盘（完成）"))
            print(f"[{cell.id}] 跳过：已落盘（完成）", flush=True)
            continue
        if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
            skipped.append((cell.id, f"{state['state']}（{state.get('marker')}）"))
            print(f"[{cell.id}] 跳过：{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果", flush=True)
            continue
        if not all((root / ce.LOCAL_ROOT / run / "summary.json").exists() for run in (cell.leg_a, cell.leg_b)):
            skipped.append((cell.id, "两条腿的预测来源尚未入库"))
            print(f"[{cell.id}] 跳过：两条腿的预测来源尚未入库", flush=True)
            continue
        clock = time.perf_counter()
        ce.p24_land_cell(root, matrix, cell, worlds, log=lambda line: print(line, flush=True) if args.verbose else None)
        ran.append(cell.id)
        print(f"[{cell.id}] 落盘，用时 {time.perf_counter() - clock:.0f} 秒", flush=True)
    for name, reason in skipped:
        print(f"[{name}] 跳过：{reason}")
    print(f"跑 {len(ran)} 格、跳过 {len(skipped)} 格，用时 {time.perf_counter() - started:.0f} 秒")
    if args.trigger or not args.no_trigger:
        try:
            verdict = trigger(root, matrix, write=args.trigger or not args.no_trigger)
        except FileNotFoundError as error:
            print(f"触发判定未写：{error}")
            return 0
        print(
            f"Track 1A 触发判定：Track1A_best = {verdict['track1a_best']}，净夏普 {verdict['median_sharpe_008'][verdict['track1a_best']]:.4f}"
            f"（门槛 {verdict['thresholds']['median_sharpe_008']}），种子组极差 {verdict['seed_range']:.4f}（上限 {verdict['thresholds']['seed_range']}），"
            f"1,000 U 最大回撤 {verdict['max_k1000_drop']:.4f}（上限 {verdict['thresholds']['max_k1000_drop']}）→ "
            f"{'触发 ' + verdict['trigger_run'] if verdict['passed'] else '不触发（严禁补跑）'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
