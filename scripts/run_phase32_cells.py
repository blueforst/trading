"""【独立 AI 线 · 阶段三十二】零重训格入口（Track 1A 多批分时 × Regime / 部分调仓、Track 1B 因果暴跌防线、Track 2 多空解耦派生、Track 3 三家族融合；
docs/PHASE32_REGISTER.md 口径 K32-2 / K32-3 / K32-10）。

用法::

    uv run python scripts/run_phase32_cells.py --list                                  # 列出登记的全部格与落盘状态
    uv run python scripts/run_phase32_cells.py --track 1a                              # 四个多批格 + 12 个小资金离散格（退化核对先行）
    uv run python scripts/run_phase32_cells.py --track 1a --no-small                   # 只跑四个多批格
    uv run python scripts/run_phase32_cells.py --track 1b                              # 四个暴跌防线格
    uv run python scripts/run_phase32_cells.py --track 2 [--r2]                        # 六个多空解耦派生格（--r2：另跑读并行检查点的六个 _r2 对照）
    uv run python scripts/run_phase32_cells.py --track 3 [--asym-best sqgate]          # 三个必跑融合格（+ 条件格 p32_blend3_asym_regd）
    uv run python scripts/run_phase32_cells.py --cells p32_tranche6_regd,p32_selloff_open00_regd
    uv run python scripts/run_phase32_cells.py --check-tranche1                        # 只重做退化核对（读已落盘的格，不重跑）

每格落盘 ``reports/indep_ai/phase32_<track>/runs/<格>/{summary.json,summary.md,config_snapshot.yaml}`` 与完成标记；逐单明细留
``outputs/p32_<track>_cells/<格>/``（不入库）。已落盘的格拒绝覆写。只读开发面板与 Batch 2 市场级面板（读入硬断言封存）；不读封存盲测集与
实盘前瞻封存区，不训练、不调参。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402

P32_TRANCHE1 = "p32_tranche1_check"
P32_REGIME_D = "p23_blend_best_regime_d"
P32_REGIME_D_DIR = "reports/indep_ai/phase23_orthogonal_alpha/runs"
P32_REGIME_D_DETAIL = "outputs/p23_cells"
P32_CHECK_PATH = "reports/indep_ai/phase32_tranche/tranche1_check.json"


def every_cell(matrix: dict[str, Any], *, small: bool = True, r2: bool = True, asym_best: str | None = "dir") -> list[ce.Cell32]:
    """登记的全部格（含条件格与 R2 对照）：Track 1A 的四个多批格 + 12 个小资金离散格、Track 1B 的四个暴跌防线格、Track 2 的六个派生格
    （+ 六个 ``_r2``）、Track 3 的三个必跑融合格 + 条件格。"""
    return [
        *ce.p32_tranche_cells(matrix), *([] if not small else ce.p32_tranche_small_cells(matrix)),
        *ce.p32_selloff_cells(matrix), *ce.p32_asym_cells(matrix, alt=False), *([] if not r2 else ce.p32_asym_cells(matrix, alt=True)),
        *ce.p32_tcn_cells(matrix, asym_best=asym_best),
    ]


def select(matrix: dict[str, Any], args: argparse.Namespace) -> list[ce.Cell32]:
    """按命令行挑格：``--cells`` 精确指定；否则按 ``--track``（Track 2 另可 ``--r2``，Track 3 的条件格另给 ``--asym-best``）。"""
    asym_best = (args.asym_best or "").strip() or None
    every = [
        *ce.p32_tranche_cells(matrix), *([] if args.no_small else ce.p32_tranche_small_cells(matrix)),
        *ce.p32_selloff_cells(matrix), *ce.p32_asym_cells(matrix, alt=False), *([] if not args.r2 else ce.p32_asym_cells(matrix, alt=True)),
        *ce.p32_tcn_cells(matrix, asym_best=asym_best),
    ]
    if args.cells:
        wanted = [name.strip() for name in args.cells.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in {cell.id for cell in every}]
        if unknown:
            raise SystemExit(f"不在 Phase 32 登记的格清单里：{unknown}")
        return [cell for cell in every if cell.id in wanted]
    if not args.track:
        raise SystemExit("要么用 --cells 指定格，要么用 --track 指定 1a / 1b / 2 / 3")
    picked = [cell for cell in every if cell.track == args.track]
    if args.track == "1a" and P32_TRANCHE1 not in {cell.id for cell in picked}:
        picked = [ce.p32_find_cell(ce.p32_tranche_cells(matrix), P32_TRANCHE1), *picked]
    return picked


def landed(root: Path, cell: ce.Cell32) -> str:
    return ce.cell_state(root / ce.P32_TRACK_DIRS[cell.track] / "runs" / cell.id)["state"]


def _diff(a: Any, b: Any, path: str, out: list[str]) -> None:
    """已入库 REGIME_D 汇总里有、且两份都有的键逐项比较（数值键按位相同）；B 路径多出的键（``phase22c``）单独列出。"""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a:
            if key not in b:
                out.append(f"{path}.{key}: 缺")
            else:
                _diff(a[key], b[key], f"{path}.{key}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: 长度 {len(a)} ≠ {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                _diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            out.append(f"{path}: {a!r} ≠ {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} ≠ {b!r}")


def check_tranche1(root: Path, *, log: Any = print) -> dict[str, Any]:
    """Track 1A 的精确退化核对：``p32_tranche1_check``（多批 ``[0]`` + ``phase_budget_allow_regime_resize`` + R0_DEF + D 0.50）必须与已入库的
    ``REGIME_D``（A 路径 + 同一 Regime 与 D）逐位相同——5 档成本的全部汇总键（已入库汇总里有的）、基准档的逐单成交与账本。"""
    mine = json.loads((root / ce.P32_TRACK_DIRS["1a"] / "runs" / P32_TRANCHE1 / "summary.json").read_text(encoding="utf-8"))
    ref = json.loads((root / P32_REGIME_D_DIR / P32_REGIME_D / "summary.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"cell": P32_TRANCHE1, "reference": f"{P32_REGIME_D_DIR}/{P32_REGIME_D}/summary.json", "tolerance": "bit-identical", "groups": {}, "identical": True}
    for group, block in mine["groups"].items():
        entry: dict[str, Any] = {"n_differences": 0, "differences": [], "extra_keys": {}}
        for tag, level in ref["groups"][group]["levels"].items():
            diffs: list[str] = []
            _diff(level, block["levels"][tag], f"levels[{tag}]", diffs)
            entry["n_differences"] += len(diffs)
            entry["differences"].extend(diffs[:50])
            entry["extra_keys"][tag] = sorted(set(block["levels"][tag]) - set(level))
        mine_fills = pl.read_csv(root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1a"] / P32_TRANCHE1 / f"fills_{group}.csv")
        ref_fills = pl.read_csv(root / P32_REGIME_D_DETAIL / P32_REGIME_D / f"fills_{group}.csv")
        common = [name for name in ref_fills.columns if name in mine_fills.columns]
        same_fills = mine_fills.height == ref_fills.height and ref_fills.select(common).equals(mine_fills.select(common))
        mine_ledger = pl.read_csv(root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1a"] / P32_TRANCHE1 / f"ledger_{group}.csv")
        ref_ledger = pl.read_csv(root / P32_REGIME_D_DETAIL / P32_REGIME_D / f"ledger_{group}.csv")
        common_l = [name for name in ref_ledger.columns if name in mine_ledger.columns]
        same_ledger = mine_ledger.height == ref_ledger.height and ref_ledger.select(common_l).equals(mine_ledger.select(common_l))
        entry.update({
            "n_fills": int(ref_fills.height), "n_fills_mine": int(mine_fills.height), "fills_identical": bool(same_fills),
            "fills_extra_columns": sorted(set(mine_fills.columns) - set(ref_fills.columns)), "n_ledger": int(ref_ledger.height),
            "ledger_identical": bool(same_ledger), "ledger_extra_columns": sorted(set(mine_ledger.columns) - set(ref_ledger.columns)),
        })
        entry["identical"] = entry["n_differences"] == 0 and same_fills and same_ledger
        entry["max_abs_diff_daily_returns_08"] = float(
            np.max(np.abs(np.asarray(block["levels"]["0.0800%"]["daily_returns"]) - np.asarray(ref["groups"][group]["levels"]["0.0800%"]["daily_returns"])))
        )
        report["groups"][group] = entry
        report["identical"] &= bool(entry["identical"])
        log(f"  {group}: 汇总差异 {entry['n_differences']} 项，成交 {entry['n_fills']} / {entry['n_fills_mine']} 笔 {'逐位相同' if same_fills else '不同'}，账本 {'逐位相同' if same_ledger else '不同'}")
    report["verdict"] = "IDENTICAL" if report["identical"] else "DIFFERENT"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--track", default="", help="1a / 1b / 2 / 3")
    parser.add_argument("--no-small", action="store_true", help="Track 1A 不跑 12 个小资金离散格")
    parser.add_argument("--r2", action="store_true", help="Track 2 另跑读并行检查点的六个 _r2 对照格")
    parser.add_argument("--asym-best", default="", help="Track 3 条件格 p32_blend3_asym_regd：K_ASYM32 standalone 过线的那一派生变换（dir / sqgate / unif_short）")
    parser.add_argument("--check-tranche1", action="store_true", help="只重做退化核对（读已落盘的 p32_tranche1_check，不重跑）")
    parser.add_argument("--force", action="store_true", help="退化核对不通过也继续跑其余格（结果照常落盘，门槛如实记不过）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root
    matrix = ce.p32_load_matrix(root)
    log = lambda line: print(line, flush=True)  # noqa: E731
    if args.list:
        for cell in every_cell(matrix):
            state = landed(root, cell)
            log(f"{cell.track:>2}  {cell.id:<40} {state:<11} {cell.label}")
        return 0
    def _degradation_gate() -> dict[str, Any]:
        """P0-2 fail-closed：退化核对无条件阻断（不接受 --force 绕过；完整预期组集合 / 全部基线列 / 行数 / 数值任一不符即停）。"""
        report = check_tranche1(root, log=log if args.verbose else lambda _line: None)
        (root / P32_CHECK_PATH).parent.mkdir(parents=True, exist_ok=True)  # 干净检出里可能还没有这个目录
        (root / P32_CHECK_PATH).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if not report["identical"] or sorted(report.get("groups", {})) != ["g1", "g2", "g3"] or report.get("verdict") != "IDENTICAL":
            raise SystemExit(2)
        log(f"退化核对：{report['verdict']}")
        return report

    if args.check_tranche1:
        _degradation_gate()
        return 0
    if not (root / P32_CHECK_PATH).is_file():  # 修订 01 Part B P0-2：退化核对记录缺失同样是缺证——无条件退出 2，不靠「只在文件存在时才核验」放行
        raise SystemExit(2)
    prior = json.loads((root / P32_CHECK_PATH).read_text(encoding="utf-8"))  # 已落盘的退化核对也先核验，失败即拒绝跑任何格（缺证 / 基线变动 fail-closed）
    if prior.get("verdict") != "IDENTICAL" or not prior.get("identical") or sorted(prior.get("groups", {})) != ["g1", "g2", "g3"]:
        raise SystemExit(2)
    cells = select(matrix, args)
    pending = [cell for cell in cells if landed(root, cell) == ce.STATE_MISSING]
    blocked = [cell.id for cell in cells if landed(root, cell) not in (ce.STATE_MISSING, ce.STATE_COMPLETED)]
    if blocked:
        raise SystemExit(f"以下格落盘状态不是 completed（fail-closed，拒绝覆写或混用）：{blocked}")
    log(f"Phase 32 零重训格：{len(cells)} 个登记，{len(pending)} 个待跑")
    worlds = ce.P32Worlds(root)
    started = time.perf_counter()
    for cell in pending:
        if cell.id == P32_TRANCHE1:  # 退化核对先行：无条件阻断（P0-2）
            ce.p32_land_cell(root, cell, worlds, log=log if args.verbose else lambda _line: None)
            _degradation_gate()
            continue
        ce.p32_land_cell(root, cell, worlds, log=log if args.verbose else lambda _line: None)
        log(f"[{cell.id}] 已落盘（累计 {(time.perf_counter() - started) / 60:.1f} 分钟）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
