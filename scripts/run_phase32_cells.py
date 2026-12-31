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

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.joint import compare_p32 as cp  # noqa: E402

P32_TRANCHE1 = cp.TRANCHE1_CELL
P32_REGIME_D = cp.OBJECTS["REGIME_D"]["id"]
P32_REGIME_D_DIR = cp.OBJECTS["REGIME_D"]["folder"]
P32_REGIME_D_DETAIL = Path(cp.OBJECTS["REGIME_D"]["fills"]).parent.as_posix()  # 明细目录的父目录（不含格代号，与旧用法 root / DETAIL / 格 拼接一致）
P32_CHECK_PATH = cp.TRANCHE1_CHECK_PATH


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


def check_tranche1(root: Path, *, log: Any = print) -> dict[str, Any]:
    """退化核对本体住在 :func:`src.joint.compare_p32.check_tranche1`（二次返工 V2-P0-2：完整列集合 + 双方 summary / fills / ledger 的 SHA-256 进记录）。"""
    return cp.check_tranche1(root, log=log)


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
        ce._write_atomic(root / P32_CHECK_PATH, json.dumps(report, ensure_ascii=False, indent=1) + "\n")  # 二次返工 V2-P0-2：原子写，不留半截记录
        if not report["identical"] or sorted(report.get("groups", {})) != ["g1", "g2", "g3"] or report.get("verdict") != "IDENTICAL":
            raise SystemExit(2)
        log(f"退化核对：{report['verdict']}（记录绑定 {len(report['inputs'])} 个输入文件的 SHA-256）")
        return report

    if args.check_tranche1:
        _degradation_gate()
        return 0
    cells = select(matrix, args)
    pending = [cell for cell in cells if landed(root, cell) == ce.STATE_MISSING]
    blocked = [cell.id for cell in cells if landed(root, cell) not in (ce.STATE_MISSING, ce.STATE_COMPLETED)]
    if blocked:
        raise SystemExit(f"以下格落盘状态不是 completed（fail-closed，拒绝覆写或混用）：{blocked}")
    # 修订 01 Part B P0-2 → 二次返工 V2-P0-2：已落盘的退化核对记录先核验——结构合格 + 它绑定的每个输入文件当前 SHA-256 与记录一致
    # （基线或核对格在记录落盘后被改过即 fail-closed）。记录缺失 / 不可信时只有两条路：核对格已落盘 → 先补做核对；
    # 本次选中的格里有核对格 → 首次建格，先单独落地它再立刻核对。在核对 IDENTICAL 之前严禁运行任何其余格。
    record_path = root / P32_CHECK_PATH
    problems = ["退化核对记录缺失（缺证）"] if not record_path.is_file() else cp.tranche1_record_problems(root, json.loads(record_path.read_text(encoding="utf-8")))
    if problems:
        log(f"退化核对记录不可信：{'；'.join(problems)}")
        tranche1 = next((cell for cell in every_cell(matrix) if cell.id == P32_TRANCHE1), None)
        assert tranche1 is not None
        if landed(root, tranche1) == ce.STATE_COMPLETED:  # 核对格已落盘、只是记录缺失 / 过期：先补做核对，通过才继续（不论本次选了哪些格）
            _degradation_gate()
        elif tranche1 not in pending:  # 既没有可信记录、本次也不会落地核对格：退出 2，一个格都不跑
            raise SystemExit(2)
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
