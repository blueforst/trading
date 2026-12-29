"""【阶段三十】零重训格与触发判定的入口（docs/PHASE30_REGISTER.md 第 3.3 ~ 3.6 节；口径 K30-3 / K30-5 / K30-13）。

用法::

    uv run python scripts/run_phase30_cells.py --track diag  --list          # Track 0B：两场交叉融合与两个格的落盘状态
    uv run python scripts/run_phase30_cells.py --track diag                  # 融合运行没落盘的先落（各只跑一次）→ 未落盘的格 → diag_check.json
    uv run python scripts/run_phase30_cells.py --track exec                  # Track 1：四个慢入快出格 → trigger.{json,md}（K_EXEC30）
    uv run python scripts/run_phase30_cells.py --track 2a                   # Stage 2A：三场 LGBM 落盘后的机械选型 → reports/indep_ai/phase30_adapt/stage2a_select.json
    uv run python scripts/run_phase30_cells.py --track adapt                 # Track 2B：融合运行 p30_blend_adapt_r1 → 格 → trigger（K_ADAPT30）
    uv run python scripts/run_phase30_cells.py --track film                  # Track 3：融合运行 p30_blend_film_raw → 两个格 → trigger（K_FILM30）
    uv run python scripts/run_phase30_cells.py --track exec --cells a,b      # 指定的格（逗号分隔）
    uv run python scripts/run_phase30_cells.py --track film --trigger        # 只做触发判定（对象齐备后，只写一次）

每格落盘 ``reports/indep_ai/phase30_<轨>/runs/<格>/``（汇总、快照与完成标记），逐单明细留 ``outputs/p30_<轨>_cells/<格>/``（不入库）；已落盘的格
拒绝覆写。训练场（三场 LGBM、两场 MLP）不在这里启动（各自用 scripts/run_phase9_indep_ai.py 跑一次）。融合运行走既有 ``--blend-preds`` 路径
（零重训、两个源的组级预测在每个决策时点的截面上各做 Z-score 后 50 / 50）。触发判定只读入库汇总；⑤ / |ρ| 的参照 ``p23_ref_t3_dev`` 经登记册核验后
读入，核验不通过即缺证、不算通过。本脚本只读开发面板、Batch 2 市场级面板与已入库预测（读入硬断言封存），不训练、不调参。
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

from src.config import REPO_ROOT, load_config  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import compare_p23 as c23  # noqa: E402  |ρ| 的参照：纯开发窗 T3_ASVOL（登记册核验在 rule_reference 里；只在触发判定时调用）
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import report as rp  # noqa: E402


def _quiet(line: str) -> None:
    return None


def _log(line: str) -> None:
    print(line, flush=True)


def _blend_spec(root: Path, matrix: dict[str, Any], track: str) -> list[tuple[str, str, list[str]]]:
    """这一轨要落盘的融合运行：``(运行名, 配置, [左源目录, 右源目录])``（相对仓根）。"""
    if track == "0b":
        return [
            (f"p30_diag_blend_{str(item['id'])[len('p30_diag_'):-len('_reg_d')]}", f"configs/indep_ai/p30_diag_blend_{str(item['id'])[len('p30_diag_'):-len('_reg_d')]}.yaml",
             [f"outputs/{item['left_run']}", f"outputs/{item['right_run']}"])
            for item in matrix["track0b_p28_cross_diag"]["cells"]
        ]
    if track == "adapt":
        name = str(matrix["track2_debt4_adaptation"]["stage2b_fusion_and_cells"]["blend_id"])
        select = root / matrix["track2_debt4_adaptation"]["stage2b_selection_rule"]["record_path"]
        if not select.exists():
            raise FileNotFoundError(f"Stage 2A 的机械选型还没有落盘（{select.as_posix()}）：先跑完三场 LGBM 并写 stage2a_select.json")
        mode = str(json.loads(select.read_text(encoding="utf-8"))["Adapt_mode"])
        return [(name, f"configs/indep_ai/{name}.yaml", [f"outputs/p30_lgbm_{mode}", "outputs/p30_mlp_adapt"])]
    if track != "film":
        return []  # Track 1 只重放已落盘的组级预测，没有融合运行
    section = matrix["track3_debt12_film_ctx"]["fusion_and_cells"]
    return [(str(section["blend_id"]), f"configs/indep_ai/{section['blend_id']}.yaml", [f"outputs/{section['left_run']}", f"outputs/{section['right_run']}"])]


def _run_blends(root: Path, matrix: dict[str, Any], track: str, log) -> list[str]:
    """这一轨的融合运行：已有入库汇总的跳过，没有的各跑一次（零重训；两个源的预测文件必须都在）。"""
    done: list[str] = []
    for name, config, sources in _blend_spec(root, matrix, track):
        cfg = load_config(str(root / config))
        landed = root / str(cfg["run"]["reports_dir"]) / name / "summary.json"
        if landed.exists():
            print(f"[blend] {name} 已落盘（{landed.relative_to(root).as_posix()}），不重跑", flush=True)
            continue
        for source in sources:
            if not (root / source / "predictions_g1.parquet").exists():
                raise FileNotFoundError(f"{name}：融合源 {source} 的组级预测不在（先跑完它的训练）")
        print(f"[blend] {name}：{sources[0]} + {sources[1]}（50 / 50，不训练）...", flush=True)
        ai.run_indep_ai(cfg, console=rp.make_console(), blend_preds=[str(root / source) for source in sources])
        done.append(name)
    return done


def show(root: Path, matrix: dict[str, Any], track: str) -> None:
    for name, config, sources in _blend_spec(root, matrix, track):
        cfg = load_config(str(root / config))
        print(f"blend {name}: {'落盘' if (root / str(cfg['run']['reports_dir']) / name / 'summary.json').exists() else '未落盘'} ← {' + '.join(sources)}")
    for cell in ce.p30_all_cells(matrix, exec_best=ce.p30_exec_best_of(root, matrix)):
        if cell.track == track:
            print(f"cell  {cell.id}: {'落盘' if ce.p30_summary_path(root, cell).exists() else '未落盘'} ← {cell.prediction_run} {ce.p30_exec_switches(cell)} {cell.mode}")


def land(root: Path, matrix: dict[str, Any], cell: ce.Cell30, worlds: ce.P25Worlds, log) -> str:
    if ce.p30_summary_path(root, cell).exists():
        return "已落盘"
    ce.p30_land_cell(root, matrix, cell, worlds, log=log)
    return "ran"


def write_stage2a_select(root: Path, matrix: dict[str, Any]) -> int:
    """Stage 2A 的机械选型（只读三场 LGBM 的入库汇总；只写一次）：Adapt_mode 决定 p30_mlp_adapt / p30_blend_adapt_r1 的 folds 与 LGBM 一侧的来源。"""
    path = root / matrix["track2_debt4_adaptation"]["stage2b_selection_rule"]["record_path"]
    if path.exists():
        print(f"[2a] 选型记录已存在（{path.relative_to(root).as_posix()}），不重写")
        return 0
    record = ce.p30_stage2a_select(root, matrix)
    path.parent.mkdir(parents=True, exist_ok=True)
    ce._write_atomic(path, json.dumps(record, ensure_ascii=False, indent=1, default=ce._jsonable) + "\n")
    print(f"[2a] Adapt_mode = {record['Adapt_mode']}（{record['rule_branch']}）；六时点中位 " + " / ".join(
        f"{mode} {value:.4f}" for mode, value in record["six_phase_median"].items()
    ) + f" → {path.relative_to(root).as_posix()}", flush=True)
    return 0


def write_trigger(root: Path, matrix: dict[str, Any], track: str) -> int:
    path = root / ce.P30_OUT_DIR[track] / ce.P30_TRIGGER_FILE
    if track == "0b":  # Track 0B 的只读核对（命令行的 diag 别名在 main 里已换成 0b）
        return write_diag_check(root, matrix)
    if path.exists():
        print(f"[trigger] 已存在（{path.relative_to(root).as_posix()}），不重写")
        return 0
    t3, evidence = c23.rule_reference(root)
    trigger = ce.p30_exec_trigger(root, matrix) if track == "exec" else (
        ce.p30_adapt_trigger(root, matrix, None if t3 is None else (t3["dates"], t3["returns"]), evidence) if track == "adapt" else (
            ce.p30_film_trigger(root, matrix, None if t3 is None else (t3["dates"], t3["returns"]), evidence)
        )
    )
    ce.p30_write_trigger(root, track, trigger)
    best = (trigger.get("Exec_best") or trigger.get("Adapt_best") or trigger.get("Film_best") or {}).get("cell")
    print(f"[trigger] {trigger['gate']}：过线 {trigger['n_passed']} / {trigger['n_candidates']}；best = {best or '无'} → {path.relative_to(root).as_posix()}", flush=True)
    return 0


def write_diag_check(root: Path, matrix: dict[str, Any]) -> int:
    """Track 0B 的只读核对落盘（``diag_check.{json,md}``，只写一次）：对角线两项对矩阵引用值、交叉格与对角线格的规则逐键相同、2×2 矩阵的读数。
    主效应 / 交互项与它们的 Bootstrap 区间在横向对比（``scripts/compare_phase30.py``）里算。"""
    path = root / ce.P30_OUT_DIR["0b"] / "diag_check.json"
    if path.exists():
        print(f"[diag] 核对已存在（{path.relative_to(root).as_posix()}），不重写")
        return 0
    section = matrix["track0b_p28_cross_diag"]
    windows = matrix["physical_diagnostics"]["reversal_windows"]
    cells = {cell.id: cell for cell in ce.p30_diag_cells(matrix)}
    missing = [cell_id for cell_id in cells if not ce.p30_summary_path(root, cells[cell_id]).exists()]
    if missing:
        raise FileNotFoundError(f"Track 0B 的格还没有全部落盘（缺 {len(missing)} 个：{', '.join(missing)}）")
    diagonal = {}
    for key, item in section["diagonal_checks"].items():
        run_id = str(item["run_id"])
        landed = json.loads((root / ce.P28_MS_RUNS_DIR / run_id / "summary.json").read_text(encoding="utf-8"))
        got = ce.p25_median_sharpe(landed, ce.P30_PRIMARY)
        if abs(got - float(item["expected_sr08"])) > 5e-5:
            raise ValueError(f"对角线 {run_id} 的 0.08% 档跨组中位净夏普 {got:.6f} 与矩阵引用 {item['expected_sr08']} 不一致")
        diagonal[key] = {"run_id": run_id, "expected_sr08": float(item["expected_sr08"]), "landed_sr08": got, "facts": ce.p30_candidate_facts(landed, windows)}
    reference = json.loads((root / ce.P28_MS_RUNS_DIR / "p28_ms_blend_28d_reg_d" / "summary.json").read_text(encoding="utf-8"))
    cross = {}
    for cell_id, cell in cells.items():
        summary = ce.p30_load_summary(root, cell)
        same = {key: summary[key] == reference[key] for key in ("rules", "tier", "signal_mode", "path", "mode", "defillama_lag")}
        if not all(same.values()):
            raise ValueError(f"{cell_id} 与对角线格的规则不逐键相同：{same}")
        cross[cell_id] = {"blend_run": cell.prediction_run, "same_rules_as_diagonal": same, "facts": ce.p30_candidate_facts(summary, windows)}
    check = {
        "stage": ce.P30_STAGE, "track": "0b", "enters_dsr_pool": False, "primary_tag": ce.P30_PRIMARY, "diagonal": diagonal, "cross": cross,
        "matrix": {  # 2×2：(LGBM 维数, MLP 维数) → 格
            "28_28": {"cell": "p28_ms_blend_28d_reg_d", "source": diagonal["d28_28"]},
            "42_42": {"cell": "p28_ms_blend_gate_reg_d", "source": diagonal["d42_42"]},
            "28_42": {"cell": "p30_diag_lgbm28_mlp42_reg_d", "source": cross["p30_diag_lgbm28_mlp42_reg_d"]},
            "42_28": {"cell": "p30_diag_lgbm42_mlp28_reg_d", "source": cross["p30_diag_lgbm42_mlp28_reg_d"]},
        },
        "conventions": {"six_phase": "各相位跨集成组中位净夏普 → 六个数的中位 / 最小（口径 K30-1）", "reversal": "两端含的窗口内日收益复合 − 1，跨组中位；五窗算术和（口径 K30-2）"},
    }
    rows = []
    for key, label in (("28_28", "LGBM 28 × MLP 28（对角）"), ("28_42", "LGBM 28 × MLP 42（交叉）"), ("42_28", "LGBM 42 × MLP 28（交叉）"), ("42_42", "LGBM 42 × MLP 42（对角）")):
        facts = check["matrix"][key]["source"]["facts"]
        rows.append((label, f"{facts['utc00_08']:.4f}", f"{facts['six_phase_median']:.4f} / {facts['six_phase_min']:.4f}", f"{facts['m123']['M1']:.3f} / {facts['m123']['M2']:.3f} / {facts['m123']['M3']:.3f}",
                     f"{facts['reversal_sum']:+.4f}", f"{facts['mdd']:.2%}", f"{facts['ann_turnover']:.1f}×", f"{facts['seed_range']:.3f}"))
    lines = [
        "# 阶段三十 Track 0B · Phase 28 2×2 交叉融合诊断（只读核对）", "",
        "- 对角线两项与矩阵引用逐项一致：" + "；".join(f"`{v['run_id']}` {v['landed_sr08']:.4f}（引用 {v['expected_sr08']:.4f}）" for v in diagonal.values()),
        "- 两个交叉格与对角线格的规则逐键相同（`rules` / 门槛 / 信号模式 / 路径 / Regime / DefiLlama 滞后）；主效应与交互项的 Bootstrap 区间见横向对比报告。", "",
        "| 2×2 | UTC 00 净夏普 0.08% | 六时点中位 / 最差 | M1 / M2 / M3 | 五窗之和 | 日线最大回撤 | 换手 | 极差 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *("| " + " | ".join(row) + " |" for row in rows), "",
        "- 纯诊断、不进 DSR 试验池、不构成提名；每格只跑一次、零调参。", "",
    ]
    check["markdown"] = "\n".join(lines)
    for target, text in ((path, json.dumps(check, ensure_ascii=False, indent=1, default=ce._jsonable) + "\n"), (path.with_suffix(".md"), check["markdown"])):
        ce._write_atomic(target, text)  # 与触发判定同一个原子写入口；上面的 exists 守卫保证只写一次
    print(f"[diag] 对角线核对通过；2×2 读数 → {path.relative_to(root).as_posix()}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段三十：零重训格（Track 0B / 1 / 2B / 3）与触发判定")
    parser.add_argument("--track", required=True, choices=[*ce.P30_TRACKS, "diag", "2a"], help="哪一轨（diag = Track 0B 的别名；2a = Stage 2A 的机械选型记录）")
    parser.add_argument("--list", action="store_true", help="只列融合运行与格的落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--trigger", action="store_true", help="只做触发判定（对象齐备后，只写一次）")
    parser.add_argument("--no-trigger", action="store_true", help="跑完之后不做触发判定")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = args.root.resolve()
    args.track = "0b" if args.track == "diag" else args.track
    matrix = ce.p30_load_matrix(root)
    if args.track == "2a":
        return write_stage2a_select(root, matrix)
    if args.list:
        show(root, matrix, args.track)
        return 0
    if args.trigger:
        return write_trigger(root, matrix, args.track)
    log = _log if args.verbose else _quiet
    blends = _run_blends(root, matrix, args.track, log) if args.track != "exec" else []
    worlds = ce.P25Worlds(root)
    best = ce.p30_exec_best_of(root, matrix)
    picked = [ce.p30_find_cell(matrix, name.strip(), exec_best=best) for name in args.cells.split(",") if name.strip()] if args.cells else [
        cell for cell in ce.p30_all_cells(matrix, exec_best=best) if cell.track == args.track
    ]
    started, ran = time.perf_counter(), []
    for cell in picked:
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    print(f"融合 {len(blends)} 场（{', '.join(blends) or '无'}）；跑 {len(ran)} 格（{', '.join(ran) or '无'}）；用时 {time.perf_counter() - started:.0f} 秒", flush=True)
    return 0 if args.no_trigger or args.cells else write_trigger(root, matrix, args.track)


if __name__ == "__main__":
    sys.exit(main())
