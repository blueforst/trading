#!/usr/bin/env python
"""阶段十八 P0 执行敞口历史审计入口（docs/PHASE18_REGISTER.md 第 2 节；任务书 docs/TASK_BRIEF_PHASE18_EXPOSURE_AND_LOW_TURNOVER.md 第 3 节）。

只读十二场入库运行——四组固定预测（G2-0 / M0 / M2 / C0-seq）各在三条路径上：旧死区（源运行）、阶段十七缩放后死区（p17_db_*）、
缩放后死区 + 订单复核（新基线 p18_or_*）——的汇总与本地基准档明细：逐集成组带敞口追踪与决策追踪重放，先与入库汇总、本地成交 / 账本明细
逐项对账再统计（对不上直接报错，不补算、不猜）。另跑一遍仓库根目录的合成复现脚本（兼容模式必须保留任务书的失败样例，开关打开 8 例合规）。
写 reports/indep_ai/phase18/exposure_audit.md 与 .json（随代码入库）；逐决策四项组合、逐合约明细与逐小时盯市敞口另存
outputs/phase18_exposure_audit/（本地明细，不入库）。不重跑训练、不调参、不改任何阈值。

用法：
    uv run python scripts/audit_phase18_exposure.py
    uv run python scripts/audit_phase18_exposure.py --smoke-test        # 合成世界走完整条链路，只写 outputs/_p18_smoke/
    # 如实告知 Gate 1（pytest 全绿 + Ruff 零新增告警）的结论
    uv run python scripts/audit_phase18_exposure.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写成即 0；缺少任何一场入库汇总或本地预测、任何一条对账不过、合成复现脚本的结论变了，都直接报错（非 0）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import exposure_audit as ea  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import universe as un  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

SMOKE_DIR = "outputs/_p18_smoke"  # 冒烟的落点（只写 outputs/，不写 reports/）
DETAIL_DIR = "outputs/phase18_exposure_audit"  # 真实数据的逐决策 / 逐合约 / 逐小时明细（不入库）


def smoke_bundle() -> dict[str, Any]:
    """合成世界上的十二条重放：阶段十六的冒烟面板 + 合成样本外预测，四组「模型」用不同的预测种子、三个集成组各一条账本；
    每条路径的「入库汇总」就是它自己的 :func:`bt.evaluate` 结果（对账在这里必然自洽，走通的是整条统计与渲染链路）。"""
    import yaml

    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "indep_ai" / "p18_or_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    base = params.cost.base_tag
    groups = list(params.repetitions)
    audits: dict[tuple[str, str, str], dict[str, Any]] = {}
    results: dict[tuple[str, str, str], bt.BacktestResult] = {}
    frames: dict[tuple[str, str, str], dict[str, Any]] = {}
    landed: dict[tuple[str, str], dict[str, Any]] = {}
    for k, (code, _, _, _) in enumerate(ea.MODELS):
        preds = {rep: _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=11 + 3 * k + g) for g, rep in enumerate(groups)}
        for path in ea.PATHS:
            run_id, levels = f"smoke_{code}_{path}", {}
            for rep in groups:
                result = ea.replay_with_trace(dense, pools, preds[rep], ea.rules_for(params.rules, path), params.cost.levels[base], start=world.oos_start, end=world.oos_end)
                levels[rep] = bt.evaluate(result, btc_ret=world.btc_ret, with_series=True)
                audits[(code, path, rep)] = ea.audit_group(result, dense, levels[rep], fills=None, ledger=None, window=None)
                results[(code, path, rep)] = result
                frames[(code, path, rep)] = result.exposure.frames()  # type: ignore[union-attr]
            landed[(code, path)] = {
                "run_id": run_id, "window": {"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat()},
                "runs": {rep: {"levels": {base: levels[rep]}} for rep in groups},
            }
    return {
        "dense": dense, "groups": groups, "base_tag": base, "audits": audits, "results": results, "landed": landed, "frames": frames,
        "window": {"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_folds": len(ai.build_folds(params.folds))},
    }


def write_details(folder: Path, frames: dict[tuple[str, str, str], dict[str, Any]]) -> int:
    """逐决策 / 逐合约 / 逐小时明细落成 parquet（本地，不入库）；返回文件数。"""
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    for (code, path, rep), parts in frames.items():
        for name, frame in parts.items():
            frame.write_parquet(folder / f"{code}__{path}__{rep}__{name}.parquet")
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十八 P0 执行敞口历史审计（只读）")
    parser.add_argument("--smoke-test", action="store_true", help="合成世界走完整条链路，只写 outputs/_p18_smoke/，不写 reports/")
    parser.add_argument("--gate-1", choices=("passed", "failed", "unknown"), default="unknown", help="Gate 1 的结论，由调用方如实告知；缺省 unknown")
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if args.smoke_test:
        built = ea.build_audit_report(bundle=smoke_bundle(), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
        folder = Path(args.root) / SMOKE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / ea.REPORT
    else:
        built = ea.build_audit_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
        folder = Path(args.root) / ea.OUT_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / ea.REPORT
        write_details(Path(args.root) / DETAIL_DIR, built["frames"])  # 逐决策 / 逐合约 / 逐小时明细（本地，不入库）
    stem.with_suffix(".json").write_text(json.dumps(jsonable(built["data"]), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    stem.with_suffix(".md").write_text(built["markdown"], encoding="utf-8", newline="\n")
    release = built["data"]["release"]
    print(stem.with_suffix(".md"))
    for key, value in built["data"]["answers"].items():
        print(f"{key}: {value}")
    print(f"放行条件：{ea.release_verdict_text(release)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
