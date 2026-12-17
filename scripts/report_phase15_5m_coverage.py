#!/usr/bin/env python
"""阶段十五-B：入池样本的 metrics_5m 覆盖率报告（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 3.1「先看覆盖再训练」；任务书 Step 2）。

只读开发验证面板 `outputs/p13a_dev_panels/panel`（经独立 AI 线的数据入口，断言 `max(timestamp) < 2026-06-01`）与严格 5 分钟
时间网格的导出产物 `outputs/p15_dev_5m_grid`（同样断言封存），不训练、不回测、不调参；写入
`reports/indep_ai/phase15b_mlp_5m/metrics_5m_coverage.{md,json}`。

覆盖率按决策月份 × 通道 × 样本外起点前 / 样本外窗内给出，另有逐折 × 拟合 / 验证 / 测试（与训练完全相同的切分）。主口径是
Top-20 交易池成员在每日 UTC 00 决策时点上的 288 槽窗口 `[t − 24h, t)`，另附 `2022-12 ~ 2026-05` 完整覆盖补充切片（不缩短
主计分窗）。样本表、币池与切分借 `p15_s2_tcn_dual_raw.yaml` 的数据 / 币池 / 切分口径（与第二批三组逐行相同）。

用法：
    uv run python scripts/report_phase15_5m_coverage.py           # 读面板与网格，生成覆盖率报告
    uv run python scripts/report_phase15_5m_coverage.py --check   # 只用已入库的 JSON 重新渲染 Markdown 并核对（不读任何面板）

退出码：0 = 完成；1 = 程序错误或 `--check` 核对不一致。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT, load_config  # noqa: E402
from src.indep_ai import dataset as ds  # noqa: E402
from src.indep_ai import grid_5m as g5  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import report as rp  # noqa: E402

CONFIG = "configs/indep_ai/p15_s2_tcn_dual_raw.yaml"
REPORT_DIR = "reports/indep_ai/phase15b_mlp_5m"
STEM = "metrics_5m_coverage"
SLICE_START, SLICE_END = datetime(2022, 12, 1, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC)


def shown(path: str, root: Path) -> str:
    """报告里只写仓库相对路径（入库文件不嵌检出目录的绝对路径）；仓库之外的原样照录。"""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build_report(root: Path = REPO_ROOT) -> dict:
    """读面板与网格 → 样本表全部入窗样本的 288 槽窗口覆盖率（只描述）。"""
    started = time.perf_counter()
    root = Path(root).resolve()
    params = ai.load_params(load_config(root / CONFIG))
    world = ai.build_world(params, smoke=False)
    folds = [
        {"fold": fold.index, "test_start": fold.test_start.date().isoformat(), "test_end": fold.test_end.date().isoformat(),
         **{split: rows for split, rows in zip(("fit", "val", "test"), ds.split_indices(world.table, world.codes, fold.index), strict=True)}}
        for fold in world.folds
    ]
    coverage = g5.coverage_report(
        world.grid, world.table, oos_start=world.oos_start, slice_start=SLICE_START, slice_end=SLICE_END, folds=folds,
    )
    coverage["slice"] = {"start": SLICE_START.strftime("%Y-%m"), "end": SLICE_END.strftime("%Y-%m")}
    grid_info = dict(world.grid.info)
    grid_info["source"] = shown(str(grid_info["source"]), root)
    return rp.jsonable({
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "config": CONFIG,
        "data": {"source": shown(str(world.info["source"]), root), "n_rows": world.info["n_rows"], "n_symbols": world.info["n_symbols"]},
        "window": ai.window_info(params, world), "grid": grid_info, "coverage": coverage, "elapsed_sec": time.perf_counter() - started,
    })


def check_report(root: Path = REPO_ROOT) -> tuple[bool, str]:
    """已入库的 JSON 重新渲染后与已入库的 Markdown 逐行相同（只差「生成时间」一行）。"""
    folder = Path(root) / REPORT_DIR
    saved = json.loads((folder / f"{STEM}.json").read_text(encoding="utf-8"))
    landed = (folder / f"{STEM}.md").read_text(encoding="utf-8").splitlines()
    fresh = rp.coverage_markdown(saved).splitlines()
    strip = lambda lines: [line for line in lines if not line.startswith("- 生成时间")]  # noqa: E731 - 只去掉时间戳一行
    same = strip(landed) == strip(fresh)
    return same, "一致" if same else "不一致"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十五-B：入池样本的 metrics_5m 覆盖率报告（只描述，不训练）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("--check", action="store_true", help="只用已入库的 JSON 重新渲染 Markdown 并核对，不读任何面板")
    args = parser.parse_args(argv)
    con = rp.make_console()
    root = Path(args.root)
    if args.check:
        same, note = check_report(root)
        con.print(f"[check] {REPORT_DIR}/{STEM}.md 与 JSON 重新渲染的结果{note}")
        return 0 if same else 1
    con.print(f"[1/2] 读取面板、刷新月度币池、构造样本表并读取 5 分钟网格（{CONFIG} 的数据口径）...")
    report = build_report(root)
    con.print(f"      {report['data']['n_rows']:,} 行 / {report['data']['n_symbols']} 个合约；网格 {report['grid']['n_rows']:,} 行 / {report['grid']['n_symbols']} 个合约；"
              f"入窗样本 {report['coverage']['n_eligible']:,} 个（{report['elapsed_sec']:.0f}s）")
    folder = root / REPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{STEM}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (folder / f"{STEM}.md").write_text(rp.coverage_markdown(report), encoding="utf-8", newline="\n")
    con.print(f"[2/2] 已写入 {REPORT_DIR}/{STEM}.md 与 {STEM}.json（随代码入库；不训练、不回测）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
