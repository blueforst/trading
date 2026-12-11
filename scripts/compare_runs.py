#!/usr/bin/env python
"""受控消融实验的横向对比报告（docs/PHASE1_V2_SPEC.md 第 3 节、docs/PHASE3_STF_SPEC.md 第 5 节、docs/PHASE3_V2_SPEC.md 第 3 节）。

读取 `reports/<run_id>/summary.json`（另从同目录的 `config_snapshot.yaml` 取关键参数），生成
`comparison.md` 与 `comparison.json`。本脚本只汇总已落盘的运行结果，不重跑实验、不重算回测、不提供任何调参入口；
唯一的例外是阶段三 v2 的空头毒区诊断：它按规格在 P3.5-Run2 已落盘的样本外预测上重放 4 组组合层设置
（零重训，只切换 `judge.portfolio` 里空头保护的开关）。

三个对比矩阵（`--matrix`）：
* `phase1_v2`（缺省）：阶段一基线 + Exp A~E → `reports/phase1_v2_ablation/`；
* `phase3`：阶段一基线 + Exp E + P3-Run1 + P3-Run2，另带 realized BTC beta、分年度净值与阶段三逐折训练概况
  → `reports/phase3_stf_ablation/`；
* `phase3_v2`：Exp E + P3-Run1 / P3-Run2 + P3.5-Run1 / Run2 / Run3，另带五分位年化收益的均值与中位数、多空分腿的价格 PnL
  与资金费率付息、各折最佳轮的分布，以及末尾的空头毒区诊断表 → `reports/phase3_v2_ablation/`。

用法：
    uv run python scripts/compare_runs.py --gate1 passed --gate1-note "uv run pytest -q → 403 passed"
    uv run python scripts/compare_runs.py --matrix phase3 --gate1 passed --gate1-note "..."
    uv run python scripts/compare_runs.py --matrix phase3_v2 --gate1 passed --gate1-note "..."

Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，运行汇总里没有记录，所以需要把 pytest 的结果如实告知；
不告知时报告里显示“未判定”。`--no-outputs` 时不读取本地明细：汇总里没有的指标（基线的净口径指标、旧运行的
realized BTC beta、Exp E 的五分位中位数）显示为 `-`，也不做空头毒区诊断（报告里如实写明）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.compare import GATE_1_STATUSES, MATRICES, build_report, write_report  # noqa: E402


def _resolve(path: str) -> Path:
    """相对路径按“当前工作目录 → 仓库根目录”解析。"""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="受控消融实验的横向对比报告（阶段一 v2 消融 / 阶段三 Crypto-STF）")
    parser.add_argument("--matrix", choices=tuple(MATRICES), default="phase1_v2", help="对比矩阵（默认 phase1_v2）")
    parser.add_argument("--reports-dir", default="reports", help="各实验运行汇总所在的目录（默认 reports）")
    parser.add_argument(
        "--outputs-dir", default="outputs",
        help="各实验不入库明细所在的目录；汇总里没有的指标（基线的净 RankIC / 压力测试表、旧运行的 realized BTC beta、Exp E 的"
             "五分位中位数）从这里补算；--matrix phase3_v2 的空头毒区诊断也读这里的样本外预测",
    )
    parser.add_argument("--no-outputs", action="store_true", help="不读取本地明细；汇总里没有的指标显示为 -，也不做空头毒区诊断")
    parser.add_argument(
        "--panel-dir", default="data/panel",
        help="本地面板目录：--matrix phase3 补算旧运行的 realized BTC beta 时读取 BTC 开盘价用；--matrix phase3_v2 的空头毒区诊断"
             "读取它拼接 funding_last（默认 data/panel）",
    )
    parser.add_argument(
        "--out-dir", default=None, help="对比报告的输出目录（默认 reports/phase1_v2_ablation、reports/phase3_stf_ablation 或 reports/phase3_v2_ablation）"
    )
    parser.add_argument(
        "--gate1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的 pytest 结果；汇总文件里没有，需如实告知",
    )
    parser.add_argument("--gate1-note", default="", help="Gate 1 的说明，例如 `uv run pytest -q → 403 passed`")
    args = parser.parse_args(argv)

    reports_dir = _resolve(args.reports_dir)
    outputs_dir = None if args.no_outputs else _resolve(args.outputs_dir)
    panel_dir = None if args.no_outputs else _resolve(args.panel_dir)
    diagnostic = None
    if args.matrix == "phase3_v2" and outputs_dir is not None:
        from src.phase3 import short_guard_diagnostic  # 惰性导入：只有这个矩阵用到（会带起 torch）

        diagnostic = short_guard_diagnostic(reports_dir, outputs_dir, panel_dir=panel_dir)
    report = build_report(
        reports_dir,
        outputs_dir,
        gate_1=args.gate1,
        gate_1_note=args.gate1_note,
        matrix=args.matrix,
        panel_dir=panel_dir,
        diagnostic=diagnostic,
    )
    out_dir = write_report(report, _resolve(args.out_dir) if args.out_dir else _resolve(MATRICES[args.matrix].out_dir))
    print(f"横向对比报告已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
