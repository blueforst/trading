#!/usr/bin/env python
"""阶段八 P1 微观结构实验的总对比与预登记裁决（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 第 2、3 节；任务书 B.3）。

只读取已落盘的 `reports/<branch>/<run_id>/summary.json`、`config_snapshot.yaml` 与 P0 体检汇总
`reports/portfolio/phase8_p0_audit/p0_audit.json`，输出一页标准对照
`reports/portfolio/phase8_micro_audit/comparison.md` / `comparison.json`：数据范围、独立事件数、基线、唯一改动、净夏普、
净年化、日线和小时回撤、成本压力测试、最大事件贡献，以及 #06（S1）与 #08（M1 / M2）每项的「继续验证 / 证据不足 / 停止」。
P1_09 与 T2_PSVOL 是纯对照，不裁决。不重跑任何实验、不重算回测、不提供调参入口。

用法：
    uv run python scripts/compare_phase8.py
    # 如实告知 Gate 1（防泄露与账务单元测试）的结果
    uv run python scripts/compare_phase8.py --gate-1 passed --gate-1-note "uv run pytest -q：全绿"

退出码：报告写完即为 0（各项裁决见报告，不与程序错误混淆）。缺少某场实验的汇总时直接报错。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.portfolio import compare_p8  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段八微观结构实验对照：S0 / S1 / M1 / M2 + 纯对照 P1_09 / T2_PSVOL（只读已落盘的汇总与 P0 体检汇总）"
    )
    parser.add_argument("--out-dir", default=compare_p8.OUT_DIR, help="对比报告的输出目录")
    parser.add_argument(
        "--gate-1", choices=compare_p8.GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的状态，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 状态的备注（如 pytest 的通过数）")
    args = parser.parse_args(argv)

    report = compare_p8.build_comparison(REPO_ROOT, gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    path = compare_p8.write_report(report, out_dir)
    for item in report["table"]:
        print(f"{item['code']:<8} 净夏普 {item['metrics'].get('sharpe')!s:<22} 结论：{item['verdict']}")
    print(f"对比报告已写入 {path}（随代码入库）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
