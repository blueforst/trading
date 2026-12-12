#!/usr/bin/env python
"""阶段七十场实验的横向对比（docs/PHASE7_RISK_PARITY_SPEC.md 第 3 节、docs/TASK_BRIEF_PHASE7.md 第 2 节）。

只读取已落盘的 `reports/<branch>/<run_id>/summary.json` 与 `config_snapshot.yaml`（C1 / C3 / Y1 / Y2 / O2 / P1 / T2 / T3 / T4 / T5
+ BTC 买入持有），生成同台对比报告 `reports/portfolio/phase7_risk_parity/comparison.md` / `comparison.json`。不重跑任何实验、
不重算回测、不提供调参入口。

带 † 的两项是可选的本地补算（读不入库的 `outputs/` 明细，缺省不补、报告里显示 -）：T2 的各腿 s_vol 诊断与 Y1 的分年度明细。

用法：
    uv run python scripts/compare_phase7.py
    # 如实告知 Gate 1（防泄露与账务单元测试）的结果，并用本地明细补算 T2† / Y1†
    uv run python scripts/compare_phase7.py --gate-1 passed --gate-1-note "uv run pytest -q：全绿" \\
        --t2-ledger outputs/p6_port_t2_tri_pillar_o2/hourly_ledger.csv --y1-dir outputs/p5_carry_y1_baseline

退出码：报告写完即为 0（Gate 3 是否达标见报告，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.portfolio import compare_p7  # noqa: E402


def _path(value: str | None) -> Path | None:
    """命令行里的相对路径按仓库根目录解释（入库的对比报告里只写相对仓库根目录的形式）。"""
    if value is None:
        return None
    return Path(value) if Path(value).is_absolute() else REPO_ROOT / value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "阶段七风险平价横向对比：C1 / C3 / Y1 / Y2 / O2 / P1 / T2 / T3 / T4 / T5 + BTC 买入持有（只读已落盘的汇总与配置快照）"
        )
    )
    parser.add_argument("--out-dir", default=compare_p7.OUT_DIR, help="对比报告的输出目录")
    parser.add_argument(
        "--gate-1", choices=compare_p7.GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的状态，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 状态的备注（如 pytest 的通过数）")
    parser.add_argument(
        "--t2-ledger", default=None,
        help="可选：T2 的本地 hourly_ledger.csv，用来补算 T2† 两条腿的 s_vol 诊断",
    )
    parser.add_argument(
        "--y1-dir", default=None,
        help="可选：Y1 的本地明细目录（trades.csv 与 hourly_ledger.csv），用来补算 Y1† 的分年度明细",
    )
    args = parser.parse_args(argv)

    report = compare_p7.build_comparison(
        REPO_ROOT, gate_1=args.gate_1, gate_1_note=args.gate_1_note, t2_ledger=_path(args.t2_ledger), y1_dir=_path(args.y1_dir),
    )
    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    path = compare_p7.write_report(report, out_dir)
    print(f"对比报告已写入 {path}（随代码入库）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
