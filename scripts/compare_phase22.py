#!/usr/bin/env python
"""阶段二十二横向对比与实验报告入口（docs/PHASE22_REGISTER.md 第 6 ~ 7 节）。

只读已落盘的产物：78 个格的入库汇总与配置快照（``reports/indep_ai/phase22_execution_stability/runs/``）、A 路径连续数量与 P1 的入库汇总
（``p21_g03_f03_db06`` / ``p20_t2_db06`` / ``p21_g03_f03`` / ``p22_r1_six`` / ``p22_r2_six``）、Phase 19 的 P0 重放汇总（新基线 G2-0 与 ``C0-seq``）、
``p13a_base`` 的入库汇总、P0-A 的 ``p0a_divergence.json``、各格基准档的本地账本 / 成交明细（防空仓清单，读前交叉核对）、``T3_ASVOL`` 的
本地逐日净值（相关性，读前交叉核对）与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、不改任何阈值，写
``reports/indep_ai/phase22_execution_stability/comparison.md`` 与 ``.json``：首页四问（种子差异在哪一步被放大、统一账户分批执行扣费后改善了多少、
1,000 U 实际有多少订单受阻、多时点奖励与选轮各自的增量）、建议清单、登记对照的配对 Bootstrap、G2 六项两套参照 + 第七项观察门槛 +
6 相位下限、各路径细节与口径说明。

用法：
    uv run python scripts/compare_phase22.py
    uv run python scripts/compare_phase22.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；Ruff 仅锁定区既有 6 条 B905"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p22 as cp  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402

QUESTIONS = ("seed", "budget", "blocked", "reward")
LABELS = (
    "① 种子差异主要在哪一步被放大：",
    "② 统一账户分批执行扣费后改善了多少：",
    "③ 1,000 U 实际有多少订单受阻、哪些仍仅是估算：",
    "④ 多时点奖励与选轮各自带来什么增量：",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十二 千 U 永续合约执行与 AI 稳定性修复的横向对比")
    parser.add_argument(
        "--gate-1", choices=("passed", "failed", "unknown"), default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零新增告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    built = cp.build_p22_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(ec.write_report(built, Path(args.root) / cp.OUT_DIR))
    data = built["data"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + data["answers"][key])
    decisions = data["decisions"]
    print("建议保留：" + ("、".join(decisions["keep"]) or "没有"))
    print("建议停止：" + ("、".join(decisions["stop"]) or "没有"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
