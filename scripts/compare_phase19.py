#!/usr/bin/env python
"""阶段十九横向对比与实验报告入口（docs/PHASE19_REGISTER.md 第 3 ~ 6 节）。

只读已落盘的产物：P0 回测器上的冻结预测重放（``reports/indep_ai/phase19_reward/p0_replay.json``）、P0 三份记录
（``repro_fixed.json`` / ``review_audit.json`` / ``reward_acceptance.json`` / ``repro_baseline.json``）、P2 报告
（``reports/indep_ai/p19_p2/p2_reject_model.json``）、各场入库汇总与配置快照（登记核对、训练诊断）、``T3_ASVOL`` 的本地逐日净值
（相关性，读前交叉核对）。不重跑训练、不调参、不改任何阈值，写 ``reports/indep_ai/phase19_reward/comparison.md`` 与 ``.json``：
首页四问（梯度修复改变了多少 / 截面损失能否改善扣费后表现 / 拒单的盈利是否超过错失的机会 / 下一轮保留哪条路线），附 P0 放行核对、
P1-A / P1-B 登记对照的配对 Bootstrap、训练诊断、G2 六项核心门槛（两套参照并列）、稳健性复核与口径说明。

用法：
    uv run python scripts/compare_phase19.py
    uv run python scripts/compare_phase19.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；Ruff 仅锁定区既有 6 条 B905"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p19 as cp  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402


def write_pair(root: Path, stem: str, data: dict, markdown: str) -> Path:
    """把报告的 JSON 与 Markdown 写到 ``reports/indep_ai/phase19_reward/<stem>.{json,md}``，返回 Markdown 路径。"""
    folder = Path(root) / cp.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十九 交易奖励函数与持仓决策的横向对比")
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

    built = cp.build_p19_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(write_pair(Path(args.root), cp.REPORT, built["data"], built["markdown"]))
    answers = built["data"]["answers"]
    print("① 梯度修复改变了多少：" + answers["p1a"])
    print("② 截面损失能否改善扣费后表现：" + answers["p1b"])
    print("③ 拒单的盈利是否超过错失的机会：" + answers["p2"])
    print("④ 下一轮保留哪条路线：" + answers["route"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
