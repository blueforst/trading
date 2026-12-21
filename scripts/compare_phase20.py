#!/usr/bin/env python
"""阶段二十横向对比与实验报告入口（docs/PHASE20_REGISTER.md 第 3 ~ 5 节）。

只读已落盘的产物：11 场入库汇总与配置快照（``reports/indep_ai/p20_*/``）、Phase 19 的 P0 重放汇总
（``reports/indep_ai/phase19_reward/p0_replay.json``）、``p13a_base`` 与 ``p19_a3_c2_fix`` 的入库汇总、各场基准档的本地账本 / 成交明细
（防空仓清单，读前交叉核对）与 ``T3_ASVOL`` 的本地逐日净值（相关性，读前交叉核对）。不重跑训练、不调参、不改任何阈值，写
``reports/indep_ai/phase20_c2_turnover/comparison.md`` 与 ``.json``：首页四问（零训练节流还剩多少夏普 / 极差、放大 lambda_fee 的梯度与换手、
有没有候选通过 G2 六项、工程复核与下一轮建议），附登记 / 锚点核对、Stage 1 / Stage 2 表、训练侧梯度诊断、登记对照的配对 Bootstrap、
G2 六项核心门槛（两套参照并列）、防空仓清单、稳健性复核与口径说明。

用法：
    uv run python scripts/compare_phase20.py
    uv run python scripts/compare_phase20.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；Ruff 仅锁定区既有 6 条 B905"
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
from src.indep_ai import compare_p20 as cp  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

QUESTIONS = ("stage1", "stage2", "g2", "review")
LABELS = (
    "① 零训练节流把 C2-fix 压到 ≤ 90× 时还剩多少夏普 / 极差：",
    "② 放大 lambda_fee 能否把费用梯度拉到预测梯度的量级并降低换手与极差：",
    "③ 有没有候选通过 G2 六项核心门槛：",
    "④ 工程复核与下一轮建议：",
)


def write_pair(root: Path, stem: str, data: dict, markdown: str) -> Path:
    """把报告的 JSON 与 Markdown 写到 ``reports/indep_ai/phase20_c2_turnover/<stem>.{json,md}``，返回 Markdown 路径。"""
    folder = Path(root) / cp.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十 C2-fix 降换手与压极差专项攻关的横向对比")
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

    built = cp.build_p20_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(write_pair(Path(args.root), cp.REPORT, built["data"], built["markdown"]))
    answers = built["data"]["answers"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + answers[key])
    return 0


if __name__ == "__main__":
    sys.exit(main())
