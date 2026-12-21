#!/usr/bin/env python
"""阶段二十一横向对比与实验报告入口（docs/PHASE21_REGISTER.md 第 6 ~ 7 节）。

只读已落盘的产物：8 场入库汇总与配置快照（``reports/indep_ai/p21_*/``）、Phase 20 三个锚点与 ``T1`` / ``C2-fix`` 的入库汇总、
Phase 19 的 P0 重放汇总（``reports/indep_ai/phase19_reward/p0_replay.json``）、``p13a_base`` 的入库汇总、各场基准档的本地账本 / 成交明细
（防空仓清单，读前交叉核对）、``T3_ASVOL`` 的本地逐日净值（相关性，读前交叉核对）与 21 折开发池的入库汇总（DSR 试验池）。
不重跑训练、不调参、不改任何阈值，写 ``reports/indep_ai/phase21_grad_balance/comparison.md`` 与 ``.json``：首页四问（梯度平衡的诊断与
种子组极差、16 组配对增量、G2 六项 + 第七项观察门槛 + 6 相位下限、工程复核与下一轮建议），附登记核对、对照总览、梯度诊断对比表、
λ 组合 × 执行档矩阵、登记对照的配对 Bootstrap、防空仓清单、稳健性复核与口径说明。

用法：
    uv run python scripts/compare_phase21.py
    uv run python scripts/compare_phase21.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；Ruff 仅锁定区既有 6 条 B905"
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
from src.indep_ai import compare_p21 as cp  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

QUESTIONS = ("gradient", "results", "gates", "review")
LABELS = (
    "① 降 lambda_gross 有没有把 ‖∇gross‖ / ‖∇pred‖ 压回登记的平衡区、种子组极差各是多少：",
    "② 四场训练与四场 db06 交叉重放对 Phase 20 锚点与新基线的 16 组配对增量：",
    "③ 有没有候选通过 G2 六项核心门槛（两套参照），第七项观察门槛与 6 相位下限的通过情况：",
    "④ 工程复核与下一轮建议：",
)


def write_pair(root: Path, stem: str, data: dict, markdown: str) -> Path:
    """把报告的 JSON 与 Markdown 写到 ``reports/indep_ai/phase21_grad_balance/<stem>.{json,md}``，返回 Markdown 路径。"""
    folder = Path(root) / cp.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十一 梯度平衡治本（降 lambda_gross 压极差）的横向对比")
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

    built = cp.build_p21_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(write_pair(Path(args.root), cp.REPORT, built["data"], built["markdown"]))
    answers = built["data"]["answers"]
    for label, key in zip(LABELS, QUESTIONS, strict=True):
        print(label + answers[key])
    return 0


if __name__ == "__main__":
    sys.exit(main())
