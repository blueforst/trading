#!/usr/bin/env python
"""阶段十七-ENG 验证报告入口（docs/PHASE17_ENG_FIX_SPEC.md 修复 1 与第 2 节验收 1）。

只读八场运行（四对：修复前 = 源运行，修复后 = 只打开 ``trading.deadband_post_scale`` 的零重训回放）的入库汇总与本地基准档明细，
不重跑训练、不调参、不改任何阈值：组级样本外预测带追踪重放 → 与入库汇总逐组对账 → 拆腿归因，写
``reports/indep_ai/phase17_eng_fix/deadband_fix_verification.md`` 与 ``.json``——强制验收（机械自磨损的笔数与手续费全部归 0，
严格口径）、阶段十六原标签口径的并列说明、四个模型修复前后的绩效对照与 6 项 G2 门槛核对。

用法：
    uv run python scripts/compare_phase17.py
    # 如实告知 Gate 1（pytest 全绿与 Ruff 零新增告警）的结论
    uv run python scripts/compare_phase17.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（结论见报告，不与程序错误混淆）。缺少任何一场的入库汇总或本地明细直接报错（不补算、不猜）。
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
from src.indep_ai import compare_p17 as cp  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402


def write_pair(root: Path, stem: str, data: dict, markdown: str) -> Path:
    """把验证报告的 JSON 与 Markdown 写到 ``reports/indep_ai/phase17_eng_fix/<stem>.{json,md}``，返回 Markdown 路径。"""
    folder = Path(root) / cp.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十七-ENG 缩放后死区修复的零重训验证报告")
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

    built = cp.build_deadband_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(write_pair(Path(args.root), cp.REPORT, built["data"], built["markdown"]))
    answers = built["data"]["answers"]
    print("① 机械自磨损是否归零（强制验收）：" + answers["mechanical"])
    print("② 修复后仍在发出的「状态机调仓」：" + answers["legacy"])
    print("③ 修复前后的绩效：" + answers["performance"])
    print("④ 6 项 G2 门槛核对：" + answers["gates"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
