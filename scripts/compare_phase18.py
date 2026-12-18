#!/usr/bin/env python
"""阶段十八 P1 实验报告入口（docs/TASK_BRIEF_PHASE18_EXPOSURE_AND_LOW_TURNOVER.md 第 3、4、6 节；登记 docs/PHASE18_REGISTER.md 第 3 ~ 5 节）。

只读十五场新基线运行（四个零重训参照 + 六场新训练 + 五场零重训的主动调仓日历回放）与正式参照 ``p13a_base`` 的入库汇总、本地基准档明细，
不重跑训练、不调参、不改任何阈值，写 ``reports/indep_ai/phase18/comparison.md`` 与 ``.json``：首页直答四问（哪种训练安排值得保留 / 扩容是否有
增量 / 降频与长跨度各贡献多少 / 是否有候选通过六项）与下一步裁决，附配对 Bootstrap、两套参照的 G2 六项核对、防空仓降换手清单、
同风险对照、稳健性复核与口径说明。登记的 D 批（H72 / H24 冻结预测的 3 日回放）只在主比较 H72 − H24 是稳定改善时才纳入。

用法：
    uv run python scripts/compare_phase18.py
    # 如实告知 Gate 1（pytest 全绿与 Ruff 零新增告警）的结论
    uv run python scripts/compare_phase18.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；Ruff 仅锁定区既有 6 条 B905"

退出码：报告写完即为 0（结论见报告，不与程序错误混淆）。缺少任何一场的入库汇总或本地明细、登记对不上直接报错（不补算、不猜）。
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
from src.indep_ai import compare_p18 as cp  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402


def write_pair(root: Path, stem: str, data: dict, markdown: str) -> Path:
    """把实验报告的 JSON 与 Markdown 写到 ``reports/indep_ai/phase18/<stem>.{json,md}``，返回 Markdown 路径。"""
    folder = Path(root) / cp.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十八 P1 训练安排、主动调仓频率与预测跨度的横向对比")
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

    built = cp.build_p18_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(write_pair(Path(args.root), cp.REPORT, built["data"], built["markdown"]))
    answers = built["data"]["answers"]
    print("① 哪种训练安排值得保留：" + answers["schedule"])
    print("② 扩容是否有增量：" + answers["capacity"])
    print("③ 降低调仓频率：" + answers["frequency"])
    print("③ 拉长预测周期：" + answers["horizon"])
    print("④ 是否有候选通过六项：" + answers["gates"])
    print("下一步裁决：" + answers["ruling"])
    print(answers["p2"])  # 答案句自带「P2（…）：」前缀
    return 0


if __name__ == "__main__":
    sys.exit(main())
