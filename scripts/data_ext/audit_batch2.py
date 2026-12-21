#!/usr/bin/env python
"""Phase 22-A · Batch 2 只读开发窗审计：覆盖率与质量、因果对齐证明、正交性与 21 折 IC / Regime 体检
（docs/PHASE22A_REGISTER.md 第 5 ~ 6 节）。

只读 ``data_ext/batch2/``、开发面板 ``outputs/p13a_dev_panels/`` 与四条策略的入库汇总（读前经配置快照认定 21 折开发窗，
认定不了的汇总一个字节都不打开）；断言全部读入不越 ``2026-06-01 00:00 UTC``。零模型训练、零调参，只描述、不筛选、不提名。
写 ``reports/data_ext/batch2_audit.md`` 与 ``batch2_audit.json``。

用法：
    uv run python scripts/data_ext/audit_batch2.py
    uv run python scripts/data_ext/audit_batch2.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；Ruff 仅锁定区既有 6 条 B905"
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.batch2 import SealBreach  # noqa: E402
from src.data_ext.batch2_audit import CausalBreach  # noqa: E402
from src.data_ext.batch2_stats import REPORT, build_audit_report  # noqa: E402
from src.data_ext.cli import Log, base_parser, fail, make_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Phase 22-A · Batch 2 只读开发窗审计（覆盖率 / 因果对齐 / 正交性 / 21 折 Rank IC / Regime）")
    parser.add_argument(
        "--gate-1", choices=("passed", "failed", "unknown"), default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零新增告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--repo-root", default=str(_ROOT), help="仓库根目录（开发面板与入库汇总的只读位置；测试时指向临时目录）")
    parser.add_argument("--reports-dir", default=None, help="报告输出目录（默认 <run.reports_dir>/data_ext）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    cfg = make_config(args)
    try:
        built = build_audit_report(Path(args.repo_root), cfg.root, gate_1=args.gate_1, gate_1_note=args.gate_1_note, log=Log())
    except (SealBreach, CausalBreach) as error:  # 登记的停止条件：封存或因果断言失败，不出报告
        return fail(f"[audit] 停止条件触发，未写报告：{error}", code=2)
    folder = Path(args.reports_dir) if args.reports_dir else Path(cfg.reports_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{REPORT}.json").write_text(json.dumps(built["data"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (folder / f"{REPORT}.md").write_text(built["markdown"], encoding="utf-8", newline="\n")
    print((folder / f"{REPORT}.md").as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
