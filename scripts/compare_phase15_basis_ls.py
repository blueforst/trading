#!/usr/bin/env python
"""阶段十五-A 横向对比：纯规则新支柱 CS_BASIS 的三场受控实验（docs/PHASE15A_CS_BASIS_SPEC.md 第 5 节；任务书 Step 1）。

只读已入库的运行汇总与本地明细，不重跑、不重算回测、不调参，生成 `reports/basis_ls/phase15a_cs_basis/comparison.md` 与 `comparison.json`：

* 总表：R15_B1 / R15_B2 / R15_B3 的 5 档成本净夏普、全窗 / 近期 0.08% 基准净夏普、日线 MDD、年化收益、年化单边换手、手续费拖拽、账本恒等式误差；
* 三段时代、三大历史崩盘切片（519 / LUNA / FTX）、相位敏感性（24H 报 6 个 UTC 小时，72H 报 3 个日历起始相位）；
* 与 `T3_ASVOL`（重叠窗 2023-12 ~ 2026-05）及与 `P13_BASE`（全窗、3 个集成组）的日收益相关性；
* 规格书第 5 节的六项独立通关准入门槛逐场判定（开发验证窗、0.08% 基准档）。

用法：
    uv run python scripts/compare_phase15_basis_ls.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase15_basis_ls.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少某场实验的汇总、或三场的窗口 / 常数 / 封存声明对不上登记时直接报错。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.basis_ls import compare as cp  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十五-A 横向对比：纯规则新支柱 CS_BASIS 三场受控实验与六项准入门槛（只读入库汇总）")
    parser.add_argument(
        "--gate-1", choices=cp.GATE_1_STATUSES, default="unknown",
        help="Gate 1（pytest 全绿、Ruff 零告警与 AST 隔离）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    report = cp.build_p15a_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.OUT_DIR))
    promotion = report["data"]["promotion"]
    for code, item in promotion["candidates"].items():
        print(f"  {code}：" + "；".join(
            f"第 {number} 项 {'✓' if check['passed'] else '✗'} {check['label']}" for number, (key, check) in enumerate(item["checks"].items(), start=1)
        ) + f" → {item['n_passed']} / 6，{'准入' if item['admitted'] else '不准入'}")
    print("准入判定：" + ("、".join(promotion["admitted"]) if promotion["admitted"] else "没有任何一场满足全部六项准入门槛，不准入"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
