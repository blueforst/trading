#!/usr/bin/env python
"""阶段十三-A2 横向对比：独立 AI 线三点精准手术（docs/PHASE13A2_SPEC.md 第 3 ~ 4 节；任务书 Step 3）。

只读已入库的运行汇总，不重跑、不重训、不调参，生成 `reports/indep_ai/phase13a2_precision_upgrade/comparison.md` / `comparison.json`，
横向并列任务书点名的六场——参照 `P13_BASE / P13_F1 / P13_F3`（阶段十三-A 已入库）与候选 `P13A2_S1 / P13A2_S2 / P13A2_S3`：

* 21 折开发验证窗（2021-03 ~ 2026-05）总表：5 档成本净夏普（3 组中位数与 [min, max]）、日线 MDD、年化收益、年化换手、
  手续费拖拽、RankIC / ICIR、种子组夏普极差；
* 三段时代稳定性拆解与三大历史崩盘切片（519 / LUNA / FTX）的切片收益、崩盘防线拦截次数；
* 与纯规则 `T3_ASVOL` 的日收益相关性（读它的本地逐日净值、读前与入库汇总交叉核对；只在两者的重叠窗 2023-12 ~ 2026-05 上计算——
  规格书第 4 节第 6 项写的重叠窗正是这一段）；
* `P13_F3 / P13A2_S2 / P13A2_S3` 的特征重要性 Top-15；六场开关登记与逐折拟合段（扩张窗对 24 个月滑动窗）；
* 空仓月份与早停折；截面 Z-score 的退化分支核对；5m 微结构特征的覆盖（本轮没有选入）；
* 规格书第 4 节七项事前登记晋级标准的逐候选判定（唯一参照 `P13_BASE`）。

用法：
    uv run python scripts/compare_phase13a2.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase13a2.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少某场实验的汇总、或六场的窗口 / 映射 / 开关 / 集成分组 / 封存声明对不上
登记时直接报错。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p9 as cp  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十三-A2 横向对比：独立 AI 线三点精准手术（只读入库汇总）")
    parser.add_argument(
        "--gate-1", choices=cp.GATE_1_STATUSES, default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    report = cp.build_p13a2_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.P13A2_OUT_DIR))
    data = report["data"]
    promotion = data["promotion"]
    print(
        "晋级判定："
        + ("提名 " + "、".join(promotion["nominated"]) if promotion["nominated"] else "没有任何候选满足全部七项，不提名")
        + "；逐候选通过项数：" + "、".join(f"{code} {item['n_passed']} / 7" for code, item in promotion["candidates"].items())
    )
    for code, item in promotion["candidates"].items():
        print(f"  {code}：" + "；".join(
            f"第 {number} 项 {'✓' if item['checks'][key]['passed'] else '✗'} {cp.p13a2_check_text(key, item['checks'][key])}"
            for number, (key, _) in enumerate(cp.P13A2_CHECKS, start=1)
        ))
    for name, segment in data["correlation"]["segments"].items():
        first = next(iter(segment.values()))["window"] if segment else []
        label = f"与 T3_ASVOL 的相关性 · {name}" + (f"（{first[0]} ~ {first[-1]}）" if first else "")
        print(label + "：" + ("本地规则明细缺失" if segment is None else "、".join(
            f"{code} 中位 ρ {cp.fmt(block['median'], 3)}（max abs {cp.fmt(block['max_abs'], 3)}）" for code, block in segment.items()
        )))
    for code in cp.P13A2_ZSCORE_RUNS:
        facts = data["signals"][code]
        print(f"截面 Z-score · {code}：" + ("本地样本外预测缺失" if facts is None else (
            f"决策时点 {facts['n_timestamps']:,} 个，成员数最少 {facts['min_members']}，截面标准差最小 {facts['min_sigma']:.3e}，"
            f"退化时点 {facts['n_degenerate']} 个，可开仓时点 {facts['n_active']:,} 个"
        )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
