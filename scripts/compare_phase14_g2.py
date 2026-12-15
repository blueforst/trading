#!/usr/bin/env python
"""阶段十四-G2 横向对比：第二代 AI 量化研究（docs/PHASE14_G2_SPEC.md 第 5 节；任务书 Step 3）。

只读已入库的运行汇总与本地明细，不重跑、不重训、不调参，生成 `reports/indep_ai/phase14_g2_eval/comparison.md` 与 `comparison.json`：

* 21 折全窗总表：核心五格 `G2-0 / G2-D / G2-S / G2-P / G2-PD` + 影子对照 `G2-D_F1` 的 5 档净夏普（3 组中位数与 [min, max]）、
  种子组极差、日线 MDD、年化收益 / 换手、手续费拖拽、RankIC / ICIR；
* F1 混淆变量 2×2（训练池 Top-20 / Top-50 × 崩盘防线 关 / 开）的格子与因子差；
* 三段时代、三大历史崩盘切片（519 / LUNA / FTX）、6 相位日频敏感性、与 `T3_ASVOL` 的日收益相关性（重叠窗 2023-12 ~ 2026-05）；
* D1 的逐折校准斜率登记与「被拦下的亏损 vs 错过的盈利 / 新增开仓」专项归因；若 D1 显著降低波动，另给因果历史波动率等风险对照；
* 相对 `G2-0` 的配对区块 Bootstrap（10 天循环区块 × 10,000 次、种子 20261215、90% 置信区间，净夏普差与净收益差）；
* 规格书第 5 节的六项核心晋级标准 + 第 7 项（LUNA 崩盘防御解耦校验）逐候选判定。

用法：
    uv run python scripts/compare_phase14_g2.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase14_g2.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少某场实验的汇总、或六场的窗口 / 映射 / 开关 / 封存声明对不上登记时直接报错。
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
    parser = argparse.ArgumentParser(description="阶段十四-G2 横向对比：法医诊断、D1、轻量 MLP 与 F1 2×2（只读入库汇总）")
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

    report = cp.build_p14_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.P14_OUT_DIR))
    data = report["data"]
    promotion = data["promotion"]
    print(
        "晋级判定（核心六项）："
        + ("核心通过 " + "、".join(promotion["core_nominated"]) if promotion["core_nominated"] else "没有任何候选满足全部六项核心标准，不提名")
        + "；逐候选通过项数：" + "、".join(f"{code} {item['n_core_passed']} / 6" for code, item in promotion["candidates"].items())
    )
    if promotion["nominated"]:
        print("七项全达并提名：" + "、".join(promotion["nominated"]))
    for code, item in promotion["candidates"].items():
        print(f"  {code}：" + "；".join(
            f"第 {number} 项 {'✓' if item['checks'][key]['passed'] else '✗'} {cp.p14_check_text(key, item['checks'][key])}"
            for number, (key, _) in enumerate(cp.P14_CHECKS, start=1)
        ) + f"；第 7 项 {item['luna_gate']['seven_status']}")
    boot = data["bootstrap"]["pairs"]
    for code, pair in boot.items():
        sh, tr = pair["sharpe"], pair["total_return"]
        print(
            f"Bootstrap {code} 对 G2-0：净夏普差 {sh['point']:+.3f} [{sh['ci_low']:+.3f}, {sh['ci_high']:+.3f}]"
            f"（{'增益仍不确定' if sh['uncertain'] else '区间不含 0'}）；净收益差 {tr['point']:+.2%} "
            f"[{tr['ci_low']:+.2%}, {tr['ci_high']:+.2%}]（{'增益仍不确定' if tr['uncertain'] else '区间不含 0'}）"
        )
    guard = data["f1_guard"]
    print(f"F1 2×2 独立崩盘防线效应：Top-20 训练预测 LUNA {guard['top20_base_luna']:.2%} → {guard['top20_guard_luna']:.2%}（减亏 {guard['top20_cut']:.1%}）；"
          f"Top-50 训练预测 LUNA {guard['top50_noguard_luna']:.2%} → {guard['top50_guard_luna']:.2%}（减亏 {guard['top50_cut']:.1%}）→ "
          f"{'有效' if guard['effective'] else '未证明有效'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
