#!/usr/bin/env python
"""阶段十五-B 横向对比：多任务 MLP 扩容与 5 分钟衍生品时序验证（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 第 4 节；任务书 Step 3）。

只读已入库的运行汇总与本地明细，不重跑、不重训、不调参，生成 `reports/indep_ai/phase15b_mlp_5m/comparison.md` 与 `comparison.json`：

* 首页一页摘要直答四个核心问题：9,637 参数 MLP 的欠拟合证据、6 维聚合特征扣费后的净增益、288 槽 5 分钟轨迹 vs 小时均值、去留与提名；
* 21 折全窗总表：两条只读参照 `G2-0` / `M0` + 第一批 `M1 / M2 / A0 / A1` + 第二批 `S0 / S1 / S2` 的 5 档净夏普、极差、日线 MDD、
  年化收益 / 换手、手续费拖拽、RankIC / ICIR、最差自然月、输入宽度与参数量；
* 第一批的全部对照（`M1 − M0`、`M2 − M1`、`A0 − M0`、`A1 − M1`、双重差分 `(A1 − M1) − (A0 − M0)`）与第二批的 `S1 − S0`、`S2 − S0`、`S2 − S1`；
* 主任务验证损失与训练诊断、6 相位、三段时代 + `2022-12 ~ 2026-05` 补充切片、519 / LUNA / FTX 切片、与 `T3_ASVOL` 的相关性；
* 10 天循环区块 × 10,000 次配对 Bootstrap（种子 20261215、90% 置信区间），区间含 0 标「证据不足」；
* 规格书第 4 节的晋级判定（沿用 G2 六项核心标准，唯一参照 `G2-0`；达标只入复核名单，封存盲测集照旧封存）。

用法：
    uv run python scripts/compare_phase15b.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase15b.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少两条参照或第一批任何一场的汇总、或各场的窗口 / 映射 / 结构 / 封存声明对不上
登记时直接报错；第二批 `S0 / S1 / S2` 没有入库汇总时按研发团队 2026-12-17 的裁定记「暂缓」（不进任何表、不判定，报告与控制台如实标注）。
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
    parser = argparse.ArgumentParser(description="阶段十五-B 横向对比：多任务 MLP 扩容与 5 分钟衍生品时序验证（只读入库汇总）")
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

    report = cp.build_p15_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.P15_OUT_DIR))
    data = report["data"]
    promotion = data["promotion"]
    print(
        "晋级判定（六项核心标准，对照 G2-0）："
        + ("入复核名单：" + "、".join(promotion["review_list"]) if promotion["review_list"] else "没有任何候选通过全部六项核心标准，不入复核名单")
        + "；逐候选通过项数：" + "、".join(f"{code} {item['n_core_passed']} / 6" for code, item in promotion["candidates"].items())
    )
    for code, item in promotion["candidates"].items():
        print(f"  {code}：" + "；".join(
            f"第 {number} 项 {'✓' if item['checks'][key]['passed'] else '✗'} {cp.p14_check_text(key, item['checks'][key])}"
            for number, (key, _) in enumerate(cp.P15_CHECKS, start=1)
        ))
    batch2 = data["batch2_status"]
    if batch2["deferred"]:
        print(
            "第二批状态：暂缓——" + "、".join(batch2["deferred"]) + f" 经研发团队 {cp.P15_BATCH2_DEFERRAL['ruled_on']} 裁定暂缓（没有入库汇总，不判定、不补算）"
        )
    for name, pair in data["bootstrap"]["contrasts"].items():
        sh, tr = pair["sharpe"], pair["total_return"]
        if sh is None:
            print(f"Bootstrap {name}：{cp.P15_DEFERRED_LABEL}")
            continue
        print(
            f"Bootstrap {name}：净夏普差 {sh['point']:+.3f} [{sh['ci_low']:+.3f}, {sh['ci_high']:+.3f}]（{cp.p15_direction(sh)}）；"
            f"净收益差 {tr['point']:+.2%} [{tr['ci_low']:+.2%}, {tr['ci_high']:+.2%}]"
        )
    answers = data["answers"]
    print("一页摘要：")
    print(f"  ① 9,637 参数 MLP 欠拟合证据：{answers['underfit']['verdict']}")
    print(f"  ② 6 维聚合特征扣费后的净增益：{answers['micro']['verdict']}")
    print(f"  ③ 288 槽 5 分钟轨迹 vs 小时均值：{answers['minute']['verdict']}")
    print("  ④ 去留与提名：" + ("入复核名单 " + "、".join(answers["keep"]["review_list"]) if answers["keep"]["review_list"] else "没有候选进入复核名单")
          + "（达标只入复核名单，封存盲测集照旧封存）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
