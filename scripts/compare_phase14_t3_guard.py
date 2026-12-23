#!/usr/bin/env python
"""阶段十四-G2 联合层纯规则同风控对照：生成 `reports/joint/phase14_t3_guard/comparison.md` / `comparison.json`
（docs/PHASE14_G2_SPEC.md 2.3）。

只读已入库的运行汇总与本地逐小时账本，不重跑、不重训、不调参：

* 开发对照窗（2023-12-01 ~ 2026-05-31）：`T3_ASVOL`（`p9_ctrl_t3_acct_svol` 的前半段）vs `T3_GUARD`（`p14_t3_guard_dev`）
  vs `Q1_GUARD`（`p12b_quad_q1_guard` 的前半段）；
* 早期历史窗（2021-02-01 ~ 2022-10-31 主计分窗）：`T3_ASVOL`（`p12b_blind_t3`）vs `T3_GUARD`（`p14_t3_guard_blind_early`）
  vs `Q1_GUARD`（`p12b_blind_q1_guard`）；
* 两个窗口都按「T3_ASVOL / T3_GUARD / Q1_GUARD」列 0.08% 基准档的中位净夏普、日线最大回撤、最低保证金率、最高盘后杠杆
  与降杠杆触发次数，并给出「纯风控贡献 / AI 腿贡献」的差值表。

用法：
    uv run python scripts/compare_phase14_t3_guard.py
    uv run python scripts/compare_phase14_t3_guard.py --root <仓库根目录>   # 测试时指向临时目录

来源核验（阶段二十二-FIX 第三轮独立验收）：打开任何入库汇总之前，六个来源逐个过同一份元数据核验（入库配置快照登记的数据右端不晚于
2026-05-31；纯规则参照另须登记在册、文件身份相符）。有一个不通过就什么都不打开、报告不生成（已入库的报告不改写），逐个打印判词、退出码 2。

退出码：报告写完为 0；来源核验不通过为 2；缺少某场汇总或本地账本、或整窗核对对不上时直接报错。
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
from src.joint import compare_p12b as cb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十四-G2 纯规则同风控对照 T3_GUARD 横向对比（只读入库汇总与本地账本）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = Path(args.root)
    verdicts = cb.p14_source_verdicts(root)
    for run_id, verdict in verdicts.items():
        print(f"[{run_id}] {verdict['status']}（登记的数据右端 {verdict['config_end']}）：{verdict['reason'] or '通过'}")
    if refusal := cb.p14_refusal(verdicts):
        print(f"来源核验没有通过：入库汇总与本地账本一个都不打开，报告不生成（已入库的报告不改写）。{refusal}", file=sys.stderr)
        return 2
    report = cb.build_p14_t3_guard_comparison(root)
    path = cp.write_report(report, root / cb.P14_GUARD_DIR)
    print(path)
    for key, block in report["data"]["windows"].items():
        print(f"窗口 {key}（{block['start'][:10]} ~ {block['end'][:10]}）：")
        for row in block["rows"]:
            print(
                f"  {row['label']:8s} `{row['run_id']}` 净夏普 {cb._spread(row['sharpe'], 'num')}，日线最大回撤 {cb._spread(row['max_drawdown'], 'pct')}，"
                f"最低保证金率 {cb._spread(row['min_margin_ratio'], 'pct')}，最高盘后杠杆 {cb._spread(row['max_leverage'], 'num')}，"
                f"降杠杆触发 {'-' if row['n_deleverage_triggers'] is None else cb._spread(row['n_deleverage_triggers'], 'int')} 次"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
