#!/usr/bin/env python
"""阶段二十三 Step 1：导出两套物理封存的开发面板（docs/PHASE23_REGISTER.md 第 3.5 节与口径 K10；任务书 Step 1.2）。

全部只读 `data_ext/` 与 `outputs/p13a_dev_panels/`，右端硬性截在 `2026-05-31 23:00 UTC`（开发与内部验证池的边界，
`2026-06-01` 起是封存盲测集，本脚本一个字节都不读），落盘前后都断言 `max(timestamp) < DEV_SEALED_FROM`：

* `--target t3`：`outputs/p23_dev_t3_panels/{panel,spot_panel,metrics_panel}/`，`2022-11-01 ~ 2026-05-31 23:00 UTC`，
  给唯一一场物理止于开发窗的 `T3_ASVOL` 参照（`p23_ref_t3_dev`）用；审计 `reports/joint/phase23_dev_panels/t3_adapter_audit.json`；
* `--target batch2`：`outputs/p23_dev_batch2_panel/{per_symbol_1h.parquet,market_1h.parquet}`，`2020-01-01 ~ 2026-05-31 23:00 UTC`；
  导出前先做 Batch 2 发布完整性核验（不通过直接报错退出、什么都不写）；审计
  `reports/joint/phase23_dev_panels/batch2_adapter_audit.json`。

用法：
    uv run python scripts/build_p23_dev_panels.py                   # 两个目标全量导出
    uv run python scripts/build_p23_dev_panels.py --target batch2   # 只导出一个目标
    uv run python scripts/build_p23_dev_panels.py --smoke-test      # 只导出 3 个月（2022-04-01 ~ 2022-06-30）到 outputs/，不写 reports/

退出码：0 = 导出完成且封存断言通过；1 = 程序错误（封存被破坏、发布核验未通过、读回不一致等都会直接报错退出）。
"""
from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import parse_utc  # noqa: E402
from src.joint.data_ext_adapter import (  # noqa: E402
    DEV_PANEL_END, PANEL_START, T3_DEV_START, build_p23_dev_batch2_panel, build_p23_dev_t3_panels, save_audit,
)

SMOKE_START = datetime(2022, 4, 1, tzinfo=UTC)  # 冒烟窗口：与阶段十三-A 的冒烟同一个 3 个月（含 2022-05-31 的 LUNA 断层），读真实数据
SMOKE_END = datetime(2022, 6, 30, 23, tzinfo=UTC)
SMOKE_DIR = "outputs/_smoke_p23_dev_panels"
TARGETS = ("t3", "batch2")
DEFAULT_OUT = {"t3": "outputs/p23_dev_t3_panels", "batch2": "outputs/p23_dev_batch2_panel"}
DEFAULT_AUDIT = {"t3": "reports/joint/phase23_dev_panels/t3_adapter_audit.json", "batch2": "reports/joint/phase23_dev_panels/batch2_adapter_audit.json"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十三 Step 1：纯开发窗 T3_ASVOL 参照面板 + Batch 2 开发特征面板（封存 2026-06-01）")
    parser.add_argument("--target", choices=(*TARGETS, "all"), default="all", help="导出哪个目标（缺省全部）")
    parser.add_argument("--data-ext", default="data_ext", help="data_ext 落盘根目录（只读）")
    parser.add_argument("--dev-panels", default="outputs/p13a_dev_panels", help="独立 AI 线开发面板目录（batch2 目标只读它的 panel/ 与 aux_panel/）")
    parser.add_argument("--out", default=None, help="导出父目录：各目标写到 <out>/t3 与 <out>/batch2（缺省 outputs/p23_dev_t3_panels 与 outputs/p23_dev_batch2_panel）")
    parser.add_argument("--audit", default=None, help="审计 JSON（缺省 reports/joint/phase23_dev_panels/<目标>_adapter_audit.json；冒烟不写）")
    parser.add_argument("--start", default=None, help="导出起点（t3 缺省 2022-11-01、batch2 缺省 2020-01-01）")
    parser.add_argument("--end", default=None, help="导出终点（缺省且不得超过 2026-05-31 23:00:00 UTC）")
    parser.add_argument("--smoke-test", action="store_true", help="只导出 3 个月到 outputs/，不写 reports/")
    args = parser.parse_args(argv)
    con = make_console()
    smoke = args.smoke_test
    start_arg, end_arg = parse_utc(args.start), parse_utc(args.end)
    for target in TARGETS if args.target == "all" else (args.target,):
        formal_start = T3_DEV_START if target == "t3" else PANEL_START
        if smoke:
            start, end = start_arg or SMOKE_START, end_arg or SMOKE_END
            out = (Path(args.out) if args.out else _ROOT / SMOKE_DIR) / target
        else:
            if (start_arg is not None and start_arg != formal_start) or (end_arg is not None and end_arg != DEV_PANEL_END):
                raise SystemExit(f"正式导出的窗口是登记锁定的 [{formal_start:%Y-%m-%d}, {DEV_PANEL_END:%Y-%m-%d %H:%M}]，不接受别的 --start / --end")
            start, end = formal_start, DEV_PANEL_END
            out = Path(args.out) / target if args.out else _ROOT / DEFAULT_OUT[target]
        con.print(f"[{target}] 导出面板：{start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC → {out.as_posix()}" + ("（冒烟）" if smoke else ""))
        if target == "t3":
            audit = build_p23_dev_t3_panels(_ROOT / args.data_ext, out, start=start, end=end)
            read_back = audit["read_back"]
            con.print(
                f"      永续 {read_back['perp']['n_rows']:,} 行（{read_back['perp']['first']} ~ {read_back['perp']['last']}），"
                f"现货 {read_back['spot']['n_rows']:,} 行，metrics {read_back['metrics']['n_rows']:,} 行；用时 {audit['elapsed_sec']:.0f}s"
            )
            con.print(f"      同名复用 / 面值变更断层 {audit['reuse_breaks']['n_breaks']} 处：{audit['reuse_breaks']['renamed_before_break']}")
        else:
            audit = build_p23_dev_batch2_panel(_ROOT / args.data_ext, _ROOT / args.dev_panels, out, start=start, end=end)
            per, market = audit["per_symbol"], audit["market"]
            check, cross, missing = audit["publication_check"], per["aux_cross_check"], per["missing_premium"]
            published = "、".join(f"{item['source']} 退出码 {item['exit_code']}" for item in check)
            diffs = "、".join(f"{name} {item['max_abs_diff']:g}" for name, item in cross["columns"].items())
            gaps = "、".join(f"{item['symbol']} {item['month']}" for item in missing["pairs_fully_missing"])
            con.print(f"      Batch 2 发布核验：{published}；用时 {audit['elapsed_sec']:.0f}s")
            con.print(
                f"      逐币种 {per['rows']:,} 行 / {per['n_symbols']} 个合约（{per['window']['first']} ~ {per['window']['last']}）；"
                f"与 aux_panel 共有 {cross['n_common_rows']:,} 行，最大绝对差 {diffs}"
            )
            con.print(
                f"      没有溢价指数的行 {missing['n_rows_without_premium']:,}（整月缺失 {len(missing['pairs_fully_missing'])} 个 (合约, 月)：{gaps}）；"
                f"prem_range_rel_hl 有限 {per['coverage']['prem_range_rel_hl']['n_finite']:,} 行（{per['coverage']['prem_range_rel_hl']['share_finite']:.2%}）"
            )
            con.print(
                f"      市场级 {market['rows']:,} 小时（{market['window']['first']} ~ {market['window']['last']}）；"
                f"DVOL 首个可得 {market['dvol_first_available']}，{market['dvol_share_hours_available']:.2%} 的小时可得（其余小时 dvol_avail = 0.0、DVOL 特征为 NaN）"
            )
        if not smoke:
            path = save_audit(audit, _ROOT / (args.audit or DEFAULT_AUDIT[target]))
            con.print(f"      审计已写入 {path.relative_to(_ROOT).as_posix()}（随代码入库）")
    con.print("冒烟完成：面板在 outputs/ 下，审计没有写入 reports/" if smoke else "导出完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
