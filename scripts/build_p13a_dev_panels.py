#!/usr/bin/env python
"""阶段十三-A：把 `data_ext/` 只读导出成独立 AI 线的开发验证面板（docs/PHASE13A_AI_UPGRADE_SPEC.md 2.2；任务书 Step 3）。

导出到 `outputs/p13a_dev_panels/`（不入库、不覆盖 `data/`）：
* `panel/`：与现有 `data/panel` 同构的永续 1H 面板（OHLCV、`mark_close`、`funding_rate`），右端硬性截在 2026-05-31 23:00 UTC
  ——开发与内部验证池的边界，2026-06-01 起是封存盲测集（AGENTS.md 第 6 节），本脚本一个字节都不读；
* `aux_panel/`：以 `panel/` 的 `(symbol, timestamp)` 为主键的扩展特征面板：溢价指数 K 线（high / low / close）、指数价格收盘价与
  5 分钟 metrics 的小时微结构聚合（8 个 `m5_*` 字段，严格不跨越小时边界），没有记录的键留 null；
* 僵尸冻结行与同名复用 / 面值变更断层沿用阶段十二-B 的因果规则（逐行 `volume > 0`；缺口前改名 `<BASE>_OLD`）；
* 落盘前后都断言 `max(timestamp) < 2026-06-01 00:00 UTC`，读回行数与写出一致；审计 `adapter_audit.json` 随代码入库。

用法：
    uv run python scripts/build_p13a_dev_panels.py                # 全量导出：2020-01-01 ~ 2026-05-31 23:00 UTC
    uv run python scripts/build_p13a_dev_panels.py --smoke-test   # 只导出 3 个月（含 2022-05-31 的 LUNA 断层）到 outputs/，不写 reports/

退出码：0 = 导出完成且封存断言通过；1 = 程序错误（封存被破坏、读回不一致等都会直接报错退出）。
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
from src.joint.data_ext_adapter import DEV_PANEL_END, PANEL_START, build_p13a_dev_panels, save_audit  # noqa: E402

SMOKE_START = datetime(2022, 4, 1, tzinfo=UTC)  # 冒烟窗口：覆盖 2022-05-31 的现货 LUNA 同名复用断层
SMOKE_END = datetime(2022, 6, 30, 23, tzinfo=UTC)
AUDIT_DEFAULT = "reports/joint/phase13a_dev_panels/adapter_audit.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十三-A：data_ext → 独立 AI 线开发验证面板（永续 1H + 扩展特征，封存 2026-06-01）")
    parser.add_argument("--data-ext", default="data_ext", help="data_ext 落盘根目录（只读）")
    parser.add_argument("--out", default=None, help="导出目录（缺省 outputs/p13a_dev_panels）")
    parser.add_argument("--audit", default=AUDIT_DEFAULT, help=f"审计 JSON（缺省 {AUDIT_DEFAULT}；冒烟不写）")
    parser.add_argument("--start", default=None, help="导出起点（缺省 2020-01-01）")
    parser.add_argument("--end", default=None, help="导出终点（缺省 2026-05-31 23:00:00 UTC，且不得超过它）")
    parser.add_argument("--smoke-test", action="store_true", help="只导出 3 个月到 outputs/，不写 reports/")
    args = parser.parse_args(argv)
    con = make_console()
    smoke = args.smoke_test
    start = parse_utc(args.start) or (SMOKE_START if smoke else PANEL_START)
    end = parse_utc(args.end) or (SMOKE_END if smoke else DEV_PANEL_END)  # 正式导出的右端就是开发验证池的右端（2026-05-31 23:00 UTC）
    out = Path(args.out) if args.out else _ROOT / "outputs" / ("_smoke_p13a_dev_panels" if smoke else "p13a_dev_panels")
    con.print(f"[1/2] 导出面板：{start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC → {out.as_posix()}" + ("（冒烟）" if smoke else ""))
    audit = build_p13a_dev_panels(_ROOT / args.data_ext, out, start=start, end=end)
    seal, micro = audit["seal"], audit["micro_5m"]
    con.print(
        f"[2/2] 永续 {seal['perp']['n_rows']:,} 行 / {seal['perp']['n_symbols']} 个合约，扩展面板 {seal['aux']['n_rows']:,} 行；"
        f"最大时间戳 {seal['perp']['last']}（封存起点 {audit['window']['sealed_from']}）；用时 {audit['elapsed_sec']:.0f}s"
    )
    frozen, breaks = audit["frozen_rows"], audit["reuse_breaks"]
    con.print(f"      因果过滤剔除 {frozen['n_dropped']:,} 行（{frozen['n_symbols']:,} 个合约里）；同名复用 / 面值变更断层 {breaks['n_breaks']} 处：{breaks['renamed_before_break']}")
    coverage = audit["aux_coverage"]
    con.print(
        f"      微结构小时 {micro['n_hours']:,} 个（有效 5m 记录不足 6 条而整行记 NaN 的小时 {micro['n_hours_below_min_samples']:,} 个；"
        f"原始 {micro['n_raw_rows']:,} 行，去重 {micro['n_duplicates_removed']:,} 行，窗外 {micro['n_outside_window']:,} 行）"
    )
    for name in ("premium_close", "index_close", "m5_oi_close", "m5_taker_ratio_q90_q10"):
        item = coverage[name]
        con.print(f"      {name}：非空 {item['n_non_null']:,} 行，首个非空 {item['first']}")
    if not smoke:
        path = save_audit(audit, _ROOT / args.audit)
        con.print(f"审计已写入 {path.relative_to(_ROOT).as_posix()}（随代码入库）")
        return 0
    con.print("冒烟完成：面板在 outputs/ 下，审计没有写入 reports/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
