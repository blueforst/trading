#!/usr/bin/env python
"""阶段十二-B：把 `data_ext/` 只读导出成与现有面板同构的三套回测面板（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md 第 1 节；
修订 docs/PHASE12B_AMENDMENT_01.md 第 1、2、3、5 节）。

导出到 `outputs/data_ext_panels_2020_2026/`（不入库，绝不覆盖 `data/`）：
* `panel/`（永续 1H：OHLCV、`mark_close`、`funding_rate`）、`spot_panel/`（现货 1H）、`metrics_panel/`（严格因果的 1H metrics），
  Schema 与分区布局和现有 `data/panel`、`data/spot_panel`、`data/metrics_panel` 完全相同；
* 僵尸冻结行只用逐行的 `volume > 0` 因果过滤（被剔除的行即缺线，交给各引擎既有的缺线强平）；`symbol_lifecycle` 只作事后质检；
* 现货同名复用 / 面值变更断层（跨 >= 24 小时缺口后向上跳变 > 5 倍）在断点拆成 `<BASE>_OLD/USDT` 与原名两个标的；
* 右端硬性截在 2026-11-30 23:00 UTC：2026-12-01 起的数据封存，本阶段不读取；
* 与现有 `data/panel` 在 2022-11-01 ~ 2026-11-30 重叠窗逐列核验，审计写入
  `reports/joint/phase12b_blind_and_risk/adapter_audit.json`；
* 另由现有面板与导出面板合成旧窗数据修订的两个变体面板（`--variants-out`，修订 3）。

用法：
    uv run python scripts/build_p12b_ext_panels.py                # 全量导出 + 重叠窗核验 + 旧窗修订变体
    uv run python scripts/build_p12b_ext_panels.py --smoke-test   # 只导出 3 个月到 outputs/，不写 reports/

退出码：0 = 导出完成且重叠窗核验通过；2 = 导出完成但核验未通过（审计照常落盘，请先查清再用面板）；1 = 程序错误。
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
    OVERLAP_START, PANEL_END, PANEL_START, build_panels, build_revision_variants, save_audit,
)

SMOKE_START = datetime(2022, 4, 1, tzinfo=UTC)  # 冒烟窗口：覆盖 2022-05-31 的现货 LUNA 同名复用断层
SMOKE_END = datetime(2022, 6, 30, 23, tzinfo=UTC)
AUDIT_DEFAULT = "reports/joint/phase12b_blind_and_risk/adapter_audit.json"


def overlap_verdict(overlap: dict) -> dict:
    """重叠窗核验的判定项（与 ``data_ext`` 质量报告同一口径）。

    * OHLCV 9 列在共同键上零偏差；
    * ``mark_close``：现有面板有值的行逐值复现；现有面板为空、导出面板补上的行（现有面板的下载缺口）不算偏差，单列在审计里；
    * 仅现有面板有的键全部是因果过滤掉的零成交占位行；
    * 现有面板的非零资金费逐行复现。
    """
    mark = overlap["mark_close"]
    ohlcv = overlap["max_ohlcv_mismatch"] == 0
    mark_ok = mark["n_mismatch_among_present"] == 0 and mark["n_ext_null_orig_present"] == 0
    placeholders = overlap["only_orig"]["n_engine_valid"] == 0
    funding = overlap["funding"]["n_orig_nonzero_mismatch"] == 0
    return {
        "ohlcv_identical_on_common_keys": ohlcv, "original_mark_close_values_reproduced": mark_ok,
        "original_only_rows_all_zero_volume_placeholders": placeholders, "original_nonzero_funding_reproduced": funding,
        "valid_rows_only_in_ext": overlap["valid_rows"]["n_valid_only_ext"],
        "passed": bool(ohlcv and mark_ok and placeholders and funding),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十二-B：data_ext → 回测面板只读适配器（因果过滤、复用断层拆分、封存 2026-12、重叠窗核验）")
    parser.add_argument("--data-ext", default="data_ext", help="data_ext 落盘根目录（只读）")
    parser.add_argument("--orig-data", default="data", help="现有数据根目录（重叠窗核验与修订变体只读它）")
    parser.add_argument("--out", default=None, help="导出目录（缺省 outputs/data_ext_panels_2020_2026）")
    parser.add_argument("--variants-out", default=None, help="旧窗修订变体目录（缺省 outputs/data_revision_variants）")
    parser.add_argument("--audit", default=AUDIT_DEFAULT, help=f"审计 JSON（缺省 {AUDIT_DEFAULT}）")
    parser.add_argument("--start", default=None, help="导出起点（缺省 2020-01-01）")
    parser.add_argument("--end", default=None, help="导出终点（缺省且不得超过 2026-11-30 23:00:00）")
    parser.add_argument("--skip-variants", action="store_true", help="不合成旧窗数据修订变体")
    parser.add_argument("--skip-overlap", action="store_true", help="不做与现有 data/panel 的重叠窗核验")
    parser.add_argument("--smoke-test", action="store_true", help="只导出 3 个月到 outputs/，不写 reports/")
    args = parser.parse_args(argv)
    con = make_console()
    smoke = args.smoke_test
    start = parse_utc(args.start) or (SMOKE_START if smoke else PANEL_START)
    end = parse_utc(args.end) or (SMOKE_END if smoke else PANEL_END)
    out = Path(args.out) if args.out else _ROOT / "outputs" / ("_smoke_p12b_ext_panels" if smoke else "data_ext_panels_2020_2026")
    con.print(f"[1/3] 导出面板：{start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC → {out.as_posix()}" + ("（冒烟）" if smoke else ""))
    audit = build_panels(_ROOT / args.data_ext, out, start=start, end=end, orig_data=None if args.skip_overlap else _ROOT / args.orig_data)
    con.print(f"      永续 {audit['seal']['perp']['n_rows']:,} 行 / {audit['seal']['perp']['n_symbols']} 个合约，现货 {audit['seal']['spot']['n_rows']:,} 行，"
              f"metrics {audit['seal']['metrics']['n_rows']:,} 行；最大时间戳 {audit['seal']['perp']['last']}；用时 {audit['elapsed_sec']:.0f}s")
    frozen = audit["frozen_rows"]
    life = audit.get("lifecycle_qc") or {}
    con.print(f"      因果过滤剔除 {frozen['n_dropped']:,} 行（{frozen['n_symbols_with_dropped']} 个合约；最后一根有效 K 线之后 "
              f"{life.get('n_after_last_valid_kline', 0):,} 行、存续期内零成交 {life.get('n_within_lifetime', 0):,} 行）")
    con.print(f"      同名复用 / 面值变更断层 {audit['reuse_breaks']['n_breaks']} 处：{audit['reuse_breaks']['renamed_before_break']}")
    if not smoke:
        audit["overlap_verdict"] = None if audit["overlap"] is None else overlap_verdict(audit["overlap"])
        if audit["overlap"] is not None:
            verdict, overlap = audit["overlap_verdict"], audit["overlap"]
            con.print(
                f"[2/3] 重叠窗核验 {OVERLAP_START:%Y-%m-%d} ~ {end:%Y-%m-%d}：共同键 {overlap['n_keys_both']:,}，OHLCV 不一致 "
                f"{overlap['max_ohlcv_mismatch']:,} 行；mark_close 两边有值 {overlap['mark_close']['n_both_present']:,} 行里不一致 "
                f"{overlap['mark_close']['n_mismatch_among_present']}，现有面板为空而导出面板补上 {overlap['mark_close']['n_orig_null_filled_by_ext']:,} 行"
                f"（{overlap['mark_close']['filled_by_day']}）；仅现有面板 {overlap['n_keys_only_orig']:,} 行（其中有效 {overlap['only_orig']['n_engine_valid']}），"
                f"仅导出面板 {overlap['n_keys_only_ext']:,} 行；现有面板非零资金费 {overlap['funding']['n_orig_nonzero']:,} 行复现不一致 "
                f"{overlap['funding']['n_orig_nonzero_mismatch']}；导出面板多出非零结算 "
                f"{overlap['funding']['n_ext_nonzero_orig_zero']:,} 个小时 {overlap['funding']['n_ext_nonzero_orig_zero_by_source']} → {'通过' if verdict['passed'] else '**未通过**'}"
            )
        if not args.skip_variants:
            variants_out = Path(args.variants_out) if args.variants_out else _ROOT / "outputs" / "data_revision_variants"
            con.print(f"[3/3] 旧窗数据修订变体 → {variants_out.as_posix()}")
            audit["revision_variants"] = build_revision_variants(_ROOT / args.orig_data, out, variants_out, end=end, data_ext=_ROOT / args.data_ext)
            fund = audit["revision_variants"]["fund"]
            con.print(f"      fund：补入 {fund['n_patched_hours']} 个小时（有成交行 {fund['n_on_traded_rows']}、下架后零成交占位行 {fund['n_on_zero_volume_rows']}；"
                      f"{fund['n_patched_by_symbol']}）；metrics：替换 "
                      f"{audit['revision_variants']['metrics']['n_replaced']:,} 行、新增 {audit['revision_variants']['metrics']['n_added']} 行；"
                      f"与质量报告一致：{audit['revision_variants']['matches_quality_report']}")
        path = save_audit(audit, _ROOT / args.audit)
        con.print(f"审计已写入 {path.relative_to(_ROOT).as_posix()}（随代码入库）")
        if audit["overlap_verdict"] is not None and not audit["overlap_verdict"]["passed"]:
            con.print("[red]重叠窗核验未通过：请先查清审计里的差异，再使用导出面板。[/red]")
            return 2
        return 0
    con.print("冒烟完成：面板在 outputs/ 下，审计没有写入 reports/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
