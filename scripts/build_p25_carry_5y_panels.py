#!/usr/bin/env python
"""阶段二十五 Track 3：导出 5 年纯开发窗的 Carry 三套面板 ``outputs/p25_dev_carry_5y_panels``（docs/PHASE25_REGISTER.md 第 3.4 节）。

只读 ``data_ext/``，导出口径与阶段二十三的 ``p23_dev_t3_panels`` 逐项相同（同一段导出代码 ``build_p23_dev_t3_panels``：
因果 ``volume > 0`` 过滤、``_OLD`` 断层改名、标记价与资金费挂接、严格因果的 1H metrics 聚合）。物理窗 ``2020-07-01 00:00 ~
2026-05-31 23:00 UTC``：右端硬性截在开发与内部验证池的边界，落盘前后都断言 ``max(timestamp) < 2026-06-01``（封存盲测集一个字节都不读）。
审计 ``reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json``（已存在即拒绝覆写；审计里的仓内路径写成相对仓根的 POSIX 路径）。

用法：
    uv run python scripts/build_p25_carry_5y_panels.py                # 正式导出（窗口登记锁定，不接受别的起点 / 终点）
    uv run python scripts/build_p25_carry_5y_panels.py --smoke-test   # 只导出 3 个月（2022-04-01 ~ 2022-06-30）到 outputs/，不写 reports/

退出码：0 = 导出完成且封存断言通过；1 = 程序错误（封存被破坏、读回不一致、审计已存在等都会直接报错退出）。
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
from src.config import DEV_SEALED_FROM, parse_utc, repo_path_text  # noqa: E402
from src.joint.data_ext_adapter import DEV_PANEL_END, build_p23_dev_t3_panels, save_audit  # noqa: E402

START = datetime(2020, 7, 1, tzinfo=UTC)  # 登记的物理窗起点（docs/phase25_matrix.yaml track3_carry_5y.panel_export）
OUT_DIR = "outputs/p25_dev_carry_5y_panels"
AUDIT = "reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json"
STAGE = "阶段二十五 Track 3：5 年纯开发窗 Carry 三套面板（2020-07-01 ~ 2026-05-31 23:00 UTC）"
RUNS = ("p25_carry_base_5y", "p25_carry_wide_5y", "p25_carry_econ_5y")
SMOKE_START = datetime(2022, 4, 1, tzinfo=UTC)  # 与阶段二十三的冒烟同一个 3 个月（含 2022-05-31 的 LUNA 断层），读真实数据
SMOKE_END = datetime(2022, 6, 30, 23, tzinfo=UTC)
SMOKE_DIR = "outputs/_smoke_p25_carry_5y_panels"


def export(root: Path, data_ext: Path, out: Path, *, start: datetime, end: datetime) -> dict:
    """导出三套面板并返回 Phase 25 口径的审计字典（阶段 / 窗口说明按本阶段改写，仓内路径写成相对仓根）。"""
    audit = build_p23_dev_t3_panels(data_ext, out, start=start, end=end)
    audit["stage"] = STAGE
    audit["data_ext"] = repo_path_text(data_ext)
    audit["out_dir"] = repo_path_text(out)
    audit["window"] = {
        **{key: audit["window"][key] for key in ("start", "end", "sealed_from")},
        "runs": list(RUNS), "matrix": "docs/phase25_matrix.yaml", "section": "track3_carry_5y",
        "conventions": "导出口径与 p23_dev_t3_panels 逐项相同（同一段导出代码 build_p23_dev_t3_panels）；起点提前到 2020-07-01，给 2021-03-01 起的 5 年样本外窗留足预热",
    }
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十五 Track 3：5 年纯开发窗 Carry 面板导出（封存 2026-06-01）")
    parser.add_argument("--data-ext", default="data_ext", help="data_ext 落盘根目录（只读）")
    parser.add_argument("--smoke-test", action="store_true", help="只导出 3 个月到 outputs/，不写 reports/")
    parser.add_argument("--force", action="store_true", help="审计已存在时允许覆写重出（只读导出，面板逐分区重写）")
    args = parser.parse_args(argv)
    con = make_console()
    root = _ROOT
    audit_path = root / AUDIT
    if args.smoke_test:
        start, end, out = SMOKE_START, SMOKE_END, root / SMOKE_DIR
    else:
        start, end, out = START, DEV_PANEL_END, root / OUT_DIR  # 登记锁定的窗口：不接受别的起点 / 终点
        if audit_path.exists() and not args.force:
            raise SystemExit(f"{AUDIT} 已经存在：导出只做一次，不覆写（确认要重出时加 --force）")
    con.print(f"导出面板：{start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC → {repo_path_text(out)}" + ("（冒烟）" if args.smoke_test else ""))
    audit = export(root, root / args.data_ext, out, start=start, end=end)
    read_back = audit["read_back"]
    con.print(
        f"      永续 {read_back['perp']['n_rows']:,} 行（{read_back['perp']['first']} ~ {read_back['perp']['last']}），"
        f"现货 {read_back['spot']['n_rows']:,} 行，metrics {read_back['metrics']['n_rows']:,} 行；用时 {audit['elapsed_sec']:.0f}s"
    )
    con.print(f"      同名复用 / 面值变更断层 {audit['reuse_breaks']['n_breaks']} 处：{audit['reuse_breaks']['renamed_before_break']}")
    if parse_utc(str(read_back["perp"]["last"])) >= DEV_SEALED_FROM or parse_utc(str(read_back["spot"]["last"])) >= DEV_SEALED_FROM:
        raise RuntimeError("读回的永续 / 现货面板右端没有早于封存起点")
    if not args.smoke_test:
        path = save_audit(audit, audit_path)
        con.print(f"      审计已写入 {path.relative_to(root).as_posix()}（随代码入库）")
    con.print("冒烟完成：面板在 outputs/ 下，审计没有写入 reports/" if args.smoke_test else "导出完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
