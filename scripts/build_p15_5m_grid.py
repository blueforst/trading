#!/usr/bin/env python
"""阶段十五-B：把 `data_ext/` 的原始 5 分钟 metrics 只读导出成开发期严格 5 分钟时间网格
（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 3.1；任务书 Step 3）。

导出到 `outputs/p15_dev_5m_grid/grid/year=*/month=*/grid.parquet`（不入库、不覆盖 `data/`）：
* 直接从开发期原始 `metrics_5m` 构建，按 `(symbol, timestamp)` 去重，绝不把小时表复制 12 次充数；
* 4 个数值通道（`dlog_oi_5m` / `log_taker_5m` / `log_ls_div_5m` / `dlog_top_pos_5m`）与各自的 0 / 1 有效掩码；差分只在相邻两槽恰好
  相隔 5 分钟时计算（绝不跨缺口）；某小时有效 OI 记录不足 6 条时整小时屏蔽；非整 5 分钟的槽位单独计数并剔除，绝不就近吸附；
* 合约生命周期（逐行 `volume > 0` 的小时）与 `_OLD` 断层改名沿用阶段十二-B / 十三-A 的因果规则；
* 右端硬性截在 2026-05-31 23:55 UTC（开发验证池的边界，2026-06-01 起是封存盲测集），落盘前后都断言 `max(timestamp) < 2026-06-01`；
  审计 `adapter_audit.json` 随代码入库。

用法：
    uv run python scripts/build_p15_5m_grid.py                # 全量导出：2020-01-01 ~ 2026-05-31 23:55 UTC
    uv run python scripts/build_p15_5m_grid.py --smoke-test   # 合成行情走到 outputs/，不读 data_ext、不写 reports/

退出码：0 = 导出完成且封存断言通过；1 = 程序错误（封存被破坏、读回不一致等都会直接报错退出）。
"""
from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import parse_utc  # noqa: E402
from src.joint.data_ext_adapter import (  # noqa: E402
    DEV_PANEL_END, GRID_MIN_VALID_OI, PANEL_START, build_p15_5m_grid, save_audit, smoke_p15_5m_grid,
)

AUDIT_DEFAULT = "reports/joint/phase15_5m_grid/adapter_audit.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十五-B：data_ext 的原始 5 分钟 metrics → 开发期严格 5 分钟时间网格（封存 2026-06-01）")
    parser.add_argument("--data-ext", default="data_ext", help="data_ext 落盘根目录（只读）")
    parser.add_argument("--out", default=None, help="导出目录（缺省 outputs/p15_dev_5m_grid）")
    parser.add_argument("--audit", default=AUDIT_DEFAULT, help=f"审计 JSON（缺省 {AUDIT_DEFAULT}；冒烟不写）")
    parser.add_argument("--start", default=None, help="导出起点（缺省 2020-01-01）")
    parser.add_argument("--end", default=None, help="导出终点（整点；缺省 2026-05-31 23:00:00 UTC，最后一个槽是 23:55，且不得超过它）")
    parser.add_argument("--smoke-test", action="store_true", help="合成行情走同一套纯函数与落盘 / 读回断言到 outputs/，不写 reports/")
    args = parser.parse_args(argv)
    con = make_console()
    out = Path(args.out) if args.out else _ROOT / "outputs" / ("_smoke_p15_5m_grid" if args.smoke_test else "p15_dev_5m_grid")
    if args.smoke_test:
        con.print(f"[1/1] 合成 5 分钟 metrics → 严格 5 分钟时间网格：{out.as_posix()}（冒烟，不读 data_ext）")
        audit = smoke_p15_5m_grid(out)
        grid = audit["grid"]
        con.print(
            f"      原始 {grid['n_rows_read']:,} 行 = 非整 5 分钟槽位 {grid['n_off_grid']:,} + 去重 {grid['n_duplicates_removed']:,} + 保留小时之外 "
            f"{grid['n_rows_outside_kept_panel']:,} + 掩码全 0 {grid['n_rows_all_masked']:,} + 出行 {grid['n_rows']:,}；"
            f"有效 OI 不足 {GRID_MIN_VALID_OI} 条而整小时屏蔽的合约小时 {grid['n_hours_below_min_oi']:,} 个；断层前改名 {audit['n_rows_renamed_old']:,} 行"
        )
        con.print("冒烟完成：网格在 outputs/ 下，审计没有写入 reports/")
        return 0
    start = parse_utc(args.start) or PANEL_START
    end = parse_utc(args.end) or DEV_PANEL_END  # 正式导出的右端就是开发验证池的右端（2026-05-31 23:00 UTC）
    con.print(f"[1/2] 导出 5 分钟时间网格：{start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC（最后一个槽 {end + timedelta(minutes=55):%Y-%m-%d %H:%M} UTC）→ {out.as_posix()}")
    audit = build_p15_5m_grid(_ROOT / args.data_ext, out, start=start, end=end)
    con.print(f"[2/2] 用时 {audit['elapsed_sec']:.0f}s；审计已写入 {save_audit(audit, _ROOT / args.audit).relative_to(_ROOT).as_posix()}（随代码入库）")
    grid, seal = audit["grid"], audit["grid"]["seal"]
    con.print(
        f"      原始 {grid['n_rows_read']:,} 行（含衔接槽）→ 非整 5 分钟槽位 {grid['n_off_grid']:,}、去重 {grid['n_duplicates_removed']:,}、"
        f"保留小时之外 {grid['n_rows_outside_kept_panel']:,}、掩码全 0 {grid['n_rows_all_masked']:,}；出行 {grid['n_rows']:,} 行 / "
        f"{seal['n_symbols']:,} 个合约，{seal['first']} ~ {seal['last']}（封存起点 {audit['window']['sealed_from']}）"
    )
    con.print(
        f"      有效 OI 不足 {GRID_MIN_VALID_OI} 条而整小时屏蔽的合约小时 {grid['n_hours_below_min_oi']:,} 个（其中有效 OI 记录 "
        f"{grid['n_valid_oi_in_hours_below_min_oi']:,} 条）；同名复用 / 面值变更断层 {audit['reuse_breaks']['n_breaks']} 处"
    )
    for name, item in grid["channels"].items():
        con.print(f"      {name}：有效槽 {item['n_valid']:,} 个，首个有效槽 {item['first']}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
