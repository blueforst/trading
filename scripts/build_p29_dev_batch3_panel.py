#!/usr/bin/env python
"""阶段二十九 Track 1：导出 Batch 3 开发宏面板 ``outputs/p29_dev_batch3_panel/macro_1h.parquet``（docs/PHASE29_REGISTER.md 口径 K29-7 / K29-8）。

全部只读 ``data_ext/``（Batch 3 四源的正式版本经发布完整性核验、Batch 2 市场级函数）与 ``outputs/p13a_dev_panels/``、
``outputs/p23_dev_batch2_panel/``；时间轴 ``2020-01-01 00:00 ~ 2026-05-31 23:00 UTC``（登记锁定，不接受别的窗口），落盘前后都断言
``max(timestamp) < DEV_SEALED_FROM``。弹性降级：采集汇总里标为「免费渠道不可获得」的源跳过核验、对应列记 NaN。

导出审计 ``outputs/p29_dev_batch3_panel/export_audit.json``（发布核验、逐列因果证明、join_asof 独立重算与边界抽样、覆盖率、文件身份）。

用法：
    uv run python scripts/build_p29_dev_batch3_panel.py
退出码：0 = 导出完成且封存 / 因果断言通过；2 = 封存或因果断言失败（什么都不写）；1 = 其它程序错误（发布核验未通过等）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.batch2 import SealBreach  # noqa: E402
from src.joint.data_ext_adapter import (  # noqa: E402
    DEV_PANEL_END, P29_EXPORT_AUDIT, P29_PANEL_DIR, P29_PANEL_FILE, PANEL_START, CausalBreach, build_p29_dev_batch3_panel, save_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十九 Track 1：Batch 3 开发宏面板 macro_1h.parquet（封存 2026-06-01）")
    parser.add_argument("--data-ext", default="data_ext", help="data_ext 落盘根目录（只读）")
    parser.add_argument("--dev-panels", default="outputs/p13a_dev_panels", help="独立 AI 线开发面板目录（只读它的 panel/）")
    parser.add_argument("--batch2-market", default="outputs/p23_dev_batch2_panel/market_1h.parquet", help="阶段二十三的 Batch 2 市场级面板（只读）")
    parser.add_argument("--out", default=None, help=f"导出目录（缺省 {P29_PANEL_DIR}）")
    parser.add_argument("--audit", default="reports/joint/phase29_cross_market_orthogonal/batch3_export_audit.json", help="导出审计 JSON 的入库副本（缺省写入；--no-audit 不写）")
    parser.add_argument("--no-audit", action="store_true", help="不写入库副本")
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else _ROOT / P29_PANEL_DIR
    print(f"[batch3] 导出开发宏面板：{PANEL_START:%Y-%m-%d} ~ {DEV_PANEL_END:%Y-%m-%d %H:%M} UTC → {out.as_posix()}/{P29_PANEL_FILE}")
    try:
        audit = build_p29_dev_batch3_panel(_ROOT / args.data_ext, out, dev_panel_dir=_ROOT / args.dev_panels, batch2_market=_ROOT / args.batch2_market)
    except (SealBreach, CausalBreach) as error:
        print(f"[batch3] 停止条件触发，未写面板：{error}", file=sys.stderr)
        return 2
    publication = audit["publication_check"]
    print(f"      {audit['identity']['size'] / 1024 ** 2:.1f} MiB，{len(audit['columns'])} 列；用时 {audit['elapsed_sec']:.0f}s；发布核验：" + "、".join(
        f"{item['source']}={'降级' if item['degraded'] else '通过'}" for item in publication
    ))
    causal = audit["causal"]
    print(f"      因果：逐列 max(available_time − t) = {causal['columns'] and max(v['max_available_minus_t_ms'] or 0 for v in causal['columns'].values())} 毫秒；边界抽样 " + "、".join(
        f"{name} {entry['n_checked']} 条" for name, entry in causal["boundary_samples"].items()
    ))
    if not args.no_audit:
        target = _ROOT / args.audit
        target.parent.mkdir(parents=True, exist_ok=True)
        save_audit(audit, target)
        print(f"      导出审计入库副本：{target.as_posix()}")
    print(f"      导出审计：{(out / P29_EXPORT_AUDIT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
