#!/usr/bin/env python
"""阶段二十六 Track 4A：5 年纯规则参照 ``p26_t3_5y`` 的分支柱因果三分位复核（docs/PHASE26_REGISTER.md 口径 K26-12；只读）。

算法与阶段二十四的 ``scripts/audit_phase24_t3_regime.py`` 完全相同（因果滚动分位、``R0_DEF`` 合成得分、低 / 中 / 高三分位），
只换参照与窗口：读已入库的 ``p26_t3_5y`` 的逐小时账本（按阶段五的口径重算各支柱日收益：当日损益 / 前一日收盘总权益）与市场级面板，
体检窗是完整 5 年 2021-03-01 ~ 2026-05-31（1,918 天）→ ``reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.{md,json}``。
**纯只读诊断：任何规则符号都不因此改写，严禁看表反调。** 已存在的报告拒绝覆盖。

用法：
    uv run python scripts/audit_phase26_t3_regime_5y.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.audit_phase24_t3_regime import assert_tables_well_formed, build_audit, initial_equity, pillar_daily  # noqa: E402
from src.carry import report as cr  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.portfolio import regime as rg  # noqa: E402

REFERENCE = "p26_t3_5y"
WINDOW = (date(2021, 3, 1), date(2026, 5, 31), 1918)  # 完整 5 年（与独立 AI 线 21 折开发验证窗同窗）
AUDIT_DIR = "reports/portfolio/phase26_t3_5y"
AUDIT_MD, AUDIT_JSON = "pillar_regime_audit_5y.md", "pillar_regime_audit_5y.json"
LEDGER_CSV = "outputs/p26_t3_5y/hourly_ledger.csv"
CONFIG_SNAPSHOT = "reports/portfolio/p26_t3_5y/config_snapshot.yaml"
TITLE = "阶段二十六 Track 4A · 5 年大窗"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十六 Track 4A：5 年纯规则参照的分支柱因果三分位复核（只读）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    md_path, json_path = root / AUDIT_DIR / AUDIT_MD, root / AUDIT_DIR / AUDIT_JSON
    if md_path.exists() or json_path.exists():
        raise SystemExit(f"拒绝覆盖已存在的报告：{md_path} / {json_path}（体检只读一次）")
    ledger_path = root / LEDGER_CSV
    if not ledger_path.is_file():
        raise SystemExit(f"找不到参照账本 {ledger_path}（先跑 {REFERENCE}）")
    equity0 = initial_equity(root / CONFIG_SNAPSHOT)
    ledger = pl.read_csv(ledger_path)
    daily = pillar_daily(ledger, equity0, window=WINDOW)
    market_path = root / rg.MARKET_PANEL
    market = rg.load_market_panel(market_path)
    meta = {
        "ledger_rows": int(ledger.height), "initial_equity": equity0, "market_rows": int(market.height),
        "market_sha256": rg.file_identity(market_path)["sha256"], "ledger": LEDGER_CSV, "market_panel": rg.MARKET_PANEL,
        "reference": REFERENCE, "stage": "阶段二十六 Track 4A",
    }
    text, payload = build_audit(daily, market, meta, window=WINDOW, reference=REFERENCE, title=TITLE)
    assert_tables_well_formed(text)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8", newline="\n")
    json_path.write_text(json.dumps(cr.jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"体检报告已写入 {md_path} 与 {json_path}（只读诊断，不构成任何规则改写依据）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
