#!/usr/bin/env python
"""【独立 AI 线 · 阶段二十五 Track 1】只读中市值币池覆盖预检（docs/PHASE25_REGISTER.md 第 3.2 节第 4 条；任务书 Step 1.2）。

只用开发面板（``outputs/p13a_dev_panels/panel``，2020-01-01 ~ 2026-05-31 23:00 UTC，2026-06-01 起封存，读入断言），按登记的中市值
币池参数（Rank 21–55：``rank_min 21 / top_n 55 / min_adv_usd 1,000 万 / 上市满 180 天 / 缺线率 ≤ 5%``）与 Top-20 参照池逐月对照
``2021-03 ~ 2026-05`` 的 63 个自然月：逐月入池数（中位 / 最小 / 最大）、与 Top-20 月度池的交集（强断言每月 = 0）、入池币 30 日 ADV
分位（P10 / P50 / P90）、1H 缺线率；某月入池数 < 5 如实单列（冷启动防线），不放宽任何门槛。零训练、零调参、只描述、不筛选。

用法::
    uv run python scripts/audit_phase25_midcap_universe.py                 # 正式预检，写 reports/indep_ai/phase25_midcap/midcap_universe_audit.{md,json}
    uv run python scripts/audit_phase25_midcap_universe.py --smoke-test    # 合成面板的 3 个月，只写 outputs/_smoke_p25_midcap/

退出码：0 = 完成；2 = 交集断言失败或封存被破坏（不写报告）；1 = 程序错误。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT, parse_utc, repo_path_text  # noqa: E402
from src.data.panel_builder import read_panel  # noqa: E402
from src.data.synthetic import make_synthetic_panel  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import universe as un  # noqa: E402

BAND_CONFIG = "configs/indep_ai/p25_mid_lgbm_28.yaml"  # 中市值币池参数的登记处（与 Track 1 两场训练同一份）
REFERENCE_CONFIG = "configs/indep_ai/p23_lgbm_base_v2.yaml"  # Top-20 标准币池参数的登记处
OUT_DIR = "reports/indep_ai/phase25_midcap"
OUT_NAME = "midcap_universe_audit"
SMOKE_DIR = "outputs/_smoke_p25_midcap"
FIRST, LAST = "2021-03-01", "2026-05-31 23:00:00"
STAGE = "阶段二十五 Track 1：只读中市值币池覆盖预检（Rank 21–55 对 Top-20）"


def _params(root: Path, name: str) -> ai.AiParams:
    return ai.load_params(yaml.safe_load((root / name).read_text(encoding="utf-8")), run_id="p25_midcap_universe_audit")


def build_audit(root: Path, *, smoke: bool) -> dict[str, Any]:
    started = time.perf_counter()
    band, reference = _params(root, BAND_CONFIG), _params(root, REFERENCE_CONFIG)
    if smoke:
        band, reference = ai.smoke_params(band), ai.smoke_params(reference)
        panel, source = make_synthetic_panel(**ai.SMOKE_PANEL), "synthetic"
        first, last = band.folds.oos_start, band.folds.oos_end
    else:
        panel = read_panel(band.panel_dir, start=band.data_start, end=band.data_end, columns=list(un.DENSE_COLUMNS))
        source = repo_path_text(band.panel_dir)  # 阶段二十五的审计统一记仓库相对路径（Step 0）
        ai.assert_sealed(panel, band.sealed_from, f"面板 {source}")
        first, last = parse_utc(FIRST), parse_utc(LAST)
        if not band.data_start <= first <= last <= band.data_end:
            raise ValueError("预检窗口越出面板读取窗口")
    dense = un.build_dense(panel, band.data_start, band.data_end)
    del panel
    audit = un.rank_band_audit(dense, first, last, band.universe, reference.universe)
    if audit["overlap_total"] != 0:
        raise AssertionError(f"中市值币池与 Top-20 月度池的交集不为 0（合计 {audit['overlap_total']}）：名次切片没有排除 Top-20")
    return {
        "stage": STAGE, "smoke": smoke, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "panel": {"source": source, "n_symbols": int(dense.n_symbols), "n_hours": int(dense.n_hours), "start": dense.start.isoformat(), "end": dense.end.isoformat(),
                  "sealed_from": band.sealed_from.isoformat()},
        "configs": {"band": BAND_CONFIG, "reference": REFERENCE_CONFIG}, **audit, "elapsed_sec": time.perf_counter() - started,
    }


def render(audit: dict[str, Any]) -> str:
    band, adv, miss, realized = audit["band"], audit["adv"], audit["missing_ratio_at_cutoff"], audit["realized_missing"]
    cold = audit["cold_start_months"]
    lines = [
        f"# 中市值币池覆盖预检（Rank {band['rank_min']}–{band['top_n']} 对 Top-{audit['reference']['top_n']}）", "",
        f"- 币池参数：上市满 {band['min_list_bars'] // 24} 天、30 天日均成交额 ≥ {band['min_adv_usd'] / 1e6:,.0f} 百万 USDT、缺线率 ≤ {band['max_missing_ratio']:.0%}；"
        f"参照池 = Top-{audit['reference']['top_n']}（≥ {audit['reference']['min_adv_usd'] / 1e6:,.0f} 百万 USDT）",
        f"- 窗口：{audit['window']['first'][:10]} ~ {audit['window']['last'][:10]}，{audit['n_months']} 个自然月；面板 `{audit['panel']['source']}`"
        + ("（合成，冒烟）" if audit["smoke"] else ""),
        "",
        "## 汇总", "",
        "| 项 | 取值 |", "| :--- | ---: |",
        f"| 逐月入池数 中位 / 最小 / 最大 | {audit['members_median']:.0f} / {audit['members_min']} / {audit['members_max']} |",
        f"| 目标席位（top_n − rank_min + 1） | {band['top_n'] - band['rank_min'] + 1} |",
        f"| 与 Top-20 月度池的交集成员数合计（强断言 = 0） | {audit['overlap_total']} |",
        f"| 入池币 30 日 ADV P10 / P50 / P90（百万 USDT） | {adv['p10'] / 1e6:,.1f} / {adv['p50'] / 1e6:,.1f} / {adv['p90'] / 1e6:,.1f} |",
        f"| 月初因果缺线率 P50 / P90 / 最大 | {miss['p50']:.2%} / {miss['p90']:.2%} / {miss['max']:.2%} |",
        f"| 当月已实现 1H 缺线率 均值 / P90 / 最大 | {realized['mean']:.2%} / {realized['p90']:.2%} / {realized['max']:.2%} |",
        f"| 冷启动月份（入池数 < {audit['cold_start_min_members']}） | {'无' if not cold else '、'.join(cold)} |",
        "",
        "空位归因（全部月份合计，各项之和 = 目标席位 − 入池数）：" + "、".join(
            f"{key} {sum(row['shortfall'].get(key, 0) for row in audit['months'])}" for key in ("listed_lt_min_bars", "missing", "adv", "rank", "no_candidate")
        ), "",
        "## 逐月", "",
        "| 月 | 入池 | 合格 | Top-20 人数 | 交集 | ADV 中位（百万） | 月初缺线率最大 | 当月缺线率均值 | 前 5 名 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in audit["months"]:
        top5 = " ".join(row["top5"])
        lines.append(
            f"| {row['month']} | {row['members']} | {row['qualified']} | {row['reference_members']} | {row['overlap']} | "
            + ("—" if row["adv_p50"] is None else f"{row['adv_p50'] / 1e6:,.1f}") + " | "
            + ("—" if row["missing_ratio_max"] is None else f"{row['missing_ratio_max']:.2%}") + " | "
            + ("—" if row["realized_missing_mean"] is None else f"{row['realized_missing_mean']:.2%}") + f" | {top5} |"
        )
    lines += ["", "- 只读预检、只描述：不放宽任何门槛，不构成任何提名或判定；判定见本轨的 `trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十五 Track 1：只读中市值币池覆盖预检")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板的 3 个月，只写 outputs/")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的预检产物（预检只读、可重跑；正式产物缺省拒绝覆写）")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        audit = build_audit(root, smoke=args.smoke_test)
    except (AssertionError, ValueError) as error:
        print(f"预检失败：{error}")
        return 2
    markdown = render(audit)
    if args.smoke_test:
        out = root / SMOKE_DIR
    else:
        out = root / OUT_DIR
        if not args.force and (out / f"{OUT_NAME}.json").exists():
            raise SystemExit(f"{out / OUT_NAME}.json 已存在：预检只写一次（确需重做请先移走旧产物，或 --force）")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{OUT_NAME}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (out / f"{OUT_NAME}.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown if args.smoke_test else "\n".join(markdown.splitlines()[:14]))
    print(f"预检已写入 {(out / OUT_NAME).as_posix()}{{.md,.json}}（{audit['elapsed_sec']:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
