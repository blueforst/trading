#!/usr/bin/env python
"""阶段二十三 Step 1.4：Pack P 的机械 Pre-Check（只读；docs/PHASE23_REGISTER.md 第 3.2 (A) 节、口径 K10；任务书 Step 1 最后一步）。

在 21 折开发验证窗（2021-03-01 ~ 2026-05-31）的日度截面（每日 00:00 UTC 决策、入窗资格成立的币池成员）上，对
`prem_range_rel_hl` 计算：

* **合并截面正交性**（定准入）：全部选中行合并成一个截面，对 28 维同源特征逐列算 Spearman，取 `max |ρ|`；
* **逐日截面均值**（只作参照）：逐决策日 Spearman 的均值；
* **截面 Rank IC**：对残差标签 `ret_24h_res` 的逐日 Spearman——全期、三时代、逐折、近 10 折与 Newey-West t（滞后 7 天）。

机械准入规则（零人工干预）：`max |ρ| ≤ 0.45` → Pack P 锁定为 3 维 `[prem_z_168h, prem_chg_24h, prem_range_rel_hl]`；
`max |ρ| > 0.45` → 自动剔除该列、Pack P 锁定为 2 维 `[prem_z_168h, prem_chg_24h]`。判决追加写入事前登记。

样本世界来自 `configs/indep_ai/p13a_base.yaml`（与阶段二十二-A 审计同一个 28 维世界）；面板只读 `outputs/p23_dev_batch2_panel/`
（硬断言 `max(timestamp) < DEV_SEALED_FROM`；2026-06-01 起是封存盲测集，一个字节都不读）。另核对面板导出时用的 `hl_mean_24h` 与样本表
同一行的值逐位相同（适配器用的是 28 维定义的逐位复刻）。

用法：
    uv run python scripts/check_phase23_pack_p.py                 # 正式（只跑一次）
    uv run python scripts/check_phase23_pack_p.py --smoke-test    # 合成面板走通同一条链路，只写 outputs/

产物：`reports/indep_ai/phase23_orthogonal_alpha/pack_p_precheck.{md,json}`（随代码入库）。
退出码：0 = 完成；2 = 封存断言或一致性核验失败（不写报告）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime, date
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.carry.report import make_console  # noqa: E402
from src.config import DEV_SEALED_FROM, load_config  # noqa: E402
from src.indep_ai import batch2_features as b2f  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai.dataset import SPLIT_TEST, TABLE_FEATURES  # noqa: E402

REPORT_DIR = "reports/indep_ai/phase23_orthogonal_alpha"
SMOKE_DIR = "outputs/_smoke_p23_precheck"
FEATURE = "prem_range_rel_hl"
HL = "hl_mean_24h"
RECENT_FOLDS = 10


def _day_maps(world: Any, n_days: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """每个自然日所在的测试折（不在任何折的测试窗内记 −1）与时代（三时代之外记 −1）。"""
    day_fold = np.full(n_days, -1, dtype=np.int64)
    for k, fold in enumerate(world.folds):
        first = max(0, int((fold.test_start - world.dense.start).total_seconds() // 86_400))
        last = min(n_days - 1, int((fold.test_end - world.dense.start).total_seconds() // 86_400))
        day_fold[first:last + 1] = k
    day_era = np.full(n_days, -1, dtype=np.int64)
    for k, (_, start, end) in enumerate(b2f.ERAS):
        first = (date.fromisoformat(start) - world.dense.start.date()).days
        last = (date.fromisoformat(end) - world.dense.start.date()).days
        day_era[max(0, first):min(n_days, last + 1)] = k
    return day_fold, day_era, sorted({int(k) for k in day_fold if k >= 0})


def _f(value: Any, spec: str) -> str:
    """带符号的数字格式；缺值记 ``-``。"""
    return "-" if value is None else format(value, spec)


def _render(report: dict[str, Any]) -> str:
    verdict, orth, ic = report["verdict"], report["orthogonality"], report["rank_ic"]
    inputs = report["inputs"]
    lines = [
        f"# 阶段二十三 Step 1.4 · Pack P 机械 Pre-Check（{FEATURE}）",
        "",
        f"- 生成时刻：{report['generated_at']}；只读、零调参、不筛选、不提名。",
        f"- 判决：`max |ρ| = {_f(report['max_abs_rho'], '.4f')}`（对 `{report['max_abs_rho_feature']}`；阈值 {verdict['threshold']:.2f}）→ "
        + ("**准入**，" if verdict["admitted"] else "**不准入**（自动剔除该列），")
        + f"Pack P 锁定为 {len(verdict['pack_p'])} 维 `{verdict['pack_p']}`。",
        "",
        "## 输入",
        "",
        f"- 样本世界：`{inputs['config']}`（28 维同源特征、月度成熟 Top-20 币池、`cs_residual` 标签）；{inputs['n_folds']} 折开发验证窗 "
        f"{inputs['oos_start']} ~ {inputs['oos_end']}。",
        f"- Batch 2 面板：`{inputs['panel_dir']}`" + ("" if inputs["panel_identity"] is None else "（两份 Parquet 的 SHA-256 见 JSON）") + "。",
        f"- 选中行：{inputs['n_rows']:,}（各折测试窗内、每日 00:00 UTC 决策、入窗资格成立的币池成员），{inputs['n_days']} 个决策日；"
        f"`{FEATURE}` 有限 {inputs['n_rows_finite']:,} 行（{inputs['n_rows_finite'] / max(inputs['n_rows'], 1):.2%}）。",
        f"- `{HL}` 一致性：" + (
            "合成面板，未核对" if inputs["hl_identity"] is None else
            f"面板与样本表在 {inputs['hl_identity']['n_both']:,} 行上最大绝对差 {inputs['hl_identity']['max_abs_diff']:g}，"
            f"单侧缺失 {inputs['hl_identity']['n_one_sided']} 行"
        ) + "。",
        "",
        "## 合并截面正交性（定准入）与逐日截面均值（参照）",
        "",
        "| 同源特征 | 合并 ρ | 合并 \\|ρ\\| 排名 | 逐日均值 | 逐日 ICIR | 配对数 | 逐日数 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = {entry["name"]: rank for rank, entry in enumerate(sorted((e for e in orth if e["pooled_rho"] is not None), key=lambda e: -abs(e["pooled_rho"])), 1)}
    for entry in sorted(orth, key=lambda e: order.get(e["name"], 10**6)):
        rho = "-" if entry["pooled_rho"] is None else f"{entry['pooled_rho']:+.4f}"
        lines.append(
            f"| `{entry['name']}` | {rho} | {order.get(entry['name'], '-')} | "
            + _f(entry["daily_mean"], '+.4f') + " | " + _f(entry["daily_icir"], '+.3f') + f" | {entry['n_pairs']:,} | {entry['n_days']:,} |"
        )
    lines += [
        "",
        f"逐日截面均值绝对值最大的是 `{report['daily_reference_max_abs_feature']}`（{_f(report['daily_reference_max_abs_mean'], '+.4f')}；只作参照，不定准入）。",
        "",
        "## 截面 Rank IC（对 `ret_24h_res`）",
        "",
        f"- 全期：{ic['n_days']} 个决策日，均值 {_f(ic['mean'], '+.4f')}，ICIR {_f(ic['icir'], '+.3f')}，逐日 t {_f(ic['t_iid'], '+.2f')}，"
        f"Newey-West t {_f(ic['t_newey_west'], '+.2f')}（滞后 {ic['newey_west_lag_days']} 天），IC > 0 占 "
        + ("-" if ic["positive_share"] is None else f"{ic['positive_share']:.1%}") + f"；近 {RECENT_FOLDS} 折均值 {_f(ic['recent_10_fold_mean'], '+.4f')}。",
        "- 三时代：" + "；".join(f"{era['label']} {_f(era['mean'], '+.4f')}（{era['n_days']} 天）" for era in ic["eras"]) + "。",
        "- 逐折：" + "、".join(f"折 {row['fold'] + 1} {_f(row['mean'], '+.4f')}" for row in ic["per_fold"]) + "。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十三 Step 1.4：Pack P 机械 Pre-Check（只读开发窗）")
    parser.add_argument("--config", default="configs/indep_ai/p13a_base.yaml", help="样本世界的配置（28 维同源特征的开发面板世界）")
    parser.add_argument("--panel-dir", default=None, help="Batch 2 开发特征面板目录（缺省 outputs/p23_dev_batch2_panel）")
    parser.add_argument("--reports-dir", default=REPORT_DIR, help="报告目录（冒烟不写）")
    parser.add_argument("--admit-rho", type=float, default=b2f.PACK_P_ADMIT_RHO, help=f"准入阈值（登记锁定 {b2f.PACK_P_ADMIT_RHO}；正式运行不接受别的取值）")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板走通同一条链路，只写 outputs/，不写 reports/")
    args = parser.parse_args(argv)
    con = make_console()
    smoke = args.smoke_test
    if not smoke and abs(args.admit_rho - b2f.PACK_P_ADMIT_RHO) > 1e-12:
        raise SystemExit(f"准入阈值是登记锁定的 {b2f.PACK_P_ADMIT_RHO}，不接受 --admit-rho {args.admit_rho}")
    formal = ai.load_params(load_config(args.config))
    params = ai.smoke_params(formal) if smoke else formal
    seal = params.sealed_from or DEV_SEALED_FROM
    panel_dir = Path(args.panel_dir) if args.panel_dir else b2f.default_panel_dir()
    started = time.perf_counter()
    con.print(f"[1/3] 构造样本世界（{params.model_label}；{'合成面板' if smoke else params.panel_dir.as_posix()}）...")
    world = ai.build_world(params, smoke=smoke)
    table = world.table
    selected = np.flatnonzero((world.codes == SPLIT_TEST).any(axis=1) & (table.hour_idx % 24 == 0) & table.eligible)  # 任一折的测试窗内
    con.print(f"      {world.info['n_rows']:,} 行 / {world.table.n:,} 个候选样本（{world.info['build_seconds']:.1f} 秒）；选中 {selected.size:,} 行")
    con.print(f"[2/3] 读取 {FEATURE} 并对齐到样本表（{('合成' if smoke else panel_dir.as_posix())}）...")
    empty_market = pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC")})
    if smoke:
        per_symbol = b2f.synthetic_batch2(world.dense)[0].with_columns(pl.lit(None, dtype=pl.Float64).alias(HL))
        identity, panel_text = None, "synthetic"
    else:
        keys = pl.DataFrame({
            "symbol": [table.symbols[j] for j in table.symbol_idx[selected]],
            "timestamp": pl.Series([table.start + ai.HOUR * int(hour) for hour in table.hour_idx[selected]], dtype=pl.Datetime("ms", "UTC")),
        }).unique()
        per_symbol = b2f.load_per_symbol(panel_dir, (FEATURE, HL), sealed_from=seal, keys=keys)
        identity, panel_text = b2f.panel_identity(panel_dir), panel_dir.as_posix()
    values = b2f.attach(table.symbol_idx[selected], table.hour_idx[selected], world.dense, per_symbol, empty_market, (FEATURE, HL))
    tab = table.tab[selected]
    hl_table = tab[:, TABLE_FEATURES.index(HL)]
    both = np.isfinite(values[:, 1]) & np.isfinite(hl_table)
    one_sided = int((np.isfinite(values[:, 1]) != np.isfinite(hl_table)).sum())
    hl_identity = None if smoke else {
        "n_both": int(both.sum()), "max_abs_diff": float(np.max(np.abs(values[both, 1] - hl_table[both]))) if both.any() else 0.0, "n_one_sided": one_sided,
    }
    if hl_identity is not None and (hl_identity["max_abs_diff"] != 0.0 or one_sided):
        raise SystemExit(f"面板的 {HL} 与样本表同一行的值不逐位相同：{hl_identity}（适配器与锁定定义出现分歧，拒绝继续）")
    n_days = int(world.dense.n_hours // 24 + 1)
    day_fold, day_era, folds = _day_maps(world, n_days)
    con.print("[3/3] 合并截面 Spearman、逐日截面均值与 Rank IC ...")
    labels = table.y_residual if table.y_residual is not None else table.y
    report = b2f.pack_p_precheck(
        values[:, 0], tab, labels[selected], table.hour_idx[selected] // 24, n_days, day_fold, day_era, names=TABLE_FEATURES, admit_rho=args.admit_rho
    )
    reference = max((entry for entry in report["orthogonality"] if entry["daily_mean"] is not None), key=lambda entry: abs(entry["daily_mean"]), default=None)
    report["daily_reference_max_abs_feature"] = None if reference is None else reference["name"]
    report["daily_reference_max_abs_mean"] = None if reference is None else reference["daily_mean"]
    report["inputs"] = {
        "config": args.config, "smoke": smoke, "panel_dir": panel_text, "panel_identity": identity, "n_folds": len(folds),
        "oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_days": int((day_fold >= 0).sum()),
        "n_rows": int(selected.size), "n_rows_finite": report["n_rows_feature_finite"], "hl_identity": hl_identity,
        "sealed_from": seal.isoformat(), "selection": "各折测试窗内 × 每日 00:00 UTC 决策 × 入窗资格成立",
    }
    report["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    report["elapsed_sec"] = time.perf_counter() - started
    verdict = report["verdict"]
    con.print(
        f"      max |ρ| = {_f(report['max_abs_rho'], '.4f')}（对 {report['max_abs_rho_feature']}；阈值 {verdict['threshold']:.2f}）→ "
        f"{'准入' if verdict['admitted'] else '不准入'}，Pack P = {verdict['pack_p']}"
    )
    con.print(
        f"      Rank IC 全期 {_f(report['rank_ic']['mean'], '+.4f')}（Newey-West t {_f(report['rank_ic']['t_newey_west'], '+.2f')}，"
        f"{report['rank_ic']['n_days']} 天）"
    )
    markdown = _render(report)
    if smoke:
        out = _ROOT / SMOKE_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / "pack_p_precheck.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (out / "pack_p_precheck.md").write_text(markdown, encoding="utf-8")
        con.print(f"冒烟完成：报告草稿在 {SMOKE_DIR}/（没有写入 reports/）")
    else:
        out = _ROOT / args.reports_dir
        out.mkdir(parents=True, exist_ok=True)
        (out / "pack_p_precheck.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (out / "pack_p_precheck.md").write_text(markdown, encoding="utf-8")
        con.print(f"报告已写入 {out.relative_to(_ROOT).as_posix()}（随代码入库）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
