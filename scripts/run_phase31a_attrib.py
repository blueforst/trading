#!/usr/bin/env python
"""阶段 31A · Track 1 入口：AI 收益来源全维度归因（解剖 A / B）+ 16 探针遗漏信息残差审计（解剖 C）。

纯只读 CPU；只读 ``--outputs-root`` 下的既有面板与 ``p23_*`` / ``p28_*`` 历史预测 / 账本；
产物写到 ``--reports-dir``（缺省 ``reports/alpha_lab/phase31a_scout``）：``attrib.{json,md}``、``residuals.{json,md}``。

用法：
    CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 uv run python scripts/run_phase31a_attrib.py \
        --outputs-root E:/E_workspace/trading/outputs
    # 后续补扫 Phase 30 模型（只读预测，1 分钟级）：
    uv run python scripts/run_phase31a_attrib.py --outputs-root ... --extra-run p30_mlp_film_ctx
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.alpha_lab import attribution as at  # noqa: E402
from src.alpha_lab import residuals as rs  # noqa: E402

DEFAULT_REPORTS = "reports/alpha_lab/phase31a_scout"
AUDIT_RUNS = ("BL_28_R1", "REGIME_D", "MH_7030")
B_TARGETS = ("LGBM_28", "MLP_28", "BL_28_R1", "MH_7030")
PANEL_FILES = {
    "panel": "p13a_dev_panels/panel",
    "aux": "p13a_dev_panels/aux_panel",
    "market": "p23_dev_batch2_panel/market_1h.parquet",
}


# --------------------------------------------------------------------------------------
# Markdown 工具（GFM：表头含竖线的符号一律写 \| 转义；表前空行；表头与分隔行同格数）
# --------------------------------------------------------------------------------------
def md_table(header: tuple[str, ...] | list[str], rows: list[tuple[str, ...]], *, left: int = 1) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + ":---|" * left + "---:|" * (len(header) - left)]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return lines


def num(v: Any, digits: int = 3, signed: bool = False) -> str:
    if v is None:
        return "—"
    return format(float(v), f"+.{digits}f" if signed else f".{digits}f")


def pct(v: Any, digits: int = 2, signed: bool = False) -> str:
    if v is None:
        return "—"
    return format(float(v) * 100, f"+.{digits}f" if signed else f".{digits}f") + "%"


def _gfm(text: str) -> str:
    """GFM 表格单元格里的竖线必须转义（表内 ``|BTC|`` 写作转义后的竖线）。"""
    return str(text).replace("|", "\\|")


def bps(v: Any, digits: int = 1, signed: bool = True) -> str:
    if v is None:
        return "—"
    return format(float(v), f"+.{digits}f" if signed else f".{digits}f")


# --------------------------------------------------------------------------------------
# attrib.md
# --------------------------------------------------------------------------------------
def render_attrib(data: dict[str, Any]) -> str:
    meta = data["meta"]
    lines: list[str] = [
        "# Phase 31A · Track 1 解剖 A / B：现役 AI 收益来源与 28 维行为族归因", "",
        f"- 窗口：{meta['dev_start'][:10]} ~ {meta['dev_end'][:10]}（{meta['n_days']} 天）；基准成本档 {meta['base_tag']}；三个集成组取中位；"
        "封存红线：所有面板与预测只读到 2026-05-31 23:00 UTC，`2026-06-01` 起一个字节未读。",
        "- 解剖 A：对 `BL_28_R1`（`p23_blend_base_v2_r1`）、`REGIME_D`（`p23_blend_best_regime_d`）、`MH_7030`（`p28_mh_24_168_7030`）"
        "从入库逐笔成交重建逐小时账本，拆解多空腿 / 持仓生命周期 / ADV 层级 / 市场状态四张表。",
        "- 解剖 B：28 维特征按 5 个行为族投影，对 4 个目标预测算族因子截面 Spearman 与 Drop-one-group ΔR²（岭 λ=1e-2），"
        "并用逐日截面岭回归把持仓权重投影到 5 个族因子，拆出线性暴露 PnL 与纯非线性交互 PnL。", "",
        "## 0. 重建与入库账本逐小时对账", "",
    ]
    rows = []
    for run_key in AUDIT_RUNS:
        ident = data["anatomy_a"]["identity"][run_key]
        for g in at.GROUPS:
            r = ident[g]
            rows.append((run_key, g, f"{r['equity_recon_vs_ledger_max_abs']:.2e}" if r["equity_recon_vs_ledger_max_abs"] is not None else "—",
                         f"{r['identity_error']:.2e}", f"{r['side_sum_error']:.2e}", num(r["final_equity"], 4)))
    lines += md_table(("运行", "集成组", "重建权益 vs 入库账本最大绝对差", "恒等式误差", "多空腿加总误差", "期末权益"), rows, left=2)
    lines += ["", "> 多空腿加总误差 = |多腿净 PnL + 空腿净 PnL − 总净损益|（总净损益 = 期末权益 − 1）；恒等式误差 = |期末权益 − 1 − (Σ价格 + Σ资金费 − Σ费用 + 期末浮动)|。", ""]

    for run_key in AUDIT_RUNS:
        block = data["anatomy_a"]["runs"][run_key]
        lines += [f"## 1.{AUDIT_RUNS.index(run_key) + 1} 解剖 A · `{run_key}`", ""]
        lines += ["### 多空腿拆解", ""]
        rows = []
        for leg, label in (("long", "多头腿"), ("short", "空头腿")):
            s = block["side"][leg]
            rows.append((label, num(s["price_pnl"], 4, True), num(s["funding_pnl"], 4, True), num(s["fees"], 4), num(s["unrealized_end"], 4, True),
                         num(s["net_pnl"], 4, True), pct(s["share"], 1, True), pct(s["win_rate"], 1), num(s["profit_loss_ratio"], 2)))
        lines += md_table(("腿", "价差 PnL", "资金费", "手续费", "期末浮动", "净 PnL", "净 PnL 占比", "币种胜率", "盈亏比"), rows)
        lines += ["", "### 持仓生命周期（单币连续同向持仓段）", ""]
        rows = []
        for b in block["horizon"]["buckets"]:
            rows.append((b["label"], num(b["pnl"], 4, True), pct(b["share"], 1, True), num(b["hours"], 0), num(b["avg_pnl_per_day"], 4, True), pct(b["traded_share"], 1)))
        lines += md_table(("持仓段", "净 PnL", "净利占比", "持仓小时", "日均边际 PnL", "换手贡献"), rows)
        lines += ["", "### 市值 / 流动性层级（当月 Top-20 的因果 30D ADV 名次）", ""]
        rows = []
        for t in block["tier"]["tiers"]:
            rows.append((t["label"], pct(t["avg_gross_share"], 1), num(t["long_net"], 4, True), num(t["short_net"], 4, True),
                         num(t["total_net"], 4, True), pct(t["share"], 1, True)))
        op = block["tier"]["off_pool"]
        rows.append(("非池（退池持仓）", pct(op["avg_gross_share"], 1), num(op["long_net"], 4, True), num(op["short_net"], 4, True),
                     num(op["total_net"], 4, True), pct(op["share"], 1, True)))
        lines += md_table(("层级", "平均毛敞口占比", "多头净利", "空头净利", "总净利", "净利占比"), rows)
        lines += ["", "### 市场状态归因（UTC 日）", ""]
        rows = []
        for key, _label in at.MARKET_STATES:
            s = block["market_states"][key]
            rows.append((_gfm(s["label"]), str(s["n_days"]), bps(s["mean_daily_return_bps"], 1), bps(s["sum_return_bps"], 0),
                         pct(s["share_of_total_return_sum"], 1, True), pct(s["cumulative_return"], 1, True)))
        lines += md_table(("状态", "天数", "日均收益 (bps)", "累计贡献 (bps)", "占总收益份额", "状态内复利"), rows)
        lines += ["", f"- 市场状态覆盖 {data['anatomy_a']['market_state_day_counts']['total_days']} / {meta['n_days']} 天"
                    f"（首日 2021-03-01 无前一日收盘，无法算 BTC 24h 收益，不计入任一状态）；"
                    f"V 型逼空反转日与五个涨跌状态重叠单列，共 {data['anatomy_a']['market_state_day_counts']['n_v_reversal']} 天。", ""]

    # 解剖 B
    lines += ["## 2. 解剖 B · 28 维 5 大行为族归因", "",
              "行为族：`F_MOM_REV`（动量与短期反转 6 列）、`F_VOL_RANGE`（波动率与振幅 10 列）、`F_FUNDING`（资金费拥挤 4 列）、"
              "`F_VOLUME`（成交量异动 3 列）、`F_ORDERFLOW`（主动买卖失衡 5 列），与 `TABLE_FEATURES` 28 列互斥且穷尽。", ""]
    for target in B_TARGETS:
        tb = data["anatomy_b"]["targets"][target]
        dec = tb["pnl_decomposition"]
        lines += [f"### 2.{B_TARGETS.index(target) + 1} `{target}`", "", "#### 行为族对预测的截面 Spearman 与 Drop-one-group ΔR²", ""]
        rows = []
        for g in at.BEHAVIOR_GROUP_ORDER:
            sp = tb["family_spearman_with_yhat"][g]
            dr = tb["delta_r2"]["full"]["drop_one"][g]["delta_r2"]
            rows.append((f"`{g}` ({at.BEHAVIOR_LABELS[g]})", num(sp["full"]["mean_rank_ic"], 4), num(sp["full"]["icir"], 3),
                         num(sp["early"]["mean_rank_ic"], 4), num(sp["recent"]["mean_rank_ic"], 4), num(dr, 4)))
        lines += md_table(("行为族", "全期 Spearman", "ICIR", "早期 Spearman", "近期 Spearman", "Drop-one ΔR²"), rows)
        lines += ["", "#### 线性暴露 PnL vs 非线性交互 PnL（逐日岭回归投影 λ=1e-2）", ""]
        rows = []
        for g in at.BEHAVIOR_GROUP_ORDER:
            fam = dec["families"][g]
            rows.append((f"`{g}`", num(fam["mean_beta"], 4, True), num(fam["linear_pnl"], 4, True), pct(fam["share_of_actual"], 1, True)))
        rows.append(("纯非线性 / 交互剩余", "—", num(dec["nonlinear"], 4, True), pct(dec["nonlinear_share"], 1, True)))
        lines += md_table(("成分", "平均 β（暴露方向与强度）", "税前 PnL", "占实际 PnL"), rows)
        lines += ["", f"- 实际 PnL（Σ w·y_res，{dec['n_days_used']} 天）{num(dec['actual_pnl'], 4, True)}；线性合计 {num(dec['linear_total'], 4, True)}（{pct(dec['linear_share'], 1)}），"
                    f"非线性剩余 {num(dec['nonlinear'], 4, True)}（{pct(dec['nonlinear_share'], 1)}）。", ""]

    # 单特征 Spearman 明细（BL_28_R1）
    lines += ["## 3. 28 个单特征对 `BL_28_R1` 预测的截面 Spearman（带方向）", ""]
    rows = []
    for i, name in enumerate(at.TABLE_FEATURES):
        rows.append((str(i + 1), f"`{name}`", num(data["anatomy_b"]["targets"]["BL_28_R1"]["feature_spearman_with_yhat"][name]["full"]["mean_rank_ic"], 4)))
    lines += md_table(("#", "特征", "全期 Spearman"), rows)
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# residuals.md
# --------------------------------------------------------------------------------------
def render_residuals(data: dict[str, Any]) -> str:
    meta = data["meta"]
    lines: list[str] = [
        "# Phase 31A · Track 1 解剖 C：16 探针遗漏信息残差扫描与 Phase 31B 架构决策矩阵", "",
        f"- 窗口：{meta['dev_start'][:10]} ~ {meta['dev_end'][:10]}（{meta['n_days']} 天，{meta['n_rows']:,} 个 (日, 合约) 截面行）；"
        "全部探针只用 `≤ t` 已闭合 K 线（窗口 `[t−N, t−1]`；aux / 市场级面板取 `t−1h` 已闭合槽位）。",
        "- 残差：`e^(z) = z_t(y_res) − ρ_hist,t · z_t(ŷ)`，`y_res` 为同时点池内截面去均值 24H 含资金费收益，"
        "`ρ_hist,t` 只用严格早于 t 的已完成历史折（第 0 折冷启动 0.10）。",
        "- 最惨 10% 错单日：`BL_28_R1` 与 `REGIME_D` 各自 0.08% 档三组日收益中位数最差的 192 天（`ceil(0.10 × 1918)`）。", "",
        "## 1. 探针清单与全期覆盖率", "",
    ]
    tgt = data["targets"]["BL_28_R1"]["probe"]
    rows = []
    for name in rs.PROBE_ORDER:
        st = tgt[name]
        rows.append((f"`{name}`", st["group"].split("_")[0], pct(st["coverage"]["full"], 1), pct(st["coverage"]["early"], 1), pct(st["coverage"]["recent"], 1)))
    lines += md_table(("探针", "族", "全期覆盖率", "早期覆盖率", "近期覆盖率"), rows)
    lines.append("")

    for target in ("BL_28_R1", "MH_7030"):
        lines += [f"## 2.{1 if target == 'BL_28_R1' else 2} `{target}` 标准化残差扫描（16 探针）", ""]
        tp = data["targets"][target]["probe"]
        rows = []
        for name in rs.PROBE_ORDER:
            st = tp[name]
            r_full, r_early, r_rec = st["residual_ic"]["full"], st["residual_ic"]["early"], st["residual_ic"]["recent"]
            raw = st["raw_ic"]["full"]
            sc = bool(r_early["mean_rank_ic"] is not None and r_rec["mean_rank_ic"] is not None and r_early["mean_rank_ic"] * r_rec["mean_rank_ic"] > 0)
            rows.append((
                f"`{name}`", num(raw["mean_rank_ic"], 4), num(r_full["mean_rank_ic"], 4), num(r_full["icir"], 3), num(r_full["t_stat"], 2),
                num(r_early["mean_rank_ic"], 4), num(r_rec["mean_rank_ic"], 4), "是" if sc else "否",
                num(st["worst_days"]["BL_28_R1"]["mean_rank_ic"], 4), num(st["worst_days"]["REGIME_D"]["mean_rank_ic"], 4),
                num(st["corr_with_yhat"]["abs_mean_rho"], 3),
            ))
        lines += md_table(
            ("探针", "原始残差 IC", "残差 RankIC", "ICIR", "t-stat", "早期 RankIC", "近期 RankIC", "符号一致",
             "最惨日 BL IC", "最惨日 REGIME_D IC", "\\|ρ\\| 预测"),
            rows,
        )
        lines.append("")

    lines += ["## 3. Phase 31B 架构决策矩阵（按 BL_28_R1 残差全期 \\|ICIR\\| 排序）", ""]
    rows = []
    for i, g in enumerate(data["decision_matrix"]):
        rows.append((str(i + 1), g["label"], f"`{g['best_probe']}`", num(g["best_abs_icir"], 3), num(g["best_full_rank_ic"], 4),
                     num(g["best_early_rank_ic"], 4), num(g["best_recent_rank_ic"], 4), pct(g["sign_consistency_rate"], 0),
                     num(g["best_worst_bl_ic"], 4), num(g["best_worst_regd_ic"], 4), num(g["best_abs_rho_yhat"], 3)))
    lines += md_table(
        ("排位", "缺口族", "最强探针", "最强 \\|ICIR\\|", "全期 RankIC", "早期 RankIC", "近期 RankIC", "符号一致率",
         "最惨日 BL IC", "最惨日 REGIME_D IC", "\\|ρ\\| 预测"),
        rows,
    )
    top = data["decision_matrix"][0]
    lines += ["", f"- 机械结论：现役模型遗漏最大的真信息在 **{top['label']}**（最强探针 `{top['best_probe']}`，"
                f"BL_28_R1 残差全期 |ICIR| {num(top['best_abs_icir'], 3)}）；决策矩阵的完整族内明细见 `residuals.json`。", ""]
    if data.get("extra_runs"):
        lines += ["## 4. 补扫（--extra-run，只读预测）", ""]
        rows = []
        for run_id, block in data["extra_runs"].items():
            for name in rs.PROBE_ORDER:
                st = block.get(name)
                if st:
                    rows.append((f"`{run_id}`", f"`{name}`", num(st["mean_rank_ic"], 4), num(st["icir"], 3), num(st.get("t_stat"), 2)))
        if rows:
            lines += md_table(("运行", "探针", "Residual RankIC", "ICIR", "t-stat"), rows)
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def run_attrib(outputs_root: Path, reports_dir: Path, extra_runs: list[str], *, console=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev_start, dev_end = at.DEV_START, at.DEV_END
    dense_start = datetime(2020, 1, 1, tzinfo=UTC)
    dense = at.read_dense(outputs_root / PANEL_FILES["panel"], dense_start, dev_end)
    console(f"[attrib] dense {dense.n_symbols} 合约 × {dense.n_hours} 小时（{time.perf_counter() - t0:.1f}s）")
    pools = at.build_monthly_pools(dense, dev_start, datetime(2026, 5, 31, tzinfo=UTC))
    console(f"[attrib] 月度 Top-20 币池 {len(pools.pools)} 个月（{time.perf_counter() - t0:.1f}s）")

    # ---- 解剖 A ----
    anatomy_a = at.anatomy_a(dense, pools, outputs_root, dev_start, dev_end)
    console(f"[attrib] 解剖 A 完成（{time.perf_counter() - t0:.1f}s）")
    # ---- 解剖 B：g1 的 4 个目标重建权重 + 特征表 ----
    rows = at.read_predictions(outputs_root, "BL_28_R1", "g1").select(["timestamp", "symbol"])
    weights_by_run: dict[str, dict[str, dict[str, float]]] = {}
    for rk in B_TARGETS:
        fills = at.read_fills(outputs_root, rk, "g1", dev_start, dev_end)
        rec = at.reconstruct(dense, fills, rk, "g1", dev_start, dev_end, pools, tier_attribution=False)
        weights_by_run[rk] = rec.weights_by_day()
    hr = np.array([dense.hour_index(t) for t in rows["timestamp"].to_list()], dtype=np.int64)
    sr = np.array([dense.index_of(s) for s in rows["symbol"].to_list()], dtype=np.int64)
    tab, _ = at.table_features(dense, sr, hr)
    anatomy_b = at.anatomy_b(dense, outputs_root, dev_start, dev_end, tab=tab, rows=rows, weights_by_run=weights_by_run)
    console(f"[attrib] 解剖 B 完成（{time.perf_counter() - t0:.1f}s）")

    meta = {
        "dev_start": dev_start.isoformat(), "dev_end": dev_end.isoformat(), "n_days": at.N_DEV_DAYS, "base_tag": "0.0800%",
        "reports_dir": reports_dir.as_posix(), "sealed_from": "2026-06-01T00:00:00+00:00",
        "run_specs": {k: v["run_id"] for k, v in at.RUN_SPECS.items()},
    }
    attrib_data = {"meta": meta, "anatomy_a": anatomy_a, "anatomy_b": anatomy_b}
    reports_dir.mkdir(parents=True, exist_ok=True)
    at.write_json(reports_dir / "attrib.json", attrib_data)
    (reports_dir / "attrib.md").write_text(render_attrib(at.jsonable(attrib_data)), encoding="utf-8", newline="\n")
    console(f"[attrib] 写 attrib.json / attrib.md（{time.perf_counter() - t0:.1f}s）")

    # ---- 解剖 C ----
    aux = at.read_aux_grid(outputs_root / PANEL_FILES["aux"], dense)
    market_frame = pl.read_parquet(outputs_root / PANEL_FILES["market"])
    at.assert_dev_sealed(market_frame, "market_1h")
    hours_m = market_frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64).alias("h")).to_series().to_numpy()
    dvol = np.full(dense.n_hours, np.nan)
    vals = market_frame["btc_dvol_chg_24h"].to_numpy().astype(np.float64)
    keep = (hours_m >= 0) & (hours_m < dense.n_hours)
    dvol[hours_m[keep].astype(int)] = vals[keep]
    market = {"btc_dvol_chg_24h": dvol}
    res = rs.scan_residuals(outputs_root, dense, aux, market)
    console(f"[residuals] 16 探针扫描完成（{time.perf_counter() - t0:.1f}s）")
    residuals_data: dict[str, Any] = {
        "meta": {**meta, "n_rows": int(res["n_rows"]), "n_days": int(res["n_days"])},
        "targets": res["targets"], "worst_days": res["worst_days"], "decision_matrix": res["decision_matrix"], "note": res["note"],
    }

    # ---- 补扫 --extra-run（只读预测：残差对 16 探针的 RankIC / ICIR） ----
    extra: dict[str, Any] = {}
    if extra_runs:
        base = rs._load_daily_rows(outputs_root, "BL_28_R1", "g1")
        y_true = base["y_true"].to_numpy().astype(np.float64)
        day_col = [t.date().isoformat() for t in base["timestamp"].to_list()]
        blocks = []
        a = 0
        for i in range(1, base.height + 1):
            if i == base.height or day_col[i] != day_col[a]:
                blocks.append((a, i))
                a = i
        block_days = [day_col[a] for a, _ in blocks]
        hour_idx = np.array([dense.hour_index(t) for t in base["timestamp"].to_list()], dtype=np.int64)
        sym_idx = np.array([dense.index_of(s) for s in base["symbol"].to_list()], dtype=np.int64)
        probes = rs.build_probes(dense, aux, sym_idx, hour_idx, market)
        for run_id in extra_runs:
            g = "g1"  # 只扫基准集成组 g1（补扫的成本在重建与探针，g2/g3 的残差结构相近）
            pfile = outputs_root / run_id / f"predictions_{g}.parquet"
            if not pfile.exists():
                console(f"[residuals] --extra-run {run_id} 缺 {pfile.name}，跳过")
                continue
            fr = pl.read_parquet(pfile)
            at.assert_dev_sealed(fr, pfile.name)
            fr = fr.filter(pl.col("timestamp").dt.hour() == 0).sort(["timestamp", "symbol"])
            if fr.height != base.height or not (fr["timestamp"].to_list() == base["timestamp"].to_list() and fr["symbol"].to_list() == base["symbol"].to_list()):
                console(f"[residuals] --extra-run {run_id}/{g} 预测行与基准不可对齐，跳过")
                continue
            e_z, _, _ = rs.standardized_residuals(y_true, fr["y_hat"].to_numpy().astype(np.float64), fr["fold"].to_numpy().astype(np.int64), blocks)
            block_out: dict[str, Any] = {}
            for name in rs.PROBE_ORDER:
                ic_daily = rs.cs_spearman_daily(probes[name], e_z, blocks)
                summ = rs.ic_summary(ic_daily, block_days)
                block_out[name] = {"mean_rank_ic": summ["full"]["mean_rank_ic"], "icir": summ["full"]["icir"], "t_stat": summ["full"]["t_stat"],
                                   "early": summ["early"]["mean_rank_ic"], "recent": summ["recent"]["mean_rank_ic"]}
            extra[f"{run_id}/{g}"] = block_out
    residuals_data["extra_runs"] = extra
    at.write_json(reports_dir / "residuals.json", residuals_data)
    (reports_dir / "residuals.md").write_text(render_residuals(at.jsonable(residuals_data)), encoding="utf-8", newline="\n")
    console(f"[residuals] 写 residuals.json / residuals.md（{time.perf_counter() - t0:.1f}s）")
    return attrib_data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段 31A Track 1：AI 收益来源归因 + 16 探针残差审计（纯 CPU，只读）")
    parser.add_argument("--outputs-root", required=True, help="既有本地输出根目录（只读：面板、p23_* / p28_* 预测与账本）")
    parser.add_argument("--reports-dir", default=str(_ROOT / DEFAULT_REPORTS), help="报告目录（缺省 reports/alpha_lab/phase31a_scout）")
    parser.add_argument("--extra-run", action="append", default=[], help="额外补扫的运行名（可多次；只读 outputs/<run_id>/predictions_g*.parquet）")
    args = parser.parse_args(argv)
    outputs_root = Path(args.outputs_root)
    reports_dir = Path(args.reports_dir)
    run_attrib(outputs_root, reports_dir, list(args.extra_run), console=lambda s: print(s, flush=True))
    print(f"完成：{reports_dir.as_posix()}/attrib.{{json,md}}、residuals.{{json,md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
