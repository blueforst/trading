#!/usr/bin/env python
"""阶段十四-G2 法医诊断（docs/PHASE14_G2_SPEC.md 2.1；任务书 Step 1）。

只读本地已落盘的明细（``outputs/p13a_base`` / ``outputs/p13a_f1_pool_guard`` / ``outputs/p13a_f3_rank_blend`` /
``outputs/p12b_blind_b_a3``）与入库汇总，**不重训、不调参、不改任何交易**，生成
``reports/indep_ai/phase14_g2_diag/diagnostic.md`` 与 ``diagnostic.json``：

1. **基线分歧追踪**：对齐 ``P13_BASE`` 与盲测窗 ``B_A3`` 在 2022-01-01 ~ 2022-10-31 的预测、成交与账本，定位首次差异与来源
   （切折 / 训练窗口差异 vs 工程实现差异），并核对账本恒等式误差 ≤ 1e-10、同一份输入的完整重放逐小时复现；
2. **预测时钟漏斗**：``P13_BASE`` / ``P13_F1`` / ``P13_F3`` 在全期（21 折）与近期（后 10 折，2023-12 ~ 2026-05）的全部 4H 截面、
   仅 UTC 00 可交易截面（RankIC、Top 20% 减 Bottom 20% 未来 24H 含资金费收益差）、实际触发开仓 / 反手的标的（方向 × 未来 24H
   毛收益与扣 0.08% 双边费后的净收益）；
3. **信号幅度分桶**：按去均值预测绝对值分 5 桶（<10 / 10–20 / 20–40 / 40–80 / >80 bps），逐桶统计多 / 空 / 开仓 / 反手 / 持有 /
   空仓样本数与未来 24H 实际含资金费收益；并列空仓小时占比、整折低于门槛的测试窗与早停折（``best_epoch <= 10``）；
4. **费用与尾部瀑布**：拆解价格毛损益、资金费净收支、手续费总额、波动率缩放影响（只读反事实重放：同一份预测下关闭组合波动
   缩放）与缺线强平退出，单列 519 / LUNA / FTX 与各时代最差 3 个自然月。

全部数字来自本地明细与入库汇总；任何一项本地明细缺失时在报告与 JSON 里如实标注（记 null 或 ``-``），不反推伪造。

用法：
    uv run python scripts/diagnose_phase14_g2.py
    uv run python scripts/diagnose_phase14_g2.py --root <仓库根目录>   # 测试时指向临时目录
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT, UTC  # noqa: E402
from src.data.panel_builder import read_panel  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import report as rp  # noqa: E402
from src.judge import metrics as mt  # noqa: E402

OUT_DIR = "reports/indep_ai/phase14_g2_diag"
RUNS: tuple[tuple[str, str], ...] = (("P13_BASE", "p13a_base"), ("P13_F1", "p13a_f1_pool_guard"), ("P13_F3", "p13a_f3_rank_blend"))
BASE_CODE, BASE_RUN, BLIND_CODE, BLIND_RUN = "P13_BASE", "p13a_base", "B_A3", "p12b_blind_b_a3"
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")
DIV_WINDOW = ("2022-01-01 00:00:00", "2022-10-31 23:00:00")
RECENT_FOLDS = (11, 20)  # 后 10 折：2023-12 ~ 2026-05
BUCKET_EDGES: tuple[float, ...] = (0.0010, 0.0020, 0.0040, 0.0080)
BUCKET_LABELS: tuple[str, ...] = ("< 10 bps", "10 ~ 20 bps", "20 ~ 40 bps", "40 ~ 80 bps", "> 80 bps")
CRASHES: tuple[tuple[str, str, str], ...] = (("519", "2021-05-12", "2021-05-25"), ("LUNA", "2022-05-07", "2022-05-18"), ("FTX", "2022-11-06", "2022-11-16"))
ERAS: tuple[tuple[str, str, str], ...] = (
    ("2021-03 ~ 2022-11（牛转熊 + 519 / LUNA / FTX）", "2021-03-01", "2022-11-30"),
    ("2022-12 ~ 2023-11（低波动震荡筑底）", "2022-12-01", "2023-11-30"),
    ("2023-12 ~ 2026-05（近期多轮切换周期）", "2023-12-01", "2026-05-31"),
)
EARLY_STOP_ROUNDS = 10
ENTRY_THRESH = 0.0020
FEE_TWO_WAY = 2.0 * 0.0008  # 0.08% 双边
DECISION_HOUR = 0


# --------------------------------------------------------------------------------------
# 通用：读取、对齐、格式化
# --------------------------------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_config(root: Path, run_id: str) -> dict[str, Any]:
    path = root / "reports" / "indep_ai" / run_id / "config_snapshot.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["config"]


def _read_predictions(root: Path, run_id: str, group: str) -> pl.DataFrame:
    path = root / "outputs" / run_id / f"predictions_{group}.parquet"
    if not path.exists():
        return pl.DataFrame()
    frame = pl.read_parquet(path)
    return frame.with_columns(
        (pl.col("timestamp").dt.hour() == DECISION_HOUR).alias("tradable"),
        pl.col("y_hat").cast(pl.Float64), pl.col("y_true").cast(pl.Float64), pl.col("fold").cast(pl.Int32),
    )


def _read_fills(root: Path, run_id: str, group: str) -> pl.DataFrame:
    path = root / "outputs" / run_id / f"fills_base_{group}.csv"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_csv(path, schema_overrides={"time": pl.Datetime("ms", "UTC"), "symbol": pl.String})


def _read_ledger(root: Path, run_id: str, group: str) -> pl.DataFrame:
    path = root / "outputs" / run_id / f"ledger_base_{group}.csv"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_csv(path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _stats(values: list[Any]) -> dict[str, Any]:
    numbers = [float(v) for v in values if _finite(v) is not None]
    if not numbers:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(numbers)), "min": float(min(numbers)), "max": float(max(numbers))}


def _pct(value: Any, digits: int = 2) -> str:
    return "-" if _finite(value) is None else f"{float(value):.{digits}%}"


def _num(value: Any, digits: int = 3) -> str:
    return "-" if _finite(value) is None else f"{float(value):.{digits}f}"


def _span(stats: dict[str, Any], render) -> str:
    if not stats or _finite(stats.get("median")) is None:
        return "-"
    return f"{render(stats['median'])} [{render(stats['min'])}, {render(stats['max'])}]"


def _dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _folds_map(summary: dict[str, Any]) -> dict[int, tuple[datetime, datetime]]:
    return {int(row["fold_id"]): (_dt(str(row["test_start"])), _dt(str(row["test_end"]))) for row in summary["folds"]}


class _World:
    """诊断用的一次性数据世界（面板 → 稠密数组 → 币池 → 样本表 → 切分；与正式运行同一套构造，只读）。"""

    def __init__(self, root: Path, run_id: str) -> None:
        self.root, self.run_id = root, run_id
        self.summary = _read_json(root / "reports" / "indep_ai" / run_id / "summary.json")
        self.params = ai.load_params(_read_config(root, run_id), run_id=run_id)
        self.world = ai.build_world(self.params, smoke=False)
        self.table = self.world.table
        tests = [ai.split_indices(self.table, self.world.codes, k)[2] for k in range(len(self.world.folds))]
        self.rows = np.concatenate(tests)
        self.fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
        self.dense, self.pools = self.world.dense, self.world.universe.pools
        self.aux = self.world.aux

    def key_frame(self) -> pl.DataFrame:
        table = self.table
        stamps = pl.Series([table.start + timedelta(hours=int(h)) for h in table.hour_idx[self.rows]], dtype=pl.Datetime("ms", "UTC"))
        return pl.DataFrame(
            {"timestamp": stamps, "symbol": [table.symbols[j] for j in table.symbol_idx[self.rows]], "fold": self.fold_ids},
        )

    def aligned(self, group: str) -> pl.DataFrame:
        """本地样本外预测按当前样本表主键 (折号, 时点, 合约) 对齐：timestamp, symbol, fold, y_hat, y_true, sigma_day, tradable。"""
        frame = pl.read_parquet(self.root / "outputs" / self.run_id / f"predictions_{group}.parquet")
        joined = self.key_frame().join(frame.select("timestamp", "symbol", "fold", "y_hat", "sigma_day"), on=["timestamp", "symbol", "fold"], how="left")
        if joined["y_hat"].null_count():
            raise ValueError(f"{self.run_id}/{group} 的本地预测有 {joined['y_hat'].null_count():,} 行在当前样本表里对不上主键")
        return joined.with_columns(
            pl.Series("y_true", self.table.y[self.rows]), pl.Series("sigma_day_true", self.table.sigma_day[self.rows]),
            (pl.col("timestamp").dt.hour() == DECISION_HOUR).alias("tradable"),
        )


def _world(root: Path, run_id: str, cache: dict[str, _World]) -> _World:
    if run_id not in cache:
        cache[run_id] = _World(root, run_id)
    return cache[run_id]


def _flat_cfg(d: dict[str, Any], p: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        kk = f"{p}.{k}" if p else k
        if isinstance(v, dict):
            out.update(_flat_cfg(v, kk))
        else:
            out[kk] = v
    return out


# --------------------------------------------------------------------------------------
# 1. 基线分歧追踪（P13_BASE vs B_A3，2022-01-01 ~ 2022-10-31）
# --------------------------------------------------------------------------------------
def diagnose_divergence(root: Path, base: _World, blind: _World, *, check_panel: bool = True) -> dict[str, Any]:
    """对齐两场在 2022-01-01 ~ 2022-10-31 的预测、账本与折边界：首日分歧、来源、账本恒等式误差、重放自检与面板核对。"""
    lo, hi = _dt(DIV_WINDOW[0]), _dt(DIV_WINDOW[1])
    pred_stats: dict[str, Any] = {}
    ledger_stats: dict[str, Any] = {}
    for group in GROUPS:
        left = base.aligned(group).filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") <= hi))
        right = blind.aligned(group).filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") <= hi))
        joined = left.join(right.select("timestamp", "symbol", "y_hat"), on=["timestamp", "symbol"], suffix="_b", how="inner")
        joined = joined.with_columns((pl.col("y_hat") - pl.col("y_hat_b")).abs().alias("abs_diff"))
        first = joined.filter(pl.col("abs_diff") > 0).sort("timestamp")
        daily = joined.group_by(pl.col("timestamp").dt.date().alias("day")).agg(pl.col("abs_diff").mean().alias("m"))
        pred_stats[group] = {
            "n_common": int(joined.height), "n_rows_diff": int(first.height),
            "max_abs_diff": _finite(joined["abs_diff"].max()) if joined.height else None,
            "mean_abs_diff": _finite(joined["abs_diff"].mean()) if joined.height else None,
            "first_diff_timestamp": first["timestamp"][0].isoformat() if first.height else None,
            "n_dates_with_diff": int(daily.filter(pl.col("m") > 0).height), "n_dates": int(daily.height),
        }
        led_a, led_b = _read_ledger(root, BASE_RUN, group), _read_ledger(root, BLIND_RUN, group)
        wa = led_a.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") <= hi))
        wb = led_b.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") <= hi))
        merged = wa.join(wb, on="timestamp", suffix="_b", how="inner").sort("timestamp")
        merged = merged.with_columns(
            (pl.col("equity") - pl.col("equity_b")).abs().alias("de"),
            (pl.col("gross_notional") - pl.col("gross_notional_b")).abs().alias("dg"),
        )
        first_led = merged.filter((pl.col("de") > 0) | (pl.col("dg") > 0))
        base_eq0 = float(wa["equity"][0]) if wa.height else None
        blind_eq0 = float(wb["equity"][0]) if wb.height else None
        ledger_stats[group] = {
            "n_common_hours": int(merged.height),
            "first_diff_timestamp": first_led["timestamp"][0].isoformat() if first_led.height else None,
            "first_equity_diff": _finite(first_led["de"][0]) if first_led.height else None,
            "first_gross_diff": _finite(first_led["dg"][0]) if first_led.height else None,
            "max_abs_equity_diff": _finite(merged["de"].max()) if merged.height else None,
            # 与阶段十三-A 汇报同口径的窗收益：入库汇总的日收益序列在 2022-01-01 ~ 2022-10-31 上复利（+3.21% vs -5.36% 就是它）
            "window_return_base": _summary_window_return(base.summary, group, DIV_WINDOW[0][:10], DIV_WINDOW[1][:10]),
            "window_return_blind": _summary_window_return(blind.summary, group, DIV_WINDOW[0][:10], DIV_WINDOW[1][:10]),
            # 账本首行（2022-01-01 00:00，含当天第一小时）到窗末的权益比，只用于说明账本差异从第一天第一小时就出现
            "ledger_return_base": (float(wa["equity"][-1]) / base_eq0 - 1.0) if wa.height and base_eq0 else None,
            "ledger_return_blind": (float(wb["equity"][-1]) / blind_eq0 - 1.0) if wb.height and blind_eq0 else None,
        }
    identity: dict[str, float] = {}
    for code, world in ((BASE_CODE, base), (BLIND_CODE, blind)):
        errs = [abs(float(level.get("identity_error") or 0.0)) for run in world.summary["runs"].values() for level in run["levels"].values()]
        identity[code] = max(errs) if errs else 0.0
    folds_a = [(int(f["fold_id"]), str(f["test_start"])[:10], str(f["test_end"])[:10]) for f in base.summary["folds"]]
    folds_b = [(int(f["fold_id"]), str(f["test_start"])[:10], str(f["test_end"])[:10]) for f in blind.summary["folds"]]
    fold_pairs = [
        {"base_fold": ka, "base_test": [sa, ea], "blind_fold": kb, "blind_test": [sb, eb], "overlap": [max(sa, sb), min(ea, eb)]}
        for ka, sa, ea in folds_a for kb, sb, eb in folds_b if max(sa, sb) <= min(ea, eb) and max(sa, sb) <= DIV_WINDOW[1][:10]
    ]
    fa, fb = _flat_cfg(_read_config(root, BASE_RUN)), _flat_cfg(_read_config(root, BLIND_RUN))
    config_diffs = {key: {"p13_base": fa.get(key), "b_a3": fb.get(key)} for key in sorted(set(fa) | set(fb)) if fa.get(key) != fb.get(key)}
    replay = _replay_check(root, base)
    panel_check = _panel_check() if check_panel else {"available": False, "note": "跳过（测试）"}
    return {
        "window": [DIV_WINDOW[0][:10], DIV_WINDOW[1][:10]],
        "predictions": pred_stats, "ledgers": ledger_stats, "identity_error": identity,
        "fold_pairs": fold_pairs, "config_differences": config_diffs, "replay": replay, "panel_check": panel_check,
        "source": ("切折 / 训练窗口差异（不是工程实现差异）：两场配置只差数据面板路径、data.end、folds.n_folds / oos_start / oos_end、"
                   "data.sealed_from 与 run.name；同一份开发面板的 2022 部分逐列逐位相同；本地样本外预测从 2022-01-01 00:00 起就不同——"
                   "B_A3 从 2021-02 起按 8 折切分（每折 3 个月），P13_BASE 从 2021-03 起按 21 折切分，同一日期落在不同折、用不同的训练段重训"),
    }


def _summary_window_return(summary: dict[str, Any], group: str, start_day: str, end_day: str) -> float | None:
    """入库汇总里某一集成组在 ``[start_day, end_day]`` 日期闭区间上的日收益复利（与报告口径一致）。"""
    level = summary["runs"][group]["levels"]["0.0800%"]
    days, rets = level.get("daily_dates") or [], level.get("daily_returns") or []
    picked = [float(r) for d, r in zip(days, rets, strict=True) if start_day <= d <= end_day]
    if not picked:
        return None
    return float(np.prod(np.asarray(picked, dtype=float) + 1.0) - 1.0)


def _replay_check(root: Path, base: _World) -> dict[str, Any]:
    """同一份输入的完整重放自检：P13_BASE 的本地预测按当前样本表主键对齐后重放基准档，与本地账本逐小时比较权益。"""
    pred_path = root / "outputs" / BASE_RUN / "predictions_g1.parquet"
    ledger_path = root / "outputs" / BASE_RUN / "ledger_base_g1.csv"
    if not (pred_path.exists() and ledger_path.exists()):
        return {"available": False, "note": f"缺少本地明细 {pred_path.as_posix()} 或 {ledger_path.as_posix()}"}
    joined = base.aligned("g1")
    params = base.params
    preds = bt.Predictions(base.table.hour_idx[base.rows], base.table.symbol_idx[base.rows], joined["y_hat"].to_numpy().astype(np.float64),
                           joined["sigma_day"].to_numpy().astype(np.float64))
    cost = params.cost.levels["0.0800%"]
    result = bt.run_backtest(base.dense, base.pools, preds, params.rules, cost, start=base.world.oos_start, end=base.world.oos_end, aux=base.aux)
    stored = pl.read_csv(ledger_path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
    same_rows = result.ledger.height == stored.height
    max_diff = float(np.abs(result.ledger["equity"].to_numpy() - stored["equity"].to_numpy()).max()) if same_rows else None
    return {
        "available": True, "n_rows": int(joined.height), "ledger_rows": int(result.ledger.height), "stored_rows": int(stored.height),
        "identical": bool(same_rows and max_diff == 0.0), "max_abs_equity_diff": max_diff, "identity_error": float(result.identity_error),
        "note": "同一台机器上用同一份本地预测按样本表主键对齐后完整重放基准档，与已落盘账本逐小时比较权益（必须恰好 0 偏差）",
    }


def _panel_check() -> dict[str, Any]:
    """两份本地面板在 2022-01-01 ~ 2022-10-31 上的共同合约逐列比较（确认面板不是分歧来源）。"""
    lo, hi = _dt(DIV_WINDOW[0]), _dt(DIV_WINDOW[1])
    cols = ["open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "mark_close", "funding_rate"]
    try:
        a = read_panel(REPO_ROOT / "outputs" / "p13a_dev_panels" / "panel", start=lo, end=hi, columns=["timestamp", "symbol", *cols])
        b = read_panel(REPO_ROOT / "outputs" / "data_ext_panels_2020_2026" / "panel", start=lo, end=hi, columns=["timestamp", "symbol", *cols])
    except Exception as error:  # noqa: BLE001 - 面板不在（如测试用的临时根目录）如实标注
        return {"available": False, "note": f"面板不在或读不出：{error}"}
    same_keys = a.height == b.height and (a["timestamp"].equals(b["timestamp"]) and a["symbol"].equals(b["symbol"]))
    diffs: dict[str, Any] = {}
    if same_keys:
        for col in cols:
            x, y = a[col].to_numpy(), b[col].to_numpy()
            if a[col].dtype.is_float():
                both = np.isfinite(x) & np.isfinite(y)
                unequal = int((x[both] != y[both]).sum()) + int((np.isfinite(x) != np.isfinite(y)).sum())
            else:
                unequal = int((x != y).sum())
            diffs[col] = unequal
    return {
        "available": True, "rows": int(a.height), "rows_ext": int(b.height), "same_keys": bool(same_keys), "unequal_cells": diffs,
        "identical": bool(same_keys and all(v == 0 for v in diffs.values())),
        "summary": (f"{a.height:,} 行 × {len(cols)} 列逐位相同" if same_keys and all(v == 0 for v in diffs.values())
                    else f"不一致：keys={same_keys}，{ {k: v for k, v in diffs.items() if v} }"),
    }


# --------------------------------------------------------------------------------------
# 2. 预测时钟漏斗
# --------------------------------------------------------------------------------------
def _rank_ic(frame: pl.DataFrame) -> float | None:
    if frame.height < 4:
        return None
    ic = mt.rank_ic_table(frame.select(pl.col("timestamp"), pl.col("y_hat").alias("score"), pl.col("y_true").alias("fwd_ret")))
    values = ic["rank_ic"].drop_nulls()
    return float(values.mean()) if values.len() else None


def quantile_spread(frame: pl.DataFrame, n_groups: int = 5) -> float | None:
    """逐截面按预测升序分 ``n_groups`` 组：Top 组减 Bottom 组的未来 24H 含资金费收益均值（跨截面平均）。"""
    if frame.height < n_groups * 2:
        return None
    ranked = frame.with_columns(
        _rank=pl.col("y_hat").rank(method="average").over("timestamp"), _n=pl.col("y_hat").count().over("timestamp")
    ).with_columns(group=((pl.lit(n_groups, dtype=pl.Float64) * pl.col("_rank") / pl.col("_n")).ceil().cast(pl.Int32).clip(1, n_groups)))
    top = ranked.filter(pl.col("group") == n_groups).group_by("timestamp").agg(pl.col("y_true").mean().alias("top"))
    bottom = ranked.filter(pl.col("group") == 1).group_by("timestamp").agg(pl.col("y_true").mean().alias("bottom"))
    joined = top.join(bottom, on="timestamp", how="inner")
    return float((joined["top"] - joined["bottom"]).mean()) if joined.height else None


def prediction_funnel(root: Path, worlds: dict[str, _World]) -> dict[str, Any]:
    """三层漏斗：全部 4H 截面 → UTC 00 可交易截面 → 实际触发开仓 / 反手的标的（基准档成交明细，含方向与费用后收益）。

    三个集成组各自计算；顶层字段给跨组中位数与 [min, max]（连续量）或合计（笔数），逐组明细留在 ``groups``。"""
    out: dict[str, Any] = {"runs": {}}
    for code, run_id in RUNS:
        world = worlds[run_id]
        folds = _folds_map(world.summary)
        recent = [k for k in folds if RECENT_FOLDS[0] <= k <= RECENT_FOLDS[1]]
        per_group: dict[str, Any] = {}
        for group in GROUPS:
            frame = world.aligned(group)
            fills = _read_fills(root, run_id, group)
            if fills.height:
                entries = fills.filter(pl.col("kind").is_in(["open", "reverse"])).with_columns(
                    pl.col("time").dt.date().cast(pl.Datetime("ms", "UTC")).alias("timestamp"),
                    pl.when(pl.col("qty_delta") < 0).then(-1).otherwise(1).alias("direction"),
                    pl.col("kind").alias("action"),
                )
            else:
                entries = pl.DataFrame()
            per_window: dict[str, Any] = {}
            for label, fold_ids in (("full", sorted(folds)), ("recent", sorted(recent))):
                part = frame.filter(pl.col("fold").is_in(fold_ids) & pl.col("y_hat").is_finite() & pl.col("y_true").is_finite())
                tradable = part.filter(pl.col("tradable"))
                entry: dict[str, Any] = {
                    "n_rows": int(part.height), "n_cross_sections": int(part["timestamp"].n_unique()),
                    "rank_ic": _rank_ic(part), "top_bottom_spread": quantile_spread(part),
                    "tradable_rows": int(tradable.height), "tradable_cross_sections": int(tradable["timestamp"].n_unique()),
                    "tradable_rank_ic": _rank_ic(tradable), "tradable_top_bottom_spread": quantile_spread(tradable),
                }
                if entries.height:
                    lo_f = min(folds[k][0] for k in fold_ids)
                    hi_f = max(folds[k][1] for k in fold_ids)
                    triggered = entries.filter((pl.col("timestamp") >= lo_f) & (pl.col("timestamp") <= hi_f))
                    hit = triggered.join(part.select("timestamp", "symbol", "y_true", "y_hat"), on=["timestamp", "symbol"], how="left")
                    hit = hit.filter(pl.col("y_true").is_not_null() & pl.col("y_true").is_finite())
                    gross = (hit["direction"].cast(pl.Float64) * hit["y_true"]).to_numpy().astype(float)
                    net = gross - FEE_TWO_WAY
                    entry.update(
                        n_entries=int(hit.height), n_open=int((hit["action"] == "open").sum()), n_reverse=int((hit["action"] == "reverse").sum()),
                        gross_mean=float(gross.mean()) if gross.size else None, gross_median=float(np.median(gross)) if gross.size else None,
                        net_mean=float(net.mean()) if net.size else None, net_median=float(np.median(net)) if net.size else None,
                        gross_win_rate=float((gross > 0).mean()) if gross.size else None, net_win_rate=float((net > 0).mean()) if net.size else None,
                        avg_abs_signal=float(hit["y_hat"].abs().mean()) if hit.height else None,
                    )
                else:
                    entry.update(n_entries=0, n_open=0, n_reverse=0, gross_mean=None, net_mean=None, gross_win_rate=None, net_win_rate=None)
                per_window[label] = entry
            per_group[group] = per_window
        summary: dict[str, Any] = {}
        for label in ("full", "recent"):
            fields = list(per_group["g1"][label].keys())
            block: dict[str, Any] = {}
            for field in fields:
                values = [per_group[g][label].get(field) for g in GROUPS]
                if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
                    block[field] = int(sum(values))
                else:
                    block[field] = _stats(values)
            summary[label] = block
        out["runs"][code] = {"full": summary["full"], "recent": summary["recent"], "groups": per_group}
    return out


# --------------------------------------------------------------------------------------
# 3. 信号幅度分桶
# --------------------------------------------------------------------------------------
def _bucket_bounds() -> list[tuple[str, float, float | None]]:
    edges: list[float | None] = [0.0, *BUCKET_EDGES, None]
    return [(label, edges[k], edges[k + 1]) for k, label in enumerate(BUCKET_LABELS)]  # type: ignore[return-value]


def _demeaned_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """逐个 UTC 00 决策时点做横截面去均值（与 ``trading.signal_mode: cs_demean`` 相同），返回 (timestamp, symbol, fold, demeaned, y_true, y_hat)。"""
    rows: list[tuple[Any, ...]] = []
    for part in frame.partition_by("timestamp", maintain_order=True):
        scores = bt.demean_scores(dict(zip(part["symbol"].to_list(), part["y_hat"].to_list(), strict=True)))
        if scores is None:
            continue
        for row in part.iter_rows(named=True):
            rows.append((row["timestamp"], row["symbol"], row["fold"], scores[row["symbol"]], row["y_true"], row["y_hat"]))
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "fold", "demeaned", "y_true", "y_hat"], orient="row")


def signal_buckets(root: Path, worlds: dict[str, _World], *, group: str = "g1") -> dict[str, Any]:
    """按去均值后的 |预测| 分 5 桶：多 / 空 / 开仓 / 反手 / 持有样本数与未来 24H 实际含资金费收益；空仓与早停。"""
    out: dict[str, Any] = {"group": group, "edges": list(BUCKET_EDGES), "labels": list(BUCKET_LABELS), "runs": {}}
    for code, run_id in RUNS:
        world = worlds[run_id]
        frame = world.aligned(group)
        traded = frame.filter(pl.col("tradable") & pl.col("y_hat").is_finite())
        scored = _demeaned_rows(traded)
        if scored.height == 0:
            out["runs"][code] = None
            continue
        scored = scored.with_columns(pl.col("demeaned").abs().alias("abs_score"), pl.col("y_true").is_finite().alias("has_fwd"))
        timestamps = sorted(scored["timestamp"].unique().to_list())
        symbols_by_ts = {ts: part["symbol"].to_list() for (ts,), part in scored.group_by("timestamp")}
        action_map = _actions_at_decisions(root, run_id, group, timestamps, symbols_by_ts)
        ledger = _read_ledger(root, run_id, group)
        buckets: list[dict[str, Any]] = []
        for label, low, high in _bucket_bounds():
            cond = pl.col("abs_score") >= low
            if high is not None:
                cond = cond & (pl.col("abs_score") < high)
            part = scored.filter(cond)
            valid = part.filter(pl.col("has_fwd"))
            actions = [action_map.get((r["timestamp"], r["symbol"]), "flat") for r in part.select("timestamp", "symbol").iter_rows(named=True)]
            long_mask = part["demeaned"] > 0
            buckets.append({
                "label": label, "low": low, "high": high, "n": int(part.height), "n_fwd": int(valid.height),
                "n_long": int(long_mask.sum()), "n_short": int((part["demeaned"] < 0).sum()),
                "n_open": int(sum(1 for a in actions if a == "open")), "n_reverse": int(sum(1 for a in actions if a == "reverse")),
                "n_hold": int(sum(1 for a in actions if a == "hold")), "n_flat": int(sum(1 for a in actions if a == "flat")),
                "fwd_mean": _finite(valid["y_true"].mean()) if valid.height else None,
                "fwd_median": _finite(valid["y_true"].median()) if valid.height else None,
                "fwd_long_mean": _finite(valid.filter(pl.col("demeaned") > 0)["y_true"].mean()) if valid.filter(pl.col("demeaned") > 0).height else None,
                "fwd_short_mean": _finite(valid.filter(pl.col("demeaned") < 0)["y_true"].mean()) if valid.filter(pl.col("demeaned") < 0).height else None,
            })
        # 整折低于门槛：某折里全部可交易时点的最大 |去均值预测| < entry_thresh
        below = []
        for (fold_id,), part in scored.group_by("fold"):
            if part["abs_score"].max() < ENTRY_THRESH:
                below.append(int(fold_id))
        # 早停折：全体成员 best_epoch 的最大值 <= EARLY_STOP_ROUNDS
        epochs: dict[int, int] = {}
        members = world.summary["runs"][group]["training"].get("members") or {"_": world.summary["runs"][group]["training"]["folds"]}
        for folds in members.values():
            for fold in folds:
                if fold.get("best_epoch") is not None:
                    epochs[int(fold["fold"])] = max(epochs.get(int(fold["fold"]), 0), int(fold["best_epoch"]))
        early = sorted(k for k, v in epochs.items() if v <= EARLY_STOP_ROUNDS)
        flat_share = float(((ledger["n_long"] == 0) & (ledger["n_short"] == 0)).mean()) if ledger.height else None
        folds = _folds_map(world.summary)
        lo_r, hi_r = folds[RECENT_FOLDS[0]][0], folds[RECENT_FOLDS[1]][1]
        recent_ledger = ledger.filter((pl.col("timestamp") >= lo_r) & (pl.col("timestamp") <= hi_r))
        recent_flat = float(((recent_ledger["n_long"] == 0) & (recent_ledger["n_short"] == 0)).mean()) if recent_ledger.height else None
        out["runs"][code] = {
            "n_tradable_samples": int(scored.height), "buckets": buckets,
            "flat_hour_share": flat_share, "recent_flat_hour_share": recent_flat,
            "below_entry_folds": sorted(below), "early_stop_folds": early, "best_epoch_by_fold": {str(k): v for k, v in sorted(epochs.items())},
        }
    return out


def _actions_at_decisions(root: Path, run_id: str, group: str, timestamps: list[datetime], symbols_by_ts: dict[Any, list[str]]) -> dict[tuple[Any, str], str]:
    """每个决策时点 (00:00 UTC) 上每个合约的状态机动作：open / reverse（当日成交明细）/ hold（决策后仍持仓）/ flat（空仓）。

    持仓状态由基准档成交明细按时间顺序累加 ``qty_delta`` 重建（决策时点的快照取该时刻及之前已发生的全部成交）。
    """
    fills = _read_fills(root, run_id, group)
    if fills.height == 0:
        return {}
    ordered = fills.sort("time").select("time", "symbol", "kind", "qty_delta").to_dicts()
    pointer, qty = 0, {}
    out: dict[tuple[Any, str], str] = {}
    same_time: dict[Any, dict[str, str]] = {}
    for row in ordered:
        stamp = row["time"].replace(hour=0, minute=0, second=0, microsecond=0)
        if row["kind"] in ("open", "reverse"):
            same_time.setdefault(stamp, {})[row["symbol"]] = row["kind"]
    for ts in timestamps:
        while pointer < len(ordered) and ordered[pointer]["time"] <= ts:
            item = ordered[pointer]
            qty[item["symbol"]] = qty.get(item["symbol"], 0.0) + float(item["qty_delta"])
            pointer += 1
        for symbol in symbols_by_ts.get(ts, ()):
            action = same_time.get(ts, {}).get(symbol)
            if action is None:
                action = "hold" if abs(qty.get(symbol, 0.0)) > 1e-15 else "flat"
            out[(ts, symbol)] = action
    return out


# --------------------------------------------------------------------------------------
# 4. 费用与尾部瀑布
# --------------------------------------------------------------------------------------
def _vol_scale_counterfactual(world: _World, group: str, frame: pl.DataFrame) -> dict[str, Any] | None:
    """基准档、同一份预测：关闭组合波动缩放（``portfolio_vol_target_ann = None``）重放一次，量出缩放对净损益 / 夏普的影响（只读）。"""
    rules = dataclasses.replace(world.params.rules, portfolio_vol_target_ann=None)
    preds = bt.Predictions(world.table.hour_idx[world.rows], world.table.symbol_idx[world.rows], frame["y_hat"].to_numpy().astype(np.float64),
                           frame["sigma_day"].to_numpy().astype(np.float64))
    cost = world.params.cost.levels["0.0800%"]
    result = bt.run_backtest(world.dense, world.pools, preds, rules, cost, start=world.world.oos_start, end=world.world.oos_end, aux=world.aux)
    flat = bt.evaluate(result, btc_ret=world.world.btc_ret, shock_top_quantile=world.params.shock_top_quantile, with_series=True)
    return {
        "pnl": flat["pnl"], "metrics": {key: flat["metrics"].get(key) for key in ("sharpe", "total_return", "ann_vol", "max_drawdown")},
        "daily_dates": flat["daily_dates"], "daily_returns": flat["daily_returns"],
    }


def fee_waterfall(root: Path, worlds: dict[str, _World], *, vol_counterfactual: bool = True) -> dict[str, Any]:
    """逐组瀑布（基准档）：价格损益 / 资金费 / 手续费 / 期末浮动、手续费按成交类型、缺线强平、波动率缩放反事实、
    519 / LUNA / FTX 与各时代最差 3 个自然月。每格给 3 个集成组的中位数 [min, max]。"""
    out: dict[str, Any] = {"runs": {}, "counterfactual_vol_scale": {}, "crashes": {}, "eras": {}}
    for code, run_id in RUNS:
        world = worlds[run_id]
        per_group: dict[str, Any] = {}
        for group in GROUPS:
            ledger = _read_ledger(root, run_id, group)
            fills = _read_fills(root, run_id, group)
            level = world.summary["runs"][group]["levels"]["0.0800%"]
            per_group[group] = {
                "pnl": level["pnl"], "counts": level.get("counts") or {}, "vol_scale": level.get("vol_scale") or {},
                "max_mtm_leverage": level.get("max_mtm_leverage"), "max_target_leverage": level.get("max_target_leverage"),
                "identity_error": level.get("identity_error"),
                "fees_by_kind": {row["kind"]: {"fees": float(row["fee"]), "n": int(row["n"])}
                                 for row in fills.group_by("kind").agg(pl.col("fee").sum().alias("fee"), pl.len().alias("n")).sort("kind").to_dicts()}
                if fills.height else {},
                "n_fills": int(fills.height) if fills.height else 0,
                "n_ledger_hours": int(ledger.height) if ledger.height else 0,
                "fee_drag_annual": None if level["pnl"].get("sum_fees") is None
                else float(level["pnl"]["sum_fees"]) / (int(world.summary["window"]["n_days"]) / 365.0),
            }
        out["runs"][code] = per_group
        if vol_counterfactual:
            rows = []
            for group in GROUPS:
                frame = world.aligned(group)
                cf = _vol_scale_counterfactual(world, group, frame)
                base_level = world.summary["runs"][group]["levels"]["0.0800%"]
                rows.append({
                    "group": group, "without": cf["pnl"], "metrics_without": cf["metrics"],
                    "net_with": base_level["pnl"].get("net"), "net_without": cf["pnl"].get("net"),
                    "delta_net": None if cf["pnl"].get("net") is None or base_level["pnl"].get("net") is None else float(cf["pnl"]["net"]) - float(base_level["pnl"]["net"]),
                    "sharpe_with": base_level["metrics"].get("sharpe"), "sharpe_without": cf["metrics"].get("sharpe"),
                    "vol_scale": base_level.get("vol_scale"),
                })
            out["counterfactual_vol_scale"][code] = rows
        # 崩盘切片与时代最差 3 月：逐组由入库汇总的日收益序列计算，再取中位数 [min, max]
        dates = world.summary["runs"]["g1"]["levels"]["0.0800%"]["daily_dates"]
        returns = {g: world.summary["runs"][g]["levels"]["0.0800%"]["daily_returns"] for g in GROUPS}
        crashes: dict[str, Any] = {}
        for name, start, end in CRASHES:
            idx = [k for k, d in enumerate(dates) if start <= d <= end]
            per = {}
            for g, values in returns.items():
                arr = np.asarray([values[k] for k in idx], dtype=float)
                nav = np.cumprod(np.concatenate(([1.0], 1.0 + arr)))
                per[g] = {
                    "total_return": float(nav[-1] - 1.0) if arr.size else None,
                    "max_drawdown": float(np.min(nav / np.maximum.accumulate(nav) - 1.0)) if arr.size else None,
                }
            crashes[name] = {"start": start, "end": end, "n_days": len(idx),
                             "total_return": _stats([per[g]["total_return"] for g in GROUPS]),
                             "max_drawdown": _stats([per[g]["max_drawdown"] for g in GROUPS]), "groups": per}
        out["crashes"][code] = crashes
        eras: dict[str, Any] = {}
        for name, start, end in ERAS:
            months = sorted({d[:7] for d in dates if start <= d <= end})
            per_month = []
            for month in months:
                idx = [k for k, d in enumerate(dates) if d[:7] == month and start <= d <= end]
                per_group = {}
                for g, values in returns.items():
                    arr = np.asarray([values[k] for k in idx], dtype=float)
                    per_group[g] = float(np.prod(1.0 + arr) - 1.0) if arr.size else None
                per_month.append({"month": month, "n_days": len(idx), "return": _stats([per_group[g] for g in GROUPS])})
            worst = sorted(per_month, key=lambda item: item["return"]["median"] if item["return"]["median"] is not None else 0.0)[:3]
            eras[name] = {"n_months": len(months), "worst_months": worst, "months": per_month}
        out["eras"][code] = eras
    return out


# --------------------------------------------------------------------------------------
# 报告渲染与入口
# --------------------------------------------------------------------------------------
def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Markdown 表格（所有单元格先转成字符串；缺失记 ``-``）。"""
    body = [["-" if cell is None else str(cell) for cell in row] for row in rows]
    return rp.md_table(header, body)


def render_markdown(data: dict[str, Any]) -> str:
    md_table = _table  # noqa: N806 - 局部别名，下文所有表格都经它把单元格转成字符串

    lines: list[str] = ["# 阶段十四-G2 · 法医诊断报告", ""]
    for item in data["header"]:
        lines.append(f"- {item}")
    lines.append("")

    div = data["divergence"]
    lines += ["## 1. 基线分歧追踪（P13_BASE vs B_A3，2022-01-01 ~ 2022-10-31）", ""]
    lines += [
        f"- 来源判定：{div['source']}。",
        "- 账本恒等式误差最大值：" + "、".join(f"{k} {v:.2e}" for k, v in div["identity_error"].items()) + "（阈值 ≤ 1e-10）。",
        "- 配置差异键：" + "、".join(f"`{k}`" for k in div["config_differences"]) + "。",
        f"- 同一份输入的重放自检：{div['replay'].get('note', '')}" + (
            f" → 逐小时权益最大偏差 {div['replay'].get('max_abs_equity_diff')!r}（{'通过' if div['replay'].get('identical') else '未通过'}）"
            if div["replay"].get("available") else f" → 不可用：{div['replay'].get('note')}"),
        f"- 面板核对：{div['panel_check'].get('summary', div['panel_check'].get('note'))}。",
        "",
    ]
    rows = [[g, p["n_common"], _num(p["max_abs_diff"], 5), _num(p["mean_abs_diff"], 5), p["first_diff_timestamp"] or "-",
             f"{p['n_dates_with_diff']} / {p['n_dates']}"] for g, p in div["predictions"].items()]
    lines += [md_table(["集成组", "共同预测行", "最大 abs(Δ预测)", "平均 abs(Δ预测)", "首个差异时点", "有差异的日期"], rows), ""]
    rows = [[g, l["n_common_hours"], l["first_diff_timestamp"] or "-", _num(l["first_equity_diff"], 5),
             _pct(l["window_return_base"]), _pct(l["window_return_blind"]), _num(l["max_abs_equity_diff"], 4)] for g, l in div["ledgers"].items()]
    lines += [md_table(["集成组", "共同小时", "首个账本差异", "首小时 abs(Δ权益)", "P13_BASE 窗收益", "B_A3 窗收益", "最大 abs(Δ权益)"], rows), ""]
    lines += ["（窗收益 = 入库汇总的日收益在 2022-01-01 ~ 2022-10-31 上复利，与阶段十三-A 汇报的 +3.21% vs -5.36% 同一口径；"
              "账本差异在 2022-01-01 00:00 的第一行就已出现。）", ""]
    lines += ["逐折对应（测试区间重叠的折对）：", ""]
    rows = [[str(p["base_fold"]), *p["base_test"], str(p["blind_fold"]), *p["blind_test"], *p["overlap"]] for p in div["fold_pairs"]]
    lines += [md_table(["P13_BASE 折", "起", "止", "B_A3 折", "起", "止", "重叠起", "重叠止"], rows), ""]

    fun = data["funnel"]
    lines += ["## 2. 预测时钟漏斗（0.08% 基准档；每格 3 个集成组的中位数 [min, max]，笔数为三组合计；全期 21 折 vs 近期后 10 折 2023-12 ~ 2026-05）", ""]
    lines += ["全部 4H 预测截面 = 样本表里的全部 4H 决策时点（每天 6 个）；UTC 00 可交易截面 = 主回测每日 00:00 的决策时点；"
              "实际触发 = 基准档成交明细的开仓 / 反手，方向 × 未来 24H 含资金费真实收益，净收益再扣 0.08% 双边费。", ""]
    def col(block: dict[str, Any], key: str, render) -> str:
        value = block.get(key)
        if isinstance(value, dict):
            return _span(value, render)
        if value is None:
            return "-"
        return render(value) if not isinstance(value, int) else str(value)

    rows = []
    for code in fun["runs"]:
        for label, name in (("full", "全期"), ("recent", "近期")):
            r = fun["runs"][code][label]
            rows.append([code, name, col(r, "n_rows", lambda v: _num(v, 0)), col(r, "n_cross_sections", lambda v: _num(v, 0)),
                         col(r, "rank_ic", lambda v: _num(v, 4)), col(r, "top_bottom_spread", lambda v: _pct(v)),
                         col(r, "tradable_rows", lambda v: _num(v, 0)), col(r, "tradable_rank_ic", lambda v: _num(v, 4)),
                         col(r, "tradable_top_bottom_spread", lambda v: _pct(v)), col(r, "n_entries", lambda v: _num(v, 0)),
                         col(r, "gross_mean", lambda v: _pct(v)), col(r, "net_mean", lambda v: _pct(v)),
                         col(r, "gross_win_rate", lambda v: _pct(v)), col(r, "net_win_rate", lambda v: _pct(v))])
    lines += [md_table(["实验", "窗口", "4H 行数", "4H 截面", "RankIC", "Top−Bottom", "00:00 行数", "RankIC（00:00）", "Top−Bottom（00:00）",
                        "触发笔数", "未来 24H 毛均值", "未来 24H 净均值", "毛胜率", "净胜率"], rows), ""]

    sb = data["buckets"]
    lines += ["## 3. 信号幅度分桶（去均值后 abs(预测)，UTC 00 可交易截面，g1）", ""]
    for code, block in sb["runs"].items():
        if block is None:
            lines += [f"### {code}：本地明细缺失", ""]
            continue
        lines += [f"### {code}（可交易样本 {block['n_tradable_samples']:,} 个）", ""]
        rows = [[b["label"], b["n"], b["n_long"], b["n_short"], b["n_open"], b["n_reverse"], b["n_hold"], b["n_flat"],
                 _pct(b.get("fwd_mean")), _pct(b.get("fwd_long_mean")), _pct(b.get("fwd_short_mean"))] for b in block["buckets"]]
        lines += [md_table(["桶", "样本数", "多", "空", "开仓", "反手", "持有", "空仓", "未来 24H 均值", "多头均值", "空头均值"], rows), ""]
        lines += [
            f"- 空仓小时占比（基准档账本）：{_pct(block['flat_hour_share'])}；近期后 10 折：{_pct(block['recent_flat_hour_share'])}；"
            f"整折去均值预测最大绝对值低于 {ENTRY_THRESH:.2%} 的测试窗：{block['below_entry_folds'] or '无'}；"
            f"早停折（全体成员 best_epoch ≤ {EARLY_STOP_ROUNDS}）：{block['early_stop_folds'] or '无'}。",
            "",
        ]
    lines += ["注：开仓 / 反手 = 当日 00:00 决策时点上成交明细里的 open / reverse；持有 = 决策后仍持仓且当日未新开 / 反手；空仓 = 其余。", ""]

    wf = data["waterfall"]
    lines += ["## 4. 费用与尾部瀑布（0.08% 基准档；每格 3 个集成组的中位数 [min, max]）", ""]
    rows = []
    for code, block in wf["runs"].items():
        def agg(field: str, block: dict[str, Any] = block) -> dict[str, Any]:
            return _stats([block[g]["pnl"].get(field) for g in GROUPS])
        rows.append([code, _span(agg("sum_price_pnl"), lambda v: _pct(v)), _span(agg("sum_funding"), lambda v: _pct(v)),
                     _span(agg("sum_fees"), lambda v: _pct(v)), _span(agg("unrealized_end"), lambda v: _pct(v)),
                     _span(agg("net"), lambda v: _pct(v)),
                     _span(_stats([block[g]["fee_drag_annual"] for g in GROUPS]), lambda v: _pct(v)),
                     _span(_stats([block[g]["counts"].get("n_stale_closes") for g in GROUPS]), lambda v: _num(v, 0)),
                     _span(_stats([block[g]["counts"].get("n_fills") for g in GROUPS]), lambda v: _num(v, 0)),
                     _span(_stats([block[g]["max_mtm_leverage"] for g in GROUPS]), lambda v: _num(v, 2))])
    lines += [md_table(["实验", "价格毛损益", "资金费净收支", "手续费", "期末浮动", "净损益", "手续费拖拽/年", "缺线强平", "成交笔数", "最大盯市杠杆"], rows), ""]
    if wf.get("counterfactual_vol_scale"):
        lines += ["### 波动率缩放影响（同一份预测关闭组合波动缩放的只读反事实重放）", ""]
        rows = []
        for code, items in wf["counterfactual_vol_scale"].items():
            for item in items:
                rows.append([code, item["group"], _pct(item["net_with"]), _pct(item["net_without"]), _pct(item["delta_net"]),
                             _num(item["sharpe_with"], 3), _num(item["sharpe_without"], 3),
                             _num(item["vol_scale"].get("min"), 2) if item["vol_scale"] else "-",
                             _num(item["vol_scale"].get("mean"), 2) if item["vol_scale"] else "-"])
        lines += [md_table(["实验", "集成组", "净损益（有缩放）", "净损益（无缩放）", "Δ（无 − 有）", "夏普（有）", "夏普（无）", "s_vol 最小", "s_vol 均值"], rows), ""]
    lines += ["### 三大历史崩盘切片（0.08% 基准档；切片日收益复利）", ""]
    rows = []
    for name, start, end in CRASHES:
        for code in wf["crashes"]:
            c = wf["crashes"][code][name]
            rows.append([name, start, end, code, c["n_days"], _span(c["total_return"], lambda v: _pct(v)), _span(c["max_drawdown"], lambda v: _pct(v))])
    lines += [md_table(["切片", "起", "止", "实验", "天数", "切片净收益", "切片日线 MDD"], rows), ""]
    lines += ["### 各时代最差 3 个自然月（0.08% 基准档）", ""]
    rows = []
    for name, _, _ in ERAS:
        for code in wf["eras"]:
            for item in wf["eras"][code][name]["worst_months"]:
                rows.append([name, code, item["month"], item["n_days"], _span(item["return"], lambda v: _pct(v))])
    lines += [md_table(["时代", "实验", "月份", "天数", "月收益"], rows), ""]
    if data.get("notes"):
        lines += ["## 5. 口径说明与缺失标注", ""]
        lines += [f"- {note}" for note in data["notes"]]
        lines.append("")
    return "\n".join(lines)


def build_diagnostic(root: Path | str = REPO_ROOT, *, check_panel: bool = True, vol_counterfactual: bool = True) -> dict[str, Any]:
    """跑四项诊断并返回 ``{"markdown", "data"}``（不落盘；落盘用 :func:`write_diagnostic`）。"""
    root = Path(root)
    base = _World(root, BASE_RUN)
    blind = _World(root, BLIND_RUN)
    worlds = {BASE_RUN: base, BLIND_RUN: blind}
    for _, run_id in RUNS:
        if run_id not in worlds:
            worlds[run_id] = _World(root, run_id)
    divergence = diagnose_divergence(root, base, blind, check_panel=check_panel)
    funnel = prediction_funnel(root, worlds)
    buckets = signal_buckets(root, worlds)
    waterfall = fee_waterfall(root, worlds, vol_counterfactual=vol_counterfactual)
    created = datetime.now(tz=UTC).isoformat(timespec="seconds")
    data: dict[str, Any] = {
        "run_id": "phase14_g2_diag", "created_at": created, "smoke": False,
        "window": {"dev_start": "2020-01-01", "dev_end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00",
                   "oos_start": str(base.summary["window"]["oos_start"]), "oos_end": str(base.summary["window"]["oos_end"]),
                   "n_folds": int(base.summary["window"]["n_folds"]), "n_days": int(base.summary["window"]["n_days"])},
        "header": [
            "窗口性质：开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
            "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。",
            f"生成时间：{created}",
            "数据来源：只读本地已落盘的样本外预测、基准档账本与成交明细（`outputs/p13a_base` / `outputs/p13a_f1_pool_guard` / "
            "`outputs/p13a_f3_rank_blend` / `outputs/p12b_blind_b_a3`）与入库汇总；本报告不重训、不调参、不改任何交易。",
            "样本外窗口：2021-03-01 00:00 ~ 2026-05-31 23:00 UTC（1918 天，21 折滚动训练）；预测时钟漏斗与费用瀑布给 3 个集成组的中位数 [min, max]（逐组明细在 `diagnostic.json`），"
            "信号幅度分桶取集成组 g1（其余两组不重复列）——**口径说明，请研发团队确认**。",
        ],
        "divergence": divergence, "funnel": funnel, "buckets": buckets, "waterfall": waterfall,
        "notes": [
            "信号幅度分桶的「持有」由基准档成交明细按时间顺序累加 qty_delta 重建每个决策时点的持仓状态；盘中 9 时 / 23 时的缺线强平与平仓不计入当日 00:00 决策动作。",
            "预测时钟漏斗的「实际触发」取基准档成交明细的开仓 / 反手（含反手新腿），同一决策时点上同一合约至多一笔；净收益 = 方向 × 未来 24H 含资金费真实收益 − 0.08% 双边费。",
            "波动率缩放反事实：同一份预测关闭 `trading.portfolio_vol_target_ann`（设为 null）重放基准档，其余规则与成本完全不变；只读诊断，不改任何正式账本。",
            "`519` / `LUNA` / `FTX` 切片沿用阶段十三-A 的日期闭区间（2021-05-12~25 / 2022-05-07~18 / 2022-11-06~16），按日收益复利。",
            "各时代最差 3 个自然月 = 该时代内日历月复利收益最低的 3 个月（3 个集成组中位数排序）。",
        ],
    }
    return {"markdown": render_markdown(data), "data": data}


def write_diagnostic(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report["data"], ensure_ascii=False, indent=2, allow_nan=False)
    (out_dir / "diagnostic.json").write_text(payload, encoding="utf-8")
    path = out_dir / "diagnostic.md"
    path.write_text(report["markdown"], encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十四-G2 法医诊断（只读本地明细）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("--no-panel-check", action="store_true", help="跳过面板核对（测试没有本地面板时）")
    parser.add_argument("--no-vol-counterfactual", action="store_true", help="跳过波动率缩放的只读反事实重放")
    parser.add_argument("--no-reports", action="store_true", help="只打印不落盘")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    report = build_diagnostic(Path(args.root), check_panel=not args.no_panel_check, vol_counterfactual=not args.no_vol_counterfactual)
    data = report["data"]
    div = data["divergence"]
    print("基线分歧：", div["source"])
    print("  恒等式误差：", div["identity_error"], "；重放自检：", div["replay"].get("identical"), "；面板核对：", div["panel_check"].get("identical"))
    for code, block in data["buckets"]["runs"].items():
        if block:
            print(f"  {code}: 空仓占比 {block['flat_hour_share']:.2%}，早停折 {block['early_stop_folds']}，整折低于门槛 {block['below_entry_folds']}")
    if not args.no_reports:
        path = write_diagnostic(report, Path(args.root) / OUT_DIR)
        print(f"诊断报告已写入 {path}")
    return 0


def _emit(data: dict[str, Any]) -> str:
    """把诊断结果写成 Markdown（供测试或外部调用）。"""
    return render_markdown(data)


if __name__ == "__main__":
    raise SystemExit(main())




