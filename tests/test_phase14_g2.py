"""阶段十四-G2：法医诊断、成本校准决策 D1、轻量多任务 MLP 与 T3_GUARD 对照（docs/PHASE14_G2_SPEC.md）。

覆盖：
一、默认关闭与旧行为不变：`trading.calibration` 缺省 / 关闭为 None，新键排在 TradingRules 字段末尾之前（阶段十 8 键位置不动）；
二、D1 折前因果校准：只用更早测试折、同一 UTC 小时、t + 24h ≤ T_test(k) 的有效截面；冷启动 60 天 / 600 样本；beta 截断 [0, 2]；
   折内固定；`tilde_s = beta * s` 送进原状态机；`beta = 1.0` 与 D0 逐位相同；未来扰动不影响更早各折的 beta；
三、多任务辅助标签：`forward_aux_labels` 全部在 t + 24h 内结束、与主标签的去均值口径一致、缺失记 NaN 只屏蔽该头损失；
   `label_window_end` 满足 purge = 24h；未来扰动对更早标签逐位不变；
四、MLP 模型：参数量闭式 9,377 / 9,637、同种子可复现、不同种子不同、辅助标签缺失只屏蔽对应头、冒烟能跑（2 轮）；
五、预测指纹校验：`run.reuse_manifest` 的 SHA-256 闸门拒绝缺失 / 篡改 / 非法值；组级复用逐位一致；
六、F1 2×2 与 T3_GUARD 对照：`p14_f1_top20_guard` / `p14_f1_top50_noguard` 相对父配置只改登记的键；
   `p14_t3_guard_dev` / `p14_t3_guard_blind_early` 相对 T3_ASVOL 只改保证金警戒三键；
七、横向对比（规格书第 5 节）在伪造的入库树上的手算核对与拒绝路径。
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import write_rule_source
import yaml

import test_phase10_ai_r15 as T10
import test_phase13a_ai_upgrade as T13
from src.config import DEV_SEALED_FROM, REPO_ROOT, load_config
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp
from src.indep_ai import dataset as ds
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import universe as un

HOUR = timedelta(hours=1)
DAY = 24 * HOUR
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
JOINT_DIR = REPO_ROOT / "configs" / "joint"
quiet, flat_config, key_differences = T10.quiet, T10.flat_config, T10.key_differences
text_digest, json_digest, frame_digest = T10.text_digest, T10.json_digest, T10.frame_digest
START, N_HOURS = ai.SMOKE_PANEL["start"], ai.SMOKE_PANEL["n_hours"]
FIT_START, OOS_START, OOS_END = ai.SMOKE_FIT_START, ai.SMOKE_OOS_START, ai.SMOKE_OOS_END
COST = bt.CostSpec(0.0008, 0.0008)
A, B, C = "AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"
CAL_LOCKED = {"beta_min": 0.0, "beta_max": 2.0, "min_days": 60, "min_samples": 600, "hour": 0}
MLP_PARAMS = {
    "hidden1": 96, "hidden2": 64, "dropout": 0.20, "lr": 0.001, "weight_decay": 0.001, "batch_size": 256, "max_epochs": 30,
    "patience": 6, "grad_clip": 1.0, "smooth_l1_beta": 1.0, "aux_weight": 0.25, "device": "auto",
}

P14_CONFIGS = ("p14_g2_d", "p14_g2_d_f1", "p14_g2_s", "p14_g2_p", "p14_f1_top20_guard", "p14_f1_top50_noguard")
T3_GUARD_CONFIGS = ("p14_t3_guard_dev", "p14_t3_guard_blind_early")


# ======================================================================================
# 一、默认关闭与字段位置
# ======================================================================================
def test_d1_calibration_defaults_off_and_sits_before_the_locked_phase10_fields():
    rules = bt.TradingRules()
    assert rules.calibration is None and not rules.phase14
    assert bt.PHASE14_TRADING_KEYS == ("calibration",) and bt.CALIBRATION_HOUR == 0
    assert (bt.CALIBRATION_MIN_DAYS, bt.CALIBRATION_MIN_SAMPLES) == (60, 600)
    assert (bt.CALIBRATION_BETA_MIN, bt.CALIBRATION_BETA_MAX) == (0.0, 2.0)
    names = [field.name for field in dataclasses.fields(bt.TradingRules)]
    assert names[-8:] == list(bt.PHASE10_TRADING_KEYS) and names[-9] == "funding_filter_24h_cap" and names[-10] == "crash_guard"
    assert names[-11] == "calibration"  # 新键排在阶段十三-A 的键之前
    locked = bt.Calibration()
    assert dataclasses.asdict(locked) == CAL_LOCKED
    assert bt.TradingRules(**{**T10.ALL_ON, "calibration": locked}).phase14
    with pytest.raises(ValueError, match="只配合 signal_mode: cs_demean"):
        bt.TradingRules(calibration=locked, signal_mode=bt.CS_ZSCORE, weight_state_mode=bt.MTM, net_exposure_cap=0.2, portfolio_vol_target_ann=0.15)
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(calibration=locked)
    for bad in ({"beta_min": -0.1}, {"beta_max": 0.0}, {"beta_min": 2.0, "beta_max": 2.0}, {"min_days": 0}, {"min_samples": 0}, {"hour": 24}):
        with pytest.raises(ValueError):
            bt.Calibration(**bad)


def test_both_p14_mlp_kinds_are_registered_and_torch_is_lazy():
    assert mlp.MLP_KINDS == ("mlp_single", "mlp_multitask") and mlp.MLP_SINGLE in ai.MODEL_KINDS and mlp.MLP_MULTITASK in ai.MODEL_KINDS
    assert mlp.AUX_NAMES == ("ret_4h_res", "ret_12h_res", "vol_24h", "mdd_24h")
    assert mlp.AUX_CLIPS == {"ret_4h_res": (-0.15, 0.15), "ret_12h_res": (-0.20, 0.20), "vol_24h": (0.0, 0.50), "mdd_24h": (-0.50, 0.0)}
    assert mlp.param_count(mlp.MLP_SINGLE) == 9377 and mlp.param_count(mlp.MLP_MULTITASK) == 9637
    assert mlp.n_heads(mlp.MLP_SINGLE) == 1 and mlp.n_heads(mlp.MLP_MULTITASK) == 5 and mlp.N_INPUT == 28
    assert dataclasses.asdict(mlp.MlpParams()) == MLP_PARAMS
    for bad in ({"hidden1": 0}, {"hidden2": 0}, {"batch_size": 0}, {"max_epochs": 0}, {"patience": 0}, {"dropout": 1.0}, {"dropout": -0.1},
                {"lr": 0.0}, {"weight_decay": -1.0}, {"grad_clip": 0.0}, {"smooth_l1_beta": 0.0}, {"aux_weight": 0.0}, {"device": "mps"}):
        with pytest.raises(ValueError):
            mlp.MlpParams(**bad)


# ======================================================================================
# 二、D1：折前因果校准的手算对照
# ======================================================================================
def _table_of(hours: list[int], symbols: list[str], y: list[float], start: datetime) -> ds.SampleTable:
    """手造的最小 SampleTable：只有校准用得到的字段（hour_idx / symbol_idx / y / start）。"""
    n = len(hours)
    return ds.SampleTable(
        symbols=tuple(symbols), start=start, month_starts=(start,), symbol_idx=np.arange(n, dtype=np.int32),
        hour_idx=np.asarray(hours, dtype=np.int64), month_idx=np.zeros(n, dtype=np.int32), n_valid=np.full(n, 200),
        eligible=np.ones(n, dtype=bool), y=np.asarray(y, dtype=float), sigma_day=np.full(n, 0.05), seq=np.zeros((n, 6, 168), dtype=np.float32),
        tab=np.zeros((n, 28)),
    )


def _folds(n_folds: int, start: datetime, fold_hours: int = 24 * 30) -> list[Any]:
    from types import SimpleNamespace
    return [SimpleNamespace(index=k, test_start=start + timedelta(hours=k * fold_hours), test_end=start + timedelta(hours=(k + 1) * fold_hours - 1))
            for k in range(n_folds)]


def test_calibrate_fold_betas_uses_only_earlier_folds_and_same_hour_with_strict_cutoff():
    # 3 折：测试窗从第 30 天起每 30 天换折。第 k 折只用 fold_ids < k 且 t + 24h <= T_test(k) 的 00:00 截面。
    start = datetime(2024, 1, 1, tzinfo=UTC)
    folds = _folds(3, start, fold_hours=24 * 30)
    # 每一天 00:00 一个截面（2 个合约，去均值后 s = ±d，y_res = ±r → s*y = d*r，s^2 = d^2）。
    # 第 1 折的样本：t + 24 <= 720 → t <= 696（第 0..29 天）；第 0 折的样本：全在第 1 折之前但全读
    rows_h, rows_sym, rows_y, rows_pred = [], [], [], []
    for day in range(45):  # 45 个 00:00 决策时点（跨 3 折）
        h = day * 24
        # 在 fold 1 窗口（720..1439）里塞一个"会污染"的强信号：如果实现错用了第 1 折样本，beta 会约等于 10
        r = 0.05 if 30 <= day < 60 else 0.02
        d = 0.004 if 30 <= day < 60 else 0.002
        for sign, sym in ((1, A), (-1, B)):
            rows_h.append(h)
            rows_sym.append(sym)
            rows_y.append(0.01 + sign * r)
            rows_pred.append(sign * d)
    # 只保留 00:00 的截面（_calibrate 只认 hour_of_day == hour）
    table = _table_of(rows_h, rows_sym, rows_y, start)
    # 用 2 行的 member：rows = [0..n), fold_ids 由 hour 落在哪一折决定
    fold_ids = np.array([int(h // (24 * 30)) for h in rows_h], dtype=np.int64)
    member = {"rows": np.arange(len(rows_h)), "pred": np.asarray(rows_pred, dtype=float), "fold_ids": fold_ids}
    betas, info = ai.calibrate_fold_betas(table, folds, member, bt.Calibration(), hold_hours=24, hours=(0,))
    # 折 0：没有任何更早折 → 冷启动 1.0
    assert betas[(0, 0)] == 1.0 and info["by_hour"]["0"]["folds"][0]["n_days"] == 0 and info["by_hour"]["0"]["folds"][0]["n_samples"] == 0
    # 折 1：只用 fold 0 的 30 个截面（第 0..29 天）且 t+24 <= 720（第 29 天 696+24=720 正好满足）→ days = 30 < 60 冷启动
    assert info["by_hour"]["0"]["folds"][1]["n_days"] == 30 and info["by_hour"]["0"]["folds"][1]["n_samples"] == 60
    assert betas[(1, 0)] == 1.0  # 30 天 < 60 天：冷启动
    # 折 2：更早折里满足 cutoff 的 = 折 0 + 折 1 的 00:00 截面（第 0..59 天）；但第 30..44 天属于折 1 且把 y/pred 改成强信号
    # 手动算：前 30 天 num = 0.002*0.02 = 4e-5, den = 4e-6；后 15 天 num = 0.004*0.05 = 2e-4, den = 1.6e-5
    # 折 2 的 cutoff = 1440 − 24 = 1416；第 59 天 = 1416 满足，第 60 天不存在（只有 45 天）。
    sel_days = 45  # 折 2 可见的全部 45 天里的折 0..1（0..44），但 day >= 30 的 15 天属于折 1
    num = (30 * 4e-5 + 15 * 2e-4) / sel_days
    den = (30 * 4e-6 + 15 * 1.6e-5) / sel_days
    expected = float(np.clip(num / (den + 1e-12), 0.0, 2.0))
    # 只有 45 天里的 00:00 截面会被 unique(hour_idx // 24) 数成 days：但注意表里每个 hour 有两行（两个合约）→ days 按小时 //24 去重
    # 45 < 60（min_days）→ 仍冷启动
    assert betas[(2, 0)] == 1.0 and info["by_hour"]["0"]["folds"][2]["n_days"] == 45
    # 为了验证 beta 计算，把 min_days 降到 40
    cal2 = bt.Calibration(min_days=40, min_samples=60)
    betas2, info2 = ai.calibrate_fold_betas(table, folds, member, cal2, hold_hours=24, hours=(0,))
    assert betas2[(2, 0)] == pytest.approx(expected, rel=1e-12) and info2["by_hour"]["0"]["folds"][2]["n_days"] == 45
    # 反例：即使折 2 自己的强信号再大，也不会被读进折 2 的 beta（上面 expected 只用了折 0 / 1 的样本）
    big = {"rows": member["rows"], "pred": np.asarray(rows_pred, dtype=float) * np.where(fold_ids == 2, 50.0, 1.0), "fold_ids": fold_ids}
    betas3, _ = ai.calibrate_fold_betas(table, folds, big, cal2, hold_hours=24, hours=(0,))
    assert betas3[(2, 0)] == pytest.approx(expected, rel=1e-12)
    # cutoff 严格：t + 24h <= T_test(k) 才进；把 hold_hours 改成 25，则第 29 天（696+25=721 > 720）被排除，折 1 仍是 29 天
    _, info4 = ai.calibrate_fold_betas(table, folds, member, cal2, hold_hours=25, hours=(0,))
    assert info4["by_hour"]["0"]["folds"][1]["n_days"] == 29
    # 不同小时：折 1 里 04:00 没有样本 → 0 天
    _, info5 = ai.calibrate_fold_betas(table, folds, member, cal2, hold_hours=24, hours=(4,))
    assert all(row["n_days"] == 0 for row in info5["by_hour"]["4"]["folds"]) and info5["hours"] == [4]
    # beta 截断 [0, 2]：负相关给 0，超大斜率给 2
    neg = {"rows": member["rows"], "pred": np.asarray(rows_pred, dtype=float), "fold_ids": fold_ids}
    table_neg = _table_of(rows_h, rows_sym, -np.asarray(rows_y, dtype=float), start)
    b_neg, _ = ai.calibrate_fold_betas(table_neg, folds, neg, cal2, hold_hours=24, hours=(0,))
    assert b_neg[(2, 0)] == 0.0
    tight = {"rows": member["rows"], "pred": np.asarray(rows_pred, dtype=float) * 0.001, "fold_ids": fold_ids}
    b_tight, _ = ai.calibrate_fold_betas(table, folds, tight, cal2, hold_hours=24, hours=(0,))
    assert b_tight[(2, 0)] == 2.0
    assert info["enabled"] and info["params"] == CAL_LOCKED and info["hold_hours"] == 24 and info["n_folds"] == 3


def _rules_with_beta() -> bt.TradingRules:
    return bt.TradingRules(signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15,
                           calibration=bt.Calibration())


def _merge_preds(dense: un.DensePanel, values: dict[str, list[tuple[int, float]]], sigma: float = 0.05) -> bt.Predictions:
    hours, syms, hats = [], [], []
    for symbol, series in values.items():
        j = dense.index_of(symbol)
        for hour, value in series:
            hours.append(hour); syms.append(j); hats.append(value)
    return bt.Predictions(np.asarray(hours, dtype=np.int64), np.asarray(syms, dtype=np.int64), np.asarray(hats, dtype=float), np.full(len(hours), sigma))


def test_d1_maps_tilde_s_equals_beta_times_demeaned_score_and_beta_one_is_d0_bit_identical():
    sym_bars = T10.bars(A, [100.0 + 0.0 * k for k in range(24 * 10)]) + T10.bars(B, [100.0] * (24 * 10)) + T10.bars(C, [100.0] * (24 * 10))
    dense = T10.dense_of(sym_bars)
    pools = {T10.MARCH: [A, B, C]}
    start, end = T10.T0, T10.T0 + 9 * DAY - HOUR
    # 三个时点：第 0 天 00:00（A=+0.010, B=+0.005, C=+0.002 → 去均值后 A=+0.00433 等）；每天 00:00 都有
    preds = _merge_preds(dense, {s: [(h, v) for h in range(0, 24 * 10, 24)] for s, v in ((A, 0.010), (B, 0.005), (C, 0.002))})
    # 每个折一天：10 折（1 天测试窗）→ 折号 = 天
    folds = _folds(10, start, fold_hours=24)
    d0 = bt.run_backtest(dense, pools, preds, _rules_with_beta(), COST, start=start, end=end)
    ones = {(k, 0): 1.0 for k in range(10)}
    d1 = bt.run_backtest(dense, pools, preds, _rules_with_beta(), COST, start=start, end=end, calibration_betas=ones, folds=folds)
    assert frame_digest(d0.ledger) == frame_digest(d1.ledger) and frame_digest(d0.fills) == frame_digest(d1.fills)  # beta = 1 与 D0 逐位相同
    # beta = 2： feas 分数翻倍，但 B、C 的门槛条件改变。用更清晰的两资产例子：A=+0.0020, B=0.0000 → 去均值 A=+0.0010 < 0.0020 不开；
    # 乘 2 后 A = +0.0020 = 门槛（>= entry_thresh 开仓；看状态机用 >= 还是 >）
    preds2 = _merge_preds(dense, {s: [(h, v) for h in range(0, 24 * 10, 24)] for s, v in ((A, 0.0032), (B, 0.0010))})
    pools2 = {T10.MARCH: [A, B]}
    d0b = bt.run_backtest(dense, pools2, preds2, _rules_with_beta(), COST, start=start, end=end)
    twos = {(k, 0): 2.0 for k in range(10)}
    d1b = bt.run_backtest(dense, pools2, preds2, _rules_with_beta(), COST, start=start, end=end, calibration_betas=twos, folds=folds)
    # 去均值后 A=+0.0010（B=−0.0010）都在门槛内 → D0 空仓；乘 2 后 A=+0.0020 达门槛、B=−0.0020 达门槛 → 开多 A、开空 B
    assert d0b.fills.height == 0 and d1b.fills.height == 2
    assert {(row["symbol"], row["kind"]) for row in d1b.fills.iter_rows(named=True)} == {(A, "open"), (B, "open")}
    assert d1b.fills.filter(pl.col("symbol") == A)["weight"].item() > 0 and d1b.fills.filter(pl.col("symbol") == B)["weight"].item() < 0
    # 用 beta = 0.5：去均值 A=+0.0010 缩成 +0.0005 仍空仓（与 D0 同）
    halves = {(k, 0): 0.5 for k in range(10)}
    d1c = bt.run_backtest(dense, pools2, preds2, _rules_with_beta(), COST, start=start, end=end, calibration_betas=halves, folds=folds)
    assert d1c.fills.height == 0
    # 没有 folds / betas 时即便开了 calibration 也按 beta = 1.0 走（等价 D0）
    bare = bt.run_backtest(dense, pools2, preds2, _rules_with_beta(), COST, start=start, end=end)
    assert frame_digest(bare.ledger) == frame_digest(d0b.ledger)


def test_d1_future_tampering_leaves_earlier_folds_beta_bit_identical():
    t0 = datetime(2024, 3, 1, tzinfo=UTC)
    folds = _folds(4, t0, fold_hours=24 * 30)
    # 在折 3 的窗口里塞入完全不同的 y/pred；折 2 及之前的 beta 不受影响（折 3 自己的 beta 也不应读自己的样本）
    hours, y, pred = [], [], []
    for k in range(4):
        for day in range(30):
            h = (k * 30 + day) * 24
            for sign in (1, -1):
                hours.append(h); y.append(0.01 + sign * (0.02 + 0.01 * k)); pred.append(sign * 0.002)
    table = _table_of(hours, [A, B] * (len(hours) // 2), y, t0)
    fold_ids = np.array([int(h // (24 * 30)) for h in hours], dtype=np.int64)
    member = {"rows": np.arange(len(hours)), "pred": np.asarray(pred, dtype=float), "fold_ids": fold_ids}
    base, _ = ai.calibrate_fold_betas(table, folds, member, bt.Calibration(min_days=10), hold_hours=24, hours=(0,))
    # 篡改折 3 及之后的一切（y 与 pred 全部翻 50 倍）
    tampered_pred = np.asarray(pred, dtype=float) * np.where(fold_ids >= 3, 50.0, 1.0)
    tampered_y = np.asarray(y, dtype=float) * np.where(fold_ids >= 3, -50.0, 1.0)
    table2 = _table_of(hours, [A, B] * (len(hours) // 2), tampered_y, t0)
    member2 = {"rows": member["rows"], "pred": tampered_pred, "fold_ids": fold_ids}
    other, _ = ai.calibrate_fold_betas(table2, folds, member2, bt.Calibration(min_days=10), hold_hours=24, hours=(0,))
    for k in range(4):
        assert base[(k, 0)] == other[(k, 0)], k  # fold k 的 beta 只用 fold_ids < k 的样本


# ======================================================================================
# 三、多任务辅助标签：窗口边界、去均值口径、缺失与扰动
# ======================================================================================
@pytest.fixture(scope="module")
def p14_panel() -> pl.DataFrame:
    return make_synthetic_panel(**ai.SMOKE_PANEL)


@pytest.fixture(scope="module")
def p14_world(p14_panel) -> Any:
    return T10.build_world(p14_panel)


def _aux_arrays(world: Any, window: int = 24) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    table = world.table
    sym = table.symbol_idx
    hour = table.hour_idx
    aux = ds.forward_aux_labels(world.dense, sym, hour, window=window)
    return sym, hour, aux


@pytest.mark.slow
def test_forward_aux_labels_end_within_24h_and_match_manual_formula(p14_world):
    world = p14_world
    sym, hour, aux = _aux_arrays(world, 24)
    assert set(aux) == set(mlp.AUX_NAMES) and all(values.shape == (world.table.n,) for values in aux.values())
    dense, n_hours = world.dense, world.dense.n_hours
    # 手算一个小样本：取有有效标签的一个合约与小时
    hour = world.table.hour_idx
    sym_idx = world.table.symbol_idx
    ok_rows = np.where(np.isfinite(world.table.y) & (hour + 24 < n_hours))[0][:6]
    assert ok_rows.size >= 3
    for row in ok_rows:
        h, j = int(hour[row]), int(sym_idx[row])
        # 24 小时收益 r_h = log(close[t+h] / close[t+h-1]) for h in [0, 24)
        log_returns = []
        all_valid = True
        for k in range(24):
            hh, prev = h + k, h + k - 1
            if hh >= n_hours or prev < 0 or not dense.valid[j, hh] or not dense.valid[j, prev]:
                all_valid = False
                break
            log_returns.append(math.log(dense.close[j, hh] / dense.close[j, prev]))
        if all_valid:
            assert aux["vol_24h"][row] == pytest.approx(float(np.sqrt(np.sum(np.square(log_returns)))), rel=1e-12)
        # mdd_24h = min(low[h..h+23]) / open[h] − 1
        lows_ok = all(h + k < n_hours and dense.valid[j, h + k] for k in range(24))
        if lows_ok and h < n_hours and dense.valid[j, h]:
            lows = np.array([dense.low[j, h + k] for k in range(24)])
            assert aux["mdd_24h"][row] == pytest.approx(float(lows.min() / dense.open[j, h] - 1.0), rel=1e-12)
        # ret_4h_res / ret_12h_res：同截面去均值（同一决策时点的全部样本）
        same = np.where((hour == h) & np.isfinite(aux["ret_4h_res"]))[0]
        if same.size >= 2:
            assert abs(float(np.mean(aux["ret_4h_res"][same]))) < 1e-12
            assert abs(float(np.mean(aux["ret_12h_res"][same]))) < 1e-12
    # 越界的小时：NaN
    tail = np.where(hour + 24 > n_hours)[0]  # 窗口 [t, t+23] 越过面板右端：24 个 close 里至少缺一个
    if tail.size:
        assert np.isnan(aux["vol_24h"][tail]).all() and np.isnan(aux["mdd_24h"][tail]).all()
    # 标签窗口终点 = t + 24h（purge = 24h 边界）
    ends = ds.label_window_end(dense, hour, 24)
    assert np.array_equal(ends, hour + 24) and ends[ends <= n_hours - 1].size > 0
    assert (ends[np.isfinite(world.table.y)] <= n_hours - 1).all()  # 主标签有效行的窗口终点都在面板内（purge = 24h 边界）


@pytest.mark.slow
def test_forward_aux_labels_tampering_after_cutoff_leaves_earlier_labels_bit_identical(p14_panel):
    panel = p14_panel
    world = T10.build_world(panel)
    dense, table = world.dense, world.table
    cutoff = OOS_START + 3 * DAY
    edge = dense.hour_index(cutoff)
    other = T10.tampered_world(panel, cutoff)
    sym = table.symbol_idx
    hour = table.hour_idx
    a = ds.forward_aux_labels(dense, sym, hour, window=24)
    b = ds.forward_aux_labels(other.dense, sym, hour, window=24)
    # 标只读在篡改边界前已经完全结束的行：t + 24 < edge（最晚用到的 close/low 在 t+23 或 t+24）
    safe = hour + 25 <= edge  # 24 个 hourly returns 使用到 t+24 的 close；保守留一格
    assert safe.sum() > 100
    for name in mlp.AUX_NAMES:
        x, y = a[name][safe], b[name][safe]
        assert np.array_equal(np.isnan(x), np.isnan(y)) and np.array_equal(x[~np.isnan(x)], y[~np.isnan(y)]), name


@pytest.mark.slow
def test_multitask_loss_masks_only_missing_aux_heads_and_keeps_the_main_sample():
    import torch
    import torch.nn.functional as F
    # 用与实现同一算式的手算对照：被屏蔽（NaN）的样本只从那个辅助头的损失里剔除，主任务样本全部保留
    out = torch.tensor([[0.30, 0.60, 0.20, -0.40, 0.50], [0.20, 0.10, -0.30, 0.20, -0.10]], dtype=torch.float32)
    main = torch.tensor([0.25, 0.15])
    aux = torch.tensor([[0.10, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, False, False, True], [False, True, False, True]])
    beta = 1.0
    expected = F.smooth_l1_loss(out[:, 0], main, beta=beta)
    for h in range(4):
        on = mask[:, h]
        if bool(on.any()):
            expected = expected + 0.25 * F.smooth_l1_loss(out[on, h + 1], aux[on, h], beta=beta)
    assert torch.isfinite(expected)
    # 缺失头（全 NaN）只屏蔽该头：全屏蔽掉的两个头不贡献损失
    mask_no_heads = torch.tensor([[True, False, False, False], [False, True, False, False]])
    without = F.smooth_l1_loss(out[:, 0], main, beta=beta)
    for h in range(4):
        on = mask_no_heads[:, h]
        if bool(on.any()):
            without = without + 0.25 * F.smooth_l1_loss(out[on, h + 1], aux[on, h], beta=beta)
    assert without != expected and torch.isfinite(without)
    # 训练路径：拟合 / 验证段一半样本的辅助标签为 NaN → 照常收敛、预测有限、主任务样本一个没少
    x, y_main, aux_targets, fit, val, test = _mlp_data()
    aux_nan = {k: v.copy() for k, v in aux_targets.items()}
    for k in aux_nan:
        aux_nan[k][fit[::2]] = np.nan
        aux_nan[k][val[::2]] = np.nan
    params = dataclasses.replace(mlp.MlpParams(), max_epochs=3, patience=2, device="cpu")
    result = mlp.fit_predict_mlp(x, y_main, aux_nan, fit, val, test, params, mlp.MLP_MULTITASK, seed=5, label_clip=0.25, table_clip=5.0)
    assert np.isfinite(result.pred_test).all() and math.isfinite(result.info["val_loss"])
    assert result.info["n_fit"] == fit.size and result.info["n_val"] == val.size
    # 全部辅助标签缺失：只剩主任务项
    all_nan = {k: np.full_like(v, np.nan) for k, v in aux_targets.items()}
    result2 = mlp.fit_predict_mlp(x, y_main, all_nan, fit, val, test, params, mlp.MLP_MULTITASK, seed=5, label_clip=0.25, table_clip=5.0)
    assert np.isfinite(result2.pred_test).all() and math.isfinite(result2.info["val_loss"])
    # 缺一个辅助标签键：直接拒绝（多任务必须 4 个都在，缺失用 NaN 表示）
    with pytest.raises(ValueError, match="4 个辅助标签"):
        mlp.fit_predict_mlp(x, y_main, {k: v for k, v in aux_targets.items() if k != "mdd_24h"}, fit, val, test, params,
                            mlp.MLP_MULTITASK, seed=1, label_clip=0.25, table_clip=5.0)


# ======================================================================================
# 四、MLP 训练器：参数量、确定性、冒烟
# ======================================================================================
def _mlp_data(n_fit: int = 400, n_val: int = 150, n_test: int = 120, seed: int = 3) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_fit + n_val + n_test
    x = rng.normal(size=(n, 28)).astype(np.float64)
    x[rng.random(x.shape) < 0.05] = np.nan
    signal = 0.3 * x[:, 0] - 0.2 * x[:, 1]
    main = signal + rng.normal(scale=0.05, size=n)
    aux = {name: rng.normal(size=n) * 0.2 + signal * 0.1 for name in mlp.AUX_NAMES}
    aux["vol_24h"] = np.abs(aux["vol_24h"])
    idx = np.arange(n)
    return x, main, aux, idx[:n_fit], idx[n_fit:n_fit + n_val], idx[n_fit + n_val:]


@pytest.mark.slow
def test_mlp_param_count_forward_shape_and_same_seed_determinism():
    import torch
    for kind, expected in ((mlp.MLP_SINGLE, 9377), (mlp.MLP_MULTITASK, 9637)):
        torch.manual_seed(0)
        model = mlp.build_mlp(kind, mlp.MlpParams())
        assert mlp.trainable_params(model) == expected == mlp.param_count(kind)
        out = model(torch.zeros(4, 28))
        assert out.shape == ((4,) if kind == mlp.MLP_SINGLE else (4, 5))
        # 共享主干：Linear(2) + LayerNorm(2) + Linear(2) + LayerNorm(2) = 8 个参数张量；头各 2 个
        assert len(list(model.parameters())) == (10 if kind == mlp.MLP_SINGLE else 18)
    x, main, aux, fit, val, test = _mlp_data()
    params = dataclasses.replace(mlp.MlpParams(), max_epochs=3, patience=2, device="cpu")
    a = mlp.fit_predict_mlp(x, main, aux, fit, val, test, params, mlp.MLP_MULTITASK, seed=11, label_clip=0.25, table_clip=5.0)
    b = mlp.fit_predict_mlp(x, main, aux, fit, val, test, params, mlp.MLP_MULTITASK, seed=11, label_clip=0.25, table_clip=5.0)
    c = mlp.fit_predict_mlp(x, main, aux, fit, val, test, params, mlp.MLP_MULTITASK, seed=12, label_clip=0.25, table_clip=5.0)
    assert a.pred_test.shape == (test.size,) and np.isfinite(a.pred_test).all()
    assert np.array_equal(a.pred_test, b.pred_test)  # 同种子逐位相同
    assert not np.array_equal(a.pred_test, c.pred_test)  # 不同种子不同
    assert a.info["n_params"] == 9637 and a.info["seed"] == 11 and a.info["best_epoch"] is not None
    assert a.info["device"] == "cpu" and a.info["target_stats"]["main"]["std"] > 0
    # 单任务：辅助标签可给 None
    s = mlp.fit_predict_mlp(x, main, None, fit, val, test, params, mlp.MLP_SINGLE, seed=11, label_clip=0.25, table_clip=5.0)
    assert s.info["n_params"] == 9377 and np.isfinite(s.pred_test).all()
    # 多任务缺一个辅助标签：拒绝
    with pytest.raises(ValueError, match="4 个辅助标签"):
        mlp.fit_predict_mlp(x, main, {k: v for k, v in aux.items() if k != "mdd_24h"}, fit, val, test, params, mlp.MLP_MULTITASK, seed=1,
                            label_clip=0.25, table_clip=5.0)
    # 主任务标准化的还原：预测尺度不塌到 0 且与 y 同量级
    assert 0.01 < float(np.std(a.pred_test)) < 2.0


@pytest.mark.slow
def test_mlp_nan_aux_labels_are_masked_without_dropping_the_main_sample():
    # 把一半样本的 4 个辅助标签全设 NaN：训练照常、主任务预测仍有限，验证损失有限
    x, main, aux, fit, val, test = _mlp_data()
    aux_nan = {k: v.copy() for k, v in aux.items()}
    for k in aux_nan:
        aux_nan[k][fit[::2]] = np.nan  # 拟合段一半样本的辅助标签缺失
        aux_nan[k][val[::2]] = np.nan
    params = dataclasses.replace(mlp.MlpParams(), max_epochs=3, patience=2, device="cpu")
    out = mlp.fit_predict_mlp(x, main, aux_nan, fit, val, test, params, mlp.MLP_MULTITASK, seed=5, label_clip=0.25, table_clip=5.0)
    assert np.isfinite(out.pred_test).all() and out.info["n_fit"] == fit.size and out.info["n_val"] == val.size  # 主任务样本一个没少
    assert math.isfinite(out.info["val_loss"])
    # 全部辅助标签缺失：只剩主任务损失（与单任务权重相同的主任务项）——照常可训练
    all_nan = {k: np.full_like(v, np.nan) for k, v in aux.items()}
    out2 = mlp.fit_predict_mlp(x, main, all_nan, fit, val, test, params, mlp.MLP_MULTITASK, seed=5, label_clip=0.25, table_clip=5.0)
    assert np.isfinite(out2.pred_test).all() and math.isfinite(out2.info["val_loss"])


@pytest.mark.slow
def test_mlp_smoke_configs_run_and_register_their_switches():
    for stem, kind, expect_params in (("p14_g2_s", "mlp_single", 9377), ("p14_g2_p", "mlp_multitask", 9637)):
        cfg = copy.deepcopy(load_config(AI_DIR / f"{stem}.yaml"))
        assert cfg["model"]["kind"] == kind and cfg["model"]["params"] == MLP_PARAMS
        cfg["run"].update(output_dir="p14_mlp_unused", reports_dir="p14_mlp_unused")
        summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
        assert summary["smoke"] and summary["model"]["kind"] == kind and summary["model"]["n_params"] == expect_params
        assert summary["stage"] == ai.STAGE_P14
        assert "training.calibration" not in flat_config(summary) and summary.get("calibration") is None
        for seed in summary["runs"].values():
            folds = [fold for member in seed["training"]["members"].values() for fold in member]
            assert folds and all(fold["device"] in ("cpu", "cuda") and fold["best_epoch"] is not None for fold in folds)
        snapshot = ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg)))
        assert "G2" not in snapshot and "calibration" not in yaml.safe_load(snapshot)["resolved"]["trading"]
        markdown = rp.summary_markdown(summary)
        assert kind in markdown or ("G2-S" in markdown or "G2-P" in markdown)
    assert not (REPO_ROOT / "p14_mlp_unused").exists()


# ======================================================================================
# 五、预测指纹闸门与组级复用
# ======================================================================================
def _write_manifest_files(folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, text in (("predictions_g1.parquet", b"g1"), ("predictions_g2.parquet", b"g2"), ("config_snapshot.yaml", b"cfg"), ("summary.json", b"{}")):
        path = folder / name
        path.write_bytes(text)
        files[name] = hashlib.sha256(text).hexdigest()
    return files


def _params_with_manifest(folder: Path, files: dict[str, str]) -> ai.AiParams:
    cfg = copy.deepcopy(load_config(AI_DIR / "p14_g2_d.yaml"))
    cfg["run"]["reuse_manifest"] = {"dir": folder.as_posix(), "sha256": files}
    cfg["run"]["name"] = "p14_unit"
    return ai.load_params(cfg, run_id="p14_unit")


def test_reuse_manifest_verifies_sha256_and_refuses_missing_or_tampered_files(tmp_path: Path):
    folder = tmp_path / "source"
    files = _write_manifest_files(folder)
    params = _params_with_manifest(folder, files)
    verified = ai.verify_reuse_manifest(params, tmp_path)
    assert verified["n_files"] == 4 and verified["dir"] == folder.as_posix() and verified["sha256"] == files
    # 缺文件
    (folder / "summary.json").unlink()
    with pytest.raises(ValueError, match="缺少 summary.json"):
        ai.verify_reuse_manifest(params, tmp_path)
    # 一字节不符
    (folder / "summary.json").write_bytes(b"{} ")
    with pytest.raises(ValueError, match="SHA-256"):
        ai.verify_reuse_manifest(params, tmp_path)
    # 恢复后通过
    (folder / "summary.json").write_bytes(b"{}")
    assert ai.verify_reuse_manifest(params, tmp_path)["n_files"] == 4
    # 非法配置
    for mutate, message in (
        (lambda c: c["run"].update(reuse_manifest={"dir": "x"}), "必须恰好是"),
        (lambda c: c["run"]["reuse_manifest"].update(dir=""), "非空路径"),
        (lambda c: c["run"]["reuse_manifest"].update(sha256="x"), "sha256 必须是非空映射"),
        (lambda c: c["run"]["reuse_manifest"]["sha256"].update({"a/b.parquet": "0" * 64}), "裸文件名"),
        (lambda c: c["run"]["reuse_manifest"]["sha256"].update({"predictions_g1.parquet": "abc"}), "64 位十六进制"),
    ):
        cfg = copy.deepcopy(load_config(AI_DIR / "p14_g2_d.yaml"))
        mutate(cfg)
        with pytest.raises(ValueError, match=message):
            ai.load_params(cfg, run_id="p14_unit")


@pytest.mark.parametrize(
    "stem", ["p14_g2_d", "p14_g2_d_f1", "p14_f1_top20_guard", "p14_f1_top50_noguard", "p14_g2_pd"]
)
def test_the_reuse_manifests_of_the_registered_configs_are_well_formed(stem: str) -> None:
    path = AI_DIR / f"{stem}.yaml"
    if not path.exists():
        pytest.skip("p14_g2_pd 的配置在 G2-P 正式运行落盘后才写（规格书对 G2-PD 的预测复用）")
    cfg = load_config(path)
    manifest = cfg["run"]["reuse_manifest"]
    assert set(manifest) == {"dir", "sha256"} and manifest["dir"].startswith("outputs/")
    if stem == "p14_g2_pd":
        assert manifest["dir"] == "outputs/p14_g2_p"
    assert set(manifest["sha256"]) == {"predictions_g1.parquet", "predictions_g2.parquet", "predictions_g3.parquet", "config_snapshot.yaml", "summary.json"}
    assert all(len(value) == 64 and set(value) <= set("0123456789abcdef") for value in manifest["sha256"].values())


def test_p14_configs_declare_the_dev_seal_and_register_only_their_switches():
    for stem in (*P14_CONFIGS, "p14_g2_pd"):
        path = AI_DIR / f"{stem}.yaml"
        if not path.exists():
            continue  # G2-PD 的配置在 G2-P 落盘后才写
        cfg = load_config(path)
        assert cfg["data"]["sealed_from"] == "2026-06-01 00:00:00" and cfg["data"]["panel_dir"] == "outputs/p13a_dev_panels/panel"
        params = ai.load_params(cfg, run_id=stem)
        assert params.data_end < DEV_SEALED_FROM and params.folds.oos_end < DEV_SEALED_FROM
    d = load_config(AI_DIR / "p14_g2_d.yaml")
    base = load_config(AI_DIR / "p13a_base.yaml")
    diff = key_differences(flat_config(d), flat_config(base))
    assert diff <= {"run.name", "run.reuse_manifest.dir", "run.reuse_manifest.sha256.predictions_g1.parquet",
                    "run.reuse_manifest.sha256.predictions_g2.parquet", "run.reuse_manifest.sha256.predictions_g3.parquet",
                    "run.reuse_manifest.sha256.config_snapshot.yaml", "run.reuse_manifest.sha256.summary.json", "trading.calibration.enabled"}
    assert d["trading"]["calibration"] == {"enabled": True}
    df1 = load_config(AI_DIR / "p14_g2_d_f1.yaml")
    f1 = load_config(AI_DIR / "p13a_f1_pool_guard.yaml")
    diff = key_differences(flat_config(df1), flat_config(f1))
    assert diff <= {"run.name", "run.reuse_manifest.dir", "run.reuse_manifest.sha256.predictions_g1.parquet",
                    "run.reuse_manifest.sha256.predictions_g2.parquet", "run.reuse_manifest.sha256.predictions_g3.parquet",
                    "run.reuse_manifest.sha256.config_snapshot.yaml", "run.reuse_manifest.sha256.summary.json", "trading.calibration.enabled"}
    top20 = load_config(AI_DIR / "p14_f1_top20_guard.yaml")
    diff = key_differences(flat_config(top20), flat_config(base))
    assert diff == {"run.name", "run.reuse_manifest.dir", "run.reuse_manifest.sha256.predictions_g1.parquet",
                    "run.reuse_manifest.sha256.predictions_g2.parquet", "run.reuse_manifest.sha256.predictions_g3.parquet",
                    "run.reuse_manifest.sha256.config_snapshot.yaml", "run.reuse_manifest.sha256.summary.json", "data.aux_panel_dir",
                    "trading.crash_guard.enabled", "trading.crash_guard.drop_24h", "trading.crash_guard.drawdown_72h", "trading.crash_guard.depeg"}
    top50 = load_config(AI_DIR / "p14_f1_top50_noguard.yaml")
    diff = key_differences(flat_config(top50), flat_config(f1))
    assert diff == {"run.name", "run.reuse_manifest.dir", "run.reuse_manifest.sha256.predictions_g1.parquet",
                    "run.reuse_manifest.sha256.predictions_g2.parquet", "run.reuse_manifest.sha256.predictions_g3.parquet",
                    "run.reuse_manifest.sha256.config_snapshot.yaml", "run.reuse_manifest.sha256.summary.json", "trading.crash_guard.enabled"}
    lgbm_params = set(base["model"]["params"])
    for stem in ("p14_g2_s", "p14_g2_p"):
        flat = flat_config(load_config(AI_DIR / f"{stem}.yaml"))
        diff = key_differences(flat, flat_config(base))
        assert diff == {"run.name", "model.kind", *(f"model.params.{k}" for k in lgbm_params), *(f"model.params.{k}" for k in MLP_PARAMS)}
        assert "reuse_manifest" not in flat
    # G2-PD：G2-P 的配置只加预测复用清单（5 个 SHA-256 + 源目录）与校准开关（规格书 3 / 4.1）
    if (AI_DIR / "p14_g2_pd.yaml").exists():
        pd = load_config(AI_DIR / "p14_g2_pd.yaml")
        diff = key_differences(flat_config(pd), flat_config(load_config(AI_DIR / "p14_g2_p.yaml")))
        assert diff == {
            "run.name", "run.reuse_manifest.dir",
            "run.reuse_manifest.sha256.predictions_g1.parquet", "run.reuse_manifest.sha256.predictions_g2.parquet",
            "run.reuse_manifest.sha256.predictions_g3.parquet",
            "run.reuse_manifest.sha256.config_snapshot.yaml", "run.reuse_manifest.sha256.summary.json",
            "trading.calibration.enabled",
        }, diff
        assert pd["trading"]["calibration"] == {"enabled": True} and pd["model"]["kind"] == "mlp_multitask"
    # T3_GUARD：T3_ASVOL + 三个保证金警戒键 + 运行名 / 报告目录
    t3 = load_config(REPO_ROOT / "configs" / "portfolio" / "p9_ctrl_t3_acct_svol.yaml")
    for stem in T3_GUARD_CONFIGS:
        guard = load_config(JOINT_DIR / f"{stem}.yaml")
        diff = key_differences(flat_config(guard), flat_config(t3))
        allowed = {"run.name", "run.reports_dir", "data.end", "data.oos_end", "data.sealed_from", "data.panel_dir", "data.spot_panel_dir",
                   "data.metrics_panel_dir", "data.start", "data.oos_start", "carry.account.margin_guard_mode",
                   "carry.account.deleverage_trigger_leverage", "carry.account.margin_ratio_floor", "carry.account.deleverage_target_leverage",
                   "ai.enabled", "run.output_dir"}
        assert diff <= allowed, diff
        account = guard["carry"]["account"]
        assert account["margin_guard_mode"] == "all_perp_deleverage" and account["deleverage_trigger_leverage"] == 2.50
        assert account["margin_ratio_floor"] == 0.30 and account["deleverage_target_leverage"] == 2.00
        assert guard["ai"]["enabled"] is False


def test_t3_guard_configs_build_and_the_guard_is_the_q1_guard_definition():
    from src.joint import compare_p12a as cq
    strict = load_config(REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml")
    golden = strict["carry"]["account"]
    for stem in T3_GUARD_CONFIGS:
        guard = load_config(JOINT_DIR / f"{stem}.yaml")
        account = guard["carry"]["account"]
        for key in ("margin_guard_mode", "deleverage_trigger_leverage", "margin_ratio_floor", "deleverage_target_leverage"):
            assert account[key] == golden[key], (stem, key)
        # 构建参数：同 T3_ASVOL 的规则三腿 + 警戒；ai.enabled false
        assert guard["ai"]["enabled"] is False
        assert guard["run"].get("reports_dir") == "reports/joint"
    assert cq is not None


# ======================================================================================
# 六、横向对比（规格书第 5 节）：伪造入库树上的手算核对与拒绝路径
# ======================================================================================
def _p14_days() -> list[datetime]:
    return [datetime(2021, 3, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2021, 3, 1)).days)]


P14_DAYS = _p14_days()


def _returns_with_target(rng: np.random.Generator, target: float, luna: float, beta_rule: float, rule: dict[str, float]) -> list[float]:
    days = [day.strftime("%Y-%m-%d") for day in P14_DAYS]
    raw = np.array([beta_rule * rule.get(day, 0.0) + rng.normal(0.0, 0.01) for day in days])
    window = [k for k, day in enumerate(days) if "2022-05-07" <= day <= "2022-05-18"]
    raw[window] = (1.0 + luna) ** (1.0 / len(window)) - 1.0
    low, high = -0.01, 0.01
    for _ in range(120):
        mid = 0.5 * (low + high)
        if bt.sharpe_of(raw + mid) < target:
            low = mid
        else:
            high = mid
    return (raw + 0.5 * (low + high)).tolist()


P14_GROUPS = ("g1", "g2", "g3")
P14_MADE = {  # 每场构造：三组净夏普目标、月换手、LUNA 切片净收益、与规则相关性的 β
    "G2-0": {"sharpe": (0.70, 0.85, 1.00), "turnover": 5.0, "luna": -0.10, "beta": 0.05},
    "G2-D": {"sharpe": (1.15, 1.20, 1.25), "turnover": 6.0, "luna": -0.06, "beta": 0.05},
    "G2-S": {"sharpe": (0.90, 0.95, 1.30), "turnover": 7.0, "luna": -0.09, "beta": 0.05},
    "G2-P": {"sharpe": (1.00, 1.05, 1.10), "turnover": 6.5, "luna": -0.075, "beta": 0.05},
    "G2-PD": {"sharpe": (1.10, 1.15, 1.20), "turnover": 6.0, "luna": -0.05, "beta": 0.05},
    "G2-D_F1": {"sharpe": (0.55, 0.60, 0.65), "turnover": 12.0, "luna": -0.01, "beta": 0.05},
}


def _p14_level(sharpe: float, turnover: float, *, luna: float | None = None) -> dict[str, Any]:
    return {
        "metrics": {**{key: 0.05 for key in cp.SEED_KEYS}, "sharpe": sharpe, "ann_return": 0.08 * sharpe, "max_drawdown": -0.08 * sharpe,
                    "total_return": 0.2, "ann_vol": 0.1},
        "pnl": {"sum_price_pnl": 0.3, "sum_funding": 0.0, "sum_fees": 0.02, "unrealized_end": 0.0, "net": 0.28},
        "turnover": {"monthly_one_way_turnover": turnover, "daily_one_way_turnover": turnover / 30.0, "one_way_traded_multiple": turnover * 12.0},
        "shock": {}, "funding_filter": None, "identity_error": 1e-15, "counts": {},
    }


def _p14_summary(code: str, run_id: str, series: dict[str, list[float]], spec: dict[str, Any], k: int) -> dict[str, Any]:
    days = [day.strftime("%Y-%m-%d") for day in P14_DAYS]
    runs = {}
    for group in P14_GROUPS:
        values = np.asarray(series[group])
        sharpe = float(bt.sharpe_of(values))
        tag_blocks = {}
        for tag, factor in (("0.0500%", 0.9), ("0.0800%", 1.0), ("0.1000%", 1.15), ("0.1500%", 1.35), ("maker", 0.8)):
            tag_blocks[tag] = _p14_level(sharpe * factor, spec["turnover"])
        tag_blocks["0.0800%"].update(daily_dates=days, daily_returns=list(series[group]))
        if code in ("G2-D_F1", "G2-D"):
            tag_blocks["0.0800%"]["crash_guard"] = {"n_block_open": 3 + k, "n_degrade_reverse": 1 + k, "n_cancel_pending": 0, "n_hit_drop": 2,
                                                     "n_hit_drawdown": 2, "n_hit_depeg": 0, "affected_notional": 0.01}
        runs[group] = {
            "levels": tag_blocks, "phases": {}, "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05 + 0.01 * k, "icir": 0.2 + 0.01 * k, "n_periods": 10}}},
            "training": {"folds": [], "members": {"lgbm:42": [{"fold": 0, "best_epoch": 5, "n_epochs": 10, "seconds": 1.0, "peak_gpu_mb": None, "peak_rss_mb": 100.0}]}},
        }
    kind = {"G2-S": "mlp_single", "G2-P": "mlp_multitask", "G2-PD": "mlp_multitask", "G2-D": "lgbm", "G2-0": "lgbm", "G2-D_F1": "lgbm"}[code]
    params = dict(MLP_PARAMS) if kind.startswith("mlp") else {"objective": "huber", "alpha": 0.05}
    n_params = {"mlp_single": 9377, "mlp_multitask": 9637}.get(kind)
    return {
        "run_id": run_id, "run_name": run_id, "smoke": False, "stage": ai.STAGE_P14, "seeds": list(P14_GROUPS), "median_seed": "g2",
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00",
                   "n_days": len(P14_DAYS), "n_folds": 21},
        "cost": {"order": ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"], "base_tag": "0.0800%"}, "phase_order": [],
        "model": {"kind": kind, "label": code, "detail": "fixture", "n_params": n_params, "params": params},
        "aggregate": {"levels": {tag: {"metrics": {"sharpe": 0.0}} for tag in ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")},
                      "phases": {str(h): {"metrics": {"sharpe": {"median": 0.0}}} for h in bt.PHASE_HOURS}, "diagnostics": {}, "yearly": []},
        "runs": runs, "phases_empty": True,
        "mapping": {"decision_hours": 24, "signal_mode": "cs_demean", "weight_state_mode": "mtm", "net_exposure_cap": 0.2,
                    "portfolio_vol_target_ann": 0.15, "portfolio_vol_lookback_days": 20, "portfolio_vol_min_days": 15,
                    "portfolio_vol_scale_min": 0.25, "portfolio_vol_scale_max": 1.0},
        "label_mode": "cs_residual",
        "funding_filter": {"cap": 0.0008, "window_hours": 24, "hold_hours": 24, "fixed_across_cost_levels": True},
        "ensemble": {"averaging": "raw_equal_weight", "n_groups": 3, "groups": [
            {"id": group, "seeds": list(cp.P11_LOCKED_GROUPS[i]), "members": [{"seed": s, "source": None, "n_predictions": 100, "rank_ic": 0.05}
                                                                           for s in cp.P11_LOCKED_GROUPS[i]]}
            for i, group in enumerate(P14_GROUPS)]},
        "reused_predictions_from": None if code in ("G2-0", "G2-S", "G2-P") else {
            "dir": ("E:/x/outputs/p13a_base" if code in ("G2-D", "P13_BASE") else
                    "E:/x/outputs/p13a_f1_pool_guard" if code in ("G2-D_F1", "P13_F1") else "E:/x/outputs/p14_g2_p"),
            "run_id": "p13a_base" if code in ("G2-D", "P13_BASE") else ("p13a_f1_pool_guard" if code in ("G2-D_F1", "P13_F1") else "p14_g2_p"),
            "n_predictions_per_seed": 100, "n_predictions_per_group": 100, "config_sections": ["data"], "granularity": "ensemble_group",
        },
        "calibration": None,
        "upgrade": {"train_pool": None, "crash_guard": ({"drop_24h": -0.25, "drawdown_72h": -0.35, "depeg": 0.03, "window_hours": 72}
                                                       if code in ("G2-D_F1", "P13_F1") else None),
                    "extended_features": None, "label_mode": "cs_residual", "blend": None},
    }



def cal_summary(params: dict[str, Any]) -> dict[str, Any]:
    cal_folds = [{"fold": k, "beta": 1.0 if k == 0 else 0.5, "n_days": 0 if k == 0 else 90 * k, "n_samples": 0 if k == 0 else 1800 * k} for k in range(21)]
    return {"enabled": True, "params": params, "hold_hours": 24, "hours": list(bt.PHASE_HOURS), "n_folds": 21,
            "by_unit": {g: {"enabled": True, "params": params, "hours": list(bt.PHASE_HOURS), "hold_hours": 24,
                            "coverage": {str(h): 20 for h in bt.PHASE_HOURS}, "n_folds": 21,
                            "by_hour": {str(h): {"folds": cal_folds, "coverage_folds": list(range(1, 21))} for h in bt.PHASE_HOURS}}
                       for g in P14_GROUPS}}


def _p14_tree(root: Path) -> dict[str, Any]:
    rng = np.random.default_rng(14)
    # 规则序列（与阶段十三-A 的伪造树一样：2023-12 起的 T3_ASVOL 本地逐日净值）
    near_days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]
    near_nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, len(near_days)))
    rule_dates = [day.strftime("%Y-%m-%d") for day in near_days]
    rule_nav = pl.DataFrame({"date": [day.strftime("%Y-%m-%d") for day in near_days], cp.NAV_COLUMN: near_nav})
    rule_folder = root / cp.DETAILS_DIR / cp.P13_RULE_RUN
    rule_folder.mkdir(parents=True, exist_ok=True)
    rule_nav.write_csv(rule_folder / "daily_nav.csv")
    # 入库的 T3_ASVOL 汇总（day count / 期末净值与日线一致）：load_rule_run 不需要完整的指标表
    write_rule_source(root, cp.P13_RULE_RUN)
    T13.P9._write_json(root / cp.RULE_DIR / cp.P13_RULE_RUN / "summary.json", {
        "stress": [{"cost_one_way": 0.0008, "tag": "0.0800%", **{k: 0.1 for k in cp.METRIC_KEYS}}],
        "maker_stress": {"tag": "maker", **{k: 0.1 for k in cp.METRIC_KEYS}},
        "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(near_nav)},
        "config_line": "fixture", "metrics": {**{k: 0.1 for k in cp.METRIC_KEYS}, "total_return": float(near_nav[-1] - 1.0)}, "pillars": {}, "yearly": [],
    })
    rule = {day: value / prev - 1.0 for day, value, prev in zip(rule_dates[1:], near_nav[1:], near_nav[:-1], strict=True)}
    made = {}
    for code, spec in P14_MADE.items():
        made[code] = {group: _returns_with_target(rng, target, spec["luna"], spec["beta"], rule) for group, target in zip(P14_GROUPS, spec["sharpe"], strict=True)}
    cal_folds = [{"fold": k, "beta": 1.0 if k == 0 else 0.5, "n_days": 0 if k == 0 else 90 * k, "n_samples": 0 if k == 0 else 1800 * k} for k in range(21)]
    for k, (code, run_id) in enumerate(cp.P14_RUNS):
        summary = _p14_summary(code, run_id, made[code], P14_MADE[code], k)
        if code in ("G2-D", "G2-D_F1", "G2-PD"):
            summary["calibration"] = {"enabled": True, "params": CAL_LOCKED, "hold_hours": 24, "hours": list(bt.PHASE_HOURS), "n_folds": 21,
                                      "by_unit": {g: {"enabled": True, "params": CAL_LOCKED, "hours": list(bt.PHASE_HOURS), "hold_hours": 24,
                                                      "coverage": {str(h): 20 for h in bt.PHASE_HOURS}, "n_folds": 21,
                                                      "by_hour": {str(h): {"folds": cal_folds, "coverage_folds": list(range(1, 21))} for h in bt.PHASE_HOURS}}
                                                 for g in P14_GROUPS}}
        T13.P9._write_json(root / cp.AI_DIR / run_id / "summary.json", summary)
        cfg = {
            "run": {"name": run_id, "seeds": [42, 1042, 2042, 1024, 2024, 3024, 2026, 3026, 4026], "ensemble_groups": [list(g) for g in cp.P11_LOCKED_GROUPS]},
            "data": {"panel_dir": "outputs/p13a_dev_panels/panel", "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"},
            "model": {"kind": summary["model"]["kind"], "params": summary["model"]["params"]},
            "trading": {"entry_thresh": 0.0020, "exit_thresh": 0.0004, "rebalance_deadband": 0.03},
            "window": {"label_mode": "cs_residual"},
        }
        (root / cp.AI_DIR / run_id).mkdir(parents=True, exist_ok=True)
        (root / cp.AI_DIR / run_id / "config_snapshot.yaml").write_text(
            yaml.safe_dump({"config": cfg, "resolved": {"trading": {"calibration": CAL_LOCKED if code in ("G2-D", "G2-D_F1", "G2-PD") else None}}},
                           sort_keys=False), encoding="utf-8")
        # 本地明细：基准档成交（D0 与 D1 各一份，构造 2 笔被拦截 + 1 笔新增）与预测
        folder = root / cp.DETAILS_DIR / run_id
        folder.mkdir(parents=True, exist_ok=True)
        for group in P14_GROUPS:
            # (day, symbol, kind, qty_delta)；D0（G2-0 / P13_BASE）开 3 笔，D1（G2-D / G2-D_F1）保留 6-1 那笔、拦掉后两笔、
            # 另加一笔新增（6-4 C）——与 p14_attribution 的手算一致
            if code in ("G2-0", "P13_BASE", "P13_F1", "P14_F1_TOP20_GUARD", "P14_F1_TOP50_NOGUARD"):
                events = [(1, "A", "open", 0.05), (2, "B", "open", -0.05), (3, "A", "reverse", -0.10)]
            else:
                events = [(1, "A", "open", 0.05), (4, "C", "open", 0.03)]
            frame = pl.DataFrame({
                "time": pl.Series([f"2021-06-0{day}T00:00:00.000+00:00" for day, _, _, _ in events], dtype=pl.String).str.to_datetime(time_unit="ms", time_zone="UTC"),
                "symbol": [f"{sym}/USDT:USDT" for _, sym, _, _ in events], "kind": [kind for _, _, kind, _ in events],
                "price": [10.0] * len(events), "qty_delta": [qty for _, _, _, qty in events], "notional": [1.0] * len(events),
                "fee_rate": [0.0008] * len(events), "fee": [0.001] * len(events), "weight": [0.1] * len(events), "priced_by": ["open"] * len(events),
            })
            frame.write_csv(folder / f"fills_base_{group}.csv")
            # 预测：2021-06-01 / 02 / 03 的 y_true（A 的 lookahead = +2%，B = -1% 等；D1 复用 D0 预测）
            pred = pl.DataFrame({
                "timestamp": pl.Series([datetime(2021, 6, 1, tzinfo=UTC), datetime(2021, 6, 2, tzinfo=UTC), datetime(2021, 6, 3, tzinfo=UTC),
                                        datetime(2021, 6, 4, tzinfo=UTC), datetime(2021, 6, 1, tzinfo=UTC), datetime(2021, 6, 2, tzinfo=UTC),
                                        datetime(2021, 6, 3, tzinfo=UTC), datetime(2021, 6, 4, tzinfo=UTC)], dtype=pl.Datetime("ms", "UTC")),
                "symbol": [A, B, A, "C/USDT:USDT", "C/USDT:USDT", "D/USDT:USDT", "D/USDT:USDT", "D/USDT:USDT"], "fold": [0] * 8,
                "y_true": [0.02, 0.03, 0.01, 0.02, -0.01, 0.04, 0.01, 0.05], "y_hat": [0.01] * 8, "sigma_day": [0.05] * 8,
            })
            pred.write_parquet(folder / f"predictions_{group}.parquet")
    # F1 2×2：另外两场（P14_F1_TOP20_GUARD、P14_F1_TOP50_NOGUARD 与 P13_F1）
    for k, code in enumerate(("P14_F1_TOP20_GUARD", "P13_F1", "P14_F1_TOP50_NOGUARD")):
        run_id = {"P14_F1_TOP20_GUARD": "p14_f1_top20_guard", "P13_F1": "p13a_f1_pool_guard", "P14_F1_TOP50_NOGUARD": "p14_f1_top50_noguard"}[code]
        targets = (0.90, 0.95, 1.0) if code == "P14_F1_TOP20_GUARD" else (0.9, 1.0, 1.1)
        series = {group: _returns_with_target(rng, t, -0.10, 0.05, rule) for group, t in zip(P14_GROUPS, targets, strict=True)}
        summary = _p14_summary("G2-0", run_id, series, {"turnover": 5.0, "luna": -0.10, "beta": 0.05, "sharpe": (1.0,)}, k)
        summary["upgrade"]["crash_guard"] = {"drop_24h": -0.25, "drawdown_72h": -0.35, "depeg": 0.03, "window_hours": 72} if "NOGUARD" not in code else None
        if code == "P14_F1_TOP50_NOGUARD":
            summary["upgrade"]["train_pool"] = cp.P13_TRAIN_POOL
        T13.P9._write_json(root / cp.AI_DIR / run_id / "summary.json", summary)
        (root / cp.AI_DIR / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": {"data": {"sealed_from": "2026-06-01 00:00:00", "end": "2026-05-31 23:00:00"}}}), encoding="utf-8")
    return {"made": made, "rule": rule}


def _slice(values: list[float], start: str, end: str) -> np.ndarray:
    return np.asarray([v for day, v in zip([day.strftime("%Y-%m-%d") for day in P14_DAYS], values, strict=True) if start <= day <= end], dtype=float)


def _med(block: dict[str, float]) -> float:
    return float(np.median(list(block.values())))


@pytest.fixture(scope="module")
def landed_p14(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p14_landed")
    return root, _p14_tree(root)


@pytest.mark.slow
def test_p14_comparison_runs_causal_and_verdict_logic_on_the_fabricated_tree(landed_p14) -> None:
    root, made = landed_p14
    report = cp.build_p14_comparison(root, gate_1="passed", gate_1_note="1500 passed")
    data, markdown = report["data"], report["markdown"]
    assert data["codes"] == [c for c, _ in cp.P14_RUNS] and data["candidates"] == list(cp.P14_CANDIDATES)
    full, recent, luna = {}, {}, {}
    for code, _ in cp.P14_RUNS:
        series = made["made"][code]
        full[code] = {g: float(bt.sharpe_of(np.asarray(v))) for g, v in series.items()}
        recent[code] = {g: float(bt.sharpe_of(_slice(v, "2023-12-01", "2026-05-31"))) for g, v in series.items()}
        luna[code] = {g: float(np.prod(1.0 + _slice(v, "2022-05-07", "2022-05-18")) - 1.0) for g, v in series.items()}
        for g in P14_GROUPS:
            assert data["eras"][code][cp.P14_RECENT]["groups"][g]["sharpe"] == pytest.approx(recent[code][g], abs=1e-12)
            assert data["crashes"][code]["LUNA"]["groups"][g]["total_return"] == pytest.approx(luna[code][g], abs=1e-12)
    promotion = data["promotion"]
    base = promotion["base"]
    assert base["sharpe"] == pytest.approx(_med(full["G2-0"]), abs=1e-12)
    assert base["recent_sharpe"] == pytest.approx(_med(recent["G2-0"]), abs=1e-12)
    assert base["luna_return"] == pytest.approx(_med(luna["G2-0"]), abs=1e-4)
    for code in cp.P14_CANDIDATES:
        item = promotion["candidates"][code]
        assert item["checks"]["sharpe_gain"]["value"] == pytest.approx(_med(full[code]) - _med(full["G2-0"]), abs=1e-12)
        assert item["checks"]["sharpe_gain"]["passed"] == (_med(full[code]) - _med(full["G2-0"]) >= 0.15)
        assert item["checks"]["recent_sharpe"]["passed"] == (_med(recent[code]) >= 0.80)
        assert item["checks"]["seed_range"]["passed"] == ((max(full[code].values()) - min(full[code].values()))
                                                          < (max(full["G2-0"].values()) - min(full["G2-0"].values())))
        assert item["checks"]["turnover"]["passed"] == (12.0 * P14_MADE[code]["turnover"] <= 90.0)
        assert item["n_core_passed"] == sum(1 for check in item["checks"].values() if check["passed"])
    # 构造下：G2-D 与 G2-PD 通过核心六项（与规则相关 β=0.05 很低）；G2-P 近段 0.9、极差 0.10、换手 78、与 G2-0 仅 +0.2 → 也通过
    core = set(promotion["core_nominated"])
    assert {"G2-D", "G2-PD"} <= core
    # 独立防线判定：固定 Top-20 预测时 P14_F1_TOP20_GUARD 的 LUNA 好于 P13_BASE → 有效
    assert data["f1_guard"]["effective"] is (data["f1_guard"]["top20_cut"] is not None and data["f1_guard"]["top20_cut"] >= 0.40)
    assert set(data["f1_2x2"]["cells"]) == {"P13_BASE", "P14_F1_TOP20_GUARD", "P13_F1", "P14_F1_TOP50_NOGUARD"}
    # 第 7 项：若核心通过 + 防线有效，必须已有只读验证（本伪造树没有 p14_g2_d_guard 的汇总 → 状态提示待验证，不提名七项）
    for code in core:
        if data["f1_guard"]["effective"]:
            assert promotion["candidates"][code]["seven_of_seven"] is False
            assert "待追加只读验证" in promotion["candidates"][code]["luna_gate"]["seven_status"]
    # 第 6 项的分项证据
    assert all(item["under_1e9"] for item in data["gate_components"]["identity_error"].values())
    # 区块重采样：区间有序、点估计 = 候选中位夏普 − G2-0 中位夏普
    for code in cp.P14_CANDIDATES:
        sh = data["bootstrap"]["pairs"][code]["sharpe"]
        assert sh["n_boot"] == 10000 and sh["seed"] == 20261215 and sh["block_days"] == 10 and sh["n_days"] == len(P14_DAYS)
        assert sh["point"] == pytest.approx(_med(full[code]) - _med(full["G2-0"]), abs=1e-12)
        assert sh["ci_low"] <= sh["ci_high"]
        assert data["bootstrap"]["pairs"][code]["total_return"]["metric"] == "total_return"
    assert T13.tables_are_well_formed(markdown) and "## 1. 21 折全窗总表" in markdown and "## 10. 配对区块 Bootstrap" in markdown
    # gate_1 unknown → 第 6 项不通过，核心提名清空
    unknown = cp.build_p14_comparison(root)["data"]["promotion"]
    assert unknown["core_nominated"] == [] and all(not item["checks"]["gate_1"]["passed"] for item in unknown["candidates"].values())


@pytest.mark.slow
def test_p14_comparison_refuses_inconsistent_inputs(landed_p14) -> None:
    root, _ = landed_p14

    def patched(run_id: str, mutate):
        @contextmanager
        def ctx():
            path = root / cp.AI_DIR / run_id / "summary.json"
            original = path.read_bytes()
            summary = json.loads(original.decode("utf-8"))
            mutate(summary)
            T13.P9._write_json(path, summary)
            try:
                yield
            finally:
                path.write_bytes(original)
        return ctx()

    cases = (
        ("p14_g2_d", lambda s: s["window"].update(oos_end="2026-06-30T23:00:00+00:00"), "样本外窗口"),
        ("p14_g2_d", lambda s: s.update(mapping={**s["mapping"], "signal_mode": "cs_zscore"}), "交易映射"),
        ("p14_g2_d", lambda s: s["model"].update(kind="mlp_single"), "模型"),
        ("p14_g2_s", lambda s: s["model"].update(n_params=100), "参数量"),
        ("p14_g2_d", lambda s: s.update(calibration=None), "D1 校准登记"),
        ("p14_g2_s", lambda s: s.update(calibration=cal_summary(CAL_LOCKED)), "D1 校准登记"),
        ("p14_g2_d", lambda s: s["ensemble"]["groups"][0].update(seeds=[1, 2, 3]), "集成分组"),
        ("p14_g2_d", lambda s: s.update(reused_predictions_from=None), "预测复用来源"),
        ("p14_g2_s", lambda s: s.update(reused_predictions_from={"dir": "E:/x/outputs/p13a_base", "run_id": "p13a_base"}), "复用来源"),
        ("p14_g2_d_f1", lambda s: s.update(upgrade=None), "崩盘防线登记"),
        ("p14_g2_d", lambda s: s.update(window={**s["window"], "panel_end": "2026-06-01T00:00:00+00:00"}), "不在封存起点之前"),
    )
    for run_id, mutate, message in cases:
        with patched(run_id, mutate), pytest.raises(ValueError, match=message):
            cp.build_p14_comparison(root)
    for value in ("unknown", "green"):
        if value == "unknown":
            continue  # unknown 合法（只是第 6 项不通过）
        with pytest.raises(ValueError, match="gate_1 只能是"):
            cp.build_p14_comparison(root, gate_1=value)
    # 快照检查：封存声明错误（G2-D）与 MLP 超参被改（G2-S）
    for run_id, section, key, value, message in (
        ("p14_g2_d", ("config", "data"), "sealed_from", "2026-07-01 00:00:00", "没有把数据右端封在"),
        ("p14_g2_s", ("config", "model"), "params", {**MLP_PARAMS, "hidden1": 64}, "MLP 超参"),
        ("p14_g2_s", ("config", "model"), "params", None, "MLP 超参"),
    ):
        path = root / cp.AI_DIR / run_id / "config_snapshot.yaml"
        original = path.read_text(encoding="utf-8")
        doc = yaml.safe_load(original)
        node = doc
        for part in section[:-1]:
            node = node[part]
        node[section[-1]][key] = value
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        try:
            with pytest.raises(ValueError, match=message):
                cp.build_p14_comparison(root)
        finally:
            path.write_text(original, encoding="utf-8")
    # 全部还原之后照常
    assert cp.build_p14_comparison(root, gate_1="passed")["data"]["promotion"]["core_nominated"]


def test_p14_attribution_counts_blocked_and_added_events_and_reports_missing_details(tmp_path: Path) -> None:
    # 手造一个小树：只放两场（D0 与 D1）的本地成交与预测 → 手算拦截与新增
    root = tmp_path / "repo"
    for run_id, offsets in (("p_d0", [(1, "A", "open", 0.05), (2, "B", "open", -0.05), (3, "C", "reverse", 0.10)]),
                            ("p_d1", [(1, "A", "open", 0.05), (4, "D", "open", 0.03)])):
        folder = root / cp.DETAILS_DIR / run_id
        folder.mkdir(parents=True, exist_ok=True)
        rows = [(f"2021-06-0{day}T00:00:00.000+00:00", f"{sym}/USDT:USDT", kind, 10.0, qty, 1.0, 0.0008, 0.0, 0.1, "open")
                for day, sym, kind, qty in offsets]
        frame = pl.DataFrame(rows, schema=["time", "symbol", "kind", "price", "qty_delta", "notional", "fee_rate", "fee", "weight", "priced_by"], orient="row")
        frame.write_csv(folder / "fills_base_g1.csv")
    truth = pl.DataFrame({
        "timestamp": pl.Series([datetime(2021, 6, 1, tzinfo=UTC), datetime(2021, 6, 2, tzinfo=UTC), datetime(2021, 6, 3, tzinfo=UTC),
                                datetime(2021, 6, 4, tzinfo=UTC)], dtype=pl.Datetime("ms", "UTC")),
        "symbol": ["A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT", "D/USDT:USDT"],
        "y_true": [0.02, 0.05, -0.04, 0.01], "fold": [0, 0, 0, 0], "y_hat": [0.0] * 4, "sigma_day": [0.05] * 4,
    })
    truth.write_parquet(root / cp.DETAILS_DIR / "p_d0" / "predictions_g1.parquet")
    result = cp.p14_attribution(root, "D0", "D1", "p_d0", "p_d1", ("g1",))
    assert result["complete"] and result["summary"] == {"n_left": 3, "n_right": 2, "n_common": 1, "n_kind_switch": 0}
    # 被拦截：B（D0 做空，未来 +5% → 拦下的是亏损 -5%）与 C（反手 +10%，未来 -4% → 拦下 +?：direction=+1? qty_delta>0→+1, y=-4% → -4%）
    blocked = result["blocked"]
    assert blocked["n"] == 2 and blocked["n_open"] == 1 and blocked["n_reverse"] == 1 and blocked["n_long"] == 1 and blocked["n_short"] == 1
    assert blocked["gross_mean"] == pytest.approx((-0.05 - 0.04) / 2, abs=1e-12) and blocked["net_mean"] == pytest.approx((-0.05 - 0.04) / 2 - 0.0016, abs=1e-12)
    assert blocked["n_loss"] == 2 and blocked["n_profit"] == 0 and blocked["loss_mean"] == pytest.approx(-0.045, abs=1e-12)
    added = result["added"]
    assert added["n"] == 1 and added["n_long"] == 1 and added["gross_mean"] == pytest.approx(0.01, abs=1e-12)
    # 缺失文件 → None
    (root / cp.DETAILS_DIR / "p_d1" / "fills_base_g1.csv").unlink()
    assert cp.p14_attribution(root, "D0", "D1", "p_d0", "p_d1", ("g1",)) is None


def test_p14_equal_risk_scaling_is_causal_and_keeps_sharpe_of_the_constant_scale():
    rng = np.random.default_rng(5)
    n = 120
    a = rng.normal(0.001, 0.02, n)
    b = a * 0.5 + rng.normal(0.0005, 0.008, n)
    dates = [(datetime(2021, 3, 1, tzinfo=UTC) + timedelta(days=k)).strftime("%Y-%m-%d") for k in range(n)]
    base = {"seeds": ["g1"], "daily": {"g1": (dates, a.tolist())}}
    d1 = {"seeds": ["g1"], "daily": {"g1": (dates, b.tolist())}}
    out = cp.p14_equal_risk(base, d1)
    g = out["groups"]["g1"]
    assert g["vol_ratio"] == pytest.approx(float(np.std(b, ddof=1)) / float(np.std(a, ddof=1)), rel=1e-12)
    assert g["scaled_total_return_d1"] != pytest.approx(g["total_return_d1"]) and out["constant_scale"]["sharpe_base"] == pytest.approx(bt.sharpe_of(a))
    # 常数比例缩放不改变夏普
    scaled = b * g["constant_scale"]
    assert float(bt.sharpe_of(scaled)) == pytest.approx(float(bt.sharpe_of(b)), rel=1e-12)
    assert out["causal"]["base"]["ann_vol"] is not None and out["vol_reduced"] == (out["vol_ratio_median"] <= 0.90)


@pytest.mark.slow
def test_compare_phase14_script_stays_in_indep_ai_and_prints_key_lines(landed_p14, capsys) -> None:
    from scripts.compare_phase14_g2 import main as cli
    root, _ = landed_p14
    assert T13.script_roots("compare_phase14_g2.py") <= T13.SHARED | {"src.indep_ai"} and "src.indep_ai" in T13.script_roots("compare_phase14_g2.py")
    assert cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "1500 passed"]) == 0
    out = root / cp.P14_OUT_DIR
    assert sorted(p.name for p in out.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 二次返工 V2-P1-3：配对发布的版本指针
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert all("daily" not in block and "series" not in block for block in data["runs"].values())
    assert "daily_returns" not in json.dumps(data["runs"])
    printed = capsys.readouterr().out
    assert "晋级判定（核心六项）" in printed and "Bootstrap G2-D 对 G2-0" in printed and "F1 2×2 独立崩盘防线效应" in printed
