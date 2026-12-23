"""阶段七风险平价三支柱精修的单元测试（docs/PHASE7_RISK_PARITY_SPEC.md 第 2、3 节、docs/TASK_BRIEF_PHASE7.md 第 1.C 节）。

覆盖：
1. **大盘体制门控做空**：BTC 4H 收盘的慢速 EMA 是严格因果的手算递推；门控只在 BTC 收在 EMA 下方时放行新空单，BTC 当根缺失或
   均线在预热期不放行，已有空单不强平；门控从不生效时与不开门控逐位相同；默认关闭时结果里没有门控键；
2. **停牌腿基差锚定**：永续腿停牌缺线而现货腿有效时，强平 / 减半 / 盯市价 = 现货价 × M × (1 + 最后有效基差) 的手算；两条腿都
   缺线或从未出现有效基差时退回最后有效 close；默认 ``last_close`` 与显式写出来逐位相同；
3. **独立波动率定仓**：高波动的 CTA 腿不再压低 OI 腿的 ``s_vol``；每个决策点的 ``s_vol`` 都等于用该支柱归因日收益的手算；资产负债表
   与三支柱归因恒等式误差 < 1e-12；默认 ``account`` 与显式写出逐位相同；
4. **零前视**：C3 / Y2 / T4 各三个截断点，篡改之后的永续 / 现货 / metrics / 资金费率，cutoff 及之前逐元素不变（误差为 0）；
5. 5 份配置与基线的差异锁定、已入库汇总逐字节回归、冒烟与命令行、横向对比、AST 四分支隔离。
"""
from __future__ import annotations

import ast
import copy
import datetime as dt
import json
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import needs_dev_window_reports
import yaml

from scripts.compare_phase7 import main as compare_cli
from scripts.run_phase4_cta import main as cta_cli
from scripts.run_phase5_carry import main as carry_cli
from scripts.run_phase6_tri_pillar import main as tri_cli
from src.carry import backtester as cb
from src.carry import pipeline as lv
from src.carry import signals as cs
from src.carry.report import yamlable
from src.carry.spot_data import PAIR_SCHEMA, SMOKE_HOURS, make_synthetic_markets
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.cta import signals as csig
from src.data.synthetic import make_synthetic_panel
from src.oi_rev import backtester as ob
from src.oi_rev import metrics_data as md
from src.oi_rev import pipeline as ov
from src.portfolio import compare_p6
from src.portfolio import compare_p7
from src.portfolio import pipeline as pp
from src.portfolio import tri_pillar as tp
from src.portfolio import tri_pipeline as tq
from test_phase4_cta import bar, breakdown, breakout, panel_from, signal_frame
from test_phase4_meta_ai import SHARED, imported_modules, src_roots
from test_phase5_carry import COST, FEE, HOUR, PERP, SPOT, T0, assert_identical, assert_tables_well_formed, many, make_bars, pair_trades, row, tamper
from test_phase5_carry import run as carry_run
from test_phase5_portfolio import five_pairs, hand_carry, hand_carry_inputs, hand_cta, hand_cta_inputs, no_btc, pair
from test_phase6_oi import LONG_SIGNAL, tamper_metrics
from test_phase6_tri_pillar import BRANCH_RULES, DETAILS, OI_DETAILS, fake_summary as fake_summary_p6, hand_oi, hand_oi_inputs, oi_signal
import landed_paths

BTC = "BTC/USDT:USDT"
SYM, OI_SYM = "S/USDT:USDT", "O/USDT:USDT"
OI = "oi_rev"  # 汇总里 OI 腿各统计的键名
UTC = dt.timezone.utc
C1_CONFIG = "configs/cta/p5_cta_c1_mature_r2.yaml"
C2_CONFIG = "configs/cta/p5_cta_c2_continuous.yaml"
Y1_CONFIG = "configs/carry/p5_carry_y1_baseline.yaml"
O2_CONFIG = "configs/oi_rev/p6_oirev_o2_long_only.yaml"
T2_CONFIG = "configs/portfolio/p6_port_t2_tri_pillar_o2.yaml"
C3_CONFIG = "configs/cta/p7_cta_c3_asym_short.yaml"
Y2_CONFIG = "configs/carry/p7_carry_y2_broad.yaml"
T3_CONFIG = "configs/portfolio/p7_port_t3_rp_base.yaml"
T4_CONFIG = "configs/portfolio/p7_port_t4_rp_full.yaml"
T5_CONFIG = "configs/portfolio/p7_port_t5_rp_long_cta.yaml"
P7_CONFIGS = (C3_CONFIG, Y2_CONFIG, T3_CONFIG, T4_CONFIG, T5_CONFIG)
ANCHORED = cb.CarryRules(suspended_perp_pricing=cb.BASIS_ANCHORED)
CTA_WEIGHT = 0.008 / (3.0 * 0.02)  # 手搭 CTA 腿的单笔权重：0.8% / (3 × 2%)，价格 100、ATR 2
OI_WEIGHT = 0.006 / (2.5 * 0.02)  # OI 腿单笔权重：0.6% / (2.5 × 2%)
NOTIONAL, QTY = 0.12, 0.0012  # 单支柱 Carry 缺省配额 12% × 初始净值 1.0，入场价 100 时的币数
ONE = ((PERP, SPOT, 1),)
T2_LEDGER = REPO_ROOT / "outputs/p6_port_t2_tri_pillar_o2/hourly_ledger.csv"
Y1_DIR = REPO_ROOT / "outputs/p5_carry_y1_baseline"
SUMMARY_FILES = ("summary.md", "summary.json", "config_snapshot.yaml")
DETAIL_KEYS = {"year", "n_hours", "n_entries", "n_exits", "avg_holding_hours", "avg_holding_days", "avg_spot_utilization", "max_spot_utilization",
               "sum_funding_pnl", "sum_fees"}


def load(config: str, run_id: str = "x") -> Any:
    loader = {"cta/": cp.load_cta_params, "carry/": lv.load_carry_params, "oi_rev/": ov.load_oi_params, "portfolio/": tq.load_tri_params}
    folder = next(key for key in loader if f"/{key}" in config)
    return loader[folder](load_config(config), run_id=run_id)


def redirected(config: str, tmp_path) -> dict[str, Any]:
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    return cfg


def flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def differences(base: Any, new: Any) -> dict[str, tuple[Any, Any]]:
    """两份解析后参数逐键比较，只列取值不同的键（运行信息类字段不计）。"""
    old, fresh = flatten(yamlable(asdict(base))), flatten(yamlable(asdict(new)))
    ignored = compare_p7.IGNORED_PARAM_KEYS
    return {
        key: (old.get(key), fresh.get(key)) for key in sorted(set(old) | set(fresh))
        if key.rsplit(".", 1)[-1] not in ignored and old.get(key) != fresh.get(key)
    }


def resolved_of(snapshot_text: str) -> dict[str, Any]:
    return yaml.safe_load(snapshot_text)["resolved"]


def at(ledger: pl.DataFrame, hour: int) -> dict[str, Any]:
    """逐小时账本（DataFrame）从账本起点数第 ``hour`` 小时的那一行。"""
    return ledger.row(hour, named=True)


# ======================================================================================
# 一、BTC 慢速 EMA 体制与大盘门控做空
# ======================================================================================
def test_btc_regime_is_a_strictly_causal_hand_computed_ema():
    rng = np.random.default_rng(3)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 60)))
    hours = [4 * k for k in range(60)]
    frame = signal_frame(BTC, [bar(hour, float(close), 0.0) for hour, close in zip(hours, closes, strict=True)])
    regime = csig.btc_regime(frame.sample(fraction=1.0, shuffle=True, seed=1), BTC, 5)  # 乱序输入也按柱闭合时刻排好
    assert regime.columns == ["bar_time", "close_time", "btc_close", "btc_ema_slow"] == list(csig.SHORT_GATE_COLUMNS)
    assert regime.height == 60 and regime["close_time"].to_list() == [T0 + hour * HOUR for hour in hours]
    assert regime["btc_close"].to_list() == closes.tolist()
    alpha, ema = 2.0 / 6.0, float(closes[0])  # adjust=False：首值取第一个观测，之后逐个观测递推；满 5 根才有值
    values = []  # values[k - 1]：第 k 个观测上的均线值
    for close in closes[1:]:
        ema = (1.0 - alpha) * ema + alpha * float(close)
        values.append(ema)
    expected = [None, None, None, None, *values[3:]]  # 前 4 个观测在预热期
    actual = regime["btc_ema_slow"].to_list()
    assert len(actual) == len(expected) == 60 and actual[:4] == [None] * 4
    np.testing.assert_allclose(actual[4:], expected[4:], rtol=1e-12, atol=0.0)
    long_ema = csig.btc_regime(signal_frame(BTC, [bar(4 * k, 100.0, 0.0) for k in range(130)]), BTC, 120)
    assert long_ema["btc_ema_slow"].null_count() == 119 and long_ema["btc_ema_slow"][-1] == 100.0  # 预热期恰好 119 根
    # 零前视：篡改第 100 小时之后闭合的柱，之前的行逐元素不变
    cut = T0 + 100 * HOUR
    shocked = frame.with_columns(pl.when(pl.col("close_time") > cut).then(pl.col("close") * 1.5).otherwise(pl.col("close")).alias("close"))
    assert_identical(csig.btc_regime(shocked, BTC, 5).filter(pl.col("close_time") <= cut), csig.btc_regime(frame, BTC, 5).filter(pl.col("close_time") <= cut))
    assert csig.btc_regime(shocked, BTC, 5)["btc_ema_slow"][-1] != pytest.approx(csig.btc_regime(frame, BTC, 5)["btc_ema_slow"][-1])
    assert csig.btc_regime(signal_frame(SYM, [bar(4, 100.0, 0.0)]), BTC, 4).height == 0  # 没有 BTC 的行：空表
    with pytest.raises(ValueError, match="ema_bars"):
        csig.btc_regime(frame, BTC, 1)


def gate_run(n_hours: int, symbols: dict[str, list], btc_closes: dict[int, float], *, gate: bool = True, ema_bars: int = 4, rules=None):
    """手搭行情上的离散 CTA：各合约价格恒为 100；``symbols`` 是 ``合约 -> 4H 信号柱``，``btc_closes`` 是 BTC 各 4H 柱的收盘价
    （``{闭合小时: 收盘}``，不在字典里的小时整根缺线）。返回 ``(结果, 信号表)``。"""
    end = T0 + (n_hours - 1) * HOUR
    flat = {hour: (100.0, 100.0, 100.0, 100.0, 0.0) for hour in range(n_hours)}
    names = [*symbols, BTC]
    panel = panel_from({name: dict(flat) for name in names}, start=T0)
    bars = cta.build_hourly_bars(panel, names, T0, end)
    signals = pl.concat([
        *(signal_frame(name, rows) for name, rows in symbols.items() if rows),
        signal_frame(BTC, [bar(hour, close, 0.0) for hour, close in sorted(btc_closes.items())]),
    ])
    rules = rules or cta.RuleParams(short_btc_regime_gate=gate, short_btc_ema_bars=ema_bars)
    result = cta.run_engine(bars, signals, {T0: list(symbols)}, rules, cta.SizingParams(), cta.EngineParams(btc_symbol=BTC), FEE)
    return result, signals


# EMA(4)：前 3 根预热；之后逐根 96.0 → 101.6 → 100.96 → 100.576 → 100.3456 → 100.20736（第 24 小时闭合的那根缺线）
GATE_CLOSES = {0: 100.0, 4: 100.0, 8: 100.0, 12: 90.0, 16: 110.0, 20: 100.0, 28: 100.0, 32: 100.0, 36: 100.0}
GATE_SYMBOLS = {  # 每个合约只在一个决策点上给出向下突破（或向上突破）
    "S1/USDT:USDT": [breakdown(12, 100.0)],  # BTC 90 < EMA 96：放行
    "S2/USDT:USDT": [breakdown(16, 100.0)],  # BTC 110 > EMA 101.6：拦下
    "S3/USDT:USDT": [breakdown(20, 100.0)],  # BTC 100 < EMA 100.96：放行
    "S4/USDT:USDT": [breakdown(24, 100.0)],  # BTC 当根缺线：拦下
    "L1/USDT:USDT": [breakout(16, 100.0)],  # 多单不看门控（BTC 站上均线时照常开仓）
}


def test_gate_only_opens_new_shorts_when_btc_closed_below_its_slow_ema_and_never_closes_existing_ones():
    gated, signals = gate_run(40, GATE_SYMBOLS, GATE_CLOSES)
    regime = csig.btc_regime(signals, BTC, 4)
    assert regime["close_time"].to_list() == [T0 + hour * HOUR for hour in sorted(GATE_CLOSES)]  # 缺线的那根没有行，不占位
    ema = regime["btc_ema_slow"].to_list()
    assert len(ema) == 9 and ema[:3] == [None] * 3
    np.testing.assert_allclose(ema[3:], [96.0, 101.6, 100.96, 100.576, 100.3456, 100.20736], rtol=1e-15)
    # 10 个决策点：预热期 3 个 + 缺线 1 个记“缺失”，5 个收在 EMA 下方，1 个在上方
    assert gated.short_gate == {"ema_bars": 4, "n_decisions": 10, "n_below": 5, "n_above": 1, "n_missing": 4, "n_blocked": 2}
    assert gated.entry_counts["n_candidates"] == 5 and gated.entry_counts["n_blocked_btc_regime"] == 2
    opened = gated.trades.select("symbol", "side", "entry_time", "weight", "is_open").sort("symbol")
    assert opened["symbol"].to_list() == ["L1/USDT:USDT", "S1/USDT:USDT", "S3/USDT:USDT"]  # S2（上方）与 S4（缺线）没有开仓
    assert opened["side"].to_list() == ["long", "short", "short"] and opened["is_open"].to_list() == [True] * 3
    assert opened["entry_time"].to_list() == [T0 + 16 * HOUR, T0 + 12 * HOUR, T0 + 20 * HOUR]  # 决策的下一小时开盘成交
    assert all(weight == pytest.approx(CTA_WEIGHT, rel=1e-15) for weight in opened["weight"])  # 放行的空单权重不被门控改动
    for hour, n_short in ((15, 1), (16, 1), (19, 1), (20, 2), (24, 2), (39, 2)):
        assert at(gated.ledger, hour)["n_short"] == n_short  # S1 在 BTC 站上均线的第 16 / 20 小时之后仍然持有
    assert set(gated.trades["exit_reason"]) == {cta.EXIT_OPEN}  # 三笔持仓到窗口结束都没平：门控不强平已有的空单
    assert gated.stops.sort("symbol")["stop"].to_list() == [94.0, 106.0, 106.0]  # 止损线 = 入场价 ∓ 3 × ATR(2)，价格恒为 100 时从未被触发
    # 关闭门控（缺省）：四个空单全部开出，结果里没有门控的键
    open_run, _ = gate_run(40, GATE_SYMBOLS, GATE_CLOSES, gate=False)
    assert open_run.short_gate is None and "n_blocked_btc_regime" not in open_run.entry_counts
    assert set(open_run.trades["symbol"]) == set(GATE_SYMBOLS) and open_run.trades.filter(pl.col("side") == "short").height == 4
    assert open_run.entry_counts["n_candidates"] == 5
    default_run, _ = gate_run(40, GATE_SYMBOLS, GATE_CLOSES, rules=cta.RuleParams())
    assert default_run.short_gate is None and default_run.ledger.equals(open_run.ledger) and default_run.trades.equals(open_run.trades)
    # 多头腿逐位不变
    assert gated.trades.filter(pl.col("side") == "long").equals(open_run.trades.filter(pl.col("side") == "long"))


def test_a_gate_that_never_binds_reproduces_the_ungated_run_bit_for_bit():
    falling = {4 * k: 100.0 - 5.0 * k for k in range(10)}  # BTC 一路下行：每根都收在慢速 EMA 下方
    gated, _ = gate_run(40, GATE_SYMBOLS, falling)
    ungated, _ = gate_run(40, GATE_SYMBOLS, falling, gate=False)
    assert gated.short_gate == {"ema_bars": 4, "n_decisions": 10, "n_below": 7, "n_above": 0, "n_missing": 3, "n_blocked": 0}
    assert_identical(gated.ledger, ungated.ledger) and assert_identical(gated.trades, ungated.trades)
    assert gated.entry_counts["n_blocked_btc_regime"] == 0 and gated.trades.height == 5


def test_missing_btc_bar_or_warm_up_ema_blocks_shorts_and_the_gate_needs_the_discrete_mode():
    no_btc, _ = gate_run(40, GATE_SYMBOLS, {})  # 信号表里根本没有 BTC 的行：每个决策点都记“缺失”
    assert no_btc.short_gate == {"ema_bars": 4, "n_decisions": 10, "n_below": 0, "n_above": 0, "n_missing": 10, "n_blocked": 4}
    assert no_btc.trades["symbol"].to_list() == ["L1/USDT:USDT"]  # 只剩多单
    flat_signals = signal_frame(BTC, [bar(4 * k, 100.0, 0.0) for k in range(10)])
    warm, _ = gate_run(40, GATE_SYMBOLS, {4 * k: 100.0 for k in range(10)}, ema_bars=120)  # 均线全程在预热期（EMA 为空）
    assert warm.short_gate["n_missing"] == 10 and warm.short_gate["n_blocked"] == 4 and warm.trades["symbol"].to_list() == ["L1/USDT:USDT"]
    index = cta._btc_gate_index(flat_signals, BTC, 120, T0)
    assert sorted(index) == [4 * k for k in range(10)] and index[0][0] == 100.0 and index[0][1] != index[0][1]  # 预热期记 NaN
    assert cta._btc_gate_index(signal_frame(SYM, [bar(4, 100.0, 0.0)]), BTC, 120, T0) == {}
    with pytest.raises(ValueError, match="short_btc_ema_bars"):
        cta.RuleParams(short_btc_ema_bars=1)
    with pytest.raises(ValueError, match="离散模式"):
        cta.RuleParams(short_btc_regime_gate=True, mode="continuous")
    cfg = load_config(C2_CONFIG)
    with pytest.raises(ValueError, match="离散模式"):  # 配置解析器同样拦下：连续模式不得开大盘门控
        cp.load_cta_params({**cfg, "rules": {**cfg["rules"], "short_btc_regime_gate": True}})


@pytest.fixture(scope="module")
def c3_world() -> SimpleNamespace:
    """合成面板上的 C3 全链路：月度币池 → 4H 信号（含 BTC 的慢速 EMA）→ 逐小时账本。"""
    params = load(C3_CONFIG, "unit_c3")
    panel = make_synthetic_panel(n_symbols=cp.SMOKE_SYMBOLS, n_hours=24 * (params.smoke_warmup_days + cp.SMOKE_OOS_DAYS), seed=params.seed)
    first, last = panel["timestamp"].min(), panel["timestamp"].max()
    params = replace(params, panel_start=first, panel_end=last, oos_start=first + dt.timedelta(days=params.smoke_warmup_days), oos_end=last)
    inputs, result = run_c3(panel, params)
    return SimpleNamespace(panel=panel, params=params, inputs=inputs, result=result, oos_start=params.oos_start)


def run_c3(panel: pl.DataFrame, params, rules=None):
    inputs = cp.prepare_cta_inputs(panel, params)
    result = cta.run_engine(
        inputs.bars, inputs.signals, inputs.members, rules or params.rules, params.sizing, params.engine, FEE,
        bar_hours=params.signals.bar_hours, continuous=params.continuous,
    )
    return inputs, result


@pytest.mark.slow
def test_c3_world_only_opens_shorts_in_the_below_regime_and_the_gate_changes_which_trades_exist(c3_world):
    result, inputs, params = c3_world.result, c3_world.inputs, c3_world.params
    gate = result.short_gate
    assert gate["ema_bars"] == 120 and gate["n_decisions"] == 828 and gate["n_decisions"] == gate["n_below"] + gate["n_above"] + gate["n_missing"]
    assert gate["n_missing"] == 0 and 0 < gate["n_below"] < gate["n_decisions"] and gate["n_blocked"] > 0
    index = cta._btc_gate_index(inputs.signals, BTC, 120, inputs.bars.start)
    assert len(index) >= 828 and all(value[1] == value[1] for value in index.values())  # 样本外窗口里均线早已走出预热期
    shorts = result.trades.filter(pl.col("side") == "short")
    assert shorts.height > 0
    for trade in shorts.to_dicts():  # 每一笔空单的决策时刻，BTC 都收在慢速 EMA 下方
        close, ema = index[int((trade["signal_time"] - inputs.bars.start) / HOUR)]
        assert close < ema
    # 门控关闭：开出的空单更多；多头腿的实际成交也会变（被拦下的空单不再占用持仓名额与额度，是路径依赖，不是规则改动）
    _, ungated = run_c3(c3_world.panel, params, replace(params.rules, short_btc_regime_gate=False))
    assert ungated.short_gate is None
    assert ungated.trades.filter(pl.col("side") == "short").height > shorts.height
    assert not ungated.trades.filter(pl.col("side") == "long").equals(result.trades.filter(pl.col("side") == "long"))


@pytest.mark.parametrize("cutoff_day, seed", [(30, 0), (70, 1), (110, 2)])
@pytest.mark.slow
def test_c3_world_zero_lookahead_at_three_cutoffs(c3_world, cutoff_day: int, seed: int):
    cutoff = c3_world.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H 决策点或月初上
    panel, future = tamper(c3_world.panel, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改全部行情与资金费率（含 BTC）
    assert future.any() and (~future).sum() > 0
    inputs, result = run_c3(panel, c3_world.params)
    closed = pl.col("close_time") <= cutoff
    assert_identical(inputs.signals.filter(closed), c3_world.inputs.signals.filter(closed))  # 得分、EMA …：cutoff 及之前闭合的柱逐位不变
    mine = cta._btc_gate_index(inputs.signals, BTC, 120, inputs.bars.start)
    theirs = cta._btc_gate_index(c3_world.inputs.signals, BTC, 120, c3_world.inputs.bars.start)
    assert {k: v for k, v in mine.items() if c3_world.oos_start + k * HOUR <= cutoff} == {
        k: v for k, v in theirs.items() if c3_world.oos_start + k * HOUR <= cutoff
    }
    assert inputs.pools.filter(pl.col("month_start") <= cutoff).equals(c3_world.inputs.pools.filter(pl.col("month_start") <= cutoff))
    kept = pl.col("timestamp") <= cutoff
    hours = int((cutoff - c3_world.oos_start) / HOUR) + 1
    assert result.ledger.filter(kept).height == hours == c3_world.result.ledger.filter(kept).height
    assert_identical(result.ledger.filter(kept), c3_world.result.ledger.filter(kept))
    done = pl.col("exit_time") < cutoff + HOUR
    assert result.trades.filter(done).height == c3_world.result.trades.filter(done).height > 0
    assert_identical(
        result.trades.filter(done).sort(["entry_time", "symbol"]), c3_world.result.trades.filter(done).sort(["entry_time", "symbol"]),
    )
    assert result.equity[-1] != c3_world.result.equity[-1]  # 正向对照：篡改确实改变了之后的世界


# ======================================================================================
# 二、停牌腿基差锚定
# ======================================================================================
def stale_legs(
    n_hours: int, pairs: tuple[tuple[str, str, int], ...], *, perp_price: float = 100.0, perp_valid=range(9), spot_rows=None, spot_missing=(),
) -> cb.PairBars:
    """原始面板行搭出的配对行情：永续只在 ``perp_valid`` 的小时里有成交（价格恒为 ``perp_price``，其余是零成交的停牌 K 线），
    现货按 ``spot_rows``（``小时 -> 价格``，整根 K 线平盘）成交、``spot_missing`` 里的小时整根缺线。前 8 小时的资金费率足够开仓。"""
    stamps = [T0 + dt.timedelta(hours=hour) for hour in range(n_hours)]
    n = len(pairs)
    perp = pl.DataFrame({
        "symbol": [p for p, _, _ in pairs for _ in range(n_hours)], "timestamp": stamps * n,
        "open": [perp_price] * (n_hours * n), "high": [perp_price] * (n_hours * n), "low": [perp_price] * (n_hours * n),
        "close": [perp_price] * (n_hours * n),
        "funding_rate": [0.0005 if hour < 8 else 0.0 for _ in pairs for hour in range(n_hours)],
        "quote_volume": [1e6 if hour in perp_valid else 0.0 for _ in pairs for hour in range(n_hours)],
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    rows = spot_rows or {hour: 100.0 for hour in range(n_hours)}
    hours = [hour for hour in sorted(rows) if hour not in spot_missing]
    spot = pl.DataFrame({
        "spot_symbol": [s for _, s, _ in pairs for _ in hours], "timestamp": [stamps[hour] for _ in pairs for hour in hours],
        "open": [rows[hour] for _, _, _ in pairs for hour in hours], "high": [rows[hour] for _, _, _ in pairs for hour in hours],
        "low": [rows[hour] for _, _, _ in pairs for hour in hours], "close": [rows[hour] for _, _, _ in pairs for hour in hours],
        "quote_volume": [1e6] * len(hours) * n,
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    pairs_frame = pl.DataFrame(
        {"perp_symbol": [p for p, _, _ in pairs], "spot_symbol": [s for _, s, _ in pairs], "multiplier": [m for _, _, m in pairs]}, schema=PAIR_SCHEMA
    )
    return cs.build_pair_bars(perp, spot, pairs_frame, T0, T0 + (n_hours - 1) * HOUR)


RALLY = {hour: 100.0 for hour in range(40)}  # 现货：前 20 小时 100，第 20~32 小时 110，第 33 小时起 130
RALLY.update({hour: 110.0 for hour in range(20, 33)})
RALLY.update({hour: 130.0 for hour in range(33, 40)})


def test_stale_perp_leg_marks_and_closes_at_the_basis_anchored_price_while_the_default_is_last_close():
    bars = stale_legs(40, ONE, perp_price=101.0, spot_rows=RALLY)  # 第 8 小时入场：现货 100、永续 101（基差 1%）；第 9 小时起永续停牌
    anchored = carry_run(bars, rules=ANCHORED)
    last = carry_run(bars)
    explicit = carry_run(bars, rules=cb.CarryRules(suspended_perp_pricing=cb.LAST_CLOSE))
    # 盯市：第 20 小时现货涨到 110，停牌的永续空头盯在 110 × (1 + 1%) = 111.1 上——对冲组合的权益只动了基差那一小块
    at_20, at_19 = row(anchored, 20), row(anchored, 19)
    assert at_20["spot_mv"] == pytest.approx(NOTIONAL * 1.1, rel=1e-15) and at_20["n_pairs"] == 1
    assert at_20["perp_upnl"] == pytest.approx(QTY * (101.0 - 111.1), rel=1e-15) and at_19["perp_upnl"] == pytest.approx(0.0, abs=1e-15)
    assert at_20["equity"] - at_19["equity"] == pytest.approx(-NOTIONAL * 0.10 * 0.01, rel=1e-9)
    old_20, old_19 = row(last, 20), row(last, 19)
    assert old_20["perp_upnl"] == 0.0 and old_20["equity"] - old_19["equity"] == pytest.approx(0.012, rel=1e-12)  # 旧口径：现货的浮盈没有对应的空头浮亏
    # 强平：停牌满 24 小时后的第 33 小时开盘，现货腿按真实开盘价 130 卖出，永续腿按 130 × (1 + 1%) = 131.3 买回
    closing = anchored.fills.filter(pl.col("action") == "close").sort("leg")
    assert closing["time"].unique().to_list() == [T0 + 33 * HOUR] and set(closing["reason"]) == {cb.EXIT_STALE}
    assert closing["leg"].to_list() == ["perp", "spot"] and closing["price"].to_list() == [pytest.approx(131.3, rel=1e-15), 130.0]
    assert closing["priced_by"].to_list() == [cb.BASIS_ANCHORED, "open"] and closing["qty"].to_list() == [pytest.approx(QTY, rel=1e-15)] * 2
    trade = anchored.trades.row(0, named=True)
    assert (trade["exit_time"], trade["exit_reason"], trade["exit_spot_price"], trade["exit_perp_price"]) == (
        T0 + 33 * HOUR, cb.EXIT_STALE, 130.0, pytest.approx(131.3, rel=1e-15),
    )
    assert trade["spot_pnl"] == pytest.approx(QTY * 30.0, rel=1e-15) and trade["perp_pnl"] == pytest.approx(QTY * (101.0 - 131.3), rel=1e-15)
    assert trade["spot_pnl"] + trade["perp_pnl"] == pytest.approx(-NOTIONAL * 0.30 * 0.01, rel=1e-12)  # 对冲之后只剩 1% 基差 × 30% 涨幅的偏差
    assert trade["fee_perp_close"] == pytest.approx(QTY * 131.3 * COST.fee_perp_one_way, rel=1e-15)  # 紧急平仓按 Taker 费率、以锚定价的名义计费
    assert anchored.counts["n_exit_stale"] == 1 and anchored.equity[-1] < 1.0
    # 旧口径（最后有效 close = 101）：同一场景下现货腿 30 个价位的盈利没有对应的永续亏损，凭空多出 3.6% 的“对冲收益”
    old = last.trades.row(0, named=True)
    assert (old["exit_perp_price"], old["spot_pnl"], old["perp_pnl"]) == (101.0, pytest.approx(QTY * 30.0, rel=1e-15), 0.0)
    assert old["fee_perp_close"] == pytest.approx(QTY * 101.0 * COST.fee_perp_one_way, rel=1e-15) and last.equity[-1] > 1.0
    assert set(last.fills.filter(pl.col("action") == "close")["priced_by"].to_list()) == {"last_close", "open"}
    # 缺省口径就是 last_close：显式写出来逐位相同
    assert cb.CarryRules().suspended_perp_pricing == cb.LAST_CLOSE == "last_close" and cb.SUSPENDED_PRICING == ("last_close", "basis_anchored")
    assert_identical(explicit.ledger, last.ledger) and assert_identical(explicit.trades, last.trades) and explicit.fills.equals(last.fills)
    assert explicit.counts == last.counts


def test_anchored_pricing_applies_the_multiplier_and_falls_back_to_last_close_without_a_live_leg_or_a_basis():
    ten = (("1000X/USDT:USDT", "X/USDT", 10),)
    spot = {hour: price / 10.0 for hour, price in RALLY.items()}  # 现货 10 ↔ 永续 101（M × 现货 = 100，基差仍是 1%）
    result = carry_run(stale_legs(40, ten, perp_price=101.0, spot_rows=spot), rules=ANCHORED)
    closing = result.fills.filter(pl.col("action") == "close").sort("leg")
    assert closing["price"].to_list() == [pytest.approx(131.3, rel=1e-15), 13.0]  # 13 × M(10) × (1 + 1%)
    assert closing["priced_by"].to_list() == [cb.BASIS_ANCHORED, "open"]
    assert closing["qty"].to_list() == [pytest.approx(0.0012, rel=1e-12), pytest.approx(0.012, rel=1e-12)]  # 永续张数 = 现货币数 / M
    trade = result.trades.row(0, named=True)
    assert trade["spot_pnl"] == pytest.approx(0.036, rel=1e-12) and trade["perp_pnl"] == pytest.approx(-0.03636, rel=1e-12)
    # 两条腿都缺线（现货第 30 小时起也停了）：强平的现货腿按最后有效收盘价 110，永续腿沿用最后那次锚定盯市价 110 × 1.01 = 111.1
    both = carry_run(stale_legs(40, ONE, perp_price=101.0, spot_rows=RALLY, spot_missing=range(30, 40)), rules=ANCHORED)
    closing = both.fills.filter(pl.col("action") == "close").sort("leg")
    assert closing["price"].to_list() == [pytest.approx(111.1, rel=1e-15), 110.0] and set(closing["priced_by"].to_list()) == {"last_close"}
    assert closing["time"].unique().to_list() == [T0 + 33 * HOUR]
    # 建仓之后还没出现过有效基差（手改行情数组）：没有锚，退回最后有效 close，与缺省口径逐位相同
    raw = stale_legs(40, ONE, perp_price=101.0, spot_rows=RALLY)
    no_basis = replace(raw)
    object.__setattr__(no_basis, "basis", np.where(np.arange(40) >= 8, np.nan, raw.basis))
    anchored, default = carry_run(no_basis, rules=ANCHORED), carry_run(no_basis)
    assert set(anchored.fills.filter(pl.col("action") == "close")["priced_by"].to_list()) == {"last_close", "open"}
    assert_identical(anchored.ledger, default.ledger) and assert_identical(anchored.trades, default.trades)


def test_margin_guard_halves_a_suspended_pair_at_the_anchored_price():
    spot = {hour: 100.0 for hour in range(60)}  # 5 个配对；永续停牌后现货在第 30 小时涨到 130
    spot.update({hour: 130.0 for hour in range(30, 60)})
    bars = stale_legs(60, five_pairs(), perp_price=101.0, spot_rows=spot)
    anchored, last = carry_run(bars, rules=ANCHORED), carry_run(bars)
    # 第 30 小时盘后：5 个停牌的永续空头按锚定价盯市，浮亏 5 × 0.0012 × (131.3 − 101)；期货保证金权益跌破 30% 警戒线
    at_30 = row(anchored, 30)
    open_fees = 5 * (NOTIONAL * COST.spot_one_way + QTY * 101.0 * COST.fee_perp_one_way)
    assert at_30["perp_upnl"] == pytest.approx(-5 * QTY * 30.3, rel=1e-15) and at_30["margin_guard"] is True
    assert at_30["futures_equity"] == pytest.approx(1.0 - 5 * NOTIONAL - open_fees - 5 * QTY * 30.3, rel=1e-12)
    assert at_30["carry_perp_notional"] == pytest.approx(5 * QTY * 131.3, rel=1e-15)
    assert at_30["margin_ratio"] == pytest.approx(at_30["futures_equity"] / at_30["carry_perp_notional"], rel=1e-15) and at_30["margin_ratio"] < 0.30
    assert row(last, 30)["perp_upnl"] == 0.0 and row(last, 30)["margin_guard"] is False and last.ledger.filter(pl.col("margin_guard")).height == 0
    # 第 31 小时开盘全部配对减半：现货腿按真实开盘价 130 卖出，永续腿按 130 × (1 + 1%) = 131.3 买回
    halves = anchored.fills.filter(pl.col("action") == "halve").sort(["perp_symbol", "leg"])
    assert halves.height == 10 and halves["time"].unique().to_list() == [T0 + 31 * HOUR] and anchored.counts["n_halvings"] == 5
    assert set(halves.filter(pl.col("leg") == "perp")["priced_by"].to_list()) == {cb.BASIS_ANCHORED}
    assert set(halves.filter(pl.col("leg") == "spot")["priced_by"].to_list()) == {"open"}
    assert halves["price"].to_list() == [pytest.approx(131.3, rel=1e-15), 130.0] * 5
    assert halves["qty"].to_list() == [pytest.approx(QTY / 2, rel=1e-15)] * 10
    assert row(anchored, 31)["carry_n_halvings"] == 5 and row(anchored, 31)["n_pairs"] == 5
    closing = anchored.fills.filter(pl.col("action") == "close").sort(["perp_symbol", "leg"])
    assert closing.height == 10 and closing["time"].unique().to_list() == [T0 + 33 * HOUR]
    assert set(closing.filter(pl.col("leg") == "perp")["priced_by"].to_list()) == {cb.BASIS_ANCHORED}
    assert closing["price"].to_list() == [pytest.approx(131.3, rel=1e-15), 130.0] * 5
    assert anchored.trades["n_halvings"].unique().to_list() == [1]


def suspend(perp: pl.DataFrame, symbol: str, start: dt.datetime, days: int) -> pl.DataFrame:
    """让永续 ``symbol`` 从 ``start`` 起 ``days`` 天零成交（停牌），现货面板不动。"""
    stop = start + dt.timedelta(days=days)
    return perp.with_columns(*[
        pl.when((pl.col("symbol") == symbol) & (pl.col("timestamp") >= start) & (pl.col("timestamp") < stop)).then(0.0).otherwise(pl.col(name)).alias(name)
        for name in ("volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume")
    ])


def pick_suspension(trades: pl.DataFrame, oos_start: dt.datetime) -> tuple[str, dt.datetime]:
    """挑一个样本外开头就入场、持有超过 7 天的配对：入场 2 天后让它的永续停牌。"""
    held = trades.filter(
        (pl.col("entry_time") < oos_start + dt.timedelta(days=9)) & (pl.col("exit_time") > pl.col("entry_time") + dt.timedelta(days=7))
    )
    assert held.height >= 1
    first = held.sort(["entry_time", "perp_symbol"]).row(0, named=True)
    return first["perp_symbol"], first["entry_time"] + dt.timedelta(days=2)


def anchored_closes(result: cb.CarryResult, symbol: str) -> pl.DataFrame:
    return result.fills.filter((pl.col("perp_symbol") == symbol) & (pl.col("priced_by") == cb.BASIS_ANCHORED)).sort("leg")


@pytest.fixture(scope="module")
def y2_world() -> SimpleNamespace:
    """合成双市场上的 Y2 全链路，并把一个已持有配对的永续人为停牌 10 天（现货照常交易）。"""
    params = load(Y2_CONFIG, "unit_y2")
    perp, spot = make_synthetic_markets(n_symbols=40, n_hours=SMOKE_HOURS, seed=7)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    params = replace(params, panel_start=first, panel_end=last, oos_start=first + dt.timedelta(days=200), oos_end=last)
    base = lv.prepare_carry_inputs(perp, spot, params)
    symbol, start = pick_suspension(
        cb.run_carry_backtest(base.bars, base.pools, params.rules, params.account, params.cost.at(FEE)).trades, params.oos_start
    )
    perp = suspend(perp, symbol, start, 10)
    inputs = lv.prepare_carry_inputs(perp, spot, params)
    result = cb.run_carry_backtest(inputs.bars, inputs.pools, params.rules, params.account, params.cost.at(FEE))
    return SimpleNamespace(perp=perp, spot=spot, params=params, inputs=inputs, result=result, symbol=symbol, start=start, oos_start=params.oos_start)


@pytest.mark.slow
def test_y2_world_prices_the_suspended_perp_leg_off_the_live_spot(y2_world):
    fills, bars = anchored_closes(y2_world.result, y2_world.symbol), y2_world.inputs.bars
    assert fills["leg"].to_list() == ["perp"] and fills["action"].to_list() == ["close"] and fills["reason"].to_list() == [cb.EXIT_STALE]
    j, hour = bars.pair_index[y2_world.symbol], int((y2_world.start - bars.start) / HOUR)
    assert bars.perp_valid[j, hour - 1] and not bars.perp_valid[j, hour] and bars.spot_valid[j, hour]  # 停牌前一根两条腿都有效、现货一直有效
    spot_leg = y2_world.result.fills.filter(
        (pl.col("perp_symbol") == y2_world.symbol) & (pl.col("leg") == "spot") & (pl.col("time") == fills["time"][0])
    )
    assert spot_leg["priced_by"].to_list() == ["open"] and fills["time"][0] == y2_world.start + dt.timedelta(days=1)
    expected = spot_leg["price"][0] * float(bars.multipliers[j]) * (1.0 + bars.basis[j, hour - 1])  # 真实开盘价 × M × (1 + 最后有效基差)
    assert fills["price"][0] == pytest.approx(expected, rel=1e-12)
    assert fills["price"][0] != pytest.approx(bars.perp_close[j, hour - 1])  # 不是停牌前的最后有效 close
    # 同一份停牌行情用 Y1 的旧口径回放：永续腿按停牌前的最后有效 close 买回，账本与之不同
    old = cb.run_carry_backtest(
        y2_world.inputs.bars, y2_world.inputs.pools, replace(y2_world.params.rules, suspended_perp_pricing=cb.LAST_CLOSE),
        y2_world.params.account, y2_world.params.cost.at(FEE),
    )
    old_fill = old.fills.filter(  # 停牌结束后这个配对还会重新入场、正常离场：这里只看那次停牌强平
        (pl.col("perp_symbol") == y2_world.symbol) & (pl.col("leg") == "perp") & (pl.col("reason") == cb.EXIT_STALE)
    )
    assert old_fill["priced_by"].to_list() == ["last_close"] and old_fill["price"][0] == pytest.approx(bars.perp_close[j, hour - 1], rel=1e-15)
    assert old_fill["time"][0] == fills["time"][0] and not old.ledger.equals(y2_world.result.ledger)


@pytest.mark.parametrize("cutoff_day, seed", [(40, 0), (70, 1), (100, 2)])
@pytest.mark.slow
def test_y2_world_zero_lookahead_at_three_cutoffs(y2_world, cutoff_day: int, seed: int):
    cutoff = y2_world.oos_start + dt.timedelta(days=cutoff_day, hours=13)  # 不落在 8H 决策点或月初上
    perp, _ = tamper(y2_world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改（停牌的零成交行篡改后仍是零成交）
    spot, _ = tamper(y2_world.spot, cutoff + HOUR, seed + 100, funding=False)
    inputs = lv.prepare_carry_inputs(perp, spot, y2_world.params)
    result = cb.run_carry_backtest(inputs.bars, inputs.pools, y2_world.params.rules, y2_world.params.account, y2_world.params.cost.at(FEE))
    first = int((cutoff + HOUR - y2_world.oos_start) / HOUR)
    assert inputs.universes.filter(pl.col("month_start") <= cutoff).equals(y2_world.inputs.universes.filter(pl.col("month_start") <= cutoff))
    for name in ("perp_open", "perp_close", "spot_open", "spot_close", "funding", "ann_fund_7d", "ann_fund_3d", "basis"):
        np.testing.assert_array_equal(getattr(inputs.bars, name)[:, :first], getattr(y2_world.inputs.bars, name)[:, :first], err_msg=name)
    kept = pl.col("timestamp") <= cutoff
    assert result.ledger.filter(kept).height == first
    assert_identical(result.ledger.filter(kept), y2_world.result.ledger.filter(kept))
    done = pl.col("exit_time") < cutoff + HOUR  # 基差锚定的那次强平发生在第 3 天，早于每一个 cutoff：整条记录逐位不变
    assert y2_world.result.trades.filter(done).height >= 3
    assert result.trades.filter(done).height == y2_world.result.trades.filter(done).height
    assert_identical(
        result.trades.filter(done).sort(["perp_symbol", "entry_time"]), y2_world.result.trades.filter(done).sort(["perp_symbol", "entry_time"]),
    )
    time = pl.col("time") <= cutoff
    assert result.fills.filter(time).filter(pl.col("priced_by") == cb.BASIS_ANCHORED).height == 1
    assert_identical(result.fills.filter(time), y2_world.result.fills.filter(time))
    assert result.equity[-1] != y2_world.result.equity[-1]


def write_carry_details(result: cb.CarryResult, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    result.trades.write_csv(folder / "trades.csv")
    result.ledger.write_csv(folder / "hourly_ledger.csv")
    return folder


def test_yearly_detail_tallies_entries_by_entry_year_and_the_years_flows(tmp_path):
    start = dt.datetime(2024, 12, 30, tzinfo=UTC)  # 账本 5 天：2024 年 48 小时、2025 年 72 小时

    def offset(moment: dt.datetime) -> int:
        return int((moment - T0) / HOUR)

    entry_a = dt.datetime(2024, 12, 31, 6, tzinfo=UTC)
    entry_b = dt.datetime(2024, 12, 31, 18, tzinfo=UTC)
    entry_c = dt.datetime(2025, 1, 1, 10, tzinfo=UTC)
    entry_d = dt.datetime(2024, 12, 30, 12, tzinfo=UTC)
    trades = pair_trades([
        ("A/USDT:USDT", offset(entry_a), offset(entry_a + 48 * HOUR), 0.0, 0.0, False, 0),  # 2024 年入场、2025 年离场
        ("B/USDT:USDT", offset(entry_b), offset(entry_b + 240 * HOUR), 0.0, 0.0, True, 0),  # 2024 年入场、期末未平仓
        ("C/USDT:USDT", offset(entry_c), offset(entry_c + 24 * HOUR), 0.0, 0.0, False, 0),  # 2025 年入场、2025 年离场
        ("D/USDT:USDT", offset(entry_d), offset(entry_a + 4 * HOUR), 0.0, 0.0, False, 0),  # 2024 年入场（持仓 22 小时）、2024 年离场
    ])
    hours = [start + hour * HOUR for hour in range(120)]
    ledger = pl.DataFrame({
        "timestamp": hours,
        "carry_fees_spot": [0.001 if stamp.year == 2024 else 0.0 for stamp in hours],
        "carry_fees_perp": [0.002 if stamp.year == 2025 else 0.0 for stamp in hours],
        "carry_funding_pnl": [0.01 if stamp == hours[3] else 0.03 if stamp in (hours[60], hours[61]) else 0.0 for stamp in hours],
        "spot_weight": [0.5 if stamp.year == 2024 else 0.25 for stamp in hours],
    })
    assert lv.yearly_detail(ledger, trades) == [  # 开仓段数按开仓年度、已平仓段数按离场年度；平均持仓只看该年开仓的配对
        {"year": 2024, "n_hours": 48, "n_entries": 3, "n_exits": 1, "avg_holding_hours": 310.0 / 3.0, "avg_holding_days": pytest.approx(310.0 / 72.0),
         "avg_spot_utilization": 0.5, "max_spot_utilization": 0.5, "sum_funding_pnl": 0.01, "sum_fees": pytest.approx(0.048, abs=1e-15)},
        {"year": 2025, "n_hours": 72, "n_entries": 1, "n_exits": 2, "avg_holding_hours": 24.0, "avg_holding_days": 1.0,
         "avg_spot_utilization": 0.25, "max_spot_utilization": 0.25, "sum_funding_pnl": pytest.approx(0.06, abs=1e-15),
         "sum_fees": pytest.approx(0.144, abs=1e-15)},
    ]
    assert lv.yearly_detail(ledger.head(0), trades.head(0)) == []
    # 本地明细补算：同一份账本与逐配对记录经 CSV 往返后结果相同
    result = carry_run(make_bars(24 * 400, pairs=many(3)))  # 跨 2024 / 2025 两个年度
    direct = lv.yearly_detail(result.ledger, result.trades)
    assert [entry["year"] for entry in direct] == [2024, 2025]
    roundtrip = compare_p7.y1_yearly_detail(write_carry_details(result, tmp_path / "y1"))
    for mine, theirs in zip(roundtrip, direct, strict=True):
        assert mine["year"] == theirs["year"] and mine["n_hours"] == theirs["n_hours"]
        assert mine["n_entries"] == theirs["n_entries"] and mine["n_exits"] == theirs["n_exits"]
        for key in ("avg_holding_days", "avg_spot_utilization", "max_spot_utilization", "sum_funding_pnl", "sum_fees"):
            if theirs[key] is None:  # 该年没有开仓：平均持仓为空
                assert mine[key] is None, key
            else:
                assert mine[key] == pytest.approx(theirs[key], rel=1e-9, abs=1e-15), key
    with pytest.raises(FileNotFoundError, match="Y1 的本地明细"):
        compare_p7.y1_yearly_detail(tmp_path / "missing")


# ======================================================================================
# 三、三支柱独立波动率定仓
# ======================================================================================
VOL_N = 24 * 30
CTA_SIZING = cta.SizingParams(vol_target_ann=0.10, vol_lookback_days=10, vol_min_days=10)
OI_SIZING = ob.OiSizing(vol_target_ann=0.10, vol_lookback_days=10, vol_min_days=10)


def zigzag(hour: int) -> float:
    """CTA 腿合约的价格：第 1 天起隔日在 100 与 105 之间跳变（止损线 94 不会被触发）。"""
    return 105.0 if hour >= 24 and (hour // 24) % 2 == 1 else 100.0


def vol_run(mode: str) -> tp.TriPillarResult:
    end = T0 + (VOL_N - 1) * HOUR
    panel = panel_from({SYM: {hour: (zigzag(hour),) * 4 + (0.0,) for hour in range(VOL_N)}}, start=T0)
    inputs = cp.CtaInputs(
        pools=pl.DataFrame(), members={T0: [SYM]}, signals=signal_frame(SYM, [breakout(4, 100.0, score=0.5)]),
        bars=cta.build_hourly_bars(panel, [SYM], T0, end), btc_bars=cta.build_hourly_bars(panel, [], T0, end), btc_ret=no_btc(),
    )
    return tp.run_tri_pillar(
        inputs, hand_cta(end, cta.RuleParams(), CTA_SIZING), hand_carry_inputs(make_bars(VOL_N, pairs=(pair(SYM),))),
        hand_carry(end, cb.AccountParams(max_futures_leverage=2.2)), COST,
        hand_oi_inputs(VOL_N, [oi_signal(288, OI_SYM, **LONG_SIGNAL)], (OI_SYM,)), replace(hand_oi(end), sizing=OI_SIZING),
        cta_cost=FEE, oi_cost=FEE, s_vol_source=mode,
    )


def hand_scale(ledger: pl.DataFrame, days: range) -> tuple[float, float]:
    """账户日收益的年化波动（只看 ``days`` 里那些完整日）与对应的缩放因子，全部由公式手算。"""
    start_equity = at(ledger, 8)["equity"]  # CTA（第 4 小时）与 Carry（第 8 小时）都建完仓、价格还是 100 时的权益
    closes = {day: start_equity + CTA_WEIGHT * (zigzag(24 * day + 23) - 100.0) / 100.0 for day in (days[0] - 1, *days)}
    returns = [closes[day] / closes[day - 1] - 1.0 for day in days]
    sigma = float(np.std(returns, ddof=1)) * np.sqrt(365.0)
    return sigma, min(max(0.10 / sigma, 0.5), 1.5)


def at_decision(history: pl.DataFrame, hour: int) -> dict[str, Any]:
    return history.filter(pl.col("timestamp") == T0 + hour * HOUR).row(0, named=True)


@pytest.fixture(scope="module")
def vol_world() -> SimpleNamespace:
    return SimpleNamespace(account=vol_run("account"), pillar=vol_run("pillar"))


def test_pillar_mode_sizes_the_oi_leg_by_its_own_volatility_instead_of_the_accounts(vol_world):
    account, pillar = vol_world.account, vol_world.pillar
    assert_identical(account.ledger.head(288), pillar.ledger.head(288))  # OI 腿第 288 小时（第 12 天 0 点）决策之前，两种模式逐位相同
    sigma, scale = hand_scale(account.ledger, range(2, 12))  # 回看 10 天：第 2~11 天；CTA 的隔日跳动让账户日收益隔日 ±0.67%
    assert 0.5 < scale < 1.5 and scale == pytest.approx(0.10 / sigma, rel=1e-15) and sigma == pytest.approx(0.1338, abs=1e-4)
    account_row, pillar_row = at_decision(account.oi_result.vol_history, 288), at_decision(pillar.oi_result.vol_history, 288)
    assert account_row["n_days"] == pillar_row["n_days"] == 12
    assert (account_row["vol_ann"], account_row["scale"]) == (pytest.approx(sigma, rel=1e-12), pytest.approx(scale, rel=1e-12))
    assert (pillar_row["vol_ann"], pillar_row["scale"]) == (0.0, 1.0)  # OI 腿自己还没有任何盈亏：年化波动为 0，缩放因子取 1
    by_account, by_pillar = account.oi_result.trades.row(0, named=True), pillar.oi_result.trades.row(0, named=True)
    assert by_account["weight"] == pytest.approx(OI_WEIGHT * scale, rel=1e-12)  # 旧口径：被 CTA 的高波动压到 0.75 倍
    assert by_pillar["weight"] == pytest.approx(OI_WEIGHT, rel=1e-15)  # 不再乘账户口径的缩放因子
    cta_row = at_decision(pillar.cta_result.vol_history, 288)
    assert cta_row["scale"] == pytest.approx(0.10 / cta_row["vol_ann"], rel=1e-15) and cta_row["scale"] < 1.0  # CTA 腿自己波动大：两条腿各有各的 s_vol
    assert at_decision(pillar.oi_result.vol_history, 0)["scale"] == 1.0 and at_decision(pillar.oi_result.vol_history, 0)["n_days"] == 0


def pillar_daily_returns(ledger: pl.DataFrame, pillar: str) -> list[float]:
    """由账本重建某一支柱的归因日收益：当日损益 / 前一日收盘总权益（首日的前值取初始净值 1.0）。"""
    dates = ledger["timestamp"].dt.date()
    last = (dates != dates.shift(-1)).fill_null(True)
    closes = ledger.filter(last)
    pnl = tp.pillar_series(ledger, pillar).filter(last).to_numpy()
    equity = closes["equity"].to_numpy()
    return ((pnl - np.r_[0.0, pnl[:-1]]) / np.r_[1.0, equity[:-1]]).tolist()


def test_pillar_returns_match_the_ledger_and_every_decision_scale_is_the_hand_recomputation(vol_world):
    result, ledger = vol_world.pillar, vol_world.pillar.ledger
    check = tp.account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    daily = tp.daily_pillar_returns(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert daily.height == 30
    account_return = (daily["equity"] / daily["equity"].shift(1).fill_null(1.0) - 1.0).to_numpy()
    np.testing.assert_allclose(  # 三条支柱的归因日收益之和 = 账户日收益
        (daily["cta_ret"] + daily["carry_ret"] + daily["oi_ret"]).to_numpy(), account_return, rtol=0.0, atol=1e-12
    )
    for pillar, history, sizing, scale in (
        ("cta", result.cta_result.vol_history, CTA_SIZING, cta.vol_scale), ("oi", result.oi_result.vol_history, OI_SIZING, ob.vol_scale),
    ):
        returns = pillar_daily_returns(ledger, pillar)
        np.testing.assert_array_equal(returns, daily[f"{pillar}_ret"].to_numpy())
        assert history.height == VOL_N // 4
        for record in history.iter_rows(named=True):  # 每个决策点：只用此前已结束的完整日，缩放因子 = 该腿自己的 vol_scale
            n_days, ann, factor = scale(returns[: int((record["timestamp"] - T0) / HOUR) // 24], sizing)
            assert (n_days, factor) == (record["n_days"], record["scale"])
            assert ann == record["vol_ann"] or (np.isnan(ann) and np.isnan(record["vol_ann"]))
    block = tp.vol_parity_block(
        ledger, s_vol_source="pillar", initial_equity=1.0,
        cta={"history": result.cta_result.vol_history, "sizing": CTA_SIZING, "avg_weight": 0.13},
        oi={"history": result.oi_result.vol_history, "sizing": OI_SIZING, "avg_weight": 0.12},
    )
    assert block["s_vol_source"] == "pillar" and block["n_days"] == 30
    for pillar in tp.PILLARS:
        returns = np.array(pillar_daily_returns(ledger, pillar))
        assert block[pillar]["ann_vol"] == pytest.approx(float(np.std(returns, ddof=1)) * np.sqrt(365.0), rel=1e-12)
    assert sum(block[pillar]["vol_contribution"] for pillar in tp.PILLARS) == pytest.approx(1.0, abs=1e-12)
    assert block["cta"]["n_decisions"] == block["oi"]["n_decisions"] == 180 and block["cta"]["n_decisions_warmup"] == 60
    assert block["cta"]["avg_scale_warm"] == pytest.approx(float(np.mean(result.cta_result.vol_history["scale"][60:].to_numpy())), rel=1e-15)
    assert block["cta"]["min_scale"] == float(result.cta_result.vol_history["scale"].min()) and block["oi"]["max_scale"] == 1.5
    assert block["cta"]["avg_weight"] == 0.13 and block["oi"]["avg_weight"] == 0.12
    assert set(block["carry"]) == {"ann_vol", "vol_contribution"} and block["carry"]["ann_vol"] < block["cta"]["ann_vol"]
    # account 模式下由账户权益序列离线重算的 s_vol 历史，与两条腿引擎自己记下的历史逐位相同（T2† 补算的依据）
    for history, sizing, scale in (
        (vol_world.account.cta_result.vol_history, CTA_SIZING, cta.vol_scale), (vol_world.account.oi_result.vol_history, OI_SIZING, ob.vol_scale),
    ):
        offline = tp.vol_history_from_equity(
            vol_world.account.timestamps, vol_world.account.equity, initial_equity=1.0, bar_hours=4, vol_scale=partial(scale, sizing=sizing),
        )
        assert offline.columns == history.columns and offline.equals(history)


def test_account_mode_is_the_default_and_the_day_bookkeeping_follows_the_engine_rule():
    end = T0 + 95 * HOUR
    legs = (hand_cta_inputs(96, [bar(4, 100.0, 0.0)]), hand_cta(end, cta.RuleParams()), hand_carry_inputs(make_bars(96, pairs=(pair(SYM),))),
            hand_carry(end, cb.AccountParams()), COST)
    oi_args = (hand_oi_inputs(96, [oi_signal(4, **LONG_SIGNAL)]), hand_oi(end))
    default = tp.run_tri_pillar(*legs, *oi_args, cta_cost=FEE, oi_cost=FEE)
    explicit = tp.run_tri_pillar(*legs, *oi_args, cta_cost=FEE, oi_cost=FEE, s_vol_source="account")
    assert_identical(default.ledger, explicit.ledger) and default.oi_result.vol_history.equals(explicit.oi_result.vol_history)
    plain = tp.TriPillarAccount(None, cb.AccountParams(), None)
    assert plain.s_vol_source == "account" and plain.pillar_daily_returns is None
    assert plain.pillar_returns("cta") is None and plain.pillar_returns("oi") is None
    with pytest.raises(ValueError, match="s_vol_source"):
        tp.TriPillarAccount(None, cb.AccountParams(), None, s_vol_source="weird")
    with pytest.raises(ValueError, match="s_vol_source"):
        tp.run_tri_pillar(*legs, *oi_args, cta_cost=FEE, oi_cost=FEE, s_vol_source="weird")
    with pytest.raises(ValueError, match="只用于挂了 OI 腿"):
        tp.run_tri_pillar(*legs, None, None, cta_cost=FEE, s_vol_source="pillar")
    with pytest.raises(ValueError, match="离散 CTA"):
        tp.run_tri_pillar(legs[0], replace(legs[1], rules=cta.RuleParams(mode="continuous")), *legs[2:], *oi_args, cta_cost=FEE, oi_cost=FEE,
                          s_vol_source="pillar")
    # 日界记账与单支柱引擎同一条规则：不从 00:00 起的头一天不算；窗口的最后一个小时即使不到 23:00 也按日界处理（当天从 00:00 起才算）。
    # 48 小时的窗口从 08:00 起：第 1 天只有 16 个小时，第 2 天完整，第 3 天只有 00:00–07:00
    start = T0 + 8 * HOUR
    account = tp.TriPillarAccount(None, cb.AccountParams(), None, s_vol_source="pillar", n_hours=48)

    def book(offset: int, cta_flow: float, cta_float: float, oi_flow: float, equity: float) -> None:
        account._book_pillar_day(start + offset * HOUR, offset, {
            "equity": equity, "cta_realized_pnl": cta_flow, "cta_funding_pnl": 0.0, "cta_fees": 0.0, "cta_unrealized": cta_float,
            "oi_realized_pnl": oi_flow, "oi_funding_pnl": 0.0, "oi_fees": 0.0, "oi_unrealized": 0.0,
        })

    for offset in range(16):  # 第 1 天 08:00–23:00：不完整，只记前值（CTA 0.014、OI 0.002、权益 1.016）
        book(offset, 0.010 if offset == 3 else 0.0, 0.004, 0.002 if offset == 5 else 0.0, 1.016)
    assert account.pillar_returns("cta") == [] and account.pillar_returns("oi") == []
    for offset in range(16, 40):  # 第 2 天（完整）：CTA 累计损益 0.014 → 0.020，OI 0.002 → 0.001；分母是前一日收盘权益 1.016
        book(offset, 0.002 if offset == 20 else 0.0, 0.008, -0.001 if offset == 30 else 0.0, 1.025)
    assert account.pillar_returns("cta") == [pytest.approx(0.006 / 1.016, rel=1e-15)]
    assert account.pillar_returns("oi") == [pytest.approx(-0.001 / 1.016, rel=1e-15)]
    for offset in range(40, 48):  # 第 3 天 00:00–07:00：窗口在此结束，按日界处理（当天从 00:00 起）；CTA 的浮盈再涨 0.005
        book(offset, 0.0, 0.013, 0.0, 1.030)
    assert account.pillar_returns("cta") == [pytest.approx(0.006 / 1.016, rel=1e-15), pytest.approx(0.005 / 1.025, rel=1e-15)]
    assert account.pillar_returns("oi") == [pytest.approx(-0.001 / 1.016, rel=1e-15), 0.0]


@pytest.fixture(scope="module")
def tri_world() -> SimpleNamespace:
    """T4 配置的合成三支柱世界（各支柱独立波动率定仓 + 大盘门控 + 宽池套利），并把一个已持有配对的永续人为停牌 10 天。"""
    params = load(T4_CONFIG, "unit_t4")
    perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
    perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    spot = spot.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    warm = dt.timedelta(days=params.carry.smoke_warmup_days)
    params = replace(
        params,
        cta=replace(params.cta, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
        carry=replace(params.carry, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
        oi=replace(params.oi, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
    )
    _, base = run_tri(perp, spot, md.make_synthetic_metrics(perp, seed=params.seed), params)  # 先在没停牌的行情上跑一遍，只为挑一个持有的配对
    symbol, start = pick_suspension(base.carry_result.trades, params.carry.oos_start)
    perp = suspend(perp, symbol, start, 10)
    metrics = md.make_synthetic_metrics(perp, seed=params.seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
    inputs, result = run_tri(perp, spot, metrics, params)
    return SimpleNamespace(
        perp=perp, spot=spot, metrics=metrics, params=params, inputs=inputs, result=result, symbol=symbol, start=start, oos_start=params.carry.oos_start,
    )


def run_tri(perp: pl.DataFrame, spot: pl.DataFrame, metrics: pl.DataFrame, params) -> tuple[SimpleNamespace, tp.TriPillarResult]:
    cost = params.carry.cost.at(FEE)
    cta_inputs, carry_inputs = cp.prepare_cta_inputs(perp, params.cta), lv.prepare_carry_inputs(perp, spot, params.carry)
    oi_inputs = ov.prepare_oi_inputs(perp, metrics, params.oi)
    result = tp.run_tri_pillar(
        cta_inputs, params.cta, carry_inputs, params.carry, cost, oi_inputs, params.oi, cta_cost=FEE, oi_cost=FEE, s_vol_source=params.s_vol_source,
    )
    return SimpleNamespace(cta=cta_inputs, carry=carry_inputs, oi=oi_inputs, cost=cost), result


@pytest.mark.slow
def test_tri_world_keeps_every_identity_and_books_each_leg_by_its_own_returns(tri_world):
    result, ledger, params = tri_world.result, tri_world.result.ledger, tri_world.params
    check = tp.account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    assert result.cta_result.trades.filter(pl.col("side") == "short").height > 0 and result.oi_result.trades.height > 0
    gate = result.cta_result.short_gate
    assert gate["n_blocked"] > 0 and gate["n_missing"] == 0 and gate["n_decisions"] == gate["n_below"] + gate["n_above"]
    fills = anchored_closes(result.carry_result, tri_world.symbol)
    assert fills["leg"].to_list() == ["perp"] and fills["reason"].to_list() == [cb.EXIT_STALE]
    for leg, history, sizing, scale in (
        ("cta", result.cta_result.vol_history, params.cta.sizing, cta.vol_scale), ("oi", result.oi_result.vol_history, params.oi.sizing, ob.vol_scale),
    ):
        returns = pillar_daily_returns(ledger, leg)
        assert history.height > 100
        for record in history.iter_rows(named=True):  # 每个决策点：只用该腿在此前已结束的完整日上的归因日收益
            n_days, ann, factor = scale(returns[: int((record["timestamp"] - tri_world.oos_start) / HOUR) // 24], sizing)
            assert (n_days, factor) == (record["n_days"], record["scale"])
    block = tp.vol_parity_block(
        ledger, s_vol_source="pillar", initial_equity=1.0,
        cta={"history": result.cta_result.vol_history, "sizing": params.cta.sizing, "avg_weight": 0.1},
        oi={"history": result.oi_result.vol_history, "sizing": params.oi.sizing, "avg_weight": 0.1},
    )
    assert sum(block[pillar]["vol_contribution"] for pillar in tp.PILLARS) == pytest.approx(1.0, abs=1e-12)
    assert block["cta"]["vol_target_ann"] == block["oi"]["vol_target_ann"] == 0.10 and block["n_days"] > 100
    assert 0.0 < block["oi"]["vol_contribution"] < 1.0 and 0.0 < block["carry"]["vol_contribution"] < 1.0


@pytest.mark.parametrize("cutoff_day, seed", [(30, 0), (60, 1), (90, 2)])
@pytest.mark.slow
def test_tri_world_zero_lookahead_at_three_cutoffs(tri_world, cutoff_day: int, seed: int):
    cutoff = tri_world.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H / 8H 决策点或月初上
    perp, _ = tamper(tri_world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    spot, _ = tamper(tri_world.spot, cutoff + HOUR, seed + 100, funding=False)  # 以及现货行情
    metrics = tamper_metrics(tri_world.metrics, cutoff + HOUR, seed + 200)  # 以及 metrics
    inputs, result = run_tri(perp, spot, metrics, tri_world.params)
    world = tri_world.result
    first = int((cutoff + HOUR - tri_world.oos_start) / HOUR)
    kept = pl.col("timestamp") <= cutoff
    assert result.ledger.filter(kept).height == first
    assert_identical(result.ledger.filter(kept), world.ledger.filter(kept))
    stamp = pl.col("month_start") <= cutoff
    assert inputs.carry.universes.filter(stamp).equals(tri_world.inputs.carry.universes.filter(stamp))
    assert inputs.cta.pools.filter(stamp).equals(tri_world.inputs.cta.pools.filter(stamp))
    assert inputs.oi.universes.filter(stamp).equals(tri_world.inputs.oi.universes.filter(stamp))
    shut = pl.col("close_time") <= cutoff
    assert_identical(inputs.oi.signals.filter(shut), tri_world.inputs.oi.signals.filter(shut))
    mine = cta._btc_gate_index(inputs.cta.signals, BTC, 120, inputs.cta.bars.start)
    theirs = cta._btc_gate_index(tri_world.inputs.cta.signals, BTC, 120, tri_world.inputs.cta.bars.start)
    assert {k: v for k, v in mine.items() if tri_world.oos_start + k * HOUR <= cutoff} == {
        k: v for k, v in theirs.items() if tri_world.oos_start + k * HOUR <= cutoff
    }
    done = pl.col("exit_time") < cutoff + HOUR
    closed_before_cutoff = 0
    for mine_trades, theirs_trades in (
        (result.carry_result.trades, world.carry_result.trades), (result.cta_result.trades, world.cta_result.trades),
        (result.oi_result.trades, world.oi_result.trades),
    ):
        key = "perp_symbol" if "perp_symbol" in mine_trades.columns else "symbol"
        closed_before_cutoff += theirs_trades.filter(done).height  # 风险平价下 CTA 腿在最早的 cutoff 前可以一笔都还没平
        assert mine_trades.filter(done).height == theirs_trades.filter(done).height
        assert_identical(mine_trades.filter(done).sort([key, "entry_time"]), theirs_trades.filter(done).sort([key, "entry_time"]))
    assert closed_before_cutoff >= 2
    time = pl.col("time") <= cutoff
    assert result.carry_result.fills.filter(time).filter(pl.col("priced_by") == cb.BASIS_ANCHORED).height == 1  # 锚定强平早于 cutoff
    assert_identical(result.carry_result.fills.filter(time), world.carry_result.fills.filter(time))
    until = pl.col("timestamp") <= cutoff
    assert_identical(result.cta_result.vol_history.filter(until), world.cta_result.vol_history.filter(until))  # s_vol 只看已结束的完整日
    assert_identical(result.oi_result.vol_history.filter(until), world.oi_result.vol_history.filter(until))
    assert result.equity[-1] != world.equity[-1]


# ======================================================================================
# 四、配置：五份锁定配置与基线只差规格书列出的常数
# ======================================================================================
C3_VS_C1 = {"rules.short_btc_regime_gate": (False, True)}
Y2_VS_Y1 = {
    "rules.entry_ann_fund_3d": (0.15, 0.08), "rules.entry_ann_fund_7d": (0.15, 0.08), "rules.exit_ann_fund_7d": (0.05, 0.02),
    "rules.max_positions": (5, 6), "rules.min_hold_hours": (72, 168), "rules.pair_spot_weight": (0.12, 0.10),
    "rules.suspended_perp_pricing": ("last_close", "basis_anchored"), "universe.min_perp_adv_usd": (50_000_000, 30_000_000),
    "universe.min_spot_adv_usd": (20_000_000, 15_000_000), "universe.top_n": (15, 30),
}
T3_VS_T2 = {
    "s_vol_source": ("account", "pillar"), "cta.sizing.max_gross_leverage": (0.90, 0.75), "cta.sizing.risk_per_trade": (0.008, 0.005),
    "cta.sizing.vol_target_ann": (0.18, 0.10), "oi.sizing.max_gross_leverage": (0.60, 0.90), "oi.sizing.max_single_weight": (0.15, 0.18),
    "oi.sizing.risk_per_trade": (0.006, 0.008), "oi.sizing.vol_target_ann": (0.12, 0.10),
}
T4_VS_T3 = {
    "cta.rules.short_btc_regime_gate": (False, True), **{f"carry.{key}": value for key, value in Y2_VS_Y1.items() if key != "rules.pair_spot_weight"},
    "carry.rules.pair_spot_weight": (0.09, 0.08), "carry.rules.max_total_spot_weight": (0.45, 0.48),
}
T5_VS_T4 = {"cta.rules.allow_short": (True, False), "cta.rules.short_btc_regime_gate": (True, False)}
EXPECTED_DIFF_KEYS = {
    "C3 vs C1": sorted(C3_VS_C1), "Y2 vs Y1": sorted(Y2_VS_Y1), "T3 vs T2": sorted(T3_VS_T2), "T4 vs T3": sorted(T4_VS_T3), "T5 vs T4": sorted(T5_VS_T4),
}


@pytest.mark.parametrize(
    "base_config, config, expected",
    [(C1_CONFIG, C3_CONFIG, C3_VS_C1), (Y1_CONFIG, Y2_CONFIG, Y2_VS_Y1), (T2_CONFIG, T3_CONFIG, T3_VS_T2), (T3_CONFIG, T4_CONFIG, T4_VS_T3),
     (T4_CONFIG, T5_CONFIG, T5_VS_T4)],
    ids=["C3 vs C1", "Y2 vs Y1", "T3 vs T2", "T4 vs T3", "T5 vs T4"],
)
def test_phase7_configs_differ_from_their_baselines_only_where_the_spec_says(base_config: str, config: str, expected: dict):
    assert differences(load(base_config), load(config)) == expected
    for path in (base_config, config):
        text = (REPO_ROOT / path).read_text(encoding="utf-8").lower()
        assert "macro" not in text and "e:\\" not in text and "c:\\" not in text and "http" not in text and "api_key" not in text, path


@pytest.mark.parametrize("code", ["C1", "Y1", "O2", "T2"])
def test_resolved_params_of_a_committed_run_are_read_from_its_config_snapshot(code: str):
    run = next(entry for entry in compare_p7.RUNS if entry.code == code)
    mine = compare_p7.resolved_params(run, REPO_ROOT)
    expected = flatten(yamlable(asdict(load(f"{run.folder.replace('reports', 'configs')}/{run.run_id}.yaml"))))
    def keep(mapping: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in mapping.items() if key.rsplit(".", 1)[-1] not in compare_p7.IGNORED_PARAM_KEYS}

    assert keep(mine) == keep(expected)


def test_phase7_configs_carry_the_locked_constants_and_the_legs_match_the_single_pillar_runs():
    c1, c3, y1, y2, o2 = load(C1_CONFIG), load(C3_CONFIG), load(Y1_CONFIG), load(Y2_CONFIG), load(O2_CONFIG)
    t2, t3, t4, t5 = load(T2_CONFIG), load(T3_CONFIG), load(T4_CONFIG), load(T5_CONFIG)
    assert c3.rules == replace(c1.rules, short_btc_regime_gate=True) and c3.rules.short_btc_ema_bars == 120 and c3.rules.mode == "discrete"
    assert c1.rules.short_btc_regime_gate is False and c1.rules.short_btc_ema_bars == 120 and c3.sizing == c1.sizing
    assert "大盘门控做空（EMA120）" in cp.config_line(c3) and "大盘门控" not in cp.config_line(c1)
    y2_rules = cb.CarryRules(
        entry_ann_fund_7d=0.08, entry_ann_fund_3d=0.08, exit_ann_fund_7d=0.02, exit_ann_fund_3d=0.0, min_hold_hours=168, max_positions=6,
        pair_spot_weight=0.10, max_total_spot_weight=0.60, suspended_perp_pricing="basis_anchored",
    )
    assert y2.rules == y2_rules and y2.universe == replace(y1.universe, top_n=30, min_perp_adv_usd=30_000_000, min_spot_adv_usd=15_000_000)
    assert y2.universe.ratio_min == 0.85 and y2.universe.ratio_max == 1.15 and y2.universe.min_list_bars == 4320 and y2.universe.max_missing_ratio == 0.05
    assert y1.rules == replace(y2_rules, entry_ann_fund_7d=0.15, entry_ann_fund_3d=0.15, exit_ann_fund_7d=0.05, min_hold_hours=72, max_positions=5,
                               pair_spot_weight=0.12, suspended_perp_pricing="last_close")
    assert y2.signals == y1.signals and y2.account == y1.account and y2.cost == y1.cost
    assert (y2.account.max_futures_leverage, y2.account.margin_ratio_floor) == (2.2, 0.30)
    assert y2.audit_by_year and not y1.audit_by_year and y2.audit_concentration and y2.n_months == y1.n_months == 36
    assert "停牌腿基差锚定定价" in lv.config_line(y2) and "停牌腿基差锚定定价" not in lv.config_line(y1)
    for tri in (t3, t4, t5):  # 风险平价常数与账户级闸门
        assert tri.s_vol_source == "pillar" and tri.cta.sizing == cta.SizingParams(
            risk_per_trade=0.005, max_coin_weight=0.25, max_gross_leverage=0.75, min_alloc_weight=0.05, vol_target_ann=0.10,
        ) and tri.oi.sizing == ob.OiSizing(risk_per_trade=0.008, max_single_weight=0.18, vol_target_ann=0.10, max_gross_leverage=0.90)
        assert (tri.carry.account.max_futures_leverage, tri.carry.account.margin_ratio_floor) == (2.2, 0.30)
        assert tri.n_months == 36 and tri.audit_concentration and tri.oi.rules == o2.rules and tri.carry.cost == y2.cost
        assert "各支柱独立波动率定仓（CTA 目标 10%、OI_Rev 目标 10%）" in tq.config_line(tri)
        assert "各支柱独立波动率定仓" not in tq.config_line(replace(tri, s_vol_source="account"))
        for leg in (tri.cta, tri.carry, tri.oi):
            for name in ("panel_start", "panel_end", "oos_start", "oos_end"):
                assert getattr(leg, name) == getattr(y1, name), name
    assert t2.s_vol_source == "account" and "各支柱独立波动率定仓" not in tq.config_line(t2)
    assert t2.cta.sizing == replace(t3.cta.sizing, vol_target_ann=0.18, risk_per_trade=0.008, max_gross_leverage=0.90)
    assert t2.oi.sizing == replace(t3.oi.sizing, vol_target_ann=0.12, risk_per_trade=0.006, max_single_weight=0.15, max_gross_leverage=0.60)
    # 三条腿与单支柱实验的关系
    assert t3.cta.rules == c1.rules and t3.carry.rules == replace(y1.rules, pair_spot_weight=0.09, max_total_spot_weight=0.45)
    assert t4.cta.rules == c3.rules and t4.carry.rules == replace(y2.rules, pair_spot_weight=0.08, max_total_spot_weight=0.48)
    assert t5.cta.rules == replace(c1.rules, allow_short=False) and t5.carry.rules == t4.carry.rules and differences(t4.oi, t5.oi) == {}
    assert t3.carry.rules.suspended_perp_pricing == "last_close" and t4.carry.rules.suspended_perp_pricing == "basis_anchored"
    for tri in (t3, t4, t5):
        assert tri.cta.sizing == t3.cta.sizing and tri.oi.sizing == t3.oi.sizing and tri.cta.universe == c1.universe
    assert t3.carry.universe == y1.universe and t4.carry.universe == y2.universe
    assert t5.carry.universe == y2.universe and t3.carry.signals == y1.signals and t4.carry.signals == y2.signals
    for config in P7_CONFIGS:  # 分支配置里不得有 macro 段、网址与密钥
        text = (REPO_ROOT / config).read_text(encoding="utf-8").lower()
        assert "macro" not in text and "http" not in text and "api_key" not in text, config
    assert "纯多头" in tq.config_line(t5) and "纯多头" not in tq.config_line(t4) and "BTC 收在 EMA120 之下才开空单" in tq.config_line(t4)
    assert "BTC 收在 EMA120 之下才开空单" not in tq.config_line(t3)
    assert "停牌腿基差锚定定价" in tq.config_line(t4) and "停牌腿基差锚定定价" in tq.config_line(t5)
    assert "停牌腿基差锚定定价" not in tq.config_line(t3)


def test_phase7_switches_are_rejected_when_misconfigured_and_pruned_from_old_snapshots():
    cfg = load_config(T2_CONFIG)
    assert tq.load_tri_params({**cfg, "portfolio": {"s_vol_source": "pillar"}}).s_vol_source == "pillar"
    assert tq.load_tri_params(cfg).s_vol_source == "account"
    with pytest.raises(ValueError, match="s_vol_source"):
        tq.load_tri_params({**cfg, "portfolio": {"s_vol_source": "weird"}})
    with pytest.raises(ValueError, match="不认识"):
        tq.load_tri_params({**cfg, "portfolio": {"s_vol": "pillar"}})
    with pytest.raises(ValueError, match="不认识"):
        tq.load_tri_params({**cfg, "portfolio": {"s_vol_source": "pillar"}, "macro": {"file": "x.parquet"}})
    with pytest.raises(ValueError, match="需要配置 oi_rev 段"):
        tq.load_tri_params({**cfg, "oi_rev": None, "portfolio": {"s_vol_source": "pillar"}})
    with pytest.raises(ValueError, match="suspended_perp_pricing"):
        cb.CarryRules(suspended_perp_pricing="anchored")
    with pytest.raises(ValueError, match="不认识"):
        lv.load_carry_params({**load_config(Y1_CONFIG), "rules": {**load_config(Y1_CONFIG)["rules"], "suspended_pricing": "x"}})
    with pytest.raises(ValueError, match="不认识"):
        cp.load_cta_params({**load_config(C1_CONFIG), "rules": {**load_config(C1_CONFIG)["rules"], "btc_gate": True}})
    # 可选字段：未启用时不写进配置快照的 resolved 段，已入库实验的快照因此逐字节不变
    c1_resolved, c3_resolved = cp.prune_optional(yamlable(asdict(load(C1_CONFIG)))), cp.prune_optional(yamlable(asdict(load(C3_CONFIG))))
    assert "short_btc_regime_gate" not in c1_resolved["rules"] and "short_btc_ema_bars" not in c1_resolved["rules"]
    assert c3_resolved["rules"]["short_btc_regime_gate"] is True and c3_resolved["rules"]["short_btc_ema_bars"] == 120
    y1_resolved, y2_resolved = lv.resolved_params(load(Y1_CONFIG)), lv.resolved_params(load(Y2_CONFIG))
    assert "suspended_perp_pricing" not in y1_resolved["rules"] and "audit_by_year" not in y1_resolved
    assert y2_resolved["rules"]["suspended_perp_pricing"] == "basis_anchored" and y2_resolved["audit_by_year"] is True
    t3_resolved, t4_resolved = tq._resolved(load(T3_CONFIG).cta), tq._resolved(load(T4_CONFIG).cta)
    assert "short_btc_regime_gate" not in t3_resolved["rules"]  # 离散模式的 mode 取值照旧写进快照
    assert t4_resolved["rules"]["short_btc_regime_gate"] is True and t4_resolved["rules"]["short_btc_ema_bars"] == 120


def test_by_year_audit_is_an_optional_run_flag():
    cfg = load_config(Y1_CONFIG)
    assert lv.load_carry_params(cfg).audit_by_year is False
    assert lv.load_carry_params({**cfg, "run": {**cfg["run"], "audit_by_year": True}}).audit_by_year is True
    assert lv.load_carry_params({**cfg, "run": {**cfg["run"], "audit_by_year": "yes"}}).audit_by_year is True  # 与 audit_concentration 同一条规则：取真值


# ======================================================================================
# 五、编排与命令行冒烟
# ======================================================================================
@pytest.mark.parametrize("config, gated", [(C1_CONFIG, False), (C3_CONFIG, True)])
@pytest.mark.slow
def test_cta_smoke_writes_the_gate_section_only_when_the_gate_is_on(tmp_path, config: str, gated: bool):
    summary = cp.run_phase4_cta(redirected(config, tmp_path), smoke=True, run_id="unit_smoke", console=cp.make_console())
    assert summary["smoke"] and ("short_gate" in summary) == gated
    out_dir = tmp_path / "outputs" / "unit_smoke"
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    rules = resolved_of((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))["rules"]
    assert ("大盘体制门控做空" in text) == gated and ("阶段七" in text) == gated
    assert ("short_btc_regime_gate" in rules) == gated and ("short_btc_ema_bars" in rules) == gated
    assert summary["legs"]["long"]["n_trades"] > 0 and summary["legs"]["short"]["n_trades"] > 0
    assert_tables_well_formed(text) and not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    if gated:
        gate = summary["short_gate"]
        assert gate["ema_bars"] == 120 and gate["n_decisions"] == gate["n_below"] + gate["n_above"] + gate["n_missing"]
        assert gate["n_blocked"] > 0 and gate["n_missing"] == 0 and rules["short_btc_regime_gate"] is True and rules["short_btc_ema_bars"] == 120
        assert "大盘门控做空（EMA120）" in summary["config_line"] and "4H 决策点：总数 / BTC 收在 EMA 下方" in text


@pytest.mark.slow
def test_cta_cli_smoke_test(capsys):
    assert cta_cli(["--smoke-test", "--no-save", "--config", C3_CONFIG]) == 0
    assert "冒烟模式" in capsys.readouterr().out


@pytest.mark.parametrize("config, audited", [(Y1_CONFIG, False), (Y2_CONFIG, True)])
@pytest.mark.slow
def test_carry_smoke_writes_the_by_year_detail_only_when_it_is_asked_for(tmp_path, config: str, audited: bool):
    summary = lv.run_phase5_carry(redirected(config, tmp_path), smoke=True, run_id="unit_smoke", console=lv.make_quiet_console())
    assert ("yearly_detail" in summary) == audited and summary["trades"]["n_trades"] > 0
    out_dir = tmp_path / "outputs" / "unit_smoke"
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    resolved = resolved_of((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert ("分年度明细" in text) == audited and ("suspended_perp_pricing" in resolved["rules"]) == audited
    assert ("audit_by_year" in resolved) == audited and ("停牌腿基差锚定定价" in summary["config_line"]) == audited
    assert ("阶段七" in text) == audited
    assert_tables_well_formed(text) and not (tmp_path / "reports").exists()
    if audited:
        detail = summary["yearly_detail"]
        assert [entry["year"] for entry in detail] == [2024]
        assert sum(entry["n_hours"] for entry in detail) == summary["window"]["n_hours"]  # 逐小时账本每个小时恰好记在一个年度里
        assert sum(entry["n_entries"] for entry in detail) == summary["trades"]["n_trades"] + summary["trades"]["n_open_end"]
        assert all(set(entry) == DETAIL_KEYS for entry in detail)


@pytest.mark.slow
def test_carry_cli_smoke_test(capsys):
    assert carry_cli(["--smoke-test", "--no-save", "--config", Y2_CONFIG]) == 0
    assert "冒烟模式" in capsys.readouterr().out


@pytest.mark.parametrize("config, gate, anchored, long_only", [
    (T2_CONFIG, False, False, False), (T3_CONFIG, False, False, False), (T4_CONFIG, True, True, False), (T5_CONFIG, False, True, True),
])
@pytest.mark.slow
def test_tri_pillar_smoke_adds_the_phase7_sections_only_in_pillar_mode(tmp_path, config: str, gate: bool, anchored: bool, long_only: bool):
    summary = tq.run_phase6_tri_pillar(redirected(config, tmp_path), smoke=True, run_id="unit_smoke", console=lv.make_quiet_console())
    pillar = config != T2_CONFIG
    assert ("vol_parity" in summary) == pillar and ("short_gate" in summary) == gate
    out_dir = tmp_path / "outputs" / "unit_smoke"
    assert sorted(path.name for path in out_dir.iterdir()) == sorted([*tq.REPORT_FILES, *DETAILS, *OI_DETAILS, *(["cta_vol_scale_history.csv"] if pillar else [])])
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    resolved = resolved_of((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    for title in ("样本外表现", "费率压力测试", "三支柱收益归因", "账户与保证金", "分年度净值倍数与三支柱贡献", "Gate 3 正式判定"):
        assert title in text, title
    assert_tables_well_formed(text) and not (tmp_path / "reports").exists()
    if pillar:
        block = summary["vol_parity"]
        assert block["s_vol_source"] == "pillar" and block["n_days"] == summary["metrics"]["n_days"]
        assert sum(block[leg]["vol_contribution"] for leg in tp.PILLARS) == pytest.approx(1.0, abs=1e-12)
        assert block["cta"]["vol_target_ann"] == block["oi"]["vol_target_ann"] == 0.10
        assert block["cta"]["avg_weight"] == summary["trades"]["cta"]["avg_weight"] and block["oi"]["avg_weight"] == summary["trades"][OI]["avg_weight"]
        assert resolved["portfolio"] == {"s_vol_source": "pillar"} and "阶段七风险平价统一账户三支柱组合样本外报告" in text
        assert "Gate 3 正式判定（基准成本档，docs/PHASE7_RISK_PARITY_SPEC.md 验收门槛）" in text
        assert "各支柱独立波动率定仓诊断（基准成本档，docs/PHASE7_RISK_PARITY_SPEC.md 2.3）" in text
        assert "CTA 腿多空分腿与大盘门控（基准成本档，已平仓）" in text and "OI 反转腿：离场方式与多空分腿" in text
        assert ("门控 · 被拦下的空头候选开仓数" in text) == gate
        assert ("short_btc_regime_gate" in resolved["cta"]["rules"]) == gate
        assert ("suspended_perp_pricing" in resolved["carry"]["rules"]) == anchored
        assert resolved["cta"]["rules"]["allow_short"] is (not long_only)
        legs = summary["cta_legs"]  # 合成三支柱冒烟行情里 CTA 腿只有空单能平仓（阶段六的 T1 / T2 冒烟也是如此）
        assert legs["long"]["n_trades"] + legs["short"]["n_trades"] == summary["trades"]["cta"]["n_trades"]
        if long_only:
            assert legs["long"]["n_trades"] == legs["short"]["n_trades"] == 0 and "纯多头" in summary["config_line"]
        else:
            assert legs["short"]["n_trades"] > 0 and legs["long"]["n_trades"] == 0
        if gate:
            assert summary["short_gate"]["n_blocked"] > 0 and resolved["cta"]["rules"]["short_btc_regime_gate"] is True
    else:  # T2（account 模式）：键集、小节、文件与标题都与阶段六相同
        assert "portfolio" not in resolved and "s_vol_source" not in resolved and "阶段六统一账户三支柱组合样本外报告" in text
        assert "Gate 3 正式判定（基准成本档，docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节）" in text
        assert "独立波动率定仓" not in text and "CTA 腿多空分腿与大盘门控" not in text and "阶段七" not in text


@pytest.mark.slow
def test_tri_pillar_cli_smoke_test(capsys):
    for config in (T3_CONFIG, T4_CONFIG, T5_CONFIG):
        assert tri_cli(["--smoke-test", "--no-save", "--config", config]) == 0
    out = capsys.readouterr().out
    assert out.count("冒烟模式") == 3 and out.count("统一账户逐小时联合回放") == 3


# ======================================================================================
# 六、已入库汇总的逐字节回归
# ======================================================================================
LOADERS = {"cta": cp.load_cta_params, "carry": lv.load_carry_params, "oi_rev": ov.load_oi_params}
WRITERS = {"cta": cp._write_summary_files, "carry": lv._write_summary_files, "oi_rev": ov._write_summary_files,
           "p5_port": pp._write_summary_files, "p6_port": tq._write_summary_files}
OLD_RUNS = (
    "p5_cta_c1_mature_r2", "p5_cta_c2_continuous", "p5_carry_y1_baseline", "p6_oirev_o1_baseline", "p6_oirev_o2_long_only",
    "p5_port_p1_carry_c1", "p5_port_p2_carry_c2", "p6_port_t1_tri_pillar_o1", "p6_port_t2_tri_pillar_o2",
)
PHASE7_RUNS = ("p7_cta_c3_asym_short", "p7_carry_y2_broad", "p7_port_t3_rp_base", "p7_port_t4_rp_full", "p7_port_t5_rp_long_cta")


def run_parts(run_id: str) -> tuple[str, Path, Any, Any]:
    """run_id → (reports/ 下的目录名, 配置文件, 参数解析器, 汇总写出函数)。"""
    folder = next(path.name for path in (REPO_ROOT / "configs").iterdir() if (path / f"{run_id}.yaml").exists())
    kind = "p6_port" if run_id.startswith(("p6_port", "p7_port")) else "p5_port" if run_id.startswith("p5_port") else folder  # p6_port = 三支柱写出函数
    return folder, REPO_ROOT / "configs" / folder / f"{run_id}.yaml", (tq.load_tri_params if kind == "p6_port" else pp.load_portfolio_params
                                                                       if kind == "p5_port" else LOADERS[folder]), WRITERS[kind]


def run_folder(run_id: str) -> str:
    return f"reports/{run_parts(run_id)[0]}/{run_id}"


OLD_FOLDERS = tuple(run_folder(run_id) for run_id in OLD_RUNS)
PHASE7_FOLDERS = tuple(run_folder(run_id) for run_id in PHASE7_RUNS)


def normalized(path: Path) -> bytes:
    """换行统一为 LF，再把任意检出目录下的仓内绝对路径归一成仓内相对路径（阶段十七-ENG 起新快照直接写相对路径）。"""
    return landed_paths.normalize_text(path.read_text(encoding="utf-8").replace("\r\n", "\n")).encode("utf-8")


def regenerate(run_id: str, tmp_path) -> None:
    folder, cfg, loader, writer = run_parts(run_id)
    committed = REPO_ROOT / "reports" / folder / run_id
    summary = json.loads((committed / "summary.json").read_text(encoding="utf-8"))
    writer(tmp_path, loader(load_config(cfg), run_id=run_id), summary, load_config(cfg))


@needs_dev_window_reports(*OLD_FOLDERS)
@pytest.mark.parametrize("run_id", OLD_RUNS)
@pytest.mark.slow
def test_phase5_and_phase6_summaries_regenerate_byte_for_byte(run_id: str, tmp_path):
    # 历史档 · 真实归档复现：来源先过元数据核验（本机这些运行登记到 2026-11-30，skip、不读取——第三轮独立验收 §4）
    """阶段五 / 六已入库实验的三个汇总文件，用当前代码 + 已入库的 summary.json 重新生成后逐字节相同：阶段七的三个开关默认关闭，
    没有改动任何旧实验的快照、汇总与报告。"""
    regenerate(run_id, tmp_path)
    committed = REPO_ROOT / "reports" / run_parts(run_id)[0] / run_id
    for name in SUMMARY_FILES:
        assert normalized(tmp_path / name) == normalized(committed / name), f"{run_id} 的 {name} 不再逐字节相同"


def phase7_reports_ready() -> bool:
    return all((REPO_ROOT / "reports" / run_parts(run_id)[0] / run_id / "summary.json").exists() for run_id in PHASE7_RUNS)


@needs_dev_window_reports(*PHASE7_FOLDERS)
@pytest.mark.skipif(not phase7_reports_ready(), reason="阶段七的五场实验尚未运行")
@pytest.mark.parametrize("run_id", PHASE7_RUNS)
@pytest.mark.slow
def test_phase7_summaries_regenerate_byte_for_byte(run_id: str, tmp_path):
    # 历史档 · 真实归档复现：来源先过元数据核验（本机这些运行登记到 2026-11-30，skip、不读取——第三轮独立验收 §4）
    """阶段七已入库的汇总同样由入库的配置 + 代码 + summary.json 逐字节复现（报告没有被事后改写）。"""
    regenerate(run_id, tmp_path)
    committed = REPO_ROOT / "reports" / run_parts(run_id)[0] / run_id
    for name in SUMMARY_FILES:
        assert normalized(tmp_path / name) == normalized(committed / name), f"{run_id} 的 {name} 不再逐字节相同"


# ======================================================================================
# 七、横向对比
# ======================================================================================
CTA_LEGS = {
    "long": {"n_trades": 295, "n_open_end": 0, "win_rate": 0.3729, "sum_price_pnl": 0.4459, "sum_funding_pnl": -0.0215, "sum_fees": 0.0534,
             "sum_net_pnl": 0.3709, "avg_holding_hours": 106.9, "avg_weight": 0.0947, "n_exit_stop": 275, "n_exit_decay": 20, "n_exit_stale": 0},
    "short": {"n_trades": 381, "n_open_end": 0, "win_rate": 0.3675, "sum_price_pnl": 0.0873, "sum_funding_pnl": 0.0078, "sum_fees": 0.0576,
              "sum_net_pnl": 0.0375, "avg_holding_hours": 97.7, "avg_weight": 0.0787, "n_exit_stop": 370, "n_exit_decay": 11, "n_exit_stale": 0},
}
GATE = {"ema_bars": 120, "n_decisions": 6576, "n_below": 3000, "n_above": 3576, "n_missing": 0, "n_blocked": 400}
YEARLY_DETAIL = [
    {"year": 2023, "n_hours": 744, "n_entries": 6, "n_exits": 1, "avg_holding_hours": 2400.0, "avg_holding_days": 100.0,
     "avg_spot_utilization": 0.50, "max_spot_utilization": 0.60, "sum_funding_pnl": 0.012, "sum_fees": 0.004},
    {"year": 2024, "n_hours": 8784, "n_entries": 10, "n_exits": 9, "avg_holding_hours": 1200.0, "avg_holding_days": 50.0,
     "avg_spot_utilization": 0.40, "max_spot_utilization": 0.58, "sum_funding_pnl": 0.030, "sum_fees": 0.008},
    {"year": 2025, "n_hours": 8760, "n_entries": 3, "n_exits": 5, "avg_holding_hours": 960.0, "avg_holding_days": 40.0,
     "avg_spot_utilization": 0.30, "max_spot_utilization": 0.45, "sum_funding_pnl": 0.012, "sum_fees": 0.004},
    {"year": 2026, "n_hours": 8016, "n_entries": 5, "n_exits": 4, "avg_holding_hours": 192.0, "avg_holding_days": 8.0,
     "avg_spot_utilization": 0.20, "max_spot_utilization": 0.30, "sum_funding_pnl": 0.020, "sum_fees": 0.006},
]
PARITY = {
    "s_vol_source": "pillar", "n_days": 1096,
    "cta": {"vol_target_ann": 0.10, "vol_lookback_days": 30, "vol_min_days": 20, "vol_scale_min": 0.25, "vol_scale_max": 1.0, "n_decisions": 6576,
            "n_decisions_warmup": 120, "avg_scale": 0.90, "avg_scale_warm": 0.88, "min_scale": 0.50, "max_scale": 1.00,
            "avg_realized_vol_ann": 0.12, "avg_weight": 0.08, "ann_vol": 0.08, "vol_contribution": 0.50},
    "carry": {"ann_vol": 0.01, "vol_contribution": 0.05},
    "oi": {"vol_target_ann": 0.10, "vol_lookback_days": 20, "vol_min_days": 20, "vol_scale_min": 0.5, "vol_scale_max": 1.5, "n_decisions": 6576,
           "n_decisions_warmup": 120, "avg_scale": 1.25, "avg_scale_warm": 1.20, "min_scale": 1.00, "max_scale": 1.50,
           "avg_realized_vol_ann": 0.06, "avg_weight": 0.06, "ann_vol": 0.05, "vol_contribution": 0.45},
}
LONG_LEG_ROW = "| C1 | 多头腿 | 295 | 37.29% | 44.59% | -2.15% | 5.34% | 37.09% | 106.9 | 9.47% |"
S_VOL_ROW = "| {} | 各支柱自身的归因日收益 | 10% | 0.8800 | 0.5000 / 1.0000 | 8.00% | 10% | 1.2000 | 1.0000 / 1.5000 | 6.00% |"


def fake_summary(run: Any, seed: int) -> dict[str, Any]:
    """在阶段六最小汇总的基础上补上阶段七的键：只含对比模块读取的键。"""
    summary = fake_summary_p6(run, seed)
    if run.kind == "cta":
        summary["legs"] = copy.deepcopy(CTA_LEGS)
        if run.code == "C3":
            summary["short_gate"] = dict(GATE)
    elif run.kind == "carry":
        summary.update(
            pnl={**summary["pnl"], "sum_basis_pnl_all": 0.001},
            trades={"n_trades": 20, "n_open_end": 1, "avg_holding_hours": 1200.0, "n_halvings": 3},
            account={"avg_spot_utilization": 0.3, "max_spot_utilization": 0.5},
        )
        if run.code == "Y2":
            summary["yearly_detail"] = copy.deepcopy(YEARLY_DETAIL)
    elif run.kind == "portfolio":
        summary["cta_legs"] = copy.deepcopy(CTA_LEGS)
        summary["trades"] = {**summary["trades"], "cta": {**summary["trades"]["cta"], "avg_weight": 0.08}}
        if summary["trades"][OI] is not None:  # P1 没挂 OI 腿：这一格是 None
            summary["trades"][OI] = {**summary["trades"][OI], "avg_weight": 0.06}
        if run.code in ("T3", "T4", "T5"):
            summary["vol_parity"] = copy.deepcopy(PARITY)
        if run.code == "T4":
            summary["short_gate"] = dict(GATE)
    return summary


def write_fake_summaries(root) -> dict[str, Path]:
    paths = {}
    for index, run in enumerate(compare_p7.RUNS):
        folder = root / run.folder / run.run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(fake_summary(run, index)), encoding="utf-8")
        config = load_config(REPO_ROOT / run.folder.replace("reports/", "configs/") / f"{run.run_id}.yaml")
        snapshot = {"note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数", "config": yamlable(config), "resolved": {}, "acceptance": {}}
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
        paths[run.code] = folder / "summary.json"
    return paths


def fake_tri_ledger(n_hours: int = 24 * 25) -> pl.DataFrame:
    """带全部账本列的合成三支柱账本：CTA 与 OI 每天收盘各记一笔已实现损益（隔日变号、幅度不同），权益 = 1 + 两腿累计损益。"""
    hours = np.arange(n_hours)
    data: dict[str, pl.Series] = {}
    for name, dtype in tp.TRI_LEDGER_SCHEMA.items():
        if dtype == pl.Boolean:
            data[name] = pl.Series(name, [False] * n_hours, dtype=pl.Boolean)
        elif dtype == pl.UInt32:
            data[name] = pl.Series(name, [0] * n_hours, dtype=pl.UInt32)
        elif dtype != tp.TRI_LEDGER_SCHEMA["timestamp"]:
            data[name] = pl.Series(name, np.zeros(n_hours), dtype=pl.Float64)
    data["timestamp"] = pl.Series("timestamp", [T0 + int(hour) * HOUR for hour in hours], dtype=tp.TRI_LEDGER_SCHEMA["timestamp"])
    sign = np.where((hours // 24) % 2 == 0, 1.0, -1.0)
    cta, oi = (np.where(hours % 24 == 23, size * sign, 0.0) for size in (0.0004, 0.0002))
    return pl.DataFrame(data).with_columns(
        pl.Series("cta_realized_pnl", cta), pl.Series("oi_realized_pnl", oi), pl.Series("equity", 1.0 + np.cumsum(cta + oi)),
    )


@pytest.mark.slow
def test_comparison_reads_summaries_without_rerunning_and_renders(tmp_path, capsys, monkeypatch):
    paths = write_fake_summaries(tmp_path)
    report = compare_p7.build_comparison(tmp_path, gate_1="passed", gate_1_note="pytest 全绿")
    codes = [run.code for run in compare_p7.RUNS]
    assert [run["code"] for run in report["runs"]] == codes == ["C1", "C3", "Y1", "Y2", "O2", "P1", "T2", "T3", "T4", "T5"]
    assert [run["summary_path"] for run in report["runs"]] == [paths[code].relative_to(tmp_path).as_posix() for code in codes]
    assert report["gate_1"] == {"status": "passed", "note": "pytest 全绿"} and report["supplements"] == []
    assert report["btc_buy_and_hold"]["source_run"] == "p5_cta_c1_mature_r2" and report["window"]["n_days"] == 1096
    by_code = {run["code"]: run for run in report["runs"]}
    assert by_code["C3"]["short_gate"] == GATE and by_code["C1"]["short_gate"] is None
    assert by_code["Y2"]["yearly_detail"] == YEARLY_DETAIL and by_code["Y2"]["yearly_detail_source"] == "summary"
    assert by_code["Y1"]["yearly_detail"] is None and by_code["Y1"]["yearly_detail_source"] is None
    assert by_code["T4"]["short_gate"] == GATE and by_code["T3"]["short_gate"] is None and by_code["T5"]["short_gate"] is None
    assert by_code["T3"]["vol_parity"] == by_code["T5"]["vol_parity"] == PARITY and by_code["T2"]["vol_parity"] is None
    assert by_code["T2"]["legs"] == CTA_LEGS and by_code["C1"]["legs"] == CTA_LEGS and by_code["O2"]["legs"] is None and by_code["Y1"]["legs"] is None
    actual: dict[str, list[str]] = {}
    for entry in report["param_differences"]:  # 受控差异取自各场的运行配置快照（这里是真实的配置文件）
        actual.setdefault(entry["pair"], []).append(entry["key"])
    assert actual == EXPECTED_DIFF_KEYS
    assert all("MISSING" not in str(entry) for entry in report["param_differences"])
    text = compare_p7.comparison_markdown(report)
    for title in (
        "实验矩阵", "受控差异（两场实验的解析后参数逐键比较", "(a) 单支柱升级验收", "C3 vs C1：大盘体制门控做空", "Y2 vs Y1：宽池低门槛高滞回",
        "(b) 纯风险平价的边际贡献（T3 vs T2）", "(c) 完整三支柱对比（T2 / T3 / T4 / T5）", "核心 OOS 绩效", "统一账户诊断：三支柱归因",
        "三支柱日收益相关系数矩阵", "分年度三支柱贡献", "统一账户里 CTA 腿的多空分腿与大盘门控", "单币 / 单笔利润集中度审计",
        "(d) 成本压力测试与小资金 Maker 调仓专项档", "Gate 3 正式判定", "分年度净值倍数", "口径说明",
    ):
        assert title in text, title
    assert "Gate 1（防泄露与账务单元测试全绿）：**通过**（passed；pytest 全绿）" in text
    assert "- 没有 † 本地补算：T2 的各腿 s_vol 诊断与 Y1 的分年度明细各格为 -" in text
    assert "| C3 vs C1 | `rules.short_btc_regime_gate` | false | true |" in text
    assert "| T3 vs T2 | `s_vol_source` | account | pillar |" in text and "| T5 vs T4 | `cta.rules.allow_short` | true | false |" in text
    # (a) C3 vs C1：多空分腿与门控计数
    assert text.count(LONG_LEG_ROW) == 1 and text.count("| C3 | 空头腿 | 381 | 36.75% | 8.73% | 0.78% | 5.76% | 3.75% | 97.7 | 7.87% |") == 1
    assert "| C3 | 120 | 6576 | 3000（45.62%） | 0 | 400 |" in text  # 3000 / 6576 = 45.625%，保留两位小数
    # (a) Y2 vs Y1：活动度与分年度明细（合计行的平均持仓按开仓段数加权、现货占用率按小时数加权）
    assert "| Y2 | 2025 | 8760 | 3 | 5 | 40.0 | 30.00% | 45.00% | 1.20% | 0.40% |" in text
    assert "| Y2 | 2025–2026 合计 | 16776 | 8 | 9 | 20.0 | 25.22% | 45.00% | 3.20% | 1.00% |" in text
    assert "| Y1† | - | - | - | - | - | - | - | - | - |" in text
    carry_row = "| {} | 20 | 1 | 1200.0 | 50.0 | 30.00% / 50.00% | 9.00% | 1.00% | 9.00 | 0.10% | 3 |"
    assert carry_row.format("Y1") in text and carry_row.format("Y2") in text
    # (b) s_vol 与波动贡献：没有本地补算时 T2† 各格为 -
    assert "| T2† | - | - | - | - | - | - | - | - | - |" in text
    assert text.count(S_VOL_ROW.format("T3")) == 1 and text.count(S_VOL_ROW.format("T4")) == 1 and text.count(S_VOL_ROW.format("T5")) == 1
    assert "| T2† | - | - | - | - | - | - | - | - | - | - |" in text
    assert text.count("| 8.00% | 1.00% | 5.00% | 50.00% | 5.00% | 45.00% |") == 3
    assert "- T3 相对 T2（只改 s_vol 来源与两条方向性腿的定仓常数，策略规则不变）：净夏普 " in text
    assert "- T5 相对 T4（彻底关闭 CTA 做空 vs 大盘门控做空）：" in text
    # (c) 焦点年度、CTA 分腿、门控
    assert text.count("| T2 | 2025 | 1.2000x | 10.00% | 2.00% | 1.00% | 0.200 | -0.100 | 0.000 |") == 1
    assert text.count("| T5 | 2026-01~11 | 1.0500x | 10.00% | 2.00% | 1.00% | 0.200 | -0.100 | 0.000 |") == 1
    short_row = "| {} | 空头腿 | 381 | 36.75% | 8.73% | 0.78% | 5.76% | 3.75% | 97.7 | 7.87% |"
    assert text.count(short_row.format("T2")) == 1 and text.count(short_row.format("T5")) == 1
    assert "| T3 | - | - | - | - | - |" in text and "| T4 | 120 | 6576 | 3000（45.62%） | 0 | 400 |" in text
    assert text.count("| CTA | 1.000 | 0.100 | -0.200 |") == 4 and text.count("| CTA | 1.000 | 0.120 |") == 1  # T2 / T3 / T4 / T5 的 3×3；P1 是 2×2
    # (d) Gate 3：判定对象加粗；全期倍数 = 各段连乘
    for code in compare_p7.GATE_3_RUNS:
        assert f"| **{code}** |" in text
    assert "| **C1** |" not in text and "| **T2** |" not in text
    assert "| T2 · OI_Rev 腿 |" in text and "| T3 · CTA 腿 |" in text and "| T5 · OI_Rev 腿 |" in text and "P1 · OI_Rev 腿" not in text
    assert "| 1.3167x |" in text and "| 0.3150x |" in text
    assert_tables_well_formed(text)
    path = compare_p7.write_report(report, tmp_path / "comparison")
    assert path.name == "comparison.md" and sorted(entry.name for entry in path.parent.iterdir()) == sorted(compare_p7.REPORT_FILES)
    assert json.loads((path.parent / "comparison.json").read_text(encoding="utf-8"))["title"] == compare_p7.TITLE
    assert compare_p7.OUT_DIR == "reports/portfolio/phase7_risk_parity"
    monkeypatch.setattr(sys.modules[compare_cli.__module__], "REPO_ROOT", tmp_path)  # 命令行同样只读已落盘的汇总：把仓库根指到临时目录
    assert compare_cli(["--out-dir", "reports/cli", "--gate-1", "unknown"]) == 0
    assert (tmp_path / "reports" / "cli" / "comparison.md").exists() and (tmp_path / "reports" / "cli" / "comparison.json").exists()
    assert "对比报告已写入" in capsys.readouterr().out


@pytest.mark.slow
def test_comparison_supplements_t2_and_y1_from_local_details(tmp_path):
    write_fake_summaries(tmp_path)
    ledger = tmp_path / "t2_ledger.csv"
    fake_tri_ledger().write_csv(ledger)
    y1_dir = write_carry_details(carry_run(make_bars(24 * 400, pairs=many(3))), tmp_path / "y1")
    report = compare_p7.build_comparison(tmp_path, t2_ledger=ledger, y1_dir=y1_dir)
    assert [(entry["code"], entry["path"]) for entry in report["supplements"]] == [("T2", ledger.as_posix()), ("Y1", y1_dir.as_posix())]
    by_code = {run["code"]: run for run in report["runs"]}
    block = by_code["T2"]["vol_parity"]  # account 模式：定仓常数取 T2 的运行配置
    assert block["s_vol_source"] == "account" and block["n_days"] == 25
    assert block["cta"]["vol_target_ann"] == 0.18 and block["oi"]["vol_target_ann"] == 0.12
    assert block["cta"]["n_decisions"] == block["oi"]["n_decisions"] == 150 and block["cta"]["n_decisions_warmup"] == block["oi"]["n_decisions_warmup"] == 120
    assert block["cta"]["avg_weight"] == 0.08 and block["oi"]["avg_weight"] == 0.06
    assert sum(block[leg]["vol_contribution"] for leg in tp.PILLARS) == pytest.approx(1.0, abs=1e-12)
    assert by_code["Y1"]["yearly_detail_source"] == "local" and [entry["year"] for entry in by_code["Y1"]["yearly_detail"]] == [2024, 2025]
    text = compare_p7.comparison_markdown(report)
    for item in report["supplements"]:
        assert f"- {item['code']}† 本地补算：" in text and item["path"] in text
    assert "没有 † 本地补算" not in text
    assert "| T2† | 账户总权益的日收益 | 18% |" in text and "| 12% |" in text
    assert "| Y1† | 2024 |" in text and "| Y1† | 2025 |" in text and "| Y1† | - |" not in text
    assert "| Y1 | 20 | 1 | 1200.0 |" in text and "| Y1† |" in text  # 活动度表仍用入库汇总，分年度明细表用 †
    assert_tables_well_formed(text)


@pytest.mark.slow
def test_comparison_rejects_smoke_missing_or_inconsistent_inputs(tmp_path):
    paths = write_fake_summaries(tmp_path)
    assert len(compare_p7.build_comparison(tmp_path)["runs"]) == 10
    smoke = paths["Y2"]
    smoke.write_text(json.dumps({**json.loads(smoke.read_text(encoding="utf-8")), "smoke": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="冒烟测试"):
        compare_p7.build_comparison(tmp_path)
    paths = write_fake_summaries(tmp_path)  # 补回 Y2
    shifted = paths["T5"]
    summary = json.loads(shifted.read_text(encoding="utf-8"))
    shifted.write_text(json.dumps({**summary, "window": {**summary["window"], "n_days": 1095}}), encoding="utf-8")
    with pytest.raises(ValueError, match="样本外窗口不一致"):
        compare_p7.build_comparison(tmp_path)
    write_fake_summaries(tmp_path)  # 换回窗口一致的 T5
    with pytest.raises(ValueError, match="gate_1"):
        compare_p7.build_comparison(tmp_path, gate_1="maybe")
    with pytest.raises(FileNotFoundError, match="T2 的逐小时账本"):
        compare_p7.build_comparison(tmp_path, t2_ledger=tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError, match="Y1 的本地明细"):
        compare_p7.build_comparison(tmp_path, y1_dir=tmp_path / "missing")
    (tmp_path / "reports" / "portfolio" / "p7_port_t5_rp_long_cta" / "config_snapshot.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="运行配置快照"):
        compare_p7.build_comparison(tmp_path)


@needs_dev_window_reports(*OLD_FOLDERS, *PHASE7_FOLDERS)
@pytest.mark.skipif(not phase7_reports_ready(), reason="阶段七的五场实验尚未运行")
@pytest.mark.slow
def test_comparison_reads_the_committed_summaries_of_all_ten_runs(tmp_path, capsys):
    # 历史档 · 真实归档复现：来源先过元数据核验（本机这些运行登记到 2026-11-30，skip、不读取——第三轮独立验收 §4）
    """十场实验已落盘的正式汇总：窗口一致、取数完整、受控差异恰好是规格书列出的键、表格排版无误；命令行只读汇总并写出对比报告。"""
    report = compare_p7.build_comparison(REPO_ROOT, gate_1="passed", gate_1_note="单元测试")
    assert [run["code"] for run in report["runs"]] == [run.code for run in compare_p7.RUNS]
    assert len({(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_days"]) for run in report["runs"]}) == 1
    by_code = {run["code"]: run for run in report["runs"]}
    for code in ("C3", "Y2", "T3", "T4", "T5"):
        run = by_code[code]
        assert run["metrics"]["sharpe"] is not None and run["maker_stress"] is not None and run["acceptance"] is not None
        assert sorted(run["stress"]) == sorted(compare_p6._cost_key(cost) for cost in compare_p6.STRESS_COSTS)
        assert [entry["period"] for entry in run["yearly"]] == list(compare_p7.PERIODS)
    assert by_code["C3"]["short_gate"]["ema_bars"] == 120 and by_code["Y2"]["yearly_detail_source"] == "summary"
    assert by_code["T4"]["short_gate"] is not None and by_code["T3"]["short_gate"] is None
    for code in compare_p7.GATE_3_RUNS:
        block = by_code[code]["vol_parity"]
        assert block["s_vol_source"] == "pillar" and sum(block[leg]["vol_contribution"] for leg in tp.PILLARS) == pytest.approx(1.0, abs=1e-12)
    actual: dict[str, list[str]] = {}
    for entry in report["param_differences"]:
        actual.setdefault(entry["pair"], []).append(entry["key"])
    assert actual == EXPECTED_DIFF_KEYS
    text = compare_p7.comparison_markdown(report)
    assert_tables_well_formed(text)
    assert compare_cli(["--out-dir", str(tmp_path / "cmp"), "--gate-1", "unknown"]) == 0
    assert (tmp_path / "cmp" / "comparison.md").exists() and (tmp_path / "cmp" / "comparison.json").exists()
    assert "对比报告已写入" in capsys.readouterr().out


@pytest.mark.skipif(not T2_LEDGER.exists(), reason="本地没有 T2 的逐小时明细")
@pytest.mark.slow
def test_t2_supplement_reproduces_the_oi_leg_history_that_t2_stored():
    """T2† 的依据：由已入库 T2 的本地逐小时账本离线重算的 OI 腿 s_vol 历史，与 T2 当时落盘的 oi_vol_scale_history.csv 逐行一致。"""
    sizing = load(T2_CONFIG).oi.sizing
    ledger = pl.read_csv(T2_LEDGER, try_parse_dates=True)
    stored = pl.read_csv(T2_LEDGER.parent / "oi_vol_scale_history.csv")
    offline = tp.vol_history_from_equity(
        ledger["timestamp"], ledger["equity"].to_numpy(), initial_equity=1.0, bar_hours=4, vol_scale=partial(ob.vol_scale, sizing=sizing),
    )
    assert offline.height == stored.height == 6576
    np.testing.assert_array_equal(offline["n_days"].to_numpy(), stored["n_days"].to_numpy())
    np.testing.assert_allclose(offline["scale"].to_numpy(), stored["scale"].to_numpy(), rtol=1e-12, atol=0.0)
    block = compare_p7.t2_account_vol_block(REPO_ROOT, T2_LEDGER, avg_cta_weight=0.08, avg_oi_weight=0.06)
    assert block["s_vol_source"] == "account" and block["n_days"] == 1096
    assert block["cta"]["vol_target_ann"] == 0.18 and block["oi"]["vol_target_ann"] == 0.12
    assert sum(block[leg]["vol_contribution"] for leg in tp.PILLARS) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(FileNotFoundError, match="T2 的逐小时账本"):
        compare_p7.t2_account_vol_block(REPO_ROOT, T2_LEDGER.parent / "missing.csv", avg_cta_weight=0.08, avg_oi_weight=0.06)


@pytest.mark.skipif(not (Y1_DIR / "hourly_ledger.csv").exists(), reason="本地没有 Y1 的逐小时明细")
@needs_dev_window_reports(run_folder("p5_carry_y1_baseline"))
def test_y1_supplement_tallies_the_committed_trade_count():
    """历史档 · 本地明细与入库汇总的交叉核对（来源先过元数据核验；本机 Y1 登记到 2026-11-30，skip、不读取——第三轮独立验收 §4）。"""
    detail = compare_p7.y1_yearly_detail(Y1_DIR)
    assert [entry["year"] for entry in detail] == [2023, 2024, 2025, 2026]
    assert [entry["n_hours"] for entry in detail] == [744, 8784, 8760, 8016]
    summary = json.loads((REPO_ROOT / "reports/carry/p5_carry_y1_baseline/summary.json").read_text(encoding="utf-8"))
    assert sum(entry["n_entries"] for entry in detail) == summary["trades"]["n_trades"] + summary["trades"]["n_open_end"] == 17


# ======================================================================================
# 八、分支隔离（AST 静态断言）
# ======================================================================================
SCRIPTS: dict[str, set[str]] = {"compare_phase7.py": SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"}}


@pytest.mark.parametrize("branch, allowed", sorted(BRANCH_RULES.items()))
@pytest.mark.slow
def test_four_branches_only_depend_on_the_shared_base_and_their_own_modules(branch: str, allowed: set[str]):
    files = sorted((REPO_ROOT / "src" / branch).rglob("*.py"))
    assert files
    for path in files:
        roots = src_roots(imported_modules(path))
        assert "src.meta_ai" not in roots or branch == "meta_ai", f"{path} 导入了分支二"
        assert roots <= allowed, f"{path} 的依赖超出允许范围：{roots}"


@pytest.mark.parametrize("script, allowed", sorted(SCRIPTS.items()))
def test_phase7_entry_script_touches_only_allowed_branches(script: str, allowed: set[str]):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= allowed


@pytest.mark.slow
def test_importing_the_touched_modules_never_loads_another_strategy_branch():
    for code, loaded in (
        ("src.cta.signals, src.cta.backtester, src.cta.pipeline", ("src.carry", "src.oi_rev", "src.meta_ai", "src.portfolio")),
        ("src.carry.signals, src.carry.backtester, src.carry.pipeline, src.carry.universe", ("src.cta", "src.oi_rev", "src.meta_ai", "src.portfolio")),
    ):
        out = subprocess.run(
            [sys.executable, "-c", f"import sys, {code}; print(sorted(m for m in sys.modules if m.startswith({loaded!r})))"],
            capture_output=True, text=True, cwd=REPO_ROOT, check=True,
        ).stdout.strip()
        assert out == "[]"


def test_phase7_modules_have_no_hardcoded_absolute_paths_or_data_writes():
    modules = [REPO_ROOT / "src" / branch / name for branch, name in (
        ("cta", "signals.py"), ("cta", "backtester.py"), ("cta", "pipeline.py"), ("carry", "backtester.py"), ("carry", "pipeline.py"),
        ("carry", "universe.py"), ("oi_rev", "backtester.py"), ("portfolio", "tri_pillar.py"), ("portfolio", "tri_pipeline.py"),
        ("portfolio", "compare_p7.py"),
    )]
    assert len(modules) == 10 and all(path.exists() for path in modules)
    for path in modules:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value[:3] not in {"E:/", "E:\\", "C:/", "C:\\"}, f"{path}: 硬编码绝对路径 {node.value}"
                assert "archive/" not in node.value and "route_a" not in node.value, f"{path}: {node.value}"
    for script in SCRIPTS:
        text = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert "E:\\" not in text and "C:\\" not in text and "archive/" not in text, script
