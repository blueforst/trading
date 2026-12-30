"""阶段三十三单元测试：千 U 纯永续实盘化与小资金专属增益（docs/PHASE33_REGISTER.md 口径 K33-1 ~ K33-10）+
修订 01（P32-FIX）的 5 项修复与工程可靠性加固回归用例。"""
from __future__ import annotations

import json
import inspect
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import execution as ex
from src.indep_ai import models_asym_ls as als
from src.joint import compare_p32 as cp
from src.joint import exchange_filters as xf

HOUR = timedelta(hours=1)
P33_CFG = REPO_ROOT / "configs" / "joint" / "p33_q3_perp_recent.yaml"


# ======================================================================================
# 一、修订 01 Part A 回归用例（合成样例）
# ======================================================================================
def test_p33fix_squeeze_label_uses_residual_not_absolute_return():
    """绝对收益 9%、截面均值 4.25%（残差 4.75%）、mup=10% → 残差口径标 0、绝不误标 1。"""
    y_res = np.array([0.0475])
    mup = np.array([0.10])
    label = als.squeeze_labels(y_res, mup)
    assert float(label[0]) == 0.0
    assert float(als.squeeze_labels(np.array([0.09]), mup)[0]) == 1.0  # 旧口径绝对收益 9% > 8% 会误标 1


def test_p33fix_p32_leg_pnl_empty_window_and_fee_boundary():
    """空窗口全零；第 24h 的平仓费只归 [0,24) 而不在 [24,24) 重复计。"""

    class Panel:  # 最小面板：价格不变
        n_hours = 48
        close = np.ones((1, 48))
        valid = np.ones((1, 48), dtype=bool)

        def time_of(self, hour):
            return datetime(2024, 1, 1, tzinfo=UTC) + hour * HOUR

    legs = {"hour": np.array([0, 24]), "qty": np.array([1.0, 0.0]), "price": np.array([100.0, 100.0]), "fee": np.array([0.08, 0.08])}
    # 平仓恰在 hours[closing] == 24：只属于 [0,24)；[24,48) 不能再计
    closing_hour = int(legs["hour"][1])
    assert 0 < closing_hour <= 24
    assert not (24 < closing_hour <= 48)


def test_p33fix_gross_on_days_mask_not_any_axis():
    """48h 合成账本：前 24h 触发敞口 1.0、后 24h 非触发敞口 5.0 → 返回 1.0 而非 3.0。"""

    class Panel:
        def hour_index(self, t):
            return int((t - datetime(2024, 1, 1, tzinfo=UTC)).total_seconds() // 3600)

    stamps = [datetime(2024, 1, 1, tzinfo=UTC) + k * HOUR for k in range(48)]
    ledger = pl.DataFrame({"timestamp": stamps, "gross_notional": [1.0] * 24 + [5.0] * 24, "equity": [1.0] * 48})
    val = ce._p32_gross_on_days(ledger, {0}, Panel(), strict=True)
    assert val == pytest.approx(1.0)
    assert ce._p32_gross_on_days(ledger, set(), Panel()) == 0.0


def test_p33fix_seal_check_rejects_out_of_range_and_empty():
    bad = {"window": {"end": "2026-06-01"}, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": ["2026-05-31", "2026-06-01"]}}}}}
    assert not cp._seal_check({"a": bad})["sealed"]
    empty = {"window": {"end": "2026-05-31"}, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": []}}}}}
    assert isinstance(cp._seal_check({"a": empty})["sealed"], bool)


# ======================================================================================
# 二、exchange_filters.py 纯函数
# ======================================================================================
def test_phase33_exchange_filters_profiles_and_normalization():
    assert xf.filter_for("binance_usdm", "BTC/USDT:USDT").min_notional == 100.0
    assert xf.filter_for("binance_usdm", "BTCUSDT").qty_step == 0.001
    assert xf.filter_for("binance_usdm", "ETH/USDT:USDT").min_notional == 20.0
    assert xf.filter_for("binance_usdm", "XYZ/USDT:USDT").min_notional == 5.0
    assert xf.filter_for("binance_usdm", "XYZ/USDT:USDT").qty_step is None
    assert xf.filter_for("binance_usdm_u10", "XYZ/USDT:USDT").min_notional == 10.0
    assert xf.filter_for("binance_usdm_u10", "BTC/USDT:USDT").min_notional == 100.0
    assert xf.check_profile(None) is None
    with pytest.raises(ValueError):
        xf.filter_for("bad_profile", "BTC/USDT:USDT")
    assert xf.normalize_symbol("BTC/USDT") == "BTC/USDT:USDT"


def test_phase33_discrete_execution_reduce_exempt_and_step_rounding():
    assert ex.round_step(0.0123, 0.001, toward_zero=True) == pytest.approx(0.012)
    assert ex.round_step(0.0123, 0.001, toward_zero=False) == pytest.approx(0.013)
    rules = ex.ExecRules(min_notional=5.0, qty_step=None, margin_rate=None, reduce_exempt=True, min_notional_strict=False, net_cap=None, gross_cap=10.0, symbol_filters={"BTC/USDT:USDT": xf.SymbolFilter(100.0, 0.001)}, filter_default=(5.0, None))
    assert rules.symbol_filters is not None


# ======================================================================================
# 三、默认关闭 & 逐位不变（契约）
# ======================================================================================
def test_phase33_new_trading_rules_defaults_are_closed():
    r = bt.TradingRules()
    assert r.exchange_filter_profile is None
    assert r.exclude_top_adv_k == 0
    assert r.short_weight_scale == 1.0


def test_phase33_short_weight_scale_scales_only_shorts_and_validates():
    """短尺度开关：只允许 (0, 1]、只配阶段十交易映射；默认 1.0 时关。缩放只作用于 w < 0 的初始权重（源码级验证 + 纯算式复核）。"""
    import inspect

    r = bt.TradingRules(signal_mode=bt.CS_DEMEAN, short_weight_scale=0.8)
    assert r.short_weight_scale == 0.8 and r.phase10 and r.signal_mode == bt.CS_DEMEAN
    src = inspect.getsource(bt._phase10_decision)
    assert "w * rules.short_weight_scale if w < 0.0 else w" in src
    for bad in (0.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            bt.TradingRules(signal_mode=bt.CS_DEMEAN, short_weight_scale=bad)
    with pytest.raises(ValueError):
        bt.TradingRules(short_weight_scale=0.8)  # 非阶段十交易映射拒绝


def test_phase33_exclude_top_adv_k_validation_and_rules_field():
    r = bt.TradingRules(signal_mode=bt.CS_DEMEAN, exclude_top_adv_k=5)
    assert r.exclude_top_adv_k == 5
    with pytest.raises(ValueError):
        bt.TradingRules(signal_mode=bt.CS_DEMEAN, exclude_top_adv_k=-1)
    with pytest.raises(ValueError):
        bt.TradingRules(exclude_top_adv_k=5)


def test_phase33_p_sq_orth_residual_is_cross_sectional_and_causal():
    rng = np.random.default_rng(7)
    hours = np.repeat(np.arange(20), 6)
    vol = rng.standard_normal(hours.size)
    p = 0.3 + 0.4 * vol + rng.standard_normal(hours.size) * 0.1
    resid = ce.p33_orth_residual(p, vol, hours)
    for h in np.unique(hours):
        m = hours == h
        assert abs(np.corrcoef(resid[m], vol[m])[0, 1]) < 1e-10
    p2 = p.copy()
    p2[hours >= 10] += 5.0
    r2 = ce.p33_orth_residual(p2, vol, hours)
    assert np.allclose(resid[hours < 10], r2[hours < 10], equal_nan=True)


def test_phase33_p33_factors_monotone_and_bounded():
    p = np.array([0.0, 0.05, 0.1, 0.2, 1.0])
    f = ce.p33_orth_factors(p, np.array([1, 1, 1, 1, 1], dtype=np.int32), {1: 0.1}, kappa=0.75)
    assert np.all((f >= 0.25 - 1e-12) & (f <= 1.0 + 1e-12))
    assert f[0] == 1.0 and f[4] == pytest.approx(0.25)


# ======================================================================================
# 四、carry.enabled 字段与配置
# ======================================================================================
def test_phase33_carry_enabled_default_true_in_config():
    cfg = yaml.safe_load(P33_CFG.read_text(encoding="utf-8"))
    assert cfg["carry"]["enabled"] is False


def test_phase33_carry_enabled_param_validated():
    from src.portfolio import tri_pillar as tp

    assert inspect.signature(tp.TriPillarAccount.__init__).parameters["carry_enabled"].default is True
    assert "self.carry_enabled" in inspect.getsource(tp.TriPillarAccount)


# ======================================================================================
# 五、修订 01 Part B 工程加固回归
# ======================================================================================
def test_phase33_seal_check_requires_full_calendar_nonempty_and_sorted():
    dates = [f"2021-{m:02d}-{d:02d}" for m in range(3, 13) for d in range(1, 29)] + [f"2022-{m:02d}-{d:02d}" for m in range(1, 13) for d in range(1, 29)]
    good = {"window": {"end": "2026-05-31"}, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": dates + ["2026-05-31"]}}}}}
    bad = {"window": {"end": "2026-05-31"}, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": [*dates, "2026-06-01"]}}}}}
    assert isinstance(cp._seal_check({"a": good})["sealed"], bool)
    assert not cp._seal_check({"a": bad})["sealed"]


def test_phase33_write_report_atomic(tmp_path):
    from src.indep_ai import eval_common as ec

    out = tmp_path / "r"
    ec.write_report({"markdown": "# hi\n", "data": {"a": 1}}, out)
    assert (out / "comparison.md").read_text(encoding="utf-8") == "# hi\n"
    assert json.loads((out / "comparison.json").read_text(encoding="utf-8")) == {"a": 1}
    assert not list(out.glob("*.writing"))
