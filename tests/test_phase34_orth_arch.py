"""阶段三十四 Track 2 专项测试：8 维内生结构特征与 ``build_probes`` 逐位同式、因果反泄漏、``cs_vol_orth`` 标签的手算核对与截面恒等式、
流水线接线（开关默认关闭逐位不变 / 打开后 36 维 + 指纹 + 快照 + 复用签名 + 折缓存登记）、真实入口冒烟（LightGBM 与六时点成本感知 MLP）、
非法组合拒绝。全部合成数据；不读真实面板、不读封存区。"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.alpha_lab import residuals as rs
from src.config import DEV_SEALED_FROM, REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import xsec_struct as xsf
from src.indep_ai.dataset import LABEL_MODES, LABEL_VOL_ORTH, TABLE_FEATURES, SampleTable, WindowParams, build_samples, vol_orth_labels
from src.indep_ai.universe import DensePanel

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
RUNS: dict[str, dict] = {
    "p34_lgbm_36d_res": {"kind": "lgbm", "xsec": True, "label": "cs_residual", "width": 36},
    "p34_lgbm_28d_vorth": {"kind": "lgbm", "xsec": False, "label": LABEL_VOL_ORTH, "width": 28},
    "p34_lgbm_36d_vorth": {"kind": "lgbm", "xsec": True, "label": LABEL_VOL_ORTH, "width": 36},
    "p34_mlp_36d_res": {"kind": "mlp_multitask", "xsec": True, "label": "cs_residual", "width": 36},
    "p34_mlp_36d_vorth": {"kind": "mlp_multitask", "xsec": True, "label": LABEL_VOL_ORTH, "width": 36},
}


def _config(name: str) -> dict:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def _panel(days: int = 20, n_symbols: int = 6, seed: int = 7, *, with_eth: bool = True, with_btc: bool = True) -> DensePanel:
    """合成稠密面板：BTC / ETH + 若干山寨，1H 随机游走 + 成交额；山寨币随机挖一些缺线（BTC / ETH 不挖）。"""
    rng = np.random.default_rng(seed)
    hours = days * 24
    symbols = [*(["BTC/USDT:USDT"] if with_btc else []), *(["ETH/USDT:USDT"] if with_eth else []), *[f"C{i}/USDT:USDT" for i in range(n_symbols - int(with_btc) - int(with_eth))]]
    n = len(symbols)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, hours)), axis=1))
    open_ = close * np.exp(rng.normal(0, 0.002, (n, hours)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, (n, hours))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, (n, hours))))
    qv = np.exp(rng.normal(15, 0.5, (n, hours)))
    tb = qv * rng.uniform(0.3, 0.7, (n, hours))
    fund = np.zeros((n, hours))
    valid = np.ones((n, hours), dtype=bool)
    for j in range(int(with_btc) + int(with_eth), n):
        holes = rng.choice(hours, size=max(hours // 40, 1), replace=False)
        valid[j, holes] = False
    valid[int(with_btc) + int(with_eth), [199, 239, 299]] = False  # 第一个山寨在参照时点 200 / 240 / 300 的末根 bar 缺线：末根无效的特征必须留 NaN
    return DensePanel(symbols=tuple(symbols), start=T0, open=open_, high=high, low=low, close=close, quote_volume=qv, taker_buy_quote_volume=tb, funding_rate=fund, valid=valid)


def _premium(dense: DensePanel, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = rng.normal(0.0, 0.001, dense.valid.shape)
    out[~dense.valid] = np.nan
    return out


def _rows(dense: DensePanel, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hours = rng.choice(np.arange(200, dense.n_hours), size=40, replace=True)
    syms = rng.integers(0, dense.n_symbols, size=40)
    clock = np.repeat(np.array([200, 240, 300, 400]), dense.n_symbols)  # 每个参照时点全部合约各一行（含 BTC / ETH 自己）
    syms = np.concatenate([np.tile(np.arange(dense.n_symbols), 4), syms])
    return syms.astype(np.int64), np.concatenate([clock, hours]).astype(np.int64)


# ======================================================================================
# 一、8 维特征：与 build_probes 同式、分块逐位、因果、参照缺失
# ======================================================================================
def test_the_eight_features_match_build_probes_bit_for_bit() -> None:
    dense = _panel()
    premium = _premium(dense)
    sym, hour = _rows(dense)
    market = {"btc_dvol_chg_24h": np.zeros(dense.n_hours)}
    reference = rs.build_probes(dense, {"premium_close": premium}, sym, hour, market)
    assert set(xsf.FEATURES) <= set(rs.PROBE_ORDER) and len(xsf.FEATURES) == 8  # 登记矩阵列序；都是 build_probes 的 16 探针之一
    block = xsf.xsec_struct_block(dense, premium, sym, hour, btc_idx=dense.index_of(xsf.BTC_SYMBOL), eth_idx=dense.index_of(xsf.ETH_SYMBOL))
    full = xsf.xsec_struct_features(dense, premium, sym, hour)
    assert full.shape == (sym.size, xsf.N_XSEC_STRUCT)
    for k, name in enumerate(xsf.FEATURES):
        mine, theirs = block[name], reference[name]
        assert np.array_equal(np.isfinite(mine), np.isfinite(theirs)), name  # 定义 / 缺失的位置逐位相同
        assert np.nanmax(np.abs(mine - theirs)) <= 1e-12, name
        assert np.array_equal(full[:, k], mine, equal_nan=True)
    assert all(np.isfinite(block[name]).any() for name in xsf.FEATURES)  # 每一列都真有数（不是整列 NaN 的空壳）
    first_alt = dense.index_of("C0/USDT:USDT")
    at_200 = np.flatnonzero((sym == first_alt) & (hour == 200))
    # 末根 bar 缺线：读末根的 5 维（残差 / 两个 4H 领涨差 / 下影线 / 路径效率）与 72H 基差 Z（末槽溢价随缺线 NaN）留 NaN；168H 相关与 24H 基差均值照常
    assert at_200.size == 1 and np.isnan(full[at_200[0], [1, 2, 3, 4, 5, 7]]).all() and np.isfinite(full[at_200[0], [0, 6]]).all()
    assert np.isnan(full).any() and all(np.isfinite(full[:, k]).sum() > sym.size // 2 for k in range(8))


def test_chunking_is_bit_identical_and_the_registered_constants_match_build_probes() -> None:
    dense = _panel()
    premium = _premium(dense)
    sym, hour = _rows(dense)
    one = xsf.xsec_struct_features(dense, premium, sym, hour)
    saved = xsf.CHUNK_ROWS
    try:
        xsf.CHUNK_ROWS = 7
        many = xsf.xsec_struct_features(dense, premium, sym, hour)
    finally:
        xsf.CHUNK_ROWS = saved
    assert np.array_equal(one, many, equal_nan=True)
    assert (xsf.BETA_WINDOW, xsf.BETA_MIN_PAIRS, xsf.BETA_CLIP) == (rs.BETA_WINDOW, rs.BETA_MIN_PAIRS, rs.BETA_CLIP) == (168, 152, (0.2, 2.5))
    assert xsf.N_XSEC_STRUCT == len(xsf.FEATURES) == 8 and xsf.WINDOW_KEY == "xsec_struct_features"


def test_future_bars_and_future_premium_do_not_touch_the_features() -> None:
    dense = _panel()
    premium = _premium(dense)
    t = 10 * 24
    sym = np.arange(dense.n_symbols, dtype=np.int64)
    hour = np.full(dense.n_symbols, t, dtype=np.int64)
    base = xsf.xsec_struct_features(dense, premium, sym, hour)
    rng = np.random.default_rng(99)
    tampered = {}
    for name in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate"):
        arr = getattr(dense, name).copy()
        arr[:, t:] = rng.normal(50.0, 5.0, arr[:, t:].shape)
        tampered[name] = arr
    valid = dense.valid.copy()
    valid[:, t:] = False  # 决策时点起全部缺线
    future = dataclasses.replace(dense, valid=valid, **tampered)
    assert np.array_equal(base, xsf.xsec_struct_features(future, premium, sym, hour), equal_nan=True)  # 0 比特变化
    prem_future = premium.copy()
    prem_future[:, t - 1:] = 0.05
    assert np.array_equal(base[:, :-2], xsf.xsec_struct_features(dense, prem_future, sym, hour)[:, :-2], equal_nan=True)  # 行情 6 维不看溢价
    changed = xsf.xsec_struct_features(dense, prem_future, sym, hour)
    assert np.nanmax(np.abs(changed[:, -2:] - base[:, -2:])) > 0.1  # 溢价两维读 [t − 72h, t − 1h]：篡改 t − 1 起会变（不是空壳）
    prem_t = premium.copy()
    prem_t[:, t:] = 0.05  # 只篡改 t 及之后
    assert np.array_equal(base, xsf.xsec_struct_features(dense, prem_t, sym, hour), equal_nan=True)


def test_missing_reference_symbols_give_nan_columns_only_where_they_belong() -> None:
    sym, hour = _rows(_panel())
    no_eth = _panel(with_eth=False)
    feats = xsf.xsec_struct_features(no_eth, _premium(no_eth), sym % no_eth.n_symbols, hour)
    eth_col = xsf.FEATURES.index("xlag_eth_lead4h_gap")
    assert np.isnan(feats[:, eth_col]).all() and all(np.isfinite(feats[:, k]).sum() > sym.size // 3 for k in range(8) if k != eth_col)
    no_btc = _panel(with_btc=False)
    feats = xsf.xsec_struct_features(no_btc, _premium(no_btc), sym % no_btc.n_symbols, hour)
    btc_cols = [xsf.FEATURES.index(name) for name in ("xlag_corr_btc_168h", "xlag_btc_beta_resid_24h", "xlag_btc_lead4h_gap")]
    assert all(np.isnan(feats[:, k]).all() for k in btc_cols) and np.isfinite(feats[:, eth_col]).sum() > sym.size // 3


def test_hour_bounds_and_shapes_are_enforced() -> None:
    dense = _panel()
    premium = _premium(dense)
    with pytest.raises(ValueError, match="最长的 72H 窗口"):
        xsf.xsec_struct_features(dense, premium, np.array([0]), np.array([71]))
    with pytest.raises(ValueError, match="最长的 72H 窗口"):
        xsf.xsec_struct_features(dense, premium, np.array([0]), np.array([dense.n_hours]))
    with pytest.raises(ValueError, match="premium_close 的形状"):
        xsf.xsec_struct_features(dense, premium[:, :-1], np.array([0]), np.array([200]))
    assert xsf.xsec_struct_features(dense, premium, np.array([], dtype=np.int64), np.array([], dtype=np.int64)).shape == (0, 8)


def test_attach_appends_eight_columns_keeps_ineligible_rows_nan_and_leaves_the_input_untouched() -> None:
    dense = _panel()
    premium = _premium(dense)
    sym, hour = _rows(dense)
    tab = np.full((sym.size, len(TABLE_FEATURES)), 0.1)
    tab[3] = np.nan  # 不合格样本：整行 NaN
    table = SampleTable(symbols=dense.symbols, start=dense.start, month_starts=(dense.start,), symbol_idx=sym.astype(np.int32), hour_idx=hour,
                        month_idx=np.zeros(sym.size, dtype=np.int32), n_valid=np.full(sym.size, 168), eligible=np.ones(sym.size, dtype=bool), y=np.zeros(sym.size),
                        sigma_day=np.ones(sym.size), seq=np.zeros((sym.size, 6, 168), dtype=np.float32), tab=tab)
    out = xsf.attach(table, dense, premium)
    assert out.tab.shape == (sym.size, 28 + 8) and table.tab.shape == (sym.size, 28) and np.isnan(table.tab[3]).all()
    assert np.array_equal(out.tab[:, :28], tab, equal_nan=True)
    assert np.isnan(out.tab[3, 28:]).all() and np.isfinite(out.tab[:, 28:]).sum() > 6 * sym.size  # 除挖掉的缺线行外都有数
    assert out.y_fit is out.y and out.y_vol_orth is None  # 只多列，标签不动


def test_premium_windows_never_copy_the_whole_premium_matrix_per_row() -> None:
    """故障回归：首版 ``prem = premium_close[sym_idx, :]`` 把整条 [S, T] 溢价矩阵逐行复制成 [n, T]（真实开发面板一块 50,000 行 × 56,232 小时 ≈ 20.9 GiB），
    两个训练场同时起 6 个子进程时提交内存不够、4 个子进程建世界即崩。现在只物化 [n, 24] / [n, 72]：峰值内存必须远低于那一份 [n, T] 拷贝。"""
    import tracemalloc

    dense = _panel(days=400, n_symbols=6)
    premium = _premium(dense)
    rng = np.random.default_rng(5)
    sym = rng.integers(0, len(dense.symbols), size=300)
    hour = rng.integers(72, dense.n_hours, size=300)
    reference = xsf.xsec_struct_features(dense, premium, sym, hour)
    tracemalloc.start()
    try:
        again = xsf.xsec_struct_features(dense, premium, sym, hour)
        current, peak = tracemalloc.get_traced_memory()
        probe = np.ones((300, dense.n_hours))  # 自检：tracemalloc 看得见 numpy 的大数组
        _, peak_with_probe = tracemalloc.get_traced_memory()
        del probe
    finally:
        tracemalloc.stop()
    giant = sym.size * dense.n_hours * 8  # 旧写法那一份 [n, T] 拷贝的字节数
    assert peak_with_probe - current >= giant * 0.9 and np.array_equal(reference, again, equal_nan=True) and np.isfinite(reference).sum() > 0
    assert peak < giant / 2, (peak, giant)


# ======================================================================================
# 二、cs_vol_orth 标签：手算核对、截面恒等式、回退与因果独立
# ======================================================================================
def test_vol_orth_labels_match_a_hand_example_and_satisfy_the_section_identities() -> None:
    hour = np.zeros(4, dtype=np.int64)
    y_res = np.array([0.10, -0.05, 0.05, -0.10])
    vol = np.array([0.10, 0.20, 0.30, 0.40])
    out = vol_orth_labels(hour, y_res, vol)
    # v̄ = 0.25、ṽ = [-0.15, -0.05, 0.05, 0.15]、Σṽ² = 0.05、Σṽ·y = -0.025 → γ̂ = -0.5 → y⊥ = y_res + 0.5 ṽ
    np.testing.assert_allclose(out, [0.025, -0.075, 0.075, -0.025], rtol=0, atol=1e-11)  # 分母的 +1e-12 带来 ~1.5e-12 的偏差
    np.testing.assert_allclose(out, y_res - (-0.025 / (0.05 + 1e-12)) * (vol - vol.mean()), rtol=0, atol=1e-15)
    assert abs(np.mean(out)) < 1e-12 and abs(np.mean(out * (vol - vol.mean()))) < 1e-10
    # 三个成员 → 退回标准 y_res；四个成员但波动率截面方差为零 → 退回
    assert np.array_equal(vol_orth_labels(hour[:3], y_res[:3], vol[:3]), y_res[:3])
    assert np.array_equal(vol_orth_labels(hour, y_res, np.full(4, 0.2)), y_res)
    # 四行里一行 vol 缺失 → |S_t| = 3 < 4：整个时点退回标准 y_res（含 vol 缺失的那一行）
    short = vol_orth_labels(hour, y_res, np.array([0.10, 0.20, np.nan, 0.40]))
    assert np.array_equal(short, y_res)
    # 五行里一行 vol 缺失 → S_t = 4：其余四行照常正交化，vol 缺失的那一行不在 S_t 里 → NaN
    five_h, five_y = np.zeros(5, dtype=np.int64), np.r_[y_res, 0.02]
    five_v = np.array([0.10, 0.20, 0.30, 0.40, np.nan])
    mixed = vol_orth_labels(five_h, five_y, five_v)
    assert np.isnan(mixed[4]) and np.isfinite(mixed[:4]).all() and not np.array_equal(mixed[:4], y_res)
    members = np.flatnonzero(np.isfinite(mixed))
    assert abs(np.mean(mixed[members])) < 1e-12 and abs(np.mean(mixed[members] * (five_v[members] - five_v[members].mean()))) < 1e-10
    # 全缺的时点保持 NaN；未排序拒绝
    assert np.isnan(vol_orth_labels(hour, np.full(4, np.nan), vol)).all()
    with pytest.raises(ValueError, match="升序排列"):
        vol_orth_labels(np.array([1, 0]), np.zeros(2), np.ones(2))
    with pytest.raises(ValueError, match="同形"):
        vol_orth_labels(np.zeros(3), np.zeros(3), np.ones(2))


def test_vol_orth_labels_depend_only_on_their_own_timestamp() -> None:
    rng = np.random.default_rng(5)
    hour = np.repeat(np.arange(0, 400, 4), 12)
    y = rng.normal(0, 0.05, hour.size)
    vol = np.abs(rng.normal(0.2, 0.05, hour.size)) + 0.01
    base = vol_orth_labels(hour, y, vol)
    cut = hour.searchsorted(200)
    other = y.copy()
    other[cut:] += rng.normal(0, 1.0, other.size - cut)  # 篡改另一个时点起的所有标签
    later = vol_orth_labels(hour, other, vol)
    assert np.array_equal(base[:cut], later[:cut], equal_nan=True) and np.nanmax(np.abs(base[cut:] - later[cut:])) > 0.1
    edges = np.flatnonzero(np.diff(hour)) + 1
    for start, stop in zip(np.r_[0, edges], np.r_[edges, hour.size], strict=True):
        block = base[start:stop]
        ok = np.isfinite(block)
        assert ok.sum() >= 4 and abs(np.mean(block[ok])) < 1e-12 and abs(np.mean(block[ok] * (vol[start:stop][ok] - np.mean(vol[start:stop][ok])))) < 1e-10


def test_sample_table_y_fit_returns_vol_orth_only_when_present() -> None:
    def table(**kwargs) -> SampleTable:
        base = dict(symbols=("A",), start=T0, month_starts=(T0,), symbol_idx=np.zeros(1, dtype=np.int32), hour_idx=np.zeros(1, dtype=np.int64),
                    month_idx=np.zeros(1, dtype=np.int32), n_valid=np.ones(1, dtype=np.int64), eligible=np.ones(1, dtype=bool), y=np.array([1.0]),
                    sigma_day=np.ones(1), seq=np.zeros((1, 6, 2), dtype=np.float32), tab=np.zeros((1, 28)))
        return SampleTable(**base, **kwargs)

    absolute = table()  # absolute：y_fit 就是 y
    assert absolute.y_fit is absolute.y and absolute.y_vol_orth is None
    residual = table(y_residual=np.array([0.5]))
    assert residual.y_fit[0] == 0.5 and residual.y_vol_orth is None
    orth = table(y_residual=np.array([0.5]), y_vol_orth=np.array([0.25]))
    assert orth.y_fit is orth.y_vol_orth and orth.y_fit[0] == 0.25 and orth.y_residual[0] == 0.5  # y_residual 仍是原始口径
    assert WindowParams(label_mode=LABEL_VOL_ORTH).label_mode == LABEL_VOL_ORTH and LABEL_VOL_ORTH in LABEL_MODES
    with pytest.raises(ValueError, match="label_mode 只能是"):
        WindowParams(label_mode="cs_vol_orth_typo")


def test_build_samples_with_cs_vol_orth_keeps_raw_labels_and_orthogonalizes_per_timestamp() -> None:
    dense = _panel(days=60, n_symbols=8)
    pools = {dense.start + dt.timedelta(days=30 * k): list(dense.symbols) for k in range(2)}
    first, last = dense.start + dt.timedelta(days=30), dense.start + dt.timedelta(days=59, hours=20)
    plain = build_samples(dense, pools, first, last, WindowParams(label_mode="cs_residual"))
    orth = build_samples(dense, pools, first, last, WindowParams(label_mode=LABEL_VOL_ORTH))
    assert orth.y_vol_orth is not None and plain.y_vol_orth is None
    assert np.array_equal(orth.y, plain.y, equal_nan=True) and np.array_equal(orth.y_residual, plain.y_residual, equal_nan=True)  # 原始口径不动
    assert np.array_equal(orth.y_fit, orth.y_vol_orth, equal_nan=True) and np.array_equal(plain.y_fit, plain.y_residual, equal_nan=True)
    vol = orth.tab[:, TABLE_FEATURES.index("vol_168h")]
    res, out = orth.y_residual, orth.y_vol_orth
    assert np.isfinite(res).sum() >= 8 * 20 and np.isfinite(out).sum() <= np.isfinite(res).sum()
    assert np.isnan(out[np.isnan(res)]).all()  # 残差缺失的行 y⊥ 也缺失
    orthogonalized = 0
    edges = np.flatnonzero(np.diff(orth.hour_idx)) + 1
    for start, stop in zip(np.r_[0, edges], np.r_[edges, orth.n], strict=True):
        members = np.flatnonzero(np.isfinite(res[start:stop]) & np.isfinite(vol[start:stop]))
        if members.size >= 4 and np.sum((vol[start:stop][members] - vol[start:stop][members].mean()) ** 2) > 1e-12:
            block, v = out[start + members], vol[start + members]
            assert np.isfinite(block).all() and abs(np.mean(block)) < 1e-12 and abs(np.mean(block * (v - v.mean()))) < 1e-10
            assert not np.array_equal(block, res[start + members])  # 真的正交化了（γ̂ ≠ 0）
            orthogonalized += 1
        else:
            assert np.array_equal(out[start:stop][np.isfinite(res[start:stop])], res[start:stop][np.isfinite(res[start:stop])], equal_nan=True)
    assert orthogonalized >= 20


# ======================================================================================
# 三、流水线接线：默认关闭逐位不变；打开后宽度 / 快照 / 指纹 / 复用签名 / 登记常数
# ======================================================================================
def _smoke(name: str) -> tuple[dict, ai.AiParams]:
    cfg = _config(name)
    return cfg, ai.smoke_params(ai.load_params(cfg, run_id=name))


def test_switch_defaults_leave_snapshot_fingerprint_and_reuse_signature_unchanged() -> None:
    plain = _config("p23_lgbm_base_v2")  # 阶段二十三及以前的配置：没有这个键
    off = _config("p34_lgbm_28d_vorth")
    off["run"]["name"] = "p23_lgbm_base_v2"
    off["window"]["label_mode"] = "cs_residual"  # 同名、同标签：只有 xsec_struct_features: false 这一行之差（登记矩阵显式写 false）
    params_plain, params_off = ai.smoke_params(ai.load_params(plain, run_id="x")), ai.smoke_params(ai.load_params(off, run_id="x"))
    assert params_plain.xsec_struct is False and params_off.xsec_struct is False and not params_plain.needs_aux
    assert "xsec_struct_features" not in ai.snapshot(plain, params_plain)
    assert ai.snapshot(off, params_off).replace("    xsec_struct_features: false\n", "") == ai.snapshot(plain, params_plain)  # 显式 false 只多一行登记
    world_plain, world_off = ai.build_world(params_plain, smoke=True), ai.build_world(params_off, smoke=True)
    assert world_plain.table.tab.shape == (world_plain.table.n, 28) and world_off.table.tab.shape == (world_off.table.n, 28)
    assert world_plain.table.y_vol_orth is None and world_off.table.y_vol_orth is None
    base, signature = ai.world_fingerprint(world_plain, params_plain, ()), ai._reuse_signature(params_plain, smoke=True)
    assert not any(key.startswith("xsec") for key in signature) and ai.world_fingerprint(world_off, params_off, ()) == base
    assert ai._reuse_signature(params_off, smoke=True) == signature
    assert "内生结构" not in params_plain.config_line() and "内生结构" not in params_off.config_line()


def test_switch_on_registers_width_snapshot_fingerprint_signature_and_model_constants() -> None:
    plain = _config("p23_lgbm_base_v2")
    params_plain = ai.smoke_params(ai.load_params(plain, run_id="x"))
    base = ai.world_fingerprint(ai.build_world(params_plain, smoke=True), params_plain, ())
    labels = set()
    for name, spec in RUNS.items():
        cfg, params = _smoke(name)
        assert params.model_kind == spec["kind"] and params.xsec_struct is spec["xsec"] and params.window.label_mode == spec["label"]
        assert params.n_table_features == spec["width"] and len(params.table_feature_names) == spec["width"]
        assert params.table_feature_names[:28] == TABLE_FEATURES and params.needs_aux is spec["xsec"]
        assert params.batch2_groups is None and not params.multiscale_features and params.train_schedule.boundary_version == "strict_v2"
        assert params.sealed_from == DEV_SEALED_FROM and params.fold_cache and params.training_curves
        snapshot = ai.snapshot(cfg, params)
        assert snapshot.count(f"xsec_struct_features: {str(spec['xsec']).lower()}") == 2  # config 与 resolved 两处都列出
        assert ("label_mode: cs_vol_orth" in snapshot) is (spec["label"] == LABEL_VOL_ORTH)
        world = ai.build_world(params, smoke=True)
        assert world.table.tab.shape == (world.table.n, spec["width"])
        label = ai.world_fingerprint(world, params, ())
        assert label != base
        labels.add(label)
        signature = ai._reuse_signature(params, smoke=True)
        assert ("xsec_struct_features" in signature) is spec["xsec"] and signature["window"]["label_mode"] == spec["label"]
        assert ("内生结构" in params.config_line()) is spec["xsec"]
        if spec["xsec"]:
            extra = world.table.tab[:, 28:36]
            assert np.isfinite(extra[:, [0, 1, 2, 4, 5, 6, 7]]).sum() > 0  # 合成面板没有 ETH：只有 xlag_eth_lead4h_gap 整列 NaN
            assert np.isnan(extra[:, 3]).all()
        assert (world.table.y_vol_orth is not None) is (spec["label"] == LABEL_VOL_ORTH)
        if spec["label"] == LABEL_VOL_ORTH:
            assert world.table.y_fit is world.table.y_vol_orth
        if spec["kind"] == "mlp_multitask":
            pytest.importorskip("torch")  # 返工 P2：只有 models_mlp.build_mlp 这一段断言依赖可选的 torch（Gate 1 环境实跑、不跳过）
            model = mlp.build_mlp("mlp_multitask", params.model_params, in_features=spec["width"])
            assert sum(t.numel() for t in model.parameters() if t.requires_grad) == 10_405  # 登记的闭式参数量
        else:
            assert params.model_kind == "lgbm" and params.model_params.n_estimators == 1000
    assert len(labels) == len(RUNS)
    # y_vol_orth 只在非 None 时进指纹：改一个有限值 → 指纹变；把 y_vol_orth 置 None（同时 y_residual 不变）→ 指纹等于 cs_residual 同宽度场
    cfg, params = _smoke("p34_lgbm_28d_vorth")
    world = ai.build_world(params, smoke=True)
    changed = dataclasses.replace(world.table, y_vol_orth=world.table.y_vol_orth + np.where(np.isfinite(world.table.y_vol_orth), 0.01, 0.0))
    assert ai.world_fingerprint(dataclasses.replace(world, table=changed), params, ()) != ai.world_fingerprint(world, params, ())
    res_cfg, res_params = _smoke("p23_lgbm_base_v2")
    res_world = ai.build_world(res_params, smoke=True)
    assert np.array_equal(res_world.table.y_residual, world.table.y_residual, equal_nan=True)  # 同一合成面板：残差标签逐位相同


def test_illegal_combinations_are_refused() -> None:
    for bad in ("yes", 1, [True]):
        cfg = _config("p34_lgbm_36d_res")
        cfg["window"]["xsec_struct_features"] = bad
        with pytest.raises(ValueError, match="只能是 true / false"):
            ai.load_params(cfg)
    tcn = yaml.safe_load((AI_DIR / "p9_ai_n1_tcn30k.yaml").read_text(encoding="utf-8"))
    tcn["window"]["xsec_struct_features"] = True
    with pytest.raises(ValueError, match="只配 model.kind: lgbm / mlp_multitask"):
        ai.load_params(tcn)
    ridge = yaml.safe_load((AI_DIR / "p9_ai_b1_ridge.yaml").read_text(encoding="utf-8")) if (AI_DIR / "p9_ai_b1_ridge.yaml").is_file() else None
    if ridge is not None:
        ridge["window"]["label_mode"] = LABEL_VOL_ORTH
        with pytest.raises(ValueError, match="只配 model.kind: lgbm / mlp_multitask"):
            ai.load_params(ridge)
    no_aux = _config("p34_lgbm_36d_res")
    no_aux["data"].pop("aux_panel_dir")
    with pytest.raises(ValueError, match="aux_panel_dir"):
        ai.load_params(no_aux)
    stacked = _config("p34_lgbm_36d_res")
    stacked["window"]["batch2_feature_groups"] = ["pack_p"]
    with pytest.raises(ValueError, match="不配扩展特征"):
        ai.load_params(stacked)
    stacked = _config("p34_mlp_36d_vorth")
    stacked["window"]["extended_features"] = True
    with pytest.raises(ValueError, match="不配扩展特征"):
        ai.load_params(stacked)
    multiscale = _config("p34_lgbm_36d_vorth")
    multiscale["window"]["multiscale_features"] = True
    with pytest.raises(ValueError, match="不配扩展特征"):
        ai.load_params(multiscale)
    horizon = _config("p34_mlp_36d_vorth")
    horizon["model"]["params"]["label_horizon_hours"] = 48
    horizon["folds"]["purge_hours"] = 76
    with pytest.raises(ValueError, match="label_horizon_hours 只配 absolute / cs_residual"):
        ai.load_params(horizon)


def test_smoke_runs_carry_the_36d_and_vol_orth_registrations_end_to_end() -> None:
    pytest.importorskip("torch")  # 返工 P2：两场 MLP 冒烟依赖可选的 torch（Gate 1 环境实跑、不跳过）
    for name in ("p34_lgbm_36d_res", "p34_lgbm_36d_vorth", "p34_lgbm_28d_vorth"):
        _, params = _smoke(name)
        world = ai.build_world(params, smoke=True)
        rows, pred, info, _ = ai.fit_fold(world, params, 0, 42)
        assert rows.size > 0 and pred.shape == (rows.size,) and np.isfinite(pred).all() and info["best_epoch"] >= 1
        if params.xsec_struct:
            assert info.get("n_features", 36) == 36  # 树模型的登记里没有 n_features 时按宽度核对
    for name in ("p34_mlp_36d_res", "p34_mlp_36d_vorth"):
        _, params = _smoke(name)
        world = ai.build_world(params, smoke=True)
        rows, pred, info, _ = ai.fit_fold(world, params, 0, 42)
        assert pred.shape == (rows.size,) and np.isfinite(pred).all()
        assert info["n_features"] == 36 and info["n_params"] == 10_405 and "cost_aware" in info


# ======================================================================================
# 四、TRADING_FAST_FIT=0 对 =1 的逐位回归（CPU 冒烟折；正式 GPU 训练前的真折门禁另见 scripts/run_phase34_fast_fit_record.py）
# ======================================================================================
def test_fast_fit_zero_vs_one_are_bit_identical_on_the_smoke_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")  # 返工 P2：依赖可选的 torch（Gate 1 环境实跑、不跳过）
    _, params = _smoke("p34_mlp_36d_vorth")
    params = dataclasses.replace(params, model_params=dataclasses.replace(params.model_params, device="cpu", max_epochs=1, patience=1))
    world = ai.build_world(params, smoke=True)
    timing = ("seconds", "peak_rss_mb", "peak_gpu_mb")
    outs = {}
    for value in ("0", "1"):
        monkeypatch.setenv("TRADING_FAST_FIT", value)
        rows, pred, info, _ = ai.fit_fold(world, params, 0, 42)
        assert info["n_features"] == 36 and info["n_params"] == 10_405
        outs[value] = (rows, pred, info.pop("_cs_loss_alt_pred", None), {k: v for k, v in info.items() if k not in timing})
    assert np.array_equal(outs["0"][0], outs["1"][0]) and np.array_equal(outs["0"][1], outs["1"][1], equal_nan=True)
    assert np.array_equal(outs["0"][2], outs["1"][2], equal_nan=True)  # 并行选轮检查点的测试预测也逐位相同
    assert repr(outs["0"][3]) == repr(outs["1"][3])  # 训练诊断（去掉耗时）逐字相同
    monkeypatch.setenv("TRADING_FAST_FIT", "2")
    with pytest.raises(ValueError, match="TRADING_FAST_FIT 只接受 0 或 1"):
        ai.world_fingerprint(world, params, ())
    monkeypatch.setenv("TRADING_FAST_FIT", "1")
    assert ai.world_fingerprint(world, params, ()) != ai.world_fingerprint(world, dataclasses.replace(params, xsec_struct=False), ())  # 开关进指纹



# ======================================================================================
# 八、横向对比模块（Track 2）：合成格 / 合成训练场的登记核验与三门门槛的逐项判定、物理读数的手算核对
# ======================================================================================
from types import SimpleNamespace  # noqa: E402

from src.joint import compare_p32 as cp32  # noqa: E402
from src.joint import compare_p34 as cp34  # noqa: E402

CELL_A, CELL_B, CELL_O = "p34_blend_36d_res_regd", "p34_blend_36d_vorth_regd", "p34_blend_regd_vorth_7030"
PATTERN = (((np.arange(1918) * 7919) % 101) - 50) / 100.0  # 确定性、零均值附近、|r| ≤ 0.5 的非常数日收益（相关性 / 夏普 / LOYO 都能算，净值恒正）


def _level(sharpe: float, mdd: float = -0.12, turnover: float = 50.0, *, daily: bool = True) -> dict:
    days = cp32.expected_calendar("full")
    block = {"metrics": {"sharpe": sharpe, "max_drawdown": mdd, "ann_return": 0.2}, "turnover": {"monthly_one_way_turnover": turnover / 12.0}, "turnover_annual": turnover}
    if daily:
        block.update(daily_dates=list(days), daily_returns=PATTERN.tolist())
    return block


def _cell_summary(cell_id: str, *, sharpe: float, stress: float | None = None, mdd: float = -0.12, turnover: float = 50.0, by_group: tuple[float, float, float] | None = None,
                  phase: float | None = None, window_days: int = 1918, with_stress: bool = True) -> dict:
    """一个融合格汇总的合成版（键位与 cells.p34_run_cell 落盘的 summary.json 相同；日历取登记日历）。"""
    cell = ce.p34_find_cell(cell_id)
    stress = sharpe - 0.2 if stress is None else stress
    groups_sharpes = by_group or (sharpe, sharpe, sharpe)
    tiers = {"0.0800%": None, "0.1500%": None, "maker_002": None} if with_stress else {"0.0800%": None, "maker_002": None}
    groups = {}
    for group, value in zip(cp34.GROUPS, groups_sharpes, strict=True):
        levels = {tier: _level(value if tier == "0.0800%" else (stress if tier == "0.1500%" else value + 0.1), mdd, turnover, daily=tier != "maker_002") for tier in tiers}
        groups[group] = {"levels": levels, "phases": {h: {"metrics": {"sharpe": phase if phase is not None else value}} for h in cp34.HOURS}, "blend": {"n_timestamps_kept": 10},
                       "rank_ic": 0.03, "execution": {}, "watch": None, "exposure": {}}
    constrained = {}
    for capital in cell.capitals:
        constrained[ce.Cell34.key(capital, "binance_usdm")] = {"profile": "binance_usdm", "capital": float(capital), "affordability_mode": None, "groups": {
            g: {"levels": {tier: _level(value) for tier in cp34.TIERS}, "execution": {tier: {"rejected": {"share_of_requested": 0.01}} for tier in cp34.TIERS},
                "residual_hours": {tier: 10 for tier in cp34.TIERS}, "affordability_guard": {tier: None for tier in cp34.TIERS}} for g, value in zip(cp34.GROUPS, groups_sharpes, strict=True)}}
    return {"cell": cell_id, "stage": ce.P34_STAGE, "track": "orth", "sources": [{"run": run, "weight": weight} for run, weight in cell.sources], "gate_branch": cell.gate_branch,
            "cost": {"base_tag": "0.0800%", "levels": list(cp34.ORTH_CONT_TIERS) if with_stress else list(cp34.TIERS), "constrained_levels": list(cp34.TIERS)},
            "rules": {"regime_scale_mode": "defensive", "resize_fraction": 0.5, "deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True},
            "path_switch": {"affordability_mode": None, "exclude_top_adv_k": 0, "open_fraction": None},
            "window": {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00", "n_days": window_days, "n_folds": 21},
            "groups": groups, "constrained": constrained, "sources_sha256": {f"E:/repo/{ce.LOCAL_ROOT}/{run}": {g: f"{run}-{g}" for g in cp34.GROUPS} for run, _ in cell.sources}}  # 键 = 来源目录的绝对路径（P32Worlds.source_sha）


def test_orth_cell_problems_is_fail_closed_on_every_registered_field():
    good = _cell_summary(CELL_A, sharpe=1.6)
    assert cp34.orth_cell_problems(CELL_A, good) == []
    runs = {run: {"predictions_sha256": {g: f"{run}-{g}" for g in cp34.GROUPS}} for run, _ in ce.p34_find_cell(CELL_A).sources}
    assert cp34.orth_cell_problems(CELL_A, good, runs) == []
    forged = json.loads(json.dumps(good))
    forged["sources_sha256"]["E:/repo/" + f"{ce.LOCAL_ROOT}/p34_mlp_36d_res"]["g2"] = "other"
    assert any("SHA-256" in p for p in cp34.orth_cell_problems(CELL_A, forged, runs))
    assert cp34.orth_cell_problems("p34_exec_base", good) == ["p34_exec_base 不是 Track 2 的融合格"]
    bad = json.loads(json.dumps(good))
    bad["sources"][0]["weight"], bad["gate_branch"] = 0.7, "B_overlay"
    assert any("融合来源" in p for p in cp34.orth_cell_problems(CELL_A, bad)) and any("判定分支" in p for p in cp34.orth_cell_problems(CELL_A, bad))
    bad = json.loads(json.dumps(good))
    del bad["groups"]["g2"]["levels"]["0.1500%"]
    bad["cost"]["levels"] = list(cp34.TIERS)
    assert any("缺连续费率档 ['0.1500%']" in p for p in cp34.orth_cell_problems(CELL_A, bad)) and any("费率档" in p for p in cp34.orth_cell_problems(CELL_A, bad))
    bad = json.loads(json.dumps(good))
    bad["path_switch"]["affordability_mode"], bad["rules"]["resize_fraction"] = "skip_unaffordable", 0.0
    assert any("未登记的守卫" in p for p in cp34.orth_cell_problems(CELL_A, bad)) and any("不是 REGIME_D" in p for p in cp34.orth_cell_problems(CELL_A, bad))
    bad = json.loads(json.dumps(good))
    bad["window"]["n_days"] = 1917
    del bad["constrained"]["2000_binance_usdm"]
    assert any("1917 天" in p for p in cp34.orth_cell_problems(CELL_A, bad)) and any("受限资金档" in p for p in cp34.orth_cell_problems(CELL_A, bad))
    bad = json.loads(json.dumps(good))
    bad["constrained"]["1000_binance_usdm"]["groups"]["g1"]["affordability_guard"]["0.0800%"] = {"mode": "skip_unaffordable", "counts": {}}
    assert any("守卫关闭却带了守卫统计块" in p for p in cp34.orth_cell_problems(CELL_A, bad))
    bad = json.loads(json.dumps(good))
    bad["groups"]["g3"]["phases"].pop("16")
    bad["groups"]["g3"]["rank_ic"] = None
    assert any("六时点不齐" in p for p in cp34.orth_cell_problems(CELL_A, bad)) and any("缺融合统计或 RankIC" in p for p in cp34.orth_cell_problems(CELL_A, bad))


def _write_matrix(root: Path) -> dict:
    (root / "docs").mkdir(exist_ok=True)
    text = (REPO_ROOT / "docs/phase34_matrix.yaml").read_text(encoding="utf-8")
    (root / "docs" / "phase34_matrix.yaml").write_text(text, encoding="utf-8")
    return yaml.safe_load(text)["track2_orth_arch"]["training_runs"]


def _run_summary(root: Path, run_id: str, *, label_mode: str, n_features: int, kind: str, n_params: int | None, training: dict) -> dict:
    days = cp32.expected_calendar("full")
    levels = {tier: {"metrics": {"sharpe": 1.0, "max_drawdown": -0.1}, "turnover": {"monthly_one_way_turnover": 5.0}, "daily_dates": list(days), "daily_returns": PATTERN.tolist()} for tier in cp34.RUN_TIERS}
    summary = {"run_id": run_id, "stage": ce.P34_STAGE, "label_mode": label_mode, "model": {"kind": kind, "n_features": n_features, "n_params": n_params}, "seeds": ["g1", "g2", "g3"],
               "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00", "n_folds": 21}, "folds": [{"fold_id": k} for k in range(21)],
               "runs": {g: {"levels": levels, "phases": {h: {"metrics": {"sharpe": 1.0}} for h in cp34.HOURS}} for g in cp34.GROUPS}}
    folder = root / "reports" / "indep_ai" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    spec = cp34.training_specs(root)[run_id]
    resolved = {"window": {"xsec_struct_features": spec["xsec_struct_features"], "label_mode": spec["label_mode"]}, "model": {"kind": spec["kind"]},
                "data": {"aux_panel_dir": spec.get("aux_panel_dir"), "end": "2026-05-31 23:00:00"}, "run": {"seeds": training["seeds"], "ensemble_groups": training["ensemble_groups"]}}
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": resolved}), encoding="utf-8")
    for g in cp34.GROUPS:
        (root / ce.LOCAL_ROOT / run_id).mkdir(parents=True, exist_ok=True)
        (root / ce.LOCAL_ROOT / run_id / f"predictions_{g}.parquet").write_bytes(b"x")
    return summary


def test_training_run_problems_is_fail_closed_and_load_refuses(tmp_path: Path):
    training = _write_matrix(tmp_path)
    summary = _run_summary(tmp_path, "p34_lgbm_36d_res", label_mode="cs_residual", n_features=36, kind="lgbm", n_params=None, training=training)
    assert cp34.training_run_problems(tmp_path, "p34_lgbm_36d_res") == []
    summary["label_mode"], summary["model"]["n_features"] = "cs_vol_orth", 28
    summary["runs"]["g3"]["levels"]["0.1500%"]["daily_dates"][-1] = "2026-06-01"
    summary["window"]["n_folds"] = 20
    (tmp_path / "reports" / "indep_ai" / "p34_lgbm_36d_res" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    problems = "；".join(cp34.training_run_problems(tmp_path, "p34_lgbm_36d_res"))
    assert "label_mode='cs_vol_orth'" in problems and "输入宽度 28" in problems and "越界" in problems and "折数 20" in problems
    snap = tmp_path / "reports" / "indep_ai" / "p34_lgbm_36d_res" / "config_snapshot.yaml"
    resolved = yaml.safe_load(snap.read_text(encoding="utf-8"))
    resolved["resolved"]["run"]["seeds"] = [42]
    resolved["resolved"]["window"]["xsec_struct_features"] = False
    snap.write_text(yaml.safe_dump(resolved), encoding="utf-8")
    problems = "；".join(cp34.training_run_problems(tmp_path, "p34_lgbm_36d_res"))
    assert "种子 [42]" in problems and "xsec_struct_features=False" in problems
    (tmp_path / ce.LOCAL_ROOT / "p34_lgbm_36d_res" / "predictions_g2.parquet").unlink()
    assert any("predictions_g2.parquet 不在" in p for p in cp34.training_run_problems(tmp_path, "p34_lgbm_36d_res"))
    assert cp34.training_run_problems(tmp_path, "p34_mlp_36d_res") == ["p34_mlp_36d_res 的 summary.json 不在"]
    assert cp34.training_run_problems(tmp_path, "p34_nope") == ["p34_nope 不在矩阵登记的训练场里"]
    mlp = _run_summary(tmp_path, "p34_mlp_36d_vorth", label_mode="cs_vol_orth", n_features=36, kind="mlp_multitask", n_params=9_637, training=training)
    assert any("参数量 9637" in p for p in cp34.training_run_problems(tmp_path, "p34_mlp_36d_vorth"))  # 登记的是闭式 10,405
    mlp["model"]["n_params"] = 10_405
    (tmp_path / "reports" / "indep_ai" / "p34_mlp_36d_vorth" / "summary.json").write_text(json.dumps(mlp), encoding="utf-8")
    assert cp34.training_run_problems(tmp_path, "p34_mlp_36d_vorth") == []
    with pytest.raises(ValueError, match="缺证"):
        cp34.load_training_runs(tmp_path)  # 五场里还有三场没落盘 → 拒绝读取全部


def test_worst_days_and_daily_correlation_match_hand_values():
    days = cp32.expected_calendar("full")
    ref = np.zeros(len(days))
    ref[:192] = -0.01
    cand = ref.copy()
    cand[:192] = -0.005  # 在参照最惨的 192 天上少亏一半

    def wrap(series: np.ndarray) -> dict:
        return {"groups": {g: {"levels": {"0.0800%": {"daily_dates": list(days), "daily_returns": series.tolist()}}} for g in cp34.GROUPS}}

    wd = cp34.worst_days_improvement(wrap(cand), wrap(ref))
    assert wd["n_days"] == 192 and wd["reference_cum_return"] == pytest.approx((1 - 0.01) ** 192 - 1) and wd["candidate_cum_return"] == pytest.approx((1 - 0.005) ** 192 - 1)
    assert wd["improvement"] == pytest.approx(wd["candidate_cum_return"] - wd["reference_cum_return"]) and wd["improvement"] > 0 and wd["first_day"] == days[0]
    assert cp34.worst_days_improvement(wrap(ref), wrap(ref))["improvement"] == 0.0
    rng = np.random.default_rng(0)
    a = rng.standard_normal(len(days))
    corr = cp34.daily_abs_corr(wrap(a), wrap(-a))
    assert corr["median_abs_by_group"] == pytest.approx(1.0) and corr["mean_series"] == pytest.approx(-1.0) and corr["by_group"]["g2"] == pytest.approx(1.0)
    other = wrap(a)
    other["groups"]["g1"]["levels"]["0.0800%"]["daily_dates"] = list(days)[1:] + ["2026-06-01"]
    with pytest.raises(ValueError, match="日期向量"):
        cp34.daily_abs_corr(other, wrap(a))


def _preds(seed: int, *, n_days: int = 6, members: int = 10, label_noise: float = 0.5) -> dict:
    """三组 ×（6 个 UTC 时点 × ``n_days`` 天）× ``members`` 个成员的合成预测（同一时点的成员连续）；``pred`` ≈ −``vol``，标签 = 预测 + 噪声。"""
    rng = np.random.default_rng(seed)
    out = {}
    for group in cp34.GROUPS:
        stamps = np.repeat(24 * np.arange(n_days)[:, None] + np.arange(0, 24, 4)[None, :], members).ravel()
        vol = rng.random(stamps.size) + 0.5
        pred = -vol + 0.01 * rng.standard_normal(stamps.size)
        out[group] = {"rows": np.arange(stamps.size), "hour": stamps, "pred": pred, "label": pred + label_noise * rng.standard_normal(stamps.size), "vol": vol}
    return out


def test_physical_readouts_match_hand_values_on_synthetic_predictions():
    world = SimpleNamespace(table=SimpleNamespace(start=dt.datetime(2021, 3, 1, tzinfo=dt.UTC)))
    preds = {"A": _preds(1)}
    preds["B"] = {g: {**part, "pred": -part["pred"]} for g, part in preds["A"].items()}  # B = −A：18 格预测相关都 ≈ −1
    preds["C"] = _preds(3)  # 与 A 独立：18 格预测相关 ≈ 0；偏秩相关的控制变量必须与探针不共线，所以用 C 不用 B
    vc = cp34.vol_correlation(preds)
    assert vc["A"]["median_rho"] < -0.95 and vc["A"]["median_abs_rho"] > 0.95 and vc["B"]["median_rho"] > 0.95 and vc["B"]["median_abs_rho"] == pytest.approx(vc["A"]["median_abs_rho"])
    assert vc["A"]["by_group"]["g1"]["n_timestamps"] == len(np.unique(preds["A"]["g1"]["hour"])) == 36
    pw = cp34.pairwise_corr_18(preds, ["A", "B", "C"])
    assert set(pw["pairs"]) == {"A|B", "A|C", "B|C"} and len(pw["pairs"]["A|B"]["cells"]) == 18 and pw["pairs"]["A|B"]["median"] < -0.9 and pw["pairs"]["A|B"]["median_abs"] > 0.9
    assert abs(pw["pairs"]["A|C"]["median"]) < 0.3 and abs(pw["pairs"]["B|C"]["median"]) < 0.3
    with pytest.raises(ValueError, match="只凑齐"):
        cp32._require_18({"g1@00": 1.0}, "合成")  # 18 格不齐 → 拒绝出读数（pairwise / partial 都经这一道）
    pr = cp34.partial_rank_18(preds, "A", ("C",), world=world)
    assert len(pr["cells"]) == 18 and pr["full"]["n_positive"] == 18 and pr["full"]["median"] > 0.3  # A 的标签 ≈ A 的预测 → 控制独立的 C 后仍正相关
    assert pr["early"]["n_positive"] == 18 and pr["recent"]["n_cells"] == 0  # 合成世界从 2021-03 起、只有 6 天 → 全在早期
    exact = {"A": _preds(1, label_noise=0.0), "C": preds["C"]}
    assert cp34.partial_rank_18(exact, "A", ("C",), world=world)["full"]["median"] == pytest.approx(1.0, abs=1e-9)  # 标签 = 预测 → 偏秩相关恰为 1
    with pytest.raises(ValueError, match="没有一个时点"):
        cp34.vol_correlation({"A": {g: {**preds["A"][g], "vol": np.ones_like(preds["A"][g]["vol"])} for g in cp34.GROUPS}})  # vol 常数 → 每个时点的秩相关都无定义


def test_three_orth_gates_decide_each_registered_item_on_synthetic_summaries(monkeypatch: pytest.MonkeyPatch):
    t = yaml.safe_load((REPO_ROOT / "docs/phase34_matrix.yaml").read_text(encoding="utf-8"))["track2_orth_arch"]["gates"]
    a = t["K_ORTH34_BRANCH_A"]
    ref = _cell_summary(CELL_A, sharpe=1.6438, stress=1.4624, mdd=-0.126, turnover=55.0, phase=1.1)
    ref["cell"] = cp34.REGIME_D_ID
    good = _cell_summary(CELL_A, sharpe=a["utc00_08_direct_min"], stress=a["utc00_15_min"], mdd=-0.12, turnover=60.0, phase=0.96)
    gate = cp34.gate_orth_branch_a(good, ref, t3_daily=None, root=REPO_ROOT)
    assert [c["ok"] for c in gate["checks"]] == [True, True, True, True, True, False] and not gate["passed"] and gate["n_checks"] == 6  # ⑥ T3 参照缺证不算通过
    monkeypatch.setattr(cp34, "_t3_corr", lambda summary, t3_daily: (0.10, {"g1": 1918, "g2": 1918, "g3": 1918}))
    gate = cp34.gate_orth_branch_a(good, ref, t3_daily=None, root=REPO_ROOT)
    assert gate["passed"] and gate["checks"][0]["value"]["direct"] is True and gate["checks"][0]["value"]["alt"] is False and gate["checks"][5]["value"]["abs_corr"] == 0.10
    alt = _cell_summary(CELL_A, sharpe=a["utc00_08_alt_min"], stress=a["utc00_15_min"], mdd=-0.12, turnover=60.0, phase=a["six_phase_median_alt_min"])
    gate = cp34.gate_orth_branch_a(alt, ref, t3_daily=None, root=REPO_ROOT)
    assert gate["passed"] and gate["checks"][0]["value"]["direct"] is False and gate["checks"][0]["value"]["alt"] is True
    wide = _cell_summary(CELL_A, sharpe=1.70, stress=1.5, mdd=-0.12, turnover=60.0, by_group=(1.5, 1.7, 1.9), phase=0.96)
    gate = cp34.gate_orth_branch_a(wide, ref, t3_daily=None, root=REPO_ROOT)
    assert gate["checks"][3]["ok"] is False and gate["checks"][3]["value"]["seed_range"] == pytest.approx(0.4) and gate["n_passed"] == 5
    assert cp34.gate_orth_branch_a(_cell_summary(CELL_A, sharpe=1.7, phase=0.5), ref, t3_daily=None, root=REPO_ROOT)["checks"][1]["ok"] is False  # 六时点最差 0.5 < 0.959
    with pytest.raises(ValueError, match="0.15% 压力档"):
        cp34.gate_orth_branch_a(_cell_summary(CELL_A, sharpe=1.7, with_stress=False), ref, t3_daily=None, root=REPO_ROOT)
    # 叠加准入：合成格与参照的日收益同一模式 → 最惨 10% 日改善 = 0 → ③ 不过（门槛 > 0）
    over = _cell_summary(CELL_O, sharpe=1.65, stress=1.47, mdd=-0.11, turnover=55.0, phase=1.25)
    gate = cp34.gate_orth_b_overlay(over, ref, t3_daily=None, root=REPO_ROOT)
    assert [c["ok"] for c in gate["checks"]] == [True, True, False, True, True] and gate["checks"][2]["value"]["improvement"] == 0.0 and gate["checks"][2]["value"]["n_days"] == 192
    assert gate["checks"][1]["value"]["mdd_improvement"] == pytest.approx(0.016)
    worse = _cell_summary(CELL_O, sharpe=1.60, stress=1.40, mdd=-0.13, turnover=55.0, phase=1.25)
    gate = cp34.gate_orth_b_overlay(worse, ref, t3_daily=None, root=REPO_ROOT)
    assert gate["checks"][1]["value"]["main"] is False and gate["checks"][1]["value"]["alt"] is False and gate["checks"][0]["ok"] is True  # 六时点中位 1.25 > 1.206 仍过
    low_phase = _cell_summary(CELL_O, sharpe=1.65, stress=1.47, mdd=-0.11, phase=1.2)
    assert cp34.gate_orth_b_overlay(low_phase, ref, t3_daily=None, root=REPO_ROOT)["checks"][0]["ok"] is False  # 六时点中位 = 1.2 ≤ 1.206（严格大于）
    # 机制体检：物理读数来自 orth_diagnostics 的同一套键
    diag = {"vol_corr": {CELL_B: {"median_abs_rho": 0.4, "median_rho": -0.4}, cp34.REGIME_D: {"median_abs_rho": 0.8, "median_rho": -0.8}},
            "daily_corr_vs_regime_d": {CELL_B: {"median_abs_by_group": 0.5, "mean_series": 0.5}},
            "pairwise": {f"{cp34.REGIME_D}|{CELL_B}": {"median": 0.5, "median_abs": 0.5, "cells": {}}},
            "partial_rank": {CELL_B: {"full": {"median": 0.02, "n_positive": 14}, "early": {"median": 0.02, "n_positive": 14}, "recent": {"median": 0.02, "n_positive": 14}, "cells": {}}}}
    cand = _cell_summary(CELL_B, sharpe=0.9, stress=0.8, phase=0.8)
    gate = cp34.gate_orth_b_standalone(cand, ref, diagnostics=diag, root=REPO_ROOT)
    assert gate["passed"] and [c["ok"] for c in gate["checks"]] == [True, True, True, True] and gate["checks"][0]["value"]["drop"] == pytest.approx(0.4)
    diag["vol_corr"][CELL_B]["median_abs_rho"] = 0.6  # 只降 0.2 < 0.30
    diag["partial_rank"][CELL_B]["full"]["n_positive"] = 10
    diag["daily_corr_vs_regime_d"][CELL_B]["median_abs_by_group"] = 0.9
    diag["pairwise"][f"{cp34.REGIME_D}|{CELL_B}"]["median_abs"] = 0.9
    gate = cp34.gate_orth_b_standalone(cand, ref, diagnostics=diag, root=REPO_ROOT)
    assert [c["ok"] for c in gate["checks"]] == [False, False, False, True] and gate["n_passed"] == 1
    diag["daily_corr_vs_regime_d"][CELL_B]["median_abs_by_group"] = 0.64  # 日收益相关过线即 ② 过（「或」）
    assert cp34.gate_orth_b_standalone(cand, ref, diagnostics=diag, root=REPO_ROOT)["checks"][1]["ok"] is True
    weak = _cell_summary(CELL_B, sharpe=0.5, phase=0.5)
    assert cp34.gate_orth_b_standalone(weak, ref, diagnostics=diag, root=REPO_ROOT)["checks"][3]["ok"] is False


# ======================================================================================
# 九、融合格读入口 load_orth_cells：受限资金档的键按 "<资金>_<档案名>" 对上，日历与来源哈希逐项 fail-closed
#    （回归：首版把 cell.constrained 的 (资金, 档案) 元组直接当字典键用，真实格全部被误报「缺基准档」——合成夹具本身是对的，
#    只是此前没有任何用例走读入口；本节把完成标记核验 / JSON 读取 / 训练场读取三处替换成合成件后走完整条读入口）
# ======================================================================================
CELL_C, CELL_D = "p34_blend_regd_vorth_7030", "p34_blend_36d_res_vorth_7030"
ORTH_IDS = (CELL_A, "p34_blend_36d_vorth_regd", CELL_C, CELL_D)


def _fake_runs(**override: dict) -> dict:
    """五个训练场的登记哈希（与 _cell_summary 的 sources_sha256 同式："<运行名>-<组>"），可按键覆盖。"""
    runs = {name: {"predictions_sha256": {g: f"{name}-{g}" for g in cp34.GROUPS}} for cell in ce.p34_cells() if cell.track == "orth" for name, _ in cell.sources}
    runs.update(override)
    return runs


def _patch_readers(monkeypatch: pytest.MonkeyPatch, summaries: dict[str, dict], runs: dict) -> None:
    """完成标记核验与 JSON 读取换成合成件：verify_landed_cell 返回 <根>/<目录>/<格名>，_load_json 按目录名（= 格名）取合成汇总。"""
    monkeypatch.setattr(cp34, "load_training_runs", lambda root: runs)
    monkeypatch.setattr(cp34.cp32, "verify_landed_cell", lambda root, folder, cell_id, require_details=True: Path("E:/fake") / folder / cell_id)
    monkeypatch.setattr(cp34, "_load_json", lambda path: summaries[path.parent.name])


def test_load_orth_cells_reads_all_four_cells_with_the_registered_constrained_keys(monkeypatch: pytest.MonkeyPatch):
    summaries = {cid: _cell_summary(cid, sharpe=1.5) for cid in ORTH_IDS}
    _patch_readers(monkeypatch, summaries, _fake_runs())
    loaded = cp34.load_orth_cells(Path("E:/fake"))
    assert sorted(loaded) == sorted(ORTH_IDS)  # 四格全部读入：没有一格被「缺基准档」误拒（受限资金档键 = "<资金>_<档案名>"）


def test_load_orth_cells_is_fail_closed_on_missing_capital_truncated_calendar_and_source_hash(monkeypatch: pytest.MonkeyPatch):
    good = _cell_summary(CELL_A, sharpe=1.5)
    summaries = {cid: _cell_summary(cid, sharpe=1.5) for cid in ORTH_IDS}
    _patch_readers(monkeypatch, summaries, _fake_runs())
    assert set(cp34.load_orth_cells(Path("E:/fake"))) == set(ORTH_IDS)

    bad = json.loads(json.dumps(good))  # 缺第二个资金档
    del bad["constrained"]["2000_binance_usdm"]
    summaries[CELL_A] = bad
    with pytest.raises(ValueError, match="受限资金档"):
        cp34.load_orth_cells(Path("E:/fake"))

    bad = json.loads(json.dumps(good))  # $1k 受限档 g2 的基准档日历截掉最后一天
    cut = cp32.expected_calendar("full")[:-1]
    bad["constrained"]["1000_binance_usdm"]["groups"]["g2"]["levels"]["0.0800%"] = _level(1.5) | {"daily_dates": list(cut), "daily_returns": PATTERN.tolist()[:-1]}
    summaries[CELL_A] = bad
    with pytest.raises(ValueError, match="日历"):
        cp34.load_orth_cells(Path("E:/fake"))

    bad = json.loads(json.dumps(good))  # 来源预测哈希与训练场落盘不同
    bad["sources_sha256"]["E:/repo/" + f"{ce.LOCAL_ROOT}/p34_mlp_36d_res"]["g3"] = "tampered"
    summaries[CELL_A] = bad
    with pytest.raises(ValueError, match="SHA-256"):
        cp34.load_orth_cells(Path("E:/fake"))

    summaries[CELL_A] = good  # 全部恢复后再次可读
    assert set(cp34.load_orth_cells(Path("E:/fake"))) == set(ORTH_IDS)
