"""阶段十五-A：纯规则新支柱 CS_BASIS（docs/PHASE15A_CS_BASIS_SPEC.md；任务书 docs/TASK_BRIEF_PHASE15.md Step 1）。

覆盖：
一、AST 隔离（双向）：`src/basis_ls/` 只依赖共享底座（config / data / judge）与自己，模块集合精确锁定；其他分支与共享底座不提到本包；
    跨分支路径只出现在对比模块里，且必须写明它读了什么；导入本包不加载 torch / catboost / lightgbm / sklearn；
二、封存红线：`data.sealed_from` 必须等于 `DEV_SEALED_FROM`，`data.end` 不得越过封存起点；未约定的键直接报错；
三、币池：与 `P13_BASE`（`src.indep_ai.universe`）在同一份面板上逐月逐成员相同；
四、信号：资金费 / 基差因子、截面 Winsorize + Z-score、等权复合的退化、|S_t| 门槛、20 日已实现波动的手算核对；未来扰动对更早信号逐位不变；
五、状态机与账户级流水线：开仓 / 维持 / 反手 / 调仓的边界、净敞口只缩重侧、总杠杆上限、组合波动缩放、24H / 72H 决策时钟与相位；
六、逐小时账本：开盘成交、资金费结算、缺线强平、退池平仓、恒等式 < 1e-9；未来扰动对更早账本逐位不变；
七、冒烟汇总的结构与报告抬头（窗口性质两行）；横向对比（规格书第 5 节）在伪造的入库树上的手算核对与拒绝路径。
"""
from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
import yaml

from scripts.compare_phase15_basis_ls import main as compare_cli
from scripts.run_phase15_basis_ls import main as run_cli
from src.basis_ls import backtester as bt
from src.basis_ls import compare as cp
from src.basis_ls import pipeline as ai
from src.basis_ls import report as rp
from src.basis_ls import signals as sg
from src.basis_ls import universe as un
from src.config import DEV_SEALED_FROM, REPO_ROOT, assert_sealed, load_config
from src.data.panel_builder import PANEL_SCHEMA
from src.data.synthetic import make_synthetic_panel
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed
from test_phase9_indep_ai import nan_equal, string_constants

HOUR = timedelta(hours=1)
T0 = datetime(2024, 3, 1, tzinfo=UTC)  # 月初、周五（day_idx % 3 == 1）
A, B, C, D = "AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT", "DDD/USDT:USDT"
SHARED = {"src", "src.config", "src.data", "src.judge"}
PACKAGE = REPO_ROOT / "src" / "basis_ls"
MODULES = {"__init__.py", "backtester.py", "compare.py", "pipeline.py", "report.py", "signals.py", "universe.py"}
COMPARISON_MODULE = "compare.py"
ENTRY_SCRIPTS = ("run_phase15_basis_ls.py", "compare_phase15_basis_ls.py")
CONFIG_DIR = REPO_ROOT / "configs" / "basis_ls"
CONFIGS = {"R15_B1": "r15_b1_funding_cs.yaml", "R15_B2": "r15_b2_basis_cs.yaml", "R15_B3": "r15_b3_composite_72h.yaml"}
OTHER_TOKENS = ("src/cta", "src/carry", "src/oi_rev", "src/meta_ai", "src/indep_ai", "src/portfolio", "src/joint", "src/data_ext",
                "src.cta", "src.carry", "src.oi_rev", "src.meta_ai", "src.indep_ai", "src.portfolio", "src.joint", "src.data_ext")
CROSS_PATHS = ("reports/indep_ai", "reports/portfolio", "outputs/")


def bar(symbol: str, hour: int, open_: float, close: float, funding: float = 0.0, volume: float = 1.0e6) -> tuple:
    """一根 1H K 线（按 ``PANEL_SCHEMA`` 的列序）。"""
    return (T0 + timedelta(hours=hour), symbol, open_, max(open_, close), min(open_, close), close, 100.0, volume, 10, 50.0, 5.0e5, close, funding)


def dense_of(rows: list[tuple], n_hours: int) -> un.DensePanel:
    return un.build_dense(pl.DataFrame(rows, schema=PANEL_SCHEMA, orient="row"), T0, T0 + timedelta(hours=n_hours - 1))


def aux_of(dense: un.DensePanel, premium: np.ndarray) -> un.AuxPanel:
    assert premium.shape == dense.valid.shape
    return un.AuxPanel(premium_close=np.where(dense.valid, premium, np.nan))


def table_of(dense: un.DensePanel, rows: list[tuple[int, str, float, float]], min_members: int = 6) -> sg.SignalTable:
    """手工信号表：``rows`` = (小时下标, 合约, 得分, sigma_day)。"""
    hour = np.array([r[0] for r in rows], dtype=np.int64)
    sym = np.array([dense.index_of(r[1]) for r in rows], dtype=np.int64)
    score = np.array([r[2] for r in rows], dtype=np.float64)
    sigma = np.array([r[3] for r in rows], dtype=np.float64)
    n_valid = np.array([int(np.isfinite(score[hour == h]).sum()) for h in hour], dtype=np.int64)
    return sg.SignalTable(dense.symbols, dense.start, hour, sym, score, sigma, {}, n_valid, np.zeros(hour.size, dtype=np.int32), (dense.start,))


def tamper(panel: pl.DataFrame, cutoff: datetime, seed: int = 5) -> pl.DataFrame:
    """随机篡改 ``timestamp >= cutoff`` 的全部行情（价格、成交量）并翻转放大资金费率。"""
    rng = np.random.default_rng(seed)
    symbols = panel["symbol"].unique().to_list()
    price = dict(zip(symbols, rng.uniform(0.5, 1.6, len(symbols)), strict=True))
    volume = dict(zip(symbols, rng.uniform(0.2, 5.0, len(symbols)), strict=True))
    touched = pl.col("timestamp") >= cutoff

    def scale(mapping: dict[str, float]) -> pl.Expr:
        return pl.when(touched).then(pl.col("symbol").replace_strict(mapping, default=1.0)).otherwise(1.0)

    out = panel.with_columns(*[pl.when(touched).then(pl.col(c) * scale(price)).otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close")])
    out = out.with_columns(*[pl.when(touched).then(pl.col(c) * scale(volume)).otherwise(pl.col(c)).alias(c)
                             for c in ("quote_volume", "taker_buy_quote_volume", "volume", "taker_buy_volume")])
    return out.with_columns(pl.when(touched).then(-pl.col("funding_rate") * 7.0).otherwise(pl.col("funding_rate")).alias("funding_rate"))


# ======================================================================================
# 一、AST 隔离（双向）
# ======================================================================================
def test_basis_ls_only_depends_on_the_shared_base_and_itself():
    files = sorted(PACKAGE.rglob("*.py"))
    assert files
    for path in files:
        assert src_roots(imported_modules(path)) <= SHARED | {"src.basis_ls"}, f"{path} 的依赖超出允许范围"


@pytest.mark.parametrize("script", ENTRY_SCRIPTS)
def test_phase15a_entry_scripts_touch_only_the_shared_base_and_basis_ls(script: str):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= SHARED | {"src.basis_ls"}


def test_basis_ls_names_no_other_branch_path_except_in_the_comparison_module():
    assert {path.name for path in PACKAGE.glob("*.py")} == MODULES  # 规格书 2 的五个模块 + 包入口 + 只读对比，一个不多一个不少
    for path in sorted(PACKAGE.glob("*.py")):
        texts = string_constants(path)
        forbidden = OTHER_TOKENS if path.name == COMPARISON_MODULE else OTHER_TOKENS + CROSS_PATHS
        hits = sorted({token for token in forbidden for text in texts if token in text})
        assert not hits, f"{path.name} 的字符串常量里出现了其他分支的路径：{hits}"
    comparison = "\n".join(string_constants(PACKAGE / COMPARISON_MODULE))
    for token in (cp.P13_SUMMARY, cp.T3_SUMMARY, cp.T3_DAILY_NAV):
        assert token in comparison, f"唯一的跨分支只读例外必须写明它读了什么：缺 {token}"


def test_no_other_branch_or_shared_base_file_mentions_basis_ls():
    files = [REPO_ROOT / "src" / "config.py"]
    for name in ("cta", "carry", "meta_ai", "oi_rev", "portfolio", "data", "judge", "indep_ai", "joint", "paper"):
        files += sorted((REPO_ROOT / "src" / name).rglob("*.py"))
    assert len(files) > 20
    for path in files:
        assert "basis_ls" not in path.read_text(encoding="utf-8"), f"{path} 提到了 CS_BASIS"


@pytest.mark.slow
def test_importing_basis_ls_loads_neither_another_branch_nor_a_heavy_dependency():
    import src.basis_ls

    modules = ", ".join(f"src.basis_ls.{name[:-3]}" for name in sorted(MODULES) if name != "__init__.py")
    banned = ("src.cta", "src.carry", "src.oi_rev", "src.meta_ai", "src.portfolio", "src.indep_ai", "src.joint", "src.data_ext", "torch",
              "catboost", "lightgbm", "sklearn")
    code = f"import sys, src.basis_ls, {modules}; print(sorted(m for m in sys.modules if m.startswith({banned!r})))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    assert out == "[]"
    assert sorted(src.basis_ls.__all__) == sorted(name[:-3] for name in MODULES - {"__init__.py"})


# ======================================================================================
# 二、封存红线与配置
# ======================================================================================
@pytest.mark.parametrize("name", list(CONFIGS.values()))
def test_p15a_configs_declare_the_dev_seal_and_the_locked_constants(name: str):
    cfg = load_config(CONFIG_DIR / name)
    params = ai.load_params(cfg)
    assert params.sealed_from == DEV_SEALED_FROM and params.data_end < DEV_SEALED_FROM
    assert (params.score_start, params.score_end, params.n_days) == (datetime(2021, 3, 1, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC), 1918)
    assert params.panel_dir.as_posix().endswith("outputs/p13a_dev_panels/panel") and params.aux_panel_dir.as_posix().endswith("outputs/p13a_dev_panels/aux_panel")
    assert cfg["universe"] == {key: value for key, value in load_config(REPO_ROOT / "configs" / "indep_ai" / "p13a_base.yaml")["universe"].items()}
    code = next(code for code, file in CONFIGS.items() if file == name)
    assert cfg["signals"]["factors"] == cp.LOCKED["per_run"][code]["factors"] and list(cfg["signals"]["weights"]) == cp.LOCKED["per_run"][code]["weights"]
    assert cfg["signals"]["funding_window_bars"] == 72 and cfg["signals"]["basis_window_bars"] == 24 and cfg["signals"]["winsor"] == [0.05, 0.95]
    assert cfg["signals"]["min_members"] == 6 and cfg["signals"]["vol_window_bars"] == 480
    assert cfg["signals"]["basis_min_valid_bars"] == sg.BASIS_MIN_VALID_BARS == 16  # 口径说明：24 × 2/3
    for key, value in cp.LOCKED["trading"].items():
        assert cfg["trading"][key] == value, key
    assert cfg["trading"]["rebalance_hours"] == cp.LOCKED["per_run"][code]["rebalance_hours"]
    assert cfg["cost"] == load_config(REPO_ROOT / "configs" / "indep_ai" / "p13a_base.yaml")["cost"]  # 5 档成本与 AI 线逐项相同
    assert params.phase_names and len(params.phase_names) == (6 if code != "R15_B3" else 3)


def test_b1_and_b2_differ_only_in_factors_and_b3_changes_only_the_registered_keys():
    b1, b2, b3 = (load_config(CONFIG_DIR / CONFIGS[code]) for code in ("R15_B1", "R15_B2", "R15_B3"))

    def flat(node: Any, prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                out.update(flat(value, path))
            else:
                out[path] = value
        return out

    diff12 = {key for key in set(flat(b1)) | set(flat(b2)) if flat(b1).get(key) != flat(b2).get(key)}
    assert diff12 == {"run.name", "signals.factors"}
    diff13 = {key for key in set(flat(b1)) | set(flat(b3)) if flat(b1).get(key) != flat(b3).get(key)}
    assert diff13 == {"run.name", "signals.factors", "signals.weights", "signals.signal_clock_hours", "trading.rebalance_hours"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cfg: cfg["data"].update(sealed_from="2026-07-01 00:00:00"),
        lambda cfg: cfg["data"].update(end="2026-06-01 00:00:00"),
        lambda cfg: cfg.update(extra_section={}),
        lambda cfg: cfg["signals"].update(basis_min_valid_bars=48),
        lambda cfg: cfg["signals"].update(factors=["funding", "basis"], weights=[1.0]),
        lambda cfg: cfg["signals"].update(factors=["momentum"], weights=[1.0]),
        lambda cfg: cfg["signals"].update(signal_clock_hours=24),
        lambda cfg: cfg["trading"].update(rebalance_hours=48),
        lambda cfg: cfg["window"].update(score_start="2020-01-10 00:00:00"),
        lambda cfg: cfg["window"].update(score_end="2026-06-30 23:00:00"),
    ],
)
def test_load_params_refuses_sealed_violations_and_unregistered_values(mutate):
    cfg = load_config(CONFIG_DIR / CONFIGS["R15_B1"])
    mutate(cfg)
    with pytest.raises(ValueError):
        ai.load_params(cfg)


# ======================================================================================
# 三、币池与 P13_BASE 逐项一致
# ======================================================================================
def test_monthly_pools_match_p13_base_month_by_month():
    from src.indep_ai import universe as iu  # 测试不受分支隔离约束：只用来证明两边口径一致

    start, n_hours = datetime(2023, 6, 1, tzinfo=UTC), 24 * 300
    panel = make_synthetic_panel(n_symbols=40, n_hours=n_hours, start=start, seed=3, missing_frac=0.05)
    end = start + timedelta(hours=n_hours - 1)
    mine = un.monthly_pools(un.build_dense(panel, start, end), datetime(2023, 9, 1, tzinfo=UTC), datetime(2024, 3, 20, tzinfo=UTC), un.UniverseParams())
    theirs = iu.monthly_pools(iu.build_dense(panel, start, end), datetime(2023, 9, 1, tzinfo=UTC), datetime(2024, 3, 20, tzinfo=UTC), iu.UniverseParams())
    assert mine.pools == theirs.pools
    assert mine.frame.equals(theirs.frame)
    assert sorted(un.UniverseParams().stablecoin_bases) == sorted(iu.UniverseParams().stablecoin_bases)
    assert any(mine.pools.values()), "合成面板上应当有非空币池"


def test_load_panels_refuses_anything_but_the_dev_seal(tmp_path: Path):
    folder = tmp_path / "panel" / "year=2024" / "month=01"
    folder.mkdir(parents=True)
    pl.DataFrame({"symbol": [A], "timestamp": [datetime(2024, 1, 1, tzinfo=UTC)], "premium_close": [0.0]}).write_parquet(folder / "aux.parquet")
    with pytest.raises(ValueError, match="sealed_from"):
        un.load_panels("unused", tmp_path / "panel", start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 2, tzinfo=UTC), sealed_from=datetime(2026, 7, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="封存"):
        un.load_panels("unused", tmp_path / "panel", start=datetime(2024, 1, 1, tzinfo=UTC), end=DEV_SEALED_FROM, sealed_from=DEV_SEALED_FROM)
    with pytest.raises(FileNotFoundError):
        un.read_aux_panel(tmp_path / "missing", start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 2, tzinfo=UTC))  # 没有分区：如实报缺
    sealed = pl.DataFrame({"symbol": [A], "timestamp": [DEV_SEALED_FROM], "premium_close": [0.0]})
    with pytest.raises(ValueError, match="封存起点之后"):
        assert_sealed(sealed, DEV_SEALED_FROM, "扩展面板")  # 读到的扩展面板一旦碰到封存起点即报错


# ======================================================================================
# 四、信号
# ======================================================================================
def _signal_world(n_hours: int = 24 * 40, seed: int = 0) -> un.DensePanel:
    panel = make_synthetic_panel(n_symbols=12, n_hours=n_hours, start=T0, seed=seed, missing_frac=0.0, n_illiquid=0)
    return un.build_dense(panel, T0, T0 + timedelta(hours=n_hours - 1))


def pick(dense: un.DensePanel, *indices: int) -> tuple[str, ...]:
    """合成面板里全程在市的非 BTC / 非稳定币合约（下标 2 ~ 7）。"""
    return tuple(dense.symbols[i] for i in indices)


def test_funding_factor_negates_the_sum_over_the_closed_window_only():
    dense = _signal_world()
    j, hour = dense.index_of(pick(dense, 2)[0]), 24 * 20
    rates = np.linspace(0.0, 1.0e-3, 72)
    dense.funding_rate[j, hour - 72:hour] = rates
    dense.funding_rate[j, hour] = 5.0  # 决策时点当根与窗口之前一根：都不得进入
    dense.funding_rate[j, hour - 73] = 9.0
    dense._cum_funding = None
    out = sg.funding_factor(dense, np.array([j]), np.array([hour]), 72)
    assert out[0] == pytest.approx(-float(rates.sum()), rel=0.0, abs=1.0e-14)  # 前缀和相减：窗口外 9.0 的大数只留下舍入尾差
    assert dense.funding_rate[j, hour] == 5.0 and dense.funding_rate[j, hour - 73] == 9.0


def test_basis_factor_requires_the_minimum_valid_hours_and_ignores_outside_the_window():
    dense = _signal_world()
    hour = 24 * 20
    premium = np.full(dense.valid.shape, 0.001)
    ja, jb = (dense.index_of(name) for name in pick(dense, 2, 3))
    premium[ja, hour - 24:hour - 20] = np.nan  # A：24 − 4 = 20 个有效小时
    premium[jb, hour - 24:hour - 10] = np.nan  # B：24 − 14 = 10 个有效小时
    premium[ja, hour - 25] = 50.0  # 窗口之外
    aux = aux_of(dense, premium)
    sym, hours = np.array([ja, jb]), np.array([hour, hour])
    out = sg.basis_factor(aux, sym, hours, 24, 16)
    assert out[0] == pytest.approx(-0.001, rel=0.0, abs=1e-14) and np.isnan(out[1])  # 前缀和相减：窗口外的 50.0 只留下舍入尾差
    assert np.isfinite(sg.basis_factor(aux, sym, hours, 24, 10)).all()
    assert np.isnan(sg.basis_factor(aux, sym, hours, 24, 24)[0]) and np.isnan(sg.basis_factor(aux, sym, hours, 24, 24)[1])


def test_cs_winsor_zscore_matches_the_formula_within_one_timestamp():
    hour = np.array([10, 10, 10, 10, 11, 11])
    values = np.array([1.0, 2.0, 3.0, 100.0, 0.5, 7.0])
    z = sg.cs_winsor_zscore(values, hour)
    x = np.clip(values[:4], np.quantile(values[:4], 0.05), np.quantile(values[:4], 0.95))
    assert nan_equal(z[:4], (x - x.mean()) / x.std(ddof=1))
    pair = np.clip(values[4:], *np.quantile(values[4:], [0.05, 0.95]))  # 两个成员：线性插值分位落在两点内侧，Z-score = ±1/√2
    assert nan_equal(z[4:], (pair - pair.mean()) / pair.std(ddof=1)) and z[4:] == pytest.approx(np.array([-1.0, 1.0]) / math.sqrt(2.0), rel=1e-12)
    raw = (values[:4] - values[:4].mean()) / values[:4].std(ddof=1)
    assert raw[3] > z[3] > 0, "Winsorize 必须压低离群值的 Z-score"
    assert np.isnan(sg.cs_winsor_zscore(np.array([2.0, 2.0, 2.0]), np.array([5, 5, 5]))).all()  # 退化截面
    assert np.isnan(sg.cs_winsor_zscore(np.array([2.0, np.nan]), np.array([5, 5]))).all()  # 只有一个成员


def test_composite_falls_back_to_the_available_factor():
    z = sg.composite_score({"funding": np.array([1.0, 2.0, np.nan]), "basis": np.array([np.nan, 1.0, 3.0])}, {"funding": 0.5, "basis": 0.5})
    assert nan_equal(z, np.array([1.0, 1.5, 3.0]))
    assert np.isnan(sg.composite_score({"funding": np.array([np.nan]), "basis": np.array([np.nan])}, {"funding": 0.5, "basis": 0.5})[0])


def test_build_signals_masks_timestamps_with_too_few_valid_scores():
    dense = _signal_world()
    aux = un.synthetic_aux(dense)
    pools = {T0: list(pick(dense, 2, 3, 4)), T0 + timedelta(days=31): list(pick(dense, 2, 3, 4))}
    window = (T0 + timedelta(hours=24 * 30), T0 + timedelta(hours=24 * 35))
    params = sg.SignalParams(factors=(sg.FUNDING,), weights=(1.0,), min_members=6)
    table = sg.build_signals(dense, aux, pools, *window, params)
    assert table.n and np.isnan(table.score).all() and (table.n_valid == 3).all()
    assert set(table.z_scores) == {sg.FUNDING}
    loose = sg.build_signals(dense, aux, pools, *window, dataclasses.replace(params, min_members=2))
    assert np.isfinite(loose.score).any() and np.isfinite(loose.sigma_day).all()
    both = sg.build_signals(dense, aux, pools, *window, sg.SignalParams(min_members=2))
    expected = sg.composite_score({name: values for name, values in both.z_scores.items()}, {"funding": 0.5, "basis": 0.5})
    assert nan_equal(both.score, expected)
    with pytest.raises(ValueError, match="不一致"):
        sg.build_signals(dense, un.AuxPanel(premium_close=np.zeros((1, 1))), pools, *window, params)


def test_realized_vol_matches_the_direct_formula_with_gaps():
    dense = _signal_world(24 * 30, seed=4)
    j, hour = dense.index_of(pick(dense, 2)[0]), 24 * 25
    dense.valid[j, hour - 100:hour - 97] = False  # 窗口内 3 小时缺线：只有两端都有效的相邻收盘才计收益
    dense.close[j, hour - 100:hour - 97] = np.nan
    log_close = np.where(dense.valid[j], np.log(dense.close[j]), np.nan)
    r = log_close[1:] - log_close[:-1]
    picked = np.zeros(r.size, dtype=bool)
    picked[hour - 481:hour - 1] = True  # 收益下标 [hour − window − 1, hour − 2]
    picked &= np.isfinite(r)
    expected = float(np.std(r[picked], ddof=1)) * math.sqrt(24.0)
    assert sg.realized_vol(dense, np.array([j]), np.array([hour]), 480)[0] == pytest.approx(expected, rel=1e-9)
    assert np.isnan(sg.realized_vol(dense, np.array([j]), np.array([2]), 480)[0])  # 不足 2 个有效收益


def test_future_tampering_leaves_earlier_signals_and_pools_bit_identical():
    start, n_hours = datetime(2024, 1, 1, tzinfo=UTC), 24 * 70
    panel = make_synthetic_panel(n_symbols=30, n_hours=n_hours, start=start, seed=3, missing_frac=0.05)
    cutoff = start + timedelta(hours=24 * 45)
    first, last = start + timedelta(hours=24 * 30), start + timedelta(hours=24 * 55)
    loose = un.UniverseParams(min_list_bars=240, min_adv_usd=1.0, max_missing_ratio=0.2)

    def run(panel_: pl.DataFrame, tampered: bool) -> tuple[dict, sg.SignalTable]:
        dense = un.build_dense(panel_, start, start + timedelta(hours=n_hours - 1))
        aux = un.synthetic_aux(dense, seed=11)
        if tampered:
            aux.premium_close[:, dense.hour_index(cutoff):] = aux.premium_close[:, dense.hour_index(cutoff):] * -7.0 + 0.01
        pools = un.monthly_pools(dense, first, last, loose).pools
        return pools, sg.build_signals(dense, aux, pools, first, last, sg.SignalParams(signal_clock_hours=4))

    pools, table = run(panel, False)
    pools_t, table_t = run(tamper(panel, cutoff), True)
    assert any(pools.values()) and table.n
    for stamp, members in pools.items():
        if stamp <= cutoff:
            assert pools_t[stamp] == members
    keep = table.hour_idx <= int((cutoff - table.start) / HOUR)  # 决策时点不晚于截断时刻的行
    assert keep.any() and (~keep).any()
    for name, values in (("score", table.score), ("sigma_day", table.sigma_day), *table.z_scores.items()):
        assert nan_equal(values[keep], {"score": table_t.score, "sigma_day": table_t.sigma_day, **table_t.z_scores}[name][keep]), name
# ======================================================================================
# 五、状态机与账户级流水线
# ======================================================================================
def test_decide_target_opens_holds_reverses_and_resizes_at_the_boundaries():
    rules = bt.TradingRules()
    assert bt.decide_target(0.0, 0.8499, 0.06, rules) == (0.0, bt.STAY)
    assert bt.decide_target(0.0, 0.85, 0.06, rules) == (0.06, bt.OPEN)
    assert bt.decide_target(0.0, -0.85, 0.06, rules) == (-0.06, bt.OPEN)
    assert bt.decide_target(0.0, -0.8499, 0.06, rules) == (0.0, bt.STAY)
    assert bt.decide_target(0.0625, 0.20, 0.0625, rules) == (0.0625, bt.HOLD)  # 维持门槛：多仓 score >= +0.20
    assert bt.decide_target(0.0625, 0.1999, 0.0625, rules) == (0.0, bt.EXIT)
    assert bt.decide_target(0.0625, -0.85, 0.08, rules) == (-0.08, bt.REVERSE)
    assert bt.decide_target(0.0625, -0.8499, 0.08, rules) == (0.0, bt.EXIT)
    assert bt.decide_target(-0.0625, -0.20, 0.0625, rules) == (-0.0625, bt.HOLD)  # 空仓对称
    assert bt.decide_target(-0.0625, -0.1999, 0.0625, rules) == (0.0, bt.EXIT)
    assert bt.decide_target(-0.0625, 0.85, 0.08, rules) == (0.08, bt.REVERSE)
    assert bt.decide_target(-0.0625, 0.8499, 0.08, rules) == (0.0, bt.EXIT)
    # 防抖死区：|w_base − w_cur| 不超过死区不动，超过才调仓（边界用二进制可精确表示的死区 0.03125）
    exact = bt.TradingRules(rebalance_deadband=0.03125)
    assert bt.decide_target(0.0625, 1.2, 0.09375, exact) == (0.0625, bt.HOLD)
    assert bt.decide_target(0.0625, 1.2, 0.1, exact) == (0.1, bt.RESIZE)
    assert bt.decide_target(-0.0625, -1.2, 0.1, exact) == (-0.1, bt.RESIZE)
    for bad in ({"exit_z": 0.9}, {"entry_z": 0.0}, {"rebalance_hours": 48}, {"sigma_min": 0.5}, {"net_exposure_cap": 2.0}):
        with pytest.raises(ValueError):
            bt.TradingRules(**bad)


def test_base_weight_is_inverse_vol_with_the_clip_and_the_single_cap():
    rules = bt.TradingRules()

    def expected(sigma: float) -> float:
        clipped = max(rules.sigma_min, min(rules.sigma_max, sigma))
        return min(0.15, (0.12 / math.sqrt(365.0)) / (clipped * math.sqrt(6.0)))

    out = bt.base_weight(np.array([0.04, 0.001, 0.5, 0.30]), rules)
    assert out == pytest.approx([expected(0.04), 0.15, expected(0.30), expected(0.30)], rel=1e-12)
    assert out[0] == pytest.approx(0.064106, abs=1e-6) and out[1] == 0.15  # sigma 低于下限 → 截到 0.01 → 触及单币上限
    assert np.isnan(bt.base_weight(np.array([np.nan]), rules)[0])


def test_cap_net_exposure_shrinks_only_the_heavy_side_and_fit_gross_scales_everything():
    out = bt.cap_net_exposure({0: 0.10, 1: 0.10, 2: -0.02}, 0.15)
    assert out[2] == -0.02 and out[0] == pytest.approx(0.085, rel=1e-12) and out[1] == pytest.approx(0.085, rel=1e-12)
    assert 0.15 - 1e-12 <= bt.gross_and_net(out)[1] <= 0.15
    assert bt.cap_net_exposure({0: 0.10, 1: -0.10}, 0.15) == {0: 0.10, 1: -0.10}  # 未超限：一个比特都不动
    flipped = bt.cap_net_exposure({0: -0.10, 1: -0.10, 2: 0.02}, 0.15)
    assert flipped[2] == 0.02 and -0.15 - 1e-12 <= bt.gross_and_net(flipped)[1] <= -0.15 + 1e-12
    scaled = bt.fit_gross({0: 0.6, 1: -0.6}, 1.0)
    assert bt.gross_and_net(scaled)[0] <= 1.0 and scaled[0] == pytest.approx(0.5, rel=1e-12) and scaled[1] == pytest.approx(-0.5, rel=1e-12)
    assert bt.fit_gross({0: 0.3, 1: -0.2}, 1.0) == {0: 0.3, 1: -0.2}


def test_vol_scale_reads_only_the_last_twenty_closed_days():
    rules = bt.TradingRules()
    assert bt.vol_scale([], rules) == (1.0, 0, None)
    assert bt.vol_scale([1.0] * 14, rules) == (1.0, 14, None)  # 不足 15 天：不缩放
    scale, n_days, sigma = bt.vol_scale([1.0] * 30, rules)
    assert (scale, n_days, sigma) == (1.0, 20, 0.0)  # 只取最近 20 天；波动为零 → 不缩放
    zigzag = [1.0]
    for _ in range(40):  # 逐日交替 +1% / −1%
        zigzag.append(zigzag[-1] * 1.01)
        zigzag.append(zigzag[-1] * 0.99)
    days = zigzag[1:]
    window = np.asarray([b / a - 1.0 for a, b in zip(zigzag[-21:-1], zigzag[-20:], strict=True)])  # 只有最近 20 个日收益参与
    assert window.size == 20 and sorted(np.round(window, 6)) == [-0.01] * 10 + [0.01] * 10
    sigma = float(window.std(ddof=1) * math.sqrt(365.0))
    expected = float(np.clip(0.12 / sigma, 0.25, 1.0))
    assert bt.vol_scale(days, rules) == pytest.approx((expected, 20, sigma), rel=1e-12)
    assert bt.vol_scale([1e3, 1e-3] * 40 + days, rules) == pytest.approx((expected, 20, sigma), rel=1e-12)  # 更早的日子不参与
    wild = [1.0]
    for _ in range(20):
        wild.append(wild[-1] * 1.5)
        wild.append(wild[-1] * 0.5)
    assert bt.vol_scale(wild[1:], rules)[0] == 0.25  # 波动过大：缩到下限
    assert bt.vol_scale([1.0] * 20 + [-1.0], rules)[0] == rules.portfolio_vol_scale_min  # 非正权益：最保守


def test_map_targets_runs_net_cap_then_vol_scaling_then_gross_cap():
    rules = bt.TradingRules()
    initial = {0: 0.15, 1: 0.15, 2: -0.02}  # 净敞口 0.28 > 0.15
    final, info = bt.map_targets(initial, rules=rules, day_equity=[])
    factor = (0.02 + 0.15) / 0.30
    assert final == pytest.approx({0: 0.15 * factor, 1: 0.15 * factor, 2: -0.02}, rel=1e-12)
    assert info["s_vol"] == 1.0 and 0.15 - 1e-12 <= info["net_after"] <= 0.15 and info["vol_days"] == 0
    big, info = bt.map_targets({0: 0.7, 1: -0.7}, rules=rules, day_equity=[])
    assert big == pytest.approx({0: 0.5, 1: -0.5}, rel=1e-12) and info["gross_after"] <= 1.0  # 总杠杆 1.4 → 1.0
    untouched, info = bt.map_targets({0: 0.04, 1: -0.04}, rules=rules, day_equity=[])
    assert untouched == {0: 0.04, 1: -0.04} and info["gross_before"] == info["gross_after"]


def test_decision_clock_and_phase_sets_match_the_rebalance_period():
    rules = bt.TradingRules()
    assert rules.phases == bt.HOUR_PHASES == (0, 4, 8, 12, 16, 20)
    assert bt.is_decision(T0, rules) and not bt.is_decision(T0 + timedelta(hours=4), rules) and bt.is_decision(T0 + timedelta(hours=24), rules)
    assert bt.is_decision(T0 + timedelta(hours=8), rules, 8) and not bt.is_decision(T0, rules, 8) and not bt.is_decision(T0 + timedelta(hours=12), rules, 8)
    every3 = bt.TradingRules(rebalance_hours=72)
    assert every3.phases == bt.DAY_PHASES == (0, 1, 2) and bt.day_index(T0) % 3 == 1  # 2024-03-01：day_idx % 3 == 1
    assert not bt.is_decision(T0, every3) and bt.is_decision(T0, every3, 1) and bt.is_decision(T0 + timedelta(days=1), every3, 2)
    assert not bt.is_decision(T0 + timedelta(hours=12), every3, 1) and bt.is_decision(T0 + timedelta(days=3), every3, 1)


# ======================================================================================
# 六、逐小时账本
# ======================================================================================
def flat_bars(symbol: str, n_hours: int, price: float = 100.0, funding: dict[int, float] | None = None) -> list[tuple]:
    """价格恒定的逐小时 K 线；``funding`` 给出结算小时上的资金费率。"""
    funding = funding or {}
    return [bar(symbol, h, price, price, funding.get(h, 0.0)) for h in range(n_hours)]


def run_ledger(
    rows: list[tuple], n_hours: int, signals: list[tuple[int, str, float, float]], *, pools: dict[datetime, list[str]] | None = None,
    cost: bt.CostSpec | None = None, rules: bt.TradingRules | None = None,
) -> bt.BacktestResult:
    dense = dense_of(rows, n_hours)
    table = table_of(dense, signals)
    return bt.run_backtest(
        dense, pools or {T0: sorted({row[1] for row in rows})}, table, rules or bt.TradingRules(), cost or bt.CostSpec(0.0008, 0.0008),
        start=T0, end=T0 + timedelta(hours=n_hours - 1),
    )
def test_ledger_fills_at_the_open_of_the_decision_hour_and_books_the_fee():
    n = 6
    rows = [bar(A, h, 100.0 + h, 101.0 + h) for h in range(n)]
    out = run_ledger(rows, n, [(0, A, 2.0, 0.04)])
    w = float(bt.base_weight(0.04, out.rules))
    fill = out.fills.row(0, named=True)
    assert out.fills.height == 1 and fill["kind"] == bt.OPEN and fill["time"] == T0 and fill["price"] == 100.0
    assert fill["qty_delta"] == pytest.approx(w / 100.0, rel=1e-12) and fill["weight"] == pytest.approx(w, rel=1e-12)
    assert fill["notional"] == pytest.approx(w, rel=1e-12) and fill["fee"] == pytest.approx(w * 0.0008, rel=1e-12)
    assert fill["priced_by"] == "open" and fill["fee_rate"] == 0.0008
    first = out.ledger.row(0, named=True)
    assert first["equity"] == pytest.approx(1.0 - w * 0.0008 + w / 100.0, rel=1e-12)  # 手续费 + 第 0 小时 close 对 open 的浮动
    assert first["n_long"] == 1 and first["n_short"] == 0 and first["gross_notional"] == pytest.approx(w / 100.0 * 101.0, rel=1e-12)
    assert out.identity_error < 1e-9 and out.counts["n_decisions"] == out.counts["n_orders"] == out.counts["n_fills"] == 1


def test_funding_is_settled_on_positions_held_through_the_settlement_hour():
    n = 10
    rows = [*flat_bars(A, n, 100.0, {8: 0.001}), *flat_bars(B, n, 50.0, {8: 0.001})]
    out = run_ledger(rows, n, [(0, A, 2.0, 0.04), (0, B, -2.0, 0.08)])
    w_long, w_short = float(bt.base_weight(0.04, out.rules)), float(bt.base_weight(0.08, out.rules))
    assert out.ledger["funding_pnl"].to_list() == pytest.approx([0.0] * 8 + [(w_short - w_long) * 0.001] + [0.0], abs=1e-15)
    by_symbol = {row["symbol"]: row for row in out.symbols.to_dicts()}
    assert by_symbol[A]["funding_pnl"] == pytest.approx(-w_long * 0.001, rel=1e-12)  # 正费率：多头付息
    assert by_symbol[B]["funding_pnl"] == pytest.approx(w_short * 0.001, rel=1e-12)  # 空头收息
    assert out.pnl["sum_funding"] == pytest.approx((w_short - w_long) * 0.001, rel=1e-12) and out.identity_error < 1e-9


def test_stale_position_is_closed_at_the_last_valid_close_with_the_taker_fee():
    n = 30
    out = run_ledger([bar(A, 0, 100.0, 100.5)], n, [(0, A, 2.0, 0.04)], cost=bt.CostSpec(0.0003, 0.0008, bt.MAKER))
    w, qty = float(bt.base_weight(0.04, out.rules)), float(bt.base_weight(0.04, out.rules)) / 100.0
    stale = out.fills.row(1, named=True)
    assert out.fills["kind"].to_list() == [bt.OPEN, "stale_close"] and stale["time"] == T0 + timedelta(hours=24)
    assert stale["price"] == 100.5 and stale["priced_by"] == "last_close" and stale["fee_rate"] == 0.0008
    assert stale["qty_delta"] == pytest.approx(-qty, rel=1e-12) and stale["fee"] == pytest.approx(qty * 100.5 * 0.0008, rel=1e-12)
    assert out.fills["fee"].to_list()[0] == pytest.approx(w * 0.0003, rel=1e-12)  # 开仓走 Maker 档的常规费率
    ledger = out.ledger
    assert ledger["n_long"].to_list() == [1] * 24 + [0] * 6
    equity = ledger["equity"].to_list()
    assert equity[23] == pytest.approx(1.0 - w * 0.0003 + qty * 0.5, rel=1e-12)  # 缺线期间按最后有效 close 盯市
    assert equity[24] == pytest.approx(1.0 - w * 0.0003 + qty * 0.5 - qty * 100.5 * 0.0008, rel=1e-12)
    assert equity[-1] == equity[24] and out.counts["n_stale_closes"] == 1 and out.counts["n_open_end"] == 0 and out.identity_error < 1e-9


def test_missing_bars_defer_the_fill_to_the_next_valid_open():
    n = 6
    rows = [bar(A, h, 100.0 + h, 100.5 + h) for h in range(1, n)]  # 决策当根缺线
    out = run_ledger(rows, n, [(0, A, 2.0, 0.04)])
    w = float(bt.base_weight(0.04, out.rules))
    assert out.counts["n_deferred"] == 1 and out.fills["time"].to_list() == [T0 + HOUR] and out.fills["price"].to_list() == [101.0]
    assert out.fills["qty_delta"].to_list() == pytest.approx([w / 101.0], rel=1e-12)  # 目标名义定在决策时点，数量按成交价折算
    assert out.ledger["equity"].to_list()[0] == 1.0 and out.ledger["n_long"].to_list() == [0] + [1] * (n - 1)


def test_positions_leave_the_pool_at_the_next_month_start():
    n = 24 * 32
    out = run_ledger(flat_bars(A, n), n, [(0, A, 2.0, 0.04)], pools={T0: [A], datetime(2024, 4, 1, tzinfo=UTC): []})
    assert out.fills["kind"].to_list() == [bt.OPEN, bt.EXIT_POOL]
    assert out.fills["time"].to_list() == [T0, datetime(2024, 4, 1, tzinfo=UTC)]
    assert out.ledger["n_long"].to_list() == [1] * 744 + [0] * (n - 744)  # 没有新得分的持仓顺延，退池才平
    assert out.counts["n_exit_pool"] == 1 and out.counts["n_open_end"] == 0 and out.identity_error < 1e-9


def test_hysteresis_state_machine_through_the_ledger():
    n = 24 * 6 + 1
    scores = [1.5, 0.5, 0.1, -1.5, -1.0, 1.5]  # 开多 → 维持 → 平多 → 开空 → 维持 → 反手做多
    out = run_ledger(flat_bars(A, n), n, [(24 * day, A, score, 0.04) for day, score in enumerate(scores)])
    assert out.fills["kind"].to_list() == [bt.OPEN, bt.EXIT, bt.OPEN, bt.REVERSE]
    assert out.fills["time"].to_list() == [T0 + timedelta(hours=24 * day) for day in (0, 2, 3, 5)]
    end_of_day = out.ledger.filter(pl.col("timestamp").dt.hour() == 23)
    assert end_of_day["n_long"].to_list() == [1, 1, 0, 0, 0, 1] and end_of_day["n_short"].to_list() == [0, 0, 0, 1, 1, 0]
    assert out.fills["qty_delta"].to_list()[2] < 0 and out.fills["qty_delta"].to_list()[3] > 0
    assert out.identity_error < 1e-9


def test_account_pipeline_caps_net_exposure_in_the_ledger():
    rows = [row for name in (A, B, C, D) for row in flat_bars(name, 3)]
    out = run_ledger(rows, 3, [(0, A, 2.0, 0.04), (0, B, 2.1, 0.04), (0, C, 2.2, 0.04), (0, D, -2.0, 0.30)])
    w_long, w_short = float(bt.base_weight(0.04, out.rules)), float(bt.base_weight(0.30, out.rules))
    factor = (w_short + 0.15) / (3.0 * w_long)
    assert factor < 1.0 and out.fills["weight"].to_list() == pytest.approx([w_long * factor] * 3 + [-w_short], rel=1e-12)
    assert 0.15 - 1e-9 <= out.max_net_exposure <= 0.15 and out.trace["net_before"].to_list() == pytest.approx([3.0 * w_long - w_short])
    assert out.trace["s_vol"].to_list() == [1.0] and out.trace["n_orders"].to_list() == [4]


@pytest.mark.slow
def test_future_tampering_leaves_earlier_ledger_rows_bit_identical():
    start, n_hours = datetime(2024, 1, 1, tzinfo=UTC), 24 * 70
    panel = make_synthetic_panel(n_symbols=30, n_hours=n_hours, start=start, seed=3, missing_frac=0.05)
    cutoff = start + timedelta(hours=24 * 55)
    first, last = start + timedelta(hours=24 * 30), start + timedelta(hours=24 * 60)
    loose = un.UniverseParams(min_list_bars=240, min_adv_usd=1.0, max_missing_ratio=0.2)

    def replay(panel_: pl.DataFrame, tampered: bool) -> dict[str, Any]:
        dense = un.build_dense(panel_, start, start + timedelta(hours=n_hours - 1))
        aux = un.synthetic_aux(dense, seed=11)
        if tampered:  # 篡改截断时刻起的全部行情、成交量、资金费率与溢价
            aux.premium_close[:, dense.hour_index(cutoff):] = aux.premium_close[:, dense.hour_index(cutoff):] * -7.0 + 0.01
        pools = un.monthly_pools(dense, first, last, loose).pools
        table = sg.build_signals(dense, aux, pools, first, last, sg.SignalParams(signal_clock_hours=4))
        return bt.replay(
            dense, pools, table, bt.TradingRules(), bt.cost_levels(0.0008, (0.0005, 0.0008, 0.0010, 0.0015), 0.0003, 0.0008), base_tag="0.0800%",
            start=first, end=last, btc_ret=bt.btc_daily_returns(dense, "BTC/USDT:USDT", first, last),
        )

    base, tampered = replay(panel, False), replay(tamper(panel, cutoff), True)
    keep = np.asarray(base["ledger"]["timestamp"].to_list()) < cutoff  # 截断时刻之前的小时（截断当根的开盘价已被篡改，不计）
    assert keep.sum() > 24 * 20 and (~keep).sum() > 24 * 3
    assert base["levels"]["0.0800%"]["counts"]["n_fills"] > 5
    assert np.array_equal(base["ledger"]["equity"].to_numpy()[keep], tampered["ledger"]["equity"].to_numpy()[keep])
    for name in ("price_pnl", "funding_pnl", "fees", "traded"):
        assert np.array_equal(base["ledger"][name].to_numpy()[keep], tampered["ledger"][name].to_numpy()[keep]), name
    before = lambda fills: fills.filter(pl.col("time") < cutoff)  # noqa: E731
    assert before(base["fills"]).equals(before(tampered["fills"]))
    for block in (*base["levels"].values(), *base["phases"].values()):
        assert block["identity_error"] < 1e-9 and len(block["daily_dates"]) == block["metrics"]["n_days"] == 31
    assert set(base["levels"]) == {"0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"} and set(base["phases"]) == {"0", "4", "8", "12", "16", "20"}
# ======================================================================================
# 七、冒烟汇总、报告抬头与横向对比
# ======================================================================================
def _write_cfg(folder: Path, cfg: dict[str, Any], name: str) -> str:
    path = folder / name
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("code", list(CONFIGS))
@pytest.mark.slow
def test_smoke_cli_walks_the_whole_pipeline_and_never_writes_reports(tmp_path: Path, code: str):
    cfg = load_config(CONFIG_DIR / CONFIGS[code])
    cfg["run"]["output_dir"], cfg["run"]["reports_dir"] = str(tmp_path / "outputs"), str(tmp_path / "reports")
    assert run_cli(["--config", _write_cfg(tmp_path, cfg, f"{code}.yaml"), "--smoke-test"]) == 0
    out_dir = tmp_path / "outputs" / f"smoke_{cfg['run']['name']}"
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "config_snapshot.yaml", "fills_base.csv", "ledger_base.csv", "signals.parquet", "summary.json", "summary.md",
    ]
    assert not (tmp_path / "reports").exists()  # 冒烟只写 outputs/
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["smoke"] is True and summary["run_id"] == f"smoke_{cfg['run']['name']}" and summary["stage"] == rp.STAGE
    assert list(summary["levels"]) == ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"]
    assert list(summary["phases"]) == (["00:00", "04:00", "08:00", "12:00", "16:00", "20:00"] if code != "R15_B3" else ["day_idx % 3 == 0", "day_idx % 3 == 1", "day_idx % 3 == 2"])
    for block in (*summary["levels"].values(), *summary["phases"].values()):
        assert block["identity_error"] < 1e-9 and block["counts"]["n_decisions"] > 0 and block["metrics"]["n_days"] == 62
    base = summary["levels"]["0.0800%"]
    assert len(base["daily_dates"]) == 62 and len(base["daily_returns"]) == 62 and base["counts"]["n_fills"] > 0
    markdown = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert_tables_well_formed(markdown)
    assert "**合成行情（冒烟测试，指标无实际意义）**" in markdown and "窗口性质" not in markdown
    header = rp.summary_header({**summary, "smoke": False})  # 正式运行的抬头：P0-05 与开发验证池两行「窗口性质」
    notes = [line for line in header if line.startswith("- 窗口性质：")]
    assert len(notes) == 2 and "历史研究对照窗" in notes[0] and "开发验证窗" in notes[1] and "封存盲测集" in notes[1]


P15A_DAYS = [(date(2021, 3, 1) + timedelta(days=k)).isoformat() for k in range(1918)]
P15A_AB = (0.0010, 0.0004)  # 伪造 R15_B1 的交替日收益（+a / −b）


def _fake_block(returns: list[float], *, mdd: float, turnover: float) -> dict[str, Any]:
    values = np.asarray(returns, dtype=float)
    return {
        "metrics": {"sharpe": float(bt.sharpe_of(values)), "max_drawdown": mdd, "ann_return": 0.05, "n_days": int(values.size)},
        "pnl": {"sum_price_pnl": 0.10, "sum_funding": 0.02, "sum_fees": 0.01, "unrealized_end": 0.0, "net": 0.11},
        "turnover": {"one_way_traded_multiple": turnover * 1918 / 365.0, "monthly_one_way_turnover": turnover / 12.0, "annual_one_way_turnover": turnover},
        "identity_error": 3.0e-16, "counts": {"n_decisions": 100, "n_orders": 60, "n_fills": 60},
        "daily_dates": list(P15A_DAYS), "daily_returns": values.tolist(),
    }


def _p15a_tree(root: Path) -> dict[str, Any]:
    """伪造的入库树：三场 CS_BASIS 的汇总与快照、T3_ASVOL 的汇总与本地逐日净值、P13_BASE 的三组集成汇总（成员键 g1 / g2 / g3）。"""
    rng = np.random.default_rng(15)
    a, b = P15A_AB
    alternating = [a if k % 2 == 0 else -b for k in range(1918)]
    series = {
        "R15_B1": alternating,
        "R15_B2": (0.0012 + 0.010 * rng.standard_normal(1918)).tolist(),
        "R15_B3": (-0.0001 + 0.012 * rng.standard_normal(1918)).tolist(),
    }
    made: dict[str, Any] = {"series": series, "ab": (a, b)}
    for code, run_id in cp.RUNS:
        cfg = load_config(CONFIG_DIR / CONFIGS[code])
        params = ai.load_params(cfg)
        mdd, turnover = {"R15_B1": (0.05, 20.0), "R15_B2": (0.08, 30.0), "R15_B3": (0.25, 90.0)}[code]
        block = _fake_block(series[code], mdd=mdd, turnover=turnover)
        summary = {
            "run_id": run_id, "run_name": cfg["run"]["name"], "stage": rp.STAGE, "created_at": "2026-12-16T00:00:00+00:00", "smoke": False,
            "window": {"score_start": "2021-03-01T00:00:00+00:00", "score_end": "2026-05-31T23:00:00+00:00", "n_days": 1918, "n_months": 63.0},
            "signals": dict(cfg["signals"]), "trading": {**cfg["trading"], "phase_order": list(params.phase_names.values())},
            "coverage": {"n_rows": 1}, "pool": {"n_months": 63},
            "levels": {tag: block for tag in cp.LEVEL_TAGS}, "phases": {name: block for name in params.phase_names.values()},
        }
        folder = root / rp.STAGE_DIR / run_id
        rp.write_json(folder / "summary.json", summary)
        rp.write_yaml(folder / "config_snapshot.yaml", ai.snapshot_document(cfg, params))
    nav = np.cumprod(1.0 + np.asarray(series["R15_B1"]))  # 伪造的 T3_ASVOL 逐日净值 = R15_B1 的日收益
    rp.write_json(root / cp.T3_SUMMARY, {"metrics": {"total_return": float(nav[-1] - 1.0)}, "window": {"n_days": 1918, "oos_start": "2023-12-01", "oos_end": "2026-05-31"}})
    (root / cp.T3_DAILY_NAV).parent.mkdir(parents=True)
    pl.DataFrame({"date": P15A_DAYS, cp.T3_NAV_COLUMN: nav.tolist()}).write_csv(root / cp.T3_DAILY_NAV)
    rp.write_json(root / cp.P13_SUMMARY, {
        "stage": "阶段十三-A", "seeds": ["g1", "g2", "g3"],
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": 1918},
        "runs": {group: {"levels": {cp.BASE_TAG: {"daily_dates": list(P15A_DAYS), "daily_returns": values}}} for group, values in zip(
            ("g1", "g2", "g3"), ([-value for value in alternating], series["R15_B2"], series["R15_B3"]), strict=True)},
    })
    return made
@pytest.fixture(scope="module")
def landed_p15a(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p15a_landed")
    return root, _p15a_tree(root)


@pytest.mark.slow
def test_p15a_comparison_runs_causal_and_gate_logic_on_the_fabricated_tree(landed_p15a) -> None:
    root, made = landed_p15a
    report = cp.build_p15a_comparison(root, gate_1="passed", gate_1_note="1500 passed")
    data, markdown = report["data"], report["markdown"]
    assert data["codes"] == [code for code, _ in cp.RUNS] and (data["gate_1"], data["gate_1_note"]) == ("passed", "1500 passed")
    assert data["facts"]["sealed"] is True and data["facts"]["basis_min_valid_bars"] == {code: 16 for code, _ in cp.RUNS}
    assert data["facts"]["identity"]["R15_B1"]["n_ledgers"] == 11 and data["facts"]["identity"]["R15_B3"]["n_ledgers"] == 8  # 5 档 + 6 / 3 相位
    # 手算：R15_B1 的日收益逐日交替 +a / −b → 全窗夏普的闭式
    n, (a, b) = 1918, made["ab"]
    closed = (a - b) / (a + b) * math.sqrt((n - 1) / n) * math.sqrt(365.0)
    assert data["runs"]["R15_B1"]["levels"][cp.BASE_TAG]["metrics"]["sharpe"] == pytest.approx(closed, rel=1e-9)
    assert data["facts"]["identity"]["R15_B2"]["max_identity_error"] == pytest.approx(3.0e-16, abs=0.0)
    recent_start = P15A_DAYS.index(cp.RECENT[1])
    assert recent_start == 1005 and 1918 - recent_start == 913  # 2023-12-01 ~ 2026-05-31：913 天
    for code, values in made["series"].items():
        recent = np.asarray(values[recent_start:])
        block = data["eras"][code][cp.RECENT[0]]
        assert (block["n_days"], block["sharpe"]) == pytest.approx((913, float(bt.sharpe_of(recent))), abs=1e-12)
        assert block["total_return"] == pytest.approx(float(np.prod(1.0 + recent) - 1.0), abs=1e-12)
        assert data["eras"][code][cp.ERAS[0][0]]["n_days"] == 640 and data["eras"][code][cp.ERAS[1][0]]["n_days"] == 365
        assert data["crashes"][code]["LUNA"]["n_days"] == 12 and data["crashes"][code]["519"]["n_days"] == 14
    r = {code: np.asarray(values) for code, values in made["series"].items()}
    r12, r13, r23 = (float(np.corrcoef(x, y)[0, 1]) for x, y in ((r["R15_B1"], r["R15_B2"]), (r["R15_B1"], r["R15_B3"]), (r["R15_B2"], r["R15_B3"])))
    corr = data["correlation"]
    assert corr["complete"] is True and data["references"]["p13_groups"] == ["g1", "g2", "g3"]
    # 伪造的 T3_ASVOL 日收益 = R15_B1 的日收益 → ρ = +1；P13 三组依次是 −R15_B1 / R15_B2 / R15_B3
    assert corr["t3"]["R15_B1"]["rho"] == pytest.approx(1.0, abs=1e-12) and corr["t3"]["R15_B1"]["n_days"] == 1917  # 首日没有日收益
    nav = np.cumprod(1.0 + r["R15_B1"])
    t3_returns = nav[1:] / nav[:-1] - 1.0  # 伪造的 T3_ASVOL 净值折算的日收益（从第 2 天起）
    assert corr["t3"]["R15_B2"]["rho"] == pytest.approx(float(np.corrcoef(r["R15_B2"][1:], t3_returns)[0, 1]), abs=1e-12)
    assert corr["t3"]["R15_B3"]["window"] == [P15A_DAYS[1], P15A_DAYS[-1]]
    assert corr["p13"]["R15_B1"]["groups"] == pytest.approx({"g1": -1.0, "g2": r12, "g3": r13}, abs=1e-12)
    assert corr["p13"]["R15_B1"]["median"] == pytest.approx(float(np.median([-1.0, r12, r13])), abs=1e-12) and corr["p13"]["R15_B1"]["max_abs"] == 1.0
    assert corr["p13"]["R15_B2"]["groups"] == pytest.approx({"g1": -r12, "g2": 1.0, "g3": r23}, abs=1e-12)
    # 六项门槛：R15_B1 只有「与 T3_ASVOL 相关」不过（ρ = 1）；R15_B3 夏普 / MDD / 换手 / 近期都不过；构造下只有 R15_B2 六项全过
    candidates = data["promotion"]["candidates"]
    assert candidates["R15_B1"]["checks"]["corr"]["t3_passed"] is False and candidates["R15_B1"]["checks"]["corr"]["p13_passed"] is True
    assert (candidates["R15_B1"]["n_passed"], candidates["R15_B2"]["n_passed"], candidates["R15_B3"]["n_passed"]) == (5, 6, 2)
    assert [key for key, check in candidates["R15_B3"]["checks"].items() if check["passed"]] == ["corr", "hard"]
    assert candidates["R15_B2"]["checks"]["turnover"]["value"] == 30.0 and data["promotion"]["admitted"] == ["R15_B2"]
    assert [label for _, label in cp.CHECKS][2] == "全窗日线最大回撤 ≤ 20.0%"
    assert_tables_well_formed(markdown)
    for title in ("## 1. 总表", "## 2. 三段时代稳定性拆解", "## 3. 三大历史崩盘切片", "## 4. 相位敏感性", "## 5. 日收益相关性", "## 6. 独立通关准入门槛判定", "## 7. 口径说明"):
        assert title in markdown, title
    assert markdown.count("- 窗口性质：") == 1 and "**准入：`R15_B2`**" in markdown
    assert "`R15_B1` 5 / 6" in markdown and "`R15_B2` 6 / 6" in markdown and "`R15_B3` 2 / 6" in markdown
    row = next(line for line in markdown.splitlines() if line.startswith("| R15_B2 |"))
    assert "0.19%" in row  # 手续费拖拽 / 年 = 0.01 ÷ (1918 / 365)
    assert len(data["notes"]) == len(cp.NOTES) and "basis_min_valid_bars" in data["notes"][0]  # 口径说明随报告原样列出
    assert json.loads(json.dumps(rp.jsonable(data), ensure_ascii=False))["promotion"]["admitted"] == ["R15_B2"]
    # Gate 1 未知：第 6 项不通过，没有任何一场准入
    unknown = cp.build_p15a_comparison(root)
    assert unknown["data"]["promotion"]["admitted"] == [] and unknown["data"]["gate_1"] == "unknown"
    assert all(not item["checks"]["hard"]["passed"] for item in unknown["data"]["promotion"]["candidates"].values())
    assert "Gate 1 未知" in unknown["markdown"]


@pytest.mark.slow
def test_p15a_comparison_refuses_inconsistent_inputs(landed_p15a) -> None:
    root, _ = landed_p15a

    @contextmanager
    def patched(path: Path, mutate):
        original = path.read_text(encoding="utf-8")
        document = yaml.safe_load(original) if path.suffix == ".yaml" else json.loads(original)
        mutate(document)
        text = yaml.safe_dump(document, allow_unicode=True) if path.suffix == ".yaml" else json.dumps(document, ensure_ascii=False)
        path.write_text(text, encoding="utf-8")
        try:
            yield
        finally:
            path.write_text(original, encoding="utf-8")

    b1 = root / rp.STAGE_DIR / "r15_b1_funding_cs"
    snap = lambda document: document["config"]  # noqa: E731
    base = lambda document: document["levels"][cp.BASE_TAG]  # noqa: E731
    cases = (
        (b1 / "summary.json", lambda d: d.update(smoke=True), "不是阶段十五-A 的正式运行"),
        (b1 / "summary.json", lambda d: d["window"].update(n_days=1917), "计分窗口"),
        (b1 / "summary.json", lambda d: d["trading"]["phase_order"].pop(), "相位数"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["trading"].update(entry_z=0.80), "交易规则"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["trading"].update(rebalance_hours=72), "交易规则"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["signals"].update(basis_window_bars=48), "信号常数"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["signals"].update(factors=["funding", "basis"], weights=[0.5, 0.5]), "因子 / 权重 / 决策时钟"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["data"].update(sealed_from="2026-07-01 00:00:00"), "封在"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["data"].update(end="2026-06-30 23:00:00"), "封在"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["data"].update(panel_dir="data/panel"), "面板目录"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["cost"].update(stress_levels=[0.0005, 0.0008, 0.0010]), "成本档"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["cost"]["maker"].update(one_way=0.0002), "成本档"),
        (b1 / "config_snapshot.yaml", lambda d: snap(d)["universe"].update(top_n=10), "币池常数"),
        (root / cp.T3_SUMMARY, lambda d: d["metrics"].update(total_return=0.5), "对不上"),
        (root / cp.P13_SUMMARY, lambda d: d["window"].update(oos_end="2026-06-30T23:00:00+00:00"), "同一计分窗"),
        (root / cp.P13_SUMMARY, lambda d: d["runs"]["g2"]["levels"][cp.BASE_TAG].pop("daily_returns"), "日收益序列"),
    )
    for path, mutate, message in cases:
        assert path.exists(), path
        with patched(path, mutate), pytest.raises(ValueError, match=message):
            cp.build_p15a_comparison(root)
    # 账本恒等式超限不报错：第 6 项如实判为不通过
    with patched(b1 / "summary.json", lambda d: base(d).update(identity_error=1.0e-6)):
        data = cp.build_p15a_comparison(root, gate_1="passed")["data"]
        assert data["facts"]["identity"]["R15_B1"] == {"max_identity_error": pytest.approx(1.0e-6, abs=0.0), "under_1e9": False, "n_ledgers": 11}
        assert data["promotion"]["candidates"]["R15_B1"]["checks"]["hard"]["passed"] is False and data["promotion"]["admitted"] == ["R15_B2"]
    # 入库汇总必须自带基准档日收益序列（不反推）
    with patched(b1 / "summary.json", lambda d: base(d).pop("daily_returns")), pytest.raises(KeyError):
        cp.build_p15a_comparison(root)
    for value in cp.GATE_1_STATUSES:
        assert cp.build_p15a_comparison(root, gate_1=value)["data"]["gate_1"] == value
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_p15a_comparison(root, gate_1="green")
    with pytest.raises(FileNotFoundError, match="缺少入库汇总"):
        cp.build_p15a_comparison(root.parent / "nowhere")
    assert cp.build_p15a_comparison(root, gate_1="passed")["data"]["promotion"]["admitted"] == ["R15_B2"]  # 全部还原之后照常


def test_p15a_comparison_reports_a_missing_t3_daily_nav_instead_of_inventing_one(landed_p15a) -> None:
    root, _ = landed_p15a
    path = root / cp.T3_DAILY_NAV
    original = path.read_bytes()
    path.unlink()
    try:
        report = cp.build_p15a_comparison(root, gate_1="passed")
    finally:
        path.write_bytes(original)
    data = report["data"]
    assert all(item is None for item in data["correlation"]["t3"].values()) and data["correlation"]["complete"] is False
    assert data["references"]["t3"] is None and data["promotion"]["admitted"] == []
    assert all(not item["checks"]["corr"]["passed"] for item in data["promotion"]["candidates"].values())
    assert_tables_well_formed(report["markdown"])


def _assert_landed_p15a_rebuild_matches(root: Path) -> None:
    """入库复现断言（真实入库树与伪造入库树共用同一份，落盘后的第一次执行不会是这份断言的第一次运行）：Gate 1 以入库的为准
    且必须是 passed；重建的 JSON 除生成时间外逐键相同；Markdown 只有生成时间那一行可以不同。"""
    landed = root / cp.OUT_DIR
    saved = json.loads((landed / "comparison.json").read_text(encoding="utf-8"))
    fresh = cp.build_p15a_comparison(root, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    committed = (landed / "comparison.md").read_text(encoding="utf-8").splitlines()
    lines = fresh["markdown"].splitlines()
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    assert_tables_well_formed(fresh["markdown"])
    assert {key: value for key, value in rp.jsonable(fresh["data"]).items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}


def test_p15a_cli_writes_the_report_under_the_registered_folder(landed_p15a, capsys) -> None:
    root, _ = landed_p15a
    assert compare_cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "1500 passed"]) == 0
    out = root / cp.OUT_DIR
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert (data["gate_1"], data["gate_1_note"], data["promotion"]["admitted"]) == ("passed", "1500 passed", ["R15_B2"])
    assert_tables_well_formed((out / "comparison.md").read_text(encoding="utf-8"))
    assert "准入判定：R15_B2" in capsys.readouterr().out
    _assert_landed_p15a_rebuild_matches(root)  # 落盘复现断言先在伪造入库树上演练一遍
    with pytest.raises(SystemExit):
        compare_cli(["--root", str(root), "--gate-1", "green"])
    with pytest.raises(FileNotFoundError):
        compare_cli(["--root", str(root.parent / "nowhere")])


@needs_rule_sources(*T3_ONLY)
def test_landed_phase15a_comparison_matches_a_fresh_rebuild() -> None:
    landed = REPO_ROOT / cp.OUT_DIR
    if not (landed / "comparison.json").exists():
        pytest.skip("阶段十五-A 的三场正式实验与横向对比落盘后才比对")
    if not (REPO_ROOT / cp.T3_DAILY_NAV).exists():
        pytest.skip("需要本地产物（T3_ASVOL 的本地逐日净值不入库）：干净的检出 / worktree 里没有")
    _assert_landed_p15a_rebuild_matches(REPO_ROOT)
