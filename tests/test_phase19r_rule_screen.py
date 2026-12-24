"""阶段十九-R：纯规则新支柱快筛 RULE_EXP（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md）。

覆盖：
一、AST 隔离（双向）：`src/rule_exp/` 只依赖共享底座（config / data / judge）与自己，模块集合精确锁定；其他分支与共享底座不提到本包；
    跨分支路径只出现在对比模块里，且必须写明它读了什么；导入本包不加载 torch / catboost / lightgbm / sklearn；
二、封存红线：`data.sealed_from` 必须等于 `DEV_SEALED_FROM`，`data.end` 不得越过封存起点；未约定的键直接报错；`data_root` 只改数据路径；
三、币池：与 `P13_BASE`（`src.indep_ai.universe`）在同一份面板上逐月逐成员相同；
四、信号：滚动统计、已实现波动、SMART_LS 背离、RESID_MOM 残差动量、截面去均值、SQUEEZE 的 ATR / 低波压缩 / 唐奇安通道的手算核对；
    未来扰动对更早信号与币池逐位不变；
五、状态机与账户级流水线、两族引擎的逐小时账本：开盘成交、资金费结算、止损成交、移动止损只朝有利方向、滚仓加仓、缺线强平、
    退池平仓、恒等式 < 1e-9；未来扰动对更早账本逐位不变；
六、冒烟汇总的结构与报告抬头（窗口性质两行）；横向对比（任务书第 2 节）在伪造的入库树上的手算核对与拒绝路径。
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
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
from rich.console import Console

from scripts import run_phase19r_rule_screen as entry
from src.config import DEV_SEALED_FROM, REPO_ROOT, assert_sealed, load_config
from src.data.panel_builder import PANEL_SCHEMA
from src.data.synthetic import make_synthetic_panel
from src.rule_exp import compare as cp
from src.rule_exp import engine as en
from src.rule_exp import pipeline as pipe
from src.rule_exp import report as rp
from src.rule_exp import signals as sg
from src.rule_exp import world as wd
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed
from test_phase9_indep_ai import nan_equal, string_constants

HOUR = timedelta(hours=1)
T0 = datetime(2024, 3, 1, tzinfo=UTC)  # 月初、UTC 00:00（4H 柱与自然日按 UTC 对齐）
A, B, C, D, BTC = "AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT", "DDD/USDT:USDT", "BTC/USDT:USDT"
SHARED = {"src", "src.config", "src.data", "src.judge"}
PACKAGE = REPO_ROOT / "src" / "rule_exp"
MODULES = {"__init__.py", "compare.py", "engine.py", "pipeline.py", "report.py", "signals.py", "world.py"}
COMPARISON_MODULE = "compare.py"
ENTRY_SCRIPT = "run_phase19r_rule_screen.py"
CONFIG_DIR = REPO_ROOT / "configs" / "rule_exp"
OTHER_TOKENS = ("src/cta", "src/carry", "src/oi_rev", "src/meta_ai", "src/indep_ai", "src/portfolio", "src/joint", "src/data_ext", "src/basis_ls",
                "src.cta", "src.carry", "src.oi_rev", "src.meta_ai", "src.indep_ai", "src.portfolio", "src.joint", "src.data_ext", "src.basis_ls")
CROSS_PATHS = ("reports/indep_ai", "reports/portfolio", "outputs/")  # 只允许出现在对比模块
COMPARE_TOKENS = tuple(token for token in OTHER_TOKENS if token != "src/portfolio")  # 对比模块另可在建议文字里点名任务书第 2 节 ④ 的接入目标 src/portfolio/
COST = en.cost_levels(0.0008, (0.0005, 0.0008, 0.0010, 0.0015), 0.0003, 0.0008)
LEDGER = en.LedgerRules()


def bar(symbol: str, hour: int, open_: float, close: float, funding: float = 0.0, high: float | None = None, low: float | None = None) -> tuple:
    """一根 1H K 线（按 ``PANEL_SCHEMA`` 的列序）；``high`` / ``low`` 缺省为由开盘价与收盘价围成的区间。"""
    return (
        T0 + HOUR * hour, symbol, open_, max(open_, close) if high is None else high, min(open_, close) if low is None else low, close, 100.0,
        1.0e6, 10, 50.0, 5.0e5, close, funding,
    )


def flat(symbol: str, n_hours: int, price: float = 100.0, *, high: float | None = None, low: float | None = None) -> list[tuple]:
    """逐小时平盘 K 线；``high`` / ``low`` 给定时每根 K 线都有固定的上下影线（真实波幅恒定）。"""
    return [bar(symbol, h, price, price, high=high, low=low) for h in range(n_hours)]


def dense_of(rows: list[tuple], n_hours: int) -> wd.DensePanel:
    return wd.build_dense(pl.DataFrame(rows, schema=PANEL_SCHEMA, orient="row"), T0, T0 + HOUR * (n_hours - 1))


def aux_of(dense: wd.DensePanel, oi: float = 1.0e6, top: float = 1.2, acc: float = 1.1) -> wd.AuxPanel:
    on = dense.valid
    return wd.AuxPanel(oi=np.where(on, oi, np.nan), top_pos=np.where(on, top, np.nan), all_acc=np.where(on, acc, np.nan))


def _count_valid(hour: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(hour.size, dtype=np.int64)
    for start, stop in sg.blocks(hour):
        out[start:stop] = int(mask[start:stop].sum())
    return out


def target_table(
    dense: wd.DensePanel, rows: list[tuple[int, str, float, float]], *, kind: str = sg.SMART_LS, gate: list[bool] | None = None,
    q_hi: list[float] | None = None, q_lo: list[float] | None = None,
) -> sg.SignalTable:
    """手工目标状态机族的信号表：``rows`` = (决策小时下标, 合约, 得分, sigma_day)，按 (时点, 合约) 升序。"""
    rows = sorted(rows, key=lambda row: (row[0], row[1]))
    hour = np.array([row[0] for row in rows], dtype=np.int64)
    sym = np.array([dense.index_of(row[1]) for row in rows], dtype=np.int32)
    score = np.array([row[2] for row in rows], dtype=np.float64)
    sigma = np.array([row[3] for row in rows], dtype=np.float64)
    ones, nan = np.ones(hour.size, dtype=bool), np.full(hour.size, np.nan)
    return sg.SignalTable(
        kind=kind, symbols=dense.symbols, start=dense.start, hour_idx=hour, symbol_idx=sym, member_idx=sym, score=score, sigma_day=sigma,
        gate=ones if gate is None else np.array(gate, dtype=bool), q_hi=nan if q_hi is None else np.array(q_hi), q_lo=nan if q_lo is None else np.array(q_lo),
        breakout=np.zeros(hour.size, dtype=np.int8), compressed=np.zeros(hour.size, dtype=bool), atr=nan, ref_close=nan, bar_valid=ones,
        bar_idx=hour // 24 - 1, n_valid=_count_valid(hour, np.isfinite(score)), month_idx=np.zeros(hour.size, dtype=np.int32),
        month_starts=(dense.start,), members=dense.symbols, grid={}, raw={}, coverage={},
    )


def squeeze_table(dense: wd.DensePanel, entries: dict[tuple[int, str], int], *, gate: bool = True) -> sg.SignalTable:
    """手工 SQUEEZE 信号表：``entries`` = {(决策小时下标, 合约): 突破方向}；这些时点低波压缩为真，ATR 子网格取真实 4H 柱。"""
    rows = sorted(entries)
    hour = np.array([row[0] for row in rows], dtype=np.int64)
    sym = np.array([dense.index_of(row[1]) for row in rows], dtype=np.int32)
    valid = dense.valid
    held = sg.grid_of(valid, sg.BAR_HOURS).all(axis=2)
    high = np.where(held, sg.grid_of(dense.high, sg.BAR_HOURS).max(axis=2), np.nan)
    low = np.where(held, sg.grid_of(dense.low, sg.BAR_HOURS).min(axis=2), np.nan)
    close = np.where(held, sg.grid_of(dense.close, sg.BAR_HOURS)[:, :, 3], np.nan)
    grid = sg.squeeze_grid(high, low, close, held, sg.SignalParams(kind=sg.SQUEEZE))
    bar_idx = hour // sg.BAR_HOURS - 1
    ones, nan = np.ones(hour.size, dtype=bool), np.full(hour.size, np.nan)
    return sg.SignalTable(
        kind=sg.SQUEEZE, symbols=dense.symbols, start=dense.start, hour_idx=hour, symbol_idx=sym, member_idx=sym, score=nan, sigma_day=nan,
        gate=np.full(hour.size, gate, dtype=bool), q_hi=nan, q_lo=nan, breakout=np.array([entries[row] for row in rows], dtype=np.int8),
        compressed=ones, atr=grid["atr"][sym, bar_idx], ref_close=close[sym, bar_idx], bar_valid=held[sym, bar_idx], bar_idx=bar_idx,
        n_valid=_count_valid(hour, held[sym, bar_idx]), month_idx=np.zeros(hour.size, dtype=np.int32), month_starts=(dense.start,),
        members=dense.symbols, grid={"high": high, "low": low, "close": close, "atr": grid["atr"], "valid": held}, raw={}, coverage={},
    )


def tamper(panel: pl.DataFrame, cutoff: datetime, seed: int = 5) -> pl.DataFrame:
    """随机篡改 ``timestamp >= cutoff`` 的全部行情（价格、成交量）并翻转放大资金费率。"""
    rng = np.random.default_rng(seed)
    symbols = panel["symbol"].unique().sort().to_list()  # 排序：同一份扰动不随进程的哈希种子变化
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
def test_rule_exp_only_depends_on_the_shared_base_and_itself():
    files = sorted(PACKAGE.rglob("*.py"))
    assert files
    for path in files:
        assert src_roots(imported_modules(path)) <= SHARED | {"src.rule_exp"}, f"{path} 的依赖超出允许范围"


def test_phase19r_entry_script_touches_only_the_shared_base_and_rule_exp():
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / ENTRY_SCRIPT)) <= SHARED | {"src.rule_exp"}


def test_rule_exp_names_no_other_branch_path_except_in_the_comparison_module():
    assert {path.name for path in PACKAGE.glob("*.py")} == MODULES  # 六个模块 + 包入口，一个不多一个不少
    for path in sorted(PACKAGE.glob("*.py")):
        texts = string_constants(path)
        forbidden = OTHER_TOKENS + CROSS_PATHS if path.name != COMPARISON_MODULE else COMPARE_TOKENS
        hits = sorted({token for token in forbidden for text in texts if token in text})
        assert not hits, f"{path.name} 的字符串常量里出现了其他分支的路径：{hits}"
    comparison = "\n".join(string_constants(PACKAGE / COMPARISON_MODULE))
    for token in (cp.C0_SUMMARY, cp.T3_SUMMARY, cp.T3_DAILY_NAV):
        assert token in comparison, f"唯一的跨分支只读例外必须写明它读了什么：缺 {token}"
    named = [text for text in string_constants(PACKAGE / COMPARISON_MODULE) if "src/portfolio" in text]
    assert len(named) == 2 and all(text.endswith("**") for text in named)  # src/portfolio/ 只出现在下一步建议的结论文字里


def test_no_other_branch_or_shared_base_file_mentions_rule_exp():
    files = [REPO_ROOT / "src" / "config.py"]
    for name in ("cta", "carry", "meta_ai", "oi_rev", "portfolio", "data", "judge", "indep_ai", "joint", "paper", "basis_ls"):
        files += sorted((REPO_ROOT / "src" / name).rglob("*.py"))
    assert len(files) > 20
    for path in files:
        assert "rule_exp" not in path.read_text(encoding="utf-8"), f"{path} 提到了 RULE_EXP"


@pytest.mark.slow
def test_importing_rule_exp_loads_neither_another_branch_nor_a_heavy_dependency():
    import src.rule_exp

    modules = ", ".join(f"src.rule_exp.{name[:-3]}" for name in sorted(MODULES) if name != "__init__.py")
    banned = ("src.cta", "src.carry", "src.oi_rev", "src.meta_ai", "src.basis_ls", "src.portfolio", "src.indep_ai", "src.joint", "src.data_ext",
              "torch", "catboost", "lightgbm", "sklearn")
    code = f"import sys, src.rule_exp, {modules}; print(sorted(m for m in sys.modules if m.startswith({banned!r})))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    assert out == "[]"
    assert sorted(src.rule_exp.__all__) == sorted(name[:-3] for name in MODULES - {"__init__.py"})


# ======================================================================================
# 二、封存红线与配置
# ======================================================================================
@pytest.mark.parametrize("code", list(cp.CONFIGS))
def test_p19r_configs_declare_the_dev_seal_and_the_locked_constants(code: str):
    cfg = load_config(CONFIG_DIR / cp.CONFIGS[code])
    params = pipe.load_params(cfg)
    base = load_config(REPO_ROOT / "configs" / "indep_ai" / "p13a_base.yaml")
    assert params.sealed_from == DEV_SEALED_FROM and params.data_end < DEV_SEALED_FROM
    assert (params.score_start, params.score_end, params.n_days) == (datetime(2021, 3, 1, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC), 1918)
    assert (params.panel_text, params.aux_text) == ("outputs/p13a_dev_panels/panel", "outputs/p13a_dev_panels/aux_panel")
    assert params.panel_dir == (REPO_ROOT / "outputs/p13a_dev_panels/panel").resolve() and params.panel_text in cfg["data"]["panel_dir"]
    assert cfg["universe"] == {**base["universe"], "top_n": cp.LOCKED["top_n"][code]} and cfg["cost"] == base["cost"]  # 5 档成本与 AI 线逐项相同
    assert cfg["strategy"] == cp.LOCKED["strategy"][cp.KIND_OF[code]] and cfg["trading"] == cp.LOCKED["trading"][code]
    assert cfg["ledger"] == cp.LOCKED["ledger"] and cfg["window"] == cp.LOCKED["window"] and cfg["data"] == {**cp.LOCKED["data"], "btc_symbol": BTC}
    assert isinstance(params.rules, en.SqueezeRules) == (cp.KIND_OF[code] == sg.SQUEEZE) and params.family == ("squeeze" if cp.KIND_OF[code] == sg.SQUEEZE else "target")


def test_the_four_configs_differ_only_in_the_registered_keys():
    flat, pyr, r1, r2 = (load_config(CONFIG_DIR / cp.CONFIGS[code]) for code in (cp.FLAT, cp.PYR, "R1", "R2"))

    def flat_keys(node: Any, prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                out.update(flat_keys(value, path))
            else:
                out[path] = value
        return out

    diff = {key for key in set(flat_keys(flat)) | set(flat_keys(pyr)) if flat_keys(flat).get(key) != flat_keys(pyr).get(key)}
    assert diff == {"run.name", "trading.max_single_weight", "trading.pyramiding", "trading.add_steps", "trading.lock_atr"}  # 只差滚仓四键
    shared = ("data", "window", "ledger", "cost")
    assert all(r1[name] == r2[name] == flat[name] == pyr[name] for name in shared)
    assert {key: value for key, value in r1["trading"].items() if key not in ("entry_z", "exit_z")} == r2["trading"]
    assert r1["universe"] == r2["universe"] and r1["universe"]["top_n"] == 20 and flat["universe"]["top_n"] == 10
    assert pyr["trading"]["pyramiding"] is True and flat["trading"]["pyramiding"] is False and "add_steps" not in flat["trading"]


@pytest.mark.parametrize(
    "code, mutate",
    [
        ("R1", lambda cfg: cfg["data"].update(sealed_from="2026-07-01 00:00:00")),
        ("R1", lambda cfg: cfg["data"].update(end="2026-06-01 00:00:00")),
        ("R1", lambda cfg: cfg.update(extra_section={})),
        ("R1", lambda cfg: cfg["strategy"].update(resid_mom={})),
        ("R1", lambda cfg: cfg["strategy"].update(kind="basis")),
        ("R1", lambda cfg: cfg["strategy"]["smart_ls"].update(oi_lookback_hours=25)),
        ("R1", lambda cfg: cfg["strategy"]["smart_ls"].update(smart_z_min_valid_bars=1)),
        ("R1", lambda cfg: cfg["trading"].update(rebalance_deadband=0)),
        ("R1", lambda cfg: cfg["trading"].update(net_exposure_cap=2.0)),
        ("R1", lambda cfg: cfg["trading"].update(exit_z=1.6)),
        ("R1", lambda cfg: cfg["window"].update(score_start="2020-01-10 00:00:00")),
        ("R1", lambda cfg: cfg["window"].update(score_end="2026-06-30 23:00:00")),
        ("R1", lambda cfg: cfg["data"].update(start="2020-01-01 01:00:00")),
        ("R1", lambda cfg: cfg["ledger"].update(stale_hours=0)),
        ("R2", lambda cfg: cfg["strategy"]["resid_mom"].update(horizon_weights=[0.5, 0.4])),
        ("R2", lambda cfg: cfg["strategy"]["resid_mom"].update(beta_min_obs=40)),
        ("R2", lambda cfg: cfg["window"].update(score_start="2020-02-01 00:00:00")),  # 预热不足 30 + 14 天
        ("R3-Flat", lambda cfg: cfg["trading"].update(lock_atr=1.5)),  # 不滚仓时禁止滚仓键
        ("R3-Flat", lambda cfg: cfg["strategy"]["squeeze"].update(compression_quantile=0.6)),
        ("R3-Pyr", lambda cfg: cfg["trading"].update(add_steps=[[4.0, 0.25], [2.0, 0.5]])),
        ("R3-Pyr", lambda cfg: cfg["trading"].update(lock_atr=4.0)),
        ("R3-Pyr", lambda cfg: cfg["trading"].update(risk_per_trade=0.0)),
        ("R3-Pyr", lambda cfg: cfg["trading"].update(pyramiding=False)),  # 留着滚仓键却关掉滚仓
    ],
)
def test_load_params_refuses_sealed_violations_and_unregistered_values(code: str, mutate):
    cfg = load_config(CONFIG_DIR / cp.CONFIGS[code])
    mutate(cfg)
    with pytest.raises(ValueError):
        pipe.load_params(cfg)


def test_load_params_resolves_data_root_only_for_the_data_paths(tmp_path: Path):
    cfg = load_config(CONFIG_DIR / cp.CONFIGS["R1"])
    params = pipe.load_params(cfg, data_root=tmp_path)
    assert params.panel_dir == (tmp_path / "outputs/p13a_dev_panels/panel").resolve() and params.aux_panel_dir.parent == (tmp_path / "outputs/p13a_dev_panels").resolve()
    assert params.output_dir == (REPO_ROOT / "outputs").resolve() and params.reports_dir == (REPO_ROOT / "reports/rule_exp").resolve()
    assert (params.panel_text, params.aux_text) == ("outputs/p13a_dev_panels/panel", "outputs/p13a_dev_panels/aux_panel")
    plain = pipe.load_params(cfg)
    assert plain.panel_dir == (REPO_ROOT / "outputs/p13a_dev_panels/panel").resolve()
    resolved = pipe.snapshot_document(cfg, params)["resolved"]
    assert resolved["data"]["panel_dir"] == "outputs/p13a_dev_panels/panel" and resolved["run"]["output_dir"] == (REPO_ROOT / "outputs").resolve()
    assert pipe.snapshot_document(cfg, params)["config"] == cfg


def test_load_panels_refuses_anything_but_the_dev_seal(tmp_path: Path):
    folder = tmp_path / "panel" / "year=2024" / "month=01"
    folder.mkdir(parents=True)
    pl.DataFrame({"symbol": [A], "timestamp": [datetime(2024, 1, 1, tzinfo=UTC)], "m5_oi_close": [1.0]}).write_parquet(folder / "aux.parquet")
    with pytest.raises(ValueError, match="sealed_from"):
        wd.load_panels("unused", tmp_path / "panel", start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 2, tzinfo=UTC), sealed_from=datetime(2026, 7, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="封存"):
        wd.load_panels("unused", tmp_path / "panel", start=datetime(2024, 1, 1, tzinfo=UTC), end=DEV_SEALED_FROM, sealed_from=DEV_SEALED_FROM)
    with pytest.raises(FileNotFoundError):
        wd.read_aux_panel(tmp_path / "missing", start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 2, tzinfo=UTC))  # 没有分区：如实报缺
    sealed = pl.DataFrame({"symbol": [A], "timestamp": [DEV_SEALED_FROM], "m5_oi_close": [1.0]})
    with pytest.raises(ValueError, match="封存起点之后"):
        assert_sealed(sealed, DEV_SEALED_FROM, "扩展面板")  # 读到的扩展面板一旦碰到封存起点即报错
    frame = pl.DataFrame({"symbol": [A, A, A], "timestamp": [T0, T0, T0 + HOUR], "m5_oi_close": [100.0, -1.0, 200.0], "m5_top_ls_pos_close": [1.2, 1.3, float("nan")],
                          "m5_global_ls_acc_close": [1.1, 1.1, 1.1]})
    dense = dense_of(flat(A, 3), 3)
    aux = wd.build_aux(dense, frame)
    assert np.isnan(aux.oi[0, 0]) and aux.top_pos[0, 0] == 1.3 and aux.oi[0, 1] == 200.0 and np.isnan(aux.top_pos[0, 1])  # 同键多行取靠后的一行；非正 / 非有限记 NaN


# ======================================================================================
# 三、币池与 P13_BASE 逐项一致
# ======================================================================================
def test_monthly_pools_match_p13_base_month_by_month():
    from src.indep_ai import universe as iu  # 测试不受分支隔离约束：只用来证明两边口径一致

    start, n_hours = datetime(2023, 6, 1, tzinfo=UTC), 24 * 300
    panel = make_synthetic_panel(n_symbols=40, n_hours=n_hours, start=start, seed=3, missing_frac=0.05)
    end = start + timedelta(hours=n_hours - 1)
    for top_n in (20, 10):
        mine = wd.monthly_pools(wd.build_dense(panel, start, end), datetime(2023, 9, 1, tzinfo=UTC), datetime(2024, 3, 20, tzinfo=UTC), wd.UniverseParams(top_n=top_n))
        theirs = iu.monthly_pools(iu.build_dense(panel, start, end), datetime(2023, 9, 1, tzinfo=UTC), datetime(2024, 3, 20, tzinfo=UTC), iu.UniverseParams(top_n=top_n))
        assert mine.pools == theirs.pools  # type: ignore[arg-type]
        assert all(len(members) == top_n for stamp, members in mine.pools.items() if stamp >= datetime(2023, 12, 1, tzinfo=UTC))  # 上市满 180 天后的月份
        assert mine.frame.height == theirs.frame.height and sum(mine.reasons.values()) == mine.frame.height
    assert sorted(wd.UniverseParams().stablecoin_bases) == sorted(iu.UniverseParams().stablecoin_bases)


# ======================================================================================
# 四、信号
# ======================================================================================
def test_rolling_stats_match_the_direct_formula_with_gaps_and_window_clipping():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(3, 60))
    x[0, 10] = np.nan
    x[1, ::7] = np.nan
    x[2, 40:] = np.nan
    mean, std = sg.rolling_stats(x, 12, 8)
    for r in range(3):
        for b in (5, 11, 30, 59):
            window = x[r, max(b - 11, 0) : b + 1][np.isfinite(x[r, max(b - 11, 0) : b + 1])]
            if window.size >= 8:
                assert mean[r, b] == pytest.approx(window.mean(), abs=1e-12) and std[r, b] == pytest.approx(window.std(ddof=1), abs=1e-12), (r, b)
            else:
                assert np.isnan(mean[r, b]) and np.isnan(std[r, b]), (r, b)
    assert np.isnan(std[2, 59]) and np.isnan(mean[2, 59])  # 末尾整段缺失


def test_realized_vol_matches_the_direct_formula_on_gaps():
    closes = [100.0, 101.0, 99.0, 102.0, 98.0] * 26
    rows = [bar(A, h, closes[h - 1] if h else 100.0, closes[h]) for h in range(130) if h % 23 != 0]  # 每 23 小时缺一根 K 线
    dense = dense_of(rows, 130)
    hour, member = np.array([60, 129, 20]), np.array([0, 0, 0])
    out = sg.realized_vol(dense.close, dense.valid, member, hour, 40)
    log_close = np.where(dense.valid, np.log(dense.close), np.nan)
    for k, h in enumerate(hour):
        idx = [i for i in range(max(h - 41, 0), h - 1) if dense.valid[0, i] and dense.valid[0, i + 1]]  # 只用 hour 之前已闭合的收益
        returns = np.array([log_close[0, i + 1] - log_close[0, i] for i in idx])
        assert out[k] == pytest.approx(returns.std(ddof=1) * math.sqrt(24.0), abs=1e-12)


def test_smart_divergence_matches_the_hand_computation_and_the_oi_gate():
    n_hours = 4 * 200
    top, acc = np.ones((1, n_hours)), np.ones((1, n_hours))
    top[0, : n_hours // 2] = 1.3
    top[0, n_hours // 2 :] = 0.9
    acc[0] = 1.0 + 0.02 * np.sin(np.arange(n_hours) / 9.0)
    oi = np.ones((1, n_hours))
    oi[0, : 4 * 190] = 1.0e6 * 1.01 ** np.arange(4 * 190)
    oi[0, 4 * 190 :] = oi[0, 4 * 190 - 1] * 0.99 ** np.arange(1, n_hours - 4 * 190 + 1)
    top[0, 4 * 150 + 2 : 4 * 150 + 4] = np.nan  # 柱内最后两小时缺记录：取该柱内最后一条有效记录
    top[0, 4 * 160 : 4 * 161] = np.nan  # 整柱缺失
    aux = wd.AuxPanel(oi=oi, top_pos=top, all_acc=acc)
    params = sg.SignalParams(kind=sg.SMART_LS)
    div, div_z = sg.smart_divergence(aux, np.array([0]), params)
    assert np.isnan(div[0, 160]) and div[0, 150] == pytest.approx(math.log(0.9 / acc[0, 4 * 150 + 3]))  # 每个比值各取柱内最后一条有效值
    change, gate = sg.oi_gate(aux, np.array([0]), params.oi_lookback_hours)
    for b in (179, 185, 199):
        window = div[0, b - 179 : b + 1][np.isfinite(div[0, b - 179 : b + 1])]
        assert div_z[0, b] == pytest.approx((div[0, b] - window.mean()) / window.std(ddof=1), abs=1e-12)
        assert change[0, b] == pytest.approx(oi[0, 4 * b + 3] / oi[0, 4 * (b - 6) + 3] - 1.0) and gate[0, b] == (change[0, b] > 0)
    assert np.isnan(div_z[0, 100]) and gate[0, 185] and not gate[0, 199]  # 有效柱不足 120；后段 OI 回落 → 闸门关闭


def test_residual_momentum_recovers_beta_and_matches_the_direct_formula():
    rng = np.random.default_rng(2)
    n_days = 80
    x = rng.normal(0.0, 0.02, n_days)
    eps = rng.normal(0.0, 0.01, n_days)
    y = 1.5 * x + eps
    daily = np.vstack([100.0 * np.cumprod(1.0 + np.r_[0.0, x]), 50.0 * np.cumprod(1.0 + np.r_[0.0, y])])  # [2, n_days + 1] 的日收盘
    close = np.repeat(daily[:, 1:, None], 24, axis=2).reshape(2, -1)  # 第 j 个自然日的收盘 = daily[j + 1]，日内价格不变
    valid = np.ones_like(close, dtype=bool)
    valid[1, 24 * 33 : 24 * 34] = False  # 第 33 天整日缺线：当日没有日收盘
    out = sg.residual_momentum(close, valid, 0, sg.SignalParams(kind=sg.RESID_MOM))
    assert out["ret"][1, 32] == pytest.approx(y[32], abs=1e-12) and np.isnan(out["ret"][1, 0]) and np.isnan(out["ret"][1, 33]) and np.isnan(out["ret"][1, 34])
    d = 60
    pairs = [k for k in range(d - 29, d + 1) if np.isfinite(out["ret"][1, k]) and np.isfinite(out["ret"][0, k])]
    xs, ys = out["ret"][0, pairs], out["ret"][1, pairs]
    slope = float(np.sum((xs - xs.mean()) * (ys - ys.mean())) / np.sum((xs - xs.mean()) ** 2))
    assert out["beta"][1, d] == pytest.approx(slope, abs=1e-12) and abs(slope - 1.5) < 0.1
    assert out["resid"][1, d] == pytest.approx(y[d] - slope * x[d], abs=1e-12) and np.isnan(out["resid"][1, 33])
    resid = out["resid"][1, d - 13 : d + 1][np.isfinite(out["resid"][1, d - 13 : d + 1])]
    assert out["mom_14"][1, d] == pytest.approx(resid.mean() / resid.std(ddof=1), abs=1e-12)
    assert out["score_raw"][1, d] == pytest.approx(0.5 * out["mom_7"][1, d] + 0.5 * out["mom_14"][1, d], abs=1e-15)
    assert np.isnan(out["score_raw"][0, d]) and np.isnan(out["beta"][1, 18])  # BTC 对自己没有残差；有效对数不足 20


def test_cross_section_demeans_and_reports_quantiles():
    hour = np.array([0] * 7 + [1] * 3)
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 6.0, 8.0, 1.0, 2.0, 3.0])
    score, q_hi, q_lo, n_valid = sg.cross_section(values, hour, 0.25, 6)
    assert np.isnan(score[4]) and score[[0, 1, 2, 3, 5, 6]].tolist() == pytest.approx([-3.0, -2.0, -1.0, 0.0, 2.0, 4.0])  # 去均值只用有限成员
    assert q_hi[0] == 5.5 and q_lo[0] == 2.25 and n_valid.tolist() == [6] * 7 + [3] * 3  # 线性插值分位
    assert np.isnan(score[7:]).all() and np.isnan(q_hi[7:]).all()  # 成员不足 min_members：整点 NaN


def test_squeeze_grid_matches_atr_rank_quantile_and_channel():
    rng = np.random.default_rng(3)
    n = 220
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, (2, n)), axis=1)
    high, low = close * (1 + np.abs(rng.normal(0.0, 0.006, (2, n)))), close * (1 - np.abs(rng.normal(0.0, 0.006, (2, n))))
    valid = np.ones((2, n), dtype=bool)
    valid[0, 50] = valid[0, 51] = False
    valid[1, ::9] = False
    high[~valid] = low[~valid] = close[~valid] = np.nan
    params = sg.SignalParams(kind=sg.SQUEEZE)
    grid = sg.squeeze_grid(high, low, close, valid, params)
    prev = np.concatenate((np.full((2, 1), np.nan), close[:, :-1]), axis=1)
    both = np.concatenate((np.zeros((2, 1), dtype=bool), valid[:, 1:] & valid[:, :-1]), axis=1)
    with np.errstate(invalid="ignore"):
        tr = np.where(both, np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev))), np.nan)
    atr_pct = grid["atr"] / close
    for r, b in ((0, 179), (0, 200), (1, 60), (1, 219)):
        window = tr[r, b - 19 : b + 1][np.isfinite(tr[r, b - 19 : b + 1])]
        expected = window.mean() if window.size >= 16 else np.nan
        if not valid[r, b]:
            expected = np.nan  # 当期柱无效时不给 ATR
        assert (grid["atr"][r, b] == pytest.approx(expected, abs=1e-12)) or (np.isnan(expected) and np.isnan(grid["atr"][r, b])), (r, b)
        history = atr_pct[r, b - 179 : b + 1]
        finite = np.isfinite(history)
        quantile = np.quantile(history[finite], 0.25) if finite.sum() >= 120 and np.isfinite(atr_pct[r, b]) else None
        assert grid["compressed"][r, b] == (quantile is not None and atr_pct[r, b] <= quantile), (r, b)  # 秩计数 ≡ 线性插值 25% 分位
        highs = high[r, max(b - 20, 0) : b][np.isfinite(high[r, max(b - 20, 0) : b])]
        lows = low[r, max(b - 20, 0) : b][np.isfinite(low[r, max(b - 20, 0) : b])]
        expected_break = 0 if highs.size < 16 or not valid[r, b] else (1 if close[r, b] > highs.max() else (-1 if close[r, b] < lows.min() else 0))
        assert int(grid["breakout"][r, b]) == expected_break, (r, b)
    assert np.isnan(grid["atr"][0, 50]) and grid["atr"][0, 49] == pytest.approx(tr[0, 30:50][np.isfinite(tr[0, 30:50])].mean(), abs=1e-12)


def test_decision_clock_grid_and_last_valid_follow_bar_boundaries():
    dense = dense_of(flat(A, 24 * 5), 24 * 5)
    end = T0 + HOUR * (24 * 5 - 1)
    assert sg.decision_clock(dense, T0, end, 24).tolist() == [24, 48, 72, 96]
    assert sg.decision_clock(dense, T0, end, sg.BAR_HOURS).tolist() == list(range(4, 24 * 5, 4))
    grid = sg.grid_of(dense.close, sg.BAR_HOURS)
    assert grid.shape == (1, 30, 4) and grid[0, 7, 0] == dense.close[0, 28]  # 柱 b 由小时 [4b, 4b + 4) 组成
    assert sg.last_valid(np.array([[[1.0, np.nan, 3.0, np.nan], [np.nan] * 4]]))[0].tolist()[:1] == [3.0] and np.isnan(sg.last_valid(np.array([[[np.nan] * 4]]))[0, 0])


def _same_table(left: sg.SignalTable, right: sg.SignalTable, *, bars: int | None = None) -> bool:
    """两张信号表逐列逐位相同（NaN 位置的 NaN 视为相等）；``bars`` 给定时只比 4H 子网格的前 ``bars`` 根柱。"""
    if left.n != right.n or left.members != right.members:
        return False

    def same(name: str) -> bool:
        a, b = getattr(left, name), getattr(right, name)
        return np.array_equal(a, b) if a.dtype.kind in "biu" else nan_equal(a, b)

    grid = all(
        nan_equal(values[:, :bars] if bars is not None else values, right.grid[name][:, :bars] if bars is not None else right.grid[name])
        for name, values in left.grid.items()
    )
    return grid and all(same(name) for name in (
        "hour_idx", "symbol_idx", "score", "sigma_day", "gate", "q_hi", "q_lo", "breakout", "compressed", "atr", "ref_close", "bar_valid", "n_valid",
    )) and all(nan_equal(values, right.raw[name]) for name, values in left.raw.items())


def test_future_tampering_leaves_earlier_signals_and_pools_bit_identical():
    start, n_hours = datetime(2024, 1, 1, tzinfo=UTC), 24 * 200
    panel = make_synthetic_panel(n_symbols=30, n_hours=n_hours, start=start, seed=3, missing_frac=0.05)
    cutoff = start + timedelta(hours=24 * 150)
    first = start + timedelta(hours=24 * 60)
    loose = wd.UniverseParams(min_list_bars=24 * 40, min_adv_usd=1.0, max_missing_ratio=0.2, top_n=12)

    def run(panel_: pl.DataFrame, last: datetime, tampered: bool):
        dense = wd.build_dense(panel_, start, start + timedelta(hours=n_hours - 1))
        aux = wd.synthetic_aux(dense, seed=11)
        if tampered:
            for arr in (aux.oi, aux.top_pos, aux.all_acc):
                arr[:, 24 * 150 :] = arr[:, 24 * 150 :] * 3.7 + 0.3
        pools = wd.monthly_pools(dense, first, last, loose).pools
        return pools, {kind: sg.build_table(dense, aux, pools, first, last, sg.SignalParams(kind=kind), btc_symbol=BTC) for kind in sg.KINDS}

    pools, tables = run(panel, cutoff, False)  # 只跑到截断时刻：全部信号都只用截断时刻之前的数据
    pools_t, tables_t = run(tamper(panel, cutoff), cutoff, True)
    later, later_t = run(panel, start + timedelta(hours=24 * 190), False)[1], run(tamper(panel, cutoff), start + timedelta(hours=24 * 190), True)[1]
    assert any(members for members in pools.values()) and all(table.n for table in tables.values())
    assert pools_t == pools
    for kind, table in tables.items():
        assert int(table.hour_idx.max()) <= 24 * 150
        assert _same_table(table, tables_t[kind], bars=24 * 150 // sg.BAR_HOURS), kind  # 子网格只比截断时刻之前已闭合的柱
        assert table.coverage == tables_t[kind].coverage
    for kind in sg.KINDS:  # 跑过截断时刻：扰动确实会改动截断之后的信号（否则上面的「不变」是空话）
        assert (later[kind].hour_idx > 24 * 150).any() and not _same_table(later[kind], later_t[kind]), kind


# ======================================================================================
# 五、状态机与账户级流水线
# ======================================================================================
def test_decide_target_opens_holds_reverses_and_resizes_at_the_boundaries():
    rules = en.TargetRules(entry_z=1.5, exit_z=0.5, rebalance_deadband=0.03)

    def smart(w_cur: float, score: float, gate: bool = True) -> tuple[float, str]:
        return en.decide_target(w_cur, score, 0.10, gate, 0.5, -0.5, sg.SMART_LS, rules)

    def resid(w_cur: float, score: float) -> tuple[float, str]:
        return en.decide_target(w_cur, score, 0.10, False, 0.8, -0.8, sg.RESID_MOM, en.TargetRules())

    assert smart(0.0, 1.5) == (0.10, en.OPEN) and smart(0.0, -1.5) == (-0.10, en.OPEN)
    assert smart(0.0, 1.49) == (0.0, en.STAY) and smart(0.0, 2.0, gate=False) == (0.0, en.STAY) and smart(0.0, float("nan")) == (0.0, en.STAY)
    assert smart(0.08, 0.6) == (0.08, en.HOLD) and smart(0.06, 0.6) == (0.10, en.RESIZE) and smart(0.07, 0.6) == (0.07, en.HOLD)
    assert smart(0.08, 0.5) == (0.0, en.EXIT) and smart(0.08, -0.5) == (0.0, en.EXIT) and smart(0.08, -0.7) == (0.08, en.HOLD)
    assert smart(0.08, -1.5) == (-0.10, en.REVERSE) and smart(0.08, -1.5, gate=False) == (0.0, en.EXIT)
    assert smart(-0.08, 1.5) == (0.10, en.REVERSE) and smart(-0.08, 1.5, gate=False) == (0.0, en.EXIT)
    assert smart(-0.08, -0.5) == (0.0, en.EXIT) and smart(-0.08, -0.6) == (-0.08, en.HOLD) and smart(-0.06, -0.6) == (-0.10, en.RESIZE)
    assert smart(-0.08, 0.4) == (0.0, en.EXIT)  # |div_z| <= 0.5 即平仓，与持仓方向无关
    assert smart(0.08, float("nan")) == (0.08, en.HOLD)  # 没有得分的持仓顺延（只在超出防抖死区时调仓）
    assert resid(0.0, 0.8) == (0.10, en.OPEN) and resid(0.0, -0.8) == (-0.10, en.OPEN) and resid(0.0, 0.1) == (0.0, en.STAY)
    assert resid(0.08, 0.3) == (0.08, en.HOLD) and resid(0.08, -0.1) == (0.0, en.EXIT) and resid(0.08, -0.8) == (-0.10, en.REVERSE)
    assert resid(-0.08, 0.1) == (0.0, en.EXIT) and resid(-0.08, 0.8) == (0.10, en.REVERSE) and resid(-0.08, -0.3) == (-0.08, en.HOLD)
    assert resid(0.08, float("nan")) == (0.08, en.HOLD)
    with pytest.raises(ValueError):
        en.decide_target(0.0, 1.0, 0.10, True, 0.5, -0.5, sg.SQUEEZE, rules)


def test_base_weight_is_inverse_vol_with_the_clip_and_the_single_cap():
    rules = en.TargetRules()
    assert en.base_weight(0.04, rules) == pytest.approx(min(0.15, 0.15 / math.sqrt(365.0) / (0.04 * math.sqrt(6.0))))
    assert en.base_weight(0.001, rules) == 0.15  # 截断到 sigma_min 后仍被单币上限压住
    assert en.base_weight(0.001, en.TargetRules(max_single_weight=0.05)) == 0.05  # 单币上限
    assert np.isnan(float(en.base_weight(float("nan"), rules)))
    weights = en.base_weight(np.array([0.04, 0.5, float("nan")]), rules)
    assert weights[1] == pytest.approx(0.15 / math.sqrt(365.0) / (0.30 * math.sqrt(6.0))) and np.isnan(weights[2])


def test_cap_net_exposure_shrinks_only_the_heavy_side_and_fit_gross_scales_everything():
    weights = {0: 0.30, 1: 0.10, 2: -0.05, 3: -0.05}
    capped = en.cap_net_exposure(weights, 0.20)
    assert capped[2] == -0.05 and capped[3] == -0.05 and capped[0] + capped[1] - 0.10 == pytest.approx(0.20)
    assert capped[0] == pytest.approx(0.30 * 0.30 / 0.40) and capped[1] == pytest.approx(0.10 * 0.30 / 0.40)  # 只等比缩重侧：重侧 × (0.10 + 0.20) / 0.40
    assert en.cap_net_exposure({0: 0.10, 1: -0.05}, 0.20) == {0: 0.10, 1: -0.05}
    fitted = en.fit_gross({0: 1.2, 1: -0.8}, 1.00)
    assert sum(abs(w) for w in fitted.values()) <= 1.0 and fitted[0] == pytest.approx(0.6) and fitted[1] == pytest.approx(-0.4)
    final, info = en.map_targets({0: 0.30, 1: 0.10, 2: -0.05, 3: -0.05}, en.TargetRules())  # 净敞口 0.30 → 0.20，总名义 0.40 ≤ 1.00 不再缩
    assert info["gross_before"] == pytest.approx(0.50) and info["net_before"] == pytest.approx(0.30) and info["net_after"] == pytest.approx(0.20)
    assert sum(abs(w) for w in final.values()) == pytest.approx(0.40)
    with pytest.raises(ValueError):
        en.TargetRules(net_exposure_cap=2.0)
    with pytest.raises(ValueError):
        en.SqueezeRules(add_steps=((4.0, 0.5), (2.0, 0.25)))
    with pytest.raises(ValueError):
        en.SqueezeRules(add_steps=((2.0, 0.5),), lock_atr=2.0)  # 锁定利润的倍数必须低于最后一级浮盈门槛


# ======================================================================================
# 六、逐小时账本：目标状态机族
# ======================================================================================
def run_target(dense: wd.DensePanel, table: sg.SignalTable, *, pools: dict | None = None, rules: en.TargetRules | None = None, cost: en.CostSpec | None = None) -> en.BacktestResult:
    return en.run_target(dense, pools or {dense.start: list(dense.symbols)}, table, rules or en.TargetRules(), cost or COST["0.0800%"], LEDGER,
                         start=dense.start, end=dense.time_of(dense.n_hours - 1))


W = float(en.base_weight(0.04, en.TargetRules()))  # sigma_day = 4% 时的单币基础权重


def test_target_ledger_fills_at_the_open_of_the_decision_hour_and_books_the_fee():
    dense = dense_of(flat(A, 72), 72)
    result = run_target(dense, target_table(dense, [(0, A, 2.0, 0.04)]))
    fill = result.fills.to_dicts()[0]
    assert (fill["time"], fill["kind"], fill["price"], fill["priced_by"]) == (T0, "open", 100.0, "open")  # 决策时点的指令在该小时 open 成交
    assert fill["notional"] == pytest.approx(W) and fill["qty_delta"] == pytest.approx(W / 100.0) and fill["fee"] == pytest.approx(W * 0.0008)
    assert result.counts["n_entries"] == 1 and result.counts["n_fills"] == 1 and result.counts["n_skipped"] == 2 and result.identity_error < 1e-9
    assert result.ledger["equity"][0] == pytest.approx(1.0 - W * 0.0008) and result.ledger["equity"][-1] == pytest.approx(1.0 - W * 0.0008)
    assert result.pnl["unrealized_end"] == 0.0 and result.pnl["net"] == pytest.approx(-W * 0.0008)
    assert result.episodes["exit_kind"].to_list() == ["open_end"] and result.episodes["net_pnl"][0] == pytest.approx(-W * 0.0008)
    assert result.symbols["net_pnl"][0] == pytest.approx(-W * 0.0008)


def test_funding_is_settled_on_positions_held_through_the_settlement_hour_and_the_signal_exit_closes_the_episode():
    rows = flat(A, 72)
    rows[0], rows[8] = bar(A, 0, 100.0, 100.0, funding=0.0001), bar(A, 8, 100.0, 100.0, funding=-0.0002)
    dense = dense_of(rows, 72)
    result = run_target(dense, target_table(dense, [(0, A, 2.0, 0.04), (24, A, 0.0, 0.04)]))  # |0| <= 0.5 → 平仓
    qty = W / 100.0
    expected = -qty * 100.0 * 0.0001 - qty * 100.0 * (-0.0002)  # + 为收入
    assert result.pnl["sum_funding"] == pytest.approx(expected) and result.ledger["funding_pnl"][0] == pytest.approx(-qty * 0.01)
    assert result.ledger["funding_pnl"][8] == pytest.approx(qty * 0.02) and float(result.ledger["funding_pnl"][1:8].abs().sum()) == 0.0
    assert result.fills["kind"].to_list() == ["open", "exit"] and result.fills["time"][1] == T0 + 24 * HOUR
    episode = result.episodes.to_dicts()[0]
    assert episode["exit_kind"] == "exit" and episode["price_pnl"] == pytest.approx(0.0) and episode["funding"] == pytest.approx(expected)
    assert episode["net_pnl"] == pytest.approx(expected - 2.0 * W * 0.0008) and episode["hours"] == 24.0 and result.identity_error < 1e-9


def test_smart_gate_blocks_opens_and_downgrades_a_reverse_to_an_exit():
    dense = dense_of(flat(A, 72), 72)
    table = target_table(dense, [(0, A, 2.0, 0.04), (24, A, 2.0, 0.04), (48, A, -2.0, 0.04)], gate=[False, True, False])
    result = run_target(dense, table)
    assert result.fills["kind"].to_list() == ["open", "exit"] and result.fills["time"].to_list() == [T0 + 24 * HOUR, T0 + 48 * HOUR]
    assert result.counts["n_entries"] == 1 and result.episodes["exit_kind"].to_list() == ["exit"]
    result = run_target(dense, target_table(dense, [(0, A, 2.0, 0.04), (24, A, -2.0, 0.04)]))  # 闸门通过：反手
    assert result.fills["kind"].to_list() == ["open", "reverse"] and result.counts["n_entries"] == 2
    assert result.episodes["exit_kind"].to_list() == ["reverse", "open_end"] and result.episodes["side"].to_list() == [1, -1]
    equity = 1.0 - W * 0.0008  # 反手成交名义按决策时点权益计：两腿 = W + W × equity
    assert result.episodes["fees"].sum() == pytest.approx(W * 0.0008 + W * (1.0 + equity) * 0.0008) and result.identity_error < 1e-9


def test_resid_mom_quartile_state_machine_through_the_ledger():
    dense = dense_of(flat(A, 96) + flat(B, 96), 96)
    rows = [(0, A, 1.0, 0.04), (0, B, -1.0, 0.04), (24, A, -0.2, 0.04), (24, B, -0.2, 0.04), (48, B, 0.6, 0.04)]
    table = target_table(dense, rows, kind=sg.RESID_MOM, q_hi=[0.5] * 5, q_lo=[-0.5] * 5)
    result = run_target(dense, table)
    assert result.fills.select("time", "symbol", "kind").rows() == [(T0, A, "open"), (T0, B, "open"), (T0 + 24 * HOUR, A, "exit"), (T0 + 48 * HOUR, B, "reverse")]
    assert result.fills["qty_delta"].to_list()[:2] == pytest.approx([W / 100.0, -W / 100.0])
    episodes = result.episodes.sort("symbol", "open_time").select("symbol", "side", "exit_kind").rows()
    assert episodes == [(A, 1, "exit"), (B, -1, "reverse"), (B, 1, "open_end")] and result.identity_error < 1e-9


def test_stale_position_is_closed_at_the_last_valid_close_with_the_taker_fee():
    dense = dense_of(flat(A, 96)[:48], 120)  # 前 48 小时有 K 线，之后缺线
    result = run_target(dense, target_table(dense, [(0, A, 2.0, 0.04)]), cost=COST["maker"])
    fills = result.fills.select("time", "kind", "price", "fee_rate", "fee").rows()
    assert fills[1][:4] == (T0 + 71 * HOUR, "stale_close", 100.0, 0.0008)  # 第 24 个连续缺线小时，按最后有效 close、Taker 费
    assert fills[1][4] == pytest.approx(W * 0.0008) and fills[0][4] == pytest.approx(W * 0.0003)  # 常规腿 Maker 0.03%
    assert result.counts["n_stale_closes"] == 1 and result.counts["n_open_end"] == 0 and result.episodes["exit_kind"].to_list() == ["stale_close"]
    assert result.identity_error < 1e-9


def test_missing_bars_defer_the_fill_to_the_next_valid_open():
    dense = dense_of([bar(A, 6, 102.0, 102.0), *flat(A, 72)[7:]], 72)  # 前 6 小时缺线，第 6 小时才有 K 线
    result = run_target(dense, target_table(dense, [(0, A, 2.0, 0.04)]))
    assert result.counts["n_deferred"] == 6 and result.fills["time"].to_list() == [T0 + 6 * HOUR]
    assert result.fills["price"][0] == 102.0 and result.fills["qty_delta"][0] == pytest.approx(W / 102.0) and result.identity_error < 1e-9


def test_positions_leave_the_pool_at_the_next_month_start():
    n_hours = 24 * 35
    dense = dense_of(flat(A, n_hours) + flat(B, n_hours), n_hours)
    pools = {T0: [A, B], T0.replace(month=4): [B]}
    table = target_table(dense, [(0, A, 2.0, 0.04), (0, B, 2.0, 0.04)])
    result = run_target(dense, table, pools=pools)
    assert result.fills.select("time", "symbol", "kind").rows() == [(T0, A, "open"), (T0, B, "open"), (T0.replace(month=4), A, "exit_pool")]
    assert result.counts["n_exit_pool"] == 1 and result.episodes.filter(pl.col("symbol") == A)["exit_kind"].to_list() == ["exit_pool"]
    assert result.episodes.filter(pl.col("symbol") == B)["exit_kind"].to_list() == ["open_end"] and result.identity_error < 1e-9


def test_account_pipeline_caps_net_exposure_in_the_ledger():
    dense = dense_of(flat(A, 48) + flat(B, 48), 48)
    table = target_table(dense, [(0, A, 2.0, 0.005), (0, B, 2.0, 0.005)])  # 两个都截断到单币上限 0.15 → 净敞口 0.30 > 0.20
    result = run_target(dense, table)
    assert result.fills["notional"].to_list() == pytest.approx([0.10, 0.10]) and result.trace["net_after"][0] == pytest.approx(0.20)
    assert result.ledger["gross_notional"][0] == pytest.approx(0.20) and result.max_mtm_leverage == pytest.approx(0.20 / (1.0 - 0.20 * 0.0008))
    assert result.identity_error < 1e-9


# ======================================================================================
# 七、逐小时账本：ATR 止损突破族
# ======================================================================================
def run_squeeze(dense: wd.DensePanel, table: sg.SignalTable, *, rules: en.SqueezeRules | None = None, cost: en.CostSpec | None = None, pools: dict | None = None) -> en.BacktestResult:
    return en.run_squeeze(dense, pools or {dense.start: list(dense.symbols)}, table, rules or en.SqueezeRules(), cost or COST["0.0800%"], LEDGER,
                          start=dense.start, end=dense.time_of(dense.n_hours - 1))


def ranged(symbol: str, n_hours: int, *, high: float = 101.0, low: float = 99.0) -> list[tuple]:
    """逐小时平盘 100、每根 K 线都带固定影线的 K 线（真实波幅恒为 ``high − low``）。"""
    return [bar(symbol, h, 100.0, 100.0, high=high, low=low) for h in range(n_hours)]


def test_squeeze_sizes_by_risk_and_exits_intrabar_at_the_stop_with_the_taker_fee():
    rows = ranged(A, 160)  # 真实波幅恒为 2 → ATR_20 = 2
    rows[100] = bar(A, 100, 100.0, 100.0, high=101.0, low=95.0)  # 第 100 小时下探到 95
    dense = dense_of(rows, 160)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): 1}), cost=COST["maker"])  # 第 96 小时决策：柱 23 刚闭合
    fills = result.fills.select("time", "kind", "price", "qty_delta", "fee_rate", "fee").rows()
    assert fills[0][:5] == (T0 + 96 * HOUR, "open", 100.0, pytest.approx(0.002), 0.0003)  # 底仓 = min(0.20, 1% / (2 × 2 / 100)) = 0.20，Maker 档常规 0.03%
    assert fills[1][:5] == (T0 + 100 * HOUR, "stop", 96.0, pytest.approx(-0.002), 0.0008)  # 止损 = 100 − 2.0 × 2，Taker 费
    assert fills[1][5] == pytest.approx(0.002 * 96.0 * 0.0008) and result.pnl["sum_price_pnl"] == pytest.approx(-0.008)
    assert (result.counts["n_entries"], result.counts["n_stop_exits"], result.counts["n_adds"], result.counts["n_fills"]) == (1, 1, 0, 2)
    assert result.episodes.select("exit_kind", "price_pnl", "n_adds").rows() == [("stop", pytest.approx(-0.008), 0)] and result.identity_error < 1e-9
    assert result.episodes["net_pnl"][0] == pytest.approx(-0.008 - fills[0][5] - fills[1][5])


def test_squeeze_stop_fills_at_the_open_when_price_gaps_through_and_shorts_are_mirrored():
    rows = ranged(A, 160)
    rows[100] = bar(A, 100, 94.0, 94.5, high=95.0, low=93.0)  # 开盘就跳空穿越止损 96 → 按开盘价成交
    dense = dense_of(rows, 160)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): 1}))
    assert result.fills.select("kind", "price").rows() == [("open", 100.0), ("stop", 94.0)] and result.pnl["sum_price_pnl"] == pytest.approx(-0.012)
    rows = ranged(A, 160)
    rows[100] = bar(A, 100, 104.5, 104.0, high=105.0, low=99.0)  # 空头止损 = 100 + 4 = 104，开盘 104.5 已越过 → 按开盘价
    dense = dense_of(rows, 160)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): -1}))
    assert result.fills.select("kind", "price", "qty_delta").rows() == [("open", 100.0, pytest.approx(-0.002)), ("stop", 104.5, pytest.approx(0.002))]
    assert result.pnl["sum_price_pnl"] == pytest.approx(-0.009) and result.identity_error < 1e-9
    rows = ranged(A, 160)
    rows[100] = bar(A, 100, 100.0, 103.0, high=104.2, low=99.0)  # 盘中触碰 104 → 按止损价成交
    dense = dense_of(rows, 160)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): -1}))
    assert result.fills["price"].to_list() == [100.0, 104.0]


def test_squeeze_trailing_stop_only_moves_in_the_favourable_direction():
    rows = ranged(A, 200)
    rows[96:120] = [bar(A, h, 100.0, 100.0, high=104.0, low=99.0) for h in range(96, 120)]  # 柱 24 ~ 29 的高点抬到 104（真实波幅 5）
    rows[150] = bar(A, 150, 100.0, 100.0, low=98.0)
    dense = dense_of(rows, 200)
    table = squeeze_table(dense, {(96, A): 1})
    result = run_squeeze(dense, table)
    atr = table.grid["atr"]  # 与引擎同一份 ATR 子网格
    stop, extreme = 96.0, 100.0
    for hour in range(100, 150, 4):  # 逐个决策时点独立复算移动止损：极值 − 2.5 × 当前 ATR，只朝有利方向移动
        b = hour // 4 - 1
        extreme = max(extreme, dense.high[0, 4 * b : 4 * b + 4].max())
        stop = max(stop, extreme - 2.5 * atr[0, b])
    assert stop > 96.0 and result.fills.select("time", "kind", "price").rows() == [(T0 + 96 * HOUR, "open", 100.0), (T0 + 150 * HOUR, "stop", pytest.approx(stop))]
    assert result.pnl["sum_price_pnl"] == pytest.approx((stop - 100.0) * 0.002) and result.identity_error < 1e-9


def pyr_rows() -> list[tuple]:
    """底仓成交后两根 4H 柱把收盘推到 104.5 与 108.5（N = 2：浮盈 2.25 与 4.25），随后每根柱都带着 4.1 的宽影线
    （真实波幅抬高、移动止损 2.5 × ATR 始终低于锁定价，离场只可能来自锁定止损），之后在某小时跌破 103。"""
    rows = ranged(A, 240)
    rows[99] = bar(A, 99, 100.0, 104.5, high=104.6, low=99.9)  # 柱 24 收盘 104.5 → 浮盈 ≥ 2.0：保本 + 加 0.5× 底仓
    rows[100:103] = [bar(A, h, 104.5, 104.5, high=104.6, low=104.4) for h in range(100, 103)]
    rows[103] = bar(A, 103, 104.5, 108.5, high=108.6, low=104.4)  # 柱 25 收盘 108.5 → 浮盈 ≥ 4.0：锁定 1.5 × N + 加 0.25× 底仓
    rows[104:140] = [bar(A, h, 108.5, 108.5, high=108.6, low=104.5) for h in range(104, 140)]
    rows[140] = bar(A, 140, 108.5, 108.5, high=108.6, low=102.0)  # 跌破锁定止损 100 + 1.5 × 2 = 103
    return rows


def test_squeeze_pyr_adds_after_breakeven_and_locks_profit():
    dense = dense_of(pyr_rows(), 240)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): 1}), rules=en.SqueezeRules(pyramiding=True, max_single_weight=1.0))
    fills = result.fills.select("time", "kind", "price", "qty_delta").rows()
    assert [fill[1] for fill in fills] == ["open", "add", "add", "stop"]
    base = 0.01 / (2.0 * 2.0)  # 底仓按 1% 风险 ÷（2 × ATR 2）= 0.25 份合约（单币上限放到 1.0 不约束）
    assert fills[0][2:] == (100.0, pytest.approx(base)) and fills[1][2:] == (104.5, pytest.approx(0.5 * base))
    assert fills[2][2:] == (108.5, pytest.approx(0.25 * base)) and fills[1][0] == T0 + 100 * HOUR and fills[2][0] == T0 + 104 * HOUR
    assert fills[3][2:] == (103.0, pytest.approx(-1.75 * base))  # 整笔持仓（底仓 + 两次加仓）按锁定止损价一次离场
    assert (result.counts["n_adds"], result.counts["n_stop_exits"], result.counts["n_entries"]) == (2, 1, 1) and result.identity_error < 1e-9
    assert result.episodes.select("exit_kind", "n_adds", "n_fills").rows() == [("stop", 2, 4)]
    expected = base * (103.0 - 100.0) + 0.5 * base * (103.0 - 104.5) + 0.25 * base * (103.0 - 108.5)
    assert result.pnl["sum_price_pnl"] == pytest.approx(expected)


def test_squeeze_pyr_respects_the_single_coin_cap():
    dense = dense_of(pyr_rows(), 240)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): 1}), rules=en.SqueezeRules(pyramiding=True, max_single_weight=0.30))
    adds = result.fills.filter(pl.col("kind") == "add").select("time", "qty_delta").rows()
    equity = 1.0 - 0.25 * 0.0008 + 0.0025 * (104.5 - 100.0)  # 第一次加仓决策时点的权益（现金 + 浮动盈亏）
    room = 0.30 * equity - 0.0025 * 104.5  # 单币总上限 30% 减去底仓的盯市名义
    assert len(adds) == 1 and adds[0] == (T0 + 100 * HOUR, pytest.approx(room / 104.5))  # 名义额度只够加 room，第二次已无额度
    assert adds[0][1] < 0.5 * 0.0025 and (0.0025 + adds[0][1]) * 104.5 == pytest.approx(0.30 * equity) and result.identity_error < 1e-9


def test_squeeze_gross_cap_scales_only_the_new_orders():
    dense = dense_of(ranged(A, 160) + ranged(B, 160), 160)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): 1, (96, B): -1}), rules=en.SqueezeRules(max_gross_leverage=0.30))
    assert result.fills.select("symbol", "notional").sort("symbol").rows() == [(A, pytest.approx(0.15)), (B, pytest.approx(-0.15))]  # 两笔各 0.20 只放得下 0.30


def test_squeeze_orders_defer_on_missing_bars_and_positions_leave_the_pool():
    rows = [row for h, row in enumerate(ranged(A, 24 * 35)) if h not in (96, 97)]  # 决策时点及其后一小时缺线 → 顺延到第 98 小时开盘
    rows[98] = bar(A, 98, 100.0, 100.0, high=101.0, low=99.0)
    dense = dense_of(rows, 24 * 35)
    result = run_squeeze(dense, squeeze_table(dense, {(96, A): 1}), pools={T0: [A], T0.replace(month=4): []})  # 下月退池
    assert result.counts["n_deferred"] == 2 and result.fills.select("kind", "price").rows() == [("open", 100.0), ("exit_pool", 100.0)]
    assert result.fills["time"].to_list() == [T0 + 98 * HOUR, T0.replace(month=4)] and result.episodes["exit_kind"].to_list() == ["exit_pool"]
    assert result.identity_error < 1e-9


def test_future_tampering_leaves_earlier_ledger_rows_bit_identical():
    start, n_hours = datetime(2024, 1, 1, tzinfo=UTC), 24 * 200
    panel = make_synthetic_panel(n_symbols=30, n_hours=n_hours, start=start, seed=3, missing_frac=0.05)
    cutoff = start + timedelta(hours=24 * 150)
    first, last = start + timedelta(hours=24 * 60), start + timedelta(hours=24 * 190)
    loose = wd.UniverseParams(min_list_bars=24 * 40, min_adv_usd=1.0, max_missing_ratio=0.2, top_n=12)

    def run(panel_: pl.DataFrame, tampered: bool) -> dict[str, en.BacktestResult]:
        dense = wd.build_dense(panel_, start, start + timedelta(hours=n_hours - 1))
        aux = wd.synthetic_aux(dense, seed=11)
        if tampered:
            for arr in (aux.oi, aux.top_pos, aux.all_acc):
                arr[:, 24 * 150 :] = arr[:, 24 * 150 :] * 3.7 + 0.3
        pools = wd.monthly_pools(dense, first, last, loose).pools
        out = {}
        for kind, rules in ((sg.SMART_LS, en.TargetRules()), (sg.RESID_MOM, en.TargetRules()), (sg.SQUEEZE, en.SqueezeRules(pyramiding=True))):
            table = sg.build_table(dense, aux, pools, first, last, sg.SignalParams(kind=kind), btc_symbol=BTC)
            out[kind] = en.run_backtest(dense, pools, table, rules, COST["0.0800%"], LEDGER, start=first, end=last)
        return out

    base, tampered = run(panel, False), run(tamper(panel, cutoff), True)
    for kind, result in base.items():
        keep = result.timestamps < cutoff  # 截止小时之前入账的每一行（截止小时那一行已含该小时的开盘成交价、资金费与收盘盯市）
        assert keep.any() and (~keep).any() and result.counts["n_fills"] > 0, kind
        other = tampered[kind]
        for name in ("equity", "cash", "unrealized", "gross_notional", "price_pnl", "funding_pnl", "fees", "traded"):
            assert np.array_equal(result.ledger[name].to_numpy()[keep], other.ledger[name].to_numpy()[keep]), (kind, name)
        before = lambda fills: fills.filter(pl.col("time") < cutoff)  # noqa: E731
        assert before(result.fills).height > 0 and before(result.fills).equals(before(other.fills)), kind
        after = ~keep
        assert not np.array_equal(result.ledger["equity"].to_numpy()[after], other.ledger["equity"].to_numpy()[after]), kind  # 截止之后的行确实被改动
        for block in (result, other):
            assert block.identity_error < 1e-9


# ======================================================================================
# 八、冒烟：四份登记配置在合成面板上走完全流程（明细只写临时目录；汇总结构、报告抬头与落盘文件集）
# ======================================================================================
SMOKE_FILES = {"ledger_base.csv", "fills_base.csv", "episodes_base.csv", "summary.json", "summary.md", "config_snapshot.yaml"}
ANTI_FLAT_KEYS = {"share_hours_with_position", "mean_gross_exposure", "longest_flat_streak_days", "n_entries", "net_per_traded_multiple", "win_rate", "payoff_ratio"}
SECTION_TITLES = (
    "样本外表现", "成本压力测试", "成交结构随成本档的变化", "防空仓清单", "成交按腿拆分", "分年度净值倍数", "币池与信号覆盖", "账本核对与执行统计",
)
RUN_NAMES = {code: load_config(CONFIG_DIR / cp.CONFIGS[code])["run"]["name"] for code in cp.CONFIGS}  # 登记配置 → run.name（= 入库目录名）


def smoke_run(code: str, out_root: Path) -> dict[str, Any]:
    """合成面板上完整跑一场（5 档成本）：只把产物目录指到临时目录（``reports_dir`` 仍是仓库里的正式目录，冒烟不得往里写），不打印任何表。"""
    cfg = load_config(CONFIG_DIR / cp.CONFIGS[code])
    cfg["run"]["output_dir"] = str(out_root)
    return pipe.run_rule_exp(cfg, smoke=True, console=Console(quiet=True))


def test_smoke_runs_of_the_four_configs_write_only_outputs_with_the_registered_summary_structure(tmp_path: Path):
    stage_dir = REPO_ROOT / rp.STAGE_DIR

    def listing() -> list[str]:
        return sorted(path.name for path in stage_dir.iterdir()) if stage_dir.exists() else []

    reports_before = listing()
    for code, name in RUN_NAMES.items():
        params = pipe.smoke_params(pipe.load_params(load_config(CONFIG_DIR / cp.CONFIGS[code])))
        summary = smoke_run(code, tmp_path)
        out_dir = tmp_path / summary["run_id"]
        assert out_dir.parent == tmp_path
        assert summary["run_id"] == f"smoke_{name}" and summary["run_name"] == name and summary["smoke"] is True and summary["stage"] == rp.STAGE
        assert {path.name for path in out_dir.iterdir()} == SMOKE_FILES | ({"signals.parquet"} if summary["coverage"]["n_rows"] else set())
        window, data = summary["window"], summary["data"]
        assert window["n_days"] == 62 == params.n_days and window["panel_start"] == pipe.SMOKE_START and window["score_end"] == pipe.SMOKE_SCORE_END == window["panel_end"] < data["sealed_from"]
        assert data["sealed_from"] == DEV_SEALED_FROM and data["source"] == "synthetic" and data["panel_dir"] == params.panel_text and data["aux_panel_dir"] == params.aux_text
        assert data["panel_dir"] == "outputs/p13a_dev_panels/panel" and data["n_symbols"] == pipe.SMOKE_PANEL["n_symbols"]
        assert summary["strategy"]["kind"] == params.signals.kind and summary["trading"] == {**dataclasses.asdict(params.rules), "family": params.family}
        assert summary["universe"] == dataclasses.asdict(params.universe) | {"stablecoin_bases": sorted(params.universe.stablecoin_bases)} and summary["ledger"] == dataclasses.asdict(params.ledger)
        assert summary["config_line"] == params.config_line() and summary["pool"]["n_months"] == 3  # 2024-07-20 ~ 2024-09-19 跨 3 个月度币池
        assert summary["pool"]["members_min"] <= summary["pool"]["members_avg"] <= summary["pool"]["members_max"] <= params.universe.top_n
        levels, order = summary["levels"], params.cost.order
        assert list(levels) == order == summary["cost"]["order"] == [tag for tag in rp.LEVEL_LABELS if tag != "maker"] + [en.MAKER]
        assert summary["cost"]["levels"][en.MAKER] == {"fee_one_way": 0.0003, "taker_one_way": 0.0008}
        assert all(summary["cost"]["levels"][tag] == {"fee_one_way": float(tag.strip("%")) / 100, "taker_one_way": float(tag.strip("%")) / 100} for tag in order[:-1])
        for tag in order:
            block = levels[tag]
            assert block["identity_error"] < 1e-9 and block["metrics"]["n_days"] == 62 == len(block["daily_returns"]) == len(block["daily_dates"]), (name, tag)
            assert block["daily_dates"][0] == "2024-07-20" and block["daily_dates"][-1] == "2024-09-19"
            assert ANTI_FLAT_KEYS <= set(block["activity"]) and set(block["activity"]["fills_by_kind"]) <= set(en.FILL_KINDS)
            assert block["activity"]["n_entries"] == block["counts"]["n_entries"]
            multiple = block["turnover"]["one_way_traded_multiple"]
            assert block["turnover"]["annual_one_way_turnover"] == pytest.approx(12.0 * multiple / (62 / 30.4375))
            if tag == params.cost.base_tag:  # 只有基准档的账本落盘
                ledger = pl.read_csv(out_dir / "ledger_base.csv")
                assert math.fsum(ledger["traded"].to_list()) == pytest.approx(multiple) and ledger.height == 62 * 24 and math.fsum(ledger["fees"].to_list()) == pytest.approx(block["pnl"]["sum_fees"])
        assert levels[params.cost.base_tag]["activity"]["max_mtm_leverage"] == pytest.approx(levels[params.cost.base_tag]["max_mtm_leverage"])
        markdown = (out_dir / "summary.md").read_text(encoding="utf-8")
        header = rp.summary_header(summary)
        assert markdown.startswith("\n".join(header)) and any("合成行情（冒烟测试，指标无实际意义）" in line for line in header)
        assert not any(line.startswith("- 窗口性质") for line in markdown.splitlines())  # 冒烟不标窗口性质
        assert all(f"## {title}" in markdown for title in SECTION_TITLES) and "## 防空仓清单（基准成本档）" in markdown
        assert_tables_well_formed(markdown)
        assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["run_id"] == summary["run_id"]
        snapshot = yaml.safe_load((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert snapshot["resolved"]["run"]["name"] == name and snapshot["resolved"]["data"]["panel_dir"] == params.panel_text
        assert snapshot["resolved"]["data"]["sealed_from"].startswith("2026-06-01T00:00:00") and snapshot["resolved"]["strategy"]["kind"] == params.signals.kind
    assert listing() == reports_before  # 冒烟不写 reports/


def test_formal_window_summary_header_carries_the_two_window_notes():
    params = pipe.load_params(load_config(CONFIG_DIR / cp.CONFIGS["R1"]))
    summary = {"smoke": False, "window": {"panel_start": params.data_start, "panel_end": params.data_end, "score_start": params.score_start, "score_end": params.score_end, "n_days": params.n_days}}
    assert rp.window_notes(summary) == [f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}", f"- 窗口性质：{rp.DEV_WINDOW_NOTE}"]  # 2021-03 ~ 2026-05 碰到历史研究对照窗
    assert rp.window_notes({**summary, "smoke": True}) == []
    early = {**summary, "window": {**summary["window"], "score_end": datetime(2022, 11, 30, 23, tzinfo=UTC)}}
    assert rp.window_notes(early) == [f"- 窗口性质：{rp.DEV_WINDOW_NOTE}"]  # 没碰到 2023-12 ~ 2026-11 的窗口只注明开发验证池


def test_cli_smoke_never_saves_or_compares_and_formal_runs_refuse_to_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, Any]] = []

    def record(cfg: dict[str, Any], **options: Any) -> None:
        calls.append({"name": cfg["run"]["name"], **options})

    def refuse(*args: Any, **options: Any) -> None:
        raise AssertionError("冒烟不做横向对比")

    monkeypatch.setattr(entry.pipe, "run_rule_exp", record)
    monkeypatch.setattr(entry.cp, "build_comparison", refuse)
    assert entry.main(["all", "--smoke-test"]) == 0 and [call["name"] for call in calls] == list(RUN_NAMES.values())
    assert all(call["smoke"] is True and call["save"] is True and call["write_report"] is True and call["quiet"] is False for call in calls)
    assert entry.main(["run", "--all", "--smoke-test", "--no-save", "--no-reports", "--quiet"]) == 0
    assert all(not call["save"] and not call["write_report"] and call["quiet"] for call in calls[4:])
    with pytest.raises(SystemExit, match="--config"):
        entry.main(["run"])
    monkeypatch.setattr(entry, "resolve_path", lambda text: tmp_path / "reports" / "rule_exp" if str(text).endswith("rule_exp") else Path(text))
    config = str(CONFIG_DIR / cp.CONFIGS["R1"])
    landed = tmp_path / "reports" / "rule_exp" / RUN_NAMES["R1"] / "summary.json"
    landed.parent.mkdir(parents=True)
    landed.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="只跑一次"):
        entry.main(["run", "--config", config])
    assert len(calls) == 8  # 入库目录里已有汇总：拒绝，不调用运行
    assert entry.main(["run", "--config", config, "--overwrite"]) == 0 and calls[-1] == {"name": RUN_NAMES["R1"], "smoke": False, "save": True, "write_report": True, "quiet": False, "data_root": None}
    assert entry.main(["run", "--config", config, "--no-reports"]) == 0 and calls[-1]["write_report"] is False  # 不写 reports/ 的演练不受「只跑一次」约束
    assert entry.main(["run", "--config", config, "--no-save", "--quiet"]) == 0 and calls[-1]["save"] is False


# ======================================================================================
# 九、横向对比（任务书第 2 节）：伪造入库树上的手算核对、拒绝路径、落盘复现
# ======================================================================================
P19R_DAYS = [(date(2021, 3, 1) + timedelta(days=k)).isoformat() for k in range(cp.N_DAYS)]
RECENT_START = P19R_DAYS.index(cp.RECENT[1])  # 2023-12-01 在计分窗里的下标
T3_DAYS = [(date(2023, 12, 1) + timedelta(days=k)).isoformat() for k in range(1096)]  # T3_ASVOL 的样本外窗 2023-12-01 ~ 2026-11-30
OVERLAP = cp.T3_OVERLAP_DAYS - 1  # 重叠窗里有日收益的天数（首日只有净值）
AB = (0.0010, 0.0004)  # 伪造 R2 的交替日收益（+a / −b）


def _fake_block(returns: list[float], *, mdd: float, turnover: float, fees: float = 0.10, legs: dict[str, Any] | None = None) -> dict[str, Any]:
    values = np.asarray(returns, dtype=float)
    kinds = legs or {}
    return {
        "metrics": {"sharpe": en.sharpe_of(values), "max_drawdown": mdd, "ann_return": 0.05, "ann_vol": 0.10, "n_days": cp.N_DAYS},
        "pnl": {"sum_price_pnl": 0.30, "sum_funding": 0.02, "sum_fees": fees, "unrealized_end": 0.0, "net": 0.32 - fees},
        "turnover": {
            "one_way_traded_multiple": turnover * cp.N_DAYS / 365.0, "monthly_one_way_turnover": turnover / 12.0, "annual_one_way_turnover": turnover,
            "equity_scaled_one_way_multiple": 0.8 * turnover * cp.N_DAYS / 365.0, "annual_one_way_turnover_equity_scaled": 0.8 * turnover,
        },
        "activity": {
            "share_hours_with_position": 0.40, "mean_gross_exposure": 0.30, "median_gross_exposure": 0.28, "longest_flat_streak_hours": 2400,
            "longest_flat_streak_days": 100.0, "first_entry": "2023-01-01T00:00:00+00:00", "n_entries": 100, "n_episodes_closed": 99,
            "n_episodes_open_end": 1, "net_per_traded_multiple": 0.01, "win_rate": 0.45, "payoff_ratio": 1.5, "avg_win": 0.01, "avg_loss": -0.006,
            "mean_episode_hours": 60.0, "n_adds": kinds.get("add", {}).get("n", 0), "n_stop_exits": kinds.get("stop", {}).get("n", 0),
            "max_mtm_leverage": 0.5, "fills_by_kind": {"open": {"n": 100, "notional": 20.0, "fees": 0.6 * fees}, **kinds},
        },
        "counts": {"n_decisions": cp.N_DAYS, "n_orders": 100, "n_fills": 200, "n_entries": 100, "n_open_end": 1},
        "identity_error": 3.0e-16, "max_target_leverage": 0.5, "max_mtm_leverage": 0.5,
        "daily_dates": list(P19R_DAYS), "daily_returns": values.tolist(),
    }


def _p19r_tree(root: Path) -> dict[str, Any]:
    """伪造的入库树：四场的汇总与快照（快照取自真实配置）、T3_ASVOL 的汇总与本地逐日净值（2026-06-01 起是垃圾值）、
    C0-seq 的三组集成汇总（g1 = −R1、g2 = R3-Flat、g3 = R3-Pyr）。T3_ASVOL 在重叠窗上的日收益 = R1 的日收益（ρ = +1）。"""
    rng = np.random.default_rng(22)
    a, b = AB
    flat = (0.0004 + 0.0080 * rng.standard_normal(cp.N_DAYS)).tolist()
    series = {
        "R1": (0.0006 + 0.0120 * rng.standard_normal(cp.N_DAYS)).tolist(),
        "R2": [a if k % 2 == 0 else -b for k in range(cp.N_DAYS)],
        "R3-Flat": flat,
        "R3-Pyr": [2.0 * value + 0.0002 * float(noise) for value, noise in zip(flat, rng.standard_normal(cp.N_DAYS), strict=True)],
    }
    for code, run_id in cp.RUNS:
        cfg = load_config(CONFIG_DIR / cp.CONFIGS[code])
        mdd, turnover = {"R1": (0.12, 45.0), "R2": (0.10, 30.0), "R3-Flat": (0.15, 50.0), "R3-Pyr": (0.22, 70.0)}[code]
        legs = {"add": {"n": 60, "notional": 6.0, "fees": 0.0048}, "stop": {"n": 80, "notional": 10.0, "fees": 0.0080}} if cp.KIND_OF[code] == "squeeze" else {}
        squeeze = cp.KIND_OF[code] == "squeeze"
        coverage = {"n_rows": 1, "first_signal": "2023-01-01T00:00:00+00:00", "n_skipped_clock": 359 if code == "R1" else 0, "avg_valid_per_clock": 13.274 if code == "R1" else 19.5}
        coverage |= {"n_trigger": 3349, "n_trigger_gated": 1815} if squeeze else {}
        summary = {
            "run_id": run_id, "run_name": cfg["run"]["name"], "stage": rp.STAGE, "created_at": "2026-12-19T00:00:00+00:00", "smoke": False,
            "window": {
                "panel_start": "2020-01-01T00:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00", "score_start": "2021-03-01T00:00:00+00:00",
                "score_end": "2026-05-31T23:00:00+00:00", "n_days": cp.N_DAYS, "n_months": 63.0,
            },
            "coverage": coverage, "pool": {"n_months": 63, "members_avg": 18.0, "members_min": 10, "members_max": 20},
            "levels": {tag: _fake_block(series[code], mdd=mdd, turnover=turnover, legs=legs) for tag in cp.LEVEL_TAGS},
        }
        folder = root / rp.STAGE_DIR / run_id
        rp.write_json(folder / "summary.json", summary)
        rp.write_yaml(folder / "config_snapshot.yaml", pipe.snapshot_document(cfg, pipe.load_params(cfg)))
    t3_return = [0.0] + series["R1"][-OVERLAP:] + [np.nan] * (len(T3_DAYS) - 1 - OVERLAP)  # 2026-06-01 起是空值：不得被读到
    nav = np.cumprod(1.0 + np.asarray(t3_return))
    ends = (0, T3_DAYS.index("2023-12-31"), T3_DAYS.index("2024-12-31"), T3_DAYS.index("2025-12-31"), len(T3_DAYS) - 1)
    yearly = [
        {"period": T3_DAYS[end][:4], "end_date": T3_DAYS[end], "nav": 7.0 if k == 4 else float(nav[end] / nav[start])}  # 2026 年在封存线之后：给个对不上的数，也不该被用到
        for k, (start, end) in enumerate(zip(ends[:-1], ends[1:], strict=True))
    ]
    rp.write_json(root / cp.T3_SUMMARY, {"yearly": yearly, "window": {"n_days": 1096, "oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00"}})
    (root / cp.T3_DAILY_NAV).parent.mkdir(parents=True)
    pl.DataFrame({"date": T3_DAYS, "portfolio_0.0005": 1.0, cp.T3_NAV_COLUMN: nav.tolist()}).write_csv(root / cp.T3_DAILY_NAV)
    rp.write_json(root / cp.C0_SUMMARY, {
        "stage": "阶段十八", "seeds": ["g1", "g2", "g3"], "reused_predictions_from": None,
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": cp.N_DAYS},
        "runs": {group: {"levels": {cp.BASE_TAG: {"daily_dates": list(P19R_DAYS), "daily_returns": values}}} for group, values in zip(
            ("g1", "g2", "g3"), ([-value for value in series["R1"]], series["R3-Flat"], series["R3-Pyr"]), strict=True)},
    })
    return {"series": series}


@pytest.fixture(scope="module")
def landed_p19r(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p19r_landed")
    return root, _p19r_tree(root)


def _rho(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.corrcoef(left, right)[0, 1])


@pytest.mark.slow
def test_p19r_comparison_runs_causal_and_gate_logic_on_the_fabricated_tree(landed_p19r) -> None:
    root, made = landed_p19r
    report = cp.build_comparison(root, gate_1="passed", gate_1_note="1200 passed")
    data, markdown = report["data"], report["markdown"]
    assert data["codes"] == [code for code, _ in cp.RUNS] and (data["gate_1"], data["gate_1_note"]) == ("passed", "1200 passed") and data["boot"] == cp.BOOT
    assert data["facts"]["sealed"] is True and data["facts"]["kinds"] == cp.KIND_OF
    assert all(item == {"max_identity_error": 3.0e-16, "under_1e9": True, "n_ledgers": 5} for item in data["facts"]["identity"].values())
    n, (a, b) = cp.N_DAYS, AB
    closed = (a - b) / (a + b) * math.sqrt((n - 1) / n) * math.sqrt(365.0)  # 逐日交替 +a / −b 的全窗夏普闭式
    assert data["runs"]["R2"]["levels"][cp.BASE_TAG]["metrics"]["sharpe"] == pytest.approx(closed, rel=1e-12)
    assert RECENT_START == 1005 and n - RECENT_START == 913  # 2023-12-01 ~ 2026-05-31：913 天
    for code, values in made["series"].items():
        recent = np.asarray(values[RECENT_START:])
        block = data["eras"][code][cp.RECENT[0]]
        assert (block["n_days"], block["sharpe"]) == pytest.approx((913, en.sharpe_of(recent)), abs=1e-12)
        assert block["total_return"] == pytest.approx(float(np.prod(1.0 + recent) - 1.0), abs=1e-12)
        assert data["eras"][code][cp.ERAS[0][0]]["n_days"] == 640 and data["eras"][code][cp.ERAS[1][0]]["n_days"] == 365
        assert data["crashes"][code]["519"]["n_days"] == 14 and data["crashes"][code]["LUNA"]["n_days"] == 12 and data["crashes"][code]["FTX"]["n_days"] == 11
    r = {code: np.asarray(values) for code, values in made["series"].items()}
    corr = data["correlation"]
    assert corr["complete"] is True and data["references"]["c0_groups"] == ["g1", "g2", "g3"] and data["references"]["c0"]["window"]["n_days"] == n
    # T3_ASVOL 的本地逐日净值只解析前 913 行：2026-06-01 起的垃圾值不在任何数字里；重叠窗里它的日收益 = R1 的日收益 → ρ = +1
    t3 = data["references"]["t3"]
    assert t3["window"]["n_days_used"] == 913 and t3["cross_check_years"] == ["2023", "2024", "2025"]  # 2026 年在封存线之后，不参与交叉核对
    assert data["runs"]["R1"]["series"][0][-1] == P19R_DAYS[-1] and "2026-11-30" not in json.dumps(data["correlation"])
    for code in r:
        item = corr["t3"][code]
        assert item["n_days"] == OVERLAP and item["window"] == [T3_DAYS[1], cp.SCORE_END]
        assert item["rho"] == pytest.approx(_rho(r[code][-OVERLAP:], r["R1"][-OVERLAP:]), abs=1e-12)
    assert corr["t3"]["R1"]["rho"] == pytest.approx(1.0, abs=1e-12) and abs(corr["t3"]["R2"]["rho"]) < 0.2 and abs(corr["t3"]["R3-Pyr"]["rho"]) < 0.2
    r12, r13, r23 = _rho(r["R1"], r["R3-Flat"]), _rho(r["R1"], r["R3-Pyr"]), _rho(r["R3-Flat"], r["R3-Pyr"])
    assert corr["c0"]["R1"]["groups"] == pytest.approx({"g1": -1.0, "g2": r12, "g3": r13}, abs=1e-12)  # C0 三组依次是 −R1 / R3-Flat / R3-Pyr
    assert corr["c0"]["R1"]["median"] == pytest.approx(float(np.median([-1.0, r12, r13])), abs=1e-12) and corr["c0"]["R1"]["max_abs"] == 1.0
    assert corr["c0"]["R1"]["n_days"] == n and corr["c0"]["R3-Flat"]["groups"] == pytest.approx({"g1": -r12, "g2": 1.0, "g3": r23}, abs=1e-12)
    assert corr["c0"]["R3-Pyr"]["median"] == pytest.approx(r23, abs=1e-12) and r23 > 0.99
    # 六项门槛逐场手算：夏普两项由伪造的日收益算出，MDD / 换手是写进汇总的数，相关性取上面手算的 ρ
    candidates = data["promotion"]["candidates"]
    for code, values in r.items():
        base = data["runs"][code]["levels"][cp.BASE_TAG]
        want = {
            "full_sharpe": en.sharpe_of(values) >= 0.80, "recent_sharpe": en.sharpe_of(values[RECENT_START:]) >= 0.60,
            "mdd": abs(base["metrics"]["max_drawdown"]) <= 0.20, "turnover": base["turnover"]["annual_one_way_turnover"] <= 60.0,
            "corr": abs(corr["t3"][code]["rho"]) <= 0.20 and abs(corr["c0"][code]["median"]) <= 0.20, "hard": True,
        }
        assert {key: check["passed"] for key, check in candidates[code]["checks"].items()} == want, code
        assert candidates[code]["n_passed"] == sum(want.values()) and candidates[code]["admitted"] == all(want.values())
    assert candidates["R1"]["checks"]["corr"]["t3_passed"] is False and candidates["R1"]["checks"]["corr"]["c0_passed"] is True  # R1 = T3_ASVOL
    assert candidates["R3-Flat"]["checks"]["corr"]["c0_passed"] is False and candidates["R3-Pyr"]["checks"]["corr"]["c0_passed"] is False  # 与 C0 的同组重合
    assert candidates["R3-Pyr"]["checks"]["mdd"]["passed"] is False and candidates["R3-Pyr"]["checks"]["turnover"]["passed"] is False
    assert candidates["R2"]["checks"]["turnover"]["value"] == 30.0 and candidates["R2"]["checks"]["turnover"]["value_equity_scaled"] == pytest.approx(24.0)
    assert data["promotion"]["admitted"] == ["R2"] and [candidates[code]["n_passed"] for code, _ in cp.RUNS] == [5, 6, 5, 3]
    failed = {code: [key for key, check in candidates[code]["checks"].items() if not check["passed"]] for code, _ in cp.RUNS}
    assert failed == {"R1": ["corr"], "R2": [], "R3-Flat": ["corr"], "R3-Pyr": ["mdd", "turnover", "corr"]}
    # 同波动配对：与 AI 线的配对区块 Bootstrap（每侧一个种子时统计量相同）互证；缩放后的年化 / 回撤手算
    from src.indep_ai import eval_common as ec  # 测试不受分支隔离约束：只用来证明两边口径一致

    days, boot = list(P19R_DAYS), data["pair"]
    reference = ec.paired_block_bootstrap(
        {"Pyr": (days, made["series"][cp.PYR])}, {"Flat": (days, made["series"][cp.FLAT])}, block_days=cp.BOOT["block_days"], n_boot=cp.BOOT["n_boot"],
        seed=cp.BOOT["seed"], confidence=cp.BOOT["confidence"],
    )
    assert (boot["sharpe"]["diff"], boot["sharpe"]["ci_low"], boot["sharpe"]["ci_high"]) == pytest.approx(
        (reference["point"], reference["ci_low"], reference["ci_high"]), rel=1e-12
    )
    pyr, flat = r[cp.PYR], r[cp.FLAT]
    k = float(flat.std(ddof=1) / pyr.std(ddof=1))
    assert boot["vol"]["scale"] == pytest.approx(k, rel=1e-12) and boot["vol"]["left"] == pytest.approx(float(pyr.std(ddof=1) * math.sqrt(365.0)), rel=1e-12)
    assert boot["sharpe"]["left"] == pytest.approx(float(pyr.mean() / pyr.std(ddof=1) * math.sqrt(365.0)), rel=1e-12)
    matched = pyr * k
    nav = np.concatenate(([1.0], np.cumprod(1.0 + matched)))
    assert boot["return"]["left_matched_ann"] == pytest.approx(float(nav[-1] ** (365.0 / n) - 1.0), rel=1e-12)
    assert boot["return"]["diff"] == pytest.approx(boot["return"]["left_matched_ann"] - boot["return"]["right_ann"], abs=1e-15)
    assert boot["mdd"]["left_matched"] == pytest.approx(float(np.min(nav / np.maximum.accumulate(nav) - 1.0)), rel=1e-12) and boot["mdd"]["left"] < boot["mdd"]["left_matched"]
    answers = data["answers"]
    assert len(answers) == 4 and all(line.count("**") >= 2 and line.count("**") % 2 == 0 for line in answers)  # 每一行都有成对的加粗结论
    assert answers[0].startswith("1 **`R2` 过齐 6/6**") and "`R3-Pyr` " in answers[0] and answers[1].startswith("2 **证据不足（区间含 0）**")  # Pyr ≈ 2 × Flat + 微小噪声
    assert f"k = {k:.3f}" in answers[1] and answers[2].startswith("3 **五档成本 / 三段时代 / 三大崩盘**") and "519 / LUNA / FTX" in answers[2]
    assert "**`R2` 过齐六项，值得进入 `src/portfolio/` 的联合多支柱组合评估**" in answers[3] and "**不建议作为 20% 卫星滚仓腿立项**" in answers[3]
    assert_tables_well_formed(markdown)
    for title in ("## 首页四问直答", "## 1. 总表", "## 2. 防空仓清单", "## 3. 五档成本与分腿费用", "## 4. 三段时代稳定性拆解", "## 5. 三大历史崩盘切片",
                  "## 6. 日收益相关性", "## 7. 同波动配对", "## 8. 六项独立支柱准入门槛判定", "## 9. 口径说明"):
        assert title in markdown, title
    assert markdown.count("- 窗口性质：") == 1 and "**准入：`R2`**" in markdown and "`R2` 6 / 6" in markdown and "（1200 passed）" in markdown
    row = next(line for line in markdown.splitlines() if line.startswith("| R2 |"))
    assert "1.90%" in row and "2023-01-01 00:00" in row  # 手续费拖拽 / 年 = 0.10 ÷ (1918 / 365)；首个可用信号
    assert len(data["notes"]) == 11 and "R1 2023-01-01 00:00" in data["notes"][0] and "C0-seq" in data["notes"][7]
    assert json.loads(json.dumps(rp.jsonable(data), ensure_ascii=False))["promotion"]["admitted"] == ["R2"]
    unknown = cp.build_comparison(root)  # Gate 1 未知：第 6 项不通过，没有任何一场准入
    assert unknown["data"]["promotion"]["admitted"] == [] and unknown["data"]["gate_1"] == "unknown" and "Gate 1 未知" in unknown["markdown"]
    assert all(not item["checks"]["hard"]["passed"] for item in unknown["data"]["promotion"]["candidates"].values())


def test_paired_bootstrap_detects_a_real_increment_and_scales_to_the_same_volatility() -> None:
    rng = np.random.default_rng(5)
    flat = 0.0004 + 0.0080 * rng.standard_normal(400)
    left, right = (P19R_DAYS[:400], (2.0 * flat + 0.0015).tolist()), (P19R_DAYS[:400], flat.tolist())
    boot = cp.paired_bootstrap(left, right, block_days=10, n_boot=2000, seed=20261215)
    assert boot["sharpe"]["diff"] > 0 and boot["sharpe"]["excludes_zero"] is True and cp._verdict(boot["sharpe"]["diff"], boot["sharpe"]) == "有真实正增量"
    assert boot["vol"]["scale"] == pytest.approx(0.5, rel=1e-3)  # 平移不改变标准差：k = σ(Flat) / σ(2 × Flat + 常数) = 0.5
    assert boot["vol"]["left"] == pytest.approx(2.0 * boot["vol"]["right"], rel=1e-12) and boot["mdd"]["left"] < boot["mdd"]["left_matched"]
    assert boot["return"]["diff"] == pytest.approx(boot["return"]["left_matched_ann"] - boot["return"]["right_ann"], abs=1e-15) and boot["return"]["diff"] > 0
    flipped = cp.paired_bootstrap(right, left, block_days=10, n_boot=2000, seed=20261215)
    assert flipped["sharpe"]["diff"] == pytest.approx(-boot["sharpe"]["diff"], abs=1e-15) and flipped["sharpe"]["excludes_zero"] is True
    assert cp._verdict(flipped["sharpe"]["diff"], flipped["sharpe"]) == "显著为负" and cp._verdict(None, {"excludes_zero": True}) == "证据不足（区间含 0）"
    index = cp.block_index(400, 10, 4, 20261215)
    assert index.shape == (4, 400) and index.min() >= 0 and index.max() < 400  # 循环区块：首尾相接后截回 n 天
    assert np.array_equal(index[:, :10] % 400, (np.random.default_rng(20261215).integers(0, 400, size=(4, 40))[:, :1] + np.arange(10)) % 400)
    with pytest.raises(ValueError, match="至少 2 个共同交易日"):
        cp.paired_bootstrap((P19R_DAYS[:400], flat.tolist()), (["2026-05-31"], [0.01]))


@pytest.mark.slow
def test_p19r_comparison_refuses_inconsistent_inputs(landed_p19r, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = landed_p19r
    monkeypatch.setitem(cp.BOOT, "n_boot", 200)  # 拒绝路径用不到 Bootstrap；走完全程的几次调用不必重采样一万次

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

    r1 = root / rp.STAGE_DIR / "r19_smart_ls"
    snap = lambda document: document["config"]  # noqa: E731
    base = lambda document: document["levels"][cp.BASE_TAG]  # noqa: E731
    cases = (
        (r1 / "summary.json", lambda d: d.update(smoke=True), "不是阶段十九-R 的正式运行"),
        (r1 / "summary.json", lambda d: d.update(stage="阶段十五-A"), "不是阶段十九-R 的正式运行"),
        (r1 / "summary.json", lambda d: d["window"].update(n_days=1917), "计分窗口"),
        (r1 / "summary.json", lambda d: d["window"].update(score_end="2026-04-30T23:00:00+00:00"), "计分窗口"),
        (r1 / "summary.json", lambda d: d["window"].update(score_start="2021-04-01T00:00:00+00:00"), "四场的计分窗口不一致"),
        (r1 / "summary.json", lambda d: d["levels"].pop("maker"), "成本档"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["trading"].update(entry_z=1.0), "交易规则"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["trading"].pop("rebalance_deadband"), "交易规则"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["strategy"]["smart_ls"].update(smart_z_window_bars=120), "信号常数"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["data"].update(sealed_from="2026-07-01 00:00:00"), "数据段"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["data"].update(end="2026-06-30 23:00:00"), "数据段"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["data"].update(panel_dir="data/panel"), "数据段"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["window"].update(score_start="2021-04-01 00:00:00"), "计分窗配置"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["universe"].update(top_n=10), "币池常数"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["universe"]["stablecoin_bases"].pop(), "币池常数"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["cost"].update(stress_levels=[0.0005, 0.0008, 0.0010]), "成本档"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["cost"]["maker"].update(one_way=0.0002), "成本档"),
        (r1 / "config_snapshot.yaml", lambda d: snap(d)["ledger"].update(stale_hours=48), "账本规则或成本档"),
        (root / cp.T3_SUMMARY, lambda d: d["yearly"][1].update(nav=0.5), "对不上"),
        (root / cp.T3_SUMMARY, lambda d: d["yearly"][1].update(end_date="2024-12-30"), "对不上"),
        (root / cp.T3_SUMMARY, lambda d: d["window"].update(oos_start="2023-11-01T00:00:00+00:00"), "样本外起点"),
        (root / cp.C0_SUMMARY, lambda d: d["window"].update(oos_end="2026-06-30T23:00:00+00:00"), "同一计分窗"),
        (root / cp.C0_SUMMARY, lambda d: d["runs"]["g2"]["levels"][cp.BASE_TAG].pop("daily_returns"), "日收益序列"),
    )
    for path, mutate, message in cases:
        assert path.exists(), path
        with patched(path, mutate), pytest.raises(ValueError, match=message):
            cp.build_comparison(root)
    lines = (root / cp.T3_DAILY_NAV).read_text(encoding="utf-8").splitlines()  # CSV 不走 YAML / JSON 改写：逐日净值的行数与日期在这里核对
    try:
        for broken, message in ((lines[:913], "前 913 行"), ([lines[0], *reversed(lines[1:914])], "按日期升序")):  # 少一行 / 日期倒序
            (root / cp.T3_DAILY_NAV).write_text("\n".join(broken) + "\n", encoding="utf-8")
            with pytest.raises(ValueError, match=message):
                cp.build_comparison(root)
    finally:
        (root / cp.T3_DAILY_NAV).write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 账本恒等式超限不报错：第 6 项如实判为不通过
    with patched(r1 / "summary.json", lambda d: base(d).update(identity_error=1.0e-6)):
        data = cp.build_comparison(root, gate_1="passed")["data"]
        assert data["facts"]["identity"]["R1"] == {"max_identity_error": 1.0e-6, "under_1e9": False, "n_ledgers": 5}
        assert data["promotion"]["candidates"]["R1"]["checks"]["hard"]["passed"] is False and data["promotion"]["admitted"] == ["R2"]
    # 入库汇总必须自带基准档日收益序列（不反推）
    with patched(r1 / "summary.json", lambda d: base(d).pop("daily_returns")), pytest.raises(KeyError):
        cp.build_comparison(root)
    for value in cp.GATE_1_STATUSES:
        assert cp.build_comparison(root, gate_1=value)["data"]["gate_1"] == value
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_comparison(root, gate_1="green")
    with pytest.raises(FileNotFoundError, match="缺少入库汇总"):
        cp.build_comparison(root.parent / "nowhere")
    assert cp.build_comparison(root, gate_1="passed")["data"]["promotion"]["admitted"] == ["R2"]  # 全部还原之后照常


def test_p19r_comparison_reports_a_missing_t3_daily_nav_instead_of_inventing_one(landed_p19r, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = landed_p19r
    monkeypatch.setitem(cp.BOOT, "n_boot", 200)
    path = root / cp.T3_DAILY_NAV
    original = path.read_bytes()
    path.unlink()
    try:
        report = cp.build_comparison(root, gate_1="passed")
    finally:
        path.write_bytes(original)
    data = report["data"]
    assert all(item is None for item in data["correlation"]["t3"].values()) and data["correlation"]["complete"] is False and data["references"]["t3"] is None
    assert data["promotion"]["admitted"] == [] and all(not item["checks"]["corr"]["passed"] for item in data["promotion"]["candidates"].values())
    assert data["promotion"]["candidates"]["R2"]["n_passed"] == 5 and [key for key, check in data["promotion"]["candidates"]["R2"]["checks"].items() if not check["passed"]] == ["corr"]
    assert_tables_well_formed(report["markdown"])
    assert "**没有任何一条新支柱过齐 6/6**" in report["markdown"] and "**没有候选过齐六项，本轮不建议接入 `src/portfolio/`**" in report["markdown"]


def _assert_landed_p19r_rebuild_matches(root: Path, details_root: Path) -> None:
    """入库复现断言（真实入库树与伪造入库树共用同一份，落盘后的第一次执行不会是这份断言的第一次运行）：Gate 1 以入库的为准
    且必须是 passed；重建的 JSON 除生成时间外逐键相同；Markdown 只有生成时间那一行可以不同。"""
    landed = root / cp.OUT_DIR
    saved = json.loads((landed / "comparison.json").read_text(encoding="utf-8"))
    fresh = cp.build_comparison(root, details_root=details_root, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"] and saved["boot"] == cp.BOOT
    committed = (landed / "comparison.md").read_text(encoding="utf-8").splitlines()
    lines = fresh["markdown"].splitlines()
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    assert_tables_well_formed(fresh["markdown"])
    assert {key: value for key, value in rp.jsonable(fresh["data"]).items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}


def test_p19r_cli_writes_the_report_under_the_registered_folder(landed_p19r, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    root, _ = landed_p19r
    monkeypatch.setitem(cp.BOOT, "n_boot", 200)
    assert entry.main(["compare", "--root", str(root), "--data-root", str(root), "--gate-1", "passed", "--gate-1-note", "1200 passed"]) == 0
    out = root / cp.OUT_DIR
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert (data["gate_1"], data["gate_1_note"], data["promotion"]["admitted"], data["boot"]["n_boot"]) == ("passed", "1200 passed", ["R2"], 200)
    assert_tables_well_formed((out / "comparison.md").read_text(encoding="utf-8"))
    printed = capsys.readouterr().out
    assert "准入判定：R2" in printed and str(out / "comparison.md") in printed and "第 5 项 ✗" in printed  # R1 与 T3_ASVOL 同源
    _assert_landed_p19r_rebuild_matches(root, root)  # 落盘复现断言先在伪造入库树上演练一遍
    with pytest.raises(SystemExit):
        entry.main(["compare", "--root", str(root), "--gate-1", "green"])
    with pytest.raises(FileNotFoundError):
        entry.main(["compare", "--root", str(root.parent / "nowhere")])


@needs_rule_sources(*T3_ONLY)
def test_landed_phase19r_comparison_matches_a_fresh_rebuild() -> None:
    landed = REPO_ROOT / cp.OUT_DIR
    if not (landed / "comparison.json").exists():
        pytest.skip("阶段十九-R 的四场正式实验与横向对比落盘后才比对")
    details = Path(os.environ.get("RULE_EXP_DETAILS_ROOT", str(REPO_ROOT)))  # git worktree 里跑时指向主检出目录
    if not (details / cp.T3_DAILY_NAV).exists():
        pytest.skip("需要本地产物（T3_ASVOL 的本地逐日净值不入库）：干净的检出 / worktree 里没有")
    _assert_landed_p19r_rebuild_matches(REPO_ROOT, details)


def test_landed_phase19r_summaries_render_from_their_json() -> None:
    """入库的 ``summary.md`` 必须等于当前代码用同一目录下 ``summary.json`` 渲染出的 Markdown：Markdown 只是 JSON 的视图，
    实验只跑一次，渲染口径改了就按已落盘的 JSON 重渲染，不改任何数字。"""
    rendered = 0
    for _, run_id in cp.RUNS:
        folder = REPO_ROOT / rp.STAGE_DIR / run_id
        if not (folder / "summary.json").exists():
            continue  # 还没落盘的场次不比（全部四场都没落盘时下面跳过）
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        markdown = (folder / "summary.md").read_text(encoding="utf-8")
        assert markdown == rp.summary_markdown(summary) and summary["smoke"] is False and summary["run_id"] == run_id, run_id
        assert_tables_well_formed(markdown)
        snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert snapshot["config"] == load_config(CONFIG_DIR / cp.CONFIGS[dict((b, a) for a, b in cp.RUNS)[run_id]]), run_id  # 快照 = 登记配置原文
        rendered += 1
    if not rendered:
        pytest.skip("阶段十九-R 的正式实验落盘后才比对")
