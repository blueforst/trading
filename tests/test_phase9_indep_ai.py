"""阶段九独立 AI 线的单元测试（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md；docs/TASK_BRIEF_PHASE9.md 一.4）。

覆盖：
1. **五分支 AST 隔离（双向）**：六个包各自的 ``src.*`` 依赖只落在共享底座与允许的分支；阶段九三个入口脚本只碰共享底座与
   ``src/indep_ai``；除 ``compare_p9``（横向对比要读纯规则实验的入库汇总与本地逐日净值）外，``src/indep_ai`` 的任何字符串常量里
   都不出现其他分支的代码 / 报告 / 明细路径；其他分支与共享底座都不提 ``indep_ai``；导入 ``src.indep_ai`` 不会加载其他分支，
   也不会加载 torch / catboost / lightgbm / sklearn（惰性导入）；
2. **严格因果与未来扰动（误差 = 0）**：3 个截断点篡改 t 及之后的全部价格、成交量与资金费率，t 及之前的 6 通道序列、28 维表格特征、
   波动、入窗资格、月度 Top-20 币池与已走完的标签逐元素不变，TCN 前向输出逐元素不变；折内标准化的 (μ, σ) 只由拟合段决定；
   特征与标签另对一份逐槽位的朴素参照；
3. **12 折严格 Purged 边界**：正式日历是恰好铺满研究窗的 12 折，每折 ``max(fit_t) + 24h <= min(val_t)``、``max(val_t) + 24h <= min(test_t)``，
   同一时间戳的币种不跨分区拆分；样本盘点漏斗恒等式闭合；
4. **TCN 参数量与因果卷积**：C = 30 / 56 / 96 的可训练参数量落在规格书区间并等于闭式；因果卷积单步手算；感受野恰为 125h；
5. **成本感知交易映射与账本恒等式**：状态机真值表；开仓 / 持仓 / 反手 / 平仓 / 防抖死区 / 退池 / 缺线强平 / 顺延成交 / 杠杆缩放 /
   多空资金费符号的手算账本；``期末净值 − 初始净值 == Σ价格PnL + Σ资金费 − Σ费用 + 未实现盈亏``（误差 < 1e-12）；全平后数量精确归零；
6. **配置与窗口标注**：Part A 配置只差 2 个键；六份 AI 配置除 ``run.name`` 与 ``model`` 段外逐键相同、无 ``macro``、无绝对路径与密钥、
   常数等于规格书锁定值；正式汇总抬头含「历史研究对照窗」，冒烟不写 ``reports/``；
7. 横向对比（2×2 交互项、区块重采样、预登记裁决）与入口脚本的冒烟。
"""
from __future__ import annotations

import ast
import copy
import datetime as dt
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import RULE_RUNS_ALL
from landed_paths import needs_dev_window_reports
from landed_paths import needs_rule_sources
import yaml

from scripts.compare_phase9 import main as compare_cli
from scripts.run_phase9_indep_ai import main as ai_cli
from scripts.run_phase9_sample_inventory import main as inventory_cli
from src import indep_ai
from src.config import REPO_ROOT, UTC, load_config
from src.data.panel_builder import PANEL_SCHEMA
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp
from src.indep_ai import dataset as ds
from src.indep_ai import models_tcn as mt
from src.indep_ai import models_tree as tr
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import universe as un
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed
from landed_paths import normalize_text

HOUR = dt.timedelta(hours=1)
T0 = dt.datetime(2024, 3, 1, tzinfo=UTC)  # 月初、周五
MISSING = object()
SHARED = {"src", "src.config", "src.data", "src.judge"}
FIVE_BRANCH_RULES: dict[str, set[str]] = {
    "cta": SHARED | {"src.cta"},
    "carry": SHARED | {"src.carry"},
    "meta_ai": SHARED | {"src.meta_ai"},
    "oi_rev": SHARED | {"src.oi_rev"},
    "portfolio": SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"},  # 组合层可调用三条规则腿，不得导入 meta_ai / indep_ai
    "indep_ai": SHARED | {"src.indep_ai"},  # 第 5 独立分支：只依赖共享底座
}
OTHER_BRANCH_TOKENS = ("src/cta", "src/carry", "src/oi_rev", "src/meta_ai", "src.cta", "src.carry", "src.oi_rev", "src.meta_ai",
                       "reports/cta", "reports/carry", "reports/oi_rev", "reports/meta_ai")
PORTFOLIO_TOKENS = ("src/portfolio", "src.portfolio", "reports/portfolio", "outputs/")
COMPARISON_MODULE = "compare_p9.py"
ENTRY_SCRIPTS = ("compare_phase9.py", "run_phase9_indep_ai.py", "run_phase9_sample_inventory.py")
INDEP_MODULES = {"__init__.py", "backtester.py", "batch2_features.py", "batch3_features.py", "blend.py", "capital_blend.py", "cells.py", "compare_p16.py", "compare_p17.py", "compare_p18.py", "compare_p19.py", "compare_p20.py", "compare_p21.py", "compare_p22.py", "compare_p23.py", "compare_p9.py", "cost_aware.py", "cs_loss.py", "dataset.py", "decision_reward.py", "divergence.py", "dsr.py", "exchange_filters.py", "execution.py", "eval_common.py", "exposure_audit.py", "grid_5m.py", "models_asym_ls.py", "models_cs_attn.py", "models_film_ctx.py", "models_mlp.py", "models_multiscale.py", "models_tcn.py", "models_tcn_ca.py", "models_tcn_dual.py", "models_tree.py", "multi_horizon.py", "multiscale_features.py", "order_review.py", "pipeline.py", "reject_model.py", "report.py", "train_schedule.py", "turnover.py", "universe.py", "xsec_struct.py"}
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
AI_CONFIGS = ("p9_ai_b1_ridge.yaml", "p9_ai_b2_lgbm.yaml", "p9_ai_b3_catboost.yaml", "p9_ai_n1_tcn30k.yaml", "p9_ai_n2_tcn100k.yaml",
              "p9_ai_n3_tcn300k.yaml")
T3_CONFIG, ASVOL_CONFIG = "configs/portfolio/p7_port_t3_rp_base.yaml", "configs/portfolio/p9_ctrl_t3_acct_svol.yaml"
CUTOFFS = (dt.datetime(2024, 7, 5, 12, tzinfo=UTC), dt.datetime(2024, 8, 1, 4, tzinfo=UTC), dt.datetime(2024, 9, 12, 20, tzinfo=UTC))
A, B = "AAA/USDT:USDT", "BBB/USDT:USDT"
RULES = bt.TradingRules()
COST = bt.CostSpec(0.0008, 0.0008)
WB = float(bt.base_weight(0.05, RULES))  # sigma_day = 5% 时的基础权重


def flat_config(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flat_config(value, path))
        else:
            out[path] = value
    return out


def key_differences(left: dict[str, Any], right: dict[str, Any]) -> set[str]:
    return {key for key in set(left) | set(right) if left.get(key, MISSING) != right.get(key, MISSING)}


def string_constants(path: Path) -> list[str]:
    """文件里执行用的字符串常量（模块 / 类 / 函数的文档串是说明文字，不算）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    return [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings]


def bar(symbol: str, hour: int, open_: float, close: float, funding: float = 0.0) -> tuple:
    """一根 1H K 线（按 ``PANEL_SCHEMA`` 的列序）：价格、成交量恒定，主动买入占一半。"""
    return (T0 + dt.timedelta(hours=hour), symbol, open_, max(open_, close), min(open_, close), close, 100.0, 1.0e6, 10, 50.0, 5.0e5, close, funding)


def bars(symbol: str, opens: list[float | None], *, closes: list[float | None] | None = None, fundings: list[float] | None = None) -> list[tuple]:
    """逐小时 K 线；``opens[h] is None`` 表示该小时缺线。"""
    closes = opens if closes is None else closes
    fundings = fundings or [0.0] * len(opens)
    return [bar(symbol, h, opens[h], closes[h], fundings[h]) for h in range(len(opens)) if opens[h] is not None]


def dense_of(rows: list[tuple], n_hours: int = 24 * 12):
    return un.build_dense(pl.DataFrame(rows, schema=PANEL_SCHEMA, orient="row"), T0, T0 + dt.timedelta(hours=n_hours - 1))


def predictions(dense: un.DensePanel, symbol: str, hours: list[int], y_hat: list[float], sigma: list[float]) -> bt.Predictions:
    return bt.Predictions(
        hour_idx=np.array(hours, dtype=np.int64), symbol_idx=np.full(len(hours), dense.index_of(symbol), dtype=np.int64),
        y_hat=np.array(y_hat, dtype=float), sigma_day=np.array(sigma, dtype=float),
    )


def tamper(panel: pl.DataFrame, cutoff: dt.datetime, seed: int = 5) -> pl.DataFrame:
    """随机篡改 ``timestamp >= cutoff`` 的全部行情（价格、成交量、主动买入额）并翻转放大资金费率。"""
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


def nan_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """NaN 位置的 NaN 视为相等，其余逐位比较（误差为 0）。"""
    left, right = np.asarray(left), np.asarray(right)
    both_nan = np.isnan(left) & np.isnan(right)
    return bool(np.array_equal(both_nan, np.isnan(left) | np.isnan(right)) and np.array_equal(left[~both_nan], right[~both_nan]))


# ======================================================================================
# 1. 五分支 AST 隔离（双向）
# ======================================================================================
@pytest.mark.parametrize("branch, allowed", sorted(FIVE_BRANCH_RULES.items()))
@pytest.mark.slow
def test_six_packages_only_depend_on_the_shared_base_and_their_allowed_branches(branch: str, allowed: set[str]):
    files = sorted((REPO_ROOT / "src" / branch).rglob("*.py"))
    assert files
    for path in files:
        assert src_roots(imported_modules(path)) <= allowed, f"{path} 的依赖超出允许范围"


@pytest.mark.parametrize("script", ENTRY_SCRIPTS)
def test_phase9_entry_scripts_touch_only_the_shared_base_and_indep_ai(script: str):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= SHARED | {"src.indep_ai"}


@pytest.mark.slow
def test_indep_ai_names_no_other_branch_path_except_in_the_comparison_module():
    folder = REPO_ROOT / "src" / "indep_ai"
    assert {path.name for path in folder.glob("*.py")} == INDEP_MODULES  # 任务书一.2 列出的九个模块，一个不多一个不少
    for path in sorted(folder.glob("*.py")):
        texts = string_constants(path)
        forbidden = OTHER_BRANCH_TOKENS if path.name == COMPARISON_MODULE else OTHER_BRANCH_TOKENS + PORTFOLIO_TOKENS
        hits = sorted({token for token in forbidden for text in texts if token in text})
        assert not hits, f"{path.name} 的字符串常量里出现了其他分支的路径：{hits}"
    comparison = "\n".join(string_constants(folder / COMPARISON_MODULE))
    assert "reports/portfolio" in comparison and "daily_nav.csv" in comparison  # 唯一的例外必须写明它读了什么


def test_no_other_branch_or_shared_base_file_mentions_indep_ai():
    files = [REPO_ROOT / "src" / "config.py"]
    for name in ("cta", "carry", "meta_ai", "oi_rev", "portfolio", "data", "judge"):
        files += sorted((REPO_ROOT / "src" / name).rglob("*.py"))
    assert len(files) > 20
    for path in files:
        assert "indep_ai" not in path.read_text(encoding="utf-8"), f"{path} 提到了第 5 分支"


@pytest.mark.slow
def test_importing_indep_ai_loads_neither_another_branch_nor_a_heavy_dependency():
    modules = ", ".join(f"src.indep_ai.{name[:-3]}" for name in sorted(INDEP_MODULES) if name != "__init__.py")
    banned = ("src.cta", "src.carry", "src.oi_rev", "src.meta_ai", "src.portfolio", "torch", "catboost", "lightgbm", "sklearn")
    code = f"import sys, src.indep_ai, {modules}; print(sorted(m for m in sys.modules if m.startswith({banned!r})))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    assert out == "[]"
    assert sorted(indep_ai.__all__) == sorted(name[:-3] for name in INDEP_MODULES - {"__init__.py"})


def test_catboost_and_torch_live_only_in_the_optional_extra():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    def names(deps: list[str]) -> set[str]:
        return {re.split(r"[\s>=<\[;]", dep, maxsplit=1)[0].lower() for dep in deps}

    assert {"catboost", "torch"} <= names(data["project"]["optional-dependencies"]["indep_ai"])
    assert not {"torch", "catboost"} & names(data["project"]["dependencies"])


# ======================================================================================
# 6. 配置与窗口标注
# ======================================================================================
def test_part_a_config_differs_from_t3_in_exactly_two_keys():
    base, new = flat_config(load_config(T3_CONFIG)), flat_config(load_config(ASVOL_CONFIG))
    assert key_differences(base, new) == {"run.name", "portfolio.s_vol_source"}
    assert new["run.name"] == "p9_ctrl_t3_acct_svol" and base["run.name"] == "p7_port_t3_rp_base"
    assert (base["portfolio.s_vol_source"], new["portfolio.s_vol_source"]) == ("pillar", "account")


@pytest.mark.parametrize("name", AI_CONFIGS[1:])
def test_five_other_ai_configs_are_identical_to_b1_outside_run_name_and_model(name: str):
    base, other = flat_config(load_config(AI_DIR / AI_CONFIGS[0])), flat_config(load_config(AI_DIR / name))
    diff = key_differences(base, other)
    assert diff and all(key == "run.name" or key.startswith("model.") for key in diff), sorted(diff)
    assert other["run.name"] == Path(name).stem and other["run.seeds"] == [42, 1024, 2026]


@pytest.mark.parametrize("name", AI_CONFIGS)
def test_ai_configs_have_no_macro_section_no_absolute_path_and_no_secret(name: str):
    cfg = load_config(AI_DIR / name)
    flat = flat_config(cfg)
    assert "macro" not in cfg and not any("macro" in key.lower() for key in flat)
    for key, value in flat.items():
        assert not any(word in key.lower() for word in ("secret", "password", "api_key", "token")), key
        if isinstance(value, str):
            assert not re.match(r"^[A-Za-z]:[\\/]|^/|^file:", value), (name, key, value)
            assert "secret" not in value.lower() and "password" not in value.lower(), (name, key, value)


def test_ai_configs_carry_the_locked_constants_of_the_spec():
    for name in AI_CONFIGS:
        cfg = load_config(AI_DIR / name)
        assert cfg["folds"] == {
            "fit_start": "2023-05-01", "oos_start": "2023-12-01", "oos_end": "2026-11-30 23:00:00",
            "test_months": 3, "n_folds": 12, "val_days": 30, "purge_hours": 24,
        }, name
        universe = cfg["universe"]
        assert (universe["min_list_bars"], universe["adv_window_bars"], universe["min_adv_usd"], universe["top_n"]) == (4320, 720, 50000000, 20), name
        assert (universe["missing_window_bars"], universe["max_missing_ratio"]) == (168, 0.05), name
        window = cfg["window"]
        assert (window["window_bars"], window["min_valid_bars"], window["decision_hours"], window["hold_hours"], window["label_clip"]) == (
            168, 152, 4, 24, 0.25,
        ), name
        assert (window["clip_r_1h"], window["clip_hl_range"], window["clip_log_qvol"], window["clip_taker_imb"], window["clip_funding"]) == (
            0.25, 0.30, 6.0, 1.0, 0.005,
        ), name
        assert (window["std_eps"], window["std_clip"], window["table_clip"]) == (1.0e-8, 5.0, 5.0), name
        trading = cfg["trading"]
        assert (trading["entry_thresh"], trading["exit_thresh"], trading["rebalance_deadband"]) == (0.0020, 0.0004, 0.03), name
        assert (trading["target_vol_ann"], trading["n_eff"], trading["max_single_weight"], trading["max_gross_leverage"]) == (0.15, 6.0, 0.15, 1.00), name
        assert (trading["sigma_min"], trading["sigma_max"], trading["stale_hours"], trading["initial_equity"]) == (0.01, 0.30, 24, 1.0), name
        assert cfg["cost"] == {
            "fee_one_way": 0.0008, "stress_levels": [0.0005, 0.0008, 0.0010, 0.0015], "maker": {"one_way": 0.0003, "taker_one_way": 0.0008},
        }, name
        assert cfg["diagnostics"] == {"shock_top_quantile": 0.05} and cfg["data"]["panel_dir"] == "data/panel", name
    models = {name: load_config(AI_DIR / name)["model"] for name in AI_CONFIGS}
    assert models["p9_ai_b1_ridge.yaml"] == {"kind": "ridge", "params": {"alpha": 100.0}}
    assert models["p9_ai_b2_lgbm.yaml"] == {"kind": "lgbm", "params": {
        "objective": "huber", "alpha": 0.05, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 5, "min_child_samples": 100,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 1.0, "reg_lambda": 10.0, "n_estimators": 1000,
        "early_stopping_rounds": 50,
    }}
    assert models["p9_ai_b3_catboost.yaml"] == {"kind": "catboost", "params": {
        "loss_function": "Huber:delta=0.05", "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 10.0, "subsample": 0.8, "iterations": 1500,
        "early_stopping_rounds": 50,
    }}
    tcns = [load_config(AI_DIR / f"p9_ai_{code.lower()}_tcn{tag}.yaml")["model"]["params"] for code, tag in (("N1", "30k"), ("N2", "100k"), ("N3", "300k"))]
    assert [params["channels"] for params in tcns] == [30, 56, 96]
    shared = [{key: value for key, value in params.items() if key != "channels"} for params in tcns]
    assert shared[0] == shared[1] == shared[2]
    assert shared[0] == {
        "batch_size": 256, "eval_batch_size": 4096, "max_epochs": 30, "patience": 6, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0,
        "t_max": 30, "eta_min": 0.00001, "dropout": 0.20, "huber_delta": 0.05, "device": "auto",
    }


# ======================================================================================
# 3. 12 折严格 Purged 边界、样本盘点与未来扰动
# ======================================================================================
START: dt.datetime = ai.SMOKE_PANEL["start"]
N_HOURS: int = ai.SMOKE_PANEL["n_hours"]
FIT_START, OOS_START, OOS_END = ai.SMOKE_FIT_START, ai.SMOKE_OOS_START, ai.SMOKE_OOS_END
PURGE = dt.timedelta(hours=24)
SPLITS = (("fit", ds.SPLIT_FIT), ("val", ds.SPLIT_VAL), ("test", ds.SPLIT_TEST))


def build_world(panel: pl.DataFrame) -> SimpleNamespace:
    """合成日历上的完整数据世界：稠密面板、月度币池、全部候选样本与 2 折切分编码。"""
    dense = un.build_dense(panel, START, START + dt.timedelta(hours=N_HOURS - 1))
    universe = un.monthly_pools(dense, FIT_START, OOS_END, un.UniverseParams())
    table = ds.build_samples(dense, universe.pools, FIT_START, OOS_END, ds.WindowParams())
    folds = ds.build_folds(ds.FoldParams(fit_start=FIT_START, oos_start=OOS_START, oos_end=OOS_END, test_months=1, n_folds=2, val_days=10))
    return SimpleNamespace(
        dense=dense, universe=universe, table=table, folds=folds, codes=ds.split_codes(table, folds), panel=panel,
    )


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    return build_world(make_synthetic_panel(**ai.SMOKE_PANEL))


def test_formal_calendar_is_twelve_purged_folds_tiling_the_research_window():
    params = ai.load_params(load_config(AI_DIR / AI_CONFIGS[0]))
    folds = ds.build_folds(params.folds)
    assert len(folds) == 12 and [fold.index for fold in folds] == list(range(12))
    assert folds[0].test_start == dt.datetime(2023, 12, 1, tzinfo=UTC) and folds[-1].test_end == dt.datetime(2026, 11, 30, 23, tzinfo=UTC)
    assert all(folds[k].test_end + HOUR == folds[k + 1].test_start for k in range(11))  # 恰好铺满，无重叠无缺口
    for fold in folds:
        assert fold.fit_start == dt.datetime(2023, 5, 1, tzinfo=UTC)
        assert fold.fit_end + PURGE == fold.val_start  # 拟合段右端留 24h 隔离带
        assert fold.val_end + PURGE == fold.test_start  # 验证段右端留 24h 隔离带
        assert fold.val_start + dt.timedelta(days=30) == fold.test_start  # 验证段 = 测试起点之前 30 天
    assert folds[0].fit_start < folds[0].fit_end


@pytest.mark.slow
def test_folds_tile_the_window_and_keep_purged_boundaries(world):
    folds, table, codes, dense = world.folds, world.table, world.codes, world.dense
    assert folds[0].test_start == OOS_START and folds[-1].test_end == OOS_END
    assert all(folds[k].test_end + HOUR == folds[k + 1].test_start for k in range(len(folds) - 1))
    stamps = {int(hour): dense.time_of(int(hour)) for hour in np.unique(table.hour_idx)}
    for k, fold in enumerate(folds):
        column = codes[:, k]
        rows = {name: np.flatnonzero(column == code) for name, code in SPLITS}
        assert all(part.size > 0 for part in rows.values()), k
        span = {name: (stamps[int(table.hour_idx[part].min())], stamps[int(table.hour_idx[part].max())]) for name, part in rows.items()}
        assert fold.fit_start <= span["fit"][0] <= span["fit"][1] <= fold.fit_end
        assert fold.val_start <= span["val"][0] <= span["val"][1] <= fold.val_end
        assert fold.test_start <= span["test"][0] <= span["test"][1] <= fold.test_end
        assert span["fit"][1] + PURGE <= span["val"][0], "max(fit_t) + 24h <= min(val_t)"
        assert span["val"][1] + PURGE <= span["test"][0], "max(val_t) + 24h <= min(test_t)"
        for hour in stamps:  # 同一时间戳的币种不跨分区拆分
            assert np.unique(column[table.hour_idx == hour]).size == 1, (k, hour)


@pytest.mark.slow
def test_sample_inventory_funnel_closes_exactly(world):
    table, codes = world.table, world.codes
    inventory = ds.sample_inventory(table, world.universe, world.folds, ds.WindowParams(), 20)
    assert [row["fold_id"] for row in inventory["folds"]] == list(range(len(world.folds)))
    labeled = table.eligible & np.isfinite(table.y)
    for k, row in enumerate(inventory["folds"]):
        for name, code in SPLITS:
            split, in_split = row["splits"][name], codes[:, k] == code
            removed = sum(split[key] for key in ("removed_purge", "removed_window_invalid", "removed_label_missing", *ds.REASON_KEYS.values()))
            assert split["identity_error"] == 0
            assert split["upper_bound"] + split["n_purge_clock"] * 20 == split["n_windows"] + removed  # 漏斗恒等式
            assert split["n_windows"] <= min(split["upper_bound"], split["n_sections"] * 20) and split["n_sections"] <= split["n_clock"]
            assert split["n_windows"] == (int((in_split & table.eligible).sum()) if name == "test" else int((in_split & labeled).sum()))
            assert split["removed_window_invalid"] == int((in_split & ~table.eligible).sum())
            assert split["removed_label_missing"] == (0 if name == "test" else int((in_split & table.eligible & ~np.isfinite(table.y)).sum()))
            assert split["n_purge_clock"] * 20 >= split["removed_purge"] >= 0
    for name, _ in SPLITS:
        totals = inventory["totals"][name]
        assert totals["n_windows"] == sum(row["splits"][name]["n_windows"] for row in inventory["folds"])
        assert all(totals[key] == sum(row["splits"][name][key] for row in inventory["folds"]) for key in ("n_clock", "upper_bound", "pool_slots"))
    assert len(inventory["months"]) == 3  # 7 / 8 / 9 三个月的币池


@pytest.mark.parametrize("cutoff", CUTOFFS)
@pytest.mark.slow
def test_tampering_everything_after_a_cutoff_leaves_the_past_bit_identical(world, cutoff: dt.datetime):
    torch = pytest.importorskip("torch")
    tampered = build_world(tamper(make_synthetic_panel(**ai.SMOKE_PANEL), cutoff))
    table, dense, params = world.table, world.dense, ds.WindowParams()
    edge = dense.hour_index(cutoff)
    keep, later = table.hour_idx <= edge, table.hour_idx > edge
    assert keep.sum() > 200 and later.sum() > 500  # 截断点两侧都有足够多的样本
    assert table.symbols == tampered.table.symbols and np.array_equal(table.hour_idx, tampered.table.hour_idx)  # 样本排序与数值无关
    # 6 通道序列、28 维表格特征、波动与入窗资格：t 及之前逐元素完全一致（误差为 0）
    assert np.array_equal(table.seq[keep], tampered.table.seq[keep])
    assert nan_equal(table.tab[keep], tampered.table.tab[keep])
    assert nan_equal(table.sigma_day[keep], tampered.table.sigma_day[keep])
    assert np.array_equal(table.eligible[keep], tampered.table.eligible[keep]) and np.array_equal(table.n_valid[keep], tampered.table.n_valid[keep])
    # 月度 Top-20 币池：截断点之前各月逐成员相同；标签按「标签区间右端（t + 24h 的开盘）严格早于截断时刻」的行比对
    assert all(members == tampered.universe.pools[stamp] for stamp, members in world.universe.pools.items() if stamp <= cutoff)
    closed = table.hour_idx + 24 < edge
    assert closed.sum() > 0 and nan_equal(table.y[closed], tampered.table.y[closed])
    assert (table.hour_idx + 24 >= edge).sum() > 0
    assert np.array_equal(world.codes, tampered.codes)
    # 折内标准化的 (μ, σ) 只看拟合段：拟合段全部落在截断点之前的折，统计量逐元素不变
    for k in range(len(world.folds)):
        fit, _, _ = ds.split_indices(table, world.codes, k)
        before, after = ds.seq_statistics(table.seq, fit), ds.seq_statistics(tampered.table.seq, fit)
        if (table.hour_idx[fit] <= edge).all():
            assert all(np.array_equal(left, right) for left, right in zip(before, after, strict=True)), k
        else:  # 拟合段越过截断点：截断点之后的那部分拟合样本确实被改动
            assert not np.array_equal(table.seq[fit], tampered.table.seq[fit]), k
    # 模型与标准化统计量在截断点已经定下来：用同一组 (μ, σ) 标准化，截断点及之前的输入与 TCN 前向输出逐元素不变
    fit, _, _ = ds.split_indices(table, world.codes, 0)
    mu, sigma = ds.seq_statistics(table.seq, fit)
    x = ds.standardize_seq(table.seq[keep], mu, sigma, params)
    x2 = ds.standardize_seq(tampered.table.seq[keep], mu, sigma, params)
    xl = ds.standardize_seq(table.seq[later], mu, sigma, params)
    xl2 = ds.standardize_seq(tampered.table.seq[later], mu, sigma, params)
    assert np.array_equal(x, x2) and not np.array_equal(xl, xl2)

    def forward(part: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(np.ascontiguousarray(part[:512]))).numpy()

    torch.manual_seed(0)
    model = mt.build_tcn(8).eval()
    before, after, head, head2 = forward(x), forward(x2), forward(xl), forward(xl2)
    assert np.isfinite(before).all() and np.array_equal(before, after)
    # 篡改确实生效：截断点之后的序列、标签与网络输出都变了（否则上面的不变性只是空话）
    assert not np.array_equal(table.seq[later], tampered.table.seq[later])
    assert not nan_equal(table.y[later], tampered.table.y[later]) and not np.array_equal(head, head2)


@pytest.mark.slow
def test_fold_standardization_statistics_come_only_from_the_fit_split(world):
    table, codes, params = world.table, world.codes, ds.WindowParams()
    for k in range(len(world.folds)):
        fit, val, test = ds.split_indices(table, codes, k)
        mu, sigma = ds.seq_statistics(table.seq, fit)
        on = table.seq[fit, 5, :] > 0.5
        assert on.any() and on.shape == (fit.size, 168)
        for c in range(5):  # 手算：拟合段上 valid_mask == 1 的槽位，逐通道均值与总体标准差（ddof = 0）
            x = table.seq[fit, c, :].astype(np.float64)
            assert mu[c] == float((x * on).sum() / on.sum())
            assert sigma[c] == math.sqrt(max((x * x * on).sum() / on.sum() - mu[c] ** 2, 0.0))
        assert mu[5] == 0.0 and sigma[5] == 1.0  # valid_mask 通道不标准化
        later = np.concatenate([val, test])
        touched = table.seq.copy()
        touched[later] = touched[later] * 123.0 + 4.5
        touched[later, 5, :] = 1.0 - touched[later, 5, :]
        mu2, sigma2 = ds.seq_statistics(touched, fit)
        assert np.array_equal(mu, mu2) and np.array_equal(sigma, sigma2)  # 改验证段 / 测试段的数值，误差为 0
        scaler = ds.TableScaler.fit(table.tab, fit, params.table_clip)
        tab = table.tab.copy()
        tab[later] = np.nan
        scaler2 = ds.TableScaler.fit(tab, fit, params.table_clip)
        assert all(np.array_equal(getattr(scaler, field), getattr(scaler2, field)) for field in ("median", "mean", "std"))
        z = scaler.transform(table.tab)
        assert np.isfinite(z).all() and np.all(np.abs(z) <= params.table_clip + 1e-12)
        standardized = ds.standardize_seq(table.seq, mu, sigma, params)
        assert np.array_equal(standardized[:, 5, :], table.seq[:, 5, :])  # valid_mask 原样保留
        on = table.seq[:, 5, :] > 0.5
        for c in range(5):  # 有效槽位截断在 ±5 内，缺失槽位保持 0
            assert np.all(np.abs(standardized[:, c, :][on]) <= params.std_clip + 1e-6) and not standardized[:, c, :][~on].any()


def naive_sample(lookup: dict, symbol: str, i: int) -> tuple[bool, np.ndarray | None, dict[str, float] | None, float, float, int]:
    """逐槽位的朴素参照：只按 (合约, 小时) 从原始长面板取 K 线，按规格书 2.3 / 2.4 的定义直接算一个样本。"""
    valid = {}
    for h in range(i - 168, i + 25):
        raw = lookup.get((symbol, h))
        if raw is not None and all(math.isfinite(v) and v > 0 for v in raw[:5]):
            valid[h] = raw
    window = list(range(i - 168, i))
    ok = [h in valid for h in window]
    n = sum(ok)
    if n < 152 or not ok[-1]:
        return False, None, None, float("nan"), float("nan"), n
    r = [0.0] * 168
    for k in range(1, 168):
        if ok[k] and ok[k - 1]:
            r[k] = math.log(valid[window[k]][3] / valid[window[k - 1]][3])
    hl = [(valid[h][1] - valid[h][2]) / valid[h][3] if flag else 0.0 for h, flag in zip(window, ok, strict=True)]
    lv = [math.log(valid[h][4] + 1.0) if flag else 0.0 for h, flag in zip(window, ok, strict=True)]
    ti = [2.0 * valid[h][5] / valid[h][4] - 1.0 if flag else 0.0 for h, flag in zip(window, ok, strict=True)]
    fr = [valid[h][6] if flag else 0.0 for h, flag in zip(window, ok, strict=True)]
    def clip(x: float, low: float, high: float) -> float:
        return min(max(x, low), high)

    def tail(values: list[float], k: int) -> list[float]:  # 最后 k 个槽位里的有效槽位
        return [values[p] for p in range(168 - k, 168) if ok[p]]

    lq = [value - sum(lv) / n if flag else 0.0 for value, flag in zip(lv, ok, strict=True)]
    seq = np.array([
        [clip(x, -0.25, 0.25) for x in r], [clip(x, 0.0, 0.30) for x in hl], [clip(x, -6.0, 6.0) for x in lq],
        [clip(x, -1.0, 1.0) for x in ti], [clip(x, -0.005, 0.005) for x in fr], [1.0 if flag else 0.0 for flag in ok],
    ])
    f, vols = {}, {}
    for k in (4, 12, 24, 72, 168):
        f[f"ret_{k}h"] = sum(r[168 - k:])
    for k in (12, 24, 72, 168):
        vols[k] = statistics.stdev(tail(r, k))
        f[f"vol_{k}h"] = vols[k]
    for k in (24, 72, 168):
        f[f"mom_vol_{k}h"] = f[f"ret_{k}h"] / (vols[k] * math.sqrt(k) + 1e-6)
    for k in (12, 24, 168):
        f[f"hl_mean_{k}h"] = statistics.fmean(tail(hl, k))
    f["qvol_rel_24h_std"] = statistics.stdev(tail(lq, 24))
    for k in (4, 24):
        f[f"qvol_rel_{k}h"] = statistics.fmean(tail(lq, k))
    for k in (4, 12, 24, 72, 168):
        volume = {p: valid[window[p]][4] for p in range(168 - k, 168) if ok[p]}
        f[f"taker_imb_{k}h"] = 2.0 * sum(ti[p] * volume[p] for p in volume) / sum(volume.values()) - 1.0
    for k in (24, 72, 168):
        f[f"fund_sum_{k}h"] = sum(fr[168 - k:])
    f["fund_last_nonzero"] = next((value for value in reversed(fr) if value != 0), 0.0)
    lows = [valid[h][2] for h, flag in zip(window, ok, strict=True) if flag]
    highs = [valid[h][1] for h, flag in zip(window, ok, strict=True) if flag]
    f["pos_in_168h"] = (valid[i - 1][3] - min(lows)) / (max(highs) - min(lows) + 1e-8)
    first, last = valid.get(i), valid.get(i + 24)
    y = float("nan")
    if first is not None and last is not None:
        y = last[0] / first[0] - 1.0 - sum(valid[h][6] for h in range(i, i + 24) if h in valid)
    return True, seq, f, vols[72] * math.sqrt(24), y, n


@pytest.mark.slow
def test_features_and_labels_match_a_naive_slot_by_slot_reference(world):
    panel, table = world.panel, world.table
    names = ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate")
    columns = {name: panel[name].to_list() for name in names}
    symbols, stamps = panel["symbol"].to_list(), panel["timestamp"].to_list()
    lookup = {(symbols[k], int((stamps[k] - START).total_seconds() // 3600)): tuple(columns[name][k] for name in names) for k in range(panel.height)}
    rng = np.random.default_rng(11)
    complete = np.flatnonzero(table.eligible & (table.n_valid == 168))
    holes = np.flatnonzero(table.eligible & (table.n_valid < 168))  # 窗口里有缺线槽位的入窗样本：极值、均值、波动都必须只看有效槽位
    assert complete.size >= 40 and holes.size >= 40
    picks = [
        *rng.choice(complete, size=40, replace=False), *rng.choice(holes, size=40, replace=False),
        *rng.choice(np.flatnonzero(~table.eligible), size=10, replace=False),
    ]
    seen = 0
    for row in picks:
        symbol, i = table.symbols[table.symbol_idx[row]], int(table.hour_idx[row])
        eligible, seq, features, sigma, y, n = naive_sample(lookup, symbol, i)
        assert eligible == bool(table.eligible[row]) and n == int(table.n_valid[row])
        if not eligible:
            assert np.isnan(table.tab[row]).all() and not table.seq[row].any() and math.isnan(table.sigma_day[row])
            continue
        seen += 1
        assert np.all(np.abs(table.seq[row] - seq) <= 1e-5), (symbol, i)  # 引擎存 float32
        for k, name in enumerate(ds.TABLE_FEATURES):
            mine, theirs = table.tab[row][k], features[name]
            assert (math.isnan(mine) and math.isnan(theirs)) or abs(mine - theirs) <= 1e-9, (symbol, i, name, mine, theirs)
        assert abs(table.sigma_day[row] - sigma) <= 1e-12
        assert (math.isnan(y) and math.isnan(table.y[row])) or abs(table.y[row] - y) <= 1e-12
    assert seen == 80 and len(ds.TABLE_FEATURES) == 28


# ======================================================================================
# 4. TCN 参数量与因果卷积
# ======================================================================================
@pytest.mark.parametrize("channels, bounds", ((30, (25_000, 35_000)), (56, (90_000, 115_000)), (96, (270_000, 330_000))))
def test_tcn_trainable_parameter_counts(channels: int, bounds: tuple[int, int]):
    pytest.importorskip("torch")
    model = mt.build_tcn(channels)
    count = mt.trainable_params(model)
    assert bounds[0] <= count <= bounds[1]
    assert count == mt.param_count(channels) == 32 * channels**2 + 39 * channels + 1  # 闭式：7C + 5 × (6C² + 6C) + 2C² + 2C + 1
    assert [block.conv1.dilation[0] for block in model.blocks] == [1, 2, 4, 8, 16] and len(model.blocks) == 5
    assert all(tuple(block.conv1.kernel_size) == (3,) and tuple(block.conv1.padding) == (0,) for block in model.blocks)  # 补零只发生在左侧
    assert all(type(block.norm1).__name__ == "LayerNorm" and tuple(block.norm1.normalized_shape) == (channels,) for block in model.blocks)
    assert model.proj.in_channels == 6 and model.proj.out_channels == channels and tuple(model.proj.kernel_size) == (1,)
    assert model.fc1.in_features == 2 * channels and model.fc1.out_features == channels and model.fc2.out_features == 1


def test_causal_convolution_matches_a_hand_computation_and_never_sees_the_right_side():
    torch = pytest.importorskip("torch")
    causal_conv1d, _, _ = mt._classes()
    conv = causal_conv1d(1, 1, kernel_size=3, dilation=2).double()
    weight, bias, values = (0.5, -0.25, 0.1), 0.05, [2.0, 3.0, 5.0, 7.0, 11.0, 13.0]
    with torch.no_grad():
        conv.weight.copy_(torch.tensor([[list(weight)]], dtype=torch.float64))
        conv.bias.fill_(bias)
    x = torch.tensor([[values]], dtype=torch.float64)  # [batch=1, channel=1, length=6]
    out = conv(x)[0, 0]
    # dilation 2、kernel 3：只在左侧补 2 × (3 − 1) = 4 个零，out[t] = w0·x[t−4] + w1·x[t−2] + w2·x[t] + b（缺的位置记 0）
    expected = [
        weight[0] * (values[t - 4] if t >= 4 else 0.0) + weight[1] * (values[t - 2] if t >= 2 else 0.0) + weight[2] * values[t] + bias
        for t in range(6)
    ]
    assert out.shape == torch.Size([6]) and torch.allclose(out, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=1e-15)
    tampered = x.clone()
    tampered[0, 0, 4:] = 999.0
    again = conv(tampered)[0, 0]
    assert torch.equal(again[:4], out[:4]) and not torch.equal(again[4:], out[4:])


def test_tcn_features_depend_on_exactly_the_last_125_hours():
    torch = pytest.importorskip("torch")
    assert (mt.KERNEL, tuple(mt.DILATIONS), mt.RECEPTIVE_FIELD_HOURS) == (3, (1, 2, 4, 8, 16), 125)
    torch.manual_seed(1)
    model = mt.build_tcn(8, dropout=0.0).eval()
    x = torch.randn(2, 6, 168)
    x[:, 5, :] = 1.0
    x.requires_grad_(True)
    model.features(x)[:, :, -1].sum().backward()
    reach = x.grad[:, :5, :].abs().sum(dim=(0, 1))
    assert torch.all(reach[: 168 - 125] == 0) and torch.all(reach[168 - 125 :] > 0)  # 125h 之外的输入梯度恰为 0
    with torch.no_grad():  # 篡改第 cut 步之后的输入，第 cut 步及之前的逐时间步特征逐元素不变
        full = model.features(x.detach())
        for cut in (40, 100, 167):
            tampered = x.detach().clone()
            tampered[:, :, cut + 1 :] = torch.randn(2, 6, 167 - cut) * 50.0
            assert torch.equal(model.features(tampered)[:, :, : cut + 1], full[:, :, : cut + 1])


@pytest.mark.slow
def test_tcn_training_is_reproducible_and_reports_its_curve():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    n = 600
    seq = rng.normal(size=(n, 6, 168)).astype(np.float32)
    seq[:, 5, :] = 1.0
    y = 0.01 * seq[:, 0, -1] + 0.005 * rng.normal(size=n)
    sections, params = np.arange(n) // 6, mt.TcnParams(channels=8, max_epochs=3, patience=5, device="cpu")
    fit, val, test = np.arange(400), np.arange(400, 500), np.arange(500, 600)
    first = mt.train_tcn_fold(seq, y, fit, val, test, sections, params, seed=42, label_clip=0.25)
    again = mt.train_tcn_fold(seq, y, fit, val, test, sections, params, seed=42, label_clip=0.25)
    other = mt.train_tcn_fold(seq, y, fit, val, test, sections, params, seed=1024, label_clip=0.25)
    assert first.pred_test.shape == (100,) and np.isfinite(first.pred_test).all()
    assert np.array_equal(first.pred_test, again.pred_test) and not np.array_equal(first.pred_test, other.pred_test)
    info = first.info
    assert info["n_params"] == mt.param_count(8) and info["device"] == "cpu"
    assert (info["n_fit"], info["n_val"], info["n_test"]) == (400, 100, 100)
    assert info["n_epochs"] == 3 and 1 <= info["best_epoch"] <= 3 and len(info["history"]) == 3
    assert info["best_val_loss"] == min(item["val_loss"] for item in info["history"])
    assert info["history"][info["best_epoch"] - 1]["val_loss"] == info["best_val_loss"]
    assert info["history"][0]["lr"] == pytest.approx(params.lr) and info["history"][-1]["lr"] > params.eta_min
    assert all(left["lr"] > right["lr"] for left, right in zip(info["history"], info["history"][1:], strict=False))  # 余弦退火
    assert mt.huber_loss(np.array([0.0, 1.0]), np.zeros(2), 0.05) == pytest.approx(0.05 * (1.0 - 0.025) / 2)
    assert mt.huber_loss(np.array([0.01, 0.02]), np.zeros(2), 0.05) == pytest.approx(0.5 * (0.01**2 + 0.02**2) / 2)


@pytest.mark.slow
def test_table_models_fit_on_the_fit_split_and_predict_a_finite_test_vector(world):
    pytest.importorskip("sklearn")
    pytest.importorskip("lightgbm")
    pytest.importorskip("catboost")
    table, clip = world.table, 0.25
    fit, val, test = ds.split_indices(table, world.codes, 0)
    tab = table.tab.copy()
    tab[test[:5], 0] = np.nan  # 测试段里故意放含 NaN 的特征：三组表格模型都必须给出有限预测
    calls = {
        "ridge": lambda seed: tr.fit_predict_ridge(tab, table.y, fit, val, test, tr.RidgeParams(), seed, label_clip=clip, table_clip=5.0),
        "lgbm": lambda seed: tr.fit_predict_lgbm(tab, table.y, fit, val, test, tr.LgbmParams(n_estimators=60, early_stopping_rounds=5), seed, label_clip=clip),
        "catboost": lambda seed: tr.fit_predict_catboost(
            tab, table.y, fit, val, test, tr.CatBoostParams(iterations=60, early_stopping_rounds=5), seed, label_clip=clip
        ),
    }
    for kind, call in calls.items():
        first, again = call(42), call(42)
        assert first.pred_test.shape == (test.size,) and np.isfinite(first.pred_test).all(), kind
        assert np.array_equal(first.pred_test, again.pred_test), kind  # 同一种子逐位可复现
        assert (first.info["n_fit"], first.info["n_val"], first.info["n_test"]) == (fit.size, val.size, test.size)
        assert math.isfinite(first.info["val_loss"])
        if kind == "ridge":
            assert first.info["n_features"] == 28 and first.info["best_epoch"] is None
            assert np.array_equal(first.pred_test, call(2026).pred_test)  # 解析解：与种子无关
        else:
            assert 1 <= first.info["best_epoch"] <= first.info["n_epochs"] <= 60


# ======================================================================================
# 5. 成本感知交易映射与账本恒等式
# ======================================================================================
N = 24 * 12
QTY = WB / 100.0  # 权益 1、价格 100 时按 w_base 开仓得到的数量
MARCH = un.month_floor(T0)
PRICES = [100.0] * 10 + [110.0] * (N - 10)  # 第 10 个小时起从 100 跳到 110
SETTLES = [0.0001 if hour % 8 == 0 else 0.0 for hour in range(N)]  # 每 8 小时结算一次，费率恒正


def stepping_world() -> un.DensePanel:
    return dense_of(bars(A, PRICES, fundings=SETTLES) + bars(B, [1.0] * N))


def test_base_weight_follows_the_closed_form_and_its_clips():
    def closed(sigma: float) -> float:
        return min(0.15, (0.15 / math.sqrt(365)) / (max(min(sigma, 0.30), 0.01) * math.sqrt(6)))

    for sigma in (0.001, 0.01, 0.05, 0.2, 0.3, 0.9):
        assert bt.base_weight(sigma, RULES) == pytest.approx(closed(sigma), rel=1e-15)
    assert bt.base_weight(0.9, RULES) == pytest.approx(bt.base_weight(0.30, RULES))  # sigma_max 截断
    assert bt.base_weight(0.005, RULES) == 0.15  # 触及单币上限
    assert math.isnan(bt.base_weight(float("nan"), RULES))
    assert bt.base_weight(np.array([0.005, 0.5, float("nan")]), RULES).tolist()[:2] == [
        0.15, (0.15 / math.sqrt(365)) / (0.3 * math.sqrt(6)),
    ]
    assert bt.leverage_scale({}, 1.0) == 1.0 and bt.leverage_scale({0: 0.3, 1: -0.2}, 1.0) == 1.0
    assert bt.leverage_scale({0: 0.75, 1: -0.75}, 1.0) == pytest.approx(2 / 3)  # 全部目标等比缩放
    levels = bt.cost_levels(0.0008, (0.0005, 0.0008, 0.001, 0.0015), 0.0003, 0.0008)
    assert list(levels) == ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"]
    assert levels["maker"] == bt.CostSpec(0.0003, 0.0008, "maker") and levels["0.1000%"] == bt.CostSpec(0.001, 0.001)


def test_state_machine_truth_table():
    cases = [  # (当前权重, y_hat, w_base) -> (目标权重, 动作)
        ((0.0, 0.0021, 0.1), (0.1, bt.OPEN)), ((0.0, -0.0021, 0.1), (-0.1, bt.OPEN)),
        ((0.0, 0.0020, 0.1), (0.0, bt.STAY)), ((0.0, -0.0020, 0.1), (0.0, bt.STAY)), ((0.0, 0.0, 0.1), (0.0, bt.STAY)),
        ((0.1, -0.0021, 0.12), (-0.12, bt.REVERSE)), ((0.1, 0.0004, 0.12), (0.1, bt.HOLD)),
        ((0.1, 0.00039, 0.12), (0.0, bt.EXIT)), ((0.1, -0.0004, 0.12), (0.0, bt.EXIT)),
        ((0.1, 0.01, 0.13), (0.1, bt.HOLD)), ((0.1, 0.01, 0.1301), (0.1301, bt.RESIZE)),
        ((0.1, 0.01, 0.0701), (0.1, bt.HOLD)), ((0.1, 0.01, 0.0699), (0.0699, bt.RESIZE)),
        ((-0.1, 0.0021, 0.12), (0.12, bt.REVERSE)), ((-0.1, -0.0004, 0.12), (-0.1, bt.HOLD)),
        ((-0.1, 0.00041, 0.12), (0.0, bt.EXIT)), ((-0.1, -0.00039, 0.12), (0.0, bt.EXIT)),
        ((-0.1, -0.001, 0.0701), (-0.1, bt.HOLD)), ((-0.1, -0.001, 0.0699), (-0.0699, bt.RESIZE)),
    ]
    for (current, y_hat, base), expected in cases:
        assert bt.decide_target(current, y_hat, base, RULES) == expected, (current, y_hat, base)
    assert (RULES.entry_thresh, RULES.exit_thresh, RULES.rebalance_deadband) == (0.0020, 0.0004, 0.03)  # 2 × 0.08% + 4bps / 半边成本 / 死区
    assert RULES.entry_thresh == pytest.approx(2 * 0.0008 + 0.0004) and RULES.exit_thresh == pytest.approx(0.0008 / 2)


def test_open_hold_exit_ledger_matches_a_hand_computation():
    dense = stepping_world()
    preds = predictions(dense, A, [0, 4, 8, 12, 16, 20], [0.01, 0.01, 0.01, 0.0005, 0.0002, 0.0], [0.05] * 6)
    result = bt.run_backtest(dense, {MARCH: [A]}, preds, RULES, COST, start=T0, end=T0 + dt.timedelta(hours=N - 1))
    fee_open, fee_close = WB * 0.0008, QTY * 110.0 * 0.0008
    funding = -QTY * 100.0 * 0.0001 * 2  # 0 点开盘建仓（付 0 点这一笔）、8 点仍持仓（再付一笔）；16 点开盘平仓，不付 16 点这一笔
    expected = 1.0 + 10.0 * QTY + funding - fee_open - fee_close
    assert result.fills["kind"].to_list() == ["open", "exit"] and result.fills["time"].to_list() == [T0, T0 + dt.timedelta(hours=16)]
    assert abs(result.fills["notional"].to_list()[0] - WB) < 1e-15 and abs(result.fills["notional"].to_list()[1] + QTY * 110.0) < 1e-12
    assert abs(result.equity[-1] - expected) < 1e-15 and result.identity_error < 1e-12
    assert abs(result.pnl["sum_funding"] - funding) < 1e-18 and abs(result.pnl["sum_fees"] - fee_open - fee_close) < 1e-18
    first = result.ledger.row(0, named=True)
    assert abs(first["equity"] - (1.0 - fee_open - QTY * 100.0 * 0.0001)) < 1e-16 and (first["n_long"], first["n_short"]) == (1, 0)
    assert (result.counts["n_orders"], result.counts["n_fills"], result.counts["n_decisions"], result.counts["n_open_end"]) == (2, 2, N // 4, 0)
    last = result.ledger.row(N - 1, named=True)
    assert (last["n_long"], last["n_short"], last["gross_notional"], last["unrealized"]) == (0, 0, 0.0, 0.0)
    assert abs(result.equity[N - 1] - result.equity[16]) < 1e-15  # 平仓之后权益不再变化


def test_reverse_ledger_and_funding_signs_match_a_hand_computation():
    dense = stepping_world()
    preds = predictions(dense, A, [0, 4], [0.01, -0.01], [0.05, 0.05])
    result = bt.run_backtest(dense, {MARCH: [A]}, preds, RULES, COST, start=T0, end=T0 + dt.timedelta(hours=24))
    fee_open = WB * 0.0008
    paid = -QTY * 100.0 * 0.0001  # 多头在正费率下付息：0 点这一笔
    equity_dec = 1.0 - fee_open + paid  # 4 点决策时点的权益（价格仍是 100）
    short = -WB * equity_dec / 100.0  # 目标名义 / 成交价
    order = (short - QTY) * 100.0  # 订单名义 = 数量变动 × 成交价
    received = -short * 0.0001 * (100.0 + 110.0 + 110.0)  # 8 点（收盘 100）、16 点与 24 点（收盘 110）：空头收息
    expected = 1.0 - fee_open + paid - abs(order) * 0.0008 + received + short * (110.0 - 100.0)
    assert result.fills["kind"].to_list() == ["open", "reverse"]
    fill = result.fills.row(1, named=True)
    assert fill["time"] == T0 + dt.timedelta(hours=4) and fill["qty_delta"] == short - QTY and abs(fill["weight"] + WB) < 1e-18
    assert abs(fill["notional"] - order) < 1e-16 and abs(result.equity[-1] - expected) < 1e-15 and result.identity_error < 1e-12
    assert result.pnl["sum_funding"] == pytest.approx(paid + received) and result.pnl["sum_funding"] > 0
    assert (result.ledger.row(24, named=True)["n_short"], result.counts["n_open_end"]) == (1, 1)


def test_leverage_cap_scales_every_target_proportionally():
    many = [f"S{k:02d}/USDT:USDT" for k in range(10)]
    dense = dense_of([row for k, symbol in enumerate(many) for row in bars(symbol, [100.0 + k] * N)])
    preds = bt.Predictions(
        hour_idx=np.zeros(10, dtype=np.int64), symbol_idx=np.array([dense.index_of(symbol) for symbol in many], dtype=np.int64),
        y_hat=np.full(10, 0.01), sigma_day=np.full(10, 0.005),
    )
    result = bt.run_backtest(dense, {MARCH: many}, preds, RULES, COST, start=T0, end=T0 + dt.timedelta(hours=5))
    weights = result.fills["weight"].to_numpy()
    row = result.ledger.row(5, named=True)
    assert np.allclose(weights, 0.10) and abs(result.max_target_leverage - 1.0) < 1e-12  # 10 × 0.15 = 1.5 → 等比缩到 1.0
    assert abs(result.fills["notional"].sum() - 1.0) < 1e-12 and result.identity_error < 1e-12
    assert result.counts["n_open_end"] == 10 and (row["n_long"], row["n_short"]) == (10, 0)


def test_stale_position_is_closed_at_the_last_valid_close_with_the_taker_fee():
    dense = dense_of(bars(A, [100.0] * 30 + [None] * (N - 30)) + bars(B, [1.0] * N))  # 第 30 小时起缺线
    preds = predictions(dense, A, [0], [0.01], [0.05])
    maker = bt.CostSpec(0.0003, 0.0008, "maker")
    result = bt.run_backtest(dense, {MARCH: [A]}, preds, RULES, maker, start=T0, end=T0 + dt.timedelta(hours=79))
    stale = result.fills.row(1, named=True)
    assert stale["kind"] == "stale_close" and stale["priced_by"] == "last_close" and stale["price"] == 100.0
    assert stale["time"] == T0 + dt.timedelta(hours=53)  # 最后一根有效 K 线在第 29 小时，连续缺线在第 53 小时满 24
    assert stale["fee_rate"] == 0.0008 and result.fills["fee_rate"].to_list() == [0.0003, 0.0008]  # 常规调仓按档位、强平按 Taker
    assert result.fills["fee"].to_list() == pytest.approx([WB * 0.0003, WB * 0.0008])
    assert abs(result.equity[-1] - (1.0 - WB * 0.0003 - WB * 0.0008)) < 1e-15 and result.identity_error < 1e-12
    assert (result.counts["n_stale_closes"], result.counts["n_open_end"]) == (1, 0)
    assert result.ledger["equity"].to_list()[53:] == pytest.approx([result.equity[-1]] * 27)


def test_missing_bars_defer_the_fill_to_the_first_later_valid_open():
    dense = dense_of(bars(A, [None, None, 120.0] + [120.0] * (N - 3)) + bars(B, [1.0] * N))
    preds = predictions(dense, A, [0], [0.01], [0.05])
    result = bt.run_backtest(dense, {MARCH: [A]}, preds, RULES, COST, start=T0, end=T0 + dt.timedelta(hours=9))
    fill = result.fills.row(0, named=True)
    assert result.fills.height == 1 and fill["time"] == T0 + dt.timedelta(hours=2) and fill["price"] == 120.0
    assert abs(fill["notional"] - WB) < 1e-15 and abs(fill["qty_delta"] - WB / 120.0) < 1e-18  # 仍按原决策的目标名义成交
    assert result.counts["n_deferred"] == 2 and result.identity_error < 1e-12
    assert (result.ledger.row(1, named=True)["n_long"], result.ledger.row(2, named=True)["n_long"]) == (0, 1)


def test_leaving_the_pool_closes_the_position_exactly_once():
    days = 24 * 37  # 3 月 + 6 天：4 月 1 日刷新币池后 A 退池
    dense = un.build_dense(
        pl.DataFrame(bars(A, [100.0] * days) + bars(B, [1.0] * days), schema=PANEL_SCHEMA, orient="row"), T0, T0 + dt.timedelta(hours=days - 1)
    )
    april = un.next_month(T0)
    preds = predictions(dense, A, [0], [0.01], [0.05])
    result = bt.run_backtest(dense, {T0: [A], april: [B]}, preds, RULES, COST, start=T0, end=T0 + dt.timedelta(hours=days - 1))
    exit_ = result.fills.row(1, named=True)
    assert exit_["kind"] == "exit_pool" and exit_["time"] == april and exit_["symbol"] == A
    assert abs(result.equity[-1] - (1.0 - 2 * WB * 0.0008)) < 1e-15 and result.identity_error < 1e-12
    assert (result.counts["n_exit_pool"], result.counts["n_orders"], result.counts["n_fills"], result.counts["n_open_end"]) == (1, 2, 2, 0)
    assert result.symbols.height == 1 and result.symbols.row(0, named=True)["unrealized_end"] == 0.0
    after = result.ledger.filter(pl.col("timestamp") >= april)
    assert after.height == 24 * 6 and (after["n_long"] == 0).all() and (after["gross_notional"] == 0.0).all()


@pytest.mark.parametrize("price", (0.0137, 0.7, 3.14159, 97.13, 12345.678))
def test_a_full_close_leaves_exactly_zero_quantity_at_any_price(price: float):
    """回归：旧实现用「数量 += 订单名义 / 价格」平仓，约 9% 的 (价格, 数量) 组合会留下 1e-19 量级的浮点残渣，
    已平仓且退池的合约因此被一直记成持仓、每个决策点重发一道退池指令。"""
    days = 24 * 37
    rows = bars(A, [price] * days) + bars(B, [1.0] * days)
    dense = un.build_dense(pl.DataFrame(rows, schema=PANEL_SCHEMA, orient="row"), T0, T0 + dt.timedelta(hours=days - 1))
    weight = 0.07
    sigma = (0.15 / math.sqrt(365)) / (weight * math.sqrt(6))  # 让 w_base = 0.07
    assert abs(bt.base_weight(sigma, RULES) - weight) < 1e-12
    april = un.next_month(T0)
    result = bt.run_backtest(dense, {T0: [A], april: [B]}, predictions(dense, A, [0], [0.01], [sigma]), RULES, COST, start=T0,
                             end=T0 + dt.timedelta(hours=days - 1))
    opened, closed = result.fills["qty_delta"].to_list()
    assert result.fills["kind"].to_list() == ["open", "exit_pool"] and opened > 0
    assert opened + closed == 0.0 and closed == -opened  # 全平后数量精确归零
    assert (result.counts["n_exit_pool"], result.counts["n_orders"], result.counts["n_open_end"]) == (1, 2, 0)
    after = result.ledger.filter(pl.col("timestamp") >= april)
    assert (after["n_long"] == 0).all() and (after["gross_notional"] == 0.0).all() and (after["unrealized"] == 0.0).all()


def test_the_retired_delta_formulation_really_left_residue_on_this_grid():
    prone = [(p, q) for p in (0.0137, 0.7, 3.14159, 97.13, 12345.678) for k in range(1, 200) for q in (0.07 / p * (1 + 1e-3 * k),)
             if (0.0 - q * p) / p != -q]
    assert len(prone) >= 30  # 上一个回归测试覆盖的网格上，旧公式确实会留下残渣


def test_deadband_holds_without_orders_and_resizes_only_beyond_it():
    for y_next, sigma_next, resized in ((0.01, 0.0303, True), (0.01, 0.05, False), (0.0005, 0.05, False)):
        dense = dense_of(bars(A, [100.0] * N) + bars(B, [1.0] * N))
        preds = predictions(dense, A, [0, 4], [0.01, y_next], [0.05, sigma_next])
        result = bt.run_backtest(dense, {MARCH: [A]}, preds, RULES, COST, start=T0, end=T0 + dt.timedelta(hours=8))
        assert (result.fills.height == 2) == resized, (y_next, sigma_next, result.fills.height)
        assert result.counts["n_orders"] == result.fills.height and result.identity_error < 1e-12
        if resized:
            assert result.fills["kind"].to_list() == ["open", "resize"] and result.fills["weight"].to_list()[1] > 0.09


# ======================================================================================
# 6. 冒烟、窗口标注与入口脚本
# ======================================================================================
HEAVY = {"ridge": "sklearn", "lgbm": "lightgbm", "catboost": "catboost", "tcn": "torch"}


def redirected(name: str, root: Path, *, seeds: list[int] | None = None) -> dict[str, Any]:
    """把输出目录指到临时目录；给出 ``seeds`` 时用它替换配置里的固定 3 个种子（只为缩短冒烟耗时）。"""
    cfg = load_config(AI_DIR / name)
    run = {**cfg["run"], "output_dir": str(root / "outputs"), "reports_dir": str(root / "reports")}
    cfg["run"] = {**run, "seeds": seeds} if seeds else run
    return cfg


def quiet() -> Any:
    console = rp.make_console()
    console.quiet = True
    return console


def assert_ledger_invariants(run: dict[str, Any]) -> None:
    """一条种子的 5 档成本 + 6 相位重放：账本恒等式闭合、持仓数不超过币池上限、指令与成本档无关。"""
    for key in ("n_orders", "n_fills", "n_exit_pool", "n_open_end"):
        assert len({level["counts"][key] for level in run["levels"].values()}) == 1, key
    for block in [*run["levels"].values(), *run["phases"].values()]:
        assert block["identity_error"] < 1e-12
        assert block["counts"]["n_open_end"] <= 20 and block["counts"]["n_exit_pool"] >= 0
        assert block["max_target_leverage"] <= RULES.max_gross_leverage + 1e-12


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """B1 岭回归的三种子冒烟：写文件、不写 reports/。"""
    root = tmp_path_factory.mktemp("smoke")
    summary = ai.run_indep_ai(redirected(AI_CONFIGS[0], root), smoke=True, console=quiet())
    return SimpleNamespace(summary=summary, root=root)


@pytest.mark.slow
def test_smoke_writes_only_outputs_with_closed_ledgers(smoke: SimpleNamespace):
    summary, root = smoke.summary, smoke.root
    assert summary["smoke"] is True and summary["run_id"] == "smoke_ridge" and summary["seeds"] == [42, 1024, 2026]
    out = root / "outputs" / "smoke_ridge"
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert_tables_well_formed(markdown)
    assert "历史研究对照窗" not in markdown.split("\n## ")[0]  # 冒烟不标
    assert not (root / "reports").exists()  # 冒烟不写 reports/
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["run_id"] == "smoke_ridge"
    assert (out / "config_snapshot.yaml").exists() and (out / "ledger_base_seed42.csv").exists()
    assert sorted(path.name for path in out.glob("predictions_seed*.parquet")) == [
        "predictions_seed1024.parquet", "predictions_seed2026.parquet", "predictions_seed42.parquet",
    ]
    assert not list(out.glob("*.pt"))  # 表格模型不落权重
    for run in summary["runs"].values():
        assert_ledger_invariants(run)
    base = summary["cost"]["base_tag"]
    sharpes = {seed: run["levels"][base]["metrics"]["sharpe"] for seed, run in summary["runs"].items()}
    assert len(set(sharpes.values())) == 1 and summary["median_seed"] == 1024  # 岭回归是解析解：三个种子逐位相同
    aggregate = summary["aggregate"]["levels"][base]["metrics"]["sharpe"]
    assert aggregate["min"] == aggregate["max"] == aggregate["median"] == sharpes["42"]


@pytest.mark.parametrize("name", AI_CONFIGS[1:])
@pytest.mark.slow
def test_the_other_five_models_smoke_run_end_to_end(name: str, tmp_path: Path):
    pytest.importorskip(HEAVY[load_config(AI_DIR / name)["model"]["kind"]])
    kind = load_config(AI_DIR / name)["model"]["kind"]
    summary = ai.run_indep_ai(redirected(name, tmp_path, seeds=[42]), smoke=True, run_id=f"smoke_{Path(name).stem}", console=quiet())
    assert summary["seeds"] == [42] and summary["model"]["kind"] == kind
    out = tmp_path / "outputs" / summary["run_id"]
    assert_tables_well_formed((out / "summary.md").read_text(encoding="utf-8"))
    assert not (tmp_path / "reports").exists()
    weights = sorted(path.name for path in out.glob("*.pt"))
    assert weights == (["weights_seed42_fold00.pt", "weights_seed42_fold01.pt"] if kind == "tcn" else [])
    for run in summary["runs"].values():
        assert_ledger_invariants(run)
        assert len(run["training"]["folds"]) == 2 and (run["training"]["folds"][0]["best_epoch"] is None) == (kind == "ridge")


@pytest.mark.slow
def test_formal_summary_header_names_the_research_window_right_after_the_window_line(smoke: SimpleNamespace):
    formal = ai.load_params(load_config(AI_DIR / AI_CONFIGS[0]))
    assert "窗口性质" not in rp.summary_markdown(smoke.summary)  # 合成行情的冒烟：不标
    copied = copy.deepcopy(smoke.summary)
    copied.update(run_id="p9_ai_b1_ridge", smoke=False)
    copied["window"].update(oos_start=formal.folds.oos_start.isoformat(), oos_end=formal.folds.oos_end.isoformat())
    lines = rp.summary_markdown(copied).splitlines()
    where = next(i for i, line in enumerate(lines) if line.startswith("- 面板读取："))
    assert lines[where + 1] == f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}" and "历史研究对照窗" in lines[where + 1]
    assert "窗口性质" not in "\n".join(lines[where + 2 :])  # 只出现一次
    copied["run_id"] = "p7_ai_b1_ridge"
    assert "窗口性质" not in rp.summary_markdown(copied)  # 更早阶段的运行不标
    copied["run_id"] = "p9_ai_b1_ridge"
    copied["window"].update(oos_start="2026-12-01T00:00:00+00:00")
    assert "窗口性质" not in rp.summary_markdown(copied)  # 完全落在对照窗之后的窗口不标


def _section(summary: dict[str, Any], prefix: str) -> rp.Section:
    return next(section for section in rp.summary_sections(summary) if section.title.startswith(prefix))


@pytest.mark.slow
def test_report_captions_separate_the_median_seed_column_from_the_cross_seed_median(smoke: SimpleNamespace):
    """第 2 列是中位种子自己的取值，第 3 列是 3 个种子各自指标的中位数 [min, max]；旧标题「中位种子 [min, max]」会把第 3 列读成中位种子的区间。"""
    summary, runs = smoke.summary, smoke.summary["runs"]
    seed, base = summary["median_seed"], summary["cost"]["base_tag"]
    markdown = rp.summary_markdown(summary)
    assert "中位种子 [min, max]" not in markdown and "种子区间 [min, max]" not in markdown
    main = _section(summary, "样本外表现（")
    assert f"第 2 列是中位种子 {seed} 自己的取值，第 3 列是 3 个种子的中位数与 [min, max]" in main.title
    assert main.header == ("指标", f"中位种子 {seed}", "3 种子中位数 [min, max]")
    for prefix in ("成本压力测试（", "6 相位日频敏感性（", "分年度净值倍数（"):
        section = _section(summary, prefix)
        assert "每格：3 种子中位数 [min, max]" in section.title + section.note, prefix
    for prefix in ("预测诊断（", "单币集中度与冲击日（"):
        assert "第 2 列是中位种子，第 3 列是 3 种子中位数 [min, max]" in _section(summary, prefix).title, prefix
    spread = copy.deepcopy(summary)  # 三个种子的净夏普各不相同：第 2 列必须等于中位种子自己的值，而不是跨种子的中位数
    for that, value in zip(summary["seeds"], (1.0, 3.0, 2.0), strict=True):
        spread["runs"][str(that)]["levels"][base]["metrics"]["sharpe"] = value
    spread["median_seed"] = 2026
    spread["aggregate"]["levels"][base]["metrics"]["sharpe"] = ai._stats([1.0, 3.0, 2.0], 2)
    assert _section(spread, "样本外表现（").rows[3] == ("净夏普", "2.00", "2.00 [1.00, 3.00]")
    global_ic = runs[str(seed)]["diagnostics"]["global"]
    rows = _section(summary, "预测诊断（").rows
    assert rows[0] == ("4H 截面数（至少 1 个标签与预测都有效的配对）", str(global_ic["n_sections"]), "-")
    assert rows[1] == ("其中 IC 有定义的截面数（截面内有差异）", str(global_ic["rank_ic"]["n_periods"]), "-")
    positive = sum(1 for run in runs.values() if (run["levels"][base]["pnl"].get("net") or 0.0) > 0.0)
    assert _section(summary, "单币集中度与冲击日（").rows[1] == ("净损益为正的种子数（右侧的占比只在这些种子上计算）", f"{positive} / {len(runs)}", "-")
    losing = copy.deepcopy(summary)  # 净损益都不为正：没有占比可报（正式运行里的 N2 就是这种情形）
    for run in losing["runs"].values():
        run["levels"][base]["pnl"]["net"] = -0.5
        for k in (1, 3):
            run["levels"][base]["concentration"][f"top{k}"]["share_of_net"] = None
    losing["aggregate"]["levels"][base]["concentration"].update(top1_share_of_net=None, top3_share_of_net=None)
    rows = _section(losing, "单币集中度与冲击日（").rows
    assert rows[1][1] == "0 / 3" and [row[2] for row in rows[2:4]] == ["-", "-"]
    assert "发出指令包含两类最终没有成交的指令" in _section(summary, "账本核对与执行统计（").note
    assert "样本数 = 标签与预测都有效的测试币种窗口数" in _section(summary, "逐折诊断（").note


@pytest.mark.slow
def test_sample_inventory_smoke_writes_only_outputs_and_the_formal_header_is_noted(tmp_path: Path):
    result = ai.run_sample_inventory(redirected(AI_CONFIGS[0], tmp_path), smoke=True, console=quiet())
    assert result["summary"]["smoke"] is True and result["summary"]["run_id"] == ai.INVENTORY_RUN_ID == "phase9_sample_inventory"
    assert (tmp_path / "outputs" / "smoke_phase9_sample_inventory" / "sample_inventory.json").exists()
    assert not (tmp_path / "reports").exists()  # 冒烟不写 reports/
    params = ai.smoke_params(ai.load_params(load_config(AI_DIR / AI_CONFIGS[0])))  # 冒烟日历只有 2 折
    markdown = rp.inventory_markdown(result["inventory"], summary=result["summary"], folds=ds.build_folds(params.folds), top_n=params.universe.top_n)
    assert_tables_well_formed(markdown)
    assert "「4H 截面数」是该分区内至少有 1 个可用币种窗口的决策时点数" in markdown  # 截面数与时点数是两个口径，各自写明
    assert "「4H 时点数」是分区日历上的全部决策时点" in markdown
    assert rp.research_window_note(result["summary"]) is None
    formal = {**result["summary"], "smoke": False, "window": {**result["summary"]["window"], "oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00"}}
    assert rp.research_window_note(formal) == rp.RESEARCH_WINDOW_NOTE  # run_id 是 phase9_*，同样要标
    folds = ds.build_folds(params.folds)
    lines = rp.inventory_markdown(result["inventory"], summary=formal, folds=folds, top_n=20).splitlines()
    where = next(i for i, line in enumerate(lines) if line.startswith("- 面板读取："))
    assert lines[where + 1] == f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}"
    assert_tables_well_formed("\n".join(lines))
    assert_tables_well_formed(rp.inventory_markdown(result["inventory"], summary=result["summary"], folds=folds, top_n=20))


# ======================================================================================
# 7. 横向对比：2×2 交互项、区块重采样、预登记裁决与入口脚本
# ======================================================================================
FORMAL = ai.load_params(load_config(AI_DIR / AI_CONFIGS[0]))
DATES = [(dt.date(2023, 12, 1) + dt.timedelta(days=k)).isoformat() for k in range(1096)]
T3_RETURNS = np.array([-0.0035 if day.startswith("2024-04") else 0.0005 for day in DATES])  # 2024-04 是最差月份与回撤区间
T3_NAV = np.cumprod(1.0 + T3_RETURNS)
RULE_SHARPE = {"T2": 0.90, "T2_PSVOL": 1.10, "T3_ASVOL": 1.20, "T3": 1.30}
AI_SHARPE = {"B1": (0.40, 0.40, 0.40), "B2": (0.55, 0.60, 0.65), "B3": (0.50, 0.55, 0.60),
             "N1": (0.40, 0.45, 0.50), "N2": (0.65, 0.70, 0.75), "N3": (0.45, 0.50, 0.55)}  # 每组模型三个种子的基准档净夏普
AI_EPOCHS = {"N1": (3, 4, 5), "N2": (2, 6, 4), "N3": (1, 1, 1)}  # 每个种子三折的最佳训练轮；N3 全部第 1 轮即最优
TAGS = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
COST_OF = {"0.0500%": 0.0005, "0.0800%": 0.0008, "0.1000%": 0.001, "0.1500%": 0.0015}
LEVEL_FACTOR = dict(zip(TAGS, (1.1, 1.0, 0.9, 0.7, 1.15), strict=True))
METRIC_VALUES = {"n_days": 1096.0, "total_return": 0.10, "ann_return": 0.10, "ann_vol": 0.10, "sortino": 1.0, "max_drawdown": -0.10,
                 "max_drawdown_hourly": -0.12, "calmar": 1.0, "win_rate": 0.5, "worst_month": -0.05, "worst_quarter": -0.08,
                 "realized_btc_beta": 0.0, "btc_daily_return_correlation": 0.0}
GROUPS = {
    "pnl": {"sum_price_pnl": 0.12, "sum_funding": -0.01, "sum_fees": 0.03, "unrealized_end": 0.0, "net": 0.08},
    "turnover": {"monthly_one_way_turnover": 0.4, "daily_one_way_turnover": 0.013, "one_way_traded_multiple": 14.0},
    "concentration": {"top1_share_of_net": 0.2, "top3_share_of_net": 0.5},
    "shock": {"leave_sharpe": 0.3, "leave_best_days_sharpe": 0.35, "n_shocks": 3.0},
}


def _stats(median: float) -> dict[str, float]:
    return {"median": median, "min": median, "max": median, "median_seed": median}


def _agg(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"median": ordered[1], "min": ordered[0], "max": ordered[-1], "median_seed": ordered[1]}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_rule(root: Path, run: cp.RuleRun, nav: np.ndarray) -> None:
    def block(sharpe: float) -> dict[str, Any]:
        return {**{key: value for key, value in METRIC_VALUES.items() if key != "n_days"}, "n_days": 1096, "total_return": float(nav[-1] - 1.0),
                "sharpe": sharpe, "ann_return": 0.10 * sharpe}

    sharpe = RULE_SHARPE[run.code]
    summary: dict[str, Any] = {
        "run_id": run.run_id, "run_name": run.run_id, "smoke": False, "config_line": "fixture",
        "window": {"oos_start": FORMAL.folds.oos_start.isoformat(), "oos_end": FORMAL.folds.oos_end.isoformat(), "n_days": 1096, "n_months": 36},
        "metrics": block(sharpe),
        "stress": [{**block(sharpe * factor), "cost_one_way": COST_OF[tag], "tag": "stress"} for tag, factor in LEVEL_FACTOR.items() if tag != "maker"],
        "maker_stress": {**block(sharpe * LEVEL_FACTOR["maker"]), "cost_one_way": 0.0003, "tag": "maker"},
        "pillars": {"total_pnl": 0.6, "cta_pnl": 0.3, "carry_pnl": 0.1, "oi_pnl": 0.2, "cta_share_of_pnl": 0.5, "carry_share_of_pnl": 0.1 / 0.6, "oi_share_of_pnl": 0.2 / 0.6},
        "yearly": [{"period": period, "n_days": size, "nav": 1.1} for period, size in zip(cp.PERIODS, (31, 366, 365, 334), strict=True)],
    }
    if run.vol_source == "pillar":  # account 模式的两场（T2、T3_ASVOL）入库汇总里没有 vol_parity 段：该诊断只在 pillar 模式下落盘
        summary["vol_parity"] = {"s_vol_source": run.vol_source, "cta": {"vol_contribution": 0.6}, "carry": {"vol_contribution": 0.0}, "oi": {"vol_contribution": 0.4}}
    _write_json(root / cp.RULE_DIR / run.run_id / "summary.json", summary)
    config: dict[str, Any] = {"run": {"name": run.run_id}, "cta": {"sizing": {"vol_target_ann": 0.18 if run.params == "T2" else 0.10}}}
    if run.code != "T2":
        config["portfolio"] = {"s_vol_source": run.vol_source}
    (root / cp.RULE_DIR / run.run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"note": "fixture", "config": config}), encoding="utf-8")
    text = "date,portfolio_0.0008\n" + "".join(f"{day},{float(value)!r}\n" for day, value in zip(DATES, nav, strict=True))
    (root / cp.DETAILS_DIR / run.run_id).mkdir(parents=True)
    (root / cp.DETAILS_DIR / run.run_id / "daily_nav.csv").write_text(text, encoding="utf-8")


def _write_ai(root: Path, code: str, run_id: str, rng: np.random.Generator) -> None:
    def level(sharpe: float) -> dict[str, Any]:  # 单个种子的一档：指标都是数值本身（中位 / 区间只在 aggregate 里）
        return {"metrics": {**METRIC_VALUES, "sharpe": sharpe}, **{group: dict(values) for group, values in GROUPS.items()}}

    runs = {}
    for seed, target in zip((42, 1024, 2026), AI_SHARPE[code], strict=True):
        raw = 0.3 * T3_RETURNS + rng.normal(0.0, 0.004, len(DATES))
        returns = (raw - raw.mean()) / raw.std(ddof=1) + target / math.sqrt(365.0)  # 净夏普恰为 target
        levels = {tag: level(target * factor) for tag, factor in LEVEL_FACTOR.items()}
        levels["0.0800%"].update(daily_dates=DATES, daily_returns=returns.tolist())
        epochs = AI_EPOCHS.get(code, (None, None, None))
        folds = [{"fold": k, "best_epoch": epoch, "n_epochs": None if epoch is None else max(epoch, 3), "val_loss": None if epoch is None else 0.01 / epoch,
                  "seconds": 1.5, "peak_gpu_mb": 900.0 if epochs[0] is not None else None, "peak_rss_mb": 500.0} for k, epoch in enumerate(epochs)]
        runs[str(seed)] = {
            "levels": levels, "training": {"folds": folds}, "diagnostics": {"global": {}, "folds": []},
            "phases": {hour: {"metrics": {"sharpe": target * float(rng.uniform(0.6, 1.4))}} for hour in ("0", "4", "8", "12", "16", "20")},
        }

    def aggregate(tag: str) -> dict[str, Any]:
        blocks = [runs[seed]["levels"][tag] for seed in runs]
        groups = {group: {key: _agg([block[group][key] for block in blocks]) for key in values} for group, values in GROUPS.items()}
        return {"metrics": {key: _agg([block["metrics"][key] for block in blocks]) for key in blocks[0]["metrics"]}, **groups}

    params = load_config(AI_DIR / f"{run_id}.yaml")["model"]["params"]
    summary = {
        "run_id": run_id, "run_name": run_id, "smoke": False, "created_at": "2026-12-13T00:00:00+00:00", "seeds": [42, 1024, 2026], "median_seed": 1024,
        "window": {"oos_start": FORMAL.folds.oos_start.isoformat(), "oos_end": FORMAL.folds.oos_end.isoformat(), "n_days": 1096},
        "cost": {"order": list(TAGS), "base_tag": "0.0800%"}, "phase_order": ["0", "4", "8", "12", "16", "20"],
        "model": {"kind": "ridge", "label": code, "detail": "fixture", "n_params": params.get("channels") and 32 * params["channels"] ** 2 + 39 * params["channels"] + 1},
        "aggregate": {
            "levels": {tag: aggregate(tag) for tag in TAGS},
            "phases": {hour: {"metrics": {"sharpe": _agg([runs[seed]["phases"][hour]["metrics"]["sharpe"] for seed in runs])}}
                       for hour in ("0", "4", "8", "12", "16", "20")},
            "diagnostics": {key: _agg([0.01, 0.02, 0.03]) for key in ("mean_rank_ic", "icir", "ic_t_stat", "rmse")},
            "yearly": [{"period": period, "n_days": size, "nav": _stats(1.1)} for period, size in zip(cp.PERIODS, (31, 366, 365, 334), strict=True)],
        },
        "runs": runs,
    }
    _write_json(root / cp.AI_DIR / run_id / "summary.json", summary)


@pytest.fixture()
def landed(tmp_path: Path) -> Path:
    """一个「全部实验都已入库」的临时仓库：四场纯规则 + 六组 AI 的汇总、配置快照与本地逐日净值（数值是构造的）。"""
    rng = np.random.default_rng(3)
    for run in cp.RULE_RUNS:
        _write_rule(tmp_path, run, T3_NAV if run.code == "T3" else T3_NAV**0.8)
    for code, run_id in cp.AI_RUNS:
        _write_ai(tmp_path, code, run_id, rng)
    return tmp_path


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_rule_comparison_factors_the_2x2_and_its_interaction(landed: Path, tmp_path: Path):
    reports = cp.build_comparison(landed, gate_1="passed", gate_1_note="999 passed")
    data = reports["rule"]["data"]
    quad, runs = data["quad"], data["runs"]
    assert quad["row_diff"]["account"]["sharpe"] == pytest.approx(0.30)  # T3_ASVOL − T2
    assert quad["row_diff"]["pillar"]["sharpe"] == pytest.approx(0.20)  # T3 − T2_PSVOL
    assert quad["col_diff"]["T2"]["sharpe"] == pytest.approx(0.20)  # T2_PSVOL − T2
    assert quad["col_diff"]["T3"]["sharpe"] == pytest.approx(0.10)  # T3 − T3_ASVOL
    assert quad["interaction"]["sharpe"] == pytest.approx((1.30 - 1.20) - (1.10 - 0.90))
    assert quad["interaction"]["sharpe"] == pytest.approx(quad["row_diff"]["pillar"]["sharpe"] - quad["row_diff"]["account"]["sharpe"])
    assert quad["main_vol_source"]["sharpe"] == pytest.approx(0.15) and quad["main_params"]["sharpe"] == pytest.approx(0.25)
    assert runs["T3"]["worst_month"]["month"] == "2024-04" and runs["T3"]["worst_month"]["return"] == pytest.approx((1 - 0.0035) ** 30 - 1, abs=1e-12)
    assert runs["T2"]["daily_source"] == "outputs/p6_port_t2_tri_pillar_o2/daily_nav.csv"
    assert runs["T2"]["pillars"]["cta"]["risk_contribution"] is None and runs["T3_ASVOL"]["pillars"]["oi"]["risk_contribution"] is None
    assert runs["T3"]["pillars"]["oi"]["risk_contribution"] == 0.4  # 风险贡献段只在 pillar 模式的两场里
    assert (runs["T3_ASVOL"]["vol_source"], runs["T2_PSVOL"]["vol_source"]) == ("account", "pillar")
    assert all(text.startswith("是") for text in data["config_checks"].values()), data["config_checks"]
    diffs = data["config_diffs"]
    assert diffs["波动率来源 · account 行：T2_PSVOL 对 T2"] == {"changed": {}, "only_one_side": ["portfolio.s_vol_source"]}  # 阶段六的配置里还没有这个键
    assert diffs["波动率来源 · pillar 行：T3 对 T3_ASVOL"] == {"changed": {"portfolio.s_vol_source": ["account", "pillar"]}, "only_one_side": []}
    assert diffs["定仓参数组 · T2 列：T3_ASVOL 对 T2"]["changed"] == {"cta.sizing.vol_target_ann": [0.18, 0.10]}
    for part, folder in (("rule", "rule"), ("ai", "ai")):
        assert cp.write_report(reports[part], tmp_path / folder).name == "comparison.md"
        assert json.loads((tmp_path / folder / "comparison.json").read_text(encoding="utf-8"))["gate_1"] == "passed"
    markdown = reports["rule"]["markdown"]
    assert_tables_well_formed(markdown)
    lines = markdown.splitlines()
    assert lines[2] == f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}"
    assert lines[3] == "- 样本外窗口：2023-12-01 00:00 ~ 2026-11-30 23:00 UTC（1096 天，36 个自然月；四场相同）"
    assert "- Gate 1（工程与因果硬门槛）：通过（passed；999 passed）" in lines
    assert "`T3_ASVOL`：1.20 / 12.00% / -10.00%" in markdown  # 净夏普 / 净年化 / 日线最大回撤
    assert "Δ夏普 -0.10 / Δ年化 -1.00% / Δ日线MDD 0.00% / Δ小时MDD 0.00%" in markdown  # 交互项
    assert f"2024-04（{rp.pct(runs['T3']['worst_month']['return'])}）" in markdown  # 最差自然月
    assert "| `T2` | - | - | - | 50.00% | 16.67% | 33.33% | 30.00% | 10.00% | 20.00% |" in markdown  # 风险贡献记 -、损益占比与净损益
    assert "| `T3_ASVOL` | - | - | - | 50.00% | 16.67% | 33.33% | 30.00% | 10.00% | 20.00% |" in markdown  # account 模式没有这一段，同样记 -
    assert "`account` 模式的两场（`T2`、`T3_ASVOL`）入库汇总里没有这一段" in markdown
    assert "只在一侧写明的键" in markdown and "`cta.sizing.vol_target_ann`：0.18 → 0.1" in markdown


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_ai_comparison_bootstraps_correlates_and_rules_as_registered(landed: Path):
    reports = cp.build_comparison(landed)
    data, markdown = reports["ai"]["data"], reports["ai"]["markdown"]
    assert data["codes"] == ["B1", "B2", "B3", "N1", "N2", "N3"] and data["names"] == [*data["codes"], "T3"] and data["n_days"] == 1096
    assert data["gate_1"] == "unknown" and data["t3_daily_source"] == "outputs/p7_port_t3_rp_base/daily_nav.csv"
    assert data["models"]["N3"]["n_params"] == 298657 and data["models"]["B1"]["n_params"] is None
    boot = data["bootstrap"]
    assert (boot["block_days"], boot["n_boot"], boot["seed"], boot["confidence"]) == (10, 1000, 42, 0.9)
    assert len(boot["diffs"]) == 21 and len(boot["levels"]) == 7
    for item in boot["diffs"].values():
        assert item["ci_low"] <= item["ci_high"]
        assert item["excludes_zero"] == (item["ci_low"] > 0 or item["ci_high"] < 0)
        assert item["point"] == pytest.approx(boot["levels"][item["left"]]["point"] - boot["levels"][item["right"]]["point"])
    assert boot["levels"]["N2"]["point"] == pytest.approx(0.70) and boot["levels"]["T3"]["point"] == pytest.approx(bt.sharpe_of(T3_RETURNS))
    corr = data["correlation"]
    assert all(corr[name][name] is None for name in corr) and all(corr[a][b] == corr[b][a] for a in corr for b in corr)
    assert data["seed_correlation"]["N2"]["min"] <= data["seed_correlation"]["N2"]["max"] <= 1.0
    context = data["t3_context"]
    assert context["t3_worst_month"] == "2024-04" and context["t3_drawdown"]["peak_date"] == "2024-03-31"
    assert context["t3_drawdown"]["trough_date"] == "2024-04-30"
    losing = context["intervals"]["T3 亏损日（日收益 < 0）"]
    assert losing["n_days"] == 30 and losing["series"]["T3"]["mean_return"] == pytest.approx(-0.0035) and losing["series"]["T3"]["positive_share"] == 0.0
    episode = context["intervals"]["T3 最大回撤区间 2024-03-31 → 2024-04-30"]
    assert episode["n_days"] == 30 and episode["series"]["T3"]["cum_return"] == pytest.approx(context["t3_drawdown"]["depth"])
    assert context["intervals"]["2024 Q2（2024-04-01 ~ 2024-06-30）"]["n_days"] == 91
    verdicts = data["verdicts"]
    assert verdicts["valid_baseline"]["passed"] is True
    assert {code for code, item in verdicts["valid_baseline"]["models"].items() if item["passed"]} == {"B2", "B3", "N2", "N3"}
    expansion = verdicts["n2_expansion"]
    assert expansion["best_table_baseline"] == "B2" and expansion["passed"] is True
    assert expansion["pairs"]["N1"]["base_gain"] == pytest.approx(0.25) and expansion["pairs"]["N1"]["stress_gain"] == pytest.approx(0.225)
    assert expansion["pairs"]["N1"]["same_direction_seeds"] == 3 and expansion["pairs"]["B2"]["base_gain"] == pytest.approx(0.10)
    capacity = verdicts["capacity_overfit"]
    assert capacity["signal"] is True and capacity["pairs"]["N3 对 N2"]["n_first_epoch_best"] == 9 and capacity["pairs"]["N2 对 N1"]["signal"] is False
    assert verdicts["next_step"]["priority"] == "AI 4"
    assert_tables_well_formed(markdown)
    lines = markdown.splitlines()
    assert lines[2] == f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}" and "- Gate 1（工程与因果硬门槛）：未知（unknown）" in lines
    assert "**总体：成立**" in markdown and "**总体：支持**" in markdown and "**总体：触发**" in markdown
    assert "| **AI 4** |" in markdown and "| 298657 |" in markdown


def test_block_bootstrap_and_correlation_are_reproducible_and_match_numpy():
    rng = np.random.default_rng(0)
    returns = {name: rng.normal(0.0005 * (k + 1), 0.01, 400) for k, name in enumerate("ABC")}
    first, again = cp.block_bootstrap(returns), cp.block_bootstrap(returns)
    assert first == again and set(first["diffs"]) == {"A|B", "A|C", "B|C"}
    for name, values in returns.items():
        assert first["levels"][name]["point"] == bt.sharpe_of(values)
        assert first["levels"][name]["ci_low"] < first["levels"][name]["ci_high"]
    moved = cp.block_bootstrap({**returns, "C": returns["A"] + 0.001})
    assert moved["levels"]["A"] == first["levels"]["A"] and moved["diffs"]["A|B"] == first["diffs"]["A|B"]  # 所有序列共用同一组区块
    matrix = cp.correlation_matrix(returns)
    assert matrix["A"]["A"] is None and matrix["A"]["B"] == pytest.approx(np.corrcoef(returns["A"], returns["B"])[0, 1])
    assert matrix["A"]["B"] == matrix["B"]["A"]
    with pytest.raises(ValueError, match="长度"):
        cp.block_bootstrap({"A": returns["A"], "B": returns["B"][:100]})
    dates = [f"2024-01-{day:02d}" for day in range(1, 31)]
    aligned, series = cp.align_series({"a": (dates, list(range(30))), "b": (dates[10:], list(range(20)))})
    assert aligned == dates[10:] and series["a"].tolist() == list(range(10, 30)) and series["b"].tolist() == list(range(20))


def _model(base: float, stress: float, drawdown: float, seeds: list[float]) -> dict[str, Any]:
    levels = {tag: {"metrics": {"sharpe": {"median": value}, "max_drawdown": {"median": drawdown}}} for tag, value in ((cp.BASE_TAG, base), (cp.STRESS_TAG, stress))}
    return {"seeds": ["42", "1024", "2026"], "levels": levels,
            "seed_levels": {seed: {tag: {"sharpe": value} for tag in (cp.BASE_TAG, cp.STRESS_TAG)}
                            for seed, value in zip(("42", "1024", "2026"), seeds, strict=True)}}


def test_valid_baseline_verdict_sits_on_the_locked_thresholds():
    on_the_line = cp.verdict_valid_baseline(_model(0.50, 0.01, -0.25, [0.1, 0.2, -0.3]))
    assert on_the_line["passed"] is True and all(on_the_line["checks"].values())  # 恰好 0.50、恰好 2/3 种子为正、日线 MDD 恰好 -25%
    assert cp.verdict_valid_baseline(_model(0.4999, 0.5, -0.10, [1.0, 1.0, 1.0]))["passed"] is False  # 基准档中位净夏普差一点
    assert cp.verdict_valid_baseline(_model(0.60, 0.0, -0.10, [1.0, 1.0, 1.0]))["passed"] is False  # 0.10% 档中位净夏普须为正
    assert cp.verdict_valid_baseline(_model(0.60, 0.2, -0.2501, [1.0, 1.0, 1.0]))["passed"] is False  # 0.10% 档日线 MDD 不得深于 25%
    assert cp.verdict_valid_baseline(_model(0.60, 0.2, -0.10, [0.1, -0.1, -0.2]))["passed"] is False  # 只有 1/3 种子为正
    assert (cp.VALID_SHARPE_FLOOR, cp.VALID_MDD_CEILING) == (0.50, 0.25)


def test_next_step_only_paraphrases_the_three_registered_rules():
    baseline = {"valid_baseline": {"passed": True}, "n2_expansion": {"passed": False}, "capacity_overfit": {"signal": False}}
    assert cp.next_step(baseline)["priority"] == "研发团队裁定"
    assert cp.next_step({**baseline, "n2_expansion": {"passed": True}})["priority"] == "AI 3 / AI 4"
    assert cp.next_step({**baseline, "capacity_overfit": {"signal": True}})["priority"] == "AI 4"  # 容量过拟合信号优先于扩容支持
    assert cp.next_step({**baseline, "valid_baseline": {"passed": False}})["priority"] == "以纯规则分支为准"


def test_expansion_and_capacity_verdicts_need_every_clause(landed: Path):
    models = {code: cp.load_ai_run(code, run_id, landed) for code, run_id in cp.AI_RUNS}
    pairs = cp.verdict_capacity(models)["pairs"]
    assert pairs["N3 对 N2"]["more_than_half"] is True and pairs["N3 对 N2"]["sharpe_worse_than_smaller"] is True
    assert pairs["N2 对 N1"]["more_than_half"] is False and pairs["N2 对 N1"]["sharpe_worse_than_smaller"] is False
    for seed in models["N3"]["training"]:
        for fold in models["N3"]["training"][seed]:
            fold["best_epoch"] += 5
    assert cp.verdict_capacity(models)["signal"] is False  # 没有折在第 1 轮即最优：夏普更差也不算信号
    for fold in models["N3"]["training"]["42"]:
        fold["best_epoch"] = 1
    assert cp.verdict_capacity(models)["pairs"]["N3 对 N2"]["more_than_half"] is False  # 3 / 9：未过半
    models = {code: cp.load_ai_run(code, run_id, landed) for code, run_id in cp.AI_RUNS}
    models["N2"]["levels"][cp.BASE_TAG]["metrics"]["sharpe"]["median"] = 0.40
    assert cp.verdict_capacity(models)["pairs"]["N3 对 N2"]["signal"] is False  # N3 并不劣于 N2：单独的「第 1 轮即最优」不算信号
    models = {code: cp.load_ai_run(code, run_id, landed) for code, run_id in cp.AI_RUNS}
    models["B2"]["levels"][cp.BASE_TAG]["metrics"]["sharpe"]["median"] = 0.80
    expansion = cp.verdict_n2_expansion(models)
    assert expansion["best_table_baseline"] == "B2" and expansion["pairs"]["N1"]["passed"] is True
    assert expansion["pairs"]["B2"]["base_gain"] == pytest.approx(-0.10) and expansion["passed"] is False


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_comparison_refuses_missing_smoke_or_inconsistent_inputs(landed: Path, tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        cp.build_comparison(tmp_path / "empty")
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_comparison(landed, gate_1="maybe")

    def broken(name: str, relative: str = "", change=None) -> Path:
        target = tmp_path / name
        shutil.copytree(landed, target)
        if change is not None:
            path = target / relative
            payload = json.loads(path.read_text(encoding="utf-8"))
            change(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")
        return target

    ai = f"{cp.AI_DIR}/p9_ai_{{}}/summary.json"
    with pytest.raises(ValueError, match="冒烟"):
        cp.build_comparison(broken("smoke", ai.format("b1_ridge"), lambda s: s.update(smoke=True)))
    with pytest.raises(ValueError, match="样本外窗口"):
        cp.build_comparison(broken("window", ai.format("n3_tcn300k"), lambda s: s["window"].update(oos_start="2024-01-01T00:00:00+00:00")))
    with pytest.raises(ValueError, match="种子"):
        cp.build_comparison(broken("seeds", ai.format("b2_lgbm"), lambda s: (s.update(seeds=[42]), s["runs"].pop("1024"), s["runs"].pop("2026"))))
    with pytest.raises(ValueError, match="日收益序列"):
        cp.build_comparison(broken("series", ai.format("b3_catboost"), lambda s: s["runs"]["42"]["levels"]["0.0800%"]["daily_returns"].__setitem__(0, 0.5)))
    mismatch = broken("mismatch")
    nav = mismatch / cp.DETAILS_DIR / "p9_ctrl_t3_acct_svol" / "daily_nav.csv"
    nav.write_text(nav.read_text(encoding="utf-8") + "2026-12-01,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="对不上"):
        cp.build_comparison(mismatch)
    missing = broken("missing")
    (missing / cp.DETAILS_DIR / "p7_port_t3_rp_base" / "daily_nav.csv").unlink()
    reports = cp.build_comparison(missing)  # 只有 T3 的本地逐日净值缺失：相关各格记 -，2×2 归因与预登记裁决照常
    assert reports["ai"]["data"]["correlation"] is None and reports["ai"]["data"]["bootstrap"] is None
    assert reports["ai"]["data"]["verdicts"]["valid_baseline"]["passed"] is True
    assert "缺少 T3 的本地逐日净值" in reports["ai"]["markdown"] and reports["rule"]["data"]["runs"]["T3"]["worst_month"] is None
    assert_tables_well_formed(reports["ai"]["markdown"])


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_comparison_cells_are_labelled_as_cross_seed_medians(landed: Path):
    """对比表每格是 3 个种子的中位数 [min, max]：不得再写成会与中位种子混淆的「中位种子 [min, max]」。"""
    markdown = cp.build_comparison(landed, gate_1="passed", gate_1_note="999 passed")["ai"]["markdown"]
    assert "中位种子 [min, max]" not in markdown
    assert markdown.count("每格：3 种子中位数 [min, max]") == 7  # 一页对照 + 基准 / 压力档 + 5 张明细小节
    assert "- 口径：每格是 3 个固定种子 [42, 1024, 2026] 的中位数 [min, max]" in markdown


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_concentration_shares_are_computed_over_the_seeds_with_positive_net_only(landed: Path):
    """净损益不为正的种子没有占比：全部种子都不为正时整格记 -，只有 1 个种子为正时区间是一个点；表里写明参与计算的种子数。"""
    for run_id, nets in (("p9_ai_n1_tcn30k", (-0.5, 0.2, -0.3)), ("p9_ai_n2_tcn100k", (-0.5, -0.2, -0.3))):  # N1 只有种子 1024 为正；N2 全不为正
        path = landed / cp.AI_DIR / run_id / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        base = summary["cost"]["base_tag"]
        for seed, net in zip(summary["seeds"], nets, strict=True):
            level = summary["runs"][str(seed)]["levels"][base]
            level["pnl"]["net"] = net
            level["concentration"].update(top1_share_of_net=1.8883 if net > 0 else None, top3_share_of_net=4.0906 if net > 0 else None)
        stats = {name: None for name in ("median", "min", "max")}
        for key, value in (("top1_share_of_net", 1.8883), ("top3_share_of_net", 4.0906)):  # 只有 1 个种子为正：中位数与区间退化成一个点
            summary["aggregate"]["levels"][base]["concentration"][key] = {**(stats if not any(net > 0 for net in nets) else dict.fromkeys(stats, value)), "median_seed": None}
        path.write_text(json.dumps(summary), encoding="utf-8")
    markdown = cp.build_comparison(landed, gate_1="passed", gate_1_note="999 passed")["ai"]["markdown"]
    lines = markdown.splitlines()
    where = lines.index("## 单币集中度与冲击日（基准成本档；每格：3 种子中位数 [min, max]）")
    end = next(i for i in range(where + 1, len(lines)) if lines[i].startswith("## "))  # 只看这一节，不碰后面各节里同名的行
    block = lines[where:end]
    note, header = next(line for line in block[1:] if line.strip()), next(line for line in block if line.startswith("| 模型"))
    rows = {line.split("|")[1].strip(): [cell.strip() for cell in line.split("|")[2:-1]] for line in block if line.startswith("| `")}
    assert [cell.strip() for cell in header.split("|")[2:5]] == ["净损益为正的种子", "Top-1 贡献币种占全部净损益", "Top-3 贡献币种占全部净损益"]
    assert "占比只对净损益为正的种子计算" in note
    assert rows["`N1`"][:3] == ["1 / 3", "188.83% [188.83%, 188.83%]", "409.06% [409.06%, 409.06%]"]
    assert rows["`N2`"][:3] == ["0 / 3", "-", "-"] and rows["`B3`"][:3] == ["3 / 3", "20.00% [20.00%, 20.00%]", "50.00% [50.00%, 50.00%]"]


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_context_tables_render_a_flat_stretch_and_non_contiguous_days(landed: Path):
    """空仓的区间记「空仓」（不报复利收益与为正的天数占比）；T3 亏损日不连续，只报平均日收益与为正的天数占比。"""
    path = landed / cp.AI_DIR / "p9_ai_b2_lgbm" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    level = summary["runs"][str(summary["median_seed"])]["levels"][summary["cost"]["base_tag"]]
    flat = [0.0 if day.startswith("2024-04") else value for day, value in zip(level["daily_dates"], level["daily_returns"], strict=True)]
    level["daily_returns"], level["metrics"]["sharpe"] = flat, float(bt.sharpe_of(np.asarray(flat)))  # 入库的日收益必须复现入库的净夏普
    path.write_text(json.dumps(summary), encoding="utf-8")
    report = cp.build_comparison(landed, gate_1="passed", gate_1_note="999 passed")["ai"]
    intervals = report["data"]["t3_context"]["intervals"]
    april = next(value for label, value in intervals.items() if label.startswith("T3 最差自然月"))
    assert april["contiguous"] is True and april["series"]["B2"] == {"mean_return": 0.0, "cum_return": 0.0, "positive_share": 0.0, "flat": True}
    losing = intervals[cp.LOSING_LABEL]
    assert losing["contiguous"] is False and losing["n_days"] == 30
    lines = report["markdown"].splitlines()
    sections = {title: lines[i:next((j for j in range(i + 1, len(lines)) if lines[j].startswith("## ")), len(lines))] for i, title in enumerate(lines) if title.startswith("## ")}
    month = next(block for title, block in sections.items() if title.startswith("## T3 最差自然月"))
    lost = sections[f"## {cp.LOSING_LABEL}：各序列的同期表现（共 30 天）"]
    assert "| `B2` | 0.00% | 空仓 | - |" in month and "| `B2` | 0.00% | 空仓 | - |" in lost
    assert not any(line.startswith("| `B3` | ") and "空仓" in line for line in month)
    stats = losing["series"]["B3"]
    assert f"| `B3` | {rp.pct(stats['mean_return'])} | - | {rp.pct(stats['positive_share'])} |" in lost  # 不连续：没有复利收益一栏
    assert "这些日子不连续，不计算复利收益" in "\n".join(lost) and "区间复利收益 = Π(1 + 日收益) − 1" in "\n".join(month)


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_compare_cli_writes_both_reports_and_prints_the_verdicts(landed: Path, capsys):
    assert compare_cli(["--root", str(landed), "--gate-1", "passed", "--gate-1-note", "999 passed"]) == 0
    for folder in (cp.RULE_OUT_DIR, cp.AI_OUT_DIR):
        assert (landed / folder / "comparison.md").exists() and (landed / folder / "comparison.json").exists()
    assert "有效基线成立：是；N2 扩容支持：是；容量过拟合信号：触发；下一轮方向：AI 4" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        compare_cli(["--root", str(landed), "--gate-1", "maybe"])


@pytest.mark.slow
def test_runner_and_inventory_clis_smoke_without_writing_anything(capsys):
    before = sorted(path.name for path in (REPO_ROOT / "outputs").glob("smoke_*")) + sorted(path.name for path in (REPO_ROOT / "reports").glob("*"))
    assert inventory_cli(["--smoke-test", "--no-save"]) == 0
    assert ai_cli(["--config", str(AI_DIR / AI_CONFIGS[0]), "--smoke-test", "--no-save", "--no-reports", "--run-id", "smoke_cli"]) == 0
    after = sorted(path.name for path in (REPO_ROOT / "outputs").glob("smoke_*")) + sorted(path.name for path in (REPO_ROOT / "reports").glob("*"))
    assert after == before and "smoke_cli" not in after
    out = capsys.readouterr().out
    assert "B1 岭回归" in out and "样本外表现" in out and "逐折盘点" in out  # 运行汇总与样本盘点两张表都打印了


# --------------------------------------------------------------------------------------
# 入库汇总的逐字节复现（报告只是已入库 JSON 的一种呈现：不重跑、不重训，只用当前代码重新渲染）
# --------------------------------------------------------------------------------------
PHASE9_AI_RUNS = tuple(run_id for _, run_id in cp.AI_RUNS)


def phase9_ai_ready() -> bool:
    return all((REPO_ROOT / cp.AI_DIR / run_id / "summary.json").exists() for run_id in PHASE9_AI_RUNS)


def phase9_comparison_ready() -> bool:
    """两张对比报告已入库，且本地还有各场纯规则实验的逐日净值（不入库的明细，换一台机器就没有）。"""
    return phase9_ai_ready() and all(
        (REPO_ROOT / path).exists()
        for path in (f"{cp.RULE_OUT_DIR}/comparison.json", f"{cp.AI_OUT_DIR}/comparison.json", *(f"{cp.DETAILS_DIR}/{run.run_id}/daily_nav.csv" for run in cp.RULE_RUNS))
    )


@pytest.mark.skipif(not phase9_ai_ready(), reason="阶段九的六组 AI 模型尚未运行")
@needs_dev_window_reports(*(f"{cp.AI_DIR}/{run_id}" for run_id in PHASE9_AI_RUNS))
@pytest.mark.parametrize("run_id", PHASE9_AI_RUNS)
def test_phase9_ai_summaries_regenerate_byte_for_byte(run_id: str):
    """六组模型入库的 summary.md 与 config_snapshot.yaml，用当前代码 + 已入库的 summary.json / 锁定配置重新生成后逐字节相同
    （快照里的检出目录归一成仓内相对路径后比对，任意 ``git worktree`` 下结论相同）。

    历史档（第三轮独立验收 §4）：入库汇总登记的数据右端是 2026-11-30、含封存期——来源先过元数据核验（``needs_dev_window_reports``），
    不合规即 skip、一个字节都不读。只依赖锁定配置的那一半（配置快照逐字节复现）另有日常档用例
    ``test_phase9_config_snapshots_regenerate_from_the_locked_configs_alone``；报告排版另有合成汇总上的用例（冒烟运行与 ``rp.summary_markdown``）。"""
    committed = REPO_ROOT / cp.AI_DIR / run_id
    summary = json.loads((committed / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == run_id and summary["smoke"] is False
    assert "历史研究对照窗" in "\n".join((committed / "summary.md").read_text(encoding="utf-8").splitlines()[:10])
    config = load_config(AI_DIR / f"{run_id}.yaml")
    assert (committed / "summary.md").read_text(encoding="utf-8") == rp.summary_markdown(summary)
    assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == normalize_text((committed / "config_snapshot.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("run_id", PHASE9_AI_RUNS)
def test_phase9_config_snapshots_regenerate_from_the_locked_configs_alone(run_id: str):
    """六组模型入库的 config_snapshot.yaml 只由锁定配置决定：用当前代码 + ``configs/indep_ai/<run_id>.yaml`` 重新生成后逐字节相同。
    只读入库配置快照（纯配置，不含任何行情或指标），不打开 summary.json / summary.md——它们登记的数据右端是 2026-11-30，
    日常档不读取（真实汇总的逐字节复现是上一条历史档用例）。"""
    config = load_config(AI_DIR / f"{run_id}.yaml")
    assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == normalize_text((REPO_ROOT / cp.AI_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))


@pytest.mark.skipif(not (REPO_ROOT / cp.AI_DIR / ai.INVENTORY_RUN_ID / "sample_inventory.json").exists(), reason="阶段九的样本盘点尚未运行")
@needs_dev_window_reports(f"{cp.AI_DIR}/{ai.INVENTORY_RUN_ID}")
def test_phase9_sample_inventory_regenerates_byte_for_byte():
    folder = REPO_ROOT / cp.AI_DIR / ai.INVENTORY_RUN_ID
    payload = json.loads((folder / "sample_inventory.json").read_text(encoding="utf-8"))
    config = load_config(AI_DIR / AI_CONFIGS[0])
    params = ai.load_params(config)
    markdown = (folder / "sample_inventory.md").read_text(encoding="utf-8")
    assert markdown == rp.inventory_markdown(payload["inventory"], summary=payload["summary"], folds=ds.build_folds(params.folds), top_n=params.universe.top_n)
    assert ai.snapshot(config, params) == normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert "历史研究对照窗" in "\n".join(markdown.splitlines()[:10])


@pytest.mark.skipif(not phase9_comparison_ready(), reason="阶段九的两张对比报告尚未生成，或本地没有各场纯规则实验的逐日净值")
@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_committed_phase9_comparisons_match_what_the_current_code_generates():
    for part, folder in (("rule", cp.RULE_OUT_DIR), ("ai", cp.AI_OUT_DIR)):
        saved = json.loads((REPO_ROOT / folder / "comparison.json").read_text(encoding="utf-8"))
        report = cp.build_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])[part]  # Gate 1 的状态与备注以入库的为准
        assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
        lines = report["markdown"].splitlines()
        assert_tables_well_formed(report["markdown"])
        committed = (REPO_ROOT / folder / "comparison.md").read_text(encoding="utf-8").splitlines()
        assert committed[:3] == lines[:3] and committed[2] == "- 窗口性质：" + rp.RESEARCH_WINDOW_NOTE  # 标题、空行、窗口性质
        differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
        assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), (part, differing)  # 只有生成时间那一行可以不同
