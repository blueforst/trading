"""阶段十独立 AI 线 Round 1.5 的单元测试（docs/PHASE10_AI_R15_SPEC.md；docs/TASK_BRIEF_PHASE10.md 一.3）。

覆盖：
1. **默认关闭零回归**：在基线 ``dd8f180``（任何阶段十改动之前）上对合成面板抓取的 SHA-256 黄金值——数据集（样本表、切分、盘点、
   标准化统计量）、账本（主回测 / 相位重放 / Maker 档 / 逐小时 / 逐日决策与完整重放）、岭回归与 LightGBM 的冒烟汇总与配置快照——
   用当前代码重算后逐一相同；阶段九六份配置的 ``config_line`` 与入库汇总逐字符相同；
2. **隔离与配置**：阶段十两个入口脚本只碰共享底座与 ``src/indep_ai``；``src/indep_ai`` 仍是阶段九锁定的九个模块（所以阶段十的
   对比住进 ``compare_p9.py``）；七份锁定配置相对阶段九同名配置只差 ``run.name`` / ``window.label_mode`` / 5 个映射开关，
   常数等于规格书的锁定值，无 ``macro``、无绝对路径与密钥；
3. **残差标签**：单时间戳去均值的手算对照、截面均值为 0、成员不足 2 个的时点整体记 NaN、样本盘点与切分口径；3 个截断点篡改
   未来数据后，标签区间在截断点之前闭合的样本残差逐位不变（误差 = 0）；对绝对收益与对残差的 RankIC 逐位相等；
4. **4 个映射开关的手算**：去均值（截面均值为 0、成员不足顺延不发指令）、净敞口上限（只缩重侧、不翻转、约束后 |L − S| ≤ 上限）、
   组合波动缩放（只用已闭合日收益、不足 15 天取 1、截断 [0.25, 1.0]）、盯市权重状态（价格漂移后状态机读入真实盯市权重、
   目标盯市杠杆 ≤ 1.00、账本恒等式误差 < 1e-12）；3 个截断点篡改未来数据后，截断点之前的目标权重 / 权益 / 成交逐位不变；
5. **--reuse-preds**：配置一致时复用成功且与完整重跑逐位相同；改 ``label_mode`` 或 ``model`` 任一键、缺文件、预测有非有限值、
   行数 / 标签不符、冒烟与正式混用都立即拒绝；
6. **冒烟、窗口标注与横向对比**：全开开关的冒烟只写 ``outputs/``，正式报告抬头含 P0-05「历史研究对照窗」；三条预登记裁决、
   配对区块重采样、与 ``T3_ASVOL`` 的相关性 / 参照区间 / 50/50 拼合，以及入库报告的逐字节复现。
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import RULE_RUNS_ALL
from landed_paths import needs_rule_sources
import yaml

from scripts.compare_phase10 import main as compare_cli
from scripts.run_phase9_indep_ai import main as ai_cli
from src.config import REPO_ROOT, UTC, load_config
from src.data.panel_builder import PANEL_SCHEMA
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp
from src.indep_ai import dataset as ds
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import universe as un
import test_phase9_indep_ai
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed
from landed_paths import normalize_text

HOUR = dt.timedelta(hours=1)
T0 = dt.datetime(2024, 3, 1, tzinfo=UTC)  # 月初、周五
MARCH = T0
N = 24 * 12
A, B, C = "AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"
COST = bt.CostSpec(0.0008, 0.0008)
RULES = bt.TradingRules()
TS = pl.Datetime("ms", "UTC")
P10_DIR = REPO_ROOT / "configs" / "indep_ai"
M_RUNS = ("m_b1_ridge", "m_b2_lgbm", "m_b3_catboost", "m_n2_tcn100k")
R_RUNS = ("r_b2_lgbm", "r_b3_catboost", "r_n2_tcn100k")
P10_CONFIGS = tuple(f"p10_ai_{name}.yaml" for name in (*M_RUNS, *R_RUNS))
LOCKED_TRADING: dict[str, Any] = {
    "decision_hours": 24, "signal_mode": "cs_demean", "weight_state_mode": "mtm", "net_exposure_cap": 0.20,
    "portfolio_vol_target_ann": 0.15, "portfolio_vol_lookback_days": 20, "portfolio_vol_min_days": 15,
    "portfolio_vol_scale_min": 0.25, "portfolio_vol_scale_max": 1.00,
}
P10_SWITCH_KEYS = {"run.name", "window.label_mode", *(f"trading.{key}" for key in LOCKED_TRADING)}
SHARED = {"src", "src.config", "src.data", "src.judge"}
INDEP_MODULES = {"__init__.py", "backtester.py", "batch2_features.py", "batch3_features.py", "blend.py", "capital_blend.py", "cells.py", "compare_p16.py", "compare_p17.py", "compare_p18.py", "compare_p19.py", "compare_p20.py", "compare_p21.py", "compare_p22.py", "compare_p23.py", "compare_p9.py", "cost_aware.py", "cs_loss.py", "dataset.py", "decision_reward.py", "divergence.py", "dsr.py", "exchange_filters.py", "execution.py", "eval_common.py", "exposure_audit.py", "grid_5m.py", "models_asym_ls.py", "models_cs_attn.py", "models_film_ctx.py", "models_mlp.py", "models_multiscale.py", "models_tcn.py", "models_tcn_ca.py", "models_tcn_dual.py", "models_tree.py", "multi_horizon.py", "multiscale_features.py", "order_review.py", "pipeline.py", "reject_model.py", "report.py", "train_schedule.py", "turnover.py", "universe.py", "xsec_struct.py"}
START, N_HOURS = ai.SMOKE_PANEL["start"], ai.SMOKE_PANEL["n_hours"]
FIT_START, OOS_START, OOS_END = ai.SMOKE_FIT_START, ai.SMOKE_OOS_START, ai.SMOKE_OOS_END
CUTOFFS = (dt.datetime(2024, 7, 5, 12, tzinfo=UTC), dt.datetime(2024, 8, 1, 4, tzinfo=UTC), dt.datetime(2024, 9, 12, 20, tzinfo=UTC))
FOLD_PARAMS = ds.FoldParams(fit_start=FIT_START, oos_start=OOS_START, oos_end=OOS_END, test_months=1, n_folds=2, val_days=10)


def bar(symbol: str, hour: int, open_: float, close: float, funding: float = 0.0) -> tuple:
    """一根 1H K 线（按 ``PANEL_SCHEMA`` 的列序）：价格、成交量恒定，主动买入占一半。"""
    return (T0 + dt.timedelta(hours=hour), symbol, open_, max(open_, close), min(open_, close), close, 100.0, 1.0e6, 10, 50.0, 5.0e5, close, funding)


def bars(symbol: str, opens: list[float | None], *, closes: list[float | None] | None = None, fundings: list[float] | None = None) -> list[tuple]:
    """逐小时 K 线；``opens[h] is None`` 表示该小时缺线。"""
    closes = opens if closes is None else closes
    fundings = fundings or [0.0] * len(opens)
    return [bar(symbol, h, opens[h], closes[h], fundings[h]) for h in range(len(opens)) if opens[h] is not None]


def dense_of(rows: list[tuple], n_hours: int = N) -> un.DensePanel:
    return un.build_dense(pl.DataFrame(rows, schema=PANEL_SCHEMA, orient="row"), T0, T0 + dt.timedelta(hours=n_hours - 1))


def w_sigma(weight: float) -> float:
    """让基础权重 ``w_base`` 恰为 ``weight`` 的 ``sigma_day``（不触及上下限）。"""
    return (0.15 / math.sqrt(365)) / (weight * math.sqrt(6))


def predictions(dense: un.DensePanel, symbol: str, hours: list[int], y_hat: list[float], sigma: list[float]) -> bt.Predictions:
    return bt.Predictions(
        hour_idx=np.array(hours, dtype=np.int64), symbol_idx=np.full(len(hours), dense.index_of(symbol), dtype=np.int32),
        y_hat=np.array(y_hat, dtype=float), sigma_day=np.array(sigma, dtype=float),
    )


def merge(*parts: bt.Predictions) -> bt.Predictions:
    """拼接几份预测表。"""
    return bt.Predictions(
        *(np.concatenate([getattr(part, name) for part in parts]) for name in ("hour_idx", "symbol_idx", "y_hat", "sigma_day"))
    )


def nan_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """NaN 位置的 NaN 视为相等，其余逐位比较（误差为 0）。"""
    left, right = np.asarray(left), np.asarray(right)
    both_nan = np.isnan(left) & np.isnan(right)
    return bool(np.array_equal(both_nan, np.isnan(left) | np.isnan(right)) and np.array_equal(left[~both_nan], right[~both_nan]))


def flat_config(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flat_config(value, path))
        else:
            out[path] = value
    return out


def key_differences(left: dict[str, Any], right: dict[str, Any], missing: object = object()) -> set[str]:
    return {key for key in set(left) | set(right) if left.get(key, missing) != right.get(key, missing)}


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


# ======================================================================================
# 摘要工具与数据世界
# ======================================================================================
def digest(*arrays: np.ndarray) -> str:
    """数组的 SHA-256（原始字节）；浮点 NaN 统一成规范位型，NaN 的负载位不影响摘要。"""
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        if array.dtype.kind == "f":
            array = np.where(np.isnan(array), np.nan, array)
        h.update(array.dtype.str.encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_digest(payload: Any) -> str:
    return text_digest(json.dumps(rp.jsonable(payload), sort_keys=True, ensure_ascii=False))


def frame_digest(frame: pl.DataFrame) -> str:
    arrays = []
    for name in frame.columns:
        column = frame[name]
        if column.dtype == TS:
            arrays.append(column.to_physical().to_numpy().astype(np.int64))
        elif column.dtype == pl.String:
            arrays.append(np.frombuffer("\n".join(column.to_list()).encode("utf-8"), dtype=np.uint8))
        elif column.dtype == pl.UInt32:
            arrays.append(column.to_numpy().astype(np.int64))
        else:
            arrays.append(column.to_numpy())
    return digest(*arrays)


def stable_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """去掉天然随进程变化的字段（时间戳、计时、进程内存峰值）后的汇总。"""
    out = {key: value for key, value in summary.items() if key not in ("created_at", "elapsed_sec")}
    for run in out["runs"].values():
        for fold in run["training"]["folds"]:
            fold.pop("seconds", None)
            fold.pop("peak_rss_mb", None)
    return out


def quiet() -> Any:
    console = rp.make_console()
    console.quiet = True
    return console


def build_world(panel: pl.DataFrame, label_mode: str = ds.LABEL_ABSOLUTE) -> SimpleNamespace:
    """合成日历上的完整数据世界：稠密面板、月度币池、全部候选样本与 2 折切分编码。"""
    dense = un.build_dense(panel, START, START + dt.timedelta(hours=N_HOURS - 1))
    universe = un.monthly_pools(dense, FIT_START, OOS_END, un.UniverseParams())
    table = ds.build_samples(dense, universe.pools, FIT_START, OOS_END, ds.WindowParams(label_mode=label_mode))
    folds = ds.build_folds(FOLD_PARAMS)
    return SimpleNamespace(dense=dense, universe=universe, table=table, folds=folds, codes=ds.split_codes(table, folds), panel=panel)


def fixed_predictions(world: SimpleNamespace) -> bt.Predictions:
    """与行情无关的固定预测（每个 4H 决策时点 × 币池成员一条）：篡改未来数据不会改变它。"""
    sym, hour, _month, _stamps = ds.candidate_pairs(world.dense, world.universe.pools, OOS_START, OOS_END, 4)
    return bt.Predictions(
        hour.astype(np.int64), sym.astype(np.int32), 0.004 * np.sin(hour * 0.7 + sym * 1.3), 0.02 + 0.01 * ((hour + sym) % 5)
    )


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    return make_synthetic_panel(**ai.SMOKE_PANEL)


@pytest.fixture(scope="module")
def world(panel) -> SimpleNamespace:
    return build_world(panel)


@pytest.fixture(scope="module")
def residual_world(panel) -> SimpleNamespace:
    return build_world(panel, ds.LABEL_RESIDUAL)


# 基线 dd8f180（任何阶段十改动之前）上用同一份合成面板抓取的黄金值；抓取脚本与两次独立进程的一致性核对见收工记录。
GOLDEN: dict[str, str] = {
    "dataset_arrays": "8d1e472c1f797010c39df0967a20c7573e0f9cc2b932ab6cda1820655c90cc81",
    "inventory": "7bbb5dabc9c06becef8e76314159f278ec1539012daea2f8b5c4447bd4891b0d",
    "seq_statistics": "ea1274c8583e50d89215c5e1d4b0cc28d814d8505979530e23b87c34ce0aaaa3",
    "split_codes": "e1416bd4de49aee9b2da20b08b98e0b325fea23013985810803159e14a9a1f8a",
    "split_indices": "02436a802fb6a4869a43b8b0544fe3dc2e6dda7aef51bd798730d3689fa15916",
    "table_scaler": "6adff6c6e9cef9b4deed6fc7ff513957478b0134a70b4ce8cd29264d98d35a6e",
    "fills_daily": "f51ae14932e8dee8d244fd336b1d26ceef6e12608102b3f55a1c34301ede778c",
    "fills_hourly": "5c01d69f14203f43aace9e7373060eca05667ee424347ba1f8e8f1b39238996b",
    "fills_main": "1e0f78edfd8f031afa481f8d48e2d8ebb80a79730ad46cd0e51d78bf53e46779",
    "fills_maker": "a0cfc5ce3708631954f70a4e229d85630e94596e58ba4b25313f4e283e968368",
    "fills_phase4": "6afe1acc6756171b4f5f79a27b7fa2944800f5b476855e01315a72e7d8201a8a",
    "ledger_daily": "6f805ccf1cf80352eada00d1634d4b2d253790035ea437fb2735c7725b1b91e7",
    "ledger_hourly": "bed4ae7e45d611420536035011a3251ff157f4b2b6756842dc181eba5981efea",
    "ledger_main": "5d9eac047f8c529de6df265ea229562bf46d50a4e8a48d0e73bf06c90eff8304",
    "ledger_maker": "5faecfb4c860f16a0445da6b548c8b00cf64a09d42afd8aafd029e9aa95782a7",
    "ledger_phase4": "5572b3db9f1ad5d83969a9addaab51dd2164cac7f8c99ad2aad62ce869f093b3",
    "replay": "dcd9d47b638fda88d3f5b3c20543cb098d32a725b3ae70596dc899fb53fc46ca",
    "replay_ledger": "5d9eac047f8c529de6df265ea229562bf46d50a4e8a48d0e73bf06c90eff8304",
    "result_daily": "f66813ff27c97d8722d659060dc7e6236ee765560f4e00ddf05685a2fd5cd8fc",
    "result_hourly": "2a5b2097b099ae977de244f092f770b81fc7e6459510fe1c0789e83c079f2a6b",
    "result_main": "c1aa6de42e0bdc901bb96b5b0ae30ffda37802bfeeb89cb7b78a1c72607c620b",
    "result_maker": "2a5137cacd0aaec0d5c157f0c1c0cee90ebf5a4b845aacb0f92833ec87237eb6",
    "result_phase4": "f1b328c3f848709d9e1e2e3ab5b1e46de00f9ee684a69e14bdc1c2e5b489028c",
    "symbols_daily": "52990c0ef6e56d1c545ce8e1d564b9f341cb78e28f11735b84861a95bfd8c04c",
    "symbols_hourly": "2eaf716fee8845a54a694920f33af5cbcaa50895b3e8532a5ddca108065e033f",
    "symbols_main": "138df976857e2b6e86272713523a226e2199e6f4b297d74aa10970dead4317da",
    "symbols_maker": "81947cef8aee254b3ecd466b3383cb8c09133ba9f87e251c3ccba2710febf2eb",
    "symbols_phase4": "d83b9b50382c92688b4c9e434efece81faab0f285f67043fb1204f7e1fe135c0",
    "smoke_lgbm_snapshot": "023beee671ccceb6a8a8adba8159ed390104e7796ad38ba38341caf4c61bdce6",
    "smoke_lgbm_summary": "fd6a029f46a33635940074ee2a3c7e1fdea2b8cd72a31e646deef6f1656eb861",
    "smoke_ridge_snapshot": "fc57f2fc73fb597447d8d1df0b9858e5968e19490c608fa006de49ee819c5aa1",
    "smoke_ridge_summary": "3b83f33a90ac72e3a75212f5b18ce085608aaeacd8e657e2d99eb7ab8cbc4310",
}


# ======================================================================================
# 1. 隔离、配置锁定与默认关闭零回归
# ======================================================================================
@pytest.mark.parametrize("script", ("compare_phase10.py", "run_phase9_indep_ai.py"))
def test_phase10_entry_scripts_touch_only_the_shared_base_and_indep_ai(script: str):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= SHARED | {"src.indep_ai"}


@pytest.mark.slow
def test_indep_ai_is_still_the_nine_locked_modules_and_the_phase10_comparison_lives_in_compare_p9():
    """阶段九的隔离测试把本包的模块集合精确锁死为九个、且要求既有测试零修改，所以阶段十的横向对比住进 compare_p9.py。"""
    folder = REPO_ROOT / "src" / "indep_ai"
    assert {path.name for path in folder.glob("*.py")} == INDEP_MODULES
    assert (REPO_ROOT / "docs" / "PHASE10_AI_R15_SPEC.md").exists() and (REPO_ROOT / "docs" / "TASK_BRIEF_PHASE10.md").exists()
    for path in sorted(folder.rglob("*.py")):
        assert src_roots(imported_modules(path)) <= SHARED | {"src.indep_ai"}, path
    code = (
        "import sys, src.indep_ai, src.indep_ai.compare_p9, src.indep_ai.pipeline, src.indep_ai.backtester, src.indep_ai.dataset; "
        "print(sorted(m for m in sys.modules if m.startswith(('src.cta', 'src.carry', 'src.oi_rev', 'src.meta_ai', 'src.portfolio', "
        "'torch', 'catboost', 'lightgbm', 'sklearn'))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    assert out == "[]"  # 导入阶段十改动后的模块不会加载其他分支或重依赖


def test_phase10_switches_default_off_and_validate_their_values():
    rules = bt.TradingRules()
    assert not rules.phase10
    assert (rules.signal_mode, rules.weight_state_mode, rules.net_exposure_cap, rules.portfolio_vol_target_ann) == (bt.RAW, bt.TARGET, None, None)
    assert bt.PHASE10_TRADING_KEYS == (
        "signal_mode", "weight_state_mode", "net_exposure_cap", "portfolio_vol_target_ann", "portfolio_vol_lookback_days",
        "portfolio_vol_min_days", "portfolio_vol_scale_min", "portfolio_vol_scale_max",
    )
    assert [field.name for field in dataclasses.fields(bt.TradingRules)][-8:] == list(bt.PHASE10_TRADING_KEYS)  # 新键排在阶段九的 13 个键之后
    for bad in (
        {"signal_mode": "demean"}, {"weight_state_mode": "mark"}, {"net_exposure_cap": 0.0}, {"net_exposure_cap": 1.5},
        {"portfolio_vol_target_ann": 0.0}, {"portfolio_vol_lookback_days": 0}, {"portfolio_vol_min_days": 21},
        {"portfolio_vol_scale_min": 1.5}, {"portfolio_vol_scale_min": 0.0},
    ):
        with pytest.raises(ValueError):
            bt.TradingRules(**bad)
    assert bt.TradingRules(net_exposure_cap=0.20).phase10 and bt.TradingRules(portfolio_vol_target_ann=0.15).phase10
    assert bt.TradingRules(decision_hours=24).phase10 is False  # 复用的阶段九参数，不算映射开关
    assert ds.WindowParams().label_mode == ds.LABEL_ABSOLUTE
    with pytest.raises(ValueError, match="label_mode"):
        ds.WindowParams(label_mode="residual")


@pytest.mark.parametrize("name", P10_CONFIGS)
def test_p10_configs_differ_from_phase9_only_in_run_name_label_mode_and_the_mapping_switches(name: str):
    group, model = Path(name).stem.split("_")[2], Path(name).stem.removeprefix("p10_ai_").split("_", 1)[1]
    old, new = flat_config(load_config(P10_DIR / f"p9_ai_{model}.yaml")), flat_config(load_config(P10_DIR / name))
    assert key_differences(old, new) == P10_SWITCH_KEYS, sorted(key_differences(old, new))
    assert new["run.name"] == Path(name).stem and new["run.seeds"] == [42, 1024, 2026]
    assert new["window.label_mode"] == ("absolute" if group == "m" else "cs_residual")
    assert {key: new[f"trading.{key}"] for key in LOCKED_TRADING} == LOCKED_TRADING


@pytest.mark.parametrize("model", ("b2_lgbm", "b3_catboost", "n2_tcn100k"))
def test_group_r_differs_from_group_m_only_in_run_name_and_label_mode(model: str):
    left = flat_config(load_config(P10_DIR / f"p10_ai_m_{model}.yaml"))
    right = flat_config(load_config(P10_DIR / f"p10_ai_r_{model}.yaml"))
    assert key_differences(left, right) == {"run.name", "window.label_mode"}


@pytest.mark.parametrize("name", P10_CONFIGS)
def test_p10_configs_have_no_macro_section_no_absolute_path_and_no_secret(name: str):
    cfg = load_config(P10_DIR / name)
    flat = flat_config(cfg)
    assert "macro" not in cfg and not any("macro" in key.lower() for key in flat)
    for key, value in flat.items():
        assert not any(word in key.lower() for word in ("secret", "password", "api_key", "token")), key
        if isinstance(value, str):
            assert not re.match(r"^[A-Za-z]:[\\/]|^/|^file:", value), (name, key, value)
            assert "secret" not in value.lower() and "password" not in value.lower(), (name, key, value)


@pytest.mark.parametrize("name", P10_CONFIGS)
def test_p10_params_carry_the_locked_mapping_and_config_line(name: str):
    params = ai.load_params(load_config(P10_DIR / name), run_id=Path(name).stem)
    group = Path(name).stem.split("_")[2]
    assert params.rules.phase10 and params.phase10 and params.rules.decision_hours == 24
    assert params.window.label_mode == ("absolute" if group == "m" else "cs_residual")
    trading = dataclasses.asdict(params.rules)
    assert {key: trading[key] for key in LOCKED_TRADING} == LOCKED_TRADING
    line = params.config_line()
    for fragment in ("24H 决策", "预测单时点去均值（cs_demean）", "状态机读盯市权重（mtm）", "净敞口上限 0.20", "组合波动目标 15%"):
        assert fragment in line, fragment
    assert ("标签 cs_residual（单时间戳横截面去均值）；" in line) == (group == "r")
    snapshot = yaml.safe_load(ai.snapshot(load_config(P10_DIR / name), params))
    assert {key: snapshot["resolved"]["trading"][key] for key in LOCKED_TRADING} == LOCKED_TRADING
    assert snapshot["resolved"]["window"]["label_mode"] == params.window.label_mode


# 阶段九六组模型的配置行（最小黄金样本；第三轮独立验收 §4）：2026-12-24 在基线提交 603b808 的检出上只用锁定配置 configs/indep_ai/p9_ai_*.yaml
# 算出（``ai.load_params(...).config_line()``），不打开任何入库汇总。它与入库汇总里的 ``config_line`` 相等这一点由该提交上的正式 Gate 1 测试记录
# （outputs/_gate1/p22fix_rework2.json：本用例 6 个 ID 当时对照入库汇总全部实际通过）作证；入库汇总登记的数据右端是 2026-11-30、含封存期，
# 日常档从此不再为了取一行配置行去打开它。
PHASE9_CONFIG_LINES: dict[str, str] = {
    "p9_ai_b1_ridge": "B1 岭回归（alpha=100，折内中位数填补 + 标准化 + 截断 ±5）；种子 [42, 1024, 2026]；交易映射：4H 决策，开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%、防抖死区 0.03，单币波动率定仓（目标波动 15%、N_eff 6、单币上限 0.15），账户总杠杆上限 1.00，缺线 24h 强平",
    "p9_ai_b2_lgbm": "B2 LightGBM（Huber(alpha=0.05)，lr=0.03，leaves=15，depth=5，≤1000 轮，早停 50）；种子 [42, 1024, 2026]；交易映射：4H 决策，开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%、防抖死区 0.03，单币波动率定仓（目标波动 15%、N_eff 6、单币上限 0.15），账户总杠杆上限 1.00，缺线 24h 强平",
    "p9_ai_b3_catboost": "B3 CatBoost（Huber:delta=0.05，lr=0.03，depth=5，l2=10，≤1500 轮，早停 50）；种子 [42, 1024, 2026]；交易映射：4H 决策，开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%、防抖死区 0.03，单币波动率定仓（目标波动 15%、N_eff 6、单币上限 0.15），账户总杠杆上限 1.00，缺线 24h 强平",
    "p9_ai_n1_tcn30k": "因果 TCN（C=30，29,971 个可训练参数，AdamW lr=0.001 / wd=0.01，batch=256，≤30 轮，早停耐心 6）；种子 [42, 1024, 2026]；交易映射：4H 决策，开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%、防抖死区 0.03，单币波动率定仓（目标波动 15%、N_eff 6、单币上限 0.15），账户总杠杆上限 1.00，缺线 24h 强平",
    "p9_ai_n2_tcn100k": "因果 TCN（C=56，102,537 个可训练参数，AdamW lr=0.001 / wd=0.01，batch=256，≤30 轮，早停耐心 6）；种子 [42, 1024, 2026]；交易映射：4H 决策，开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%、防抖死区 0.03，单币波动率定仓（目标波动 15%、N_eff 6、单币上限 0.15），账户总杠杆上限 1.00，缺线 24h 强平",
    "p9_ai_n3_tcn300k": "因果 TCN（C=96，298,657 个可训练参数，AdamW lr=0.001 / wd=0.01，batch=256，≤30 轮，早停耐心 6）；种子 [42, 1024, 2026]；交易映射：4H 决策，开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%、防抖死区 0.03，单币波动率定仓（目标波动 15%、N_eff 6、单币上限 0.15），账户总杠杆上限 1.00，缺线 24h 强平",
}


@pytest.mark.parametrize("run_id", [run_id for _, run_id in cp.AI_RUNS])
def test_phase9_params_are_untouched_and_render_the_committed_config_line(run_id: str):
    params = ai.load_params(load_config(P10_DIR / f"{run_id}.yaml"), run_id=run_id)
    assert not params.rules.phase10 and not params.phase10
    assert (params.window.label_mode, params.rules.decision_hours) == ("absolute", 4)
    assert params.config_line() == PHASE9_CONFIG_LINES[run_id]


@pytest.mark.slow
def test_default_dataset_is_bit_identical_to_the_phase9_baseline(world):
    table, codes = world.table, world.codes
    assert digest(table.hour_idx, table.symbol_idx, table.month_idx, table.n_valid, table.eligible, table.y, table.sigma_day, table.seq, table.tab) == GOLDEN["dataset_arrays"]
    assert digest(codes) == GOLDEN["split_codes"]
    parts = ds.split_indices(table, codes, 0) + ds.split_indices(table, codes, 1)
    assert digest(*[np.asarray(part, dtype=np.int64) for part in parts]) == GOLDEN["split_indices"]
    assert json_digest(ds.sample_inventory(table, world.universe, world.folds, ds.WindowParams(), 20)) == GOLDEN["inventory"]
    mu, sigma = ds.seq_statistics(table.seq, parts[0])
    assert digest(mu, sigma) == GOLDEN["seq_statistics"]
    scaler = ds.TableScaler.fit(table.tab, parts[0], 5.0)
    assert digest(scaler.median, scaler.mean, scaler.std) == GOLDEN["table_scaler"]
    assert table.y_residual is None and table.y_fit is table.y


@pytest.mark.slow
def test_default_backtester_is_bit_identical_to_the_phase9_baseline(world):
    preds, dense, pools = fixed_predictions(world), world.dense, world.universe.pools
    levels = bt.cost_levels(0.0008, (0.0005, 0.0008, 0.001, 0.0015), 0.0003, 0.0008)
    for label, rules, cost, phases in (
        ("main", bt.TradingRules(), levels["0.0800%"], None), ("phase4", bt.TradingRules(), levels["0.0800%"], (4,)),
        ("maker", bt.TradingRules(), levels["maker"], None), ("hourly", bt.TradingRules(decision_hours=1), levels["0.1000%"], None),
        ("daily", bt.TradingRules(decision_hours=24), levels["0.0800%"], None),
    ):
        result = bt.run_backtest(dense, pools, preds, rules, cost, start=OOS_START, end=OOS_END, phase_hours=phases)
        assert result.trace is None, label
        assert frame_digest(result.ledger) == GOLDEN[f"ledger_{label}"], label
        assert frame_digest(result.fills) == GOLDEN[f"fills_{label}"], label
        assert frame_digest(result.symbols) == GOLDEN[f"symbols_{label}"], label
        assert json_digest(
            {"pnl": result.pnl, "counts": result.counts, "identity": result.identity_error, "target": result.max_target_leverage, "mtm": result.max_mtm_leverage}
        ) == GOLDEN[f"result_{label}"], label
    btc = bt.btc_daily_returns(dense, "BTC/USDT:USDT", OOS_START, OOS_END)
    replayed = bt.replay(dense, pools, preds, bt.TradingRules(), levels, base_tag="0.0800%", start=OOS_START, end=OOS_END, btc_ret=btc)
    assert json_digest({key: value for key, value in replayed.items() if key not in ("ledger", "fills")}) == GOLDEN["replay"]
    assert frame_digest(replayed["ledger"]) == GOLDEN["replay_ledger"]
    assert [tag for tag, level in replayed["levels"].items() if "daily_returns" in level] == ["0.0800%"]  # 阶段九口径：只有基准档带日收益


@pytest.mark.parametrize("kind, name", (("ridge", "p9_ai_b1_ridge"), ("lgbm", "p9_ai_b2_lgbm")))
@pytest.mark.slow
def test_default_pipeline_smoke_is_bit_identical_to_the_phase9_baseline(kind: str, name: str):
    if kind == "lgbm":
        pytest.importorskip("lightgbm")
    cfg = load_config(P10_DIR / f"{name}.yaml")
    cfg["run"].update(output_dir="outputs/_golden_unused", reports_dir="outputs/_golden_unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
    assert not (REPO_ROOT / "outputs" / "_golden_unused").exists()  # save=False 不落任何文件
    assert json_digest(stable_summary(summary)) == GOLDEN[f"smoke_{kind}_summary"]
    assert text_digest(normalize_text(ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg))))) == GOLDEN[f"smoke_{kind}_snapshot"]
    assert not {"mapping", "stage", "label_mode", "reused_predictions_from"} & set(summary)  # 开关全关：没有阶段十的键
    assert all("risk" not in level for level in summary["aggregate"]["levels"].values())


# ======================================================================================
# 2. 残差标签 window.label_mode: cs_residual
# ======================================================================================
@pytest.mark.slow
def test_residual_labels_match_a_hand_computation_and_demean_every_timestamp(world, residual_world):
    absolute, residual = world.table, residual_world.table
    assert residual.y_residual is not None and residual.y_fit is residual.y_residual
    assert np.array_equal(residual.hour_idx, absolute.hour_idx) and np.array_equal(residual.symbol_idx, absolute.symbol_idx)
    assert nan_equal(residual.y, absolute.y) and np.array_equal(residual.seq, absolute.seq)  # y 仍是绝对标签，特征一个比特都没变
    finite = np.isfinite(residual.y_residual)
    assert finite.sum() > 1000 and not (finite & ~np.isfinite(residual.y)).any()  # 残差有限的行，绝对标签必然有限
    rng = np.random.default_rng(3)
    for row in rng.choice(np.flatnonzero(finite), size=60, replace=False):  # 手算：减去同一时点全部有效标签的均值，逐位相同
        same = np.flatnonzero(residual.hour_idx == residual.hour_idx[row])
        members = same[np.isfinite(absolute.y[same])]
        assert members.size >= 2 and residual.y_residual[row] == absolute.y[row] - math.fsum(absolute.y[members]) / members.size
    rich = 0
    for hour in np.unique(residual.hour_idx):  # 每个时点：截面均值严格为 0；成员不足 2 个的时点整体 NaN
        rows = np.flatnonzero(residual.hour_idx == hour)
        valid = np.isfinite(absolute.y[rows])
        values = residual.y_residual[rows]
        if valid.sum() >= 2:
            rich += 1
            assert np.isfinite(values[valid]).all() and not np.isfinite(values[~valid]).any()
            assert abs(math.fsum(values[valid])) < 1e-15
        else:
            assert not np.isfinite(values).any()
    assert rich > 100


def test_residual_label_edge_cases_single_member_timestamps_and_unsorted_rows():
    y = np.array([0.01, 0.03, np.nan, 0.05, 0.07, 0.09])
    out = ds.residual_labels(np.array([0, 0, 0, 1, 2, 2]), y)
    first, last = math.fsum([y[0], y[1]]) / 2, math.fsum([y[4], y[5]]) / 2
    assert nan_equal(out, np.array([y[0] - first, y[1] - first, np.nan, np.nan, y[4] - last, y[5] - last]))
    assert abs(math.fsum(out[:2])) < 1e-17 and abs(math.fsum(out[4:])) < 1e-17  # 两个成员：互为相反数，截面均值为 0（机器精度）
    assert not np.isfinite(out[3])  # 只有一个有效成员的时点：整体记 NaN
    assert ds.residual_labels(np.array([], dtype=np.int64), np.array([])).size == 0
    with pytest.raises(ValueError, match="升序"):
        ds.residual_labels(np.array([1, 0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        ds.residual_labels(np.array([[0], [0]]), np.array([1.0, 2.0]))
    assert ds.MIN_CS_MEMBERS == 2 and (ds.LABEL_ABSOLUTE, ds.LABEL_RESIDUAL) == ("absolute", "cs_residual")


@pytest.mark.slow
def test_residual_mode_splits_and_inventory_count_the_training_target_not_the_absolute_label(world, residual_world):
    table = residual_world.table
    labeled = table.eligible & np.isfinite(table.y_fit)
    for k in range(len(residual_world.folds)):
        fit, val, test = ds.split_indices(table, residual_world.codes, k)
        column = residual_world.codes[:, k]
        assert np.isfinite(table.y_fit[fit]).all() and np.isfinite(table.y_fit[val]).all()
        assert np.array_equal(fit, np.flatnonzero((column == ds.SPLIT_FIT) & labeled))
        assert np.array_equal(val, np.flatnonzero((column == ds.SPLIT_VAL) & labeled))
        assert np.array_equal(test, np.flatnonzero((column == ds.SPLIT_TEST) & table.eligible))  # 测试段不因标签缺失剔除
        assert np.array_equal(test, ds.split_indices(world.table, world.codes, k)[2])  # 测试段与 absolute 模式逐行相同
    window = ds.WindowParams(label_mode=ds.LABEL_RESIDUAL)
    inventory = ds.sample_inventory(table, residual_world.universe, residual_world.folds, window, 20)
    for row, fold in zip(inventory["folds"], residual_world.folds, strict=True):
        for name, _ in ds.SPLIT_KEYS:
            split = row["splits"][name]
            inside = (table.hour_idx >= ds._hours(table.start, getattr(fold, f"{name}_start"))) & (table.hour_idx <= ds._hours(table.start, getattr(fold, f"{name}_end")))
            missing = int((inside & table.eligible & ~np.isfinite(table.y_fit)).sum())
            assert split["identity_error"] == 0 and split["removed_label_missing"] == (0 if name == "test" else missing)
    plain = ds.sample_inventory(world.table, world.universe, world.folds, ds.WindowParams(), 20)
    assert inventory["totals"]["test"] == plain["totals"]["test"]  # 测试段的盘点与标签口径无关


@pytest.mark.parametrize("cutoff", CUTOFFS)
@pytest.mark.slow
def test_tampering_the_future_leaves_residual_labels_before_the_cutoff_bit_identical(panel, residual_world, cutoff: dt.datetime):
    tampered = build_world(tamper(panel, cutoff), ds.LABEL_RESIDUAL)
    table, other = residual_world.table, tampered.table
    edge = residual_world.dense.hour_index(cutoff)
    closed = table.hour_idx + 24 < edge  # 标签区间右端（t + 24h 的开盘）严格早于截断时刻的行
    assert closed.sum() > 200 and (~closed).sum() > 100
    assert nan_equal(table.y_residual[closed], other.y_residual[closed])  # 误差 = 0
    assert nan_equal(table.y[closed], other.y[closed]) and np.array_equal(table.seq[closed], other.seq[closed])
    assert not nan_equal(table.y_residual[~closed], other.y_residual[~closed])  # 截断点之后的残差确实被改动
    assert nan_equal(table.y_residual[~closed], other.y_residual[~closed]) is False


@pytest.mark.slow
def test_rank_ic_against_residuals_equals_rank_ic_against_absolute_returns(world, residual_world):
    table, codes = residual_world.table, residual_world.codes
    tests = [ds.split_indices(table, codes, k)[2] for k in range(2)]
    rows, fold_ids = np.concatenate(tests), np.concatenate([np.full(part.size, k) for k, part in enumerate(tests)])
    pred = 0.01 * np.random.default_rng(9).standard_normal(rows.size)
    diag = ai._diagnostics(table, rows, pred, fold_ids)
    whole = diag["global"]
    assert whole["rank_ic"] == whole["rank_ic_residual"]  # 按单时间戳排序：与对绝对收益的 RankIC 逐位相同（含 icir / t 统计量）
    error = pred - table.y_residual[rows]
    assert whole["rmse_residual"] == float(np.sqrt((error[np.isfinite(error)] ** 2).mean())) and whole["rmse_residual"] < whole["rmse"]
    assert all(fold["rank_ic"] == fold["rank_ic_residual"] and fold["rmse_residual"] < fold["rmse"] for fold in diag["folds"])
    plain = ai._diagnostics(world.table, rows, pred, fold_ids)
    assert "rank_ic_residual" not in plain["global"] and all("rank_ic_residual" not in fold for fold in plain["folds"])
    assert plain["global"] == {key: whole[key] for key in plain["global"]}  # absolute 模式下对绝对收益的诊断与阶段九逐位相同

# ======================================================================================
# 3. 交易映射的 4 个开关：纯函数手算
# ======================================================================================
P10_RULE_SETS: dict[str, dict[str, Any]] = {  # 每个开关单独开启
    "cs_demean": {"signal_mode": bt.CS_DEMEAN}, "mtm": {"weight_state_mode": bt.MTM},
    "net_cap": {"net_exposure_cap": 0.20}, "vol_target": {"portfolio_vol_target_ann": 0.15},
}
ALL_ON: dict[str, Any] = {  # 七份锁定配置的交易映射：decision_hours 24 + 4 个开关全开
    "decision_hours": 24, "signal_mode": bt.CS_DEMEAN, "weight_state_mode": bt.MTM, "net_exposure_cap": 0.20,
    "portfolio_vol_target_ann": 0.15,
}
LEDGER_CUTOFFS = (dt.datetime(2024, 7, 27, 16, tzinfo=UTC), CUTOFFS[1], CUTOFFS[2])  # 都落在冒烟日历的样本外窗口里
_TAMPERED: dict[dt.datetime, SimpleNamespace] = {}


def sym(k: int) -> str:
    return f"S{k:02d}/USDT:USDT"


def test_demean_scores_centers_each_decision_and_needs_two_members():
    scores = {0: 0.010, 1: 0.005, 2: 0.002}
    mean = math.fsum(scores.values()) / 3
    out = bt.demean_scores(scores)
    assert out == {j: value - mean for j, value in scores.items()}  # 手算：每个预测减去同一时点全部预测的均值
    assert abs(math.fsum(out.values())) < 1e-17 and out[0] > 0 > out[2]  # 截面均值为 0，排名不变
    assert scores == {0: 0.010, 1: 0.005, 2: 0.002}  # 不改动输入
    assert bt.demean_scores({0: 0.01}) is None and bt.demean_scores({}) is None  # 成员不足 2 个：当期不进入状态机
    assert bt.gross_and_net({0: 0.3, 1: -0.1, 2: 0.0}) == (pytest.approx(0.4), pytest.approx(0.2))
    assert bt.gross_and_net({}) == (0.0, 0.0)


def test_cap_net_exposure_moves_only_the_heavy_side_and_holds_the_cap_exactly():
    rng = np.random.default_rng(11)
    trimmed = 0
    for _ in range(400):
        weights = {j: float(v) for j, v in enumerate(rng.uniform(-1.0, 1.0, size=int(rng.integers(2, 40)))) if abs(v) > 1e-3}
        cap = float(rng.uniform(0.01, 2.0))
        out = bt.cap_net_exposure(weights, cap)
        net = bt.gross_and_net(weights)[1]
        if abs(net) <= cap:
            assert out == weights  # 未超标：原样返回
            continue
        heavy = 1.0 if net > 0.0 else -1.0
        assert all(out[j] == w for j, w in weights.items() if w * heavy < 0)  # 轻侧一个比特都不动
        assert all(out[j] * w > 0 for j, w in weights.items())  # 不翻转、不清零
        ratio = [out[j] / w for j, w in weights.items() if w * heavy > 0]
        assert max(ratio) - min(ratio) < 1e-12 and max(ratio) < 1.0  # 重侧等比缩小
        assert abs(bt.gross_and_net(out)[1]) <= cap  # 约束后 |L − S| 严格不超上限
        assert abs(abs(bt.gross_and_net(out)[1]) - cap) < 1e-12
        trimmed += 1
    assert trimmed > 200
    assert bt.cap_net_exposure({0: 0.6, 1: -0.2}, 0.20) == pytest.approx({0: 0.6 * 0.4 / 0.6, 1: -0.2})  # 手算：重侧 ×（轻侧 + 上限）/ 重侧
    assert bt.cap_net_exposure({0: 0.6, 1: -0.2}, None) == {0: 0.6, 1: -0.2}


def test_fit_gross_scales_every_weight_by_the_same_factor_and_trims_float_dust():
    weights = {0: 0.35, 1: -0.25, 2: 0.15, 3: 0.45}  # Σ|w| = 1.2 > 1：全部等比乘 1 / 1.2
    out = bt.fit_gross(weights, 1.0)
    assert bt.gross_and_net(out)[0] <= 1.0 and out == pytest.approx({0: 0.35 / 1.2, 1: -0.25 / 1.2, 2: 0.15 / 1.2, 3: 0.45 / 1.2}, rel=1e-12)
    assert bt.fit_gross({0: 0.1, 1: 0.2}, 1.0) == {0: 0.1, 1: 0.2} and bt.fit_gross({}, 1.0) == {}
    rng = np.random.default_rng(12)
    for _ in range(300):
        heavy = {j: float(v) for j, v in enumerate(rng.uniform(-2.0, 2.0, size=int(rng.integers(1, 50)))) if abs(v) > 1e-3}
        cap = float(rng.uniform(0.01, 2.0))
        scaled = bt.fit_gross(heavy, cap)
        ratio = [scaled[j] / w for j, w in heavy.items()]
        assert bt.gross_and_net(scaled)[0] <= cap and max(ratio) - min(ratio) < 1e-12


def test_vol_scale_uses_only_closed_daily_returns_and_clips_to_the_locked_band():
    rules = bt.TradingRules(portfolio_vol_target_ann=0.15)
    assert bt.vol_scale([], rules) == (1.0, 0, None)
    assert bt.vol_scale([1.0] * 14, rules) == (1.0, 14, None)  # 不足 15 个已闭合日收益：取 1，不计算波动
    assert bt.vol_scale([1.0] * 15, rules) == (1.0, 15, 0.0)  # 权益不动：波动为 0，取 1
    path = (1.0 + 0.05 * np.sin(np.arange(40) / 1.7)).tolist()
    scale, n_days, sigma = bt.vol_scale(path, rules)
    points = np.asarray(([rules.initial_equity] + path)[-(rules.portfolio_vol_lookback_days + 1):])  # 21 个点 = 20 个日收益
    assert points[0] == path[-21]  # 已闭合的日子足够多时用不到初始权益；不足 20 天时首日收益的前值才取初始权益
    returns = points[1:] / points[:-1] - 1.0
    assert n_days == 20 and sigma == float(returns.std(ddof=1)) * math.sqrt(365.0)  # 手算：样本标准差 × √365
    assert scale == float(np.clip(0.15 / sigma, 0.25, 1.0)) and 0.25 < scale < 1.0
    short = bt.TradingRules(portfolio_vol_target_ann=0.15, portfolio_vol_lookback_days=5, portfolio_vol_min_days=3)
    short_points = np.asarray(([rules.initial_equity] + path[-5:])[-6:])  # 不足 5 天：首日收益的前值取初始权益
    short_returns = short_points[1:] / short_points[:-1] - 1.0
    short_sigma = float(short_returns.std(ddof=1)) * math.sqrt(365.0)
    assert bt.vol_scale(path[-5:], short) == (float(np.clip(0.15 / short_sigma, 0.25, 1.0)), 5, short_sigma)
    assert bt.vol_scale(path[-2:], short) == (1.0, 2, None)  # 不足 3 天：取 1，不计算波动
    assert bt.vol_scale(path[-15:], rules)[1] == 15
    wild_points = np.concatenate([[1.0], [1.0, 1.5] * 10])  # 剧烈震荡：触到下限
    wild_returns = wild_points[1:] / wild_points[:-1] - 1.0
    assert bt.vol_scale([1.0, 1.5] * 10, rules) == (0.25, 20, float(wild_returns.std(ddof=1)) * math.sqrt(365.0))
    assert bt.vol_scale((1.0 + 0.0005 * np.sin(np.arange(20))).tolist(), rules)[0] == 1.0  # 波动远低于目标：触到上限，不放大
    assert bt.vol_scale([1.0, 0.0] * 10, rules) == (0.25, 20, None)  # 权益非正：波动没有定义，取最保守的下限
    assert bt.vol_scale([1.0] * 30, bt.TradingRules()) == (1.0, 0, None)  # 开关关闭
    five = np.asarray(path[-6:])  # 回看 5 天：只取最近 5 个日收益（首日前值是第 6 个点，不是初始权益）
    five_returns = five[1:] / five[:-1] - 1.0
    assert bt.vol_scale(path, short) == bt.vol_scale(path[-6:], short) and bt.vol_scale(path, short)[1] == 5
    assert bt.vol_scale(path, short)[2] == float(five_returns.std(ddof=1)) * math.sqrt(365.0)


def test_map_targets_runs_net_cap_then_vol_scaling_then_the_gross_cap_in_that_order():
    rules = bt.TradingRules(net_exposure_cap=0.20, portfolio_vol_target_ann=0.15)
    days = [1.0, 1.1] * 10  # 剧烈震荡：s_vol 触到下限 0.25
    scale, n_days, sigma = bt.vol_scale(days, rules)
    assert scale == 0.25 and n_days == 20
    initial = {0: 0.9, 1: 0.7, 2: -0.2}  # 多头 1.6、空头 0.2：净敞口 1.4 超上限
    final, info = bt.map_targets(initial, rules=rules, day_equity=days)
    capped = bt.cap_net_exposure(initial, 0.20)
    assert capped[2] == -0.2 and bt.gross_and_net(capped)[1] == pytest.approx(0.20)
    assert final == pytest.approx({j: w * scale for j, w in capped.items()}, rel=1e-12)
    assert (info["gross_before"], info["net_before"]) == (pytest.approx(1.8), pytest.approx(1.4))
    assert (info["gross_after"], info["net_after"]) == (pytest.approx(0.15), pytest.approx(0.05))
    assert (info["s_vol"], info["vol_days"], info["sigma"]) == (scale, n_days, sigma)
    wrong = bt.cap_net_exposure({j: w * scale for j, w in bt.fit_gross(initial, 1.0).items()}, 0.20)  # 先卡总杠杆再缩放
    assert bt.gross_and_net(wrong)[0] == pytest.approx(0.25) and bt.gross_and_net(wrong)[0] != pytest.approx(0.15)

# ======================================================================================
# 4. 交易映射的 4 个开关：账本里的手算对照与未来扰动
# ======================================================================================
def fills_of(result: bt.BacktestResult) -> list[tuple[str, str, float]]:
    return [(row["symbol"], row["kind"], row["weight"]) for row in result.fills.iter_rows(named=True)]


def test_cs_demean_centers_the_signals_and_carries_positions_when_fewer_than_two_members():
    dense = dense_of(bars(A, [100.0] * 12) + bars(B, [100.0] * 12) + bars(C, [100.0] * 12))
    pools, sigma = {MARCH: [A, B, C]}, w_sigma(0.05)

    def at(hour: int, values: list[tuple[str, float]]) -> bt.Predictions:
        return merge(*(predictions(dense, symbol, [hour], [value], [sigma]) for symbol, value in values))

    preds = merge(at(0, [(A, 0.010), (B, 0.005), (C, 0.002)]), at(4, [(A, 0.010)]), at(8, [(A, 0.002), (B, 0.010), (C, 0.002)]))
    window = dict(start=T0, end=T0 + 11 * HOUR)
    raw = bt.run_backtest(dense, pools, preds, bt.TradingRules(), COST, **window)
    demeaned = bt.run_backtest(dense, pools, preds, bt.TradingRules(signal_mode=bt.CS_DEMEAN), COST, **window)
    # 阶段九原样：A、B 的预测都高于开仓门槛 → 两个都做多，C 不动
    assert [(s, k) for s, k, _ in fills_of(raw)] == [(A, "open"), (B, "open")] and raw.trace is None
    # 去均值后 A = +0.00433 做多、B = −0.00067 在门槛内不动、C = −0.00367 做空；第 8 小时 A、C = −0.00267、B = +0.00533
    assert [(s, k) for s, k, _ in fills_of(demeaned)] == [(A, "open"), (C, "open"), (A, "reverse"), (B, "open")]
    assert [w for _, _, w in fills_of(demeaned)] == pytest.approx([0.05, -0.05, -0.05, 0.05])
    assert demeaned.trace["n_orders"].to_list() == [2, 0, 2]  # 第 4 小时只有 1 个有效预测：不进入状态机，持仓顺延、不发指令
    carried = demeaned.trace.row(1, named=True)
    assert (carried["gross_before"], carried["gross_after"], carried["net_after"]) == (pytest.approx(0.10), pytest.approx(0.10), pytest.approx(0.0))
    last = demeaned.ledger.row(-1, named=True)
    assert (last["n_long"], last["n_short"]) == (1, 2) and demeaned.identity_error < 1e-12


def test_net_exposure_cap_shrinks_only_the_heavy_side_inside_the_ledger():
    names = [sym(k) for k in range(8)]
    dense = dense_of([row for name in names for row in bars(name, [100.0] * 4)])
    pools, sigma = {MARCH: names}, w_sigma(0.10)
    preds = merge(*(predictions(dense, name, [0], [0.010 if k < 6 else -0.010], [sigma]) for k, name in enumerate(names)))
    result = bt.run_backtest(dense, pools, preds, bt.TradingRules(net_exposure_cap=0.20), COST, start=T0, end=T0 + 3 * HOUR)
    weights = dict(result.fills.select("symbol", "weight").iter_rows())
    longs, shorts = [weights[name] for name in names[:6]], [weights[name] for name in names[6:]]
    assert len(result.fills) == 8 and shorts == pytest.approx([-0.10, -0.10])  # 2 个空头：一个比特都没动
    assert longs == pytest.approx([0.10 * (0.20 + 0.20) / 0.60] * 6) and all(0 < value < 0.10 for value in longs)  # 6 个多头等比缩小
    assert abs(math.fsum(longs) - math.fsum(map(abs, shorts))) <= 0.20  # 约束后 |L − S| ≤ 0.20（严格）
    row = result.trace.row(0, named=True)
    assert (row["gross_before"], row["net_before"]) == (pytest.approx(0.80), pytest.approx(0.40))
    assert (row["gross_after"], row["net_after"]) == (pytest.approx(0.60), pytest.approx(0.20)) and row["net_after"] <= 0.20
    assert result.max_target_leverage == pytest.approx(0.60)
    evaluated = bt.evaluate(result, btc_ret={})
    assert evaluated["max_net_exposure"] <= 0.20 and evaluated["max_mtm_leverage"] == pytest.approx(0.60 / (1.0 - 0.60 * COST.fee_one_way))
    assert evaluated["vol_scale"] == {"n_decisions": 1, "n_scaled": 0, "min": 1.0, "median": 1.0, "mean": 1.0}


@pytest.mark.slow
def test_vol_scaling_inside_the_ledger_reads_only_the_days_closed_before_each_decision(world):
    rules = bt.TradingRules(**ALL_ON)
    result = bt.run_backtest(world.dense, world.universe.pools, fixed_predictions(world), rules, COST, start=OOS_START, end=OOS_END)
    closed, trace = result.ledger.filter(pl.col("timestamp").dt.hour() == 23), result.trace
    assert trace.height == result.counts["n_decisions"] == 62  # 2024-07-20 ~ 2024-09-19：每天一个 00:00 UTC 决策点
    assert trace["vol_days"].to_list() == [min(k, 20) for k in range(62)]  # 第 k 个决策点只看得到此前已闭合的 k 个自然日（最多 20 个）
    for hour, s_vol, n_days, sigma in zip(trace["hour_idx"], trace["s_vol"], trace["vol_days"], trace["sigma"], strict=True):
        decision = world.dense.time_of(int(hour))
        assert decision.hour == 0
        prior = closed.filter(pl.col("timestamp") < decision)["equity"].to_list()  # 决策之前各日 23:00 的权益
        assert n_days == min(len(prior), 20)  # 只取最近 20 个已闭合日收益
        assert (s_vol, n_days, sigma) == bt.vol_scale(prior, rules)  # 用账本逐个重算，逐位相同
    warmed = trace["vol_days"] >= rules.portfolio_vol_min_days
    assert int(warmed.sum()) == 62 - 15 and bool((trace["s_vol"].filter(~warmed) == 1.0).all()) and trace["sigma"].filter(~warmed).is_null().all()
    assert 0.25 <= trace["s_vol"].min() <= trace["s_vol"].max() <= 1.0
    stats = bt.evaluate(result, btc_ret={})["vol_scale"]
    assert stats["n_decisions"] == 62 and stats["n_scaled"] == int((trace["s_vol"] < 1.0).sum())
    assert stats["min"] == trace["s_vol"].min() and stats["mean"] == pytest.approx(trace["s_vol"].mean())

def test_mtm_state_reads_the_drifted_weight_while_the_phase9_target_state_holds():
    dense = dense_of(bars(A, [100.0] * 4 + [118.0] * 8))  # 第 1 小时以 100 成交，从第 4 小时起价格抬到 118
    pools = {MARCH: [A]}
    preds = merge(
        predictions(dense, A, [0, 4], [0.010, 0.010], [w_sigma(0.05)] * 2),
        predictions(dense, A, [8], [0.010], [w_sigma(0.025)]),  # 第 8 小时：波动上升，基础目标权重降到 0.025
    )
    window = dict(start=T0, end=T0 + 11 * HOUR)
    target = bt.run_backtest(dense, pools, preds, bt.TradingRules(), COST, **window)
    mtm = bt.run_backtest(dense, pools, preds, bt.TradingRules(weight_state_mode=bt.MTM), COST, **window)
    equity_dec = 1.0 - 0.05 * COST.fee_one_way + 0.05 / 100.0 * 18.0  # 第 8 小时决策时的权益：现金（扣建仓费）+ 浮动盈亏 = 1.00896
    drifted = 0.05 / 100.0 * 118.0 / equity_dec  # 盯市权重 = 数量 × 最新价 / 权益
    assert drifted == pytest.approx(0.0585, abs=1e-4) and abs(0.025 - drifted) > 0.03 >= abs(0.025 - 0.05)
    assert target.fills["kind"].to_list() == ["open"]  # 阶段九口径：状态机读目标权重 0.05，与新目标 0.025 之差没有超过防抖死区
    assert mtm.fills["kind"].to_list() == ["open", "resize"] and mtm.fills["weight"].to_list() == pytest.approx([0.05, 0.025])
    assert mtm.fills["time"].to_list() == [T0, T0 + 8 * HOUR]  # 决策之后的第一根 1H 开盘成交：第 0 小时建仓、第 8 小时调仓
    assert mtm.identity_error < 1e-12 and target.identity_error < 1e-12


def test_gross_leverage_cap_scales_ten_full_weights_down_to_one():
    names = [sym(k) for k in range(10)]
    dense = dense_of([row for name in names for row in bars(name, [100.0] * 4)])
    pools, sigma = {MARCH: names}, w_sigma(0.15)
    preds = merge(*(predictions(dense, name, [0], [0.010 if k < 5 else -0.010], [sigma]) for k, name in enumerate(names)))
    result = bt.run_backtest(dense, pools, preds, bt.TradingRules(**ALL_ON), COST, start=T0, end=T0 + 3 * HOUR)
    weights = sorted(result.fills["weight"].to_list(), key=abs)
    assert len(weights) == 10 and weights == pytest.approx([0.10] * 5 + [-0.10] * 5)  # 10 × 0.15 = 1.5 → 等比缩到 1.0
    assert result.max_target_leverage <= 1.0 and result.identity_error < 1e-12
    assert result.trace["gross_after"].to_list() == [pytest.approx(1.0)] and result.trace["net_after"].to_list() == [pytest.approx(0.0)]


def test_all_switches_on_respect_every_cap_and_keep_the_ledger_identity(world):
    result = bt.run_backtest(world.dense, world.universe.pools, fixed_predictions(world), bt.TradingRules(**ALL_ON), COST, start=OOS_START, end=OOS_END)
    trace = result.trace
    assert result.identity_error < 1e-12 and result.max_target_leverage <= 1.0 and result.counts["n_decisions"] == 62
    assert bool((trace["gross_after"] <= 1.0).all()) and bool((trace["net_after"].abs() <= 0.20).all())
    assert result.counts["n_fills"] > 20 and int(trace["n_orders"].sum()) == result.counts["n_orders"]  # 诊断表的指令数与账本对得上
    assert result.trace.schema == bt.TRACE_SCHEMA and list(result.trace.columns) == list(bt.TRACE_SCHEMA)


def cut(frame: pl.DataFrame, column: str, limit: Any, *, before: bool = True) -> pl.DataFrame:
    """按 ``column < limit``（``before=False`` 时不小于）截取一个账本 / 成交 / 诊断表。"""
    return frame.filter((pl.col(column) < limit) if before else (pl.col(column) >= limit))


def tampered_world(panel: pl.DataFrame, cutoff: dt.datetime) -> SimpleNamespace:
    if cutoff not in _TAMPERED:
        _TAMPERED[cutoff] = build_world(tamper(panel, cutoff))
    return _TAMPERED[cutoff]


@pytest.mark.parametrize("cutoff", LEDGER_CUTOFFS)
@pytest.mark.parametrize("name", (*P10_RULE_SETS, "all_on"))
@pytest.mark.slow
def test_tampering_the_future_leaves_the_mapping_before_the_cutoff_bit_identical(world, panel, cutoff: dt.datetime, name: str):
    rules = bt.TradingRules(**(ALL_ON if name == "all_on" else P10_RULE_SETS[name]))
    other, preds = tampered_world(panel, cutoff), fixed_predictions(world)  # 固定预测与行情无关：两边用同一份
    dense, edge = world.dense, world.dense.hour_index(cutoff)
    assert tuple(other.dense.symbols) == tuple(dense.symbols)
    assert nan_equal(dense.close[:, :edge], other.dense.close[:, :edge]) and not nan_equal(dense.close[:, edge:], other.dense.close[:, edge:])
    window = dict(start=OOS_START, end=OOS_END)
    left = bt.run_backtest(dense, world.universe.pools, preds, rules, COST, **window)
    right = bt.run_backtest(other.dense, other.universe.pools, preds, rules, COST, **window)
    before = left.ledger["timestamp"] < cutoff
    assert before.sum() > 100 and frame_digest(cut(left.ledger, "timestamp", cutoff)) == frame_digest(cut(right.ledger, "timestamp", cutoff))
    assert left.fills.filter(pl.col("time") < cutoff).height > 0  # 截断点之前的权益 / 成交：误差 = 0
    assert frame_digest(cut(left.fills, "time", cutoff)) == frame_digest(cut(right.fills, "time", cutoff))
    assert left.trace.filter(pl.col("hour_idx") < edge).height > 3
    assert frame_digest(cut(left.trace, "hour_idx", edge)) == frame_digest(cut(right.trace, "hour_idx", edge))
    assert frame_digest(cut(left.ledger, "timestamp", cutoff, before=False)) != frame_digest(cut(right.ledger, "timestamp", cutoff, before=False))


@pytest.mark.slow
def test_daily_decisions_happen_only_at_midnight_and_the_midnight_phase_equals_the_main_run(world):
    preds, dense, pools = fixed_predictions(world), world.dense, world.universe.pools
    rules, window = bt.TradingRules(**ALL_ON), dict(start=OOS_START, end=OOS_END)
    main = bt.run_backtest(dense, pools, preds, rules, COST, **window)
    assert all(dense.time_of(int(hour)).hour == 0 for hour in main.trace["hour_idx"]) and main.trace.height == 62
    midnight = bt.run_backtest(dense, pools, preds, rules, COST, phase_hours=(0,), **window)
    assert all(frame_digest(getattr(midnight, key)) == frame_digest(getattr(main, key)) for key in ("ledger", "fills", "trace"))
    four = bt.run_backtest(dense, pools, preds, rules, COST, phase_hours=(4,), **window)
    assert all(dense.time_of(int(hour)).hour == 4 for hour in four.trace["hour_idx"]) and frame_digest(four.ledger) != frame_digest(main.ledger)
    levels = bt.cost_levels(0.0008, (0.0005, 0.0008, 0.001, 0.0015), 0.0003, 0.0008)
    replayed = bt.replay(dense, pools, preds, rules, levels, base_tag="0.0800%", btc_ret={}, **window)
    assert replayed["phases"]["0"]["metrics"]["sharpe"] == replayed["levels"]["0.0800%"]["metrics"]["sharpe"]  # 00:00 相位就是主回测
    assert all("daily_returns" in level for level in replayed["levels"].values())  # 阶段十：5 档都带日收益
    plain = bt.TradingRules(decision_hours=24)  # 开关全关的 24H 决策仍是阶段九代码路径
    assert frame_digest(bt.run_backtest(dense, pools, preds, plain, COST, **window).ledger) == GOLDEN["ledger_daily"]
    assert frame_digest(bt.run_backtest(dense, pools, preds, plain, COST, phase_hours=(4,), **window).ledger) != GOLDEN["ledger_daily"]

# ======================================================================================
# 5. --reuse-preds：样本外预测复用的两道闸
# ======================================================================================
RIDGE = P10_DIR / "p10_ai_m_b1_ridge.yaml"
SEED_FILES = tuple(f"{name}_seed{seed}.{suffix}" for seed in (42, 1024, 2026) for name, suffix in (("predictions", "parquet"), ("ledger_base", "csv"), ("fills_base", "csv")))


def redirected(config: Path, root: Path, **changes: dict[str, Any]) -> dict[str, Any]:
    """把一份配置的输出目录指到临时目录，并可覆盖若干顶层段的键。"""
    cfg = copy.deepcopy(load_config(config))
    cfg["run"].update(output_dir=str(root / "outputs"), reports_dir=str(root / "reports"))
    for section, values in changes.items():
        cfg[section].update(copy.deepcopy(values))
    return cfg


class Recorder:
    """只记录 print 文本的控制台（不走 rich 的自动换行）。"""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, *items: Any, **_kwargs: Any) -> None:
        self.lines.append(" ".join(str(item) for item in items))


@pytest.mark.slow
def test_reuse_preds_reproduces_the_full_run_bit_for_bit_without_retraining(tmp_path: Path):
    cfg = redirected(RIDGE, tmp_path)
    trained = ai.run_indep_ai(cfg, smoke=True, console=quiet())
    source = tmp_path / "outputs" / "smoke_ridge"
    console = Recorder()
    reused = ai.run_indep_ai(cfg, smoke=True, console=console, reuse_preds=source)
    assert sum("未重新训练" in line for line in console.lines) == 3 and not any("拟合" in line for line in console.lines)
    assert "六段配置逐键一致" in " ".join(console.lines) and "reused_predictions_from" not in trained
    info = reused["reused_predictions_from"]
    assert {key: info[key] for key in ("dir", "run_id", "created_at", "n_predictions_per_seed", "config_sections")} == {
        "dir": source.as_posix(), "run_id": "smoke_ridge", "created_at": trained["created_at"],
        "n_predictions_per_seed": trained["inventory"]["totals"]["test"]["n_windows"], "config_sections": list(ai.REUSE_SECTIONS),
    }
    # 阶段二十二-FIX P0-3：登记里显式区分训练配置与执行配置（同一份执行参数回放：没有差异）
    assert info["mode"] == ai.REUSE_MODE == "frozen_predictions_replay" and info["execution_differences"] == {}
    assert info["train_config"]["model"]["kind"] == "ridge" and info["train_config"]["cost_aware"] is None and info["train_config"]["training_cost"] is None
    assert info["eval_config"]["fee_one_way"] == 0.0008 and isinstance(info["eval_config"]["rules"], dict)
    assert ai.REUSE_SECTIONS == ("data", "universe", "folds", "window", "model", "seeds")

    def stable(summary: dict[str, Any]) -> str:
        return json_digest({key: value for key, value in stable_summary(summary).items() if key != "reused_predictions_from"})

    assert stable(reused) == stable(trained)  # 复用与完整重跑逐位相同（只多一行来源登记）
    saved = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    assert saved["reused_predictions_from"] == reused["reused_predictions_from"]  # 落盘的汇总同样登记了来源
    assert "样本外预测：复用" in rp.summary_markdown(saved)
    assert sorted(path.name for path in source.iterdir()) == sorted((*SEED_FILES, "summary.json", "summary.md", "config_snapshot.yaml"))


@pytest.mark.slow
def test_reuse_preds_refuses_any_change_in_the_six_locked_config_sections(tmp_path: Path):
    cfg = redirected(RIDGE, tmp_path)
    ai.run_indep_ai(cfg, smoke=True, console=quiet())
    source = tmp_path / "outputs" / "smoke_ridge"
    ai.check_reuse_config(ai.load_params(cfg), source)  # 六段一致：放行
    ai.check_reuse_config(ai.load_params(load_config(P10_DIR / "p9_ai_b1_ridge.yaml")), source)  # 没写 label_mode 的旧配置 = 显式 absolute
    for section, change in (
        ("window", {"label_mode": "cs_residual"}), ("model", {"params": {"alpha": 10.0}}), ("data", {"btc_symbol": "ETH/USDT:USDT"}),
        ("universe", {"top_n": 15}), ("folds", {"val_days": 20}), ("run", {"seeds": [42, 7, 2026]}),
    ):
        changed = redirected(RIDGE, tmp_path, **{section: change})
        with pytest.raises(ValueError, match="--reuse-preds 拒绝") as refused:
            ai.check_reuse_config(ai.load_params(changed), source)
        assert any(key in str(refused.value) for key in ("label_mode", "alpha", "btc_symbol", "top_n", "val_days", "seeds")), section
    with pytest.raises(ValueError, match="--reuse-preds 拒绝"):
        ai.run_indep_ai(redirected(RIDGE, tmp_path, window={"label_mode": "cs_residual"}), smoke=True, console=quiet(), reuse_preds=source)
    (tmp_path / "no_snapshot").mkdir()
    with pytest.raises(ValueError, match="没有 config_snapshot.yaml"):
        ai.check_reuse_config(ai.load_params(cfg), tmp_path / "no_snapshot")


@pytest.mark.slow
def test_reuse_preds_refuses_incomplete_or_mismatched_prediction_files(tmp_path: Path):
    cfg = redirected(RIDGE, tmp_path)
    ai.run_indep_ai(cfg, smoke=True, console=quiet())
    source = tmp_path / "outputs" / "smoke_ridge"
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    reused, info = ai.load_reused_predictions(world, params, source, smoke=True)
    published = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    assert sorted(reused) == [42, 1024, 2026] and info["run_id"] == "smoke_ridge"
    for seed in reused:
        part = reused[seed]
        frame = pl.read_parquet(source / f"predictions_seed{seed}.parquet")
        assert part["rows"].size == info["n_predictions_per_seed"] == frame.height and np.isfinite(part["pred"]).all()
        assert np.array_equal(part["pred"], frame["y_hat"].to_numpy()) and part["fold_ids"].dtype == np.int32
        assert part["training"] == published["runs"][str(seed)]["training"]["folds"]  # 逐折训练诊断照抄源运行
    with pytest.raises(ValueError, match="另一类运行"):
        ai.load_reused_predictions(world, params, source, smoke=False)  # 冒烟预测不能用于正式运行
    frame = pl.read_parquet(source / "predictions_seed1024.parquet")
    at = pl.int_range(pl.len()) == int(np.flatnonzero(np.isfinite(frame["y_true"].to_numpy()))[0])

    def rewrite(expression: pl.Expr, column: str) -> Any:
        return lambda folder: frame.with_columns(expression.alias(column)).write_parquet(folder / "predictions_seed1024.parquet")

    cases: dict[str, tuple[Any, str]] = {  # 文件名 → (破坏方式, 报错里必须出现的字样)
        "missing": (lambda folder: (folder / "predictions_seed1024.parquet").unlink(), "缺少"),
        "nan": (rewrite(pl.when(at).then(float("nan")).otherwise(pl.col("y_hat")), "y_hat"), "非有限值"),
        "rows": (lambda folder: frame.head(-1).write_parquet(folder / "predictions_seed1024.parquet"), "行数"),
        "label": (rewrite(pl.when(at).then(pl.col("y_true") + 1.0).otherwise(pl.col("y_true")), "y_true"), "真实标签"),
        "stamps": (rewrite(pl.col("timestamp").reverse(), "timestamp"), "决策时点"),
        "names": (rewrite(pl.col("symbol").reverse(), "symbol"), "合约顺序"),
        "folds": (rewrite(1 - pl.col("fold"), "fold"), "折号"),
        "columns": (lambda folder: frame.drop("sigma_day").write_parquet(folder / "predictions_seed1024.parquet"), "读不出"),
        "summary": (lambda folder: (folder / "summary.json").unlink(), "没有 summary.json"),
    }
    for name, (mutate, word) in cases.items():
        folder = tmp_path / name
        shutil.copytree(source, folder)
        mutate(folder)
        with pytest.raises(ValueError, match="--reuse-preds 拒绝") as refused:
            ai.load_reused_predictions(world, params, folder, smoke=True)
        assert word in str(refused.value), name


P9_N2_OUTPUTS = REPO_ROOT / "outputs" / "p9_ai_n2_tcn100k"


@pytest.mark.skipif(not (P9_N2_OUTPUTS / "config_snapshot.yaml").exists(), reason="本机没有阶段九 N2 的运行目录 outputs/p9_ai_n2_tcn100k")
def test_the_locked_m_n2_config_matches_the_phase9_n2_run_and_the_residual_one_does_not():
    ai.check_reuse_config(ai.load_params(load_config(P10_DIR / "p10_ai_m_n2_tcn100k.yaml")), P9_N2_OUTPUTS)  # 只改交易映射：放行
    with pytest.raises(ValueError, match="label_mode"):
        ai.check_reuse_config(ai.load_params(load_config(P10_DIR / "p10_ai_r_n2_tcn100k.yaml")), P9_N2_OUTPUTS)  # 残差标签换了训练目标：拒绝
    smaller = REPO_ROOT / "outputs" / "p9_ai_n1_tcn30k"
    if (smaller / "config_snapshot.yaml").exists():  # 换了模型宽度（30k 通道）：拒绝
        with pytest.raises(ValueError, match="model.channels"):
            ai.check_reuse_config(ai.load_params(load_config(P10_DIR / "p10_ai_m_n2_tcn100k.yaml")), smaller)


@pytest.mark.slow
def test_runner_cli_passes_reuse_preds_through_and_fails_loudly_on_a_mismatch(tmp_path: Path):
    config = tmp_path / "ridge.yaml"
    config.write_text(yaml.safe_dump(redirected(RIDGE, tmp_path), allow_unicode=True), encoding="utf-8")
    assert ai_cli(["--config", str(config), "--smoke-test"]) == 0
    source = tmp_path / "outputs" / "smoke_ridge"
    assert ai_cli(["--config", str(config), "--smoke-test", "--reuse-preds", str(source)]) == 0
    saved = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    assert saved["reused_predictions_from"]["run_id"] == "smoke_ridge" and not (tmp_path / "reports").exists()
    changed = tmp_path / "residual.yaml"
    changed.write_text(yaml.safe_dump(redirected(RIDGE, tmp_path, window={"label_mode": "cs_residual"}), allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="--reuse-preds 拒绝"):  # 非零退出：不会带着另一套标签的预测继续跑
        ai_cli(["--config", str(changed), "--smoke-test", "--reuse-preds", str(source)])


# ======================================================================================
# 6. 冒烟、窗口标注与报告抬头
# ======================================================================================
@pytest.mark.slow
def test_all_switch_smoke_writes_only_outputs_and_skips_the_research_window_note(tmp_path: Path):
    pytest.importorskip("lightgbm")
    summary = ai.run_indep_ai(redirected(P10_DIR / "p10_ai_r_b2_lgbm.yaml", tmp_path), smoke=True, console=quiet())
    out = tmp_path / "outputs" / "smoke_lgbm"
    assert sorted(path.name for path in out.iterdir()) == sorted((*SEED_FILES, "summary.json", "summary.md", "config_snapshot.yaml"))
    assert not (tmp_path / "reports").exists()  # 冒烟不写 reports/
    assert summary["smoke"] is True and summary["stage"] == ai.STAGE_P10 == "阶段十独立 AI 线 Round 1.5"
    assert summary["label_mode"] == "cs_residual" and summary["mapping"] == LOCKED_TRADING
    base = summary["runs"]["42"]["levels"]["0.1000%"]
    assert base["max_net_exposure"] <= 0.20 and base["max_mtm_leverage"] > 0 and base["vol_scale"]["n_decisions"] == base["counts"]["n_decisions"]
    risk = summary["aggregate"]["levels"]["0.0800%"]["risk"]
    assert set(risk) == {"max_mtm_leverage", "max_target_leverage", "max_net_exposure", "s_vol_min", "s_vol_mean"}
    assert "rmse_residual" in summary["aggregate"]["diagnostics"] and "rank_ic_residual" in summary["runs"]["42"]["diagnostics"]["global"]
    lines = rp.summary_header(summary)
    assert "阶段十独立 AI 线 Round 1.5" in lines[0] and any(line.startswith("- 标签口径：") for line in lines)
    assert not any(line.startswith("- 窗口性质") for line in lines)  # 冒烟不标历史研究对照窗
    assert_tables_well_formed(rp.summary_markdown(summary))
    markdown = rp.summary_markdown(summary)
    for label in ("盯市名义杠杆最高（逐小时 Σ abs(持仓 × 最新价) / 权益）", "约束后净敞口绝对值最高（Σ 多 − Σ 空；上限 0.20）", "组合波动缩放 s_vol", "24H 决策点数 / 发出指令 / 成交"):
        assert label in markdown, label
    assert "标签 cs_residual（单时间戳横截面去均值）；" in summary["config_line"] and "交易映射：24H 决策" in summary["config_line"]


@pytest.mark.slow
def test_formal_headers_note_the_research_window_label_and_reuse_source(tmp_path: Path):
    mapping = ai.run_indep_ai(redirected(RIDGE, tmp_path), smoke=True, console=quiet())
    residual = ai.run_indep_ai(redirected(RIDGE, tmp_path, window={"label_mode": "cs_residual"}), smoke=True, console=quiet())
    formal = ai.load_params(load_config(P10_DIR / "p10_ai_m_b1_ridge.yaml"))
    window = {
        "panel_start": formal.data_start.isoformat(), "panel_end": formal.data_end.isoformat(),
        "oos_start": formal.folds.oos_start.isoformat(), "oos_end": formal.folds.oos_end.isoformat(), "n_days": formal.n_days,
        "n_months": 12 * formal.folds.test_months, "n_folds": formal.folds.n_folds, "n_test_windows": 1,
    }

    def formalize(summary: dict[str, Any], run_id: str, **extra: Any) -> list[str]:
        return rp.summary_header({**summary, "smoke": False, "run_id": run_id, "window": window, **extra})

    lines = formalize(mapping, "p10_ai_m_b1_ridge")
    where = next(k for k, line in enumerate(lines) if line.startswith("- 面板读取"))
    assert lines[where + 1] == f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}" and "历史研究对照窗" in lines[where + 1]  # 紧跟窗口一行
    assert lines[0] == f"# {mapping['run_name']} — 阶段十独立 AI 线 Round 1.5样本外报告（{mapping['model']['label']}）"
    assert not any(line.startswith(("- 标签口径", "- 样本外预测")) for line in lines)
    assert not any(line.startswith("- 窗口性质") for line in rp.summary_header(mapping))  # 同一份汇总标成冒烟就没有这一行
    reused = {"dir": "outputs/p9_ai_n2_tcn100k", "run_id": "p9_ai_n2_tcn100k", "n_predictions_per_seed": 12345, "config_sections": list(ai.REUSE_SECTIONS)}
    lines = formalize(residual, "p10_ai_r_n2_tcn100k", reused_predictions_from=reused)
    assert [line.split("：")[0] for line in lines[where + 1 : where + 4]] == ["- 窗口性质", "- 标签口径", "- 样本外预测"]
    assert "`outputs/p9_ai_n2_tcn100k`（run_id `p9_ai_n2_tcn100k`）" in lines[where + 3] and "12,345 行预测完整" in lines[where + 3]
    for summary, run_id in ((mapping, "p10_ai_m_b1_ridge"), (residual, "p10_ai_r_b2_lgbm")):
        report = {**summary, "smoke": False, "run_id": run_id, "window": window, "reused_predictions_from": reused}
        assert_tables_well_formed(rp.summary_markdown(report))
    residual_markdown = rp.summary_markdown({**residual, "window": window})
    for label in ("RankIC（对残差标签", "RMSE（对残差标签）"):
        assert label in residual_markdown, label
    assert label not in rp.summary_markdown({**mapping, "window": window})  # absolute 标签的运行没有残差诊断行
    plain = ai.run_indep_ai(redirected(P10_DIR / "p9_ai_b1_ridge.yaml", tmp_path), smoke=True, console=quiet())
    lines = rp.summary_header(plain)
    assert "— 阶段九独立 AI 线首轮样本外报告" in lines[0] and not any(line.startswith(("- 窗口性质", "- 标签口径", "- 样本外预测")) for line in lines)
    assert "交易映射：4H 决策，开仓/反手门槛" in plain["config_line"] and "cs_demean" not in plain["config_line"]


@pytest.mark.slow
def test_ledger_section_reads_the_base_cost_level_not_the_first_one(tmp_path: Path):
    summary = ai.run_indep_ai(redirected(RIDGE, tmp_path), smoke=True, console=quiet())
    base = summary["cost"]["base_tag"]
    assert next(iter(summary["runs"]["42"]["levels"])) == "0.0500%" != base  # 成本档顺序以 0.05% 开头：第一档不是基准档
    orders = sorted(run["levels"][base]["counts"]["n_orders"] for run in summary["runs"].values())
    for run in summary["runs"].values():  # 让第一档的执行统计与基准档明显不同
        run["levels"]["0.0500%"]["counts"].update(n_orders=1, n_fills=1)
        run["levels"]["0.0500%"]["max_mtm_leverage"] = 9.0
    markdown = rp.summary_markdown(summary)
    row = next(line for line in markdown.splitlines() if line.startswith("| 24H 决策点数 / 发出指令 / 成交"))
    span = f"{orders[0]}" if orders[0] == orders[-1] else f"{orders[0]} ~ {orders[-1]}"
    assert row.split(" | ")[1].rstrip(" |") == f"62 / {span} / {span}" and "9.0000" not in markdown


# ======================================================================================
# 7. 横向对比：三条预登记裁决、配对区块重采样、与纯规则 T3_ASVOL 的互补
# ======================================================================================
P9 = test_phase9_indep_ai  # 复用阶段九测试的造数工具（同一套合成日历与纯规则入库汇总）
P9_RUNS = tuple((code, run_id) for code, run_id in cp.AI_RUNS if code in cp.P10_ORIGINALS.values())
LEVELS_5 = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
FACTORS = dict(zip(LEVELS_5, (1.1, 1.0, 0.9, 0.7, 1.15), strict=True))
HOURS = ("0", "4", "8", "12", "16", "20")
SEEDS = (42, 1024, 2026)
# 数值是构造的：各给 3 个种子的 (基准档净夏普, 0.10% 档净夏普, 年化波动, 盯市杠杆最高, 0.10% 档日线最大回撤) 与一个 BTC beta
NUMBERS: dict[str, dict[str, Any]] = {
    "B1": dict(base=(0.40, 0.40, 0.40), stress=(0.30, 0.30, 0.30), vol=(0.45, 0.45, 0.45), lev=(1.46, 1.46, 1.46), mdd=(-0.20, -0.20, -0.20), beta=0.20),
    "B2": dict(base=(0.43, 0.43, 0.35), stress=(0.30, 0.30, 0.20), vol=(0.37, 0.37, 0.37), lev=(1.65, 1.77, 1.62), mdd=(-0.22, -0.22, -0.22), beta=-0.05),
    "B3": dict(base=(0.70, 0.64, 0.27), stress=(0.55, 0.50, 0.15), vol=(0.36, 0.36, 0.36), lev=(1.74, 1.62, 1.72), mdd=(-0.38, -0.38, -0.38), beta=-0.12),
    "N2": dict(base=(-0.76, -0.95, -0.69), stress=(-0.90, -1.10, -0.80), vol=(0.63, 0.63, 0.63), lev=(2.88, 1.82, 2.70), mdd=(-0.40, -0.40, -0.40), beta=0.14),
    "M_B1": dict(base=(0.30, 0.35, 0.40), stress=(0.20, 0.25, 0.30), vol=(0.12, 0.13, 0.12), lev=(0.60, 0.65, 0.62), mdd=(-0.05, -0.05, -0.05), beta=0.05),
    "M_B2": dict(base=(0.60, 0.65, 0.70), stress=(0.50, 0.55, 0.60), vol=(0.15, 0.16, 0.15), lev=(0.80, 0.85, 0.83), mdd=(-0.10, -0.12, -0.11), beta=0.05),
    "M_B3": dict(base=(0.62, 0.66, 0.70), stress=(0.50, 0.55, 0.58), vol=(0.20, 0.21, 0.23), lev=(0.90, 0.95, 0.93), mdd=(-0.18, -0.20, -0.22), beta=0.02),
    "M_N2": dict(base=(0.15, 0.20, 0.25), stress=(0.05, 0.10, 0.15), vol=(0.10, 0.10, 0.10), lev=(1.40, 1.45, 1.50), mdd=(-0.08, -0.08, -0.08), beta=0.08),
    "R_B2": dict(base=(0.70, 0.75, 0.80), stress=(0.50, 0.55, 0.60), vol=(0.16, 0.17, 0.16), lev=(0.85, 0.90, 0.88), mdd=(-0.11, -0.12, -0.13), beta=0.03),
    "R_B3": dict(base=(0.55, 0.60, 0.65), stress=(0.45, 0.50, 0.55), vol=(0.19, 0.20, 0.21), lev=(0.95, 1.00, 0.98), mdd=(-0.15, -0.16, -0.17), beta=0.01),
    "R_N2": dict(base=(0.55, 0.60, 0.65), stress=(0.45, 0.50, 0.55), vol=(0.18, 0.19, 0.20), lev=(1.20, 1.25, 1.40), mdd=(-0.12, -0.13, -0.14), beta=0.04),
}
PASSED = ["M_B2", "R_B2", "R_B3"]  # M_B3 只在最差种子的波动上超限，R_N2 只在最差种子的杠杆上超限
REPAIR_CHECKS = {"m_n2_base_sharpe_positive", "m_n2_abs_btc_beta_within_cap", "m_b3_stress_daily_mdd", "m_b3_base_sharpe"}
BASELINE_CHECKS = {
    "median_sharpe_base", "two_thirds_seeds_positive_base", "median_sharpe_stress_positive", "median_daily_mdd_stress",
    "all_six_phases_positive", "ann_vol_within_ceiling_every_seed", "mtm_leverage_within_ceiling_every_seed",
}


def _write_model(root: Path, code: str, run_id: str, rng: np.random.Generator, *, scale: float = 1.0) -> None:
    """一场 AI 运行的入库汇总（数值是构造的）。阶段九参照不带阶段十的键、只有基准档带日收益；阶段十七场带 mapping / label_mode、
    逐种子的风控统计，且 5 档都带日收益。"""
    config, phase10 = load_config(P10_DIR / f"{run_id}.yaml"), code in dict(cp.P10_RUNS)
    spec = {key: tuple(scale * value for value in values) if isinstance(values, tuple) else values for key, values in NUMBERS[code].items()}
    runs = {}
    for seed, base, stress, vol, lev, mdd in zip(SEEDS, spec["base"], spec["stress"], spec["vol"], spec["lev"], spec["mdd"], strict=True):
        levels = {}
        for tag, factor in FACTORS.items():
            target = (stress if tag == cp.STRESS_TAG else base) * factor
            raw = 1.5 * P9.T3_RETURNS + rng.normal(0.0, 0.004, len(P9.DATES))  # 与纯规则共享一段日收益，其余是噪声
            returns = 0.004 * ((raw - raw.mean()) / raw.std(ddof=1) + target / math.sqrt(365.0))  # 日波动 0.4%，净夏普恰为 target
            metrics = {**P9.METRIC_VALUES, "sharpe": target, "ann_vol": vol, "max_drawdown": mdd, "realized_btc_beta": spec["beta"]}
            level: dict[str, Any] = {
                "metrics": metrics, **{group: dict(values) for group, values in P9.GROUPS.items()}, "identity_error": 1e-16,
                "max_mtm_leverage": lev, "max_target_leverage": min(lev, 1.0),
            }
            if phase10 or tag == cp.BASE_TAG:
                level.update(daily_dates=list(P9.DATES), daily_returns=returns.tolist())
            if phase10:
                level.update(max_net_exposure=0.19, vol_scale={"n_decisions": 1096, "n_scaled": 0, "min": 1.0, "median": 1.0, "mean": 1.0})
            levels[tag] = level
        runs[str(seed)] = {
            "levels": levels, "diagnostics": {"global": {}, "folds": []}, "training": {"folds": [{"fold": k} for k in range(3)]},
            "phases": {hour: {"metrics": {"sharpe": abs(base) * float(rng.uniform(0.6, 1.4))}} for hour in HOURS},
        }

    def aggregate(tag: str) -> dict[str, Any]:
        blocks = [runs[seed]["levels"][tag] for seed in runs]
        out = {group: {key: P9._agg([block[group][key] for block in blocks]) for key in values} for group, values in P9.GROUPS.items()}
        out["metrics"] = {key: P9._agg([block["metrics"][key] for block in blocks]) for key in blocks[0]["metrics"]}
        if phase10:
            out["risk"] = {key: P9._agg([block[key] for block in blocks]) for key in ("max_mtm_leverage", "max_target_leverage", "max_net_exposure")}
        return out

    diagnostics = {key: P9._agg([0.01, 0.02, 0.03]) for key in ("mean_rank_ic", "icir", "ic_t_stat", "rmse")}
    if code.startswith("R_"):
        diagnostics.update(mean_rank_ic_residual=P9._agg([0.01, 0.02, 0.03]), rmse_residual=P9._agg([0.10, 0.11, 0.12]))
    summary: dict[str, Any] = {
        "run_id": run_id, "run_name": run_id, "smoke": False, "created_at": "2026-12-13T00:00:00+00:00", "seeds": list(SEEDS), "median_seed": 1024,
        "window": {"oos_start": P9.FORMAL.folds.oos_start.isoformat(), "oos_end": P9.FORMAL.folds.oos_end.isoformat(), "n_days": 1096},
        "cost": {"order": list(LEVELS_5), "base_tag": cp.BASE_TAG}, "phase_order": list(HOURS),
        "model": {"kind": config["model"]["kind"], "label": code, "detail": "fixture", "n_params": 1, "params": config["model"]["params"]},
        "aggregate": {
            "levels": {tag: aggregate(tag) for tag in LEVELS_5},
            "phases": {hour: {"metrics": {"sharpe": P9._agg([runs[seed]["phases"][hour]["metrics"]["sharpe"] for seed in runs])}} for hour in HOURS},
            "diagnostics": diagnostics,
            "yearly": [{"period": period, "n_days": size, "nav": P9._stats(1.1)} for period, size in zip(cp.PERIODS, (31, 366, 365, 334), strict=True)],
        },
        "runs": runs,
    }
    if phase10:
        summary.update(stage=ai.STAGE_P10, mapping=dict(LOCKED_TRADING), label_mode="cs_residual" if code.startswith("R_") else None)
    if code == "M_N2":
        summary["reused_predictions_from"] = {
            "dir": "outputs/p9_ai_n2_tcn100k", "run_id": "p9_ai_n2_tcn100k", "n_predictions_per_seed": 1, "config_sections": list(ai.REUSE_SECTIONS),
        }
    P9._write_json(root / cp.AI_DIR / run_id / "summary.json", summary)


def _landed(root: Path, *, scale: float = 1.0) -> Path:
    """一个「阶段十七场 + 阶段九四场参照 + 纯规则 T3_ASVOL / T3 都已入库」的临时仓库。"""
    rng = np.random.default_rng(3)
    for run in cp.RULE_RUNS:
        if run.code in dict(cp.P10_RULES):
            P9._write_rule(root, run, P9.T3_NAV if run.code == "T3" else P9.T3_NAV**0.8)
    for code, run_id in (*P9_RUNS, *cp.P10_RUNS):
        _write_model(root, code, run_id, rng, scale=scale)
    return root


@pytest.fixture()
def landed(tmp_path: Path) -> Path:
    return _landed(tmp_path)


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_registered_verdicts_sit_on_hand_computed_values(landed: Path):
    data = cp.build_p10_comparison(landed, gate_1="passed", gate_1_note="999 passed")["data"]
    assert data["codes"] == [code for code, _ in cp.P10_RUNS] and data["mapping"] == LOCKED_TRADING and data["strongest"] == "R_B2"
    assert data["groups"] == {"M": ["M_B1", "M_B2", "M_B3", "M_N2"], "R": ["R_B2", "R_B3", "R_N2"]}
    repair, values = data["verdicts"]["mapping_repair"], data["verdicts"]["mapping_repair"]["values"]
    assert repair["passed"] and set(repair["checks"]) == REPAIR_CHECKS and all(repair["checks"].values())
    assert values["n2_sharpe_base"] == pytest.approx(-0.76) and values["m_n2_sharpe_base"] == pytest.approx(0.20)  # 由负转正
    assert values["n2_btc_beta"] == pytest.approx(0.14) and values["m_n2_btc_beta"] == pytest.approx(0.08) and values["beta_cap"] == 0.15
    assert values["b3_daily_mdd_stress"] == pytest.approx(-0.38) and values["m_b3_daily_mdd_stress"] == pytest.approx(-0.20) and values["mdd_floor"] == 0.25
    assert values["b3_sharpe_floor"] == 0.60 <= values["m_b3_sharpe_base"] == pytest.approx(0.66)
    baseline = data["verdicts"]["valid_baseline"]
    assert baseline["passed"] == PASSED and baseline["n_passed"] == 3 and set(baseline["models"]) == set(data["codes"])
    assert all(set(item["checks"]) == BASELINE_CHECKS for item in baseline["models"].values())
    failed = {code: [key for key, ok in item["checks"].items() if not ok] for code, item in baseline["models"].items()}
    assert failed == {  # 逐项手算：每场只在列出的那一项（或两项）上不达标
        "M_B1": ["median_sharpe_base"], "M_B2": [], "M_B3": ["ann_vol_within_ceiling_every_seed"],
        "M_N2": ["median_sharpe_base", "mtm_leverage_within_ceiling_every_seed"], "R_B2": [], "R_B3": [],
        "R_N2": ["mtm_leverage_within_ceiling_every_seed"],
    }
    on_medians = {code: item["passed_on_seed_medians"] for code, item in baseline["models"].items()}
    assert on_medians == {**dict.fromkeys(data["codes"], True), "M_B1": False, "M_N2": False}  # 波动 / 杠杆改按种子中位数判定
    assert baseline["models"]["M_B3"]["values"]["ann_vol"] == {"median": 0.21, "min": 0.20, "max": 0.23, "n": 3}
    assert baseline["models"]["M_B3"]["values"]["vol_ceiling"] == 0.22 and baseline["models"]["M_B2"]["values"]["n_seeds_needed"] == 2
    assert baseline["models"]["R_N2"]["values"]["max_mtm_leverage"] == {"median": 1.25, "min": 1.20, "max": 1.40, "n": 3}
    gain = data["verdicts"]["residual_gain"]
    assert gain["n_pairs"] == 3 and [item["residual"] for item in gain["pairs"].values()] == ["R_B2", "R_B3", "R_N2"]
    assert gain["pairs"]["N2"]["mapping"] == "M_N2"
    assert gain["pairs"]["B2"]["base"]["gain"] == pytest.approx(0.10) and gain["pairs"]["B3"]["base"]["gain"] == pytest.approx(-0.06)
    assert gain["pairs"]["N2"]["base"]["gain"] == pytest.approx(0.40) and gain["pairs"]["B2"]["stress"]["gain"] == pytest.approx(0.0, abs=1e-12)
    assert gain["summary"]["base"]["n_positive"] == 2 and gain["summary"]["stress"]["n_positive"] == 1
    assert gain["summary"]["stress"]["n_positive_and_excluding_zero"] <= gain["summary"]["stress"]["n_ci_excluding_zero"] <= 3
    for item in gain["pairs"].values():
        for label, tag in (("base", cp.BASE_TAG), ("stress", cp.STRESS_TAG)):
            boot = item[label]["bootstrap"]
            assert item[label]["tag"] == tag and boot["point"] == pytest.approx(item[label]["gain"]) and boot["n_days"] == 1096
            assert (boot["block_days"], boot["n_boot"], boot["seed"], boot["confidence"], boot["n_series"]) == (10, 1000, 42, 0.90, 6)
            assert item[label]["positive_and_excludes_zero"] == (boot["point"] > 0.0 and boot["excludes_zero"])
    changes = data["mapping_vs_phase9"]
    assert changes["M_N2"]["original"] == "N2" and changes["M_N2"]["run_id"] == "p10_ai_m_n2_tcn100k" and set(changes) == set(cp.P10_ORIGINALS)
    cell = changes["M_N2"][cp.BASE_TAG]
    assert cell["sharpe"] == pytest.approx({"before": -0.76, "after": 0.20, "delta": 0.96})
    assert cell["max_mtm_leverage"] == pytest.approx({"before": 2.70, "after": 1.45, "delta": -1.25})
    assert changes["M_B3"][cp.STRESS_TAG]["max_drawdown"] == pytest.approx({"before": -0.38, "after": -0.20, "delta": 0.18})
    assert set(changes["M_B3"][cp.STRESS_TAG]) == {
        "sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "monthly_one_way_turnover", "realized_btc_beta", "max_mtm_leverage",
    }
    assert data["runs"]["M_N2"]["reused_predictions_from"]["run_id"] == "p9_ai_n2_tcn100k" and data["runs"]["R_N2"]["reused_predictions_from"] is None
    assert data["runs"]["R_B2"]["label_mode"] == "cs_residual" and data["originals"]["N2"]["mapping"] is None
    assert data["thresholds"]["valid_baseline"] == {"sharpe_floor": 0.50, "mdd_ceiling": 0.25, "vol_ceiling": 0.22, "leverage_ceiling": 1.30}
    assert data["thresholds"]["blend"] == {"lookback": 20, "min_days": 15} and data["thresholds"]["bootstrap"] == {"block_days": 10, "n_boot": 1000, "seed": 42, "confidence": 0.90}
    assert set(data["flat_stretch"]) == {*data["codes"], *data["originals"]}  # 空仓期：只读描述，直接取自已入库的基准档日收益
    assert data["flat_stretch"]["R_B2"]["1024"] == {"leading_flat_days": 0, "first_traded_day": P9.DATES[0], "flat_days": 0, "n_days": 1096}
    assert (cp.MAPPING_BETA_CAP, cp.MAPPING_MDD_FLOOR, cp.MAPPING_B3_SHARPE_FLOOR) == (0.15, 0.25, 0.60)
    assert (cp.VALID_SHARPE_FLOOR, cp.VALID_MDD_CEILING, cp.R15_VOL_CEILING, cp.R15_LEVERAGE_CEILING) == (0.50, 0.25, 0.22, 1.30)


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_complementarity_with_the_rule_benchmark_and_the_equal_volatility_blend(landed: Path):
    data = cp.build_p10_comparison(landed)["data"]
    comp = data["complementarity"]
    anchor = "T3_ASVOL"
    assert comp["n_days"] == 1096 and comp["names"] == [*data["codes"], anchor, "T3"]
    assert comp["source"].replace("\\", "/").endswith("outputs/p9_ctrl_t3_acct_svol/daily_nav.csv")
    correlation = comp["correlation"]
    assert all(correlation[name][name] is None for name in comp["names"])  # 对角线记 null
    assert all(correlation[a][b] == pytest.approx(correlation[b][a], abs=1e-12) for a in comp["names"] for b in comp["names"])  # 对称
    assert all(0.0 < correlation[code][anchor] < 1.0 for code in data["codes"]) and correlation[anchor]["T3"] > 0.9
    for code in data["codes"]:  # 各模型三个种子各自与 T3_ASVOL 的相关系数区间
        seeds = comp["seed_correlation"][code]["seeds"]
        assert set(seeds) == {"42", "1024", "2026"} and comp["seed_correlation"][code]["min"] == min(seeds.values()) <= max(seeds.values()) == comp["seed_correlation"][code]["max"]
    assert set(comp["seed_correlation"]) == set(data["codes"])
    rule_sharpe = comp["bootstrap"]["levels"][anchor]["point"]
    assert comp["bootstrap"]["diffs"]["R_B2"]["point"] == pytest.approx(0.75 - rule_sharpe) and set(comp["bootstrap"]["diffs"]) == set(data["codes"])
    context = comp["context"]
    assert context["code"] == anchor and context["worst_month"] == "2024-04" and context["worst_month_return"] < 0.0 and context["drawdown"]["depth"] < 0.0
    assert list(context["intervals"]) == [
        f"{anchor} 亏损日（日收益 < 0）", f"{anchor} 最差自然月 2024-04", f"{anchor} 最大回撤区间 {context['drawdown']['peak_date']} → {context['drawdown']['trough_date']}",
    ]  # 点名的 2024-04 就是最差月：不另列一行
    losing, april = context["intervals"][list(context["intervals"])[0]], context["intervals"][list(context["intervals"])[1]]
    assert (losing["n_days"], losing["contiguous"]) == (30, False) and (april["n_days"], april["contiguous"]) == (30, True)
    assert set(losing["series"]) == set(comp["names"]) and losing["series"][anchor]["mean_return"] < 0.0 > april["series"][anchor]["cum_return"]
    assert all(not row["flat"] for row in losing["series"].values()) and all(set(row) == {"mean_return", "cum_return", "positive_share", "flat"} for row in april["series"].values())
    assert [item["code"] for item in comp["blend"]] == PASSED  # 只对通过有效基线的模型给出拼合诊断
    for item in comp["blend"]:
        assert item["seed"] == "1024" and (item["lookback"], item["min_days"]) == (20, 15) and set(item["blend"]) == {"total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown"}
        assert 0.0 < item["weight_ai_min"] <= item["weight_ai_mean"] <= item["weight_ai_max"] < 1.0 and item["blend"]["sharpe"] > min(item["ai"]["sharpe"], item["rule"]["sharpe"])
    # 50/50 事前等波动拼合逐日重算：权重与收益序列与报告里的统计逐位相同
    dates, returns = cp.align_series({
        **{code: cp.load_p10_run(code, run_id, landed)["daily"]["1024"] for code, run_id in cp.P10_RUNS},  # 中位种子的基准档日收益
        anchor: (cp.load_rule_run(dict((run.code, run) for run in cp.RULE_RUNS)[anchor], landed)["daily"]["dates"],
                 cp._daily_returns(cp.load_rule_run(dict((run.code, run) for run in cp.RULE_RUNS)[anchor], landed)["daily"]["nav"]).tolist()),
    })
    for item in comp["blend"]:
        blended = cp.equal_vol_blend(returns[item["code"]], returns[anchor])
        weights = blended["weight_ai"]
        assert (weights[:15] == 0.5).all() and (blended["returns"] == weights * returns[item["code"]] + (1.0 - weights) * returns[anchor]).all()
        assert (float(weights.mean()), float(weights.min()), float(weights.max())) == (item["weight_ai_mean"], item["weight_ai_min"], item["weight_ai_max"])
        assert item["blend"] == cp._nav_metrics(blended["returns"], dates)


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_without_rule_daily_nav_the_context_is_dashed_and_without_a_valid_model_there_is_no_blend(tmp_path: Path):
    root = _landed(tmp_path)
    (root / cp.DETAILS_DIR / "p9_ctrl_t3_acct_svol" / "daily_nav.csv").unlink()  # 缺 T3_ASVOL 的本地逐日净值
    dashed = cp.build_p10_comparison(root, gate_1="failed", gate_1_note="1 failed")
    comp = dashed["data"]["complementarity"]
    assert comp == {"source": None, "correlation": None, "seed_correlation": None, "context": None, "bootstrap": None, "blend": [], "n_days": None}
    assert dashed["data"]["verdicts"]["valid_baseline"]["passed"] == PASSED  # 三条预登记裁决不受影响
    assert dashed["data"]["gate_1"] == "failed" and "未通过" in dashed["markdown"]
    assert "缺少 T3_ASVOL 的本地逐日净值" in dashed["markdown"]
    assert_tables_well_formed(dashed["markdown"])
    weak = cp.build_p10_comparison(_landed(tmp_path / "weak", scale=0.1))
    assert weak["data"]["verdicts"]["valid_baseline"]["passed"] == [] and weak["data"]["verdicts"]["mapping_repair"]["passed"] is False
    assert weak["data"]["complementarity"]["blend"] == [] and weak["data"]["complementarity"]["correlation"] is not None
    assert "没有模型通过「有效基线成立」" in weak["markdown"] and "总体：不成立（0 / 7 场" in weak["markdown"]
    assert_tables_well_formed(weak["markdown"])


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_comparison_refuses_unregistered_or_inconsistent_inputs(landed: Path):
    def patch(run_id: str, mutate: Any) -> None:
        path = landed / cp.AI_DIR / run_id / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        mutate(summary)
        path.write_text(json.dumps(summary), encoding="utf-8")

    assert_tables_well_formed(cp.build_p10_comparison(landed)["markdown"])
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_p10_comparison(landed, gate_1="ok")
    with pytest.raises(SystemExit):
        compare_cli(["--root", str(landed), "--gate-1", "nope"])  # 入口脚本只接受 passed / failed / unknown
    cases = (  # (报错里必须出现的字样, run_id, 破坏方式)：每一项只破坏一份入库汇总，核对完即还原
        ("种子不相同", "p10_ai_m_b1_ridge", lambda s: s.update(seeds=[2026, 1024, 42])),
        ("样本外窗口不一致", "p10_ai_m_b2_lgbm", lambda s: s["window"].update(n_days=1095)),
        ("模型配置不同", "p9_ai_b3_catboost", lambda s: s["model"].update(params={"depth": 9})),
        ("模型配置不同", "p10_ai_m_b2_lgbm", lambda s: s["model"].update(params={"depth": 9})),
        ("不能当作「只改标签」的对照", "p10_ai_r_b2_lgbm", lambda s: s["model"].update(params={"depth": 9})),
        ("不能当作「只改标签」的对照", "p10_ai_r_n2_tcn100k", lambda s: s["model"].update(kind="ridge")),
        ("带着阶段十的开关", "p9_ai_b3_catboost", lambda s: s.update(mapping=dict(LOCKED_TRADING))),
        ("标签口径", "p10_ai_r_n2_tcn100k", lambda s: s.update(label_mode=None)),
        ("标签口径", "p10_ai_m_b2_lgbm", lambda s: s.update(label_mode="cs_residual")),
        ("映射开关不一致", "p10_ai_r_b2_lgbm", lambda s: s["mapping"].update(net_exposure_cap=0.30)),
        ("映射开关不一致", "p10_ai_m_n2_tcn100k", lambda s: s.pop("mapping")),
        ("对不上", "p10_ai_m_b3_catboost", lambda s: s["runs"]["42"]["levels"]["0.1000%"]["daily_returns"].__setitem__(0, 0.5)),
        ("冒烟测试", "p10_ai_m_n2_tcn100k", lambda s: s.update(smoke=True)),
    )
    for word, run_id, mutate in cases:
        path = landed / cp.AI_DIR / run_id / "summary.json"
        pristine = path.read_text(encoding="utf-8")
        patch(run_id, mutate)
        with pytest.raises(ValueError, match=word):
            cp.build_p10_comparison(landed)
        path.write_text(pristine, encoding="utf-8")
    assert cp.build_p10_comparison(landed)["data"]["verdicts"]["valid_baseline"]["passed"] == PASSED  # 全部还原后照常
    (landed / cp.AI_DIR / "p10_ai_m_b1_ridge" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        cp.build_p10_comparison(landed)
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):  # 入口脚本带着缺场的输入：异常原样抛出（非零退出码）
        compare_cli(["--root", str(landed)])


def test_paired_block_bootstrap_with_one_seed_each_side_equals_the_plain_difference_interval():
    rng = np.random.default_rng(5)
    dates = [(dt.date(2023, 12, 1) + dt.timedelta(days=k)).isoformat() for k in range(400)]
    left, right = rng.normal(0.0005, 0.01, 400), rng.normal(0.0002, 0.012, 400)
    paired = cp.paired_block_bootstrap({42: (dates, left.tolist())}, {42: (dates, right.tolist())})
    plain = cp.block_bootstrap({"L": left, "R": right})["diffs"]["L|R"]
    for key in ("ci_low", "ci_high", "point", "excludes_zero"):
        assert paired[key] == plain[key], key
    assert paired["point"] == bt.sharpe_of(left) - bt.sharpe_of(right) and paired["n_series"] == 2 and paired["left_sharpe"] == bt.sharpe_of(left)
    three = {seed: (dates, rng.normal(0.0004 * k, 0.01, 400).tolist()) for k, seed in enumerate(SEEDS)}
    other = {seed: (dates, rng.normal(0.0001 * k, 0.01, 400).tolist()) for k, seed in enumerate(SEEDS)}
    boot = cp.paired_block_bootstrap(three, other)
    median_of = lambda series: float(np.median([bt.sharpe_of(np.asarray(values)) for _, values in series.values()]))  # noqa: E731
    assert boot["point"] == pytest.approx(median_of(three) - median_of(other)) and boot["n_series"] == 6  # 点估计 = 两条策略各自跨种子中位净夏普之差
    assert cp.paired_block_bootstrap(three, other) == boot  # 固定种子：可复现
    assert boot["ci_low"] <= boot["point"] <= boot["ci_high"]
    with pytest.raises(ValueError, match="至少一个种子"):
        cp.paired_block_bootstrap({}, other)


def test_flat_stretch_counts_the_leading_zero_return_days():
    dates = [f"2024-01-{day:02d}" for day in range(1, 11)]
    out = cp.flat_stretch({"42": (dates, [0.0, 0.0, 0.0, 0.01, -0.02, 0.0, 0.0, 0.03, 0.0, 0.0]), "1024": (dates, [0.0] * 10)})
    assert out["42"] == {"leading_flat_days": 3, "first_traded_day": "2024-01-04", "flat_days": 7, "n_days": 10}  # 开头 3 天 + 后面 4 天空仓
    assert out["1024"] == {"leading_flat_days": 10, "first_traded_day": None, "flat_days": 10, "n_days": 10}  # 全窗口空仓
    assert cp.flat_stretch({}) == {}


def test_equal_vol_blend_hand_case():
    model = np.array([0.01, -0.01] * 40)  # 日波动约 1.03%
    rule = np.array([0.002, -0.002] * 40)  # 形状相同、波动是 AI 腿的 1/5
    out = cp.equal_vol_blend(model, rule)
    weights = out["weight_ai"]
    assert (out["lookback"], out["min_days"]) == (20, 15)
    assert (weights[:15] == 0.5).all()  # 已闭合日不足 15 天：按资金 50 / 50
    assert weights[15:] == pytest.approx([1.0 / 6.0] * 65)  # 1 / σ 归一：AI 腿权重 = σ_rule / (σ_ai + σ_rule) = 1 / 6
    assert out["returns"][0] == pytest.approx(0.5 * 0.01 + 0.5 * 0.002) and out["returns"][15] == pytest.approx(-0.01 / 6.0 - 0.002 * 5 / 6.0)
    assert (out["returns"] == weights * model + (1.0 - weights) * rule).all()
    assert (cp.equal_vol_blend(model, np.zeros(80))["weight_ai"] == 0.5).all()  # 某条腿波动近零：按资金 50 / 50
    with pytest.raises(ValueError, match="一维等长"):
        cp.equal_vol_blend(model, rule[:70])


@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_compare_cli_writes_both_files_and_prints_the_verdicts(landed: Path, capsys):
    assert compare_cli(["--root", str(landed), "--gate-1", "passed", "--gate-1-note", "999 passed"]) == 0
    folder = landed / cp.P10_OUT_DIR
    assert folder.as_posix().endswith("reports/indep_ai/phase10_ai_r15") and sorted(path.name for path in folder.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 二次返工 V2-P1-3：配对发布的版本指针
    markdown = (folder / "comparison.md").read_text(encoding="utf-8")
    saved = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    lines = markdown.splitlines()
    assert_tables_well_formed(markdown)
    assert lines[0].startswith("# 阶段十独立 AI 线 Round 1.5") and lines[1] == "" and lines[2] == "- 窗口性质：" + rp.RESEARCH_WINDOW_NOTE
    assert lines[3].startswith("- 样本外窗口：") and "1096 天" in lines[3] and lines[5].startswith("- Gate 1（工程与因果硬门槛）：通过")
    assert saved["gate_1"] == "passed" and saved["gate_1_note"] == "999 passed" and saved["codes"] == [code for code, _ in cp.P10_RUNS]
    assert saved["research_window_note"] == rp.RESEARCH_WINDOW_NOTE
    assert "daily" not in saved["runs"]["R_B2"] and "series" not in saved["runs"]["R_B2"] and "series" not in saved["originals"]["N2"]  # 大块明细不入库
    for title in (
        "预登记裁决 1：映射修复有效性", "预登记裁决 2：Round 1.5 有效基线", "预登记裁决 3：残差标签增益", "50/50 事前等波动拼合诊断",
        "口径说明（工程侧确定，请研发团队确认）", "映射修复前后：Group M 对阶段九原版", "同窗同成本对照现役最优纯规则 T3_ASVOL",
        "空仓期（基准成本档；日收益恰为 0 的日子 = 当天没有持仓也没有成交）",
    ):
        assert f"## {title}" in markdown, title
    assert "`M_N2` 复用源运行已入库的样本外预测" in markdown and "七场的样本外预测都是本场重新训练" not in markdown
    assert "**总体：有效**" in markdown and "**总体：成立（3 / 7 场全部达成：`M_B2`、`R_B2`、`R_B3`）**" in markdown
    out = capsys.readouterr().out
    assert "裁决 1 映射修复：有效；裁决 2 有效基线：成立（M_B2、R_B2、R_B3）（3 / 7 场）；" in out and "0.08% 档点估计为正 2 / 3" in out


# --------------------------------------------------------------------------------------
# 入库汇总的逐字节复现（报告只是已入库 JSON 的一种呈现：不重跑、不重训，只用当前代码重新渲染）
# --------------------------------------------------------------------------------------
def phase10_comparison_ready() -> bool:
    """阶段十七场与阶段九四场参照的汇总、对比报告都已入库，且本地还有纯规则两场的逐日净值（不入库的明细）。"""
    return (REPO_ROOT / cp.P10_OUT_DIR / "comparison.json").exists() and (REPO_ROOT / cp.P10_OUT_DIR / "comparison.md").exists() and all(
        (REPO_ROOT / path).exists()
        for path in (*(f"{cp.DETAILS_DIR}/{run_id}/daily_nav.csv" for _, run_id in cp.P10_RULES), *(f"{cp.AI_DIR}/{run_id}/summary.md" for _, run_id in cp.P10_RUNS))
    )


@pytest.mark.skipif(not phase10_comparison_ready(), reason="阶段十的对比报告尚未生成，或本地没有纯规则两场的逐日净值")
@pytest.mark.slow
@needs_rule_sources(*RULE_RUNS_ALL)
def test_committed_phase10_summaries_and_comparison_regenerate_byte_for_byte():
    for code, run_id in (*cp.P10_RUNS, *P9_RUNS):
        folder = REPO_ROOT / cp.AI_DIR / run_id
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        config = load_config(P10_DIR / f"{run_id}.yaml")
        committed = (folder / "summary.md").read_text(encoding="utf-8")
        assert summary["run_id"] == run_id and summary["smoke"] is False
        assert "历史研究对照窗" in "\n".join(committed.splitlines()[:8])  # 正式报告的抬头注明 P0-05
        assert_tables_well_formed(committed)
        assert committed == rp.summary_markdown(summary)
        assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        if code in dict(cp.P10_RUNS):
            assert summary["mapping"] == LOCKED_TRADING and summary["stage"] == ai.STAGE_P10
            # absolute 标签的运行不带 label_mode 键（与阶段九汇总同结构），cs_residual 的运行才登记
            assert (summary.get("label_mode") == "cs_residual") == code.startswith("R_")
    saved = json.loads((REPO_ROOT / cp.P10_OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    report = cp.build_p10_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])  # Gate 1 的状态与备注以入库的为准
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    lines = report["markdown"].splitlines()
    assert_tables_well_formed(report["markdown"])
    committed = (REPO_ROOT / cp.P10_OUT_DIR / "comparison.md").read_text(encoding="utf-8").splitlines()
    assert committed[:3] == lines[:3] and committed[2] == "- 窗口性质：" + rp.RESEARCH_WINDOW_NOTE  # 标题、空行、窗口性质
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    regenerated = json.loads(json.dumps(rp.jsonable(report["data"]), ensure_ascii=False))
    assert {key: value for key, value in regenerated.items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}
