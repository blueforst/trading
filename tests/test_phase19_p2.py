"""阶段十九 P2：冻结 C0-seq 预测上的 24H 增量价值拒单模型（``src/indep_ai/reject_model.py`` 与入口 ``scripts/run_phase19_p2.py``）。

覆盖：
1. 模块登记与隔离（字符串常量不出现其他分支 / outputs 路径，依赖只落在共享底座与独立 AI 线内）；
2. 岭回归闭式解（标准化、截距不惩罚、零方差列权重 0、λ 惩罚）与手算核对；``predict_ridge`` 与线性算式一致；
3. 特征计算（11 维、决策时点已知）：截面排名、超出开仓门槛、分数变化、拟成交额 / 已知费用、历史方向资金费负担、敞口余量；
4. 三个纯函数选择器：``choose_weakest``（最小绝对信号，同分按合约字典序与下标）、``choose_reject_model``（仅 ``< 0`` 才拒，
   同分按固定合约顺序）、``rule_should_reject``（历史不足 60 日不拒；同类候选合并样本的 10% 分位；不高于阈值才拒）；
5. 合成世界上的逐日接力重放（``replay_group``）：前 4 折三条路径逐位相同（断言通过）、④ 配对只在 ③ 触发日干预；
   默认 10 天 × 10,000 次 × 种子 20261215 × 90% 区间的登记块 ``mc.BOOT`` 与配置一致；
6. ``evaluate_p2`` 的汇总结构、分桶键、Bootstrap 与登记常数；``p2_verdict`` 的四个判读分支；
7. 入口 ``--smoke-test`` 只写 ``outputs/_p19_smoke/p19_p2/``、不写 ``reports/``，输出文件与表格完整。
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import src.indep_ai as src_indep_ai
import test_phase9_indep_ai as T9
from scripts.run_phase19_p2 import STAGE as SCRIPT_STAGE
from scripts.run_phase19_p2 import main as cli
from scripts.run_phase19_p2 import render_markdown
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import decision_reward as dr
from src.indep_ai import pipeline as ai
from src.indep_ai import reject_model as rm
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

SHARED = {"src", "src.config", "src.data", "src.judge"}


# ======================================================================================
# 一、登记与隔离
# ======================================================================================
def test_reject_model_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "reject_model.py"
    script = REPO_ROOT / "scripts" / "run_phase19_p2.py"
    assert module.exists() and script.exists() and "reject_model" in src_indep_ai.__all__ and "reject_model" in src_indep_ai.__dict__
    assert src_roots(imported_modules(module)) <= SHARED | {"src.indep_ai"}
    texts = T9.string_constants(module)
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in texts if token in text})
    assert not hits, f"reject_model.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert src_roots(imported_modules(script)) <= SHARED | {"src.indep_ai"}
    assert SCRIPT_STAGE == rm.STAGE


def test_registered_constants_match_the_register() -> None:
    assert rm.WARMUP_FOLDS == 4 and rm.RIDGE_LAMBDA == 1.0 and rm.RULE_HISTORY_DAYS == 60 and rm.RULE_QUANTILE == 0.10
    assert rm.MAX_REJECTS_PER_DAY == 1 and rm.HORIZON_HOURS == dr.HORIZON_HOURS == 24
    assert rm.ACCOUNTS == ("base", "rule", "model", "paired") and rm.N_FEATURES == len(rm.FEATURE_NAMES) == 11
    assert rm.BOOT == {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90}
    assert rm.BUCKET_EDGES[0] == -math.inf and rm.BUCKET_EDGES[-1] == math.inf and len(rm.BUCKET_LABELS) == len(rm.BUCKET_EDGES) - 1 == 6


# ======================================================================================
# 二、岭回归与特征
# ======================================================================================
def test_fit_ridge_matches_the_closed_form_and_zero_variance_column_gets_zero_weight() -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(0.0, 1.0, size=(200, 4))
    x[:, 2] = 3.0  # 零方差列：标准差记 1、权重必为 0
    y = 0.5 + 2.0 * x[:, 0] - 1.5 * x[:, 1] + rng.normal(0.0, 0.1, size=200)
    model = rm.fit_ridge(x, y, lam=1.0)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[2] = 1.0
    z = (x - mu) / sd
    b = float(y.mean())
    expected = np.linalg.solve(z.T @ z + 1.0 * np.eye(4), z.T @ (y - b))
    assert model["intercept"] == pytest.approx(b, abs=1e-12) and model["n"] == 200 and model["lambda"] == 1.0
    assert np.allclose(model["weights"], expected, atol=1e-12) and model["weights"][2] == pytest.approx(0.0, abs=1e-15)
    assert np.allclose(rm.predict_ridge(model, x), z @ expected + b, atol=1e-12)
    row = rm.predict_ridge(model, x[:1])
    assert row.shape == (1,) and row[0] == pytest.approx(float(z[0] @ expected + b), abs=1e-12)
    # 惩罚强度：λ 越大权重 L2 范数越小
    assert np.linalg.norm(rm.fit_ridge(x, y, lam=100.0)["weights"]) < np.linalg.norm(model["weights"])
    with pytest.raises(ValueError, match="n >= 1"):
        rm.fit_ridge(np.zeros((0, 4)), np.zeros(0))
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="非有限值"):
        rm.fit_ridge(bad, y)


def _dense_for_features() -> Any:
    """3 个合约、48 小时：小时 24 的横截面资金费都已闭合（第 0 小时起）；价格无关。"""
    n = 48
    cols = np.arange(3)[:, None] * 100.0 + 1000.0 + 0.01 * np.arange(n)[None, :]
    funding = np.zeros((3, n))
    funding[0, :24] = 0.0001  # 合约 0 前 24h 累计 +10 bp（多头付息）
    funding[1, :24] = -0.0002  # 合约 1 前 24h 累计 −20 bp
    return dr_smoke_dense(cols, funding)


def dr_smoke_dense(cols: np.ndarray, funding: np.ndarray) -> Any:
    from src.indep_ai import universe as un

    return un.DensePanel(
        symbols=("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"), start=__import__("datetime").datetime(2024, 1, 1, tzinfo=__import__("datetime").timezone.utc),
        open=cols.copy(), high=cols.copy(), low=cols.copy(), close=cols.copy(), quote_volume=np.zeros(cols.shape),
        taker_buy_quote_volume=np.zeros(cols.shape), funding_rate=funding, valid=np.ones(cols.shape, dtype=bool),
    )


def test_candidate_features_are_decision_time_known_and_hand_checked() -> None:
    dense = _dense_for_features()
    rules = bt.TradingRules(signal_mode=bt.CS_DEMEAN, decision_hours=24, entry_thresh=0.002, exit_thresh=0.0004, rebalance_deadband=0.03)
    cand = {"symbol": "AAA/USDT:USDT", "symbol_idx": 0, "kind": bt.OPEN, "score": 0.0050, "score_rank": 1, "n_scores": 4,
            "target_weight": 0.12, "held_weight": 0.02}
    vec = rm.candidate_features(cand, dense=dense, prev_valid_scores={0: 0.0020}, rules=rules, fee_one_way=0.0008,
                                holding_hours=30.0, net_exposure=0.05, gross_headroom=0.60, hour=24)
    assert vec.shape == (rm.N_FEATURES,)
    expected = np.array([
        0.0050, 1.0 - 2.0 * 0.0 / 3.0, 0.0050 - 0.0020, 0.0050 - 0.0020, 0.02, 30.0, 0.10, 0.0008 * 0.10,
        bt.funding_burden(dense, 0, 24, 1.0)[0], 0.05, 0.60,
    ])
    assert np.allclose(vec, expected, atol=1e-12)
    assert vec[8] == pytest.approx(24 * 0.0001, abs=1e-12)  # 只取 [hour − 24, hour) 的已闭合小时
    short = rm.candidate_features({**cand, "target_weight": -0.12, "held_weight": 0.02}, dense=dense, prev_valid_scores={}, rules=rules,
                                  fee_one_way=0.0008, holding_hours=5.0, net_exposure=-0.1, gross_headroom=0.5, hour=24)
    assert short[8] == pytest.approx(-24 * 0.0001, abs=1e-12)  # 方向 × Σ funding_rate
    assert short[3] == 0.0 and short[6] == pytest.approx(0.14)  # 缺昨日分数记 0；反手 |target − held|
    unknown = rm.candidate_features({**cand, "score": None, "score_rank": None, "n_scores": 0}, dense=dense, prev_valid_scores={}, rules=rules,
                                    fee_one_way=0.0008, holding_hours=0.0, net_exposure=0.0, gross_headroom=1.0, hour=24)
    assert math.isnan(unknown[0]) and unknown[1] == 0.0 and unknown[2] == 0.0 and unknown[3] == 0.0


def test_fit_ridge_is_deterministic_and_score_predictions_do_not_depend_on_row_order() -> None:
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(80, 11)), rng.normal(size=80)
    a = rm.fit_ridge(x, y)
    b = rm.fit_ridge(x[::-1], y[::-1])
    assert np.allclose(a["weights"], b["weights"], atol=1e-12) and a["intercept"] == pytest.approx(b["intercept"], abs=1e-12)
    assert np.allclose(rm.predict_ridge(a, x), rm.predict_ridge(b, x), atol=1e-12)


# ======================================================================================
# 三、选择器
# ======================================================================================
def _cand(symbol: str, j: int, score: float, kind: str = bt.OPEN, weight: float = 0.1) -> dict[str, Any]:
    return {"symbol": symbol, "symbol_idx": j, "kind": kind, "score": score, "target_weight": weight, "held_weight": 0.0}


def test_choose_weakest_takes_the_smallest_absolute_score_with_a_fixed_tie_break() -> None:
    cands = [_cand("CCC/USDT:USDT", 2, -0.004), _cand("AAA/USDT:USDT", 0, 0.002), _cand("BBB/USDT:USDT", 1, -0.002)]
    assert rm.choose_weakest(cands)["symbol"] == "AAA/USDT:USDT"  # |0.002| 并列：按 symbol 字典序
    assert rm.choose_weakest([_cand("B", 2, 0.001), _cand("A", 1, -0.001)])["symbol"] == "A"
    assert rm.choose_weakest([]) is None
    assert rm.choose_weakest([_cand("Z", 0, 0.0)])["symbol"] == "Z"


def test_choose_reject_model_rejects_only_negative_estimates_and_breaks_ties_by_fixed_order() -> None:
    cands = [_cand("AAA/USDT:USDT", 0, 0.01), _cand("BBB/USDT:USDT", 1, -0.02), _cand("CCC/USDT:USDT", 2, 0.02)]
    assert rm.choose_reject_model(cands, [0.5, -0.1, 0.3]) == (1, -0.1)
    assert rm.choose_reject_model(cands, [0.5, 0.0, 0.3]) == (None, 0.0)  # 恰为 0 不拒（只在 < 0）
    # 并列最小：固定合约顺序（字典序，再按下标）
    tie = [_cand("CCC", 2, 0.01), _cand("AAA", 0, 0.01), _cand("AAA", 1, 0.01)]
    assert rm.choose_reject_model(tie, [-0.2, -0.2, -0.2]) == (0, -0.2)
    assert rm.choose_reject_model(tie, [0.1, 0.1, 0.2]) == (None, 0.1)
    assert rm.choose_reject_model([], []) == (None, None)


def test_rule_should_reject_needs_60_days_of_history_and_uses_same_kind_pooled_decile() -> None:
    weakest = _cand("AAA/USDT:USDT", 0, 0.0021, kind=bt.OPEN)
    history = [[(bt.OPEN, 0.001 * k)] for k in range(1, 61)]  # 60 天，绝对信号 0.001..0.060（合并 60 个）
    idx, threshold = rm.rule_should_reject([weakest], history)
    assert idx == 0 and threshold == pytest.approx(float(np.quantile(np.arange(1, 61) * 0.001, 0.10)), abs=1e-12)
    assert rm.rule_should_reject([weakest], history[:59]) == (None, None)  # 历史不足 60 日不拒
    # 合并样本只取同 kind：reverse 历史再长也不影响 open 的门槛
    histories = [day + [(bt.REVERSE, 0.0001)] * 10 for day in history]
    assert rm.rule_should_reject([weakest], histories)[1] == pytest.approx(threshold, abs=1e-12)
    strong = _cand("AAA/USDT:USDT", 0, 0.5, kind=bt.OPEN)
    assert rm.rule_should_reject([strong], history) == (None, threshold)  # 不高于阈值才拒
    # 同类样本为空（历史只有 reverse）→ 不拒
    assert rm.rule_should_reject([weakest], [[(bt.REVERSE, 0.01)] for _ in range(60)]) == (None, None)
    # 多个候选：先取最弱（|score| 最小）再判断
    pair = [_cand("BBB", 1, -0.003, kind=bt.OPEN), _cand("AAA", 0, 0.0015, kind=bt.OPEN)]
    idx2, _ = rm.rule_should_reject(pair, history)
    assert idx2 == 0
    assert rm.rule_should_reject([], history) == (None, None)


# ======================================================================================
# 四、合成世界：逐日接力重放（四账户）、前 4 折逐位相同、Bootstrap 与判定
# ======================================================================================
import datetime as dt  # noqa: E402

START = dt.datetime(2024, 7, 20, tzinfo=dt.timezone.utc)
HOURS = 24 * 62  # 62 天：两折（第 1 折预热，第 2 折起干预）
SYMBOLS = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT")


def _smoke_world() -> dict[str, Any]:
    from scripts.diagnose_phase16_turnover import _synthetic_predictions
    from src.indep_ai import universe as un

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "indep_ai" / "p19_b1_vol.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=71)
    folds = world.folds
    btc = bt.btc_daily_returns(dense, params.btc_symbol, folds[0].test_start, folds[-1].test_end)
    return {"params": params, "dense": dense, "pools": pools, "preds": preds, "folds": folds, "btc": btc}


@pytest.fixture(scope="module")
def smoke_group() -> dict[str, Any]:
    w = _smoke_world()
    p = w["params"]
    out = rm.replay_group(
        w["dense"], w["pools"], w["preds"], p.rules, p.cost.levels[p.cost.base_tag], w["folds"], btc_ret=w["btc"], warmup_folds=1,
    )
    return {"w": w, "out": out}


def test_replay_group_keeps_the_warmup_fold_bit_identical_for_all_accounts(smoke_group: dict[str, Any]) -> None:
    out = smoke_group["out"]
    assert out["warmup_equal"] is True and set(out["accounts"]) == set(rm.ACCOUNTS)
    for code in rm.ACCOUNTS:
        row = out["accounts"][code]
        assert row["identity_error"] <= 1e-9 and row["n_hours"] == 24 * 62 and len(row["daily_returns"]) == 62
    # 第 5 折起才干预（冒烟只有 2 折、warmup_folds=1 → 只有第 2 折 31 天可能拒单）
    for code in ("rule", "model", "paired"):
        assert out["accounts"][code]["n_rejects"] >= 0 and out["accounts"][code]["n_fills"] > 0
    assert out["accounts"]["base"]["n_rejects"] == 0
    assert out["accounts"]["model"]["n_rejects"] == len(out["rejections"])
    for rej in out["rejections"]:
        assert rej["fold"] == 1 and rej["actual_y_bp"] == pytest.approx(
            rej["price_diff_bp"] + rej["funding_diff_bp"] - rej["fee_diff_bp"], abs=1e-9,
        )
        assert rej["decomp_residual_bp"] == pytest.approx(rej["actual_y_bp"] - (rej["price_diff_bp"] + rej["funding_diff_bp"] - rej["fee_diff_bp"]), abs=1e-9)
    # 训练只在第 2 折开始前做一次（第 1 折只积累样本）
    assert len(out["fits"]) == 1 and out["fits"][0]["fold"] == 1 and out["fits"][0]["n_samples"] >= 1
    assert out["fits"][0]["n_prior_folds"] == [0]
    # 分桶行只在生效期出现，且 ŷ 与 y 都是有限数
    assert out["bucket_rows"] and all(math.isfinite(row["estimate_y_bp"]) for row in out["bucket_rows"])
    assert all(row["hour_idx"] >= int(smoke_group["w"]["dense"].hour_index(smoke_group["w"]["folds"][1].test_start)) for row in out["bucket_rows"])


def test_replay_group_requires_cs_demean_and_replays_identical_base_account_with_continuous_backtest(smoke_group: dict[str, Any]) -> None:
    w = smoke_group["w"]
    p = w["params"]
    rules = bt.TradingRules(signal_mode="raw") if "raw" in bt.SIGNAL_MODES else dataclasses.replace(p.rules, signal_mode="raw")
    with pytest.raises(ValueError, match="cs_demean"):
        rm.replay_group(w["dense"], w["pools"], w["preds"], rules, p.cost.levels[p.cost.base_tag], w["folds"], warmup_folds=1)
    with pytest.raises(ValueError, match="folds 不能为空"):
        rm.replay_group(w["dense"], w["pools"], w["preds"], p.rules, p.cost.levels[p.cost.base_tag], [], warmup_folds=1)
    dense, folds = w["dense"], w["folds"]
    start_hour, end_hour = int(dense.hour_index(folds[0].test_start)), int(dense.hour_index(folds[-1].test_end))
    base = bt.run_backtest(dense, dict(w["pools"]), w["preds"], p.rules, p.cost.levels[p.cost.base_tag], start=dense.time_of(start_hour),
                           end=dense.time_of(end_hour), return_state=True)
    row = smoke_group["out"]["accounts"]["base"]
    assert row["pnl"]["net"] == pytest.approx(float(base.ledger["equity"][-1]) - 1.0, abs=1e-12)
    _dates, daily_eq = bt.daily_equity(base.ledger["timestamp"], base.ledger["equity"])
    assert row["daily_returns"] == pytest.approx(bt.daily_returns(daily_eq, initial_equity=1.0).tolist(), abs=1e-15)


def test_evaluate_p2_aggregates_groups_buckets_and_registered_bootstrap(smoke_group: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    out = smoke_group["out"]
    w = smoke_group["w"]
    folds = w["folds"]
    monkeypatch.setattr(rm, "BOOT", {**rm.BOOT, "n_boot": 50})  # 合成世界只降重采样次数，其余口径不变
    folded = rm.evaluate_p2(
        {"g1": out, "g2": out, "g3": out}, active_start=str(folds[1].test_start.date()),
        recent_start=str(folds[1].test_start.date()), end_date=str(folds[-1].test_end.date()),
    )
    assert set(folded) >= {"accounts", "bootstrap", "buckets", "rejections", "forced_changes", "training", "verdict", "bootstrap_settings"}
    assert folded["bootstrap_settings"] == {"block_days": 10, "n_boot": 50, "seed": 20261215, "confidence": 0.9}
    assert set(folded["accounts"]) == set(rm.ACCOUNTS)
    assert set(folded["bootstrap"]) == {
        "model_vs_base_full", "model_vs_base_active", "model_vs_base_recent", "model_vs_rule_full", "model_vs_rule_active", "model_vs_rule_recent",
        "paired_vs_model_full", "paired_vs_model_active", "paired_vs_model_recent", "rule_vs_base_full", "rule_vs_base_active", "rule_vs_base_recent",
    }
    for name in folded["bootstrap"]:
        block = folded["bootstrap"][name]
        for metric in ("sharpe", "total_return"):
            assert block[metric]["n_boot"] == 50 and block[metric]["seed"] == 20261215 and block[metric]["block_days"] == 10
            assert block[metric]["confidence"] == 0.9 and block[metric]["n_series"] == 6
    assert list(folded["buckets"]) == list(rm.BUCKET_LABELS)
    assert all(set(folded["buckets"][label]["median"]) == set(rm.BUCKET_KEYS) for label in rm.BUCKET_LABELS)
    assert set(folded["rejections"]["median"]) >= {"n_rejected", "n_actual_profitable", "n_actual_losing", "sum_actual_y_bp", "price_plus_funding_bp", "fee_diff_bp"}
    assert folded["rejections"]["max_identity_error_bp"] <= 1e-9 and folded["rejections"]["max_decomp_residual_bp"] <= 1e-9
    assert folded["warmup_equal"] is True and folded["max_identity_error"] <= 1e-9
    assert folded["training"]["n_fits"] == {"g1": 1, "g2": 1, "g3": 1}
    # 判定文本不得含未格式化数字或 Markdown 加粗记号
    assert "nan" not in folded["verdict"]["text"] and "None" not in folded["verdict"]["text"] and "**" not in folded["verdict"]["text"]
    md = render_markdown({
        "created_at": "2026-12-20T00:00:00+00:00", "stage": rm.STAGE, "window": {"oos_start": folds[0].test_start.isoformat(), "oos_end": folds[-1].test_end.isoformat(), "n_folds": len(folds)},
        "groups": ["g1", "g2", "g3"], **folded,
    })
    assert_tables_well_formed(md) and "## 一、首页回答" in md and "## 七、口径说明" in md and md.startswith("# 阶段十九 P2")



# ======================================================================================
# 五、p2_verdict 的几个机械分支
# ======================================================================================
def _verdict_inputs(*, full_low: bool, vs_rule_high: bool, rule_same: bool, exp_ratio: float = 1.0, hold_ratio: float = 1.0, recent_diff: float = 0.0) -> tuple[Any, Any, Any]:
    full = {"sharpe": {"point": 0.1 if full_low else -0.1, "ci_low": 0.01 if full_low else -0.3, "ci_high": 0.2 if full_low else 0.02},
            "total_return": {"point": 0.15 if full_low else -0.1, "ci_low": 0.02 if full_low else -0.3, "ci_high": 0.3 if full_low else 0.02}}
    active = {k: {**v, "ci_low": v["point"] - 0.2, "ci_high": v["point"] + 0.2} for k, v in full.items()}
    if vs_rule_high:
        vs_rule = {"sharpe": {"point": -0.3, "ci_low": -0.5, "ci_high": -0.05}, "total_return": {"point": -0.4, "ci_low": -0.8, "ci_high": -0.02}}
    elif rule_same:
        vs_rule = {"sharpe": {"point": 0.0, "ci_low": -0.2, "ci_high": 0.2}, "total_return": {"point": 0.0, "ci_low": -0.2, "ci_high": 0.2}}
    else:
        vs_rule = {"sharpe": {"point": 0.2, "ci_low": 0.05, "ci_high": 0.4}, "total_return": {"point": 0.2, "ci_low": 0.01, "ci_high": 0.4}}
    contrasts = {"model_vs_base_full": full, "model_vs_base_active": active, "model_vs_rule_full": vs_rule}
    accounts = {
        "model": {"median": {"avg_gross_exposure": 0.4 * exp_ratio, "holding_share": 0.996 * hold_ratio},
                  "recent": {"median": {"sharpe": 1.0 + recent_diff, "total_return": 0.5 + recent_diff}}},
        "base": {"median": {"avg_gross_exposure": 0.4, "holding_share": 0.996},
                 "recent": {"median": {"sharpe": 1.0, "total_return": 0.5}}},
    }
    rejections = {"median": {"n_rejected": {"median": 0.0, "min": 0.0, "max": 0.0}, "n_actual_profitable": {"median": 0.0, "min": 0.0, "max": 0.0},
                             "n_actual_losing": {"median": 0.0, "min": 0.0, "max": 0.0}, "sum_actual_y_bp": {"median": 0.0, "min": 0.0, "max": 0.0}}}
    return contrasts, accounts, rejections


def test_p2_verdict_branches() -> None:
    # 稳定改善（全期两项区间下界都 > 0，近 10 折两项点估计均不退步）→ 值得复核
    v = rm.p2_verdict(*_verdict_inputs(full_low=True, vs_rule_high=False, rule_same=False))
    assert v["primary_full"]["code"] == "stable" and v["keep_simple"] is False and "值得进入复核" in v["text"]
    # 证据不足 + 与纯规则无区别 → 保留更简单方案
    v = rm.p2_verdict(*_verdict_inputs(full_low=False, vs_rule_high=False, rule_same=True))
    assert v["primary_full"]["code"] == "insufficient" and v["rule_same_insufficient"] and v["keep_simple"] and "与纯规则对照无显著区别" in v["text"]
    # 证据不足 + 显著劣于纯规则 → 保留更简单方案
    v = rm.p2_verdict(*_verdict_inputs(full_low=False, vs_rule_high=True, rule_same=False))
    assert v["vs_rule_worse"] and v["keep_simple"] and "显著劣于纯规则对照" in v["text"]
    # 证据不足 + 暴露下降 ≥ 5% → 保留更简单方案
    v = rm.p2_verdict(*_verdict_inputs(full_low=False, vs_rule_high=False, rule_same=False, exp_ratio=0.90))
    assert v["lower_exposure"] and v["keep_simple"] and "伴随暴露下降" in v["text"]
    # 证据不足 + 点估计不高于原策略 → 保留更简单方案
    v = rm.p2_verdict(*_verdict_inputs(full_low=False, vs_rule_high=False, rule_same=False))
    assert not v["vs_rule_worse"] and not v["lower_exposure"] and v["keep_simple"] and "主比较点估计不高于原策略" in v["text"]
    # 全期区间下界 > 0 但近期点估计退步 → 不叫稳定改善，且主比较点估计 > 0 时 keep_simple 为假
    v = rm.p2_verdict(*_verdict_inputs(full_low=True, vs_rule_high=False, rule_same=False, recent_diff=-0.05))
    assert v["primary_full"]["code"] == "recent_worse" and v["primary_full"]["stable"] is False and v["keep_simple"] is False
    # 稳定退步（两项全期区间上界都 < 0）
    regress = {"sharpe": {"point": -0.2, "ci_low": -0.4, "ci_high": -0.02}, "total_return": {"point": -0.3, "ci_low": -0.6, "ci_high": -0.05}}
    contrasts, accounts, rejections = _verdict_inputs(full_low=False, vs_rule_high=False, rule_same=False)
    v = rm.p2_verdict({**contrasts, "model_vs_base_full": regress}, accounts, rejections)
    assert v["primary_full"]["code"] == "regression" and v["primary_full"]["regression"]


@pytest.mark.slow
def test_cli_smoke_test_writes_only_to_the_smoke_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "root"
    assert cli(["--smoke-test", "--root", str(root)]) == 0
    out = root / "outputs" / "_p19_smoke" / "p19_p2"
    assert (out / "p2_reject_model.md").exists() and (out / "p2_reject_model.json").exists()
    data = json.loads((out / "p2_reject_model.json").read_text(encoding="utf-8"))
    assert data["smoke"] is True and data["bootstrap_settings"]["block_days"] == 10 and data["bootstrap_settings"]["confidence"] == 0.9
    assert data["bootstrap_settings"]["seed"] == 20261215 and data["bootstrap_settings"]["n_boot"] == 10000
    assert not (root / "reports").exists()
    assert data["warmup_equal"] is True and data["max_identity_error"] <= 1e-9
    printed = capsys.readouterr().out
    assert "p2_reject_model.md" in printed and "warmup_equal=True" in printed
