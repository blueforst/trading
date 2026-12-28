"""Phase 30 · Track 2：清偿 Debt-4 的指数时间衰减先验 ``folds.time_decay_half_life_days``（docs/PHASE30_REGISTER.md 第 3.5 节 / 口径 K30-6 / K30-7）。

覆盖面：
1. ``dataset.FoldParams.time_decay_half_life_days`` 默认 ``None``（等权，原行为）与取值校验；
2. :func:`pipeline.time_decay_weights` 的手算例：``w_raw = 2^(−Δt / H)``、``Δt = fold.fit_end − 决策时刻``（天）、均值归一为 1.0、单调、
   ``Δt < 0`` 报错、开关关闭返回 ``None``；
3. 三场 Stage 2A 配置相对 ``p23_lgbm_base_v2.yaml`` 只改运行名与 ``folds`` 的三个键；63 折铺满 ``2021-03-01 ~ 2026-05-31 23:00``；未声明时该键不进
   快照 / 配置行 / 折缓存指纹 / 复用签名，声明后才进；``load_params`` 对口径之外的组合报错（其余模型类别 / 不带交易项的 MLP / 与分层权重同时 /
   非正数）；
4. LightGBM 接线：拟合段 ``sample_weight`` = 权重、早停验证段 ``eval_weight=None``；逐折登记 ``time_decay``；关闭时模型一个权重都收不到、逐折诊断不多键；
5. :func:`cost_aware.weighted_smooth_l1`（权重全 1 = 算术平均、单点权重 = 该样本损失、手算例）与 :func:`cost_aware.checked_decay`；
6. 正式配置冒烟（2 轮）：带衰减的 LightGBM 汇总带 ``time_decay``；带衰减的六时点成本感知 MLP（``p23_mlp_base_v2`` + 半衰期）逐折 ``cost_aware.time_decay``
   登记 ``w_min / w_max / 块均值的最小 / 最大``，同一种子的融合预测照常落盘；关闭时这些键都不出现。
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import test_phase10_ai_r15 as T10
import test_phase13a2_precision_upgrade as T13A2  # noqa: F401  (decoupled 夹具)
from src.config import UTC, REPO_ROOT, load_config
from src.indep_ai import backtester as bt
from pathlib import Path

from src.indep_ai import cells as ce
from src.indep_ai import cost_aware as ca
from src.indep_ai import dataset as ds
from src.indep_ai import models_mlp as mlp
from src.indep_ai import models_tree as tr
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp

quiet, flat_config = T10.quiet, T10.flat_config
decoupled = T13A2.decoupled  # 冒烟台历上的解耦世界（pytest 夹具）
AI_DIR = REPO_ROOT / "configs/indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs/phase30_matrix.yaml").read_text(encoding="utf-8"))["track2_debt4_adaptation"]
RUNS = {"p30_lgbm_m63_eq": (1, 63, None), "p30_lgbm_q21_hl540": (3, 21, 540.0), "p30_lgbm_m63_hl540": (1, 63, 540.0)}
HOUR = timedelta(hours=1)


# ======================================================================================
# 一、二、开关与权重公式
# ======================================================================================
def test_fold_params_carry_a_default_off_half_life_and_validate_it():
    assert ds.FoldParams().time_decay_half_life_days is None and ai.PHASE30_FOLD_KEYS == ("time_decay_half_life_days",)
    assert ai.DECAY_MODELS == (tr.LGBM, mlp.MLP_MULTITASK, ai.FILM_CTX)
    assert ds.FoldParams(time_decay_half_life_days=540.0).time_decay_half_life_days == 540.0
    for wrong in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="time_decay_half_life_days 必须 > 0"):
            ds.FoldParams(time_decay_half_life_days=wrong)


def test_time_decay_weights_follow_the_registered_formula_and_normalise_to_unit_mean():
    panel_start = datetime(2020, 1, 1, tzinfo=UTC)
    fit_end = datetime(2020, 1, 11, tzinfo=UTC)  # 面板起点之后 240 小时
    hour_idx = np.array([0, 48, 96, 144, 192, 240, 241, 300], dtype=np.int64)
    fit = np.array([0, 2, 3, 4, 5], dtype=np.int64)  # 拟合段的行：决策时刻分别早 10 / 6 / 4 / 2 / 0 天
    assert ai.time_decay_weights(hour_idx, fit, fit_end, panel_start, None) is None  # 关闭：不加权
    weights = ai.time_decay_weights(hour_idx, fit, fit_end, panel_start, 2.0)
    raw = np.power(2.0, -np.array([10.0, 6.0, 4.0, 2.0, 0.0]) / 2.0)
    assert weights.shape == fit.shape and np.array_equal(weights, raw / raw.mean())  # 逐位：w_raw / mean(w_raw)
    assert weights.mean() == pytest.approx(1.0, abs=1e-12) and (weights > 0).all() and np.isfinite(weights).all()
    assert weights[0] < weights[1] < weights[2] < weights[3] < weights[4] and weights[-1] > 1.0 > weights[0]  # 越近越重、归一后两端跨在 1 的两侧
    long_horizon = ai.time_decay_weights(hour_idx, fit, fit_end, panel_start, 540.0)
    assert long_horizon.std() < weights.std() and long_horizon.mean() == pytest.approx(1.0, abs=1e-12)  # 半衰期越长权重越平
    with pytest.raises(ValueError, match="晚于 fold.fit_end"):
        ai.time_decay_weights(hour_idx, np.array([6], dtype=np.int64), fit_end, panel_start, 2.0)  # 决策时刻晚于 fit_end：Δt < 0
    single = ai.time_decay_weights(hour_idx, np.array([5], dtype=np.int64), fit_end, panel_start, 2.0)
    assert single == np.array([1.0])  # 只有一天的样本：权重恒为 1


# ======================================================================================
# 三、配置与开关登记
# ======================================================================================
def test_three_stage2a_configs_only_change_run_name_and_the_three_fold_keys():
    base = flat_config(load_config(AI_DIR / "p23_lgbm_base_v2.yaml"))
    seen = []
    for name, (months, n_folds, half_life) in RUNS.items():
        matrix_row = next(item for item in MATRIX["stage2a_lgbm_runs"]["runs"] if item["id"] == name)
        config = load_config(AI_DIR / f"{name}.yaml")
        mine = flat_config(config)
        changed = {key for key in base.keys() | mine.keys() if base.get(key) != mine.get(key)}
        expected = {"run.name"} | ({"folds.time_decay_half_life_days"} if half_life is not None else set())
        expected |= ({"folds.test_months"} if months != 3 else set()) | ({"folds.n_folds"} if n_folds != 21 else set())  # 与骨架相同的键不算改动
        assert changed == expected, (name, changed)
        assert (config["folds"]["test_months"], config["folds"]["n_folds"], config["folds"].get("time_decay_half_life_days")) == (months, n_folds, half_life)
        assert (matrix_row["test_months"], matrix_row["n_folds"], matrix_row.get("time_decay_half_life_days")) == (months, n_folds, half_life)
        params = ai.load_params(config, run_id=name)
        assert params.folds.time_decay_half_life_days == half_life and params.model_kind == tr.LGBM
        folds = ds.build_folds(params.folds)
        assert len(folds) == n_folds and folds[0].test_start == datetime(2021, 3, 1, tzinfo=UTC) and folds[-1].test_end == datetime(2026, 5, 31, 23, tzinfo=UTC)
        if months == 1:  # 月度折：每折恰一个自然月（首折 2021-03：31 天）
            assert folds[0].test_start == datetime(2021, 3, 1, tzinfo=UTC) and folds[0].test_end == datetime(2021, 3, 31, 23, tzinfo=UTC)
            assert all(fold.test_end - fold.test_start < timedelta(days=32) for fold in folds)
        else:
            assert folds[0].test_end == datetime(2021, 5, 31, 23, tzinfo=UTC)  # 季度折：与 p23_lgbm_base_v2 逐日对齐
        assert params.folds.fit_start == datetime(2020, 7, 1, tzinfo=UTC) and params.folds.val_days == 30 and params.folds.purge_hours == 24
        document = yaml.safe_load(ai.snapshot(config, params))
        assert ("time_decay_half_life_days" in document["resolved"]["folds"]) == (half_life is not None)
        line = params.config_line()
        assert ("拟合段指数时间衰减" in line) == (half_life is not None)
        if half_life is not None:
            assert document["resolved"]["folds"]["time_decay_half_life_days"] == 540.0 and "2^(−Δt / 540 天" in line
        seen.append(params)
    world = ai.build_world(ai.smoke_params(seen[1]), smoke=True)
    fingerprints = {name: ai.world_fingerprint(world, ai.smoke_params(params)) for name, params in zip(RUNS, seen, strict=True)}
    assert len(set(fingerprints.values())) == 3  # 三个不同的指纹：不同切分 / 不同衰减参数的缓存互串不了（规格书 4.1 的重要校验）
    signatures = {name: ai._reuse_signature(ai.smoke_params(params))["folds"] for name, params in zip(RUNS, seen, strict=True)}
    assert "time_decay_half_life_days" not in signatures["p30_lgbm_m63_eq"] and signatures["p30_lgbm_q21_hl540"]["time_decay_half_life_days"] == 540.0
    plain = ai.load_params(load_config(AI_DIR / "p23_lgbm_base_v2.yaml"), run_id="p23_lgbm_base_v2")
    assert "time_decay_half_life_days" not in ai._reuse_signature(plain)["folds"]  # 已入库运行：复用签名逐位不变
    assert ai.fold_section({"folds": {}}, plain.folds) == {
        "fit_start": plain.folds.fit_start, "oos_start": plain.folds.oos_start, "oos_end": plain.folds.oos_end, "test_months": 3, "n_folds": 21,
        "val_days": 30, "purge_hours": 24,
    }


def test_load_params_refuses_the_decay_outside_its_scope():
    def lgbm(**folds):
        config = copy.deepcopy(load_config(AI_DIR / "p30_lgbm_q21_hl540.yaml"))
        config["folds"].update(folds)
        return config

    for wrong in (0, -5.0, "540", True, float("inf")):
        with pytest.raises(ValueError, match="time_decay_half_life_days 必须"):
            ai.load_params(lgbm(time_decay_half_life_days=wrong))
    with pytest.raises(ValueError, match="只支持"):
        ai.load_params({**lgbm(), "model": {"kind": tr.RIDGE, "params": {"alpha": 100.0}}})  # 其余模型类别等权：给出即报错
    plain_mlp = copy.deepcopy(load_config(AI_DIR / "p23_mlp_base_v2.yaml"))  # 去掉成本感知块的小批量 MLP（M0 骨架）
    for key in ("cost_aware", "trade_phases", "select_by_trade", "short_slope_fixed"):
        plain_mlp["model"]["params"].pop(key)
    plain_mlp["folds"]["time_decay_half_life_days"] = 540.0
    with pytest.raises(ValueError, match="只配交易项打开的 model.params.cost_aware"):
        ai.load_params(plain_mlp)  # 小批量路径没有样本权重：时间块路径（成本感知）才有
    tiered = lgbm()
    tiered["universe"] = {**tiered["universe"], "train_top_n": 50, "train_min_adv_usd": 50000000, "train_tier_weights": {"trade_pool": 1.0, "extra_pool": 0.3}}
    with pytest.raises(ValueError, match="不与 universe.train_tier_weights 同时使用"):
        ai.load_params(tiered)  # 两种拟合段加权会混杂（规格书 4.1）
    film = copy.deepcopy(load_config(AI_DIR / "p30_mlp_film_ctx.yaml"))
    film["folds"]["time_decay_half_life_days"] = 540.0
    assert ai.load_params(film).folds.time_decay_half_life_days == 540.0  # 带成本感知块的 MLP（M0 / FiLM）可用


# ======================================================================================
# 三之二、Stage 2A 的机械选型（规格书 4.3 节 / 口径 K30-8）
# ======================================================================================
def test_stage2a_selection_is_mechanical_with_the_registered_tie_rule():
    decide = ce.p30_stage2a_decide
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.20}, 0.01) == {
        "Adapt_mode": "m63_hl540", "rule_branch": "highest_six_phase_median", "six_phase_median": {"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.20}, "tie_tol": 0.01,
    }
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.20}, 0.15)["Adapt_mode"] == "m63_eq"  # 差值落在并列带内且都不劣于 q21：取更简洁的 m63_eq
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.108}, 0.01)["rule_branch"] == "tie_prefer_m63_eq"
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.10}, 0.01)["Adapt_mode"] == "m63_eq"  # 恰相等：登记顺序靠前
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.105}, 0.01)["Adapt_mode"] == "m63_eq"  # m63_eq 自己最高
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.12, "m63_hl540": 1.108}, 0.01)["Adapt_mode"] == "q21_hl540"  # 并列带内但都劣于 q21：取最高者
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.11}, 0.01)["Adapt_mode"] == "m63_hl540"  # 差值恰等于容差：不算并列带（严格小于）
    assert decide({"m63_eq": 1.10, "q21_hl540": 1.05, "m63_hl540": 1.095}, 0.01)["rule_branch"] == "highest_six_phase_median"  # m63_eq 自己最高：本来就是它
    assert decide({"m63_eq": 1.095, "q21_hl540": 1.05, "m63_hl540": 1.10}, 0.01)["rule_branch"] == "tie_prefer_m63_eq"  # m63_eq 略低也在并列带内
    with pytest.raises(ValueError, match="缺场"):
        decide({"m63_eq": 1.10, "q21_hl540": 1.05}, 0.01)
    matrix = ce.p30_load_matrix(REPO_ROOT)
    assert matrix["track2_debt4_adaptation"]["stage2b_selection_rule"]["metric"] == "six_phase_median_08"
    assert matrix["track2_debt4_adaptation"]["stage2b_selection_rule"]["record_path"] == "reports/indep_ai/phase30_adapt/stage2a_select.json"
    with pytest.raises(FileNotFoundError, match="尚未落盘"):
        ce.p30_stage2a_select(Path("_no_such_root_"), matrix)


# ======================================================================================
# 四、LightGBM 接线
# ======================================================================================
def test_fit_fold_passes_the_decay_as_sample_weight_only_and_registers_it(decoupled, monkeypatch) -> None:
    table = decoupled.table
    seen: dict[str, object] = {}

    def fake(tab, y, fit, val, test, spec, seed, **kwargs) -> ds.FoldFit:
        seen.update(fit=fit, val=val, test=test, **kwargs)
        return ds.FoldFit(pred_test=np.zeros(test.size), info={"best_epoch": 5, "n_epochs": 9, "val_loss": 0.01})

    monkeypatch.setattr(tr, "fit_predict_lgbm", fake)
    base = dict(window=decoupled.window, model_kind=tr.LGBM, model_params=tr.LgbmParams(), universe=SimpleNamespace(train_tier_weights=None))
    decayed = SimpleNamespace(**{**base, "folds": SimpleNamespace(time_decay_half_life_days=2.0)})
    _, _, row, model = ai.fit_fold(decoupled, decayed, 0, 42)
    fit = np.asarray(seen["fit"])
    expected = ai.time_decay_weights(table.hour_idx, fit, decoupled.folds[0].fit_end, decoupled.dense.start, 2.0)
    assert np.array_equal(seen["sample_weight"], expected) and seen["eval_weight"] is None  # 验证段不加权
    assert expected.mean() == pytest.approx(1.0, abs=1e-12) and expected.max() > 1.0 > expected.min()
    assert model is None and row["time_decay"] == {"half_life_days": 2.0, "w_min": float(expected.min()), "w_max": float(expected.max()),
                                                   "w_mean": pytest.approx(1.0, abs=1e-12), "n_fit": int(fit.size)}
    plain = SimpleNamespace(**base)
    _, _, row, _ = ai.fit_fold(decoupled, plain, 0, 42)
    assert seen["sample_weight"] is None and seen["eval_weight"] is None and "time_decay" not in row  # 关闭：原路径、逐折诊断不多键
    assert "time_decay" not in ai.load_params(load_config(AI_DIR / "p23_lgbm_base_v2.yaml")).config_line()


# ======================================================================================
# 五、成本感知路径的纯函数
# ======================================================================================
def test_weighted_smooth_l1_and_checked_decay():
    torch = pytest.importorskip("torch")
    pred, target = torch.tensor([1.0, 2.0, 3.0, 10.0]), torch.tensor([0.0, 2.0, 3.5, 4.0])
    losses = torch.nn.functional.smooth_l1_loss(pred, target, beta=1.0, reduction="none")
    ones = ca.weighted_smooth_l1(pred, target, torch.ones(4), 1.0)
    assert float(ones) == pytest.approx(float(losses.mean()), rel=1e-6)  # 权重全 1 = 算术平均
    assert float(ca.weighted_smooth_l1(pred, target, torch.tensor([0.0, 0.0, 0.0, 3.0]), 1.0)) == pytest.approx(float(losses[3]), rel=1e-6)  # 单点权重
    assert float(ca.weighted_smooth_l1(pred, target, torch.tensor([1.0, 1.0, 0.0, 0.0]), 1.0)) == pytest.approx(float((losses[0] + losses[1]) / 2), rel=1e-6)
    assert float(losses[3]) == pytest.approx(5.5) and float(losses[0]) == pytest.approx(0.5)  # 手算：|e| = 6 → 6 − 0.5；|e| = 1 → 0.5
    assert ca.checked_decay(None) is None and ca.checked_decay(np.array([0.5, 1.5])).size == 2
    for wrong in (np.array([0.0, 2.0]), np.array([-1.0, 3.0]), np.array([1.0, np.nan]), np.array([[0.5, 1.5]])):
        with pytest.raises(ValueError, match="有限正数"):
            ca.checked_decay(wrong)
    with pytest.raises(ValueError, match="均值必须恰为 1.0"):
        ca.checked_decay(np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="有限正数"):
        ca.checked_decay(np.array([0.5, 1.5]), n_fit=3)
    with pytest.raises(ValueError, match="均值必须恰为 1.0"):
        ca.fit_predict_cost_aware(None, SimpleNamespace(cost_aware=ca.CostAwareParams(lambda_fee=0.3, lambda_gross=0.03), model_kind=mlp.MLP_MULTITASK,
                                                          model_params=mlp.MlpParams(), rules=bt.TradingRules()), 0, 42, decay=np.array([0.5, 1.0]))


# ======================================================================================
# 六、正式配置冒烟
# ======================================================================================
@pytest.mark.slow
def test_smoke_registers_the_decay_for_lgbm_and_the_six_phase_cost_aware_mlp(tmp_path):
    config = load_config(AI_DIR / "p30_lgbm_q21_hl540.yaml")
    config["run"].update(output_dir=str(tmp_path / "unused"), reports_dir=str(tmp_path / "unused_reports"))
    summary = ai.run_indep_ai(config, smoke=True, save=False, console=quiet())
    assert summary["time_decay"]["n_runs"] > 0 and summary["time_decay"]["half_life_days"] == 540.0
    assert summary["time_decay"]["w_min"]["min"] < 1.0 < summary["time_decay"]["w_max"]["max"]
    for unit in summary["runs"].values():
        folds = [fold for member in unit["training"]["members"].values() for fold in member]
        assert folds and all(fold["time_decay"]["half_life_days"] == 540.0 and fold["time_decay"]["w_mean"] == pytest.approx(1.0, abs=1e-12) for fold in folds)
    assert "拟合段指数时间衰减权重（阶段三十 Track 2；半衰期 540 天" in rp.summary_markdown(summary)
    equal = load_config(AI_DIR / "p30_lgbm_m63_eq.yaml")
    equal["run"].update(output_dir=str(tmp_path / "unused"), reports_dir=str(tmp_path / "unused_reports"))
    assert "time_decay" not in ai.run_indep_ai(equal, smoke=True, save=False, console=quiet())  # 等权：没有这个键
    mlp_config = load_config(AI_DIR / "p23_mlp_base_v2.yaml")
    mlp_config["run"].update(output_dir=str(tmp_path / "unused"), reports_dir=str(tmp_path / "unused_reports"))
    mlp_config["folds"]["time_decay_half_life_days"] = 540.0
    summary = ai.run_indep_ai(mlp_config, smoke=True, save=False, console=quiet())
    assert summary["model"]["kind"] == mlp.MLP_MULTITASK and "time_decay" not in summary  # 成本感知路径的登记在逐折 cost_aware 块里
    for unit in summary["runs"].values():
        folds = [fold for member in unit["training"]["members"].values() for fold in member]
        assert folds and all(fold["cost_aware"]["time_decay"]["half_life_days"] == 540.0 for fold in folds)
        assert all(fold["cost_aware"]["time_decay"]["w_min"] < 1.0 < fold["cost_aware"]["time_decay"]["w_max"] for fold in folds)
        # 块均值的按行加权平均恰为 1.0：最小块均值 ≤ 1 ≤ 最大块均值，且都落在该折权重的 [w_min, w_max] 里（只有一块时三者几乎相等）
        assert all(fold["cost_aware"]["time_decay"]["chunk_mean_min"] <= 1.0 + 1e-6 <= fold["cost_aware"]["time_decay"]["chunk_mean_max"] + 2e-6 for fold in folds)
        assert all(fold["cost_aware"]["time_decay"]["w_min"] <= fold["cost_aware"]["time_decay"]["chunk_mean_min"] <= fold["cost_aware"]["time_decay"]["chunk_mean_max"] <= fold["cost_aware"]["time_decay"]["w_max"] for fold in folds)
    mlp_config["folds"].pop("time_decay_half_life_days")
    summary = ai.run_indep_ai(mlp_config, smoke=True, save=False, console=quiet())
    assert all("time_decay" not in fold["cost_aware"] for unit in summary["runs"].values() for member in unit["training"]["members"].values() for fold in member)
    assert not (tmp_path / "unused").exists()
