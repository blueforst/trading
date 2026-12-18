"""阶段十八 P1 · 训练安排三个开关（docs/PHASE18_REGISTER.md 第 3 节）：解析与组合校验、H 标签、样本次序与块序、
全关时配置快照 / 指纹 / 汇总逐字节不变，以及打开时的逐折登记。"""
from __future__ import annotations

import dataclasses
import json
from typing import Any

import numpy as np
import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import cost_aware as ca
from src.indep_ai import dataset as ds
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import train_schedule as ts
import tests.landed_paths as lp

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
REPORTS = REPO_ROOT / "reports" / "indep_ai"
NEW_CONFIGS = {  # 名称 → (训练安排, 隔离带小时数, 主动调仓步长, 相位)
    "p18_m2_seq": (None, 24, 1, 0), "p18_bshuffle": (("shuffle", None, True), 24, 1, 0), "p18_t256": (("time", None, False), 24, 1, 0),
    "p18_h24": (("shuffle", 24, False), 76, 1, 0), "p18_h48": (("shuffle", 48, False), 76, 1, 0), "p18_h72": (("shuffle", 72, False), 76, 1, 0),
    "p18_fr_c0_seq_2d": (None, 24, 2, 0), "p18_fr_c0_seq_2d_ph1": (None, 24, 2, 1), "p18_fr_c0_seq_3d": (None, 24, 3, 0),
    "p18_fr_c0_seq_3d_ph1": (None, 24, 3, 1), "p18_fr_c0_seq_3d_ph2": (None, 24, 3, 2),
}


def _cfg(name: str) -> dict[str, Any]:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


# ======================================================================================
# 一、纯函数
# ======================================================================================
def test_parse_strip_and_declared() -> None:
    assert ts.parse({}) is None and ts.parse({"hidden1": 96, "cost_aware": {"chunk_days": 20}}) is None
    assert ts.declared(None) == {} and ts.declared_cost_aware(None) == {}
    time_only = ts.parse({"sample_order": "time"})
    assert time_only == ts.TrainSchedule(sample_order="time") and not time_only.is_default
    assert ts.declared(time_only) == {"sample_order": "time"} and ts.declared_cost_aware(time_only) == {}
    wide = ts.parse({"label_horizon_hours": 72, "cost_aware": {"chunk_days": 20, "shuffle_chunks": True}})
    assert wide == ts.TrainSchedule(label_horizon_hours=72, shuffle_chunks=True)
    assert ts.declared(wide) == {"label_horizon_hours": 72} and ts.declared_cost_aware(wide) == {"shuffle_chunks": True}
    stripped = ts.strip({"hidden1": 96, "sample_order": "time", "label_horizon_hours": 48, "cost_aware": {"chunk_days": 20, "shuffle_chunks": True}})
    assert stripped == {"hidden1": 96, "cost_aware": {"chunk_days": 20}}  # 剩下的键正好交给 MlpParams / CostAwareParams 校验
    assert ts.strip({"hidden1": 96}) == {"hidden1": 96} and ts.TrainSchedule().is_default
    for bad in ({"sample_order": "random"}, {"label_horizon_hours": 36}, {"label_horizon_hours": True}, {"label_horizon_hours": 24.0}):
        with pytest.raises(ValueError, match="sample_order|label_horizon_hours"):
            ts.parse(bad)
    with pytest.raises(ValueError, match="映射"):
        ts.parse([1, 2, 3])  # type: ignore[arg-type]


def _validate(schedule: Any, **override: Any) -> None:
    base: dict[str, Any] = {
        "model_kind": mlp.MLP_MULTITASK, "mlp_kinds": mlp.MLP_KINDS, "hold_hours": 24, "purge_hours": 76, "label_mode": ds.LABEL_RESIDUAL,
        "cost_aware": ca.CostAwareParams(lambda_fee=0.0, lambda_gross=0.0),
    }
    ts.validate(schedule, **{**base, **override})


def test_validate_refuses_what_the_register_did_not_allow() -> None:
    _validate(None, model_kind="tcn", cost_aware=None)  # 全关时什么都不要求
    _validate(ts.TrainSchedule(label_horizon_hours=72))
    _validate(ts.TrainSchedule(sample_order="time"), cost_aware=None)
    with pytest.raises(ValueError, match="盖不住"):
        _validate(ts.TrainSchedule(label_horizon_hours=72), purge_hours=24)
    with pytest.raises(ValueError, match="不能小于"):
        _validate(ts.TrainSchedule(label_horizon_hours=24), hold_hours=48)
    with pytest.raises(ValueError, match="只配 absolute"):
        _validate(ts.TrainSchedule(label_horizon_hours=48), label_mode=ds.LABEL_RANK_GAUSS)
    with pytest.raises(ValueError, match="只配标准小批量"):
        _validate(ts.TrainSchedule(sample_order="time"))
    with pytest.raises(ValueError, match="只配纯监督"):
        _validate(ts.TrainSchedule(shuffle_chunks=True), cost_aware=ca.CostAwareParams(lambda_fee=0.1))
    with pytest.raises(ValueError, match="只配纯监督"):
        _validate(ts.TrainSchedule(shuffle_chunks=True), cost_aware=None)
    with pytest.raises(ValueError, match="只配 mlp_"):
        _validate(ts.TrainSchedule(sample_order="time"), model_kind="tcn")


def test_orders_and_purge() -> None:
    assert ts.batch_order(np.random.default_rng(7), 50).tolist() == np.random.default_rng(7).permutation(50).tolist()  # 缺省就是原来的打乱
    assert ts.batch_order(np.random.default_rng(7), 50, sample_order="time").tolist() == list(range(50))
    assert ts.chunk_order(None, 4).tolist() == [0, 1, 2, 3] and sorted(ts.chunk_order(np.random.default_rng(3), 4, shuffle=True).tolist()) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="生成器"):
        ts.chunk_order(None, 4, shuffle=True)
    with pytest.raises(ValueError, match="sample_order"):
        ts.batch_order(np.random.default_rng(7), 50, sample_order="random")
    ts.check_purge(76, 72)  # 登记的三场：72h 标签 + 一个 4H 决策槽
    with pytest.raises(ValueError, match="盖不住"):
        ts.check_purge(23, 24)


# ======================================================================================
# 二、配置：新开关只在 P1 的配置上出现，全部落在新基线的执行规则上
# ======================================================================================
def test_p1_configs_register_the_schedule_on_the_new_baseline() -> None:
    for name, (want, purge, stride, phase) in NEW_CONFIGS.items():
        params = ai.load_params(_cfg(name))
        schedule = None if want is None else ts.TrainSchedule(*want)
        assert params.train_schedule == schedule and params.run_name == name, name
        assert params.folds.purge_hours == purge and params.rules.decision_stride_days == stride and params.rules.decision_day_phase == phase
        assert params.rules.order_risk_review and params.rules.deadband_post_scale and params.fold_cache, name
        assert params.window.label_mode == ds.LABEL_RESIDUAL and params.model_kind == mlp.MLP_MULTITASK
    assert ai.load_params(_cfg("p18_m2_seq")).model_params.hidden1 == 384 and ai.load_params(_cfg("p18_m2_seq")).model_params.hidden2 == 256
    assert ai.load_params(_cfg("p18_t256")).cost_aware is None  # 标准小批量路径
    block = _cfg("p18_bshuffle")["model"]["params"]["cost_aware"]
    assert block == {**_cfg("p18_or_c0_seq")["model"]["params"]["cost_aware"], "shuffle_chunks": True}
    for hours in (24, 48, 72):  # H 三场除跨度外与 C0-seq 新基线只差隔离带
        other = _cfg(f"p18_h{hours}")
        base = _cfg("p18_or_c0_seq")
        assert {k: v for k, v in other["folds"].items() if k != "purge_hours"} == {k: v for k, v in base["folds"].items() if k != "purge_hours"}
        assert {k: v for k, v in other["model"]["params"].items() if k != "label_horizon_hours"} == base["model"]["params"]
        assert other["trading"] == base["trading"] and other["run"]["seeds"] == base["run"]["seeds"]


def test_older_configs_stay_off_and_land_the_same_snapshot() -> None:
    for name in ("p14_g2_p", "p15_m2_mlp_384", "p16_c0_seq", "p17_db_c0_seq", "p18_or_c0_seq", "p18_or_m0", "p13a_base"):
        assert ai.load_params(_cfg(name)).train_schedule is None, name
    for run_id in ("p14_g2_p", "p15_m2_mlp_384", "p16_c0_seq", "p18_or_c0_seq", "p18_or_m0"):  # 已入库的配置快照逐字节复现
        landed = lp.read_normalized(REPORTS / run_id / "config_snapshot.yaml")
        cfg = yaml.safe_load(landed)["config"]
        assert lp.normalize_text(ai.snapshot(cfg, ai.load_params(cfg, run_id=run_id))) == landed, run_id
    params = ai.load_params(_cfg("p18_or_c0_seq"))
    model = yaml.safe_load(ai.snapshot(_cfg("p18_or_c0_seq"), params))["resolved"]["model"]
    plain = {key: value for key, value in model.items() if key not in ("kind", "cost_aware", *ts.MODEL_KEYS)}
    assert plain == dataclasses.asdict(mlp.MlpParams()) and model["cost_aware"] == dataclasses.asdict(ca.CostAwareParams(lambda_fee=0.0, lambda_gross=0.0))
    assert not set(ts.MODEL_KEYS) & set(model) and "shuffle_chunks" not in model["cost_aware"]
    turned = _cfg("p18_t256")
    model = yaml.safe_load(ai.snapshot(turned, ai.load_params(turned)))["resolved"]["model"]
    assert model["sample_order"] == "time" and {key: value for key, value in model.items() if key != "sample_order" and key != "kind"} == dataclasses.asdict(mlp.MlpParams())
    shuffled = yaml.safe_load(ai.snapshot(_cfg("p18_bshuffle"), ai.load_params(_cfg("p18_bshuffle"))))["resolved"]["model"]
    assert shuffled["cost_aware"] == {**_cfg("p18_bshuffle")["model"]["params"]["cost_aware"]}
    for name in NEW_CONFIGS:  # 新配置的快照能原样读回
        cfg = _cfg(name)
        again = ai.load_params(yaml.safe_load(ai.snapshot(cfg, ai.load_params(cfg, run_id=name)))["config"], run_id=name)
        assert again == ai.load_params(cfg, run_id=name), name


# ======================================================================================
# 三、合成世界：H 标签、样本次序与块序、逐折登记
# ======================================================================================
@pytest.fixture(scope="module")
def world() -> ai.World:
    return ai.build_world(ai.smoke_params(ai.load_params(_cfg("p18_or_c0_seq"))), smoke=True)


@pytest.mark.slow
def test_horizon_table_scales_and_demeans_within_a_timestamp(world: ai.World) -> None:
    dense, table = world.dense, world.table
    assert ts.horizon_table(dense, table, 24) is table  # H = 24 就是原表
    wide = ts.horizon_table(dense, table, 72)
    raw = ds.forward_labels(dense, table.symbol_idx, table.hour_idx, 72)
    assert np.allclose(wide.y, raw * (24.0 / 72.0), equal_nan=True, rtol=0, atol=0) and not np.shares_memory(wide.y, table.y)
    assert np.allclose(wide.y_residual, ds.residual_labels(table.hour_idx, raw) * (24.0 / 72.0), equal_nan=True, rtol=0, atol=0)
    assert wide.tab is table.tab and wide.symbol_idx is table.symbol_idx and wide.y.shape == table.y.shape
    edges = np.flatnonzero(np.diff(table.hour_idx)) + 1  # 同一决策时点内去均值：每个时点里有效残差之和为 0
    for part in np.split(np.arange(table.n), edges)[::7]:
        finite = np.isfinite(wide.y_residual[part])
        assert abs(float(wide.y_residual[part][finite].sum())) < 1e-12 * max(1, int(finite.sum()))
    assert ts.horizon_table(dense, dataclasses.replace(table, y_residual=None), 48).y_residual is None  # absolute 模式保持 None
    with pytest.raises(ValueError, match="排序高斯"):
        ts.horizon_table(dense, dataclasses.replace(table, y_rank_gauss=table.y), 48)
    with pytest.raises(ValueError, match="登记"):
        ts.horizon_table(dense, table, 36)
    assert ai.with_label_horizon(world, ai.load_params(_cfg("p18_or_c0_seq"))) is world  # 全关：同一个对象
    fold = len(world.folds) - 1
    scheduled = ai.smoke_params(ai.load_params(_cfg("p18_h72")))
    wide_world = ai.build_world(scheduled, smoke=True)  # 正式流水线里折切分与标签来自同一份参数（隔离带 76）
    switched = ai.with_label_horizon(wide_world, scheduled)
    assert switched is not wide_world and switched.codes is wide_world.codes and switched.dense is wide_world.dense
    fit, val, test = ds.split_indices(switched.table, switched.codes, fold)
    plain_fit, plain_val, plain_test = ds.split_indices(world.table, world.codes, fold)
    assert np.isfinite(switched.table.y_fit[fit]).all() and np.isfinite(switched.table.y_fit[val]).all()  # 拟合 / 验证段只收 H 标签有效的样本
    assert np.array_equal(test, plain_test)  # 测试段一行不少：缺未来标签的样本照常出预测
    assert int(switched.table.hour_idx[fit].max()) <= int(world.table.hour_idx[plain_fit].max()) - 52  # 隔离带 76 对 24：拟合段右端提前至少 52 小时
    assert int(switched.table.hour_idx[val].max()) <= int(world.table.hour_idx[plain_val].max()) - 52
    coverage = ts.label_coverage(switched.table, fit, val, test)
    assert coverage["test"]["n"] == plain_test.size and coverage["test"]["n_labeled"] < coverage["test"]["n"]
    with pytest.raises(ValueError, match="盖不住"):
        ai.with_label_horizon(world, dataclasses.replace(scheduled, folds=dataclasses.replace(scheduled.folds, purge_hours=24)))


@pytest.mark.slow
def test_sample_order_and_chunk_shuffle_in_the_trainers(world: ai.World) -> None:
    base = ai.smoke_params(ai.load_params(_cfg("p18_or_c0_seq")))
    chunked = dataclasses.replace(base, cost_aware=dataclasses.replace(base.cost_aware, chunk_days=5))  # 合成日历短：20 日一块只有一块，改 5 日才有块序可打乱
    shuffled = dataclasses.replace(chunked, train_schedule=ts.TrainSchedule(shuffle_chunks=True))
    table = world.table
    fit, val, test = ds.split_indices(table, world.codes, 0)
    aux = ds.forward_aux_labels(world.dense, table.symbol_idx, table.hour_idx, window=base.window.hold_hours)

    def run(order: Any) -> Any:
        return mlp.fit_predict_mlp(
            table.tab, table.y_fit, aux, fit, val, test, base.model_params, mlp.MLP_MULTITASK, 42, label_clip=base.window.label_clip,
            table_clip=base.window.table_clip, sample_order=order,
        )

    default, shuffled_rows, time_rows = run(None), run("shuffle"), run("time")
    assert np.array_equal(default.pred_test, shuffled_rows.pred_test) and default.info["best_epoch"] == shuffled_rows.info["best_epoch"]
    assert not np.array_equal(default.pred_test, time_rows.pred_test)  # 按时间取批是另一条训练轨迹
    with pytest.raises(ValueError, match="sample_order"):
        run("random")
    plain = ca.fit_predict_cost_aware(world, chunked, 0, 42)
    mixed = ca.fit_predict_cost_aware(world, shuffled, 0, 42)
    assert mixed.info["cost_aware"]["n_chunks"] >= 2 and mixed.info["cost_aware"]["n_chunks"] == plain.info["cost_aware"]["n_chunks"]
    assert not np.array_equal(plain.pred_test, mixed.pred_test)
    assert np.array_equal(mixed.pred_test, ca.fit_predict_cost_aware(world, shuffled, 0, 42).pred_test)  # 同种子确定
    with pytest.raises(ValueError, match="纯监督路径"):
        ca.fit_predict_cost_aware(world, dataclasses.replace(shuffled, cost_aware=ca.CostAwareParams()), 0, 42)
    _, _, row, _ = ai.fit_fold(world, base, 0, 42)
    assert "train_schedule" not in row
    _, _, row, _ = ai.fit_fold(world, shuffled, 0, 42)
    assert row["train_schedule"] == {
        "sample_order": "shuffle", "label_horizon_hours": None, "shuffle_chunks": True, "updates_per_epoch": row["cost_aware"]["n_chunks"],
    }
    _, _, row, _ = ai.fit_fold(world, dataclasses.replace(base, cost_aware=None, train_schedule=ts.TrainSchedule(sample_order="time")), 0, 42)
    assert row["train_schedule"]["updates_per_epoch"] == (row["n_fit"] + 255) // 256 and "cost_aware" not in row
    assert ai.world_fingerprint(world, base) != ai.world_fingerprint(world, shuffled)  # 打开时指纹才变（按折完成标记不被误用）
    wide = dataclasses.replace(base, train_schedule=ts.TrainSchedule(label_horizon_hours=72))
    assert ai.world_fingerprint(world, base) != ai.world_fingerprint(world, wide) != ai.world_fingerprint(world, shuffled)


@pytest.mark.slow
@pytest.mark.parametrize("name", ("p18_t256", "p18_bshuffle", "p18_h72"))
def test_pipeline_smoke_registers_the_train_schedule(name: str) -> None:
    import tests.test_phase10_ai_r15 as T10

    summary = ai.run_indep_ai(_cfg(name), smoke=True, save=False, console=T10.quiet())
    block = summary["train_schedule"]
    schedule = ai.load_params(_cfg(name)).train_schedule
    assert (block["sample_order"], block["label_horizon_hours"], block["shuffle_chunks"], block["purge_hours"]) == (
        schedule.sample_order, schedule.label_horizon_hours, schedule.shuffle_chunks, 76 if schedule.label_horizon_hours else 24,
    )
    assert block["rule"] == ts.RULE_TEXT and set(block["units"]) == {str(unit) for unit in summary["runs"]}
    for unit, part in block["units"].items():
        training = summary["runs"][unit]["training"]
        rows = [row for folds in (training.get("members") or {"": training["folds"]}).values() for row in folds]
        assert part["n_fits"] == len(rows) > 0 and all(row["train_schedule"]["updates_per_epoch"] > 0 for row in rows)
        assert part["best_epoch"]["median"] == float(np.median([row["best_epoch"] for row in rows]))
        assert part["cumulative_steps"]["median"] == float(np.median([row["best_epoch"] * row["train_schedule"]["updates_per_epoch"] for row in rows]))
        assert ("label_coverage" in part) == (schedule.label_horizon_hours is not None)
        if "label_coverage" in part:
            assert part["label_coverage"]["test"]["n_labeled"] < part["label_coverage"]["test"]["n"]  # 测试段缺标签的样本照常出预测
    markdown = rp.summary_markdown(summary)
    assert "训练安排（阶段十八 P1" in markdown and "累计更新步数" in markdown
    plain = ai.run_indep_ai(_cfg("p18_or_c0_seq"), smoke=True, save=False, console=T10.quiet()) if name == "p18_t256" else None
    assert plain is None or "train_schedule" not in plain and "训练安排" not in rp.summary_markdown(plain)


@pytest.mark.slow
def test_batch_equivalence_diagnostic_smoke() -> None:
    import scripts.diagnose_phase18_batch_equivalence as diag

    assert diag.main(["--smoke-test", "--root", str(REPO_ROOT)]) == 0
    data = json.loads((REPO_ROOT / "outputs" / "_p18_smoke" / "batch_equivalence.json").read_text(encoding="utf-8"))
    assert data["self_check"]["passed"] and data["passed"] and data["verdict"]["float32"]["consistent"] and data["verdict"]["float64"]["consistent"]
    assert data["float64"]["grads"]["norm_rel"] < 1e-12 and data["float32"]["grads"]["norm_rel"] < 1e-6
    markdown = (REPO_ROOT / "outputs" / "_p18_smoke" / "batch_equivalence.md").read_text(encoding="utf-8")
    assert "实测成立" in markdown and "自检" in markdown and "| 精度 |" in markdown and "float32 一致" in markdown
