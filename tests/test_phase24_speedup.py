"""阶段二十四 Track 0（训练内回放剥离只读观测开关 ``trading.execution_watch``）的单测。

开 / 关两遍 :func:`src.indep_ai.cost_aware.fit_predict_cost_aware` 的测试段预测、并行选轮预测、验证损失、逐轮训练诊断（含梯度诊断）与
登记块逐位相同，且训练内的每一次回放都不带观测；完整流水线冒烟后，最终样本外评估的观测覆盖仍然完整（``hours_observed == hours_total``）。
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

try:
    import torch
except ModuleNotFoundError:  # 只装 CPU 依赖组合的环境：用到张量自动求导的用例按 needs_torch 跳过
    torch = None
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import pipeline as ai

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量自动求导的用例跳过")

AI_DIR = REPO_ROOT / "configs" / "indep_ai"


def _cfg(name: str) -> dict[str, Any]:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


VOLATILE_KEYS = frozenset({"seconds", "peak_rss_mb", "resident_mb", "peak_gpu_mb"})  # 耗时与内存读数（环境量，两遍之间本来就不同）


def _digest(value: Any) -> str:
    """把带 numpy 数组 / 浮点数的嵌套登记块变成可逐位比较的字符串（NaN 也原样保留；去掉耗时与内存读数）。"""
    def plain(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): plain(val) for key, val in item.items() if key not in VOLATILE_KEYS}
        if isinstance(item, (list, tuple)):
            return [plain(val) for val in item]
        if isinstance(item, np.ndarray):
            return {"__array__": item.dtype.str, "shape": list(item.shape), "values": [plain(val) for val in item.ravel().tolist()]}
        if isinstance(item, (np.floating, np.integer, np.bool_)):
            return plain(item.item())
        if isinstance(item, torch.Tensor):  # type: ignore[union-attr]
            return {"__tensor__": item.detach().cpu().numpy().dtype.str, "values": [plain(val) for val in item.detach().cpu().numpy().ravel().tolist()]}
        if isinstance(item, float) and np.isnan(item):
            return "__nan__"
        return item

    return json.dumps(plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


@pytest.fixture(scope="module")
def ca_world() -> ai.World:
    return ai.build_world(ai.smoke_params(ai.load_params(_cfg("p22_r1_six"))), smoke=True)


@pytest.mark.slow
@needs_torch
def test_stripping_execution_watch_inside_the_trainer_is_bit_identical(ca_world: ai.World, monkeypatch: pytest.MonkeyPatch) -> None:
    """六时点 + 并行选轮的配置（覆盖时间块回放与 ``_validation_trade_terms`` 两处）：观测开 / 关两遍逐位相同，训练内的回放一律不带观测。"""
    plain = ai.smoke_params(ai.load_params(_cfg("p22_r1_six")))
    assert plain.rules.execution_watch is False and plain.trade_phases is not None and plain.trade_phases.select_by_trade is True
    watched = dataclasses.replace(plain, rules=dataclasses.replace(plain.rules, execution_watch=True))
    assert watched.rules.execution_watch is True
    original = bt.run_backtest
    flags: list[bool] = []

    def spy(dense, pools, preds, rules, cost, *, start, end, **kwargs):
        flags.append(bool(rules.execution_watch))
        return original(dense, pools, preds, rules, cost, start=start, end=end, **kwargs)

    monkeypatch.setattr(ca.bt, "run_backtest", spy)
    kwargs = {"cs_loss": plain.cs_loss, "trade_phases": plain.trade_phases}  # 与 pipeline.fit_fold 的调用同参（并行选轮与六时点交易项由关键字传入）
    off = ca.fit_predict_cost_aware(ca_world, plain, 0, 5, **kwargs)
    on = ca.fit_predict_cost_aware(ca_world, watched, 0, 5, **kwargs)
    monkeypatch.setattr(ca.bt, "run_backtest", original)
    # 训练内的每一次回放（关与开两遍）都不带观测；两遍的回放次数相同
    assert flags and not any(flags) and len(flags) % 2 == 0
    # 逐位相同：测试段预测、并行选轮预测、验证损失、逐轮诊断（含梯度诊断）、登记块
    np.testing.assert_array_equal(off.pred_test, on.pred_test)
    assert "trade_phases" in off.info["cost_aware"] and "select_by_trade" in off.info["cost_aware"]["trade_phases"]  # 两处回放都走到了
    assert off.pred_test_alt is not None and on.pred_test_alt is not None
    np.testing.assert_array_equal(off.pred_test_alt, on.pred_test_alt)
    assert float(np.max(np.abs(off.pred_test - on.pred_test))) == 0.0
    assert _digest(off.info) == _digest(on.info)
    assert off.info["n_epochs"] == on.info["n_epochs"] and off.info["best_epoch"] == on.info["best_epoch"]
    assert _digest(off.info["cost_aware"]) == _digest(on.info["cost_aware"]) and off.info["cost_aware"]["identity_max"] <= 1e-10
    assert any("grad_terms" in entry for entry in off.info["history"])  # 梯度诊断逐轮在册（两遍逐位相同已由上面的登记块比较覆盖）
    assert _digest([entry.get("grad_terms") for entry in off.info["history"]]) == _digest([entry.get("grad_terms") for entry in on.info["history"]])
    assert _digest([entry.get("trade_select") for entry in off.info["history"]]) == _digest([entry.get("trade_select") for entry in on.info["history"]])


@pytest.mark.slow
@needs_torch
def test_trainer_refuses_nothing_new_when_the_watch_is_on(ca_world: ai.World) -> None:
    """观测开关不进交易项：λ_f = λ_g = 0 的纯监督快速路径在观测打开时同样可跑、同样逐位相同。"""
    plain = ai.smoke_params(ai.load_params(_cfg("p16_c0_seq")))
    watched = dataclasses.replace(plain, rules=dataclasses.replace(plain.rules, execution_watch=True))
    off, on = ca.fit_predict_cost_aware(ca_world, plain, 0, 5), ca.fit_predict_cost_aware(ca_world, watched, 0, 5)
    np.testing.assert_array_equal(off.pred_test, on.pred_test) and _digest(off.info) == _digest(on.info)


@pytest.mark.slow
@needs_torch
def test_the_final_out_of_sample_replay_keeps_a_complete_watch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """完整流水线冒烟（单时点成本感知 + 观测打开）：最终样本外评估的三个集成组、每一档成本的观测覆盖都完整，没有跳过的小时。"""
    cfg = _cfg("p21_g03_f03")
    assert cfg["trading"].get("execution_watch") is None or cfg["trading"]["execution_watch"] is False
    cfg = {**cfg, "run": {**cfg["run"], "output_dir": str(tmp_path / "outputs")}, "trading": {**cfg["trading"], "execution_watch": True}}
    params = ai.smoke_params(ai.load_params(cfg))
    assert params.rules.execution_watch is True and params.cost_aware is not None
    original = bt.run_backtest
    seen: list[bool] = []

    def spy(dense, pools, preds, rules, cost, *, start, end, **kwargs):
        seen.append(bool(rules.execution_watch))
        return original(dense, pools, preds, rules, cost, start=start, end=end, **kwargs)

    monkeypatch.setattr(ca.bt, "run_backtest", spy)  # ca.bt 与 pipeline 里的 bt 是同一个模块对象：训练内回放与最终评估回放都经过这里
    try:
        summary = ai.run_indep_ai(cfg, smoke=True, save=True, write_report=False)
    finally:
        monkeypatch.setattr(ca.bt, "run_backtest", original)
    levels = [level for rep in summary["runs"].values() for level in rep["levels"].values()]
    assert levels and all("execution_watch_coverage" in level for level in levels)
    for level in levels:
        coverage = level["execution_watch_coverage"]
        assert coverage["hours_total"] > 0 and coverage["hours_observed"] == coverage["hours_total"] and coverage["hours_skipped"] == 0
    assert any(seen)  # 最终评估回放带着观测；训练内的回放（False）在它前面
    assert not seen[0] and seen[-1] is True
