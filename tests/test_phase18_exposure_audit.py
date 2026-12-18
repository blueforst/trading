"""阶段十八 P0 · 执行敞口历史审计（``src/indep_ai/exposure_audit.py``、``scripts/audit_phase18_exposure.py``；docs/PHASE18_REGISTER.md 第 2 节）。

一、纯函数：超限判定与连续段、三条路径的交易规则、损益变化分解的恒等式、放行条件的每个分支、入库汇总总览与首页直答；
二、合成世界（阶段十六的冒烟面板 + 合成预测，四组「模型」× 三条路径 × 三个集成组）：统计与渲染链路——旧路径上复核前 = 复核后、
    订单复核对可避免的超限归零、放行条件成立、最差事件与逐笔最大案例自洽、Markdown 每张表的列数对齐且可序列化成 JSON；
三、伪造的入库树（十二场运行的汇总 / 配置快照 / 组级预测 / 本地明细）：``real_replays`` 的装载与对账链路，缺一场即报错；
四、命令行入口 ``--smoke-test`` 只写 outputs/。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase18_order_review as T0
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import exposure_audit as ea
from src.indep_ai import order_review as orv
from src.indep_ai import pipeline as ai
from src.indep_ai import turnover as tv
from src.indep_ai.report import jsonable

CODES, PATHS = ea.CODES, ea.PATHS


# ======================================================================================
# 一、纯函数
# ======================================================================================
def test_over_limit_and_longest_stretch():
    assert ea.over_limit(0.20, 1.0, 0.20, 1.0) == (False, 0.0, 0.0)  # 恰好等于上限：容差之内不算超限
    hit, net_pp, gross_pp = ea.over_limit(-0.215, 1.0, 0.20, 1.0)  # 超出量用百分点
    assert hit and net_pp == pytest.approx(1.5) and gross_pp == 0.0
    hit, net_pp, gross_pp = ea.over_limit(0.0, 1.2956, 0.20, 1.0)
    assert hit and net_pp == 0.0 and gross_pp == pytest.approx(29.56)
    assert ea.over_limit(0.9, 0.5, None, 1.0) == (False, 0.0, 0.0) and ea.over_limit(0.9, 1.5, None, 1.0) == (True, 0.0, 50.0)  # 没有净敞口上限这道约束：只看总名义
    assert ea.longest_stretch([]) == (0, 0, 0) and ea.longest_stretch([False, False]) == (0, 0, 0)
    assert ea.longest_stretch([True, False, True, True, False, True]) == (4, 2, 2)
    assert ea.longest_stretch([False, True, True, True]) == (3, 3, 1)


def test_rules_for_paths_only_toggle_the_registered_switches():
    base = T0.rules(order_risk_review=True)
    assert (base.deadband_post_scale, base.order_risk_review) == (True, True)
    old, scaled, review = (ea.rules_for(base, path) for path in PATHS)
    assert (old.deadband_post_scale, old.order_risk_review) == (False, False)
    assert (scaled.deadband_post_scale, scaled.order_risk_review) == (True, False)
    assert (review.deadband_post_scale, review.order_risk_review) == (True, True)
    assert all(item.decision_stride_days == 1 and item.decision_day_phase == 0 for item in (old, scaled, review))
    assert dataclasses.replace(base, decision_stride_days=3, decision_day_phase=2) != base and ea.rules_for(base, "order_review").decision_stride_days == 1
    with pytest.raises(ValueError, match="未登记的路径"):
        ea.rules_for(base, "anything")
    assert [ea.MODELS[i][3] for i in range(4)] == ["p18_or_g2_0", "p18_or_m0", "p18_or_m2", "p18_or_c0_seq"] and PATHS == ("old_deadband", "post_scale_deadband", "order_review")


def _level(net: float, fees: float, price: float, funding: float, unrealized: float) -> dict[str, Any]:
    return {"pnl": {"net": net, "sum_fees": fees, "sum_price_pnl": price, "sum_funding": funding, "unrealized_end": unrealized}}


def test_pnl_shift_decomposes_into_gross_and_fee_relief():
    before, after = _level(0.10, 0.03, 0.20, -0.05, 0.02), _level(0.12, 0.025, 0.21, -0.04, 0.015)
    shift = ea.pnl_shift(before, after)
    assert shift["net"] == pytest.approx(0.02) and shift["gross"] == pytest.approx(0.015) and shift["fees_relief"] == pytest.approx(0.005)
    assert shift["residual"] == pytest.approx(0.0, abs=1e-15) and shift["net"] == pytest.approx(shift["gross"] + shift["fees_relief"])
    assert (shift["price_pnl"], shift["funding"], shift["unrealized"]) == (pytest.approx(0.01), pytest.approx(0.01), pytest.approx(-0.005))


def _table(eff_breach: int, infeasible: int) -> dict[str, Any]:
    return {"eff": {"n_breach_total": eff_breach}, "review": {"n_infeasible_total": infeasible}}


def test_release_checks_fail_on_each_registered_condition():
    tables = {code: {"order_review": _table(4, 4)} for code in CODES}
    good_shift = {"residual": 0.0}
    repro = {"compat_exit": 1, "compat_text": "8 例中突破上限的 5 例", "review_exit": 0, "review_text": "订单复核打开：8 例中突破上限的 0 例"}
    audits = {("a",): {"attribution": {"identity": {"fees": 1e-15}}, "reconciliation": {"n_checks": 24}}}
    passed = ea.release_checks(tables, [good_shift], repro, audits=audits, gate_1="passed")
    assert passed["passed"] is True and {key: value["passed"] for key, value in passed["checks"].items()} == {
        "eight_cases_compliant": True, "compat_keeps_the_failures": True, "avoidable_breaches_zero": True, "no_missed_fees": True, "ledgers_reconciled": True,
        "pnl_shift_explained": True, "default_off_and_regression": True,
    }
    assert passed["n_infeasible_per_model"] == [4] * 4
    assert ea.release_checks(tables, [good_shift], repro, audits=audits, gate_1="failed")["passed"] is False  # 全量测试没过：放行条件不过
    unknown = ea.release_checks(tables, [good_shift], repro, audits=audits)
    assert unknown["checks"]["default_off_and_regression"] == {"passed": None, "gate_1": "unknown"}
    assert unknown["verdict"] == "pending" and unknown["passed"] is False and unknown["pending"] == ["default_off_and_regression"] and unknown["failed"] == []
    assert "还没有如实告知" in ea.release_verdict_text(unknown) and "放行结论待定" in ea.release_verdict_text(unknown)  # Gate 1 未告知时不叫「全部通过」
    assert "正式模型对比可以继续" in ea.release_verdict_text(passed) and "不得启动" in ea.release_verdict_text({"verdict": "failed"})
    # 每一项单独弄坏都要判不过
    broken = dict(tables)
    broken[CODES[2]] = {"order_review": _table(5, 4)}  # 可避免的超限 1 次
    verdict = ea.release_checks(broken, [good_shift], repro, audits=audits)
    assert verdict["passed"] is False and verdict["checks"]["avoidable_breaches_zero"]["avoidable_per_model"][CODES[2]] == 1
    assert ea.release_checks(tables, [good_shift], {**repro, "review_exit": 1}, audits=audits)["checks"]["eight_cases_compliant"]["passed"] is False
    assert ea.release_checks(tables, [good_shift], {**repro, "compat_exit": 0}, audits=audits)["checks"]["compat_keeps_the_failures"]["passed"] is False
    assert ea.release_checks(tables, [good_shift], repro, audits={("a",): {"attribution": {"identity": {"fees": 1e-6}}, "reconciliation": {"n_checks": 24}}})["passed"] is False
    assert ea.release_checks(tables, [{"residual": 1e-6}], repro, audits=audits)["checks"]["pnl_shift_explained"] == {"passed": False, "max_residual": 1e-6}
    # 合成世界：与复现脚本有关的两项不判定，其余全过即通过；Gate 1 不告知则仍是待定
    smoke = ea.release_checks(tables, [good_shift], None, audits=audits, gate_1="passed")
    assert smoke["passed"] is True and smoke["pending"] == [] and smoke["checks"]["eight_cases_compliant"]["passed"] is None
    assert smoke["checks"]["compat_keeps_the_failures"]["passed"] is None
    assert ea.release_checks(tables, [good_shift], None, audits=audits)["verdict"] == "pending"


def _summary(run_id: str, groups: tuple[str, ...], sharpes: tuple[float, ...]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "runs": {
            group: {"levels": {"0.0800%": {
                "metrics": {"sharpe": sharpe, "ann_return": 0.10 * sharpe, "max_drawdown": -0.10, "worst_month": -0.05},
                "turnover": {"monthly_one_way_turnover": 5.0 + sharpe}, "pnl": {"net": 0.5 * sharpe, "sum_fees": 0.4}, "max_net_exposure": 0.2, "max_mtm_leverage": 1.1,
            }}} for group, sharpe in zip(groups, sharpes, strict=True)
        },
    }


def test_landed_performance_summarises_groups():
    perf = ea.landed_performance(_summary("p18_or_g2_0", ("g1", "g2", "g3"), (1.0, 2.0, 3.0)), "0.0800%")
    assert perf["groups"] == ["g1", "g2", "g3"] and perf["sharpe"] == {"median": 2.0, "min": 1.0, "max": 3.0, "values": [1.0, 2.0, 3.0]}
    assert perf["net"]["median"] == pytest.approx(1.0) and perf["gross"]["values"] == pytest.approx([0.9, 1.4, 1.9])
    assert perf["turnover"]["median"] == pytest.approx(12.0 * 7.0) and perf["max_drawdown"]["median"] == pytest.approx(-0.10)
    assert ea.landed_performance(_summary("x", ("g1",), (float("nan"),)), "0.0800%")["sharpe"] == {"median": None, "min": None, "max": None, "values": [None]}


# ======================================================================================
# 二、合成世界：统计与渲染链路
# ======================================================================================
def _assert_tables_align(markdown: str) -> None:
    """每张 Markdown 表格的每一行单元格数与表头相同（单元格里的竖线会拆开一行）。"""
    width = None
    for number, line in enumerate(markdown.split("\n"), 1):
        if line.startswith("|"):
            cells = line.count("|") - int(line.endswith("|"))
            width = cells if width is None else width
            assert cells == width, (number, line[:90])
        else:
            width = None


@pytest.fixture(scope="module")
def smoke() -> dict[str, Any]:
    from scripts.audit_phase18_exposure import smoke_bundle

    return smoke_bundle()


@pytest.fixture(scope="module")
def report(smoke: dict[str, Any]) -> dict[str, Any]:
    return ea.build_audit_report(bundle=smoke, created_at=dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc))


@pytest.mark.slow
def test_smoke_tables_and_release_conditions(smoke: dict[str, Any], report: dict[str, Any]) -> None:
    data = report["data"]
    assert set(data["tables"]) == set(CODES) and all(set(item) == set(PATHS) for item in data["tables"].values())
    assert data["smoke"] is True and data["repro"] is None and data["groups"] == smoke["groups"] and data["window"] == smoke["window"]
    for code in CODES:
        for path in ("old_deadband", "post_scale_deadband"):
            table = data["tables"][code][path]
            assert table["eff"]["n_breach_total"] == table["pre"]["n_breach_total"] > 0 and table["review"] is None and "residual_events" not in table
            assert table["target"]["n_breach_total"] == 0  # 约束后目标始终合规：每一次复核前超限都是「原本合规、被取消的指令让它超限」
            assert table["causes"]["other"] == 0 and table["causes"]["deadband_filter"] == table["pre"]["n_breach_total"]
        table = data["tables"][code]["order_review"]
        assert table["eff"]["n_breach_total"] == table["review"]["n_infeasible_total"] <= table["pre"]["n_breach_total"]
        assert table["review"]["n_eff_breach_total"] == table["eff"]["n_breach_total"] and table["review"]["n_pre_breach_total"] == table["pre"]["n_breach_total"]
        assert table["risk_reduce"]["n_fills"] <= table["review"]["n_risk_reduce_total"] == table["review"]["n_review_forced_total"]
        assert table["attribution"]["identity"]["fees"] < 1e-12 and table["attribution"]["n_unmatched"] == 0
        # 成交后才超限的最大幅度：没有这类决策点时是 0，有则大于 0（百分点）
        assert (max(table["post_breach_max_pp_net"], table["post_breach_max_pp_gross"]) > 0.0) == (table["n_eff_ok_post_breach"] > 0)
        if table["risk_reduce"]["n_fills"]:
            assert table["attribution"]["by_trigger"][tv.T_RISK_REDUCE]["fees"] == pytest.approx(table["risk_reduce"]["fees"], abs=1e-15)
            assert table["attribution"]["by_group"][tv.G_FORCED]["fees"] >= table["risk_reduce"]["fees"] - 1e-15
    release = data["release"]
    assert release["verdict"] == "pending" and release["passed"] is False and release["failed"] == []  # 报告夹具没有告知 Gate 1
    assert release["pending"] == ["default_off_and_regression"] and release["checks"]["eight_cases_compliant"]["passed"] is None
    assert release["checks"]["compat_keeps_the_failures"]["passed"] is None
    assert release["checks"]["avoidable_breaches_zero"] == {"passed": True, "avoidable_per_model": {code: 0 for code in CODES}}
    assert release["checks"]["ledgers_reconciled"] == {"passed": True, "n_checks": 36 * 16} and data["n_reconciliation_checks"] == 36 * 16
    for code in CODES:  # 相邻路径的损益变化全部可解释；跨组中位数来自逐集成组的分解
        for pair in data["shifts"][code].values():
            for name, _ in ea.TRANSITIONS:
                assert abs(pair[name]["residual"]) < 1e-12 and pair[name]["net"] == pytest.approx(pair[name]["gross"] + pair[name]["fees_relief"], abs=1e-12)
        perf = data["performance"][code]
        assert [perf[path]["run_id"] for path in PATHS] == [f"smoke_{code}_{path}" for path in PATHS]
        assert all(boot is None or boot["excludes_zero"] in (True, False) for boot in data["bootstrap"][code].values())
    assert set(report["frames"]) == {(code, path, rep) for code in CODES for path in PATHS for rep in smoke["groups"]}


@pytest.mark.slow
def test_smoke_worst_events_and_max_case(smoke: dict[str, Any], report: dict[str, Any]) -> None:
    dense, data = smoke["dense"], report["data"]
    for code in CODES:
        for path in PATHS:
            table = data["tables"][code][path]
            events = table["worst_events"]
            assert len(events) <= 3 and [event["max_pp"] for event in events] == sorted((event["max_pp"] for event in events), reverse=True)
            for event in events:  # 每个事件在逐集成组的明细里找得到，而且确实超限
                item = smoke["audits"][(code, path, event["group"])]["breaches"][event["hour_idx"]]
                assert item["max_pp"] == event["max_pp"] > 0 and item["flags"] == event["flags"] and set(item["flags"]) <= set(ea.CAUSES)
                assert str(dense.time_of(event["hour_idx"])) == event["time"]
            if not events:
                assert table["max_case"] is None
                continue
            case = table["max_case"]
            assert (case["group"], case["max_pp"], case["flags"]) == (events[0]["group"], events[0]["max_pp"], events[0]["flags"])
            assert case["portfolios"]["pre"]["over"] is True and case["portfolios"]["target"]["over"] is False
            assert case["contracts"] and all(set(ea.CONTRACT_KEYS) <= set(item) and set(ea.TRACE_FIELDS) <= set(item) for item in case["contracts"])
            assert math.fsum(item["pre_w"] for item in case["contracts"]) == pytest.approx(case["portfolios"]["pre"]["net"], abs=1e-12)
            assert math.fsum(item["eff_w"] for item in case["contracts"]) == pytest.approx(case["portfolios"]["eff"]["net"], abs=1e-12)
            assert str(dense.time_of(case["hour_idx"])) == case["time"] and len(case["aftermath"]) <= 12
            assert (case["net_pp"], case["gross_pp"]) == (events[0]["net_pp"], events[0]["gross_pp"])
    stats = ea.exposure_stats(smoke["results"][(CODES[0], "order_review", smoke["groups"][0])])
    assert stats["n_eff_ok_post_breach"] == stats["n_post_breach_fee_only"] + stats["n_post_breach_price_gap"]
    assert stats["review"]["n_eff_breach"] == stats["review"]["n_infeasible"] == stats["eff"]["n_breach"]
    assert (max(stats["post_breach_max_pp_net"], stats["post_breach_max_pp_gross"]) > 0.0) == (stats["n_eff_ok_post_breach"] > 0)
    # 逐笔最大案例：两条旧路径上超出量最大的决策点，连同同一时点在订单复核重放里的处理
    picked = data["case"]
    worst = max(
        (data["tables"][code][path]["max_case"] for code in CODES for path in PATHS[:2] if data["tables"][code][path]["max_case"] is not None),
        key=lambda item: item["max_pp"],
    )
    assert picked["path"] in PATHS[:2] and picked["old"]["max_pp"] == worst["max_pp"] > 0
    assert (picked["old"]["group"], picked["old"]["hour_idx"]) == (worst["group"], worst["hour_idx"])
    review = picked["review"]
    assert (review["hour_idx"], review["time"]) == (picked["old"]["hour_idx"], picked["old"]["time"])
    assert set(review["counts"]) == {"n_compressed", "n_cut", "n_forced"} and review["portfolios"]["eff"]["over"] is False
    assert "### 3.1 同一决策点在订单复核打开的重放里" in report["markdown"]


@pytest.mark.slow
def test_smoke_markdown_is_well_formed_and_serialisable(report: dict[str, Any]) -> None:
    markdown, data = report["markdown"], report["data"]
    for title in (
        "## 0. 首页直答", "## 1. 缺陷与合成复现", "## 2. 历史审计", "### 2.1", "### 2.2", "### 2.3", "## 3. 逐笔最大案例", "## 4. 三条路径对照", "### 4.1",
        "### 4.2", "### 4.3", "## 5. 精确费用归因", "### 5.1", "### 5.2", "## 6. 放行条件核对与停止条件", "## 7. 口径说明",
    ):
        assert title in markdown, title
    assert "合成世界（冒烟，数字无实际意义）" in markdown and "n/a（合成世界）" in markdown
    assert "未判定" not in markdown and "n/a（合成世界）" in markdown  # 合成世界里 Gate 1 那一行同样记 n/a
    assert "放行结论待定" in markdown and "正式模型对比要等 Gate 1 告知为通过之后才能启动" in markdown and "正式模型对比可以继续" not in markdown
    assert "|净|" not in markdown and "nan" not in markdown.lower().replace("financ", "")
    _assert_tables_align(markdown)
    text = json.dumps(jsonable(data), ensure_ascii=False)
    assert "NaN" not in text and "Infinity" not in text and json.loads(text)["release"]["verdict"] == "pending"
    answers = data["answers"]
    assert set(answers) == {"old_paths", "causes", "review", "performance", "recommendation"} and all("**" not in value for value in answers.values())
    total = sum(data["tables"][code][path]["pre"]["n_breach_total"] for code in CODES for path in ("old_deadband", "post_scale_deadband"))
    assert f"超限 {total:,} 次" in answers["old_paths"] and "笔穿过死区的必要减仓" in answers["recommendation"]
    assert data["gate_1"] == "unknown" and data["created_at"] == "2026-12-18T00:00:00+00:00"


# ======================================================================================
# 三、伪造的入库树：装载与对账链路
# ======================================================================================
def _smoke_config(cfg: dict[str, Any], output_dir: str) -> dict[str, Any]:
    """把真实配置换成冒烟日历（与 ``ai.smoke_params`` 同一套切分）与临时输出目录。"""
    iso = lambda value: value.isoformat()  # noqa: E731
    return {
        **cfg, "run": {**cfg["run"], "output_dir": output_dir},
        "data": {**cfg["data"], "start": iso(ai.SMOKE_START), "end": iso(ai.SMOKE_OOS_END)},
        "folds": {
            **cfg["folds"], "fit_start": iso(ai.SMOKE_FIT_START), "oos_start": iso(ai.SMOKE_OOS_START), "oos_end": iso(ai.SMOKE_OOS_END),
            "test_months": 1, "n_folds": 2, "val_days": 10,
        },
    }


@pytest.mark.slow
def test_real_replays_load_a_fabricated_landed_tree(smoke: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.indep_ai import universe as un

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "indep_ai" / "p18_or_g2_0.yaml").read_text(encoding="utf-8"))
    dense, groups, base = smoke["dense"], smoke["groups"], smoke["base_tag"]
    params = ai.smoke_params(ai.load_params(cfg))
    root = tmp_path / "repo"
    config = _smoke_config(cfg, str(tmp_path / "outputs"))
    assert ai.load_params(config).folds == params.folds
    monkeypatch.setattr(ea, "MODELS", (("G2-0", "p13a_base", "p17_db_g2_0", "p18_or_g2_0"),))
    monkeypatch.setattr(ea, "CODES", ("G2-0",))
    monkeypatch.setattr(tv, "load_dense", lambda *args, **kwargs: dense)
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    start, end = params.folds.oos_start, params.folds.oos_end
    for path, run_id in zip(PATHS, ea.MODELS[0][1:], strict=True):
        folder, local = root / "reports" / "indep_ai" / run_id, tmp_path / "outputs" / run_id
        folder.mkdir(parents=True)
        local.mkdir(parents=True)
        (folder / "config_snapshot.yaml").write_text(ai.snapshot({**config, "run": {**config["run"], "name": run_id}}, params), encoding="utf-8")
        runs: dict[str, Any] = {}
        for g, rep in enumerate(groups):
            preds = _predictions(dense, pools, start, end, seed=41 + g)
            preds_frame = pl.DataFrame({
                "timestamp": [dense.time_of(int(hour)) for hour in preds.hour_idx], "symbol": [dense.symbols[int(j)] for j in preds.symbol_idx],
                "fold": np.zeros(len(preds.y_hat), dtype=np.int32), "y_true": np.zeros(len(preds.y_hat)), "y_hat": preds.y_hat,
                "sigma_day": preds.sigma_day,
            })
            preds_frame.write_parquet(local / f"predictions_{rep}.parquet")
            result = ea.replay_with_trace(dense, pools, preds, ea.rules_for(params.rules, path), params.cost.levels[base], start=start, end=end)
            result.fills.write_csv(local / f"fills_base_{rep}.csv")
            result.ledger.write_csv(local / f"ledger_base_{rep}.csv")
            runs[rep] = {"levels": {base: bt.evaluate(result, btc_ret={}, with_series=True)}}
        (folder / "summary.json").write_text(json.dumps(jsonable({
            "run_id": run_id, "window": {"oos_start": start.isoformat(), "oos_end": end.isoformat()}, "runs": runs,
        })), encoding="utf-8")
    bundle = ea.real_replays(root)
    assert bundle["groups"] == groups and set(bundle["audits"]) == {("G2-0", path, rep) for path in PATHS for rep in groups}
    assert all(part["reconciliation"]["passed"] and not part["reconciliation"]["missing"] for part in bundle["audits"].values())  # 本地成交 / 账本明细也对上了
    assert all(part["local_details"] == {"fills": True, "ledger": True} for part in bundle["audits"].values())
    monkeypatch.setattr(ea, "repro_verdict", lambda root: {"compat_exit": 1, "compat_text": "8 例中突破上限的 5 例", "review_exit": 0, "review_text": "8 例中突破上限的 0 例"})  # 合成复现脚本的结论在这里注入（真实运行时跑仓库根目录的脚本）
    built = ea.build_audit_report(root, gate_1="passed")
    data = built["data"]
    assert data["smoke"] is False and data["codes"] == ["G2-0"] and data["repro"]["review_exit"] == 0
    assert data["release"]["passed"] is True and data["release"]["verdict"] == "passed", data["release"]
    assert data["release"]["checks"]["default_off_and_regression"]["passed"] is True
    unbuilt = ea.build_audit_report(root)  # 真实数据上不告知 Gate 1：已判定的全过也只是待定，不构成放行
    pending = unbuilt["data"]["release"]
    assert pending["verdict"] == "pending" and pending["pending"] == ["default_off_and_regression"] and "放行结论待定" in ea.release_verdict_text(pending)
    assert "未判定（Gate 1 未告知）" in unbuilt["markdown"] and _assert_tables_align(unbuilt["markdown"]) is None
    assert data["release"]["checks"]["ledgers_reconciled"]["n_checks"] > 9 * 16 and data["bootstrap"]["G2-0"]["sharpe"] is not None
    _assert_tables_align(built["markdown"])
    (root / "reports" / "indep_ai" / "p18_or_m0" / "summary.json").parent.mkdir(parents=True)
    monkeypatch.setattr(ea, "MODELS", ea.MODELS + (("M0", "p14_g2_p", "p17_db_m0", "p18_or_m0"),))
    monkeypatch.setattr(ea, "CODES", ("G2-0", "M0"))
    with pytest.raises(FileNotFoundError, match="缺少已入库汇总：p14_g2_p"):
        ea.real_replays(root)


def _predictions(dense: Any, pools: dict[dt.datetime, list[str]], start: dt.datetime, end: dt.datetime, seed: int) -> bt.Predictions:
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    return _synthetic_predictions(dense, pools, start, end, seed=seed)


def test_landed_summary_and_audit_group_refuse_to_guess(tmp_path: Any) -> None:
    with pytest.raises(FileNotFoundError, match="缺少已入库汇总"):
        ea.landed_summary(tmp_path, "p18_or_g2_0")
    dense = T0.make_dense(hours=400)
    pools = T0.make_pools(dense, dense.time_of(399))
    preds = T0.make_predictions(dense, 48, {**{j: 0.003 for j in range(10)}, **{j: -0.003 for j in range(10, 20)}})
    result = ea.replay_with_trace(dense, pools, preds, T0.rules(order_risk_review=True), bt.CostSpec(0.0008, 0.0008), start=dense.time_of(48), end=dense.time_of(399))
    level = bt.evaluate(result, btc_ret={}, with_series=True)
    good = ea.audit_group(result, dense, level, fills=None, ledger=None, window=None)
    assert good["reconciliation"] == {"passed": True, "n_checks": 16, "missing": ["fills（%d 笔成交只有重放）" % result.counts["n_fills"], "ledger（逐小时权益只有重放）"]}
    assert good["local_details"] == {"fills": False, "ledger": False}
    assert good["exposure"]["n_decisions"] == 15 and good["risk_reduce"]["n_fills"] == int(result.fills.filter(pl.col("kind") == orv.RISK_REDUCE).height)
    assert good["exposure"]["review"]["n_eff_breach"] == good["exposure"]["review"]["n_infeasible"]
    with pytest.raises(ValueError, match="对不上"):
        ea.audit_group(result, dense, {**level, "pnl": {**level["pnl"], "net": level["pnl"]["net"] + 1e-3}}, fills=None, ledger=None, window=None)
    rows = ea.contract_rows(result)
    assert set(ea.CONTRACT_KEYS) <= set(rows.columns) and set(ea.TRACE_FIELDS) <= set(rows.columns)
    for decision in result.exposure.decisions:  # 逐合约的复核前 / 复核后权重之和 = 决策行的净敞口
        part = rows.filter(pl.col("hour_idx") == decision["hour_idx"])
        assert math.fsum(part["pre_w"].to_list()) == pytest.approx(decision["pre_net"], abs=1e-12)
        assert math.fsum(part["eff_w"].to_list()) == pytest.approx(decision["eff_net"], abs=1e-12)


# ======================================================================================
# 四、命令行入口
# ======================================================================================
@pytest.mark.slow
def test_cli_smoke_writes_only_under_outputs(smoke: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import scripts.audit_phase18_exposure as cli

    monkeypatch.setattr(cli, "smoke_bundle", lambda: smoke)
    landed = REPO_ROOT / "reports" / "indep_ai" / "phase18" / "exposure_audit.md"
    before = landed.read_bytes() if landed.exists() else None
    assert cli.main(["--smoke-test", "--root", str(tmp_path), "--gate-1", "passed", "--gate-1-note", "1234 passed"]) == 0
    assert (landed.read_bytes() if landed.exists() else None) == before  # 冒烟不写 reports/
    written = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())
    assert written == ["outputs/_p18_smoke/exposure_audit.json", "outputs/_p18_smoke/exposure_audit.md"]
    markdown = (tmp_path / "outputs" / "_p18_smoke" / "exposure_audit.md").read_text(encoding="utf-8")
    assert "Gate 1（pytest 全绿 + Ruff 零新增告警）：passed（1234 passed）" in markdown
    assert json.loads((tmp_path / "outputs" / "_p18_smoke" / "exposure_audit.json").read_text(encoding="utf-8"))["gate_1_note"] == "1234 passed"
    printed = capsys.readouterr().out
    assert "old_paths" in printed and "放行条件全部通过，正式模型对比可以继续" in printed
