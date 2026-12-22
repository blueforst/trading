"""Phase 22-FIX · 纯工程加固（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

每一条都在修复前失败、修复后通过；只用内存合成样本、临时目录里的小文件与仓库已入库的配置快照，不读任何不入库的本地明细，
更不读封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）。
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import compare_p19 as c19
from src.indep_ai import compare_p20 as c20
from src.indep_ai import compare_p22 as cp
from src.indep_ai import compare_p9 as c9
from src.indep_ai import eval_common as ec

# ======================================================================================
# P0-2 · T3 对照严格开发窗隔离：来源核验先于任何读取
# ======================================================================================
SEALED_RUN = c9.P13_RULE_RUN  # p9_ctrl_t3_acct_svol：入库配置快照登记的数据右端是 2026-11-30（含封存期 183 天）
FORBIDDEN = "这条路径不许被打开"
DEV_END = date(2026, 5, 31)
SEALED_END = date(2026, 11, 30)


def _forbid(monkeypatch: pytest.MonkeyPatch) -> None:
    """把「读入库汇总」「解析逐日净值 CSV」两个入口换成必失败：来源核验必须在它们之前完成。"""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(FORBIDDEN)

    monkeypatch.setattr(c9, "_read_summary", refuse)
    monkeypatch.setattr(ec, "_read_summary", refuse)
    monkeypatch.setattr(ec.pl, "read_csv", refuse)


def _nav_rows(start: date, end: date, seed: int) -> tuple[list[str], list[float]]:
    rng = np.random.default_rng(seed)
    nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, (end - start).days + 1))
    return [(start + timedelta(days=k)).isoformat() for k in range(nav.size)], nav.tolist()


def _rule_tree(root: Path, *, config_end: str | None, summary_end: date | None, nav_end: date | None) -> dict[str, Any]:
    """一份纯规则实验的合成入库产物：配置快照（可缺）、入库汇总（可缺）、本地逐日净值（可缺，物理右端 ``nav_end``）。返回写下的汇总。"""
    rule = root / c9.RULE_DIR / SEALED_RUN
    rule.mkdir(parents=True, exist_ok=True)
    if config_end is not None:
        (rule / "config_snapshot.yaml").write_text(yaml.safe_dump({
            "note": "fixture",
            "config": {"data": {"start": "2022-11-01", "end": config_end, "oos_start": "2023-12-01", "oos_end": config_end}} if config_end else {},
        }, sort_keys=False), encoding="utf-8")
    summary: dict[str, Any] = {}
    if summary_end is not None:
        days, nav = _nav_rows(date(2023, 12, 1), summary_end, 11)
        summary = {
            "run_id": SEALED_RUN, "config_line": "fixture", "stress": [{"cost_one_way": 0.0008, "tag": ec.BASE_TAG, **{key: 0.1 for key in c9.METRIC_KEYS}}],
            "maker_stress": {"tag": "maker", **{key: 0.1 for key in c9.METRIC_KEYS}},
            "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": f"{summary_end}T23:00:00+00:00", "n_days": len(days)},
            "metrics": {**{key: 0.1 for key in c9.METRIC_KEYS}, "total_return": nav[-1] - 1.0}, "pillars": {}, "yearly": [],
        }
        (rule / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if nav_end is not None:
        days, nav = _nav_rows(date(2023, 12, 1), nav_end, 11)
        detail = root / c9.DETAILS_DIR / SEALED_RUN
        detail.mkdir(parents=True, exist_ok=True)
        (detail / "daily_nav.csv").write_text("date," + ec.NAV_COLUMN + "\n" + "".join(f"{day},{value!r}\n" for day, value in zip(days, nav, strict=True)), encoding="utf-8")
    return summary


def test_rule_source_verdict_refuses_the_cross_window_rule_runs_before_opening_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    """真实入库树：Phase 6 ~ 9 的四场纯规则实验都登记到 2026-11-30——核验只读配置快照，随后的任何读取都必须立刻抛错。"""
    _forbid(monkeypatch)
    for run in c9.RULE_RUNS:
        verdict = c9.rule_source_verdict(REPO_ROOT, run.run_id)
        assert verdict["status"] == "sealed" and verdict["config_end"] == "2026-11-30" and str(DEV_END) in verdict["reason"], verdict
        with pytest.raises(ec.SealedSourceError, match="2026-11-30"):
            c9.load_rule_run(run, REPO_ROOT)
    expected = c9.rule_source_verdict(REPO_ROOT, SEALED_RUN)
    assert c19.rule_reference(REPO_ROOT) == (
        None, {"status": "sealed", "reason": expected["reason"], "label": "T3 相关性缺证（无合规开发窗产物）", "source": None},
    )


def test_rule_source_verdict_without_a_verifiable_registration_never_opens_anything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid(monkeypatch)
    run = {item.code: item for item in c9.RULE_RUNS}[c9.P13_RULE_ANCHOR]
    assert c9.rule_source_verdict(tmp_path, SEALED_RUN)["status"] == "unverifiable"
    _rule_tree(tmp_path, config_end=None, summary_end=None, nav_end=None)  # 快照在、但没有登记数据窗口
    verdict = c9.rule_source_verdict(tmp_path, SEALED_RUN)
    assert verdict["status"] == "unverifiable" and verdict["config_end"] is None
    with pytest.raises(ec.SealedSourceError, match="无法核验"):
        c9.load_rule_run(run, tmp_path)
    assert c19.rule_reference(tmp_path)[1]["status"] == "unverifiable"


def test_summary_registered_beyond_the_dev_window_is_refused_even_with_an_in_window_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid(monkeypatch)
    _rule_tree(tmp_path, config_end="2026-05-31 23:00:00", summary_end=SEALED_END, nav_end=None)
    run = {item.code: item for item in c9.RULE_RUNS}[c9.P13_RULE_ANCHOR]
    assert c9.rule_source_verdict(tmp_path, SEALED_RUN)["status"] == "within_dev_window"
    monkeypatch.setattr(c9, "_read_summary", lambda path: json.loads(path.read_text(encoding="utf-8")))  # 汇总本身允许读：读入后再核它登记的右端
    with pytest.raises(ec.SealedSourceError, match="入库汇总登记的右端"):
        c9.load_rule_run(run, tmp_path)


def test_a_cross_window_daily_nav_is_refused_by_its_physical_boundary_and_never_sliced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """配置与汇总都登记在开发窗内、本地逐日净值的物理右端却到了 2026-11-30：解析之前就拒绝，严禁现切一段充当合规输入。"""
    _forbid(monkeypatch)
    _rule_tree(tmp_path, config_end="2026-05-31 23:00:00", summary_end=SEALED_END, nav_end=SEALED_END)
    summary = json.loads((tmp_path / c9.RULE_DIR / SEALED_RUN / "summary.json").read_text(encoding="utf-8"))
    summary["window"]["oos_end"] = "2026-05-31T23:00:00+00:00"  # 汇总的登记右端也伪装成开发窗内：只剩物理边界这一道防线
    (tmp_path / c9.RULE_DIR / SEALED_RUN / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(c9, "_read_summary", lambda path: json.loads(path.read_text(encoding="utf-8")))
    with pytest.raises(ec.SealedSourceError, match="物理时间边界"):
        c9.load_rule_run({item.code: item for item in c9.RULE_RUNS}[c9.P13_RULE_ANCHOR], tmp_path)
    series, evidence = c19.rule_reference(tmp_path)
    assert series is None and evidence["status"] == "sealed" and evidence["label"] == "T3 相关性缺证（无合规开发窗产物）"


def test_an_in_window_rule_product_is_read_and_cross_checked_as_before(tmp_path: Path) -> None:
    _rule_tree(tmp_path, config_end="2026-05-31 23:00:00", summary_end=DEV_END, nav_end=DEV_END)
    series, evidence = c19.rule_reference(tmp_path)
    assert evidence == {"status": "ok", "reason": "", "label": None, "source": f"outputs/{SEALED_RUN}/daily_nav.csv"}
    assert series is not None and len(series["returns"]) == 912 and series["dates"][0] == "2023-12-02" and series["dates"][-1] == "2026-05-31"
    path = tmp_path / c9.DETAILS_DIR / SEALED_RUN / "daily_nav.csv"
    crlf = tmp_path / "crlf.csv"
    crlf.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))  # CRLF 行尾 + 末尾换行：边界扫描照样认得
    assert ec.csv_date_bounds(crlf) == ("2023-12-01", "2026-05-31")
    summary = json.loads((tmp_path / c9.RULE_DIR / SEALED_RUN / "summary.json").read_text(encoding="utf-8"))
    summary["metrics"]["total_return"] += 1e-6  # 期末净值核对原样保留：对不上照旧报错
    with pytest.raises(ValueError, match="对不上"):
        ec._daily_nav(path, summary)
    with pytest.raises(ValueError, match="无法核验"):
        ec.csv_date_bounds(tmp_path / "empty.csv") if (tmp_path / "empty.csv").write_text("date,nav\n") else None


# --------------------------------------------------------------------------------------
# P0-2 · 没有合规 T3 时报告优雅降级：缺证标记 + 暂停依赖它的门禁
# --------------------------------------------------------------------------------------
def _view(sharpe: float, spread: float, turnover: float, recent: float, seed: int = 0) -> dict[str, Any]:
    days = list(cp.DEV_CALENDAR)
    daily = {group: (days, np.random.default_rng(100 * seed + k).normal(0.0005, 0.01, cp.DEV_DAYS)) for k, group in enumerate(("g1", "g2", "g3"))}
    return {"sharpe": sharpe, "spread": spread, "turnover": turnover, "recent_sharpe": recent, "groups": list(daily), "daily": daily}


def _views() -> dict[str, dict[str, Any]]:
    views = {code: _view(1.30, 0.10, 50.0, 0.90, seed=k) for k, code in enumerate(cp.CANDIDATES)}
    views["G2-0-new"] = _view(0.997, 0.25, 70.0, 1.30, seed=99)
    return views


def test_missing_t3_evidence_is_labelled_and_suspends_the_gate_instead_of_failing_it() -> None:
    views, registered = _views(), _view(0.963, 0.27, 66.9, 1.29, seed=98)
    evidence = {"status": "sealed", "reason": "登记的数据右端 2026-11-30 越过开发窗右端", "label": c19.T3_MISSING_EVIDENCE, "source": None}
    correlation = c20.correlation_facts(views, None, cp.CANDIDATES, evidence=evidence)
    assert correlation["complete"] is False and correlation["evidence"] == evidence
    promo = cp.p22_promotion(views, registered, correlation, gate_1="passed", sealed=True)
    assert promo["suspension"] == {"active": True, "item": "corr", **{key: evidence[key] for key in ("label", "status", "reason")}}
    assert promo["review_list"] == {"vs_registered": [], "vs_new_baseline": []}
    multi = [code for code in cp.CANDIDATES if code not in cp.SINGLE_LEDGER]
    assert promo["pending_review"] == {"vs_registered": multi, "vs_new_baseline": multi}  # 其余五项全过、只差补判的候选
    for name in ("vs_registered", "vs_new_baseline"):
        for code in cp.CANDIDATES:
            entry = promo["candidates"][code][name]
            assert entry["checks"]["corr"] == {**entry["checks"]["corr"], "suspended": True} and entry["checks"]["corr"]["passed"] is False
            assert entry["pending"] == ["corr"] and entry["n_core_judged"] == 5 and entry["passed"] is False
            assert ("corr" not in entry["failed"]) and (entry["failed"] == [] if code in multi else entry["failed"] == ["seed_range"])
        for code in cp.SINGLE_LEDGER:
            assert cp._failed(promo["candidates"][code][name]) == "种子组极差（不适用）；相关性（暂停：缺证）"
        for code in multi:
            assert cp._failed(promo["candidates"][code][name]) == "无；相关性（暂停：缺证）"
    decisions = cp.p22_decisions({"promotion": promo, "bootstrap": {}})
    assert decisions["keep"] == [] and decisions["suspended"]["label"] == c19.T3_MISSING_EVIDENCE and decisions["suspended"]["pending_review"] == sorted(multi)
    assert "T3_ASVOL" in decisions["data_needed"][0]
    seal = {**cp.seal_verdict([{"label": f"输入 {k}", "right_edge": "2026-05-31", "n_series": 6, "max_end": "2026-05-31"} for k in range(83)], 83), "rule_reference": evidence}
    line = cp._seal_line({"seal_check": seal, "sealed": True, "correlation": {"evidence": evidence}})
    assert "T3 相关性缺证（无合规开发窗产物）" in line and "`sealed` = True" in line and "83 / 83 份输入的 498 条" in line


def test_a_compliant_t3_reference_leaves_the_gate_active() -> None:
    views, registered = _views(), _view(0.963, 0.27, 66.9, 1.29, seed=98)
    days = list(cp.DEV_CALENDAR)
    t3 = {"dates": days[1:], "returns": np.random.default_rng(7).normal(0.0, 0.01, cp.DEV_DAYS - 1).tolist(), "source": "outputs/x/daily_nav.csv"}
    correlation = c20.correlation_facts(views, t3, cp.CANDIDATES)
    assert correlation["complete"] and correlation["evidence"]["status"] == "ok"
    promo = cp.p22_promotion(views, registered, correlation, gate_1="passed", sealed=True)
    multi = [code for code in cp.CANDIDATES if code not in cp.SINGLE_LEDGER]
    assert promo["suspension"]["active"] is False and promo["pending_review"] == {"vs_registered": [], "vs_new_baseline": []}
    assert promo["review_list"] == {"vs_registered": multi, "vs_new_baseline": multi}  # |ρ| ≤ 0.20：六项全过
    assert all(promo["candidates"][code][name]["pending"] == [] and promo["candidates"][code][name]["n_core_judged"] == 6 for code in multi for name in promo["review_list"])
    decisions = cp.p22_decisions({"promotion": promo, "bootstrap": {}})
    assert decisions["suspended"] is None and decisions["keep"] == sorted(multi) and "T3_ASVOL" not in decisions["data_needed"][0]


def test_needs_rule_sources_applies_both_the_tier_mark_and_the_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """装饰器必须先后贴上两个标记。第一版写成 ``pytest.mark.historical(pytest.mark.skipif(...))``——那只是 historical 一个标记、skipif 被当成它的
    参数，永远不生效：2026-12-23 的全量档里 53 个依赖纯规则参照的历史复现用例一个都没有跳过，其中 47 个直接失败。"""
    import landed_paths as lp

    def marks(within: bool):  # with the verdict stubbed: are the registered rule sources inside the dev window?
        monkeypatch.setattr(lp, "rule_sources_within_dev_window", lambda *run_ids: within)

        @lp.needs_rule_sources("p9_ctrl_t3_acct_svol")
        def sample() -> None:
            pass

        return {mark.name: mark for mark in sample.pytestmark}

    sealed = marks(False)
    assert sorted(sealed) == ["historical", "skipif"] and sealed["skipif"].args == (True,)
    assert "按封存红线不读取" in sealed["skipif"].kwargs["reason"] and "2026-11-30" in sealed["skipif"].kwargs["reason"]
    compliant = marks(True)
    assert sorted(compliant) == ["historical", "skipif"] and compliant["skipif"].args == (False,)


# --------------------------------------------------------------------------------------
# P0-2 · 逐组逐档日收益序列的严格核验与动态的 sealed
# --------------------------------------------------------------------------------------
def _clean() -> tuple[list[str], list[float], float]:
    values = np.random.default_rng(3).normal(0.0005, 0.01, cp.DEV_DAYS)
    return list(cp.DEV_CALENDAR), values.tolist(), float(np.prod(1.0 + values) - 1.0)


def _defect(kind: str) -> tuple[list[str], list[float], float]:
    days, values, total = _clean()
    if kind == "sealed_end":
        days[-1] = "2026-06-01"
    elif kind == "late_start":
        days[0] = "2021-03-02"
    elif kind == "duplicate":
        days[10] = days[9]
    elif kind == "gap":  # 中间少一天：先在天数上暴露
        days.pop(900), values.pop(900)
    elif kind == "disorder":
        days[5], days[6] = days[6], days[5]
    elif kind == "nan":
        values[7] = float("nan")
    elif kind == "inf":
        values[7] = float("inf")
    elif kind == "not_a_number":
        values[7] = None  # type: ignore[assignment]
    elif kind == "compound":
        values[3] += 1e-6
    elif kind == "short":
        days.pop(), values.pop()
    elif kind == "total_missing":
        total = float("nan")
    return days, values, total


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("sealed_end", "越过封存起点"), ("late_start", "起止"), ("duplicate", "重复日期"), ("gap", "天数"), ("disorder", "乱序"), ("nan", "NaN / Inf"),
        ("inf", "NaN / Inf"), ("not_a_number", "无法解析"), ("compound", "复利总收益"), ("short", "天数"), ("total_missing", "复利总收益"),
    ],
)
def test_check_daily_series_rejects_every_injected_defect(kind: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        cp._check_daily_series(f"{kind} 档", *_defect(kind))
    assert cp._check_daily_series("干净 档", *_clean()) == "2026-05-31"


def test_sealed_is_computed_from_actual_records_never_hard_coded() -> None:
    records = [{"label": f"输入 {k}", "right_edge": "2026-05-31", "n_series": 6, "max_end": "2026-05-31"} for k in range(83)]
    verdict = cp.seal_verdict(records, 83)
    assert verdict["sealed"] is True and verdict["checked_inputs"] == 83 and verdict["n_series"] == 498 and verdict["max_end"] == "2026-05-31"
    assert cp.seal_verdict(records[:82], 83)["sealed"] is False  # 漏检一份输入即 False
    late = [{**record, "max_end": "2026-06-01"} for record in records]
    assert cp.seal_verdict(late, 83)["sealed"] is False and cp.seal_verdict([], 83)["sealed"] is False
    days, values, total = _clean()
    record = cp._seal_record("一份输入", "2026-05-31T23:00:00+00:00", [("g1 基准档", days, values, total), ("g1 0.15% 档", days, values, total)])
    assert record == {"label": "一份输入", "right_edge": "2026-05-31", "n_series": 2, "max_end": "2026-05-31"}
    with pytest.raises(ValueError, match="封存起点"):
        cp._seal_record("越界的一份", "2026-11-30T23:00:00+00:00", [("g1 基准档", days, values, total)])
    with pytest.raises(ValueError, match="漏检"):
        cp._seal_record("没有序列的一份", "2026-05-31T23:00:00+00:00", [])
