"""阶段十六 Step 2 横向对比的测试：以真实入库产物为模板的伪造树上走通对比与判定；纯函数逐分支核对；入库报告的逐字节复现。"""
from __future__ import annotations

import copy
import dataclasses
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources, write_rule_source
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p16 as cp
from src.indep_ai import compare_p9 as c9
from src.indep_ai import cost_aware as ca
from src.indep_ai import turnover as tv

GROUPS = ("g1", "g2", "g3")
TEMPLATES = ("p13a_base", "p14_g2_p")
needs_details = pytest.mark.skipif(
    not all((REPO_ROOT / "outputs" / run_id / f"ledger_base_{group}.csv").exists() for run_id in TEMPLATES for group in GROUPS),
    reason="需要本地产物（G2-0 / C0 的基准档明细）",
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8", newline="\n")


def _synthetic_rule(tree: Path) -> None:
    """合成的 T3_ASVOL（阶段二十二-FIX P0-2）：入库配置快照登记的数据右端、入库汇总与本地逐日净值都止于 2026-05-31，只覆盖相关性用的重叠窗。
    真实的入库产物延伸到 2026-11-30，按封存红线不能拷进来现切一段充当合规输入。"""
    run_id = c9.P13_RULE_RUN
    days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]
    nav = 1.0 + np.cumsum(np.random.default_rng(9).normal(0.0005, 0.01, len(days)))
    write_rule_source(tree, run_id)
    _write_json(tree / "reports" / "portfolio" / run_id / "summary.json", {
        "config_line": "fixture", "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(days)},
        "metrics": {**{key: 0.0 for key in c9.METRIC_KEYS}, "total_return": float(nav[-1] - 1.0)},
        "stress": [{**{key: 0.0 for key in c9.METRIC_KEYS}, "cost_one_way": 0.0005, "tag": "stress"}],
        "maker_stress": {**{key: 0.0 for key in c9.METRIC_KEYS}, "cost_one_way": 0.0003, "tag": "maker"},
        "pillars": {}, "yearly": [],
    })
    (tree / "outputs" / run_id).mkdir(parents=True)
    pl.DataFrame({"date": [f"{day:%Y-%m-%d}" for day in days], c9.NAV_COLUMN: nav}).write_csv(tree / "outputs" / run_id / "daily_nav.csv")


def _as_variant(code: str, run_id: str, summary: dict[str, Any], snapshot: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """把 C0（G2-P）的入库汇总与快照改写成第一批某一场：登记交易成本感知常数与逐成员逐折登记；C2 另抬高净夏普、压低换手，好让
    判定走到「通过」分支（其余三场原样，走「不通过」分支）。"""
    summary, snapshot = copy.deepcopy(summary), copy.deepcopy(snapshot)
    fee, gross = cp.COST_VARIANTS[code]
    block = {**cp.COST_LOCKED, "lambda_fee": fee, "lambda_gross": gross}
    summary["run_id"], summary["run_name"] = run_id, run_id
    summary["model"]["cost_aware"] = block
    for group in summary["runs"].values():
        for folds in group["training"]["members"].values():
            for fold in folds:
                traded = bool(fee or gross)
                fold["cost_aware"] = {
                    "n_chunks": 5 + int(fold["fold"]), "n_decision_rows": 100 + 7 * int(fold["fold"]),
                    "identity_max": (1e-15 * (int(fold["fold"]) + 1)) if traded else 0.0,
                    "best": {"g": 0.01 * (int(fold["fold"]) + 1), "f": 0.02, "n_fills": 300, "n_decision_fills": 280, "slope_abs_sum": 1e3, "lpred": 0.3} if traded else None,
                    "last": {"g": 0.0, "f": 0.02, "n_fills": 290, "n_decision_fills": 270, "slope_abs_sum": 9e2, "lpred": 0.28} if traded else None,
                }
        if code == "C2":
            level = group["levels"][c9.BASE_TAG]
            level["daily_returns"] = [value + 0.0003 for value in level["daily_returns"]]  # 日收益整体抬高：夏普随之上升（入库夏普须由日收益复现）
            level["metrics"]["sharpe"] = float(bt.sharpe_of(np.asarray(level["daily_returns"], dtype=float)))
            level["turnover"]["monthly_one_way_turnover"] = 5.0  # 年化 60× ≤ 90×
    snapshot["config"]["run"]["name"] = run_id
    snapshot["config"]["run"]["fold_cache"] = True
    snapshot["config"]["model"]["params"]["cost_aware"] = block
    return summary, snapshot


def _cost_tree(tmp_path: Path) -> Path:
    """伪造的仓库树：G2-0 / C0 直接复制真实入库产物（开发窗内的独立 AI 线产物），T3_ASVOL 是合成的合规参照；第一批四场由 C0 改写（汇总、快照与基准档明细的列子集）。"""
    root, tree = REPO_ROOT, tmp_path / "repo"
    for run_id in TEMPLATES:
        (tree / "outputs" / run_id).mkdir(parents=True)
        (tree / "reports" / "indep_ai" / run_id).mkdir(parents=True)
        for name in ("summary.json", "config_snapshot.yaml"):
            shutil.copy(root / "reports" / "indep_ai" / run_id / name, tree / "reports" / "indep_ai" / run_id / name)
        for group in GROUPS:
            for stem in ("ledger", "fills"):
                shutil.copy(root / "outputs" / run_id / f"{stem}_base_{group}.csv", tree / "outputs" / run_id / f"{stem}_base_{group}.csv")
    _synthetic_rule(tree)
    if (root / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.json").exists():  # Step 1 的一页结论（首页问题 ① 读它）
        (tree / tv.OUT_DIR).mkdir(parents=True)
        shutil.copy(root / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.json", tree / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.json")
    base_summary = json.loads((root / "reports" / "indep_ai" / "p14_g2_p" / "summary.json").read_text(encoding="utf-8"))
    base_snapshot = yaml.safe_load((root / "reports" / "indep_ai" / "p14_g2_p" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    ledgers = {group: pl.read_csv(root / "outputs" / "p14_g2_p" / f"ledger_base_{group}.csv", try_parse_dates=True).select(
        "timestamp", "equity", "gross_notional", "n_long", "n_short", "funding_pnl", "fees", "traded"
    ) for group in GROUPS}
    fills = {group: pl.read_csv(root / "outputs" / "p14_g2_p" / f"fills_base_{group}.csv", try_parse_dates=True) for group in GROUPS}
    for code, run_id in cp.COST_RUNS[2:]:
        summary, snapshot = _as_variant(code, run_id, base_summary, base_snapshot)
        (tree / "reports" / "indep_ai" / run_id).mkdir(parents=True)
        _write_json(tree / "reports" / "indep_ai" / run_id / "summary.json", summary)
        (tree / "reports" / "indep_ai" / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
        (tree / "outputs" / run_id).mkdir()
        for group in GROUPS:  # 每个集成组用它自己的真实账本与成交明细（与入库汇总的损益 / 成交笔数自洽）
            ledgers[group].write_csv(tree / "outputs" / run_id / f"ledger_base_{group}.csv")
            fills[group].write_csv(tree / "outputs" / run_id / f"fills_base_{group}.csv")
    return tree


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _cost_tree(tmp_path_factory.mktemp("p16_cost_tree"))


def _tables_well_formed(markdown: str) -> None:
    block: list[int] = []
    for line in markdown.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line.count("|"))
        elif block:
            assert len(set(block)) == 1, block
            block = []


# ======================================================================================
# 一、伪造树上走通对比与判定
# ======================================================================================
@needs_details
@pytest.mark.slow
def test_cost_report_runs_on_the_fabricated_tree_and_its_tables_are_well_formed(tree: Path) -> None:
    built = cp.build_cost_aware_report(tree, created_at=datetime(2026, 12, 18, tzinfo=UTC), gate_1="passed", gate_1_note="pytest 通过")
    data, markdown = built["data"], built["markdown"]
    assert data["codes"] == [code for code, _ in cp.COST_RUNS] and data["candidates"] == list(cp.COST_CANDIDATES)
    assert data["facts"]["sealed"] and data["facts"]["cost_aware"]["G2-0"] is None and data["facts"]["cost_aware"]["C0"] is None
    assert data["facts"]["cost_aware"]["C2"] == {**cp.COST_LOCKED, "lambda_fee": 0.1, "lambda_gross": 0.1}
    promotion = data["promotion"]
    checks = promotion["candidates"]["C2"]["checks"]
    assert checks["sharpe_gain"]["passed"] and checks["seed_range"]["passed"] and checks["turnover"]["passed"] and checks["gate_1"]["passed"]
    assert promotion["candidates"]["C2"]["n_core_passed"] >= 4 and all(promotion["candidates"][code]["n_core_passed"] < 6 for code in ("C0-seq", "C1", "C2-gross"))
    assert set(promotion["review_list"]) <= {"C2"} and promotion["base"]["sharpe_floor"] == pytest.approx(promotion["base"]["sharpe"] + 0.15)
    pairs = data["bootstrap"]["pairs"]
    assert list(pairs) == [f"{left} vs {right}" for left, right, _ in cp.COST_PAIRS]
    assert pairs["C1 vs C0-seq"]["sharpe"]["point"] == 0.0 and pairs["C1 vs C0-seq"]["sharpe"]["uncertain"]  # 同一份日收益：差为 0
    assert pairs["C2 vs C2-gross"]["total_return"]["point"] > 0.0 and pairs["C2 vs C2-gross"]["total_return"]["excludes_zero"]  # C2 的日收益整体抬高
    assert data["bootstrap"]["seed"] == 20261215 and data["bootstrap"]["n_boot"] == 10000 and data["bootstrap"]["block_days"] == 10
    segment = data["correlation"]["segments"][c9.P13_RULE_SEGMENT]
    assert data["correlation"]["complete"] and list(segment) == data["codes"]
    assert all(len(item["window"]) == 2 and "2023-12-01" <= item["window"][0] <= item["window"][1] <= "2026-05-31" for item in segment.values())  # 只在重叠窗上算
    for code in data["codes"]:  # 「无用交易」统计的恒等式：税前 = 净 + 手续费；空仓 + 持仓 = 100%
        median = data["useless"][code]["median"]
        assert median["pre_fee_pnl"] == pytest.approx(median["net"] + median["fees"], abs=1e-12)
        assert median["flat_share"] == pytest.approx(1.0 - median["holding_share"], abs=1e-12)
        assert median["flat_days"] >= 0.0 and median["longest_flat_stretch_days"] >= 0.0 and median["avg_holding_hours"] > 0.0
        assert median["one_way_traded_multiple"] > 0.0 and median["net_per_traded"] is not None
        for item in data["useless"][code]["groups"].values():  # 逐组的比值；跨组中位数是各组比值的中位数（不是中位数之比）
            assert item["turnover_per_exposure"] == pytest.approx(item["turnover"] / item["avg_gross_exposure"], abs=1e-12)
            assert item["flat_days"] == pytest.approx(item["flat_hours"] / 24.0, abs=1e-12) and item["avg_holding_hours"] > 0.0
            assert item["net_per_traded"] == pytest.approx(item["net"] / item["one_way_traded_multiple"], abs=1e-12) and item["pre_fee_pnl"] == pytest.approx(item["net"] + item["fees"], abs=1e-15)
    assert data["useless"]["G2-0"]["median"]["flat_days"] > 0.0  # G2-0（= P13_BASE）有空仓的小时；M0 骨架的账本可以一刻不停仓（如实报 0）
    assert data["useless"]["C2"]["median"]["max_drawdown"] == data["useless"]["C0"]["median"]["max_drawdown"]  # 伪造树只改了夏普与日收益
    answers = data["answers"]
    assert answers["route"].startswith("四个候选都不提名") or answers["route"].startswith("进入复核名单")
    assert data["route"]["any_review"] == bool(promotion["review_list"])
    assert answers["exposure"]["C2 vs C2-gross"] == data["exposure"]["C2 vs C2-gross"]["verdict"]
    assert markdown.startswith("# 阶段十六 Step 2 · 交易成本感知训练第一批横向对比")
    for piece in ("## 一页摘要", "**① ", "**② ", "**③ ", "**④ ", "## 1. 六场总表", "## 2. 三段时代与三大崩盘切片", "## 3. 与 T3_ASVOL 的日收益相关性",
                  "## 4. 「改善是否来自更少的无用交易」统计", "## 5. 训练诊断", "## 6. 晋级核对", "## 7. 口径说明", "口径说明，请研发团队确认"):
        assert piece in markdown, piece
    for code in (*cp.COST_CANDIDATES, "G2-0", "C0"):  # 无论成败，六个代号都在全部表里
        assert markdown.count(f"`{code}`") >= 6, code
    assert f"Gate 1（工程与因果硬门槛）：{c9._gate_text('passed', 'pytest 通过')}" in markdown
    assert "E:" not in markdown and "REPO_ROOT" not in markdown  # 入库报告里不出现本机绝对路径
    _tables_well_formed(markdown)
    for line in markdown.splitlines():  # 首页四问各自是一整句加粗：内层不得再出现 **（否则粗体交错）
        if line.startswith(("**① ", "**② ", "**③ ", "**④ ")):
            assert line.endswith("**") and line.count("**") == 2, line
    assert "主成本不是来自可避免的主动反手 / 同向调仓" in markdown and "不反手对照的手续费变化为" in markdown  # ① 只做插值，不手写数字
    assert "C0-seq" in markdown and "不回放" in markdown  # 训练诊断里如实标注 C0-seq 没有交易项


@needs_details
@pytest.mark.slow
def test_cost_report_refuses_missing_or_tampered_runs(tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cp, "COST_RUNS", (*cp.COST_RUNS, ("C9", "p16_missing_run")))
    with pytest.raises(FileNotFoundError, match="p16_missing_run"):
        cp.build_cost_aware_report(tree)
    monkeypatch.undo()
    target = tree / "reports" / "indep_ai" / "p16_c2_net"
    backup = tmp_path / "backup"
    shutil.copytree(target, backup)
    summary_path = target / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["model"]["cost_aware"]["lambda_fee"] = 0.2
    _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="登记的常数"):
        cp.build_cost_aware_report(tree)
    shutil.copy(backup / "summary.json", summary_path)
    snapshot = yaml.safe_load((target / "config_snapshot.yaml").read_text(encoding="utf-8"))
    snapshot["config"]["model"]["params"]["cost_aware"]["surrogate_tau"] = 0.001
    (target / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="登记的常数"):
        cp.build_cost_aware_report(tree)
    shutil.copy(backup / "config_snapshot.yaml", target / "config_snapshot.yaml")
    summary["model"]["cost_aware"]["lambda_fee"] = 0.1
    summary["runs"]["g1"]["training"]["members"]["42"][3].pop("cost_aware")  # 逐折登记缺一折
    _write_json(summary_path, summary)
    with pytest.raises(ValueError, match="逐成员逐折成本感知登记不完整|identity_max"):
        cp.build_cost_aware_report(tree)
    shutil.copy(backup / "summary.json", summary_path)
    ledger_path = tree / "outputs" / "p16_c2_net" / "ledger_base_g2.csv"
    ledger = pl.read_csv(ledger_path)
    broken = ledger.with_columns(pl.col("fees").fill_null(0.0).cast(pl.Float64) * 1.01)
    broken.write_csv(ledger_path)
    with pytest.raises(ValueError, match="对不上"):
        cp.build_cost_aware_report(tree)
    ledger.write_csv(ledger_path)
    assert cp.build_cost_aware_report(tree)["data"]["codes"] == [code for code, _ in cp.COST_RUNS]  # 恢复后照常


@needs_details
@pytest.mark.slow
def test_cost_cli_writes_the_report_and_the_rebuild_is_byte_identical(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import compare_phase16 as cli

    assert cli.main(["--only", "cost-aware", "--root", str(tree), "--gate-1", "passed", "--gate-1-note", "pytest 通过"]) == 0
    landed = json.loads((tree / tv.OUT_DIR / f"{cp.COST_REPORT}.json").read_text(encoding="utf-8"))
    markdown = (tree / tv.OUT_DIR / f"{cp.COST_REPORT}.md").read_text(encoding="utf-8")
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "pytest 通过" and landed["caveats"] == list(cp.COST_CAVEATS)
    rebuilt = cp.build_cost_aware_report(tree, created_at=datetime.fromisoformat(landed["created_at"]), gate_1="passed", gate_1_note="pytest 通过")
    assert json.loads(json.dumps(rebuilt["data"], ensure_ascii=False)) == landed and markdown == rebuilt["markdown"]  # 重采样种子固定：同一棵树上逐字节可复现
    printed = capsys.readouterr().out
    assert "② 成本感知训练的增量" in printed and "③ 改善是否来自暴露下降" in printed and "④ 保留哪条路线" in printed
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_cost_aware_report(tree, gate_1="maybe")
    with pytest.raises(SystemExit):
        cli.main(["--gate-1", "maybe"])  # 命令行层直接拒绝


# ======================================================================================
# 二、纯函数逐分支
# ======================================================================================
def _block(sharpe: float | None, exposure: float | None, holding: float | None) -> dict[str, Any]:
    return {"sharpe": sharpe, "avg_gross_exposure": exposure, "holding_share": holding}


def test_exposure_verdict_covers_its_four_branches() -> None:
    right = _block(1.0, 0.5, 0.6)
    assert cp.p16_exposure_verdict(_block(0.95, 0.4, 0.5), right)["verdict"] == "没有改善（净夏普不高于对照）"
    cut = cp.p16_exposure_verdict(_block(1.1, 0.47, 0.6), right)  # 总敞口 −6%：有改善且伴随暴露下降
    assert cut["lower_exposure"] and cut["verdict"] == "有改善，且伴随暴露下降" and cut["exposure_change"] == pytest.approx(-0.06) and cut["sharpe_gain"] == pytest.approx(0.1)
    assert cp.p16_exposure_verdict(_block(1.1, 0.5, 0.56), right)["lower_exposure"]  # 持仓小时占比 −6.7% 也算
    flat = cp.p16_exposure_verdict(_block(1.1, 0.52, 0.61), right)  # 敞口不降反升：改善不是来自暴露下降
    assert not flat["lower_exposure"] and flat["verdict"] == "有改善，但不是来自暴露下降（总敞口与持仓占比都没有明显下降）"
    assert not cp.p16_exposure_verdict(_block(1.1, 0.48, 0.6), right)["lower_exposure"]  # 4% 的降幅不到 5% 的登记阈值
    assert cp.p16_exposure_verdict(_block(None, 0.5, 0.6), right)["verdict"] == "无法判定（缺净夏普）"


def _models(sharpes: dict[str, list[float]], turnovers: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    return {
        code: {
            "seeds": ["g1", "g2", "g3"], "seed_levels": {g: {c9.BASE_TAG: {"sharpe": value}} for g, value in zip(("g1", "g2", "g3"), sharpes[code], strict=True)},
            "seed_turnover_annual": {g: {c9.BASE_TAG: value} for g, value in zip(("g1", "g2", "g3"), turnovers[code], strict=True)},
        }
        for code in sharpes
    }


def test_route_verdict_picks_the_incumbent_or_the_review_list() -> None:
    models = _models({"G2-0": [0.9, 1.0, 1.0], "C0": [1.05, 1.1, 1.0]}, {"G2-0": [60.0] * 3, "C0": [130.0] * 3})
    kept = cp.p16_route_verdict({"review_list": []}, models)
    assert kept == {"review_list": [], "incumbent": "C0", "any_review": False, "verdict": "四个候选都不提名；保留现役路线 `C0`（G2-0 与 C0 里 0.08% 档跨组中位净夏普较高的一方）"}
    models["C0"]["seed_levels"]["g1"][c9.BASE_TAG]["sharpe"] = 1.0  # 并列时保留 G2-0（先登记者优先）
    assert cp.p16_route_verdict({"review_list": []}, models)["incumbent"] == "G2-0"
    review = cp.p16_route_verdict({"review_list": ["C2"]}, models)
    assert review["any_review"] and review["verdict"] == "进入复核名单：C2（六项全过；封存盲测集照旧封存，不等于提名）"


def test_promotion_matches_the_phase15_formula_item_by_item(monkeypatch: pytest.MonkeyPatch) -> None:
    sharpes = {"G2-0": [0.90, 1.00, 0.98], "C0": [1.02, 1.10, 1.00], "C0-seq": [0.95, 1.05, 1.00], "C1": [0.80, 1.00, 0.90],
               "C2-gross": [1.00, 1.12, 1.05], "C2": [1.50, 1.51, 1.52]}
    turnover = {code: [60.0, 130.0, 95.0] for code in sharpes}
    turnover["C2"] = [20.0, 21.0, 19.0]
    models = _models(sharpes, turnover)
    eras = {code: {cp.P16_RECENT: {"sharpe": {"median": 0.9 if code == "C2" else 0.5}}} for code in models}
    correlation = {"complete": True, "max_abs_median": {code: (0.10 if code == "C2" else 0.30) for code in models}}
    mine = cp.p16_promotion(models, eras, correlation, gate_1="passed", sealed=True)
    assert mine["review_list"] == ["C2"] and mine["candidates"]["C2"]["n_core_passed"] == 6
    assert mine["candidates"]["C1"]["n_core_passed"] == 1  # 夏普 / 近期 / 极差 / 换手 / 相关全部不过，只剩 Gate 1
    assert [key for key, check in mine["candidates"]["C1"]["checks"].items() if check["passed"]] == ["gate_1"]
    assert cp.p16_promotion(models, eras, correlation, gate_1="unknown", sealed=True)["review_list"] == []  # Gate 1 未知：第 6 项不过
    assert cp.p16_promotion(models, eras, {**correlation, "complete": False}, gate_1="passed", sealed=True)["review_list"] == []
    monkeypatch.setattr(c9, "P15_BASE", cp.COST_BASE)
    monkeypatch.setattr(c9, "P15_CANDIDATES", cp.COST_CANDIDATES)
    theirs = c9.p15_promotion(models, eras, correlation, gate_1="passed", sealed=True)  # 阶段十五-B 已入库的同一套算式
    assert theirs["review_list"] == mine["review_list"]
    for code in cp.COST_CANDIDATES:
        assert {key: check["passed"] for key, check in theirs["candidates"][code]["checks"].items()} == {key: check["passed"] for key, check in mine["candidates"][code]["checks"].items()}
        assert theirs["candidates"][code]["sharpe"] == mine["candidates"][code]["sharpe"] and theirs["candidates"][code]["turnover"] == mine["candidates"][code]["turnover"]
    assert theirs["base"]["spread"] == mine["base"]["spread"] and mine["base"]["spread"] == pytest.approx(0.10)


def test_episode_hours_cut_at_reversals_and_run_to_the_end_while_open() -> None:
    start = datetime(2024, 3, 1, tzinfo=UTC)
    fills = pl.DataFrame(
        {
            "time": [start + timedelta(hours=h) for h in (0, 10, 30, 5)],
            "symbol": ["A", "A", "A", "B"], "kind": ["open", "reverse", "exit", "open"],
            "price": [100.0] * 4, "qty_delta": [1.0, -2.0, 1.0, -1.0], "notional": [100.0, -200.0, 100.0, -100.0],
        }
    )
    hours = cp.episode_hours(fills, start + timedelta(hours=48))
    assert hours.tolist() == [10.0, 20.0, 43.0]  # A 的多腿到反手止；A 的空腿到平仓止；B 的空腿记到窗口末端
    assert cp.episode_hours(fills.clear(), start).size == 0
    assert cp._longest_run(np.array([False, True, True, False, True, False, False])) == 2 and cp._longest_run(np.zeros(0, dtype=bool)) == 0


def test_registered_pairs_thresholds_and_run_ids() -> None:
    assert cp.COST_VARIANTS == {"C0-seq": (0.0, 0.0), "C1": (0.1, 0.0), "C2-gross": (0.0, 0.1), "C2": (0.1, 0.1)}
    assert cp.COST_LOCKED == dataclasses.asdict(ca.CostAwareParams()) == {"chunk_days": 20, "lambda_fee": 0.1, "lambda_gross": 0.1, "return_scale": 0.01, "surrogate_tau": 0.0004, "surrogate_tau_deadband": 0.0075}
    assert cp.P16_BOOT == {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.9}
    assert cp.P16_PROMOTION == {"sharpe_gain": 0.15, "recent_sharpe": 0.80, "turnover_max": 90.0, "abs_corr": 0.20, "luna_loss_cut": 0.40}
    assert [(left, right) for left, right, _ in cp.COST_PAIRS] == [("C2", "C2-gross"), ("C2", "C0-seq"), ("C1", "C0-seq"), ("C0-seq", "C0")]
    assert [run_id for _, run_id in cp.COST_RUNS] == ["p13a_base", "p14_g2_p", "p16_c0_seq", "p16_c1_fee", "p16_c2_gross", "p16_c2_net"]
    assert [code for code, _ in cp.COST_RUNS if code not in (cp.COST_BASE, cp.COST_MLP_BASE)] == list(cp.COST_CANDIDATES)
    assert all((REPO_ROOT / "configs" / "indep_ai" / f"{run_id}.yaml").exists() for _, run_id in cp.COST_RUNS[2:])
    assert cp.COST_CAVEATS[0].startswith("口径说明，请研发团队确认")


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_cost_report_is_reproduced_from_the_landed_runs() -> None:
    path = REPO_ROOT / tv.OUT_DIR / f"{cp.COST_REPORT}.json"
    if not path.exists():
        pytest.skip("第一批四场还没有落地 comparison")
    if not all((REPO_ROOT / "outputs" / run_id / f"ledger_base_{group}.csv").exists() for _, run_id in cp.COST_RUNS for group in GROUPS) or not (
        REPO_ROOT / "outputs/p9_ctrl_t3_acct_svol/daily_nav.csv"
    ).exists():
        pytest.skip("需要本地产物（第一批四场与两条参照的基准档明细、T3_ASVOL 的本地逐日净值不入库）：干净的检出 / worktree 里没有")
    landed = json.loads(path.read_text(encoding="utf-8"))
    rebuilt = cp.build_cost_aware_report(REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"])
    assert json.loads(json.dumps(rebuilt["data"], ensure_ascii=False)) == landed
    assert (REPO_ROOT / tv.OUT_DIR / f"{cp.COST_REPORT}.md").read_text(encoding="utf-8") == rebuilt["markdown"]
    _tables_well_formed(rebuilt["markdown"])
    assert "E:" not in rebuilt["markdown"]
