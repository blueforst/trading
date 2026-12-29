"""Phase 31B 归因复核线：偏秩相关与主判定的合成用例，入库报告的结构、日期封存与逐字节重建。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import run_phase31b_attrib as runner
from src.alpha_lab import attribution as at
from src.alpha_lab import compare_p31a as cp
from src.alpha_lab import partial_corr as pc

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "alpha_lab" / "phase31b_attrib"
MD_FILES = ("reproduce.md", "main.md", "appendix.md", "decision.md", "worst_days.md")


def test_avg_ranks_uses_average_ranks_for_ties():
    ranks = pc.avg_ranks(np.array([3.0, 1.0, 3.0, 2.0, 3.0]))
    assert ranks.tolist() == [4.0, 1.0, 4.0, 2.0, 4.0]
    assert pc.avg_ranks(np.array([])).size == 0


def test_partial_rank_corr_without_controls_equals_raw_and_removes_controlled_component():
    rng = np.random.default_rng(20261229)
    common, noise = rng.normal(size=200), rng.normal(size=200)
    probe, label = common + 0.3 * noise, common + 0.3 * rng.normal(size=200)
    partial_none, raw = pc.partial_rank_corr(probe, label, [])
    assert partial_none == pytest.approx(raw, abs=1e-12)
    partial, raw2 = pc.partial_rank_corr(probe, label, (common,))
    assert raw2 == pytest.approx(raw, abs=1e-12) and raw > 0.8
    assert abs(partial) < 0.2  # 控制住共同因子之后剩下的相关很小
    identical = pc.partial_rank_corr(probe, probe, (common,))
    assert identical[0] == pytest.approx(1.0, abs=1e-10)


def test_partial_rank_corr_hand_reference():
    # 五个币、一个控制：手算秩残差的 Pearson 相关（Frish-Waugh：秩对 [截距, 控制秩] 最小二乘投影后的残差）
    probe = np.array([0.3, -0.1, 0.05, 0.2, -0.4])
    label = np.array([0.02, -0.01, 0.0, 0.015, -0.03])
    control = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    partial, raw = pc.partial_rank_corr(probe, label, (control,))
    rx, ry, rc = pc.avg_ranks(probe), pc.avg_ranks(label), pc.avg_ranks(control)
    design = np.column_stack([np.ones(5), rc])
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    assert partial == pytest.approx(float((ex * ey).sum() / np.sqrt((ex * ex).sum() * (ey * ey).sum())), abs=1e-12)
    assert raw == pytest.approx(1.0)


def test_day_blocks_and_period_mask():
    days = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"]
    assert pc.day_blocks(days) == [(0, 2, "2024-01-01"), (2, 3, "2024-01-02"), (3, 5, "2024-01-03")]
    assert pc.day_blocks([]) == []
    assert pc.period_mask(["2023-11-30", "2023-12-01"], "early").tolist() == [True, False]
    assert pc.period_mask(["2023-11-30", "2023-12-01"], "recent").tolist() == [False, True]
    assert pc.period_mask(["2023-11-30"], "full").tolist() == [True]
    with pytest.raises(ValueError):
        pc.period_mask(["2023-11-30"], "mid")


def test_scan_cells_excludes_btc_and_enforces_min_members():
    rng = np.random.default_rng(7)
    n = 40  # 两天 × 20 行
    label = rng.normal(size=n)
    probe = label + 0.5 * rng.normal(size=n)
    pred, fam, adv = rng.normal(size=n), rng.normal(size=n), np.arange(n) % 20 + 1.0
    exclude = np.zeros(n, dtype=bool)
    exclude[:1] = True  # 每天的第一行是 BTC
    exclude[20] = True
    days = ["2024-01-01"] * 20 + ["2024-01-02"] * 20
    probe[1:13] = np.nan  # 第一天只剩 7 个有效币 → 无效时点
    scan = pc.scan_cells({"p": probe}, label, pred, fam, adv, exclude, days)
    assert scan["p"]["n_members"].tolist() == [7, 19] and scan["p"]["n_excluded_btc"] == 2
    assert np.isnan(scan["p"]["partial"][0]) and np.isfinite(scan["p"]["partial"][1])
    summary = pc.summarize(scan["p"])
    assert summary["full"]["n_valid_partial"] == 1 and summary["full"]["n_times"] == 2 and summary["full"]["coverage"] == 0.5


def test_main_gate_requires_two_groups_with_four_positive_recent_phases():
    def rows(recent_positive):
        out = []
        for g in pc.GROUPS:
            for k, phase in enumerate(pc.PHASES):
                recent = 0.01 if k < recent_positive[g] else -0.01
                out.append(pc.cell_summary_row(g, phase, {"full": {"mean_partial": 0.01}, "early": {"mean_partial": 0.02}, "recent": {"mean_partial": recent}}))
        return out

    gate = pc.main_gate(rows({"g1": 2, "g2": 4, "g3": 3}))
    assert gate["checks"] == {"early_median_positive": True, "recent_median_positive": False, "recent_min_two_groups_with_four_positive_phases": False}
    assert gate["passed"] is False and gate["n_groups_with_four_positive_phases"] == 1
    ok = pc.main_gate(rows({"g1": 4, "g2": 4, "g3": 6}))
    assert ok["checks"]["recent_min_two_groups_with_four_positive_phases"] and ok["checks"]["recent_median_positive"] and ok["passed"]
    negative = pc.main_gate([dict(r, early_mean_partial=-0.01) for r in rows({"g1": 6, "g2": 6, "g3": 6})])
    assert negative["checks"]["early_median_positive"] is False and negative["passed"] is False


def test_landed_markdown_rebuilds_byte_for_byte_from_json():
    main = json.loads((REPORTS / "main.json").read_text(encoding="utf-8"))
    appendix = json.loads((REPORTS / "appendix.json").read_text(encoding="utf-8"))
    decision = json.loads((REPORTS / "decision.json").read_text(encoding="utf-8"))
    worst = json.loads((REPORTS / "worst_days.json").read_text(encoding="utf-8"))
    reproduce = json.loads((REPORTS / "reproduce.json").read_text(encoding="utf-8"))
    assert (REPORTS / "reproduce.md").read_text(encoding="utf-8") == runner.render_reproduce(reproduce)
    assert (REPORTS / "main.md").read_text(encoding="utf-8") == runner.render_main(main["meta"], main["cells"], main["gate"])
    assert (REPORTS / "appendix.md").read_text(encoding="utf-8") == runner.render_appendix(appendix["cells"])
    assert (REPORTS / "decision.md").read_text(encoding="utf-8") == runner.render_decision(decision)
    assert (REPORTS / "worst_days.md").read_text(encoding="utf-8") == runner.render_worst_days(worst)


def test_landed_decision_follows_the_registered_rule_from_the_cells():
    main = json.loads((REPORTS / "main.json").read_text(encoding="utf-8"))
    decision = json.loads((REPORTS / "decision.json").read_text(encoding="utf-8"))
    assert main["probe"] == pc.MAIN_PROBE and decision["main_probe"] == pc.MAIN_PROBE
    assert decision["appendix_probes"] == list(pc.APPENDIX_PROBES) and decision["appendix_participates_in_decision"] is False
    gate = pc.main_gate(main["cells"])
    assert json.dumps(gate, sort_keys=True) == json.dumps(decision["gate"], sort_keys=True)
    assert decision["gate"]["n_cells"] == 18 and decision["gate"]["passed"] == all(decision["gate"]["checks"].values())
    assert [(r["group"], r["phase"]) for r in main["cells"]] == [(g, p) for g in pc.GROUPS for p in pc.PHASES]
    for name in pc.APPENDIX_PROBES:
        assert len(json.loads((REPORTS / "appendix.json").read_text(encoding="utf-8"))["cells"][name]) == 18


def test_all_phase31b_markdown_tables_are_gfm_well_formed():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_phase5_carry import assert_gfm_tables

    for name in MD_FILES:
        path = REPORTS / name
        assert path.exists(), path
        assert_gfm_tables(path.read_text(encoding="utf-8"))


def test_every_phase31b_json_stays_inside_the_dev_window():
    files = sorted(REPORTS.glob("*.json"))
    assert [p.name for p in files] == ["appendix.json", "decision.json", "main.json", "reproduce.json", "worst_days.json"]
    for path in files:
        dates = cp.scan_dates(json.loads(path.read_text(encoding="utf-8")))
        # decision.json / reproduce.json carry the verdict / the reproduction numbers only (no dates); the other three register dev-window dates
        assert bool(dates) == (path.name in ("main.json", "appendix.json", "worst_days.json")), path
        assert max(dates + ["2026-05-31"]) <= "2026-05-31", (path.name, max(dates) if dates else None)
        assert sorted({d for d in dates if d >= "2026-06-01"}) == []
    for name in MD_FILES:
        dates = cp.DATE_RE.findall((REPORTS / name).read_text(encoding="utf-8"))
        assert bool(dates) == (name in ("main.md", "appendix.md", "worst_days.md")), name
        assert sorted({d for d in dates if d >= "2026-06-01"}) == [], name


def test_step3_disclaims_ex_post_labels_and_quotes_phase30_windows():
    worst = json.loads((REPORTS / "worst_days.json").read_text(encoding="utf-8"))
    assert "绝不进入任何交易信号" in worst["disclaimer"]
    assert worst["worst_days"]["n"] == 192 and worst["worst_days"]["n"] == len(worst["worst_days"]["dates"])
    assert worst["v_reversal_days"]["n_days"] == len(worst["v_reversal_days"]["days"])
    landed = json.loads((ROOT / "reports" / "joint" / "phase30_arch_v3_adaptation_exec" / "comparison.json").read_text(encoding="utf-8"))
    assert [w["name"] for w in worst["phase30_reversal_windows"]["windows"]] == list(landed["reversal_windows"])
    for w in worst["phase30_reversal_windows"]["windows"]:
        assert w["landed_cumulative"] == landed["ai"]["facts"][at.RUN_SPECS[runner.TARGET_RUN]["run_id"]]["reversal"]["windows"][w["name"]]
    assert worst["phase30_reversal_windows"]["landed_reversal_sum"] == landed["ai"]["facts"][at.RUN_SPECS[runner.TARGET_RUN]["run_id"]]["reversal"]["sum"]
