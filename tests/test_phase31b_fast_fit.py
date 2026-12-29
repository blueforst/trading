"""Phase 31B 工程线：入库报告由 raw/ 下的基准 JSON 逐字节重建、GFM 结构、指纹对账记录全部相同、判定与配对一致。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from scripts import compare_phase31b as entry
from scripts import report_phase31b_fast_fit as ff

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "indep_ai" / "phase31b_fast_fit"


def _payload(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def test_landed_reports_rebuild_byte_for_byte():
    assert [line for line in entry.rebuild_reports(ROOT) if "逐字节相同" in line] == [f"{n}: 入库件与重建逐字节相同" for n in ("benchmark", "profile", "ablation")]


def test_gates_follow_the_pairs_and_the_registered_thresholds():
    bench = _payload("benchmark")
    for model in ff.MODELS:
        final = bench["final"][model]
        w = bench["protocol"]["weights"][model]
        assert abs(w["early"] + w["mid"] + w["late"] - 1.0) < 1e-12
        assert len(final["pairs"]) == 4 and [p["order"] for p in final["pairs"]] == ["A 先", "C 先", "A 先", "C 先"]
        for p in final["pairs"]:
            expected = 1.0 / (w["early"] * p["ratio"]["0"] + w["mid"] * p["ratio"]["10"] + w["late"] * p["ratio"]["20"])
            assert p["speedup"] == expected
            assert set(p["a_per_seed"]) == set(p["c_per_seed"]) == {"0", "10", "20"}
        assert np.isclose(final["median_speedup"], float(np.median(final["speedups"])))
        g = final["gates"]
        assert g["pass_1_25"] == (final["median_speedup"] >= 1.25) and g["challenge_1_50"] == (final["median_speedup"] >= 1.50)
        assert g["all_pass"] == all(v for k, v in g.items() if k != "all_pass")


def test_every_fingerprint_check_is_identical_and_the_candidate_is_frozen():
    bench = _payload("benchmark")
    checks = bench["fingerprint_checks"]
    assert checks and all(c["result"] == "ALL IDENTICAL" for c in checks), checks
    assert sum(c["n"] for c in checks if c["candidate"] == "final pairs") == 72  # 两模型 × 4 对 × 9 项
    for c in checks:
        assert c["candidate"] in ("C0", "C1", "C2", "final pairs") and c["n"] > 0
    assert {c["candidate"] for c in checks} == {"C0", "C1", "C2", "final pairs"}


def test_ablation_columns_are_consistent():
    abl = _payload("ablation")
    for model in ff.MODELS:
        r = abl["rows"][model]
        for f in ("0", "10", "20"):
            assert np.isclose(r["ratio_B"][f], r["B"][f] / r["A"][f]) and np.isclose(r["ratio_C"][f], r["C"][f] / r["A"][f])
            assert r["C"][f] <= r["B"][f] <= r["A"][f], (model, f)  # 训练内快速路径只会更快；与开关无关的改动也只会更快


def test_markdown_tables_are_gfm_well_formed():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_phase5_carry import assert_gfm_tables

    for name in ("benchmark", "profile", "ablation"):
        assert_gfm_tables((OUT / f"{name}.md").read_text(encoding="utf-8"))


def test_record_tool_registers_this_phase_in_the_critical_scope():
    assert entry.RECORD_TOOL == "scripts/compare_phase31b.py --record-tests"
    assert "tests/test_phase31b_*.py" in entry.CRITICAL_GLOBS and "tests/test_fast_fit_replay.py" in entry.CRITICAL_GLOBS
    assert set(entry.previous.CRITICAL_GLOBS) <= set(entry.CRITICAL_GLOBS)
