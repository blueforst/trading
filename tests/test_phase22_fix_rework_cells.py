"""Phase 22-FIX 返工 · 批 1（GLM 复验清单 03）：格落盘状态机「先验源结果，再谈恢复」的回归测试。

反例（复验清单，本机复现）：把 B-T2 的 g1 基准档夏普改成 99 之后状态先是 ``incomplete``，再删掉 Markdown 就变成 ``recoverable``，
恢复之后拿到 ``completed``（夏普仍是 99）；删掉新产物的完成标记又能按 ``legacy`` 通过；坏 YAML 抛 ``ParserError``。

源结果 = 实验写出的 ``summary.json``；``_source.json``（生成依据）与 ``_complete.json``（完成标记）都记它的摘要。这里的汇总取自入库的
一格（只读原件，拷到临时目录里做故障注入）。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from scripts import run_phase22_cells as runner
from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from test_phase22_fix_cells import _cell, _copy_config, _quiet

LANDED_ROOT = REPO_ROOT / ce.RUNS_DIR
LANDED = LANDED_ROOT / "p22_b_t2"
MARKS = (ce.COMPLETE_MARK, ce.SOURCE_MARK)


@pytest.fixture(scope="module")
def summary() -> dict[str, Any]:
    return json.loads((LANDED / "summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def matrix() -> dict[str, Any]:
    return ce.load_matrix(REPO_ROOT)


@pytest.fixture(scope="module")
def snapshot() -> str:
    return (LANDED / "config_snapshot.yaml").read_text(encoding="utf-8")


def _sealed(tmp_path: Path, summary: dict[str, Any], snapshot: str) -> Path:
    """在临时根目录里经 ``write_cell`` 带标记落盘的一格（与入库原件的内容相同）。"""
    return ce.write_cell(tmp_path, summary, {}, snapshot)


def _legacy(tmp_path: Path, cell: str = "p22_b_t2") -> Path:
    """入库原件的逐字节拷贝（没有标记，返工之前的落盘形态）。"""
    runs = tmp_path / ce.RUNS_DIR / cell
    shutil.copytree(LANDED_ROOT / cell, runs)
    return runs


def _edit_sharpe(runs: Path, value: float) -> None:
    summary = json.loads((runs / "summary.json").read_text(encoding="utf-8"))
    summary["groups"]["g1"]["levels"]["0.0800%"]["metrics"]["sharpe"] = value
    (runs / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


def _sharpe(runs: Path) -> float:
    return json.loads((runs / "summary.json").read_text(encoding="utf-8"))["groups"]["g1"]["levels"]["0.0800%"]["metrics"]["sharpe"]


def _tree(runs: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in runs.iterdir()}


def test_every_landed_cell_is_completed_only_because_it_matches_the_registry() -> None:
    """历史豁免只认固定的清单：78 格逐件摘要与登记相同才是 ``legacy`` 完成；清单之外没有标记的目录不算完成。"""
    registry = ce._legacy_registry()
    landed = {path.name for path in LANDED_ROOT.iterdir() if path.is_dir()}
    assert set(registry) == landed and len(landed) == 78
    for cell, digests in registry.items():
        assert ce.cell_state(LANDED_ROOT / cell) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "legacy"}, cell
        assert digests == ce._digests(LANDED_ROOT / cell) and not any((LANDED_ROOT / cell / mark).exists() for mark in MARKS), cell


@pytest.mark.parametrize("kind", ["sealed", "legacy"])
def test_cell_recovery_never_re_seals_a_source_result_that_changed_after_landing(
    tmp_path: Path, summary: dict[str, Any], snapshot: str, matrix: dict[str, Any], kind: str
) -> None:
    """复验清单 03 的原例：改过的汇总 + 删掉 Markdown → 不能恢复，更不能拿到 completed（带标记的新产物与历史清单里的原件都一样）。"""
    root = tmp_path / kind
    runs = _sealed(root, summary, snapshot) if kind == "sealed" else _legacy(root)
    _copy_config(root, matrix, summary)
    _edit_sharpe(runs, 99.0)
    mark = {name: (runs / name).read_bytes() for name in MARKS if (runs / name).exists()}
    assert ce.cell_state(runs)["state"] == ce.STATE_INCOMPLETE
    (runs / "summary.md").unlink()
    state = ce.cell_state(runs)
    assert state["state"] == ce.STATE_INCOMPLETE and "对不上（落盘之后被改过）" in state["marker"], state
    with pytest.raises(ValueError, match="不是 recoverable"):
        ce.recover_cell(root, matrix, runs)
    assert runner.land_or_recover(root, matrix, _cell(matrix, summary), None, log=_quiet)[0] == "skipped"  # 批跑入口不会重跑、不会覆盖
    assert ce.cell_state(runs)["state"] == ce.STATE_INCOMPLETE and _sharpe(runs) == 99.0 and not (runs / "summary.md").exists()
    assert {name: (runs / name).read_bytes() for name in mark} == mark  # 标记一个字节没被改写
    assert set(_tree(runs)) == set(mark) | {"summary.json", "config_snapshot.yaml"}  # 也没有新写任何东西


def test_a_missing_marker_is_not_a_free_pass(tmp_path: Path, summary: dict[str, Any], snapshot: str) -> None:
    """复验清单 03 的原例：删掉新产物的标记。内容与历史清单里的原件不同 → 隔离；入库原件的逐字节拷贝才是 legacy 完成。"""
    fresh = {**summary, "note": "a new run, not the landed bytes"}
    runs = _sealed(tmp_path / "fresh", fresh, snapshot)
    (runs / ce.COMPLETE_MARK).unlink()
    assert ce.cell_state(runs) == {"state": ce.STATE_RECOVERABLE, "missing": [], "marker": None}  # 生成依据还在、源结果与它一致：只差补标记
    (runs / ce.SOURCE_MARK).unlink()
    state = ce.cell_state(runs)
    assert state["state"] == ce.STATE_INCOMPLETE and "历史产物清单" in state["marker"]  # 格名在清单里、字节对不上：同样隔离
    with pytest.raises(FileExistsError, match="已经落盘"):
        ce.write_cell(tmp_path / "fresh", fresh, {}, snapshot)  # 既不重跑也不覆盖
    legacy = _legacy(tmp_path / "legacy")
    assert ce.cell_state(legacy) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "legacy"}
    (legacy / "summary.md").write_bytes((legacy / "summary.md").read_bytes() + bytes([10]))  # 多一个字节也对不上清单
    assert ce.cell_state(legacy)["state"] == ce.STATE_INCOMPLETE
    stranger = tmp_path / ce.RUNS_DIR / "p22_not_registered"
    stranger.mkdir(parents=True)
    for name in ce.CELL_ARTIFACTS:
        shutil.copyfile(LANDED / name, stranger / name)
    stranger_state = ce.cell_state(stranger)
    assert stranger_state["state"] == ce.STATE_INCOMPLETE and "格代号" in stranger_state["missing"][0]  # 同样的字节放在别的格名下：隔离


def test_a_truncated_snapshot_is_unsound_and_recoverable_not_a_crash(tmp_path: Path, summary: dict[str, Any], snapshot: str, matrix: dict[str, Any]) -> None:
    """复验清单 03 的原例：坏 YAML（``cell: [``）不再抛 ParserError；源结果完好，快照可以重新渲染。"""
    runs = _sealed(tmp_path / "sealed", summary, snapshot)
    before = {name: (runs / name).read_bytes() for name in ("summary.json", "summary.md")}
    (runs / "config_snapshot.yaml").write_text("cell: [", encoding="utf-8")
    state = ce.cell_state(runs)
    assert state["state"] == ce.STATE_RECOVERABLE and len(state["missing"]) == 1 and state["missing"][0].startswith("config_snapshot.yaml："), state
    _copy_config(tmp_path / "sealed", matrix, summary)
    ce.recover_cell(tmp_path / "sealed", matrix, runs)
    assert ce.cell_state(runs) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
    assert (runs / "config_snapshot.yaml").read_bytes() == (LANDED / "config_snapshot.yaml").read_bytes()
    assert {name: (runs / name).read_bytes() for name in before} == before  # 源结果与完好的派生文件一个字节不动


FAULTS = {  # 故障组合 → 期望：源结果与登记一致（没改源结果、且至少留有一份标记）才可以恢复
    "report_missing": {"report": "missing"},
    "complete_mark_missing": {"complete": False},
    "no_marks_at_all": {"complete": False, "source": False},
    "config_truncated": {"config": "truncated"},
    "config_empty": {"config": "empty"},
    "source_changed": {"changed": True},
    "source_changed+report_missing": {"changed": True, "report": "missing"},
    "report_changed": {"report": "changed", "quarantine": True},  # 成器但被改过的派生文件：不覆盖
    "config_truncated+complete_mark_missing": {"config": "truncated", "complete": False},
    "everything": {"report": "missing", "complete": False, "source": False, "config": "truncated"},
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_combined_faults_recover_only_from_a_verifiable_source(
    tmp_path: Path, summary: dict[str, Any], snapshot: str, matrix: dict[str, Any], fault: str
) -> None:
    """缺报告 × 缺标记 × 坏配置 × 源结果变动的组合：只有源结果与登记一致时才恢复，且反复恢复不改变任何输入。"""
    flags = FAULTS[fault]
    root = tmp_path / "sealed"
    runs = _sealed(root, {**summary, "note": "a new run"}, snapshot)  # 与入库原件字节不同：历史豁免不适用，全凭标记
    _copy_config(root, matrix, summary)
    if flags.get("changed"):
        _edit_sharpe(runs, 99.0)
    if flags.get("report") == "missing":
        (runs / "summary.md").unlink()
    elif flags.get("report") == "changed":  # 成器但被改过
        (runs / "summary.md").write_text("# 被改过" + chr(10), encoding="utf-8")
    if not flags.get("complete", True):
        (runs / ce.COMPLETE_MARK).unlink()
    if not flags.get("source", True):
        (runs / ce.SOURCE_MARK).unlink()
    if flags.get("config") == "truncated":
        (runs / "config_snapshot.yaml").write_text("cell: [", encoding="utf-8")
    elif flags.get("config") == "empty":
        (runs / "config_snapshot.yaml").write_text("", encoding="utf-8")
    state = ce.cell_state(runs)
    verifiable = not flags.get("changed") and not flags.get("quarantine") and (flags.get("complete", True) or flags.get("source", True))
    assert state["state"] == (ce.STATE_RECOVERABLE if verifiable else ce.STATE_INCOMPLETE), state
    source_before = (runs / "summary.json").read_bytes()
    first = runner.land_or_recover(root, matrix, _cell(matrix, summary), None, log=_quiet)
    assert first[0] == ("recovered" if verifiable else "skipped"), first
    after = _tree(runs)
    assert runner.land_or_recover(root, matrix, _cell(matrix, summary), None, log=_quiet) == (("skipped", "已落盘（完成）") if verifiable else first)
    assert _tree(runs) == after and (runs / "summary.json").read_bytes() == source_before  # 幂等：第二次什么都不改
    if verifiable:
        assert (runs / "summary.md").read_bytes() == (LANDED / "summary.md").read_bytes()
        assert (runs / "config_snapshot.yaml").read_bytes() == (LANDED / "config_snapshot.yaml").read_bytes()
    else:
        assert "隔离" in state["marker"] and "不覆盖" in first[1]


def test_a_cell_whose_source_result_vanished_after_sealing_is_not_rerun(tmp_path: Path, summary: dict[str, Any], snapshot: str, matrix: dict[str, Any]) -> None:
    runs = _sealed(tmp_path, summary, snapshot)
    (runs / "summary.json").unlink()
    state = ce.cell_state(runs)
    assert state["state"] == ce.STATE_INCOMPLETE and "源结果" in state["marker"]
    action, reason = runner.land_or_recover(tmp_path, matrix, _cell(matrix, summary), None, log=_quiet)
    assert action == "skipped" and "不覆盖" in reason
    with pytest.raises(FileExistsError, match="已经落盘"):
        ce.write_cell(tmp_path, summary, {}, snapshot)
    assert not (runs / "summary.json").exists()
