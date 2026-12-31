"""Phase 22-FIX · P1-3（三）格落盘状态机与恢复渲染（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

反例（复查单）：``cells.py`` 与 ``run_phase22_cells.py`` 在 Markdown 渲染失败后目录里只剩 ``summary.json``，却被当作已完成，重跑又
拒绝覆盖。

状态机：``completed``（完成标记在、三件套的哈希与标记一致；本轮之前落盘的格三件套齐全同样算完成）/ ``recoverable``（汇总在、报告或
快照缺：只补渲染，不重跑实验）/ ``incomplete``（没有成器的汇总，或三件套与完成标记对不上：不覆盖）/ ``missing``。这里的汇总取自入库的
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

LANDED = REPO_ROOT / ce.RUNS_DIR / "p22_a_g3f3_k1000_u5"
SNAPSHOT = "cell:\n  cell: p22_a_g3f3_k1000_u5\nresolved: {}\n"


def _raise(summary: Any) -> str:
    raise ValueError("Markdown 渲染抛错")


def _quiet(line: str) -> None:
    pass


@pytest.fixture(scope="module")
def summary() -> dict[str, Any]:
    return json.loads((LANDED / "summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def matrix() -> dict[str, Any]:
    return ce.load_matrix(REPO_ROOT)


def _copy_config(root: Path, matrix: dict[str, Any], summary: dict[str, Any]) -> None:
    """渲染配置快照要读这一对象的规则配置：把入库的那一份拷进临时根目录（只读原件，不改）。"""
    config = ce.PREDICTION_CONFIG.get(str(summary["object"]), str(matrix["objects"][summary["object"]]["rules"]))
    (root / config).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / config, root / config)


def _cell(matrix: dict[str, Any], summary: dict[str, Any]) -> ce.Cell:
    return next(cell for cell in ce.all_cells(matrix) if cell.id == summary["cell"])


def test_a_landed_cell_without_a_marker_counts_as_completed_and_is_untouched() -> None:
    state = ce.cell_state(LANDED)
    assert state == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "legacy"}
    assert ce.cell_state(LANDED.parent / "p22_not_a_cell") == {"state": ce.STATE_MISSING, "missing": list(ce.CELL_ARTIFACTS), "marker": None}
    assert not (LANDED / ce.COMPLETE_MARK).exists()  # 入库产物一个字节不动、不补写标记


def test_a_failed_markdown_render_leaves_a_recoverable_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, summary: dict[str, Any]) -> None:
    runs = tmp_path / ce.RUNS_DIR / summary["cell"]
    assert ce.cell_state(runs)["state"] == ce.STATE_MISSING
    with monkeypatch.context() as patched:
        patched.setattr(ce, "cell_markdown", _raise)
        with pytest.raises(ValueError, match="Markdown 渲染抛错"):
            ce.write_cell(tmp_path, summary, {}, SNAPSHOT)
    assert sorted(path.name for path in runs.iterdir()) == ["_source.json", "summary.json"]  # 复查单的反例：目录里只剩汇总（和它的生成依据）
    assert not (runs / ce.COMPLETE_MARK).exists()
    assert ce.cell_state(runs) == {"state": ce.STATE_RECOVERABLE, "missing": ["summary.md", "config_snapshot.yaml"], "marker": None}
    with pytest.raises(FileExistsError, match="recoverable.*recover_cell"):  # 再写一遍仍然拒绝覆盖
        ce.write_cell(tmp_path, summary, {}, SNAPSHOT)


def test_recovery_renders_the_missing_artifacts_without_rerunning_the_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, summary: dict[str, Any], matrix: dict[str, Any]) -> None:
    runs = tmp_path / ce.RUNS_DIR / summary["cell"]
    with monkeypatch.context() as patched:
        patched.setattr(ce, "cell_markdown", _raise)
        with pytest.raises(ValueError, match="Markdown 渲染抛错"):
            ce.write_cell(tmp_path, summary, {}, SNAPSHOT)
    _copy_config(tmp_path, matrix, summary)
    assert runner.land_or_recover(tmp_path, matrix, _cell(matrix, summary), None, log=_quiet)[0] == "recovered"  # worlds=None：恢复不需要任何预测来源
    assert ce.cell_state(runs) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
    assert (runs / "summary.md").read_bytes() == (LANDED / "summary.md").read_bytes()  # 与入库原件逐字节相同：渲染是确定的
    assert (runs / "config_snapshot.yaml").read_bytes() == (LANDED / "config_snapshot.yaml").read_bytes()
    assert (runs / "summary.json").read_bytes() == (LANDED / "summary.json").read_bytes()  # 已落盘的汇总原样不动
    mark = json.loads((runs / ce.COMPLETE_MARK).read_text(encoding="utf-8"))
    assert set(mark["artifacts"]) == set(ce.CELL_ARTIFACTS)
    for name in ce.CELL_ARTIFACTS:
        assert mark["artifacts"][name]["size"] == (runs / name).stat().st_size and len(mark["artifacts"][name]["sha256"]) == 64
    assert runner.land_or_recover(tmp_path, matrix, _cell(matrix, summary), None, log=_quiet) == ("skipped", "已落盘（完成）")


def test_a_cell_whose_artifacts_changed_after_sealing_is_not_overwritten(tmp_path: Path, summary: dict[str, Any], matrix: dict[str, Any]) -> None:
    runs = tmp_path / ce.RUNS_DIR / summary["cell"]
    ce.write_cell(tmp_path, summary, {}, SNAPSHOT)
    assert ce.cell_state(runs) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
    (runs / "summary.md").write_text("落盘之后被改过\n", encoding="utf-8")
    state = ce.cell_state(runs)
    assert state == {"state": ce.STATE_INCOMPLETE, "missing": [], "marker": "summary.md 与完成标记对不上（落盘之后被改过）：隔离"}
    with pytest.raises(ValueError, match="不是 recoverable"):
        ce.recover_cell(tmp_path, matrix, runs)
    action, reason = runner.land_or_recover(tmp_path, matrix, _cell(matrix, summary), None, log=_quiet)
    assert action == "skipped" and "不覆盖" in reason
    assert (runs / "summary.md").read_text(encoding="utf-8") == "落盘之后被改过\n"  # 不覆盖：交研发团队裁定


def test_an_unsound_summary_is_incomplete_and_never_overwritten(tmp_path: Path, summary: dict[str, Any], matrix: dict[str, Any]) -> None:
    runs = tmp_path / ce.RUNS_DIR / summary["cell"]
    runs.mkdir(parents=True)
    (runs / "summary.json").write_text('{"cell": ', encoding="utf-8")  # 半截的汇总（掉盘写坏）
    state = ce.cell_state(runs)
    assert state["state"] == ce.STATE_INCOMPLETE and len(state["missing"]) == 3 and state["missing"][0].startswith("summary.json：")
    action, reason = runner.land_or_recover(tmp_path, matrix, _cell(matrix, summary), None, log=_quiet)
    assert action == "skipped" and "不覆盖" in reason
    assert sorted(path.name for path in runs.iterdir()) == ["summary.json"] and (runs / "summary.json").read_text(encoding="utf-8") == '{"cell": '


def test_the_completion_marker_is_written_last_and_only_after_the_artifacts_are_sound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, summary: dict[str, Any], matrix: dict[str, Any]) -> None:
    seen: list[list[str]] = []
    real_seal = ce._seal_cell

    def seal(folder: Path, extra: dict[str, Any] | None = None) -> Path:  # 与真函数 _seal_cell(runs, extra=None) 同签名（二次返工 V2-P1-1：recover_cell 也经它写回明细清单）
        seen.append(sorted(path.name for path in folder.iterdir()))  # 写完成标记的那一刻目录里已经有什么
        return real_seal(folder, extra)

    monkeypatch.setattr(ce, "_seal_cell", seal)
    runs = tmp_path / ce.RUNS_DIR / summary["cell"]
    ce.write_cell(tmp_path, summary, {}, SNAPSHOT)
    assert seen == [sorted((*ce.CELL_ARTIFACTS, ce.SOURCE_MARK))]  # 源结果、生成依据、两件派生文件先落盘，完成标记最后
    assert sorted(path.name for path in runs.iterdir()) == sorted((*ce.CELL_ARTIFACTS, ce.COMPLETE_MARK, ce.SOURCE_MARK))
    assert ce.cell_state(runs)["state"] == ce.STATE_COMPLETED

    other_root = tmp_path / "other"
    other = other_root / ce.RUNS_DIR / summary["cell"]
    with pytest.raises(ValueError, match="config_snapshot.yaml：不是配置快照"):  # 空快照不成器：不写完成标记
        ce.write_cell(other_root, summary, {}, "")
    assert seen[-1] == sorted((*ce.CELL_ARTIFACTS, ce.SOURCE_MARK)) and sorted(path.name for path in other.iterdir()) == sorted((*ce.CELL_ARTIFACTS, ce.SOURCE_MARK))
    assert ce.cell_state(other) == {"state": ce.STATE_RECOVERABLE, "missing": ["config_snapshot.yaml：不是配置快照"], "marker": None}
    _copy_config(other_root, matrix, summary)
    ce.recover_cell(other_root, matrix, other)  # 只补渲染缺的那一件：重做成器的快照
    assert (other / "config_snapshot.yaml").read_bytes() == (LANDED / "config_snapshot.yaml").read_bytes()
    assert (other / "summary.md").read_bytes() == ce.cell_markdown(summary).encode("utf-8")  # 渲染过的报告原样不动，只补了快照
    assert ce.cell_state(other) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
