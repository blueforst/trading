"""阶段 31A Track 3 隔离与质量验证：
1. ``src/alpha_lab/`` 双向 AST 隔离（只依赖共享底座与本包；不导入 ``src.data_ext`` / ``src.paper`` / 任何策略分支；
   ``pillars_*.py`` 不导入 ``src.indep_ai``；源码中不出现 ``basis_ls`` / ``stat_arb`` / ``macro_timing`` 字样；
   其他分支与共享底座不提及 / 不导入 ``alpha_lab``）；
2. 入口脚本只触及允许的根（``src.alpha_lab`` + 共享底座 + 标准库 / numpy / polars / yaml）；
3. Phase 31A 全部 ``.md`` 报告过 ``assert_gfm_tables``；
4. 全部新 JSON 的日期串（除声明常量键 ``sealed_from``）最晚 ≤ 2026-05-31；
5. 主决策报告 ``report.{json,md}`` 与上游 ``attrib`` / ``residuals`` / ``trigger`` 一致，且与 ``compare_p31a.build_report`` 复算一致。
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALPHA_LAB = ROOT / "src" / "alpha_lab"
SCRIPTS = [ROOT / "scripts" / "run_phase31a_attrib.py", ROOT / "scripts" / "run_phase31a_pillars.py", ROOT / "scripts" / "compare_phase31a.py"]
REPORTS = ROOT / "reports" / "alpha_lab"
SCOUT = REPORTS / "phase31a_scout"
PILLARS = REPORTS / "phase31a_pillars"
DOCS = ROOT / "docs"

# 允许的第三方根与共享底座（AGENTS.md：策略分支只能依赖共享底座）
THIRD_PARTY = {"numpy", "polars", "yaml"}
SHARED_BASE = ("src.config", "src.data", "src.judge")
OWN = "src.alpha_lab"
FORBIDDEN_TOKENS = ("basis_ls", "stat_arb", "macro_timing")
FORBIDDEN_IMPORTS = ("src.data_ext", "src.paper", "src.cta", "src.carry", "src.meta_ai", "src.oi_rev", "src.portfolio", "src.joint", "src.rule_exp")


def imported_roots(path: Path) -> set[str]:
    """一个文件里 import 到的模块根（相对导入按文件所在的包展开），与 tests/test_data_ext_isolation.py 同式。"""
    package = list(path.relative_to(ROOT).with_suffix("").parts[:-1])
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                roots.add(node.module or "")
            else:
                roots.add(".".join([*package[: len(package) - (node.level - 1)], *([node.module] if node.module else [])]))
    return roots


def project_roots(path: Path) -> set[str]:
    return {root for root in imported_roots(path) if root == "src" or root.startswith("src.")}


def _alpha_lab_files() -> list[Path]:
    files = sorted(ALPHA_LAB.rglob("*.py"))
    assert files, "src/alpha_lab 为空"
    return files


def _is_allowed(root: str) -> bool:
    if root in ("", "__future__"):
        return True
    top = root.split(".")[0]
    if top in THIRD_PARTY or top in sys.stdlib_module_names:
        return True
    if root == OWN or root.startswith(OWN + "."):
        return True
    return any(root == base or root.startswith(base + ".") for base in SHARED_BASE)


# ======================================================================================
# 1. src/alpha_lab 单向 AST 隔离
# ======================================================================================
@pytest.mark.parametrize("path", _alpha_lab_files(), ids=lambda p: p.name)
def test_alpha_lab_imports_only_shared_base_and_own_package(path: Path):
    roots = imported_roots(path)
    bad = sorted(root for root in roots if not _is_allowed(root))
    assert bad == [], f"{path.name} 的依赖超出允许范围：{bad}"
    for forbidden in FORBIDDEN_IMPORTS:
        assert not any(root == forbidden or root.startswith(forbidden + ".") for root in roots), (path.name, forbidden)


@pytest.mark.parametrize("path", [p for p in _alpha_lab_files() if p.name.startswith("pillars_")], ids=lambda p: p.name)
def test_pillars_modules_do_not_import_indep_ai(path: Path):
    roots = imported_roots(path)
    assert not any(root == "src.indep_ai" or root.startswith("src.indep_ai.") for root in roots), sorted(roots)


def test_alpha_lab_source_never_mentions_forbidden_pillar_tokens():
    for path in _alpha_lab_files():
        text = path.read_text(encoding="utf-8")
        hits = sorted(token for token in FORBIDDEN_TOKENS if token in text)
        assert hits == [], f"{path.name} 出现了禁用字样：{hits}"


@pytest.mark.slow
def test_no_other_src_module_imports_or_mentions_alpha_lab():
    """双向隔离：既有的五个分支 / 联合层 / 数据扩展 / 模拟盘 / 共享底座都不导入 alpha_lab（且源码不提及它）。"""
    others = [p for p in sorted((ROOT / "src").rglob("*.py")) if ALPHA_LAB not in p.parents]
    assert len(others) > 40
    for path in others:
        text = path.read_text(encoding="utf-8")
        assert "alpha_lab" not in text, f"{path.relative_to(ROOT)} 提及了 alpha_lab（双向隔离要求单向）"
        assert not any(root == OWN or root.startswith(OWN + ".") for root in imported_roots(path))


# ======================================================================================
# 2. 入口脚本
# ======================================================================================
@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_phase31a_scripts_touch_only_shared_base_and_alpha_lab(path: Path):
    assert path.is_file(), path
    roots = imported_roots(path)
    bad = sorted(root for root in roots if not _is_allowed(root))
    assert bad == [], f"{path.name} 的依赖超出允许范围：{bad}"


def test_phase31a_docs_and_gitignore_are_in_place():
    for name in ("PHASE31A_TASK_SPEC.md", "phase31a_matrix.yaml", "PHASE31A_README_GLM_PROMPT.md", "PHASE31A_REGISTER.md"):
        assert (DOCS / name).is_file(), name
    register = (DOCS / "PHASE31A_REGISTER.md").read_text(encoding="utf-8")
    assert "K_NEW_PILLAR31A" in register and "K31A-25" in register


# ======================================================================================
# 3. GFM 表检查（Phase 31A 全部 .md）
# ======================================================================================
def _md_files() -> list[Path]:
    files = sorted(REPORTS.rglob("*.md"))
    assert len(files) >= 12, f"Phase 31A 报告不足：{len(files)}"
    return files


def test_all_phase31a_markdown_tables_are_gfm_well_formed():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_phase5_carry import assert_gfm_tables

    for path in _md_files():
        assert_gfm_tables(path.read_text(encoding="utf-8"))


# ======================================================================================
# 4. 全部新 JSON 的日期扫描（最晚 ≤ 2026-05-31，除 sealed_from 元数据）
# ======================================================================================
def test_every_new_json_stays_inside_the_dev_window():
    from src.alpha_lab import compare_p31a as cp

    root = REPORTS
    # Phase 31B (2026-12-29): scan this phase's own report directories only (later phases land their own directories under reports/alpha_lab/)
    files = sorted(p for d in cp.PHASE31A_DIRS for p in (root / d).rglob("*.json"))
    assert len(files) >= 12, len(files)
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        dates = cp.scan_dates(data)
        assert dates, path
        late = sorted({d for d in dates if d >= "2026-06-01"})
        assert late == [], (path.relative_to(ROOT), late[:10])
        assert max(dates) <= "2026-05-31", (path.relative_to(ROOT), max(dates))
    sealed = cp.sealed_check(root)
    assert sealed["max_date"] == "2026-05-31" and sealed["max_date_ok"] and sealed["late_dates"] == {}
    assert sealed["n_json"] == len([p for p in files if p.name != "report.json"])


def test_report_json_agrees_with_the_landed_upstream_and_rebuilds_identically():
    from src.alpha_lab import compare_p31a as cp

    landed = json.loads((SCOUT / "report.json").read_text(encoding="utf-8"))
    rebuilt = cp.build_report(REPORTS)
    assert json.dumps(landed, sort_keys=True, ensure_ascii=False) == json.dumps(rebuilt, sort_keys=True, ensure_ascii=False)
    assert landed["meta"]["n_days"] == 1918
    assert landed["meta"]["window"][0].startswith("2021-03-01") and landed["meta"]["window"][1].startswith("2026-05-31")
    assert landed["meta"]["gate"] == "K_NEW_PILLAR31A"
    assert landed["conclusion"]["pillars_total"] == 8 and landed["conclusion"]["pillars_passed"] == len(landed["pillars"]["passed_ids"])
    assert landed["sealed"]["max_date_ok"] is True and landed["sealed"]["late_dates"] == {}
    # 上游一致性
    attrib = json.loads((SCOUT / "attrib.json").read_text(encoding="utf-8"))
    residuals = json.loads((SCOUT / "residuals.json").read_text(encoding="utf-8"))
    trigger = json.loads((PILLARS / "trigger.json").read_text(encoding="utf-8"))
    assert landed["anatomy"]["anatomy_a"]["median"]["long_share"] == pytest.approx(
        float(sorted([attrib["anatomy_a"]["runs"][rk]["side"]["long"]["share"] for rk in ("BL_28_R1", "REGIME_D", "MH_7030")])[1])
    )
    assert [p["probe"] for p in landed["residuals"]["probes"]][0] == residuals["decision_matrix"][0]["best_probe"]
    assert len(landed["pillars"]["rows"]) == len(trigger["runs"]) == 8
    for row in landed["pillars"]["rows"]:
        block = trigger["runs"][row["run_id"]]
        assert row["n_passed"] == block["n_passed"] and row["passed"] == block["passed"]
        assert row["sharpe_08"] == pytest.approx(block["checks"]["sharpe_5y_08_ge"]["value"])
    assert landed["conclusion"]["new_pillar_best"] == trigger["new_pillar_best"]


def test_report_markdown_mentions_all_four_sections_and_the_gate_outcome():
    text = (SCOUT / "report.md").read_text(encoding="utf-8")
    for heading in ("## 1. AI 盈利行为拆解", "## 2. 16 探针", "## 3. 8 个独立新支柱", "## 4. 封存零越界核验"):
        assert heading in text
    assert "K_NEW_PILLAR31A" in text and "New_pillar_best" in text
    trigger = json.loads((PILLARS / "trigger.json").read_text(encoding="utf-8"))
    assert f"**{len(trigger['passed_ids'])} / 8**" in text
