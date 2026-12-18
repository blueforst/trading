"""data_ext 的隔离约束：只依赖共享底座、不碰任何策略分支；锁定区在本分支上零改动；``data_ext/`` 与大文件被 ``.gitignore`` 忽略。

阶段十二-B 起唯一的读取例外是联合层的只读适配器 ``src/joint/data_ext_adapter.py``（只对它一个模块放行）。"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_EXT = ROOT / "src" / "data_ext"
SCRIPTS = ROOT / "scripts" / "data_ext"
SHARED_BASE: tuple[str, ...] = ("src.data", "src.config", "src.judge")  # AGENTS.md：策略分支只能依赖共享底座
STRATEGY_BRANCHES: tuple[str, ...] = ("src.cta", "src.carry", "src.meta_ai", "src.oi_rev", "src.indep_ai", "src.portfolio")
LOCKED: tuple[str, ...] = ("src/data", "src/judge", "configs/base.yaml", "configs/spot.yaml", "configs/metrics.yaml", "tests/test_anti_leakage.py")
REPORT_SUFFIXES: tuple[str, ...] = (".md", ".json")


def imported_roots(path: Path) -> set[str]:
    """一个文件里 import 到的模块根（``src.<包>.<模块>`` / 第三方 / 标准库），相对导入按文件所在的包展开。"""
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


def touches_data_ext(roots: set[str]) -> bool:
    """是否 import 到 ``src.data_ext`` 包本身或它的任何子模块（``from ..data_ext.reader import X`` 的根是 ``src.data_ext.reader``）。"""
    return any(root == "src.data_ext" or root.startswith("src.data_ext.") for root in roots)


def python_files(folder: Path) -> list[Path]:
    assert folder.is_dir(), folder
    return sorted(folder.rglob("*.py"))


@pytest.mark.parametrize("path", python_files(DATA_EXT), ids=lambda path: path.name)
def test_data_ext_only_imports_the_shared_base(path: Path):
    roots = project_roots(path)
    assert not any(root == branch or root.startswith(f"{branch}.") for root in roots for branch in STRATEGY_BRANCHES), sorted(roots)
    assert all(root.startswith("src.data_ext") or any(root == base or root.startswith(f"{base}.") for base in SHARED_BASE) for root in roots), sorted(roots)


@pytest.mark.parametrize("path", python_files(SCRIPTS), ids=lambda path: path.name)
def test_entry_scripts_only_reach_data_ext(path: Path):
    roots = project_roots(path)
    assert roots and all(root == "src" or root.startswith("src.data_ext") for root in roots), sorted(roots)


DATA_EXT_IMPORTERS: tuple[str, ...] = ("src/joint/data_ext_adapter.py",)  # 唯一的例外：阶段十二-B 的只读适配器（docs/PHASE12B_AMENDMENT_01.md 第 6 节）


@pytest.mark.slow
def test_nothing_else_imports_data_ext():
    offenders = [
        str(path.relative_to(ROOT)).replace("\\", "/") for path in python_files(ROOT / "src") if DATA_EXT not in path.parents
        and touches_data_ext(imported_roots(path)) and str(path.relative_to(ROOT)).replace("\\", "/") not in DATA_EXT_IMPORTERS
    ]
    assert offenders == []  # 策略分支与组合层要用这批数据，必须先经研发团队决定并入共享底座；例外只有联合层的只读适配器一个模块


def test_the_data_ext_adapter_exception_is_exactly_one_module_that_really_imports_data_ext():
    path = ROOT / DATA_EXT_IMPORTERS[0]
    assert path.exists() and touches_data_ext(project_roots(path))  # 例外不是空设
    joint = [item for item in python_files(ROOT / "src" / "joint") if item != path]
    assert joint and all(not touches_data_ext(project_roots(item)) for item in joint)  # 联合包内其余模块仍然不得导入


def test_locked_shared_base_is_untouched_on_this_branch():
    """锁定区（共享数据 / 裁判层 / 数据底座配置 / 防泄露闸门）相对 ``main`` 的分叉点零改动。"""
    base = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "main"], cwd=ROOT, capture_output=True, text=True)
    if base.returncode != 0:  # 没有 main 引用（例如浅克隆）：这条约束留给代码评审
        pytest.skip("仓库里没有 main 引用")
    merged = subprocess.run(["git", "merge-base", "HEAD", "main"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    changed = subprocess.run(["git", "diff", "--name-only", merged, "--", *LOCKED], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert changed == [], changed


def test_gitignore_covers_data_ext_and_large_files():
    lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    for pattern in ("/data_ext/", "/data/", "*.parquet", "*.csv", "*.zip", "*.pkl", "*.pt", ".env"):
        assert pattern in lines, pattern
    for sample in ("data_ext/binance/um_klines_1h/raw/BTCUSDT/x.zip", "data_ext/binance/_state.sqlite", "data_ext/a.parquet", "reports/data_ext/x.zip", "x.zip"):
        assert subprocess.run(["git", "check-ignore", "-q", "--", sample], cwd=ROOT).returncode == 0, sample
    for sample in ("reports/data_ext/DATA_COVERAGE_REPORT.md", "src/data_ext/reader.py", "configs/data_ext.yaml"):
        assert subprocess.run(["git", "check-ignore", "-q", "--", sample], cwd=ROOT).returncode == 1, sample  # 汇总、代码与配置必须仍然可以入库


def test_reports_hold_only_small_summaries():
    folder = ROOT / "reports" / "data_ext"
    if not folder.is_dir():
        pytest.skip("reports/data_ext/ 还没有生成")
    files = [path for path in folder.rglob("*") if path.is_file()]
    assert files, "reports/data_ext/ 存在但为空"
    for path in files:
        assert path.suffix in REPORT_SUFFIXES and path.stat().st_size < 2_000_000, f"{path.relative_to(ROOT)} 不是汇总文件（{path.stat().st_size} 字节）"
    assert any(path.name == "DATA_COVERAGE_REPORT.md" for path in files)
