"""阶段十一双路归因的单元测试（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md；docs/TASK_BRIEF_PHASE11.md）。

覆盖：
1. **默认关闭零回归**：基线 ``5e6335a``（任何阶段十一改动之前）上对合成面板抓取的 SHA-256 黄金值——阶段十映射全开的账本（主回测 /
   相位重放 / 5 档成本 / Maker 档 / 评估）与六份 p10 锁定配置的冒烟汇总和配置快照——用当前代码重算后逐一相同；
2. **隔离与配置**：三个入口脚本各守各层；``src/portfolio/audit_p11.py`` 全文不出现 ``indep_ai``；``src/indep_ai`` 仍是九个锁定模块
   （所以阶段十一的对比与阶段九 / 十同住 ``compare_p9.py``）；六份 p11 配置相对各自的锁定父配置只差登记过的键，常数等于规格书；
3. **Gate 1 的因果与符号**：同一时点的资金费不可见、方向符号、空仓新开被拦截、反手降级为只平旧仓、同向调仓不误拦、待成交指令
   撤销、缺线回退计数；3 个截断点篡改未来数据后，截断点之前的账本 / 成交 / 诊断逐位不变；
4. **集成与只读诊断**：原始预测等权集成的主键校验与置换不变性、多源 ``--reuse-preds``、只读诊断与强制空仓重放不碰正式账本；
5. **规则审计冒烟**：OI 事件屏蔽后零开仓、逐小时账务恒等式；
6. **冒烟、窗口标注与横向对比**：全开关冒烟的汇总 / 报告 / 文件名，以及对比在伪造入库树上的手算对照与拒绝路径。
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import datetime as dt
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import needs_dev_window_reports
from landed_paths import T3_ONLY
from landed_paths import needs_rule_sources
import yaml

from scripts.compare_phase11 import main as compare_cli
from scripts.run_phase11_rule_audit import main as audit_cli
from scripts.run_phase9_indep_ai import main as ai_cli
from src.config import REPO_ROOT, UTC, load_config
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp
from src.indep_ai import dataset as ds
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.portfolio import audit_p11 as ap
import test_phase10_ai_r15 as T10
import test_phase9_indep_ai as P9
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

HOUR, T0 = T10.HOUR, T10.T0
A, B, C = T10.A, T10.B, T10.C  # 合成面板上的三个合约名
COST = bt.CostSpec(0.0008, 0.0008)
TS = pl.Datetime("ms", "UTC")
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
SHARED = T10.SHARED
CAP = 0.0008  # 规格书 2.3.2：A2 / A3 锁定的唯一阈值
GROUPS = ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))  # 规格书 2.2.1：3 组不重叠的 3 种子
EXT_SEEDS = (1042, 2024, 3026, 2042, 3024, 4026)  # 相对 R_B2 新增的 6 个种子（预测生成副产物）
SEEDS = ("42", "1024", "2026")
SEEDS3_INT = (42, 1024, 2026)
GOLDEN_CONFIGS = ("p10_ai_m_b1_ridge", "p10_ai_m_b2_lgbm", "p10_ai_m_b3_catboost", "p10_ai_r_b2_lgbm", "p10_ai_r_b3_catboost", "p10_ai_m_n2_tcn100k")
PARENT: dict[str, str] = {  # 每份 p11 配置的锁定父配置
    "p11_ai_a0_rb2_ctrl": "p10_ai_r_b2_lgbm", "p11_ai_a1_rb2_ens": "p10_ai_r_b2_lgbm", "p11_ai_a2_rb2_fund": "p10_ai_r_b2_lgbm",
    "p11_ai_a3_rb2_ens_fund": "p10_ai_r_b2_lgbm", "p11_ai_rb2_seeds_ext": "p10_ai_r_b2_lgbm", "p11_ai_r_n3_tcn300k": "p10_ai_r_n2_tcn100k",
}
P11_CONFIGS = tuple(f"{name}.yaml" for name in PARENT)  # 带扩展名：与阶段十的 P10_CONFIGS 同一写法
REGISTERED: dict[str, set[str]] = {  # 相对父配置允许出现的全部差异键（登记在规格书 2.1 ~ 3.1）
    "p11_ai_a0_rb2_ctrl": {"run.name", "trading.funding_filter_24h_cap"},
    "p11_ai_a1_rb2_ens": {"run.name", "trading.funding_filter_24h_cap", "run.seeds", "run.ensemble_groups"},
    "p11_ai_a2_rb2_fund": {"run.name", "trading.funding_filter_24h_cap"},
    "p11_ai_a3_rb2_ens_fund": {"run.name", "trading.funding_filter_24h_cap", "run.seeds", "run.ensemble_groups"},
    "p11_ai_rb2_seeds_ext": {"run.name", "run.seeds"},
    "p11_ai_r_n3_tcn300k": {"run.name", "model.params.channels"},
}
RIDGE = T10.P10_DIR / "p10_ai_m_b1_ridge.yaml"  # 解析解：下面的流水线测试都用它（快），只有全开关冒烟用真实的 A3 配置
sym, bars, dense_of, predictions, merge, w_sigma = T10.sym, T10.bars, T10.dense_of, T10.predictions, T10.merge, T10.w_sigma
quiet, redirected, flat_config, key_differences = T10.quiet, T10.redirected, T10.flat_config, T10.key_differences
frame_digest, json_digest, stable_summary, nan_equal, tamper, tampered_world = (
    T10.frame_digest, T10.json_digest, T10.stable_summary, T10.nan_equal, T10.tamper, T10.tampered_world,
)
fills_of, cut = T10.fills_of, T10.cut
WINDOW = ((dt.datetime(2024, 8, 16, tzinfo=UTC), dt.datetime(2024, 8, 18, tzinfo=UTC)),)  # 冒烟台历里 2024-07-20 起的样本外窗口之内


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    return make_synthetic_panel(**ai.SMOKE_PANEL)


@pytest.fixture(scope="module")
def world(panel) -> Any:
    return T10.build_world(panel)


@pytest.fixture(scope="module")
def smoke_params() -> Any:
    return ai.smoke_params(ai.load_params(load_config(RIDGE)))


def kinds_at(result: bt.BacktestResult) -> dict[str, list[tuple[str, int]]]:
    """成交按合约归并：``{合约: [(动作, 成交所在的小时), ...]}``（按时间先后；小时 = 成交时刻距 T0 的小时数）。"""
    out: dict[str, list[tuple[str, int]]] = {}
    for row in result.fills.sort("time").iter_rows(named=True):
        out.setdefault(row["symbol"], []).append((row["kind"], int((row["time"] - T0) / HOUR)))
    return out

# ======================================================================================
# 1. 隔离、配置锁定与默认关闭零回归
# ======================================================================================
def script_roots(script: str) -> set[str]:
    """子进程里导入一个入口脚本后，``sys.modules`` 里出现过的 ``src.*`` 顶层包：导入期的真实依赖闭包。

    （``test_phase4_meta_ai`` 的静态助手把 ``scripts/`` 下脚本的导入记成 ``scripts.src.*``，对入口脚本恒返回空集，所以这里走运行期。）
    """
    code = f"import sys; sys.path.insert(0, 'scripts'); import {script[:-3]}; print(sorted(set(m.split('.')[1] for m in sys.modules if m.startswith('src.'))))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    return {f"src.{name}" for name in ast.literal_eval(out)}


def static_src_names(script: str) -> set[str]:
    """入口脚本里写明的 ``src.*`` 导入（静态；``scripts/`` 前缀去掉后的绝对模块名）。"""
    return {name.removeprefix("scripts.") for name in imported_modules(REPO_ROOT / "scripts" / script) if name.removeprefix("scripts.").startswith("src")}


@pytest.mark.parametrize("script", ("compare_phase11.py", "run_phase9_indep_ai.py", "compare_phase10.py"))
@pytest.mark.slow
def test_ai_entry_scripts_touch_only_the_shared_base_and_indep_ai(script: str):
    roots, static = script_roots(script), static_src_names(script)
    assert roots <= SHARED | {"src.indep_ai"} and {"src.config", "src.indep_ai"} <= roots  # 导入期的真实依赖闭包
    assert {".".join(name.split(".")[:2]) for name in static} <= SHARED | {"src.indep_ai"} and any(name.startswith("src.indep_ai.") for name in static)


@pytest.mark.slow
def test_the_rule_audit_entry_script_stays_inside_the_portfolio_layer_and_never_touches_the_ai_line():
    roots, static = script_roots("run_phase11_rule_audit.py"), static_src_names("run_phase11_rule_audit.py")
    assert roots <= SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"} and {"src.portfolio", "src.carry"} <= roots
    assert not roots & {"src.indep_ai", "src.meta_ai"} and "src.portfolio.audit_p11" in static


@pytest.mark.slow
def test_the_two_lines_stay_apart_and_the_phase11_comparison_lives_in_compare_p9():
    """阶段九的隔离测试把 ``src/indep_ai`` 的模块集合精确锁死为九个、且要求既有测试零修改，所以阶段十一的对比与阶段九 / 十同住。"""
    folder = REPO_ROOT / "src" / "indep_ai"
    assert {path.name for path in folder.glob("*.py")} == T10.INDEP_MODULES and not (folder / "compare_p11.py").exists()
    for path in sorted(folder.rglob("*.py")):
        assert src_roots(imported_modules(path)) <= SHARED | {"src.indep_ai"}, path
    assert "indep_ai" not in (REPO_ROOT / "src" / "portfolio" / "audit_p11.py").read_text(encoding="utf-8")
    for name in ("build_p11_comparison", "p11_markdown", "load_p11_run", "check_p11_runs", "P11_OUT_DIR", "P11_RUNS"):
        assert name in cp.__all__ and getattr(cp, name) is not None
    assert (REPO_ROOT / "docs" / "PHASE11_DUAL_LINE_AUDIT_SPEC.md").exists() and (REPO_ROOT / "docs" / "TASK_BRIEF_PHASE11.md").exists()


def test_the_new_switches_default_off_and_validate_their_values():
    rules = bt.TradingRules()
    assert rules.funding_filter_24h_cap is None and not rules.phase11 and not rules.phase10
    assert bt.PHASE11_TRADING_KEYS == ("funding_filter_24h_cap",) and bt.FUNDING_FILTER_HOURS == 24
    names = [field.name for field in dataclasses.fields(bt.TradingRules)]
    assert names[-8:] == list(bt.PHASE10_TRADING_KEYS) and names[-9] == "funding_filter_24h_cap"  # 新键排在阶段十 8 个键之前
    assert bt.TradingRules(funding_filter_24h_cap=CAP).phase11 and not bt.TradingRules(funding_filter_24h_cap=CAP).phase10
    for bad in ({"funding_filter_24h_cap": 0.0}, {"funding_filter_24h_cap": -0.0008}):
        with pytest.raises(ValueError, match="funding_filter_24h_cap"):
            bt.TradingRules(**bad)
    assert ai.ENSEMBLE_MIN_MEMBERS == 2 and ai.smoke_params(ai.load_params(load_config(RIDGE))).ensemble_groups is None
    assert ai.load_params(load_config(AI_DIR / "p10_ai_r_b2_lgbm.yaml")).rules.funding_filter_24h_cap is None  # 阶段十的锁定配置没有这个键


@pytest.mark.parametrize("name", P11_CONFIGS)
def test_p11_configs_differ_from_their_locked_parents_only_in_the_registered_keys(name: str):
    stem = Path(name).stem
    parent, child = load_config(AI_DIR / f"{PARENT[stem]}.yaml"), load_config(AI_DIR / name)
    old, new = flat_config(parent), flat_config(child)
    assert key_differences(old, new) == REGISTERED[stem], sorted(key_differences(old, new))
    assert new["run.name"] == stem and new["window.label_mode"] == "cs_residual" and parent["run"]["name"] == PARENT[stem]
    if "trading.funding_filter_24h_cap" in REGISTERED[stem]:
        assert new["trading.funding_filter_24h_cap"] == (None if stem in ("p11_ai_a0_rb2_ctrl", "p11_ai_a1_rb2_ens") else CAP)
    if "run.ensemble_groups" in REGISTERED[stem]:
        assert [tuple(group) for group in child["run"]["ensemble_groups"]] == list(GROUPS)
        assert new["run.seeds"] == [seed for group in GROUPS for seed in group] and new["run.ensemble_groups"] == [list(group) for group in GROUPS]
    if stem == "p11_ai_rb2_seeds_ext":
        assert new["run.seeds"] == list(EXT_SEEDS) and "run.ensemble_groups" not in new and set(new["run.seeds"]).isdisjoint(SEEDS3_INT)
    if "model.params.channels" in REGISTERED[stem]:
        assert (old["model.params.channels"], new["model.params.channels"]) == (56, 96) and ai.param_count(96) == 298_657


@pytest.mark.parametrize("name", P11_CONFIGS)
def test_p11_configs_have_no_macro_section_no_absolute_path_and_no_secret(name: str):
    cfg = load_config(AI_DIR / name)
    flat = flat_config(cfg)
    assert "macro" not in cfg and not any("macro" in key.lower() for key in flat)
    for key, value in flat.items():
        assert not any(word in key.lower() for word in ("secret", "password", "api_key", "token")), key
        if isinstance(value, str):
            assert not re.match(r"^[A-Za-z]:[\\/]|^/|^file:", value), (name, key, value)
            assert "secret" not in value.lower() and "password" not in value.lower(), (name, key, value)


@pytest.mark.parametrize("name", P11_CONFIGS)
def test_p11_params_carry_the_locked_mapping_and_the_registered_switches(name: str):
    stem = Path(name).stem
    params = ai.load_params(load_config(AI_DIR / name), run_id=stem)
    assert params.rules.phase10 and params.rules.decision_hours == 24 and params.window.label_mode == ds.LABEL_RESIDUAL
    trading = dataclasses.asdict(params.rules)
    assert {key: trading[key] for key in T10.LOCKED_TRADING} == T10.LOCKED_TRADING
    expected = {"p11_ai_a0_rb2_ctrl": None, "p11_ai_a1_rb2_ens": None, "p11_ai_a2_rb2_fund": CAP, "p11_ai_a3_rb2_ens_fund": CAP}.get(stem)
    assert params.rules.funding_filter_24h_cap == expected and params.phase11 == (expected is not None or stem in ("p11_ai_a1_rb2_ens", "p11_ai_a3_rb2_ens_fund"))
    ensemble = stem in ("p11_ai_a1_rb2_ens", "p11_ai_a3_rb2_ens_fund")
    assert params.ensemble_groups == (GROUPS if ensemble else None)
    assert params.repetitions == (("g1", "g2", "g3") if ensemble else tuple(str(seed) for seed in params.seeds))
    snapshot = yaml.safe_load(ai.snapshot(load_config(AI_DIR / name), params))
    assert ("funding_filter_24h_cap" in snapshot["resolved"]["trading"]) == ("trading.funding_filter_24h_cap" in REGISTERED[stem])
    if "trading.funding_filter_24h_cap" in REGISTERED[stem]:
        assert snapshot["resolved"]["trading"]["funding_filter_24h_cap"] == expected
    if stem == "p11_ai_r_n3_tcn300k":
        assert params.model_params.channels == 96
    line = params.config_line()
    assert "24H 决策" in line and "标签 cs_residual（单时间戳横截面去均值）；" in line
    assert ("资金费负担过滤" in line) == (expected is not None) and ("原始预测等权集成" in line) == ensemble

# ======================================================================================
# 2. 默认关闭零回归：阶段十锁定口径在当前代码下逐位不变
# ======================================================================================
# 基线 5e6335a（任何阶段十一改动之前）上用同一份合成面板抓取的 SHA-256 黄金值；抓取脚本与两次独立进程的一致性核对见收工记录。
GOLDEN_BASELINE = "5e6335aa1ed8d96ac78ba70c475c06f68fa1fdbe"  # 抓取所在提交（阶段十收工）
GOLDEN: dict[str, str] = {
    "evaluate_lvl0050": "4a510c893d3299b7031a7568880eefda209a8b05079f3f80f4d2c81843efe1c8", "evaluate_lvl0100": "4bfd00b7c74738f16057256cf57217c3eaffcec0cdfba0f9c244889e06473833",
    "evaluate_lvl0150": "2dab65b675dd241e0705ca4791eb4cc75fc46f7c64b9ec1d56ad04310c35c738", "evaluate_main": "85660762ffcd532dfd410c9f4fd4870f4fc92912b5957334fd12e6aa3a03a5ed",
    "evaluate_maker": "f7bb9eee341b5a5d937988a9913ad28ccc63878f32eb742367db895c0504c3ce", "evaluate_phase4": "a4643a54a7900e89a8261c3c8a638a286ea39d83e1ec78cccc375610c816941b",
    "fills_lvl0050": "a391a795b5461bff1ba2f33257bf5c9b76808806e1e566fcff1d3dacbbba265f", "fills_lvl0100": "5e9aea99587c71ec1d8a99c6dc771ed8449322c63b82cb7a1d5dbe2a2c1e978a",
    "fills_lvl0150": "69ad2c88227be75583b9bb5479314c89c408c63a2e23e53372bad73e2e17d0ab", "fills_main": "94ae0348c38611929ab8cfa400d1d349cfefe1cbfbd2d23b78faa3cd7c796527",
    "fills_maker": "b8d6106461f3d7e41ff3d3c79146ae01a19848c156a334374b1d625eb148635a", "fills_phase4": "d2bc77eb1d67b797163a4aeeae017bfb241e7536ddbe823ccac5c895bb20d6ea",
    "ledger_lvl0050": "5db8f51f1b350a9fb3b95ddaaff0b19f80e925751a369583383165b82c71c64c", "ledger_lvl0100": "e940f43bb269b8a47c352cd172be18809d4f444465007aac7b8c1ded81b630b2",
    "ledger_lvl0150": "4241c14c066811f665161d3e1ad443fc0b31c5f7a76706c0b426e45e5370a1a3", "ledger_main": "d85b760bf68889e93f11b5a7622d42a7b98a0717d0904132f85c33fe802a3a97",
    "ledger_maker": "0fa51019af125d1f24ddb61c619a14cc9d9392765c2b6af5e18667dada99581d", "ledger_phase4": "d7e0b861177cc2ee69bdb6205bd8edde5e1e12e5d4deb3105ab6a4dafd18d50f",
    "replay": "e9dbb6882c48723ed0de0363922d0834b639cc74bd2c61d522755ed8e71df351", "replay_fills": "94ae0348c38611929ab8cfa400d1d349cfefe1cbfbd2d23b78faa3cd7c796527",
    "replay_ledger": "d85b760bf68889e93f11b5a7622d42a7b98a0717d0904132f85c33fe802a3a97", "result_lvl0050": "5320511c1d7c595cad22d036cde4b646cc476b5b0789775cc9db02ccbb30570b",
    "result_lvl0100": "f32014076620b1947e7e7e5ffda939a685c621cf0f7f1111baf8019e52c0ede2", "result_lvl0150": "1a1ee35791d2566f5649bd9dd6f05e38ecbf8378395976d60dc5e4fa1fae7a38",
    "result_main": "8d5769ba8e6885e39e7a814dd4be38668a500701c79d01a7f2ecf3f58741982f", "result_maker": "0c2f98678fd38973fb9f9310e8cbe62d7a6b36099cd547a90de55ea1a5208445",
    "result_phase4": "50e18e9cb39bca4d834d531882e4ba579a4b0fd25927910d9043f905d7197d57", "smoke_p10_ai_m_b1_ridge_snapshot": "1f0ab37605f3c81c38e3619e6264467487c704b2504b2001e89fad177c962b34",
    "smoke_p10_ai_m_b1_ridge_summary": "a4190ad503612790950b9a2adbff450669e1dd49dc9fe62b9970a1919dc82c00", "smoke_p10_ai_m_b2_lgbm_snapshot": "69d7c857a0eee99e94e8affc060e6243799a88935038b7f62cf5eeec7553645c",
    "smoke_p10_ai_m_b2_lgbm_summary": "a8feba6b42cd5257e50f96b2845c23ca80132131167956308eea6d435865de0b", "smoke_p10_ai_m_b3_catboost_snapshot": "50c4b869c1960cff391b4727cde59bd3265907672920fa38d433f45ecb254e5a",
    "smoke_p10_ai_m_b3_catboost_summary": "69758911dd21092aecf80d7ccb91412329bd72148c4d5cefd78ae0116d6fac11", "smoke_p10_ai_m_n2_tcn100k_snapshot": "1862b2ba3ccdb596fd7e596240d24814a81e49d10c8be1f6eb11ffc5b959d6c2",
    "smoke_p10_ai_m_n2_tcn100k_summary": "0d97983ddaa4d24bc7ef958dd568fca2038cb677510e912298fb27137c87daf0", "smoke_p10_ai_r_b2_lgbm_snapshot": "c287dca26f178fa9952963ab158a12bebecf69eb89b8ca5d77ed3c21fd97fd11",
    "smoke_p10_ai_r_b2_lgbm_summary": "a64c963d1e2884d83e768367eeba0441087f931b972924f1d7b553e732a4f674", "smoke_p10_ai_r_b3_catboost_snapshot": "8c33974a1b0826a5d93c6b5dc14cc6e6e5f3fdaf1244e97c6ac9d68abd713b44",
    "smoke_p10_ai_r_b3_catboost_summary": "257986c8fb38f4636a87c96882bd43598df3ea95bc94e611e93c493a95f0e020", "symbols_lvl0050": "b310a9c2cd05d05b8696af11273bc533c8bac56e137fc1a83cb8758dc1886a02",
    "symbols_lvl0100": "0fc0a49f19878ff25b73cd011720fcd78ce7a2d3a7fcac94f04d8f83fb30e1ad", "symbols_lvl0150": "1dbfcbaaeb71463c1408a613e389dfab5101b4b28ba3e994efd3fa234553feb7",
    "symbols_main": "9060a3370b67240f7b88486a436915c23558a3a3d4fc7c340ecae9a931f1e101", "symbols_maker": "bb201f74d39952467cf2b095661172608b6cef000019459ce7b9d438f641de14",
    "symbols_phase4": "071e6b6cb64a784ea7e647f133d91792472b527579e3a6cb899eb39b911a3b04", "trace_lvl0050": "26c49f177db559396e70b1ee41396e3bd9247b7e6804efce4b835118e7c62e6a",
    "trace_lvl0100": "4b369f1e597139643df6f38a69d4cf542449ae46de9e0b22c9dfcc912e9f4409", "trace_lvl0150": "c907825633e28a916fa73932d7ed21b13175067d68a7e1d12a8fe8f0083def0c",
    "trace_main": "b652d21124cc1cdf6f0051e0db10f35c4ae44ecd13f477c6beb4196f002ac058", "trace_maker": "b65957ef9e0ee6165dd9ecb43f0d5110f1ee1a15cce80b499913e3155f045a2b",
    "trace_phase4": "87250bb7769b773f5f7344a0125a5db247165d87867fb97b73a0720214977584",
}


def golden_backtester_digests(world: Any) -> dict[str, str]:
    """阶段十映射全开（七份 p10 锁定配置的交易映射）下的账本摘要：主回测 / 相位重放 / 4 档成本 / Maker 档 / 逐折评估 / 完整重放。"""
    out: dict[str, str] = {}
    preds, dense, pools = T10.fixed_predictions(world), world.dense, world.universe.pools
    rules = bt.TradingRules(**T10.ALL_ON)
    levels = bt.cost_levels(0.0008, (0.0005, 0.0008, 0.001, 0.0015), 0.0003, 0.0008)
    window = dict(start=T10.OOS_START, end=T10.OOS_END)
    btc = bt.btc_daily_returns(dense, "BTC/USDT:USDT", T10.OOS_START, T10.OOS_END)
    for label, cost, phases in (
        ("main", levels["0.0800%"], None), ("phase4", levels["0.0800%"], (4,)), ("maker", levels["maker"], None),
        ("lvl0050", levels["0.0500%"], None), ("lvl0100", levels["0.1000%"], None), ("lvl0150", levels["0.1500%"], None),
    ):
        result = bt.run_backtest(dense, pools, preds, rules, cost, phase_hours=phases, **window)
        assert result.funding_filter is None and list(result.fills.columns) == list(bt.FILL_SCHEMA)  # 开关关闭：没有任何阶段十一的产物
        out[f"ledger_{label}"] = frame_digest(result.ledger)
        out[f"fills_{label}"] = frame_digest(result.fills)
        out[f"symbols_{label}"] = frame_digest(result.symbols)
        out[f"trace_{label}"] = frame_digest(result.trace)
        out[f"result_{label}"] = json_digest(
            {"pnl": result.pnl, "counts": result.counts, "identity": result.identity_error, "target": result.max_target_leverage, "mtm": result.max_mtm_leverage}
        )
        out[f"evaluate_{label}"] = json_digest(bt.evaluate(result, btc_ret=btc, shock_top_quantile=0.05, with_series=True))
    replayed = bt.replay(dense, pools, preds, rules, levels, base_tag="0.0800%", btc_ret=btc, **window)
    out["replay"] = json_digest({key: value for key, value in replayed.items() if key not in ("ledger", "fills")})
    out["replay_ledger"], out["replay_fills"] = frame_digest(replayed["ledger"]), frame_digest(replayed["fills"])
    return out


UNUSED = "p11_golden_unused"  # save=False 从不写入的输出目录：相对路径解析成 <仓库根>/p11_golden_unused，与机器无关


def golden_smoke_digests(names: tuple[str, ...]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """六份 p10 锁定配置的冒烟汇总与配置快照摘要（快照里的仓库根目录归一成 ``<ROOT>``），另返回这些汇总本身。"""
    out: dict[str, str] = {}
    summaries: list[dict[str, Any]] = []
    for name in names:
        cfg = load_config(AI_DIR / f"{name}.yaml")
        cfg["run"].update(output_dir=UNUSED, reports_dir=UNUSED)
        summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
        summaries.append(summary)
        out[f"smoke_{name}_summary"] = json_digest(stable_summary(summary))
        out[f"smoke_{name}_snapshot"] = T10.text_digest(ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg))).replace(str(REPO_ROOT), "<ROOT>"))
    return out, summaries


@pytest.mark.slow
def test_the_phase10_mapping_ledgers_are_bit_identical_to_the_phase11_baseline(world):
    out = golden_backtester_digests(world)
    assert len(out) == 39
    assert {key: value for key, value in GOLDEN.items() if key in out} == out


@pytest.mark.slow
def test_the_phase10_locked_configs_smoke_bit_identically_and_carry_no_phase11_key():
    names = tuple(name for name in GOLDEN_CONFIGS if not name.endswith("tcn100k") or importlib.util.find_spec("torch"))
    out, summaries = golden_smoke_digests(names)
    assert len(out) == 2 * len(names) and not (REPO_ROOT / UNUSED).exists()  # save=False：不落任何文件
    assert {key: value for key, value in GOLDEN.items() if key in out} == out
    for summary in summaries:  # 默认关闭：两个开关都不登记、不带任何阶段十一的只读块，重复单元仍是 3 个种子
        assert not {"funding_filter", "ensemble", "read_only_diagnostics", "flat_window_replay"} & set(summary)
        assert summary["seeds"] == [42, 1024, 2026] and summary["stage"] == ai.STAGE_P10
        for run in summary["runs"].values():
            assert list(run["training"]) == ["folds"] and all("funding_buckets" not in level and "funding_filter" not in level for level in run["levels"].values())
            assert all("train_loss" not in fold for fold in run["training"]["folds"])

# ======================================================================================
# 3. Gate 1：资金费过滤的因果与符号（规格书 2.3）
# ======================================================================================
TINY = 1e-9  # 小到任何非零的历史负担都会拦截：让合成行情上的过滤确实被触发
SCENARIO_RULES: dict[str, dict[str, Any]] = {
    "phase9_path": {"decision_hours": 24, "funding_filter_24h_cap": CAP},  # 阶段九原映射（开关全关的代码路径）+ 过滤
    "all_on": {**T10.ALL_ON, "funding_filter_24h_cap": CAP},  # 阶段十映射全开 + 过滤
}


def funding(hours: int, **at: float) -> list[float]:
    values = [0.0] * hours
    for key, value in at.items():
        values[int(key[1:])] = value
    return values


def scenario() -> tuple[Any, dict, bt.Predictions]:
    """一张 72 小时的行情与一组预测：过滤的每一种情形各放在一个合约上（决策点在第 24、48 小时，成交就在该小时的开盘）。"""
    A, B, C, D, E, F, G, M, N, R, S, T, U, V, X, Y = (sym(k) for k in range(1, 17))
    names = [A, B, C, D, E, F, G, M, N, R, S, T, U, V, X, Y]
    opens = {name: [100.0] * 72 for name in names}
    opens[M][40], opens[N][40] = None, None  # 回看窗口里有缺线的小时槽
    rates = {
        A: funding(72, h24=0.01),  # 决策那一根 K 线自己结算的天价资金费
        B: funding(72, h30=0.0009), C: funding(72, h30=0.0007), D: funding(72, h30=-0.0009), E: funding(72, h30=0.0009),
        F: funding(72, h30=0.0008), G: funding(72, h30=0.00079), M: funding(72, h30=0.0009), R: funding(72, h30=-0.0009), S: funding(72, h30=0.0009),
    }
    dense = dense_of([row for name in names for row in bars(name, opens[name], fundings=rates.get(name, [0.0] * 72))])
    pools, big, small = {T10.MARCH: names}, w_sigma(0.05), w_sigma(0.02)
    at24 = [(A, 0.01, big), (R, 0.01, big), (S, 0.01, big), (V, 0.01, w_sigma(0.08)), (T, -0.01, big), (U, -0.01, big), (X, -0.01, big), (Y, -0.01, big)]
    at48 = [
        (B, 0.01, big), (C, 0.01, big), (F, 0.01, big), (G, 0.01, big), (M, 0.01, big), (N, 0.01, big), (T, 0.01, big), (U, 0.01, big), (V, 0.01, small),
        (D, -0.01, big), (E, -0.01, big), (R, -0.01, big), (S, -0.01, big), (Y, -0.01, big),
    ]  # 两个决策点都是正负各半或 9 : 5：去均值后方向不变
    preds = merge(*(predictions(dense, name, [hour], [value], [sigma]) for hour, group in ((24, at24), (48, at48)) for name, value, sigma in group))
    return dense, pools, preds


def run_scenario(name: str) -> tuple[Any, bt.BacktestResult]:
    dense, pools, preds = scenario()
    return dense, bt.run_backtest(dense, pools, preds, bt.TradingRules(**SCENARIO_RULES[name]), COST, start=T0, end=T0 + 60 * HOUR)


EXPECTED: dict[str, list[tuple[str, int]]] = {  # {合约: [(动作, 成交所在的小时)]}：决策在第 24 / 48 小时，成交就在该小时的开盘
    sym(1): [("open", 24)],  # A：决策那一根自己结算的资金费不可见，照常开多（建仓后照付那一笔，见下）
    sym(2): [], sym(3): [("open", 48)],  # B：做多付息 9 bps 被拦截；C：7 bps 放行
    sym(4): [], sym(5): [("open", 48)],  # D：做空、费率为负 = 付息 9 bps 被拦截；E：做空、费率为正 = 收息，放行
    sym(6): [], sym(7): [("open", 48)],  # F：恰好等于阈值（>=）被拦截；G：7.9 bps 放行
    sym(8): [("open", 48)], sym(9): [("open", 48)],  # M / N：回看窗口缺线 → 沿用原决策
    sym(10): [("open", 24), ("exit", 48)],  # R：反手新方向付息 9 bps → 降级为只平旧仓
    sym(11): [("open", 24), ("reverse", 48)],  # S：反手新方向收息 → 照常反手
    sym(12): [("open", 24), ("reverse", 48)], sym(13): [("open", 24), ("reverse", 48)],  # T / U：无资金费，照常反手
    sym(15): [("open", 24)], sym(16): [("open", 24)],  # X：没有新预测，持仓顺延；Y：同向维持，不发指令
}


def test_funding_burden_sums_only_the_hours_before_the_decision_and_counts_missing_slots():
    opens = [100.0 if h not in (4, 9, 14) else None for h in range(30)]
    dense = dense_of(bars(A, opens, fundings=[0.0001 * (h % 5) for h in range(30)]), n_hours=30)
    j = dense.index_of(A)

    def hand(first: int, stop: int) -> float:
        return 0.0001 * sum(h % 5 for h in range(first, stop) if h not in (4, 9, 14))

    assert bt.funding_burden(dense, j, 2, 1.0) == (pytest.approx(hand(0, 2)), 22)  # 窗口 [0, 2)：只有前两根；面板起点之前的 22 个槽位计为缺失
    assert bt.funding_burden(dense, j, 24, 1.0) == (pytest.approx(hand(0, 24)), 3)  # 第 4 / 9 / 14 小时缺线：不计入求和、按个数报告
    assert bt.funding_burden(dense, j, 24, -1.0) == (pytest.approx(-hand(0, 24)), 3)  # 方向符号：做空取相反数
    assert bt.funding_burden(dense, j, 10, 1.0) == (pytest.approx(hand(0, 10)), 2 + 14)  # 落在面板起点之前的 14 个槽位同样计为缺失
    assert bt.funding_burden(dense, j, 30, 1.0) == (pytest.approx(hand(6, 30)), 2)  # 窗口 [6, 30)
    assert bt.funding_burden(dense, j, 0, 1.0) == (0.0, 24) and bt.funding_burden(dense, j, 24, 1.0, hours=6) == (pytest.approx(hand(18, 24)), 0)
    huge = dense_of(bars(B, [100.0] * 30, fundings=funding(30, h24=0.5)), n_hours=30)
    k = huge.index_of(B)
    assert bt.funding_burden(huge, k, 24, 1.0) == (0.0, 0) and bt.funding_burden(huge, k, 25, 1.0) == (0.5, 0)  # 严格不含决策时刻本身


def test_filter_decisions_rewrite_only_blocking_opens_and_reverses():
    weights, kinds = {0: 0.10, 1: -0.10, 2: 0.10, 3: 0.05, 4: -0.10}, {0: bt.OPEN, 1: bt.OPEN, 2: bt.REVERSE, 3: bt.HOLD, 4: bt.EXIT}
    burdens = {0: (CAP, 0), 1: (0.0009, 1), 2: (-0.0009, 0), 3: (0.5, 0), 4: (0.5, 0)}
    assert bt.funding_filter_decisions(weights, kinds, burdens, CAP) == {0: bt.STAY}  # 恰好等于阈值即拦截；带缺失槽位的不动
    assert bt.funding_filter_decisions(weights, {**kinds, 2: bt.REVERSE}, {**burdens, 2: (0.0009, 0)}, CAP) == {0: bt.STAY, 2: bt.EXIT}
    assert bt.funding_filter_decisions(weights, kinds, burdens, None) == {} and bt.funding_filter_decisions(weights, kinds, burdens, 0.001) == {}
    assert bt.inside_windows(10, [(0, 3), (10, 20)]) and bt.inside_windows(19, [(0, 3), (10, 20)])
    assert not any(bt.inside_windows(hour, [(0, 3), (10, 20)]) for hour in (3, 20, 5)) and not bt.inside_windows(5, [])

@pytest.mark.parametrize("name", ("phase9_path", "all_on"))
def test_the_filter_blocks_by_past_directional_burden_and_never_sees_the_decision_bar(name: str):
    dense, result = run_scenario(name)
    got = kinds_at(result)
    assert got == {**{symbol: fills for symbol, fills in EXPECTED.items() if fills}, sym(14): [("open", 24), ("resize", 48)]}  # V：同向调仓不经过过滤
    assert not {sym(2), sym(4), sym(6)} & set(got) and float(result.fills.filter(pl.col("symbol") == sym(14)).sort("time")["weight"][1]) == pytest.approx(0.02)
    events = result.funding_filter["events"]
    assert events.schema == bt.FILTER_SCHEMA and set(events["hour_idx"].to_list()) == {48}
    assert [(row["symbol"], row["action"], row["direction"]) for row in events.iter_rows(named=True)] == [
        (sym(2), bt.BLOCK_OPEN, 1), (sym(4), bt.BLOCK_OPEN, -1), (sym(6), bt.BLOCK_OPEN, 1), (sym(10), bt.DEGRADE_REVERSE, -1),
    ]
    assert sorted((row["symbol"], row["burden"]) for row in events.iter_rows(named=True)) == [
        (sym(2), 0.0009), (sym(4), 0.0009), (sym(6), 0.0008), (sym(10), 0.0009),
    ]
    equity_dec = float(result.ledger["equity"][47])  # 第 48 小时决策时的权益 = 前一小时收盘后的权益（价格没动）
    counts = result.funding_filter["counts"]
    assert counts == {
        "n_blocked_open": 3, "n_degraded_reverse": 1, "n_missing_fallback": 2, "n_missing_would_block": 1,  # M / N 回退，其中 M 的已有费率本会拦截
        "affected_notional": pytest.approx(4 * 0.05 * equity_dec, rel=1e-12),
    }
    assert events["weight"].to_list() == pytest.approx([0.05] * 4) and events["notional"].to_list() == pytest.approx([0.05 * equity_dec] * 4, rel=1e-12)
    assert (result.funding_filter["cap"], result.funding_filter["window_hours"]) == (CAP, 24) and result.identity_error < 1e-12
    paid = {row["symbol"]: row["funding_pnl"] for row in result.symbols.iter_rows(named=True)}
    # A 照常建仓后，第 24 小时收盘结算时已经持仓：照付那笔天价资金费（过滤只保证决策时看不见它，不保证躲得开）；B 从未持仓
    assert paid[sym(1)] == pytest.approx(-0.05 * float(result.ledger["equity"][23]) * 0.01, rel=1e-12) and sym(2) not in paid
    off = dataclasses.replace(bt.TradingRules(**SCENARIO_RULES[name]), funding_filter_24h_cap=None)
    plain = bt.run_backtest(dense, scenario()[1], scenario()[2], off, COST, start=T0, end=T0 + 60 * HOUR)
    assert plain.funding_filter is None and plain.counts.keys() == result.counts.keys()  # 开关关闭：没有任何过滤产物，计数键不多不少
    released = kinds_at(plain)
    assert [released[sym(k)] for k in (2, 4, 6)] == [[("open", 48)]] * 3 and released[sym(10)] == [("open", 24), ("reverse", 48)]


PENDING_RULES: dict[str, dict[str, Any]] = {  # 两条代码路径，状态机都读目标权重：顺延未成交的开仓指令在状态机眼里已经是持仓（HOLD）
    "phase9": dict(decision_hours=4, funding_filter_24h_cap=CAP),
    "phase10_target": dict(decision_hours=4, funding_filter_24h_cap=CAP, weight_state_mode=bt.TARGET, net_exposure_cap=0.20),
}
def seam(burden_at: int):
    """测试缝：第 0 小时起放行，从 ``burden_at`` 小时起负担达到阈值（真实输入下缺线的回看窗口只会回退，拦截只能从这里触发）。"""
    return lambda _dense, _symbol, hour, _direction, **_kwargs: (0.0009, 0) if hour >= burden_at else (0.0, 0)




@pytest.mark.parametrize("name", tuple(PENDING_RULES))
def test_a_blocked_open_cancels_its_own_pending_order(monkeypatch: pytest.MonkeyPatch, name: str):
    label = sym(31)
    dense = dense_of(bars(label, [None] * 4 + [100.0] * 28))  # 第 0 ~ 3 小时缺线：第 0 小时发出的开仓指令一直挂着
    pools, sigma = {T10.MARCH: [label]}, w_sigma(0.05)
    preds = merge(*(predictions(dense, label, [hour], [0.010], [sigma]) for hour in (0, 4)))
    rules, window = bt.TradingRules(**PENDING_RULES[name]), dict(start=T0, end=T0 + 12 * HOUR)
    control = bt.run_backtest(dense, pools, preds, rules, COST, **window)
    # 第 0 小时建仓（面板起点之前 24 个槽位全缺）与第 4 小时对挂单的复核（[0, 4) 全是缺线槽）各回退一次：沿用原决策、只计数，指令在第 4 小时开盘成交
    assert kinds_at(control) == {label: [("open", 4)]} and control.counts["n_deferred"] == 4
    assert control.funding_filter["events"].height == 0 and control.funding_filter["counts"]["n_missing_fallback"] == 2
    monkeypatch.setattr(bt, "funding_burden", seam(4))
    blocked = bt.run_backtest(dense, pools, preds, rules, COST, **window)
    events = blocked.funding_filter["events"]
    # 第 4 小时状态机给的是 HOLD（不是新开仓），挂单由复核撤销：此后没有任何成交
    assert blocked.fills.height == 0 and events["action"].to_list() == [bt.BLOCK_OPEN] and events["hour_idx"].to_list() == [4]
    assert events["direction"].to_list() == [1] and events["weight"].to_list() == pytest.approx([0.05])
    assert blocked.counts["n_orders"] == 1 and blocked.counts["n_deferred"] == 4  # 第 0 小时发过指令、第 4 小时撤单后没有再发
    assert float(blocked.ledger["gross_notional"].max()) == 0.0 and blocked.identity_error < 1e-12


@pytest.mark.parametrize("name", tuple(PENDING_RULES))
def test_a_blocked_pending_reverse_degrades_to_closing_the_old_leg_only(monkeypatch: pytest.MonkeyPatch, name: str):
    label = sym(32)
    dense = dense_of(bars(label, [100.0] * 4 + [None] * 4 + [100.0] * 24))  # 第 4 ~ 7 小时缺线：第 4 小时发出的反手指令一直挂着
    pools, sigma = {T10.MARCH: [label]}, w_sigma(0.05)
    preds = merge(*(predictions(dense, label, [hour], [y_hat], [sigma]) for hour, y_hat in ((0, 0.010), (4, -0.010), (8, -0.010))))
    rules, window = bt.TradingRules(**PENDING_RULES[name]), dict(start=T0, end=T0 + 12 * HOUR)
    control = bt.run_backtest(dense, pools, preds, rules, COST, **window)
    # 三次回退：第 0 小时建仓（面板起点之前的槽位）、第 4 小时反手（回看窗口仍含那些槽位）、第 8 小时对挂单的复核（[4, 8) 全是缺线槽）；反手指令在第 8 小时开盘成交
    assert kinds_at(control) == {label: [("open", 0), ("reverse", 8)]} and control.counts["n_deferred"] == 4
    assert control.funding_filter["events"].height == 0 and control.funding_filter["counts"]["n_missing_fallback"] == 3
    monkeypatch.setattr(bt, "funding_burden", seam(8))
    blocked = bt.run_backtest(dense, pools, preds, rules, COST, **window)
    events = blocked.funding_filter["events"]
    # 第 8 小时状态机给的是 HOLD，挂单由复核降级：只平掉多头，不建空头
    assert kinds_at(blocked) == {label: [("open", 0), ("exit", 8)]} and blocked.counts["n_open_end"] == 0
    assert events["action"].to_list() == [bt.DEGRADE_REVERSE] and events["hour_idx"].to_list() == [8]
    assert events["direction"].to_list() == [-1] and events["weight"].to_list() == pytest.approx([0.05])
    assert blocked.counts["n_orders"] == 3 and blocked.counts["n_deferred"] == 4 and blocked.identity_error < 1e-12  # 建仓、反手、降级后的平仓


@pytest.mark.parametrize("cutoff", T10.LEDGER_CUTOFFS)
@pytest.mark.slow
def test_tampering_the_future_leaves_the_filtered_ledger_before_the_cutoff_bit_identical(world, panel, cutoff: dt.datetime):
    rules = bt.TradingRules(**T10.ALL_ON, funding_filter_24h_cap=TINY)
    other, preds = tampered_world(panel, cutoff), T10.fixed_predictions(world)  # 固定预测与行情无关：两边用同一份
    dense, edge = world.dense, world.dense.hour_index(cutoff)
    assert nan_equal(dense.funding_rate[:, :edge], other.dense.funding_rate[:, :edge])  # 截断点之前的资金费一个比特都没动
    assert not nan_equal(dense.funding_rate[:, edge:], other.dense.funding_rate[:, edge:])
    window = dict(start=T10.OOS_START, end=T10.OOS_END)
    left = bt.run_backtest(dense, world.universe.pools, preds, rules, COST, **window)
    right = bt.run_backtest(other.dense, other.universe.pools, preds, rules, COST, **window)
    counts = left.funding_filter["counts"]
    assert counts["n_blocked_open"] + counts["n_degraded_reverse"] > 0 and counts["n_missing_fallback"] > 0  # 过滤与回退都被触发过
    assert (left.ledger["timestamp"] < cutoff).sum() > 100
    assert frame_digest(cut(left.ledger, "timestamp", cutoff)) == frame_digest(cut(right.ledger, "timestamp", cutoff))  # 截断点之前：误差 = 0
    assert left.fills.filter(pl.col("time") < cutoff).height > 0
    assert frame_digest(cut(left.fills, "time", cutoff)) == frame_digest(cut(right.fills, "time", cutoff))
    assert frame_digest(cut(left.trace, "hour_idx", edge)) == frame_digest(cut(right.trace, "hour_idx", edge))
    assert left.funding_filter["events"].filter(pl.col("hour_idx") < edge).height > 0
    assert frame_digest(cut(left.funding_filter["events"], "hour_idx", edge)) == frame_digest(cut(right.funding_filter["events"], "hour_idx", edge))
    assert frame_digest(cut(left.ledger, "timestamp", cutoff, before=False)) != frame_digest(cut(right.ledger, "timestamp", cutoff, before=False))

def test_filter_counterfactual_prices_each_blocked_leg_over_24_hours_by_hand():
    P, Q, Z = sym(41), sym(42), sym(43)
    dense = dense_of(
        bars(P, [100.0] * 72 + [110.0] * 24, fundings=funding(96, h60=0.001))  # 建仓后第 12 小时结算一次 0.1%
        + bars(Q, [None] * 81 + [100.0] * 15)  # 窗口里前 11 小时缺线：顺延到第 81 小时才成交，拿满 24 小时已越出面板
        + bars(Z, [None] * 95 + [100.0]),  # 窗口内始终没有有效 K 线
        n_hours=96,
    )
    events = pl.DataFrame(
        [(48, P, bt.BLOCK_OPEN, 1, 0.05, 0.05, 0.0009), (70, Q, bt.DEGRADE_REVERSE, -1, 0.10, 0.10, 0.0009), (48, Z, bt.BLOCK_OPEN, 1, 0.02, 0.02, 0.0009)],
        schema=bt.FILTER_SCHEMA, orient="row",
    )
    out = bt.filter_counterfactual(dense, events, hold_hours=24, fee_one_way=0.0008).sort("symbol")
    assert out.schema == bt.COUNTERFACTUAL_SCHEMA and out["symbol"].to_list() == [P, Q, Z]
    long_leg, short_leg, never = (out.row(k, named=True) for k in range(3))
    qty = 0.05 / 100.0
    assert (long_leg["entry_hour"], long_leg["exit_hour"], long_leg["filled"], long_leg["closed"]) == (48, 72, True, True)
    assert long_leg["price_pnl"] == pytest.approx(qty * 10.0) and long_leg["funding_pnl"] == pytest.approx(-qty * 100.0 * 0.001)
    assert long_leg["fees"] == pytest.approx(0.05 * 0.0008 + qty * 110.0 * 0.0008) and long_leg["unrealized_end"] == 0.0
    assert (short_leg["entry_hour"], short_leg["exit_hour"], short_leg["filled"], short_leg["closed"]) == (81, 96, True, False)
    assert short_leg["price_pnl"] == 0.0 and short_leg["unrealized_end"] == 0.0 and short_leg["fees"] == pytest.approx(0.10 * 0.0008)
    assert (never["entry_hour"], never["exit_hour"], never["filled"], never["closed"]) == (72, 72, False, False)
    assert all(never[key] == 0.0 for key in ("price_pnl", "funding_pnl", "fees", "unrealized_end", "net_pnl"))
    assert all(row["net_pnl"] == pytest.approx(row["price_pnl"] + row["funding_pnl"] - row["fees"] + row["unrealized_end"]) for row in out.iter_rows(named=True))
    net_long = qty * 10.0 - qty * 100.0 * 0.001 - (0.05 * 0.0008 + qty * 110.0 * 0.0008)
    table = bt.filter_reconciliation(out, n_months=36.0)
    assert table["n_months"] == 36.0
    assert table["long"] == {
        "n_blocked_open": 2, "n_degraded_reverse": 0, "n_events": 2, "affected_notional": pytest.approx(0.07),
        "foregone_notional_monthly": pytest.approx(0.07 / 36.0), "price_pnl": pytest.approx(qty * 10.0), "unrealized_end": 0.0,
        "funding_pnl": pytest.approx(-qty * 100.0 * 0.001), "fees": pytest.approx(0.05 * 0.0008 + qty * 110.0 * 0.0008),
        "net_pnl": pytest.approx(net_long),
    }
    assert table["short"]["n_blocked_open"] == 0 and table["short"]["n_degraded_reverse"] == 1 and table["short"]["net_pnl"] == pytest.approx(-0.10 * 0.0008)
    assert table["total"]["n_events"] == 3 and table["total"]["n_blocked_open"] == 2 and table["total"]["n_degraded_reverse"] == 1
    assert table["total"]["net_pnl"] == pytest.approx(net_long - 0.10 * 0.0008)
    assert table["total"]["net_pnl"] == pytest.approx(table["long"]["net_pnl"] + table["short"]["net_pnl"])  # 各分量之和就是净损益
    empty = bt.filter_reconciliation(bt.filter_counterfactual(dense, events[:0], hold_hours=24, fee_one_way=0.0008), n_months=36.0)
    assert all(row["n_events"] == 0 and row["foregone_notional_monthly"] is None for row in (empty["long"], empty["short"], empty["total"]))



@pytest.mark.parametrize("name", ("phase9_path", "all_on"))
def test_position_episodes_split_by_leg_and_the_bucket_attribution_is_hand_counted(name: str):
    dense, result = run_scenario(name)
    episodes = bt.position_episodes(dense, result.fills)
    assert episodes.height == 16 and episodes.schema == bt.EPISODE_SCHEMA  # 10 个合约各 1 段，反手的 S / T / U 各 2 段
    assert sorted(episodes.group_by("symbol").len()["len"].to_list()) == [1] * 10 + [2] * 3
    for row in episodes.iter_rows(named=True):
        assert row["net_pnl"] == pytest.approx(row["price_pnl"] + row["funding_pnl"] - row["fees"] + row["unrealized_end"], abs=1e-15)
        assert (row["exit_time"] is None) == row["is_open"] and row["holding_hours"] == float(row["exit_hour"] - row["entry_hour"])
    per_symbol = {row["symbol"]: row["net_pnl"] for row in result.symbols.iter_rows(named=True)}
    assert set(per_symbol) == {symbol for symbol, fills in EXPECTED.items() if fills} | {sym(14)}  # 有成交的合约才进逐币种损益表（含只调仓的 V）
    for symbol, net in per_symbol.items():  # 各持仓段之和 = 该合约在账本里的净损益（反手那笔的费用按平旧 / 建新名义分摊）
        assert math.fsum(episodes.filter(pl.col("symbol") == symbol)["net_pnl"].to_list()) == pytest.approx(net, abs=1e-12)
    reversed_legs = episodes.filter(pl.col("symbol").is_in([sym(11), sym(12)])).sort(["symbol", "entry_hour"])
    assert reversed_legs["direction"].to_list() == [1, -1, -1, 1] and reversed_legs["is_open"].to_list() == [False, True, False, True]
    at24, at48 = {symbol: 0.0 for symbol in (sym(1), sym(10), sym(11), sym(12), sym(13), sym(14), sym(15), sym(16))}, {
        sym(3): 0.0007, sym(5): -0.0009, sym(7): 0.00079, sym(8): 0.0009, sym(9): 0.0, sym(11): -0.0009, sym(12): 0.0, sym(13): 0.0,
    }
    hand: dict[int, list[str]] = {}
    for row in episodes.iter_rows(named=True):  # 档位 = 负担越过的分界个数（< 3 / [3, 6) / [6, 8) / >= 8 bps）
        burden = (at24 if row["entry_hour"] == 24 else at48)[row["symbol"]]
        hand.setdefault(sum(burden >= edge for edge in (0.0003, 0.0006, 0.0008)), []).append(row["symbol"])
    block = bt.funding_bucket_attribution(dense, episodes, decision_hours=24)
    assert (block["hours"], block["edges"], block["labels"]) == (24, [0.0003, 0.0006, 0.0008], list(bt.FUNDING_BUCKET_LABELS))
    assert (block["n_episodes"], block["n_missing"]) == (16, 2)  # M / N 的回看窗口里有缺线的小时槽
    assert [bucket["n_episodes"] for bucket in block["buckets"]] == [len(hand.get(k, [])) for k in range(4)] == [13, 0, 2, 1]  # 第 2 档空
    # 行的先后 = 成交明细按时间排序后各合约首次成交的先后（同一合约的两段相邻）
    assert hand == {0: [sym(k) for k in (1, 10, 11, 11, 12, 12, 13, 13, 14, 15, 16, 5, 9)], 2: [sym(3), sym(7)], 3: [sym(8)]}
    assert [bucket["n_open"] for bucket in block["buckets"]] == [9, 0, 2, 1] and [bucket["label"] for bucket in block["buckets"]] == list(bt.FUNDING_BUCKET_LABELS)
    for key in ("price_pnl", "funding_pnl", "fees", "unrealized_end", "net_pnl"):  # 同一份账本内部逐段加总：各档之和 = 全部持仓段
        assert math.fsum(bucket[key] for bucket in block["buckets"]) == pytest.approx(math.fsum(episodes[key].to_list()), abs=1e-12)
    assert block["buckets"][1]["avg_holding_hours"] is None and block["buckets"][3]["avg_holding_hours"] == pytest.approx(288.0 - 48.0)
    assert bt.funding_bucket_attribution(dense, episodes[:0], decision_hours=24)["buckets"][0]["n_episodes"] == 0

# ======================================================================================
# 4. 集成、多源复用、只读诊断与强制空仓重放
# ======================================================================================
def fake_members(world: Any, n: int = 5) -> list[dict[str, Any]]:
    """``n`` 份样本外预测：同一组行（各自乱序）、各自不同的预测值，``training`` 各带一份逐折诊断。"""
    table = world.table
    rows = np.flatnonzero(np.isfinite(table.y))[:400]
    rng = np.random.default_rng(7)
    out = []
    for k in range(n):
        order = rng.permutation(rows.size)
        out.append(
            {"rows": rows[order], "pred": rng.normal(0.0, 0.01, rows.size), "fold_ids": (np.arange(rows.size) % 2)[order], "training": [{"fold": 0, "best_epoch": k}],
             "source": f"source-{k}"}
        )
    return out


def p11_stable(summary: dict[str, Any]) -> str:
    """去掉随进程或随复用来源变化的字段后的汇总摘要，不改入参：时间戳、计时、进程内存峰值、集成成员预测的来源目录、复用来源登记。"""
    out = copy.deepcopy({key: value for key, value in stable_summary(summary).items() if key != "reused_predictions_from"})
    for run in out["runs"].values():
        for folds in run["training"].get("members", {}).values():
            for fold in folds:
                fold.pop("seconds", None)
                fold.pop("peak_rss_mb", None)
    for group in out.get("ensemble", {}).get("groups", []):  # 成员预测的来源目录只在复用时登记，另行逐项断言
        for member in group["members"]:
            member.pop("source", None)
    return json_digest(out)


@pytest.mark.slow
def test_ensemble_checks_keys_averages_exactly_and_is_order_invariant(world):
    table, members = world.table, fake_members(world, 5)
    seeds = (42, 1042, 2042)
    out = ai.ensemble_predictions(table, members[:3], seeds=seeds)
    keys = [ai.prediction_keys(table, member) for member in members[:3]]
    orders = [sorted(range(len(values)), key=values.__getitem__) for values in keys]  # 各份预测按主键对齐所需的行置换
    expected = np.array([math.fsum(member["pred"][order][k] for member, order in zip(members[:3], orders, strict=True)) / 3.0 for k in range(len(keys[0]))])
    assert np.array_equal(out["pred"], expected) and np.array_equal(out["rows"], np.asarray(members[0]["rows"])[orders[0]])
    assert np.array_equal(out["fold_ids"], members[0]["fold_ids"][orders[0]]) and out["training"] == [] and out["source"] is None
    assert list(out["member_folds"]) == ["42", "1042", "2042"] and out["member_folds"]["1042"] == members[1]["training"]
    naive = np.mean([member["pred"][order] for member, order in zip(members[:3], orders, strict=True)], axis=0)
    gap = float(np.abs(naive - expected).max())  # 精确求和后只舍入一次：与朴素平均只差末位的几格（朴素求和的舍入发生在 3 倍大的和上）
    assert 0.0 < gap <= 8 * float(np.spacing(np.abs(expected).max()))
    shuffled = []
    for k, member in enumerate(members[:3]):  # 再把每份预测自己的行顺序打乱
        order = np.random.default_rng(90 + k).permutation(400)
        shuffled.append(dict(member, rows=member["rows"][order], pred=member["pred"][order], fold_ids=member["fold_ids"][order]))
    other = ai.ensemble_predictions(table, [shuffled[2], shuffled[0], shuffled[1]], seeds=(2042, 42, 1044))  # 成员顺序与行顺序都打乱
    assert np.array_equal(other["pred"], out["pred"]) and np.array_equal(other["rows"], out["rows"]) and list(other["member_folds"]) == ["2042", "42", "1044"]
    with pytest.raises(ValueError, match="至少要有 2 个成员"):
        ai.ensemble_predictions(table, members[:1], seeds=(42,))
    duplicated = dict(members[0], pred=np.append(members[0]["pred"], 0.01), rows=np.append(members[0]["rows"], members[0]["rows"][0]), fold_ids=np.append(members[0]["fold_ids"], 0))
    with pytest.raises(ValueError, match="有重复"):
        ai.ensemble_predictions(table, [duplicated, *members[1:3]], seeds=seeds)
    short = dict(members[2], pred=members[2]["pred"][:-1], rows=members[2]["rows"][:-1], fold_ids=members[2]["fold_ids"][:-1])
    with pytest.raises(ValueError, match="不一致（缺 1 条、多 0 条）"):
        ai.ensemble_predictions(table, [*members[:2], short], seeds=seeds)
    spare = np.flatnonzero(np.isfinite(table.y))[400:401]  # 换成一行别处的样本：主键对不上（缺 1 条、多 1 条）
    with pytest.raises(ValueError, match="不一致（缺 1 条、多 1 条）"):
        ai.ensemble_predictions(table, [*members[:2], dict(members[2], rows=np.append(members[2]["rows"][:-1], spare))], seeds=seeds)


@pytest.mark.slow
def test_multi_source_reuse_covers_the_union_of_seeds_and_matches_a_full_run(tmp_path: Path):
    ai.run_indep_ai(redirected(RIDGE, tmp_path / "a"), smoke=True, console=quiet())  # 原 3 个种子
    ai.run_indep_ai(redirected(RIDGE, tmp_path / "b", run={"seeds": list(EXT_SEEDS)}), smoke=True, console=quiet())  # 新增 6 个种子
    source_a, source_b = (tmp_path / part / "outputs" / "smoke_ridge" for part in ("a", "b"))
    changes = {"run": {"seeds": [seed for group in GROUPS for seed in group], "ensemble_groups": [list(group) for group in GROUPS]}}
    trained = ai.run_indep_ai(redirected(RIDGE, tmp_path / "c", **changes), smoke=True, console=quiet())
    console = T10.Recorder()
    reused = ai.run_indep_ai(redirected(RIDGE, tmp_path / "d", **changes), smoke=True, console=console, reuse_preds=[source_a, source_b])
    assert sum("未重新训练" in line for line in console.lines) == 9 and not any("拟合" in line for line in console.lines)  # 9 个成员全部复用
    assert "reused_predictions_from" not in trained and p11_stable(reused) == p11_stable(trained)  # 复用与完整重跑逐位相同
    info = reused["reused_predictions_from"]
    assert info["dir"] == f"{source_a.as_posix()}; {source_b.as_posix()}" and info["run_id"] == "smoke_ridge + smoke_ridge"
    assert [item["dir"] for item in info["sources"]] == [source_a.as_posix(), source_b.as_posix()] and info["config_sections"] == list(ai.REUSE_SECTIONS)
    assert trained["seeds"] == ["g1", "g2", "g3"] and trained["median_seed"] in trained["seeds"] and trained["stage"] == ai.STAGE_P11
    for k, group in enumerate(GROUPS):
        block, members = trained["ensemble"]["groups"][k], trained["ensemble"]["groups"][k]["members"]
        assert (block["id"], block["seeds"]) == (f"g{k + 1}", list(group)) and [member["seed"] for member in members] == list(group)
        assert all(member["source"] is None for member in members) and all(member["n_predictions"] > 0 and member["rank_ic"] is not None for member in members)
        reused_members = reused["ensemble"]["groups"][k]["members"]
        assert [member["source"] for member in reused_members] == [source_a.as_posix() if seed in SEEDS3_INT else source_b.as_posix() for seed in group]
        assert [member["rank_ic"] for member in reused_members] == [member["rank_ic"] for member in members]
    assert list(trained["runs"]["g1"]["training"]) == ["folds", "members"] and trained["runs"]["g1"]["training"]["folds"] == []
    assert list(trained["runs"]["g1"]["training"]["members"]) == [str(seed) for seed in GROUPS[0]]
    without_timing = lambda folds: [{key: value for key, value in fold.items() if key not in ("seconds", "peak_rss_mb")} for fold in folds]  # noqa: E731
    for seed in (42, 1042, 2042):  # 成员的逐折训练诊断照录自源目录：去掉计时后逐键相同
        assert without_timing(reused["runs"]["g1"]["training"]["members"][str(seed)]) == without_timing(trained["runs"]["g1"]["training"]["members"][str(seed)])
    out = tmp_path / "d" / "outputs" / "smoke_ridge"
    assert sorted(path.name for path in out.iterdir()) == sorted(
        [f"{name}_g{k}.{suffix}" for k in (1, 2, 3) for name, suffix in (("predictions", "parquet"), ("ledger_base", "csv"), ("fills_base", "csv"))]
        + ["summary.json", "summary.md", "config_snapshot.yaml"]
    )  # 每组只落一份预测与一条账本；成员种子自己不落文件
    swapped = ai.run_indep_ai(redirected(RIDGE, tmp_path / "e", **changes), smoke=True, console=quiet(), reuse_preds=[source_b, source_a])
    assert p11_stable(swapped) == p11_stable(reused)  # 源目录的先后无关
    config = tmp_path / "ensemble.yaml"
    config.write_text(yaml.safe_dump(redirected(RIDGE, tmp_path / "cli", **changes), allow_unicode=True), encoding="utf-8")
    assert ai_cli(["--config", str(config), "--smoke-test", "--reuse-preds", f"{source_a},{source_b}"]) == 0  # 命令行：逗号分隔多个源目录
    with pytest.raises(ValueError, match=r"六段里有 1 个键不一致：seeds（源 \[42, 1024, 2026\] → 当前"):  # 单个源目录：种子仍须逐项相同（阶段十口径不变）
        ai.run_indep_ai(redirected(RIDGE, tmp_path / "f", **changes), smoke=True, console=quiet(), reuse_preds=[source_a])
    with pytest.raises(ValueError, match="不在当前配置的 run.seeds 中"):
        ai.run_indep_ai(redirected(RIDGE, tmp_path / "g"), smoke=True, console=quiet(), reuse_preds=[source_a, source_b])
    both = tmp_path / "h" / "outputs" / "smoke_ridge"
    ai.run_indep_ai(redirected(RIDGE, tmp_path / "h", run={"seeds": [*SEEDS3_INT, *EXT_SEEDS]}), smoke=True, console=quiet())
    with pytest.raises(ValueError, match="在多个源目录里都有预测"):
        ai.run_indep_ai(redirected(RIDGE, tmp_path / "i", run={"seeds": [*SEEDS3_INT, *EXT_SEEDS]}), smoke=True, console=quiet(), reuse_preds=[source_a, both])
    third = tmp_path / "j" / "outputs" / "smoke_ridge"
    ai.run_indep_ai(redirected(RIDGE, tmp_path / "j", run={"seeds": list(EXT_SEEDS[:3])}), smoke=True, console=quiet())
    with pytest.raises(ValueError, match=r"种子 \[2042, 3024, 4026\] 的预测不在任何源目录里"):  # 多个源目录取并集后仍缺种子：不做部分复用
        ai.run_indep_ai(redirected(RIDGE, tmp_path / "k", **changes), smoke=True, console=quiet(), reuse_preds=[source_a, third])

def test_flat_windows_come_from_the_command_line_only(smoke_params):
    utc = dt.datetime
    assert ai.parse_flat_windows("2026-08-19/2026-08-22") == ((utc(2026, 8, 19, tzinfo=UTC), utc(2026, 8, 22, tzinfo=UTC)),)
    two = ai.parse_flat_windows("2026-08-19/2026-08-22, 2026-10-08/2026-10-09；2024-03-05~2024-03-06")
    assert [window[0].day for window in two] == [19, 8, 5] and two[1][1] == utc(2026, 10, 9, tzinfo=UTC) and len(two[2]) == 2
    for bad in ("", "   ", "2026-08-22/2026-08-19", "2026-08-19", "abc/def", "2026-13-01/2026-13-02"):
        with pytest.raises(ValueError):
            ai.parse_flat_windows(bad)
    config = load_config(AI_DIR / "p11_ai_a3_rb2_ens_fund.yaml")
    assert not any("flat" in key.lower() or "window_replay" in key.lower() for key in flat_config(config))  # 配置里没有对应的键
    assert "flat" not in ai.snapshot(config, ai.load_params(config)).lower()


@pytest.mark.slow
def test_forced_flat_windows_close_everything_inside_and_change_nothing_before(world):
    preds, dense, pools = T10.fixed_predictions(world), world.dense, world.universe.pools
    rules, window = bt.TradingRules(**T10.ALL_ON), dict(start=T10.OOS_START, end=T10.OOS_END)
    plain = bt.run_backtest(dense, pools, preds, rules, COST, **window)
    same = bt.run_backtest(dense, pools, preds, rules, COST, flat_windows=[], **window)
    assert all(frame_digest(getattr(same, key)) == frame_digest(getattr(plain, key)) for key in ("ledger", "fills", "trace"))  # 缺省为空：原样
    first, last = WINDOW[0]
    lo, hi = dense.hour_index(first), dense.hour_index(last) + 24  # [起日 00:00, 止日次日 00:00)
    flat = bt.run_backtest(dense, pools, preds, rules, COST, flat_windows=[(lo, hi)], **window)
    inside = flat.fills.filter((pl.col("time") >= dense.time_of(lo)) & (pl.col("time") < dense.time_of(hi)))
    assert inside.height > 0 and set(inside["kind"].to_list()) <= {"exit"} and plain.counts["n_fills"] > 20  # 窗口内只有平仓，没有任何开仓 / 反手
    assert frame_digest(cut(flat.ledger, "timestamp", first)) == frame_digest(cut(plain.ledger, "timestamp", first))  # 窗口之前：原样
    assert frame_digest(cut(flat.fills, "time", first)) == frame_digest(cut(plain.fills, "time", first))
    assert frame_digest(cut(flat.trace, "hour_idx", lo)) == frame_digest(cut(plain.trace, "hour_idx", lo))
    assert frame_digest(cut(flat.ledger, "timestamp", first, before=False)) != frame_digest(cut(plain.ledger, "timestamp", first, before=False))
    trace = flat.trace.filter((pl.col("hour_idx") >= lo) & (pl.col("hour_idx") < hi))
    assert trace.height == 3 and bool((trace["gross_after"] == 0.0).all()) and bool((trace["n_orders"] > 0).any())
    assert float(flat.ledger.filter(pl.col("timestamp") == dense.time_of(hi) - HOUR)["gross_notional"][0]) == 0.0  # 窗口最后一小时已全部平掉
    assert float(plain.ledger.filter(pl.col("timestamp") == dense.time_of(hi) - HOUR)["gross_notional"][0]) > 0.0


@pytest.fixture(scope="module")
def ai_world(smoke_params) -> Any:
    """流水线自己的数据世界（:func:`ai.build_world`，合成面板）：带 ``btc_ret`` 与折区间，只读诊断从这里取。"""
    return ai.build_world(smoke_params, smoke=True)


@pytest.mark.slow
def test_read_only_diagnostics_and_the_flat_replay_leave_the_formal_ledger_untouched(ai_world, smoke_params):
    params, base = smoke_params, smoke_params.cost.base_tag
    member = ai.seed_predictions(ai_world, params, 42, con=quiet())
    plain = ai.evaluate_predictions(ai_world, params, member)
    rich = ai.evaluate_predictions(ai_world, params, member, read_only=True, flat_windows=WINDOW)

    def formal(run: dict[str, Any]) -> dict[str, Any]:
        return {tag: {key: value for key, value in level.items() if key != "funding_buckets"} for tag, level in run["levels"].items()}

    assert json_digest(formal(rich)) == json_digest(plain["levels"])  # 只读诊断与附录重放不改任何一档的正式账本
    assert frame_digest(rich["ledger"]) == frame_digest(plain["ledger"]) and frame_digest(rich["fills"]) == frame_digest(plain["fills"])
    assert "funding_buckets" not in plain["levels"][base] and "episodes" not in plain and "flat_window_replay" not in plain
    assert rich["levels"][base]["funding_buckets"]["n_episodes"] == rich["episodes"].height == bt.position_episodes(ai_world.dense, rich["fills"]).height
    assert rich["episodes"].schema == bt.EPISODE_SCHEMA and rich["flat_window_replay"] == {"levels": rich["flat_window_replay"]["levels"]}
    flat = rich["flat_window_replay"]["levels"]
    assert set(flat) == {base, "0.1000%"}
    for level in flat.values():  # 窗口（含止日全天）之内没有开仓 / 反手，也没有残留持仓；日收益序列与正式账本同长
        assert (level["n_opened_inside"], level["max_gross_inside"], level["n_hours_with_gross_inside"]) == (0, 0.0, 0)
        assert level["n_hours_inside"] == 3 * 24 and len(level["daily_returns"]) == len(plain["levels"][base]["daily_returns"])
        assert set(level) == {
            "metrics", "pnl", "monthly_one_way_turnover", "n_fills", "max_mtm_leverage", "n_hours_inside", "max_gross_inside", "n_hours_with_gross_inside",
            "n_opened_inside", "daily_dates", "daily_returns",
        }
    filtered = dataclasses.replace(params, rules=dataclasses.replace(params.rules, funding_filter_24h_cap=TINY))
    blocked = ai.evaluate_predictions(ai_world, filtered, member, read_only=True)
    level = blocked["levels"][base]
    table = level["funding_filter"]["reconciliation"]
    assert level["funding_filter"]["n_blocked_open"] + level["funding_filter"]["n_degraded_reverse"] > 0
    assert blocked["funding_filter_events"].height == table["total"]["n_events"] == blocked["funding_filter_counterfactual"].height > 0
    assert blocked["funding_filter_events"].schema == bt.FILTER_SCHEMA and blocked["funding_filter_counterfactual"].schema == bt.COUNTERFACTUAL_SCHEMA
    for part in ("long", "short", "total"):  # 专项对账：同一份账本内部逐笔加总，各分量之和就是净损益
        row = table[part]
        assert row["n_events"] == row["n_blocked_open"] + row["n_degraded_reverse"]
        assert row["net_pnl"] == pytest.approx(row["price_pnl"] + row["funding_pnl"] - row["fees"] + row["unrealized_end"], abs=1e-15)
    assert table["total"]["n_events"] == table["long"]["n_events"] + table["short"]["n_events"]
    assert all(blocked["levels"][tag]["funding_filter"]["cap"] == TINY for tag in blocked["levels"]) and table["n_months"] == params.n_months
    assert frame_digest(blocked["ledger"]) != frame_digest(plain["ledger"])  # 过滤确实改变了交易

# ======================================================================================
# 5. 全开关冒烟：汇总键、落盘文件与报告
# ======================================================================================
A3_CONFIG = AI_DIR / "p11_ai_a3_rb2_ens_fund.yaml"
A0_CONFIG = AI_DIR / "p11_ai_a0_rb2_ctrl.yaml"
LEVEL_TAGS = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
GROUP_FILES = tuple(  # 每个集成组一份预测、一条账本、一份成交明细、一份持仓段；成员种子自己不落文件
    f"{name}_g{k}.{suffix}" for k in (1, 2, 3) for name, suffix in (("predictions", "parquet"), ("ledger_base", "csv"), ("fills_base", "csv"), ("episodes", "csv"))
)


@pytest.fixture(scope="module")
def a3_smoke(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path, str]:
    """真实 A3 配置（残差标签 + 交易映射 + 资金费过滤 + 3 组集成）的全开关冒烟，带只读诊断与强制空仓附录。"""
    pytest.importorskip("lightgbm")
    root = tmp_path_factory.mktemp("a3")
    summary = ai.run_indep_ai(redirected(A3_CONFIG, root), smoke=True, console=quiet(), read_only=True, flat_windows=WINDOW)
    return summary, root / "outputs" / "smoke_lgbm", rp.summary_markdown(summary)


@pytest.mark.slow
def test_all_switch_smoke_reports_every_phase11_block_and_writes_one_ledger_per_group(a3_smoke):
    summary, out, _ = a3_smoke
    base = summary["cost"]["base_tag"]
    assert sorted(path.name for path in out.iterdir()) == sorted((*GROUP_FILES, "summary.json", "summary.md", "config_snapshot.yaml"))
    assert not (out.parent.parent / "reports").exists()  # 冒烟不写 reports/
    assert summary["smoke"] is True and summary["stage"] == ai.STAGE_P11 == "阶段十一独立 AI 线双路归因"
    assert summary["seeds"] == ["g1", "g2", "g3"] and summary["median_seed"] in summary["seeds"] and list(summary["runs"]) == summary["seeds"]
    assert summary["funding_filter"] == {"cap": CAP, "window_hours": 24, "hold_hours": 24, "fixed_across_cost_levels": True}
    assert summary["read_only_diagnostics"] is True and summary["label_mode"] == "cs_residual" and summary["mapping"] == T10.LOCKED_TRADING
    block = summary["ensemble"]
    assert (block["averaging"], block["n_groups"]) == ("raw_equal_weight", 3) and [group["id"] for group in block["groups"]] == summary["seeds"]
    for k in (1, 2, 3):
        assert list(pl.read_parquet_schema(out / f"predictions_g{k}.parquet")) == list(ai.PREDICTION_COLUMNS)
        assert set(pl.read_csv(out / f"episodes_g{k}.csv").columns) == set(bt.EPISODE_SCHEMA)
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["ensemble"]["n_groups"] == 3 and saved["funding_filter"]["cap"] == CAP and saved["flat_window_replay"]["windows"]
    assert (out / "summary.md").read_text(encoding="utf-8") == rp.summary_markdown(saved)  # 落盘的报告 = 落盘的汇总渲染出来的报告
    for unit, seeds in zip(summary["seeds"], GROUPS, strict=True):
        group, run = block["groups"][summary["seeds"].index(unit)], summary["runs"][unit]
        assert group["seeds"] == list(seeds) and [(member["seed"], member["source"]) for member in group["members"]] == [(seed, None) for seed in seeds]
        assert all(member["n_predictions"] > 0 and member["rank_ic"] is not None for member in group["members"])
        assert run["training"]["folds"] == [] and list(run["training"]["members"]) == [str(seed) for seed in seeds]
        assert all("train_loss" not in fold for folds in run["training"]["members"].values() for fold in folds)  # 树模型没有逐折训练损失
        assert tuple(run["levels"]) == LEVEL_TAGS and set(run["levels"][base]) - set(run["levels"]["0.1000%"]) == {"funding_buckets"}
        for level in run["levels"].values():  # 阈值在全部成本档上相同
            assert (level["funding_filter"]["cap"], level["funding_filter"]["window_hours"]) == (CAP, 24)
        counts = run["levels"][base]["funding_filter"]  # 合成行情上没有任何一条指令越过阈值：过滤未被有效检验
        assert (counts["n_blocked_open"], counts["n_degraded_reverse"], counts["n_missing_would_block"], counts["affected_notional"]) == (0, 0, 0, 0.0)
        assert counts["n_missing_fallback"] > 0 and counts["reconciliation"]["n_months"] == pytest.approx(ai.smoke_params(ai.load_params(load_config(A3_CONFIG))).n_months)
        assert all(part["n_events"] == 0 and part["foregone_notional_monthly"] is None for part in counts["reconciliation"].values() if isinstance(part, dict))
        buckets = run["levels"][base]["funding_buckets"]
        assert (buckets["hours"], buckets["edges"], buckets["labels"]) == (24, [0.0003, 0.0006, 0.0008], list(bt.FUNDING_BUCKET_LABELS))
        assert sum(row["n_episodes"] for row in buckets["buckets"]) == buckets["n_episodes"] > 0
        appendix = summary["flat_window_replay"]["repetitions"][unit]
        assert set(appendix["levels"]) == {base, "0.1000%"}
        for level in appendix["levels"].values():  # 窗口（含止日全天）之内没有开仓，也没有残留持仓
            assert (level["n_opened_inside"], level["max_gross_inside"], level["n_hours_with_gross_inside"]) == (0, 0.0, 0) and level["n_hours_inside"] == 3 * 24
    assert summary["flat_window_replay"]["windows"] == [(first.isoformat(), last.isoformat()) for first, last in WINDOW]
    assert list(summary["flat_window_replay"]["repetitions"]) == summary["seeds"]


@pytest.mark.slow
def test_the_report_renders_the_phase11_sections_and_smoke_skips_the_research_window(a3_smoke):
    summary, out, markdown = a3_smoke
    assert markdown == (out / "summary.md").read_text(encoding="utf-8")
    assert_tables_well_formed(markdown)
    lines = rp.summary_header(summary)
    assert lines[0] == "# p11_ai_a3_rb2_ens_fund — 阶段十一独立 AI 线双路归因样本外报告（B2 LightGBM）"
    bullets = [line for line in lines if line.startswith("- ")]
    assert [line.split("：")[0] for line in bullets] == [
        "- run_id", "- 数据", "- 面板读取", "- 标签口径", "- 资金费过滤", "- 预测集成", "- 只读诊断", "- 模型", "- 成本",
    ]
    assert "负担 ≥ 0.0800% 时" in bullets[4] and "3 组不重叠" in bullets[5] and not any(line.startswith("- 窗口性质") for line in lines)  # 冒烟不标研究窗
    titles = [line[3:] for line in markdown.splitlines() if line.startswith("## ")]
    assert titles[-4:] == [
        "资金费过滤专项对账（历史 24h 方向资金费负担 ≥ 0.0800% 时：空仓新开被拦截、反手只平旧仓；基准成本档；每格：3 集成组中位数 [min, max]；全期触发 0 次：无有效检验）",
        "持仓段按历史 24h 方向资金费负担分桶的归因（只读诊断；基准成本档；每格：3 集成组中位数 [min, max]）",
        "集成组（原始预测等权平均后再做横截面去均值与状态机；每组一条账本）",
        "只读附录：窗口内强制空仓的完整重放（2024-08-16 ~ 2024-08-18；窗口来自诊断命令行，不是规则）",
    ]
    assert "按规格书不得事后下调阈值重跑" in markdown and "历史研究对照窗" not in markdown and "窗口不写在任何配置或策略规则里" in markdown
    rows = [line for line in markdown.splitlines() if line.startswith(("| g1 | 0.", "| g2 | 0.", "| g3 | 0."))]
    assert [row.strip(" |").split(" | ")[:2] for row in rows] == [[f"g{k}", tag] for k in (1, 2, 3) for tag in ("0.08%", "0.10%")]
    assert all(row.rstrip(" |").split(" | ")[-1] == "0.0000" for row in rows)  # 最后一列：窗口内最大持仓名义
    bucket_rows = [line for line in markdown.splitlines() if line.startswith(("| < 3 bps |", "| [3, 6) bps |", "| [6, 8) bps |", "| >= 8 bps |", "| 合计 |"))]
    assert len(bucket_rows) == 5 and all(row.split(" | ")[1].split(" ")[0].isdigit() for row in bucket_rows)  # 四档与合计行都在表里（空档也列）
    for key in ("历史 24h 方向资金费负担过滤（阈值 0.0800%，全部成本档不变）", "原始预测等权集成"):
        assert key in summary["config_line"], key
    formal = ai.load_params(load_config(A3_CONFIG))
    window = {  # 把冒烟汇总标成正式运行：抬头多出「窗口性质」一行，紧跟样本外窗口一行
        "panel_start": formal.data_start.isoformat(), "panel_end": formal.data_end.isoformat(),
        "oos_start": formal.folds.oos_start.isoformat(), "oos_end": formal.folds.oos_end.isoformat(), "n_days": formal.n_days,
        "n_months": 12 * formal.folds.test_months, "n_folds": formal.folds.n_folds, "n_test_windows": 1,
    }
    report = {**summary, "smoke": False, "run_id": "p11_ai_a3_rb2_ens_fund", "window": window}
    lines = rp.summary_header(report)
    where = next(k for k, line in enumerate(lines) if line.startswith("- 面板读取"))
    assert lines[where + 1] == f"- 窗口性质：{rp.RESEARCH_WINDOW_NOTE}" and "历史研究对照窗" in lines[where + 1]
    assert [line.split("：")[0] for line in lines if line.startswith("- ")][3:7] == ["- 窗口性质", "- 标签口径", "- 资金费过滤", "- 预测集成"]
    assert_tables_well_formed(rp.summary_markdown(report)) and "历史研究对照窗" in rp.summary_markdown(report)


@pytest.mark.slow
def test_the_a0_control_arm_smoke_equals_the_phase10_r_b2_run_apart_from_its_label(tmp_path: Path):
    pytest.importorskip("lightgbm")
    out = {
        name: ai.run_indep_ai(redirected(AI_DIR / f"{name}.yaml", tmp_path / name), smoke=True, console=quiet())
        for name in ("p10_ai_r_b2_lgbm", "p11_ai_a0_rb2_ctrl")
    }
    reference, control = out["p10_ai_r_b2_lgbm"], out["p11_ai_a0_rb2_ctrl"]
    assert control["stage"] == ai.STAGE_P11 and reference["stage"] == ai.STAGE_P10  # 开关登记为关的对照臂同样标阶段十一，不冒充阶段十的运行
    assert control["run_name"] == "p11_ai_a0_rb2_ctrl" and not {"funding_filter", "ensemble", "read_only_diagnostics", "flat_window_replay"} & set(control)
    assert control["seeds"] == reference["seeds"] == [42, 1024, 2026] and control["config_line"] == reference["config_line"]
    strip = lambda summary: {key: value for key, value in stable_summary(summary).items() if key not in ("run_name", "stage")}  # noqa: E731
    assert json_digest(strip(control)) == json_digest(strip(reference))  # 同一份样本外预测、同一条账本：A0 就是 R_B2


RN3_CONFIG = AI_DIR / "p11_ai_r_n3_tcn300k.yaml"


@pytest.mark.slow
def test_every_p11_run_is_labelled_phase11_in_its_report_header(tmp_path: Path):
    pytest.importorskip("lightgbm")
    summary = ai.run_indep_ai(redirected(AI_DIR / "p11_ai_rb2_seeds_ext.yaml", tmp_path), smoke=True, console=quiet())
    assert summary["stage"] == ai.STAGE_P11 and summary["seeds"] == list(EXT_SEEDS) and not {"ensemble", "funding_filter"} & set(summary)
    assert f"— {ai.STAGE_P11}样本外报告" in rp.summary_header(summary)[0]  # 没有任何阶段十一开关的配对 / 副产物运行同样标阶段十一


@pytest.mark.slow
def test_the_r_n3_smoke_records_fold_training_losses_and_labels_the_phase(tmp_path: Path):
    pytest.importorskip("torch")
    summary = ai.run_indep_ai(redirected(RN3_CONFIG, tmp_path), smoke=True, console=quiet(), read_only=True)
    assert summary["stage"] == ai.STAGE_P11 and summary["run_name"] == "p11_ai_r_n3_tcn300k" and summary["seeds"] == [42, 1024, 2026]
    assert (summary["model"]["params"]["channels"], summary["model"]["n_params"]) == (96, 298_657) and summary["label_mode"] == "cs_residual"
    assert not {"ensemble", "funding_filter", "flat_window_replay"} & set(summary) and summary["read_only_diagnostics"] is True
    epochs = ai.smoke_params(ai.load_params(load_config(RN3_CONFIG))).model_params.max_epochs
    for run in summary["runs"].values():  # 规格书 3.2.1 的训练遥测：逐折的训练 / 验证损失、最佳 epoch、耗时与显存峰值
        folds = run["training"]["folds"]
        assert [fold["fold"] for fold in folds] == [0, 1] and "members" not in run["training"]
        assert all(fold["train_loss"] > 0.0 and fold["val_loss"] > 0.0 and 1 <= fold["best_epoch"] <= epochs for fold in folds)
        assert all(fold["seconds"] >= 0.0 and fold["peak_gpu_mb"] >= 0.0 for fold in folds) and "funding_buckets" in run["levels"][summary["cost"]["base_tag"]]
        assert all("funding_filter" not in level for level in run["levels"].values())
    assert "TCN 另记最佳轮上的逐折训练损失" in "\n".join(rp.summary_header(summary)) and "历史研究对照窗" not in rp.summary_markdown(summary)

# ======================================================================================
# 6. 纯规则线 P0 审计：OI 事件屏蔽的零开仓断言、逐小时账务恒等式与 CTA / Carry 归因
# ======================================================================================
PILLAR_FLOWS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {  # (进账列, 出账列, 期末浮盈列)，与引擎记账列一一对应
    "cta": (("cta_realized_pnl", "cta_funding_pnl"), ("cta_fees",), "cta_unrealized"),
    "carry": (("carry_realized_pnl", "carry_funding_pnl"), ("carry_fees_spot", "carry_fees_perp"), "carry_unrealized"),
    "oi": (("oi_realized_pnl", "oi_funding_pnl"), ("oi_fees",), "oi_unrealized"),
}
STAMPED = {"timestamp": TS, "entry_time": TS, "exit_time": TS, "signal_time": TS}


def read_stamped(path: Path, **kwargs: Any) -> pl.DataFrame:
    return pl.read_csv(path, schema_overrides=STAMPED, **kwargs)


@pytest.fixture(scope="module")
def audit_smoke(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path, Path]:
    """命令行跑一遍合成行情上的完整审计（5 档成本 + 两次屏蔽重放表 + 归因），明细落在临时目录。"""
    root = tmp_path_factory.mktemp("audit")
    outputs, reports = root / "details", root / "reports"
    assert audit_cli(["--smoke-test", "--root", str(REPO_ROOT), "--outputs-dir", str(outputs), "--out-dir", str(reports)]) == 0
    assert sorted(path.name for path in outputs.glob("t3_asvol_audit.*")) == ["t3_asvol_audit.json", "t3_asvol_audit.md"]
    assert not reports.exists() and not (REPO_ROOT / "outputs" / f"{ap.AUDIT_FOLDER}_smoke").exists()  # 冒烟只写 --outputs-dir，不写 reports/ 与仓库 outputs/
    return json.loads((outputs / "t3_asvol_audit.json").read_text(encoding="utf-8")), outputs, reports


@pytest.mark.slow
def test_masked_replays_open_no_oi_trade_inside_the_masked_windows_and_keep_the_hourly_identity(audit_smoke):
    result, out, _ = audit_smoke
    assert result["smoke"] is True and result["run_id"] == ap.AUDIT_FOLDER and "历史研究对照窗" in result["window"]["label"]
    assert result["config"]["run_id"] == cp.P11_RULE_RUN == "p9_ctrl_t3_acct_svol"
    events = result["events"]["own"]
    base = result["replays"]["own"][0]
    assert events["n_events"] >= max(ap.KS) and len(events["top10"]) == min(events["n_events"], 10)
    assert base["oi_leg"]["n_trades"] == events["n_trades"] and base["oi_leg"]["sum_net_pnl"] == pytest.approx(events["sum_net_pnl"])
    base_entries = set(read_stamped(out / "base_oi_trades.csv")["entry_time"].to_list())
    for table in ("own", "shared_t3"):
        assert [row["k"] for row in result["replays"][table]] == [0, *ap.KS]
        for k, row in enumerate(result["replays"][table]):
            assert row["k"] == k and len(row["masked_events"]) == k and row["n_entries_in_masked_windows"] == 0  # 被屏蔽时段内零开仓
            if k:  # 屏蔽的事件越多，被屏蔽掉的信号柱越多
                assert row["n_signals_blocked"] >= 1 and row["n_signals_blocked"] >= result["replays"][table][k - 1]["n_signals_blocked"]
            assert max(row["account_check"].values()) < 1e-9
            ledger, trades = read_stamped(out / f"{row['name']}_hourly_ledger.csv"), read_stamped(out / f"{row['name']}_oi_trades.csv")
            # 独立复算两条恒等式：逐小时权益 = 现金 + 现货市值 + 永续浮盈；权益 = 初始净值 + 三条支柱各自的累计净损益
            balance = float((ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max())
            pillars = {
                pillar: sum(ledger[column] for column in inflow) - sum(ledger[column] for column in outflow)
                for pillar, (inflow, outflow, _) in PILLAR_FLOWS.items()
            }
            cumulative = [series.cum_sum() + ledger[PILLAR_FLOWS[pillar][2]] for pillar, series in pillars.items()]
            attribution = float((ledger["equity"] - (1.0 + sum(cumulative))).abs().max())
            assert balance < 1e-9 and attribution < 1e-9  # 与审计自己记下的两项误差是同一个数
            assert (balance, attribution) == pytest.approx((row["account_check"]["max_balance_sheet_error"], row["account_check"]["max_attribution_error"]), abs=1e-12)
            total = {pillar: float(series[-1]) for pillar, series in zip(PILLAR_FLOWS, cumulative, strict=True)}  # 各支柱到窗口末的累计净损益
            assert sum(total.values()) == pytest.approx(row["pillars"]["total_pnl"], abs=1e-12) == pytest.approx(float(ledger["equity"][-1]) - 1.0, abs=1e-12)
            assert total == pytest.approx({key: row["pillars"][f"{key}_pnl"] for key in total}, abs=1e-12) and row["nav_end"] == pytest.approx(float(ledger["equity"][-1]))
            # 独立核对零遗漏：OI_Rev 的开仓时刻不落在任何屏蔽窗 [首笔入场, 末笔入场 + 24h) 里；剩下的开仓都是原账本里就有的
            for start, end in row["masked_events"]:
                lo, hi = dt.datetime.fromisoformat(start), dt.datetime.fromisoformat(end) + dt.timedelta(hours=24)
                assert not bool(((trades["entry_time"] >= lo) & (trades["entry_time"] < hi)).any())
            assert set(trades["entry_time"].to_list()) <= base_entries and trades.height == row["oi_leg"]["n_trades"]
            assert row["metrics"]["n_days"] == result["window"]["n_days"] and row["metrics"]["total_return"] == pytest.approx(row["nav_end"] - 1.0)
    # 屏蔽窗口只落在 OI_Rev 腿上：CTA 与 Carry 的逐笔记录在自身窗口的各次重放里笔数不变
    base_legs = {leg: read_stamped(out / f"base_{leg}_trades.csv").height for leg in ("cta", "carry")}
    for row in result["replays"]["own"][1:]:
        assert {leg: read_stamped(out / f"{row['name']}_{leg}_trades.csv").height for leg in base_legs} == base_legs


@pytest.mark.slow
def test_the_audit_report_labels_the_research_window_and_the_borrowed_floor(audit_smoke):
    result, out, _ = audit_smoke
    markdown = (out / "t3_asvol_audit.md").read_text(encoding="utf-8")
    assert_tables_well_formed(markdown)
    assert markdown == ap.audit_markdown(result) and "历史研究对照窗" in markdown and "前向数据验证" in markdown
    assert "借用" in markdown and "不是" in markdown and "预登记判据" in markdown  # 0.85 只是从阶段八借来的研究警戒参考
    research = result["research_reference"]
    assert (research["floor"], research["t3_published_leave_top2_sharpe"]) == (0.85, None)  # 冒烟没有已公布的 T3 重放
    own2 = next(row for row in result["replays"]["own"] if row["k"] == 2)["metrics"]["sharpe"]
    assert research["own_leave_top2_sharpe"] == own2 and research["own_below_floor"] == (own2 < 0.85)
    assert f"{own2:.2f}" in markdown
    assert result["baseline"]["committed_available"] is False and result["baseline"]["affected"] == ["spec_reference"]
    assert result["baseline"]["failed_levels"] == [] and len(result["baseline"]["levels"]) == 5 and not result["baseline"]["spec_reference_all_matched"]
    assert result["events"]["shared_t3"]["source"] == "in_process" and result["events"]["shared_t3"]["published_file"] is None
    for k, same in result["events"]["same_windows"].items():
        own, shared = (next(row for row in result["replays"][table] if row["k"] == int(k)) for table in ("own", "shared_t3"))
        assert same == (own["masked_events"] == shared["masked_events"])  # 同一组窗口（不论先后）的两次重放结果逐项相同
        assert (own["metrics"] == shared["metrics"] and own["nav_end"] == shared["nav_end"]) == (
            sorted(own["masked_events"]) == sorted(shared["masked_events"])
        )  # 屏蔽的是同一组窗口（不论先后）时两次重放逐项相同；窗口不同时结果不同


@pytest.mark.slow
def test_cta_and_carry_attributions_are_hand_counted_from_the_trade_files(audit_smoke):
    result, out, _ = audit_smoke
    cta = read_stamped(out / "base_cta_trades.csv").filter(~pl.col("is_open")).sort("net_pnl", descending=True)
    by_symbol = (
        cta.group_by("symbol").agg(pl.len().alias("n_trades"), pl.col("net_pnl").sum().alias("sum_net_pnl")).sort(["sum_net_pnl", "symbol"], descending=[True, False])
    )
    trade_gross = float(cta["net_pnl"].filter(cta["net_pnl"] > 0.0).sum())  # 逐笔净损益中正部分的合计
    symbol_gross = float(by_symbol["sum_net_pnl"].filter(by_symbol["sum_net_pnl"] > 0.0).sum())  # 各币种净损益中正部分的合计
    block = result["cta"]
    assert (block["n_trades"], block["n_symbols"], block["sum_net_pnl"]) == (cta.height, by_symbol.height, pytest.approx(float(cta["net_pnl"].sum()), abs=1e-12))
    assert (block["gross_profit"], block["gross_profit_trades"]) == pytest.approx((symbol_gross, trade_gross), abs=1e-12)  # 两个毛利不是同一个量
    assert block["gross_loss"] == pytest.approx(float(by_symbol["sum_net_pnl"].filter(by_symbol["sum_net_pnl"] < 0.0).sum()), abs=1e-12)
    top = cta.head(ap.TOP_K)
    assert len(block["top5_trades"]) == min(ap.TOP_K, cta.height) and block["top5_trades_net"] == pytest.approx(float(top["net_pnl"].sum()), abs=1e-12)
    assert [(row["symbol"], row["entry_time"]) for row in block["top5_trades"]] == [(row["symbol"], row["entry_time"].isoformat()) for row in top.iter_rows(named=True)]
    total = block["sum_net_pnl"]
    assert block["top5_trades_share_of_net"] == (pytest.approx(block["top5_trades_net"] / total, rel=1e-12) if total > 0.0 else None)  # 合计不为正记 -
    assert block["top5_trades_share_of_gross_profit"] == (pytest.approx(block["top5_trades_net"] / trade_gross, rel=1e-12) if trade_gross > 0.0 else None)
    top_symbols = by_symbol.head(ap.TOP_K)
    assert block["top5_symbols_net"] == pytest.approx(float(top_symbols["sum_net_pnl"].sum()), abs=1e-12)
    assert [row["symbol"] for row in block["top5_symbols"]] == top_symbols["symbol"].to_list()
    assert [row["sum_net_pnl"] for row in block["top5_symbols"]] == pytest.approx(top_symbols["sum_net_pnl"].to_list(), abs=1e-12)
    assert [row["n_trades"] for row in block["top5_symbols"]] == top_symbols["n_trades"].to_list()
    assert block["top5_symbols_share_of_gross_profit"] == (pytest.approx(block["top5_symbols_net"] / symbol_gross, rel=1e-12) if symbol_gross > 0.0 else None)
    assert block["top5_symbols_share_of_net"] == (pytest.approx(block["top5_symbols_net"] / total, rel=1e-12) if total > 0.0 else None)
    listed = pl.read_csv(out / "cta_symbol_pnl.csv")
    assert listed["sum_net_pnl"].to_list() == pytest.approx(by_symbol["sum_net_pnl"].to_list(), abs=1e-12)  # 落盘的逐币种表与手算一致
    carry = read_stamped(out / "base_carry_trades.csv").filter(~pl.col("is_open")).with_columns(
        (pl.col("spot_pnl") + pl.col("perp_pnl")).alias("basis"),
        sum(pl.col(name) for name in ap.CARRY_FEES).alias("fees"),
        pl.col("entry_time").dt.strftime("%Y-%m").alias("entry_month"),
    )
    attribution = result["carry"]
    assert (attribution["n_trades_closed"], attribution["n_open_end"]) == (carry.height, read_stamped(out / "base_carry_trades.csv").height - carry.height)
    assert [row["entry_month"] for row in attribution["by_entry_month"]] == sorted(carry["entry_month"].unique().to_list())
    for row in attribution["by_entry_month"]:  # 按开仓月份：笔数与四项损益从逐笔记录独立加总
        part = carry.filter(pl.col("entry_month") == row["entry_month"])
        assert (row["n_trades"], row["n_symbols"]) == (part.height, part["perp_symbol"].n_unique())
        assert row["basis_pnl"] == pytest.approx(float(part["basis"].sum()), abs=1e-12) and row["funding_pnl"] == pytest.approx(float(part["funding_pnl"].sum()), abs=1e-12)
        assert row["fees"] == pytest.approx(float(part["fees"].sum()), abs=1e-12)
        assert row["net_pnl"] == pytest.approx(float(part["net_pnl"].sum()), abs=1e-12) == pytest.approx(row["basis_pnl"] + row["funding_pnl"] - row["fees"], abs=1e-12)
    cohorts = attribution["by_entry_cohort"]
    assert [period["label"] for period in cohorts["periods"]] == [label for label, _, _ in ap.CARRY_PERIODS]
    assert sum(period["n_trades"] for period in cohorts["periods"]) + cohorts["rest"]["n_trades"] == carry.height  # 两段对比期与其余月份不重不漏
    assert cohorts["all"]["net_pnl"] == pytest.approx(sum(row["net_pnl"] for row in attribution["by_entry_month"]), abs=1e-12)
    calendar = attribution["by_calendar"]
    assert [row["label"] for row in calendar] == [*(label for label, _, _ in ap.CARRY_PERIODS), "样本外全期"]
    ledger = read_stamped(out / "base_hourly_ledger.csv")
    whole = calendar[-1]  # 按自然期入账的样本外全期 = 小时账本各流量列的合计
    for column, name in ap.CARRY_LEDGER_FLOWS:
        assert whole[name] == pytest.approx(float(ledger[column].sum()), abs=1e-12)
    assert whole["fees"] == pytest.approx(whole["fees_spot"] + whole["fees_perp"], abs=1e-12)
    assert whole["net_pnl"] == pytest.approx(whole["basis_pnl"] + whole["funding_pnl"] - whole["fees"], abs=1e-12)

# ======================================================================================
# 7. 横向对比：伪造入库树（数值是构造的）上的手算断言
# ======================================================================================
P11_IDS = {code: run_id for code, run_id, _, _ in cp.P11_RUNS}
UNITS = ("g1", "g2", "g3")  # 集成运行的重复单元
SINGLES = tuple(str(seed) for seed in SEEDS3_INT)
P11_NUMBERS: dict[str, dict[str, Any]] = {  # 3 个重复的 (基准档净夏普, 0.10% 档净夏普, 盯市名义杠杆最高)；A3 = A1 再提高；R_N3 = R_N2 × 1.08
    "A1": dict(base=(0.76, 0.78, 0.80), stress=(0.56, 0.58, 0.60), lev=(0.85, 0.86, 0.87)),
    "A3": dict(base=(0.86, 0.88, 0.90), stress=(0.64, 0.66, 0.68), lev=(0.85, 0.86, 0.87)),
    "R_N3": {key: tuple(1.08 * value for value in values) for key, values in T10.NUMBERS["R_N2"].items() if key != "beta"},
}
FILTER_BLOCK = {"cap": CAP, "window_hours": 24, "hold_hours": 24, "fixed_across_cost_levels": True}
ENSEMBLE = {
    "averaging": "raw_equal_weight", "n_groups": 3,
    "groups": [
        {"id": f"g{k + 1}", "seeds": list(group), "members": [{"seed": seed, "source": None, "n_predictions": 1096, "rank_ic": 0.02} for seed in group]}
        for k, group in enumerate(GROUPS)
    ],
}
APPENDIX = {"windows": [tuple(day.isoformat() for day in (dt.datetime(2026, 8, 19, tzinfo=UTC), dt.datetime(2026, 8, 22, tzinfo=UTC)))]}


def _buckets() -> dict[str, Any]:
    """A0 一个种子的资金费分桶表（只读诊断 #1；数值是构造的：100 段，资金费合计 -0.01，尾部两档占六成）。"""
    rows = []
    for label, low, high, n, funding in zip(
        bt.FUNDING_BUCKET_LABELS, (None, 0.0003, 0.0006, 0.0008), (0.0003, 0.0006, 0.0008, None), (60, 25, 10, 5), (-0.002, -0.002, -0.003, -0.003), strict=True
    ):
        rows.append(
            {"label": label, "low": low, "high": high, "n_episodes": n, "n_open": n - 1, "avg_holding_hours": 24.0 * n / 10, "price_pnl": 0.02 * n,
             "funding_pnl": funding, "fees": 0.001 * n, "unrealized_end": 0.0, "net_pnl": 0.02 * n + funding - 0.001 * n}
        )
    return {"hours": 24, "edges": [0.0003, 0.0006, 0.0008], "labels": list(bt.FUNDING_BUCKET_LABELS), "n_episodes": 100, "n_missing": 3, "buckets": rows}


def _filter_counts(blocked: int, degraded: int, k: int = 0) -> dict[str, Any]:
    """一个重复单元基准档的资金费过滤计数与专项对账（逐方向的反事实 24h 损益）。"""
    parts = {
        "long": {"n_blocked_open": blocked, "n_degraded_reverse": 0, "n_events": blocked, "affected_notional": 0.1 * blocked, "foregone_notional_monthly": None,
                 "price_pnl": -0.002 * blocked, "unrealized_end": 0.0, "funding_pnl": -0.001 * blocked, "fees": 0.0005 * blocked, "net_pnl": -0.0035 * blocked},
        "short": {"n_blocked_open": 0, "n_degraded_reverse": degraded, "n_events": degraded, "affected_notional": 0.1 * degraded, "foregone_notional_monthly": None,
                  "price_pnl": 0.001 * degraded, "unrealized_end": 0.0, "funding_pnl": 0.0, "fees": 0.0005 * degraded, "net_pnl": 0.0005 * degraded},
    }
    total = {key: parts["long"][key] + parts["short"][key] for key in cp.RECON_KEYS if key != "foregone_notional_monthly"}
    total["foregone_notional_monthly"] = None
    return {
        "cap": CAP, "window_hours": 24, "n_blocked_open": blocked, "n_degraded_reverse": degraded, "n_missing_fallback": 30 + k,
        "n_missing_would_block": k % 2, "affected_notional": 0.1 * (blocked + degraded), "reconciliation": {"n_months": 36.0, **parts, "total": total},
    }


def _p11_write(root: Path, code: str, rng: np.random.Generator, *, units: tuple[str, ...], numbers: dict[str, Any], source: str) -> dict[str, Any]:
    """一场阶段十一运行的入库汇总与配置快照：与阶段十测试的 ``_write_model`` 同一套造数口径（日收益与纯规则共享一段，净夏普恰为
    目标值），重复单元 ``units`` 可以是 3 个种子，也可以是 3 个集成组。返回写下的汇总。"""
    run_id, config = P11_IDS[code], load_config(AI_DIR / f"{P11_IDS[code]}.yaml")
    base = T10.NUMBERS[source]
    runs: dict[str, Any] = {}
    for k, (unit, target, stress_target, leverage) in enumerate(zip(units, numbers["base"], numbers["stress"], numbers["lev"], strict=True)):
        levels = {}
        for tag, factor in T10.FACTORS.items():
            goal = (stress_target if tag == cp.STRESS_TAG else target) * factor
            raw = 1.5 * P9.T3_RETURNS + rng.normal(0.0, 0.004, len(P9.DATES))
            returns = 0.004 * ((raw - raw.mean()) / raw.std(ddof=1) + goal / math.sqrt(365.0))  # 日波动 0.4%，净夏普恰为 goal
            levels[tag] = {
                "metrics": {**P9.METRIC_VALUES, "sharpe": goal, "ann_vol": base["vol"][k], "max_drawdown": base["mdd"][k], "realized_btc_beta": base["beta"]},
                **{group: dict(values) for group, values in P9.GROUPS.items()}, "identity_error": 1e-16,
                "max_mtm_leverage": leverage, "max_target_leverage": min(leverage, 1.0), "max_net_exposure": 0.19,
                "vol_scale": {"n_decisions": 1096, "n_scaled": 0, "min": 1.0, "median": 1.0, "mean": 1.0},
                "daily_dates": list(P9.DATES), "daily_returns": returns.tolist(),
            }
        ensemble = units is UNITS
        folds = [{"fold": fold, "seconds": 100.0 + fold, "peak_gpu_mb": 5700.0, "best_epoch": 2 + fold % 3} for fold in range(12)]
        if code == "R_N3":  # 只读诊断开启时 TCN 的逐折训练诊断另带最佳轮上的训练损失
            for fold in folds:
                fold.update(train_loss=0.0100 - 0.0001 * fold["fold"], val_loss=0.0110 - 0.0001 * fold["fold"])
        runs[unit] = {
            "levels": levels, "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.02 + 0.01 * k}}, "folds": []},
            "training": {"folds": [], "members": {str(seed): folds for seed in GROUPS[k]}} if ensemble else {"folds": folds},
            "phases": {hour: {"metrics": {"sharpe": abs(target) * float(rng.uniform(0.6, 1.4))}} for hour in T10.HOURS},
        }

    def aggregate(tag: str) -> dict[str, Any]:
        blocks = [runs[unit]["levels"][tag] for unit in runs]
        out = {group: {key: P9._agg([block[group][key] for block in blocks]) for key in values} for group, values in P9.GROUPS.items()}
        out["metrics"] = {key: P9._agg([block["metrics"][key] for block in blocks]) for key in blocks[0]["metrics"]}
        out["risk"] = {key: P9._agg([block[key] for block in blocks]) for key in ("max_mtm_leverage", "max_target_leverage", "max_net_exposure")}
        return out

    diagnostics = {key: P9._agg([0.01, 0.02, 0.03]) for key in ("mean_rank_ic", "icir", "ic_t_stat", "rmse")}
    diagnostics.update(mean_rank_ic_residual=P9._agg([0.01, 0.02, 0.03]), rmse_residual=P9._agg([0.10, 0.11, 0.12]))
    sharpes = [runs[unit]["levels"][cp.BASE_TAG]["metrics"]["sharpe"] - 0.05 for unit in units]
    summary: dict[str, Any] = {
        "run_id": run_id, "run_name": run_id, "smoke": False, "created_at": "2026-12-13T00:00:00+00:00", "seeds": list(units), "median_seed": units[1],
        "window": {"oos_start": P9.FORMAL.folds.oos_start.isoformat(), "oos_end": P9.FORMAL.folds.oos_end.isoformat(), "n_days": 1096},
        "cost": {"order": list(T10.LEVELS_5), "base_tag": cp.BASE_TAG}, "phase_order": list(T10.HOURS),
        "model": {"kind": config["model"]["kind"], "label": code, "detail": "fixture", "n_params": 1, "params": config["model"]["params"]},
        "aggregate": {
            "levels": {tag: aggregate(tag) for tag in T10.LEVELS_5},
            "phases": {hour: {"metrics": {"sharpe": P9._agg([runs[unit]["phases"][hour]["metrics"]["sharpe"] for unit in runs])}} for hour in T10.HOURS},
            "diagnostics": diagnostics,
            "yearly": [{"period": period, "n_days": size, "nav": P9._stats(1.1)} for period, size in zip(cp.PERIODS, (31, 366, 365, 334), strict=True)],
        },
        "runs": runs, "stage": ai.STAGE_P11, "mapping": dict(T10.LOCKED_TRADING), "label_mode": "cs_residual",
        "flat_window_replay": {
            "windows": list(APPENDIX["windows"]),
            "repetitions": {unit: {"levels": {tag: _replay_block(sharpe) for tag, sharpe in ((cp.BASE_TAG, sharpes[k]), (cp.STRESS_TAG, sharpes[k] - 0.2))}}
                            for k, unit in enumerate(units)},
        },
    }
    if units is UNITS:
        summary["ensemble"] = copy.deepcopy(ENSEMBLE)
    if code in ("A2", "A3"):
        summary["funding_filter"] = dict(FILTER_BLOCK)
    P9._write_json(root / cp.AI_DIR / run_id / "summary.json", summary)
    return summary


def _replay_block(sharpe: float) -> dict[str, Any]:
    """附录「完整重放」里一个重复单元在一个成本档上的记录（数值是构造的）。"""
    return {
        "metrics": {**P9.METRIC_VALUES, "sharpe": sharpe}, "n_hours_inside": 4 * 24, "max_gross_inside": 0.0, "n_hours_with_gross_inside": 0,
        "n_opened_inside": 0, "n_fills": 900, "max_mtm_leverage": 0.8, "monthly_one_way_turnover": 0.4, "daily_dates": list(P9.DATES),
        "daily_returns": [0.0] * len(P9.DATES),
    }


def _funnel(root: Path, summary: dict[str, Any]) -> None:
    """只读诊断 #2 的本地产物：3 天 × 5 个合约的样本外预测（每个截面 RankIC 恰为 1）与 3 天的逐小时账本，并与入库汇总交叉一致。"""
    scores = [-0.004, -0.002, 0.0, 0.002, 0.004]
    for seed in summary["runs"]:
        stamps = [dt.datetime(2023, 12, 1 + day, tzinfo=UTC) for day in range(3)]
        frame = pl.DataFrame(
            {
                "timestamp": [stamp for stamp in stamps for _ in scores], "symbol": [f"S{k:02d}/USDT:USDT" for _ in stamps for k in range(5)],
                "fold": [11] * 15, "y_true": [value for _ in stamps for value in (-0.03, -0.01, 0.0, 0.01, 0.03)],
                "y_hat": [value for _ in stamps for value in scores], "sigma_day": [0.02] * 15,
            }
        ).with_columns(pl.col("timestamp").cast(TS), pl.col("fold").cast(pl.Int32))
        leverage = summary["runs"][seed]["levels"][cp.BASE_TAG]["max_mtm_leverage"]
        hours = [dt.datetime(2023, 12, 1, tzinfo=UTC) + dt.timedelta(hours=k) for k in range(72)]
        ledger = pl.DataFrame(
            {
                "timestamp": hours, "equity": [1.0] * 72, "gross_notional": [leverage if k == 12 else 0.1 if k % 24 == 23 else 0.2 for k in range(72)],
                "n_long": [2] * 72, "n_short": [1] * 72,
            }
        ).with_columns(pl.col("timestamp").cast(TS))
        folder = root / cp.DETAILS_DIR / summary["run_id"]
        folder.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(folder / f"predictions_seed{seed}.parquet")
        ledger.write_csv(folder / f"ledger_base_seed{seed}.csv")
        summary["runs"][seed]["diagnostics"]["global"].setdefault("rank_ic", {})["mean_rank_ic"] = 1.0
    summary["aggregate"]["diagnostics"]["mean_rank_ic"] = P9._stats(1.0)


def _p11_land(root: Path) -> Path:
    """「阶段十一六场 + 参照 R_B2 + 阶段十四场参照 + 纯规则 T3_ASVOL 都已入库」的临时仓库：在阶段十的伪造入库树（数值是构造的）
    上补阶段十一的六场、配置快照与三类本地产物（只读诊断 #2 的预测与账本、R_N2 的附录重放）。"""
    T10._landed(root)
    rng = np.random.default_rng(11)
    folder = root / cp.AI_DIR

    def read(run_id: str) -> dict[str, Any]:
        return json.loads((folder / run_id / "summary.json").read_text(encoding="utf-8"))

    def write(summary: dict[str, Any]) -> None:
        P9._write_json(folder / summary["run_id"] / "summary.json", summary)

    reference = read(cp.P11_REFERENCE[1])  # 阶段十的造数工具没有逐种子 RankIC：参照 R_B2 补上
    for k, run in enumerate(reference["runs"].values()):
        run["diagnostics"]["global"]["rank_ic"] = {"mean_rank_ic": 0.02 + 0.01 * k}
    write(reference)
    a0 = copy.deepcopy(reference)  # A0 = R_B2 的逐项副本（同一份样本外预测），另带只读诊断 #1 的资金费分桶表
    a0.update(run_id=P11_IDS["A0"], run_name=P11_IDS["A0"], stage=ai.STAGE_P11, read_only_diagnostics=True)
    for seed in a0["runs"]:
        a0["runs"][seed]["levels"][cp.BASE_TAG]["funding_buckets"] = _buckets()
    _funnel(root, a0)
    a0["flat_window_replay"] = {"windows": list(APPENDIX["windows"]), "repetitions": {
        seed: {"levels": {tag: _replay_block(a0["runs"][seed]["levels"][tag]["metrics"]["sharpe"] - 0.05) for tag in (cp.BASE_TAG, cp.STRESS_TAG)}}
        for seed in a0["runs"]
    }}
    a2 = copy.deepcopy(a0)  # A2 = 同一份预测 + 资金费过滤：少付了资金费，但放弃的价格收益更多，净利下降
    a2.update(run_id=P11_IDS["A2"], run_name=P11_IDS["A2"], funding_filter=dict(FILTER_BLOCK))
    a2.pop("read_only_diagnostics")
    for k, seed in enumerate(a2["runs"]):
        level = a2["runs"][seed]["levels"][cp.BASE_TAG]
        forgone, saved = 0.006 + 0.002 * k, 0.004 * k
        level["pnl"] = {"sum_price_pnl": 0.12 - forgone, "sum_funding": -0.01 + saved, "sum_fees": 0.029, "unrealized_end": 0.0, "net": 0.081 - forgone + saved}
        level["funding_filter"] = _filter_counts(4 + k, 1 + k, k)
        level.pop("funding_buckets")
    write(a0)
    write(a2)
    _p11_write(root, "A1", rng, units=UNITS, numbers=P11_NUMBERS["A1"], source="R_B2")
    a3 = _p11_write(root, "A3", rng, units=UNITS, numbers=P11_NUMBERS["A3"], source="R_B2")
    for k, unit in enumerate(UNITS):  # A3 的过滤在 3 个集成组上都有触发（专项对账有内容）
        a3["runs"][unit]["levels"][cp.BASE_TAG]["funding_filter"] = _filter_counts(3, 1, k)
    rn3 = _p11_write(root, "R_N3", rng, units=SINGLES, numbers=P11_NUMBERS["R_N3"], source="R_N2")
    rn2 = read(cp.P11_RUNS[4][1])
    for summary in (rn3, rn2):  # 只读诊断 #2 的三组：A0（上面已写）、R_N2、R_N3 的本地预测与账本
        _funnel(root, summary)
    for summary in (a3, rn3, rn2):
        write(summary)
    appendix = copy.deepcopy(rn2)  # R_N2 的附录「完整重放」：本地只读诊断产物，正式账本与入库汇总逐项相同
    appendix["flat_window_replay"] = {
        "windows": list(APPENDIX["windows"]),
        "repetitions": {
            seed: {"levels": {tag: _replay_block(rn2["runs"][seed]["levels"][tag]["metrics"]["sharpe"] - 0.1) for tag in (cp.BASE_TAG, cp.STRESS_TAG)}}
            for seed in rn2["runs"]
        },
    }
    P9._write_json(root / cp.DETAILS_DIR / cp.P11_RN2_APPENDIX / "summary.json", appendix)
    for run_id in (*P11_IDS.values(), cp.P11_REFERENCE[1]):  # 入库配置快照：开仓 / 反手门槛必须是规格书 3.3 的 ±20 bps
        config = load_config(AI_DIR / f"{run_id}.yaml")
        (folder / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": config}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return root


@pytest.fixture()
def landed_p11(tmp_path: Path) -> Path:
    return _p11_land(tmp_path)

@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_p11_verdicts_and_attributions_sit_on_hand_computed_values(landed_p11: Path):
    report = cp.build_p11_comparison(landed_p11, gate_1="passed", gate_1_note="999 passed")
    data = report["data"]
    codes = [code for code, *_ in cp.P11_RUNS]
    assert data["codes"] == codes and data["gate_1"] == "passed" and data["gate_1_note"] == "999 passed"
    assert data["a0_check"]["max_abs_diff"] == 0.0 and data["a0_check"]["n_cells"] == len(SINGLES) * len(cp.LEVELS) * len(cp.SEED_KEYS)  # A0 是 R_B2 的逐项副本
    assert data["window"]["n_days"] == 1096 and "历史研究对照窗" in data["research_window_note"]
    assert data["thresholds"]["bootstrap"] == {"block_days": 10, "n_boot": 1000, "seed": 42, "confidence": 0.90}
    assert data["thresholds"]["funding_cap"] == CAP and data["thresholds"]["ensemble_groups"] == [list(group) for group in GROUPS]
    assert (data["thresholds"]["entry_thresh"], data["thresholds"]["appendix_window"], data["thresholds"]["active_start"]) == (0.002, ["2026-08-19", "2026-08-22"], "2024-09-01")
    assert (data["thresholds"]["dd_window"], data["thresholds"]["focus_month"]) == (["2024-03-05", "2024-06-16"], "2024-04")
    assert [data["runs"][code]["seeds"] for code in codes] == [list(SINGLES), list(UNITS), list(SINGLES), list(UNITS), list(SINGLES), list(SINGLES)]
    assert data["runs"]["A1"]["ensemble"] == ENSEMBLE and data["runs"]["A0"]["ensemble"] is None and data["runs"]["A3"]["funding_filter_block"] == FILTER_BLOCK
    assert data["runs"]["A0"]["buckets"] == {seed: _buckets() for seed in SINGLES} and data["runs"]["A2"]["buckets"] == {seed: None for seed in SINGLES}
    assert data["runs"]["R_N3"]["train_loss"] == {seed: [0.0100 - 0.0001 * fold for fold in range(12)] for seed in SINGLES}
    assert all(folds and all(value is None for value in folds) for folds in data["runs"]["R_N2"]["train_loss"].values())  # 阶段十的入库运行没有记录训练损失
    assert set(data["runs"]["R_N2"]["train_loss"]) == set(SINGLES)
    assert data["runs"]["A1"]["member_train_loss"] == dict.fromkeys([str(seed) for group in GROUPS for seed in group], [None] * 12)
    baseline = data["baseline"]
    failed = {code: [key for key, ok in item["checks"].items() if not ok] for code, item in baseline["models"].items()}
    assert failed == {  # 逐项手算：R_N3 的盯市杠杆 = R_N2 × 1.08，最差种子 1.512x 超过 1.30x；其余各组七项全达成
        **dict.fromkeys(("A0", "A1", "A2", "A3"), []), "R_N2": ["mtm_leverage_within_ceiling_every_seed"], "R_N3": ["mtm_leverage_within_ceiling_every_seed"],
    }
    assert all(set(item["checks"]) == T10.BASELINE_CHECKS for item in baseline["models"].values())
    assert baseline["passed"] == ["A0", "A1", "A2", "A3"] and baseline["n_passed"] == 4
    conclusions = data["conclusions"]
    assert {code: item["verdict"] for code, item in conclusions.items() if code != "interaction_only"} == {
        "A0": "继续", "A1": "继续", "A2": "停止", "A3": "继续", "R_N2": "证据不足", "R_N3": "证据不足",
    }
    assert conclusions["A2"]["reason"] == "停止该过滤规则：省资金费但净利下降；7 项 AI 有效基线达成 7 / 7"  # 过滤被判停止，先于基线判定
    assert conclusions["A2"]["failed_checks"] == [] and conclusions["A2"]["n_passed"] == 7 and conclusions["interaction_only"] is False
    label = "盯市名义杠杆最高 ≤ 1.30x（每一个重复）"
    assert conclusions["R_N2"]["reason"] == conclusions["R_N3"]["reason"] == "未达成 7 项基线里的：" + label
    assert conclusions["R_N3"]["failed_checks"] == [next(key for key, text in cp.BASELINE_CHECK_LABELS.items() if text == label)]
    assert all(conclusions[code]["analogy"] == (code in ("A1", "A3")) for code in codes) and all(conclusions[code]["phase_mean"] == data["phase_summary"][code]["mean"] for code in codes)
    funding = data["funding"]
    assert (funding["n_triggers"], funding["stop"], funding["n_covered"]) == ((4 + 1) + (5 + 2) + (6 + 3), True, 0)
    assert funding["verdict"] == "停止该过滤规则：省资金费但净利下降" and [row["seed"] for row in funding["seeds"]] == list(SINGLES)
    assert [row["funding_saved"] for row in funding["seeds"]] == pytest.approx([0.0, 0.004, 0.008])  # 少付的资金费
    assert [row["price_forgone"] for row in funding["seeds"]] == pytest.approx([0.006, 0.008, 0.010])  # 放弃的价格收益
    assert [row["net_change"] for row in funding["seeds"]] == pytest.approx([-0.005, -0.003, -0.001])  # 净损益变化 = 少付 − 放弃 − 费用变化
    assert all(row["fees_change"] == pytest.approx(-0.001) and row["covered"] is False for row in funding["seeds"])
    assert {key: value["median"] for key, value in funding["summary"].items()} == pytest.approx({"funding_saved": 0.004, "price_forgone": 0.008, "fees_change": -0.001, "net_change": -0.003})
    recon = data["reconciliation"]
    assert recon["A2"]["tested"] and recon["A3"]["tested"] and "A0" not in recon
    assert recon["A2"]["parts"]["total"]["n_events"] == {"median": 7.0, "min": 5.0, "max": 9.0, "n": 3}
    assert recon["A2"]["parts"]["total"]["net_pnl"]["median"] == pytest.approx(-0.0165)  # 做多 −0.0035 × 5 + 做空 +0.0005 × 2
    assert recon["A2"]["parts"]["long"]["net_pnl"]["median"] == pytest.approx(-0.0175) and recon["A3"]["parts"]["total"]["n_events"] == {"median": 4.0, "min": 4.0, "max": 4.0, "n": 3}
    ensemble = data["ensemble"]
    stress = 0.9  # T10.FACTORS：0.10% 压力档的目标净夏普是 P11_NUMBERS 里的 stress × 0.9
    for label_, tag, single, group in (
        ("base", cp.BASE_TAG, (0.70, 0.75, 0.80), (0.76, 0.78, 0.80)),
        ("stress", cp.STRESS_TAG, tuple(stress * value for value in (0.50, 0.55, 0.60)), tuple(stress * value for value in (0.56, 0.58, 0.60))),
    ):
        row = ensemble["levels"][label_]
        assert row["tag"] == tag and row["spread_single"] == pytest.approx(max(single) - min(single)) and row["spread_ensemble"] == pytest.approx(max(group) - min(group))
        assert row["spread_ratio"] == pytest.approx((max(group) - min(group)) / (max(single) - min(single)))
        assert (row["worst_single"], row["worst_ensemble"], row["median_single"], row["median_ensemble"]) == pytest.approx((min(single), min(group), single[1], group[1]))
        assert row["gain"] == pytest.approx(group[1] - single[1]) and row["dispersion_narrowed"] and row["median_kept"]
        assert row["bootstrap"] == data["pairs"]["A1 − A0"][label_]["bootstrap"]
    assert ensemble["text"] == "A1 在两档上都压低了跨种子离散度，且没有拉低中位净夏普"
    n3 = data["n3"]
    assert n3["text"] == "不保留：配对标准没有全部达成" and n3["passed"] is False and n3["ic_only"] is False
    assert [key for key, ok in n3["checks"].items() if not ok] == ["mtm_leverage_within_ceiling_every_seed"]
    assert n3["n_same_direction"] == {cp.BASE_TAG: 3, cp.STRESS_TAG: 3} and n3["rank_ic_gain"] == 0.0
    assert n3["values"]["gain_base"] == pytest.approx(0.648 - 0.60) and n3["values"]["gain_stress"] == pytest.approx(0.486 - 0.45)  # 压力档同样乘 0.9
    assert n3["values"]["max_mtm_leverage"] == {"median": 1.35, "min": 1.296, "max": 1.512, "n": 3} and n3["values"]["leverage_ceiling"] == 1.30


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_p11_pairs_dispersion_buckets_and_diagnoses_sit_on_hand_computed_values(landed_p11: Path):
    data = cp.build_p11_comparison(landed_p11)["data"]
    assert list(data["pairs"]) == [name for name, _, _ in cp.P11_PAIRS]
    for item in data["pairs"].values():
        for label, tag in (("base", cp.BASE_TAG), ("stress", cp.STRESS_TAG)):
            boot = item[label]["bootstrap"]
            assert item[label]["tag"] == tag and boot["n_days"] == 1096 and item[label]["n_pairs"] == 3
            assert (boot["block_days"], boot["n_boot"], boot["seed"], boot["confidence"], boot["n_series"]) == (10, 1000, 42, 0.90, 6)
            assert item[label]["improved"] == (boot["point"] > 0.0 and boot["excludes_zero"])
            assert item[label]["worsened"] == (boot["point"] < 0.0 and boot["excludes_zero"])
            assert item[label]["gain"] == pytest.approx(item[label]["median_sharpe_left"] - item[label]["median_sharpe_right"])
    pairs = data["pairs"]
    assert (pairs["A1 − A0"]["base"]["gain"], pairs["A1 − A0"]["stress"]["gain"], pairs["A1 − A0"]["base"]["n_left_better"]) == (pytest.approx(0.03), pytest.approx(0.027), 2)
    assert pairs["A2 − A0"]["base"]["gain"] == 0.0 and pairs["A2 − A0"]["base"]["bootstrap"]["point"] == 0.0  # 同一份日收益：差恰为 0
    assert (pairs["A3 − A1"]["base"]["gain"], pairs["A3 − A2"]["stress"]["gain"]) == (pytest.approx(0.10), pytest.approx(0.099))
    assert pairs["R_N3 − R_N2"]["base"]["n_left_better"] == 3 and not any(item[label]["improved"] for item in pairs.values() for label in ("base", "stress"))
    dispersion = data["dispersion"]
    assert dispersion["A0"][cp.BASE_TAG] == {
        "sharpes": {"42": 0.70, "1024": 0.75, "2026": 0.80}, "best": 0.80, "worst": 0.70, "spread": pytest.approx(0.10), "median": 0.75,
        "monthly_one_way_turnover": 0.4,
    }
    assert list(dispersion["A1"][cp.STRESS_TAG]["sharpes"]) == list(UNITS) and set(dispersion) == set(data["codes"])
    for code, item in data["sharpe_ci"].items():
        assert item["n_days"] == 1096 and item["ci_low"] <= item["point"] <= item["ci_high"] and not item["above_zero"] and not item["below_zero"]
        assert item["point"] == pytest.approx(dispersion[code][cp.BASE_TAG]["median"])
    buckets = data["buckets"]
    assert (buckets["labels"], buckets["edges"], buckets["hours"], buckets["n_missing"]["median"]) == (list(bt.FUNDING_BUCKET_LABELS), [0.0003, 0.0006, 0.0008], 24, 3.0)
    assert [row["n_episodes"]["median"] for row in buckets["buckets"]] == [60.0, 25.0, 10.0, 5.0] and buckets["total"]["n_episodes"]["median"] == 100.0
    assert [row["share"]["median"] for row in buckets["buckets"]] == pytest.approx([0.6, 0.25, 0.1, 0.05])
    assert [row["funding_share"]["median"] for row in buckets["buckets"]] == pytest.approx([0.2, 0.2, 0.3, 0.3])  # 尾部两档占六成资金费
    assert buckets["total"]["funding_pnl"]["median"] == pytest.approx(-0.01) and buckets["total"]["avg_holding_hours"]["median"] == pytest.approx(104.4)
    phases = data["phase_summary"]
    assert all(item["n_phases"] == 6 and set(item["medians"]) == set(T10.HOURS) and item["min"] <= item["mean"] <= item["max"] for item in phases.values())
    funnel = data["funnel"]
    assert set(funnel) == set(cp.P11_DIAG_CODES) and all(block is not None for block in funnel.values())
    for code, block in funnel.items():
        assert (block["run_id"], block["decision_hours"], block["entry_thresh"]) == (P11_IDS[code], 24, 0.002) and set(block["seeds"]) == set(SINGLES)
        assert block["n_signals"]["median"] == 15.0 and block["share_above_entry"]["median"] == pytest.approx(0.4)  # 5 个信号里 |y| > 0.002 的 2 个
        assert block["std"]["median"] == pytest.approx(math.sqrt(3 * 0.00004 / 14))  # 3 个截面各 5 个去均值分数合并后的样本标准差
        assert (block["p75"]["median"], block["p90"]["median"], block["p95"]["median"]) == pytest.approx((0.004, 0.004, 0.004))
        assert block["avg_daily_positions"]["median"] == 3.0 and block["avg_daily_gross_leverage"]["median"] == pytest.approx(0.1)
        assert block["max_hourly_mtm_leverage"] == {key: value for key, value in cp._risk(data["runs"][code], cp.BASE_TAG, "max_mtm_leverage").items()}
    active = data["active"]
    assert active["start"] == "2024-09-01" and set(active["runs"]) == {*data["codes"], "R_B2", "M_B2", "M_B3", "M_N2", "R_B3"}
    days = sum(day >= "2024-09-01" for day in P9.DATES)
    assert all((item["n_days"], item["first_day"]) == (days, "2024-09-01") for item in active["runs"].values()) and days == 821
    assert active["latest_tree_first_trade"] == P9.DATES[0] and active["start_matches"] is False  # 构造的日收益从第一天起就不为零
    assert set(active["tree_first_traded_days"]) == {f"{code}:{seed}" for code in cp.P11_TREE_MODELS for seed in SINGLES}
    assert list(active["residual_vs_absolute"]) == [name for name, _, _ in cp.P11_ACTIVE_PAIRS]
    assert active["residual_vs_absolute"]["B2"]["full_base"]["gain"] == pytest.approx(0.75 - 0.65)  # R_B2 对 M_B2（阶段十构造值的中位数之差）

# ======================================================================================
# 8. 横向对比：互补性与只读附录的手算、缺本地明细时的记 -、拒绝路径、命令行与入库复现
# ======================================================================================
def _rule_series(root: Path) -> tuple[list[str], np.ndarray]:
    run = dict((run.code, run) for run in cp.RULE_RUNS)[cp.P11_RULE_ANCHOR]
    rule = cp.load_rule_run(run, root)
    return rule["daily"]["dates"], np.asarray(cp._daily_returns(rule["daily"]["nav"]).tolist())


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_p11_appendix_and_complementarity_sit_on_hand_computed_values(landed_p11: Path):
    data = cp.build_p11_comparison(landed_p11)["data"]
    first, last = cp.P11_APPENDIX_WINDOW
    inside = np.asarray([first <= day <= last for day in P9.DATES])
    assert inside.sum() == 4
    appendix = data["appendix"]
    assert appendix["window"] == [first, last]
    assert appendix["replay_source"] == {code: (f"outputs/{cp.P11_RN2_APPENDIX}/summary.json" if code == "R_N2" else "summary.json") for code in data["codes"]}
    for code in data["codes"]:  # 表 1「删日重算」：只是把窗口内的日子从各重复的日收益里删掉后重算
        model = cp.load_p11_run(code, P11_IDS[code], landed_p11)
        dropped = appendix["dropped"][code]
        assert dropped["n_days"] == {"median": 4.0, "min": 4.0, "max": 4.0, "n": 3} and set(dropped["seeds"]) == set(model["seeds"])
        assert dropped["full"]["sharpe"]["median"] == pytest.approx(data["dispersion"][code][cp.BASE_TAG]["median"])
        for unit, row in dropped["seeds"].items():
            returns = np.asarray(model["daily"][unit][1])
            assert row["n_days"] == 4 and row["window_return"] == pytest.approx(float(np.prod(1.0 + returns[inside]) - 1.0))
            assert row["full"]["sharpe"] == pytest.approx(float(bt.sharpe_of(returns)))
            assert row["dropped"]["sharpe"] == pytest.approx(float(bt.sharpe_of(returns[~inside])))
        replay = appendix["replay"][code]  # 表 2「完整重放」：取自各场的附录重放（R_N2 取本地只读诊断产物）
        assert replay["sharpe"]["median"] == pytest.approx(data["dispersion"][code][cp.BASE_TAG]["median"] - (0.1 if code == "R_N2" else 0.05))
        assert set(replay["seeds"]) == set(model["seeds"])
        assert all((level["n_opened_inside"], level["max_gross_inside"], level["n_hours_inside"]) == (0, 0.0, 96) for level in replay["seeds"].values())
    comp = data["complementarity"]
    anchor, dates, rule = cp.P11_RULE_ANCHOR, *_rule_series(landed_p11)
    april = np.asarray([day[:7] == cp.P11_FOCUS_MONTH for day in dates])
    drawdown = np.asarray([cp.P11_DD_WINDOW[0] <= day <= cp.P11_DD_WINDOW[1] for day in dates])
    assert comp["n_days"] == 1096 and comp["units"] == {"A0": "seed", "A1": "ensemble", "A2": "seed", "A3": "ensemble", "R_N2": "seed", "R_N3": "seed"}
    assert comp["source"].replace("\\", "/").endswith("outputs/p9_ctrl_t3_acct_svol/daily_nav.csv")
    assert april.sum() == 30 and drawdown.sum() == 104 and bool((rule < 0.0).any()) and not (rule[~april] < 0.0).any()  # 只有 2024-04 的 30 天在亏
    whole = comp["rule"]
    assert whole["correlation"] is None and whole["n_rule_losing_days"] == 30 and whole["dd_window_n_days"] == 104
    assert whole["focus_month_return"] == pytest.approx(float(np.prod(1.0 + rule[april]) - 1.0)) == pytest.approx(0.9965**24.0 - 1.0)
    assert whole["dd_window_return"] == pytest.approx(float(np.prod(1.0 + rule[drawdown]) - 1.0)) and whole["dd_window_return"] < 0.0
    for code in data["codes"]:
        model = cp.load_p11_run(code, P11_IDS[code], landed_p11)
        assert set(comp["seeds"][code]) == set(model["seeds"]) == (set(UNITS) if model["ensemble"] else set(SINGLES))
        for unit, row in comp["seeds"][code].items():
            aligned = cp.align_series({code: model["daily"][unit], anchor: (dates, rule.tolist())})[1][code]
            values = np.asarray(aligned)
            assert 0.0 < row["correlation"] < 1.0 and row["correlation"] == pytest.approx(float(np.corrcoef(values, rule)[0, 1]))
            assert row["rule_losing_mean_return"] == pytest.approx(float(values[rule < 0.0].mean())) and row["n_rule_losing_days"] == 30
            assert row["focus_month_return"] == pytest.approx(float(np.prod(1.0 + values[april]) - 1.0)) and row["focus_month_return"] < 0.0  # 与规则同亏
            assert row["dd_window_return"] == pytest.approx(float(np.prod(1.0 + values[drawdown]) - 1.0)) and row["dd_window_n_days"] == 104
        assert comp["groups"][code]["correlation"] == cp._seed_stats(row["correlation"] for row in comp["seeds"][code].values())
    passed = data["baseline"]["passed"]
    assert [item["code"] for item in comp["blend"]] == passed  # 只对通过有效基线的组给出拼合诊断
    series = {code: cp.load_p11_run(code, P11_IDS[code], landed_p11)["daily"][data["runs"][code]["median_seed"]] for code in passed}
    days, aligned = cp.align_series({**series, anchor: (dates, rule.tolist())})
    for item in comp["blend"]:
        blended = cp.equal_vol_blend(aligned[item["code"]], aligned[anchor])
        weights = blended["weight_ai"]
        assert item["seed"] == data["runs"][item["code"]]["median_seed"] and (item["lookback"], item["min_days"]) == (20, 15)
        assert item["blend"] == cp._nav_metrics(blended["returns"], days) and item["ai"] == cp._nav_metrics(aligned[item["code"]], days)
        assert (item["weight_ai_mean"], item["weight_ai_min"], item["weight_ai_max"]) == (float(weights.mean()), float(weights.min()), float(weights.max()))
        assert 0.0 < item["weight_ai_min"] <= item["weight_ai_mean"] <= item["weight_ai_max"] <= 0.5


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_the_p11_report_is_labelled_well_formed_and_names_no_historical_date_as_a_rule(landed_p11: Path):
    report = cp.build_p11_comparison(landed_p11, gate_1="passed", gate_1_note="999 passed")
    markdown = report["markdown"]
    assert_tables_well_formed(markdown)
    lines = markdown.splitlines()
    assert lines[0] == "# 阶段十一 · 独立 AI 线双路归因：R_B2 预测集成 × 资金费过滤 2×2、R_N3 配对与只读诊断"
    assert lines[2].startswith("- 窗口性质：历史研究对照窗") and "前向数据验证，不构成验收" in lines[2]  # 抬头：历史研究对照窗 + 需前向验证
    assert "「历史研究对照窗（2023-12-01 ~ 2026-11-30 UTC）」" in lines[3] and lines[5] == "- Gate 1（工程与因果硬门槛）：通过（passed；999 passed）"
    assert lines[9].endswith("逐组结论：`A0` 继续、`A1` 继续、`A2` 停止、`A3` 继续、`R_N2` 证据不足、`R_N3` 证据不足。")
    titles = [line[3:] for line in lines if line.startswith("## ")]
    for start in (  # 任务书要求的各节都在
        "AI 有效基线 7 项", "逐组结论：继续 / 证据不足 / 停止", "配对检验：五组对照", "预测集成归因：A1 − A0", "资金费过滤归因：A2 − A0",
        "只读诊断 #1：A0 持仓段按历史 24h 方向资金费负担分桶", "R_N3 对 R_N2：同条件配对", "训练成本：R_N2 对 R_N3", "训练遥测",
        "只读诊断 #2：预测幅值分布", "冲击依赖：shock_days 统计", "只读附录 · 表 1「删日重算」：2026-08-19 ~ 2026-08-22",
        "只读附录 · 表 2「完整重放」：2026-08-19 ~ 2026-08-22", "实际可比活跃期只读诊断：2024-09-01", "与 T3_ASVOL 的互补性",
        "三个问题分开回答", "50/50 事前等波动拼合诊断", "口径说明",
    ):
        assert any(title.startswith(start) for title in titles), start
    assert "| `A2` | **停止** | 停止该过滤规则：省资金费但净利下降；7 项 AI 有效基线达成 7 / 7 |" in markdown
    assert "最大偏差 0）" in markdown and "先于基线判定" in markdown and "不构成验收" in markdown
    assert "0.0e+00" not in markdown and not re.search(r"(?<![\d.])-0\.00(?![\d])", markdown) and "nan" not in markdown.lower()  # 没有负零格
    failed = cp.build_p11_comparison(landed_p11, gate_1="failed", gate_1_note="1 failed")
    assert failed["data"]["gate_1"] == "failed" and "未通过" in failed["markdown"] and "-1.00%" in failed["markdown"]
    assert_tables_well_formed(failed["markdown"])
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_p11_comparison(landed_p11, gate_1="maybe")
    # 红线：规格书点名的历史日期（附录窗口、共同活跃期起点、规则最大回撤期）只出现在只读的横向对比模块，以及解析诊断命令行参数的
    # 那一个函数的说明文字里；任何引擎、任何配置都不得出现（严禁把历史日期写成过滤条件）
    def owners(path: Path, day: str) -> set[str]:
        found: set[str] = set()

        def visit(node: ast.AST, owner: str) -> None:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                owner = f"{owner}.{node.name}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and day in node.value:
                found.add(owner)
            for child in ast.iter_child_nodes(node):
                visit(child, owner)

        visit(ast.parse(path.read_text(encoding="utf-8")), path.name)
        return found

    for day in ("2026-08-19", "2026-08-22", "2024-03-05", "2024-06-16", "2024-09-01"):
        assert not [path for path in (REPO_ROOT / "configs").rglob("*.yaml") if day in path.read_text(encoding="utf-8")], day
        for path in sorted((REPO_ROOT / "src").rglob("*.py")):
            if path.name not in ("compare_p9.py", "pipeline.py"):
                assert not owners(path, day), (day, path)
        assert owners(REPO_ROOT / "src" / "indep_ai" / "pipeline.py", day) <= ({"pipeline.py.parse_flat_windows"} if day.startswith("2026-08") else set()), day

# ======================================================================================
# 9. 缺本地明细、拒绝路径、命令行
# ======================================================================================
VERDICT_KEYS = ("baseline", "pairs", "ensemble", "funding", "n3", "conclusions", "sharpe_ci", "dispersion", "buckets", "active", "reconciliation", "phase_summary")


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_without_local_details_the_report_dashes_them_and_keeps_every_verdict(tmp_path: Path):
    root = _p11_land(tmp_path)
    full = cp.build_p11_comparison(root)["data"]
    (root / cp.DETAILS_DIR / cp.P11_RULE_RUN / "daily_nav.csv").unlink()  # 缺 T3_ASVOL 的本地逐日净值
    shutil.rmtree(root / cp.DETAILS_DIR / cp.P11_RN2_APPENDIX)  # 缺 R_N2 的附录重放产物
    for code in cp.P11_DIAG_CODES:  # 缺只读诊断 #2 的本地预测与账本
        shutil.rmtree(root / cp.DETAILS_DIR / P11_IDS[code])
    thin = cp.build_p11_comparison(root, gate_1="failed", gate_1_note="1 failed")
    data = thin["data"]
    assert data["complementarity"] == {"source": None, "rule": None, "seeds": None, "groups": None, "blend": [], "units": None}
    assert data["funnel"] == dict.fromkeys(cp.P11_DIAG_CODES)  # 只读诊断 #2 的三组都没有本地产物
    assert data["appendix"]["replay"] == {**full["appendix"]["replay"], "R_N2": None} and data["appendix"]["replay_source"] == {**full["appendix"]["replay_source"], "R_N2": None}
    for key in VERDICT_KEYS:  # 裁决与各项统计只读入库汇总，不依赖任何本地明细
        assert data[key] == full[key], key
    assert data["appendix"]["dropped"] == full["appendix"]["dropped"]  # 表 1「删日重算」只用入库的日收益
    assert data["gate_1"] == "failed" and "未通过" in thin["markdown"] and "缺少 T3_ASVOL 的本地逐日净值" in thin["markdown"]
    assert_tables_well_formed(thin["markdown"])


def _edit(root: Path, run_id: str, mutate: Any) -> None:
    path = root / cp.AI_DIR / run_id / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    mutate(summary)
    P9._write_json(path, summary)


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_p11_comparison_refuses_runs_that_do_not_match_the_registration(tmp_path: Path):
    base = _p11_land(tmp_path / "base")  # 一棵完整的树：逐例复制后再破坏，各例互不影响

    def broken(name: str, run_id: str, mutate: Any) -> Path:
        root = Path(shutil.copytree(base, tmp_path / name))
        _edit(root, run_id, mutate)
        return root

    cases: list[tuple[str, str, Any, str]] = [  # (目录名, run_id, 破坏方式, 报错里必须出现的字样)
        ("a0", P11_IDS["A0"], lambda s: s["runs"]["42"]["levels"][cp.BASE_TAG]["metrics"].update(worst_month=-0.06), "A0 与已入库的 R_B2 对不上"),
        ("mapping", P11_IDS["A2"], lambda s: s["mapping"].update(signal_mode="raw"), "交易映射开关不一致"),
        ("groups", P11_IDS["A1"], lambda s: s["ensemble"]["groups"][0].update(seeds=list(SEEDS3_INT)), "集成分组与规格书 2.2.1 锁定的三组不符"),
        ("cap", P11_IDS["A3"], lambda s: s["funding_filter"].update(cap=0.0005), "不是锁定的 0.0008"),
        ("switch", P11_IDS["A0"], lambda s: s.update(funding_filter=dict(FILTER_BLOCK)), "A0 的开关与 2×2 登记不符"),
        ("n3ens", P11_IDS["R_N3"], lambda s: s.update(ensemble=copy.deepcopy(ENSEMBLE)), "R_N3 应关闭预测集成与资金费过滤"),
        ("params", P11_IDS["A1"], lambda s: s["model"]["params"].update(learning_rate=0.05), "A1 与 R_B2 的模型配置不同"),
        ("channels", P11_IDS["R_N3"], lambda s: s["model"]["params"].update(channels=64), "不止改了 model.params.channels"),
        ("seeds", P11_IDS["A2"], lambda s: (s["runs"].__setitem__("7", s["runs"].pop("2026")), s.update(seeds=["42", "1024", "7"])), "的种子不相同"),
        ("window", P11_IDS["R_N3"], lambda s: s["window"].update(n_days=1095), "样本外窗口不一致"),
    ]
    for name, run_id, mutate, message in cases:
        with pytest.raises(ValueError, match=message):
            cp.build_p11_comparison(broken(name, run_id, mutate))
    root = Path(shutil.copytree(base, tmp_path / "thresh"))
    config = load_config(AI_DIR / f"{P11_IDS['A3']}.yaml")
    config["trading"]["entry_thresh"] = 0.0015  # 入库配置快照里的开仓 / 反手门槛不是规格书 3.3 的 ±20 bps
    (root / cp.AI_DIR / P11_IDS["A3"] / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": config}), encoding="utf-8")
    with pytest.raises(ValueError, match="不是规格书 3.3 的"):
        cp.build_p11_comparison(root)


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_p11_cross_checks_refuse_tampered_local_details(tmp_path: Path):
    def appendix(root: Path, name: str, mutate: Any) -> Path:
        path = root / cp.DETAILS_DIR / cp.P11_RN2_APPENDIX / "summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        mutate(payload["flat_window_replay"] if name != "ledger" else payload)
        P9._write_json(path, payload)
        return root

    ledger = _p11_land(tmp_path / "ledger")
    path = ledger / cp.DETAILS_DIR / P11_IDS["A0"] / "ledger_base_seed42.csv"
    frame = pl.read_csv(path, schema_overrides={"timestamp": TS})
    frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 12).then(0.5).otherwise(pl.col("gross_notional")).alias("gross_notional")
    ).write_csv(path)
    with pytest.raises(ValueError, match="复算的最大盯市杠杆与入库汇总对不上"):
        cp.build_p11_comparison(ledger)
    predictions = _p11_land(tmp_path / "predictions")
    path = predictions / cp.DETAILS_DIR / P11_IDS["R_N3"] / "predictions_seed1024.parquet"
    pl.read_parquet(path).with_columns(pl.col("y_hat").reverse()).write_parquet(path)  # 把一个种子的预测整体倒序：RankIC 由 1 变成 -1
    with pytest.raises(ValueError, match="重算的 RankIC"):
        cp.build_p11_comparison(predictions)
    with pytest.raises(ValueError, match="正式账本与入库的 R_N2 对不上"):
        cp.build_p11_comparison(appendix(_p11_land(tmp_path / "mismatch"), "ledger", lambda p: p["runs"]["42"]["levels"][cp.BASE_TAG]["metrics"].update(sharpe=0.99)))
    with pytest.raises(ValueError, match="不是规格书点名的"):
        cp.build_p11_comparison(
            appendix(_p11_land(tmp_path / "window"), "window", lambda b: b.update(windows=[("2026-08-20T00:00:00+00:00", "2026-08-22T00:00:00+00:00")]))
        )
    with pytest.raises(ValueError, match="没有覆盖它的全部重复单元"):
        cp.build_p11_comparison(appendix(_p11_land(tmp_path / "units"), "units", lambda b: b["repetitions"].pop("2026")))


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_compare_cli_writes_both_files_and_prints_the_verdicts(landed_p11: Path, capsys: pytest.CaptureFixture[str]):
    assert compare_cli(["--root", str(landed_p11), "--gate-1", "passed", "--gate-1-note", "999 passed"]) == 0
    folder = landed_p11 / cp.P11_OUT_DIR
    assert folder.as_posix().endswith("reports/indep_ai/phase11_dual_audit") and sorted(path.name for path in folder.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 二次返工 V2-P1-3：配对发布的版本指针
    saved = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert saved["gate_1"] == "passed" and saved["gate_1_note"] == "999 passed" and saved["codes"] == [code for code, *_ in cp.P11_RUNS]
    assert saved["research_window_note"] == rp.RESEARCH_WINDOW_NOTE and "历史研究对照窗" in saved["research_window_note"]
    assert "daily" not in saved["runs"]["A0"] and "series" not in saved["runs"]["A0"] and "daily" not in saved["reference"]  # 大块明细不入库
    assert all("daily_returns" not in level for block in saved["runs"]["A1"]["appendix"]["repetitions"].values() for level in block.values())
    out = capsys.readouterr().out
    assert "A2 资金费过滤：停止该过滤规则：省资金费但净利下降" in out and "逐组结论：A0 继续、A1 继续、A2 停止、A3 继续、R_N2 证据不足、R_N3 证据不足" in out
    with pytest.raises(SystemExit):  # argparse 的选项校验：Gate 1 的结论只能如实取三态之一
        compare_cli(["--root", str(landed_p11), "--gate-1", "maybe"])

# ======================================================================================
# 10. 入库后的逐字节复现（报告只是已入库 JSON 的一种呈现：不重跑、不重训，只用当前代码重新渲染）
# ======================================================================================
def p11_comparison_ready() -> bool:
    """阶段十一六场与参照 R_B2 的汇总、对比报告都已入库，且本地还有 T3_ASVOL 的逐日净值与只读诊断 #2 的本地预测（都不入库）。"""
    return (REPO_ROOT / cp.P11_OUT_DIR / "comparison.json").exists() and (REPO_ROOT / cp.P11_OUT_DIR / "comparison.md").exists() and (
        REPO_ROOT / cp.DETAILS_DIR / cp.P11_RULE_RUN / "daily_nav.csv"
    ).exists() and all(
        (REPO_ROOT / path).exists()
        for path in (
            *(f"{cp.AI_DIR}/{run_id}/summary.md" for _, run_id, _, _ in cp.P11_RUNS),
            *(f"{cp.DETAILS_DIR}/{run_id}/predictions_seed42.parquet" for code, run_id, _, _ in cp.P11_RUNS if code in cp.P11_DIAG_CODES),
        )
    )


@pytest.mark.skipif(not p11_comparison_ready(), reason="阶段十一的对比报告尚未生成，或本地没有只读诊断要用的明细")
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_committed_phase11_summaries_and_comparison_regenerate_byte_for_byte():
    for _code, run_id, inputs, funding in cp.P11_RUNS:
        folder = REPO_ROOT / cp.AI_DIR / run_id
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        config = load_config(AI_DIR / f"{run_id}.yaml")
        committed = (folder / "summary.md").read_text(encoding="utf-8")
        reference = _code == "R_N2"  # R_N2 是阶段十的入库运行，原样充当配对的参照：不是阶段十一的运行，入库汇总里也没有只读附录
        assert summary["run_id"] == run_id and summary["smoke"] is False and summary["stage"] == (ai.STAGE_P10 if reference else ai.STAGE_P11)
        assert "历史研究对照窗" in "\n".join(committed.splitlines()[:12])  # 正式报告的抬头注明 P0-05
        assert_tables_well_formed(committed)
        assert committed == rp.summary_markdown(summary)
        assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == T10.normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert ((summary.get("funding_filter") or {}).get("cap") is not None) == (funding != "关")  # 登记为开的运行才带资金费过滤块
        assert bool(summary.get("ensemble")) == (inputs.startswith("3 组")) and bool(summary.get("flat_window_replay")) == (not reference)  # 阶段十一的五场都带只读附录
        assert (REPO_ROOT / cp.DETAILS_DIR / run_id / "config_snapshot.yaml").exists()  # 本地明细目录还在（预测与账本不入库）
    local = json.loads((REPO_ROOT / cp.DETAILS_DIR / cp.P11_RN2_APPENDIX / "summary.json").read_text(encoding="utf-8"))  # R_N2 的附录重放在本地的只读产物里
    assert local["stage"] == ai.STAGE_P10 and not (REPO_ROOT / cp.AI_DIR / cp.P11_RN2_APPENDIX).exists()  # 不入库
    assert [(window[0][:10], window[1][:10]) for window in local["flat_window_replay"]["windows"]] == [cp.P11_APPENDIX_WINDOW]
    saved = json.loads((REPO_ROOT / cp.P11_OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    report = cp.build_p11_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])  # Gate 1 的状态与备注以入库的为准
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    lines = report["markdown"].splitlines()
    assert_tables_well_formed(report["markdown"])
    committed = (REPO_ROOT / cp.P11_OUT_DIR / "comparison.md").read_text(encoding="utf-8").splitlines()
    assert committed[:3] == lines[:3] and committed[2].startswith("- 窗口性质：历史研究对照窗")  # 标题、空行、窗口性质
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    regenerated = json.loads(json.dumps(rp.jsonable(report["data"]), ensure_ascii=False))
    assert {key: value for key, value in regenerated.items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}

# ======================================================================================
# 6b. 只在正式模式执行的读取与报告分支（用已入库的阶段八窗口与「正式化」的冒烟结果覆盖）
# ======================================================================================
@needs_dev_window_reports("reports/portfolio/phase8_p0_audit")
def test_published_t3_windows_come_from_the_landed_phase8_audit_and_match_the_local_t3_ledger(tmp_path: Path):
    """历史档 · 读已入库的阶段八 P0 审计（T3_ASVOL 的 OI 事件窗口；该目录没有配置快照、无法核验登记窗口 → 按 ``needs_dev_window_reports``
    的元数据核验 skip、不读取——第三轮独立验收 §4；适用的检出上须先给它补一份登记数据窗口的配置快照）。"""
    assert ap.P0_AUDIT_JSON.as_posix() == "reports/portfolio/phase8_p0_audit/p0_audit.json" and (REPO_ROOT / ap.P0_AUDIT_JSON).is_file()
    shared = ap.published_t3_windows(REPO_ROOT)
    assert shared["source"] == "published" and shared["published_file"] == ap.P0_AUDIT_JSON.as_posix()
    assert set(shared["windows"]) == set(ap.KS) and set(shared["published"]) == {0, *ap.KS}
    assert set(shared["events"]) == {"n_trades", "n_events", "sum_net_pnl", "top_share"} and shared["events"]["n_events"] >= max(ap.KS)
    assert all(start.utcoffset() is not None and start <= end for windows in shared["windows"].values() for start, end in windows)
    assert [len(shared["windows"][k]) for k in ap.KS] == [1, 2, 3] and shared["windows"][3][:2] == shared["windows"][2]  # 前 k 大事件逐个累加
    assert shared["windows"][2][:1] == shared["windows"][1] and all(isinstance(shared["published"][k]["sharpe"], float) for k in (0, *ap.KS))
    local = REPO_ROOT / "outputs" / ap.T3.run_id / "oi_trades.csv"
    assert shared["cross_check"] == ({"file": f"outputs/{ap.T3.run_id}/oi_trades.csv", "matched": True} if local.exists() else None)
    if local.exists():  # 本地有 T3 的逐笔记录（不入库）：把已公布的窗口改掉一格，交叉核对就必须拦下
        root = tmp_path / "tampered"
        payload = json.loads((REPO_ROOT / ap.P0_AUDIT_JSON).read_text(encoding="utf-8"))
        next(row for row in payload["p0_02"]["t3"]["replays"] if row["k"] == 2)["masked_events"][0][0] = "2030-01-01T00:00:00+00:00"
        (root / ap.P0_AUDIT_JSON).parent.mkdir(parents=True)
        (root / ap.P0_AUDIT_JSON).write_text(json.dumps(payload), encoding="utf-8")
        assert ap.published_t3_windows(root)["cross_check"] is None  # 没有本地账本时不做交叉核对
        (root / "outputs" / ap.T3.run_id).mkdir(parents=True)
        shutil.copy(local, root / "outputs" / ap.T3.run_id / "oi_trades.csv")
        with pytest.raises(RuntimeError, match="重新归组的结果不一致"):
            ap.published_t3_windows(root)


@pytest.mark.slow
@needs_dev_window_reports("reports/portfolio/phase8_p0_audit")
def test_the_formal_only_report_branches_render(audit_smoke):
    """历史档 · 正式分支的渲染拿已入库的阶段八窗口（reports/portfolio/phase8_p0_audit，没有配置快照、无法核验登记窗口）当输入：按
    ``needs_dev_window_reports`` 的元数据核验 skip、不读取（第三轮独立验收 §4）；要让它重新可运行，须先给该目录补一份登记数据窗口的配置快照。"""
    result, _, _ = audit_smoke
    published = ap.published_t3_windows(REPO_ROOT)
    formal = copy.deepcopy(result)  # 把冒烟结果标成正式：有入库汇总、本地明细与阶段八已公布窗口可比
    formal["smoke"] = False
    formal["baseline"].update(committed_available=True, max_abs_diff=1e-13, failed_levels=[], spec_reference_all_matched=True, affected=[])
    for row in formal["baseline"]["levels"]:
        row["committed_n_trades"], row["committed_diff"] = dict(row["n_trades"]), {"max_abs_diff": 1e-13, "failed": []}
    for item in formal["baseline"]["spec_reference"]:
        item["matched"] = True
    formal["baseline"]["local"] = {
        "ledger": {"file": "hourly_ledger.csv", "n_rows": 3312, "max_abs_equity_diff": 0.0, "matched": True},
        "oi_windows": {"file": "oi_trades.csv", "matched": True},
    }
    formal["events"]["shared_t3"] = {key: published[key] for key in ("source", "published_file", "cross_check", "events")}
    for row in formal["replays"]["shared_t3"]:
        row["t3_published"] = published["published"][row["k"]]
    formal["research_reference"]["t3_published_leave_top2_sharpe"] = published["published"][2]["sharpe"]
    markdown = ap.audit_markdown(formal)
    assert_tables_well_formed(markdown)
    assert "合成行情" not in markdown and "与入库汇总逐项一致（最大偏差 1.00e-13），规格书「应约」参考值全部对上" in markdown
    tail = sum(line.rstrip().endswith("一致 |") for line in markdown.splitlines())  # 5 档成本逐档一致 + 交叉核对表各行一致
    assert tail == len(formal["baseline"]["levels"]) + (3 if published["cross_check"] is not None else 2) and "不一致" not in markdown and "对不上" not in markdown
    if published["cross_check"] is not None:
        assert f"与 {published['cross_check']['file']} 重新归组的结果一致" in markdown
    for block in published["published"].values():  # 表 B：每一行与阶段八已公布的 T3 同窗净夏普并列
        assert ap._num(block["sharpe"]) in markdown
    assert f"T3（阶段八已公布） | {ap._num(published['published'][2]['sharpe'])} | 0.85 | " in markdown
    row = formal["baseline"]["levels"][2]  # 再改成有偏差：只标记受影响的比较项，不阻塞
    row["committed_diff"] = {"max_abs_diff": 0.0123, "failed": ["sharpe", "ann_return"]}
    formal["baseline"]["levels"][0]["committed_n_trades"]["cta"] += 1
    formal["baseline"]["spec_reference"][0]["matched"] = False
    formal["baseline"].update(failed_levels=[row["tag"]], max_abs_diff=0.0123, affected=[row["tag"], "spec_reference"], spec_reference_all_matched=False)
    formal["baseline"]["local"]["ledger"].update(matched=False, max_abs_equity_diff=0.5)
    formal["baseline"]["local"]["oi_windows"]["matched"] = False
    markdown = ap.audit_markdown(formal)
    assert_tables_well_formed(markdown)
    assert f"存在偏差，受影响的比较项：{row['tag']}、spec_reference**" in markdown and "不一致：sharpe、ann_return" in markdown
    assert "对不上" in markdown and markdown.count("**不一致**") == 2
