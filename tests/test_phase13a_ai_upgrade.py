"""阶段十三-A：独立 AI 线特征、币池与风控升级（docs/PHASE13A_AI_UPGRADE_SPEC.md）。

一、Phase 13 封存红线（AGENTS.md 第 6 节；docs/PHASE13_AGENTS_PATCH.md）：常量、数据入口断言、制度文档；
二、开发验证面板导出 ``build_p13a_dev_panels`` 与微结构扩展面板（规格书 2.2）；
三、默认关闭的开关（训练池解耦 / 崩盘防线 / 扩展特征 / 排序高斯标签 / 双树集成）：全关时与阶段十二逐位一致；
四、各开关的口径、严格因果（扰动测试）与配置登记。
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from src.config import DEV_SEALED_FROM, FORWARD_SEALED_FROM, REPO_ROOT, UTC, assert_sealed, load_config, sealed_end
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import pipeline as ai
from src.joint import data_ext_adapter as adapter

HOUR = timedelta(hours=1)
A3_CONFIG = REPO_ROOT / "configs" / "indep_ai" / "p11_ai_a3_rb2_ens_fund.yaml"
P13_CONFIGS = sorted((REPO_ROOT / "configs" / "indep_ai").glob("p13*.yaml"))
LAST_DEV_HOUR = datetime(2026, 5, 31, 23, tzinfo=UTC)


# ======================================================================================
# 一、Phase 13 封存红线
# ======================================================================================
def test_seal_constants_match_the_institutional_patch():
    assert DEV_SEALED_FROM == datetime(2026, 6, 1, tzinfo=UTC)
    assert FORWARD_SEALED_FROM == datetime(2026, 12, 1, tzinfo=UTC)
    assert adapter.SEALED_FROM == FORWARD_SEALED_FROM  # 阶段十二-B 的封存起点就是实盘前瞻封存区
    assert adapter.DEV_SEALED_FROM is DEV_SEALED_FROM and adapter.DEV_PANEL_END == LAST_DEV_HOUR


def test_sealed_end_accepts_the_last_hour_and_refuses_the_seal_and_later():
    assert sealed_end(LAST_DEV_HOUR, DEV_SEALED_FROM) == LAST_DEV_HOUR
    assert sealed_end(date(2026, 5, 31), DEV_SEALED_FROM) == LAST_DEV_HOUR  # 只给日期：取当天 23:00（含）
    assert sealed_end(datetime(2026, 5, 31, 23), DEV_SEALED_FROM) == LAST_DEV_HOUR  # naive 值按 UTC 处理
    shifted = datetime(2026, 6, 1, 0, 30, tzinfo=timezone(timedelta(hours=1)))  # 2026-05-31 23:30 UTC：先换算成 UTC 再比较
    assert sealed_end(shifted, DEV_SEALED_FROM) == LAST_DEV_HOUR + timedelta(minutes=30)
    with pytest.raises(ValueError):  # 2026-06-01 01:00 UTC+1 就是封存起点本身
        sealed_end(datetime(2026, 6, 1, 1, tzinfo=timezone(timedelta(hours=1))), DEV_SEALED_FROM)
    for bad in (DEV_SEALED_FROM, date(2026, 6, 1), datetime(2026, 12, 31, 23, tzinfo=UTC), None):
        with pytest.raises(ValueError):
            sealed_end(bad, DEV_SEALED_FROM)


def _stamps(*hours: datetime) -> pl.DataFrame:
    return pl.DataFrame({"timestamp": pl.Series(hours, dtype=pl.Datetime("ms", "UTC")), "symbol": ["X/USDT:USDT"] * len(hours)})


def test_assert_sealed_rejects_a_frame_that_reaches_the_seal():
    good = _stamps(LAST_DEV_HOUR - 5 * HOUR, LAST_DEV_HOUR)
    assert assert_sealed(good, DEV_SEALED_FROM, "panel") is None
    assert assert_sealed(good.head(0), DEV_SEALED_FROM, "空表") is None
    with pytest.raises(ValueError, match="封存起点之后"):
        assert_sealed(pl.concat([good, _stamps(DEV_SEALED_FROM)]), DEV_SEALED_FROM, "panel")
    with pytest.raises(ValueError, match="封存起点之后"):
        assert_sealed(_stamps(datetime(2026, 11, 30, 23, tzinfo=UTC)), DEV_SEALED_FROM, "panel")
    with pytest.raises(TypeError):
        assert_sealed([LAST_DEV_HOUR], DEV_SEALED_FROM, "not a frame")
    other = pl.DataFrame({"ts": [datetime(2026, 6, 1, tzinfo=UTC)]})
    with pytest.raises(ValueError, match="max\\(ts\\)"):
        assert_sealed(other, DEV_SEALED_FROM, "aux", column="ts")


def test_the_dev_seal_is_stricter_than_the_phase_12b_seal():
    assert adapter.dev_sealed_end(None) == LAST_DEV_HOUR
    assert adapter.dev_sealed_end(date(2026, 3, 15)) == datetime(2026, 3, 15, 23, tzinfo=UTC)
    late = datetime(2026, 11, 30, 23, tzinfo=UTC)
    assert adapter.sealed_end(late) == late  # 阶段十二-B 的读取右端：这份导出对它合法
    with pytest.raises(ValueError, match="越过封存起点"):
        adapter.dev_sealed_end(late)  # 阶段十三-A 的开发验证池：同一天已经越界
    with pytest.raises(ValueError, match="越过封存起点"):
        adapter.dev_sealed_end(DEV_SEALED_FROM)
    assert adapter.assert_dev_sealed(_stamps(LAST_DEV_HOUR), "dev panel") is None
    with pytest.raises(ValueError, match="封存起点之后"):
        adapter.assert_dev_sealed(_stamps(DEV_SEALED_FROM), "dev panel")


def test_agents_md_carries_the_three_partitions_and_the_code_level_clause():
    text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for token in (
        "## 6. 防泄露与样本外纪律", "2020-01-01 00:00 ~ 2026-05-31 23:00", "2026-06-01 00:00 ~ 2026-11-30 23:00", "`2026-12-01 00:00` 起",
        "开发与内部验证池（Dev / Validation Pool）", "封存盲测集（Locked Blind Holdout）", "实盘前瞻封存区（Forward Paper / Live Seal）",
        "DEV_SEALED_FROM", "max(timestamp) < sealed_from", "--unseal-blind-holdout", "不再作为新模型的盲测验收窗",
    ):
        assert token in text, token
    # 阶段十二-B 一行的旧表述已按只读前瞻例外调和：不再留下一句与新条款直接矛盾的「任何报告都不得读取」
    assert text.count("起的数据封存：任何面板、审计与报告都不得读取") == 0
    assert text.count("除阶段十三-B 的只读前瞻模拟盘") == 1
    section = text[text.index("## 6. "):]
    rows = [line.count("|") for line in section.splitlines() if line.startswith("|")]
    assert len(rows) >= 5 and len(set(rows)) == 1  # 表格每行的竖线数一致


@pytest.mark.parametrize("path", P13_CONFIGS, ids=[path.stem for path in P13_CONFIGS])
def test_p13_configs_declare_the_dev_seal_and_stay_inside_the_dev_pool(path: Path):
    cfg = load_config(path)
    assert cfg["data"]["sealed_from"] in (DEV_SEALED_FROM, DEV_SEALED_FROM.isoformat(), DEV_SEALED_FROM.strftime("%Y-%m-%d %H:%M:%S")), path.name
    params = ai.load_params(cfg, run_id="unit")
    assert params.sealed_from == DEV_SEALED_FROM
    assert params.data_end < DEV_SEALED_FROM and params.folds.oos_end < DEV_SEALED_FROM
    assert yaml.safe_load(ai.snapshot(cfg, params))["resolved"]["data"]["sealed_from"] == DEV_SEALED_FROM.isoformat()


def _panel_dir(root: Path, start: datetime, n_hours: int) -> Path:
    panel = make_synthetic_panel(n_symbols=30, n_hours=n_hours, start=start, seed=3)
    folder = root / "panel"
    adapter.write_monthly(panel, folder, file_name="data.parquet")
    return folder


def _cfg(folder: Path, **data: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config(A3_CONFIG))
    cfg["run"].update(name="p13_unit", output_dir=str(folder.parent / "outputs"), reports_dir=str(folder.parent / "reports"))
    cfg["data"] = {
        "panel_dir": str(folder), "start": "2026-04-01", "end": "2026-05-31 23:00:00", "btc_symbol": "BTC/USDT:USDT",
        "sealed_from": DEV_SEALED_FROM.isoformat(), **data,
    }
    cfg["folds"] = {
        "fit_start": "2026-04-20", "oos_start": "2026-05-01", "oos_end": "2026-05-31 23:00:00",
        "test_months": 1, "n_folds": 1, "val_days": 10, "purge_hours": 24,
    }
    return cfg


def test_a_sealed_run_reads_only_inside_the_dev_pool_and_refuses_to_cross_the_seal(tmp_path: Path):
    folder = _panel_dir(tmp_path, datetime(2026, 4, 1, tzinfo=UTC), 24 * 70)  # 合成面板一直铺到 2026-06-09：封存之后也有行
    cfg = _cfg(folder)
    params = ai.load_params(cfg, run_id="unit")
    assert params.sealed_from == DEV_SEALED_FROM
    world = ai.build_world(params, smoke=False)
    assert world.dense.end > LAST_DEV_HOUR and world.info["n_rows"] > 0  # 窗口右端是 2026-05-31 23:00 之后的第一个整点
    assert world.dense.time_of(world.dense.n_hours - 1) == LAST_DEV_HOUR
    with pytest.raises(ValueError, match="data.end"):  # 读取窗口越过封存起点：读面板之前就拒绝
        ai.build_world(ai.load_params(_cfg(folder, end="2026-06-02 23:00:00"), run_id="unit"), smoke=False)
    with pytest.raises(ValueError, match="data.end"):
        ai.build_world(ai.load_params(_cfg(folder, end="2026-06-01 00:00:00"), run_id="unit"), smoke=False)


def test_the_in_memory_panel_of_a_sealed_run_is_asserted_too(tmp_path: Path):
    panel = make_synthetic_panel(n_symbols=30, n_hours=24 * 61, start=datetime(2026, 4, 1, tzinfo=UTC), seed=3)
    params = ai.load_params(_cfg(tmp_path / "unused"), run_id="unit")
    world = ai.build_world(params, smoke=False, panel=panel)
    assert world.info["source"] == str(params.panel_dir) and world.dense.n_hours == 24 * 61
    leaked = pl.concat([panel, panel.tail(3).with_columns(pl.col("timestamp") + pl.duration(days=63))])
    with pytest.raises(ValueError, match="传入的内存面板"):
        ai.build_world(params, smoke=False, panel=leaked)
    with pytest.raises(ValueError, match="传入的内存面板"):  # 显式传入的 sealed_from 同样生效
        ai.build_world(dataclasses.replace(params, sealed_from=None), smoke=False, panel=leaked, sealed_from=DEV_SEALED_FROM)


def test_unsealed_runs_and_pre_phase_13_configs_are_untouched(tmp_path: Path):
    cfg = copy.deepcopy(load_config(A3_CONFIG))
    params = ai.load_params(cfg, run_id="unit")
    assert params.sealed_from is None and "sealed_from" not in yaml.safe_load(ai.snapshot(cfg, params))["resolved"]["data"]
    declared = copy.deepcopy(cfg)
    declared["data"]["sealed_from"] = DEV_SEALED_FROM.isoformat()
    sealed = ai.load_params(declared, run_id="unit")
    assert sealed.sealed_from == DEV_SEALED_FROM
    assert "sealed_from" in yaml.safe_load(ai.snapshot(declared, sealed))["resolved"]["data"]
    assert ai._reuse_signature(params) == ai._reuse_signature(sealed)  # 封存只是入口断言，不是预测的身份：不进复用核对


@pytest.mark.parametrize("name", ["p13_unit", "p14_unit", "p99_x"])
def test_phase_13_plus_runs_must_declare_the_dev_seal(name: str, tmp_path: Path):
    cfg = _cfg(tmp_path / "nope")
    cfg["run"]["name"] = name
    cfg["data"].pop("sealed_from")
    with pytest.raises(ValueError, match="必须显式声明 sealed_from"):
        ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())
    cfg["data"]["sealed_from"] = "2026-07-01 00:00:00"  # 声明了但不是制度锁定的那一个：同样拒绝
    with pytest.raises(ValueError, match="必须显式声明 sealed_from"):
        ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())


@pytest.mark.parametrize("name", ["p11_unit", "p12b_unit", "p9_unit", "unit"])
def test_older_run_names_need_no_seal(name: str):
    cfg = copy.deepcopy(load_config(A3_CONFIG))
    cfg["run"]["name"] = name
    assert ai.load_params(cfg, run_id="unit").sealed_from is None
    cfg["data"]["sealed_from"] = DEV_SEALED_FROM.isoformat()  # 旧阶段的运行也可以自愿声明：声明了就同样断言
    assert ai.load_params(cfg, run_id="unit").sealed_from == DEV_SEALED_FROM


def test_a_sealed_smoke_run_goes_through_end_to_end_and_reports_the_seal(tmp_path: Path):
    cfg = _cfg(tmp_path / "unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())
    assert summary["smoke"] and summary["run_id"].startswith("smoke_")
    sealed = yaml.safe_load(ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg))))["resolved"]["data"]["sealed_from"]
    assert sealed == DEV_SEALED_FROM.isoformat()  # 快照里按 ISO 串落盘

