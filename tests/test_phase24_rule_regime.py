"""阶段二十四 Track 2 的单测：纯规则三支柱的外部因果体制叠加（docs/PHASE24_REGISTER.md 第 3.5 节，口径 K14 ~ K16）。

覆盖：
1. **公式逐位一致**：``src/portfolio/regime.py`` 的独立实现与独立 AI 线的因果 Regime 缩放对同一输入面板输出
   **最大绝对差 = 0.0**（架构隔离下的双实现对照；合成面板逐位核对，真实面板另跑 slow 档）；
2. **开关默认关闭**：``load_tri_params`` 对已入库参照配置 → 模式 off / 目标空，汇总 / 快照 / 报告文本不出现新键；
   取值校验（未知模式 / 未知支柱 / 有目标无模式 / 有模式无目标）全部报错；
3. **引擎只缩放新开仓**：CTA 与 OI_Rev 的合成场景里 ``m_t = 0.5`` 把开仓权重精确砍半，已有持仓的离场与
   ``s_vol`` 一字不变；叠加关闭 / 目标不含本腿时与原路径逐字节相同；
4. **因果与封存红线**：切断日之后的行情改动不影响之前的乘数（逐位）；面板越过 ``2026-06-01`` 即拒绝读取。
"""
from __future__ import annotations

import datetime as dt
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import test_phase4_cta as T4
import test_phase6_oi as T6
from src.config import DEV_SEALED_FROM, REPO_ROOT, load_config
from src.carry import backtester as cb
from src.cta import backtester as cta
from src.indep_ai import batch2_features as b2f
from src.oi_rev import backtester as ob
from src.portfolio import regime as rg
from src.portfolio import tri_pipeline as tp
from src.portfolio.tri_pillar import TriPillarAccount

HOUR = dt.timedelta(hours=1)
REF_CONFIG = "configs/portfolio/p23_ref_t3_dev.yaml"


# --------------------------------------------------------------------------------------
# 输入与桩
# --------------------------------------------------------------------------------------
def market(days: int, *, seed: int = 5, start: dt.datetime = T4.T0) -> pl.DataFrame:
    """``days`` 天的 1H UTC 整点市场级表：四个指标各自独立的标准正态（与体检 / 独立实现的测试同一构法）。"""
    rng = np.random.default_rng(seed)
    n = days * 24
    return pl.DataFrame(
        {
            "timestamp": pl.Series([start + dt.timedelta(hours=h) for h in range(n)], dtype=pl.Datetime("ms", "UTC")),
            **{name: rng.standard_normal(n) for name, _ in rg.REGIME_INDICATORS},
        }
    )


def overlay(targets: tuple[str, ...], n_hours: int, value: float = 0.5, *, start: dt.datetime = T4.T0) -> rg.RegimeOverlay:
    """固定乘数的叠加包（引擎场景用；乘数序列与回放小时轴同一长度）。"""
    scale = rg.RegimeScale(
        mode=rg.REGIME_DEFENSIVE, defillama_lag=1, start=start, multipliers=np.full(n_hours, value),
        scores=np.full(n_hours, np.nan), n_active=np.full(n_hours, -1, dtype=np.int16),
    )
    return rg.RegimeOverlay(scale=scale, targets=targets)


class StubAccount:
    """统一账户的最小桩：只实现引擎探针读到的东西（叠加打开时是真实 ``RegimeOverlay``）。"""

    def __init__(self, regime_overlay: rg.RegimeOverlay | None = None) -> None:
        self.regime_overlay = regime_overlay
        self.cash = 1.0

    def post(self, amount: float) -> None:
        self.cash += amount

    def equity(self) -> float:  # 定仓用的权益固定为 1.0：开仓权重只由规则与乘数决定
        return 1.0

    def cash_balance(self) -> float:
        return self.cash

    def cta_leverage_cap(self) -> float:
        return 10.0

    def oi_leverage_cap(self, engine: object) -> float:
        return 10.0

    def on_hour_begin(self, t: dt.datetime, i: int) -> None:
        pass

    def on_decided(self, t: dt.datetime, i: int) -> None:
        pass

    def on_open_reduce(self, t: dt.datetime, i: int) -> None:
        pass

    def on_open_increase(self, t: dt.datetime, i: int) -> None:
        pass

    def on_settled(self, t: dt.datetime, i: int) -> None:
        pass

    def on_hour_end(self, t: dt.datetime, i: int) -> None:
        pass


@pytest.fixture()
def ref_cfg() -> dict:
    return load_config(REPO_ROOT / REF_CONFIG)


# --------------------------------------------------------------------------------------
# 一、公式逐位一致（独立实现 vs 独立 AI 线；架构隔离下的双实现对照）
# --------------------------------------------------------------------------------------
def test_regime_matches_the_locked_formula_bit_for_bit() -> None:
    mkt = market(420, seed=5)
    start, n_hours = T4.T0, 420 * 24 + 5  # 小时轴比市场面板长 5 小时：没有记录的小时系数回退 1.0
    mine, theirs = rg.regime_scale(mkt, "defensive", start=start, n_hours=n_hours), b2f.regime_scale(mkt, "defensive", start=start, n_hours=n_hours)
    assert float(np.abs(mine.multipliers - theirs.multipliers).max()) == 0.0
    assert np.array_equal(np.nan_to_num(mine.scores, nan=-9.0), np.nan_to_num(theirs.scores, nan=-9.0))
    assert np.array_equal(mine.n_active, theirs.n_active)
    assert (mine.mode, mine.defillama_lag, mine.start, mine.n_hours) == (theirs.mode, theirs.defillama_lag, theirs.start, theirs.n_hours)
    score = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(rg.regime_multiplier(score, "defensive"), [0.50, 0.75, 1.00, 1.00, 1.00])  # clip(0.50 + R, 0.50, 1.00)
    assert (rg.REGIME_LOOKBACK_DAYS, rg.REGIME_MIN_DAYS, rg.REGIME_MIN_ACTIVE, rg.REGIME_NEUTRAL) == (365, 90, 2, 0.5)
    assert [(name, sign) for name, sign in rg.REGIME_INDICATORS] == [
        ("stable_mcap_chg_30d", 1.0), ("btc_iv_rv_spread", 1.0), ("btc_dvol_chg_24h", 1.0), ("cb_btc_vol_share_24h", -1.0),
    ]
    assert rg.REGIME_FORMULA["defensive"] == (0.50, 1.00, 0.50, 1.00)  # 阶段二十九 Track 3 在同一张表上追加了三个开关的公式（tests/test_phase29_barbell.py 锁定）
    with pytest.raises(ValueError, match="off 时不生成序列"):
        rg.regime_scale(mkt, "off", start=start, n_hours=n_hours)
    with pytest.raises(ValueError, match="只登记了"):
        rg.regime_multiplier(score, "symmetric")  # Track 2 只登记 defensive（对称公式不在组合层）
    with pytest.raises(ValueError, match="T−1"):
        rg.regime_score(mkt, defillama_lag=2)


def test_regime_scale_maps_rows_onto_the_hour_axis() -> None:
    mkt = market(10)
    scale = rg.regime_scale(mkt, "defensive", start=T4.T0, n_hours=10 * 24 + 5)
    assert (scale.n_active[-5:] == -1).all() and (scale.multipliers[-5:] == 1.0).all()
    stats = rg.decision_stats(scale, np.r_[np.ones(10 * 24, dtype=bool), np.zeros(5, dtype=bool)])
    window = scale.window(0, 10 * 24)
    assert stats == window  # 全窗掩码下 decision_stats 与 window 同口径


@pytest.mark.slow
def test_real_market_panel_is_bit_identical_to_the_ai_line_implementation() -> None:
    panel = REPO_ROOT / "outputs" / "p23_dev_batch2_panel" / "market_1h.parquet"
    if not panel.is_file():
        pytest.skip("本机没有 Batch 2 市场级面板（先跑面板导出）")
    mine = rg.load_market_panel(panel)
    theirs = b2f.load_market(REPO_ROOT / "outputs" / "p23_dev_batch2_panel")
    start, n_hours = mine["timestamp"].min(), mine.height
    a = rg.regime_scale(mine, "defensive", start=start, n_hours=n_hours)
    b = b2f.regime_scale(theirs, "defensive", start=start, n_hours=n_hours)
    assert float(np.abs(a.multipliers - b.multipliers).max()) == 0.0
    assert np.array_equal(np.nan_to_num(a.scores, nan=-9.0), np.nan_to_num(b.scores, nan=-9.0))
    assert np.array_equal(a.n_active, b.n_active)


def test_future_perturbation_leaves_every_multiplier_before_the_cut_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """未来扰动（硬停止条件）：切断日之后的指标值换掉 → 之前的乘数一个比特都不变。"""
    monkeypatch.setattr(rg, "REGIME_MIN_DAYS", 60)  # 只为把预热压进 400 天；同一天 b2f 的公式不受影响（本测试只看因果）
    days, cut_day = 400, 300
    n_hours, edge = days * 24, cut_day * 24
    cut = T4.T0 + dt.timedelta(days=cut_day)
    mkt = market(days, seed=11)
    base = rg.regime_scale(mkt, "defensive", start=T4.T0, n_hours=n_hours)
    tampered = mkt.with_columns(
        pl.when(pl.col("timestamp") >= cut).then(99.0).otherwise(pl.col(name)).alias(name) for name, _ in rg.REGIME_INDICATORS
    )
    after = rg.regime_scale(tampered, "defensive", start=T4.T0, n_hours=n_hours)
    assert np.array_equal(after.multipliers[:edge], base.multipliers[:edge])  # t 之前逐位不变（精确）
    assert np.array_equal(after.scores[:edge], base.scores[:edge], equal_nan=True)
    assert not np.array_equal(after.multipliers[edge:], base.multipliers[edge:])  # 扰动确实改变了之后


def test_load_market_panel_refuses_sealed_data(tmp_path: Path) -> None:
    """封存红线：面板里出现 >= 2026-06-01 的时刻即拒绝（一个特征值都不读）。"""
    stamps = [T4.T0 + dt.timedelta(hours=h) for h in range(5)] + [DEV_SEALED_FROM + dt.timedelta(hours=1)]
    frame = pl.DataFrame(
        {
            "timestamp": pl.Series(stamps, dtype=pl.Datetime("ms", "UTC")),
            **{name: np.zeros(6) for name, _ in rg.REGIME_INDICATORS},
        }
    )
    path = tmp_path / "sealed_market.parquet"
    frame.write_parquet(path)
    with pytest.raises(ValueError, match="封存起点"):
        rg.load_market_panel(path)
    clean = frame.slice(0, 5)
    clean.write_parquet(path)  # 同一路径换成合规数据后可读（拒绝发生在读取之前，不改写文件）
    loaded = rg.load_market_panel(path)
    assert loaded.height == 5 and loaded.columns == ["timestamp", *(name for name, _ in rg.REGIME_INDICATORS)]


# --------------------------------------------------------------------------------------
# 二、开关默认关闭与配置校验
# --------------------------------------------------------------------------------------
def test_defaults_are_off_on_the_landed_reference_config(ref_cfg: dict) -> None:
    params = tp.load_tri_params(ref_cfg, run_id="t")
    assert (params.regime_scale_mode, params.regime_targets) == ("off", ())
    assert params.regime_market_panel == Path(rg.MARKET_PANEL) or params.regime_market_panel.name == "market_1h.parquet"
    assert "外部体制叠加" not in tp.config_line(params)
    names = list(tp.TriParams.__dataclass_fields__)  # 新字段只追加在末位，不打乱既有字段顺序（阶段二十九 Track 3 的四个字段排在阶段二十四的三个之后）
    assert names[-7:-4] == ["regime_scale_mode", "regime_targets", "regime_market_panel"]
    assert names[-4:] == ["cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard", "batch3_market_panel"]
    assert names.index("s_vol_source") == len(names) - 8
    assert (params.cta_inverse_r_scale, params.oi_dvol_gate_min_pct, params.tradfi_guard) == (False, None, False) and params.barbell_components() == ()


def test_off_summary_and_snapshot_are_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: dict) -> None:
    params = tp.load_tri_params(ref_cfg, run_id="t")
    summary = {"acceptance": {"passed": False, "sharpe_ge_1.5": False, "max_drawdown_within_20pct": False}}
    monkeypatch.setattr(tp, "summary_markdown", lambda s, p: "stub")  # 只核对快照与 JSON 的键集，正文另由落盘复现测试锁
    tp._write_summary_files(tmp_path, params, summary, ref_cfg)
    import yaml

    snapshot = yaml.safe_load((tmp_path / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert "portfolio" not in snapshot["resolved"]  # s_vol_source 为缺省 account 且叠加关闭：portfolio 段整段不写
    assert "regime_scale_mode" not in snapshot["resolved"]["cta"]["rules"]  # 体制开关不进任何腿的规则段
    assert "regime_overlay" not in json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))


def test_on_summary_and_snapshot_register_the_overlay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: dict) -> None:
    cfg = {**ref_cfg, "portfolio": {**ref_cfg["portfolio"], "regime_scale_mode": "defensive", "regime_targets": ["cta", "oi_rev"]}}
    params = tp.load_tri_params(cfg, run_id="t")
    assert "外部体制叠加" in tp.config_line(params)
    summary = {"acceptance": {"passed": False, "sharpe_ge_1.5": False, "max_drawdown_within_20pct": False}, "regime_overlay": {"mode": "defensive"}}
    monkeypatch.setattr(tp, "summary_markdown", lambda s, p: "stub")
    tp._write_summary_files(tmp_path, params, summary, cfg)
    import yaml

    snapshot = yaml.safe_load((tmp_path / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["resolved"]["portfolio"] == {
        "regime_scale_mode": "defensive", "regime_targets": ["cta", "oi_rev"], "regime_market_panel": rg.MARKET_PANEL,
    }
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["regime_overlay"] == {"mode": "defensive"}


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"regime_scale_mode": "symmetric"}, "portfolio.regime_scale_mode 只能是"),
        ({"regime_scale_mode": "leverage"}, "portfolio.regime_scale_mode 只能是"),
        ({"regime_targets": ["carry"]}, "含不认识的支柱"),
        ({"regime_targets": "cta"}, "必须是"),
        ({"regime_targets": ["cta", "cta"]}, "不能重复"),
        ({"regime_targets": ["cta"]}, "只在 regime_scale_mode 打开时允许非空"),  # 有目标无模式
    ],
)
def test_config_validation_errors(ref_cfg: dict, patch: dict, message: str) -> None:
    cfg = {**ref_cfg, "portfolio": {**ref_cfg["portfolio"], **patch}}
    with pytest.raises(ValueError, match=message):
        tp.load_tri_params(cfg, run_id="t")


def test_mode_on_requires_a_target(ref_cfg: dict) -> None:
    cfg = {**ref_cfg, "portfolio": {**ref_cfg["portfolio"], "regime_scale_mode": "defensive"}}
    with pytest.raises(ValueError, match="必须给出至少一个 regime_targets"):
        tp.load_tri_params(cfg, run_id="t")


def test_account_and_runner_signatures_stay_backward_compatible() -> None:
    """新参数全部是带缺省 None 的关键字参数、追加在末位：联合层 ``QuadAccount`` 的 ``super().__init__(...)`` 不受影响。"""
    from src.portfolio import tri_pillar as tpp

    account = TriPillarAccount(SimpleNamespace(), cb.AccountParams())
    assert account.regime_overlay is None and account.regime_multiplier("cta", 0) is None  # 关闭 = 引擎读不到乘数
    keyword = inspect.signature(TriPillarAccount.__init__).parameters["regime_overlay"]
    assert keyword.kind is inspect.Parameter.KEYWORD_ONLY and keyword.default is None
    keyword = inspect.signature(tpp.run_tri_pillar).parameters["regime_overlay"]
    assert keyword.kind is inspect.Parameter.KEYWORD_ONLY and keyword.default is None
    keyword = inspect.signature(tp.run_tri_levels).parameters["regime_overlay"]
    assert keyword.kind is inspect.Parameter.KEYWORD_ONLY and keyword.default is None
    keyword = inspect.signature(tp.build_summary).parameters["regime"]
    assert keyword.kind is inspect.Parameter.KEYWORD_ONLY and keyword.default is None


# --------------------------------------------------------------------------------------
# 三、引擎只缩放新开仓（CTA / OI_Rev 的合成场景）
# --------------------------------------------------------------------------------------
def run_cta_with_account(account: StubAccount, n_hours: int = 24) -> cta.EngineResult:
    """单合约场景：4H 决策点开多（突破 + 动量同向），第 8 小时趋势衰减离场；账户由外部传入（桩或 None）。"""
    panel = T4.panel_from({T4.SYM: T4.flat(n_hours)}, start=T4.T0)
    bars = cta.build_hourly_bars(panel, [T4.SYM], T4.T0, T4.T0 + dt.timedelta(hours=n_hours - 1))
    signals = T4.signal_frame(T4.SYM, [T4.breakout(4, 100.0), T4.bar(8, 100.0, -0.5)], start=T4.T0)
    return cta.run_engine(
        bars, signals, {T4.month_floor(T4.T0): [T4.SYM]}, cta.RuleParams(), cta.SizingParams(), cta.EngineParams(), T4.FEE,
        account=account,
    )


def test_cta_overlay_scales_only_new_entries() -> None:
    off, on = run_cta_with_account(StubAccount()), run_cta_with_account(StubAccount(overlay(("cta",), 24)))
    base, half = off.trades.row(0, named=True), on.trades.row(0, named=True)
    assert half["weight"] == pytest.approx(0.5 * base["weight"], rel=0.0, abs=0.0)  # m_t = 0.5 → 权重精确砍半
    assert half["notional"] == pytest.approx(0.5 * base["notional"], rel=0.0, abs=0.0)
    assert (half["entry_time"], half["entry_price"]) == (base["entry_time"], base["entry_price"])
    # 已有持仓的离场一字不变：离场时刻 / 价格 / 原因 / 手续费外的损益路径全部相同
    for key in ("exit_time", "exit_price", "exit_reason", "holding_hours"):
        assert half[key] == base[key]
    assert on.regime_scaled_entries == 1 and off.regime_scaled_entries is None  # 只读计数（关闭时为 None）


def test_cta_overlay_off_or_other_pillar_is_byte_identical() -> None:
    base = run_cta_with_account(StubAccount())
    other = run_cta_with_account(StubAccount(overlay(("oi",), 24)))  # 目标不含 CTA：本腿一个比特都不变
    assert other.trades.equals(base.trades) and other.regime_scaled_entries is None
    plain = run_cta_with_account(None)  # 独立账本（阶段四原路径）：与桩账户（无叠加）逐字节相同
    assert plain.trades.equals(base.trades) and base.regime_scaled_entries is None


def test_cta_overlay_is_discrete_only() -> None:
    panel = T4.panel_from({T4.SYM: T4.flat(24)}, start=T4.T0)
    bars = cta.build_hourly_bars(panel, [T4.SYM], T4.T0, T4.T0 + dt.timedelta(hours=23))
    with pytest.raises(ValueError, match="只在离散 CTA 模式"):
        cta.run_engine(
            bars, T4.signal_frame(T4.SYM, [], start=T4.T0), {T4.month_floor(T4.T0): [T4.SYM]},
            cta.RuleParams(mode="continuous"), cta.SizingParams(), cta.EngineParams(), T4.FEE, account=StubAccount(overlay(("cta",), 24)),
        )


def run_oi_with_account(account: StubAccount, n_hours: int = 80) -> ob.OiResult:
    """单合约场景：机制 A 做多入场（第 4 小时），72 小时时间止损离场（第 76 小时决策、77 小时开盘成交）。"""
    panel = T4.panel_from({T6.SYM: T6.flat(n_hours)}, start=T6.T0)
    bars = ob.build_oi_bars(panel, [T6.SYM], T6.T0, T6.T0 + dt.timedelta(hours=n_hours - 1))
    rows = [T6.sig(4, **T6.LONG_SIGNAL)]
    engine = ob.OiEngine(
        bars, T6.signals(rows), {T6.T0: [T6.SYM]}, ob.OiRules(), ob.OiSizing(), ob.OiEngineParams(), T6.FEE, account=account,
    )
    for i in range(n_hours):
        t = T6.T0 + i * HOUR
        engine.on_hour_begin(t, i)
        engine.on_decided(t, i)
        engine.on_open_reduce(t, i)
        engine.on_open_increase(t, i)
        engine.on_settled(t, i)
        engine.on_hour_end(t, i)
    engine.finish(bars.end + HOUR)
    return engine.result()


def test_oi_overlay_scales_only_new_entries() -> None:
    off, on = run_oi_with_account(StubAccount()), run_oi_with_account(StubAccount(overlay(("oi",), 80)))
    base, half = off.trades.row(0, named=True), on.trades.row(0, named=True)
    assert half["weight"] == pytest.approx(0.5 * base["weight"], rel=0.0, abs=0.0)  # m_t = 0.5 → 权重精确砍半
    assert half["s_vol"] == base["s_vol"] == 1.0  # s_vol 的口径与数值不变（乘数不进 s_vol）
    assert (half["entry_time"], half["entry_price"]) == (base["entry_time"], base["entry_price"])
    assert half["exit_reason"] == base["exit_reason"] == "time_stop"  # 已有持仓的时间止损一字不变
    for key in ("exit_time", "exit_price", "holding_hours", "n_decision_bars"):
        assert half[key] == base[key]
    assert on.regime_scaled_entries == 1 and off.regime_scaled_entries is None


def test_oi_overlay_off_or_other_pillar_is_byte_identical() -> None:
    base = run_oi_with_account(StubAccount())
    other = run_oi_with_account(StubAccount(overlay(("cta",), 80)))  # 目标不含 OI_Rev：本腿一个比特都不变
    assert other.trades.equals(base.trades) and other.regime_scaled_entries is None


# --------------------------------------------------------------------------------------
# 四、体检与触发判据的纯函数
# --------------------------------------------------------------------------------------
def test_audit_bucket_rules() -> None:
    from scripts.audit_phase24_t3_regime import bucket_of, score_bucket_of

    assert [bucket_of(p) for p in (0.0, 0.32, 1.0 / 3.0, 0.66, 2.0 / 3.0, 1.0, float("nan"))] == [
        "low", "low", "mid", "mid", "high", "high", "na",
    ]
    assert [score_bucket_of(s) for s in (0.0, 0.4999, 0.5, 0.5001, float("nan"))] == ["low", "mid", "na", "mid", "na"]


def test_trigger_entry_uses_the_locked_thresholds() -> None:
    from scripts.audit_phase24_t3_regime import TIER_BASE, TIER_STRESS, trigger_entry

    def summary(sharpe_008: float, sharpe_015: float, mdd: float) -> dict:
        return {"stress": [
            {"cost_one_way": TIER_BASE, "sharpe": sharpe_008, "max_drawdown": mdd, "total_return": 0.5},
            {"cost_one_way": TIER_STRESS, "sharpe": sharpe_015, "max_drawdown": mdd - 0.01, "total_return": 0.45},
        ]}

    ref_base, ref_stress = summary(1.20, 1.05, -0.13)["stress"][0], summary(1.20, 1.05, -0.13)["stress"][1]
    edge = trigger_entry(summary(1.22, 1.05, -0.136), ref_base, ref_stress)  # ΔSharpe +0.02 不算 >、MDD 恶化 0.006 不算 <=、0.15% 档不升
    assert edge["delta_sharpe_008"] == pytest.approx(0.02) and edge["conditions"]["delta_sharpe_008_gt_0.03"] is False
    assert edge["mdd_worsening"] == pytest.approx(0.006) and edge["conditions"]["mdd_worsening_le_0.005"] is False
    assert edge["conditions"]["delta_sharpe_015_gt_0"] is False and edge["passed"] is False
    near = trigger_entry(summary(1.22, 1.10, -0.134), ref_base, ref_stress)  # 恶化 0.004 算 <=、0.15% 档同步改善，但夏普不过线
    assert near["conditions"]["mdd_worsening_le_0.005"] is True and near["conditions"]["delta_sharpe_015_gt_0"] is True
    assert near["passed"] is False
    win = trigger_entry(summary(1.30, 1.10, -0.10), ref_base, ref_stress)  # 三式同时成立
    assert win["passed"] is True and win["delta_sharpe_008"] == pytest.approx(0.10) and win["mdd_worsening"] == 0.0


def test_audit_script_tables_are_well_formed() -> None:
    from scripts.audit_phase24_t3_regime import assert_tables_well_formed

    assert_tables_well_formed("| a | b |\n| --- | --- |\n| 1 | 2 |")
    with pytest.raises(AssertionError):
        assert_tables_well_formed("| a | b |\n| --- | --- |\n| 1 | 2 | 3 |")
