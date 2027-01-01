"""阶段三十四 Track 3 专项测试：``src/paper_v2/`` 的安全边界硬锁、动态腿集合、逐币离散裁决与 ``0.02%`` VIP0 触价回退恒等式、``lgbm / mlp / blend``
冻结校验与防篡改、哈希链只追加与绑定、离线冒烟与 ``--replay-booked`` 幂等。全部合成数据；不读写 ``outputs/paper_*`` 与 ``reports/paper/``、零外网。"""
from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import blend as bld
from src.indep_ai import dataset as ds
from src.indep_ai import exchange_filters as xf
from src.indep_ai import models_mlp as mlp
from src.indep_ai import models_tree as tr
from src.indep_ai.universe import HOUR
from src.paper_v2 import config_v2 as cf
from src.paper_v2 import freeze_v2 as fz
from src.paper_v2 import reporter_v2 as rp
from src.paper_v2 import runner_v2 as runner
from src.paper_v2 import safety as pv_safety
from src.paper_v2 import shadow_ledger_v2 as sl
from test_phase5_carry import assert_gfm_tables

PKG = REPO_ROOT / "src" / "paper_v2"
CLI = REPO_ROOT / "scripts" / "run_paper_v2.py"
CONFIGS = {name: REPO_ROOT / "configs" / "paper_v2" / f"{name}.yaml" for name in ("q_v3_perp_k1000", "q_v3_k2000")}
UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
SPEC_MODULES = {"__init__.py", "config_v2.py", "freeze_v2.py", "reporter_v2.py", "runner_v2.py", "shadow_ledger_v2.py"}


def _sources() -> list[Path]:
    return pv_safety.package_sources(REPO_ROOT)


# ======================================================================================
# 一、安全边界硬锁（禁令清单只在 src/paper_v2/safety.py 登记一处；这里与交付门禁 compare_p34 都调用它）
# ======================================================================================
def test_the_package_has_exactly_the_five_spec_modules_plus_the_cli():
    assert {path.name for path in PKG.glob("*.py")} == SPEC_MODULES | {pv_safety.SCANNER_MODULE}
    assert CLI.is_file() and set(CONFIGS) == {"q_v3_perp_k1000", "q_v3_k2000"} and all(path.is_file() for path in CONFIGS.values())
    assert [path.name for path in _sources()] == sorted(SPEC_MODULES | {pv_safety.SCANNER_MODULE}) + ["run_paper_v2.py"]


def test_no_private_key_auth_header_order_path_or_process_spawning_anywhere():
    assert pv_safety.scan_sources(_sources()) == []
    # 只读公共行情路径白名单固定为登记的五条
    assert set(cf.READ_ONLY_PATH_WHITELIST) == {"/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate", "/fapi/v1/exchangeInfo", "/fapi/v1/ticker/bookTicker"}


def test_scanner_flags_every_forbidden_category_on_injected_sources(tmp_path: Path):
    """故障注入：每一类违规（网络模块导入、进程、私钥 / 鉴权头、下单路径、主机名、内建 eval、写模式 open、旧模拟盘导入）都必须被扫出来。"""
    cases = {  # 注入源码 → 违规说明里必须出现的片段（记号说明带的是记号原文）
        "import requests\n": "导入了 requests", "import subprocess\nfrom urllib import request\n": "导入了 subprocess", "from src.paper import runner\n": "旧模拟盘",
        "key = load_private_key()\n": "private[_-]?key", "headers = {'X-mbx-apikey': k}\n": "x-mbx", "sig = hmac.new(k, b'', 'sha256')\n": "'hmac'",
        "path = '/fapi/v1/order'\n": "白名单之外的路径", "url = 'https://fapi.binance.com/fapi/v1/klines'\n": "主机名",
        "value = eval('1+1')\n": "eval", "value = __import__('os')\n": "__import__", "handle = open(path, 'w')\n": "open", "token = os.environ['SECRET']\n": "environ",
    }
    for index, (text, expected) in enumerate(cases.items()):
        bad = tmp_path / f"runner_v2_{index}.py"
        bad.write_text(text, encoding="utf-8")
        problems = pv_safety.scan_sources([bad])
        assert any(expected in problem for problem in problems), (text, problems)
    clean = tmp_path / "runner_v2_clean.py"
    clean.write_text("from pathlib import Path\nimport numpy as np\nx = np.array([1.0])\nmodel.eval()\n", encoding="utf-8")
    assert pv_safety.scan_sources([clean]) == []  # .eval() 方法调用与纯数值代码不算违规


def test_every_url_path_in_the_sources_is_on_the_public_read_only_whitelist():
    # 扫描器自己是禁令路径的定义处（记号以数据出现），与 scan_sources 同一口径不对自己做文本扫描
    for path in (path for path in _sources() if path.name != pv_safety.SCANNER_MODULE):
        text = path.read_text(encoding="utf-8")
        found = set(re.findall(r"/fapi/v1/[A-Za-z]+(?:/[A-Za-z]+)?", text))
        assert found <= set(cf.READ_ONLY_PATH_WHITELIST), f"{path.name} 出现了白名单之外的路径 {found - set(cf.READ_ONLY_PATH_WHITELIST)}"
        if found:  # 路径只能出现在 config_v2 的白名单常量里（本包不发任何请求，默认走离线静态表）
            assert path.name == "config_v2.py" and all(line.strip().startswith('"/fapi/') for line in text.splitlines() if "/fapi/" in line)
    assert not any("fapi.binance.com" in path.read_text(encoding="utf-8") for path in _sources())  # 连主机名都没有：零网络


def test_the_legacy_paper_package_is_untouched_and_never_imported():
    assert subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src/paper"], cwd=REPO_ROOT).returncode == 0  # src/paper/ 0 字节变动
    assert not (REPO_ROOT / "src" / "paper" / "__init__.py").read_text(encoding="utf-8").count("paper_v2")
    for path in PKG.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("src.paper.") and node.module != "src.paper", f"{path.name} 不得导入 src.paper"
    # 独立 AI 线、联合层与旧模拟盘都不导入这个包（联合层的 AST 隔离锁 JOINT_ALLOWED 同样不放行 src.paper_v2；K_PAPER_V2_34 的现场核验放在入口脚本
    # scripts/compare_phase34.py 里，结果传给 compare_p34.build_p34_report）
    for folder in ("src/indep_ai", "src/joint", "src/paper"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
                assert not any(name == "src.paper_v2" or name.startswith("src.paper_v2.") for name in names), f"{path} 导入了 src.paper_v2"


def test_workspace_guard_refuses_the_legacy_paper_directories_and_anything_outside_the_repo():
    for bad in ("outputs/paper_q1_guard/x", "outputs/paper_v2/x", "outputs/paper", "reports/paper/q1_guard", "outputs/paper_other/ledger"):
        with pytest.raises(ValueError, match="零读写，拒绝"):
            cf.safe_workspace(REPO_ROOT / bad)
    with pytest.raises(ValueError, match="仓库内"):
        cf.safe_workspace(REPO_ROOT.parent / "elsewhere")
    assert cf.safe_workspace(REPO_ROOT / "outputs" / "_paper_v2" / "x").is_relative_to(REPO_ROOT)


# ======================================================================================
# 二、配置：白名单、腿集合推导、不可变快照
# ======================================================================================
def _load(name: str) -> cf.PaperConfigV2:
    return cf.load_yaml_v2(CONFIGS[name])


def test_configs_declare_the_registered_legs_tiers_and_profiles():
    perp, quad = _load("q_v3_perp_k1000"), _load("q_v3_k2000")
    assert perp.legs_enabled == ("cta", "oi", "ai") and perp.capital == 1000.0 and not perp.carry_enabled
    assert quad.legs_enabled == ("cta", "carry", "oi", "ai") and quad.capital == 2000.0 and quad.carry_enabled
    for cfg in (perp, quad):
        assert cfg.exchange_filter_profile == "binance_usdm" and cfg.maker_tier == "vip0_002" and cfg.maker_one_way == 0.0002 and cf.TAKER_ONE_WAY == 0.0008
        assert cfg.affordability_mode == bt.AFFORD_REALLOC and cfg.sealed_from == dt.datetime(2026, 6, 1, tzinfo=UTC)
        assert cfg.model_kind == "blend" and cfg.weights == (0.5, 0.5) and tuple(m.kind for m in cfg.members) == ("lgbm", "mlp_multitask")
        assert cfg.decision_hours == 24 and (REPO_ROOT / cfg.members[0].config).is_file() and (REPO_ROOT / cfg.members[1].config).is_file()


def test_config_whitelist_rejects_unknown_keys_and_illegal_values():
    base = yaml.safe_load(CONFIGS["q_v3_perp_k1000"].read_text(encoding="utf-8"))
    for mutate in (lambda c: c["run"].__setitem__("api_key", "x"), lambda c: c["strategy"].__setitem__("leverage", 5), lambda c: c["model"].__setitem__("blend_weights", [0.5, 0.5]),
                   lambda c: c["run"]["smoke"].__setitem__("oops", 1), lambda c: c.pop("strategy")):
        cfg = json.loads(json.dumps(base))
        mutate(cfg)
        with pytest.raises(ValueError, match="未约定的键|配置缺"):
            cf.load_paper_config_v2(cfg)
    for mutate, message in (
        (lambda c: c["strategy"].__setitem__("exchange_filter_profile", "binance_spot"), "交易所过滤器档案"),
        (lambda c: c["strategy"].__setitem__("maker_tier", "vip0_001"), "maker_tier"),
        (lambda c: c["strategy"].__setitem__("affordability_mode", "yolo"), "affordability_mode"),
        (lambda c: c["model"].__setitem__("weights", [0.7, 0.3]), "50 / 50"),
        (lambda c: c["model"].__setitem__("kind", "catboost"), "model.kind"),
        (lambda c: c["model"].__setitem__("members", [{"name": "a", "kind": "lgbm", "config": "x.yaml"}]), "50 / 50"),
        (lambda c: c["model"]["members"][0].__setitem__("kind", "tcn"), "成员类别"),
        (lambda c: c["run"].__setitem__("workspace", "outputs/paper_q1_guard/x"), "零读写"),
        (lambda c: c["strategy"].__setitem__("capital", 0.0), "capital"),
    ):
        cfg = json.loads(json.dumps(base))
        mutate(cfg)
        with pytest.raises(ValueError, match=message):
            cf.load_paper_config_v2(cfg)


def test_snapshot_is_immutable_round_trips_and_fails_closed_on_tampering(tmp_path: Path):
    cfg = _load("q_v3_perp_k1000")
    path, digest = cf.write_snapshot(cfg, tmp_path)
    assert cf.write_snapshot(cfg, tmp_path) == (path, digest)  # 同配置重写：原样返回
    loaded, loaded_digest = cf.load_snapshot(path)
    assert loaded == cfg and loaded_digest == digest and cf.snapshot_text(cfg) == (path.read_text(encoding="utf-8").split("\n", 2)[2], digest)
    changed = dataclasses.replace(cfg, capital=1500.0)
    with pytest.raises(RuntimeError, match="不可变，拒绝覆写"):
        cf.write_snapshot(changed, tmp_path)
    assert cf.snapshot_text(changed)[1] != digest
    text = path.read_text(encoding="utf-8")
    tampered = tmp_path / "tampered.yaml"
    tampered.write_text(text.replace("capital: 1000.0", "capital: 1001.0"), encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="snapshot_sha256 不符"):
        cf.load_snapshot(tampered)
    body, forged = text.split("\n", 2)[2], None
    forged = hashlib.sha256(body.replace("capital: 1000.0", "capital: 1001.0").encode("utf-8")).hexdigest()  # 改内容并同步改哈希：回读后规范化文本必须逐字相同
    tampered.write_text(text.split("\n", 2)[0] + "\n" + f"snapshot_sha256: {forged}" + "\n" + body.replace("capital: 1000.0", "capital: 1001.0"), encoding="utf-8", newline="\n")
    loaded_forged, _ = cf.load_snapshot(tampered)  # 一份自洽的「新配置」快照能读回（它就是另一份合法快照）
    assert loaded_forged.capital == 1001.0


# ======================================================================================
# 三、逐币离散裁决、可执行预算守卫、双影子账本
# ======================================================================================
def test_discrete_qty_follows_the_exchange_filters_with_reduce_exempt_and_exact_close():
    btc = xf.filter_for("binance_usdm", "BTCUSDT")
    assert (btc.min_notional, btc.qty_step) == (100.0, 0.001) and xf.filter_for("binance_usdm", "ETH/USDT:USDT").min_notional == 20.0
    assert xf.filter_for("binance_usdm_u10", "S999/USDT:USDT").min_notional == 10.0 and xf.filter_for("binance_usdm", "S999/USDT:USDT").qty_step is None
    qty, deviation, reason = sl.discrete_qty(0.0034, 50_000.0, btc, reduce_exempt=False)
    assert (qty, reason) == (0.003, None) and deviation == pytest.approx(0.0004 * 50_000.0)  # 0.003 BTC = 150 U ≥ 100 U；取整丢掉 20 U
    assert sl.discrete_qty(-0.0034, 50_000.0, btc, reduce_exempt=False)[0] == -0.003
    qty, deviation, reason = sl.discrete_qty(0.0014, 50_000.0, btc, reduce_exempt=False)  # 0.001 BTC = 50 U < 100 U
    assert qty is None and reason == "min_notional" and deviation == pytest.approx(0.0004 * 50_000.0)
    assert sl.discrete_qty(0.0004, 50_000.0, btc, reduce_exempt=False)[2] == "rounded_to_zero"
    assert sl.discrete_qty(0.0014, 50_000.0, btc, reduce_exempt=True)[0] == 0.001  # 只减仓：豁免最小名义
    assert sl.discrete_qty(0.0001234, 50_000.0, btc, reduce_exempt=True, exact_close_qty=0.0001234) == (0.0001234, 0.0, None)  # 全平：按手数精确
    assert sl.discrete_qty(0.0, 1.0, btc, reduce_exempt=False) == (0.0, 0.0, None)
    plain = xf.filter_for("binance_usdm", "S999/USDT:USDT")
    assert sl.discrete_qty(3.3, 2.0, plain, reduce_exempt=False) == (3.3, 0.0, None)  # 无步长：不取整，6.6 U ≥ 5 U


def test_affordability_guard_skips_or_reallocates_and_never_blocks_reductions():
    btc = xf.filter_for("binance_usdm", "BTC/USDT:USDT")
    alt = xf.filter_for("binance_usdm", "S002/USDT:USDT")
    filters = {"BTC/USDT:USDT": btc, "S002/USDT:USDT": alt, "S003/USDT:USDT": alt, "S004/USDT:USDT": alt}
    price = lambda s: 50_000.0 if s.startswith("BTC") else 2.0  # noqa: E731
    floor_btc = bt.affordability_floor(btc.min_notional, btc.qty_step, 50_000.0)
    assert floor_btc == pytest.approx(100.0)
    orders = [sl.OrderV2(0, "ai", "BTC/USDT:USDT", 0.05), sl.OrderV2(0, "ai", "S002/USDT:USDT", 0.03), sl.OrderV2(0, "ai", "S003/USDT:USDT", -0.02),
              sl.OrderV2(0, "cta", "BTC/USDT:USDT", 0.0)]
    weights = {("cta", "BTC/USDT:USDT"): 0.08}  # cta 腿的 BTC 多头要平掉：减仓永不拦
    kept, rejects = sl.apply_affordability(orders, equity=1000.0, price_of=price, filter_of=filters.__getitem__, mode=bt.AFFORD_SKIP, max_single_weight=0.15, position_weight=weights)
    assert [(o.leg, o.symbol, o.target_weight) for o in kept] == [("ai", "S002/USDT:USDT", 0.03), ("ai", "S003/USDT:USDT", -0.02), ("cta", "BTC/USDT:USDT", 0.0)]
    assert [(r.symbol, r.reason) for r in rejects] == [("BTC/USDT:USDT", "afford_skip")]  # 0.05 × 1000 = 50 U < 100 U
    kept, rejects = sl.apply_affordability(orders, equity=1000.0, price_of=price, filter_of=filters.__getitem__, mode=bt.AFFORD_REALLOC, max_single_weight=0.15, position_weight=weights)
    by_symbol = {o.symbol: o.target_weight for o in kept}
    assert by_symbol["S002/USDT:USDT"] == pytest.approx(0.08) and by_symbol["S003/USDT:USDT"] == pytest.approx(-0.02)  # 跳过的 0.05 多头预算按比例给同侧的 S002
    assert all(abs(w) <= 0.15 + 1e-12 for w in by_symbol.values()) and len(rejects) == 1
    kept, rejects = sl.apply_affordability(orders, equity=1000.0, price_of=price, filter_of=filters.__getitem__, mode=None, max_single_weight=0.15, position_weight=weights)
    assert kept == orders and rejects == []
    with pytest.raises(ValueError, match="affordability_mode"):
        sl.apply_affordability(orders, equity=1000.0, price_of=price, filter_of=filters.__getitem__, mode="yolo", max_single_weight=0.15, position_weight=weights)


def _bars(open_: float, high: float, low: float, close: float, hour: int, funding: float = 0.0) -> dict[str, sl.BarsV2]:
    return {"BTC/USDT:USDT": sl.BarsV2.synthetic(open_, high, low, close, hour, funding)}


def _ledger(mode: str, legs: tuple[str, ...] = cf.LEGS_PERP, **kwargs) -> sl.ShadowLedgerV2:
    kwargs.setdefault("affordability_mode", None)
    return sl.ShadowLedgerV2(capital=kwargs.pop("capital", 100_000.0), legs=legs, filter_of=lambda s: xf.filter_for("binance_usdm", s), fees=sl.FeeScheduleV2(cf.TAKER_ONE_WAY, 0.0002),
                             mode=mode, max_single_weight=0.15, **kwargs)


def test_dual_ledger_maker_touch_fallback_taker_pricing_and_the_hourly_identity():
    taker, vip0 = _ledger(sl.MODE_TAKER), _ledger(sl.MODE_VIP0)
    # 第 0 小时：开多 0.01 BTC（50,000 → 500 U）；第 8 小时：资金费 0.01%；第 9 小时：加仓；第 10 小时：全平
    buy = [sl.OrderV2(0, "ai", "BTC/USDT:USDT", 0.005)]
    a0 = taker.on_hour(0, buy, _bars(50_000.0, 50_100.0, 49_900.0, 50_050.0, 0))
    b0 = vip0.on_hour(0, buy, _bars(50_000.0, 50_100.0, 49_900.0, 50_050.0, 0))  # low < open：买单按 Maker 成交
    assert [(f.how, f.price, f.qty) for f in a0.fills] == [("taker_open", 50_000.0, 0.01)] and [(f.how, f.price) for f in b0.fills] == [("maker", 50_000.0)]
    assert a0.fills[0].fee == pytest.approx(0.01 * 50_000 * 0.0008) and b0.fills[0].fee == pytest.approx(0.01 * 50_000 * 0.0002)
    assert a0.identity_error <= 1e-10 and b0.identity_error <= 1e-10
    assert a0.equity_close == pytest.approx(100_000 - 0.4 + 0.01 * 50) and b0.equity_close == pytest.approx(100_000 - 0.1 + 0.01 * 50)
    a1 = taker.on_hour(8, [], _bars(50_050.0, 50_200.0, 50_000.0, 50_100.0, 8, funding=0.0001))  # 结算小时：多头付息 0.01 × 50_050 × 0.0001
    b1 = vip0.on_hour(8, [], _bars(50_050.0, 50_200.0, 50_000.0, 50_100.0, 8, funding=0.0001))
    assert a1.funding_pnl == pytest.approx(-0.01 * 50_050 * 0.0001) and a1.identity_error <= 1e-10 and b1.identity_error <= 1e-10
    a2 = taker.on_hour(9, [sl.OrderV2(9, "ai", "BTC/USDT:USDT", 0.007)], _bars(50_100.0, 50_300.0, 50_050.0, 50_200.0, 9))  # 加仓到 0.014 → 取整 0.014
    b2 = vip0.on_hour(9, [sl.OrderV2(9, "ai", "BTC/USDT:USDT", 0.007)], _bars(50_100.0, 50_300.0, 50_050.0, 50_200.0, 9))
    assert a2.fills[0].qty == pytest.approx(0.003) and b2.fills[0].how == "maker" and a2.identity_error <= 1e-10 and b2.identity_error <= 1e-10  # 0.00399 → 向零取整 0.003
    sell = [sl.OrderV2(10, "ai", "BTC/USDT:USDT", 0.0)]
    a3 = taker.on_hour(10, sell, _bars(50_200.0, 50_400.0, 50_100.0, 50_150.0, 10))  # 全平：按手数精确
    b3 = vip0.on_hour(10, sell, _bars(50_200.0, 50_400.0, 50_100.0, 50_150.0, 10))  # high > open：卖单按 Maker 成交
    assert a3.fills[0].qty == pytest.approx(-0.013) and b3.fills[0].how == "maker" and a3.identity_error <= 1e-10 and b3.identity_error <= 1e-10
    assert not taker.perp_qty[( "ai", "BTC/USDT:USDT")] and taker.realized != 0.0 and a3.equity_close == pytest.approx(taker.equity(lambda s: 50_150.0, lambda s: None))
    # 触价回退：买单 low == open（未严格击穿）→ 按 close + Taker；卖单 high == open → 同样回退
    fall = _ledger(sl.MODE_VIP0)
    fb = fall.on_hour(0, [sl.OrderV2(0, "ai", "BTC/USDT:USDT", 0.005)], _bars(50_000.0, 50_100.0, 50_000.0, 50_300.0, 0))
    assert fb.fills[0].how == "taker_close" and fb.fills[0].price == 50_300.0 and fb.fills[0].fee == pytest.approx(0.01 * 50_300 * 0.0008) and fb.identity_error <= 1e-10
    fs = fall.on_hour(1, [sl.OrderV2(1, "ai", "BTC/USDT:USDT", 0.0)], _bars(50_300.0, 50_300.0, 50_000.0, 50_100.0, 1))
    assert fs.fills[0].how == "taker_close" and fs.fills[0].price == 50_100.0 and fs.identity_error <= 1e-10
    with pytest.raises(ValueError, match="账本模式"):
        _ledger("ideal")


def test_discrete_rejections_missing_bars_and_the_affordability_guard_are_recorded_per_order():
    ledger = _ledger(sl.MODE_TAKER, capital=1000.0)
    hour = ledger.on_hour(0, [sl.OrderV2(0, "ai", "BTC/USDT:USDT", 0.05), sl.OrderV2(0, "ai", "S002/USDT:USDT", 0.002), sl.OrderV2(0, "ai", "S003/USDT:USDT", 0.03)],
                          {"BTC/USDT:USDT": sl.BarsV2(50_000.0, 50_100.0, 49_900.0, 50_050.0, 0), "S002/USDT:USDT": sl.BarsV2(2.0, 2.1, 1.9, 2.05, 0)})
    reasons = sorted((r.symbol, r.reason) for r in hour.rejects)
    assert reasons == [("BTC/USDT:USDT", "min_notional"), ("S002/USDT:USDT", "min_notional"), ("S003/USDT:USDT", "missing_bar")]  # 50 U < 100 U；0.002 × 1000 = 2 U < 5 U
    assert hour.by_leg["ai"].n_rejected == 3 and hour.by_leg["ai"].rejected_notional == pytest.approx(50.0 + 2.0 + 30.0) and hour.fills == []
    guarded = _ledger(sl.MODE_TAKER, capital=1000.0, affordability_mode=bt.AFFORD_SKIP)
    bars = {"BTC/USDT:USDT": sl.BarsV2(50_000.0, 50_100.0, 49_900.0, 50_050.0, 0), "S002/USDT:USDT": sl.BarsV2(2.0, 2.1, 1.9, 2.05, 0)}
    guarded.on_hour(0, [], bars)  # 守卫的参考价严格因果（返工 P0-2c）：先让上一小时的收盘价进历史
    hour = guarded.on_hour(1, [sl.OrderV2(1, "ai", "BTC/USDT:USDT", 0.05), sl.OrderV2(1, "ai", "S002/USDT:USDT", 0.03)], bars)
    assert [(r.symbol, r.reason) for r in hour.rejects] == [("BTC/USDT:USDT", "afford_skip")] and [f.symbol for f in hour.fills] == ["S002/USDT:USDT"]
    assert hour.fills[0].qty == pytest.approx(15.0) and hour.identity_error <= 1e-10  # 0.03 × 1000 / 2.0 = 15 个（无步长）


def test_legs_are_dynamic_carry_books_a_spot_pair_and_perp_mode_has_no_carry():
    perp = _ledger(sl.MODE_TAKER, legs=cf.LEGS_PERP)
    hour = perp.on_hour(0, [sl.OrderV2(0, "carry", "S002/USDT:USDT", -0.05), sl.OrderV2(0, "ai", "S002/USDT:USDT", 0.05)], {"S002/USDT:USDT": sl.BarsV2.synthetic(2.0, 2.1, 1.9, 2.05, 0)})
    assert "carry" not in hour.by_leg and hour.spot_pnl == 0.0 and not perp.spot_qty and [f.leg for f in hour.fills] == ["ai"]  # 纯永续：carry 指令被忽略、无现货腿
    quad = _ledger(sl.MODE_TAKER, legs=cf.LEGS_QUAD)
    hour = quad.on_hour(0, [sl.OrderV2(0, "carry", "S002/USDT:USDT", -0.05)], {"S002/USDT:USDT": sl.BarsV2.synthetic(2.0, 2.1, 1.9, 2.05, 0)})
    assert hour.fills[0].qty == pytest.approx(-0.05 * 100_000 / 2.0) and quad.spot_qty["S002/USDT:USDT"] == pytest.approx(0.05 * 100_000 / 2.0)  # 空永续 + 多现货
    assert hour.by_leg["carry"].spot_pnl != 0.0 and hour.identity_error <= 1e-10
    closing = quad.on_hour(1, [sl.OrderV2(1, "carry", "S002/USDT:USDT", 0.0)], {"S002/USDT:USDT": sl.BarsV2.synthetic(2.05, 2.1, 2.0, 2.02, 1)})
    assert closing.fills[0].qty == pytest.approx(-hour.fills[0].qty) and quad.spot_qty["S002/USDT:USDT"] == 0.0 and closing.identity_error <= 1e-10
    with pytest.raises(ValueError, match="腿集合"):
        _ledger(sl.MODE_TAKER, legs=("cta",))


# ======================================================================================
# 四、哈希链：只追加、绑定、防篡改
# ======================================================================================
def _records(n: int, legs: tuple[str, ...] = cf.LEGS_PERP) -> list[dict]:
    out = []
    for hour in range(n):
        block = {"equity_prev": 1000.0 + hour, "equity_close": 1001.0 + hour, "mark_pnl": 1.0, "spot_pnl": 0.0, "funding_pnl": 0.0, "fees": 0.0, "identity_error": 0.0,
                 "gross_exposure": 500.0, "n_maker": 1, "n_taker": 0, "fills": [], "rejects": [], "legs": {leg: sl.LegBlockV2(price_pnl=1.0 / len(legs)).as_dict() for leg in legs}}
        out.append({"utc_ts": (T0 + hour * HOUR).isoformat(), "a": block, "b": {**block, "equity_close": 1002.0 + hour}})
    return out


def test_hash_chain_is_append_only_bound_to_manifest_and_snapshot_and_refuses_tampering(tmp_path: Path):
    expect = {"manifest_sha256": "m" * 64, "config_snapshot_sha256": "s" * 64, "legs_enabled": list(cf.LEGS_PERP)}
    path = tmp_path / rp.LEDGER_NAME
    first = rp.update_ledger_v2(path, _records(3), expect=expect)
    assert first == {"n_existing": 0, "n_appended": 3, "n_records": 3, "last_hash": rp.record_hash({"schema_version": 2, **rp.clean(_records(3)[2]), **expect}, rp.record_hash({"schema_version": 2, **rp.clean(_records(3)[1]), **expect}, rp.record_hash({"schema_version": 2, **rp.clean(_records(3)[0]), **expect}, rp.GENESIS)))}
    again = rp.update_ledger_v2(path, _records(5), expect=expect)  # 前 3 条逐条一致、只追加 2 条
    assert (again["n_existing"], again["n_appended"], again["n_records"]) == (3, 2, 5) and again["last_hash"] != first["last_hash"]
    assert rp.update_ledger_v2(path, _records(5), expect=expect)["n_appended"] == 0  # 幂等
    chain = rp.verify_chain_v2(path.read_text(encoding="utf-8"), expect=expect)
    assert len(chain) == 5 and chain[0]["prev_hash"] == rp.GENESIS and all(r["schema_version"] == 2 and r["manifest_sha256"] == "m" * 64 for r in chain)
    with pytest.raises(RuntimeError, match="比已有日志.*短"):
        rp.update_ledger_v2(path, _records(4), expect=expect)
    with pytest.raises(RuntimeError, match="与当前冻结 / 快照不符"):
        rp.verify_chain_v2(path.read_text(encoding="utf-8"), expect={**expect, "manifest_sha256": "x" * 64})
    with pytest.raises(RuntimeError, match="legs_enabled 与当前配置不符"):
        rp.verify_chain_v2(path.read_text(encoding="utf-8"), expect={**expect, "legs_enabled": list(cf.LEGS_QUAD)})
    changed = _records(5)
    changed[2]["a"]["equity_close"] = 9999.0
    with pytest.raises(RuntimeError, match="与已有日志不一致"):
        rp.update_ledger_v2(path, changed, expect=expect)
    text = path.read_text(encoding="utf-8")
    i = text.index("1001.0")
    path.write_text(text[:i] + "1001.1" + text[i + len("1001.0"):], encoding="utf-8", newline="\n")  # 篡改 1 字节
    with pytest.raises(RuntimeError, match="哈希链对不上"):
        rp.verify_chain_v2(path.read_text(encoding="utf-8"), expect=expect)
    assert "1002.0" in text and rp.clean({"x": float("nan"), "y": np.float64(1.5), "z": np.int64(2)}) == {"x": None, "y": 1.5, "z": 2}


def test_status_markdown_renders_three_or_four_pillars_from_the_same_json(tmp_path: Path):
    expect = {"manifest_sha256": "m" * 64, "config_snapshot_sha256": "s" * 64, "legs_enabled": list(cf.LEGS_PERP)}
    rp.update_ledger_v2(tmp_path / "perp.jsonl", _records(6), expect=expect)
    chain = rp.verify_chain_v2((tmp_path / "perp.jsonl").read_text(encoding="utf-8"), expect=expect)
    status = rp.build_status_v2(chain, config=_load("q_v3_perp_k1000").as_dict(), manifest_sha256="m" * 64, config_snapshot_sha256="s" * 64)
    text = rp.status_markdown_v2(status)
    assert "纯永续 3 支柱" in text and "| cta |" in text and "| ai |" in text and "carry" not in text
    assert status["identity_max_abs_error"] == 0.0 and status["maker_fill_rate_b"] is None and status["rejected_by_symbol"] == {rp.A_LABEL: {}, rp.B_LABEL: {}}
    assert set(status["legs"][rp.A_LABEL]) == set(cf.LEGS_PERP) and json.loads(json.dumps(status)) == status  # 同源 JSON 可序列化
    assert_gfm_tables(text)
    quad_expect = {**expect, "legs_enabled": list(cf.LEGS_QUAD)}
    rp.update_ledger_v2(tmp_path / "quad.jsonl", _records(6, cf.LEGS_QUAD), expect=quad_expect)
    quad_chain = rp.verify_chain_v2((tmp_path / "quad.jsonl").read_text(encoding="utf-8"), expect=quad_expect)
    quad_status = rp.build_status_v2(quad_chain, config=_load("q_v3_k2000").as_dict(), manifest_sha256="m" * 64, config_snapshot_sha256="s" * 64)
    quad_text = rp.status_markdown_v2(quad_status)
    assert "4 支柱" in quad_text and "| carry |" in quad_text and set(quad_status["legs"][rp.A_LABEL]) == set(cf.LEGS_QUAD)
    assert_gfm_tables(quad_text)


# ======================================================================================
# 五、冻结契约：lgbm / mlp / blend、哈希与特征列、max(train_ts) < sealed_from、拒绝覆写
# ======================================================================================
def _tiny_members(folder: Path, *, train_max_ts: dt.datetime) -> tuple[fz.MemberV2, fz.MemberV2]:
    rng = np.random.default_rng(0)
    tab = rng.normal(size=(600, 28))
    y = tab[:, 0] * 0.01 + rng.normal(0, 0.001, 600)
    lgbm = tr.fit_predict_lgbm(tab, y, np.arange(400), np.arange(400, 500), np.arange(500, 600), tr.LgbmParams(n_estimators=20, early_stopping_rounds=5), 42, label_clip=0.25, return_model=True).model
    scaler_identity = fz.ScalerV2(median=np.zeros(28), mean=np.zeros(28), std=np.ones(28), clip=np.inf, all_nan=None)
    a = fz.freeze_member(folder, kind="lgbm", name="lgbm_a", model=lgbm, scaler=scaler_identity, feature_names=tuple(ds.TABLE_FEATURES), train_max_ts=train_max_ts, source_run="unit")
    net = mlp.build_mlp(mlp.MLP_MULTITASK, mlp.MlpParams(hidden1=8, hidden2=4, dropout=0.0), in_features=28)
    scaler = fz.ScalerV2(median=np.zeros(28), mean=np.zeros(28), std=np.ones(28), clip=5.0, all_nan=None, target_mu=0.001, target_std=0.02)
    b = fz.freeze_member(folder, kind="mlp_multitask", name="mlp_b", model=net, scaler=scaler, feature_names=tuple(ds.TABLE_FEATURES), train_max_ts=train_max_ts, source_run="unit",
                         params={"hidden1": 8, "hidden2": 4, "dropout": 0.0})
    return a, b


def test_freeze_contract_verifies_hashes_features_and_the_seal_and_refuses_overwrite(tmp_path: Path):
    pytest.importorskip("torch")  # 返工 P2：冻结成员里有 mlp_multitask（models_mlp.build_mlp 惰性导入 torch；Gate 1 环境实跑、不跳过）
    from src.indep_ai import dataset as ds

    seal = dt.datetime(2026, 6, 1, tzinfo=UTC)
    folder = tmp_path / "frozen_v2"
    a, b = _tiny_members(folder, train_max_ts=dt.datetime(2024, 8, 1, tzinfo=UTC))
    frozen = fz.save_frozen_v2(folder, sealed_from=seal, model_kind="blend", members=(a, b), weights=(0.5, 0.5))
    assert frozen.manifest_sha256 == fz.manifest_hash(frozen.body) and frozen.in_features == 28 and frozen.members == (a, b)
    loaded = fz.load_frozen_v2(folder, sealed_from=seal, expect_features=tuple(ds.TABLE_FEATURES))
    assert loaded == frozen
    with pytest.raises(RuntimeError, match="拒绝覆写"):
        fz.save_frozen_v2(folder, sealed_from=seal, model_kind="blend", members=(a, b), weights=(0.5, 0.5))
    # 训练窗右端不早于封存起点：save 与 load 都拒绝
    late = tmp_path / "late"
    la, lb = _tiny_members(late, train_max_ts=dt.datetime(2026, 6, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="不早于封存起点"):
        fz.save_frozen_v2(late, sealed_from=seal, model_kind="blend", members=(la, lb), weights=(0.5, 0.5))
    with pytest.raises(RuntimeError, match="封存起点.*不符"):
        fz.load_frozen_v2(folder, sealed_from=dt.datetime(2027, 1, 1, tzinfo=UTC))
    # 读回时同样硬断言：把清单里成员的 train_max_ts 改到封存起点之后并重算清单哈希（自洽的伪造清单）→ 拒绝
    forged = tmp_path / "forged"
    shutil.copytree(folder, forged, ignore=shutil.ignore_patterns("manifest_v2.json"))
    fa = fz.MemberV2(**{**a.__dict__, "train_max_ts": "2026-07-01T00:00:00+00:00"})
    body = {**frozen.body, "members": [fa.as_dict(), b.as_dict()]}
    body.pop("manifest_sha256")
    body["manifest_sha256"] = fz.manifest_hash(body)
    (forged / fz.MANIFEST_NAME).write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="不早于封存起点"):
        fz.load_frozen_v2(forged, sealed_from=seal)
    # 防篡改：模型文件改 1 字节、缩放器改 1 字节、清单改 1 字节、特征列不符
    tampered = tmp_path / "tampered"
    shutil.copytree(folder, tampered)
    model_file = tampered / a.model_file
    raw = bytearray(model_file.read_bytes())
    raw[-1] ^= 1
    model_file.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="SHA-256 不符"):
        fz.load_frozen_v2(tampered, sealed_from=seal)
    tampered2 = tmp_path / "tampered2"
    shutil.copytree(folder, tampered2)
    manifest = tampered2 / fz.MANIFEST_NAME
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace('"in_features": 28', '"in_features": 27'), encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError, match="清单哈希不符"):
        fz.load_frozen_v2(tampered2, sealed_from=seal)
    with pytest.raises(RuntimeError, match="特征列清单与期望不一致"):
        fz.load_frozen_v2(folder, sealed_from=seal, expect_features=("x",) * 28)
    # 成员类别 / 权重与契约不符（文件齐全的新目录）
    other = tmp_path / "other"
    oa, ob = _tiny_members(other, train_max_ts=dt.datetime(2024, 8, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="恰是一个同类别成员"):
        fz.save_frozen_v2(other, sealed_from=seal, model_kind="lgbm", members=(oa, ob))
    with pytest.raises(ValueError, match="50 / 50"):
        fz.save_frozen_v2(other, sealed_from=seal, model_kind="blend", members=(oa, ob), weights=(0.6, 0.4))
    with pytest.raises(ValueError, match="model_kind 只能是"):
        fz.save_frozen_v2(other, sealed_from=seal, model_kind="catboost", members=(oa,))
    with pytest.raises(RuntimeError, match="没有冻结清单"):
        fz.load_frozen_v2(tmp_path / "nowhere")


def test_frozen_prediction_matches_the_trainers_and_the_blend_is_the_registered_cs_zscore(tmp_path: Path):
    pytest.importorskip("torch")  # 返工 P2：MLP 成员推理依赖可选的 torch（Gate 1 环境实跑、不跳过）
    seal = dt.datetime(2026, 6, 1, tzinfo=UTC)
    a, b = _tiny_members(tmp_path, train_max_ts=dt.datetime(2024, 8, 1, tzinfo=UTC))
    frozen = fz.save_frozen_v2(tmp_path, sealed_from=seal, model_kind="blend", members=(a, b), weights=(0.5, 0.5))
    rng = np.random.default_rng(1)
    tab = rng.normal(size=(120, 28))
    tab[3, 7] = np.nan
    hour = np.repeat(np.arange(10), 12)
    models = {m.name: fz.MemberModelV2(frozen, m) for m in frozen.members}
    lgbm_pred, mlp_pred = models["lgbm_a"].predict(tab), models["mlp_b"].predict(tab)
    assert np.isfinite(lgbm_pred).all() and np.isfinite(mlp_pred).all() and np.array_equal(lgbm_pred[:1], models["lgbm_a"].predict(tab[:1]))  # 回读的文本模型逐位稳定
    assert abs(models["mlp_b"].scaler.transform(tab)[3, 7]) < 1e-12 and np.isfinite(models["mlp_b"].scaler.transform(tab)).all()  # 缺失单元格按中位数 0 填补后标准化仍是 0
    rows, blended, _ = bld.blend_group(hour, lgbm_pred, mlp_pred)
    out = fz.predict_frozen(frozen, tab, hour, models=models)
    assert np.array_equal(out[rows], blended) and np.isnan(out[np.setdiff1d(np.arange(120), rows)]).all() and out.shape == (120,)
    with pytest.raises(ValueError, match="输入宽度"):
        fz.predict_frozen(frozen, tab[:, :27], hour, models=models)
    single_dir = tmp_path / "single_lgbm"
    shutil.copytree(tmp_path, single_dir, ignore=shutil.ignore_patterns("manifest_v2.json"))
    single = fz.save_frozen_v2(single_dir, sealed_from=seal, model_kind="lgbm", members=(fz.MemberV2(**{**a.__dict__}),))
    assert np.array_equal(fz.predict_frozen(single, tab, hour), lgbm_pred)  # 单成员：就是它自己的预测


# ======================================================================================
# 六、离线冒烟闭环（两份模板）：freeze_v2 → replay → ledger_v2.jsonl → --replay-booked → verify_chain
# ======================================================================================
@pytest.fixture(scope="module")
def smokes(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    root = REPO_ROOT / "outputs" / "_p34_paper_v2_test"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    out = {}
    for name in CONFIGS:
        cfg = _load(name)
        out[name] = runner.run_smoke(cfg, root / name, n_hours=48)
    yield out
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.slow
def test_offline_smoke_closed_loop_for_both_templates_then_replay_booked_and_tamper(smokes: dict[str, dict]):
    for name, result in smokes.items():
        cfg = _load(name)
        status = result["status"]
        assert result["n_hours"] == 48 and result["booked"] == {"n_existing": 0, "n_appended": 48, "n_records": 48, "last_hash": status["last_hash"]}
        assert status["identity_max_abs_error"] <= 1e-10 and status["legs_enabled"] == list(cfg.legs_enabled) and status["manifest_sha256"] == result["frozen"]["manifest_sha256"]
        assert status["legs"][rp.A_LABEL].keys() == set(cfg.legs_enabled) and status["n_hours"] == 48
        assert (Path(result["workspace"]) / rp.LEDGER_NAME).is_file() and (Path(result["workspace"]) / cf.SNAPSHOT_NAME).is_file()
        assert json.loads((Path(result["workspace"]) / rp.STATUS_JSON).read_text(encoding="utf-8"))["last_hash"] == status["last_hash"]
        assert_gfm_tables((Path(result["workspace"]) / rp.STATUS_MD).read_text(encoding="utf-8"))
        assert result["frozen"]["in_features"] == 28 and result["frozen"]["model_kind"] == "blend"
        frozen = fz.load_frozen_v2(Path(result["workspace"]) / "frozen_v2", sealed_from=cfg.sealed_from)
        assert all(dt.datetime.fromisoformat(m.train_max_ts) < cfg.sealed_from for m in frozen.members)  # max(train_ts) < sealed_from
        assert (rp.A_LABEL in status["accounts"]) and status["accounts"][rp.A_LABEL]["gross_exposure_last"] >= 0
    perp, quad = smokes["q_v3_perp_k1000"]["status"], smokes["q_v3_k2000"]["status"]
    assert "carry" not in perp["legs"][rp.A_LABEL] and "carry" in quad["legs"][rp.A_LABEL] and quad["legs"][rp.A_LABEL]["carry"]["spot_pnl"] != 0.0
    assert perp["maker_fill_rate_b"] is not None and 0.0 <= perp["maker_fill_rate_b"] <= 1.0
    for name in CONFIGS:
        cfg = _load(name)
        ws = Path(smokes[name]["workspace"])
        replayed = runner.replay_booked(cfg, ws)
        assert replayed == {"workspace": ws.as_posix(), "n_booked": 48, "n_matched": 48, "appended": 0, "last_hash": smokes[name]["status"]["last_hash"], "manifest_sha256": smokes[name]["frozen"]["manifest_sha256"]}
        assert runner.verify_chain(cfg, ws)["ok"] and len((ws / rp.LEDGER_NAME).read_text(encoding="utf-8").splitlines()) == 48  # 零追加
        # 篡改 1 字节即拒；改过的配置与账本绑定的快照不符即拒
        tampered = ws.parent / f"{name}_tampered"
        shutil.copytree(ws, tampered)
        ledger = tampered / rp.LEDGER_NAME
        text = ledger.read_text(encoding="utf-8")
        i = text.index("equity_close") + len('"equity_close":')
        ledger.write_text(text[:i] + ("9" if text[i] != "9" else "8") + text[i + 1:], encoding="utf-8", newline="\n")
        with pytest.raises(RuntimeError, match="哈希链对不上"):
            runner.verify_chain(cfg, tampered)
        with pytest.raises(RuntimeError, match="哈希链对不上"):
            runner.replay_booked(cfg, tampered)
        shutil.rmtree(tampered)
        changed = dataclasses.replace(cfg, capital=cfg.capital + 1.0)
        with pytest.raises(RuntimeError, match="配置改过"):
            runner.bound_snapshot_sha(changed, ws)
        assert cf.load_yaml_v2(CONFIGS[name]) == cfg


@pytest.mark.slow
def test_cli_modes_run_the_closed_loop_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_paper_v2", CLI)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    ws = REPO_ROOT / "outputs" / "_p34_paper_v2_test_cli"
    if ws.exists():
        shutil.rmtree(ws)
    args = ["--config", str(CONFIGS["q_v3_perp_k1000"]), "--workspace", str(ws)]
    assert module.main([*args, "--smoke-test", "--hours", "30"]) == 0
    assert module.main([*args, "--replay-booked"]) == 0 and module.main([*args, "--verify-chain"]) == 0
    assert "[replay-booked] 30 条" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        module.main([*args, "--smoke-test", "--verify-chain"])  # 互斥
    shutil.rmtree(ws)




# ======================================================================================
# 十、交付门禁的 K_PAPER_V2_34 现场核验（入口 scripts/compare_phase34.py；五项全过 + 故障注入 fail-closed）与 src/paper 0 字节变动的 git 核验
# ======================================================================================
from src.joint import compare_p34 as cp34  # noqa: E402
from scripts import compare_phase34 as entry  # noqa: E402


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_legacy_paper_untouched_reads_git_and_catches_a_changed_file(tmp_path: Path):
    assert entry.legacy_paper_untouched(REPO_ROOT)["ok"] is True  # 本仓库：相对分支起点 ff2ddf2 与工作树都没有 src/paper 的改动
    repo = tmp_path / "repo"
    (repo / "src" / "paper").mkdir(parents=True)
    (repo / "src" / "paper" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    assert entry.legacy_paper_untouched(repo, base=base)["ok"] is True
    (repo / "src" / "paper" / "__init__.py").write_text("x = 2\n", encoding="utf-8")
    touched = entry.legacy_paper_untouched(repo, base=base)
    assert touched["ok"] is False and "__init__.py" in touched["diff_vs_base"] and "M src/paper/__init__.py" in touched["status_porcelain"]
    (repo / "reports" / "paper").mkdir(parents=True)
    (repo / "reports" / "paper" / "q1_guard_status.md").write_text("x\n", encoding="utf-8")
    assert "reports/paper" in entry.legacy_paper_untouched(repo, base=base)["status_porcelain"]  # 既有模拟盘的报告目录同样不许碰


@pytest.mark.slow
def test_compare_gate_runs_the_five_live_checks_and_fault_injection_fails_closed(monkeypatch: pytest.MonkeyPatch):
    root = REPO_ROOT / "outputs" / "_p34_paper_v2_test_compare"
    if root.exists():
        shutil.rmtree(root)
    gate = entry.paper_v2_gate(REPO_ROOT, smoke_root=root)
    try:
        assert gate["passed"] and gate["n_passed"] == 5 and gate["n_checks"] == 5 and not gate.get("unavailable")
        assert set(gate["smokes"]) == {"q_v3_perp_k1000", "q_v3_k2000"} and gate["identity_worst"] <= 1e-10
        for item in gate["smokes"].values():
            assert item["closed_loop_ok"] and item["identity_ok"] and item["replay_booked"]["idempotent"] and item["n_hours"] == entry.PAPER_V2_SMOKE_HOURS == 48
            assert all(item["tamper"][key] for key in ("chain_1_byte_refused", "replay_refused", "frozen_member_1_byte_refused", "changed_config_refused"))
            assert all(stamp < item["sealed_from"] for stamp in item["train_max_ts"])
        assert not (root / "q_v3_perp_k1000_tampered").exists() and not (root / "q_v3_k2000_forged").exists()  # 篡改副本用完即删
        # 故障注入：安全扫描报违规 → ① FAIL；src/paper 有改动 → ② FAIL；五项各自独立判定、不互相掩盖
        from src.paper_v2 import safety as pv_safety

        monkeypatch.setattr(pv_safety, "scan_sources", lambda sources, **kwargs: ["runner_v2.py 出现了禁止的记号 'hmac'"])
        bad = entry.paper_v2_gate(REPO_ROOT, smoke_root=root)
        assert [c["ok"] for c in bad["checks"]] == [False, True, True, True, True] and bad["n_passed"] == 4 and not bad["passed"]
        monkeypatch.undo()
        monkeypatch.setattr(entry, "legacy_paper_untouched", lambda root, base=cp34.P34_BASE_COMMIT: {"ok": False, "base": base, "diff_vs_base": "M src/paper/x.py", "diff_vs_head": "", "status_porcelain": ""})
        bad = entry.paper_v2_gate(REPO_ROOT, smoke_root=root)
        assert [c["ok"] for c in bad["checks"]] == [True, False, True, True, True] and "src/paper/x.py" in bad["checks"][1]["value"]["diff_vs_base"]
        # 联合层的对比模块必须接收现场核验结果：strict 下不传即拒绝
        with pytest.raises(ValueError, match="现场核验"):
            cp34.build_p34_report(REPO_ROOT, gate_1="unknown", paper_gate=None)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ======================================================================================
# 九、返工单（REWORK）P0-2：paper_v2 四处真实工程缺陷的失败证明
#    P0-2a 空头预算再分配死代码；P0-2b 跨支柱预算串联；P0-2c 加仓按总名义判 + 参考价偷读当小时 open；
#    P0-2d Carry 回退撮合现货时点错位 + safe_workspace 相对路径 + legacy_paper_untouched 漏查已提交的 reports/paper。
# ======================================================================================
_BTC, _SOL, _ETH, _S002 = "BTC/USDT:USDT", "SOL/USDT:USDT", "ETH/USDT:USDT", "S002/USDT:USDT"
_P34_FILTERS = {s: xf.filter_for("binance_usdm", s) for s in (_BTC, _SOL, _ETH, _S002)}


def _afford(orders: list[sl.OrderV2], mode: str, held: dict[tuple[str, str], float] | None = None) -> tuple[list[sl.OrderV2], list[sl.RejectV2]]:
    return sl.apply_affordability(orders, equity=1000.0, price_of=lambda s: 50_000.0 if s == _BTC else 2.0, filter_of=_P34_FILTERS.__getitem__, mode=mode,
                                  max_single_weight=0.15, position_weight=held or {})


def test_rework_short_side_skipped_budget_goes_to_the_same_leg_shorts():
    """P0-2a：BTC −0.08（$80 < M = $100）被跳过 → 同腿同侧 SOL −0.06 增至 −0.14。修复前 ``freed`` 带符号：空头侧恒 ≤ 0 被 ``continue``，预算永远 0 分配。"""
    orders = [sl.OrderV2(0, "ai", _BTC, -0.08), sl.OrderV2(0, "ai", _SOL, -0.06)]
    kept, rejects = _afford(orders, bt.AFFORD_REALLOC)
    assert [(o.leg, o.symbol, o.target_weight) for o in kept] == [("ai", _SOL, pytest.approx(-0.14))]
    assert [(r.symbol, r.reason, r.notional) for r in rejects] == [(_BTC, "afford_skip", pytest.approx(80.0))]
    assert [o.target_weight for o in _afford(orders, bt.AFFORD_SKIP)[0]] == [-0.06]  # skip_unaffordable 不再分配


def test_rework_reallocation_stays_inside_each_leg_and_side():
    """P0-2b：按 ``(leg, side)`` 分腿独立同侧再分配——跳过 CTA 的 BTC +0.08，AI 腿的 SOL +0.05 权重 0 变化（修复前被串到 +0.13）。"""
    orders = [sl.OrderV2(0, "cta", _BTC, 0.08), sl.OrderV2(0, "ai", _SOL, 0.05)]
    kept, rejects = _afford(orders, bt.AFFORD_REALLOC)
    assert [(o.leg, o.symbol, o.target_weight) for o in kept] == [("ai", _SOL, 0.05)] and [r.symbol for r in rejects] == [_BTC]
    # 同腿同侧才分：CTA 的 SOL 拿到 CTA 的 BTC 预算（+0.05 → +0.13）；AI 的 ETH 不动
    orders = [sl.OrderV2(0, "cta", _BTC, 0.08), sl.OrderV2(0, "cta", _SOL, 0.05), sl.OrderV2(0, "ai", _ETH, 0.05)]
    kept, _ = _afford(orders, bt.AFFORD_REALLOC)
    assert [(o.leg, o.symbol, o.target_weight) for o in kept] == [("cta", _SOL, pytest.approx(0.13)), ("ai", _ETH, 0.05)]
    # 多空各自独立：CTA 的空头 BTC 被跳过只分给同腿空头；同腿多头与另一条腿的空头都不动
    orders = [sl.OrderV2(0, "cta", _BTC, -0.08), sl.OrderV2(0, "cta", _SOL, 0.05), sl.OrderV2(0, "cta", _ETH, -0.06), sl.OrderV2(0, "ai", _S002, -0.06)]
    kept, _ = _afford(orders, bt.AFFORD_REALLOC)
    assert [(o.leg, o.symbol, round(o.target_weight, 6)) for o in kept] == [("cta", _SOL, 0.05), ("cta", _ETH, -0.14), ("ai", _S002, -0.06)]


def test_rework_same_side_add_is_judged_by_its_increment_not_the_total_target():
    """P0-2c：同向加仓检查实际增量——持有 +0.19、目标 +0.20（+$10 < $180 门槛）必须被拦；修复前按总名义 $200 放行。"""
    held = {("ai", _BTC): 0.19}
    kept, rejects = _afford([sl.OrderV2(0, "ai", _BTC, 0.20)], bt.AFFORD_SKIP, held)
    assert kept == [] and [(r.symbol, r.reason, r.notional) for r in rejects] == [(_BTC, "afford_skip", pytest.approx(10.0))]
    assert _afford([sl.OrderV2(0, "ai", _BTC, 0.30)], bt.AFFORD_SKIP, held)[0] != []  # 增量 $110 ≥ 门槛 → 放行
    assert _afford([sl.OrderV2(0, "ai", _BTC, 0.10)], bt.AFFORD_SKIP, held)[0] != []  # 减仓永不拦
    assert _afford([sl.OrderV2(0, "ai", _BTC, -0.05)], bt.AFFORD_SKIP, held)[0] != []  # 反手：账本只精确平旧仓，不拦
    assert _afford([sl.OrderV2(0, "ai", _BTC, 0.15)], bt.AFFORD_SKIP)[0] != [] and _afford([sl.OrderV2(0, "ai", _BTC, 0.05)], bt.AFFORD_SKIP)[1] != []  # 空仓新开照旧按全额
    # 再分配给同向加仓的幸存者时单币仍封顶 max_single_weight，且封顶后的目标本身仍可执行
    kept, _ = _afford([sl.OrderV2(0, "cta", _BTC, 0.08), sl.OrderV2(0, "cta", _SOL, 0.12)], bt.AFFORD_REALLOC, {("cta", _SOL): 0.10})
    assert kept[0].target_weight == pytest.approx(0.15) and abs(kept[0].target_weight - 0.10) * 1000.0 >= 5.0


def test_rework_reference_price_is_the_last_closed_close_never_the_current_open():
    """P0-2c：``price_of`` 只用严格早于本小时的有效收盘价（``prev_close``），绝不读 ``bars[symbol].open``；没有历史收盘价时无法判定、保持原流程。"""
    seed = {_BTC: sl.BarsV2(30_000.0, 30_100.0, 29_900.0, 30_000.0, 0)}
    order = [sl.OrderV2(1, "ai", _BTC, 0.11)]  # $110：若偷读 open = 50,000 → M = 100 放行；按因果参考价 30,000 → M = ceil(100 / 30) × 30 = 120 → 跳过
    ledger = _ledger(sl.MODE_TAKER, capital=1000.0, affordability_mode=bt.AFFORD_SKIP)
    ledger.on_hour(0, [], seed)  # 第 0 小时无指令：只是让上一小时收盘价 30,000 进历史
    assert ledger.prev_close == {_BTC: 30_000.0}
    hour = ledger.on_hour(1, order, {_BTC: sl.BarsV2(50_000.0, 50_100.0, 49_900.0, 50_000.0, 1)})
    assert hour.fills == [] and [(r.symbol, r.reason, r.notional) for r in hour.rejects] == [(_BTC, "afford_skip", 110.0)]
    # 篡改当小时 open：裁决 0 变化
    poisoned = _ledger(sl.MODE_TAKER, capital=1000.0, affordability_mode=bt.AFFORD_SKIP)
    poisoned.on_hour(0, [], seed)
    other = poisoned.on_hour(1, order, {_BTC: sl.BarsV2(1.0, 50_100.0, 0.5, 50_000.0, 1)})
    assert other.fills == [] and [(r.symbol, r.reason) for r in other.rejects] == [(_BTC, "afford_skip")]
    # 缺线的小时不更新历史：第 1 小时缺线、第 2 小时决策仍用第 0 小时的收盘价
    gapped = _ledger(sl.MODE_TAKER, capital=1000.0, affordability_mode=bt.AFFORD_SKIP)
    gapped.on_hour(0, [], seed)
    gapped.on_hour(1, [], {})
    assert gapped.prev_close == {_BTC: 30_000.0}
    assert gapped.on_hour(2, order, {_BTC: sl.BarsV2(50_000.0, 50_100.0, 49_900.0, 50_000.0, 2)}).fills == []
    # 第一小时没有历史收盘价：无法判定、保持原流程——交由离散裁决按 min_notional 拒，不记 afford_skip
    fresh = _ledger(sl.MODE_TAKER, capital=1000.0, affordability_mode=bt.AFFORD_SKIP)
    first = fresh.on_hour(0, [sl.OrderV2(0, "ai", _BTC, 0.05)], {_BTC: sl.BarsV2(50_000.0, 50_100.0, 49_900.0, 50_050.0, 0)})
    assert [(r.symbol, r.reason) for r in first.rejects] == [(_BTC, "min_notional")] and first.fills == []


def test_rework_carry_spot_leg_fills_at_the_same_print_as_the_perp_leg():
    """P0-2d：``MODE_VIP0`` 未击穿回退（永续按 ``close`` + Taker 成交）时，Carry 现货配对腿同时按 ``spot_close`` 成交并同口径计入 ``spot_pnl``；
    击穿成交（Maker）时仍按 ``spot_open``；会计恒等式 <= 1e-10。"""
    perp = "S002/USDT:USDT"
    quad = _ledger(sl.MODE_VIP0, legs=cf.LEGS_QUAD)
    fallback = sl.BarsV2.synthetic(2.0, 2.0, 1.9, 2.05, 0)  # Carry 卖永续：high == open 未击穿 → 按 close 回退
    hour = quad.on_hour(0, [sl.OrderV2(0, "carry", perp, -0.05)], {perp: fallback})
    fill = hour.fills[0]
    assert fill.how == "taker_close" and fill.price == 2.05
    assert quad.spot_cost[perp] / -fill.qty == pytest.approx(fallback.spot_close)  # 修复前：spot_open（与永续腿不在同一时点成交）
    assert hour.by_leg["carry"].spot_pnl == pytest.approx(0.0) and hour.identity_error <= 1e-10  # 同一时点成交、同一收盘价盯市：当小时现货盯市损益为 0
    maker = _ledger(sl.MODE_VIP0, legs=cf.LEGS_QUAD)
    touched = sl.BarsV2.synthetic(2.0, 2.1, 1.9, 2.05, 1)  # high > open：卖单严格击穿 → Maker 按 open 成交
    hour = maker.on_hour(0, [sl.OrderV2(0, "carry", perp, -0.05)], {perp: touched})
    assert hour.fills[0].how == "maker" and hour.fills[0].price == 2.0
    assert maker.spot_cost[perp] / -hour.fills[0].qty == pytest.approx(touched.spot_open) and hour.by_leg["carry"].spot_pnl != 0.0 and hour.identity_error <= 1e-10
    # 账本 A（全部按开盘价）不受影响
    taker = _ledger(sl.MODE_TAKER, legs=cf.LEGS_QUAD)
    hour = taker.on_hour(0, [sl.OrderV2(0, "carry", perp, -0.05)], {perp: fallback})
    assert taker.spot_cost[perp] / -hour.fills[0].qty == pytest.approx(fallback.spot_open) and hour.identity_error <= 1e-10


def test_rework_safe_workspace_resolves_a_relative_path_against_the_repo_root_not_the_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P0-2d：``safe_workspace`` 对相对路径先拼 ``root`` 再 ``resolve()``，不依赖 ``os.getcwd()``。"""
    monkeypatch.chdir(tmp_path)
    ws = cf.safe_workspace(Path("outputs/_paper_v2/q_v3_perp_k1000"), root=REPO_ROOT)
    assert ws == (REPO_ROOT / "outputs" / "_paper_v2" / "q_v3_perp_k1000").resolve()
    assert cf.safe_workspace(Path("outputs/_paper_v2/x"), root=tmp_path) == (tmp_path / "outputs" / "_paper_v2" / "x").resolve()
    with pytest.raises(ValueError, match="既有模拟盘目录"):
        cf.safe_workspace(Path("outputs/paper_q1_guard/ledger"), root=REPO_ROOT)
    with pytest.raises(ValueError, match="必须落在仓库内"):
        cf.safe_workspace(Path("../elsewhere/x"), root=tmp_path)


def test_rework_legacy_paper_untouched_catches_a_committed_change_under_reports_paper(tmp_path: Path):
    """P0-2d：``legacy_paper_untouched`` 的两道 ``git diff --stat`` 必须同时盯 ``src/paper`` 与 ``reports/paper``——已提交的改动（工作树干净）同样 ok == False。"""
    repo = tmp_path / "repo"
    (repo / "src" / "paper").mkdir(parents=True)
    (repo / "reports" / "paper").mkdir(parents=True)
    (repo / "src" / "paper" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "reports" / "paper" / "q1_guard_status.md").write_text("a\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    assert entry.legacy_paper_untouched(repo, base=base)["ok"] is True
    (repo / "reports" / "paper" / "q1_guard_status.md").write_text("b\n", encoding="utf-8")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-am", "touch reports/paper")
    touched = entry.legacy_paper_untouched(repo, base=base)
    assert touched["ok"] is False and "reports/paper" in touched["diff_vs_base"] and touched["status_porcelain"] == ""  # 修复前：diff 只盯 src/paper → ok True
    (repo / "reports" / "paper" / "new.md").write_text("n\n", encoding="utf-8")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "add reports/paper/new.md")
    assert "reports/paper" in entry.legacy_paper_untouched(repo, base=base)["diff_vs_base"]
    (repo / "src" / "paper" / "__init__.py").write_text("x = 2\n", encoding="utf-8")  # 工作树里的未提交改动照旧由 status 抓到
    dirty = entry.legacy_paper_untouched(repo, base=base)
    assert dirty["ok"] is False and "src/paper" in dirty["status_porcelain"]
