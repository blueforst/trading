"""【联合统一账户层 · 阶段三十三 Track 1B · 币安 U 本位永续逐币交易所过滤器】静态确定性规格表与查表函数
（docs/PHASE33_REGISTER.md 口径 K33-3；零外网请求、纯函数、不导入任何分支模块）。

两套事前锁定的规格档（键为核心里写下的 ``BTC/USDT:USDT`` 形式，另支持省略 ``USDT/USDT:USDT`` 后缀的 ``BTCUSDT`` 规范化映射）：

* ``binance_usdm``（基准实盘档）：``BTC 100 U / 0.001``、``ETH 20 U / 0.001``、Top 22 主流永续的真实步长，其余未列名合约默认
  ``min_notional = 5.0``、``qty_step = None``（只做最小名义过滤，不做步长取整）；
* ``binance_usdm_u10``（保守压力档）：同 ``binance_usdm`` 的步长，所有 ``min_notional < 10.0`` 的山寨币统一抬到 ``10.0 U``
  （``BTC 100 U`` / ``ETH 20 U`` 不变）。

数据类 ``SymbolFilter(min_notional, qty_step)`` 不可变；``resolve_filter(profile, symbol)`` 返回该合约在档案里的过滤器（未知合约走档案的
默认值）。本模块只被联合层与测试导入；独立 AI 线通过 ``duck-typed`` 的 ``symbol_filters`` 映射使用同一份数据，不导入本模块
（五分支 AST 隔离禁止 ``src.indep_ai`` 导入联合层）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "SymbolFilter", "PROFILES", "BINANCE_USDM_FILTERS", "BINANCE_USDM_U10_FILTERS", "DEFAULT_FILTERS",
    "normalize_symbol", "filter_for", "resolve_filter", "profile_filters", "check_profile",
]

# 两档档案的默认值（未列名合约）：基准档最小名义 5 U、无步长；压力档把未列名合约的最小名义抬到 10 U
_DEFAULT_MIN_NOTIONAL = 5.0
_U10_DEFAULT_MIN_NOTIONAL = 10.0


@dataclass(frozen=True)
class SymbolFilter:
    """一笔订单在某个合约上要过的交易所过滤器：最小名义（USDT）与数量步长（``qty_step = None`` = 不取整）。"""

    min_notional: float = _DEFAULT_MIN_NOTIONAL
    qty_step: float | None = None

    def __post_init__(self) -> None:
        if not (self.min_notional > 0.0) or self.min_notional != self.min_notional:
            raise ValueError(f"SymbolFilter.min_notional 必须 > 0，得到 {self.min_notional!r}")
        if self.qty_step is not None and not (self.qty_step > 0.0 and self.qty_step == self.qty_step):
            raise ValueError(f"SymbolFilter.qty_step 必须 > 0 或为 None，得到 {self.qty_step!r}")


# 基准实盘档（口径 K33-3）：BTC 100 U / 0.001、ETH 20 U / 0.001、Top 22 主流永续真实步长，其余默认 5 U / 无步长
_OVERRIDES: dict[str, tuple[float, float | None]] = {
    "BTC/USDT:USDT": (100.0, 0.001),
    "ETH/USDT:USDT": (20.0, 0.001),
    "BNB/USDT:USDT": (5.0, 0.01),
    "SOL/USDT:USDT": (5.0, 0.01),
    "BCH/USDT:USDT": (5.0, 0.001),
    "TAO/USDT:USDT": (5.0, 0.001),
    "LTC/USDT:USDT": (5.0, 0.01),
    "AAVE/USDT:USDT": (5.0, 0.01),
    "LINK/USDT:USDT": (5.0, 0.1),
    "AVAX/USDT:USDT": (5.0, 0.1),
    "UNI/USDT:USDT": (5.0, 0.1),
    "DOT/USDT:USDT": (5.0, 0.1),
    "APT/USDT:USDT": (5.0, 0.1),
    "NEAR/USDT:USDT": (5.0, 0.1),
    "XRP/USDT:USDT": (5.0, 1.0),
    "ADA/USDT:USDT": (5.0, 1.0),
    "DOGE/USDT:USDT": (5.0, 1.0),
    "TRX/USDT:USDT": (5.0, 1.0),
    "SUI/USDT:USDT": (5.0, 1.0),
    "TON/USDT:USDT": (5.0, 1.0),
    "WIF/USDT:USDT": (5.0, 1.0),
    "ENA/USDT:USDT": (5.0, 1.0),
}

BINANCE_USDM_FILTERS: dict[str, SymbolFilter] = {
    symbol: SymbolFilter(min_notional=min_notional, qty_step=qty_step) for symbol, (min_notional, qty_step) in _OVERRIDES.items()
}
# 保守压力档：同上的步长，所有 min_notional < 10 U 的山寨统一抬到 10 U（BTC 100 / ETH 20 不变）
BINANCE_USDM_U10_FILTERS: dict[str, SymbolFilter] = {
    symbol: SymbolFilter(min_notional=max(min_notional, _U10_DEFAULT_MIN_NOTIONAL) if symbol not in ("BTC/USDT:USDT", "ETH/USDT:USDT") else min_notional,
                         qty_step=qty_step)
    for symbol, (min_notional, qty_step) in _OVERRIDES.items()
}
DEFAULT_FILTERS: dict[str, SymbolFilter] = {
    "binance_usdm": SymbolFilter(_DEFAULT_MIN_NOTIONAL, None),
    "binance_usdm_u10": SymbolFilter(_U10_DEFAULT_MIN_NOTIONAL, None),
}
PROFILES: dict[str, dict[str, SymbolFilter]] = {
    "binance_usdm": BINANCE_USDM_FILTERS,
    "binance_usdm_u10": BINANCE_USDM_U10_FILTERS,
}
PROFILE_DEFAULTS: dict[str, SymbolFilter] = DEFAULT_FILTERS


def check_profile(profile: str | None) -> str | None:
    """档案名校验：``None`` 或 :data:`PROFILES` 之一；返回原值。"""
    if profile is None:
        return None
    if profile not in PROFILES:
        raise ValueError(f"交易所过滤器档案只能是 {sorted(PROFILES)} 之一或 None，得到 {profile!r}")
    return profile


def normalize_symbol(symbol: str) -> str:
    """合约名规范化成 ``BASE/USDT:USDT`` 形式：允许 ``BTCUSDT`` → ``BTC/USDT:USDT``、``BTC/USDT:USDT`` 原样、``BTC/USDT`` → ``BTC/USDT:USDT``。"""
    text = str(symbol).strip()
    if text.endswith("/USDT:USDT") or text.endswith("_USDT"):
        return text.replace("_USDT", "/USDT:USDT")
    if text.endswith("USDT") and "/" not in text:
        base = text[:-4]
        return f"{base}/USDT:USDT"
    if text.endswith("/USDT"):
        return f"{text}:USDT"
    return text


def filter_for(profile: str, symbol: str) -> SymbolFilter:
    """某合约在档案里的 :class:`SymbolFilter`（未列名 → 档案默认值）；``symbol`` 可写 ``BTC/USDT:USDT`` 或 ``BTCUSDT``。"""
    key = check_profile(profile)
    assert key is not None
    norm = normalize_symbol(symbol)
    table = PROFILES[key]
    if norm in table:
        return table[norm]
    return PROFILE_DEFAULTS[key]


def resolve_filter(profile: str, symbol: str) -> SymbolFilter:
    """别名（与 :func:`filter_for` 相同）。"""
    return filter_for(profile, symbol)


def profile_filters(profile: str) -> Mapping[str, SymbolFilter]:
    """整张档案表（只读映射，含全部登记合约；未列名合约由 :func:`filter_for` 的默认值负责）。"""
    key = check_profile(profile)
    assert key is not None
    return dict(PROFILES[key])
