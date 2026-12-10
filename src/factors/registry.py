"""因子注册表与截面预处理（实验层）。

* 因子注册表只登记名称、分组与说明；表达式由各因子模块提供（一期见 ``phase1_seed.py``）。
* 截面预处理在**单个时间戳内部**独立计算，不使用任何跨时间的统计量（AGENTS.md 铁律 1）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import polars as pl


@dataclass(frozen=True)
class FactorSpec:
    name: str
    group: str  # A 量价动量 / B 波动率与形态 / C 主动买卖 / D 资金费率
    description: str


class FactorRegistry:
    """因子注册表（名称 → 规格）。"""

    def __init__(self) -> None:
        self._specs: dict[str, FactorSpec] = {}

    def register(self, spec: FactorSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"因子重复注册: {spec.name}")
        self._specs[spec.name] = spec

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def resolve(self, names: Sequence[str] | str | None = None) -> list[str]:
        """``None`` / ``"all"`` / ``["all"]`` 表示全部已注册因子；单个字符串视为一个因子名；其余校验名称是否存在。"""
        wanted = [names] if isinstance(names, str) else list(names or [])
        if not wanted or wanted == ["all"]:
            return list(self._specs)
        unknown = [n for n in wanted if n not in self._specs]
        if unknown:
            raise ValueError(f"未注册的因子: {unknown}；可用因子: {list(self._specs)}")
        return list(dict.fromkeys(wanted))  # 去重且保持顺序

    def describe(self) -> pl.DataFrame:
        return pl.DataFrame(
            [
                {
                    "name": spec.name,
                    "group": spec.group,
                    "description": spec.description,
                }
                for spec in self._specs.values()
            ],
            schema={"name": pl.String, "group": pl.String, "description": pl.String},
            orient="row",
        )


REGISTRY = FactorRegistry()


def compute_factors(
    panel: pl.DataFrame,
    *,
    names: Sequence[str] | None = None,
    btc_symbol: str = "BTC/USDT:USDT",
) -> pl.DataFrame:
    """计算已注册因子，返回 ``(timestamp, symbol) + 因子列`` 的精简表（按 symbol, timestamp 排序）。

    Args:
        panel: 全市场 1H 面板（``timestamp`` 为 K 线开盘时间）；同一合约内需按时间升序。
        names: 因子名列表；``None`` / ``["all"]`` 表示全部。
        btc_symbol: 残差动量用的基准合约。
    """
    from .phase1_seed import add_factor_columns, register_phase1_factors

    register_phase1_factors(REGISTRY)
    wanted = REGISTRY.resolve(names)
    return add_factor_columns(panel, wanted, btc_symbol=btc_symbol)


# --------------------------------------------------------------------------------------
# 截面预处理
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PreprocessParams:
    n_mad: float = 3.0  # MAD 去极值倍数
    mad_scale: float = 1.0  # MAD 缩放系数：1.0 = 字面的“n_mad 倍 MAD”；1.4826 = 与正态标准差一致

    def __post_init__(self) -> None:
        if self.n_mad <= 0 or self.mad_scale <= 0:
            raise ValueError("n_mad 与 mad_scale 必须 > 0")


def cross_sectional_transform(
    frame: pl.DataFrame,
    factor_cols: Sequence[str],
    params: PreprocessParams | None = None,
    *,
    timestamp_col: str = "timestamp",
) -> pl.DataFrame:
    """在每个时间戳内部做 **MAD 去极值 → Rank-ZScore → 缺失填 0**，原地替换因子列。

    调用方应先筛选到调仓截面上的可交易样本（``U_t``）：中位数、MAD 与秩都只在同一时间戳传入的行内计算。

    * 去极值：``[median - n_mad * mad_scale * MAD, median + n_mad * mad_scale * MAD]``；
      当 ``MAD == 0``（超过半数样本取值相同）时不做截断，否则整列会被压成同一个值；
    * Rank-ZScore：平均秩 ``rank`` 的 z 分数 ``(rank - mean(rank)) / std(rank)``（总体标准差），
      标准差为 0（全部并列）时取 0；
    * 缺失值（含无穷）在标准化后填 ``0.0``。
    """
    params = params or PreprocessParams()
    cols = list(factor_cols)
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"frame 缺少因子列: {missing}")
    if not cols:
        return frame
    k = params.n_mad * params.mad_scale

    winsorized: list[pl.Expr] = []
    for col in cols:
        value = pl.col(col)
        median = value.median().over(timestamp_col)
        mad = (value - median).abs().median().over(timestamp_col)
        winsorized.append(
            pl.when(mad > 0)
            .then(value.clip(median - k * mad, median + k * mad))
            .otherwise(value)
            .alias(f"__winsor_{col}")
        )
    out = frame.with_columns(winsorized)

    transformed: list[pl.Expr] = []
    for col in cols:
        rank = pl.col(f"__winsor_{col}").rank(method="average").over(timestamp_col)
        std = rank.std(ddof=0).over(timestamp_col)
        z = (rank - rank.mean().over(timestamp_col)) / std
        transformed.append(
            pl.when(std > 0).then(z).otherwise(0.0).cast(pl.Float64).fill_null(0.0).alias(col)
        )
    return out.with_columns(transformed).drop([f"__winsor_{col}" for col in cols])
