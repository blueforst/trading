"""【锁定裁判层】Purged Walk-Forward 滚动切分（docs/PHASE1_SPEC.md 3.4）。

* 训练窗口：``train_months`` 个自然月（默认 12）；
* 隔离期（Embargo）：训练窗尾部与测试窗首部之间留 ``embargo_hours`` 小时（默认 24，必须 ``>= H``）；
* 测试窗口：``test_months`` 个自然月（默认 1），每次向前滚动 ``step_months`` 个月；
* Purge：训练样本的标签区间右端（信号时刻 + 1 + H 小时）必须早于测试窗起点，剔除任何标签跨界样本。

切分以样本中出现过的自然月为月序列：第一个测试月 = 首月 + ``train_months``。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

import polars as pl

from ..config import UTC


@dataclass(frozen=True)
class Fold:
    index: int
    train_start: datetime  # 含
    train_end: datetime  # 不含；= test_start - embargo
    test_start: datetime  # 含
    test_end: datetime  # 不含
    n_test_months: int  # 测试窗实际覆盖的自然月数（最后一个月可能不足 test_months）


@dataclass(frozen=True)
class WalkForwardParams:
    train_months: int = 12
    embargo_hours: int = 24
    test_months: int = 1
    step_months: int = 1

    def __post_init__(self) -> None:
        if min(self.train_months, self.embargo_hours, self.test_months, self.step_months) < 1:
            raise ValueError("train_months / embargo_hours / test_months / step_months 必须 >= 1")


def month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=UTC)


def add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    """自然月加减。"""
    idx = year * 12 + (month - 1) + delta
    return idx // 12, idx % 12 + 1


def walk_forward_folds(
    timestamps: pl.Series | Iterable[datetime],
    params: WalkForwardParams,
    *,
    hold_hours: int,
) -> list[Fold]:
    """按样本时间戳生成滚动切分；样本不足一个训练窗时返回空列表。"""
    if params.embargo_hours < hold_hours:
        raise ValueError(f"隔离期 embargo_hours={params.embargo_hours} 必须 >= hold_hours={hold_hours}")
    months = sorted({(ts.year, ts.month) for ts in timestamps})
    if len(months) <= params.train_months:
        return []
    folds: list[Fold] = []
    i = params.train_months
    while i < len(months):
        n_covered = min(params.test_months, len(months) - i)
        first = months[i]
        last = months[i + n_covered - 1]
        test_start = month_start(*first)
        test_end = month_start(*add_months(last[0], last[1], 1))
        train_start = month_start(*add_months(first[0], first[1], -params.train_months))
        folds.append(
            Fold(
                index=len(folds),
                train_start=train_start,
                train_end=test_start - timedelta(hours=params.embargo_hours),
                test_start=test_start,
                test_end=test_end,
                n_test_months=n_covered,
            )
        )
        i += params.step_months
    return folds


def train_mask(fold: Fold, *, label_end_col: str = "label_end_ts") -> pl.Expr:
    """训练样本掩码：信号时刻落在 ``[train_start, train_end)``，且标签区间右端早于测试窗起点（显式 Purge）。"""
    return (
        (pl.col("timestamp") >= fold.train_start)
        & (pl.col("timestamp") < fold.train_end)
        & (pl.col(label_end_col) < fold.test_start)
    )


def test_mask(fold: Fold) -> pl.Expr:
    """测试样本掩码：信号时刻落在 ``[test_start, test_end)``。"""
    return (pl.col("timestamp") >= fold.test_start) & (pl.col("timestamp") < fold.test_end)
