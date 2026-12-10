"""阶段三启动前两项获批的锁层修复（docs/PHASE3_STF_SPEC.md 第 0 节）。

* ``portfolio.cap_weights``：全部合约触顶（合约数 × cap 不足以达到目标仓位）时每个都取 ``cap``，与函数文档一致；
* ``backtester.turnover``：按固定的符号顺序求和，换手与账本不再随进程的哈希种子变化（末位浮点差异）。

期望值全部用独立的 Python / numpy 算术从公式手工推出，不借助被测模块。
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from src.config import REPO_ROOT
from src.judge.backtester import turnover
from src.judge.portfolio import cap_weights

CAP = 0.10


def reference_cap(raw: list[float], gross: float, cap: float) -> tuple[np.ndarray, int]:
    """独立的参照实现（水位法）：每轮把超限者固定到 cap，只在其余合约之间按比例分摊。

    返回 ``(权重, 分摊轮数)``；分摊轮数为 0 或 1 时，它与裁判层的逐轮算法做的是同一串运算，结果应逐位相同。
    """
    raw_ = np.asarray(raw, dtype=float)
    capped = np.zeros(raw_.size, dtype=bool)
    w = np.zeros(raw_.size)
    rounds = 0
    while True:
        free = ~capped
        if not free.any():
            return np.full(raw_.size, cap), rounds
        w[capped] = cap
        w[free] = (gross - cap * capped.sum()) * raw_[free] / raw_[free].sum()
        over = free & (w > cap + 1e-15)
        if not over.any():
            return w, rounds
        capped |= over
        rounds += 1


class TestCapWeightsAllOverCap:
    def test_equal_raw_all_over_returns_the_cap_for_everyone(self):
        # 3 个合约、上限 10%：等权本是 0.5 / 3 = 16.7%，三个都超限 → 每个取 10%，合计 0.30（不足 0.5）
        w = cap_weights(np.array([1.0, 1.0, 1.0]), 0.5, CAP)
        assert w.tolist() == [CAP, CAP, CAP]

    def test_unequal_raw_all_over_returns_the_cap_for_everyone(self):
        # 按比例本是 0.643 / 0.129 / 0.129：三个都超限 → 不再按比例，每个都取 10%
        w = cap_weights(np.array([5.0, 1.0, 1.0]), 0.9, CAP)
        assert w.tolist() == [CAP, CAP, CAP]

    def test_the_total_falls_short_of_the_target_when_caps_cannot_reach_it(self):
        w = cap_weights(np.array([2.0, 3.0, 7.0, 2.0]), 1.0, CAP)
        assert w.tolist() == [CAP] * 4  # 合计 0.40，达不到目标 1.0
        assert w.sum() == pytest.approx(4 * CAP)

    def test_exactly_at_the_cap_is_not_over(self):
        # 5 个合约等权恰为 10%：没有谁“超过”上限，保持原样（合计仍为 0.5）
        w = cap_weights(np.array([1.0, 1.0, 1.0, 1.0, 1.0]), 0.5, CAP)
        assert w.tolist() == [CAP] * 5

    def test_cases_that_converge_are_unchanged(self):
        approx = lambda values: pytest.approx(values, rel=0, abs=1e-15)  # noqa: E731
        # 不触及上限：按比例
        assert cap_weights(np.array([1.0, 2.0, 3.0, 4.0]), 0.4, 0.5).tolist() == approx([0.04, 0.08, 0.12, 0.16])
        # 一轮分摊：10 占比 0.4167 > 0.2 触顶，余下 0.3 由两个 1 均分 → 各 0.15
        w = cap_weights(np.array([10.0, 1.0, 1.0]), 0.5, 0.2)
        assert w.tolist() == approx([0.2, 0.15, 0.15])
        # 4 占比 0.25 > 0.2 触顶，余下 0.3 由三个 1 均分 → 各 0.1
        w = cap_weights(np.array([4.0, 1.0, 1.0, 1.0]), 0.5, 0.2)
        assert w.tolist() == approx([0.2, 0.1, 0.1, 0.1])

    def test_matches_an_independent_reference_on_random_cases(self):
        rng = np.random.default_rng(0)
        checked = 0
        for _ in range(2000):
            n = int(rng.integers(3, 13))
            raw = np.round(rng.uniform(0.5, 3.0, n), 3)
            gross, cap = float(rng.uniform(0.3, 0.9)), float(rng.uniform(0.08, 0.3))
            want, rounds = reference_cap(raw.tolist(), gross, cap)
            if rounds > 1:
                continue
            got = cap_weights(raw, gross, cap)
            assert got.tobytes() == want.tobytes()  # 逐位相同
            assert got.sum() == pytest.approx(min(gross, n * cap), abs=1e-12) and got.max() <= cap + 1e-15
            checked += rounds == 1
        assert checked > 100  # 随机用例确实覆盖到了“触顶后分摊”的路径

    def test_invalid_inputs_are_still_rejected(self):
        for raw in ([], [0.0, 0.0], [1.0, -1.0], [1.0, float("nan")]):
            with pytest.raises(ValueError):
                cap_weights(np.array(raw, dtype=float), 0.5, CAP)


# 在子进程里计算换手与一份账本，结果以十六进制打印：不同 PYTHONHASHSEED 下必须逐位相同
_PROBE = """
import datetime as dt
import sys

import numpy as np
import polars as pl

sys.path.insert(0, sys.argv[1])
from src.judge.backtester import CostParams, run_backtest, turnover

rng = np.random.default_rng(11)
n = 400
names = [f"S{i:03d}/USDT:USDT" for i in range(n)]
old, new = rng.uniform(0.0, 0.3, n), rng.uniform(0.0, 0.3, n)
order = rng.permutation(n)  # 传入顺序打乱：结果不应取决于传入顺序或集合的遍历顺序
print(turnover([names[i] for i in order], old[order], names[::-1], new[::-1]).hex())

t0 = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
schema = {"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String}
rows_t, rows_o = [], []
for i in range(60):
    ts = t0 + dt.timedelta(hours=8 * i)
    picked = [f"S{k:03d}/USDT:USDT" for k in rng.choice(80, size=24, replace=False)]
    weights = rng.uniform(0.01, 0.08, 24) * rng.choice([-1.0, 1.0], 24)
    rows_t += [(ts, s, float(w)) for s, w in zip(picked, weights, strict=True)]
    rows_o += [(ts, s, float(rng.normal(0.0, 0.02)), float(rng.normal(0.0, 0.0005))) for s in picked]
targets = pl.DataFrame(rows_t, schema={**schema, "weight": pl.Float64}, orient="row")
outcomes = pl.DataFrame(rows_o, schema={**schema, "fwd_ret": pl.Float64, "funding_hold": pl.Float64}, orient="row")
result = run_backtest(targets, outcomes, CostParams(), freq_hours=8)
print(result.ledger["turnover"].to_numpy().tobytes().hex())
print(result.nav[0.0008].tobytes().hex())
"""


def _probe(hash_seed: str) -> list[str]:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(REPO_ROOT)],
        capture_output=True, text=True, encoding="utf-8", env=env, cwd=REPO_ROOT, timeout=120,
        check=True,
    )
    return out.stdout.split()


class TestTurnoverIsDeterministic:
    def test_matches_manual_arithmetic(self):
        prev_w, new_w = np.array([0.1, 0.2, 0.3]), np.array([0.3, 0.2, 0.2])
        # A: |0.3 - 0.1|；B: |0.2 - 0.2|；C: |0 - 0.3|（平仓）；D: |0.2 - 0|（新开）
        assert turnover(["A", "B", "C"], prev_w, ["A", "B", "D"], new_w) == pytest.approx(0.2 + 0.0 + 0.3 + 0.2)

    def test_sum_order_follows_symbol_names_not_argument_order_or_hash_seed(self):
        rng = np.random.default_rng(11)
        n = 400
        names = sorted(f"S{i:03d}/USDT:USDT" for i in range(n))
        old, new = rng.uniform(0.0, 0.3, n), rng.uniform(0.0, 0.3, n)
        order = rng.permutation(n)
        got = turnover([names[i] for i in order], old[order], names[::-1], new[::-1])
        expected = 0.0
        for o, nw in zip(old, new, strict=True):  # 符号已按名称升序：按同一顺序逐项累加
            expected += abs(float(nw) - float(o))
        assert got.hex() == expected.hex()  # 逐位相同

    @pytest.mark.parametrize("seed", ["0", "1", "2", "4242"])
    def test_turnover_and_ledger_are_bit_identical_across_hash_seeds(self, seed):
        assert _probe(seed) == _probe("random")
