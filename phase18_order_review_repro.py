"""Phase 18 订单复核的缺线边界检查，基准为 blueforst/trading 21df74be。

在 trading 仓库根目录执行
    uv run python /path/to/phase18_order_review_repro.py
    uv run python /path/to/phase18_order_review_repro.py --check

仅读交易配置，调用仓库的独立 AI 决策与成交函数。只用合成输入，不写仓库。
--check 在假设有效的对冲单未成交导致净敞口超限，或当小时结束信息能改变
另一币种的开盘委托时返回 1。第二项用于提示核查信息时点。

建议拆分两个契约
1. 开盘前生成订单只能使用已经可知的信息。如果执行中根据成交回报改写订单，
   需单列执行时点，避免用整根小时 K 线的有效性提前改变其他合约的订单。
2. 净额检查同时覆盖本时刻实际能成交的仓位和挂单后续成交情形。未成交的空单
   无法抵消现有多头。恢复交易后，在补成交前重新核查相关订单。
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


def probe(bt, rules, mode, valid_a):
    n, hour = 20, 24
    valid = np.ones((n, hour + 1), dtype=bool)
    # 直接在 is_valid_bar 输出掩码处注入，不改历史、开盘价、信号和资金费。
    # 按基准版本定义，OHLC 全为 1 时，当小时成交额为正或为 0 就会切换这个标记。
    valid[0, hour] = valid_a
    dense = SimpleNamespace(
        symbols=["A", "B", "C"] + [f"S{j}" for j in range(3, n)],
        funding_rate=np.zeros((n, hour + 1)), valid=valid,
    )
    hedge = mode == "hedge"
    pos = {} if hedge else {0: bt._Pos(qty=0.12, avg_cost=1.0, last_price=1.0, w_cur=0.12)}
    scores = [-0.003 if hedge else 0.0, 0.003, 0.003]
    scores.extend([-math.fsum(scores) / (n - 3)] * (n - 3))
    sigma_10pct = rules.target_vol_ann / (math.sqrt(365.0 * rules.n_eff) * 0.10)
    lookup = {
        (hour, j): (score, 0.02 if hedge and j in (1, 2) else sigma_10pct)
        for j, score in enumerate(scores)
    }
    pending, trace = {}, bt.ExposureTrace()
    bt._phase10_decision(
        positions=pos, pending=pending, current=list(range(n)), lookup=lookup, i=hour,
        now=datetime(2022, 1, 2), equity_dec=1.0, rules=rules, day_equity=[1.0], exits={},
        counts={"n_exit_pool": 0}, dense=dense, filter_rows=[], filter_fallback=[0, 0],
        exposure=trace,
    )
    # 价格均为 1；按 run_backtest 的有效 K 线条件，仅撮合当前可成交的单。
    # 成交前权益为 1，采用同一分母，不让手续费或跳价混入缺线效应。
    for j, order in sorted(pending.items()):
        if dense.valid[j, hour]:
            bt._apply_fill(pos[j], 1.0, order.target_notional / 1.0)
    filled = math.fsum(p.qty for p in pos.values())
    reviewed = trace.decisions[0]["eff_net"]
    orders = tuple(pending[j].target_notional if j in pending else 0.0 for j in range(3))
    print(f"{mode:6}  A有效={int(valid_a)}  计划 A/B/C={orders[0]:+.2%}/{orders[1]:+.2%}/"
          f"{orders[2]:+.2%}  复核净额={reviewed:+.2%}  已成交净额={filled:+.2%}")
    return orders, reviewed, filled


def main():
    parser = argparse.ArgumentParser(description="Phase 18 开盘订单与缺线合约的合成检查")
    parser.add_argument("--check", action="store_true", help="出现超限或时点敏感性时返回 1")
    args = parser.parse_args()
    root = Path.cwd()
    path = root / "configs/indep_ai/p18_or_c0_seq.yaml"
    if not path.is_file():
        parser.error("请在 blueforst/trading 仓库根目录运行")
    sys.path.insert(0, str(root))
    from src.indep_ai import backtester as bt

    rules = bt.TradingRules(**yaml.safe_load(path.read_text(encoding="utf-8"))["trading"])
    if not rules.order_risk_review or rules.net_exposure_cap is None:
        parser.error("需要开启订单复核和净敞口上限")
    results = {(m, v): probe(bt, rules, m, v) for m in ("hedge", "exit") for v in (True, False)}
    tol = 1e-12
    over = any(abs(fill) > rules.net_exposure_cap + tol for _, _, fill in results.values())
    changed = any(
        abs(results[("exit", True)][0][i] - results[("exit", False)][0][i]) > tol
        for i in (1, 2)
    )
    print(f"成交净额超限={over}，A 的有效性影响 B/C 的订单={changed}")
    print("上述为边界条件，不代表历史发生次数、真实成交或收益影响。")
    return int(args.check and (over or changed))


if __name__ == "__main__":
    raise SystemExit(main())
