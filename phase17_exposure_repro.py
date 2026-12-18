"""【阶段十八 · P0 复现脚本】风险检查没有覆盖最终订单的四个合成反例（docs/TASK_BRIEF_PHASE18_EXPOSURE_AND_LOW_TURNOVER.md 第 2 节）。

根因：``src/indep_ai/backtester.py`` 的决策函数先缩放组合目标，再逐币决定是否发单；汇总里的 ``max_net_exposure`` 读的是缩放后的**目标**净敞口。
一个减仓动作落在 3 个百分点的防抖死区内被取消（旧死区：状态机 ``HOLD``；阶段十七缩放后死区：``resize`` 被抑制），持仓原样保留，
同一决策点的新开仓却按原目标成交——两笔合起来可以突破净敞口上限 / 总名义上限。

合成世界（任务书「没有附件也可复建」）：取 ``configs/indep_ai/p17_db_c0_seq.yaml`` 的交易规则，权益和价格均为 1，20 个合约，资金费为零，
无挂单，组合波动缩放为 1。首币持仓 11.5%，前两币信号各 +0.003，其他 18 币平分 −0.006，日波动率均为 0.02。四个场景：

* **多头净敞口**：如上，净敞口上限 20%；
* **空头净敞口**：翻转全部信号与持仓；
* **多空组合总名义**：五币 +0.003、五币 −0.003、其余为零，总名义上限 100%；
* **已持有合约触发 HOLD**：多头用例只把首币的日波动率改成 0.025（定仓权重落到离持仓不足一个死区，状态机给 ``hold``）。

「执行后」= 按实际保留仓位与有效订单推算的组合：发了指令的合约取指令的目标权重，其余取真实保留权重 ``qty × 最后有效价 / 决策权益``；
分母是决策前权益，成交价不变，未扣费用。这些是合成反例，不说明真实账本的超限频率（真实账本见只读审计
``scripts/audit_phase18_exposure.py``）。

用法（仓库根目录）::

    uv run python phase17_exposure_repro.py            # 打印四个场景在两种旧死区设置下的执行后敞口
    uv run python phase17_exposure_repro.py --check    # 兼容模式（订单复核关闭）：任一场景突破上限即返回 1——基线 d78aad7c 上就是 1
    uv run python phase17_exposure_repro.py --review   # 新开关的独立测试入口：两种旧死区设置 × 四个场景共 8 例，全部合规才返回 0

``--check`` 只切换旧开关 ``trading.deadband_post_scale``、不打开订单复核：兼容模式必须保留这四个失败样例（否则历史账本不再逐字节复现），
所以修复落地后它照旧返回 1；修复是否有效只看 ``--review``（或 ``tests/test_phase18_order_review.py``）。
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from src.indep_ai import backtester as bt
from src.indep_ai import pipeline as ai
from src.indep_ai.universe import DensePanel

CONFIG = Path("configs/indep_ai/p17_db_c0_seq.yaml")
N_SYMBOLS, HELD, HOUR = 20, 0.115, 48  # 20 个合约；首币持仓 11.5%；决策点前留 48 小时，资金费回看窗口完整（全为零）
SCENARIOS: tuple[tuple[str, str], ...] = (  # (名称, 约束)：net = |净敞口| <= net_exposure_cap；gross = 总名义 <= max_gross_leverage
    ("多头净敞口", "net"), ("空头净敞口", "net"), ("多空组合总名义", "gross"), ("已持有合约触发 HOLD", "net"),
)
EXPECTED: dict[str, tuple[float, float]] = {  # 任务书已复现的合成结果：(旧死区执行后, 缩放后死区执行后)
    "多头净敞口": (0.200, 0.215), "空头净敞口": (-0.200, -0.215), "多空组合总名义": (1.000, 1.015), "已持有合约触发 HOLD": (0.22821, 0.22821),
}
SETTINGS: tuple[tuple[str, bool], ...] = (("旧死区", False), ("缩放后死区", True))  # (标签, trading.deadband_post_scale)
TOL = 1e-12


def make_dense() -> DensePanel:
    """20 个合约 × 72 小时的合成稠密面板：价格全为 1、资金费为零、K 线全部有效。"""
    shape = (N_SYMBOLS, HOUR + 24)
    ones = np.ones(shape)
    return DensePanel(
        symbols=tuple(f"S{k:02d}/USDT:USDT" for k in range(N_SYMBOLS)), start=datetime(2021, 3, 1, tzinfo=timezone.utc), open=ones, high=ones,
        low=ones, close=ones, quote_volume=np.zeros(shape), taker_buy_quote_volume=np.zeros(shape), funding_rate=np.zeros(shape),
        valid=np.ones(shape, dtype=bool),
    )


def world(name: str) -> tuple[dict[int, bt._Pos], dict[tuple[int, int], tuple[float, float]]]:
    """一个场景的持仓与预测：``{合约: 持仓}`` 与 ``{(小时, 合约): (分数, 日波动率)}``。"""
    short = name == "空头净敞口"
    held = -HELD if short else HELD
    positions = {0: bt._Pos(qty=held, avg_cost=1.0, last_price=1.0, w_cur=held)}
    scores = [0.003] * 5 + [-0.003] * 5 + [0.0] * 10 if name == "多空组合总名义" else [0.003] * 2 + [-0.006] * 18
    sigma = [0.025 if name == "已持有合约触发 HOLD" else 0.02] + [0.02] * (N_SYMBOLS - 1)
    if short:
        scores = [-value for value in scores]
    return positions, {(HOUR, j): (scores[j], sigma[j]) for j in range(N_SYMBOLS)}


def decide(name: str, rules: bt.TradingRules, dense: DensePanel) -> tuple[float, float]:
    """在一个场景上跑一次决策（不成交），返回执行后的 ``(净敞口, 总名义)``。"""
    positions, lookup = world(name)
    pending: dict[int, bt._Order] = {}
    equity_dec = 1.0 + bt._unrealized(positions)
    bt._phase10_decision(
        positions, pending, list(range(N_SYMBOLS)), lookup, HOUR, dense.time_of(HOUR), equity_dec, rules, [], {}, {}, dense, [], [0, 0]
    )
    weights = {
        j: pending[j].weight if j in pending else pos.qty * pos.last_price / equity_dec
        for j, pos in positions.items()
        if j in pending or pos.qty != 0.0
    }
    gross, net = bt.gross_and_net(weights)
    return net, gross


def breached(constraint: str, net: float, gross: float, rules: bt.TradingRules) -> bool:
    """场景对应的约束是否被突破（容差 1e-12，与任务书的放行条件一致）。"""
    if constraint == "net":
        return rules.net_exposure_cap is not None and abs(net) > rules.net_exposure_cap + TOL
    return gross > rules.max_gross_leverage + TOL


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P0 合成反例：风险检查没有覆盖最终订单")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="兼容模式（订单复核关闭）：任一场景突破上限即返回 1")
    mode.add_argument("--review", action="store_true", help="新开关的独立测试入口：8 例全部合规才返回 0")
    args = parser.parse_args(argv)
    base = ai.load_params(yaml.safe_load(CONFIG.read_text(encoding="utf-8"))).rules
    dense = make_dense()
    if args.review and not hasattr(base, "order_risk_review"):
        print("当前代码没有 trading.order_risk_review：--review 只在修复落地后才有意义", file=sys.stderr)
        return 2
    print("执行后 = 真实保留仓位 + 有效订单的目标权重（分母为决策前权益 1，成交价不变，未扣费用）")
    print(f"{'场景':<14}{'约束':<7}{'目标':>6}" + "".join(f"{label + '执行后':>18}" for label, _ in SETTINGS) + ("    订单复核后（两种旧死区设置）" if args.review else ""))
    compat_bad = review_bad = mismatched = 0
    for name, constraint in SCENARIOS:
        value_of = (lambda net, gross: net) if constraint == "net" else (lambda net, gross: gross)
        row = f"{name:<14}{'净敞口' if constraint == 'net' else '总名义':<7}{0.20 if constraint == 'net' else 1.00:>6.0%}"
        for label, post_scale in SETTINGS:
            rules = dataclasses.replace(base, deadband_post_scale=post_scale)
            net, gross = decide(name, rules, dense)
            value = abs(value_of(net, gross))
            expected = abs(EXPECTED[name][SETTINGS.index((label, post_scale))])
            if abs(value - expected) > 5e-4:  # 兼容模式必须逐项复现任务书的数字
                print(f"  !! {name} / {label}: 执行后 {value:.6f} 与任务书登记的 {expected:.6f} 对不上", file=sys.stderr)
                mismatched += 1
            broken = breached(constraint, net, gross, rules)
            compat_bad += int(broken)
            row += f"{value:.3%}{'（突破）' if broken else '':<6}".rjust(18)
        if args.review:
            fixed = []
            for label, post_scale in SETTINGS:
                rules = dataclasses.replace(base, deadband_post_scale=post_scale, order_risk_review=True)
                net, gross = decide(name, rules, dense)
                broken = breached(constraint, net, gross, rules)
                review_bad += int(broken)
                fixed.append(f"{label} {abs(value_of(net, gross)):.3%}{'（突破）' if broken else ''}")
            row += "    " + " / ".join(fixed)
        print(row)
    n = len(SCENARIOS) * len(SETTINGS)
    if args.review:
        print(f"订单复核打开：{n} 例中突破上限的 {review_bad} 例（兼容模式另有 {compat_bad} 例突破，是保留的失败样例）")
        return 1 if mismatched or review_bad else 0
    if args.check:
        print(f"兼容模式（订单复核关闭）：{n} 例中突破上限的 {compat_bad} 例——这是保留的失败样例，修复见 --review")
    return 1 if mismatched or (args.check and compat_bad) else 0


if __name__ == "__main__":
    sys.exit(main())
