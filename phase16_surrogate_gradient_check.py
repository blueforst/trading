"""检查 blueforst/trading 成本感知训练的有符号仓位梯度。

将脚本放在仓库根目录，执行 uv run python phase16_surrogate_gradient_check.py
也可在仓库根目录用上述命令指定脚本的完整路径。失败返回 1。
测试依据为 ad633dc4 与 21df74be 中 surrogate_slope 的文档定义。
只检查平滑代理的局部导数，不对离散回测器求导，也不读取行情或训练模型。
若正式改写平滑目标，应同步更新独立的数值参考函数。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

RULES = SimpleNamespace(entry_thresh=0.0020, exit_thresh=0.0004, rebalance_deadband=0.03)
TAU = 0.0004
TAU_WEIGHT = 0.0075
EPS = 1e-8


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def smooth_target(position, base, score):
    """按文档独立重建带符号的平滑目标，负仓位按多头镜像。"""
    a = RULES.entry_thresh
    if position == 0:
        return base * (sigmoid((score - a) / TAU) - sigmoid((-score - a) / TAU))
    if position < 0:
        return -smooth_target(-position, base, -score)
    resize = sigmoid((abs(base - position) - RULES.rebalance_deadband) / TAU_WEIGHT)
    held = position + (base - position) * resize
    p_exit = sigmoid((RULES.exit_thresh - score) / TAU)
    p_reverse = sigmoid((-score - a) / TAU)
    return (1.0 - p_exit - p_reverse) * held - base * p_reverse


def finite_difference(w, b, s):
    return (smooth_target(w, b, s + EPS) - smooth_target(w, b, s - EPS)) / (2 * EPS)


def main():
    root = Path.cwd()
    if not (root / "src/indep_ai/cost_aware.py").is_file():
        raise SystemExit("请在 blueforst/trading 仓库根目录运行")
    sys.path.insert(0, str(root))
    from src.indep_ai.cost_aware import surrogate_slope

    def slope(w, b, s):
        return surrogate_slope(w, b, s, RULES, TAU, TAU_WEIGHT)

    scores = [0.0, 0.0003, -0.0003, 0.0004, -0.0004, 0.0020, -0.0020, 0.0021, -0.0021]
    total = errors = mirror_errors = 0
    for w in (0.0, 0.10, -0.10):
        n = bad = 0
        for b in (0.10, 0.06):
            for s in scores:
                actual = slope(w, b, s)
                expect = finite_difference(w, b, s)
                bad += int(not math.isclose(actual, expect, rel_tol=1e-6, abs_tol=1e-7))
                if w > 0:
                    mirror_errors += int(not math.isclose(actual, slope(-w, b, -s), rel_tol=1e-8, abs_tol=1e-8))
                n += 1
        total += n
        errors += bad
        print(f"原持仓 {w:+.0%}  导数不符 {bad}/{n}  分数为零、基础权重 10% 时 "
              f"实现 {slope(w, 0.10, 0):+.6f}  数值微分 {finite_difference(w, 0.10, 0):+.6f}")
    print(f"共 {errors}/{total} 项导数不符，多空镜像不符 {mirror_errors}/{2 * len(scores)}")
    print("镜像 T(-w, -s) = -T(w, s) 意味着两侧对分数的导数同号且相等。")
    return int(bool(errors or mirror_errors))


if __name__ == "__main__":
    raise SystemExit(main())
