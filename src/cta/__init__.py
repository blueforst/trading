"""【实验层 · 阶段四】Top 10 主流币多周期趋势跟随 CTA（纯规则基线，docs/PHASE4_CTA_SPEC.md）。

月度动态币池（``universe``）→ 严格因果的 4H 趋势信号（``signals``）→ 逐小时事件驱动账本（``backtester``）
→ 端到端编排与报告（``pipeline``）→ 三场受控实验的横向对比（``compare``）。零机器学习、零搜参，全部常数来自锁定配置。
"""
