"""crypto_xs_quant：Binance U 本位永续合约主流币 CTA 与双分支量化系统。

三层架构（见根目录 AGENTS.md）：
- ``src/data/``    共享数据底座：数据接入、面板构建 / 读取、宏观日线、合成数据；
- ``src/judge/``   锁定的裁判层：币池、标签、切分、组合、回测账本、指标；
- ``src/cta/``     分支一：纯规则 CTA（月度 Top 10 币池 + 4H 趋势信号 + 逐小时账本）；
- ``src/meta_ai/`` 分支二：AI Meta-Labeling / 体制识别（预留）。
"""
