"""crypto_xs_quant：Binance U 本位永续合约横截面多空量化系统。

分层约定（见根目录 AGENTS.md）：
- ``src/judge/``   锁定的裁判层：币池、标签、切分、组合、回测账本、指标；
- ``src/factors/`` 实验层：因子注册表与截面预处理；
- ``src/models/``  实验层：统一模型接口与 LightGBM 基线；
- ``src/data/``    数据接入与面板构建。
"""
