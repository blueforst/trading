"""【分支二 · AI Meta-Labeling / 体制识别】——预留骨架，尚未实现任何策略代码。

与分支一（``src/cta/``）共用同一份数据面板（``configs/base.yaml`` + ``src/data/``）与同一套锁定的裁判口径
（``src/judge/`` 的指标定义、成本压力测试，以及防泄露闸门 ``tests/test_anti_leakage.py``）。

两个分支必须在同样的样本外窗口、同样的成本档上对照；AI 分支必须显著跑赢纯规则分支才允许胜出
（见根目录 AGENTS.md）。策略设计、标签定义与验收口径由研发团队拍板后再实现，配置放在 ``configs/meta_ai/``。
"""
