"""【实验层】阶段三：Crypto-STF 时空多任务深度模型（docs/PHASE3_STF_SPEC.md 第 2~4 节）。

* ``dataset.py``：10 通道因果序列的内存常驻数据集、季度扩展滚动切分、72h 隔离与指数时间衰减；
* ``model.py``：PatchTST 时序编码 + FiLM 宏观调制 + 跨币种自注意力 + 多任务头；
* ``losses.py``：NegPearsonIC + Huber 的复合损失；
* ``pretrain.py``：Stage 1 按折的 Masked Patch 自监督预训练；
* ``train.py``：Stage 2 训练（AMP、梯度累积、验证早停、断点续训）与推理。

模型输出只有 ``(timestamp, symbol, score)``，随后原封不动送入锁定的裁判层 ``src/judge/``。
PyTorch 是可选依赖 ``dl``；所有涉及它的入口都必须支持 ``--smoke-test``。
"""
