# Phase 21 任务规格书：梯度平衡治本（降 `lambda_gross` 压极差）+ 多进程训练提速

## 1. 研发团队对 Phase 20 与 DSR 体检的正式裁决

1. **批准合入 `feat/eval-dsr`（`a8599ffe11`）**：
   - `src/indep_ai/dsr.py` 的非年化日频夏普口径、Mertens (2002) 标准误 `(γ4 - 1)/4`、特征值有效秩 `N_eff = (Σλ)² / Σλ²` 与封存红线（先读 `config_snapshot.yaml` 认定 21 折开发窗，0 字节触碰 Phase 9~12 旧汇总与 `2026-06-01+`）审计全部通过。
2. **对 `PROGRESS.md` 中 4 项 DSR 口径问题的正式裁定**：
   - **试验单元**：维持「入库运行 × 集成组」（`n_raw`）与特征值有效秩（`n_eff`）双轨并列展示，不删改 `dsr.py` 现有口径。
   - **门槛定位**：将中位集成组 `DSR(N_eff) >= 0.95`（且优先要求 3/3 集成组全过）定为**第七项观察门槛（Diagnostic Gate 7）**，与现有 G2 六项核心门槛并列展示；`DSR(N_raw)` 作为极端保守压力参考并列披露，不作为硬性一票否决（186 条序列平均非对角相关 `0.5800`、第一特征值占 `59.25%`，这正是 López de Prado 引入 `N_eff` 的初衷；真正的样本外防线仍是 0 字节未读的 `2026-06-01 ~ 2026-11-30` 封存盲测集）。
   - **统一 P0 执行基线**：继续在所有 Phase 21+ 新配置中显式开启四开关（`short_slope_fixed: true`、`deadband_post_scale: true`、`order_risk_review: true`、`order_review_conservative: true`），代码默认值维持 `false` 以保历史复现锁。
   - **订单复核 + 成本感知可导账本口径**（Phase 20 第 2.2 节）与 `fill_quantities` 对账尺度：研发团队正式确认通过。

## 2. Phase 21 核心研究假说（治本 `seed_range`）

Phase 20 与 DSR 历史体检暴露了极其清晰的单一瓶颈：
- `T2`（`λ_g = 0.10, λ_f = 0.60, db03`）：全期净夏普 `1.411`、近 10 折 `1.574`、MDD `-13.90%`、0.15% 压力档 `1.072`、三时代全正（`+2.026 / +0.669 / +1.574`）、Pearson 峰度仅 `6.52`（全场最干净尾部）、`DSR(N_eff) = 0.9954`（3/3 全过），仅败于换手（`123.8×`）与种子极差（`0.556`）。
- `T2-db06`（`db06` 重放）：净夏普 `1.224`、近 10 折 `1.594`、换手 **`67.7×`**、6 相位下限 **`0.904`**、`|ρ|` **`0.076`**、`DSR(N_eff) = 0.9854`（3/3 全过），**5/6 过正式参照**，唯一未过项就是 `seed_range`（`0.403 > 0.275`）。
- **根因（Phase 20 第 3.1 节梯度诊断）**：在 `λ_g = 0.10` 下，`‖∇gross‖ / ‖∇pred‖ = 4.19× ~ 4.84×`。经交易状态机线性化的税前盈亏代理梯度 `∇gross` 是非凸高噪项，它以 4 倍以上的范数压倒了监督回归梯度 `∇pred`，导致不同随机种子掉入不同的交易局部盆地（3 个集成组全都能赚钱、全过 DSR，但组间极差被撑大到 `0.315 ~ 0.556`）。

**Phase 21 假说**：将 `lambda_gross` 从 `0.10` 降至 `0.05` 与 `0.03`，把 `‖∇gross‖ / ‖∇pred‖` 压回到 **`1.3× ~ 2.2×`** 的健康平衡区，同时按相近的 `λ_f / λ_g` 比例（`6× ~ 10×`）配置 `lambda_fee`（`0.20 / 0.30 / 0.50`）：
1. 监督梯度 `∇pred` 重新锚定跨种子一致性，直接压低 `seed_range`（目标 `< 0.275`，理想 `< 0.18`）；
2. 保留 `C2-fix` / `T2` 的成本感知净收益对齐与低峰度尾部优势；
3. 配合 `db03` 与零重训 `db06` 交叉重放，在换手 `<= 90.0×` 的约束下冲刺 **G2 6/6 全过 + DSR(N_eff) >= 0.95 (3/3) + 6 相位下限 >= 0.90**。

## 3. P0 工程提速：`--workers` 多进程种子并行（严格逐位一致）

Phase 20 单场训练耗时 159 ~ 225 分钟，核心瓶颈是 `chunk_cost` 在单核 CPU 上顺序执行，而 RTX 3060 显存峰值仅 112 MB（利用率 < 2%），64 GB 内存极度富裕。

### 3.1 设计约束
- **入口参数**：仅在 `scripts/run_phase9_indep_ai.py` 新增可选命令行参数 `--workers INT`（默认 `1`），透传给 `pipeline.run_experiment(..., workers=1)`；**不新增 YAML 字段、不改 `config_snapshot.yaml` 键集**，确保所有历史配置与快照测试零破坏。
- **默认路径零改动**：`workers == 1` 时走完全不变的原有单进程循环。
- **并行粒度（Windows `spawn` 友好）**：当 `workers > 1` 且非 `--reuse-preds` 模式时，按 **seed** 切分任务（`max_workers = min(workers, len(params.seeds))`），每个 worker 进程在启动时初始化一次 `world`（只读面板加载，或仅处理其分配到的 `seeds` 子集；每进程内存 ~2 GB，3 进程 ~6 GB / 64 GB；每进程 VRAM ~112 MB，3 进程 ~350 MB / 6 GB）。
- **零写冲突与断点续跑**：每个 worker 独立跑完所负责的 `(seed, fold)`，若开启 `fold_cache: true`，直接写入互不重叠的 `outputs/<run_id>/fold_cache/seed<seed>_fold<fold>.npz`；全部 worker 返回后，主进程按 `params.seeds` 原始顺序合并预测，再走原有集成与 5 档成本 + 6 相位回测。
- **确定性红线（强制单测）**：在合成面板上对同一配置（含 `cost_aware` 与 `short_slope_fixed: true`）分别以 `workers=1` 和 `workers=2` 跑 2 折 × 2 种子，断言测试段预测数组、训练诊断关键指标与基准档账本净夏普**逐位一致**（`max abs diff == 0.0` 或在 CUDA 非确定性说明下严格设置 `torch.use_deterministic_algorithms` / CPU 核对 `<= 1e-12`；若本机 CUDA 核本身在多进程下存在浮点归约微小差异，请在单测与登记中如实记录并用 CPU 路径验逐位一致、GPU 路径验 `<= 1e-6`）。
- **推荐实跑并发**：本机 AMD 6800H + RTX 3060 6GB 上正式训练推荐 `--workers 3`（恰好对应 3 个集成组，每进程 3 种子 × 21 折，预计单场耗时从 ~3.2 小时降至 ~60 ~ 75 分钟）。

## 4. 实验矩阵（4 场训练 + 4 场零重训 `db06` 交叉重放）

全部 8 份配置以 `configs/indep_ai/p20_t2_c2_f06.yaml` 为统一骨架，显式开启统一 P0 执行基线（`short_slope_fixed: true`、`deadband_post_scale: true`、`order_risk_review: true`、`order_review_conservative: true`、`weak_entry_filter_quantile: 0.0`）与 `run.fold_cache: true`；除下表列出的参数外，其余键逐项锁定不变：

| 代号 | run_id | 类型 | `lambda_gross` | `lambda_fee` | `λ_f / λ_g` | 执行档 (`entry / exit / db`) | 复用来源 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `G5F3` | `p21_g05_f03` | 训练 | 0.05 | 0.30 | 6.0 | `0.0020 / 0.0004 / 0.03` | — |
| `G5F5` | `p21_g05_f05` | 训练 | 0.05 | 0.50 | 10.0 | `0.0020 / 0.0004 / 0.03` | — |
| `G3F2` | `p21_g03_f02` | 训练 | 0.03 | 0.20 | 6.7 | `0.0020 / 0.0004 / 0.03` | — |
| `G3F3` | `p21_g03_f03` | 训练 | 0.03 | 0.30 | 10.0 | `0.0020 / 0.0004 / 0.03` | — |
| `G5F3-db06` | `p21_g05_f03_db06` | 零重训 | 0.05 | 0.30 | 6.0 | `0.0030 / 0.0006 / 0.06` | `outputs/p21_g05_f03` |
| `G5F5-db06` | `p21_g05_f05_db06` | 零重训 | 0.05 | 0.50 | 10.0 | `0.0030 / 0.0006 / 0.06` | `outputs/p21_g05_f05` |
| `G3F2-db06` | `p21_g03_f02_db06` | 零重训 | 0.03 | 0.20 | 6.7 | `0.0030 / 0.0006 / 0.06` | `outputs/p21_g03_f02` |
| `G3F3-db06` | `p21_g03_f03_db06` | 零重训 | 0.03 | 0.30 | 10.0 | `0.0030 / 0.0006 / 0.06` | `outputs/p21_g03_f03` |

## 5. 横向对比、DSR 联动与防泄露红线

1. **对比入口**：`src/indep_ai/compare_p21.py` + `scripts/compare_phase21.py` → `reports/indep_ai/phase21_grad_balance/comparison.{md,json}`。
2. **DSR 联动**：在 `compare_p21.py` 中直接调用 `src.indep_ai.dsr.summarize_dev_trial_pool(root)`（自动纳入 Phase 21 新增的 8 场运行，更新 `n_raw`、`n_eff`、`sr_var_daily`）并对全部 8 个 Phase 21 候选 + 3 个 Phase 20 锚点（`T2`、`T2-db06`、`T3`）计算 `PSR`、`DSR(N_eff)`、`DSR(N_raw)`、偏度 `γ3`、Pearson 峰度 `γ4` 与集成组通过数。
   - 注意：`tests/test_dsr.py` 若锁定 `reports/indep_ai/dsr_audit/summary.{md,json}` 的重生成复现，在 Phase 21 落盘 8 场新运行后，必须同步重跑 `uv run python scripts/audit_dsr_history.py` 使 `dsr_audit` 与当前入库树一致，确保 `test_dsr.py` 全绿！
3. **绝对红线**：
   - 锁定区零改动：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
   - 封存红线零读取：`2026-06-01 ~ 2026-11-30` 封存盲测集与 `2026-12-01+` 实盘前瞻区一个字节都不读。
   - 零调参纪律：8 场正式实验各只跑一次；看到结果后严禁改参数、换种子或追加实验；若出现 6/6 全过候选，也只做书面登记与建议，**严禁自行解封盲测集**（等待研发团队复核后下达联合层与盲测指令）。
