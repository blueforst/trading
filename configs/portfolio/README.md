# configs/portfolio 配置索引

> 自阶段二十四 Track 2（2026-12-26）起维护。统一账户三支柱（Carry + 离散成熟 CTA + OI 反转）的全部正式配置；
> 常数由各阶段规格书事前锁定，禁止在配置里调参后当作正式结果。历史配置（阶段五 ~ 九的 `p5_*` ~ `p9_*`）
> 与骨架说明见各自阶段规格书与 `PROGRESS.md`，此处不逐份复制。

## 现役纯开发窗参照

| 配置（`configs/portfolio/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p23_ref_t3_dev` | 阶段二十三 Step 1.3 的纯开发窗 `T3_ASVOL` 参照（2023-12-01 ~ 2026-05-31，913 天）：`p9_ctrl_t3_acct_svol` 骨架 + 三套面板换成 `outputs/p23_dev_t3_panels`（2022-11-01 起，物理止于开发窗右端）。`portfolio.s_vol_source: account`。已入库（`reports/portfolio/p23_ref_t3_dev/`，0.08% 档净夏普 1.262 / MDD -13.26%），不重跑；给阶段二十三起的横向对比提供合规的日收益相关性参照 |

## 本轮验证（阶段二十四 Track 2：外部体制叠加，各只跑一次）

两份配置都以 `p23_ref_t3_dev.yaml` 为骨架逐字复制，唯一改动是 `run.name`、头注释与 `portfolio:` 段新增的两个**默认关闭**
开关：`regime_scale_mode: defensive`（R0_DEF 公式 `m_t = clip(0.50 + R_t, 0.50, 1.00)`；独立实现在 `src/portfolio/regime.py`，
市场级面板缺省读 `outputs/p23_dev_batch2_panel/market_1h.parquet`，读入硬断言 `max(timestamp) < 2026-06-01`）与
`regime_targets`（命中支柱的每个 4H 决策点把**新开仓**目标权重 × `m_t`；已有持仓的止损 / 保本 / 止盈 / 衰减退出与缺线
保护一律不碰，Carry 腿不动）。开关全关（缺省）时与 `p23_ref_t3_dev` 逐字节一致。只读体检
（分支柱因果三分位 → `reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}`）与触发判据读数
（`reports/portfolio/phase24_t3_regime/trigger.json`，口径 K16）都出自 `scripts/audit_phase24_t3_regime.py`。

| 配置（`configs/portfolio/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p24_t3_reg_cta` | 叠加 1：`regime_targets: [cta]`——只有 CTA 腿的新开仓被外部体制乘数缩放 |
| `p24_t3_reg_dir` | 叠加 2：`regime_targets: [cta, oi_rev]`——CTA 与 OI_Rev 两条腿的新开仓都被缩放 |

运行命令（正式各只跑一次）：

```bash
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p24_t3_reg_cta.yaml --run-id p24_t3_reg_cta
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p24_t3_reg_dir.yaml --run-id p24_t3_reg_dir
uv run python scripts/audit_phase24_t3_regime.py            # 只读三分位体检（先跑）
uv run python scripts/audit_phase24_t3_regime.py --trigger p24_t3_reg_cta p24_t3_reg_dir   # 两场跑完后写 trigger.json
```

## 本轮验证（阶段二十六 Track 4A：5 年纯开发窗 `T3_ASVOL` 参照；只跑一次）

`p26_t3_5y` 以 `p23_ref_t3_dev.yaml` 为骨架逐字复制，`cta` / `carry` / `oi_rev` / `cost` / `portfolio` 五段的风险与规则逐键相同（`T3_ASVOL` 原锁定配置），只换面板与窗口（登记 `docs/PHASE26_REGISTER.md` 口径 K26-12）：三套面板换成 `outputs/p25_dev_carry_5y_panels`（2020-07-01 ~ 2026-05-31 23:00 UTC，2026-06-01 起封存、一个字节不读），`data.start 2020-07-01`、样本外 2021-03-01 ~ 2026-05-31（1,918 天，与独立 AI 线 21 折开发验证窗同窗）。已入库 `reports/portfolio/p26_t3_5y/`：0.08% 档净夏普 1.025、累计净收益 +98.49%、日线最大回撤 -13.94%；0.15% 档 0.869 / +77.45%；Maker 档 1.098 / +109.25%（各成本档的逐小时账本与逐日净值留在本机 `outputs/p26_t3_5y/`，不入库）。分支柱因果三分位体检由 `scripts/audit_phase26_t3_regime_5y.py` 只读账本写出 `reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.{md,json}`（拒绝覆盖、缺账本即退出；2026-12-27 实测约 3 秒）：R0_DEF 合成得分低 / 中 / 高三分位的总账户年化夏普 1.370 / 0.972 / 0.900（只读诊断，不构成任何规则改写依据）。

| 配置（`configs/portfolio/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p26_t3_5y` | 阶段二十六 Track 4A 的 5 年纯开发窗 `T3_ASVOL` 参照（1,918 天）：给 `p26_q_base_a3_5y` / `p26_q_v2_5y` 的 5 年大考提供同窗的纯规则对照（横向对比 `scripts/compare_phase26.py` 的 Track 4A 表与崩盘切片），不重跑 |

运行命令（正式只跑一次）：

```bash
uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p26_t3_5y.yaml --run-id p26_t3_5y
uv run python scripts/audit_phase26_t3_regime_5y.py
```

## 阶段二十九 Track 3：跨体制组合层杠铃 + TradFi 压力防御（纯开发窗 5 年；只跑一次）

四份配置都以 `p26_t3_5y.yaml` 为骨架，只改运行名、入库目录与本场的开关（三个开关代码默认全部关闭；登记 `docs/PHASE29_REGISTER.md` 第 3.4 节与口径 K29-14 / K29-15，
矩阵 `docs/phase29_matrix.yaml` 的 `track3_cross_regime_barbell`）：

| 配置（`configs/portfolio/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p29_t3_barbell_cta` | `portfolio.cta_inverse_r_scale: true`——CTA 腿新开仓目标权重 × `clip(1.50 − R_t, 0.50, 1.00)`（`R_t` = R0_DEF 的合成得分） |
| `p29_t3_barbell_oi` | `portfolio.oi_dvol_gate_min_pct: 0.33`——OI_Rev 新开仓只在 `btc_dvol_chg_24h` 的 365 日因果分位 ≥ 0.33 时放行（分位缺失中性放行） |
| `p29_t3_barbell_both` | 上两项同时打开（`Barbell_best`） |
| `p29_t3_tradfi_guard` | `portfolio.tradfi_guard: true`（另给 `batch3_market_panel: outputs/p29_dev_batch3_panel/macro_1h.parquet`）——CTA 与 OI_Rev 新开仓 × `clip(0.50 + S_tradfi, 0.50, 1.00)`，`S_tradfi = mean(pct(−VIX), pct(−HY_OAS), pct(−DXY_30d))` |

运行命令（正式只跑一次；四场各约 5 分钟，触发步骤读各场与基线的逐日净值）：

```bash
uv run python scripts/run_phase29_barbell.py                # 四场 → reports/portfolio/phase29_barbell/runs/<运行>/ → trigger.{json,md}
uv run python scripts/run_phase29_barbell.py --trigger-only  # 只重算 K_BARBELL29（不重跑回测）
uv run python scripts/run_phase29_barbell.py --smoke         # 合成行情冒烟（只写 outputs/_p29_barbell_smoke/，不判定）
```

结论见 `reports/portfolio/phase29_barbell/trigger.md` 与登记追加 3：**`K_BARBELL29` 过线 2 / 4**——`p29_t3_barbell_both`（5 年 0.08% 档净夏普 1.176、早期 0.832、近期 1.542、
0.15% 档 1.024、回撤 -12.61%）与 `p29_t3_barbell_oi`（1.140 / 0.833 / 1.466 / 0.984 / -12.65%）四条全过；`p29_t3_barbell_cta` 1 / 4、`p29_t3_tradfi_guard` 3 / 4。
