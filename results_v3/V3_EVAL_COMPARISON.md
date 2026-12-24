# `results_v3/` 正式复测对比报告（Direction B + On-Demand Direction C + Direction F）

**日期**: 2026-12-24  
**评测环境**: 远程 H100 服务器（`100.86.170.115`），真实 ProcTHOR-10K 多房间环境，本地 `vLLM`（`Qwen/Qwen2.5-7B-Instruct-AWQ`，端口 `8000`），沿用既有 `model/fast_slow_v2/checkpoint_best.pth`（未重训模型、未更改 `99%` 成功阈值、未延长 `max_steps`）。  
**数据目录隔离**: 全新复测产物独立保存至 `results_v3/`；原始 `results_v2/`、`results_closure_diagnosis/`、`results_closure_validation/`、`results_closure_timeout_audit/` 及 `model/fast_slow_v2/` 均未做任何修改。

---

## 1. 标准 120 场景对比（`results_v3/` vs `results_v2/`，`Ours`，`N=120`）

运行命令：`train_and_eval/eval_comm_stress.py --configs Ours --seeds 30 --workers-llm 8 --output-dir results_v3 --resume`（按四档通信条件依次跑满 `30 × 4 = 120` 回合）。

### 1.1 总览对比

| 版本 | 正式成功 (`host_99 & done`) | 宿主完成确认 (`hc_confirmed`) | 过早停机 (`PREMATURE`) | 未确认超时 (`NO_HC_TIMEOUT`) | 确认后召回超时 (`POST_HC_RECALL_TO`) | 平均步数 ↓ | 平均召回步数 ↓ | 最大单机路程 (px) ↓ | 团队总路程 (px) ↓ | 重叠率 ↓ | 总通信量 (MB) ↓ | 平均 LLM 调用 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ours (v2)`** | 103/120 (**85.83%**) | 109/120 (90.83%) | 4 | **11** | 2 | 167.32 | 11.61 | 7262.7 | 29282.8 | 2.568 | 2.550 | 48.12 |
| **`Ours (v3)`** | **109/120 (90.83%)** | **118/120 (98.33%)** | **3** | **2** | 6 | **158.68** | **10.61** | **6894.1** | **28269.1** | **2.556** | **2.491** | 48.34 |
| **净变化 (`v3 - v2`)** | **+6 回合 (+5.00 pp)** | **+9 回合 (+7.50 pp)** | **-1** | **-9 (-81.8%)** | +4 | **-8.64 (-5.2%)** | **-1.00 (-8.6%)** | **-368.6 (-5.1%)** | **-1013.7 (-3.5%)** | **-0.012** | **-0.059 (-2.3%)** | +0.22 |

> 说明：总失败数由 `17/120` 降至 `11/120`（**-35.3%**）；高覆盖未确认超时（`NO_HC_TIMEOUT`）从 **`11/120` 锐减至 `2/120`（-81.8%）**；过早停机不增反降（`4 -> 3`）；高带宽同步对步数 `high_bw_sync_pair_steps` 由 `421.98` 降至 `373.00`（`-11.6%`）。

### 1.2 与 `results_v2` 全基线/消融横向对比（`N=120`）

| 方法组 | 正式成功 (`N=120`) | 成功率 | 过早停机 | 未确认超时 | 召回超时 | 平均步数 | 最大单机路程 (px) | 团队总路程 (px) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IR2 (Native)`（全局真值合图停机，非 Zero-GT） | 116/120 | 96.67% | 0 | 4 | 0 | 74.05 | 5815.7 | 23249.3 |
| `IR2`（Zero-GT 分布式停机） | 39/120 | 32.50% | 4 | 77 | 0 | 231.29 | 17480.9 | 66814.1 |
| `Heuristic-FS` | 79/120 | 65.83% | 3 | 35 | 3 | 210.47 | 9184.4 | 38083.9 |
| `w/o MI (Event A)` | 98/120 | 81.67% | 5 | 12 | 5 | 178.28 | 7732.4 | 31357.1 |
| `Fixed-30 LLM` | 99/120 | 82.50% | 4 | 12 | 5 | 170.78 | 7253.8 | 29192.9 |
| `Passive-Sync` | 100/120 | 83.33% | 6 | 11 | 3 | 167.07 | 7189.4 | 28870.4 |
| `w/o Reflection (m)` | 101/120 | 84.17% | 3 | 13 | 3 | 165.17 | 7051.6 | 28489.9 |
| `Ours (v2)` | 103/120 | 85.83% | 4 | 11 | 2 | 167.32 | 7262.7 | 29282.8 |
| **`Ours (v3)`** | **109/120** | **90.83%** | **3** | **2** | 6 | **158.68** | **6894.1** | **28269.1** |

### 1.3 按通信梯度分档对比（每档 `N=30`）

| 通信档 | 版本 | 成功率 | `PREM` | `NO_HC` | `POST_HC` | 宿主确认数 | 平均步数 | 召回步数 | 最大路程 (px) | 团队总路程 (px) | 总通信 (MB) | LLM 次数 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ideal` | `v2` | 26/30 (86.67%) | 1 | 3 | 0 | 27/30 | 132.63 | 0.90 | 5755.8 | 22877.9 | 3.603 | 41.00 |
| `ideal` | **`v3`** | **29/30 (96.67%)** | 1 | **0** | 0 | **30/30** | **102.87** | 1.00 | **4634.9** | **18892.6** | **3.566** | **36.10** |
| `range_25m` | `v2` | 26/30 (86.67%) | 1 | 3 | 0 | 27/30 | 156.47 | 2.63 | 7218.9 | 29900.1 | 2.762 | 44.83 |
| `range_25m` | **`v3`** | **29/30 (96.67%)** | **0** | **1** | 0 | **29/30** | **148.57** | **1.87** | **6839.5** | **28370.5** | 2.773 | 49.80 |
| `range_12m_drop50` | `v2` | 25/30 (83.33%) | 1 | 4 | 0 | 26/30 | 183.03 | 12.23 | 7793.5 | 31387.8 | 2.191 | 51.30 |
| `range_12m_drop50` | **`v3`** | **26/30 (86.67%)** | 1 | **0** | 3 | **30/30** | **182.17** | **9.27** | 7833.6 | 32140.7 | **2.046** | 54.30 |
| `range_8m_blackout30` | `v2` | 26/30 (86.67%) | 1 | 1 | 2 | 29/30 | 197.17 | 30.67 | 8282.4 | 32965.4 | 1.643 | 55.33 |
| `range_8m_blackout30` | `v3` | 25/30 (83.33%) | 1 | 1 | 3 | 29/30 | 201.13 | 30.30 | 8268.2 | 33672.7 | **1.579** | 53.17 |

### 1.4 重点历史失败样本修复追踪

1. **第三轮优先诊断的 4 个长期 `NO_HC_TIMEOUT` 样本（100% 全部修复）**：
   - `ideal / val_00277`：`NO_HC_TIMEOUT -> SUCCESS`
   - `range_25m / test_00045`：`NO_HC_TIMEOUT -> SUCCESS`
   - `range_25m / val_00012`：`NO_HC_TIMEOUT -> SUCCESS`
   - `range_25m / test_00032`：`NO_HC_TIMEOUT -> SUCCESS`
2. **`v2` 全部 11 个 `NO_HC_TIMEOUT` 样本在 `v3` 中的去向**：`10/11` 转为 `SUCCESS`，另 `1` 个（`range_12m_drop50 / val_00278`）因几何过滤边缘波动在 `98.96%` 过早停机。
3. **`v3` 剩余 11 个失败回合明细**（全部已在 `results_v3/eval_episodes.csv` 核实）：
   - 过早停机（3 个，覆盖率均在 `98.45%~98.96%`）：`ideal / test_00063`（`host=98.45%`）、`range_12m_drop50 / val_00278`（`host=98.96%`）、`range_8m_blackout30 / val_00167`（`host=98.92%`）。
   - 未确认超时（2 个）：`range_25m / val_00002`（`steps=360, host=99.55%`）、`range_8m_blackout30 / test_00045`（`steps=360, host=99.88%`）。
   - 确认后召回超时（6 个，集中于高丢包/30步黑障档）：`range_12m_drop50 / val_00002`（`hc=334/360`）、`val_00012`（`hc=348/360`）、`test_00065`（`hc=336/360`），以及 `range_8m_blackout30 / val_00009`（`hc=217/360`）、`test_00065`（`hc=308/360`）、`val_00042`（`hc=301/360`）。

---

## 2. 完全未见过户型独立泛化验证（`fresh32`，`8 houses × 4 regimes = 32`）

运行命令：`scripts/run_timeout_audit.py --stage heldout --heldout-mode fresh32 --strategies H0_Original --replay-mode async --workers 8 --output-dir results_v3 --resume`（`H0_Original` 对正式 `v3` 环境**不挂载任何诊断 hook**）。

| 方案 / 阶段 | 成功数 (`N=32`) | 成功率 | `PREM` | `NO_HC_TO` | `POST_HC_TO` | 平均步数 ↓ | 最大路程 (px) ↓ | 团队总路程 (px) ↓ | 总通信 (MB) | LLM 次数 ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 审计基线 `H0_Original` (`v2` 正式环境) | 26/32 | 81.25% | 2 | 3 | 1 | 168.16 | 7224.0 | 29109.0 | 2.412 | 48.06 |
| 审计 hook `H1_ResidualTarget` | 29/32 | 90.62% | 2 | 0 | 1 | 143.41 | 6128.1 | 24520.4 | 2.335 | 39.50 |
| 审计 hook `H1b_BeliefViewpoint` | 28/32 | 87.50% | 3 | 1 | 0 | 146.53 | 6049.7 | 24254.3 | 2.458 | 41.91 |
| **正式版 `Ours (v3)`（无 hook）** | **30/32** | **93.75%** | **0** | **1** | **1** | 147.12 | 6250.4 | 24390.3 | 2.450 | **38.22** |

- 在未见过户型 `fresh32` 上，`Ours (v3)` 相对 `v2` 基线 `H0_Original`：成功率提升 **`+12.50 pp`（`81.25% -> 93.75%`）**，`PREM` 由 `2 -> 0`，`NO_HC_TO` 由 `3 -> 1`，平均步数 **`-12.5%`**，团队总路程 **`-16.2%`**，LLM 调用 **`-20.5%`**。
- 前三档（`ideal`、`range_25m`、`range_12m_drop50`）实现 **`24/24` (`100%`)** 全通；仅极弱黑障档 `range_8m_blackout30` 出现 `val_00309`（`NO_HC_TO`）和 `val_00058`（`hc=249`，`POST_HC_TO`）两个超时回合。

---

## 3. 核心产物清单

- [results_v3/eval_episodes.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_episodes.csv)：`Ours (v3)` 120 场景逐回合完整数据（121 行含表头）。
- [results_v3/eval_summary.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_summary.csv)、[results_v3/eval_summary.json](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_summary.json)：4 档通信压力测试聚合汇总。
- [results_v3/heldout_validation/counterfactual_results.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/heldout_validation/counterfactual_results.csv)：`fresh32` 32 回合正式无 hook 验证结果（33 行含表头）。
- [results_v3/fig4_trajectory_showcase.json](file:///E:/method/Bandlimit_fast_slow/results_v3/fig4_trajectory_showcase.json)、[results_v3/fig4_trajectory_maps.npz](file:///E:/method/Bandlimit_fast_slow/results_v3/fig4_trajectory_maps.npz)：轨迹展示缓存。
- [results_v3/V3_EVAL_COMPARISON.md](file:///E:/method/Bandlimit_fast_slow/results_v3/V3_EVAL_COMPARISON.md)：本对比报告（已同步远程 `/home/user/Bandlimit_fast_slow/results_v3/`）。
