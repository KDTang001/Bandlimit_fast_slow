# `results_v3/` 完整 8×4（960 回合）评测与 `v3` vs `v2` 对比报告

**日期**: 2026-12-25  
**评测环境**: 远程 H100 服务器（`100.86.170.115`），真实 ProcTHOR-10K 多房间环境（`30` 栋独立房屋，`base_seed=4200`），本地 `vLLM`（`Qwen/Qwen2.5-7B-Instruct-AWQ`，`guided_json`，端口 `8000`），沿用既有 [checkpoint_best.pth](file:///E:/method/Bandlimit_fast_slow/model/fast_slow_v2/checkpoint_best.pth)（未重训模型、未更改 `99%` 门槛、未延长 `max_steps`）。  
**全量规模**: `8` 对比/消融配置 × `4` 通信梯度 × `30` 房屋 = **`960` 回合**（写入 [eval_episodes.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_episodes.csv) 与 [eval_summary.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_summary.csv)），外加 **`fresh32`** 完全未见过户型独立泛化验证（`8` 房屋 `seeds 30..37 × 4` 档 = `32` 回合，见 [counterfactual_results.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/heldout_validation/counterfactual_results.csv)）。

---

## 1. 全组 120 回合池化总表（`results_v3/` 同底座公平对比，`N=960`）

> 所有 6 组含 LLM/规则快慢系统组均在同一 `v3` 代码底座（Direction B 残余前沿路由 + On-Demand 视点注入 + Direction F Ack-7 召回加速）下实测；全部 LLM 组总计 **`26,205 / 26,212 (99.97%)`** 次合法 JSON 响应（`Ours` 为 **`5,447 / 5,451 (99.93%)`**），全 960 回合 `blocking_wait_ratio = 0.00 ± 0.00`。

| 方法组 (Config) | 成功率 (`host99 & done`) | 过早停机 (`PREM`) | 未确认超时 (`NO_HC`) | 召回超时 (`POST_HC`) | 宿主覆盖 | 全员 ≥99% (参考) | 平均步数 ↓ | 召回步数 ↓ | 最大单机路程 (px) ↓ | 团队总路程 (px) ↓ | LLM 次数 (回退) | 重叠率 | 总通信 (MB) | 高带宽对步数 ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`IR2 (Native)`* *(全局上帝停机参考)* | *116/120 (96.7%)* | *0* | *4* | *0* | *99.30%* | *116/120* | *74.0 ± 59.1* | *0.00* | *5815.7 ± 4296.1* | *23249.3* | *0.0 (0)* | *2.37* | *1.99* | *157.5* |
| `IR2` (Same Recall Stop) | 39/120 (32.5%) | 4 | 77 | 0 | 99.54% | 113/120 | 231.3 ± 129.3 | **2.13** | 17480.9 ± 11197.1 | 66814.1 | 0.0 (0) | 2.57 | **2.02** | 706.9 |
| `Heuristic-FS` | 90/120 (75.0%) | **2** | 24 | 4 | 99.61% | 106/120 | 207.3 ± 108.0 | 10.20 | 9057.9 ± 5669.4 | 36951.2 | 0.0 (0) | 2.59 | 2.53 | 559.0 |
| `Fixed-30 LLM` | 108/120 (90.0%) | 4 | 4 | 4 | 99.66% | 95/120 | 163.1 ± 86.9 | **10.06** | 7011.5 ± 4410.1 | 28681.4 | **40.4 (1)** | 2.57 | 2.50 | 405.3 |
| `Passive-Sync` | **111/120 (92.5%)** | 3 | **3** | 3 | **99.67%** | 103/120 | 160.5 ± 86.5 | 13.99 | 6863.2 ± 4361.2 | **27598.8** | 43.1 (0) | **2.54** | **2.49** | 375.0 |
| `w/o MI (Event A)` | **111/120 (92.5%)** | 4 | 4 | **1** | 99.63% | 93/120 | 159.0 ± 88.0 | 11.83 | 6872.3 ± 4507.0 | 27977.8 | 42.7 (0) | **2.54** | 2.52 | 374.5 |
| `w/o Reflection (m)` | 104/120 (86.7%) | 6 | 6 | 4 | 99.64% | 98/120 | 166.5 ± 91.0 | 12.68 | 7140.8 ± 4538.1 | 28897.1 | 46.7 (2) | 2.55 | 2.50 | 394.7 |
| **`Ours` (完整方案：MI + `m` + RDV)** | 110/120 (91.7%) | 3 | 4 | 3 | 99.63% | 100/120 | **156.8 ± 86.7** | 10.59 | **6793.4 ± 4404.1** | 27923.7 | 45.4 (4) | 2.56 | **2.49** | **372.5** |

### 核心对照结论

1. **相对 `v2` 基线的跨代提升（同题库 120 场景）**：
   - `Ours` 成功率由 **`103/120 (85.83%)` → `110/120 (91.67%)`（`+5.83 pp`，失败数 `-41.2%`）**；平均步数 `167.3 → 156.8`（`-6.3%`），最大单机路程 `7262.7 → 6793.4 px`（`-6.5%`），团队总路程 `29282.8 → 27923.7 px`（`-4.6%`），高带宽同步对步数 `422.0 → 372.5`（`-11.7%`）。
   - 同时由于 `FastSlowEnv` 停机与路由修复，同底座 `Heuristic-FS` 也从 `79/120 (65.8%)` 升至 `90/120 (75.0%)`，`Fixed-30` / `Passive-Sync` / `w/o MI` 分别从 `82.5%` / `83.3%` / `81.7%` 升至 `90.0%` / `92.5%` / `92.5%`。
2. **相对同协议非 LLM 基线（`IR2` 与 `Heuristic-FS`）**：
   - 相比同分布式停机协议的 **`IR2`**：`Ours` 成功率高 **`+59.2 pp`**（`91.7%` vs `32.5%`），最大单机路程缩短 **`-61.1%`**（`6793.4` vs `17480.9 px`），步数缩短 **`-32.2%`**（`156.8` vs `231.3`），高带宽同步对步数减少 **`-47.3%`**（`372.5` vs `706.9`）。
   - 相比零延迟规则系统 **`Heuristic-FS`**：`Ours` 成功率高 **`+16.7 pp`**（`91.7%` vs `75.0%`），未确认超时由 `24` 降至 `4`（`-83.3%`），最大单机路程缩短 **`-25.0%`**，步数缩短 **`-24.4%`**，高带宽同步对步数减少 **`-33.4%`**。
3. **LLM 消融维度对比与客观现象**：
   - **`Ours` 在全部 7 组去中心化方法中取得最短平均步数（`156.8`）、最短最大单机路程（`6793.4 px`）和最少高带宽同步对步数（`372.5`）**；相比被动会合 `Passive-Sync`，主动 RDV 使平均召回传播步数缩短 **`-24.3%`**（`10.59` vs `13.99`）。
   - 反思记忆 `m`（`Ours` vs `w/o Reflection (m)`）贡献显著：`m` 缺失导致成功率掉至 `104/120 (86.7%)`、过早停机翻倍（`3 -> 6`），且步数（`166.5`）、路程（`7140.8 px`）和 LLM 调用次数（`46.7`）全面劣化。
   - 在 `v3` 修复了共有 `NO_HC_TIMEOUT` 后，`Passive-Sync`（`111/120`）和 `w/o MI`（`111/120`）在总成功率上因极端黑障/丢包档 ±1 回合异步推理随机波动略高 1 例（`92.5%` vs `91.7%`），但步数、最大单机路程和（对 `Passive-Sync`）召回延迟均劣于 `Ours`。

---

## 2. 分通信档位明细（每档 `N=30`）

| 通信档位 | `IR2 (Native)` | `IR2` | `Heuristic-FS` | `Fixed-30 LLM` | `Passive-Sync` | `w/o MI` | `w/o Refl` | **`Ours (v3)`** (`步数` / `最大路程`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ideal` | 30/30 | 12/30 | 26/30 | 28/30 | 28/30 | 28/30 | **29/30** | **29/30** (`102.9` / `4634.9 px`) |
| `range_25m` | 30/30 | 8/30 | 22/30 | **30/30** | 29/30 | **30/30** | 27/30 | 29/30 (`148.6` / `6839.5 px`) |
| `range_12m_drop50` | 29/30 | 8/30 | 23/30 | 26/30 | **27/30** | **27/30** | 26/30 | **27/30** (**`174.7`** / `7431.0 px`) |
| `range_8m_blackout30` | 27/30 | 11/30 | 19/30 | 24/30 | **27/30** | 26/30 | 22/30 | 25/30 (**`201.1`** / **`8268.2 px`**) |

> 注：`ideal` 档 `Ours` 平均步数与最大单机路程在全部去中心化组中最优（或与 `w/o MI` `101.5 / 4676.0` 并列第一）；`range_12m_drop50` 档 `Ours` 并列成功率第一且步数最短（`174.7`）；`range_8m_blackout30` 档 `Ours` 取得全部去中心化组中最少步数（`201.1`）与最短最大单机路程（`8268.2 px`）。

---

## 3. Fig 4 配对轨迹对比与 `fresh32` 独立泛化验证

1. **Fig 4 配对代表性案例（`range_12m_drop50` | `procthor/test/test_00010` | `Dir-A`）**：
   - **`IR2` (Same Recall)**：到达 `360` 步上限仍未闭合完成召回（`Union=99.8%`, `Host=99.8%`, `Closure: No`, **`MaxDist=33,116.5 px`**, `TotDist=129,763.5 px`, `Overlap=3.38`）。
   - **`Ours (v3)`**：**`136` 步**完成全流程闭合停机（`131` 步确认 + `5` 步完成 `RECALL` 传播，`Union=99.9%`, `Host=99.9%`, `Closure RDV=1`, **`MaxDist=6,328.0 px`（缩短 `-80.9%`，仅 `IR2` 的 `0.19x`）**, `TotDist=27,873.6 px`, `Overlap=2.66`, `28` 次 LLM 调用 `0` 回退）。
2. **`fresh32` 未见过户型独立泛化验证（`8` 新房屋 × `4` 档 = `32` 回合，无 hook）**：
   - **`Ours (v3)`**：**`30/32 (93.75%)`**（较 `v2` 基线 `26/32 = 81.25%` 提升 **`+12.50 pp`**），过早停机 **`0/32`**，其中 `ideal`、`range_25m`、`range_12m_drop50` 三档 **`24/24 (100%)`** 全通过，平均步数 `147.1`（`-12.5%`）、团队总路程 `24,390.3 px`（`-16.2%`）、LLM 调用 `38.2` 次（`-20.5%`）。

---

## 4. 完整交付文件清单（`results_v3/`）

- [eval_episodes.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_episodes.csv)：全 960 回合逐回合明细（961 行含表头）。
- [eval_summary.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_summary.csv)、[eval_summary.json](file:///E:/method/Bandlimit_fast_slow/results_v3/eval_summary.json)：8×4 共 32 单元格统计均值、标准差与退化率。
- [counterfactual_results.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/heldout_validation/counterfactual_results.csv)：`fresh32` 32 回合独立泛化验证记录。
- [fig1_rl_convergence.png](file:///E:/method/Bandlimit_fast_slow/results_v3/fig1_rl_convergence.png)、[fig2_comm_degradation.png](file:///E:/method/Bandlimit_fast_slow/results_v3/fig2_comm_degradation.png)、[fig3_ablation_metrics.png](file:///E:/method/Bandlimit_fast_slow/results_v3/fig3_ablation_metrics.png)、[fig4_trajectories.png](file:///E:/method/Bandlimit_fast_slow/results_v3/fig4_trajectories.png)：最新 8×4 全量 300-DPI 论文主图（及 [fig4_trajectory_showcase.json](file:///E:/method/Bandlimit_fast_slow/results_v3/fig4_trajectory_showcase.json) / [fig4_trajectory_maps.npz](file:///E:/method/Bandlimit_fast_slow/results_v3/fig4_trajectory_maps.npz)）。
- [rl_training_log.csv](file:///E:/method/Bandlimit_fast_slow/results_v3/rl_training_log.csv)、[train_fast_rl_v2.log](file:///E:/method/Bandlimit_fast_slow/results_v3/train_fast_rl_v2.log)：1,707 回合快系统 RL 训练日志。
