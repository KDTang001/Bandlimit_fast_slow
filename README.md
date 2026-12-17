# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning and room-type / hazard / RF-shield metadata compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 semantic community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection, subject to through-wall and `rf_shield_grid` RF attenuation plus `RELAY` clearance range bonuses.
  - *Long-range Narrowband Continuous Link*: Fixed **32-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 2b [`EXPLORE`, `RENDEZVOUS`, `CLOSURE_RDV`] | `qx` 6b | `qy` 6b | `unsynced_gain_lvl` 4b | `eta_or_stall` 3b | `anomaly_flag` 3b | `known_free_lvl` 5b) with surprise-gated broadcast and DDCL stochastic-dithered quantized collaborative features $F^{co}$, resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to **11D**: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}, \text{zone\_priority}_j, \text{fast\_behavior\_flag}, \text{rf\_risk}_j]$, combining macro-path guidance $b_j \in [0, 1]$, rendezvous/closure surplus utility $s_j$, local hazard/room priority and RF risk awareness, behavioral modulation, and permutation-invariant teammate features $F^{co}$.
  - Warm-starts from the 8D Fast-Slow checkpoint (`model/fast_slow/checkpoint.pth`, itself warm-started from the pretrained 6D IR2 backbone `model/stage2/checkpoint.pth`) and lifts/trains the 11D encoder, semantic channels, and $F^{co}$ cooperative head into `model/fast_slow_v2/checkpoint_best.pth` over **1,700 episodes** (`stage_a` + `stage_b` on `ProcTHOR-10K` houses with `MockSlowPlanner` and zero LLM calls).
- **Distributed Asynchronous LLM Slow System & Dual-Event Reflection (`planner/llm_slow_planner.py`, `planner/reflection_manager.py`)**:
  - Supports both local `vLLM` (`Qwen2.5-7B-Instruct-AWQ` with `guided_json`) and OpenAI/DeepSeek-compatible API endpoints (`deepseek-chat` with strict `response_format={"type": "json_object"}`), `Pydantic` validation (`SlowPlanSchema` with branch forecasting, divergence diagnosis, `fast_behavior` modulation, `guidance_confidence`, and `CLOSURE_RDV`), structured Graph-to-Text JSON prompts strictly bounded within **700–1,200 tokens**, decentralized non-blocking async execution (`blocking_wait_ratio = 0.0`), and OR-Tools open-path TSP macro guidance.
  - *Event A*: $W=10$ sliding-window mutual-information proxy $\hat{I}_l \le 0.35$, target community clearance, heavy-only blockage discovery, RF blackout entry, or residual-frontier closure conditions trigger replanning.
  - *Event B*: High-BW reconnection computes Jaccard ToM prediction error $\epsilon_{\text{ToM}}$ (and 15/20-step missed-RDV timeouts); when $\epsilon_{\text{ToM}} > 0.30$, tracks per-teammate speed bias and updates a $\le 30$-char FIFO memory queue ($|m| \le 5$).

---

## Repository Structure

```text
Bandlimit_fast_slow/
├── config/
│   └── fs_config.py                   # Unified fast-slow, role (SCOUT/HEAVY/RELAY), regime, and LLM config
├── env/
│   ├── topo_community.py              # Leiden + Fiedler decentralized semantic community graph G_{g,i}
│   ├── comm_channel.py                # Dual-layer comm: RF-attenuated high-BW sync + 32-bit packet + DDCL F^co
│   ├── graph_generator.py             # 11D cross-scale local graph features (b_j, e_j, s_j, I_RDV, semantic/hazard)
│   └── fs_env.py                      # Decentralized multi-robot fast-slow exploration environment (ProcTHOR v2)
├── maps/
│   ├── dungeon_generator.py           # BFS-verified complex multi-branch DungeonMaps generator
│   └── procthor_adapter.py            # ProcTHOR-10K floorplan loader (room types, heavy/debris hazards, RF shields)
├── model/
│   ├── attention_net.py               # 11D AttentionPolicyNet / QNet with F^co teammate fusion
│   ├── stage2/checkpoint.pth          # Native IR2 pretrained checkpoint
│   └── fast_slow_v2/checkpoint*.pth   # Trained 11D fast-system RL checkpoints (zero-LLM training)
├── planner/
│   ├── mock_slow_planner.py           # MockSlowPlanner (training) + HeuristicSlowPlanner (zero-NLP geometric baseline)
│   ├── llm_slow_planner.py            # Async vLLM/DeepSeek slow planner + Pydantic + OR-Tools TSP
│   └── reflection_manager.py          # Dual-event (Event A/B) triggers, speed bias & FIFO memory queue
├── train_and_eval/
│   ├── reward_shaper.py               # Greedy NN + 2-opt expert w_t*, r_t^dev, Lipschitz rho>1.8 portal
│   ├── train_fast_rl.py               # Ray-parallel fast-system SAC/attention MARL trainer (11D ProcTHOR)
│   ├── eval_comm_stress.py            # 7-config x 4-regime multi-seed ProcTHOR benchmark (results_v2/)
│   └── visualize_results.py           # 300-DPI paper figure generator (Figs 1-4)
├── scripts/
│   ├── download_procthor.py           # Dependency-free ProcTHOR-10K dataset fetcher
│   └── start_vllm.sh                  # vLLM server launcher for Qwen2.5-7B-Instruct-AWQ
├── tests/
│   ├── test_r1_comm_topo.py           # Stage 1 tests (comm topology & native IR2 Ray smoke)
│   ├── test_m2a_maps_model_planner.py # Maps, AttentionNet, MockSlowPlanner & HeuristicSlowPlanner tests
│   ├── test_procthor_maps.py          # ProcTHOR-10K dataset loader, hazard & RF shield tests
│   ├── test_procthor_core.py          # 32-bit packets, 11D features, roles, hazards & CLOSURE_RDV tests
│   ├── test_r2_fast_rl.py             # Stage 2 fast RL, reward shaper, long-range decoy tests
│   ├── test_r3_llm_reflection.py      # Stage 3 live LLM, token budget [700,1200], Event A/B trace tests
│   └── test_challenger_probes.py      # Adversarial decentralization, ProcTHOR physics, differential audit probes
└── results_v2/
    ├── rl_training_log.csv            # 1,700-episode zero-LLM Stage A+B ProcTHOR RL convergence log
    ├── eval_episodes.csv              # All 840 real episodes (7 configs x 4 regimes x 30 seeds)
    ├── eval_summary.csv / .json       # Aggregated mean ± std, counts (X/30) & degradation rates
    ├── fig1_rl_convergence.png        # Fig 1: Fast-system 11D RL convergence & closure curves
    ├── fig2_comm_degradation.png      # Fig 2: Communication stress degradation across RF regimes
    ├── fig3_ablation_metrics.png      # Fig 3: Ablation comparison (target overlap, MB, sync pairs, dist, LLM)
    ├── fig4_trajectories.png          # Fig 4: ProcTHOR room structure, hubs & RDV events
    └── eval_comm_stress.log           # ProcTHOR 7 x 4 (N=30) benchmark execution log
```

---

## Environment Setup & Reproduction

All training, evaluation, and verification tests run in `conda` environment **`ex`** (Python 3.11, PyTorch, Ray, `networkx`, `igraph`, `leidenalg`, `ortools`, `pydantic`, `matplotlib`, `pytest`).

### 1. Run Full Verification Test Suite
```bash
conda activate ex
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct VLLM_GUIDED_JSON=1 pytest -v tests/
```

### 2. Run Full 7 × 4 × 30 ProcTHOR Benchmark & Plot Figures (Local vLLM)
```bash
conda activate ex
bash scripts/start_vllm.sh
python -m train_and_eval.eval_comm_stress \
  --seeds 30 --done-thresh 0.99 --workers-fast 24 --workers-llm 8 \
  --vllm-url http://127.0.0.1:8000/v1 --vllm-model Qwen/Qwen2.5-7B-Instruct \
  --checkpoint model/fast_slow_v2/checkpoint_best.pth --output-dir results_v2

python -m train_and_eval.visualize_results --results-dir results_v2 --figs 1 2 3 4
```

---

## Experimental Results (840 Real Episodes: 7 Configs × 4 Regimes × 30 Held-Out ProcTHOR-10K Houses)

All metrics below are directly computed from real multi-seed execution (`greedy=True`; hard closure threshold `min_ind_explored_rate >= 0.99` with **zero RL checkpoint retraining**, i.e., `model/fast_slow_v2/checkpoint_best.pth` trained at `0.95`) using local **`vLLM` (`Qwen/Qwen2.5-7B-Instruct-AWQ`, `guided_json`)** (**`13,923 / 13,928` (`99.96%`) schema-valid live LLM calls; `2,735 / 2,737` (`99.93%`) in `Ours`; `blocking_wait_ratio = 0.00 ± 0.00` throughout**) across **30 distinct** held-out multi-room `ProcTHOR-10K` houses (`val` + `test`, `min_rooms >= 6`: fifteen `800×800` 5-robot `RELAY,SCOUT,SCOUT,HEAVY,HEAVY` houses with `max_steps=360` and fifteen `500×500` 4-robot `RELAY,SCOUT,SCOUT,HEAVY` houses with `max_steps=260`, paired 10 each with Directives A/B/C; verified to `< 1e-9` summary and `< 1e-6` showcase parity by independent differential recomputation in `tests/test_challenger_probes.py`).

### Overall Pooled 4-Regime Averages (120 Episodes per Config; 30 Houses / Regime)

| 方法组 (Config) | 全员 ≥99% 达成 | 单机最低覆盖 | 任务合规率 | 最大单机路程 (px) ↓ | 团队总路程 (px) ↓ | 步数 ↓ | LLM 次数 (回退) | 目标重合率 (%) ↓ | 总通信量 (MB) ↓ | Bits / Step | 高带宽同步对步数 ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Physics-Matched Baseline) | 116/120 (96.7%) | 99.20% | **100.00%** | **5815.7 ± 4296.1** | **23249.3** | **74.0 ± 59.1** *(~99px步距)* | 0.0 (0) | N/A | **1.99 MB** | 319,441 | **157.5** |
| **Heuristic-FS** (纯规则分层 + 32b 微包) | 115/120 (95.8%) | 99.19% | 99.97% | 7323.9 ± 4276.8 | 29483.1 | 158.2 ± 73.6 | 0.0 (0) | **83.1%** | 2.56 MB | **149,075** | 432.2 |
| **Fixed-30 LLM** (固定 30 步 LLM) | 118/120 (98.3%) | 99.11% | 99.99% | 6078.6 ± 3774.3 | 24599.5 | 126.0 ± 61.6 | 22.3 (0) | 87.4% | 2.58 MB | 189,843 | 339.5 |
| **Passive-Sync** (无主动会合 RDV) | **120/120 (100.0%)** | **99.27%** | 99.96% | 5920.3 ± 3390.2 | 24001.7 | 123.9 ± 55.8 | 23.1 (2) | 87.1% | 2.51 MB | 184,157 | 337.2 |
| **w/o MI (Event A)** (去掉 MI 触发器) | 117/120 (97.5%) | 99.16% | 99.95% | 6029.7 ± 3460.4 | 24204.2 | 125.8 ± 57.3 | 23.2 (1) | 83.8% | **2.50 MB** | 187,621 | 334.8 |
| **w/o Reflection (m)** (去掉反思记忆 `m`) | **120/120 (100.0%)** | 99.26% | 99.98% | 5993.4 ± 3342.6 | 24040.8 | **123.4 ± 51.5** | 24.6 (0) | 86.1% | 2.56 MB | 186,040 | 348.6 |
| **Ours** (完整方案：MI + `m` + RDV) | 119/120 (99.2%) | 99.16% | 99.98% | 5958.8 ± 3428.1 | **23859.3** *(分层最低)* | 123.5 ± 55.5 | 22.8 (2) | **83.3%** *(LLM组最低)* | 2.51 MB | 189,128 | **326.1** *(分层最低)* |

> Key empirical observations on **840** real episodes (`30` distinct held-out `ProcTHOR-10K` houses, `done_thresh = 0.99`, local `Qwen2.5-7B-Instruct-AWQ`):
> - **全分层组最低团队总路程（`23,859.3 px`）、最少高带宽同步对步数（`326.1`）与最低 LLM 组目标重合率（`83.3%`）**：在未重训 `0.95` 权重的情况下直接拔高收口阈值至 `0.99`，**Ours** 在 `ideal` / `range_25m` / `range_12m_drop50` 均取得 **`30/30 (100.0%)`** 全员 ≥99% 达成，总达成 **`119/120 (99.2%)`**（`range_8m_blackout30` 仅 1 回合因局部策略方差超时 `max_steps`），并在所有 6 个分层组中取得最低的 **团队总路程（`23,859.3 px`）**、最少 **高带宽同步对步数（`326.1`）**、最小自适应 **LLM 调用开销（`22.8` 次/回合）** 以及所有 LLM 组中最低的 **目标重合率（`83.3%`）**。
> - **极端间歇黑障（`range_8m_blackout30`, `N=30`）反超 `IR2` 与 `w/o MI`**：`IR2` 成功率跌至 **`27/30 (90.0%)`**、最大路程升至 `8480.2 ± 6181.2 px`（团队总路程 `35018.5 px`）；`w/o MI (Event A)` 跌至 **`28/30 (93.3%)`**（`8106.0 px` / `32367.7 px`）；而 **Ours** 维持 **`29/30 (96.7%)`** 合图，并将最大单机路程较 `IR2` 缩短 **`-8.2%`**（`7785.1` vs `8480.2 px`）、团队总路程缩短 **`-10.7%`**（`31286.5` vs `35018.5 px`），全程单步带宽较 `IR2` 降低 **`-40.8%`**（`189,128` vs `319,441 bits/step`）。
> - **vs. `Heuristic-FS`**：**Ours** 将总达成率从 `95.8% (115/120)` 提升至 **`99.2% (119/120)`**，最大单机路程减少 **`-18.6%`**（`5958.8` vs `7323.9 px`）、团队总路程减少 **`-19.1%`**（`23859.3` vs `29483.1 px`）、步数减少 **`-21.9%`**（`123.5` vs `158.2`）、高带宽同步对步数减少 **`-24.5%`**（`326.1` vs `432.2`）。
> - **vs. `Fixed-30 LLM` 与 `Passive-Sync`**：相比固定 30 步触发，**Ours** 将 `target_overlap_rate_pct` 从 `87.4%` 降至 **`83.3%`**（`-4.1` 个百分点）、总达成率从 `118/120` 升至 **`119/120`**、团队总路程缩短 `740.2 px`、高带宽同步对减少 `13.4`；相比去掉主动会合的 `Passive-Sync`（`120/120`），**Ours** 目标重合率更低（**`83.3%`** vs `87.1%`）、团队总路程更短（**`23859.3`** vs `24001.7 px`）、高带宽同步对更少（**`326.1`** vs `337.2`）且 LLM 调用更省（**`22.8`** vs `23.1`）。
> - **vs. `w/o Reflection (m)`**：引入反思记忆队列 `m` 与 Event B 校准后（`w/o Reflection (m)` 为 `120/120`），**Ours** 全均最大路程更短（**`5958.8`** vs `5993.4 px`）、团队总路程更短（**`23859.3`** vs `24040.8 px`）、目标重合率更低（**`83.3%`** vs `86.1%`）、总通信量更低（**`2.51 MB`** vs `2.56 MB`）、高带宽同步对更少（**`326.1`** vs `348.6`）且 LLM 调用更省（**`22.8`** vs `24.6`）。
> - **Fig 4 Showcase (`range_12m_drop50`, `procthor/val/val_00002`, Dir-B)**: **Ours** completes full closure (`100%` compliance, `99.5%` union / `99.2%` `min_ind`, `241` steps, `13,585 px`, `68.0%` target overlap, **`106,955` bits/step**, `3.09 MB`, `130` high-BW pair-steps, `42` LLM calls / `0` fallbacks, `21` RDV switches) vs **IR2** (`100%` compliance, `99.2%` union / `99.1%` `min_ind`, `95` steps, `8,249 px`, **`264,470` bits/step** [`-59.6%` higher bandwidth/step in Ours], `3.00 MB`, `147` high-BW pair-steps).

### Per-Regime Summary Table (Mean ± Std, `N=30` Houses per Cell)

| Config | Comm Regime | 全员 ≥99% | Min Indiv. Rate | Max Travel Dist (px) | 团队总路程 (px) | Steps | LLM Calls | 目标重合率 | 总通信量 | 高带宽对步数 | Bits / Step |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 30/30 (100.0%) | 99.21 ± 0.18% | 3457.2 ± 1246.3 | 13333.6 | 36.4 ± 9.9 | 0.0 | N/A | 3.40 MB | 305.9 | 725,900 |
| **IR2** | `range_25m` | 30/30 (100.0%) | 99.27 ± 0.17% | 4580.5 ± 1888.8 | 18006.9 | 50.2 ± 16.4 | 0.0 | N/A | 1.98 MB | 118.2 | 319,435 |
| **IR2** | `range_12m_drop50` | 29/30 (96.7%) | 99.24 ± 0.21% | 6744.8 ± 4103.5 | 26638.2 | 86.8 ± 51.6 | 0.0 | N/A | 1.45 MB | 107.9 | 149,021 |
| **IR2** | `range_8m_blackout30` | 27/30 (90.0%) | 99.10 ± 0.45% | 8480.2 ± 6181.2 | 35018.5 | 122.9 ± 81.4 | 0.0 | N/A | 1.13 MB | 97.9 | 83,409 |
| **Heuristic-FS** | `ideal` | 29/30 (96.7%) | 99.11 ± 0.10% | 5819.1 ± 3960.4 | 23763.4 | 124.3 ± 67.8 | 0.0 | 85.4% | 3.54 MB | 1073.8 | 246,805 |
| **Heuristic-FS** | `range_25m` | 30/30 (100.0%) | 99.21 ± 0.19% | 6496.6 ± 3561.4 | 26057.9 | 136.4 ± 57.3 | 0.0 | 82.3% | 2.67 MB | 308.1 | 165,663 |
| **Heuristic-FS** | `range_12m_drop50` | 28/30 (93.3%) | 99.18 ± 0.27% | 7667.8 ± 4299.0 | 30717.8 | 167.0 ± 70.4 | 0.0 | 82.9% | 2.19 MB | 202.2 | 109,126 |
| **Heuristic-FS** | `range_8m_blackout30` | 28/30 (93.3%) | 99.26 ± 0.30% | 9312.2 ± 4576.4 | 37393.3 | 205.3 ± 72.9 | 0.0 | 81.9% | 1.84 MB | 144.5 | 74,707 |
| **Fixed-30 LLM** | `ideal` | 30/30 (100.0%) | 99.18 ± 0.17% | 4152.1 ± 1691.3 | 16655.4 | 88.3 ± 27.1 | 16.3 | 87.7% | 3.55 MB | 734.8 | 330,266 |
| **Fixed-30 LLM** | `range_25m` | 30/30 (100.0%) | 99.29 ± 0.25% | 5480.6 ± 3107.5 | 22363.8 | 110.9 ± 46.2 | 19.5 | 85.3% | 2.88 MB | 305.1 | 210,725 |
| **Fixed-30 LLM** | `range_12m_drop50` | 29/30 (96.7%) | 99.27 ± 0.42% | 6837.2 ± 4301.4 | 27421.6 | 137.7 ± 65.1 | 23.5 | 89.7% | 2.19 MB | 188.6 | 131,958 |
| **Fixed-30 LLM** | `range_8m_blackout30` | 29/30 (96.7%) | 98.70 ± 3.49% | 7844.2 ± 4405.1 | 31957.2 | 167.0 ± 69.9 | 29.7 | 87.0% | 1.69 MB | 129.5 | 86,425 |
| **Passive-Sync** | `ideal` | 30/30 (100.0%) | 99.14 ± 0.12% | 4293.1 ± 1866.5 | 17342.5 | 88.0 ± 24.3 | 20.4 | 86.6% | 3.53 MB | 743.3 | 315,807 |
| **Passive-Sync** | `range_25m` | 30/30 (100.0%) | 99.27 ± 0.26% | 5388.4 ± 2728.4 | 21918.2 | 112.3 ± 45.1 | 20.0 | 88.7% | 2.71 MB | 291.8 | 205,521 |
| **Passive-Sync** | `range_12m_drop50` | 30/30 (100.0%) | 99.31 ± 0.27% | 6316.3 ± 3193.7 | 25588.7 | 132.6 ± 45.9 | 22.4 | 84.6% | 2.20 MB | 184.1 | 132,938 |
| **Passive-Sync** | `range_8m_blackout30` | 30/30 (100.0%) | 99.38 ± 0.28% | 7683.3 ± 4430.1 | 31157.3 | 162.7 ± 70.2 | 29.8 | 88.5% | 1.61 MB | 129.5 | 82,361 |
| **w/o MI (Event A)** | `ideal` | 30/30 (100.0%) | 99.12 ± 0.13% | 4063.1 ± 1660.9 | 16136.7 | 83.6 ± 21.6 | 19.2 | 85.9% | 3.56 MB | 700.6 | 339,200 |
| **w/o MI (Event A)** | `range_25m` | 29/30 (96.7%) | 99.24 ± 0.20% | 5599.4 ± 2935.3 | 22612.4 | 114.2 ± 49.2 | 19.2 | 86.8% | 2.69 MB | 305.6 | 200,056 |
| **w/o MI (Event A)** | `range_12m_drop50` | 30/30 (100.0%) | 99.34 ± 0.24% | 6350.2 ± 3078.3 | 25700.3 | 134.1 ± 44.4 | 23.2 | 82.5% | 2.14 MB | 210.8 | 131,379 |
| **w/o MI (Event A)** | `range_8m_blackout30` | 28/30 (93.3%) | 98.95 ± 2.02% | 8106.0 ± 4418.9 | 32367.7 | 171.5 ± 66.3 | 31.3 | 80.1% | 1.63 MB | 122.3 | 79,850 |
| **w/o Reflection (m)** | `ideal` | 30/30 (100.0%) | 99.14 ± 0.13% | 4353.6 ± 1838.6 | 17217.5 | 90.3 ± 26.1 | 20.4 | 85.9% | 3.55 MB | 751.2 | 323,993 |
| **w/o Reflection (m)** | `range_25m` | 30/30 (100.0%) | 99.34 ± 0.24% | 5648.7 ± 2490.5 | 22639.4 | 115.1 ± 37.9 | 21.1 | 88.2% | 2.82 MB | 327.8 | 202,231 |
| **w/o Reflection (m)** | `range_12m_drop50` | 30/30 (100.0%) | 99.30 ± 0.28% | 7014.7 ± 4093.7 | 28334.5 | 142.0 ± 59.1 | 28.1 | 88.3% | 2.19 MB | 191.1 | 124,576 |
| **w/o Reflection (m)** | `range_8m_blackout30` | 30/30 (100.0%) | 99.26 ± 0.21% | 6956.6 ± 3816.1 | 27971.6 | 146.1 ± 56.4 | 28.9 | 82.0% | 1.69 MB | 124.4 | 93,359 |
| **Ours** | `ideal` | **30/30 (100.0%)** | 99.12 ± 0.11% | 4191.6 ± 1862.9 | 16461.4 | 84.7 ± 25.4 | 19.4 | 86.3% | 3.53 MB | 710.5 | 338,646 |
| **Ours** | `range_25m` | **30/30 (100.0%)** | 99.21 ± 0.21% | **5182.3 ± 2401.7** | **20804.5** | **106.0 ± 35.0** | **18.6** | 84.6% | 2.79 MB | 296.5 | 212,854 |
| **Ours** | `range_12m_drop50` | **30/30 (100.0%)** | 99.32 ± 0.24% | 6676.2 ± 3349.3 | 26884.7 | 139.6 ± 48.8 | 22.7 | **81.7%** | **2.06 MB** | **180.5** | 122,032 |
| **Ours** | `range_8m_blackout30` | 29/30 (96.7%) | 98.98 ± 2.05% | 7785.1 ± 4464.4 | 31286.5 | 163.7 ± 67.7 | 30.5 | 80.8% | 1.64 MB | **116.9** | 82,981 |

### Figures

- **Fig 1 — Fast-System 11D Attention MARL Convergence**: [`results_v2/fig1_rl_convergence.png`](results_v2/fig1_rl_convergence.png)
- **Fig 2 — Communication Stress Degradation Curves**: [`results_v2/fig2_comm_degradation.png`](results_v2/fig2_comm_degradation.png)
- **Fig 3 — Ablation Metrics Comparison**: [`results_v2/fig3_ablation_metrics.png`](results_v2/fig3_ablation_metrics.png)
- **Fig 4 — ProcTHOR Multi-Robot Trajectories, Room Topology & RDV/Closure Events**: [`results_v2/fig4_trajectories.png`](results_v2/fig4_trajectories.png)

---

## Upstream Attribution

This project builds upon the open-source `IR2-Multi-Robot-RL-Exploration` codebase from the MARMoT Lab (National University of Singapore):

```bibtex
@inproceedings{tan2024ir,
  title={Ir 2: Implicit rendezvous for robotic exploration teams under sparse intermittent connectivity},
  author={Tan, Derek Ming Siang and Ma, Yixiao and Liang, Jingsong and Chng, Yi Cheng and Cao, Yuhong and Sartoretti, Guillaume},
  booktitle={2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={13245--13252},
  year={2024},
  organization={IEEE}
}
```
