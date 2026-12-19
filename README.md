# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning and room-type / hazard / RF-shield metadata compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 semantic community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection, subject to through-wall and `rf_shield_grid` RF attenuation plus `RELAY` clearance range bonuses.
  - *Long-range Narrowband Continuous Link*: Fixed **32-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 2b [`EXPLORE`, `RENDEZVOUS`, `CLOSURE_RDV`] | `qx` 6b | `qy` 6b | `unsynced_gain_lvl` 4b | `eta_or_stall` 3b | `anomaly_flag` 3b | `known_free_lvl` 5b) with surprise-gated broadcast and DDCL stochastic-dithered quantized collaborative features $F^{co}$, resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to **11D**: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}, \text{zone\_priority}_j, \text{fast\_behavior\_flag}, \text{rf\_risk}_j]$, combining macro-path guidance $b_j \in [0, 1]$, rendezvous/closure surplus utility $s_j$, local hazard/room priority and RF risk awareness, behavioral modulation, and permutation-invariant teammate features $F^{co}$.
  - Warm-starts from the 8D Fast-Slow checkpoint (`model/fast_slow/checkpoint.pth`, itself warm-started from the pretrained 6D IR2 backbone `model/stage2/checkpoint.pth`) and lifts/trains the 11D encoder, semantic channels, and $F^{co}$ cooperative head into `model/fast_slow_v2/checkpoint_best.pth` over **1,707 episodes** (`stage_a` + `stage_b` on `ProcTHOR-10K` houses with `MockSlowPlanner` and zero LLM calls; terminal 20-episode window `host_99_success = 0.95`, `premature_closure = 0.05`, `host_explored = 99.43%`).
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
│   ├── eval_comm_stress.py            # 8-config (incl. dual IR2 baselines) x 4-regime ProcTHOR benchmark (results_v2/)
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
    ├── rl_training_log.csv            # 1,707-episode zero-LLM Stage A+B ProcTHOR RL convergence log
    ├── eval_episodes.csv              # All 960 real episodes (8 configs x 4 regimes x 30 seeds)
    ├── eval_summary.csv / .json       # Aggregated mean ± std, counts (X/30) & degradation rates
    ├── fig1_rl_convergence.png        # Fig 1: Fast-system 11D RL convergence & closure curves
    ├── fig2_comm_degradation.png      # Fig 2: Communication stress degradation across RF regimes
    ├── fig3_ablation_metrics.png      # Fig 3: Ablation comparison (target overlap, MB, sync pairs, dist, LLM)
    ├── fig4_trajectories.png          # Fig 4: ProcTHOR room structure, hubs & RDV/closure events
    └── eval_comm_stress.log           # ProcTHOR 8 x 4 (N=30) benchmark execution log
```

---

## Environment Setup & Reproduction

All training, evaluation, and verification tests run in `conda` environment **`ex`** (Python 3.11, PyTorch, Ray, `networkx`, `igraph`, `leidenalg`, `ortools`, `pydantic`, `matplotlib`, `pytest`).

### 1. Run Full Verification Test Suite
```bash
conda activate ex
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_MODEL_NAME=Qwen/Qwen2.5-7B-Instruct VLLM_GUIDED_JSON=1 pytest -v tests/
```

### 2. Run Full 8 × 4 × 30 ProcTHOR Benchmark & Plot Figures (Local vLLM)
```bash
conda activate ex
bash scripts/start_vllm.sh
python -m train_and_eval.eval_comm_stress \
  --seeds 30 --base-seed 4200 --done-thresh 0.99 --workers-fast 16 --workers-llm 12 \
  --vllm-url http://127.0.0.1:8000/v1 --vllm-model Qwen/Qwen2.5-7B-Instruct \
  --checkpoint model/fast_slow_v2/checkpoint_best.pth \
  --ir2-checkpoint model/stage2/checkpoint.pth \
  --output-dir results_v2

python -m train_and_eval.visualize_results --results-dir results_v2 --figs 1 2 3 4
```

---

## Experimental Results (960 Real Episodes: 8 Configs × 4 Regimes × 30 Held-Out ProcTHOR-10K Houses)

All metrics below are directly computed from real multi-seed execution (`greedy=True`; **100% Zero-GT Decentralized Host Frontier-Closure + 32-bit `RECALL`/`ACK` Termination Protocol** at target coverage threshold `0.99`, alongside non-decentralized reference `IR2 (Native)`) using local **`vLLM` (`Qwen/Qwen2.5-7B-Instruct-AWQ`, `guided_json`)** (**`29,325 / 29,333` (`99.97%`) schema-valid live LLM calls overall; `5,770 / 5,774` (`99.93%`) in `Ours`; `blocking_wait_ratio = 0.00 ± 0.00` across all 960 episodes**) across **30 distinct** held-out multi-room `ProcTHOR-10K` houses (`base_seed=4200`, `val` + `test`, `min_rooms >= 6`: fifteen `800×800` 5-robot `RELAY,SCOUT,SCOUT,HEAVY,HEAVY` houses with `max_steps=360` and fifteen `500×500` 4-robot `RELAY,SCOUT,SCOUT,HEAVY` houses with `max_steps=260`, paired 10 each with Directives A/B/C; verified to `< 1e-9` summary and `< 1e-6` showcase parity by independent differential recomputation in `tests/test_challenger_probes.py`).

### Overall Pooled 4-Regime Averages (120 Episodes per Config; 30 Houses / Regime)

| 方法组 (Config) | 去中心化收敛 (`host99`) | 过早停机 (`prem`) | `HEAVY` 宿主覆盖 | 全员 ≥99% (参考) | 最大单机路程 (px) ↓ | 团队总路程 (px) ↓ | 总步数 ↓ | LLM 次数 (回退) | 目标重合率 (%) ↓ | 总通信量 (MB) | Bits / Step | 高带宽对步数 ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`IR2 (Native)`* *(全局上帝停机参考，无自主召回)* | *0/120 (0.0%)* | *0/120* | *99.30%* | *116/120* | *5815.7 ± 4296.1* | *23249.3* | *74.0 ± 59.1* | *0.0 (0)* | *N/A* | *1.99 MB* | *319,441* | *157.5* |
| **`IR2` (Same Recall Stop)** *(同协议去中心化召回基线)* | 39/120 (32.5%) | 4/120 | 99.54% | 113/120 | 17480.9 ± 11197.1 | 66814.1 | 231.3 ± 129.3 | 0.0 (0) | N/A | **2.02 MB** | 118,234 *(低频步拉长)* | 706.9 |
| **`Heuristic-FS`** *(纯规则分层 + 32b 微包)* | 79/120 (65.8%) | **3/120** | 99.57% | 106/120 | 9184.4 ± 5877.1 | 38083.9 | 210.5 ± 111.4 | 0.0 (0) | **85.6%** | 2.57 MB | **115,093** | 576.8 |
| **`Fixed-30 LLM`** *(固定 30 步 LLM)* | 99/120 (82.5%) | 4/120 | 99.64% | 91/120 | 7253.8 ± 4386.1 | 29192.9 | 170.8 ± 90.6 | **44.4 (0)** | 88.7% | 2.44 MB | 140,953 | 433.4 |
| **`Passive-Sync`** *(无主动会合 RDV)* | 100/120 (83.3%) | 6/120 | 99.64% | 100/120 | 7189.4 ± 4688.5 | 28870.4 | 167.1 ± 93.4 | 48.1 (1) | 90.3% | 2.54 MB | 149,790 | 416.3 |
| **`w/o MI (Event A)`** *(去掉 MI 触发器)* | 98/120 (81.7%) | 5/120 | **99.65%** | 98/120 | 7732.4 ± 5061.5 | 31357.1 | 178.3 ± 98.7 | 52.4 (3) | 88.3% | 2.51 MB | 137,544 | 472.6 |
| **`w/o Reflection (m)`** *(去掉反思记忆 `m`)* | 101/120 (84.2%) | **3/120** | 99.64% | 102/120 | **7051.6 ± 4567.8** | **28489.9** | **165.2 ± 92.8** | 51.4 (0) | 88.3% | 2.54 MB | 150,301 | **407.8** |
| **`Ours` (完整方案：MI + `m` + RDV)** | **103/120 (85.8%)** | 4/120 | **99.65%** | 104/120 | 7262.7 ± 4428.4 | 29282.8 | 167.3 ± 86.5 | 48.1 (4) | 89.5% | 2.55 MB | 144,188 | 422.0 |

> Key empirical observations on **960** real episodes (`30` distinct held-out `ProcTHOR-10K` houses, Zero-GT decentralized `0.99` host-closure + 32-bit `RECALL`/`ACK` recall, local `Qwen2.5-7B-Instruct-AWQ`):
> - **去中心化自主收敛总榜第一（`103/120 = 85.8%`）**：在零上帝视角的真实去中心化召回协议下，**`Ours`** 取得全场最高的 `host_99_success`（**`103/120`**, `premature_closure = 4/120`, `host_explored = 99.65%`, `team_union = 99.66%`），并在全部 LLM 组中拥有最短的召回传播耗时（`recall_propagation_steps = 11.6 ± 22.5` vs `Fixed-30 LLM` `13.7` / `Passive-Sync` `13.8` / `w/o MI` `13.8` / `w/o Reflection` `12.4`）。
> - **对比同协议基线 `IR2` (Same Recall Stop)**：当剥离上帝视角全局合图判定后，`IR2` 即使启用相同召回通信与枢纽巡逻逻辑，其去中心化收敛率也骤降至 **`39/120 (32.5%)`**、最大单机路程暴涨至 **`17,480.9 px`**；**`Ours`** 将收敛率提升 **`+53.3` 个百分点**（**`103/120`** vs `39/120`）、将最大单机路程缩短 **`-58.5%`**（`7,262.7` vs `17,480.9 px`）、团队总路程缩短 **`-56.2%`**（`29,282.8` vs `66,814.1 px`）、回合总步数缩短 **`-27.7%`**（`167.3` vs `231.3`）。
> - **极端间歇黑障（`range_8m_blackout30`, `N=30`）全面领跑全组**：在通信退化最严酷的 8m + 30步黑障档位下，其余方案收敛率与路程明显劣化，而 **`Ours`** 保持零掉点 **`26/30 (86.7%)`**（同组 `ideal` 也为 `26/30`），显著优于 `w/o MI`（`24/30`, `80.0%`）、`Passive-Sync`（`23/30`, `76.7%`）、`w/o Reflection`（`23/30`, `76.7%`）、`Fixed-30 LLM`（`20/30`, `66.7%`）、`Heuristic-FS`（`17/30`, `56.7%`）与 `IR2`（`11/30`, `36.7%`），并在所有去中心化配置中取得**最短最大单机路程（`8,282.4 px`）**、**最少步数（`197.2`）**、**最少高带宽对步数（`107.4`）**及 LLM 组中**最少调用次数（`55.3` 次，比 `w/o Reflection` 节省 `17.1%`）**。
> - **vs. `Heuristic-FS`**：**`Ours`** 将去中心化收敛率提升 **`+20.0` 个百分点**（`103/120` vs `79/120`），最大单机路程缩短 **`-20.9%`**（`7,262.7` vs `9,184.4 px`），团队总路程缩短 **`-23.1%`**（`29,282.8` vs `38,083.9 px`），高带宽同步对步数减少 **`-26.8%`**（`422.0` vs `576.8`）。
> - **Fig 4 Showcase (`range_12m_drop50`, `procthor/test/test_00010 | Dir-A`)**：**`Ours`** 完成完整去中心化闭环与召回（`Union: 99.8%` / `Host: 99.8%` / `Comp: 100%`, `184 + 22 = 206` steps, **`9,850 px`** max dist, `41,428 px` team dist, `3.05` overlap, `1` RDV switch, `1` Closure RDV, `74` LLM calls / `0` fallbacks）vs **`IR2` (Same Recall)** 超时未收敛（`Union: 99.8%` / `Host: 99.8%`, timeout at `360` steps, `0` recall propagation, **`33,117 px`** max dist [`3.36x`], `129,764 px` team dist, `3.38` overlap）。

### Per-Regime Summary Table (Mean ± Std, `N=30` Houses per Cell)

> Italicized `IR2 (Native)` serves as a non-decentralized global-stop reference; **bold** marks the best result among the 7 decentralized configurations within each regime.

| Config | Comm Regime | `host99` (`prem`) | Min Indiv. Rate | Max Travel Dist (px) | 团队总路程 (px) | Steps | LLM Calls | Overlap Ratio | 总通信量 | 高带宽对步数 | Bits / Step |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`IR2 (Native)`* | *`ideal`* | *0/30 (0)* | *99.21 ± 0.18%* | *3457.2 ± 1246.3* | *13333.6* | *36.4 ± 9.9* | *0.0* | *1.92 ± 0.32* | *3.40 MB* | *305.9* | *725,900* |
| *`IR2 (Native)`* | *`range_25m`* | *0/30 (0)* | *99.27 ± 0.17%* | *4580.5 ± 1888.8* | *18006.9* | *50.2 ± 16.4* | *0.0* | *2.29 ± 0.30* | *1.98 MB* | *118.2* | *319,435* |
| *`IR2 (Native)`* | *`range_12m_drop50`* | *0/30 (0)* | *99.24 ± 0.21%* | *6744.8 ± 4103.5* | *26638.2* | *86.8 ± 51.6* | *0.0* | *2.54 ± 0.30* | *1.45 MB* | *107.9* | *149,021* |
| *`IR2 (Native)`* | *`range_8m_blackout30`* | *0/30 (0)* | *99.10 ± 0.45%* | *8480.2 ± 6181.2* | *35018.5* | *122.9 ± 81.4* | *0.0* | *2.74 ± 0.35* | *1.13 MB* | *97.9* | *83,409* |
| **`IR2` (Recall)** | `ideal` | 12/30 (0) | 99.58 ± 0.23% | 16542.3 ± 12078.0 | 62455.6 | 209.2 ± 144.9 | 0.0 | 2.25 ± 0.30 | **3.46 MB** | 1815.0 | 249,305 |
| **`IR2` (Recall)** | `range_25m` | 8/30 (2) | 99.32 ± 1.33% | 18003.1 ± 12263.3 | 69020.4 | 231.6 ± 140.6 | 0.0 | 2.52 ± 0.32 | **2.01 MB** | 596.5 | **116,660** |
| **`IR2` (Recall)** | `range_12m_drop50` | 8/30 (1) | **99.51 ± 0.33%** | 18516.2 ± 10733.1 | 68998.1 | 243.9 ± 117.6 | 0.0 | 2.68 ± 0.32 | **1.47 MB** | 262.2 | **62,653** |
| **`IR2` (Recall)** | `range_8m_blackout30` | 11/30 (1) | 99.23 ± 1.21% | 16862.1 ± 10015.2 | 66782.4 | 240.4 ± 115.3 | 0.0 | 2.83 ± 0.34 | **1.15 MB** | 153.9 | **44,317** |
| **`Heuristic-FS`** | `ideal` | 23/30 (1) | 99.54 ± 0.32% | 7592.7 ± 5622.2 | 31925.5 | 171.2 ± 108.5 | 0.0 | 2.39 ± 0.37 | 3.58 MB | 1511.9 | **190,583** |
| **`Heuristic-FS`** | `range_25m` | 20/30 (2) | 99.31 ± 0.51% | 8475.5 ± 5981.4 | 35564.4 | 187.3 ± 114.2 | 0.0 | **2.46 ± 0.43** | 2.81 MB | 367.3 | 134,402 |
| **`Heuristic-FS`** | `range_12m_drop50` | 19/30 (0) | 98.05 ± 5.41% | 10134.2 ± 6098.4 | 41577.3 | 231.7 ± 109.7 | 0.0 | 2.69 ± 0.39 | 2.14 MB | 260.7 | 78,479 |
| **`Heuristic-FS`** | `range_8m_blackout30` | 17/30 (0) | 97.69 ± 5.65% | 10535.1 ± 5585.6 | 43268.5 | 251.7 ± 98.4 | 0.0 | **2.77 ± 0.42** | 1.75 MB | 167.3 | 56,909 |
| **`Fixed-30 LLM`** | `ideal` | 24/30 (2) | 99.57 ± 0.36% | 5645.0 ± 4458.5 | 23282.4 | 128.9 ± 92.8 | 41.2 | **2.15 ± 0.45** | 3.59 MB | 1115.1 | 265,051 |
| **`Fixed-30 LLM`** | `range_25m` | **29/30 (1)** | 96.04 ± 8.05% | 6845.5 ± 3284.8 | 27550.4 | 152.8 ± 61.2 | **35.2** | 2.57 ± 0.44 | 2.68 MB | 330.9 | 146,108 |
| **`Fixed-30 LLM`** | `range_12m_drop50` | **26/30 (1)** | 95.25 ± 7.81% | **7186.5 ± 3680.5** | **29079.7** | **176.4 ± 76.3** | **41.9** | 2.68 ± 0.40 | 1.99 MB | **162.6** | 96,986 |
| **`Fixed-30 LLM`** | `range_8m_blackout30` | 20/30 (0) | 97.90 ± 4.83% | 9338.3 ± 5232.3 | 36859.3 | 225.1 ± 101.2 | 59.3 | 2.91 ± 0.42 | 1.49 MB | 125.2 | 55,668 |
| **`Passive-Sync`** | `ideal` | 24/30 (3) | 99.56 ± 0.33% | 5572.9 ± 4073.3 | 22558.5 | 125.9 ± 82.7 | 41.2 | 2.18 ± 0.49 | 3.60 MB | 1069.9 | 269,414 |
| **`Passive-Sync`** | `range_25m` | 28/30 (1) | 99.39 ± 0.57% | 6651.3 ± 4370.4 | 27199.9 | 146.4 ± 77.8 | 40.2 | 2.53 ± 0.42 | 2.87 MB | 319.2 | 165,217 |
| **`Passive-Sync`** | `range_12m_drop50` | 25/30 (1) | 98.35 ± 4.43% | 7704.9 ± 4714.1 | 30643.8 | 181.8 ± 93.1 | 50.8 | 2.70 ± 0.38 | 2.14 MB | 163.8 | 105,053 |
| **`Passive-Sync`** | `range_8m_blackout30` | 23/30 (1) | 98.53 ± 2.87% | 8828.5 ± 5121.4 | 35079.2 | 214.2 ± 97.8 | 60.2 | 2.89 ± 0.42 | 1.54 MB | 112.5 | 59,475 |
| **`w/o MI (Event A)`** | `ideal` | 23/30 (3) | 99.57 ± 0.35% | 6505.4 ± 4956.5 | 26503.2 | 149.3 ± 103.6 | 49.8 | 2.22 ± 0.43 | 3.59 MB | 1291.1 | 239,122 |
| **`w/o MI (Event A)`** | `range_25m` | 25/30 (1) | **99.51 ± 0.46%** | 7545.7 ± 5199.1 | 30818.0 | 165.1 ± 95.6 | 47.9 | 2.60 ± 0.47 | 2.82 MB | 317.7 | 156,280 |
| **`w/o MI (Event A)`** | `range_12m_drop50` | **26/30 (1)** | 98.20 ± 3.68% | 7771.4 ± 4563.2 | 31564.9 | 182.8 ± 87.3 | 51.7 | 2.68 ± 0.43 | 2.00 MB | 166.4 | 93,879 |
| **`w/o MI (Event A)`** | `range_8m_blackout30` | 24/30 (0) | 98.34 ± 3.42% | 9107.1 ± 5399.7 | 36542.4 | 215.9 ± 99.6 | 60.1 | 2.86 ± 0.51 | 1.61 MB | 115.2 | 60,896 |
| **`w/o Reflection (m)`** | `ideal` | **27/30 (1)** | **99.64 ± 0.24%** | **5446.6 ± 3659.5** | **21944.1** | **123.2 ± 73.3** | **39.5** | 2.17 ± 0.37 | 3.62 MB | **1040.7** | 269,260 |
| **`w/o Reflection (m)`** | `range_25m` | 26/30 (2) | 96.74 ± 5.73% | **6168.3 ± 4053.3** | **25744.6** | **139.6 ± 80.1** | 43.1 | 2.49 ± 0.45 | 2.74 MB | **291.5** | 162,562 |
| **`w/o Reflection (m)`** | `range_12m_drop50` | 25/30 (0) | 98.80 ± 2.89% | 7768.5 ± 4528.1 | 31332.9 | 186.1 ± 91.5 | 56.4 | **2.66 ± 0.45** | 2.09 MB | 175.1 | 102,092 |
| **`w/o Reflection (m)`** | `range_8m_blackout30` | 23/30 (0) | **99.36 ± 0.79%** | 8823.1 ± 5295.7 | 34938.0 | 211.7 ± 100.0 | 66.7 | 2.79 ± 0.42 | 1.71 MB | 123.7 | 67,292 |
| **`Ours`** | `ideal` | 26/30 (1) | 99.62 ± 0.27% | 5755.8 ± 3005.7 | 22877.9 | 132.6 ± 68.4 | 41.0 | 2.21 ± 0.43 | 3.60 MB | 1085.1 | 251,262 |
| **`Ours`** | `range_25m` | 26/30 (1) | 97.79 ± 6.30% | 7218.9 ± 5307.2 | 29900.1 | 156.5 ± 96.2 | 44.8 | 2.53 ± 0.52 | 2.76 MB | 319.3 | 158,109 |
| **`Ours`** | `range_12m_drop50` | 25/30 (1) | 99.10 ± 1.74% | 7793.5 ± 4166.3 | 31387.8 | 183.0 ± 80.3 | 51.3 | 2.70 ± 0.40 | 2.19 MB | 176.1 | 101,054 |
| **`Ours`** | `range_8m_blackout30` | **26/30 (1)** | 98.65 ± 3.04% | **8282.4 ± 4711.1** | **32965.4** | **197.2 ± 88.3** | **55.3** | 2.84 ± 0.38 | 1.64 MB | **107.4** | 66,327 |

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
