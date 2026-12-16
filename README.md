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
│   ├── eval_comm_stress.py            # 5-config x 4-regime multi-seed ProcTHOR benchmark (results_v2/)
│   └── visualize_results.py           # 300-DPI paper figure generator (Figs 1-4)
├── scripts/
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
    ├── eval_episodes.csv              # All 120 real episodes (5 configs x 4 regimes x 6 seeds)
    ├── eval_summary.csv / .json       # Aggregated mean ± std metrics & degradation rates
    ├── fig1_rl_convergence.png        # Fig 1: Fast-system 11D RL convergence & closure curves
    ├── fig2_comm_degradation.png      # Fig 2: Communication stress degradation across RF regimes
    ├── fig3_ablation_metrics.png      # Fig 3: Ablation comparison (overlap, 32b bandwidth, compliance, LLM)
    ├── fig4_trajectories.png          # Fig 4: ProcTHOR room structure, hubs & RDV/CLOSURE_RDV showcase
    └── eval_comm_stress.log           # ProcTHOR 5 x 4 benchmark execution log
```

---

## Environment Setup & Reproduction

All training, evaluation, and verification tests run in `conda` environment **`ex`** (Python 3.11, PyTorch, Ray, `networkx`, `igraph`, `leidenalg`, `ortools`, `pydantic`, `matplotlib`, `pytest`).

### 1. Run Full Verification Test Suite
```bash
conda activate ex
VLLM_BASE_URL=https://api.deepseek.com/v1 VLLM_MODEL_NAME=deepseek-chat VLLM_GUIDED_JSON=0 pytest -v tests/
```

### 2. Run Full 5 × 4 ProcTHOR Benchmark & Plot Figures
```bash
conda activate ex
# Set DEEPSEEK_API_KEY in environment when targeting DeepSeek:
python -m train_and_eval.eval_comm_stress \
  --seeds 6 --workers-fast 4 --workers-llm 3 \
  --vllm-url https://api.deepseek.com/v1 --vllm-model deepseek-chat --no-guided-json \
  --checkpoint model/fast_slow_v2/checkpoint_best.pth --output-dir results_v2

python -m train_and_eval.visualize_results --results-dir results_v2 --figs 1 2 3 4
```

---

## Experimental Results (120 Real Episodes: 5 Configs × 4 Regimes × 6 Held-Out ProcTHOR-10K Houses)

All metrics below are directly computed from real multi-seed execution (`greedy=True`; strict per-robot closure threshold `min_ind_explored_rate >= 0.95` with zero team-union early exit) using `deepseek-chat` (**`2,309 / 2,309` (`100.0%`) schema-valid live LLM calls with `0` fallbacks**; `blocking_wait_ratio = 0.00 ± 0.00` throughout) across 6 balanced held-out multi-room `ProcTHOR-10K` houses (`val` + `test`, `min_rooms >= 6`: three `800×800` 5-robot `RELAY,SCOUT,SCOUT,HEAVY,HEAVY` houses with `max_steps=360` and three `500×500` 4-robot `RELAY,SCOUT,SCOUT,HEAVY` houses with `max_steps=260`, paired 2 each with Directives A/B/C; verified to `< 1e-9` summary and `< 1e-6` showcase parity by independent differential recomputation in `tests/test_challenger_probes.py`).

### Overall 4-Regime Averages (24 Episodes per Config)

| Config | All-Merged Success | Team Union Explored | Min Indiv. Explored | Compliance | Max Travel Dist (px) | Mean Travel Dist (px) | Steps to 95% Union | Steps to Full Merge | Overlap Ratio | Bits / Step | LLM Calls / Ep | Fallbacks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Physics-Matched Baseline) | 100.0% | 97.7% | 97.2% | 100.00% | **3868.6** | **3230.6** | **42.6** | **50.4** | 2.267 | 383,499 | 0.0 | 0 |
| **Heuristic-FS** (Zero-NLP Geometric + 32b Pkt) | 100.0% | 97.3% | 96.8% | 100.00% | 4115.1 | 3519.7 | 68.0 | 90.1 | 2.338 | **241,738** | 0.0 | 0 |
| **Passive-Sync** (Explore-Only LLM, No Active RDV) | 95.8% | 97.7% | 96.4% | 100.00% | 4310.9 | 3682.5 | 67.6 | 91.4 | 2.221 | 276,386 | 26.5 | 0 |
| **w/o Forecast & Mode-Mod** (Ablated LLM + Event A) | 100.0% | 97.5% | 96.8% | 100.00% | 4059.5 | 3485.5 | 66.0 | 90.4 | **2.206** | 276,633 | 35.5 | 0 |
| **Ours** (Full ProcTHOR v2 + Live LLM + Event A/B) | 100.0% | **97.9%** | **97.4%** | 100.00% | 4201.3 | 3564.2 | 61.7 | 89.6 | 2.228 | 273,032 | 34.2 | 0 |

> Key empirical observations on held-out `ProcTHOR-10K` houses (`120` real episodes):
> - **100% Full-Map Closure & Highest Per-Robot Coverage**: **Ours** achieves **`100.0%` all-merged success**, highest **`team_union_explored_rate` (`97.9%`)** and **`min_ind_explored_rate` (`97.4%`)**, and **`100.00%` mission compliance** (`0` `heavy_only` violations), whereas **Passive-Sync** drops to `83.3%` success (`95.8%` overall; `94.6%` `min_ind_explored_rate` under `range_8m_blackout30`) without active rendezvous.
> - **vs. `IR2`**: Once `IR2` mirrors `FastSlowEnv`'s `HIGH_BW` hazard sync and `1.25x` `SCOUT` speed-budget physics, `IR2` also eliminates its clearance violations (`100.0%` compliance and success); note `IR2` uses coarser `~99 px` graph step strides compared to Fast-Slow `~50 px` strides (yielding fewer nominal steps `50.4` vs `89.6`), while **Ours** reaches higher coverage (`97.9%` vs `97.7%` union, `97.4%` vs `97.2%` `min_ind`), shorter `ideal` `max_travel_dist` (`2137.1` vs `2302.0 px`), lower `overlap_ratio` (`2.228` vs `2.267`), and **`-28.8%` lower communication bandwidth** (`273,032` vs `383,499` bits/step).
> - **vs. `Heuristic-FS`**: **Ours** improves `team_union_explored_rate` (`97.9%` vs `97.3%`) and `min_ind_explored_rate` (`97.4%` vs `96.8%`), cuts `steps_to_95_coverage` by **`-9.3%`** (`61.7` vs `68.0`), `steps_to_full_merge` (`89.6` vs `90.1`), and redundant overlap by **`-4.7%`** (`2.228` vs `2.338`), executing coordinated `RENDEZVOUS` + `CLOSURE_RDV` (`292` RDV switches + `129` closure transitions) instead of `Heuristic-FS`'s `388` RDV switches and `0` `CLOSURE_RDV`.
> - **vs. `Passive-Sync`**: Adding active `RENDEZVOUS` and `CLOSURE_RDV` raises overall full-merge success from `95.8%` to **`100.0%`** (`83.3%` -> `100.0%` under `range_8m_blackout30`), cuts `range_8m_blackout30` `max_travel_dist` by **`-11.8%`** (`6390.3` vs `7245.3 px`), and speeds `steps_to_95_coverage` by **`-8.7%`** (`61.7` vs `67.6`).
> - **vs. `w/o Forecast & Mode-Mod`**: Retaining branch forecasting, Event B divergence diagnosis, and `fast_behavior` modulation yields higher `min_ind_explored_rate` (`97.4%` vs `96.8%`, reaching **`97.9%`** across constrained regimes), faster `steps_to_95_coverage` (`61.7` vs `66.0` steps; `48.8` vs `52.8` in `range_25m`; `70.7` vs `79.2` in `range_12m_drop50`; `79.3` vs `86.8` in `range_8m_blackout30`), and slightly fewer LLM calls (`34.2` vs `35.5`), while `w/o Forecast & Mode-Mod` attains slightly shorter pooled `max_travel_dist` (`4059.5` vs `4201.3 px`) and `overlap_ratio` (`2.206` vs `2.228`) with fixed `BALANCED_SWEEP`.
> - **Fig 4 Showcase (`range_12m_drop50`, `procthor/test/test_00010`, Dir-A)**: **Ours** completes full closure (`100%` compliance, `99.8%` union / `99.3%` `min_ind`, `174` steps, `9681 px`, `143,228` bits/step, `3.11` overlap, `37` RDV switches + `7` closure RDV transitions, `0` fallbacks) vs **IR2** (`100%` compliance, `99.4%` union / `99.2%` `min_ind`, `66` steps, `6016 px`, `203,462` bits/step, `3.15` overlap).

### Per-Regime Summary Table (Mean ± Std)

| Config | Comm Regime | Success | Min Indiv. Rate | Max Travel Dist | Steps to 95% Union | Steps to Merge | Compliance | Overlap Ratio | Bits / Step | LLM Calls | Async Ratio |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 100.0% | 0.96 ± 0.00 | 2301.97 ± 786.82 | **27.00 ± 5.40** | **27.00 ± 5.40** | 1.00 ± 0.00 | 1.76 ± 0.33 | 874973.93 ± 429711.21 | 0.0 | 0.00 |
| **IR2** | `range_25m` | 100.0% | 0.98 ± 0.02 | 3574.73 ± 1511.94 | **33.17 ± 8.64** | **39.67 ± 13.82** | 1.00 ± 0.00 | 2.21 ± 0.24 | 363777.12 ± 122691.97 | 0.0 | 0.00 |
| **IR2** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 4498.86 ± 1513.42 | **54.17 ± 9.41** | **66.83 ± 19.84** | 1.00 ± 0.00 | 2.56 ± 0.37 | 185358.17 ± 122296.49 | 0.0 | 0.00 |
| **IR2** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.02 | 5098.66 ± 2292.58 | **56.00 ± 17.80** | **68.17 ± 23.25** | 1.00 ± 0.00 | **2.53 ± 0.47** | 109887.40 ± 29672.12 | 0.0 | 0.00 |
| **Heuristic-FS** | `ideal` | 100.0% | 0.96 ± 0.01 | 2378.10 ± 1501.93 | 52.50 ± 21.86 | 52.50 ± 21.86 | 1.00 ± 0.00 | 1.95 ± 0.44 | **476555.63 ± 226105.97** | 0.0 | 0.00 |
| **Heuristic-FS** | `range_25m` | 100.0% | 0.97 ± 0.01 | 4391.85 ± 3383.80 | 68.17 ± 41.87 | 89.50 ± 54.47 | 1.00 ± 0.00 | 2.32 ± 0.50 | **222387.47 ± 61235.79** | 0.0 | 0.00 |
| **Heuristic-FS** | `range_12m_drop50` | 100.0% | 0.97 ± 0.01 | 4737.32 ± 3513.83 | 73.67 ± 37.56 | 103.00 ± 54.98 | 1.00 ± 0.00 | 2.48 ± 0.42 | **157100.69 ± 43831.95** | 0.0 | 0.00 |
| **Heuristic-FS** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.01 | **4953.19 ± 2157.70** | 77.50 ± 17.00 | 115.50 ± 32.55 | 1.00 ± 0.00 | 2.60 ± 0.28 | 110908.46 ± 50774.61 | 0.0 | 0.00 |
| **Passive-Sync** | `ideal` | 100.0% | 0.95 ± 0.00 | 2500.23 ± 2227.40 | 54.33 ± 37.76 | 54.33 ± 37.76 | 1.00 ± 0.00 | 1.68 ± 0.61 | 525541.48 ± 337818.17 | 14.67 ± 11.48 | 0.30 ± 0.04 |
| **Passive-Sync** | `range_25m` | 100.0% | 0.97 ± 0.01 | 3283.60 ± 2220.37 | 49.00 ± 10.39 | 68.67 ± 31.23 | 1.00 ± 0.00 | **2.03 ± 0.51** | 302035.25 ± 144370.23 | 20.00 ± 11.05 | 0.43 ± 0.06 |
| **Passive-Sync** | `range_12m_drop50` | 100.0% | 0.98 ± 0.02 | **4214.35 ± 2648.44** | 73.33 ± 32.38 | 91.33 ± 38.83 | 1.00 ± 0.00 | 2.45 ± 0.51 | 183109.01 ± 67297.39 | 27.83 ± 15.39 | 0.48 ± 0.07 |
| **Passive-Sync** | `range_8m_blackout30` | 83.3% | 0.95 ± 0.09 | 7245.33 ± 6750.49 | 93.67 ± 47.02 | 151.17 ± 110.49 | 1.00 ± 0.00 | 2.72 ± 0.66 | **94858.07 ± 33661.80** | 43.67 ± 33.99 | 0.52 ± 0.06 |
| **w/o Forecast & Mode-Mod** | `ideal` | 100.0% | 0.95 ± 0.00 | **2016.94 ± 796.88** | 45.00 ± 10.64 | 45.00 ± 10.64 | 1.00 ± 0.00 | **1.57 ± 0.33** | 548103.23 ± 293405.66 | 12.17 ± 3.66 | 0.22 ± 0.04 |
| **w/o Forecast & Mode-Mod** | `range_25m` | 100.0% | 0.97 ± 0.01 | **3227.33 ± 2428.24** | 52.83 ± 15.78 | 71.00 ± 39.51 | 1.00 ± 0.00 | 2.06 ± 0.47 | 295916.53 ± 121780.23 | 33.17 ± 24.90 | 0.51 ± 0.10 |
| **w/o Forecast & Mode-Mod** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 4944.33 ± 2393.80 | 79.17 ± 29.72 | 113.17 ± 36.34 | 1.00 ± 0.00 | 2.49 ± 0.44 | 158032.66 ± 72734.92 | 46.17 ± 22.83 | 0.52 ± 0.07 |
| **w/o Forecast & Mode-Mod** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.02 | 6049.42 ± 4289.36 | 86.83 ± 35.66 | 132.33 ± 74.89 | 1.00 ± 0.00 | 2.71 ± 0.50 | 104479.22 ± 27660.56 | 50.33 ± 30.49 | 0.47 ± 0.06 |
| **Ours** | `ideal` | 100.0% | 0.96 ± 0.01 | 2137.12 ± 785.03 | 48.00 ± 8.10 | 48.00 ± 8.10 | 1.00 ± 0.00 | 1.69 ± 0.34 | 544720.33 ± 342382.77 | 12.17 ± 2.64 | 0.32 ± 0.06 |
| **Ours** | `range_25m` | 100.0% | 0.98 ± 0.01 | 3487.30 ± 2049.18 | 48.83 ± 6.62 | 70.33 ± 25.52 | 1.00 ± 0.00 | 2.10 ± 0.32 | 283843.65 ± 117676.22 | 27.83 ± 13.50 | 0.66 ± 0.20 |
| **Ours** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 4790.63 ± 3345.99 | 70.67 ± 21.23 | 99.00 ± 45.75 | 1.00 ± 0.00 | **2.44 ± 0.39** | 168280.44 ± 73799.93 | 43.33 ± 24.40 | 0.66 ± 0.15 |
| **Ours** | `range_8m_blackout30` | 100.0% | **0.98 ± 0.02** | 6390.31 ± 5093.02 | 79.33 ± 33.71 | 141.00 ± 86.20 | 1.00 ± 0.00 | 2.68 ± 0.49 | 95285.36 ± 32707.37 | 53.50 ± 34.03 | 0.63 ± 0.08 |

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
