# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning and room-type / hazard / RF-shield metadata compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 semantic community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection, subject to through-wall and `rf_shield_grid` RF attenuation plus `RELAY` clearance range bonuses.
  - *Long-range Narrowband Continuous Link*: Fixed **32-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 2b [`EXPLORE`, `RENDEZVOUS`, `CLOSURE_RDV`] | `qx` 6b | `qy` 6b | `unsynced_gain_lvl` 4b | `known_free_lvl` 4b | `eta_or_stall` 4b | `anomaly_flag` 3b) with surprise-gated broadcast and DDCL stochastic-dithered quantized collaborative features $F^{co}$, resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to **11D**: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}, r_{\text{hazard}, j}, r_{\text{shield}, j}, r_{\text{prio}, j}]$, combining macro-path guidance $b_j \in [0, 1]$, rendezvous/closure surplus utility $s_j$, local hazard/RF awareness, and permutation-invariant teammate features $F^{co}$.
  - Warm-starts from the pretrained IR2 exploration backbone (`model/stage2/checkpoint.pth`, preserving the 6-dim graph attention encoder/pointer while residually initializing the cross-scale, semantic, and $F^{co}$ cooperative channels into `model/fast_slow_v2/checkpoint_best.pth`), trained over **1,700 episodes** (`stage_a` + `stage_b` on `ProcTHOR-10K` houses with `MockSlowPlanner` and zero LLM calls).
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

All metrics below are directly computed from real multi-seed execution (`greedy=True`; strict per-robot closure threshold `min_ind_explored_rate >= 0.95` with zero team-union early exit) using `deepseek-chat` (**`2,312 / 2,312` (`100.0%`) schema-valid live LLM calls with `0` fallbacks**; `blocking_wait_ratio = 0.00 ± 0.00` throughout) across 6 balanced held-out multi-room `ProcTHOR-10K` houses (`val` + `test`, `min_rooms >= 6`: three `800×800` 5-robot `RELAY,SCOUT,SCOUT,HEAVY,HEAVY` houses with `max_steps=360` and three `500×500` 4-robot `RELAY,SCOUT,SCOUT,HEAVY` houses with `max_steps=260`, paired 2 each with Directives A/B/C; verified to `< 1e-9` by independent differential recomputation in `tests/test_challenger_probes.py`).

### Overall 4-Regime Averages (24 Episodes per Config)

| Config | All-Merged Success | Team Union Explored | Min Indiv. Explored | Compliance | Max Travel Dist (px) | Mean Travel Dist (px) | Steps to 95% Union | Steps to Full Merge | Overlap Ratio | Bits / Step | LLM Calls / Ep | Fallbacks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Physics-Matched Baseline) | 95.8% | 97.8% | 96.8% | 97.36% | 4339.3 | 3636.9 | 45.5 | 62.3 | 2.274 | 356,402 | 0.0 | 0 |
| **Heuristic-FS** (Zero-NLP Geometric + 32b Pkt) | 100.0% | 97.4% | 97.0% | 100.00% | 4480.4 | 3815.5 | 71.1 | 97.0 | 2.327 | 248,602 | 0.0 | 0 |
| **Passive-Sync** (Explore-Only LLM, No Active RDV) | 95.8% | 97.7% | 96.4% | 100.00% | 4310.9 | 3682.5 | 67.6 | 91.4 | 2.221 | 276,386 | 26.5 | 0 |
| **w/o Forecast & Mode-Mod** (Ablated LLM + Event A) | 100.0% | 97.5% | 96.8% | 100.00% | **4059.5** | **3485.5** | 66.0 | 90.4 | **2.206** | 276,633 | 35.5 | 0 |
| **Ours** (Full ProcTHOR v2 + Live LLM + Event A/B) | **100.0%** | **97.9%** | **97.4%** | **100.00%** | 4219.0 | 3594.6 | 62.2 | 90.6 | 2.231 | 272,492 | 34.3 | **0** |

> Key empirical observations on held-out `ProcTHOR-10K` houses (`120` real episodes):
> - **100% Full-Map Closure & Zero Clearance Violations**: **Ours** achieves **`100.0%` all-merged success**, highest **`min_ind_explored_rate` (`97.4%`)** and **`team_union_explored_rate` (`97.9%`)**, and **`100.00%` mission compliance** (`0` `heavy_only` violations), whereas **IR2** drops to `83.3%` full-merge success and `91.9%` compliance (`97.36%` overall) under `range_8m_blackout30` and **Passive-Sync** drops to `83.3%` success (`94.6%` `min_ind_explored_rate`) without active rendezvous.
> - **vs. `IR2`**: Note `IR2` uses coarser `~99 px` graph step strides compared to Fast-Slow `~50 px` strides (yielding fewer nominal steps `62.3` vs `90.6`), yet **Ours** travels shorter physical `max_travel_dist` (`4219.0` vs `4339.3 px`, `-2.8%`; `2137.1` vs `2594.1 px` under `ideal`) and cuts communication bandwidth by **`-23.5%`** (`272,492` vs `356,402` bits/step) while eliminating non-closure failures and hazard violations.
> - **vs. `Heuristic-FS`**: **Ours** reduces `max_travel_dist` by **`-5.8%`** (`4219.0` vs `4480.4 px`), `steps_to_95_coverage` by **`-12.5%`** (`62.2` vs `71.1`), `steps_to_full_merge` by **`-6.6%`** (`90.6` vs `97.0`), and redundant overlap by **`-4.1%`** (`2.231` vs `2.327`), executing coordinated `RENDEZVOUS` + `CLOSURE_RDV` (`280` RDV switches + `135` closure transitions) instead of chattering RDV ping-pong (`965` switches, `0` `CLOSURE_RDV`).
> - **vs. `Passive-Sync`**: Adding active `RENDEZVOUS` and `CLOSURE_RDV` raises overall full-merge success from `95.8%` to **`100.0%`** (`83.3%` -> `100.0%` under `range_8m_blackout30`), cuts `range_8m_blackout30` `max_travel_dist` by **`-11.8%`** (`6390.3` vs `7245.3 px`), and speeds `steps_to_95_coverage` by **`-8.0%`** (`62.2` vs `67.6`).
> - **vs. `w/o Forecast & Mode-Mod`**: Retaining branch forecasting, Event B divergence diagnosis, and `fast_behavior` modulation yields higher `min_ind_explored_rate` (`97.4%` vs `96.8%`, reaching **`98.0%`** across constrained regimes), faster `steps_to_95_coverage` (`62.2` vs `66.0` steps; `48.8` vs `52.8` in `range_25m`; `79.3` vs `86.8` in `range_8m_blackout30`), and slightly fewer LLM calls (`34.3` vs `35.5`), while `w/o Forecast & Mode-Mod` attains slightly shorter pooled `max_travel_dist` (`4059.5` vs `4219.0 px`) with fixed `BALANCED_SWEEP`.
> - **Fig 4 Showcase (`range_12m_drop50`, `procthor/test/test_00010`, Dir-A)**: **Ours** completes full closure (`100%` compliance, `98.5%` union / `97.6%` `min_ind`, `105` steps, `5802 px`, `210,430` bits/step, `17` RDV switches + `9` closure RDV transitions, `0` fallbacks) vs **IR2** (`97%` compliance with 2 `heavy_only` violations, `99.0%` union, `58` steps, `4438 px`, `298,100` bits/step).

### Per-Regime Summary Table (Mean ± Std)

| Config | Comm Regime | Success | Min Indiv. Rate | Max Travel Dist | Steps to 95% Union | Steps to Merge | Compliance | Overlap Ratio | Bits / Step | LLM Calls | Async Ratio |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 100.0% | 0.96 ± 0.01 | 2594.08 ± 820.32 | 28.17 ± 4.62 | 28.17 ± 4.62 | 0.99 ± 0.03 | 1.75 ± 0.32 | 852067.87 ± 445731.86 | 0.0 | 0.00 |
| **IR2** | `range_25m` | 100.0% | 0.97 ± 0.01 | 3436.83 ± 1442.33 | 40.83 ± 8.11 | 43.67 ± 8.64 | 0.99 ± 0.01 | 2.29 ± 0.31 | 343927.30 ± 152286.47 | 0.0 | 0.00 |
| **IR2** | `range_12m_drop50` | 100.0% | 0.98 ± 0.02 | 5046.21 ± 1981.51 | 47.00 ± 12.25 | 65.50 ± 17.51 | 0.99 ± 0.01 | 2.51 ± 0.29 | 150457.37 ± 86613.52 | 0.0 | 0.00 |
| **IR2** | `range_8m_blackout30` | 83.3% | 0.96 ± 0.02 | 6280.13 ± 3270.05 | 65.83 ± 28.58 | 112.00 ± 79.19 | 0.92 ± 0.20 | 2.55 ± 0.42 | 79157.19 ± 32735.00 | 0.0 | 0.00 |
| **Heuristic-FS** | `ideal` | 100.0% | 0.96 ± 0.01 | 2378.10 ± 1501.93 | 52.50 ± 21.86 | 52.50 ± 21.86 | 1.00 ± 0.00 | 1.95 ± 0.44 | 476555.63 ± 226105.97 | 0.0 | 0.00 |
| **Heuristic-FS** | `range_25m` | 100.0% | 0.97 ± 0.01 | 4056.22 ± 3507.42 | 66.17 ± 47.13 | 86.50 ± 62.97 | 1.00 ± 0.00 | 2.09 ± 0.47 | 235385.65 ± 78196.39 | 0.0 | 0.00 |
| **Heuristic-FS** | `range_12m_drop50` | 100.0% | 0.97 ± 0.02 | 3836.25 ± 2146.90 | 68.33 ± 19.85 | 88.83 ± 33.59 | 1.00 ± 0.00 | 2.53 ± 0.36 | 183507.80 ± 75074.44 | 0.0 | 0.00 |
| **Heuristic-FS** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.02 | 7650.88 ± 6213.20 | 97.33 ± 49.22 | 160.33 ± 98.67 | 1.00 ± 0.00 | 2.74 ± 0.37 | 98958.89 ± 43472.06 | 0.0 | 0.00 |
| **Passive-Sync** | `ideal` | 100.0% | 0.95 ± 0.00 | 2500.23 ± 2227.40 | 54.33 ± 37.76 | 54.33 ± 37.76 | 1.00 ± 0.00 | 1.68 ± 0.61 | 525541.48 ± 337818.17 | 14.67 ± 11.48 | 0.30 ± 0.04 |
| **Passive-Sync** | `range_25m` | 100.0% | 0.97 ± 0.01 | 3283.60 ± 2220.37 | 49.00 ± 10.39 | 68.67 ± 31.23 | 1.00 ± 0.00 | 2.03 ± 0.51 | 302035.25 ± 144370.23 | 20.00 ± 11.05 | 0.43 ± 0.06 |
| **Passive-Sync** | `range_12m_drop50` | 100.0% | 0.98 ± 0.02 | 4214.35 ± 2648.44 | 73.33 ± 32.38 | 91.33 ± 38.83 | 1.00 ± 0.00 | 2.45 ± 0.51 | 183109.01 ± 67297.39 | 27.83 ± 15.39 | 0.48 ± 0.07 |
| **Passive-Sync** | `range_8m_blackout30` | 83.3% | 0.95 ± 0.09 | 7245.33 ± 6750.49 | 93.67 ± 47.02 | 151.17 ± 110.49 | 1.00 ± 0.00 | 2.72 ± 0.66 | 94858.07 ± 33661.80 | 43.67 ± 33.99 | 0.52 ± 0.06 |
| **w/o Forecast & Mode-Mod** | `ideal` | 100.0% | 0.95 ± 0.00 | 2016.94 ± 796.88 | 45.00 ± 10.64 | 45.00 ± 10.64 | 1.00 ± 0.00 | 1.57 ± 0.33 | 548103.23 ± 293405.66 | 12.17 ± 3.66 | 0.22 ± 0.04 |
| **w/o Forecast & Mode-Mod** | `range_25m` | 100.0% | 0.97 ± 0.01 | 3227.33 ± 2428.24 | 52.83 ± 15.78 | 71.00 ± 39.51 | 1.00 ± 0.00 | 2.06 ± 0.47 | 295916.53 ± 121780.23 | 33.17 ± 24.90 | 0.51 ± 0.10 |
| **w/o Forecast & Mode-Mod** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 4944.33 ± 2393.80 | 79.17 ± 29.72 | 113.17 ± 36.34 | 1.00 ± 0.00 | 2.49 ± 0.44 | 158032.66 ± 72734.92 | 46.17 ± 22.83 | 0.52 ± 0.07 |
| **w/o Forecast & Mode-Mod** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.02 | 6049.42 ± 4289.36 | 86.83 ± 35.66 | 132.33 ± 74.89 | 1.00 ± 0.00 | 2.71 ± 0.50 | 104479.22 ± 27660.56 | 50.33 ± 30.49 | 0.47 ± 0.06 |
| **Ours** | `ideal` | **100.0%** | 0.96 ± 0.01 | 2137.12 ± 785.03 | 48.00 ± 8.10 | 48.00 ± 8.10 | **1.00 ± 0.00** | 1.69 ± 0.34 | 544720.33 ± 342382.77 | 12.17 ± 2.64 | 0.32 ± 0.06 |
| **Ours** | `range_25m` | **100.0%** | **0.98 ± 0.01** | 3487.30 ± 2049.18 | **48.83 ± 6.62** | 70.33 ± 25.52 | **1.00 ± 0.00** | 2.10 ± 0.32 | 283843.65 ± 117676.22 | 27.83 ± 13.50 | 0.66 ± 0.20 |
| **Ours** | `range_12m_drop50` | **100.0%** | 0.98 ± 0.01 | 4861.08 ± 3471.65 | 72.50 ± 24.58 | 103.17 ± 54.29 | **1.00 ± 0.00** | **2.45 ± 0.41** | 166118.45 ± 74862.96 | 43.83 ± 25.34 | 0.66 ± 0.15 |
| **Ours** | `range_8m_blackout30` | **100.0%** | **0.98 ± 0.02** | 6390.31 ± 5093.02 | **79.33 ± 33.71** | 141.00 ± 86.20 | **1.00 ± 0.00** | 2.68 ± 0.49 | 95285.36 ± 32707.37 | 53.50 ± 34.03 | 0.63 ± 0.08 |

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
