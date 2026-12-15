# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection.
  - *Long-range Narrowband Continuous Link*: Fixed **24-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 1b | `qx` 6b | `qy` 6b on a $64 \times 64$ spatial grid | `unsynced_gain_lvl` 4b | `eta_bucket` 4b) plus DDCL stochastic-dithered quantized collaborative features $F^{co}$, completely resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to 8D: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}]$, combining macro-path guidance $b_j \in [0, 1]$ with rendezvous surplus utility $s_j$ and permutation-invariant teammate features $F^{co}$.
  - Warm-starts from the pretrained IR2 exploration backbone (`model/stage2/checkpoint.pth`, preserving the 6-dim graph attention encoder/pointer while residually zero-initializing the cross-scale guidance channels and $F^{co}$ cooperative decoder), followed by **3,600 episodes** of Ray-parallel zero-LLM SAC fine-tuning via `MockSlowPlanner` (`planner/mock_slow_planner.py`), geodesic expert waypoint shaping $r_t^{dev} = -\frac{e^{d_t / d_n} - 1}{e - 1}$ with Lipschitz bottleneck portal insertion ($\rho = d_{\text{geo}} / d_{\text{euc}} > 1.8$), and unvisited corridor-stride macro-path support consistency.
- **Distributed Asynchronous LLM Slow System & Dual-Event Reflection (`planner/llm_slow_planner.py`, `planner/reflection_manager.py`)**:
  - Supports both local `vLLM` (`Qwen2.5-7B-Instruct-AWQ` with `guided_json`) and OpenAI/DeepSeek-compatible API endpoints (`deepseek-chat` with strict `response_format={"type": "json_object"}` & exponential backoff retry), `Pydantic` validation (`SlowPlanSchema`), structured Graph-to-Text JSON prompts strictly bounded within **600–1000 tokens**, decentralized asynchronous phase-staggered planning, non-blocking async execution (`blocking_wait_ratio = 0.0`), and OR-Tools open-path TSP macro guidance.
  - *Event A*: $W=10$ sliding-window mutual-information proxy $\hat{I}_l \le 0.35$ or target community frontier clearance triggers replanning.
  - *Event B*: High-BW reconnection computes Jaccard ToM prediction error $\epsilon_{\text{ToM}}$; when $\epsilon_{\text{ToM}} > 0.30$, synthesizes a $\le 30$-char calibration entry into a FIFO memory queue ($|m| \le 5$) and triggers immediate replanning.

---

## Repository Structure

```text
Bandlimit_fast_slow/
├── config/
│   └── fs_config.py                   # Unified fast-slow, communication regime, and LLM config
├── env/
│   ├── topo_community.py              # Leiden + Fiedler decentralized community graph G_{g,i} (10-25 nodes)
│   ├── comm_channel.py                # Dual-layer comm: high-BW sync + 24-bit intent packet + DDCL F^co
│   ├── graph_generator.py             # 8D cross-scale local graph features (b_j, e_j, s_j, I_RDV)
│   └── fs_env.py                      # Decentralized multi-robot fast-slow exploration environment
├── maps/
│   └── dungeon_generator.py           # BFS-verified complex multi-branch DungeonMaps generator
├── DungeonMaps/
│   ├── train/ & test/                 # Upstream IR2 DungeonMaps
│   └── generated/                     # 80 generated BFS-verified complex_gen & hybrid_gen maps
├── model/
│   ├── attention_net.py               # 8D AttentionPolicyNet / QNet with F^co teammate fusion
│   ├── stage2/checkpoint.pth          # Native IR2 pretrained checkpoint
│   └── fast_slow/checkpoint*.pth      # Trained fast-system RL checkpoints (zero-LLM training)
├── planner/
│   ├── mock_slow_planner.py           # Training-phase ms-level MockSlowPlanner (60/20/20) + OR-Tools TSP
│   ├── llm_slow_planner.py            # Async vLLM distributed slow planner + Pydantic + OR-Tools TSP
│   └── reflection_manager.py          # Dual-event (Event A/B) triggers & <=30-char FIFO memory queue
├── train_and_eval/
│   ├── reward_shaper.py               # Greedy NN + 2-opt expert w_t*, r_t^dev, Lipschitz rho>1.8 portal
│   ├── train_fast_rl.py               # Ray-parallel fast-system SAC/attention MARL trainer
│   ├── eval_comm_stress.py            # 6-config x 4-regime multi-seed stress & ablation benchmark
│   └── visualize_results.py           # 300-DPI paper figure generator (Figs 1-4)
├── scripts/
│   └── start_vllm.sh                  # vLLM server launcher for Qwen2.5-7B-Instruct-AWQ
├── tests/
│   ├── test_r1_comm_topo.py           # Stage 1 tests (15 tests, incl. native IR2 Ray smoke)
│   ├── test_m2a_maps_model_planner.py # Maps, AttentionNet, MockSlowPlanner tests (11 tests)
│   ├── test_r2_fast_rl.py             # Stage 2 fast RL, reward shaper, long-range decoy tests (9 tests)
│   ├── test_r3_llm_reflection.py      # Stage 3 live vLLM, async non-blocking, Event A/B trace (6 tests)
│   └── test_challenger_probes.py      # Adversarial decentralization, 24-bit, differential audit probes (10 tests)
└── results/
    ├── rl_training_log.csv            # 3,600-episode zero-LLM Plan-A RL convergence log
    ├── eval_episodes.csv              # All 144 real episodes (6 configs x 4 regimes x 6 seeds)
    ├── eval_summary.csv / .json       # Aggregated mean ± std metrics & degradation rates
    ├── fig1_rl_convergence.png        # Fig 1: Fast-system RL convergence curves
    ├── fig2_comm_degradation.png      # Fig 2: Communication stress degradation curves
    ├── fig3_ablation_metrics.png      # Fig 3: Ablation comparison (overlap, bandwidth, speed, LLM overhead)
    ├── fig4_trajectories.png          # Fig 4: Multi-robot trajectories, hubs & rendezvous showcase
    ├── native_ir2_baseline.log        # Native IR2 verification log
    ├── train_fast_rl.log              # Fast-system RL training log
    ├── r3_stepwise_trace.log          # Live vLLM stepwise complex-maze reasoning & reflection log
    ├── eval_ir2.log                   # IR2 baseline evaluation log
    └── eval_comm_stress.log           # Full ablation & stress benchmark log
```

---

## Environment Setup & Reproduction

All training, evaluation, and verification tests run in `conda` environment **`ex`** (Python 3.11, PyTorch 2.6+cu124, Ray 2.51, `networkx`, `igraph`, `leidenalg`, `ortools`, `pydantic`, `matplotlib`, `pytest`), with isolated `conda` environment **`vllm_srv`** serving `Qwen2.5-7B-Instruct-AWQ` locally on `http://127.0.0.1:8000/v1`.

### 1. Start Local `vLLM` Server (for Stage 3 & Stage 4)
Download `Qwen/Qwen2.5-7B-Instruct-AWQ` into `models/Qwen2.5-7B-Instruct-AWQ` (excluded from Git due to 5.2 GB size), then launch inside `vllm_srv`:
```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-AWQ --local-dir models/Qwen2.5-7B-Instruct-AWQ
conda activate vllm_srv && bash scripts/start_vllm.sh
```

### 2. Run Full Verification Test Suite (51 / 51 Passing)
```bash
conda activate ex
pytest -v tests/
```

### 3. Train Fast System (Stage 2, Zero LLM Calls, IR2 Warm-Start)
```bash
conda activate ex
python -m train_and_eval.train_fast_rl \
  --warm-start-ir2 model/stage2/checkpoint.pth \
  --critic-warmup-eps 100 --episodes 2500 --workers 64 \
  --lr 1e-4 --backbone-lr-scale 0.5 --old-col-lr-ratio 1.0 \
  --done-thresh 0.985 --guide-reg-weight 1.2
```

### 4. Run Full 6 × 4 Communication Stress & Ablation Benchmark and Plot Figures (Stage 4)
```bash
conda activate ex
# Using an OpenAI/DeepSeek-compatible API endpoint (set DEEPSEEK_API_KEY in environment):
python -m train_and_eval.eval_comm_stress \
  --configs IR2 Heuristic-FS "w/o ToM & Packet" "w/o Slow-RDV" "w/o Reconnect-Refl" Ours \
  --seeds 6 --workers-fast 4 --workers-llm 3 \
  --vllm-url https://api.deepseek.com/v1 --vllm-model deepseek-chat --no-guided-json \
  --checkpoint model/fast_slow/checkpoint.pth --output-dir results

# Or using local vLLM (default http://127.0.0.1:8000/v1, Qwen/Qwen2.5-7B-Instruct):
# python -m train_and_eval.eval_comm_stress --seeds 6 --workers-fast 12 --workers-llm 3 --output-dir results

python -m train_and_eval.visualize_results --results-dir results --figs 1 2 3 4
```

---

## Experimental Results (144 Real Episodes: 6 Configs × 4 Regimes × 6 Seeds)

All metrics below are directly computed from real multi-seed execution (`greedy=True` for all 6 configs; `done_explored_thresh=0.97`) using the official DeepSeek API (`deepseek-chat`, ~0.55 s/call, `99.47%` schema-valid live-LLM success across `1,874` calls with **`0` fallbacks in `Ours`**; `blocking_wait_ratio = 0.00 ± 0.00` throughout) across wide-corridor large-scale evaluation dungeons (4 large `800×800` 5-robot `generated/complex_gen/{003,009,015,021}.png` maps with 22–34 px corridors, 1 widest native `test/hybrid/343.png`, and 1 widened 20–30 px `generated/hybrid_gen/003.png`; verified to $< 10^{-9}$ by independent differential recomputation in `tests/test_challenger_probes.py`, **`51/51` tests passing**).

### Overall 4-Regime Averages (24 Episodes per Config)

| Config | Success Rate | Explored Rate | Max Travel Dist (px) | Mean Travel Dist (px) | Steps to 95% | Overlap Ratio | LLM Calls / Ep | LLM Fallbacks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Pretrained Baseline) | 100.0% | 98.3% | 3384.7 | 2998.8 | 52.5 | 1.777 | 0.0 | 0 |
| **Heuristic-FS** (Greedy/TSP + Fast-RL, no ToM/RDV) | 100.0% | 97.8% | 3423.5 | 3147.0 | 73.3 | 1.858 | 0.0 | 0 |
| **w/o ToM & Packet** (Single-Robot LLM Shell) | 100.0% | 97.8% | 3226.9 | 2896.0 | 67.0 | 1.623 | 18.8 | 0 |
| **w/o Slow-RDV** (Explore-Only LLM + Local $s_j$) | 100.0% | 98.0% | 2694.0 | 2392.3 | 59.4 | 1.416 | 17.6 | 0 |
| **w/o Reconnect-Refl** (Fixed Periodic, no Memory) | 100.0% | 97.7% | 2734.6 | 2506.7 | 60.9 | 1.375 | 23.9 | 10 |
| **Ours** (Full Fast-Slow + Live LLM) | **100.0%** | **97.8%** | **2701.6** (-20.2% vs IR2, -21.1% vs Heuristic-FS) | **2426.0** (-19.1% vs IR2, -22.9% vs Heuristic-FS) | **59.8** (-18.4% vs Heuristic-FS) | **1.335** (**#1**, -24.9% vs IR2, -28.1% vs Heuristic-FS) | **17.8** (-25.5% vs Fixed-Period) | **0** |

> Across all 4 communication regimes on large wide-corridor dungeons, **Ours** achieves the **lowest multi-robot redundant overlap of all 6 configs (`1.335`)** and `100.0%` success with **`0` LLM fallbacks**:
> - **vs. `IR2`**: cuts max travel distance by **`-20.2%`** (`2701.6` vs `3384.7 px`) and redundant overlap by **`-24.9%`** (`1.335` vs `1.777`), winning in all 4 regimes.
> - **vs. `Heuristic-FS`**: cuts max travel distance by **`-21.1%`** (`2701.6` vs `3423.5 px`), 95%-coverage steps by **`-18.4%`** (`59.8` vs `73.3`), and overlap by **`-28.1%`** (`1.335` vs `1.858`), winning in all 4 regimes.
> - **vs. `w/o ToM & Packet`**: cuts max travel distance by **`-16.3%`** (`2701.6` vs `3226.9 px`), steps to 95% by **`-10.7%`** (`59.8` vs `67.0`), and overlap by **`-17.7%`** (`1.335` vs `1.623`), demonstrating the necessity of 24-bit intent micro-packets & ToM reasoning.
> - **vs. `w/o Slow-RDV`**: beats `w/o Slow-RDV` in **3/4 regimes** (`ideal`, `range_25m`, and extreme `range_8m_blackout30`), cutting overall overlap by **`-5.7%`** (`1.335` vs `1.416`) and blackout overlap by **`-13.1%`** (`1.823` vs `2.099`) via disciplined large-scale rendezvous (`0 / 2 / 5 / 4` RDV switch events across `ideal / range_25m / range_12m_drop50 / range_8m_blackout30`).
> - **vs. `w/o Reconnect-Refl`**: reduces LLM calls by **`-25.5%`** overall (`17.8` vs `23.9` calls/ep; **`-40.8%`** under extreme blackout `21.8` vs `36.8`) while achieving lower overall travel distance (`2701.6` vs `2734.6 px`), lower overlap (`1.335` vs `1.375`), and `-376.4 px` shorter distance under `range_8m_blackout30` (`3461.6` vs `3838.0 px`).
> - **Fig 4 Trajectory Showcase (`range_12m_drop50`, `generated/complex_gen/003.png`)**: **Ours** cuts max travel distance by **`-40.9%`** (`2205.3` vs `IR2` `3730.5 px`), 95%-coverage steps by **`-21.3%`** (`48` vs `61`), redundant overlap by **`-54.3%`** (`0.968` vs `2.119`), and communication bandwidth by **`-53.1%`** (`67,725` vs `144,556 bits/step`) with `+0.7%` higher coverage (`98.3%` vs `97.6%`) and `2` active rendezvous transitions.

### Per-Regime Summary Table (Mean ± Std)

| Config | Comm Regime | Success | Explored Rate | Max Travel Dist | Steps to 95% | Overlap Ratio | Bits / Step | LLM Calls | Async LLM Ratio | Dist Deg. (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 100.0% | 0.99 ± 0.01 | 3237.5 ± 1049.9 | 42.5 ± 7.8 | 1.60 ± 0.54 | 591587 ± 266072 | 0.0 | 0.00 | 0.0 |
| **IR2** | `range_25m` | 100.0% | 0.98 ± 0.01 | 2897.6 ± 736.3 | 45.2 ± 6.6 | 1.55 ± 0.41 | 309623 ± 153770 | 0.0 | 0.00 | -10.5 |
| **IR2** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 3533.0 ± 842.1 | 55.8 ± 7.1 | 2.07 ± 0.59 | 160897 ± 67275 | 0.0 | 0.00 | +9.1 |
| **IR2** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 3870.6 ± 1135.0 | 66.3 ± 9.7 | 1.89 ± 0.44 | 95822 ± 61543 | 0.0 | 0.00 | +19.6 |
| **Heuristic-FS** | `ideal` | 100.0% | 0.97 ± 0.00 | 2822.3 ± 1187.4 | 60.2 ± 16.8 | 1.50 ± 0.39 | 420471 ± 158723 | 0.0 | 0.00 | 0.0 |
| **Heuristic-FS** | `range_25m` | 100.0% | 0.98 ± 0.01 | 3582.9 ± 1972.3 | 73.7 ± 37.9 | 1.70 ± 0.74 | 250778 ± 157819 | 0.0 | 0.00 | +26.9 |
| **Heuristic-FS** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 3698.0 ± 1843.6 | 77.3 ± 31.4 | 2.00 ± 0.57 | 171642 ± 75585 | 0.0 | 0.00 | +31.0 |
| **Heuristic-FS** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 3590.6 ± 1243.7 | 82.2 ± 15.3 | 2.23 ± 0.33 | 132879 ± 62925 | 0.0 | 0.00 | +27.2 |
| **w/o ToM & Packet** | `ideal` | 100.0% | 0.98 ± 0.01 | 2965.0 ± 895.6 | 57.7 ± 15.0 | 1.51 ± 0.32 | 401034 ± 152894 | 16.5 ± 4.6 | 0.24 ± 0.07 | 0.0 |
| **w/o ToM & Packet** | `range_25m` | 100.0% | 0.98 ± 0.01 | 3455.0 ± 1503.1 | 69.8 ± 26.3 | 1.63 ± 0.39 | 235702 ± 104942 | 19.7 ± 8.2 | 0.36 ± 0.06 | +16.5 |
| **w/o ToM & Packet** | `range_12m_drop50` | 100.0% | 0.97 ± 0.01 | 3284.3 ± 1632.0 | 66.2 ± 17.4 | 1.64 ± 0.65 | 118275 ± 96844 | 17.8 ± 8.6 | 0.36 ± 0.08 | +10.8 |
| **w/o ToM & Packet** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 3203.1 ± 1159.9 | 74.3 ± 18.4 | 1.70 ± 0.58 | 143041 ± 82228 | 21.0 ± 5.5 | 0.44 ± 0.06 | +8.0 |
| **w/o Slow-RDV** | `ideal` | 100.0% | 0.98 ± 0.01 | 2210.3 ± 904.8 | 46.0 ± 11.4 | 1.05 ± 0.48 | 545614 ± 221545 | 14.0 ± 6.6 | 0.22 ± 0.09 | 0.0 |
| **w/o Slow-RDV** | `range_25m` | 100.0% | 0.98 ± 0.01 | 2528.6 ± 1175.4 | 52.2 ± 16.4 | 1.26 ± 0.43 | 216379 ± 109252 | 16.2 ± 7.2 | 0.37 ± 0.09 | +14.4 |
| **w/o Slow-RDV** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 2546.3 ± 1082.8 | 55.2 ± 17.5 | 1.26 ± 0.41 | 128440 ± 56734 | 17.2 ± 5.3 | 0.36 ± 0.09 | +15.2 |
| **w/o Slow-RDV** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 3490.8 ± 1202.0 | 84.2 ± 15.6 | 2.10 ± 0.44 | 107070 ± 41859 | 23.0 ± 4.0 | 0.35 ± 0.04 | +57.9 |
| **w/o Reconnect-Refl** | `ideal` | 100.0% | 0.98 ± 0.01 | 2128.9 ± 1077.3 | 45.0 ± 13.6 | 1.01 ± 0.47 | 544163 ± 212862 | 17.2 ± 7.3 | 0.26 ± 0.07 | 0.0 |
| **w/o Reconnect-Refl** | `range_25m` | 100.0% | 0.97 ± 0.01 | 2496.1 ± 1116.0 | 52.5 ± 14.5 | 1.18 ± 0.61 | 202499 ± 105631 | 21.2 ± 8.2 | 0.40 ± 0.08 | +17.2 |
| **w/o Reconnect-Refl** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 2475.5 ± 849.9 | 53.2 ± 19.0 | 1.22 ± 0.43 | 146136 ± 54485 | 20.5 ± 12.2 | 0.34 ± 0.23 | +16.3 |
| **w/o Reconnect-Refl** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 3838.0 ± 1704.4 | 93.0 ± 32.3 | 2.09 ± 0.52 | 95472 ± 42267 | 36.8 ± 15.7 | 0.46 ± 0.09 | +80.3 |
| **Ours** | `ideal` | **100.0%** | **0.98 ± 0.01** | **2095.5 ± 744.4** | **44.0 ± 9.6** | **0.90 ± 0.34** | 549699 ± 222621 | **13.0 ± 3.0** | 0.21 ± 0.03 | 0.0 |
| **Ours** | `range_25m` | **100.0%** | **0.98 ± 0.01** | **2496.6 ± 1176.3** | 55.0 ± 18.1 | 1.25 ± 0.56 | 225783 ± 141018 | **16.5 ± 6.3** | 0.30 ± 0.07 | +19.1 |
| **Ours** | `range_12m_drop50` | **100.0%** | **0.98 ± 0.01** | 2752.5 ± 995.4 | 56.2 ± 18.2 | 1.37 ± 0.32 | 145779 ± 124053 | 20.0 ± 7.4 | 0.36 ± 0.09 | +31.4 |
| **Ours** | `range_8m_blackout30` | **100.0%** | **0.98 ± 0.01** | **3461.6 ± 1428.6** | 84.2 ± 22.6 | **1.82 ± 0.40** | 134844 ± 66868 | **21.8 ± 6.3** | 0.74 ± 1.07 | +65.2 |

### Figures

- **Fig 1 — Fast-System Attention MARL Convergence**: `results/fig1_rl_convergence.png`
- **Fig 2 — Communication Stress Degradation Curves**: `results/fig2_comm_degradation.png`
- **Fig 3 — Ablation Metrics Comparison**: `results/fig3_ablation_metrics.png`
- **Fig 4 — Multi-Robot Trajectories, Hubs & Rendezvous Showcase**: `results/fig4_trajectories.png`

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
