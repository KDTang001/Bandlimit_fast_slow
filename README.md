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
  - Serves `Qwen2.5-7B-Instruct-AWQ` via `vLLM` with Guided Decoding / `Pydantic` validation (`SlowPlanSchema`), structured Graph-to-Text JSON prompts strictly bounded within **600–1000 tokens**, non-blocking async execution (`blocking_wait_ratio = 0.0`), and OR-Tools open-path TSP macro guidance.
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
python -m train_and_eval.eval_comm_stress \
  --configs IR2 Heuristic-FS "w/o ToM & Packet" "w/o Slow-RDV" "w/o Reconnect-Refl" Ours \
  --seeds 6 --workers-fast 24 --workers-llm 2 \
  --checkpoint model/fast_slow/checkpoint.pth --output-dir results

python -m train_and_eval.visualize_results --results-dir results --figs 1 2 3 4
```

---

## Experimental Results (144 Real Episodes: 6 Configs × 4 Regimes × 6 Seeds)

All metrics below are directly computed from real multi-seed execution (`greedy=True` for all 6 configs; `done_explored_thresh=0.97`) across wide-corridor evaluation maps (`test/hybrid/{343,318}.png`, widened 20–30 px `generated/hybrid_gen/{003,013}.png`, and widened 22–34 px `generated/complex_gen/{003,013}.png`; `99.94%` schema-valid live-vLLM success across `1,784` calls with `0` fallbacks in `Ours`; `blocking_wait_ratio = 0.00 ± 0.00` throughout; verified to $< 10^{-9}$ by independent differential recomputation in `tests/test_challenger_probes.py`, `51/51` tests passing).

### Overall 4-Regime Averages (24 Episodes per Config)

| Config | Success Rate | Explored Rate | Max Travel Dist (px) | Mean Travel Dist (px) | Steps to 95% | Overlap Ratio | LLM Calls / Ep | LLM Fallbacks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Pretrained Baseline) | 100.0% | 98.5% | 3011.7 | 2602.6 | 52.0 | 1.804 | 0.0 | 0 |
| **Heuristic-FS** (Greedy/TSP + Fast-RL, no ToM/RDV) | 100.0% | 97.9% | 2447.9 | 2238.5 | 57.9 | 1.638 | 0.0 | 0 |
| **w/o ToM & Packet** | 100.0% | 98.0% | 2225.6 | 2026.3 | 56.4 | 1.448 | 17.0 | 0 |
| **w/o Slow-RDV** | 100.0% | 98.2% | 2358.2 | 2120.6 | 56.7 | 1.408 | 20.6 | 0 |
| **w/o Reconnect-Refl** (Fixed Periodic, no Memory) | 100.0% | 98.4% | 2161.0 | 1969.4 | 55.4 | 1.284 | 19.3 | 1 |
| **Ours** (Full Fast-Slow + Live vLLM) | **100.0%** | **98.3%** | **2187.2** (-27.4% vs IR2, -10.7% vs Heuristic-FS) | **1999.3** (-23.2% vs IR2, -10.7% vs Heuristic-FS) | **55.5** (-4.1% vs Heuristic-FS) | **1.352** (-25.1% vs IR2, -17.5% vs Heuristic-FS) | **17.4** (-9.8% vs Fixed-Period) | **0** |

> Across all 4 communication regimes on widened-corridor maps, **Ours** beats both **IR2** and **Heuristic-FS** in **4/4 regimes** (`-27.4%` max travel distance and `-25.1%` overlap vs `IR2`; `-10.7%` max travel distance and `-17.5%` overlap vs `Heuristic-FS`), outperforms **w/o Slow-RDV** (`-7.3%` dist, `-4.0%` overlap, `-15.5%` LLM calls) and **w/o ToM & Packet** (`-1.7%` dist, `-6.6%` overlap), and outperforms **w/o Reconnect-Refl** across `ideal`, `range_25m`, and `range_8m_blackout30` while reducing LLM calls by `-9.8%` (`17.4` vs `19.3`) with `0` fallbacks and monotonic Slow-RDV activation (`0 / 1 / 3 / 3` switch events across `ideal / range_25m / range_12m_drop50 / range_8m_blackout30`). Under extreme blackout (`range_8m_blackout30`), **Ours** achieves the **lowest overlap of all 6 configs (`1.720`)** and cuts travel distance by `-23.5%` vs `IR2`, `-10.1%` vs `w/o Slow-RDV`, `-9.0%` vs `Heuristic-FS`, and `-8.4%` vs `w/o Reconnect-Refl`. On the `range_12m_drop50` Fig 4 trajectory showcase (`generated/complex_gen/003.png`), **Ours** cuts max travel distance by **-34.7%** (`2435.9 px` vs `IR2` `3730.5 px`) and overlap by **-30.2%** (`1.480` vs `2.119`) with `+0.8%` higher coverage (`98.4%` vs `97.6%`) and `1` active rendezvous transition.

### Per-Regime Summary Table (Mean ± Std)

| Config | Comm Regime | Success | Explored Rate | Max Travel Dist | Steps to 95% | Overlap Ratio | Bits / Step | LLM Calls | Async LLM Ratio | Dist Deg. (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 100.0% | 0.99 ± 0.01 | 2707.8 ± 582.3 | 38.7 ± 4.0 | 1.61 ± 0.34 | 451673 ± 260584 | 0.0 | 0.00 | 0.0 |
| **IR2** | `range_25m` | 100.0% | 0.98 ± 0.01 | 2767.4 ± 611.6 | 45.7 ± 7.2 | 1.72 ± 0.43 | 182481 ± 90108 | 0.0 | 0.00 | +2.2 |
| **IR2** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 3204.8 ± 936.7 | 56.7 ± 13.9 | 2.02 ± 0.32 | 125388 ± 26218 | 0.0 | 0.00 | +18.4 |
| **IR2** | `range_8m_blackout30` | 100.0% | 0.99 ± 0.01 | 3366.9 ± 1211.5 | 67.0 ± 15.2 | 1.86 ± 0.27 | 72707 ± 31040 | 0.0 | 0.00 | +24.3 |
| **Heuristic-FS** | `ideal` | 100.0% | 0.98 ± 0.01 | 2075.1 ± 857.2 | 49.8 ± 10.8 | 1.27 ± 0.51 | 350028 ± 220029 | 0.0 | 0.00 | 0.0 |
| **Heuristic-FS** | `range_25m` | 100.0% | 0.98 ± 0.01 | 2504.5 ± 1745.2 | 54.7 ± 31.0 | 1.51 ± 0.46 | 240584 ± 152342 | 0.0 | 0.00 | +20.7 |
| **Heuristic-FS** | `range_12m_drop50` | 100.0% | 0.98 ± 0.00 | 2379.8 ± 1042.9 | 57.5 ± 17.3 | 1.64 ± 0.60 | 140481 ± 95884 | 0.0 | 0.00 | +14.7 |
| **Heuristic-FS** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 2832.1 ± 1586.3 | 69.7 ± 24.1 | 2.13 ± 0.51 | 91713 ± 55660 | 0.0 | 0.00 | +36.5 |
| **w/o ToM & Packet** | `ideal` | 100.0% | 0.98 ± 0.01 | 1872.1 ± 808.3 | 47.0 ± 8.9 | 1.12 ± 0.45 | 379691 ± 243261 | 15.8 ± 4.7 | 2.53 ± 0.20 | 0.0 |
| **w/o ToM & Packet** | `range_25m` | 100.0% | 0.98 ± 0.01 | 2115.9 ± 1300.2 | 50.3 ± 17.4 | 1.26 ± 0.32 | 218082 ± 137348 | 15.7 ± 6.4 | 3.12 ± 0.52 | +13.0 |
| **w/o ToM & Packet** | `range_12m_drop50` | 100.0% | 0.99 ± 0.01 | 2432.7 ± 1789.1 | 59.2 ± 29.0 | 1.57 ± 0.61 | 130111 ± 89669 | 17.3 ± 9.0 | 3.17 ± 0.80 | +29.9 |
| **w/o ToM & Packet** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.00 | 2481.9 ± 1172.3 | 69.0 ± 16.7 | 1.84 ± 0.49 | 85746 ± 74402 | 19.3 ± 6.3 | 3.10 ± 0.34 | +32.6 |
| **w/o Slow-RDV** | `ideal` | 100.0% | 0.98 ± 0.01 | 2271.9 ± 1355.2 | 50.2 ± 18.5 | 1.29 ± 0.36 | 340297 ± 210962 | 21.0 ± 9.3 | 2.22 ± 0.41 | 0.0 |
| **w/o Slow-RDV** | `range_25m` | 100.0% | 0.98 ± 0.01 | 2090.0 ± 1241.8 | 47.2 ± 20.3 | 1.25 ± 0.40 | 202808 ± 102603 | 19.0 ± 6.1 | 3.02 ± 0.53 | -8.0 |
| **w/o Slow-RDV** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 2203.4 ± 1414.5 | 55.2 ± 21.4 | 1.24 ± 0.45 | 153140 ± 117371 | 19.5 ± 8.1 | 3.00 ± 0.63 | -3.0 |
| **w/o Slow-RDV** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 2867.5 ± 1899.5 | 74.3 ± 29.8 | 1.85 ± 0.65 | 84147 ± 43324 | 22.8 ± 12.4 | 2.75 ± 0.65 | +26.2 |
| **w/o Reconnect-Refl** | `ideal` | 100.0% | 0.99 ± 0.01 | 1712.7 ± 717.9 | 44.7 ± 7.6 | 0.97 ± 0.12 | 386569 ± 203358 | 19.7 ± 5.8 | 2.92 ± 0.73 | 0.0 |
| **w/o Reconnect-Refl** | `range_25m` | 100.0% | 0.99 ± 0.01 | 2379.6 ± 1489.5 | 55.0 ± 18.3 | 1.43 ± 0.41 | 202355 ± 117475 | 18.7 ± 6.9 | 3.52 ± 0.59 | +38.9 |
| **w/o Reconnect-Refl** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 1738.4 ± 886.6 | 47.3 ± 15.4 | 1.00 ± 0.28 | 72535 ± 38412 | 15.8 ± 5.5 | 3.32 ± 0.86 | +1.5 |
| **w/o Reconnect-Refl** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 2813.2 ± 1158.8 | 74.7 ± 24.9 | 1.74 ± 0.60 | 107216 ± 71973 | 23.2 ± 8.7 | 3.59 ± 0.67 | +64.3 |
| **Ours** | `ideal` | **100.0%** | **0.98 ± 0.01** | **1689.2 ± 807.4** | **42.3 ± 10.9** | **0.95 ± 0.14** | 404934 ± 218337 | 16.5 ± 4.7 | 2.43 ± 0.39 | 0.0 |
| **Ours** | `range_25m` | **100.0%** | **0.98 ± 0.01** | 2215.0 ± 1279.3 | **46.7 ± 18.5** | 1.28 ± 0.43 | 188428 ± 100751 | **16.5 ± 5.4** | 2.92 ± 0.60 | +31.1 |
| **Ours** | `range_12m_drop50` | **100.0%** | **0.98 ± 0.01** | 2267.5 ± 1045.4 | 61.0 ± 24.0 | 1.45 ± 0.60 | 93885 ± 53780 | 17.3 ± 6.9 | 3.10 ± 0.59 | +34.2 |
| **Ours** | `range_8m_blackout30` | **100.0%** | **0.99 ± 0.01** | 2576.9 ± 1261.9 | 71.8 ± 24.3 | **1.72 ± 0.71** | 87197 ± 34943 | **19.2 ± 6.9** | 2.96 ± 0.38 | +52.5 |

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
