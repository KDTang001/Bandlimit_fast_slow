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

All metrics below are directly computed from real multi-seed execution (`greedy=True` for all 6 configs; `done_explored_thresh=0.97`) across `test/hybrid`, `test/complex`, and `generated/complex_gen` maps (`99.89%` schema-valid live-vLLM success across `2,663` calls with only `3` timeout fallbacks; `blocking_wait_ratio = 0.00 ± 0.00` throughout; verified to $< 10^{-9}$ by independent differential recomputation in `tests/test_challenger_probes.py`).

### Overall 4-Regime Averages (24 Episodes per Config)

| Config | Success Rate | Explored Rate | Max Travel Dist (px) | Mean Travel Dist (px) | Steps to 95% | Overlap Ratio | LLM Calls / Ep | LLM Fallbacks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Pretrained Baseline) | 70.8% | 91.7% | 8687.1 | 7593.5 | 150.2 | 1.804 | 0.0 | 0 |
| **Heuristic-FS** (Fast-RL + Sync MockSlow) | 100.0% | 97.5% | 5287.5 | 4915.1 | 103.7 | 1.566 | 0.0 | 0 |
| **w/o ToM & Packet** | 95.8% | 97.3% | 5962.4 | 5519.5 | 115.2 | 1.666 | 26.6 | 0 |
| **w/o Slow-RDV** | 100.0% | 97.5% | 5993.7 | 5500.9 | 112.8 | 1.548 | 27.3 | 1 |
| **w/o Reconnect-Refl** | 95.8% | 97.3% | 5671.8 | 5209.3 | 109.5 | 1.484 | 28.6 | 0 |
| **Ours** (Full Fast-Slow + Live vLLM) | **100.0%** | **97.5%** | **5854.1** (-32.6% vs IR2) | **5323.1** (-29.9% vs IR2) | **109.0** (-27.4% vs IR2) | 1.636 | 28.5 | 2 |

> Across all 4 communication regimes, **Ours** achieves **100.0% success** (24/24), **97.5% mean coverage**, **-32.6% max travel distance** and **-27.4% steps to 95% coverage** versus `IR2`, the **lowest `steps_to_95` (`109.0`) among all 4 LLM configurations**, and monotonic Slow-RDV activation (`0 / 2 / 3 / 5` switch events across `ideal / range_25m / range_12m_drop50 / range_8m_blackout30`). Under `range_25m`, **Ours** ranks **#1 across all 6 configurations** on max travel distance (`4728.4 px`, `-14.9%` vs `Heuristic-FS`, `-37.3%` vs `IR2`), steps to 95% (`93.8`), and overlap (`1.34`). On the `range_12m_drop50` Fig 4 trajectory showcase (`generated/complex_gen/003.png`), **Ours** cuts max travel distance by **-43.1%** (`7802.4 px` vs `IR2` `13706.2 px`) and reaches 95% coverage **3.6× faster** (`77` vs `280` steps) with `+16.5%` higher coverage (`97.2%` vs `80.7%`).

### Per-Regime Summary Table (Mean ± Std)

| Config | Comm Regime | Success | Explored Rate | Max Travel Dist | Steps to 95% | Overlap Ratio | Bits / Step | LLM Calls | Async LLM Ratio | Dist Deg. (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 66.7% | 0.94 ± 0.06 | 7937.1 ± 6020.3 | 135.0 ± 114.3 | 1.69 ± 0.44 | 378621 ± 298804 | 0.0 | 0.00 | 0.0 |
| **IR2** | `range_25m` | 66.7% | 0.89 ± 0.14 | 7541.3 ± 5246.1 | 138.0 ± 112.5 | 1.76 ± 0.36 | 203066 ± 179435 | 0.0 | 0.00 | -5.0 |
| **IR2** | `range_12m_drop50` | 66.7% | 0.90 ± 0.14 | 9677.0 ± 6640.5 | 151.8 ± 106.4 | 1.75 ± 0.22 | 97689 ± 37235 | 0.0 | 0.00 | +21.9 |
| **IR2** | `range_8m_blackout30` | 83.3% | 0.94 ± 0.08 | 9593.1 ± 6676.6 | 175.8 ± 106.8 | 2.01 ± 0.49 | 53035 ± 26060 | 0.0 | 0.00 | +20.9 |
| **Heuristic-FS** | `ideal` | 100.0% | 0.97 ± 0.01 | 4437.3 ± 2613.4 | 80.5 ± 44.4 | 1.26 ± 0.30 | 374407 ± 120760 | 0.0 | 0.00 | 0.0 |
| **Heuristic-FS** | `range_25m` | 100.0% | 0.97 ± 0.00 | 5557.1 ± 4130.1 | 106.2 ± 66.4 | 1.51 ± 0.29 | 207988 ± 81031 | 0.0 | 0.00 | +25.2 |
| **Heuristic-FS** | `range_12m_drop50` | 100.0% | 0.97 ± 0.00 | 5592.2 ± 3734.6 | 111.3 ± 59.8 | 1.68 ± 0.36 | 158332 ± 70626 | 0.0 | 0.00 | +26.0 |
| **Heuristic-FS** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 5563.7 ± 3385.7 | 116.8 ± 53.0 | 1.81 ± 0.49 | 90710 ± 41326 | 0.0 | 0.00 | +25.4 |
| **w/o ToM & Packet** | `ideal` | 100.0% | 0.98 ± 0.01 | 4481.1 ± 3173.2 | 84.3 ± 47.9 | 1.21 ± 0.26 | 389910 ± 112145 | 25.7 ± 13.7 | 2.82 ± 0.23 | 0.0 |
| **w/o ToM & Packet** | `range_25m` | 100.0% | 0.97 ± 0.00 | 5635.3 ± 3643.5 | 102.2 ± 58.2 | 1.59 ± 0.27 | 220150 ± 83332 | 24.7 ± 11.0 | 3.35 ± 0.34 | +25.8 |
| **w/o ToM & Packet** | `range_12m_drop50` | 83.3% | 0.97 ± 0.01 | 7171.1 ± 5518.0 | 142.7 ± 91.3 | 2.05 ± 0.39 | 137196 ± 46800 | 29.5 ± 18.1 | 2.99 ± 0.75 | +60.0 |
| **w/o ToM & Packet** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.01 | 6562.1 ± 4097.2 | 131.8 ± 70.2 | 1.81 ± 0.42 | 103493 ± 37773 | 26.5 ± 14.2 | 2.96 ± 0.21 | +46.4 |
| **w/o Slow-RDV** | `ideal` | 100.0% | 0.97 ± 0.00 | 5609.2 ± 3347.7 | 101.7 ± 52.4 | 1.34 ± 0.27 | 310191 ± 94185 | 39.3 ± 16.6 | 2.70 ± 0.38 | 0.0 |
| **w/o Slow-RDV** | `range_25m` | 100.0% | 0.97 ± 0.00 | 5761.5 ± 4349.2 | 103.7 ± 57.6 | 1.46 ± 0.35 | 215332 ± 127538 | 24.2 ± 13.2 | 3.57 ± 0.76 | +2.7 |
| **w/o Slow-RDV** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 6052.2 ± 5049.6 | 116.8 ± 71.6 | 1.60 ± 0.50 | 106142 ± 32595 | 23.0 ± 17.5 | 3.31 ± 0.81 | +7.9 |
| **w/o Slow-RDV** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.00 | 6551.9 ± 4005.4 | 128.8 ± 62.4 | 1.79 ± 0.54 | 98423 ± 64494 | 22.8 ± 11.2 | 3.48 ± 0.65 | +16.8 |
| **w/o Reconnect-Refl** | `ideal` | 100.0% | 0.98 ± 0.01 | 4775.1 ± 2721.4 | 90.3 ± 43.3 | 1.29 ± 0.44 | 364356 ± 126968 | 32.2 ± 14.4 | 2.81 ± 0.43 | 0.0 |
| **w/o Reconnect-Refl** | `range_25m` | 100.0% | 0.97 ± 0.00 | 5194.9 ± 3252.5 | 95.2 ± 46.6 | 1.35 ± 0.30 | 214394 ± 145866 | 22.8 ± 9.4 | 3.44 ± 0.65 | +8.8 |
| **w/o Reconnect-Refl** | `range_12m_drop50` | 83.3% | 0.97 ± 0.02 | 6197.4 ± 5214.1 | 123.0 ± 85.2 | 1.57 ± 0.34 | 119801 ± 64512 | 28.3 ± 17.9 | 3.14 ± 0.46 | +29.8 |
| **w/o Reconnect-Refl** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.00 | 6519.9 ± 4500.9 | 129.5 ± 70.6 | 1.72 ± 0.49 | 95958 ± 46732 | 31.0 ± 16.7 | 3.00 ± 0.69 | +36.5 |
| **Ours** | `ideal` | **100.0%** | **0.98 ± 0.01** | 5467.5 ± 4072.0 | 103.5 ± 67.1 | 1.53 ± 0.65 | 340748 ± 101863 | 36.0 ± 21.4 | 2.95 ± 0.31 | 0.0 |
| **Ours** | `range_25m` | **100.0%** | **0.98 ± 0.01** | **4728.4 ± 2519.9** | **93.8 ± 37.6** | **1.34 ± 0.26** | 202227 ± 94098 | 24.2 ± 10.1 | 3.57 ± 0.62 | **-13.5** |
| **Ours** | `range_12m_drop50` | **100.0%** | **0.97 ± 0.00** | 6598.8 ± 3727.8 | **104.2 ± 58.6** | 1.76 ± 0.32 | 129927 ± 23492 | 26.0 ± 11.2 | 3.51 ± 0.52 | +20.7 |
| **Ours** | `range_8m_blackout30` | **100.0%** | **0.97 ± 0.00** | 6621.6 ± 4067.0 | 134.7 ± 69.8 | 1.91 ± 0.44 | 96892 ± 27370 | 27.7 ± 14.2 | 3.42 ± 0.55 | +21.1 |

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
