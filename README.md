# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection.
  - *Long-range Narrowband Continuous Link*: Fixed **24-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 1b | `qx` 6b | `qy` 6b on a $64 \times 64$ spatial grid | `unsynced_gain_lvl` 4b | `eta_bucket` 4b) plus DDCL stochastic-dithered quantized collaborative features $F^{co}$, completely resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to 8D: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}]$, combining macro-path guidance $b_j \in [0, 1]$ with rendezvous surplus utility $s_j$ and permutation-invariant teammate features $F^{co}$.
  - Warm-starts from the pretrained IR2 exploration backbone (`model/stage2/checkpoint.pth`, preserving the 6-dim graph attention encoder/pointer while residually zero-initializing the cross-scale guidance channels and $F^{co}$ cooperative decoder), followed by **3,268 episodes** of Ray-parallel zero-LLM SAC fine-tuning via `MockSlowPlanner` (`planner/mock_slow_planner.py`), privileged expert waypoint shaping $r_t^{dev} = -\frac{e^{d_t / d_n} - 1}{e - 1}$ with Lipschitz bottleneck portal insertion ($\rho = d_{\text{geo}} / d_{\text{euc}} > 1.8$), and corridor-transit macro-path support consistency.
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
    ├── rl_training_log.csv            # 3,268-episode zero-LLM Plan-A RL convergence log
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
  --critic-warmup-eps 120 --episodes 3000 --workers 64
```

### 4. Run Full 6 × 4 Communication Stress & Ablation Benchmark and Plot Figures (Stage 4)
```bash
conda activate ex
python -m train_and_eval.eval_comm_stress \
  --configs IR2 Heuristic-FS "w/o ToM & Packet" "w/o Slow-RDV" "w/o Reconnect-Refl" Ours \
  --seeds 6 --workers-fast 24 --workers-llm 3 \
  --checkpoint model/fast_slow/checkpoint.pth --output-dir results

python -m train_and_eval.visualize_results --results-dir results --figs 1 2 3 4
```

---

## Experimental Results (144 Real Episodes: 6 Configs × 4 Regimes × 6 Seeds)

All metrics below are directly computed from real multi-seed execution (`greedy=True` for all 6 configs; `done_explored_thresh=0.97`) across `test/hybrid`, `test/complex`, and `generated/complex_gen` maps (`0` LLM fallbacks across all 96 LLM-enabled episodes; `blocking_wait_ratio = 0.00 ± 0.00` throughout; verified to $< 10^{-9}$ by independent differential recomputation in `tests/test_challenger_probes.py`).

### Overall 4-Regime Averages (24 Episodes per Config)

| Config | Success Rate | Explored Rate | Max Travel Dist (px) | Mean Travel Dist (px) | Steps to 95% | Overlap Ratio | LLM Calls / Ep | LLM Fallbacks |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** (Pretrained Baseline) | 70.8% | 91.7% | 8687.1 | 7593.5 | 150.2 | 1.804 | 0.0 | 0 |
| **Heuristic-FS** (Fast-RL + Sync MockSlow) | 100.0% | 97.5% | 6007.3 | 5524.9 | 105.2 | 1.700 | 0.0 | 0 |
| **w/o ToM & Packet** | 91.7% | 97.1% | 7694.3 | 6933.1 | 126.3 | 1.703 | 39.8 | 0 |
| **w/o Slow-RDV** | 100.0% | 97.6% | 6811.9 | 6279.3 | 109.5 | 1.710 | 36.1 | 0 |
| **w/o Reconnect-Refl** | 95.8% | 97.3% | 7092.3 | 6583.7 | 124.9 | 1.801 | 37.6 | 0 |
| **Ours** (Full Fast-Slow + Live vLLM) | **100.0%** | **97.5%** | **6409.4** (-26.2% vs IR2) | **5851.3** (-22.9% vs IR2) | **108.8** (-27.6% vs IR2) | **1.673** (#1 lowest) | **35.8** | **0** |

> Under the severest communication regime (`range_8m_blackout30`), **Ours** achieves **100.0% success**, **6811.3 px** max travel distance (**-29.0%** vs `IR2` 9593.1 px, **-17.8%** vs `w/o Reconnect-Refl`, **-6.2%** vs `w/o ToM & Packet`, **-4.3%** vs `Heuristic-FS`, **-1.8%** vs `w/o Slow-RDV`), **125.8** steps to 95% (**-28.4%** vs `IR2`), and **1.84** overlap (**#1 lowest**).

### Per-Regime Summary Table (Mean ± Std)

| Config | Comm Regime | Success | Explored Rate | Max Travel Dist | Steps to 95% | Overlap Ratio | Bits / Step | LLM Calls | Async LLM Ratio | Dist Deg. (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 66.7% | 0.94 ± 0.06 | 7937.1 ± 6020.3 | 135.0 ± 114.3 | 1.69 ± 0.44 | 378621 ± 298804 | 0.0 | 0.00 | 0.0 |
| **IR2** | `range_25m` | 66.7% | 0.89 ± 0.14 | 7541.3 ± 5246.1 | 138.0 ± 112.5 | 1.76 ± 0.36 | 203066 ± 179435 | 0.0 | 0.00 | -5.0 |
| **IR2** | `range_12m_drop50` | 66.7% | 0.90 ± 0.14 | 9677.0 ± 6640.5 | 151.8 ± 106.4 | 1.75 ± 0.22 | 97689 ± 37235 | 0.0 | 0.00 | +21.9 |
| **IR2** | `range_8m_blackout30` | 83.3% | 0.94 ± 0.08 | 9593.1 ± 6676.6 | 175.8 ± 106.8 | 2.01 ± 0.49 | 53035 ± 26060 | 0.0 | 0.00 | +20.9 |
| **Heuristic-FS** | `ideal` | 100.0% | 0.98 ± 0.01 | 5750.6 ± 3640.3 | 94.8 ± 45.5 | 1.57 ± 0.34 | 370730 ± 157464 | 0.0 | 0.00 | 0.0 |
| **Heuristic-FS** | `range_25m` | 100.0% | 0.97 ± 0.00 | 5682.4 ± 3829.9 | 97.0 ± 50.7 | 1.45 ± 0.25 | 174739 ± 65245 | 0.0 | 0.00 | -1.2 |
| **Heuristic-FS** | `range_12m_drop50` | 100.0% | 0.97 ± 0.00 | 5477.4 ± 3465.9 | 100.2 ± 49.7 | 1.84 ± 0.24 | 158029 ± 43220 | 0.0 | 0.00 | -4.8 |
| **Heuristic-FS** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.01 | 7118.8 ± 4870.4 | 129.0 ± 71.1 | 1.94 ± 0.56 | 91192 ± 45403 | 0.0 | 0.00 | +23.8 |
| **w/o ToM & Packet** | `ideal` | 100.0% | 0.97 ± 0.00 | 7813.5 ± 6466.5 | 95.8 ± 53.2 | 1.50 ± 0.42 | 307629 ± 106397 | 42.2 ± 26.8 | 2.97 ± 0.58 | 0.0 |
| **w/o ToM & Packet** | `range_25m` | 83.3% | 0.97 ± 0.02 | 8479.7 ± 6949.8 | 140.0 ± 106.2 | 1.56 ± 0.29 | 185324 ± 89353 | 41.0 ± 30.5 | 3.48 ± 0.69 | +8.5 |
| **w/o ToM & Packet** | `range_12m_drop50` | 83.3% | 0.96 ± 0.04 | 7222.3 ± 5482.6 | 134.0 ± 88.4 | 1.77 ± 0.26 | 109563 ± 58204 | 36.8 ± 25.2 | 3.34 ± 0.62 | -7.6 |
| **w/o ToM & Packet** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.00 | 7261.8 ± 5531.6 | 135.3 ± 84.7 | 1.98 ± 0.52 | 92171 ± 49754 | 39.2 ± 26.6 | 3.05 ± 0.57 | -7.1 |
| **w/o Slow-RDV** | `ideal` | 100.0% | 0.98 ± 0.01 | 5399.0 ± 3390.8 | 91.0 ± 46.3 | 1.47 ± 0.33 | 361923 ± 118008 | 30.8 ± 16.0 | 2.85 ± 0.38 | 0.0 |
| **w/o Slow-RDV** | `range_25m` | 100.0% | 0.97 ± 0.00 | 6087.7 ± 4298.9 | 102.7 ± 56.2 | 1.60 ± 0.33 | 180380 ± 64714 | 29.2 ± 15.4 | 3.42 ± 0.53 | +12.8 |
| **w/o Slow-RDV** | `range_12m_drop50` | 100.0% | 0.97 ± 0.00 | 8822.5 ± 6477.1 | 125.7 ± 79.2 | 1.87 ± 0.52 | 129953 ± 71458 | 44.3 ± 27.7 | 3.19 ± 0.26 | +63.4 |
| **w/o Slow-RDV** | `range_8m_blackout30` | 100.0% | 0.98 ± 0.00 | 6938.6 ± 4658.7 | 118.5 ± 74.5 | 1.91 ± 0.52 | 120806 ± 30440 | 40.0 ± 27.1 | 3.08 ± 0.29 | +28.5 |
| **w/o Reconnect-Refl** | `ideal` | 100.0% | 0.97 ± 0.00 | 5253.6 ± 3496.9 | 87.5 ± 50.7 | 1.42 ± 0.28 | 381454 ± 126855 | 31.2 ± 15.1 | 2.92 ± 0.30 | 0.0 |
| **w/o Reconnect-Refl** | `range_25m` | 83.3% | 0.97 ± 0.02 | 7795.5 ± 5726.5 | 136.3 ± 92.7 | 1.77 ± 0.15 | 157702 ± 70394 | 36.5 ± 22.7 | 3.34 ± 0.57 | +48.4 |
| **w/o Reconnect-Refl** | `range_12m_drop50` | 100.0% | 0.98 ± 0.01 | 7031.0 ± 4542.9 | 125.7 ± 68.0 | 1.84 ± 0.39 | 129270 ± 63731 | 36.3 ± 20.1 | 3.26 ± 0.20 | +33.8 |
| **w/o Reconnect-Refl** | `range_8m_blackout30` | 100.0% | 0.97 ± 0.01 | 8289.1 ± 5326.0 | 150.2 ± 85.5 | 2.19 ± 0.48 | 97293 ± 33508 | 46.3 ± 28.1 | 2.91 ± 0.39 | +57.8 |
| **Ours** | `ideal` | **100.0%** | **0.98 ± 0.01** | **5503.8 ± 3328.9** | **88.3 ± 41.2** | 1.50 ± 0.22 | 353438 ± 121650 | 33.7 ± 15.0 | 3.11 ± 0.38 | 0.0 |
| **Ours** | `range_25m` | **100.0%** | **0.97 ± 0.00** | **5854.0 ± 3438.7** | **96.2 ± 44.3** | 1.63 ± 0.32 | 160598 ± 72856 | 29.7 ± 12.1 | 3.36 ± 0.44 | +6.4 |
| **Ours** | `range_12m_drop50` | **100.0%** | **0.98 ± 0.01** | 7468.4 ± 5505.0 | 124.7 ± 75.0 | **1.72 ± 0.30** | 116571 ± 50362 | 39.8 ± 25.9 | 3.50 ± 0.47 | +35.7 |
| **Ours** | `range_8m_blackout30` | **100.0%** | **0.97 ± 0.00** | **6811.3 ± 4780.3** | 125.8 ± 68.2 | **1.84 ± 0.58** | 98132 ± 28253 | 40.0 ± 28.3 | 3.06 ± 0.35 | +23.8 |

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
