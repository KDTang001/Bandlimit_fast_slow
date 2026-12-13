# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection.
  - *Long-range Narrowband Continuous Link*: Fixed **24-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 1b | `qx` 6b | `qy` 6b on a $64 \times 64$ spatial grid | `unsynced_gain_lvl` 4b | `eta_bucket` 4b) plus DDCL stochastic-dithered quantized collaborative features $F^{co}$, completely resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to 8D: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}]$, combining macro-path guidance $b_j \in [0, 1]$ with rendezvous surplus utility $s_j$ and permutation-invariant teammate features $F^{co}$.
  - Zero-LLM RL training via a millisecond-level Python `MockSlowPlanner` (`planner/mock_slow_planner.py`, 60% heuristic explore / 20% random valid frontier / 20% proactive rendezvous + OR-Tools TSP) and privileged expert waypoint shaping $r_t^{dev} = -\frac{e^{d_t / d_n} - 1}{e - 1}$ with Lipschitz bottleneck portal insertion ($\rho = d_{\text{geo}} / d_{\text{euc}} > 1.8$).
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
    ├── rl_training_log.csv            # 599-episode zero-LLM RL convergence log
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

### 3. Train Fast System (Stage 2, Zero LLM Calls)
```bash
conda activate ex
python -m train_and_eval.train_fast_rl
```

### 4. Run Full 6 × 4 Communication Stress & Ablation Benchmark and Plot Figures (Stage 4)
```bash
conda activate ex
python -m train_and_eval.eval_comm_stress \
  --configs IR2 Heuristic-FS "w/o ToM & Packet" "w/o Slow-RDV" "w/o Reconnect-Refl" Ours \
  --seeds 6 --workers-fast 24 --workers-llm 3 \
  --checkpoint model/fast_slow/checkpoint.pth --stochastic --output-dir results

python -m train_and_eval.visualize_results --results-dir results --figs 1 2 3 4
```

---

## Experimental Results (144 Real Episodes: 6 Configs × 4 Regimes × 6 Seeds)

All metrics below are directly computed from real multi-seed execution across `test/hybrid`, `test/complex`, and `generated/complex_gen` maps (`0` LLM fallbacks across all 96 LLM-enabled episodes; `blocking_wait_ratio = 0.00 ± 0.00` throughout; verified to $< 10^{-9}$ by independent differential recomputation in `tests/test_challenger_probes.py`).

### Summary Table (Mean ± Std)

| Config | Comm Regime | Explored Rate | Max Travel Dist | Steps to 95% | Overlap Ratio | Bits / Step | LLM Calls | Async LLM Ratio | Dist Deg. (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IR2** | `ideal` | 0.94 ± 0.06 | 7937.1 ± 6020.3 | 135.0 ± 114.3 | 1.69 ± 0.44 | 378621 ± 298804 | 0.0 | 0.00 | 0.0 |
| **IR2** | `range_25m` | 0.89 ± 0.14 | 7541.3 ± 5246.1 | 138.0 ± 112.5 | 1.76 ± 0.36 | 203066 ± 179435 | 0.0 | 0.00 | -5.0 |
| **IR2** | `range_12m_drop50` | 0.90 ± 0.14 | 9677.0 ± 6640.5 | 151.8 ± 106.4 | 1.75 ± 0.22 | 97689 ± 37235 | 0.0 | 0.00 | +21.9 |
| **IR2** | `range_8m_blackout30` | 0.94 ± 0.08 | 9593.1 ± 6676.6 | 175.8 ± 106.8 | 2.01 ± 0.49 | 53035 ± 26060 | 0.0 | 0.00 | +20.9 |
| **Heuristic-FS** | `ideal` | 0.95 ± 0.06 | 7902.6 ± 5803.9 | 146.2 ± 104.2 | 1.19 ± 0.46 | 274859 ± 112439 | 0.0 | 0.00 | 0.0 |
| **Heuristic-FS** | `range_25m` | 0.83 ± 0.25 | 8477.4 ± 6248.0 | 174.7 ± 120.5 | 0.88 ± 0.29 | 97243 ± 46215 | 0.0 | 0.00 | +7.3 |
| **Heuristic-FS** | `range_12m_drop50` | 0.90 ± 0.10 | 10312.3 ± 6781.9 | 173.8 ± 118.8 | 1.22 ± 0.24 | 81550 ± 22617 | 0.0 | 0.00 | +30.5 |
| **Heuristic-FS** | `range_8m_blackout30` | 0.78 ± 0.31 | 9929.5 ± 6496.7 | 201.8 ± 121.1 | 1.98 ± 0.45 | 66617 ± 34320 | 0.0 | 0.00 | +25.7 |
| **w/o ToM & Packet** | `ideal` | 0.91 ± 0.08 | 9826.1 ± 6216.9 | 169.2 ± 122.7 | 0.96 ± 0.20 | 189950 ± 94718 | 55.2 ± 32.3 | 3.88 ± 0.55 | 0.0 |
| **w/o ToM & Packet** | `range_25m` | 0.93 ± 0.08 | 10191.2 ± 6804.8 | 144.8 ± 114.2 | 1.19 ± 0.39 | 135049 ± 45198 | 52.2 ± 34.5 | 3.65 ± 0.98 | +3.7 |
| **w/o ToM & Packet** | `range_12m_drop50` | 0.90 ± 0.10 | 10450.0 ± 6876.0 | 200.2 ± 118.7 | 1.46 ± 0.38 | 85066 ± 15387 | 53.7 ± 35.9 | 3.80 ± 0.68 | +6.4 |
| **w/o ToM & Packet** | `range_8m_blackout30` | 0.90 ± 0.09 | 10279.7 ± 6816.9 | 177.3 ± 119.0 | 1.42 ± 0.23 | 54986 ± 17731 | 60.2 ± 46.1 | 3.54 ± 0.83 | +4.6 |
| **w/o Slow-RDV** | `ideal` | 0.90 ± 0.20 | 6087.5 ± 4555.6 | 113.2 ± 94.3 | 1.32 ± 0.53 | 355189 ± 194056 | 32.0 ± 19.8 | 3.21 ± 0.44 | 0.0 |
| **w/o Slow-RDV** | `range_25m` | 0.93 ± 0.09 | 8754.5 ± 5667.3 | 166.7 ± 108.4 | 0.94 ± 0.24 | 129899 ± 55112 | 40.0 ± 24.6 | 3.44 ± 1.17 | +43.8 |
| **w/o Slow-RDV** | `range_12m_drop50` | 0.93 ± 0.07 | 9947.3 ± 6377.9 | 202.7 ± 120.1 | 1.16 ± 0.26 | 64948 ± 42767 | 49.7 ± 30.1 | 3.81 ± 0.55 | +63.4 |
| **w/o Slow-RDV** | `range_8m_blackout30` | 0.92 ± 0.10 | 8867.4 ± 5583.4 | 160.8 ± 107.0 | 1.36 ± 0.30 | 48957 ± 17805 | 52.2 ± 37.6 | 3.40 ± 0.56 | +45.7 |
| **w/o Reconnect-Refl** | `ideal` | 0.93 ± 0.08 | 9536.1 ± 6872.9 | 149.7 ± 113.5 | 1.33 ± 0.34 | 237348 ± 112052 | 54.2 ± 34.8 | 3.71 ± 0.72 | 0.0 |
| **w/o Reconnect-Refl** | `range_25m` | 0.94 ± 0.07 | 8769.4 ± 7353.4 | 151.2 ± 117.6 | 1.18 ± 0.23 | 159356 ± 41241 | 44.7 ± 36.7 | 3.44 ± 0.89 | -8.0 |
| **w/o Reconnect-Refl** | `range_12m_drop50` | 0.89 ± 0.08 | 10355.0 ± 6720.1 | 203.5 ± 118.6 | 1.38 ± 0.26 | 90443 ± 50529 | 55.0 ± 37.0 | 3.62 ± 0.68 | +8.6 |
| **w/o Reconnect-Refl** | `range_8m_blackout30` | 0.88 ± 0.11 | 10563.3 ± 6944.9 | 176.5 ± 115.9 | 1.71 ± 0.32 | 46710 ± 26511 | 58.8 ± 39.8 | 3.64 ± 0.48 | +10.8 |
| **Ours** | `ideal` | 0.91 ± 0.11 | 8291.2 ± 5683.1 | 138.0 ± 115.1 | **1.03 ± 0.30** | 247595 ± 142717 | 46.3 ± 28.6 | 3.72 ± 0.86 | 0.0 |
| **Ours** | `range_25m` | 0.89 ± 0.12 | 8819.9 ± 6731.0 | 174.8 ± 122.7 | **1.04 ± 0.10** | 143055 ± 55066 | 46.2 ± 31.3 | 3.92 ± 0.58 | +6.4 |
| **Ours** | `range_12m_drop50` | 0.92 ± 0.06 | 10158.5 ± 6535.0 | 198.0 ± 127.0 | **1.28 ± 0.22** | 89255 ± 34863 | 49.7 ± 30.8 | 3.75 ± 0.55 | +22.5 |
| **Ours** | `range_8m_blackout30` | 0.91 ± 0.08 | 10277.1 ± 6646.1 | 181.7 ± 117.2 | **1.50 ± 0.51** | 77234 ± 25292 | 58.7 ± 40.0 | 3.78 ± 0.63 | +24.0 |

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
