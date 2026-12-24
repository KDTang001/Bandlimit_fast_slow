# Bandlimit_fast_slow: Communication-Aware Fast-Slow Dual-Loop Multi-Robot Exploration

A decentralized, communication-aware **Fast-Slow Dual-Loop** multi-robot collaborative exploration framework built on top of [`IR2-Multi-Robot-RL-Exploration`](https://github.com/marmotlab/IR2-Multi-Robot-RL-Exploration) (MARMoT Lab, IROS 2024).

Designed specifically for **bandwidth-limited and intermittently disconnected** multi-robot exploration, the system decouples strategic planning from reactive control across timescales and communication channels without any centralized god's-eye view:

- **Spatial Topological Community Layer (`env/topo_community.py`)**: Incremental Leiden clustering (`igraph` + `leidenalg`) with Laplacian Fiedler bisection/pruning and room-type / hazard / RF-shield metadata compresses each robot's local incomplete belief graph into a compact decentralized global topology graph $G_{g,i}$ of **10–25 semantic community nodes**.
- **Dual-Layer Communication Channel (`env/comm_channel.py`)**:
  - *Short-range High-BW Intermittent Sync*: Exact map belief union ($\mathcal{M}_i \leftarrow \mathcal{M}_i \cup \mathcal{M}_k$) and global graph fusion/pruning upon reconnection, subject to through-wall and `rf_shield_grid` RF attenuation plus `RELAY` clearance range bonuses.
  - *Long-range Narrowband Continuous Link*: Fixed **32-bit** strategic intent micro-packet (`robot_id` 3b | `mode` 2b [`EXPLORE`, `RENDEZVOUS`, `CLOSURE_RDV`] | `qx` 6b | `qy` 6b | `unsynced_gain_lvl` 4b | `eta_or_stall` 3b | `anomaly_flag` 3b | `known_free_lvl` 5b) with surprise-gated broadcast and DDCL stochastic-dithered quantized collaborative features $F^{co}$, resolving asynchronous community ID misalignment across robots.
- **Cross-Scale Coupling & Fast Attention MARL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`)**:
  - Extends local graph node features to **11D**: $\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, b_j, e_j, s_j, \mathbb{I}_{\text{RDV}}, \text{zone\_priority}_j, \text{fast\_behavior\_flag}, \text{rf\_risk}_j]$, combining macro-path guidance $b_j \in [0, 1]$, rendezvous/closure surplus utility $s_j$, local hazard/room priority and RF risk awareness, behavioral modulation, and permutation-invariant teammate features $F^{co}$.
  - Trains the 11D encoder, semantic channels, and $F^{co}$ cooperative head into `model/fast_slow_v2/checkpoint_best.pth` over **1,707 episodes** (`stage_a` + `stage_b` on `ProcTHOR-10K` houses with `MockSlowPlanner` and zero LLM calls; terminal 20-episode window `host_99_success = 0.95`, `premature_closure = 0.05`, `host_explored = 99.43%`).
- **Residual Frontier Routing & Zero-Bit Ack-7 Recall Closure (`env/residual_frontier_router.py`, `env/fs_env.py`)**:
  - Strictly Zero-GT two-stage residual valid-frontier target router (`Stage I` unexhausted graph nodes -> `Stage II` on-demand free-belief LOS viewpoint when no valid unexhausted graph node exists) + `ANOMALY_RECALL_ACK(7)` micro-packet recall termination coupling, cutting unconfirmed high-coverage timeouts across all 4 regimes (`11/120 -> 2/120`, `-81.8%`).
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
│   ├── fs_env.py                      # Decentralized multi-robot fast-slow exploration environment (ProcTHOR v3)
│   └── residual_frontier_router.py    # Zero-GT residual frontier target router & belief-BFS viewpoint injection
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
│   ├── eval_comm_stress.py            # ProcTHOR communication stress benchmark (default: results_v3/)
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
│   ├── test_closure_hotfix.py         # Residual frontier router, belief viewpoint & Ack-7 recall closure tests
│   └── test_challenger_probes.py      # Adversarial decentralization, ProcTHOR physics, differential audit probes
└── results_v3/
    ├── rl_training_log.csv            # 1,707-episode zero-LLM Stage A+B ProcTHOR RL convergence log
    ├── eval_episodes.csv              # 120 real Ours (v3) episodes (4 regimes x 30 seeds)
    ├── eval_summary.csv / .json       # Aggregated mean ± std, counts (X/30) & degradation rates
    ├── heldout_validation/            # Out-of-sample fresh32 (8 unseen houses x 4 regimes = 32 eps)
    ├── V3_EVAL_COMPARISON.md          # Detailed v3 vs v2 paired evaluation report
    ├── fig1_rl_convergence.png        # Fig 1: Fast-system 11D RL convergence & closure curves
    ├── fig2_comm_degradation.png      # Fig 2: Communication stress degradation across RF regimes
    ├── fig3_ablation_metrics.png      # Fig 3: Target overlap, MB, sync pairs, team dist & async LLM
    └── fig4_trajectories.png          # Fig 4: ProcTHOR room structure, hubs & RDV/closure events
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
  --configs Ours --seeds 30 --base-seed 4200 --done-thresh 0.99 --workers-llm 8 \
  --vllm-url http://127.0.0.1:8000/v1 --vllm-model Qwen/Qwen2.5-7B-Instruct \
  --checkpoint model/fast_slow_v2/checkpoint_best.pth \
  --ir2-checkpoint model/stage2/checkpoint.pth \
  --output-dir results_v3

python -m train_and_eval.visualize_results --results-dir results_v3 --figs 1 2 3 4
```

---

## Experimental Results (`results_v3/`: 120 `Ours` Episodes + `fresh32` Out-of-Sample Validation)

All metrics below are directly computed from real multi-seed execution (`greedy=True`; **100% Zero-GT Decentralized Host Frontier-Closure + 32-bit `RECALL`/`ACK` Termination Protocol** at target coverage threshold `0.99`) using local **`vLLM` (`Qwen/Qwen2.5-7B-Instruct-AWQ`, `guided_json`)** (**`5,796 / 5,801` (`99.91%`) schema-valid live LLM calls; `blocking_wait_ratio = 0.00 ± 0.00` across all 120 episodes**) across **30 distinct** held-out multi-room `ProcTHOR-10K` houses (`base_seed=4200`, `val` + `test`, `min_rooms >= 6`: fifteen `800×800` 5-robot houses with `max_steps=360` and fifteen `500×500` 4-robot houses with `max_steps=260`; verified to `< 1e-9` summary and `< 1e-6` showcase parity in `tests/test_challenger_probes.py`), plus an additional **`fresh32`** untouched out-of-sample evaluation (`8` unseen houses `seeds 30..37 × 4 regimes = 32` episodes in `results_v3/heldout_validation/counterfactual_results.csv`).

### Pooled & Per-Regime Summary (`Ours (v3)`, `N=120`)

| Config / Regime | `host99` (`prem`) | `NO_HC_TO` | `POST_HC_TO` | Host Explored | Max Travel Dist (px) ↓ | 团队总路程 (px) ↓ | Steps ↓ | Recall Steps | LLM Calls | Overlap Ratio | 总通信量 | 高带宽对步数 ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ours (v3)` — All (`N=120`)** | **109/120 (90.8%, `3`)** | **2/120** | 6/120 | **99.63%** | **6894.1** | **28269.1** | **158.7** | **10.6** | 48.3 | **2.56** | **2.49 MB** | **373.0** |
| **`Ours (v3)` — `ideal` (`N=30`)** | **29/30 (96.7%, `1`)** | **0/30** | 0/30 | 99.56 ± 0.33% | 4634.9 ± 2514.2 | 18892.6 | 102.9 ± 39.4 | 1.0 ± 0.0 | 36.1 ± 15.9 | 2.20 ± 0.50 | 3.57 MB | 876.5 |
| **`Ours (v3)` — `range_25m` (`N=30`)** | **29/30 (96.7%, `0`)** | **1/30** | 0/30 | 99.62 ± 0.25% | 6839.5 ± 4569.7 | 28370.5 | 148.6 ± 82.2 | 1.9 ± 2.2 | 49.8 ± 33.1 | 2.52 ± 0.51 | 2.77 MB | 316.4 |
| **`Ours (v3)` — `range_12m_drop50` (`N=30`)** | **26/30 (86.7%, `1`)** | **0/30** | 3/30 | 99.68 ± 0.22% | 7833.6 ± 4785.0 | 32140.7 | 182.2 ± 91.4 | 9.3 ± 8.4 | 54.3 ± 37.8 | 2.68 ± 0.38 | 2.05 MB | 171.2 |
| **`Ours (v3)` — `range_8m_blackout30` (`N=30`)** | 25/30 (83.3%, `1`) | 1/30 | 3/30 | 99.64 ± 0.27% | 8268.2 ± 5011.4 | 33672.7 | 201.1 ± 99.0 | 30.3 ± 29.7 | 53.2 ± 37.2 | 2.82 ± 0.43 | 1.58 MB | 127.9 |
| **`Ours (v3)` — `fresh32` Held-Out (`N=32`)** | **30/32 (93.8%, `0`)** | **1/32** | 1/32 | 99.63% | 6250.4 | 24390.3 | 147.1 | 10.6 | 38.2 | — | 2.45 MB | — |

> Full paired evaluation details (`v3` vs `v2` & `fresh32`) are documented in [`results_v3/V3_EVAL_COMPARISON.md`](results_v3/V3_EVAL_COMPARISON.md).

### Figures

- **Fig 1 — Fast-System 11D Attention MARL Convergence**: [`results_v3/fig1_rl_convergence.png`](results_v3/fig1_rl_convergence.png)
- **Fig 2 — Communication Stress Degradation Curves**: [`results_v3/fig2_comm_degradation.png`](results_v3/fig2_comm_degradation.png)
- **Fig 3 — Target Overlap, Comm Volume, Sync Pairs & Async LLM Overhead**: [`results_v3/fig3_ablation_metrics.png`](results_v3/fig3_ablation_metrics.png)
- **Fig 4 — ProcTHOR Multi-Robot Trajectories, Room Topology & RDV/Closure Events**: [`results_v3/fig4_trajectories.png`](results_v3/fig4_trajectories.png)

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
