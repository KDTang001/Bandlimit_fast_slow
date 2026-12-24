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
    ├── eval_episodes.csv              # All 960 real v3 episodes (8 configs x 4 regimes x 30 seeds)
    ├── eval_summary.csv / .json       # Aggregated mean ± std, counts (X/30) & degradation rates
    ├── heldout_validation/            # Out-of-sample fresh32 (8 unseen houses x 4 regimes = 32 eps)
    ├── V3_EVAL_COMPARISON.md          # Complete 8x4 benchmark & v3 vs v2 paired evaluation report
    ├── fig1_rl_convergence.png        # Fig 1: Fast-system 11D RL convergence & closure curves
    ├── fig2_comm_degradation.png      # Fig 2: Communication stress degradation across all 8 configs
    ├── fig3_ablation_metrics.png      # Fig 3: Ablation comparison (target overlap, MB, sync pairs, dist, LLM)
    └── fig4_trajectories.png          # Fig 4: ProcTHOR IR2 vs Ours trajectories, hubs & RDV/closure events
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
  --output-dir results_v3

python -m train_and_eval.visualize_results --results-dir results_v3 --figs 1 2 3 4
```

---

## Experimental Results (`results_v3/`: 960 Real Episodes Across All 8 Configs + `fresh32`)

All metrics below are directly computed from real multi-seed execution on the unified **`v3` codebase** (`greedy=True`; **100% Zero-GT Decentralized Host Frontier-Closure + 32-bit `RECALL`/`ACK` Termination Protocol** at target coverage threshold `0.99`, alongside non-decentralized reference `IR2 (Native)`) using local **`vLLM` (`Qwen/Qwen2.5-7B-Instruct-AWQ`, `guided_json`)** (**`26,205 / 26,212` (`99.97%`) schema-valid live LLM calls overall; `5,447 / 5,451` (`99.93%`) in `Ours`; `blocking_wait_ratio = 0.00 ± 0.00` across all 960 episodes**) across **30 distinct** held-out multi-room `ProcTHOR-10K` houses (`base_seed=4200`, `val` + `test`, `min_rooms >= 6`; verified to `< 1e-9` summary and `< 1e-6` showcase parity in `tests/test_challenger_probes.py`), plus an additional **`fresh32`** untouched out-of-sample evaluation (`8` unseen houses `seeds 30..37 × 4 regimes = 32` episodes in `results_v3/heldout_validation/counterfactual_results.csv`: **`30/32 (93.75%)`**, `0` premature closures).

### Overall Pooled 4-Regime Averages (`N=120` Episodes per Config; `30` Houses / Regime)

| 方法组 (Config) | 去中心化收敛 (`host99`) | 过早停机 (`prem`) | `NO_HC` / `POST_HC` | 宿主覆盖 | 全员 ≥99% (参考) | 最大单机路程 (px) ↓ | 团队总路程 (px) ↓ | 总步数 ↓ | 召回步数 | LLM 次数 (回退) | 目标重合率 (%) ↓ | 总通信量 (MB) | Bits / Step | 高带宽对步数 ↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`IR2 (Native)`* *(全局上帝停机参考)* | *0/120 (0.0%)* | *0/120* | *4 / 0* | *99.30%* | *116/120* | *5815.7 ± 4296.1* | *23249.3* | *74.0 ± 59.1* | *0.0* | *0.0 (0)* | *N/A* | *1.99 MB* | *319,441* | *157.5* |
| **`IR2` (Same Recall Stop)** | 39/120 (32.5%) | 4/120 | 77 / 0 | 99.54% | 113/120 | 17480.9 ± 11197.1 | 66814.1 | 231.3 ± 129.3 | **2.13** | 0.0 (0) | N/A | **2.02 MB** | 118,234 | 706.9 |
| **`Heuristic-FS`** | 90/120 (75.0%) | **2/120** | 24 / 4 | 99.61% | 106/120 | 9057.9 ± 5669.4 | 36951.2 | 207.3 ± 108.0 | 10.20 | 0.0 (0) | **85.4%** | 2.53 MB | **113,120** | 559.0 |
| **`Fixed-30 LLM`** | 108/120 (90.0%) | 4/120 | 4 / 4 | 99.66% | 95/120 | 7011.5 ± 4410.1 | 28681.4 | 163.1 ± 86.9 | **10.06** | **40.4 (1)** | 88.2% | 2.50 MB | 143,929 | 405.3 |
| **`Passive-Sync`** | **111/120 (92.5%)** | 3/120 | **3** / 3 | **99.67%** | 103/120 | 6863.2 ± 4361.2 | **27598.8** | 160.5 ± 86.5 | 13.99 | 43.1 (0) | 91.2% | **2.49 MB** | 151,033 | 375.0 |
| **`w/o MI (Event A)`** | **111/120 (92.5%)** | 4/120 | 4 / **1** | 99.63% | 93/120 | 6872.3 ± 4507.0 | 27977.8 | 159.0 ± 88.0 | 11.83 | 42.7 (0) | 89.8% | 2.52 MB | 151,101 | 374.5 |
| **`w/o Reflection (m)`** | 104/120 (86.7%) | 6/120 | 6 / 4 | 99.64% | 98/120 | 7140.8 ± 4538.1 | 28897.1 | 166.5 ± 91.0 | 12.68 | 46.7 (2) | 88.7% | 2.50 MB | 145,110 | 394.7 |
| **`Ours` (完整方案：MI + `m` + RDV)** | 110/120 (91.7%) | 3/120 | 4 / 3 | 99.63% | 100/120 | **6793.4 ± 4404.1** | 27923.7 | **156.8 ± 86.7** | 10.59 | 45.4 (4) | 88.9% | **2.49 MB** | 150,337 | **372.5** |

### Per-Regime Summary (`host99`, Steps, Max Travel Dist) & `fresh32` Validation

| Comm Regime | `IR2 (Native)` | `IR2` (Recall) | `Heuristic-FS` | `Fixed-30 LLM` | `Passive-Sync` | `w/o MI` | `w/o Refl` | **`Ours (v3)`** (`host99` | Steps | MaxDist) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ideal` (`N=30`) | 30/30 | 12/30 | 26/30 | 28/30 | 28/30 | 28/30 | **29/30** | **29/30** (`102.9` | **`4634.9 px`**) |
| `range_25m` (`N=30`) | 30/30 | 8/30 | 22/30 | **30/30** | 29/30 | **30/30** | 27/30 | 29/30 (`148.6` | `6839.5 px`) |
| `range_12m_drop50` (`N=30`) | 29/30 | 8/30 | 23/30 | 26/30 | **27/30** | **27/30** | 26/30 | **27/30** (**`174.7`** | `7431.0 px`) |
| `range_8m_blackout30` (`N=30`) | 27/30 | 11/30 | 19/30 | 24/30 | **27/30** | 26/30 | 22/30 | 25/30 (**`201.1`** | **`8268.2 px`**) |
| **`fresh32` Held-Out (`N=32`)** | — | — | — | — | — | — | — | **30/32 (93.8%)** (`147.1` | `6250.4 px`, `0` prem) |

> - **Shortest Trajectory & Lowest Sync Overhead (`Ours`)**: Across all 7 decentralized methods, **`Ours`** achieves the lowest mean episode steps (**`156.8`**), shortest maximum single-robot distance (**`6793.4 px`**), and fewest high-BW sync pair-steps (**`372.5`**), cutting recall propagation latency by **`-24.3%`** vs `Passive-Sync` (`10.59` vs `13.99` steps), improving `+59.2 pp` / `-61.1%` max distance vs `IR2`, and `+16.7 pp` / `-25.0%` max distance vs `Heuristic-FS`.
> - **Fig 4 Showcase (`range_12m_drop50`, `procthor/test/test_00010 | Dir-A`)**: **`Ours`** closes and recalls in **`136` steps** (`131 + 5`, `Union: 99.9%`, **`6,328 px`** max dist, `27,874 px` team dist, `2.66` overlap, `28` LLM calls / `0` fallbacks) vs **`IR2` (Same Recall)** timing out at **`360` steps** (`33,117 px` max dist [`5.23x`], `129,764 px` team dist, `3.38` overlap).
> - Full detailed comparison (`v3` 960 episodes, `v3` vs `v2`, and `fresh32`) is in [`results_v3/V3_EVAL_COMPARISON.md`](results_v3/V3_EVAL_COMPARISON.md).

### Figures

- **Fig 1 — Fast-System 11D Attention MARL Convergence**: [`results_v3/fig1_rl_convergence.png`](results_v3/fig1_rl_convergence.png)
- **Fig 2 — Communication Stress Degradation Curves**: [`results_v3/fig2_comm_degradation.png`](results_v3/fig2_comm_degradation.png)
- **Fig 3 — Ablation Metrics Comparison (Target Overlap, MB, Sync Pairs, Dist & Async LLM)**: [`results_v3/fig3_ablation_metrics.png`](results_v3/fig3_ablation_metrics.png)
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
