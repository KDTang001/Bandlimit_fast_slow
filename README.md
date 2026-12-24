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
  - *Unified Coarse Heartbeat & Cooldown-Gated RDV*: All LLM ablations share a unified 30-step coarse periodic fallback heartbeat (`plan_interval_max = 30`), with mid-episode `RENDEZVOUS` / `switch_to_rdv_after_first_comm` gated by a 50-step cooldown (`_rdv_cooldown_ok`) and high-unsynced thresholds (`CLOSURE_RDV` stays unrestricted whenever `valid_fr == 0`), while `Fixed-30 LLM` runs in strict `is_periodic_only` mode without Event A/B shortcuts.
  - *Event A*: $W=10$ sliding-window mutual-information proxy $\hat{I}_l \le 0.35$, target community clearance, heavy-only blockage discovery, RF blackout entry, or residual-frontier closure conditions trigger replanning (with `min_gap_ok >= 10` and pending trigger latching when `in_flight` or cooling down; cleanly disabled in `w/o MI (Event A)`).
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
│   ├── test_v4_fixes.py               # v4 RDV cooldown, Fixed-30 periodic isolation, Event A & overlap probes
│   └── test_challenger_probes.py      # Adversarial decentralization, ProcTHOR physics, differential audit probes
└── results_v3/
    ├── rl_training_log.csv            # 1,707-episode zero-LLM Stage A+B ProcTHOR RL convergence log
    ├── train_fast_rl_v2.log           # Full fast-system 11D RL training stdout log
    └── fig1_rl_convergence.png        # Fig 1: Fast-system 11D RL convergence & closure curves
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

## Experimental Status

The 1,707-episode zero-LLM fast-system RL policy ([`model/fast_slow_v2/checkpoint_best.pth`](model/fast_slow_v2/checkpoint_best.pth)) and convergence log ([`results_v3/rl_training_log.csv`](results_v3/rl_training_log.csv), [`results_v3/fig1_rl_convergence.png`](results_v3/fig1_rl_convergence.png)) remain active. Legacy pre-fix evaluation artifacts in `results_v3/` have been cleared across Local, Remote, and GitHub following the four benchmark & coordinator fixes (50-step mid-RDV cooldown & prompt tightening, `Fixed-30 LLM` `is_periodic_only` wiring, unified `plan_interval_max = 30` Event-A heartbeat isolation, and active-phase pairwise `target_overlap_rate_pct`). Re-run `python -m train_and_eval.eval_comm_stress ... --output-dir results_v3` and `python -m train_and_eval.visualize_results --results-dir results_v3 --figs 1 2 3 4` above to generate fresh benchmark tables and figures.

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
