# ProcTHOR-10K Communication-Constrained Semantic Fast-Slow Multi-Robot Exploration & Map-Merging Closure

**Date:** 2026-12-16  
**Approach Selected:** Approach 1 — Real Indoor Floorplan Engine (`ProcTHOR-10K` -> Multi-Layer 2D Semantic, Hazard & Through-Wall RF Simulation) + Refactored Autonomous LLM Slow Loop + Retrained Behavior-Modulated Fast RL + Strict Per-Robot Map-Merging Closure.

---

## 1. Intent & Why This Upgrade Exists

The project remains strictly anchored on **weak-communication multi-robot exploration and full-team map-merging closure** (`弱通信下的多机探索与全员合图`), NOT Vision-Language Navigation (VLN) or household object hunting.

Auditing the previous 2D geometric system (`db5676a`) exposed four real flaws that created a "stitched-together FARE + HEADER + IR2" artifact and hid genuine operational problems:

1. **Wrong termination criterion**: `env/fs_env.py` and `train_and_eval/eval_comm_stress.py` terminated on external god's-eye `team_union_belief >= 0.97`, letting `w/o Slow-RDV` finish when per-robot merged maps averaged only `~64.5%` under `range_12m_drop50`. Upstream native `IR2` (`env.py:check_done()`) and real field deployment require **every robot's own merged belief map** to meet coverage/frontier exhaustion (`min_i explored_rate(M_i) >= thresh`), making proactive map-merging closure non-optional.
2. **Fast-slow authority conflict**: `FSGraphGenerator.build_surplus_field` (`s_j`) stayed active continuously during `EXPLORE`, pulling the fast policy toward teammates even when the slow planner ordered independent exploration.
3. **Rule-driven LLM crutch**: `LLMSlowPlanner.build_messages` computed Python thresholds (`rdv_signal`) and injected explicit `Directive:` instructions telling the LLM which `mode` and `rendezvous_hub` to emit, reducing the LLM to a slow waypoint sorter over identical geometric rooms.
4. **Thin fast-slow coupling & geometric-only maps**: Random binary dungeons with identical robots gave the slow system no unseen architectural layout structure, heterogeneous capabilities, shielding anomalies, or dynamic mission directives to reason over, and its only control knob down to the fast RL was polyline `b_j`.

This redesign replaces synthetic geometric crutches with real architectural floorplans (`ProcTHOR-10K`), physics-based through-wall radio attenuation, genuine multi-role LLM slow reasoning, behavior/confidence-modulated fast RL retraining, and strict decentralized map-merge termination.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Real Architectural Layouts (`ProcTHOR-10K`)**: Ground training, evaluation, and RF wall-blocking in real multi-room indoor floorplans (`train` / `val` / `test` splits, `>= 6` rooms in evaluation) with room types, doorway connectivity, furniture obstacles, localized RF-shielding zones, and partial passage debris.
- **Strict Decentralized Map-Merge Closure**: Align termination with native `IR2`: an episode succeeds only when **`min(all_explored_rate) >= 0.95`** (all robots hold the merged global map cleanly within `max_steps`). Keep tracking `team_union_explored_rate` separately for diagnostic logging.
- **Zero Python `Directive:` Crutches & Genuinely Needed LLM Roles**: Remove `rdv_signal` / `rdv_hub_hint` computation and `Directive:` strings. The LLM (`deepseek-chat` by default, `Qwen2.5` local `vLLM` compatible) autonomously performs five coupled duties:
  1. **Unseen branch structural inference** (predicting shallow dead-end rooms vs extending corridor spines from partial floorplans).
  2. **Heterogeneous role & mission directive planning** (obeying natural-language task priorities and role restrictions such as light scouts vs shielded/debris zones and long-range relay positioning).
  3. **Autonomous `EXPLORE` / `RENDEZVOUS` / `CLOSURE_RDV` decisions** and hub selection under broken comms (keeping 3 movement modes cleanly without stationary station-keeping; `RELAY` units provide physical narrowband 1-hop forwarding while cruising corridors/hubs).
  4. **Missed-rendezvous & reconnection divergence diagnosis (`Event B`)** (attributing delays to deeper wings, blocked passages, or shielding rather than repeating naive 30-char logs).
  5. **Macro-to-micro fast policy modulation** via fast behavioral mode (`BACKBONE_FAST`, `BALANCED_SWEEP`, `THOROUGH_CLOSURE`) and guidance confidence scaling $\gamma_t \in [0.2, 1.0]$.
- **Clean Fast-Slow Control Boundary**: Enforce `s_j = 0` strictly whenever slow `mode` is `EXPLORE` (active ONLY during `RENDEZVOUS` / `CLOSURE_RDV`), and retrain/fine-tune the fast RL (`AttentionPolicyNet` + `AttentionQNet`) via zero-LLM Ray SAC on `ProcTHOR-10K` with the upgraded 11-dim local graph features.
- **Honest Baselines & Clear Ablations**: Run all baselines (`IR2`, `Heuristic-FS`, and LLM ablations) under the exact same heterogeneous team, `heavy_only` safety masking, `debris_slow`, through-wall RF physics, and strict per-robot `check_done()` termination, while giving `Heuristic-FS` the upgraded 32-bit packet and geometric RDV/closure rules (only excluding LLM/NLP mission parsing and layout reasoning) to eliminate any strawman bias.

### Non-Goals
- No VLN / RGB-D object search (e.g., hunting household objects like cups or extinguishers via vision).
- No 3D Habitat rendering in this phase (though the map adapter will expose clean interfaces if Habitat projection is desired later).

### Anti-Goals
- No god's-eye information leaked into per-robot observations, community graphs, prompts, or heuristics (must preserve strict zero-leakage blackout invariants matching existing `test_probe1`).
- No LLM calls inside the RL training loop (`MockSlowPlanner` extended deterministically for training).
- No Python rule-based overrides of LLM `mode` choices (`validate_and_repair_plan` repairs ONLY invalid IDs, graph disconnections, or physical role safety violations).
- No fabricated or cached fake evaluation numbers.

---

## 3. System Architecture & Module Specifications

### 3.1 Real Floorplan Ingestion & Multi-Layer Simulator (`maps/procthor_adapter.py`)

**Dataset Sourcing & Deployment**:
- Download `allenai/procthor-10k` (`train.jsonl.gz` ~53 MB, `val.jsonl.gz` ~5.3 MB, `test.jsonl.gz` ~5.3 MB) locally on Windows and stage under `data/procthor-10k/` on both local and remote `100.86.170.115` via SFTP (since direct HuggingFace access from the remote server returned `HTTP 502`).
- Keep `maps/dungeon_generator.py` and existing `DungeonMaps/` regression tests intact so existing unit coverage stays unbroken; add `maps/procthor_adapter.py` as the primary dataset engine for training & benchmarking.

**Floorplan Rasterization & Normalization (`4 px = 1 m`, `PX_PER_M = 4.0`)**:
- Filter valid connected multi-room houses (`num_rooms >= 4` for `train`, `num_rooms >= 6` for `val`/`test` evaluation).
- Center and scale each house's floorplan polygons, walls, doorways, and large walkable-blocking furniture (`Bed`, `Sofa`, `DiningTable`, `CounterTop`, `Fridge`, `Desk`, `Shelf`) onto a metric raster (`500×500` or `800×800` matching `FSConfig` scales, enlarging doorway openings slightly if needed so minimum passable corridor width >= `20 px` for smooth local graph generation).
- Verify 4-connected/8-connected interior walkability via BFS (`verify_map_bfs`).
- Produce **4 per-map ground-truth layers** (strictly observed by each robot **only** within its scanned belief mask — zero leakage outside sensor footprint):
  1. `occupancy`: `255` free walkable floor, `1` wall/furniture obstacle.
  2. `room_type_grid`: compact integer room category IDs (`0=unknown`, `1=CORRIDOR`, `2=LIVING_HALL`, `3=BEDROOM`, `4=KITCHEN`, `5=BATHROOM`, `6=OFFICE_STUDY`, `7=UTILITY_STORAGE`).
  3. `rf_shield_grid`: float per-cell extra RF attenuation (heavy walls along `UTILITY_STORAGE` / concrete structural partitions incur higher wall loss; corridors/lobbies have low attenuation).
  4. `hazard_grid`: discrete sparse passage conditions (`0=clear`, `1=debris_slow` — halves robot traversal stride for all units, `2=heavy_only` — impassable to `SCOUT`, passable by `HEAVY`/`RELAY`). `hazard_grid` cells start subtle and deterministic per map seed (e.g., 1–2 doorways/side utility rooms), revealed only when scanned!

**Decentralized Local Discovery**:
- `FastSlowEnv` tracks each robot `i`'s `explored_mask_i = (robot_beliefs[i] != 127)`. Robot `i` can ONLY query `room_type_grid`, `rf_shield_grid`, and `hazard_grid` where `explored_mask_i` is True (and shares discovered semantic/shield/hazard cells with teammates **only** inside High-BW belief merges).

---

### 3.2 Heterogeneous Teams & Natural-Language Mission Directives (`config/fs_config.py`, `env/fs_env.py`)

**Team Profiles (`RobotRoleSpec` dataclass in `config/fs_config.py`)**:
- Teams consist of `3–6` robots (default evaluation teams: `4–5` robots):
  - `RELAY`: `speed_mult = 0.85`, `rf_bonus_db = +12.0` (longer effective high-BW & narrowband reach), `clearance = "heavy"`.
  - `SCOUT`: `speed_mult = 1.25` (allowed 2 graph hops or `1.25x` nominal edge advance per slow decision cycle — concrete edge stepping left to builder as clean movement budget or continuous sub-step kinematics), `rf_bonus_db = -6.0`, `clearance = "light"` (cannot enter `heavy_only` cells).
  - `HEAVY`: `speed_mult = 1.0`, `rf_bonus_db = 0.0`, `clearance = "heavy"`.
- Note on movement speed in discrete graph steps: **Design choice (builder implements cleanly)**: Keep edge-by-edge transitions on `FSGraphGenerator`'s local graph, and represent `speed_mult` cleanly by giving `SCOUT` a local graph `action_step_budget` or alternating extra micro-step every 4 steps (`1.25x`), and `debris_slow` cells requiring 2 steps (1 wait/slow step) before advancing. (Homogeneous fallback profile also preserved in `FSConfig` for regression tests.)

**Mission Directives (`ScenarioDirective`)**:
- Deterministic suite of exploration + map-merging directives attached per scenario seed (zero object-picking; all directives concern **exploration order, connectivity, safety, and merge closure**):
  - *Directive Type A (Backbone-First)*: `"Map multi-exit corridors and central living hubs first to open team transit before sweeping dead-end bedrooms/bathrooms; merge full building map across all units."`
  - *Directive Type B (Shielded-Wing Protection)*: `"Heavy shielding blocks radio in deep wings; keep light SCOUT units out of debris/heavy-only rooms and pair them with RELAY sync at hallway hubs until all maps merge >=95%."`
  - *Directive Type C (Rapid Wing Partition & Closure)*: `"Assign scouts to outer rooms and heavy units to obstructed corridors; trigger active rendezvous convergence whenever local remaining frontiers drop low to verify full-team completion."`
- Measured via `mission_compliance_rate` (`[0, 1]`): fraction of satisfied constraints per episode (zero `heavy_only` violations by `SCOUT`, priority zone ordering correlation where applicable, and strict full-team map-merge success).

---

### 3.3 Through-Wall Physics RF Model & 32-Bit Semantic Intent Micro-Packet (`env/comm_channel.py`)

**Physics-Based Through-Wall RF Channel**:
- Keep the 4 named stress regimes (`ideal`, `range_25m`, `range_12m_drop50`, `range_8m_blackout30`) for backward API compatibility, while augmenting finite-range regimes (`!= ideal`) with **line-of-sight wall & shielding attenuation**:
  - Count wall pixel clusters (`walls_crossed`) and accumulated `rf_shield_grid` along the Bresenham ray between `pos_i` and `pos_k`.
  - Effective Euclidean range `d_eff = d_euc + walls_crossed * wall_penalty_px + shield_integral - 0.5 * (rf_bonus_px[i] + rf_bonus_px[k])`.
  - High-BW link holds iff `d_eff <= comm_cfg.high_bw_range_px` (still strictly physical environment simulation: robots only receive packet/merge outcomes and an observed link quality / RSSI indicator `0..3` — never peeking at unscanned wall coordinates!).
  - Narrowband link uses regime `drop_prob` + `blackout_period/duration` + extreme `d_eff` cutoffs (`effective > high_bw * 3.5` under heavy shielding drops narrowband packets probabilistically), creating real **signal-shielded pockets** inside `ProcTHOR` houses where passive waiting stalls indefinitely unless robots move back out to hallway hubs.

**Micro-Packet Architecture & Relay Bridging (Backward-Compatible 24-bit + Semantic 32-bit)**:
- Preserve `encode_packet` / `decode_packet` (**exact 24 bits / 3 bytes**) untouched so all existing R1 & Probe2 tests pass unchanged.
- Add **`encode_semantic_packet` / `decode_semantic_packet` (32 bits = 4 bytes per broadcast)** for the upgraded semantic Fast-Slow mode (`packet_bits = 32` in semantic `FSConfig`) using **strictly zero-god's-eye fields** (never touching `ground_truth` or `total_gt_free`):
  - `robot_id`: 3 bits `[0..7]`
  - `mode`: 2 bits (`0=EXPLORE`, `1=RENDEZVOUS`, `2=CLOSURE_RDV`; `3` reserved)
  - `qx`: 6 bits `[0..63]` ($64 \times 64$ target spatial anchor)
  - `qy`: 6 bits `[0..63]`
  - `unsynced_gain_lvl`: 4 bits `[0..15]` (quantized relative to known raster bounding area `map_w * map_h`)
  - `eta_or_stall`: 3 bits `[0..7]` (ETA / progress health bucket)
  - `anomaly_flag`: 3 bits (`0=none`, `1=blocked_heavy`, `2=deep_wing`, `3=heavy_rf_shield`, `4=stall_need_assist`, `5=local_frontiers_cleared`)
  - `known_free_lvl`: 5 bits `[0..31]` (quantized `count(robot_belief == 255) / (0.85 * map_w * map_h)` clamped to `[0, 31]` — purely local observed free space relative to public map canvas size `map_w * map_h`, **strictly zero god's-eye leakage**, preserving `test_probe1` invariance!)
- **Physical `RELAY` 1-Hop Narrowband Forwarding (`CommChannel.step_communicate`)**:
  - Without adding any stationary dwell action, whenever a `RELAY` unit holds a `NARROWBAND` or `HIGH_BW` link to robot $i$ and to robot $k$, `RELAY` forwards robot $i$'s 32-bit micro-packet & DDCL `F^{co}` vector to robot $k$ as a 1-hop relay (stamped with `hop_delay = 1` in receiver age). High-BW merges retain standard multi-hop connected-component belief union.

**Surprise-Gated Narrowband Transmission (Configurable / Ablatable)**:
- Each robot maintains what it expects teammates already inferred from its last broadcast (`last_sent_mode`, `last_sent_anchor_cid`, `last_sent_known_free_lvl`, `last_sent_anomaly`, `steps_since_tx`).
- By default in full `Ours` under semantic surprise gating, if `mode`, `target_cid`, and `anomaly_flag` haven't changed and `|known_free_lvl - last_sent_known_free_lvl| <= 1` (`steps_since_tx < heartbeat_max`), robot suppresses redundant micro-packet transmissions (0 packet bits sent that step, saving narrowband traffic and explicitly measurable in `bits_per_step`), broadcasting immediately upon intent change, anomaly, `local_frontiers_cleared`, or heartbeat timeout (`8` steps).

---

### 3.4 Cross-Scale Fast-Slow Interface & Retrained Fast RL (`env/graph_generator.py`, `model/attention_net.py`, `train_and_eval/reward_shaper.py`, `train_and_eval/train_fast_rl.py`)

**Node Feature Space Expansion (`8 -> 11` dims, `NODE_INPUT_DIM = 11`)**:
Each local node $v_j \in V_l$ has feature vector:
$$\mathbf{h}_j = [\Delta x_j, \Delta y_j, \text{visited}_j, u_j, \gamma_t \cdot b_j, e_j, s_{j,\text{gated}}, \mathbb{I}_{\text{RDV}}, p_j^{\text{zone}}, m_{\text{beh}}, r_j^{\text{shield}}] \in \mathbb{R}^{11}$$
1. **Strict $s_j$ gating (`col 6`)**: `s_{j,gated} = s_j` **if and only if** `mode in ("RENDEZVOUS", "CLOSURE_RDV")` (else identically `0.0`). Even if `unsynced_cells` is high during `EXPLORE`, `s_j` does NOT pull against the slow planner's `EXPLORE` guidance `b_j`.
2. **Epistemic guidance confidence modulation (`col 4`)**: `b_j` values along macro path `P_g` are multiplied by effective confidence `gamma_eff = slow_guidance_confidence * exp(-staleness_decay)` where `staleness_decay` increases gently only when disconnected for very long spans without sync (`min_gamma = 0.2`), smoothly transferring initiative back to reactive local frontier utility `u_j` if macro plans go stale.
3. **Three new local semantic/behavioral channels (`cols 8..10`)**:
   - `zone_priority_j` ($p_j^{\text{zone}} \in [-1, 1]$): derived strictly from robot $i$'s local belief & slow priority weights (`+` if node lies in prioritized corridor/room zone or hub, `-1.0` if hazard-blocked / `heavy_only` restricted for `SCOUT`).
   - `fast_behavior_flag` ($m_{\text{beh}} \in \{-1.0, 0.0, +1.0\}$): `-1.0 = BACKBONE_FAST` (corridor traversal), `0.0 = BALANCED_SWEEP`, `+1.0 = THOROUGH_CLOSURE` (fine dead-end clearing). Also scales/biases utility shaping subtly during RL training so the policy actually learns distinct sweeping vs corridor-skipping kinematics!
   - `rf_risk_j` ($r_j^{\text{shield}} \in [0, 1]$): locally observed shielding attenuation factor at $v_j$.
4. **Canonical Dimension & Migration Rule (Resolved Design Call)**: Promote `NODE_INPUT_DIM = 11` canonically across `config/fs_config.py`, `FSGraphGenerator`, `AttentionPolicyNet`, `AttentionQNet`, and updated RL/R2 unit tests, lifting `warm_start_from_ir2_checkpoint` so it can initialize either 6-dim `stage2/checkpoint.pth` OR 8-dim `model/fast_slow/checkpoint.pth` -> 11-dim with zero-initialized new columns (`cols 8..10`).

**Privileged Expert Reward & Fast RL Retraining**:
- Extend `warm_start_from_ir2_checkpoint` (or new `warm_start_attention_ckpt`) to lift either 6-dim `stage2/checkpoint.pth` or existing 8-dim `model/fast_slow/checkpoint.pth` -> **11-dim** `AttentionPolicyNet` / `AttentionQNet`, strictly preserving trained 8-dim weights (`cols 0..7`) and zero-initializing columns `8..10`.
- Extend `MockSlowPlanner` (strictly zero LLM in RL loop!) with deterministic `ProcTHOR` curriculum scenarios:
  - Mixed `BACKBONE_FAST` / `BALANCED_SWEEP` / `THOROUGH_CLOSURE` modes (`r_t` includes behavior-consistent reward: corridor-progress bonus under `BACKBONE_FAST`, pocket-clearance bonus under `THOROUGH_CLOSURE`, `heavy_only` avoidance penalty for `SCOUT`), gated `s_j` only during sampled `RENDEZVOUS`/`CLOSURE_RDV`, and varying `gamma_t` confidence.
  - Fine-tune on Ray cluster (`H100` learner + CPU workers) on `ProcTHOR-10K` `train` houses until convergence logged cleanly to `results/rl_training_log.csv` (`>= 1500` episodes).

---

### 3.5 Topological Semantic Graph & Truly Autonomous LLM Slow Loop (`env/topo_community.py`, `planner/llm_slow_planner.py`, `planner/reflection_manager.py`)

**Semantic Community Summarization (`TopoCommunityManager`)**:
- Keep incremental Leiden + Fiedler pruning (`10–25` communities) on each robot's local `global_graph`.
- Enrich `CommunityNode` metadata strictly from locally observed cells inside its spatial cluster:
  - `dominant_room_type` (`CORRIDOR`, `LIVING_HALL`, `BEDROOM`, `KITCHEN`, etc. — majority over scanned `room_type_grid` cells in community),
  - `exit_degree` (`len(adj[cid])` — bottleneck/hub indicator),
  - `mean_rf_shield`, `has_heavy_only_hazard`, `has_debris`,
  - `corridor_open_frontiers` (frontiers touching hallway/corridor vs enclosed rooms — pure local visual cue to help layout continuation inference!).

**Zero-Crutch Graph-to-Text Prompt (`LLMSlowPlanner`)**:
- Remove all `rdv_signal`, `rdv_hub_hint`, and `Directive:` logic completely.
- Provide clean, compact JSON (`[700, 1200]` token budget — bump `token_budget_max` slightly from `1000` to `1200` if needed while calibrating prompt concisely, verifying live tokenizer bounds in R3 tests) using **strictly local, non-god's-eye fields**:
  - `mission`: natural-language `mission_directive` + hard safety note (`robot_role`, `clearance`, `rf_tier`, `speed_tier`).
  - `self_state`: `robot_id`, `curr_cid`, `known_free_m2`, `local_frontier_cnt`, `unsynced_cells`, `steps_since_sync`, `stale_peers_count`, `current_mode`, `observed_rssi_links`.
  - `communities`: `[cid, geo_dist, room_type, exits, frontiers, open_corr_frontiers, vis, rf_shield, access_flag, claimed_by]`.
  - `teammate_beliefs`: `[rid, role, mode, cid, matched_room, gain_lvl, known_free_lvl, anomaly_flag, expected_done_step, age_steps, last_hbw_sync_ago]`.
  - `reflection_and_divergence`: Event A stalls/anomalies + Event B post-reconnect / missed-RDV attribution log.

**Structured Output (`SlowPlanSchema` v2)**:
```python
class SlowPlanSchema(BaseModel):
    unseen_branch_forecast: Dict[int, Literal["shallow_deadend", "deep_wing", "corridor_spine"]] = Field(default_factory=dict)
    predicted_teammate_cleared: List[int] = Field(default_factory=list)
    divergence_diagnosis: Literal["normal", "deep_wing_delay", "corridor_blocked", "rf_blackout", "role_mismatch"] = "normal"
    mode: Literal["EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"]
    fast_behavior: Literal["BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"]
    guidance_confidence: float = Field(ge=0.2, le=1.0)
    target_sequence: List[int] = Field(..., min_length=1, max_length=3)
    rendezvous_hub: Optional[int] = Field(default=None)
    switch_to_rdv_after_first_comm: bool = False
    reason_summary: str = Field(..., max_length=160)
```
- **Guardrail Separation & Mode State Machine (`FastSlowEnv`)**:
  - `validate_and_repair_plan` **never** flips `mode` between `EXPLORE` and `RENDEZVOUS`/`CLOSURE_RDV` (except banning RDV when `allow_rendezvous=False` for `Passive-Sync` ablation or `regime == "ideal"` continuous all-to-all High-BW sync). It only repairs invalid/disconnected `cid`s and removes communities inaccessible to that robot's physical `clearance` (`SCOUT` blocked from pure `heavy_only` rooms).
  - **Drop env-level Python RDV blockers (`adopt_plan` overrides)**: Remove `adopt_plan`'s forced `50`-step cooldown & `_has_rdv_surplus` suppression of LLM `RENDEZVOUS` / `CLOSURE_RDV` decisions (keeping soft sync history inside LLM `self_state` & reflection memory so the LLM reasons naturally rather than getting overruled by Python).
  - **Clean mode exit rules**:
    - `RENDEZVOUS` exits to `EXPLORE` on High-BW reconnection with synced peer (`len(reconnected_with) > 0` and `delta_sum > 0`), or when LLM returns `EXPLORE`, or after a deadlock safety timeout (`>= 20` steps in RDV without contact, logging `Event B: missed_rdv_timeout` for LLM attribution).
    - `CLOSURE_RDV` does **not** fall back to `EXPLORE` after meeting just 1 neighbor if local frontiers remain `0` and other peers are still un-synced (`last_hbw_sync_ago` large or peer `known_free_lvl` mismatched)! It exits `CLOSURE_RDV -> EXPLORE` ONLY if post-merge `len(self.frontiers[i]) > 0` (merge revealed unseen frontiers) OR LLM plans `EXPLORE`; if no sync occurs with the targeted peer after `20` steps, rotate `CLOSURE_RDV` hub toward the next un-synced peer rather than quitting closure.
- **Macro Path Expansion**: Uses OR-Tools open-path TSP + A* over local `global_graph`. In `BACKBONE_FAST`, community ranking & A* path prioritize bridging corridor/hub waypoints; in `THOROUGH_CLOSURE`, target the nearest un-swept frontier clusters; in `RENDEZVOUS` / `CLOSURE_RDV`, route directly to LLM-selected `rendezvous_hub` (fallback to bilateral teammate-broadcast hub if peers already announced RDV).

**Dual-Event Reflection & Divergence Attribution (`ReflectionManager` v2)**:
- **Event A**: Triggered by MI stall ($\hat{I}_l \le 0.35$), newly discovered `heavy_only` / `debris` obstacle blocking current route, severe local RF blackout entry (3+ links lost + high `rf_shield`), or **strictly zero-god's-eye local frontier exhaustion** (`len(self.frontiers[i]) == 0` while any teammate still has `age_since_highbw_sync > 0` or mismatched `known_free_lvl` / `anomaly != local_frontiers_cleared` or `unsynced > 0` -> prompts LLM to evaluate `CLOSURE_RDV`!).
- **Event B**: Triggered on High-BW reconnection **OR** when an agreed rendezvous window times out without expected peer arrival (`missed_rdv_timeout`). Computes Jaccard $\epsilon_{\text{ToM}}$ plus structured diagnosis tag (comparing predicted peer progress vs real newly merged cells / peer anomaly flag), maintaining per-robot FIFO memory (`maxlen <= 5`, concise entries) and per-teammate empirical speed/delay bias fed back cleanly to LLM.

---

### 3.6 Strict Decentralized Termination & Fair Benchmark Design (`train_and_eval/eval_comm_stress.py`)

**Termination (`check_done` alignment — Evaluator Only, Zero Robot Leakage)**:
- Primary stop condition in `FastSlowEnv.step()` (oracle evaluator reading ground truth ONLY for termination/metrics, never exposed to robots):
  ```python
  all_merged_done = min(self.all_explored_rate) >= self.done_explored_thresh
  self.done = bool(all_merged_done or self.step_count >= self.max_steps)
  ```
- Default benchmark threshold: `done_explored_thresh = 0.95`, `max_steps = 260` (500 px) / `360` (800 px) so map merging has sufficient horizon and fails genuinely if a planner cannot achieve full-team map closure!
- On the **decentralized robot side** (without ever reading `total_gt_free`), once `len(self.frontiers[i]) == 0` while any peer has not recently High-BW synced (`steps_since_sync_with_k > 0`) or reports different `known_free_lvl` / `unsynced_gain_lvl > 0`, `Event A` prompts `LLMSlowPlanner` (or `Heuristic-FS` geometric rule) to enter `CLOSURE_RDV`, converging on teammates to swap remaining map slices until merged beliefs close.

**Evaluation Matrix (Clean 5-Group × 4-Regime × Multi-Seed `ProcTHOR-10K` Suite, Full Physics Parity)**:
Use held-out `ProcTHOR-10K` (`val`/`test` large multi-room houses `>= 6` rooms) across the 4 physics-attenuated RF regimes (`ideal`, `range_25m`, `range_12m_drop50`, `range_8m_blackout30`). **Every group** runs on the exact same heterogeneous physical team (`RELAY`, `SCOUT`, `HEAVY`), `debris_slow` speed penalties, `heavy_only` graph edge masking for `SCOUT` (so `IR2` / `Heuristic-FS` don't artificially stall on illegal cells), through-wall RF model, `RELAY` 1-hop narrowband bridge (when narrowband enabled), and `min(all_explored_rate) >= 0.95` completion check:
1. `IR2` — Native reactive `PolicyNet(6, 128)` baseline running on identical `ProcTHOR` traversability, heterogeneous physics, through-wall RF (`_WallAttenRangeShim`), and strict per-robot `check_done()` (no 32-bit semantic packets, no slow planner).
2. `Heuristic-FS` — **Fair non-LLM baseline**: deterministic heuristic slow planner **WITH** the 32-bit semantic intent packet, OR-Tools TSP, static `heavy_only` safety compliance (zero natural-language directive parsing!), geometric-surplus bilateral `RENDEZVOUS` + geometric `CLOSURE_RDV` rule when `local_frontiers == 0` & unsynced peers exist, driving retrained Fast RL (`fast_behavior = BALANCED_SWEEP`, $\gamma_t = 1.0$). Evaluated with `mission_compliance_rate` tracked on all groups (note: `Heuristic-FS` cannot adapt to dynamic NLP priority instructions, isolating LLM's genuine mission value without starving heuristics of comms/safety).
3. `Passive-Sync (D-VLC style)` — Full DeepSeek LLM loop (semantic directives, layout prioritization, anomaly rerouting, `Event A` + `Event B`) with `allow_rendezvous=False` (prohibits both `RENDEZVOUS` and `CLOSURE_RDV`, relying purely on opportunistic encounter syncing and local frontiers).
4. `w/o Forecast & Mode-Mod` — DeepSeek LLM WITH `RENDEZVOUS` / `CLOSURE_RDV`, keeping **`Event A` enabled** (MI stall, blockage/RF drop, local-frontier exhaustion) while disabling `unseen_branch_forecast`, `divergence_diagnosis`, `fast_behavior` / $\gamma_t$ modulation (fixed `BALANCED_SWEEP`, $\gamma_t=1.0$), and `Event B` post-reconnect divergence attribution. Isolates specifically layout forecasting, behavioral fast-slow modulation, and Event B calibration.
5. `Ours` — Complete ProcTHOR Semantic + Ray-RF + Autonomous LLM Slow System + Behavior/Confidence-Modulated Fast RL + Active `RENDEZVOUS` / `CLOSURE_RDV` Closure & Event-B Calibration.

*(Note: Default `--seeds 6` -> 5 configs × 4 regimes × 6 diverse `ProcTHOR` houses = `120` real episodes.)*

---

## 4. What Is Decided vs. Left to the Builder

### Fixed Decisions (Do Not Override Without Approval)
- `ProcTHOR-10K` (`data/procthor-10k/`) synced locally -> SFTP to server is the environment dataset.
- Strict `min(all_explored_rate) >= done_explored_thresh` termination ONLY in the external evaluator (`FastSlowEnv` & `IR2`); robots, packets, prompts, and triggers NEVER read `total_gt_free` (strictly non-GT `known_free_lvl` + `frontiers == 0`).
- Clean 3 active modes (`EXPLORE`, `RENDEZVOUS`, `CLOSURE_RDV`) — zero stationary `HOLD_RELAY` / self-loop action hacking; `RELAY` units act physically via `CommChannel` 1-hop narrowband forwarding + RF range boost.
- `s_j` strictly gated to `0.0` during `EXPLORE` (active ONLY in `RENDEZVOUS` / `CLOSURE_RDV`).
- Drop `FastSlowEnv.adopt_plan` Python cooldown/surplus overrides on LLM mode choices; apply `CLOSURE_RDV` multi-peer closure continuity instead of premature 1-pair exit.
- `NODE_INPUT_DIM = 11` cleanly warm-started from `model/fast_slow/checkpoint.pth` (`8 -> 11`) and retrained via zero-LLM Ray SAC on `ProcTHOR-10K` `train`.
- Zero `Directive:` / `rdv_signal` answer hints injected into LLM prompts; `LLMSlowPlanner` makes autonomous `mode`, `fast_behavior`, `guidance_confidence`, `unseen_branch_forecast`, `divergence_diagnosis`, and `rendezvous_hub` decisions.
- Shared physical terrain/role/through-wall RF parity across all 5 evaluation groups (`IR2`, `Heuristic-FS`, `Passive-Sync`, `w/o Forecast & Mode-Mod`, `Ours`), with Event A kept active in `w/o Forecast & Mode-Mod`.
- Preserve existing 24-bit `encode_packet`/`decode_packet` alongside new 32-bit `encode_semantic_packet`/`decode_semantic_packet`.
- Keep all R1–R4 anti-leakage / decentralization tests strict (`ground_truth` never touches planner/graph/prompt), adding explicit unit/probe tests for new ProcTHOR layers, ray-RF isolation, gated `s_j`, 32-bit packets, autonomous `SlowPlanSchema` v2, and per-robot termination.

### Left cleanly to Implementation Plan / Builder
- Exact polygon rasterization details for ProcTHOR wall thickness / furniture footprint padding & door clearance normalization (`>= 20 px`).
- Exact RL reward weights for `BACKBONE_FAST` vs `THOROUGH_CLOSURE` consistency and `heavy_only` avoidance penalty in `reward_shaper.py`, plus exact Ray episode count needed for stable convergence (`>= 1500` episodes).
- Exact wall-dB / pixel attenuation constants calibrated so `range_25m` vs `range_12m_drop50` vs `range_8m_blackout30` produce clear multi-regime separation on ProcTHOR houses without collapsing `ideal`.
- Test updates across `tests/` where tensor shapes (`NODE_INPUT_DIM=11`) or strict per-robot done checks apply, while preserving R1–R4 + Challenger verification rigor (`pytest -v tests/` 100% passing).
