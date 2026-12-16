# ProcTHOR-10K Semantic Fast-Slow Exploration & Map-Merging Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild `Bandlimit_fast_slow` onto real `ProcTHOR-10K` multi-room architectural floorplans with physics-based through-wall RF attenuation, zero-crutch multi-role DeepSeek slow planning (`EXPLORE` / `RENDEZVOUS` / `CLOSURE_RDV`), 11-dim behavior/confidence-modulated fast RL (`s_j = 0` in `EXPLORE`), `RELAY` 1-hop narrowband forwarding, and strict per-robot map-merging closure (`min(all_explored_rate) >= 0.95`).

**Architecture:** `ProcTHOR-10K` floorplans are rasterized into decentralized multi-layer physical/semantic grids (`occupancy`, `room_type`, `rf_shield`, `hazard`) synced to remote `100.86.170.115`. Upper-layer `LLMSlowPlanner` predicts unseen branch depth, diagnoses missing-rendezvous/reconnect divergence (`Event B`), chooses fast-loop behavioral mode (`BACKBONE_FAST` / `BALANCED_SWEEP` / `THOROUGH_CLOSURE`) + epistemic confidence $\gamma_t$, and autonomously initiates bilateral `RENDEZVOUS` / `CLOSURE_RDV` without Python `Directive:` overrides; lower-layer `AttentionPolicyNet(11, 128)` is warm-started (`8 -> 11`) and retrained zero-LLM on Ray SAC, then evaluated across 5 physics-identical groups on held-out `ProcTHOR` houses.

**Tech Stack:** Python 3.11 (`conda` env `ex`), PyTorch 2.6, Ray, NetworkX/Leiden (`igraph` + `leidenalg`), OR-Tools, Pydantic v2, `aiohttp` + DeepSeek API (`deepseek-chat`), `prior`/`procthor-10k` JSONL, Matplotlib, Paramiko SFTP, Pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-procthor-fast-slow-design.md`

---

## Global Constraints

- **Zero god's-eye leakage into robots**: Robots, 32-bit packets (`known_free_lvl`), `TopoCommunityManager`, `FSGraphGenerator`, `LLMSlowPlanner`, `HeuristicSlowPlanner`, and `ReflectionManager` MUST NEVER read `ground_truth` or `total_gt_free`; hidden `ground_truth` mutations outside robot sensor footprints MUST leave all robot state & prompts bit-identical (`test_probe1`).
- **Strict per-robot evaluator termination**: `FastSlowEnv.step()` and `_IR2StressEnv` terminate solely on `min(all_explored_rate) >= done_explored_thresh` (`0.95`) or `step_count >= max_steps` (`260` on `500×500`, `360` on `800×800`).
- **Strictly 3 moving modes (no stationary `HOLD_RELAY` self-loops)**: Active `mode` values are `{"EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"}` across `SlowPlanSchema`, packets, `FastSlowEnv`, and RL. `RELAY` advances normally and provides 1-hop narrowband packet + `F^co` bridging in `CommChannel`.
- **Clean authority split (`s_j` & zero Python mode overrides)**: `s_j = 0.0` strictly whenever `mode == "EXPLORE"`; `LLMSlowPlanner` contains zero `rdv_signal` / `rdv_hub_hint` / `Directive:` prompt injections; `FastSlowEnv.adopt_plan()` removes Python cooldown & surplus overrides of LLM `mode`.
- **Canonical dimensions & backward-compatible packets**: `NODE_INPUT_DIM = 11`; preserve 24-bit `encode_packet`/`decode_packet` alongside new 32-bit `encode_semantic_packet`/`decode_semantic_packet`.
- **Zero LLM calls during RL training & zero API key leaks**: Ray SAC training uses upgraded `MockSlowPlanner` only; never write API keys/tokens into source files, git commits, or logs; never touch unrelated jobs on `100.86.170.115`.

## Review Focus

1. **`SCOUT` edge-mask stranding**: When all unexplored exits from a node pass through `heavy_only` debris doorways, masking them MUST NOT leave `edge_padding_mask` all-1 (deadlock/NaN) — keep already-visited backtrack edges passable and guarantee valid finite argmax fallback. (Pinned in Task 3 & Task 5 tests.)
2. **Double `RELAY` forwarding ping-pong**: Two `RELAY` robots within `NARROWBAND`/`HIGH_BW` range MUST NOT re-forward each other's already-relayed packets cyclically or corrupt sender `robot_id` / hop age (`hop_delay = 1` strictly). (Pinned in Task 1 test.)
3. **`CLOSURE_RDV` premature single-pair exit**: After merging with 1 teammate when `len(frontiers) == 0` and 2+ other teammates remain un-synced, `CLOSURE_RDV` MUST continue converging toward un-synced peers instead of resetting to `EXPLORE` with empty frontiers; and if 20 steps pass without sync, rotate hub instead of looping on one unreachable corner. (Pinned in Task 5 test.)
4. **ProcTHOR interior doorway pinch / sealed rooms**: Scaling real furniture polygons onto `500×500` / `800×800` grids can choke narrow 1-m hallways (`<= 4 px`) or disconnect a room; rasterizer MUST enforce `>= 20 px` doorway clearance and `verify_map_bfs` reachability from spawn across every kept map. (Pinned in Task 2 test.)
5. **Surprise-gating stale silence during prolonged link loss**: Suppressing redundant micro-packets MUST NOT drop critical `anomaly_flag` or `local_frontiers_cleared` transitions, nor exceed the 8-step heartbeat ceiling when `NARROWBAND` reconnects after `OFFLINE`. (Pinned in Task 1 test.)

---

## File Structure

| File | Responsibility | Action |
| --- | --- | --- |
| `config/fs_config.py` | Add `RobotRoleSpec`, `ScenarioDirective`, RF wall-attenuation & surprise constants; promote `NODE_INPUT_DIM = 11` | Modify |
| `env/comm_channel.py` | Add 32-bit `IntentPacket32Bit` (`encode_semantic_packet` / `decode_semantic_packet`), Bresenham wall/shield RF path loss, `RELAY` 1-hop forwarding, surprise gating | Modify |
| `scripts/download_procthor.py` | Download/filter `procthor-10k` JSONL splits locally (`data/procthor-10k/`) and transfer via SFTP to `100.86.170.115` | Create |
| `maps/procthor_adapter.py` | Rasterize ProcTHOR houses into verified `ProcTHORBuilding` (`occupancy`, `room_type_grid`, `rf_shield_grid`, `hazard_grid`) + cached loader | Create |
| `env/topo_community.py` | Populate decentralized room semantics, exit degree, shielding, hazards, corridor open frontiers on `CommunityNode` | Modify |
| `env/graph_generator.py` | Compute 11-dim node features (`s_j` gated to RDV, $\gamma_t$-scaled `b_j`, `zone_priority_j`, `fast_behavior_flag`, `rf_risk_j`) + `heavy_only` neighbor masking | Modify |
| `planner/llm_slow_planner.py` | `SlowPlanSchema` v2, zero-crutch Graph-to-Text prompt (`[700, 1200]` tok), safety-only repair, behavior-aware OR-Tools TSP | Modify |
| `planner/reflection_manager.py` | `Event A` (MI stall, blockage, RF blackout, local frontier exhaustion) + `Event B` (reconnect + `missed_rdv_timeout` attribution & speed bias) | Modify |
| `planner/mock_slow_planner.py` | Upgrade deterministic `HeuristicSlowPlanner` (with 32-bit packets & geometric RDV/closure, zero NLP) and `MockSlowPlanner` (`ProcTHOR` RL curriculum) | Modify |
| `model/attention_net.py` | Support `NODE_INPUT_DIM = 11` and lift `warm_start_from_ir2_checkpoint` (`6->11` & `8->11`) | Modify |
| `env/fs_env.py` | Multi-layer local observation discovery, role speed/clearance physics, surprise-gated 32-bit TX, `adopt_plan` without mode overrides, `CLOSURE_RDV` state machine, strict per-robot `check_done()` | Modify |
| `train_and_eval/reward_shaper.py` | Behavior-conditioned exploration rewards (`BACKBONE_FAST`, `THOROUGH_CLOSURE`) + `heavy_only` avoidance penalty | Modify |
| `train_and_eval/train_fast_rl.py` | Warm-start `8 -> 11` SAC trainer over `ProcTHOR-10K` `train` split (zero LLM calls) -> `model/fast_slow/checkpoint_v2.pth` | Modify |
| `train_and_eval/eval_comm_stress.py` | 5-group × 4-regime ProcTHOR benchmark with physics-matched `_IR2StressEnv`, compliance metrics, & JSON/CSV export | Modify |
| `train_and_eval/visualize_results.py` | Render 300-DPI Figs 1–4 updated cleanly for ProcTHOR semantic metrics & 5-group comparisons | Modify |
| `tests/*.py` | New tests (`test_procthor_maps.py`, `test_procthor_core.py`) + synchronized updates across `test_r1..r3`, `test_m2a`, `test_challenger_probes` | Create / Modify |

---

### Task 1: Role Profiles, 32-Bit Zero-GT Packets, Through-Wall RF & `RELAY` Forwarding

**Files:**
- Modify: `config/fs_config.py`
- Modify: `env/comm_channel.py`
- Test: `tests/test_r1_comm_topo.py`
- Create: `tests/test_procthor_core.py`

**Interfaces:**
- Consumes: `config.fs_config.CommConfig`, `env.comm_channel.{encode_packet, decode_packet, quantize_xy, dequantize_xy, CommChannel}`
- Produces:
  - `config.fs_config.{NODE_INPUT_DIM=11, RobotRoleSpec, ROLE_SPECS, ScenarioDirective, SCENARIO_DIRECTIVES, WALL_ATTEN_PX=14.0}`
  - `env.comm_channel.{MODE_CLOSURE_RDV=2, ANOMALY_NONE..ANOMALY_FRONTIERS_CLEARED, encode_semantic_packet(robot_id, mode, qx, qy, unsynced_gain_lvl, eta_or_stall, anomaly_flag, known_free_lvl)->bytes, decode_semantic_packet(bytes)->Dict[str,int], IntentPacket32Bit, quantize_known_free(known_free_cells, map_area)->int}`
  - `CommChannel.step_communicate(..., rf_attenuation_grid=None, robot_roles=None, agent_clearance_rf_px=None, surprise_gate=False)` supporting wall/shield attenuation, `RELAY` 1-hop non-cyclic packet + `F^{co}` forwarding (`hop_delay=1`), and surprise suppression (`8`-step heartbeat).

- [ ] **Step 1: Write failing unit tests in `tests/test_procthor_core.py`**

Cover: (a) 32-bit `encode_semantic_packet` / `decode_semantic_packet` exact 4-byte roundtrip & out-of-range `ValueError` bounds; (b) `quantize_known_free` depends ONLY on `map_w * map_h` (identical under hidden `ground_truth` mutations); (c) Bresenham wall/shield attenuation cuts `HIGH_BW` link across thick walls while passing unobstructed hallway at same Euclidean distance; (d) `RELAY` unit forwards `NARROWBAND` 32-bit packet & `F^{co}` 1 hop (`hop_delay=1`), AND two connected `RELAY` units never ping-pong endlessly beyond 1 hop (Review Focus #2); (e) surprise gating sends 0 packet bits when fields unchanged within 8 steps, flushes immediately on `anomaly_flag` change or heartbeat timeout after blackout (Review Focus #5).

- [ ] **Step 2: Run new tests to verify failure**

Run: `pytest tests/test_procthor_core.py -v`  
Expected: FAIL (`ImportError` for `encode_semantic_packet`, `RobotRoleSpec`, etc.).

- [ ] **Step 3: Implement configs & `CommChannel` extensions**

- Update `config/fs_config.py`: set `NODE_INPUT_DIM = 11`, define `RobotRoleSpec` (`RELAY`, `SCOUT`, `HEAVY`), `ScenarioDirective` (Types A/B/C), `DEFAULT_TEAM_ROLES_4`/`5`, and `CommConfig.packet_bits: int = 32` option (`get_comm_config` defaults preserved so R1 tests keep expecting exact counts).
- Update `env/comm_channel.py`:
  - Add 32-bit bit-packing (`3+2+6+6+4+3+3+5 = 32 bits`, big-endian 4 bytes), `IntentPacket32Bit`, and `quantize_known_free`.
  - Compute `d_eff = d_euc + walls_crossed * wall_penalty_px + shield_sum - 0.5 * (rf_bonus_px[i] + rf_bonus_px[k])` along Bresenham ray whenever `rf_attenuation_grid` / occupancy wall mask is supplied cleanly to `step_communicate` (strictly physical radio loss, never returned as wall coordinates).
  - Run single-hop `RELAY` forwarding over `direct` `NARROWBAND`/`HIGH_BW` edges only (marking forwarded packets with `relayed_via=relay_id, hop_delay=1` so another relay never forwards a relayed packet again).
  - Track per-sender surprise filter state in `CommChannel` (`last_tx_state[i]`) when `surprise_gate=True`.

- [ ] **Step 4: Run tests to verify pass (both new and existing R1 tests)**

Run: `pytest tests/test_r1_comm_topo.py tests/test_procthor_core.py -v`  
Expected: ALL PASS (15 R1 + new Task 1 tests).

- [ ] **Step 5: Commit**

```bash
git add config/fs_config.py env/comm_channel.py tests/test_r1_comm_topo.py tests/test_procthor_core.py
git commit -m "feat: add roles, 32-bit semantic micro-packets, through-wall RF, and 1-hop relay bridging"
```

---

### Task 2: ProcTHOR-10K Acquisition & Multi-Layer Physical/Semantic Rasterizer

**Files:**
- Create: `scripts/download_procthor.py`
- Create: `maps/procthor_adapter.py`
- Create: `tests/test_procthor_maps.py`

**Interfaces:**
- Consumes: `prior` (`procthor-10k` `.jsonl.gz` in `data/procthor-10k/`), `maps/dungeon_generator.verify_map_bfs`
- Produces:
  - `maps.procthor_adapter.ROOM_TYPE_IDS` (`CORRIDOR=1 .. UTILITY_STORAGE=7`)
  - `maps.procthor_adapter.ProcTHORBuilding` dataclass (`house_id`, `split`, `occupancy`, `room_type_grid`, `rf_shield_grid`, `hazard_grid`, `start_position`, `num_rooms`, `map_h`, `map_w`)
  - `maps.procthor_adapter.rasterize_procthor_house(house: dict, target_size: int = 500|800, seed: int = 0) -> Optional[ProcTHORBuilding]`
  - `maps.procthor_adapter.load_procthor_pool(split: str, min_rooms: int = 4, limit: int = 120, cache_dir: str = "data/procthor-10k/cache") -> List[ProcTHORBuilding]`

- [ ] **Step 1: Acquire `allenai/procthor-10k` dataset locally & SFTP sync to `100.86.170.115`**

Write `scripts/download_procthor.py` using HuggingFace / `prior` on Windows to save `train.jsonl.gz` (~53 MB), `val.jsonl.gz` (~5.3 MB), `test.jsonl.gz` (~5.3 MB) under `data/procthor-10k/` (gitignored if `> 20 MB` or cache-tracked via `data/procthor-10k/` metadata; check `.gitignore`!), and SFTP-transfer to `/home/user/Bandlimit_fast_slow/data/procthor-10k/` on remote server. Check `data/procthor-10k/*.jsonl.gz` integrity on both ends.

- [ ] **Step 2: Write failing tests in `tests/test_procthor_maps.py`**

Include tests with realistic synthetic ProcTHOR-schema dicts covering: (a) narrow 1m doorway pinch normalization so all doors expand cleanly to `>= 20 px` clear opening (Review Focus #4); (b) disconnected closet or spawned furniture inside doorway fails or is repaired strictly by `verify_map_bfs`; (c) verified `ProcTHOR-10K` `val` house rasterizes into 4 aligned grids (`occupancy`, `room_type_grid`, `rf_shield_grid`, `hazard_grid`) with connected `start_position`, `>= 6` rooms, and non-zero `debris_slow`/`heavy_only` doorways without disconnecting walkable interior for `HEAVY`/`RELAY` (nor disconnecting core corridors for `SCOUT`).

- [ ] **Step 3: Run failing tests**

Run: `pytest tests/test_procthor_maps.py -v`  
Expected: FAIL (`ModuleNotFoundError: maps.procthor_adapter`).

- [ ] **Step 4: Implement `maps/procthor_adapter.py` & build fast `.npz` cache**

Rasterize room polygons (`floorPolygon`), exterior/interior wall segments (`walls`), doorway openings (`doors[*].holePolygon` / `assetPosition`), and blocking furniture bounding boxes (`objects`) into crisp `500×500` (4–6 room `train`/`small`) and `800×800` (`>= 7` room large complex) grids; widen doorway openings morphologically so shortest path passability is `>= 20 px`; attach deterministic `rf_shield_grid` around utility/concrete interior walls and `hazard_grid` (`debris_slow` & `heavy_only` on selected peripheral doors without cutting main backbone BFS connectivity!). Pre-build cached index pools (`>= 100` `train` houses, `>= 24` `val`/`test` evaluation houses).

- [ ] **Step 5: Run tests & commit**

Run: `pytest tests/test_procthor_maps.py -v`  
Expected: PASS.
```bash
git add scripts/download_procthor.py maps/procthor_adapter.py tests/test_procthor_maps.py .gitignore
git commit -m "feat: add ProcTHOR-10K ingestion and multi-layer semantic/RF/hazard rasterizer"
```

---

### Task 3: Decentralized Semantic Communities & 11-Dim Gated Local Graph

**Files:**
- Modify: `env/topo_community.py`
- Modify: `env/graph_generator.py`
- Modify: `tests/test_r2_fast_rl.py`
- Modify: `tests/test_procthor_core.py`

**Interfaces:**
- Consumes: `ProcTHORBuilding` local scanned slices (`local_room_grid`, `local_shield_grid`, `local_hazard_grid` masked strictly by `robot_belief != 127`)
- Produces:
  - `CommunityNode` semantic attrs (`dominant_room_type`, `exit_degree`, `mean_rf_shield`, `has_heavy_only`, `has_debris`, `corridor_open_frontiers`, `known_free_m2`) populated inside `TopoCommunityManager.update(..., local_room_grid=None, local_shield_grid=None, local_hazard_grid=None)`
  - `FSGraphGenerator.build_node_features(..., mode="EXPLORE", guidance_confidence=1.0, fast_behavior="BALANCED_SWEEP", local_room_grid=None, local_shield_grid=None, local_hazard_grid=None, zone_priority_cids=None, robot_clearance="heavy") -> np.ndarray` returning `(N, 11)` floats
  - `FSGraphGenerator.build_graph_observation_tensors(..., robot_clearance="heavy", local_hazard_grid=None)` applying `heavy_only` edge mask for `"light"` clearance safely.

- [ ] **Step 1: Write failing unit tests (`test_procthor_core.py` & `test_r2_fast_rl.py`)**

Test: (a) `NODE_INPUT_DIM == 11` shapes & value bounds (`zone_priority_j in [-1, 1]`, `fast_behavior_flag in {-1, 0, +1}`, `rf_risk_j in [0, 1]`); (b) **strict `s_j = 0.0` in `EXPLORE`** even with large `delta_m >= delta_m_min`, and `s_j > 0` only when `mode in ("RENDEZVOUS", "CLOSURE_RDV")`; (c) `gamma_eff` linearly/exponentially scales `b_j` (`cols[4]`); (d) `"light"` (`SCOUT`) clearance masks `heavy_only` neighbor edges while guaranteeing `edge_padding_mask` NEVER becomes all-1 when alternate backtrack edges exist (Review Focus #1); (e) mutating unscanned `room_type_grid` / `hazard_grid` leaves `TopoCommunityManager` & `FSGraphGenerator` output bit-identical.

- [ ] **Step 2: Run tests to verify fail**

Run: `pytest tests/test_r2_fast_rl.py tests/test_procthor_core.py -v`  
Expected: FAIL on 11-dim shape / `s_j` EXPLORE gating / missing kwargs.

- [ ] **Step 3: Implement `env/topo_community.py` & `env/graph_generator.py` updates**

Implement strict belief-masked semantic summarization on `CommunityNode` (`corridor_open_frontiers` checks frontiers adjacent to `CORRIDOR`/`LIVING_HALL`), 11-dim feature construction in `FSGraphGenerator`, strict `s_j = 0` during `EXPLORE`, `gamma_t` confidence weighting on `b_j`, and safe `heavy_only` neighbor masking (`if all edges blocked by heavy_only, retain safest lowest-distance visited/valid edge`). Update `tests/test_r2_fast_rl.py` assertions for 11-dim (`s_j = 0` in `EXPLORE`, `s_j > 0` in `RENDEZVOUS`).

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_r2_fast_rl.py tests/test_procthor_core.py tests/test_r1_comm_topo.py -v`  
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add env/topo_community.py env/graph_generator.py tests/test_r2_fast_rl.py tests/test_procthor_core.py
git commit -m "feat: add 11-dim behavior/confidence local graph, strict s_j gating, and semantic communities"
```

---

### Task 4: Zero-Crutch Autonomous `LLMSlowPlanner`, `ReflectionManager` v2, & `HeuristicSlowPlanner` Upgrade

**Files:**
- Modify: `planner/llm_slow_planner.py`
- Modify: `planner/reflection_manager.py`
- Modify: `planner/mock_slow_planner.py`
- Modify: `tests/test_r3_llm_reflection.py`
- Modify: `tests/test_m2a_maps_model_planner.py`

**Interfaces:**
- Produces:
  - `planner.llm_slow_planner.SlowPlanSchema` v2 (`unseen_branch_forecast`, `predicted_teammate_cleared`, `divergence_diagnosis`, `mode` in `{"EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"}`, `fast_behavior` in `{"BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"}`, `guidance_confidence` in `[0.2, 1.0]`, `target_sequence`, `rendezvous_hub`, `switch_to_rdv_after_first_comm`, `reason_summary`)
  - `LLMSlowPlanner.build_messages(...)` without `rdv_signal` / `rdv_hub_hint` / `Directive:` (strict non-GT fields in `[700, 1200]` tokens)
  - `LLMSlowPlanner.validate_and_repair_plan(..., robot_clearance="heavy", allow_closure_rdv=True)` repairing ONLY invalid/disconnected/inaccessible `cid`s — never overriding LLM `mode` choices (`allow_rendezvous=False` or `is_ideal_comm=True` excepted)
  - `ReflectionManager.update_step(..., blockage_discovered=False, rf_blackout_entry=False, local_frontiers_cleared=False, has_unsynced_peers=False)` & `evaluate_event_b(..., missed_rdv_peer=None, teammate_speed_bias_out=...)`
  - `HeuristicSlowPlanner` (pure non-LLM geometric + 32-bit packet + `heavy_only` safety + geometric bilateral RDV + `CLOSURE_RDV`) & `MockSlowPlanner` (deterministic `ProcTHOR` curriculum generating `BACKBONE_FAST` / `THOROUGH_CLOSURE` / `CLOSURE_RDV` plans in `< 5 ms`, zero LLM).

- [ ] **Step 1: Write failing tests in `tests/test_r3_llm_reflection.py` & `tests/test_m2a_maps_model_planner.py`**

Assert: (a) prompt built by `LLMSlowPlanner.build_messages` contains ZERO `Directive:` / `rdv_signal` / `rdv_hub_hint` substrings and stays strictly within `[700, 1200]` tokens on initial/mid/large semantic community graphs (live DeepSeek + local estimate); (b) live DeepSeek outputs valid `SlowPlanSchema` v2 with `used_fallback == False`, respects `SCOUT` clearance safety vs `heavy_only` rooms, and sets `CLOSURE_RDV` autonomously when fed `local_frontier_cnt == 0` + un-synced teammates; (c) `ReflectionManager` triggers `Event A` on blockage / RF blackout / frontier exhaustion closure (`local_frontiers_cleared=True, has_unsynced_peers=True`) and `Event B` on `missed_rdv_timeout` + updates per-teammate delay factor; (d) `HeuristicSlowPlanner` & `MockSlowPlanner` satisfy zero-LLM imports (`ast` guard) and `< 5 ms` TSP planning.

- [ ] **Step 2: Run failing tests**

Run: `pytest tests/test_m2a_maps_model_planner.py tests/test_r3_llm_reflection.py -v`  
Expected: FAIL (`ValidationError` / missing schema fields / `Directive:` check).

- [ ] **Step 3: Implement `LLMSlowPlanner`, `ReflectionManager`, and `HeuristicSlowPlanner` / `MockSlowPlanner` upgrades**

Cleanly replace `_SYSTEM_PROMPT` & `build_messages` to supply `mission`, non-GT `self_state` (`known_free_m2`, `local_frontier_cnt`, `stale_peers_count`), `semantic_communities`, `teammate_beliefs`, and `divergence_log`; remove `rdv_signal`/`Directive` completely; add capability safety repair + behavior-aware A*/OR-Tools macro path expansion. Implement Event A closure & Event B `missed_rdv_timeout` + empirical speed bias in `ReflectionManager`. Update `HeuristicSlowPlanner` (zero NLP, strict non-GT geometric packet + RDV/closure) and `MockSlowPlanner` curriculum for RL training.

- [ ] **Step 4: Run tests against live DeepSeek API & local unit tests**

Run: `pytest tests/test_m2a_maps_model_planner.py tests/test_r3_llm_reflection.py -v` (with `VLLM_BASE_URL=https://api.deepseek.com/v1`, `VLLM_MODEL_NAME=deepseek-chat`, `DEEPSEEK_API_KEY` from env)  
Expected: ALL PASS (`fallback == 0`, tokens in `[700, 1200]`).

- [ ] **Step 5: Commit**

```bash
git add planner/llm_slow_planner.py planner/reflection_manager.py planner/mock_slow_planner.py tests/test_r3_llm_reflection.py tests/test_m2a_maps_model_planner.py
git commit -m "feat: remove Directive crutches, add SlowPlanSchema v2 autonomous planner, Event A/B diagnosis, and fair HeuristicSlowPlanner"
```

---

### Task 5: `AttentionPolicyNet` `8->11` Lifting, `FastSlowEnv` Closure & Physics Integration, & `RewardShaper`

**Files:**
- Modify: `model/attention_net.py`
- Modify: `env/fs_env.py`
- Modify: `train_and_eval/reward_shaper.py`
- Modify: `tests/test_challenger_probes.py`
- Modify: `tests/test_r2_fast_rl.py`
- Modify: `tests/test_procthor_core.py`

**Interfaces:**
- Consumes: `ProcTHORBuilding`, `CommChannel` (32-bit + wall RF + relay + surprise), `TopoCommunityManager` (semantic), `FSGraphGenerator` (11-dim + gated `s_j`), `SlowPlan` (extended with `fast_behavior`, `guidance_confidence`, `unseen_branch_forecast`, `divergence_diagnosis`)
- Produces:
  - `AttentionPolicyNet(node_input_dim=11)` / `AttentionQNet(node_input_dim=11)` + `warm_start_from_ir2_checkpoint(..., src_dim=6|8 -> 11)`
  - `FastSlowEnv(..., building: Optional[ProcTHORBuilding] = None, team_roles: Optional[Sequence[str]] = None, mission_directive: Optional[ScenarioDirective] = None, enable_surprise_comm: bool = True)` enforcing localized semantic/hazard/shielding scan, role speed/`heavy_only` step constraints, zero `adopt_plan` mode overrides, `CLOSURE_RDV` multi-peer closure continuity (Review Focus #3), and evaluator-only `min(all_explored_rate) >= done_explored_thresh`.
  - `RewardShaper.compute_step_reward(..., fast_behavior="BALANCED_SWEEP", entered_heavy_hazard=False, zone_priority_gain=0.0)`

- [ ] **Step 1: Write/update tests (`test_procthor_core.py`, `test_challenger_probes.py`, `test_r2_fast_rl.py`)**

Add tests verifying: (a) `warm_start_from_ir2_checkpoint` preserves exact step-0 logits when lifting both 6-dim `stage2/checkpoint.pth` and 8-dim `model/fast_slow/checkpoint.pth` -> 11-dim (zeroing new weights cleanly); (b) `FastSlowEnv` on a `ProcTHORBuilding` preserves bit-identical observations/communities/prompts under unobserved `ground_truth` & unobserved `room_type`/`hazard` mutations (`test_probe1` strengthened!); (c) `s_j == 0` strictly across `EXPLORE` steps in live env observations; (d) `CLOSURE_RDV` does NOT exit to `EXPLORE` after syncing with only 1 of 4 teammates when `len(frontiers) == 0`, rotating hubs after 20-step miss (Review Focus #3); (e) `FastSlowEnv.done` stays `False` when `explored_rate >= 0.96` (`team_union`) if `min(all_explored_rate) < 0.95`, and flips `True` only once all merged beliefs reach `>= 0.95`.

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_procthor_core.py tests/test_challenger_probes.py tests/test_r2_fast_rl.py -v`  
Expected: FAIL on 11-dim warm-start / union-vs-min closure / mode override removals.

- [ ] **Step 3: Implement `model/attention_net.py`, `env/fs_env.py`, and `train_and_eval/reward_shaper.py` + sync tests**

- In `model/attention_net.py`: default `node_input_dim: int = NODE_INPUT_DIM`, generalize `_transfer_ir2_backbone` for both 6-dim IR2 (`cols 0..5`) and 8-dim FS (`cols 0..7`) into 11-dim nets.
- In `env/fs_env.py`: accept `ProcTHORBuilding` (or existing paths/`ground_truth_array` for regression tests!), maintain strictly decentralized per-robot discovered overlays (`known_room_grid[i]`, `known_shield_grid[i]`, `known_hazard_grid[i]` updated solely on own lidar scan + High-BW merges), apply role `speed_mult` + `debris_slow` stepping, wire 32-bit packets + through-wall RF + `RELAY` 1-hop forwarding + surprise gating, remove `adopt_plan` mode overrides, implement `CLOSURE_RDV` multi-peer closure & missed-RDV `Event B` hook, and terminate strictly on `min(self.all_explored_rate) >= self.done_explored_thresh`.
- In `train_and_eval/reward_shaper.py`: add `BACKBONE_FAST` / `THOROUGH_CLOSURE` reward shaping terms and `heavy_only` avoidance penalty (still privileged training-only!).
- Update `tests/test_challenger_probes.py` (`test_probe6` updated cleanly for LLM mode autonomy + `CLOSURE_RDV` invariants instead of obsolete 50-step suppression) & `tests/test_r2_fast_rl.py`.

- [ ] **Step 4: Run entire non-eval CPU test suite**

Run: `pytest tests/test_r1_comm_topo.py tests/test_m2a_maps_model_planner.py tests/test_r2_fast_rl.py tests/test_procthor_maps.py tests/test_procthor_core.py -v`  
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add model/attention_net.py env/fs_env.py train_and_eval/reward_shaper.py tests/test_challenger_probes.py tests/test_r2_fast_rl.py tests/test_procthor_core.py
git commit -m "feat: integrate ProcTHOR layers, 11-dim warm-start, strict closure check_done, and behavior-conditioned RL env"
```

---

### Task 6: Zero-LLM Fast-RL Ray Retraining on `ProcTHOR-10K` (`100.86.170.115`)

**Files:**
- Modify: `train_and_eval/train_fast_rl.py`
- Modify: `tests/test_r2_fast_rl.py`

**Interfaces:**
- Consumes: `model/fast_slow/checkpoint.pth` (8-dim warm-start base), `load_procthor_pool("train")`
- Produces: Converged 11-dim checkpoint `model/fast_slow_v2/checkpoint.pth` + `model/fast_slow_v2/checkpoint_best.pth` + `results_v2/rl_training_log.csv` (with ZERO LLM calls logged).

- [ ] **Step 1: Add failing test verifying `--warm-start-fs` / ProcTHOR curriculum config & zero-LLM RL smoke**

Check `test_zero_llm_calls_in_rl_training_loop` passes with 11-dim `AttentionPolicyNet` on a `ProcTHORBuilding` training step (`BACKBONE_FAST` / `RENDEZVOUS` / `CLOSURE_RDV` rollouts, zero `planner.llm_slow_planner` imports in `train_fast_rl.py`).

- [ ] **Step 2: Run test to verify failure if options missing**

Run: `pytest tests/test_r2_fast_rl.py::test_zero_llm_calls_in_rl_training_loop -v`

- [ ] **Step 3: Upgrade `train_and_eval/train_fast_rl.py` & execute Ray training on H100 server (`conda` env `ex`)**

- Add `--dataset procthor`, `--warm-start-fs model/fast_slow/checkpoint.pth`, mixed team roles + behavior curriculum (`BACKBONE_FAST`, `BALANCED_SWEEP`, `THOROUGH_CLOSURE`, `RENDEZVOUS`, `CLOSURE_RDV`) + strict per-robot completion rewards.
- Sync updated repo to `100.86.170.115`, run Stage-A (critic/decoder head warmup on 11-dim, ~150 eps) + Stage-B full fine-tuning (`>= 1500` episodes on multi-room `ProcTHOR-10K` `train` houses using CPU Ray workers + GPU H100 learner) -> save to `model/fast_slow_v2/checkpoint_best.pth` and `results_v2/rl_training_log.csv`. Verify rolling coverage & distance trend cleanly without degradation.

- [ ] **Step 4: Run `test_r2_fast_rl.py` against new checkpoint + commit**

Run: `pytest tests/test_r2_fast_rl.py -v`  
Expected: PASS (11-dim checkpoint loads & passes `test_directed_long_range_guidance_corridor_decoy` cleanly).
```bash
git add train_and_eval/train_fast_rl.py tests/test_r2_fast_rl.py
git commit -m "feat: retrain 11-dim fast-RL policy on ProcTHOR-10K with gated s_j and behavioral modes"
```

---

### Task 7: Physics-Matched 5-Group ProcTHOR Benchmark, Visualization, Full Verification & GitHub Sync

**Files:**
- Modify: `train_and_eval/eval_comm_stress.py`
- Modify: `train_and_eval/visualize_results.py`
- Modify: `tests/test_challenger_probes.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `load_procthor_pool("val")` + `load_procthor_pool("test")`, `model/fast_slow_v2/checkpoint.pth`, `model/stage2/checkpoint.pth`, live DeepSeek endpoint (`https://api.deepseek.com/v1`, `deepseek-chat`)
- Produces:
  - `results_v2/eval_episodes.csv` (`120` real episodes = `5` configs × `4` regimes × `6` seeds, zero fallbacks in `Ours`)
  - `results_v2/eval_summary.csv` & `results_v2/eval_summary.json` (with `all_merged_success_rate`, `min_ind_explored_rate`, `team_union_explored_rate`, `mission_compliance_rate`, `max_travel_dist`, `steps_to_full_merge`, `overlap_ratio`, `bits_per_step`, `llm_calls`)
  - `results_v2/fig1_rl_convergence.png`, `fig2_comm_degradation.png`, `fig3_ablation_metrics.png`, `fig4_trajectories.png` (300 DPI, inspected visually)

- [ ] **Step 1: Implement `eval_comm_stress.py` & `visualize_results.py` upgrades and run a 2-seed dry audit**

- Upgrade `_IR2StressEnv` to share identical ProcTHOR occupancy boundary, `heavy_only` edge masking, role `speed_mult`/`debris_slow`, through-wall RF shim, and strict `min(all_explored_rate) >= 0.95` termination.
- Configure the exact 5 groups (`IR2`, `Heuristic-FS`, `Passive-Sync`, `w/o Forecast & Mode-Mod`, `Ours`) across 6 held-out multi-room ProcTHOR houses paired cleanly with Directives A/B/C and heterogeneous teams.
- Dry-run 1 seed across all configs & regimes on `100.86.170.115` to verify `0` fallbacks, valid JSON, token budget `[700, 1200]`, non-trivial `CLOSURE_RDV` firing, and honest `min_ind_explored_rate` closure before the full 120-episode run.

- [ ] **Step 2: Execute full 120-episode DeepSeek evaluation + regenerate 4 300-DPI figures on `100.86.170.115`**

Run `--seeds 6 --workers-fast 4 --workers-llm 3 --vllm-url https://api.deepseek.com/v1 --vllm-model deepseek-chat --no-guided-json --output-dir results_v2`, then run `visualize_results.py --results-dir results_v2 --figs 1 2 3 4`. (Also clean `--output-dir` / update `test_probe3` & `test_probe5` in `tests/test_challenger_probes.py` to audit `results_v2` / `5 configs` invariants deterministically to `< 1e-9`.)

- [ ] **Step 3: Run complete verification test suite (`pytest -v tests/`)**

Run on `100.86.170.115`: `VLLM_BASE_URL=https://api.deepseek.com/v1 VLLM_MODEL_NAME=deepseek-chat pytest -v tests/`  
Expected: **100% PASS** (0 failed, 0 skipped, 0 API keys in files).

- [ ] **Step 4: Sync artifacts to local Windows, visually inspect all 4 PNG figures, update `README.md`, commit & push `origin main`**

Pull `results_v2/`, `model/fast_slow_v2/`, and updated logs via SFTP to `e:\method\Bandlimit_fast_slow`, visually inspect all 4 PNGs via `read_file`, update `README.md` with exact tables + honest findings, verify zero leaked keys (`sk-`), commit cleanly on remote and local, and `git push origin main`.

---

## Self-Review Check (Completed Inline)

- **Spec coverage:** Every section (`§3.1` ProcTHOR adapter -> Task 2, `§3.2` heterogeneous roles & directives -> Tasks 1/3/5/7, `§3.3` wall-RF + 32-bit non-GT packet + `RELAY` 1-hop + surprise -> Task 1, `§3.4` 11-dim gated `s_j` + confidence $\gamma_t$ + Ray retraining -> Tasks 3/5/6, `§3.5` schema v2 zero-crutch LLM + Event A/B -> Task 4, `§3.6` strict per-robot `check_done()` + fair 5-group benchmark -> Tasks 5/7) maps to concrete tasks with verification gates.
- **Consistency check:** `HOLD_RELAY` completely absent; 3 moving modes `EXPLORE / RENDEZVOUS / CLOSURE_RDV`, `known_free_lvl` zero-GT quantization, and `NODE_INPUT_DIM = 11` match identically across Tasks 1–7.
- **Review Focus coverage:** All 5 failure modes (`SCOUT` masking deadlock, `RELAY` 2-hop ping-pong, `CLOSURE_RDV` 1-pair premature exit, ProcTHOR doorway pinch, surprise blackout staleness) are pinned directly into their owning tasks' tests.
