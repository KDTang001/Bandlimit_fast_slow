# Decentralized Host Frontier-Closure & 32-Bit Recall Protocol Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `IR2`'s unrealistic all-robot `>= 99%` oracle termination across `Bandlimit_fast_slow` with a strictly zero-GT decentralized `heavy`-host frontier-closure confirmation + 32-bit `RECALL`/`ACK` broadcast protocol (`方案 1 + 做法 A`), retrain the 11D Fast-RL policy cleanly after deleting old checkpoints/results, and run a full `840 + 120` ProcTHOR-10K benchmark comparing native `IR2`'s exploration model under the identical stopping harness.

**Architecture:** `CommChannel` reuses unused 3-bit `anomaly_flag` values `6` (`ANOMALY_MISSION_COMPLETE_RECALL`) and `7` (`ANOMALY_RECALL_ACK`) inside the existing 32-bit packet with heartbeat-throttling bypass and 1-hop `RELAY` forwarding. `extract_valid_frontiers` filters corner ray-aliasing noise on each robot's own merged belief while preserving open doorways (`unknown` pocket depth check) and keeping raw `self.frontiers` for graph utilities. Any `heavy`-clearance robot confirming `valid_frontiers == 0` x2 steps enters `host_confirmed`, broadcasts `6`, and cruises toward un-ACKed teammates if beyond narrowband range; peers receiving `6` stand down (`7`) immediately, ending episodes cleanly once all robots stop without reading `ground_truth`. `model/fast_slow_v2` is warm-started from `IR2` (`model/stage2/checkpoint.pth`) and retrained via Ray SAC over 1,700 ProcTHOR episodes, then evaluated across 7 configs × 4 regimes × 30 houses (`+ IR2 Native Full-Team` reference).

**Tech Stack:** Python 3.11 (`conda` env `ex`), PyTorch, Ray, NetworkX/`igraph`/`leidenalg`, OR-Tools, Pydantic v2, OpenAI-compatible local `vLLM` (`Qwen/Qwen2.5-7B-Instruct-AWQ`, `guided_json`), `ProcTHOR-10K`, Matplotlib, Paramiko SSH/SFTP, Pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-decentralized-closure-recall-design.md`

---

## Global Constraints

- **Zero god's-eye leakage (`test_probe1` invariant)**: Robot observations, `TopoCommunityManager`, `FSGraphGenerator`, `extract_valid_frontiers`, `LLMSlowPlanner`, `HeuristicSlowPlanner`, `ReflectionManager`, `host_confirmed`, `recall_received`, `peer_recall_confirmed`, and `_check_decentralized_done()` MUST NEVER read `ground_truth`, `explored_rate`, `all_explored_rate`, `total_gt_free`, or uncommunicated peer positions.
- **Zero-GT termination + Truth-audited evaluation**: `FastSlowEnv.done` MUST trigger strictly via `_check_decentralized_done()` (`any(host_confirmed) and all(host_confirmed[k] or recall_received[k])`) or `step_count >= max_steps` (except when `collect_experience` training relies on privileged `host_explored_rate >= 0.99` reward gating). Evaluation scripts MUST audit actual GT `host_explored_rate >= 0.99` and `team_union_explored_rate >= 0.99` cleanly and count `< 0.99` decentralized stops as `premature_closure` (`host_99_success=False`).
- **Strictly 32-bit packets**: Preserve 24-bit `encode_packet`/`decode_packet` and 32-bit `encode_semantic_packet`/`decode_semantic_packet` (`MODE_EXPLORE=0`, `MODE_RENDEZVOUS=1`, `MODE_CLOSURE_RDV=2`); encode recall strictly via `ANOMALY_MISSION_COMPLETE_RECALL=6` and `ANOMALY_RECALL_ACK=7`.
- **Light `SCOUT` cannot confirm global closure**: Only `clearance == "heavy"` (`RELAY` or `HEAVY`) may latch `host_confirmed`.
- **Zero Python LLM mode overrides**: Never override LLM `mode` outputs outside `ideal` exclusion and physical clearance/reachability repair (`test_probe6`).
- **Clean state separation**: `Passive-Sync` keeps `allow_rendezvous=False, allow_closure_rdv=False` while sharing the decentralized stopping protocol; `Fixed-30 LLM` keeps Event A & Event B disabled; `ideal` excludes `RENDEZVOUS` and `CLOSURE_RDV`.
- **Clean RL & data reset before final benchmark**: Delete old `model/fast_slow_v2/checkpoint*.pth` and `results_v2/*` (`eval_*`, `fig*`, `rl_training_log.csv`, `train_fast_rl_v2.log`) cleanly before retraining and running the 840+120 evaluation. Never commit secrets/API keys.

## Review Focus

1. **Light `SCOUT` trapped by `HAZARD_HEAVY_ONLY` barrier**: A `SCOUT` can clear all light-accessible rooms while unexplored rooms remain behind a `heavy_only` doorway; `SCOUT` MUST NEVER trigger `host_confirmed`, and host closure MUST only occur when a `heavy`-clearance robot's own merged map has `len(valid_frontiers) == 0` for `2` consecutive steps. (Pinned in Task 3 test.)
2. **`range_8m_blackout30` `160 px` RF cutoff isolation (`5.0 * 32 = 160 px`)**: A confirming host beyond `5.0 * high_bw_range_px` from an isolated teammate MUST actively sweep toward un-ACKed teammates' last-known narrowband coordinates/hubs (`peer_recall_confirmed[i][k] == False`), AND `CommChannel` MUST bypass `surprise_heartbeat_steps` throttling for `anomaly_flag >= 6` with 1-hop `RELAY` forwarding of `6` and `7`. (Pinned in Task 1 & Task 3 tests.)
3. **True 5-block (`20 px`) doorway vs 1–5 block wall-grazing sliver**: `extract_valid_frontiers` MUST preserve `~5`-block doorways opening into contiguous `unknown (127)` room pockets (`>= min_unk_pocket_blocks` reaching `>= 2` blocks from walls) while pruning corner aliasing slivers. (Pinned in Task 2 test calibrated on `ProcTHOR` `train`.)
4. **Premature closure gaming & `stand_down` wait distortion in SAC RL**: Training reward MUST gate terminal `+40` bonus & `term_done=1` on privileged GT `host_explored_rate >= 0.99` (with premature closure penalty `-10.0` at `< 0.99`) AND exclude forced `stand_down` wait transitions (`d_step == 0`) from SAC replay tuples. (Pinned in Task 5 test.)
5. **Apples-to-apples `IR2` model baseline**: `run_ir2_episode` keeps native `PolicyNet(6, 128)` (`model/stage2/checkpoint.pth`) unchanged and runs separately in BOTH `IR2` (`Same Recall Stop` sharing identical zero-GT frontier closure + 32-bit `RECALL` stopping shell) and `IR2 (Native Full-Team)` (`min_ind >= 0.99` reference). (Pinned in Task 6 test.)

---

## File Structure

| File | Responsibility | Action |
| --- | --- | --- |
| `env/comm_channel.py` | Add `ANOMALY_MISSION_COMPLETE_RECALL=6`, `ANOMALY_RECALL_ACK=7`, bypass surprise throttling on `>=6`, allow 1-hop `RELAY` forwarding on `6` & `7` | Modify |
| `env/topo_community.py` | Expose `extract_valid_frontiers` (or shared helper import) and `valid_frontier_count` on `CommunityNode` | Modify |
| `env/fs_env.py` | `extract_valid_frontiers`, `host_confirmed`/`recall_received`/`peer_recall_confirmed` state machine, active host recall sweep, `RENDEZVOUS` zero-delta ping-pong guard, zero-GT `_check_decentralized_done()`, `stand_down` LLM skip & RL buffer masking, truth-audited metrics | Modify |
| `planner/llm_slow_planner.py` | Add `valid_fr` & `stale_lag` to `self_state` / compact prompt (`[700, 1200]` tok) cleanly so `CLOSURE_RDV` triggers reliably | Modify |
| `planner/mock_slow_planner.py` | Update `HeuristicSlowPlanner` & `MockSlowPlanner` to use `valid_fr` & `stale_lag` for `CLOSURE_RDV` and recall-hold awareness | Modify |
| `train_and_eval/reward_shaper.py` | Add `THOROUGH_CLOSURE` residual-frontier shaping alignment & premature-closure penalty helper for RL training | Modify |
| `train_and_eval/train_fast_rl.py` | Retrain `model/fast_slow_v2` at `done_explored_thresh=0.99` with GT-gated terminal bonus and updated `best_eval_score` | Modify |
| `train_and_eval/eval_comm_stress.py` | Dual `IR2` evaluation (`Same Recall Stop` & `Native Full-Team`), updated CSV/JSON schema (`host_99_success`, `premature_closure`, `steps_to_host_closure`, `recall_propagation_steps`, etc.), 7-config summary & aggregation | Modify |
| `train_and_eval/visualize_results.py` | Render 300-DPI Figs 1–4 updated for Host-Closure 99% & Recall metrics | Modify |
| `tests/test_procthor_core.py`, `tests/test_r2_fast_rl.py`, `tests/test_m2a_maps_model_planner.py`, `tests/test_r3_llm_reflection.py`, `tests/test_challenger_probes.py` | TDD unit & adversarial integration tests covering all new protocol invariants | Modify |

---

### Task 1: 32-Bit Recall Codes, Surprise-Gate Bypass, and 1-Hop `RELAY` Forwarding

**Files:**
- Modify: `env/comm_channel.py:25-32`, `env/comm_channel.py:920-930`, `env/comm_channel.py:1005-1065`
- Test: `tests/test_procthor_core.py`

**Interfaces:**
- Produces: `ANOMALY_MISSION_COMPLETE_RECALL: int = 6`, `ANOMALY_RECALL_ACK: int = 7` in `env/comm_channel.py`; `CommChannel.step_communicate` continues returning the exact existing `CommStepResult` contract while guaranteeing `should_tx_nb[k] == True` whenever `anomaly_flag >= 6` (with matching 1-hop `RELAY` forwarding).

- [ ] **Step 1: Write failing tests in `tests/test_procthor_core.py`**
  - Add `test_recall_32bit_codes_surprise_bypass_and_relay_forwarding`:
    - Verify `encode_semantic_packet(..., anomaly_flag=ANOMALY_MISSION_COMPLETE_RECALL, ...)` and `ANOMALY_RECALL_ACK` roundtrip within 4 bytes (`32` bits).
    - Run `CommChannel(regime="range_12m_drop50", enable_surprise_gate=True, surprise_heartbeat_steps=8)` with `p0` emitting `ANOMALY_MISSION_COMPLETE_RECALL` across 3 consecutive steps while an adjacent peer `1` receives on step 0 and an out-of-heartbeat peer `2` comes online on step 2 (not `>= 8` steps!): assert `res2.received_packets[2][0]["anomaly_flag"] == ANOMALY_MISSION_COMPLETE_RECALL` and `should_tx` was NOT suppressed on steps 1–2.
    - Verify 1-hop `RELAY` (`robot_roles=["HEAVY", "RELAY", "HEAVY"]`) forwards both `ANOMALY_MISSION_COMPLETE_RECALL (6)` and `ANOMALY_RECALL_ACK (7)` to an `OFFLINE` 2-hop peer with `hop_delay == 1`.

- [ ] **Step 2: Run test on remote `ex` env to verify it fails**
  - Run: `remote_sync_pytest.py ... -k test_recall_32bit_codes_surprise_bypass_and_relay_forwarding`
  - Expected: FAIL (`ImportError: cannot import name 'ANOMALY_MISSION_COMPLETE_RECALL'`).

- [ ] **Step 3: Implement `ANOMALY_MISSION_COMPLETE_RECALL` & `ANOMALY_RECALL_ACK` support in `env/comm_channel.py`**
  - Define `ANOMALY_MISSION_COMPLETE_RECALL: int = 6` and `ANOMALY_RECALL_ACK: int = 7`.
  - Update `_compute_surprise_tx_flags`: set `flags[k] = True` immediately whenever `int(pkt.get("anomaly_flag", 0)) >= 6`.
  - Verify `_deliver_direct_and_relay` forwards any `packet` where `should_tx_nb[k]` is True (including `6` & `7`) cleanly through `RELAY` 1-hop without duplicate cycles.

- [ ] **Step 4: Run test & existing `test_procthor_core.py` subset to verify pass**
  - Expected: PASS (`test_surprise_gating_suppression_anomaly_flush_and_blackout_recovery` & new test pass cleanly).

- [ ] **Step 5: Commit Task 1**
  - `git commit -m "feat(comm): add 32-bit recall anomaly codes and surprise-gate bypass"`

---

### Task 2: Zero-GT Calibrated `extract_valid_frontiers` & Community `valid_frontier_count`

**Files:**
- Modify: `env/topo_community.py` (add `extract_valid_frontiers` helper + optional `valid_frontier_count: int = 0` on `CommunityNode`)
- Test: `tests/test_procthor_core.py`

**Interfaces:**
- Consumes: `_extract_frontiers` from `env/topo_community.py`, `_find_frontiers_downsampled` pattern (`4×4` `block_reduce` with `np.min`).
- Produces:
  - `extract_valid_frontiers(robot_belief: np.ndarray, resolution: int = 4, min_cluster_cells: int = 6, min_unk_pocket_blocks: int = 12, min_wall_clearance_blocks: int = 2) -> Tuple[np.ndarray, int, List[int]]` returning `(valid_frontier_xy, num_clusters, cluster_sizes)`.
  - `CommunityNode.valid_frontier_count: int` populated during `TopoCommunityManager.update(...)` cleanly (keeping `CommunityNode.frontier_count` raw when `valid_frontiers` is not passed, or defaulting `valid_frontier_count` from `extract_valid_frontiers(robot_belief)`).

- [ ] **Step 1: Calibrate `extract_valid_frontiers` empirically on `ProcTHOR` `train` split & write failing tests**
  - Check on 6+ `ProcTHOR` `train` houses (`train_00001..train_00025` belief states at `0.95`, `0.985`, `0.992+`): verify `(min_cluster_cells, min_unk_pocket_blocks, min_wall_clearance_blocks)` rejects `1–5` block wall/furniture ray slivers at `>= 0.992` while preserving genuine `20 px` (`5`-block) doorways leading into `>= 12`-block open unknown pockets.
  - Add `test_extract_valid_frontiers_preserves_doorways_filters_slivers_and_zero_gt` in `tests/test_procthor_core.py`:
    - Synthetic `400×400` closed-room house with a `3`-block wall ray sliver -> returns `(0, 0, [])`.
    - Synthetic `400×400` two-room house with a `20 px` (`5`-block) doorway opening into an unexplored `160×160` room -> preserves the doorway frontier cluster (`len(valid_fr) >= 4`).
    - Verify `extract_valid_frontiers` accepts ONLY `robot_belief` (no `ground_truth` argument) and `CommunityNode.valid_frontier_count` is populated on `TopoCommunityManager.update()`.

- [ ] **Step 2: Run test to verify failure**
  - Expected: FAIL (`cannot import name 'extract_valid_frontiers'`).

- [ ] **Step 3: Implement `extract_valid_frontiers` & `CommunityNode.valid_frontier_count` in `env/topo_community.py`**
  - Downsample `robot_belief` via `block_reduce(..., (resolution, resolution), np.min)`.
  - Extract 8-connected components of downsampled frontiers (`(down == 127)` adjacent to `255`).
  - Keep cluster `C_k` iff `len(C_k) >= min_cluster_cells` OR bounded BFS into unknown `(down == 127)` blocks starting from `C_k` finds `>= min_unk_pocket_blocks` unknown cells with `>= 1` cell having Chebyshev distance `>= min_wall_clearance_blocks` from any `wall (1)` block.

- [ ] **Step 4: Run test & Task 1/2 regression tests to verify pass**
  - Expected: PASS cleanly.

- [ ] **Step 5: Commit Task 2**

---

### Task 3: Zero-GT Host Closure, Active Recall Sweep, Decentralized Termination, & Ping-Pong Guard in `FastSlowEnv`

**Files:**
- Modify: `env/fs_env.py`
- Test: `tests/test_procthor_core.py`, `tests/test_challenger_probes.py`

**Interfaces:**
- Consumes: `ANOMALY_MISSION_COMPLETE_RECALL`, `ANOMALY_RECALL_ACK` from `env/comm_channel.py`; `extract_valid_frontiers` from `env/topo_community.py`.
- Produces on `FastSlowEnv`:
  - `self.valid_frontiers: List[np.ndarray]`, `self.host_confirmed: List[bool]`, `self.recall_received: List[bool]`, `self.peer_recall_confirmed: List[List[bool]]`, `self.closure_confirm_streak: List[int]`, `self.recall_source_anchor: List[Optional[Tuple[float, float]]]`, `self.recall_host_id: Optional[int]`, `self.steps_to_host_closure: Optional[int]`, `self.recall_propagation_steps: int`.
  - `_check_decentralized_done() -> bool` (reads ZERO GT).
  - Updated `get_episode_metrics()` returning `decentralized_done`, `host_explored_rate`, `team_union_explored_rate`, `host_99_success`, `premature_closure`, `steps_to_host_closure`, `recall_propagation_steps`, alongside `mean_ind_explored_rate`, `min_ind_explored_rate`, `all_merged_success_rate`, etc.

- [ ] **Step 1: Write failing tests in `tests/test_procthor_core.py`**
  - Add `test_task3_host_closure_32bit_recall_termination_and_scout_safety`:
    - Verify light `SCOUT` with zero reachable light frontiers behind `HAZARD_HEAVY_ONLY` NEVER sets `host_confirmed`.
    - Verify `HEAVY`/`RELAY` confirming `len(valid_frontiers) == 0` for `2` consecutive steps sets `host_confirmed[i] == True`, emits `ANOMALY_MISSION_COMPLETE_RECALL (6)`, does NOT peek at GT (verify mutating hidden GT outside footprints preserves zero premature `host_confirmed`), actively plans a recall sweep toward un-ACKed `peer_recall_confirmed[i][k] == False` coordinates beyond `5.0 * high_bw_range_px`, stands down (`d_step == 0`) once all peers receive `6`, and terminates via `_check_decentralized_done()` strictly after all active robots hold `host_confirmed[k] or recall_received[k]`.
    - Verify a recalled peer sets `recall_received[k] = True`, skips slow LLM calls, holds stationary (`d_step == 0`), and emits `ANOMALY_RECALL_ACK (7)`.
  - Add `test_task3_rendezvous_ignores_zero_delta_already_synced_peer`: verify two already-synced teammates brushing within `HIGH_BW` (`delta_sum == 0`, `synced_new_peer == False`) while unsynced peers remain do NOT trigger premature `highbw_sync_complete` exit or rewind `last_replan_step`.
  - Update `test_probe6` & `test_task5_strict_per_robot_closure_check_done` in `tests/` where exact old `min_ind` termination assertions checked legacy behavior cleanly (add dedicated tests for both new `_check_decentralized_done()` and `host_99_success`).

- [ ] **Step 2: Run tests to verify failure**
  - Expected: FAIL (`AttributeError: 'FastSlowEnv' object has no attribute 'host_confirmed'`).

- [ ] **Step 3: Implement decentralized closure, host recall sweep, stand-down, replay masking, & ping-pong guard in `env/fs_env.py`**
  - Compute `self.valid_frontiers[i]` alongside raw `self.frontiers[i]` (so `FSGraphGenerator` keeps exact existing utility inputs).
  - Track `host_confirmed[i]`, `closure_confirm_streak[i]`, `recall_received[i]`, `peer_recall_confirmed[i][k]` (updated solely when receiving packets `6` or `7` from `k` over `CommChannel`).
  - Once `host_confirmed[i]` turns True:
    - Skip `LLMSlowPlanner` calls; compute `unacked = [k for k != i if not peer_recall_confirmed[i][k]]`.
    - If `unacked` is empty: set `stand_down[i] = True` (`d_step = 0` hold).
    - If `unacked` non-empty: update `i`'s `SlowPlan` deterministically to recall-sweep (`CLOSURE_RDV` hub/anchor projection onto `b_j` toward nearest un-ACKed teammate's last known `(wx, wy)` / central corridor hub, cycling un-ACKed peers every 15 steps) while broadcasting `ANOMALY_MISSION_COMPLETE_RECALL (6)` every step.
  - Once `recall_received[k]` turns True (on receiving `6`): immediately set `stand_down[k] = True` (`d_step = 0`), skip slow planner calls, emit `ANOMALY_RECALL_ACK (7)`.
  - In `run_episode` (`collect_experience=True`): omit transitions for any robot `i` while `stand_down[i]` was True before that step, and attach terminal transition (`term_done = 1.0`, GT-verified terminal reward in RL mode) cleanly to each robot's last active tuple.
  - Fix `RENDEZVOUS` zero-delta exit (`highbw_synced = synced_new_peer or (delta_sum > 0 and self.unsynced_cells[i] == 0) or (any_highbw and not self._get_unsynced_peers(i) and self.step_count > entered)`), and only rewind `last_replan_step` on meaningful sync/completion.
  - Set `self.done = bool(self._check_decentralized_done() or self.step_count >= self.max_steps)` in evaluation mode (`fast_rl_mode=False`); during `fast_rl_mode=True` training (`done_explored_thresh=0.99`), also allow early completion only when `_check_decentralized_done()` succeeds cleanly.

- [ ] **Step 4: Run Task 3 tests + existing `test_r1`, `test_m2a`, `test_procthor_core`, `test_probe1..6`**
  - Expected: PASS cleanly.

- [ ] **Step 5: Commit Task 3**

---

### Task 4: Slow Planners (`LLMSlowPlanner`, `HeuristicSlowPlanner`, `MockSlowPlanner`) Using `valid_fr` & `stale_lag`

**Files:**
- Modify: `env/fs_env.py` (`_build_slow_planner_inputs` passing `valid_fr`, `stale_lag`), `planner/llm_slow_planner.py`, `planner/mock_slow_planner.py`
- Test: `tests/test_r3_llm_reflection.py`, `tests/test_m2a_maps_model_planner.py`

**Interfaces:**
- Consumes: `valid_frontiers` & `valid_frontier_count` from Tasks 2–3; `stale_lag` (`max_{k in unsynced_peers} steps_since_high_bw(k)`).
- Produces:
  - `self_state["valid_fr"]` and `self_state["stale_lag"]` in compact prompt within `[700, 1200]` estimated tokens.
  - `HeuristicSlowPlanner` & `MockSlowPlanner` using `valid_fr` (`== 0` triggers `CLOSURE_RDV` cleanly when unsynced peers lag!) and `THOROUGH_CLOSURE` late-stage pocket cleanup.

- [ ] **Step 1: Write failing tests**
  - In `tests/test_m2a_maps_model_planner.py`: verify `HeuristicSlowPlanner` emits `CLOSURE_RDV` when `valid_fr == 0` even if raw noisy `frontier_count > 0`, and `MockSlowPlanner` supports residual `THOROUGH_CLOSURE` & `CLOSURE_RDV` transitions.
  - In `tests/test_r3_llm_reflection.py`: verify `LLMSlowPlanner` accepts `valid_fr` & `stale_lag`, stays strictly within `[700, 1200]` token budget across small and 25-node/5-peer graphs, and autonomously triggers `CLOSURE_RDV` when `valid_fr == 0` and `stale_p > 0` against live local `vLLM`.

- [ ] **Step 2: Run tests to verify failure**

- [ ] **Step 3: Update `env/fs_env.py`, `planner/llm_slow_planner.py`, `planner/mock_slow_planner.py`**
  - Add `"valid_fr"` and `"stale_lag"` to compact self_state in `LLMSlowPlanner._build_messages` and update `_SYSTEM_PROMPT` / `_ABLATED_SYSTEM_PROMPT` condition to use `valid_fr==0` cleanly.
  - Update `HeuristicSlowPlanner` & `MockSlowPlanner` `local_frontier_cnt` / `valid_fr` handling.

- [ ] **Step 4: Run `test_m2a_maps_model_planner.py` & `test_r3_llm_reflection.py` on `100.86.170.115` (with live `vLLM`)**
  - Expected: PASS all tests cleanly.

- [ ] **Step 5: Commit Task 4**

---

### Task 5: Reward Shaping & Retraining Trainer (`reward_shaper.py`, `train_fast_rl.py`)

**Files:**
- Modify: `train_and_eval/reward_shaper.py`, `train_and_eval/train_fast_rl.py`
- Test: `tests/test_r2_fast_rl.py`

**Interfaces:**
- Consumes: Task 3's `host_explored_rate`, `decentralized_done`, `premature_closure`, replay-masked rollout collection.
- Produces:
  - Privileged RL training reward: terminal bonus (`+40.0`) gated strictly on `host_explored_rate >= 0.99`; premature closure (`decentralized_done and host_explored_rate < 0.99`) receives `-10.0` penalty and does NOT receive `+40.0`.
  - Default `done_explored_thresh = 0.99`, updated `best_score = host_99_success_rate * 120.0 + union * 80.0 + reward * 0.1 - dist * 0.001 - premature * 50.0`, and CSV/log columns tracking `host_explored_rate` & `premature_closure`.

- [ ] **Step 1: Write failing test in `tests/test_r2_fast_rl.py`**
  - Verify `premature_closure` penalty vs `host_explored_rate >= 0.99` terminal reward gating and verify `train_fast_rl.py` defaults (`done_explored_thresh == 0.99`) + smoke 2-episode rollout produces clean masked SAC transitions without `stand_down` wait garbage.

- [ ] **Step 2: Run test to verify failure**

- [ ] **Step 3: Implement RL trainer & shaper updates cleanly**

- [ ] **Step 4: Run `tests/test_r2_fast_rl.py` on `100.86.170.115`**
  - Expected: PASS all `test_r2_fast_rl.py` tests cleanly.

- [ ] **Step 5: Commit Task 5**

---

### Task 6: Dual-Pass `IR2` Harness, Evaluation Metrics, Visualizations & Differential Probes

**Files:**
- Modify: `train_and_eval/eval_comm_stress.py`, `train_and_eval/visualize_results.py`, `tests/test_challenger_probes.py`

**Interfaces:**
- Consumes: Task 1–4 decentralized host closure + 32-bit `RECALL` protocol; dual `IR2` modes (`IR2` using `Same Recall Stop` and `IR2 (Native Full-Team)` reference).
- Produces:
  - `ALL_CONFIGS` (`"IR2 (Native)"`, `"IR2"`, `"Heuristic-FS"`, `"Fixed-30 LLM"`, `"Passive-Sync"`, `"w/o MI (Event A)"`, `"w/o Reflection (m)"`, `"Ours"` — or `8` configs: `IR2 (Native)` + `7` same-protocol configs × `4` regimes × `30` seeds = `960` episodes!).
  - Expanded `EPISODE_CSV_FIELDS`: `decentralized_done`, `host_explored_rate`, `team_union_explored_rate`, `host_99_success`, `premature_closure`, `steps_to_host_closure`, `recall_propagation_steps`, `steps_to_99_coverage`, `mean_ind_explored_rate`, `min_ind_explored_rate`, `merged_99_success`, `max_travel_dist`, `total_travel_dist`, `steps`, `target_overlap_rate_pct`, `total_comm_mb`, `bits_per_step`, `high_bw_sync_pair_steps`, `llm_calls`, `llm_success_calls`, `llm_fallback_calls`, `closure_rdv_events`, `rdv_switch_events`.
  - Updated `visualize_results.py` Figs 1–4 & `tests/test_challenger_probes.py` (`test_probe3`, `test_probe5`, `test_probe9`).

- [ ] **Step 1: Write/update tests in `tests/test_challenger_probes.py`**
  - Update `test_probe9` to assert `run_ir2_episode` supports BOTH `ir2_stop_mode="recall"` (`Same Recall Stop`, zero-GT valid frontier host closure + `RECALL` broadcast propagation over `CommChannel`) and `ir2_stop_mode="native"` (`min_ind >= 0.99`), keeping `NativePolicyNet(6, 128)` exploration weights untouched.
  - Update `test_probe3` and `test_probe5` for the new `8 × 4 × 30 = 960` CSV/summary schema (and update showcase invariants).

- [ ] **Step 2: Run targeted `test_probe9` to verify failure before implementation**

- [ ] **Step 3: Implement `eval_comm_stress.py`, `visualize_results.py`, and `tests/test_challenger_probes.py` updates**
  - Add `ir2_stop_mode` (`"recall"` vs `"native"`) cleanly inside `run_ir2_episode` using shared `extract_valid_frontiers` + `CommChannel` shadow 32-bit `RECALL(6)/ACK(7)` channel (only activated once an `IR2` `heavy`-clearance robot reaches `valid_frontiers == 0` x2 steps + active host sweep toward un-ACKed peers, zero assistance before closure!).
  - Emit both `"IR2"` (`Same Recall Stop`) and `"IR2 (Native)"` (`Native Full-Team`) in `ALL_CONFIGS` cleanly.

- [ ] **Step 4: Run `test_probe9` & all non-artifact unit tests (`pytest -v -k "not test_probe3 and not test_probe5 and not test_rl_training_log"` while stale data is cleared)**
  - Expected: ALL code & physics tests PASS before retraining!

- [ ] **Step 5: Commit Task 6**

---

### Task 7: Clean Wipe, RL Retraining, Full 960-Episode Benchmark, Visualization, Docs, Verification & Sync

**Files:**
- Modify: `model/fast_slow_v2/checkpoint*.pth` (clean wipe -> freshly retrained 1,700 eps), `results_v2/*` (freshly generated), `README.md`

- [ ] **Step 1: Delete old checkpoints and benchmark results locally and on `100.86.170.115`**
  - Remove `model/fast_slow_v2/checkpoint*.pth` and `results_v2/eval_*`, `fig*`, `rl_training_log.csv`, `train_fast_rl_v2.log` on both local and remote.

- [ ] **Step 2: Retrain `model/fast_slow_v2` (1,700 episodes Ray SAC on `ProcTHOR-10K` `train` split) on `100.86.170.115`**
  - Command: `python -m train_and_eval.train_fast_rl --dataset procthor --episodes 1700 --done-thresh 0.99 --warm-start-ir2 model/stage2/checkpoint.pth --checkpoint-path model/fast_slow_v2/checkpoint.pth --log-csv results_v2/rl_training_log.csv` (using GPU/Ray workers cleanly; verify convergence & best checkpoint saved).

- [ ] **Step 3: Run full `8 × 4 × 30 = 960`-episode evaluation (`eval_comm_stress.py`) using local `vLLM` (`Qwen/Qwen2.5-7B-Instruct-AWQ`) + generate Figs 1–4**
  - Pull freshly trained checkpoints + CSV/JSON/PNGs/logs back locally cleanly.
  - Visually inspect all 4 PNGs via `read_file`.

- [ ] **Step 4: Run ALL `pytest -v tests/` on `100.86.170.115` (with live local `vLLM`)**
  - Expected: **100% PASS (0 failed, 0 skipped, 0 deselected)**.

- [ ] **Step 5: Update `README.md` with exact observed tables & protocol description, re-verify full `pytest -v tests/` after final edit, merge feature worktree -> `main`, push `origin main`, and verify `0`-diff SHA-256 parity on `100.86.170.115`.**
