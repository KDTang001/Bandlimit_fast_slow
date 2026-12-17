# Decentralized Host Frontier-Closure & 32-Bit Recall Protocol Design

**Date:** 2026-12-17  
**Selected Approach:** 方案 1（任意 `HEAVY` 全通主力节点无上帝视角封闭确认 + 未收悉队友时主机巡航广播 `RECALL`）+ 做法 A（收到 32-bit 窄带 `RECALL` 立即原地停探，全员本地停机即结束）+ `IR2` 模型同停机外壳公平主对照 + 清理旧实验与 RL 重训后全量 840 回合基准重跑。

---

## 1. Intent & Why This Upgrade Exists

Earlier evaluations (`9cc6467`) inherited native `IR2`'s (`env.py:check_done()`) termination requirement that **every single robot `0..N-1` individually reach `>= 99%` merged coverage**. Source audit of open-source multi-robot exploration repositories (`Bandwidth-Limited-Multi-Robot-Exploration`, `MARVEL`, `RACER`, `GVP-MREP`, `TARE`, `GBPlanner`, `m-explore-ros2`, `ORION`) confirms that no standard RL or field-deployed swarm exploration system forces all slave units to hold the full merged map before stopping; robots stop upon **local frontier depletion + coordinator/recall confirmation**.

Prior diagnostics also exposed three system flaws:
1. Raw 4-px downsampled frontiers (`_find_frontiers_downsampled`) leave 10–35 thin wall/furniture corner ray-aliasing pixels even at `99.5%` coverage, keeping `closure_rdv_events = 0` across all 840 episodes.
2. Normal `RENDEZVOUS` exited immediately on `reconnected_with` even when bumping an already-synced teammate with `delta_sum == 0`, causing `enter_rdv -> 0-step exit -> replan` thrashing.
3. `model/fast_slow_v2` was trained under `IR2`'s `0.95` full-team rule instead of sweeping `0.95 -> 0.99+` pockets cleanly until frontier clusters reach zero.

This design replaces oracle `IR2` full-team termination with a **100% zero-ground-truth decentralized closure + 32-bit narrowband recall protocol**, retrains `fast_slow_v2` from `IR2`'s pretrained backbone (`model/stage2/checkpoint.pth`), and compares `IR2`'s pretrained exploration model fairly under the identical stopping harness.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **True Zero-GT Decentralized Termination (`方案 1 + 做法 A`)**: Stopping logic never reads `ground_truth`, `explored_rate`, or `all_explored_rate`. Episodes terminate `1` step after at least one `heavy`-clearance robot (`RELAY` or `HEAVY`) confirms zero valid frontier clusters on its local merged map and every active peer has latched `host_confirmed[i] or recall_received[i]` via real `CommChannel` packet delivery (or `max_steps` is reached).
- **Active Host Recall Sweep Across RF Cutoffs**: If a confirming host observes locally via `peer_recall_confirmed[i][k]` (updated solely from received `6` or `7` narrowband packets) that some peer `k` has not yet acknowledged recall, the idle host sweeps toward un-ACKed teammates' last known packet coordinates/hubs while broadcasting `RECALL (6)` so isolated units beyond the `5.0 * high_bw_range_px` hard RF cutoff receive the stop order without requiring full `HIGH_BW` map merging.
- **Zero Extra Narrowband Bits**: Reuse unused 3-bit `anomaly_flag` values `6` and `7` inside the existing **32-bit** semantic packet (`encode_semantic_packet`) for `ANOMALY_MISSION_COMPLETE_RECALL = 6` and `ANOMALY_RECALL_ACK = 7`. Bypass surprise-gate heartbeat throttling whenever `anomaly_flag in (6, 7)` and enable 1-hop `RELAY` forwarding for both `6` and `7`.
- **Calibrated Valid Frontier Extractor**: Filter out corner ray-aliasing slivers (`extract_valid_frontiers`) without losing real doorways/open alcoves, scoping it cleanly to closure confirmation, `ANOMALY_FRONTIERS_CLEARED`, `Event A` target clearance, and `valid_fr` slow-planner state while leaving raw `self.frontiers[i]` intact for `FSGraphGenerator` node utilities & backwards unit-test compatibility.
- **Sound RL Retraining (`model/fast_slow_v2`)**: Wipe old `model/fast_slow_v2` checkpoints and `results_v2/` logs/evals, warm-start from `model/stage2/checkpoint.pth`, and retrain 11D SAC (`done_explored_thresh=0.99`) over 1,700 ProcTHOR episodes with GT-verified terminal bonus (`host_explored_rate >= 0.99`) and replay masking of forced `recall_stand_down` wait steps.
- **Apples-to-Apples `IR2` Comparison**: Run native `IR2` (`NativePolicyNet(6, 128)`, `model/stage2/checkpoint.pth`) in two clean separate passes: **`IR2 (Same Recall Stop)`** (primary fair baseline sharing the identical zero-GT closure detector + 32-bit narrowband `RECALL` stopping shell while using raw `IR2` weights for exploration) and **`IR2 (Native Full-Team)`** (`min_ind >= 0.99` reference).

### Non-Goals
- No physical return-to-base homing by all recalled slave robots before stopping (`做法 A` stops recalled slaves in place on `RECALL (6)` receipt).
- No modification to `IR2`'s pretrained 6D exploration weights (`model/stage2/checkpoint.pth`).
- No widening of the `32-bit` narrowband packet format.

### Anti-Goals
- Never read `ground_truth`, `explored_rate`, `min(all_explored_rate)`, or non-communicated peer positions inside termination checks, planners, or observations.
- Never allow light `SCOUT` units (blocked by `HAZARD_HEAVY_ONLY`) to confirm global map closure.
- Never allow instantaneous recall across blackouts, packet drops, or beyond `5.0 * high_bw_range_px`.
- Never override LLM `mode` choices in Python outside `ideal` exclusion and physical clearance/reachability repair.

---

## 3. Architecture & Settled Design Calls

### 3.1 Approaches Considered
1. **Selected — `方案 1 + 做法 A` + Active Host Recall Sweep + Dual `IR2` Harness Comparison**: Any `heavy` robot confirms closure locally (`valid_frontiers == 0` x2 steps), peers receiving `6` stand down immediately and emit `7`, idle confirming host sweeps toward un-ACKed peers if needed to bridge `5.0 * R_hbw` RF dead zones, and `IR2` is evaluated separately under both identical stopping engineering (`~4m` CPU run) and native full-team convergence.
2. **Rejected — Frozen Confirming Host (`action = stay` only)**: Fails mathematically in `range_8m_blackout30` (`5.0 * 32 = 160 px` hard RF cutoff across `800×800` buildings) whenever a peer sits >160 px from a stationary host.
3. **Rejected — Single Fixed `Robot 0` Host (`方案 2`) / Physical Full-Team Homing (`做法 B`)**: Adds redundant travel when another `HEAVY` unit closes the map first or after closure is already confirmed.

### 3.2 Settled Protocol & Engineering Specifications
1. **32-Bit Recall & Surprise Bypass (`env/comm_channel.py`)**:
   - Add `ANOMALY_MISSION_COMPLETE_RECALL: int = 6` and `ANOMALY_RECALL_ACK: int = 7`.
   - `_compute_surprise_tx_flags`: whenever `anomaly_flag >= 6` (`RECALL` or `RECALL_ACK`), transmit immediately on every active narrowband step (never suppress via `surprise_heartbeat_steps`) so partially disconnected peers receive recall on their first unblocked link.
   - `RELAY` 1-hop forwarding: relay robots forward received `6` (`RECALL`) and `7` (`ACK`) packets alongside standard intents within effective RF reach (subject to `drop_prob` and blackout).
2. **Valid Frontier Filter (`extract_valid_frontiers` in `env/fs_env.py` & `env/topo_community.py`)**:
   - Keep raw `self.frontiers[i]` untouched for `FSGraphGenerator` node utility features and regression tests.
   - Compute `valid_frontiers[i]` (`4×4` downsampled belief `robot_beliefs[i]` only): cluster 8-connected frontier blocks; preserve a cluster iff `len(C_k) >= min_cluster_cells` OR its adjacent `127` (`unknown`) BFS pocket contains `>= min_unk_pocket_blocks` cells reaching depth `>= 2` blocks away from known walls `1`. Thresholds calibrated cleanly on `ProcTHOR` `train` maps (expect `min_cluster_cells = 6`, `min_unk_pocket_blocks = 12`).
   - Drive: (a) Host closure detector (`len(valid_frontiers[i]) == 0` for `2` consecutive steps with `clearance == "heavy"` and `step >= 15`), (b) `valid_fr` in `LLMSlowPlanner` / `HeuristicSlowPlanner` (`TopoCommunityManager` exposes per-community `valid_frontier_count` or scaled state alongside `raw`), (c) `Event A` `target_cleared` / `ANOMALY_FRONTIERS_CLEARED`.
3. **Decentralized Closure, Stand-Down & Host Recall Sweep (`env/fs_env.py`)**:
   - Track `host_confirmed[i]`, `recall_received[i]`, `peer_recall_confirmed[i][k]` (True iff `i == k` and confirmed, or `i` received packet `6`/`7` from `k` over `CommChannel`), and `closure_confirm_streak[i]`.
   - When `host_confirmed[i]` is True:
     - Emit `ANOMALY_MISSION_COMPLETE_RECALL (6)` every step.
     - If `all(peer_recall_confirmed[i][k] for k in range(n_agent) if k != i)`: host stops moving (`stand_down = True`, `d_step = 0`, skip LLM replans).
     - Else (un-ACKed peers exist per local `peer_recall_confirmed[i]`): host retains movement toward the nearest/most-stale un-ACKed peer's last known narrowband `(wx, wy)` / central hub (via deterministic `CLOSURE_RDV` recall-sweep path projection onto `b_j` + fast policy execution, zero GT leakage) while continuing to broadcast `6`, until every peer ACKs or episode terminates.
   - When `recall_received[i]` turns True (on receiving `6` over `CommChannel`):
     - Immediately enter `stand_down = True`, stop wandering (`action = stay`, `d_step = 0`, skip LLM replans), and broadcast `ANOMALY_RECALL_ACK (7)` (`qx, qy` = own pos).
   - **Decentralized Episode Termination (`_check_decentralized_done`)**:
     - `decentralized_done = any(self.host_confirmed) and all(self.host_confirmed[k] or self.recall_received[k] for k in range(self.n_agent))`.
     - Simulation exits `1` step after `decentralized_done` turns True (or at `max_steps`). Zero `ground_truth` check inside termination!
   - **Truth-Audited Metrics (Evaluation Only)**:
     - Compute `host_explored_rate` (`max(all_explored_rate[i] for i if host_confirmed[i])` or `max_heavy_explored_rate`), `team_union_explored_rate`, `decentralized_done`, `host_99_success = bool(decentralized_done and host_explored_rate >= 0.99)`, `premature_closure = bool(decentralized_done and host_explored_rate < 0.99)`, `steps_to_host_closure`, `recall_propagation_steps`, `closure_rdv_events`, `max_travel_dist`, `total_travel_dist`, `target_overlap_rate_pct`, `total_comm_mb`, `bits_per_step`, `high_bw_sync_pair_steps`, `llm_calls`.
4. **No-Cheat `RENDEZVOUS` Exit Fix (`env/fs_env.py`)**:
   - Require `synced_new_peer` OR `(delta_sum > 0 and self.unsynced_cells[i] == 0)` OR `(any_highbw and not self._get_unsynced_peers(i) and self.step_count > entered)` for `RENDEZVOUS` `highbw_sync_complete` exit, preventing `0`-step ping-pong on already-synced pairs.
5. **Fast-RL Retraining & Replay Isolation (`train_and_eval/reward_shaper.py`, `train_and_eval/train_fast_rl.py`)**:
   - Reset `model/fast_slow_v2/` & `results_v2/` cleanly; warm-start 11D `AttentionPolicyNet` from `model/stage2/checkpoint.pth`; train 1,700 ProcTHOR episodes with `done_explored_thresh = 0.99`.
   - Privileged training reward checks: gate terminal `+40` bonus and `term_done = 1` strictly on `host_explored_rate >= 0.99` (and apply `-10` penalty if decentralized closure fires prematurely at `< 0.99`) so SAC optimizes `0.99+` thorough sweep without gaming early termination.
   - Mask out forced `stand_down` wait transitions (`d_step == 0` under `recall_received` or all-ACKed `host_confirmed`) when collecting SAC replay tuples (`buffer`), attaching terminal reward/done to each robot's final active step.
   - `MockSlowPlanner` extended cleanly with `THOROUGH_CLOSURE` / `CLOSURE_RDV` residual sweep training trajectories and recall hold.
6. **Fair Dual-Pass `IR2` Harness (`train_and_eval/eval_comm_stress.py`)**:
   - Keep `NativePolicyNet(6, 128)` (`model/stage2/checkpoint.pth`) unchanged for action selection.
   - Execute `IR2 (Same Recall Stop)` in its own dedicated worker pass (identical zero-GT `extract_valid_frontiers` host closure detector, identical `32-bit RECALL (6) / ACK (7)` narrowband broadcast & 1-hop `RELAY` forwarding during stopping, plus active host recall sweep once host confirms closure — zero exploration assistance before closure!).
   - Execute `IR2 (Native Full-Team)` (`min_ind >= 0.99`) cleanly as secondary reference column/row so reviewers see both pure-model exploration efficiency under identical stopping scaffolding AND native IR2 full-team cost.

---

## 4. What's Left to the Builder / Implementation Plan Scope

1. Calibrate `extract_valid_frontiers` on `ProcTHOR` `train` maps cleanly (`0%` premature closure `< 99%`).
2. Implement changes across `env/comm_channel.py`, `env/topo_community.py`, `env/fs_env.py`, `planner/llm_slow_planner.py`, `planner/mock_slow_planner.py`, `train_and_eval/reward_shaper.py`, `train_and_eval/train_fast_rl.py`, `train_and_eval/eval_comm_stress.py`, `train_and_eval/visualize_results.py`, and unit/challenger tests (`tests/`).
3. Verify fast unit & challenger tests on `100.86.170.115`, delete stale `model/fast_slow_v2/` & `results_v2/` artifacts, run 1,700-episode RL retraining, run 840-episode + `IR2 (Native)` (`~960` eps total) local `vLLM` evaluation, generate figures, update `README.md`, pass full `pytest`, commit & push `main`, and verify `0`-diff remote parity.
