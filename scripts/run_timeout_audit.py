"""Round-3 Execution Script: High-Coverage Incomplete Closure & Residual Frontier Audit.

Supports multi-stage execution with crash-safe CSV resume, single-thread BLAS/PyTorch
isolation per worker process, live async vLLM rollout telemetry without perturbing
planning latency, offline 3-level F1-F8 audits, independent recall-timeout traces,
Zero-GT local-stall portable snapshots, and paired H0/H1/H1b/H2 counterfactuals.

Usage:
  python scripts/run_timeout_audit.py --stage smoke --workers 2
  python scripts/run_timeout_audit.py --stage priority --n-repeats 3 --workers 4 --resume
  python scripts/run_timeout_audit.py --stage full_timeout --workers 6 --resume
  python scripts/run_timeout_audit.py --stage controls --workers 6 --resume
  python scripts/run_timeout_audit.py --stage recall --workers 2 --resume
  python scripts/run_timeout_audit.py --stage counterfactual --workers 4 --resume
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import json
import math
import multiprocessing as mp
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

torch.set_num_threads(1)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from env.fs_env import FastSlowEnv  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner  # noqa: E402
from scripts.diagnose_closure_mechanism import choose_actions  # noqa: E402
from scripts.run_closure_validation import (  # noqa: E402
    ValidationLLMProxy,
    build_env_for_scenario,
)
from scripts.timeout_audit_utils import (  # noqa: E402
    ALL_14_TIMEOUT_SPECS,
    CONTROL_NORMAL_SPECS,
    CONTROL_PREMATURE_SPECS,
    CONTROL_RECALL_TIMEOUT_SPECS,
    CONTROL_REGRESSION_SPECS,
    CounterfactualInterventionController,
    EpisodeAuditRecorder,
    PRIORITY1_TIMEOUT_SPECS,
    PRIORITY2_TIMEOUT_SPECS,
    audit_snapshot_full,
    capture_audit_snapshot,
    classify_episode_outcome,
    load_portable_snapshot,
    load_round1_csv_lookup,
    load_round2_stage4_lookup,
    restore_audit_snapshot,
    save_portable_snapshot,
)
from train_and_eval.eval_comm_stress import (  # noqa: E402
    LLM_ABLATION_SPECS,
    _check_vllm_health,
    _load_fs_policy,
    _resolve_procthor_building,
    build_eval_scenarios,
)


# ---------------------------------------------------------------------------
# CSV Schemas
# ---------------------------------------------------------------------------


EPISODE_AUDIT_FIELDS: List[str] = [
    "snapshot_id",
    "case_id",
    "stage_group",
    "cohort_tag",
    "config",
    "regime",
    "seed_idx",
    "seed",
    "map_name",
    "n_agent",
    "max_steps",
    "trial_id",
    "r1_csv_premature",
    "r1_csv_host_exp",
    "r2_outcome_class",
    "r2_host_exp",
    "outcome_class",
    "success",
    "decentralized_done",
    "host_99_success",
    "premature_closure",
    "any_host_confirmed",
    "confirmed_host_ids",
    "heavy_ids",
    "recall_host_id",
    "host_confirmed_list",
    "recall_received_list",
    "stand_down_list",
    "peer_recall_confirmed_matrix",
    "per_robot_final_rates",
    "host_explored_rate",
    "team_union_explored_rate",
    "min_ind_explored_rate",
    "steps",
    "steps_to_host_closure",
    "recall_propagation_steps",
    "T95_team",
    "T99_team",
    "T99_first_heavy",
    "T99_all_heavy",
    "T99_all_agents",
    "T_first_zero_valid_frontier",
    "T_first_host_confirmation",
    "T_decentralized_done",
    "T_end",
    "T_end_minus_T99_team",
    "T_end_minus_T99_all_agents",
    "T_hc_minus_T99_all_agents",
    "stall_onset_step",
    "stall_snap_path",
    "total_travel_dist",
    "max_travel_dist",
    "total_bits",
    "bits_per_step",
    "high_bw_sync_pair_steps",
    "llm_calls",
    "llm_success_calls",
    "llm_fallback_calls",
    "end_total_vf_heavy",
    "end_total_vf_clusters_heavy",
    "end_cnt_F1",
    "end_cnt_F2",
    "end_cnt_F3",
    "end_cnt_F4",
    "end_cnt_F5",
    "end_cnt_F6",
    "end_cnt_F7",
    "end_cnt_F8_secondary",
    "wall_sec",
]

STEP_TELEMETRY_FIELDS: List[str] = [
    "case_id",
    "trial_id",
    "step",
    "robot_id",
    "role",
    "clearance",
    "pos_x",
    "pos_y",
    "prev_x",
    "prev_y",
    "step_dist",
    "travel_dist",
    "action_idx",
    "current_mode",
    "current_cid",
    "target_cid",
    "rendezvous_hub",
    "target_seq",
    "macro_end_x",
    "macro_end_y",
    "macro_path_len",
    "fast_behavior",
    "b_eff_nonzero",
    "b_eff_max",
    "host_confirmed",
    "recall_received",
    "stand_down",
    "closure_confirm_streak",
    "recall_host_id",
    "decentralized_done",
    "host_explored_rate",
    "team_union_explored_rate",
    "individual_explored_rate",
    "min_ind_explored_rate",
    "self_scan_new_px",
    "sync_new_px",
    "team_scan_new_px",
    "newly_obs_frontiers",
    "zero_self_scan_streak",
    "zero_map_gain_streak",
    "zero_team_gain_streak",
    "unsynced_peers_cnt",
    "raw_frontier_count",
    "valid_frontier_count",
    "active_vf_clusters",
    "nearest_vf_dist",
    "macro_vs_vf_cos",
    "all_n_nodes",
    "all_visited_nodes",
    "all_cached_u_gt0",
    "all_cached_u_ge3",
    "all_cached_u_ge5",
    "all_cached_u_max",
    "all_cached_u_sum",
    "all_unvisited_cached_u_gt0",
    "gg_n_nodes",
    "gg_cached_u_gt0",
    "gg_unvisited_cached_u_gt0",
    "gg_cached_u_max",
    "gg_cached_u_sum",
    "vf_gt0_and_all_cached_u0",
    "vf_gt0_and_unvis_cached_u0",
    "comm_count",
    "comm_sum_total_utility",
    "comm_sum_frontier_count",
    "comm_sum_valid_frontier_count",
    "comm_sum_effective_frontier_count",
    "comm_val_pos_but_raw_fc0_cnt",
    "comm_cleared_cnt",
    "vf_gt0_and_all_comm_eff0",
    "tgt_total_utility",
    "tgt_frontier_count",
    "tgt_valid_frontier_count",
    "tgt_effective_frontier_count",
    "tgt_visited_ratio",
    "tgt_is_cleared",
    "tgt_last_updated_step",
    "plan_update_cnt",
    "target_switch_cnt",
    "target_dwell_steps",
    "curr_eq_target",
    "in_fallback_plan",
    "unique_nodes_last20",
    "revisit_ratio_last20",
    "oscillation_2node",
    "blackout_now",
    "num_dropped_links",
    "llm_calls_cum",
    "llm_fallback_cum",
    "tx_anomaly_flag",
]

ROBOT_AUDIT_FIELDS: List[str] = [
    "case_id",
    "trial_id",
    "step_tag",
    "step",
    "robot_id",
    "role",
    "clearance",
    "valid_frontier_count",
    "valid_cluster_count",
    "all_n_nodes",
    "all_cached_u_gt0",
    "all_fresh_masked_u_gt0",
    "all_fresh_raw_geom_u_gt0",
    "reach_unvisited_cached_u_gt0",
    "reach_unvisited_fresh_u_gt0",
    "valid_vis_node_cnt",
    "unvis_valid_vis_node_cnt",
    "visited_masking_valid_fr_cnt",
    "stale_pos_diff_nodes",
    "pre_graph_cached_pos",
    "post_graph_cached_pos",
    "pre_comm_sum_eff",
    "cnt_F1",
    "cnt_F2",
    "cnt_F3",
    "cnt_F4",
    "cnt_F5",
    "cnt_F6",
    "cnt_F7",
    "cnt_F8",
]

RESIDUAL_CLUSTER_FIELDS: List[str] = [
    "case_id",
    "trial_id",
    "step_tag",
    "step",
    "robot_id",
    "role",
    "clearance",
    "cluster_idx",
    "track_id",
    "first_seen_step",
    "cum_steps",
    "reappeared_count",
    "survived_after_self_scan",
    "size_blocks",
    "cx",
    "cy",
    "assoc_cid",
    "assoc_comm_eff0",
    "assoc_comm_raw_fc0_while_vf_gt0",
    "was_targeted_recently",
    "min_dist_robot_last20",
    "pocket_unk_px",
    "pocket_gt_free_px",
    "pocket_gt_wall_px",
    "pocket_teammate_already_known_free_px",
    "pocket_max_free_wall_edt",
    "n_graph_nodes_within_80",
    "n_level1_reach_within_80",
    "n_level1_unvisited_within_80",
    "n_level1_pos_cached_util",
    "n_level1_los_within_80",
    "visited_zeroed_while_valid_fr",
    "stale_or_prepost_diff",
    "best_graph_new_gt_free_px",
    "best_graph_vf_eliminated",
    "best_belief_cands_cnt",
    "best_belief_new_gt_free_px",
    "best_belief_vf_eliminated",
    "best_belief_vp_x",
    "best_belief_vp_y",
    "primary_f_code",
    "secondary_f_codes",
]

CLUSTER_TRACK_FIELDS: List[str] = [
    "case_id",
    "trial_id",
    "robot_id",
    "cluster_track_id",
    "first_seen_step",
    "last_seen_step",
    "cum_steps",
    "max_consec_steps",
    "active_at_end",
    "ever_disappeared",
    "disappeared_count",
    "reappeared_count",
    "reappeared_after_sync_count",
    "survived_after_self_scan_count",
    "last_size_cells",
    "last_cx",
    "last_cy",
    "associated_cids",
]

RECALL_TRACE_FIELDS: List[str] = [
    "case_id",
    "trial_id",
    "step",
    "robot_id",
    "role",
    "clearance",
    "pos_x",
    "pos_y",
    "host_confirmed",
    "recall_received",
    "stand_down",
    "recall_host_id",
    "peer_recall_confirmed",
    "unacked_peers",
    "tx_anomaly_flag",
    "rx_recall_from",
    "rx_ack_from",
    "rx_relayed_from",
    "blackout_now",
    "num_dropped_links",
    "link_states",
    "effective_link_states",
    "peer_distances_px",
    "recall_target_pid",
    "recall_target_switched",
    "recall_target_xy",
    "recall_target_comm_age",
    "checked_peers",
    "active_patrol_hub",
    "macro_end_x",
    "macro_end_y",
    "decentralized_done",
]

COUNTERFACTUAL_PARITY_FIELDS: List[str] = [
    "snap_key",
    "case_id",
    "replay_mode",
    "exact_steps_match",
    "exact_outcome_match",
    "exact_final_pos_match",
    "exact_final_bits_match",
    "steps_A1",
    "steps_A2",
    "outcome_A1",
    "outcome_A2",
    "bits_A1",
    "bits_A2",
]

COUNTERFACTUAL_RESULT_FIELDS: List[str] = [
    "snap_key",
    "case_id",
    "cohort_tag",
    "config",
    "regime",
    "seed_idx",
    "map_name",
    "n_agent",
    "max_steps",
    "trial_id",
    "branch_step_start",
    "strategy",
    "replay_mode",
    "outcome_class",
    "success",
    "decentralized_done",
    "premature_closure",
    "any_host_confirmed",
    "confirmed_host_ids",
    "host_explored_rate",
    "team_union_explored_rate",
    "min_ind_explored_rate",
    "steps",
    "steps_to_host_closure",
    "recall_propagation_steps",
    "total_travel_dist",
    "max_travel_dist",
    "total_bits",
    "llm_calls",
    "remaining_gt_unknown_free_end",
    "end_vf_heavy_total",
    "intervention_steps",
    "target_select_count",
    "no_candidate_count",
    "target_arrival_count",
    "h1b_injected_nodes",
    "h2_deactivated_clusters_ever",
    "h2_zero_exec_closure_triggered",
    "wall_sec",
]


def _append_csv_rows(csv_path: str, fieldnames: List[str], rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    need_header = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if need_header:
            w.writeheader()
        for row in rows:
            clean_row = {
                k: ("" if row.get(k) is None else row.get(k))
                for k in fieldnames
            }
            w.writerow(clean_row)


# ---------------------------------------------------------------------------
# Single Rollout Audit Execution (Stages 1, 2, 3, 8)
# ---------------------------------------------------------------------------


def run_single_audit_episode(
    task: Dict[str, Any],
    policy_net: Any,
    base_llm: Optional[LLMSlowPlanner],
    out_dir: str,
    greedy: bool = True,
) -> Dict[str, Any]:
    """Run one authentic ProcTHOR rollout with full per-step audit + offline F1-F8 checks."""
    t0 = time.perf_counter()
    meta = task["meta"]
    scenario = task["scenario"]
    trial_id = int(task["trial_id"])
    snap_id = f"{meta['case_id']}__t{trial_id}"

    env, proxy, shared_cache = build_env_for_scenario(meta, scenario, base_llm, replay_mode="async")
    if proxy is not None:
        proxy.record_to_shared_cache = True

    recorder = EpisodeAuditRecorder(env, case_id=meta["case_id"], trial_id=trial_id)
    recorder.attach()

    mem_checkpoints: List[Tuple[str, Dict[str, Any]]] = []
    stall_snap_path = ""
    stall_saved = False
    mid_snap_step = max(30, int(meta["max_steps"] * 0.65))
    tail_snap_step = max(40, int(meta["max_steps"] - 25))
    captured_tags: Set[str] = set()

    obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")
    while not env.done:
        actions = choose_actions(env, obs, policy_net, greedy=greedy, device="cpu")
        _, done, _ = env.step(actions)
        s_now = int(env.step_count)

        # Save strictly Zero-GT portable stall snapshot for Stage 4 when local stall fires
        if (not stall_saved) and s_now >= max(90, int(meta["max_steps"] * 0.45)):
            heavy_stalled = any(
                env.role_specs[r].clearance == "heavy"
                and (not env.host_confirmed[r])
                and (not env.recall_received[r])
                and len(env.valid_frontiers[r]) > 0
                and recorder._zero_map_gain_streak[r] >= 12
                for r in range(env.n_agent)
            )
            if heavy_stalled:
                snap_obj = capture_audit_snapshot(env, include_comm_log=True, copy_nodes_list=True)
                mem_checkpoints.append((f"stall_s{s_now}", snap_obj))
                captured_tags.add("stall")
                p_out = os.path.join(out_dir, "snapshots", f"{snap_id}__s{s_now}.pkl.gz")
                snap_meta = {
                    "case_id": meta["case_id"],
                    "cohort_tag": meta["cohort_tag"],
                    "config": meta["config"],
                    "regime": meta["regime"],
                    "seed_idx": int(meta["seed_idx"]),
                    "seed": int(meta["seed"]),
                    "map_name": meta["map_name"],
                    "building_split": scenario["building_split"],
                    "house_id": scenario["house_id"],
                    "n_agent": int(meta["n_agent"]),
                    "max_steps": int(meta["max_steps"]),
                    "team_roles": list(scenario["team_roles"]),
                    "mission_directive": scenario["mission_directive"],
                    "trial_id": trial_id,
                    "snap_step": s_now,
                    "trigger": "zero_gt_local_stall",
                    "shared_trace_cache": dict(shared_cache or {}),
                }
                save_portable_snapshot(snap_obj, p_out, meta=snap_meta)
                stall_snap_path = p_out
                stall_saved = True

        # Additional offline audit checkpoints (fixed step triggers, zero GT)
        if ("mid" not in captured_tags) and s_now == mid_snap_step and not done:
            captured_tags.add("mid")
            mem_checkpoints.append((f"mid_s{s_now}", capture_audit_snapshot(env, include_comm_log=False, copy_nodes_list=False)))
        if ("tail" not in captured_tags) and s_now == tail_snap_step and not done:
            captured_tags.add("tail")
            snap_tail = capture_audit_snapshot(env, include_comm_log=True, copy_nodes_list=True)
            mem_checkpoints.append((f"tail_s{s_now}", snap_tail))
            # If episode still hasn't saved a stall snapshot yet & has active vf on heavy, save fallback checkpoint
            if (not stall_saved) and any(
                env.role_specs[r].clearance == "heavy" and len(env.valid_frontiers[r]) > 0
                for r in range(env.n_agent)
            ):
                p_out = os.path.join(out_dir, "snapshots", f"{snap_id}__tail_s{s_now}.pkl.gz")
                snap_meta = {
                    "case_id": meta["case_id"],
                    "cohort_tag": meta["cohort_tag"],
                    "config": meta["config"],
                    "regime": meta["regime"],
                    "seed_idx": int(meta["seed_idx"]),
                    "seed": int(meta["seed"]),
                    "map_name": meta["map_name"],
                    "building_split": scenario["building_split"],
                    "house_id": scenario["house_id"],
                    "n_agent": int(meta["n_agent"]),
                    "max_steps": int(meta["max_steps"]),
                    "team_roles": list(scenario["team_roles"]),
                    "mission_directive": scenario["mission_directive"],
                    "trial_id": trial_id,
                    "snap_step": s_now,
                    "trigger": "fixed_tail_checkpoint",
                    "shared_trace_cache": dict(shared_cache or {}),
                }
                save_portable_snapshot(snap_tail, p_out, meta=snap_meta)
                stall_snap_path = p_out
                stall_saved = True

        if not done:
            obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")

    if proxy is not None:
        proxy.drain_inflight_outcomes()
    recorder.detach()

    # Always run offline deep F1-F8 audit on terminal state + mid/stall/tail checkpoints
    end_snap = capture_audit_snapshot(env, include_comm_log=False, copy_nodes_list=True)
    mem_checkpoints.append(("terminal_end", end_snap))

    robot_audit_rows: List[Dict[str, Any]] = []
    cluster_audit_rows: List[Dict[str, Any]] = []
    end_cl_rows: List[Dict[str, Any]] = []
    for tag, sp in mem_checkpoints:
        env_chk = restore_audit_snapshot(sp, proxy=None, attach_proxy=False)
        res_aud = audit_snapshot_full(
            env=env_chk,
            case_id=meta["case_id"],
            trial_id=trial_id,
            step_tag=tag,
            step_history=recorder.step_rows,
            cluster_trackers=recorder.cluster_trackers,
        )
        robot_audit_rows.extend(res_aud["robot_summaries"])
        cluster_audit_rows.extend(res_aud["cluster_rows"])
        if tag == "terminal_end":
            end_cl_rows = res_aud["cluster_rows"]

    out_cls = classify_episode_outcome(env)
    ms = recorder.milestones.to_dict()
    heavy_set = set(out_cls["heavy_ids"])
    end_vf_heavy = sum(len(env.valid_frontiers[r]) for r in heavy_set)
    heavy_end_cls = [c for c in end_cl_rows if int(c["robot_id"]) in heavy_set]
    f_counts = {f"F{i}": sum(1 for c in heavy_end_cls if c["primary_f_code"] == f"F{i}") for i in range(1, 8)}
    f8_sec = sum(1 for c in heavy_end_cls if "F8" in str(c.get("secondary_f_codes", "")))

    # Save spatial visual data bundle (.npz) for downstream Fig generation
    spatial_dir = os.path.join(out_dir, "spatial")
    os.makedirs(spatial_dir, exist_ok=True)
    first_h = out_cls["heavy_ids"][0] if out_cls["heavy_ids"] else 0
    # Prefer heavy robot with largest terminal valid_frontiers if any
    rep_h = max(out_cls["heavy_ids"], key=lambda r: len(env.valid_frontiers[r])) if out_cls["heavy_ids"] else 0
    gg_rep = env.graph_generators[rep_h]
    np.savez_compressed(
        os.path.join(spatial_dir, f"{snap_id}.npz"),
        ground_truth=env.ground_truth,
        team_union_belief=env._team_union_belief,
        rep_robot_id=np.array([rep_h], dtype=np.int32),
        rep_belief=env.robot_beliefs[rep_h],
        rep_valid_frontiers=env.valid_frontiers[rep_h],
        rep_frontiers=env.frontiers[rep_h],
        rep_node_coords=gg_rep.node_coords if gg_rep.node_coords is not None else np.zeros((0, 2)),
        rep_node_utility=gg_rep.node_utility if gg_rep.node_utility is not None else np.zeros((0,)),
        positions_end=np.asarray(env.robot_positions, dtype=np.float32),
        trajectories_json=np.array([json.dumps(env.trajectories)], dtype=object),
        end_clusters_json=np.array([json.dumps(end_cl_rows)], dtype=object),
    )

    cluster_track_rows: List[Dict[str, Any]] = []
    for ct in recorder.cluster_trackers:
        cluster_track_rows.extend(ct.summary_rows(meta["case_id"], trial_id))

    wall_s = time.perf_counter() - t0
    ep_row = {
        "snapshot_id": snap_id,
        "case_id": meta["case_id"],
        "stage_group": task["stage"],
        "cohort_tag": meta["cohort_tag"],
        "config": meta["config"],
        "regime": meta["regime"],
        "seed_idx": int(meta["seed_idx"]),
        "seed": int(meta["seed"]),
        "map_name": meta["map_name"],
        "n_agent": int(meta["n_agent"]),
        "max_steps": int(meta["max_steps"]),
        "trial_id": trial_id,
        "r1_csv_premature": meta["r1_csv_premature"],
        "r1_csv_host_exp": meta["r1_csv_host_exp"],
        "r2_outcome_class": meta["r2_outcome_class"],
        "r2_host_exp": meta["r2_host_exp"],
        "outcome_class": out_cls["outcome_class"],
        "success": out_cls["success"],
        "decentralized_done": out_cls["decentralized_done"],
        "host_99_success": out_cls["host_99_success"],
        "premature_closure": out_cls["premature_closure"],
        "any_host_confirmed": out_cls["any_host_confirmed"],
        "confirmed_host_ids": json.dumps(out_cls["confirmed_host_ids"]),
        "heavy_ids": json.dumps(out_cls["heavy_ids"]),
        "recall_host_id": out_cls["recall_host_id"],
        "host_confirmed_list": json.dumps(out_cls["host_confirmed_list"]),
        "recall_received_list": json.dumps(out_cls["recall_received_list"]),
        "stand_down_list": json.dumps(out_cls["stand_down_list"]),
        "peer_recall_confirmed_matrix": json.dumps(out_cls["peer_recall_confirmed_matrix"]),
        "per_robot_final_rates": json.dumps([round(x, 6) for x in out_cls["per_robot_final_rates"]]),
        "host_explored_rate": round(out_cls["host_explored_rate"], 6),
        "team_union_explored_rate": round(out_cls["team_union_explored_rate"], 6),
        "min_ind_explored_rate": round(out_cls["min_ind_explored_rate"], 6),
        "steps": out_cls["steps"],
        "steps_to_host_closure": out_cls["steps_to_host_closure"],
        "recall_propagation_steps": out_cls["recall_propagation_steps"],
        "T95_team": ms["T95_team"],
        "T99_team": ms["T99_team"],
        "T99_first_heavy": ms["T99_first_heavy"],
        "T99_all_heavy": ms["T99_all_heavy"],
        "T99_all_agents": ms["T99_all_agents"],
        "T_first_zero_valid_frontier": ms["T_first_zero_valid_frontier"],
        "T_first_host_confirmation": ms["T_first_host_confirmation"],
        "T_decentralized_done": ms["T_decentralized_done"],
        "T_end": ms["T_end"],
        "T_end_minus_T99_team": ms["T_end_minus_T99_team"],
        "T_end_minus_T99_all_agents": ms["T_end_minus_T99_all_agents"],
        "T_hc_minus_T99_all_agents": ms["T_hc_minus_T99_all_agents"],
        "stall_onset_step": recorder.stall_onset_step,
        "stall_snap_path": stall_snap_path,
        "total_travel_dist": round(out_cls["total_travel_dist"], 2),
        "max_travel_dist": round(out_cls["max_travel_dist"], 2),
        "total_bits": out_cls["total_bits"],
        "bits_per_step": round(out_cls["bits_per_step"], 2),
        "high_bw_sync_pair_steps": out_cls["high_bw_sync_pair_steps"],
        "llm_calls": out_cls["llm_calls"],
        "llm_success_calls": out_cls["llm_success_calls"],
        "llm_fallback_calls": out_cls["llm_fallback_calls"],
        "end_total_vf_heavy": end_vf_heavy,
        "end_total_vf_clusters_heavy": len(heavy_end_cls),
        "end_cnt_F1": f_counts["F1"],
        "end_cnt_F2": f_counts["F2"],
        "end_cnt_F3": f_counts["F3"],
        "end_cnt_F4": f_counts["F4"],
        "end_cnt_F5": f_counts["F5"],
        "end_cnt_F6": f_counts["F6"],
        "end_cnt_F7": f_counts["F7"],
        "end_cnt_F8_secondary": f8_sec,
        "wall_sec": round(wall_s, 2),
    }

    return {
        "episode_row": ep_row,
        "step_rows": recorder.step_rows,
        "robot_audit_rows": robot_audit_rows,
        "cluster_audit_rows": cluster_audit_rows,
        "cluster_track_rows": cluster_track_rows,
        "recall_trace_rows": recorder.recall_trace_rows,
    }


# ---------------------------------------------------------------------------
# Paired Counterfactual Execution (Stage 4: H0 / H1 / H1b / H2)
# ---------------------------------------------------------------------------


def _resolve_meta_map_name(meta: Dict[str, Any]) -> str:
    return str(meta.get("map_name") or meta.get("house_id") or "")


def _save_paired_spatial_npz(
    spatial_dir: str,
    stem: str,
    strategy: str,
    env_b: Any,
    branch_step_start: int,
    out_cls: Dict[str, Any],
) -> None:
    os.makedirs(spatial_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(spatial_dir, f"{stem}__STRAT_{strategy}.npz"),
        ground_truth=env_b.ground_truth,
        team_union_belief=env_b._team_union_belief,
        positions_end=np.asarray(env_b.robot_positions, dtype=np.float32),
        trajectories_json=np.array([json.dumps(env_b.trajectories)], dtype=object),
        branch_step_start=np.array([int(branch_step_start)], dtype=np.int32),
        outcome_class=np.array([str(out_cls["outcome_class"])], dtype=object),
        steps=np.array([int(out_cls["steps"])], dtype=np.int32),
    )


def _run_cf_branch_from_snap(
    snap: Dict[str, Any],
    snap_meta: Dict[str, Any],
    snap_key: str,
    strategy: str,
    policy_net: Any,
    proxy: Optional[ValidationLLMProxy],
    replay_mode: str,
    greedy: bool = True,
    save_spatial_dir: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if proxy is not None:
        proxy.replay_mode = replay_mode
        proxy.record_to_shared_cache = (strategy == "H0_Original")
    env_b = restore_audit_snapshot(snap, proxy=proxy, attach_proxy=(proxy is not None))
    ctrl = CounterfactualInterventionController(env_b, strategy=strategy)
    ctrl.attach()

    start_step = int(env_b.step_count)
    obs = env_b.prepare_step_observations(policy_net=policy_net, device="cpu")
    while not env_b.done:
        actions = choose_actions(env_b, obs, policy_net, greedy=greedy, device="cpu")
        _, done, _ = env_b.step(actions)
        if not done:
            obs = env_b.prepare_step_observations(policy_net=policy_net, device="cpu")

    if proxy is not None:
        proxy.drain_inflight_outcomes()
    ctrl.detach()

    out_cls = classify_episode_outcome(env_b)
    gt_free = env_b.ground_truth == 255
    rem_gt_free = int(np.count_nonzero(gt_free & (env_b._team_union_belief != 255)))
    end_vf_heavy = sum(
        len(env_b.valid_frontiers[r]) for r in out_cls["heavy_ids"]
    )
    if save_spatial_dir:
        _save_paired_spatial_npz(
            spatial_dir=save_spatial_dir,
            stem=snap_key,
            strategy=strategy,
            env_b=env_b,
            branch_step_start=start_step,
            out_cls=out_cls,
        )

    map_name = _resolve_meta_map_name(snap_meta)
    row = {
        "snap_key": snap_key,
        "case_id": snap_meta["case_id"],
        "cohort_tag": snap_meta["cohort_tag"],
        "config": snap_meta["config"],
        "regime": snap_meta["regime"],
        "seed_idx": int(snap_meta["seed_idx"]),
        "map_name": map_name,
        "n_agent": int(snap_meta["n_agent"]),
        "max_steps": int(snap_meta["max_steps"]),
        "trial_id": int(snap_meta["trial_id"]),
        "branch_step_start": start_step,
        "strategy": strategy,
        "replay_mode": replay_mode,
        "outcome_class": out_cls["outcome_class"],
        "success": out_cls["success"],
        "decentralized_done": out_cls["decentralized_done"],
        "premature_closure": out_cls["premature_closure"],
        "any_host_confirmed": out_cls["any_host_confirmed"],
        "confirmed_host_ids": json.dumps(out_cls["confirmed_host_ids"]),
        "host_explored_rate": round(out_cls["host_explored_rate"], 6),
        "team_union_explored_rate": round(out_cls["team_union_explored_rate"], 6),
        "min_ind_explored_rate": round(out_cls["min_ind_explored_rate"], 6),
        "steps": out_cls["steps"],
        "steps_to_host_closure": out_cls["steps_to_host_closure"],
        "recall_propagation_steps": out_cls["recall_propagation_steps"],
        "total_travel_dist": round(out_cls["total_travel_dist"], 2),
        "max_travel_dist": round(out_cls["max_travel_dist"], 2),
        "total_bits": out_cls["total_bits"],
        "llm_calls": out_cls["llm_calls"],
        "remaining_gt_unknown_free_end": rem_gt_free,
        "end_vf_heavy_total": end_vf_heavy,
        "intervention_steps": int(ctrl.telemetry["intervention_steps"]),
        "target_select_count": int(ctrl.telemetry["target_select_count"]),
        "no_candidate_count": int(ctrl.telemetry["no_candidate_count"]),
        "target_arrival_count": int(ctrl.telemetry["target_arrival_count"]),
        "h1b_injected_nodes": int(ctrl.telemetry.get("h1b_injected_nodes", 0)),
        "h2_deactivated_clusters_ever": int(ctrl.telemetry["h2_deactivated_clusters_ever"]),
        "h2_zero_exec_closure_triggered": bool(ctrl.telemetry["h2_zero_exec_closure_triggered"]),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "_final_positions": [(round(float(p[0]), 4), round(float(p[1]), 4)) for p in env_b.robot_positions],
    }
    return row


def run_counterfactual_bundle(
    item: Dict[str, Any],
    policy_net: Any,
    base_llm: Optional[LLMSlowPlanner],
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    snap_path = item["snap_path"]
    building = _resolve_procthor_building(item["building_split"], item["house_id"], limit=180)
    snap, snap_meta = load_portable_snapshot(snap_path, building=building)
    snap_key = os.path.basename(snap_path).replace(".pkl.gz", "")
    replay_mode = str(item["replay_mode"])
    sp_dir = os.path.join(out_dir, "spatial") if (out_dir and item.get("save_spatial", False)) else None

    proxy: Optional[ValidationLLMProxy] = None
    if snap.get("sp_kind") == "proxy" and base_llm is not None:
        shared_cache = dict(snap_meta.get("shared_trace_cache") or {})
        proxy = ValidationLLMProxy(
            base_llm=base_llm,
            replay_mode=replay_mode,
            shared_trace_cache=shared_cache,
            record_to_shared_cache=True,
            force_sync_miss=True,
        )

    parity_row: Optional[Dict[str, Any]] = None
    results: List[Dict[str, Any]] = []

    if "H0_Original" in item["strategies"]:
        r_a1 = _run_cf_branch_from_snap(
            snap, snap_meta, snap_key, "H0_Original", policy_net, proxy, replay_mode, save_spatial_dir=sp_dir
        )
        pos_a1 = r_a1.pop("_final_positions", [])
        results.append(r_a1)
        if item.get("verify_h0_parity", False):
            r_a2 = _run_cf_branch_from_snap(
                snap, snap_meta, snap_key, "H0_Original", policy_net, proxy, replay_mode
            )
            pos_a2 = r_a2.pop("_final_positions", [])
            parity_row = {
                "snap_key": snap_key,
                "case_id": snap_meta["case_id"],
                "replay_mode": replay_mode,
                "exact_steps_match": int(r_a1["steps"]) == int(r_a2["steps"]),
                "exact_outcome_match": r_a1["outcome_class"] == r_a2["outcome_class"],
                "exact_final_pos_match": pos_a1 == pos_a2,
                "exact_final_bits_match": int(r_a1["total_bits"]) == int(r_a2["total_bits"]),
                "steps_A1": int(r_a1["steps"]),
                "steps_A2": int(r_a2["steps"]),
                "outcome_A1": r_a1["outcome_class"],
                "outcome_A2": r_a2["outcome_class"],
                "bits_A1": int(r_a1["total_bits"]),
                "bits_A2": int(r_a2["total_bits"]),
            }

    for strat in item["strategies"]:
        if strat == "H0_Original":
            continue
        r_s = _run_cf_branch_from_snap(
            snap, snap_meta, snap_key, strat, policy_net, proxy, replay_mode, save_spatial_dir=sp_dir
        )
        r_s.pop("_final_positions", None)
        results.append(r_s)

    return {
        "parity_row": parity_row,
        "result_rows": results,
    }


def run_heldout_pair_episode(
    task: Dict[str, Any],
    policy_net: Any,
    base_llm: Optional[LLMSlowPlanner],
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    meta = task["meta"]
    scenario = task["scenario"]
    trial_id = int(task["trial_id"])
    sp_dir = os.path.join(out_dir, "spatial") if (out_dir and task.get("save_spatial", False)) else None
    rows: List[Dict[str, Any]] = []
    stem = f"heldout__{meta['case_id']}__t{trial_id}"
    for strat in task["strategies"]:
        env, proxy, _ = build_env_for_scenario(meta, scenario, base_llm, replay_mode="async")
        ctrl = CounterfactualInterventionController(env, strategy=strat)
        ctrl.attach()
        t0 = time.perf_counter()
        obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")
        while not env.done:
            actions = choose_actions(env, obs, policy_net, greedy=True, device="cpu")
            _, done, _ = env.step(actions)
            if not done:
                obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")
        if proxy is not None:
            proxy.drain_inflight_outcomes()
        ctrl.detach()
        out_cls = classify_episode_outcome(env)
        if sp_dir:
            _save_paired_spatial_npz(
                spatial_dir=sp_dir,
                stem=stem,
                strategy=strat,
                env_b=env,
                branch_step_start=0,
                out_cls=out_cls,
            )
        gt_free = env.ground_truth == 255
        rem_gt_free = int(np.count_nonzero(gt_free & (env._team_union_belief != 255)))
        end_vf_heavy = sum(len(env.valid_frontiers[r]) for r in out_cls["heavy_ids"])
        rows.append(
            {
                "snap_key": stem,
                "case_id": meta["case_id"],
                "cohort_tag": meta["cohort_tag"],
                "config": meta["config"],
                "regime": meta["regime"],
                "seed_idx": int(meta["seed_idx"]),
                "map_name": _resolve_meta_map_name(meta),
                "n_agent": int(meta["n_agent"]),
                "max_steps": int(meta["max_steps"]),
                "trial_id": trial_id,
                "branch_step_start": 0,
                "strategy": strat,
                "replay_mode": "async",
                "outcome_class": out_cls["outcome_class"],
                "success": out_cls["success"],
                "decentralized_done": out_cls["decentralized_done"],
                "premature_closure": out_cls["premature_closure"],
                "any_host_confirmed": out_cls["any_host_confirmed"],
                "confirmed_host_ids": json.dumps(out_cls["confirmed_host_ids"]),
                "host_explored_rate": round(out_cls["host_explored_rate"], 6),
                "team_union_explored_rate": round(out_cls["team_union_explored_rate"], 6),
                "min_ind_explored_rate": round(out_cls["min_ind_explored_rate"], 6),
                "steps": out_cls["steps"],
                "steps_to_host_closure": out_cls["steps_to_host_closure"],
                "recall_propagation_steps": out_cls["recall_propagation_steps"],
                "total_travel_dist": round(out_cls["total_travel_dist"], 2),
                "max_travel_dist": round(out_cls["max_travel_dist"], 2),
                "total_bits": out_cls["total_bits"],
                "llm_calls": out_cls["llm_calls"],
                "remaining_gt_unknown_free_end": rem_gt_free,
                "end_vf_heavy_total": end_vf_heavy,
                "intervention_steps": int(ctrl.telemetry["intervention_steps"]),
                "target_select_count": int(ctrl.telemetry["target_select_count"]),
                "no_candidate_count": int(ctrl.telemetry["no_candidate_count"]),
                "target_arrival_count": int(ctrl.telemetry["target_arrival_count"]),
                "h1b_injected_nodes": int(ctrl.telemetry.get("h1b_injected_nodes", 0)),
                "h2_deactivated_clusters_ever": int(ctrl.telemetry["h2_deactivated_clusters_ever"]),
                "h2_zero_exec_closure_triggered": bool(ctrl.telemetry["h2_zero_exec_closure_triggered"]),
                "wall_sec": round(time.perf_counter() - t0, 2),
            }
        )
    return {"parity_row": None, "result_rows": rows}


# ---------------------------------------------------------------------------
# Task Builders & Parallel Worker Entrypoint
# ---------------------------------------------------------------------------


def build_stage_tasks(
    stage: str,
    n_repeats: int,
    output_dir: str,
    strategies: Sequence[str],
    replay_mode: str,
    snap_dirs: Sequence[str],
    case_ids_filter: Optional[Sequence[str]],
    verify_h0_parity: bool,
    heldout_mode: str = "fresh32",
) -> Tuple[str, List[Dict[str, Any]]]:
    r1_lookup = load_round1_csv_lookup()
    r2_lookup = load_round2_stage4_lookup()
    scenarios = build_eval_scenarios(n_seeds=30, base_seed=4200)
    sc_by_idx = {int(sc["seed_idx"]): sc for sc in scenarios}

    def _mk_task(cfg: str, reg: str, sid: int, tag: str, tid: int) -> Dict[str, Any]:
        sc = copy.deepcopy(sc_by_idx[int(sid)])
        sc["building"] = None
        r1 = r1_lookup.get((cfg, reg, int(sid)), {})
        r2 = r2_lookup.get((cfg, reg, int(sid)), {})
        cid = f"{cfg.replace('-', '')}_{reg}_s{int(sid)}_{sc['map_name']}"
        meta = {
            "case_id": cid,
            "cohort_tag": tag,
            "config": cfg,
            "regime": reg,
            "seed_idx": int(sid),
            "seed": int(sc["seed"]),
            "map_name": sc["map_name"],
            "n_agent": int(sc["n_agent"]),
            "max_steps": int(sc["max_steps"]),
            "r1_csv_premature": r1.get("premature_closure", "unknown"),
            "r1_csv_host_exp": float(r1["host_explored_rate"]) if r1 else None,
            "r2_outcome_class": r2.get("baseline_termination_reason", "unknown"),
            "r2_host_exp": float(r2["baseline_host_exp"]) if r2 and r2.get("baseline_host_exp") else None,
        }
        return {"stage": stage, "meta": meta, "scenario": sc, "trial_id": tid}

    tasks: List[Dict[str, Any]] = []
    if stage == "smoke":
        subdir = "smoke"
        for cfg, reg, sid, tag in PRIORITY1_TIMEOUT_SPECS[:1] + [PRIORITY1_TIMEOUT_SPECS[3]]:
            tasks.append(_mk_task(cfg, reg, sid, f"smoke_{tag}", 1))

    elif stage == "priority":
        subdir = "priority_repeats"
        for cfg, reg, sid, tag in PRIORITY1_TIMEOUT_SPECS:
            for t in range(1, int(n_repeats) + 1):
                tasks.append(_mk_task(cfg, reg, sid, tag, t))

    elif stage == "full_timeout":
        subdir = "full_timeout"
        for cfg, reg, sid, tag in PRIORITY2_TIMEOUT_SPECS:
            for t in range(1, int(n_repeats) + 1):
                tasks.append(_mk_task(cfg, reg, sid, tag, t))

    elif stage == "controls":
        subdir = "controls"
        specs = CONTROL_NORMAL_SPECS + CONTROL_PREMATURE_SPECS + CONTROL_RECALL_TIMEOUT_SPECS + CONTROL_REGRESSION_SPECS
        for cfg, reg, sid, tag in specs:
            tasks.append(_mk_task(cfg, reg, sid, tag, 1))

    elif stage == "recall":
        subdir = "recall_audit"
        for cfg, reg, sid, tag in CONTROL_RECALL_TIMEOUT_SPECS:
            for t in range(1, int(n_repeats) + 1):
                tasks.append(_mk_task(cfg, reg, sid, tag, t))

    elif stage == "counterfactual":
        subdir = "counterfactual"
        search_dirs = list(snap_dirs) if snap_dirs else [
            os.path.join(output_dir, "priority_repeats", "snapshots"),
            os.path.join(output_dir, "full_timeout", "snapshots"),
            os.path.join(output_dir, "controls", "snapshots"),
        ]
        seen_paths: Set[str] = set()
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".pkl.gz"):
                    continue
                full_p = os.path.join(d, fn)
                if full_p in seen_paths:
                    continue
                seen_paths.add(full_p)
                # Peek metadata cleanly
                import gzip
                import pickle
                with gzip.open(full_p, "rb") as f:
                    pl = pickle.load(f)
                smeta = pl["meta"]
                snap_k = fn.replace(".pkl.gz", "")
                tasks.append(
                    {
                        "stage": "counterfactual",
                        "snap_path": full_p,
                        "snap_key": snap_k,
                        "building_split": smeta["building_split"],
                        "house_id": smeta["house_id"],
                        "meta": smeta,
                        "strategies": list(strategies),
                        "replay_mode": replay_mode,
                        "verify_h0_parity": bool(verify_h0_parity and int(smeta.get("trial_id", 1)) == 1),
                    }
                )
        # Prioritize timeout cases before normal controls for immediate telemetry visibility
        ep_outcome_map: Dict[str, str] = {}
        for sub_name in ("priority_repeats", "full_timeout", "controls"):
            ep_p = os.path.join(output_dir, sub_name, "episode_summary.csv")
            if os.path.isfile(ep_p):
                with open(ep_p, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        ep_outcome_map[row["snapshot_id"]] = row["outcome_class"]
        def _cf_sort_key(t_item: Dict[str, Any]) -> Tuple[int, str]:
            sid_p = f"{t_item['meta']['case_id']}__t{t_item['meta']['trial_id']}"
            oc = ep_outcome_map.get(sid_p, "")
            pri = 0 if oc == "no_host_confirmation_timeout" else (1 if "timeout" in oc else 2)
            return (pri, sid_p)
        tasks.sort(key=_cf_sort_key)
        # Verify H0 parity cleanly on up to 5 distinct canonical maps (P1 + regression)
        # and save paired spatial trajectories on the first 6 timeout/regression bundles for Fig 5
        parity_maps: Set[str] = set()
        spatial_cnt = 0
        for t_item in tasks:
            m_name = _resolve_meta_map_name(t_item["meta"])
            tid_i = int(t_item["meta"].get("trial_id", 1))
            is_canon = m_name in ("val_00277", "test_00045", "val_00012", "test_00032", "val_00212")
            t_item["verify_h0_parity"] = bool(
                verify_h0_parity and tid_i == 1 and is_canon and m_name not in parity_maps
            )
            if t_item["verify_h0_parity"]:
                parity_maps.add(m_name)
            t_item["save_spatial"] = bool(tid_i == 1 and is_canon and spatial_cnt < 6)
            if t_item["save_spatial"]:
                spatial_cnt += 1

    elif stage == "heldout":
        subdir = "heldout_validation"
        if heldout_mode == "fresh32":
            # 8 completely untouched ProcTHOR houses beyond seeds 0..29 (zero overlap with R1/R2/R3)
            sc_ext = build_eval_scenarios(n_seeds=60, base_seed=4200)
            seen_0_29 = {sc["map_name"] for sc in scenarios}
            fresh_scs: List[Dict[str, Any]] = []
            used_names = set(seen_0_29)
            for sc in sc_ext[30:]:
                if sc["map_name"] not in used_names:
                    used_names.add(sc["map_name"])
                    fresh_scs.append(sc)
                if len(fresh_scs) >= 8:
                    break
            for idx_r, reg in enumerate(("ideal", "range_25m", "range_12m_drop50", "range_8m_blackout30")):
                for idx_s, sc_raw in enumerate(fresh_scs):
                    sc = copy.deepcopy(sc_raw)
                    sc["building"] = None
                    cid = f"Ours_{reg}_s{int(sc['seed_idx'])}_{sc['map_name']}"
                    meta = {
                        "case_id": cid,
                        "cohort_tag": "stage5_heldout_fresh",
                        "config": "Ours",
                        "regime": reg,
                        "seed_idx": int(sc["seed_idx"]),
                        "seed": int(sc["seed"]),
                        "map_name": sc["map_name"],
                        "n_agent": int(sc["n_agent"]),
                        "max_steps": int(sc["max_steps"]),
                        "r1_csv_premature": "fresh",
                        "r1_csv_host_exp": None,
                        "r2_outcome_class": "fresh",
                        "r2_host_exp": None,
                    }
                    tasks.append(
                        {
                            "stage": "heldout",
                            "meta": meta,
                            "scenario": sc,
                            "trial_id": 1,
                            "strategies": list(strategies),
                            "save_spatial": bool(idx_s < 2),
                        }
                    )
        else:
            from scripts.diagnose_closure_mechanism import load_cohort_and_scenarios
            r1_seen_maps = {
                m["map_name"]
                for m, _ in load_cohort_and_scenarios(os.path.join(_PROJECT_ROOT, "results_v2", "eval_episodes.csv"))
            }
            for reg in ("ideal", "range_25m", "range_12m_drop50", "range_8m_blackout30"):
                for sid in range(30):
                    sc = sc_by_idx[sid]
                    if sc["map_name"] in r1_seen_maps:
                        continue
                    t = _mk_task("Ours", reg, sid, "stage5_heldout_unseen", 1)
                    t["strategies"] = list(strategies)
                    tasks.append(t)
    else:
        raise ValueError(f"Unsupported stage: {stage}")

    if case_ids_filter:
        tasks = [
            t
            for t in tasks
            if any(t["meta"]["case_id"].startswith(pref) for pref in case_ids_filter)
        ]

    return subdir, tasks


def _make_base_llm(url: str, model: str) -> LLMSlowPlanner:
    spec = LLM_ABLATION_SPECS["Ours"]
    return LLMSlowPlanner(
        base_url=url,
        model_name=model,
        timeout_sec=45.0,
        temperature=0.0,
        max_tokens=420,
        allow_rendezvous=bool(spec["allow_rendezvous"]),
        allow_closure_rdv=bool(spec["allow_closure_rdv"]),
        use_forecast_mode_mod=bool(spec["use_forecast_mode_mod"]),
        use_guided_json=True,
        enable_tom_packet=True,
    )


def _worker_exec(item: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    policy_net = _load_fs_policy(item["checkpoint"])
    base_llm = _make_base_llm(item["vllm_url"], item["vllm_model"])
    try:
        st = item["task"]["stage"]
        if st == "counterfactual":
            return run_counterfactual_bundle(item["task"], policy_net, base_llm, out_dir=item["out_dir"])
        if st == "heldout":
            return run_heldout_pair_episode(item["task"], policy_net, base_llm, out_dir=item["out_dir"])
        return run_single_audit_episode(item["task"], policy_net, base_llm, out_dir=item["out_dir"])
    finally:
        base_llm._loop_thread.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-3 Incomplete Closure & Residual Frontier Audit Runner")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["smoke", "priority", "full_timeout", "controls", "recall", "counterfactual", "heldout"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"))
    parser.add_argument("--output-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_timeout_audit"))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--strategies", nargs="+", default=["H0_Original", "H1_ResidualTarget", "H1b_BeliefViewpoint"])
    parser.add_argument("--replay-mode", type=str, default="controlled", choices=["controlled", "async"])
    parser.add_argument("--heldout-mode", type=str, default="fresh32", choices=["fresh32", "unseen84"])
    parser.add_argument("--snap-dirs", nargs="+", default=[])
    parser.add_argument("--case-ids", nargs="+", default=[])
    parser.add_argument("--no-parity", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    subdir, raw_tasks = build_stage_tasks(
        stage=args.stage,
        n_repeats=args.n_repeats,
        output_dir=args.output_dir,
        strategies=args.strategies,
        replay_mode=args.replay_mode,
        snap_dirs=args.snap_dirs,
        case_ids_filter=args.case_ids,
        verify_h0_parity=(not args.no_parity),
        heldout_mode=args.heldout_mode,
    )
    out_sub = os.path.join(args.output_dir, subdir)
    os.makedirs(out_sub, exist_ok=True)

    is_cf = args.stage in ("counterfactual", "heldout")
    if is_cf:
        done_keys: Set[Tuple[str, str]] = set()
        res_csv = os.path.join(out_sub, "counterfactual_results.csv")
        par_csv = os.path.join(out_sub, "counterfactual_parity.csv")
        if args.resume and os.path.isfile(res_csv):
            with open(res_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    done_keys.add((r["snap_key"], r["strategy"]))
        pending = []
        for t in raw_tasks:
            sk = t.get("snap_key") or f"heldout__{t['meta']['case_id']}__t{t['trial_id']}"
            rem_strats = [s for s in t["strategies"] if (sk, s) not in done_keys]
            if rem_strats:
                t_c = dict(t)
                t_c["strategies"] = rem_strats
                pending.append(t_c)
    else:
        ep_csv = os.path.join(out_sub, "episode_summary.csv")
        st_csv = os.path.join(out_sub, "step_telemetry.csv")
        ra_csv = os.path.join(out_sub, "robot_snapshot_audit.csv")
        rc_csv = os.path.join(out_sub, "residual_cluster_audit.csv")
        ct_csv = os.path.join(out_sub, "cluster_tracks.csv")
        rt_csv = os.path.join(out_sub, "recall_step_trace.csv")

        done_snaps: Set[str] = set()
        if args.resume and os.path.isfile(ep_csv):
            with open(ep_csv, "r", encoding="utf-8") as f:
                done_snaps = {r["snapshot_id"] for r in csv.DictReader(f)}
        pending = [
            t
            for t in raw_tasks
            if f"{t['meta']['case_id']}__t{t['trial_id']}" not in done_snaps
        ]

    if not pending:
        print(f"[audit] Stage {args.stage}: nothing left to run.", flush=True)
        return

    served_model = _check_vllm_health(args.vllm_url, args.vllm_model)
    print(f"[audit] Stage={args.stage} pending={len(pending)} workers={args.workers} model={served_model}", flush=True)

    work_items = [
        {
            "task": t,
            "checkpoint": args.checkpoint,
            "out_dir": out_sub,
            "vllm_url": args.vllm_url,
            "vllm_model": served_model,
        }
        for t in pending
    ]

    def _flush_result(res: Dict[str, Any], idx: int, total: int) -> None:
        if is_cf:
            if res.get("parity_row"):
                _append_csv_rows(par_csv, COUNTERFACTUAL_PARITY_FIELDS, [res["parity_row"]])
            _append_csv_rows(res_csv, COUNTERFACTUAL_RESULT_FIELDS, res["result_rows"])
            r0 = res["result_rows"][0] if res["result_rows"] else {}
            print(
                f"  [{idx}/{total}] cf {r0.get('case_id', '')} n_branches={len(res['result_rows'])} wall={r0.get('wall_sec', 0)}s",
                flush=True,
            )
        else:
            ep = res["episode_row"]
            _append_csv_rows(ep_csv, EPISODE_AUDIT_FIELDS, [ep])
            _append_csv_rows(st_csv, STEP_TELEMETRY_FIELDS, res["step_rows"])
            _append_csv_rows(ra_csv, ROBOT_AUDIT_FIELDS, res["robot_audit_rows"])
            _append_csv_rows(rc_csv, RESIDUAL_CLUSTER_FIELDS, res["cluster_audit_rows"])
            _append_csv_rows(ct_csv, CLUSTER_TRACK_FIELDS, res["cluster_track_rows"])
            if res["recall_trace_rows"]:
                _append_csv_rows(rt_csv, RECALL_TRACE_FIELDS, res["recall_trace_rows"])
            print(
                f"  [{idx}/{total}] {ep['snapshot_id']} -> {ep['outcome_class']} "
                f"steps={ep['steps']} host={ep['host_explored_rate']:.4f} "
                f"min_ind={ep['min_ind_explored_rate']:.4f} end_vf_h={ep['end_total_vf_heavy']} "
                f"(wall={ep['wall_sec']}s)",
                flush=True,
            )

    t_all = time.perf_counter()
    if args.workers <= 1:
        policy_net = _load_fs_policy(args.checkpoint)
        base_llm = _make_base_llm(args.vllm_url, served_model)
        try:
            for idx, item in enumerate(work_items, 1):
                st = item["task"]["stage"]
                if st == "counterfactual":
                    r_out = run_counterfactual_bundle(item["task"], policy_net, base_llm, out_dir=out_sub)
                elif st == "heldout":
                    r_out = run_heldout_pair_episode(item["task"], policy_net, base_llm, out_dir=out_sub)
                else:
                    r_out = run_single_audit_episode(item["task"], policy_net, base_llm, out_dir=out_sub)
                _flush_result(r_out, idx, len(work_items))
        finally:
            base_llm._loop_thread.close()
    else:
        ctx = mp.get_context("spawn")
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            futs = [ex.submit(_worker_exec, it) for it in work_items]
            for fut in as_completed(futs):
                done_cnt += 1
                try:
                    res_out = fut.result()
                    _flush_result(res_out, done_cnt, len(work_items))
                except Exception as exc:
                    import traceback
                    print(f"  [{done_cnt}/{len(work_items)}] WORKER ERROR: {exc}\n{traceback.format_exc()}", flush=True)

    print(f"[audit] Stage {args.stage} finished in {time.perf_counter() - t_all:.1f}s -> {out_sub}", flush=True)


if __name__ == "__main__":
    main()
