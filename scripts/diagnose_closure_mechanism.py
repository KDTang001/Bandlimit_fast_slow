"""Main diagnostic & paired counterfactual experiment script for distributed closure.

Reads held-out ProcTHOR-10K scenarios & results_v2 baseline metadata (strictly
read-only), replays episodes with live vLLM / HeuristicSlowPlanner to capture
pre-closure (T_c - 5 .. T_c - 1), at-closure (T_c pre- and post-graph update),
and terminal (T_end) metrics, renders per-case spatial diagnostics, and branches
from the identical T_c snapshot into 5 paired counterfactual strategies:
  A. Original       (normal closure & recall sweep)
  B. Delay-10       (suppress closure/recall for up to 10 steps under original policy)
  C. Max-Utility    (steer toward reachable unvisited max raw node_utility node)
  D. Utility-Dist   (steer toward reachable unvisited max u/(1+d/80) node)
  E. Residual-Pocket(Zero-GT belief interior unknown pocket + fresh LOS + dist)

Usage:
  python scripts/diagnose_closure_mechanism.py --smoke 2
  python scripts/diagnose_closure_mechanism.py --resume
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OpenMP before importing numpy/scipy/torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import json
import math
import multiprocessing as mp
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

torch.set_num_threads(1)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import FSConfig  # noqa: E402
from env.fs_env import FastSlowEnv  # noqa: E402
from graph import Graph  # noqa: E402
from node import Node  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner  # noqa: E402
from planner.mock_slow_planner import HeuristicSlowPlanner, SlowPlan  # noqa: E402
from planner.reflection_manager import ReflectionManager  # noqa: E402
from scripts.closure_diag_utils import (  # noqa: E402
    measure_robot_snapshot,
    pt_tuple,
    render_case_diagnostic_figure,
    score_counterfactual_candidates,
)
from train_and_eval.eval_comm_stress import (  # noqa: E402
    LLM_ABLATION_SPECS,
    _check_vllm_health,
    _load_fs_policy,
    _resolve_procthor_building,
    build_eval_scenarios,
)


# Curated 18-case diagnostic cohort covering all 4 Ours premature failures,
# 12 matched n=4 Ours normal completions across all 3 intervals & 4 regimes,
# plus 2 Heuristic-FS ideal reference cases.
DEFAULT_COHORT_SPECS: List[Tuple[str, str, int, str]] = [
    # (config, regime, seed_idx, cohort_tag)
    # 4 Ours premature cases
    ("Ours", "ideal", 29, "ours_premature"),             # val_00278, 98.71%
    ("Ours", "range_25m", 9, "ours_premature"),          # val_00115, 98.78%
    ("Ours", "range_12m_drop50", 25, "ours_premature"),  # val_00277, 98.90%
    ("Ours", "range_8m_blackout30", 25, "ours_premature"),  # val_00277, 98.51%
    # 4 Ours normal [99.00%, 99.30%)
    ("Ours", "ideal", 1, "ours_normal_990_993"),         # val_00037, 99.00%
    ("Ours", "range_25m", 13, "ours_normal_990_993"),    # val_00167, 99.07%
    ("Ours", "range_12m_drop50", 13, "ours_normal_990_993"),  # val_00167, 99.16%
    ("Ours", "range_8m_blackout30", 13, "ours_normal_990_993"),  # val_00167, 99.04%
    # 4 Ours normal [99.30%, 99.60%)
    ("Ours", "ideal", 23, "ours_normal_993_996"),        # test_00153, 99.52%
    ("Ours", "range_25m", 29, "ours_normal_993_996"),    # val_00278, 99.59% (paired w/ ideal prem)
    ("Ours", "range_12m_drop50", 1, "ours_normal_993_996"),  # val_00037, 99.45%
    ("Ours", "range_8m_blackout30", 5, "ours_normal_993_996"),  # val_00104, 99.49%
    # 4 Ours normal [99.60%, 100%]
    ("Ours", "ideal", 9, "ours_normal_996_100"),         # val_00115, 99.76% (paired w/ r25m prem)
    ("Ours", "range_25m", 25, "ours_normal_996_100"),    # val_00277, 99.68% (paired w/ drop/blk prem)
    ("Ours", "range_12m_drop50", 3, "ours_normal_996_100"),  # test_00031, 99.70%
    ("Ours", "range_8m_blackout30", 29, "ours_normal_996_100"),  # val_00278, 99.78%
    # 2 Heuristic-FS ideal references
    ("Heuristic-FS", "ideal", 11, "hfs_ref_premature"),  # test_00063, 98.38%
    ("Heuristic-FS", "ideal", 1, "hfs_ref_normal"),      # val_00037, 99.42%
]


EPISODE_MEAS_FIELDS: List[str] = [
    "case_id",
    "config",
    "regime",
    "seed_idx",
    "seed",
    "map_name",
    "n_agent",
    "max_steps",
    "cohort_tag",
    "csv_host_explored_rate",
    "csv_union_explored_rate",
    "csv_premature_closure",
    "csv_steps_to_host_closure",
    "csv_steps",
    "replay_triggered_closure",
    "replay_class",
    "replay_matches_csv_class",
    "replay_host_id",
    "replay_T_c",
    "replay_T_end",
    "replay_final_host_exp",
    "replay_final_union_exp",
    "replay_final_min_ind_exp",
    "replay_final_premature",
    "replay_llm_calls",
    "replay_llm_success",
    "replay_llm_fallback",
    "stage",
    "step",
    "host_explored_rate",
    "team_union_explored_rate",
    "min_ind_explored_rate",
    "unsynced_peers_cnt",
    "raw_frontier_count",
    "valid_frontier_count",
    "raw_clusters",
    "valid_clusters",
    "rej_wall_clearance_clusters",
    "rej_small_pocket_raw_clusters",
    "rej_exterior_hull_clusters",
    "rej_small_int_pocket_clusters",
    "belief_int_unk_blocks",
    "belief_elig_int_blocks",
    "belief_largest_elig_int_pocket_blocks",
    "all_n_nodes",
    "all_cached_u_gt0",
    "all_cached_u_ge3",
    "all_cached_u_ge5",
    "all_cached_u_ge8",
    "all_cached_u_ge10",
    "all_cached_u_max",
    "all_cached_u_mean_all",
    "all_cached_u_mean_pos",
    "all_cached_u_sum",
    "all_cached_u_p90_all",
    "all_cached_u_p90_pos",
    "all_cached_dedup_fr",
    "all_cached_reach_u_gt0",
    "all_cached_unreach_u_gt0",
    "all_cached_reach_unvis_u_gt0",
    "all_cached_reach_dedup_fr",
    "all_cached_min_dist_u_gt0",
    "all_cached_mean_dist_u_gt0",
    "all_cached_dist_to_max_u",
    "all_fresh_u_gt0",
    "all_fresh_u_max",
    "all_fresh_u_sum",
    "all_fresh_dedup_fr",
    "all_fresh_reach_u_gt0",
    "all_fresh_reach_dedup_fr",
    "all_fresh_raw_geom_u_gt0",
    "all_fresh_raw_geom_u_max",
    "all_stale_pos_to_zero_cnt",
    "all_stale_abs_diff_sum",
    "gg_n_nodes",
    "gg_cached_u_gt0",
    "gg_cached_u_ge3",
    "gg_cached_u_ge5",
    "gg_cached_u_max",
    "gg_cached_u_mean_pos",
    "gg_cached_u_sum",
    "gg_cached_u_p90_pos",
    "gg_cached_dedup_fr",
    "gg_cached_reach_u_gt0",
    "gg_fresh_u_gt0",
    "gg_fresh_u_max",
    "gg_fresh_dedup_fr",
    "gg_stale_pos_to_zero_cnt",
    "comm_count",
    "comm_pos_util_cnt",
    "comm_sum_total_utility",
    "comm_max_total_utility",
    "comm_sum_frontier_count",
    "comm_sum_valid_frontier_count",
    "comm_sync_pos_util_cnt",
    "comm_sync_sum_total_utility",
    "comm_sync_sum_valid_frontier_count",
    "gt_rem_host_free_px",
    "gt_rem_host_free_m2",
    "gt_rem_team_free_px",
    "gt_rem_team_free_m2",
    "gt_host_unsynced_free_px",
    "gt_host_unsynced_free_m2",
    "gt_num_components",
    "gt_num_components_ge16px",
    "gt_largest_comp_px",
    "gt_largest_comp_m2",
    "gt_largest_comp_category",
    "gt_wall_sliver_px",
    "gt_doorway_px",
    "gt_small_room_px",
    "gt_large_area_px",
    "top_E_score",
    "top_E_pocket_int_blocks",
    "top_E_d_geo",
    "top_D_score",
    "top_C_score",
]


COUNTERFACTUAL_FIELDS: List[str] = [
    "case_id",
    "config",
    "regime",
    "seed_idx",
    "seed",
    "map_name",
    "cohort_tag",
    "replay_class",
    "T_c",
    "host_id",
    "host_exp_at_Tc",
    "union_exp_at_Tc",
    "strategy",
    "horizon_k",
    "phase",
    "step_now",
    "extra_steps",
    "host_exp",
    "union_exp",
    "min_ind_exp",
    "host_delta_pp",
    "union_delta_pp",
    "host_total_new_gt_free_px",
    "host_scan_new_gt_free_px",
    "host_sync_only_gt_free_px",
    "host_genuine_team_new_px",
    "team_union_new_gt_free_px",
    "reached_99_host",
    "reached_99_union",
    "recovered_from_premature",
    "normal_regressed_below_99",
    "extra_dist_host",
    "extra_dist_team",
    "extra_comm_bits",
    "extra_comm_mb",
    "valid_frontiers_now",
    "valid_frontiers_reappeared_ever",
    "had_valid_candidate",
    "candidate_switches",
    "target_node_x",
    "target_node_y",
    "target_d_geo_init",
    "target_u_cached_init",
    "target_score_init",
    "dist_to_target_at_end",
    "reached_any_target",
    "post_release_closure_step",
    "post_release_stop_step",
    "post_release_host_exp",
    "post_release_union_exp",
    "post_release_min_ind_exp",
    "post_release_99_host",
    "wall_sec",
]


# ---------------------------------------------------------------------------
# Snapshot Serialization & Counterfactual Helpers
# ---------------------------------------------------------------------------


_IMMUTABLE_ENV_ATTRS: Tuple[str, ...] = (
    "building",
    "ground_truth",
    "_gt_room_grid",
    "_gt_shield_grid",
    "_gt_hazard_grid",
    "_rf_attenuation_grid",
    "start_xy",
    "_gt_hazard_counts",
)


def _fast_clone_graph(g: Optional[Graph]) -> Optional[Graph]:
    if g is None:
        return None
    ng = Graph()
    ng.nodes = set(g.nodes)
    ng.edges = {u: dict(nbrs) for u, nbrs in g.edges.items()}
    return ng


def _fast_clone_nodes_list(nl: Optional[List[Node]]) -> List[Node]:
    if not nl:
        return []
    out: List[Node] = []
    for n_obj in nl:
        n2 = object.__new__(Node)
        n2.coords = n_obj.coords.copy() if hasattr(n_obj.coords, "copy") else n_obj.coords
        n2.observable_frontiers = set(n_obj.observable_frontiers)
        n2.sensor_range = n_obj.sensor_range
        n2.utility = n_obj.utility
        n2.zero_utility_node = n_obj.zero_utility_node
        out.append(n2)
    return out


def _snapshot_env(env: FastSlowEnv, include_comm_log: bool = True, copy_nodes_list: bool = True) -> Dict[str, Any]:
    """Deep-copy mutable FastSlowEnv state safely and fast (sharing immutable GT/Edges)."""
    saved_sp = env.slow_planner
    saved_llm_states = None
    is_llm = isinstance(saved_sp, LLMSlowPlanner)
    if is_llm:
        with saved_sp._lock:
            saved_llm_states = copy.deepcopy(saved_sp._runtime_states)
        env.slow_planner = None

    saved_last_obs = env._last_prepared_obs
    env._last_prepared_obs = None

    saved_imm: Dict[str, Any] = {}
    for attr in _IMMUTABLE_ENV_ATTRS:
        if hasattr(env, attr):
            saved_imm[attr] = getattr(env, attr)
            setattr(env, attr, None)

    saved_gg: List[Dict[str, Any]] = []
    for gg in env.graph_generators:
        saved_gg.append(
            {
                "uni": gg.uniform_points,
                "lf": gg._los_free_cache,
                "lw": gg._los_wall_cache,
                "g": gg.graph,
                "gg": gg.global_graph,
                "nl": gg.nodes_list,
            }
        )
        gg.uniform_points = None
        gg.graph = None
        gg.global_graph = None
        gg.nodes_list = None
        if not include_comm_log:
            gg._los_free_cache = None
            gg._los_wall_cache = None

    saved_step_log = None
    if not include_comm_log and hasattr(env.comm_channel, "step_bits_log"):
        saved_step_log = env.comm_channel.step_bits_log
        env.comm_channel.step_bits_log = []

    try:
        env_clone = copy.deepcopy(env)
    finally:
        env.slow_planner = saved_sp
        env._last_prepared_obs = saved_last_obs
        for attr, val in saved_imm.items():
            setattr(env, attr, val)
            setattr(env_clone, attr, val)
        for idx, gg in enumerate(env.graph_generators):
            sv = saved_gg[idx]
            gg.uniform_points = sv["uni"]
            gg._los_free_cache = sv["lf"]
            gg._los_wall_cache = sv["lw"]
            gg.graph = sv["g"]
            gg.global_graph = sv["gg"]
            gg.nodes_list = sv["nl"]

            cgg = env_clone.graph_generators[idx]
            cgg.uniform_points = sv["uni"]
            cgg.graph = _fast_clone_graph(sv["g"])
            cgg.global_graph = _fast_clone_graph(sv["gg"])
            cgg.nodes_list = _fast_clone_nodes_list(sv["nl"]) if copy_nodes_list else []
            if not include_comm_log:
                cgg._los_free_cache = set()
                cgg._los_wall_cache = set()
        if saved_step_log is not None:
            env.comm_channel.step_bits_log = saved_step_log

    return {
        "env_clone": env_clone,
        "is_llm": is_llm,
        "llm_runtime_states": saved_llm_states,
        "direct_submit_step": copy.deepcopy(getattr(env, "_direct_submit_step", {})),
        "pending_direct_force": copy.deepcopy(getattr(env, "_pending_direct_force", {})),
    }


def _restore_snapshot_env(
    snap: Dict[str, Any],
    shared_llm_planner: Optional[LLMSlowPlanner],
    attach_llm: bool = True,
) -> FastSlowEnv:
    """Restore an independent branch FastSlowEnv from snap without recursive Graph/Node deepcopy."""
    src_env = snap["env_clone"]
    saved_imm: Dict[str, Any] = {}
    for attr in _IMMUTABLE_ENV_ATTRS:
        if hasattr(src_env, attr):
            saved_imm[attr] = getattr(src_env, attr)
            setattr(src_env, attr, None)
    saved_gg: List[Dict[str, Any]] = []
    for gg in src_env.graph_generators:
        saved_gg.append({"uni": gg.uniform_points, "g": gg.graph, "gg": gg.global_graph, "nl": gg.nodes_list})
        gg.uniform_points = None
        gg.graph = None
        gg.global_graph = None
        gg.nodes_list = None
    try:
        env_b: FastSlowEnv = copy.deepcopy(src_env)
    finally:
        for attr, val in saved_imm.items():
            setattr(src_env, attr, val)
            setattr(env_b, attr, val)
        for idx, gg in enumerate(src_env.graph_generators):
            sv = saved_gg[idx]
            gg.uniform_points = sv["uni"]
            gg.graph = sv["g"]
            gg.global_graph = sv["gg"]
            gg.nodes_list = sv["nl"]

            bgg = env_b.graph_generators[idx]
            bgg.uniform_points = sv["uni"]
            bgg.graph = _fast_clone_graph(sv["g"])
            bgg.global_graph = _fast_clone_graph(sv["gg"])
            bgg.nodes_list = _fast_clone_nodes_list(sv["nl"]) if attach_llm or sv["nl"] else []

    if snap["is_llm"] and attach_llm:
        assert shared_llm_planner is not None
        shared_llm_planner.reset()
        if snap["llm_runtime_states"] is not None:
            with shared_llm_planner._lock:
                shared_llm_planner._runtime_states = copy.deepcopy(snap["llm_runtime_states"])
        env_b.slow_planner = shared_llm_planner
    env_b._direct_submit_step = copy.deepcopy(snap["direct_submit_step"])
    env_b._pending_direct_force = copy.deepcopy(snap["pending_direct_force"])
    # Ensure closure flags & done reflect pre-closure T_c anchor cleanly
    for r in range(env_b.n_agent):
        env_b.host_confirmed[r] = False
        env_b.stand_down[r] = False
    env_b.done = False
    return env_b


def choose_actions(
    env: FastSlowEnv,
    obs_list: List[Dict[str, Any]],
    policy_net: Any,
    greedy: bool = True,
    device: str = "cpu",
) -> List[int]:
    actions: List[int] = []
    stand_down_before = list(env.stand_down)
    for i in range(env.n_agent):
        if stand_down_before[i]:
            actions.append(0)
            continue
        ob = obs_list[i]
        enh, state_feat = ob["cached_encoded"]
        edge_in = torch.from_numpy(ob["edge_inputs"]).unsqueeze(0).to(device)
        edge_pad = torch.from_numpy(ob["edge_padding_mask"]).unsqueeze(0).to(device)
        cur_idx = torch.from_numpy(ob["current_index"]).unsqueeze(0).to(device)
        f_co_n = torch.from_numpy(ob["f_co_neighbors"]).unsqueeze(0).to(device)
        coop_m = torch.from_numpy(ob["coop_padding_mask"]).unsqueeze(0).to(device)
        with torch.no_grad():
            logp = policy_net.decode_with_coop(
                enhanced_node_feature=enh,
                current_state_feature=state_feat,
                edge_inputs=edge_in,
                edge_padding_mask=edge_pad,
                f_co_neighbors=f_co_n,
                coop_padding_mask=coop_m,
                current_index=cur_idx,
            )
        if greedy:
            act = int(torch.argmax(logp, dim=-1).item())
        else:
            probs = logp.exp().clamp(min=0.0)
            act = int(torch.multinomial(probs, 1).item()) if float(probs.sum().item()) > 0 else 0
        actions.append(act)
    return actions


def _flatten_meas_row(
    case_meta: Dict[str, Any],
    replay_summary: Dict[str, Any],
    m: Dict[str, Any],
) -> Dict[str, Any]:
    an = m["all_nodes"]
    ac = an["cached"]
    af = an["fresh_masked"]
    ar = an["fresh_raw_geom"]
    gn = m["global_graph"]
    gc = gn["cached"]
    gf = gn["fresh_masked"]
    cc = m["comm_cached"]
    cs = m["comm_fresh_sync"] or cc
    cbr = m["cluster_counts_by_reason"]
    gt = m["gt_audit"] or {}
    abt = gt.get("area_by_type_px", {})
    top_e = m.get("top_E") or {}
    top_d = m.get("top_D") or {}
    top_c = m.get("top_C") or {}

    return {
        "case_id": case_meta["case_id"],
        "config": case_meta["config"],
        "regime": case_meta["regime"],
        "seed_idx": case_meta["seed_idx"],
        "seed": case_meta["seed"],
        "map_name": case_meta["map_name"],
        "n_agent": case_meta["n_agent"],
        "max_steps": case_meta["max_steps"],
        "cohort_tag": case_meta["cohort_tag"],
        "csv_host_explored_rate": case_meta["csv_host_explored_rate"],
        "csv_union_explored_rate": case_meta["csv_union_explored_rate"],
        "csv_premature_closure": case_meta["csv_premature_closure"],
        "csv_steps_to_host_closure": case_meta["csv_steps_to_host_closure"],
        "csv_steps": case_meta["csv_steps"],
        "replay_triggered_closure": replay_summary["triggered_closure"],
        "replay_class": replay_summary["replay_class"],
        "replay_matches_csv_class": replay_summary["replay_matches_csv_class"],
        "replay_host_id": replay_summary["host_id"],
        "replay_T_c": replay_summary["T_c"],
        "replay_T_end": replay_summary["T_end"],
        "replay_final_host_exp": replay_summary["final_host_exp"],
        "replay_final_union_exp": replay_summary["final_union_exp"],
        "replay_final_min_ind_exp": replay_summary["final_min_ind_exp"],
        "replay_final_premature": replay_summary["final_premature"],
        "replay_llm_calls": replay_summary["llm_calls"],
        "replay_llm_success": replay_summary["llm_success"],
        "replay_llm_fallback": replay_summary["llm_fallback"],
        "stage": m["stage"],
        "step": m["step"],
        "host_explored_rate": m["host_explored_rate"],
        "team_union_explored_rate": m["team_union_explored_rate"],
        "min_ind_explored_rate": m["min_ind_explored_rate"],
        "unsynced_peers_cnt": m["unsynced_peers_cnt"],
        "raw_frontier_count": m["raw_frontier_count"],
        "valid_frontier_count": m["valid_frontier_count"],
        "raw_clusters": m["raw_clusters"],
        "valid_clusters": m["valid_clusters"],
        "rej_wall_clearance_clusters": cbr.get("rej_wall_clearance", 0),
        "rej_small_pocket_raw_clusters": cbr.get("rej_small_pocket_raw", 0),
        "rej_exterior_hull_clusters": cbr.get("rej_exterior_hull", 0),
        "rej_small_int_pocket_clusters": cbr.get("rej_small_int_pocket", 0),
        "belief_int_unk_blocks": m["belief_int_unk_blocks"],
        "belief_elig_int_blocks": m["belief_elig_int_blocks"],
        "belief_largest_elig_int_pocket_blocks": m["belief_largest_elig_int_pocket_blocks"],
        "all_n_nodes": an["n_nodes"],
        "all_cached_u_gt0": ac["cnt_gt0"],
        "all_cached_u_ge3": ac["cnt_ge3"],
        "all_cached_u_ge5": ac["cnt_ge5"],
        "all_cached_u_ge8": ac["cnt_ge8"],
        "all_cached_u_ge10": ac["cnt_ge10"],
        "all_cached_u_max": ac["max"],
        "all_cached_u_mean_all": ac["mean_all"],
        "all_cached_u_mean_pos": ac["mean_pos"],
        "all_cached_u_sum": ac["sum"],
        "all_cached_u_p90_all": ac["p90_all"],
        "all_cached_u_p90_pos": ac["p90_pos"],
        "all_cached_dedup_fr": an["dedup_fr_on_cached_gt0"],
        "all_cached_reach_u_gt0": an["reach_cached_gt0"],
        "all_cached_unreach_u_gt0": an["unreach_cached_gt0"],
        "all_cached_reach_unvis_u_gt0": an["reach_unvisited_cached_gt0"],
        "all_cached_reach_dedup_fr": an["dedup_fr_on_reach_cached_gt0"],
        "all_cached_min_dist_u_gt0": an["min_dist_cached_gt0"] if math.isfinite(an["min_dist_cached_gt0"]) else -1.0,
        "all_cached_mean_dist_u_gt0": an["mean_dist_cached_gt0"] if math.isfinite(an["mean_dist_cached_gt0"]) else -1.0,
        "all_cached_dist_to_max_u": an["dist_to_max_cached"] if math.isfinite(an["dist_to_max_cached"]) else -1.0,
        "all_fresh_u_gt0": af["cnt_gt0"],
        "all_fresh_u_max": af["max"],
        "all_fresh_u_sum": af["sum"],
        "all_fresh_dedup_fr": an["dedup_fr_on_fresh_gt0"],
        "all_fresh_reach_u_gt0": an["reach_fresh_gt0"],
        "all_fresh_reach_dedup_fr": an["dedup_fr_on_reach_fresh_gt0"],
        "all_fresh_raw_geom_u_gt0": ar["cnt_gt0"],
        "all_fresh_raw_geom_u_max": ar["max"],
        "all_stale_pos_to_zero_cnt": an["stale_pos_to_zero_cnt"],
        "all_stale_abs_diff_sum": an["stale_abs_diff_sum"],
        "gg_n_nodes": gn["n_nodes"],
        "gg_cached_u_gt0": gc["cnt_gt0"],
        "gg_cached_u_ge3": gc["cnt_ge3"],
        "gg_cached_u_ge5": gc["cnt_ge5"],
        "gg_cached_u_max": gc["max"],
        "gg_cached_u_mean_pos": gc["mean_pos"],
        "gg_cached_u_sum": gc["sum"],
        "gg_cached_u_p90_pos": gc["p90_pos"],
        "gg_cached_dedup_fr": gn["dedup_fr_on_cached_gt0"],
        "gg_cached_reach_u_gt0": gn["reach_cached_gt0"],
        "gg_fresh_u_gt0": gf["cnt_gt0"],
        "gg_fresh_u_max": gf["max"],
        "gg_fresh_dedup_fr": gn["dedup_fr_on_fresh_gt0"],
        "gg_stale_pos_to_zero_cnt": gn["stale_pos_to_zero_cnt"],
        "comm_count": cc["comm_count"],
        "comm_pos_util_cnt": cc["comm_pos_util_count"],
        "comm_sum_total_utility": cc["comm_sum_total_utility"],
        "comm_max_total_utility": cc["comm_max_total_utility"],
        "comm_sum_frontier_count": cc["comm_sum_frontier_count"],
        "comm_sum_valid_frontier_count": cc["comm_sum_valid_frontier_count"],
        "comm_sync_pos_util_cnt": cs["comm_pos_util_count"],
        "comm_sync_sum_total_utility": cs["comm_sum_total_utility"],
        "comm_sync_sum_valid_frontier_count": cs["comm_sum_valid_frontier_count"],
        "gt_rem_host_free_px": gt.get("total_rem_gt_free_px", 0),
        "gt_rem_host_free_m2": gt.get("total_rem_gt_free_m2", 0.0),
        "gt_rem_team_free_px": gt.get("team_unexplored_gt_free_px", 0),
        "gt_rem_team_free_m2": gt.get("team_unexplored_gt_free_m2", 0.0),
        "gt_host_unsynced_free_px": gt.get("host_only_unsynced_gt_free_px", 0),
        "gt_host_unsynced_free_m2": gt.get("host_only_unsynced_gt_free_m2", 0.0),
        "gt_num_components": gt.get("num_components", 0),
        "gt_num_components_ge16px": gt.get("num_components_ge16px", 0),
        "gt_largest_comp_px": gt.get("largest_comp_px", 0),
        "gt_largest_comp_m2": gt.get("largest_comp_m2", 0.0),
        "gt_largest_comp_category": gt.get("largest_comp_category", "none"),
        "gt_wall_sliver_px": abt.get("wall_sliver", 0),
        "gt_doorway_px": abt.get("doorway_bottleneck", 0),
        "gt_small_room_px": abt.get("unvisited_small_room", 0),
        "gt_large_area_px": abt.get("large_unexplored_region", 0),
        "top_E_score": float(top_e.get("score_E", 0.0)) if top_e else 0.0,
        "top_E_pocket_int_blocks": int(top_e.get("pocket_int_blocks", 0)) if top_e else 0,
        "top_E_d_geo": float(top_e.get("d_geo", -1.0)) if top_e else -1.0,
        "top_D_score": float(top_d.get("score_D", 0.0)) if top_d else 0.0,
        "top_C_score": float(top_c.get("score_C", 0.0)) if top_c else 0.0,
    }


def _apply_pending_closures(env: FastSlowEnv) -> None:
    """Flip host_confirmed for heavy non-recalled robots whose streak reached >=2."""
    for r in range(env.n_agent):
        if (
            not env.host_confirmed[r]
            and not env.recall_received[r]
            and env.role_specs[r].clearance == "heavy"
            and env.closure_confirm_streak[r] >= 2
        ):
            env.host_confirmed[r] = True
            if env.steps_to_host_closure is None:
                env.steps_to_host_closure = int(env.step_count)
            if env.recall_host_id is None:
                env.recall_host_id = int(r)
            env.events_log.append(
                {
                    "step": int(env.step_count),
                    "event": "host_closure_confirmed",
                    "robot_id": int(r),
                }
            )
    decentralized_done = env._check_decentralized_done()
    if env.steps_to_host_closure is not None:
        env.recall_propagation_steps = max(
            0, int(env.step_count) - int(env.steps_to_host_closure)
        )
    env.done = bool(decentralized_done or env.step_count >= env.max_steps)


def _step_tracked(
    env: FastSlowEnv,
    obs_list: List[Dict[str, Any]],
    policy_net: Any,
    host_id: int,
    gt_free: np.ndarray,
    greedy: bool,
    tracker: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """Execute one env step + obs prep, partitioning host scan vs sync free-pixel gains."""
    actions = choose_actions(env, obs_list, policy_net, greedy=greedy, device="cpu")

    host_before = (env.robot_beliefs[host_id] == 255) & gt_free
    union_before = (env._team_union_belief == 255) & gt_free

    env.step(actions)

    host_after_scan = (env.robot_beliefs[host_id] == 255) & gt_free
    union_after_scan = (env._team_union_belief == 255) & gt_free

    scan_new = host_after_scan & (~host_before)
    scan_team_new = scan_new & (~union_before)
    union_new = union_after_scan & (~union_before)

    tracker["host_scan_new_px"] += int(np.count_nonzero(scan_new))
    tracker["host_genuine_team_new_px"] += int(np.count_nonzero(scan_team_new))
    tracker["team_union_new_px"] += int(np.count_nonzero(union_new))

    next_obs = None
    if not env.done:
        next_obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")
        host_after_merge = (env.robot_beliefs[host_id] == 255) & gt_free
        sync_new = host_after_merge & (~host_after_scan)
        tracker["host_sync_only_px"] += int(np.count_nonzero(sync_new))

    if len(env.valid_frontiers[host_id]) > 0:
        tracker["valid_fr_reappeared_ever"] = True

    return next_obs


def _run_counterfactual_branch(
    case_meta: Dict[str, Any],
    replay_summary: Dict[str, Any],
    snap_Tc: Dict[str, Any],
    shared_llm_planner: Optional[LLMSlowPlanner],
    policy_net: Any,
    strategy_name: str,
    greedy: bool = True,
) -> List[Dict[str, Any]]:
    """Run one counterfactual strategy from T_c snapshot and collect horizon rows."""
    t0 = time.perf_counter()
    env_b = _restore_snapshot_env(snap_Tc, shared_llm_planner)
    host_id = int(replay_summary["host_id"])
    T_c = int(replay_summary["T_c"])
    gt_free = env_b.ground_truth == 255

    host_free_Tc = int(np.count_nonzero((env_b.robot_beliefs[host_id] == 255) & gt_free))
    union_free_Tc = int(np.count_nonzero((env_b._team_union_belief == 255) & gt_free))
    host_exp_Tc = float(host_free_Tc) / float(env_b.total_gt_free)
    union_exp_Tc = float(union_free_Tc) / float(env_b.total_gt_free)
    dist_host_Tc = float(env_b.travel_dists[host_id])
    dist_team_Tc = float(sum(env_b.travel_dists))
    bits_Tc = int(env_b.comm_channel.get_total_bits())

    was_premature = bool(replay_summary["final_premature"])
    was_normal = not was_premature

    tracker: Dict[str, Any] = {
        "host_scan_new_px": 0,
        "host_sync_only_px": 0,
        "host_genuine_team_new_px": 0,
        "team_union_new_px": 0,
        "valid_fr_reappeared_ever": False,
    }

    cand_meta = {
        "had_valid_candidate": False,
        "candidate_switches": 0,
        "target_node_x": -1,
        "target_node_y": -1,
        "target_d_geo_init": -1.0,
        "target_u_cached_init": 0.0,
        "target_score_init": 0.0,
        "reached_any_target": False,
    }

    def _snapshot_row(k_horizon: int, phase_lbl: str, post_rel: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        h_free = int(np.count_nonzero((env_b.robot_beliefs[host_id] == 255) & gt_free))
        u_free = int(np.count_nonzero((env_b._team_union_belief == 255) & gt_free))
        all_r = [float(np.count_nonzero(env_b.robot_beliefs[r] == 255)) / float(env_b.total_gt_free) for r in range(env_b.n_agent)]
        h_exp = float(h_free) / float(env_b.total_gt_free)
        u_exp = float(u_free) / float(env_b.total_gt_free)
        m_exp = float(min(all_r)) if all_r else 0.0
        extra_bits = int(env_b.comm_channel.get_total_bits()) - bits_Tc
        tx, ty = cand_meta["target_node_x"], cand_meta["target_node_y"]
        d_end = (
            float(math.hypot(float(env_b.robot_positions[host_id][0]) - tx, float(env_b.robot_positions[host_id][1]) - ty))
            if tx >= 0
            else -1.0
        )
        if d_end >= 0.0 and d_end <= 22.0:
            cand_meta["reached_any_target"] = True
        pr = post_rel or {}
        return {
            "case_id": case_meta["case_id"],
            "config": case_meta["config"],
            "regime": case_meta["regime"],
            "seed_idx": case_meta["seed_idx"],
            "seed": case_meta["seed"],
            "map_name": case_meta["map_name"],
            "cohort_tag": case_meta["cohort_tag"],
            "replay_class": replay_summary["replay_class"],
            "T_c": T_c,
            "host_id": host_id,
            "host_exp_at_Tc": host_exp_Tc,
            "union_exp_at_Tc": union_exp_Tc,
            "strategy": strategy_name,
            "horizon_k": int(k_horizon),
            "phase": phase_lbl,
            "step_now": int(env_b.step_count),
            "extra_steps": int(env_b.step_count - T_c),
            "host_exp": h_exp,
            "union_exp": u_exp,
            "min_ind_exp": m_exp,
            "host_delta_pp": (h_exp - host_exp_Tc) * 100.0,
            "union_delta_pp": (u_exp - union_exp_Tc) * 100.0,
            "host_total_new_gt_free_px": int(h_free - host_free_Tc),
            "host_scan_new_gt_free_px": int(tracker["host_scan_new_px"]),
            "host_sync_only_gt_free_px": int(tracker["host_sync_only_px"]),
            "host_genuine_team_new_px": int(tracker["host_genuine_team_new_px"]),
            "team_union_new_gt_free_px": int(tracker["team_union_new_px"]),
            "reached_99_host": bool(h_exp >= env_b.done_explored_thresh),
            "reached_99_union": bool(u_exp >= env_b.done_explored_thresh),
            "recovered_from_premature": bool(was_premature and h_exp >= env_b.done_explored_thresh),
            "normal_regressed_below_99": bool(was_normal and h_exp < env_b.done_explored_thresh),
            "extra_dist_host": float(env_b.travel_dists[host_id]) - dist_host_Tc,
            "extra_dist_team": float(sum(env_b.travel_dists)) - dist_team_Tc,
            "extra_comm_bits": extra_bits,
            "extra_comm_mb": float(extra_bits) / (8.0 * 1024.0 * 1024.0),
            "valid_frontiers_now": int(len(env_b.valid_frontiers[host_id])),
            "valid_frontiers_reappeared_ever": bool(tracker["valid_fr_reappeared_ever"]),
            "had_valid_candidate": bool(cand_meta["had_valid_candidate"]),
            "candidate_switches": int(cand_meta["candidate_switches"]),
            "target_node_x": int(cand_meta["target_node_x"]),
            "target_node_y": int(cand_meta["target_node_y"]),
            "target_d_geo_init": float(cand_meta["target_d_geo_init"]),
            "target_u_cached_init": float(cand_meta["target_u_cached_init"]),
            "target_score_init": float(cand_meta["target_score_init"]),
            "dist_to_target_at_end": float(d_end),
            "reached_any_target": bool(cand_meta["reached_any_target"]),
            "post_release_closure_step": pr.get("closure_step", -1),
            "post_release_stop_step": pr.get("stop_step", -1),
            "post_release_host_exp": pr.get("host_exp", h_exp),
            "post_release_union_exp": pr.get("union_exp", u_exp),
            "post_release_min_ind_exp": pr.get("min_ind_exp", m_exp),
            "post_release_99_host": pr.get("host_ge_99", h_exp >= env_b.done_explored_thresh),
            "wall_sec": float(time.perf_counter() - t0),
        }

    # --- Branch A: Original ---
    if strategy_name == "A_Original":
        # Immediately apply the pending closure confirmation at T_c
        _apply_pending_closures(env_b)

        rows_by_h: Dict[int, Dict[str, Any]] = {}
        obs_list = env_b.prepare_step_observations(policy_net=policy_net, device="cpu") if not env_b.done else None
        while not env_b.done and obs_list is not None:
            obs_list = _step_tracked(env_b, obs_list, policy_net, host_id, gt_free, greedy, tracker)
            ek = int(env_b.step_count - T_c)
            if ek in (3, 5, 10, 20):
                rows_by_h[ek] = _snapshot_row(ek, "checkpoint")
        if shared_llm_planner is not None and snap_Tc["is_llm"]:
            shared_llm_planner.drain_inflight_outcomes()

        final_rel = {
            "closure_step": int(env_b.steps_to_host_closure or env_b.step_count),
            "stop_step": int(env_b.step_count),
            "host_exp": float(np.count_nonzero((env_b.robot_beliefs[host_id] == 255) & gt_free)) / float(env_b.total_gt_free),
            "union_exp": float(np.count_nonzero((env_b._team_union_belief == 255) & gt_free)) / float(env_b.total_gt_free),
            "min_ind_exp": float(min(np.count_nonzero((env_b.robot_beliefs[r] == 255) & gt_free) / float(env_b.total_gt_free) for r in range(env_b.n_agent))),
            "host_ge_99": float(np.count_nonzero((env_b.robot_beliefs[host_id] == 255) & gt_free)) / float(env_b.total_gt_free) >= env_b.done_explored_thresh,
        }
        out_rows: List[Dict[str, Any]] = []
        for k_h in (3, 5, 10, 20):
            if k_h in rows_by_h:
                r_k = rows_by_h[k_h]
                r_k["post_release_closure_step"] = final_rel["closure_step"]
                r_k["post_release_stop_step"] = final_rel["stop_step"]
                r_k["post_release_host_exp"] = final_rel["host_exp"]
                r_k["post_release_union_exp"] = final_rel["union_exp"]
                r_k["post_release_min_ind_exp"] = final_rel["min_ind_exp"]
                r_k["post_release_99_host"] = final_rel["host_ge_99"]
                out_rows.append(r_k)
            else:
                out_rows.append(_snapshot_row(k_h, "checkpoint_after_done", final_rel))
        out_rows.append(_snapshot_row(int(env_b.step_count - T_c), "final", final_rel))
        return out_rows

    # --- Branches B, C, D, E: Suppress closure/recall/stand_down during budget ---
    orig_closure_fn = FastSlowEnv._update_host_closure_state.__get__(env_b, FastSlowEnv)
    env_b._update_host_closure_state = lambda: None  # type: ignore[method-assign]
    budget = 10 if strategy_name == "B_Delay10" else 20
    checkpoints = (3, 5, 10) if strategy_name == "B_Delay10" else (3, 5, 10, 20)

    active_target: Optional[Tuple[int, int]] = None
    active_plan: Optional[SlowPlan] = None

    if strategy_name != "B_Delay10":
        # Hook _update_communities_and_slow_plans so C/D/E override host's plan cleanly before observation assembly
        orig_comm_slow = FastSlowEnv._update_communities_and_slow_plans.__get__(env_b, FastSlowEnv)

        def _wrapped_comm_slow(apply_host_portal: bool = True) -> None:
            nonlocal active_target, active_plan
            orig_comm_slow(apply_host_portal=apply_host_portal)
            need_refresh = active_target is None
            gg_h = env_b.graph_generators[host_id]
            pos_h = env_b.robot_positions[host_id]
            if active_target is not None:
                d_to_t = math.hypot(float(pos_h[0]) - active_target[0], float(pos_h[1]) - active_target[1])
                if d_to_t <= 22.0 or active_target in gg_h.visited_nodes_set:
                    cand_meta["reached_any_target"] = True
                    need_refresh = True
                elif len(env_b.valid_frontiers[host_id]) == 0 and strategy_name in ("C_MaxUtil", "D_UtilDist"):
                    # Keep target until visited/reached
                    pass

            if need_refresh:
                res_c = score_counterfactual_candidates(env_b, host_id, strategy_name)
                if res_c["target_node"] is not None:
                    t_new = res_c["target_node"]
                    if not cand_meta["had_valid_candidate"]:
                        chosen = res_c["chosen"]
                        cand_meta["had_valid_candidate"] = True
                        cand_meta["target_node_x"] = int(t_new[0])
                        cand_meta["target_node_y"] = int(t_new[1])
                        cand_meta["target_d_geo_init"] = float(chosen["d_geo"])
                        cand_meta["target_u_cached_init"] = float(chosen["u_cached"])
                        sc_key = "score_C" if strategy_name == "C_MaxUtil" else ("score_D" if strategy_name == "D_UtilDist" else "score_E")
                        cand_meta["target_score_init"] = float(chosen.get(sc_key, 0.0))
                    elif t_new != active_target:
                        cand_meta["candidate_switches"] += 1
                    active_target = t_new
                    p_pts = [(float(p[0]), float(p[1])) for p in res_c["path"]]
                    if p_pts and math.hypot(p_pts[0][0] - float(pos_h[0]), p_pts[0][1] - float(pos_h[1])) > 5.0:
                        p_pts = [(float(pos_h[0]), float(pos_h[1]))] + p_pts
                    elif len(p_pts) == 1:
                        p_pts = [(float(pos_h[0]), float(pos_h[1])), p_pts[0]]
                    tm_nodes = env_b.topo_managers[host_id].communities
                    tcid = (
                        min(tm_nodes.keys(), key=lambda c: math.hypot(float(tm_nodes[c].centroid[0]) - active_target[0], float(tm_nodes[c].centroid[1]) - active_target[1]))
                        if tm_nodes
                        else None
                    )
                    active_plan = SlowPlan(
                        mode="EXPLORE",
                        target_sequence=[int(tcid)] if tcid is not None else [],
                        rendezvous_hub=None,
                        predicted_teammate_cleared=[],
                        switch_to_rdv_after_first_comm=False,
                        reason_summary=f"cf_{strategy_name}",
                        macro_path=p_pts,
                        created_step=int(env_b.step_count),
                        fast_behavior="THOROUGH_CLOSURE",
                    )
                else:
                    active_target = None
                    active_plan = None

            if active_plan is not None:
                env_b.current_plans[host_id] = active_plan
                env_b.fast_behaviors[host_id] = "THOROUGH_CLOSURE"
                env_b.guidance_confidences[host_id] = 1.0
                env_b.i_rdv[host_id] = 0.0
                env_b.anchor_b_from_first[host_id] = bool(need_refresh)
            else:
                env_b.anchor_b_from_first[host_id] = False

        env_b._update_communities_and_slow_plans = _wrapped_comm_slow  # type: ignore[method-assign]

    rows_by_h = {}
    obs_list = env_b.prepare_step_observations(policy_net=policy_net, device="cpu") if not env_b.done else None
    steps_run = 0
    while steps_run < budget and not env_b.done and obs_list is not None:
        obs_list = _step_tracked(env_b, obs_list, policy_net, host_id, gt_free, greedy, tracker)
        steps_run += 1
        if steps_run in checkpoints:
            rows_by_h[steps_run] = _snapshot_row(steps_run, "budget_checkpoint")

    # Release closure check & let episode naturally converge to completion after budget
    env_b._update_host_closure_state = orig_closure_fn  # type: ignore[method-assign]
    if strategy_name != "B_Delay10":
        env_b._update_communities_and_slow_plans = FastSlowEnv._update_communities_and_slow_plans.__get__(env_b, FastSlowEnv)  # type: ignore[method-assign]
    for r in range(env_b.n_agent):
        if not env_b.host_confirmed[r]:
            env_b.closure_confirm_streak[r] = 0

    while not env_b.done and obs_list is not None:
        obs_list = _step_tracked(env_b, obs_list, policy_net, host_id, gt_free, greedy, tracker)

    if shared_llm_planner is not None and snap_Tc["is_llm"]:
        shared_llm_planner.drain_inflight_outcomes()

    final_rel = {
        "closure_step": int(env_b.steps_to_host_closure or env_b.step_count),
        "stop_step": int(env_b.step_count),
        "host_exp": float(np.count_nonzero((env_b.robot_beliefs[host_id] == 255) & gt_free)) / float(env_b.total_gt_free),
        "union_exp": float(np.count_nonzero((env_b._team_union_belief == 255) & gt_free)) / float(env_b.total_gt_free),
        "min_ind_exp": float(min(np.count_nonzero((env_b.robot_beliefs[r] == 255) & gt_free) / float(env_b.total_gt_free) for r in range(env_b.n_agent))),
        "host_ge_99": float(np.count_nonzero((env_b.robot_beliefs[host_id] == 255) & gt_free)) / float(env_b.total_gt_free) >= env_b.done_explored_thresh,
    }

    out_rows = []
    for k_h in checkpoints:
        if k_h in rows_by_h:
            r_k = rows_by_h[k_h]
        else:
            r_k = _snapshot_row(k_h, "budget_max_steps_reached")
        r_k["post_release_closure_step"] = final_rel["closure_step"]
        r_k["post_release_stop_step"] = final_rel["stop_step"]
        r_k["post_release_host_exp"] = final_rel["host_exp"]
        r_k["post_release_union_exp"] = final_rel["union_exp"]
        r_k["post_release_min_ind_exp"] = final_rel["min_ind_exp"]
        r_k["post_release_99_host"] = final_rel["host_ge_99"]
        out_rows.append(r_k)
    out_rows.append(_snapshot_row(int(env_b.step_count - T_c), "post_release_final", final_rel))
    return out_rows


# ---------------------------------------------------------------------------
# Per-Episode Orchestrator
# ---------------------------------------------------------------------------


def run_single_diagnosis_case(
    case_meta: Dict[str, Any],
    scenario: Dict[str, Any],
    policy_net: Any,
    shared_llm_planner: Optional[LLMSlowPlanner],
    output_dir: str,
    greedy: bool = True,
) -> Dict[str, Any]:
    config_name = case_meta["config"]
    regime = case_meta["regime"]
    building = scenario["building"]
    if building is None:
        building = _resolve_procthor_building(scenario["building_split"], scenario["house_id"], limit=180)
        scenario["building"] = building

    roles = list(scenario["team_roles"])
    fs_cfg = FSConfig.for_regime(
        regime=regime,
        enable_narrowband=True,
        enable_ddcl=True,
        packet_bits=32,
        enable_surprise_gate=True,
    )

    if config_name == "Heuristic-FS":
        slow_planner: Any = HeuristicSlowPlanner(rng_seed=int(scenario["seed"]))
        refl_mgr: Any = None
        directive_arg: Optional[str] = None
        en_rdv = True
        en_refl = False
    else:
        spec = LLM_ABLATION_SPECS[config_name]
        assert shared_llm_planner is not None
        fs_cfg.llm.plan_interval_max = int(spec["plan_interval_max"])
        shared_llm_planner.reset()
        refl_mgr = ReflectionManager(
            enabled_event_a=bool(spec["enable_event_a"]),
            enabled_event_b=bool(spec["enable_event_b"]),
            enable_memory=bool(spec["enable_memory"]),
        )
        refl_mgr.reset()
        slow_planner = shared_llm_planner
        directive_arg = str(scenario["mission_directive"])
        en_rdv = bool(spec["allow_rendezvous"])
        en_refl = bool(spec["enable_reconnect_refl"])

    env = FastSlowEnv(
        n_agent=int(scenario["n_agent"]),
        building=building,
        team_roles=roles,
        mission_directive=directive_arg,
        regime=regime,
        fs_config=fs_cfg,
        max_steps=int(scenario["max_steps"]),
        seed=int(scenario["seed"]),
        slow_planner=slow_planner,
        reflection_manager=refl_mgr,
        enable_reward_shaping=False,
        enable_tom_packet=True,
        enable_slow_rdv=en_rdv,
        enable_reconnect_refl=en_refl,
        enable_lipschitz_portal=True,
        enable_ddcl=bool(fs_cfg.comm.enable_ddcl),
        enable_surprise_comm=bool(fs_cfg.comm.enable_surprise_gate),
        packet_bits=32,
        done_explored_thresh=0.99,
        topo_update_interval=5,
        record_history=True,
    )

    # Ring buffer storing lightweight env copies for last 5 pre-closure steps so T_c - 5 & T_c - 1 are exact
    pre_snaps: Deque[Dict[str, Any]] = deque(maxlen=5)
    intercept: Dict[str, Any] = {}
    orig_closure_method = FastSlowEnv._update_host_closure_state.__get__(env, FastSlowEnv)

    def _intercepting_closure() -> None:
        if intercept:
            orig_closure_method()
            return
        for i in range(env.n_agent):
            env._sync_valid_frontiers(i)
            if env.host_confirmed[i]:
                continue
            if env.recall_received[i] or env.role_specs[i].clearance != "heavy":
                env.closure_confirm_streak[i] = 0
                continue
            if env.step_count >= 15 and len(env.valid_frontiers[i]) == 0:
                env.closure_confirm_streak[i] += 1
                if env.closure_confirm_streak[i] >= 2 and "host_id" not in intercept:
                    intercept["host_id"] = int(i)
                    intercept["T_c"] = int(env.step_count)
                    intercept["diag_pre_gg"] = measure_robot_snapshot(
                        env,
                        int(i),
                        "Tc_pre_gg",
                        include_gt_components=True,
                        include_fresh_topo_sync=False,
                    )
                    # Hold host_confirmed=False until step() finishes updating graphs at line 3902
            else:
                env.closure_confirm_streak[i] = 0

    env._update_host_closure_state = _intercepting_closure  # type: ignore[method-assign]

    obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")
    snap_Tc: Optional[Dict[str, Any]] = None
    diag_pre: Optional[Dict[str, Any]] = None
    diag_post: Optional[Dict[str, Any]] = None
    snap_minus5_obj: Optional[Dict[str, Any]] = None
    snap_minus1_obj: Optional[Dict[str, Any]] = None

    while not env.done:
        if (not intercept) and env.step_count >= 9:
            pre_snaps.append(_snapshot_env(env, include_comm_log=False, copy_nodes_list=False))
        actions = choose_actions(env, obs_list, policy_net, greedy=greedy, device="cpu")
        env.step(actions)

        if intercept and snap_Tc is None:
            h_id = intercept["host_id"]
            diag_pre = intercept["diag_pre_gg"]
            diag_post = measure_robot_snapshot(
                env,
                h_id,
                "Tc_post_gg",
                include_gt_components=True,
                include_fresh_topo_sync=True,
            )
            snap_Tc = _snapshot_env(env)
            if len(pre_snaps) > 0:
                snap_minus5_obj = pre_snaps[0]
                if len(pre_snaps) > 1:
                    snap_minus1_obj = pre_snaps[-1]
            pre_snaps.clear()

            # Restore original closure update & apply pending confirmation without double-incrementing streaks
            env._update_host_closure_state = orig_closure_method  # type: ignore[method-assign]
            _apply_pending_closures(env)

        if not env.done:
            obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")

    if isinstance(slow_planner, LLMSlowPlanner):
        slow_planner.drain_inflight_outcomes()
        llm_succ = int(slow_planner.llm_success_calls)
        llm_fb = int(slow_planner.llm_fallback_calls)
    else:
        llm_succ, llm_fb = 0, 0

    ep_metrics = env.get_episode_metrics()
    triggered_closure = bool(intercept)
    host_id = int(intercept["host_id"]) if triggered_closure else int(
        next((r for r in range(env.n_agent) if env.role_specs[r].clearance == "heavy"), 0)
    )
    T_c = int(intercept["T_c"]) if triggered_closure else int(env.step_count)
    final_host_exp = float(ep_metrics["host_explored_rate"])
    final_union_exp = float(ep_metrics["team_union_explored_rate"])
    final_min_ind = float(ep_metrics["min_ind_explored_rate"])
    final_premature = bool(ep_metrics["premature_closure"])

    if not triggered_closure:
        replay_class = "no_closure_max_steps"
    elif final_premature:
        replay_class = "premature"
    else:
        replay_class = "normal"

    csv_class = "premature" if str(case_meta["csv_premature_closure"]).lower() == "true" else "normal"
    replay_summary = {
        "triggered_closure": triggered_closure,
        "replay_class": replay_class,
        "replay_matches_csv_class": (replay_class == csv_class),
        "host_id": host_id,
        "T_c": T_c,
        "T_end": int(ep_metrics["steps"]),
        "final_host_exp": final_host_exp,
        "final_union_exp": final_union_exp,
        "final_min_ind_exp": final_min_ind,
        "final_premature": final_premature,
        "llm_calls": int(ep_metrics["llm_calls"]),
        "llm_success": llm_succ,
        "llm_fallback": llm_fb,
    }
    case_meta_plot = dict(case_meta)
    case_meta_plot["replay_class"] = replay_class

    meas_rows: List[Dict[str, Any]] = []
    if triggered_closure and diag_pre is not None and diag_post is not None:
        if snap_minus5_obj is not None:
            env_m5 = _restore_snapshot_env(snap_minus5_obj, None, attach_llm=False)
            diag_m5 = measure_robot_snapshot(
                env_m5,
                host_id,
                f"Tc_minus_{T_c - env_m5.step_count}",
                include_gt_components=True,
                include_fresh_topo_sync=False,
            )
            meas_rows.append(_flatten_meas_row(case_meta, replay_summary, diag_m5))
        if snap_minus1_obj is not None:
            env_m1 = _restore_snapshot_env(snap_minus1_obj, None, attach_llm=False)
            diag_m1 = measure_robot_snapshot(
                env_m1,
                host_id,
                "Tc_minus_1",
                include_gt_components=True,
                include_fresh_topo_sync=False,
            )
            meas_rows.append(_flatten_meas_row(case_meta, replay_summary, diag_m1))
        meas_rows.append(_flatten_meas_row(case_meta, replay_summary, diag_pre))
        meas_rows.append(_flatten_meas_row(case_meta, replay_summary, diag_post))
        diag_end = measure_robot_snapshot(
            env,
            host_id,
            "T_end",
            include_gt_components=True,
            include_fresh_topo_sync=False,
        )
        meas_rows.append(_flatten_meas_row(case_meta, replay_summary, diag_end))

        # Render diagnostic visualization at T_c
        env_tc_vis = _restore_snapshot_env(snap_Tc, None, attach_llm=False)
        png_path = os.path.join(output_dir, "figures_cases", f"{case_meta['case_id']}.png")
        render_case_diagnostic_figure(png_path, case_meta_plot, env_tc_vis, host_id, diag_pre, diag_post)

        # Save detailed JSON summary for case
        case_json = {
            "meta": case_meta,
            "replay_summary": replay_summary,
            "diag_pre_gt_components": diag_pre["gt_audit"]["components"] if diag_pre.get("gt_audit") else [],
            "diag_post_gt_components": diag_post["gt_audit"]["components"] if diag_post.get("gt_audit") else [],
            "diag_post_filter_clusters": diag_post["_arrays"]["fdiag"]["cluster_records"],
            "diag_post_comms_cached": diag_post["comm_cached"]["per_comm"],
            "diag_post_comms_sync": diag_post["comm_fresh_sync"]["per_comm"] if diag_post["comm_fresh_sync"] else [],
            "top_C": diag_post["top_C"],
            "top_D": diag_post["top_D"],
            "top_E": diag_post["top_E"],
        }
        case_json_dir = os.path.join(output_dir, "cases_json")
        os.makedirs(case_json_dir, exist_ok=True)
        with open(os.path.join(case_json_dir, f"{case_meta['case_id']}.json"), "w", encoding="utf-8") as jf:
            json.dump(case_json, jf, indent=2)
    else:
        diag_end = measure_robot_snapshot(env, host_id, "T_end_no_closure", include_gt_components=True)
        meas_rows.append(_flatten_meas_row(case_meta, replay_summary, diag_end))

    # Phase 2: Paired Counterfactuals from identical snap_Tc
    cf_rows: List[Dict[str, Any]] = []
    if triggered_closure and snap_Tc is not None:
        # For A_Original, reuse the exact replay_summary values if deterministic?
        # Running A_Original explicitly from snap_Tc ALSO verifies snapshot exactness & captures +3/+5/+10/+20!
        for strat in ("A_Original", "B_Delay10", "C_MaxUtil", "D_UtilDist", "E_ResPocket"):
            cf_rows.extend(
                _run_counterfactual_branch(
                    case_meta=case_meta,
                    replay_summary=replay_summary,
                    snap_Tc=snap_Tc,
                    shared_llm_planner=shared_llm_planner if config_name != "Heuristic-FS" else None,
                    policy_net=policy_net,
                    strategy_name=strat,
                    greedy=greedy,
                )
            )

    return {
        "case_id": case_meta["case_id"],
        "replay_summary": replay_summary,
        "meas_rows": meas_rows,
        "cf_rows": cf_rows,
    }


def load_cohort_and_scenarios(csv_path: str, samples_json: Optional[str] = None) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        csv_lookup = {(r["config"], r["regime"], int(r["seed_idx"])): r for r in csv.DictReader(f)}

    scenarios = build_eval_scenarios(n_seeds=30, base_seed=4200)
    sc_by_idx = {int(sc["seed_idx"]): sc for sc in scenarios}

    if samples_json:
        with open(samples_json, "r", encoding="utf-8") as jf:
            specs = json.load(jf)
        cohort_specs = [(s["config"], s["regime"], int(s["seed_idx"]), s.get("cohort_tag", "custom")) for s in specs]
    else:
        cohort_specs = DEFAULT_COHORT_SPECS

    out: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for cfg, reg, sid, tag in cohort_specs:
        sc = copy.deepcopy(sc_by_idx[sid])
        csv_r = csv_lookup.get((cfg, reg, sid), {})
        case_id = f"{cfg.replace('-', '')}_{reg}_s{sid}_{sc['map_name']}"
        meta = {
            "case_id": case_id,
            "config": cfg,
            "regime": reg,
            "seed_idx": int(sid),
            "seed": int(sc["seed"]),
            "map_name": sc["map_name"],
            "n_agent": int(sc["n_agent"]),
            "max_steps": int(sc["max_steps"]),
            "cohort_tag": tag,
            "csv_host_explored_rate": float(csv_r["host_explored_rate"]) if csv_r else -1.0,
            "csv_union_explored_rate": float(csv_r["team_union_explored_rate"]) if csv_r else -1.0,
            "csv_premature_closure": csv_r.get("premature_closure", "unknown"),
            "csv_steps_to_host_closure": int(csv_r["steps_to_host_closure"]) if csv_r else -1,
            "csv_steps": int(csv_r["steps"]) if csv_r else -1,
        }
        out.append((meta, sc))
    return out


def _append_csv_rows(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    need_header = (not os.path.isfile(path)) or (os.path.getsize(path) == 0)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if need_header:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _worker_run_case(task: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    meta = task["meta"]
    sc = task["scenario"]
    policy_net = _load_fs_policy(task["checkpoint"])
    llm_planner: Optional[LLMSlowPlanner] = None
    if meta["config"] != "Heuristic-FS":
        spec_ours = LLM_ABLATION_SPECS["Ours"]
        llm_planner = LLMSlowPlanner(
            base_url=task["vllm_url"],
            model_name=task["vllm_model"],
            timeout_sec=45.0,
            temperature=0.0,
            max_tokens=420,
            allow_rendezvous=bool(spec_ours["allow_rendezvous"]),
            allow_closure_rdv=bool(spec_ours["allow_closure_rdv"]),
            use_forecast_mode_mod=bool(spec_ours["use_forecast_mode_mod"]),
            use_guided_json=True,
            enable_tom_packet=True,
        )
    try:
        return run_single_diagnosis_case(
            case_meta=meta,
            scenario=sc,
            policy_net=policy_net,
            shared_llm_planner=llm_planner,
            output_dir=task["output_dir"],
            greedy=True,
        )
    finally:
        if llm_planner is not None:
            llm_planner._loop_thread.close()


def _log_case_done(res: Dict[str, Any], dt: float, idx_str: str = "") -> None:
    rs = res["replay_summary"]
    print(
        f"{idx_str}DONE {res['case_id']} in {dt:.1f}s | replay={rs['replay_class']} "
        f"(host={rs['final_host_exp']:.4f}, union={rs['final_union_exp']:.4f}, T_c={rs['T_c']}, T_end={rs['T_end']}, csv_match={rs['replay_matches_csv_class']})",
        flush=True,
    )
    for cf_r in res["cf_rows"]:
        if cf_r["phase"] in ("post_release_final", "final") or (cf_r["horizon_k"] == 10 and cf_r["strategy"] == "B_Delay10") or cf_r["horizon_k"] == 20:
            print(
                f"    CF {cf_r['strategy']}@{cf_r['horizon_k']} ({cf_r['phase']}): "
                f"host_delta=+{cf_r['host_delta_pp']:.2f}pp (scan={cf_r['host_scan_new_gt_free_px']}px, sync={cf_r['host_sync_only_gt_free_px']}px) "
                f"| end_host={cf_r['post_release_host_exp']*100:.2f}% rec={cf_r['recovered_from_premature']} "
                f"| extra_d={cf_r['extra_dist_host']:.1f}px vf_re={cf_r['valid_frontiers_reappeared_ever']} reach={cf_r['reached_any_target']}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed Closure Mechanism Diagnosis & Counterfactuals")
    parser.add_argument("--csv-path", type=str, default=os.path.join(_PROJECT_ROOT, "results_v2", "eval_episodes.csv"))
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"))
    parser.add_argument("--output-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_diagnosis"))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--samples-json", type=str, default=None)
    parser.add_argument("--smoke", type=int, default=0, help="Run first N cases only (e.g., 2: 1 Ours prem + 1 normal/HFS).")
    parser.add_argument("--case-ids", nargs="+", default=None, help="Optional subset of case_id prefixes to run.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (1=sequential, e.g. 4 for full run).")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    meas_csv = os.path.join(args.output_dir, "episode_measurements.csv")
    cf_csv = os.path.join(args.output_dir, "counterfactual_results.csv")

    items = load_cohort_and_scenarios(args.csv_path, samples_json=args.samples_json)
    if args.case_ids:
        items = [(m, s) for m, s in items if any(m["case_id"].startswith(p) for p in args.case_ids)]
    elif args.smoke > 0:
        if args.smoke == 2 and len(items) >= 18:
            items = [items[0], items[-1]]  # Ours/ideal/val_00278 + HFS/ideal/val_00037
        else:
            items = items[: args.smoke]

    done_ids: Set[str] = set()
    if args.resume and os.path.isfile(meas_csv):
        with open(meas_csv, "r", encoding="utf-8") as f:
            done_ids = {r["case_id"] for r in csv.DictReader(f)}
        print(f"[diagnose] Resuming: {len(done_ids)} cases already saved.", flush=True)

    pending = [(m, s) for m, s in items if m["case_id"] not in done_ids]
    if not pending:
        print("[diagnose] Nothing left to run.", flush=True)
        return

    needs_llm = any(m["config"] != "Heuristic-FS" for m, _ in pending)
    served_model = args.vllm_model
    if needs_llm:
        served_model = _check_vllm_health(args.vllm_url, args.vllm_model)
        print(f"[diagnose] Connected to vLLM {args.vllm_url} model={served_model}", flush=True)

    t_all = time.perf_counter()
    if args.workers <= 1:
        policy_net = _load_fs_policy(args.checkpoint)
        llm_planner: Optional[LLMSlowPlanner] = None
        if needs_llm:
            spec_ours = LLM_ABLATION_SPECS["Ours"]
            llm_planner = LLMSlowPlanner(
                base_url=args.vllm_url,
                model_name=served_model,
                timeout_sec=45.0,
                temperature=0.0,
                max_tokens=420,
                allow_rendezvous=bool(spec_ours["allow_rendezvous"]),
                allow_closure_rdv=bool(spec_ours["allow_closure_rdv"]),
                use_forecast_mode_mod=bool(spec_ours["use_forecast_mode_mod"]),
                use_guided_json=True,
                enable_tom_packet=True,
            )
        for idx, (meta, sc) in enumerate(pending, 1):
            t_case = time.perf_counter()
            print(
                f"[{idx}/{len(pending)}] RUN {meta['case_id']} (csv: prem={meta['csv_premature_closure']}, host={meta['csv_host_explored_rate']:.4f}, clo={meta['csv_steps_to_host_closure']})",
                flush=True,
            )
            res = run_single_diagnosis_case(
                case_meta=meta,
                scenario=sc,
                policy_net=policy_net,
                shared_llm_planner=llm_planner,
                output_dir=args.output_dir,
                greedy=True,
            )
            _append_csv_rows(meas_csv, EPISODE_MEAS_FIELDS, res["meas_rows"])
            _append_csv_rows(cf_csv, COUNTERFACTUAL_FIELDS, res["cf_rows"])
            _log_case_done(res, time.perf_counter() - t_case, idx_str=f"[{idx}/{len(pending)}] ")
        if llm_planner is not None:
            llm_planner._loop_thread.close()
    else:
        tasks = [
            {
                "meta": m,
                "scenario": {k: v for k, v in s.items() if k != "building"} | {"building": None},
                "checkpoint": args.checkpoint,
                "output_dir": args.output_dir,
                "vllm_url": args.vllm_url,
                "vllm_model": served_model,
            }
            for m, s in pending
        ]
        print(f"[diagnose] Running {len(tasks)} pending cases across {args.workers} workers...", flush=True)
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            fut_map = {ex.submit(_worker_run_case, t): (i + 1, t["meta"]) for i, t in enumerate(tasks)}
            done_cnt = 0
            for fut in as_completed(fut_map):
                done_cnt += 1
                _, meta = fut_map[fut]
                res = fut.result()
                _append_csv_rows(meas_csv, EPISODE_MEAS_FIELDS, res["meas_rows"])
                _append_csv_rows(cf_csv, COUNTERFACTUAL_FIELDS, res["cf_rows"])
                _log_case_done(res, 0.0, idx_str=f"[{done_cnt}/{len(tasks)}] ")

    print(f"[diagnose] All requested cases completed in {time.perf_counter() - t_all:.1f}s -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
