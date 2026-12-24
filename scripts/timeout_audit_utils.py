"""Round-3 Diagnostic & Counterfactual Utilities for Incomplete Closure Audit.

Strictly non-invasive: never modifies formal env/, planner/, config/, model/, or
train_and_eval/ modules, and never alters results_v2/, results_closure_diagnosis/,
or results_closure_validation/.

Provides:
  1. Verified cohort & scenario lookup helpers (Stage 4 14 timeouts + P3 controls).
  2. Official outcome classification & null-safe milestone tracking (EpisodeMilestoneTracker).
  3. Lightweight per-step telemetry & cross-step valid-frontier cluster tracking
     (FrontierClusterTracker + EpisodeAuditRecorder) designed to avoid perturbing
     async vLLM scheduling during live rollouts.
  4. Offline 3-Level Residual Frontier Reachability & Observability Auditor (F1-F8)
     comparing cached vs. fresh utility, CommunityGraph consistency, pre/post graph
     update timing, belief-free Level-2 paths, and offline Level-3 LiDAR scans.
  5. Independent Recall-Timeout Tracer for confirmed hosts (test_00068, test_00070).
  6. Deep restorable snapshot/restore preserving exact closure/stand_down/RNG/LLM
     states (ValidationLLMProxy + H0/H1/H1b/H2 strictly Zero-GT hooks).
"""

from __future__ import annotations

from collections import deque
import copy
import csv
import gzip
import hashlib
import heapq
import json
import math
import os
import pickle
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import (  # noqa: E402
    CO_FEATURE_DIM,
    SENSOR_RANGE,
    UTILITY_CALC_RANGE,
    FSConfig,
)
from env.comm_channel import (  # noqa: E402
    ANOMALY_MISSION_COMPLETE_RECALL,
    ANOMALY_RECALL_ACK,
)
from env.fs_env import FastSlowEnv, _astar_community_path, _fast_sensor_scan  # noqa: E402
from env.graph_generator import _check_collision_belief, _segment_heavy_only_info  # noqa: E402
from env.topo_community import (  # noqa: E402
    _STRUCT4,
    _STRUCT8,
    _downsample_min,
    _has_nbr8,
    extract_valid_frontiers,
)
from maps.procthor_adapter import HAZARD_HEAVY_ONLY  # noqa: E402
from node import Node  # noqa: E402
from planner.mock_slow_planner import HeuristicSlowPlanner, SlowPlan  # noqa: E402
from scripts.closure_diag_utils import (  # noqa: E402
    _compute_fresh_nodes_and_obs,
    dijkstra_graph_distances,
    inspect_frontier_filtering,
    pt_tuple,
    reconstruct_graph_path,
)
from scripts.closure_validation_utils import (  # noqa: E402
    capture_global_rng_states,
    compute_comm_bits_breakdown,
    restore_global_rng_states,
)
from scripts.diagnose_closure_mechanism import (  # noqa: E402
    _fast_clone_graph,
    _fast_clone_nodes_list,
)


PtTuple = Tuple[int, int]


# ---------------------------------------------------------------------------
# 1. Exact Round-3 Sample Cohorts
# ---------------------------------------------------------------------------

PRIORITY1_TIMEOUT_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "range_25m", 16, "p1_timeout"),       # test_00045
    ("Ours", "range_25m", 10, "p1_timeout"),       # val_00012
    ("Ours", "range_25m", 8, "p1_timeout"),        # test_00032
    ("Ours", "ideal", 25, "p1_timeout"),           # val_00277
]

PRIORITY2_TIMEOUT_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "ideal", 16, "p2_timeout"),                   # test_00045
    ("Ours", "range_25m", 2, "p2_timeout"),                # val_00002
    ("Ours", "range_12m_drop50", 20, "p2_timeout"),        # test_00065
    ("Ours", "range_8m_blackout30", 2, "p2_timeout"),      # val_00002
    ("Ours", "range_8m_blackout30", 8, "p2_timeout"),      # test_00032
    ("Ours", "range_8m_blackout30", 10, "p2_timeout"),     # val_00012
    ("Ours", "range_8m_blackout30", 16, "p2_timeout"),     # test_00045
    ("Ours", "range_8m_blackout30", 20, "p2_timeout"),     # test_00065
    ("Ours", "ideal", 9, "p2_timeout"),                    # val_00115
    ("Ours", "range_25m", 29, "p2_timeout"),               # val_00278
]

ALL_14_TIMEOUT_SPECS: List[Tuple[str, str, int, str]] = (
    PRIORITY1_TIMEOUT_SPECS + PRIORITY2_TIMEOUT_SPECS
)

CONTROL_NORMAL_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "range_12m_drop50", 8, "ctrl_normal"),    # test_00032
    ("Ours", "range_12m_drop50", 16, "ctrl_normal"),   # test_00045
    ("Ours", "ideal", 20, "ctrl_normal"),              # test_00065
    ("Ours", "range_25m", 20, "ctrl_normal"),          # test_00065
    ("Ours", "ideal", 2, "ctrl_normal"),               # val_00002
    ("Ours", "range_12m_drop50", 2, "ctrl_normal"),    # val_00002
    ("Ours", "ideal", 10, "ctrl_normal"),              # val_00012
    ("Ours", "range_25m", 25, "ctrl_normal"),          # val_00277
]

CONTROL_PREMATURE_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "range_12m_drop50", 1, "ctrl_premature"),      # val_00037
    ("Ours", "range_12m_drop50", 9, "ctrl_premature"),      # val_00115
    ("Ours", "range_8m_blackout30", 25, "ctrl_premature"),  # val_00277
]

CONTROL_RECALL_TIMEOUT_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "range_8m_blackout30", 24, "ctrl_recall_timeout"),  # test_00068
    ("Ours", "range_8m_blackout30", 28, "ctrl_recall_timeout"),  # test_00070
]

CONTROL_REGRESSION_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "ideal", 21, "ctrl_regression"),  # val_00212
]


def load_round2_stage4_lookup(
    r2_csv_path: str = os.path.join(
        _PROJECT_ROOT, "results_closure_validation", "heldout_validation", "episode_summary.csv"
    ),
) -> Dict[Tuple[str, str, int], Dict[str, str]]:
    """Load Round-2 Stage 4 A_Original baseline lookup keyed by (config, regime, seed_idx)."""
    lookup: Dict[Tuple[str, str, int], Dict[str, str]] = {}
    if not os.path.isfile(r2_csv_path):
        return lookup
    with open(r2_csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["config"], row["regime"], int(row["seed_idx"]))
            lookup[key] = dict(row)
    return lookup


def load_round1_csv_lookup(
    r1_csv_path: str = os.path.join(_PROJECT_ROOT, "results_v2", "eval_episodes.csv"),
) -> Dict[Tuple[str, str, int], Dict[str, str]]:
    """Load Round-1 formal eval_episodes.csv lookup keyed by (config, regime, seed_idx)."""
    lookup: Dict[Tuple[str, str, int], Dict[str, str]] = {}
    if not os.path.isfile(r1_csv_path):
        return lookup
    with open(r1_csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["config"], row["regime"], int(row["seed_idx"]))
            lookup[key] = dict(row)
    return lookup


# ---------------------------------------------------------------------------
# 2. Official Classification & Null-Safe Milestone Tracker
# ---------------------------------------------------------------------------


def classify_episode_outcome(env: FastSlowEnv) -> Dict[str, Any]:
    """Classify terminal episode state strictly from env.get_episode_metrics()."""
    metrics = env.get_episode_metrics()
    dec_done = bool(metrics.get("decentralized_done", False))
    success = bool(metrics.get("success", False))
    premature = bool(metrics.get("premature_closure", False))
    host_99 = bool(metrics.get("host_99_success", False))
    steps = int(metrics.get("steps", env.step_count))
    max_steps = int(env.max_steps)

    any_confirmed = any(bool(x) for x in env.host_confirmed)
    confirmed_ids = [i for i, x in enumerate(env.host_confirmed) if bool(x)]
    heavy_ids = [i for i, sp in enumerate(env.role_specs) if sp.clearance == "heavy"]
    per_robot_rates = [float(x) for x in env.all_explored_rate]
    host_exp = float(metrics.get("host_explored_rate", 0.0))
    union_exp = float(metrics.get("team_union_explored_rate", env.explored_rate))
    min_ind_exp = float(metrics.get("min_ind_explored_rate", min(per_robot_rates) if per_robot_rates else 0.0))

    if success:
        outcome_class = "official_success"
    elif premature:
        outcome_class = "official_premature_closure"
    elif (not dec_done) and any_confirmed and steps >= max_steps:
        outcome_class = "post_confirmation_recall_timeout"
    elif (not dec_done) and (not any_confirmed) and steps >= max_steps:
        outcome_class = "no_host_confirmation_timeout"
    else:
        outcome_class = "other_termination"

    steps_to_hc = (
        int(env.steps_to_host_closure)
        if env.steps_to_host_closure is not None
        else None
    )
    recall_steps = (
        int(metrics.get("recall_propagation_steps", 0))
        if steps_to_hc is not None
        else None
    )

    return {
        "outcome_class": outcome_class,
        "success": success,
        "decentralized_done": dec_done,
        "host_99_success": host_99,
        "premature_closure": premature,
        "any_host_confirmed": bool(any_confirmed),
        "confirmed_host_ids": confirmed_ids,
        "heavy_ids": heavy_ids,
        "recall_host_id": None if env.recall_host_id is None else int(env.recall_host_id),
        "host_confirmed_list": [bool(x) for x in env.host_confirmed],
        "recall_received_list": [bool(x) for x in env.recall_received],
        "stand_down_list": [bool(x) for x in env.stand_down],
        "peer_recall_confirmed_matrix": [
            [bool(v) for v in row] for row in env.peer_recall_confirmed
        ],
        "per_robot_final_rates": per_robot_rates,
        "host_explored_rate": host_exp,
        "team_union_explored_rate": union_exp,
        "min_ind_explored_rate": min_ind_exp,
        "steps": steps,
        "max_steps": max_steps,
        "steps_to_host_closure": steps_to_hc,
        "recall_propagation_steps": recall_steps,
        "total_travel_dist": float(metrics.get("total_travel_dist", sum(env.travel_dists))),
        "max_travel_dist": float(metrics.get("max_travel_dist", max(env.travel_dists) if env.travel_dists else 0.0)),
        "total_bits": int(metrics.get("total_bits", 0)),
        "bits_per_step": float(metrics.get("bits_per_step", 0.0)),
        "high_bw_sync_pair_steps": int(metrics.get("high_bw_sync_pair_steps", 0)),
        "llm_calls": int(metrics.get("llm_calls", 0)),
        "llm_success_calls": int(getattr(env.slow_planner, "llm_success_calls", metrics.get("llm_success_calls", 0))),
        "llm_fallback_calls": int(getattr(env.slow_planner, "llm_fallback_calls", metrics.get("llm_fallback_calls", 0))),
        "metrics": metrics,
    }


class EpisodeMilestoneTracker:
    """Offline timestamp tracker (Section 5.2) keeping unreached events strictly None."""

    def __init__(self, env: FastSlowEnv, start_step: int = 0) -> None:
        self.T95_team: Optional[int] = None
        self.T99_team: Optional[int] = None
        self.T99_first_heavy: Optional[int] = None
        self.T99_all_heavy: Optional[int] = None
        self.T99_all_agents: Optional[int] = None
        self.T_first_zero_valid_frontier: Optional[int] = None
        self.T_first_host_confirmation: Optional[int] = None
        self.T_decentralized_done: Optional[int] = None
        self.T_end: int = int(start_step)
        self.heavy_ids: List[int] = [
            i for i, sp in enumerate(env.role_specs) if sp.clearance == "heavy"
        ]
        self.update(env)

    def update(self, env: FastSlowEnv) -> None:
        s = int(env.step_count)
        self.T_end = s
        union_r = float(env.explored_rate)
        ind_rates = [float(x) for x in env.all_explored_rate]
        min_ind = float(min(ind_rates)) if ind_rates else 0.0

        if self.T95_team is None and union_r >= 0.95:
            self.T95_team = s
        if self.T99_team is None and union_r >= 0.99:
            self.T99_team = s

        if self.heavy_ids and ind_rates:
            heavy_rates = [ind_rates[h] for h in self.heavy_ids if h < len(ind_rates)]
            if self.T99_first_heavy is None and any(r >= 0.99 for r in heavy_rates):
                self.T99_first_heavy = s
            if self.T99_all_heavy is None and heavy_rates and all(r >= 0.99 for r in heavy_rates):
                self.T99_all_heavy = s

        if self.T99_all_agents is None and min_ind >= 0.99:
            self.T99_all_agents = s

        if self.T_first_zero_valid_frontier is None and s >= 15:
            for h in self.heavy_ids:
                if len(env.valid_frontiers[h]) == 0:
                    self.T_first_zero_valid_frontier = s
                    break

        if self.T_first_host_confirmation is None and env.steps_to_host_closure is not None:
            self.T_first_host_confirmation = int(env.steps_to_host_closure)

        if self.T_decentralized_done is None and env._check_decentralized_done():
            self.T_decentralized_done = s

    def to_dict(self) -> Dict[str, Any]:
        t_end_m_t99_team = (self.T_end - self.T99_team) if self.T99_team is not None else None
        t_end_m_t99_all = (self.T_end - self.T99_all_agents) if self.T99_all_agents is not None else None
        t_hc_m_t99_all = (
            (self.T_first_host_confirmation - self.T99_all_agents)
            if (self.T_first_host_confirmation is not None and self.T99_all_agents is not None)
            else None
        )
        return {
            "T95_team": self.T95_team,
            "T99_team": self.T99_team,
            "T99_first_heavy": self.T99_first_heavy,
            "T99_all_heavy": self.T99_all_heavy,
            "T99_all_agents": self.T99_all_agents,
            "T_first_zero_valid_frontier": self.T_first_zero_valid_frontier,
            "T_first_host_confirmation": self.T_first_host_confirmation,
            "T_decentralized_done": self.T_decentralized_done,
            "T_end": self.T_end,
            "T_end_minus_T99_team": t_end_m_t99_team,
            "T_end_minus_T99_all_agents": t_end_m_t99_all,
            "T_hc_minus_T99_all_agents": t_hc_m_t99_all,
        }


# ---------------------------------------------------------------------------
# 3. Cross-Step Spatial Cluster Tracker & Lightweight Step Hooks
# ---------------------------------------------------------------------------


def _extract_vf_cluster_components(
    valid_fr_xy: Optional[np.ndarray],
    map_h: int,
    map_w: int,
    resolution: int = 4,
) -> List[Dict[str, Any]]:
    """Group 2D valid_frontiers points into 8-connected components on res=4 grid."""
    if valid_fr_xy is None or len(valid_fr_xy) == 0:
        return []
    arr = np.asarray(valid_fr_xy, dtype=np.int64).reshape(-1, 2)
    res = int(resolution)
    h_d = max(1, (int(map_h) + res - 1) // res)
    w_d = max(1, (int(map_w) + res - 1) // res)
    gx = np.clip(arr[:, 0] // res, 0, w_d - 1)
    gy = np.clip(arr[:, 1] // res, 0, h_d - 1)
    mask = np.zeros((h_d, w_d), dtype=bool)
    mask[gy, gx] = True
    lbl, n_c = ndimage.label(mask, structure=_STRUCT8)
    pt_lbls = lbl[gy, gx]
    out: List[Dict[str, Any]] = []
    half = res // 2
    for cid in range(1, n_c + 1):
        c_mask = lbl == cid
        bys, bxs = np.nonzero(c_mask)
        pts_c = arr[pt_lbls == cid]
        cx = float(np.mean(bxs) * res + half)
        cy = float(np.mean(bys) * res + half)
        out.append(
            {
                "grid_cells": {(int(bx), int(by)) for bx, by in zip(bxs, bys)},
                "points_xy": pts_c,
                "size_cells": int(len(bxs)),
                "centroid": (cx, cy),
                "bbox_px": (
                    int(np.min(bxs) * res),
                    int(np.min(bys) * res),
                    int((np.max(bxs) + 1) * res),
                    int((np.max(bys) + 1) * res),
                ),
            }
        )
    out.sort(key=lambda d: (-d["size_cells"], d["centroid"][0], d["centroid"][1]))
    return out


class FrontierClusterTracker:
    """Track residual valid frontier clusters across steps for a single robot.

    Matches across steps using dilated cell overlap on the res=4 grid or centroid
    proximity <= 24 px (NOT mere point counts). Records lifetime, disappearance,
    reappearance, survival after self-scan, and reappearance after map sync.
    """

    def __init__(self, robot_id: int, map_h: int, map_w: int, resolution: int = 4) -> None:
        self.robot_id = int(robot_id)
        self.map_h = int(map_h)
        self.map_w = int(map_w)
        self.resolution = int(resolution)
        self._next_cluster_id: int = 1
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.active_track_ids: Set[int] = set()
        self.last_active_by_step: Dict[int, List[int]] = {}

    @staticmethod
    def _dilated_cells(cells: Set[Tuple[int, int]], rad: int = 2) -> Set[Tuple[int, int]]:
        out: Set[Tuple[int, int]] = set()
        for x, y in cells:
            for dx in range(-rad, rad + 1):
                for dy in range(-rad, rad + 1):
                    out.add((x + dx, y + dy))
        return out

    def update(
        self,
        step: int,
        valid_fr_xy: Optional[np.ndarray],
        community_nodes: Optional[Dict[int, Any]],
        self_scan_new_px: int,
        sync_new_px: int,
    ) -> Dict[int, int]:
        """Update track lifetimes; return mapping {comp_idx: persistent_track_id}."""
        comps = _extract_vf_cluster_components(
            valid_fr_xy, self.map_h, self.map_w, resolution=self.resolution
        )
        matched_tracks: Set[int] = set()
        comp_to_tid: Dict[int, int] = {}

        # Match active tracks first, then dormant tracks that might reappear
        for c_idx, comp in enumerate(comps):
            c_cells = comp["grid_cells"]
            c_dil = self._dilated_cells(c_cells, rad=2)
            cx, cy = comp["centroid"]

            best_tid: Optional[int] = None
            best_score: Tuple[int, float, float] = (0, 0.0, float("inf"))
            # Search active tracks first, else all historical tracks
            cand_pools = [
                [tid for tid in self.active_track_ids if tid not in matched_tracks],
                [tid for tid in self.tracks.keys() if tid not in matched_tracks and tid not in self.active_track_ids],
            ]
            for pool_idx, pool in enumerate(cand_pools):
                for tid in pool:
                    tr = self.tracks[tid]
                    t_dil = self._dilated_cells(tr["last_cells"], rad=2)
                    ov = len(c_cells & t_dil) + len(c_dil & tr["last_cells"])
                    tx, ty = tr["last_centroid"]
                    dist = math.hypot(cx - tx, cy - ty)
                    thresh_dist = 24.0 if pool_idx == 0 else 28.0
                    if ov > 0 or dist <= thresh_dist:
                        score = (1 if pool_idx == 0 else 0, float(ov), -dist)
                        if best_tid is None or score > best_score:
                            best_tid = tid
                            best_score = score
                if best_tid is not None:
                    break

            if best_tid is None:
                best_tid = self._next_cluster_id
                self._next_cluster_id += 1
                self.tracks[best_tid] = {
                    "track_id": int(best_tid),
                    "first_seen_step": int(step),
                    "last_seen_step": int(step),
                    "cum_steps": 0,
                    "consec_steps": 0,
                    "max_consec_steps": 0,
                    "ever_disappeared": False,
                    "disappeared_count": 0,
                    "reappeared_count": 0,
                    "reappeared_after_sync_count": 0,
                    "survived_after_self_scan_count": 0,
                    "last_cells": set(),
                    "last_centroid": (cx, cy),
                    "last_size_cells": 0,
                    "last_bbox_px": comp["bbox_px"],
                    "associated_cids": set(),
                    "size_history": [],
                }

            tr = self.tracks[best_tid]
            was_active_prev = best_tid in self.active_track_ids
            if not was_active_prev and tr["cum_steps"] > 0:
                tr["reappeared_count"] += 1
                if sync_new_px > 0:
                    tr["reappeared_after_sync_count"] += 1
                tr["consec_steps"] = 1
            else:
                tr["consec_steps"] += 1
                if was_active_prev and self_scan_new_px > 0:
                    tr["survived_after_self_scan_count"] += 1

            tr["last_seen_step"] = int(step)
            tr["cum_steps"] += 1
            tr["max_consec_steps"] = max(tr["max_consec_steps"], tr["consec_steps"])
            tr["last_cells"] = set(c_cells)
            tr["last_centroid"] = (cx, cy)
            tr["last_size_cells"] = int(comp["size_cells"])
            tr["last_bbox_px"] = comp["bbox_px"]
            tr["size_history"].append((int(step), int(comp["size_cells"])))
            if community_nodes:
                nearest_cid = min(
                    community_nodes.keys(),
                    key=lambda cid: math.hypot(
                        float(community_nodes[cid].centroid[0]) - cx,
                        float(community_nodes[cid].centroid[1]) - cy,
                    ),
                )
                tr["associated_cids"].add(int(nearest_cid))

            matched_tracks.add(best_tid)
            comp_to_tid[c_idx] = best_tid

        for old_tid in list(self.active_track_ids):
            if old_tid not in matched_tracks:
                tr_old = self.tracks[old_tid]
                tr_old["ever_disappeared"] = True
                tr_old["disappeared_count"] += 1
                tr_old["consec_steps"] = 0

        self.active_track_ids = set(matched_tracks)
        self.last_active_by_step[int(step)] = sorted(matched_tracks)
        return comp_to_tid

    def match_point_centroid(self, cx: float, cy: float, cells: Optional[Set[Tuple[int, int]]] = None) -> Optional[Dict[str, Any]]:
        """Lookup tracked cluster record closest / overlapping given cluster."""
        best_tr: Optional[Dict[str, Any]] = None
        best_dist = float("inf")
        for tr in self.tracks.values():
            if cells:
                if cells & self._dilated_cells(tr["last_cells"], rad=2):
                    d = math.hypot(cx - tr["last_centroid"][0], cy - tr["last_centroid"][1])
                    if best_tr is None or d < best_dist:
                        best_tr = tr
                        best_dist = d
                        continue
            d = math.hypot(cx - tr["last_centroid"][0], cy - tr["last_centroid"][1])
            if d <= 28.0 and d < best_dist:
                best_tr = tr
                best_dist = d
        return best_tr

    def summary_rows(self, case_id: str, trial_id: int) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for tid, tr in sorted(self.tracks.items()):
            rows.append(
                {
                    "case_id": case_id,
                    "trial_id": int(trial_id),
                    "robot_id": self.robot_id,
                    "cluster_track_id": int(tid),
                    "first_seen_step": int(tr["first_seen_step"]),
                    "last_seen_step": int(tr["last_seen_step"]),
                    "cum_steps": int(tr["cum_steps"]),
                    "max_consec_steps": int(tr["max_consec_steps"]),
                    "active_at_end": bool(tid in self.active_track_ids),
                    "ever_disappeared": bool(tr["ever_disappeared"]),
                    "disappeared_count": int(tr["disappeared_count"]),
                    "reappeared_count": int(tr["reappeared_count"]),
                    "reappeared_after_sync_count": int(tr["reappeared_after_sync_count"]),
                    "survived_after_self_scan_count": int(tr["survived_after_self_scan_count"]),
                    "last_size_cells": int(tr["last_size_cells"]),
                    "last_cx": round(float(tr["last_centroid"][0]), 2),
                    "last_cy": round(float(tr["last_centroid"][1]), 2),
                    "associated_cids": json.dumps(sorted(tr["associated_cids"])),
                }
            )
        return rows


class EpisodeAuditRecorder:
    """Non-intrusive per-step telemetry & recall-trace collector for all robots.

    Hooks `_scan_and_reveal_local_layers`, `prepare_step_observations`, and `step`
    strictly on the passed env instance. Never touches formal env class methods,
    and avoids heavy per-step raycasting so live vLLM scheduling stays authentic.
    """

    def __init__(self, env: FastSlowEnv, case_id: str, trial_id: int) -> None:
        self.env = env
        self.case_id = str(case_id)
        self.trial_id = int(trial_id)
        self.n_agent = int(env.n_agent)
        self.gt_free = env.ground_truth == 255
        self.milestones = EpisodeMilestoneTracker(env, start_step=int(env.step_count))
        self.cluster_trackers = [
            FrontierClusterTracker(r, env.map_h, env.map_w, resolution=4)
            for r in range(self.n_agent)
        ]

        self.step_rows: List[Dict[str, Any]] = []
        self.recall_trace_rows: List[Dict[str, Any]] = []
        self.saved_checkpoints: Dict[int, Dict[str, Any]] = {}
        self.stall_onset_step: Optional[int] = None

        # Per-robot running streaks & counters
        self._zero_self_scan_streak = [0] * self.n_agent
        self._zero_map_gain_streak = [0] * self.n_agent
        self._zero_team_gain_streak = 0
        self._last_target_cid: List[Optional[int]] = [None] * self.n_agent
        self._target_dwell = [0] * self.n_agent
        self._target_switch_cnt = [0] * self.n_agent
        self._plan_update_cnt = [0] * self.n_agent
        self._last_plan_created: List[int] = [-999] * self.n_agent
        self._last_recall_tgt: List[Optional[int]] = [None] * self.n_agent
        self._pos_hist: List[deque] = [deque(maxlen=25) for _ in range(self.n_agent)]
        self._node_hist: List[deque] = [deque(maxlen=40) for _ in range(self.n_agent)]

        # Transient per-step buffers populated by hooks
        self._step_sync_new_px = [0] * self.n_agent
        self._step_self_scan_px = [0] * self.n_agent
        self._step_team_scan_px = 0
        self._step_newly_obs_fr = [0] * self.n_agent
        self._step_prev_pos = [
            (float(env.robot_positions[r][0]), float(env.robot_positions[r][1]))
            for r in range(self.n_agent)
        ]
        self._step_prev_dist = [float(env.travel_dists[r]) for r in range(self.n_agent)]
        self._step_b_stats: List[Dict[str, float]] = [
            {"nonzero": 0, "max": 0.0} for _ in range(self.n_agent)
        ]
        self._step_pkt_tx_flags: List[int] = [0] * self.n_agent
        self._step_pkt_rx_log: Dict[int, List[Dict[str, Any]]] = {
            r: [] for r in range(self.n_agent)
        }
        self._step_actions: List[int] = [0] * self.n_agent

        self._orig_scan = None
        self._orig_prepare = None
        self._orig_step = None
        self._attached = False

    def attach(self) -> None:
        if self._attached:
            return
        env = self.env
        cls_type = type(env)
        orig_scan = cls_type._scan_and_reveal_local_layers.__get__(env, cls_type)
        orig_prepare = cls_type.prepare_step_observations.__get__(env, cls_type)
        orig_step = cls_type.step.__get__(env, cls_type)
        self._orig_scan = orig_scan
        self._orig_prepare = orig_prepare
        self._orig_step = orig_step
        rec = self
        gt_free = self.gt_free

        def _hooked_scan(robot_id: int, pos: Sequence[float]) -> Tuple[int, int]:
            rid = int(robot_id)
            self_b = (env.robot_beliefs[rid] == 255) & gt_free
            union_b = (env._team_union_belief == 255) & gt_free
            out = orig_scan(rid, pos)
            self_a = (env.robot_beliefs[rid] == 255) & gt_free
            union_a = (env._team_union_belief == 255) & gt_free
            rec._step_self_scan_px[rid] += int(np.count_nonzero(self_a & (~self_b)))
            rec._step_team_scan_px += int(np.count_nonzero(union_a & (~union_b)))
            return out

        def _hooked_prepare(policy_net: Optional[Any] = None, device: Any = "cpu") -> List[Dict[str, Any]]:
            pre_free_masks = [
                (env.robot_beliefs[r] == 255) & gt_free for r in range(rec.n_agent)
            ]
            pre_plan_steps = [
                (int(env.current_plans[r].created_step) if env.current_plans[r] is not None else -999)
                for r in range(rec.n_agent)
            ]
            obs_list = orig_prepare(policy_net=policy_net, device=device)

            cr = getattr(env, "last_comm_result", None)
            for r in range(rec.n_agent):
                post_mask = (env.robot_beliefs[r] == 255) & gt_free
                rec._step_sync_new_px[r] += int(np.count_nonzero(post_mask & (~pre_free_masks[r])))
                if env.current_plans[r] is not None:
                    cs = int(env.current_plans[r].created_step)
                    if cs != pre_plan_steps[r] and cs != rec._last_plan_created[r]:
                        rec._plan_update_cnt[r] += 1
                        rec._last_plan_created[r] = cs
                ob = obs_list[r] if r < len(obs_list) else {}
                n_loc = int(ob.get("n_nodes", 0))
                if "node_inputs" in ob and n_loc > 0:
                    b_col = ob["node_inputs"][:n_loc, 4]
                    rec._step_b_stats[r] = {
                        "nonzero": int(np.count_nonzero(b_col > 1e-6)),
                        "max": float(np.max(b_col)),
                    }
                else:
                    rec._step_b_stats[r] = {"nonzero": 0, "max": 0.0}

                rec._step_tx_summary_for(r)
                if cr is not None:
                    rx_p: List[Dict[str, Any]] = []
                    for sid, pkt in sorted((cr.received_packets.get(r) or {}).items()):
                        rx_p.append(
                            {
                                "from": int(sid),
                                "anom": int(pkt.get("anomaly_flag", 0)),
                                "mode": int(pkt.get("mode", 0)),
                                "via_relay": pkt.get("relayed_via"),
                            }
                        )
                    rec._step_pkt_rx_log[r] = rx_p
                else:
                    rec._step_pkt_rx_log[r] = []
            return obs_list

        def _hooked_step(actions: Sequence[int]) -> Any:
            rec._step_actions = [int(a) for a in actions]
            rec._step_self_scan_px = [0] * rec.n_agent
            rec._step_team_scan_px = 0
            rec._step_prev_pos = [
                (float(env.robot_positions[r][0]), float(env.robot_positions[r][1]))
                for r in range(rec.n_agent)
            ]
            rec._step_prev_dist = [float(env.travel_dists[r]) for r in range(rec.n_agent)]
            pre_fr = [len(env.frontiers[r]) if env.frontiers[r] is not None else 0 for r in range(rec.n_agent)]
            pre_fr_sets = [
                {pt_tuple(p) for p in env.frontiers[r]} if (env.frontiers[r] is not None and len(env.frontiers[r]) > 0) else set()
                for r in range(rec.n_agent)
            ]
            out = orig_step(actions)
            for r in range(rec.n_agent):
                post_set = (
                    {pt_tuple(p) for p in env.frontiers[r]}
                    if (env.frontiers[r] is not None and len(env.frontiers[r]) > 0)
                    else set()
                )
                rec._step_newly_obs_fr[r] = len(pre_fr_sets[r] - post_set)
            rec.record_end_of_step()
            # Reset prepare accumulation buffer for next step cycle
            rec._step_sync_new_px = [0] * rec.n_agent
            return out

        env._scan_and_reveal_local_layers = _hooked_scan  # type: ignore[method-assign]
        env.prepare_step_observations = _hooked_prepare  # type: ignore[method-assign]
        env.step = _hooked_step  # type: ignore[method-assign]
        self._attached = True

    def _step_tx_summary_for(self, rid: int) -> None:
        self._step_pkt_tx_flags[rid] = int(self.env._compute_local_anomaly_flag(rid))

    def detach(self) -> None:
        if not self._attached:
            return
        if self._orig_scan is not None:
            self.env._scan_and_reveal_local_layers = self._orig_scan  # type: ignore[method-assign]
        if self._orig_prepare is not None:
            self.env.prepare_step_observations = self._orig_prepare  # type: ignore[method-assign]
        if self._orig_step is not None:
            self.env.step = self._orig_step  # type: ignore[method-assign]
        self._attached = False

    def record_end_of_step(self) -> None:
        env = self.env
        self.milestones.update(env)
        s = int(env.step_count)
        dec_done = bool(env._check_decentralized_done())
        host_rate = float(env._compute_host_explored_rate())
        union_rate = float(env.explored_rate)
        ind_rates = [float(x) for x in env.all_explored_rate]
        min_ind = float(min(ind_rates)) if ind_rates else 0.0

        if self._step_team_scan_px > 0:
            self._zero_team_gain_streak = 0
        else:
            self._zero_team_gain_streak += 1

        any_heavy_stalled_with_vf = False
        cr = getattr(env, "last_comm_result", None)
        blackout_now = bool(env.comm_channel.is_in_blackout(s)) if hasattr(env.comm_channel, "is_in_blackout") else False
        num_dropped_now = int(cr.step_bits.get("num_dropped_links", 0)) if cr is not None else 0

        for r in range(self.n_agent):
            self_scan = int(self._step_self_scan_px[r])
            sync_new = int(self._step_sync_new_px[r])
            tot_gain = self_scan + sync_new
            self._zero_self_scan_streak[r] = 0 if self_scan > 0 else (self._zero_self_scan_streak[r] + 1)
            self._zero_map_gain_streak[r] = 0 if tot_gain > 0 else (self._zero_map_gain_streak[r] + 1)

            px, py = float(env.robot_positions[r][0]), float(env.robot_positions[r][1])
            prevx, prevy = self._step_prev_pos[r]
            d_step = float(env.travel_dists[r]) - self._step_prev_dist[r]
            self._pos_hist[r].append((round(px, 1), round(py, 1)))
            gg = env.graph_generators[r]
            if gg.node_coords is not None and len(gg.node_coords) > 0:
                cidx = gg.find_closest_index_from_coords(
                    gg.node_coords.astype(np.float64), np.array([px, py], dtype=np.float64)
                )
                cnode = pt_tuple(gg.node_coords[cidx])
            else:
                cnode = (int(round(px)), int(round(py)))
            self._node_hist[r].append(cnode)

            # Spatial oscillation & loop stats over recent 20 steps
            hist20 = list(self._node_hist[r])[-20:]
            uniq20 = len(set(hist20))
            revisit_ratio20 = float(len(hist20) - uniq20) / float(max(1, len(hist20)))
            hist8 = list(self._node_hist[r])[-8:]
            osc2 = bool(len(hist8) >= 6 and len(set(hist8)) <= 2)

            plan = env.current_plans[r]
            mode_s = str(plan.mode).upper() if plan is not None else "NONE"
            tseq = list(plan.target_sequence) if (plan is not None and plan.target_sequence) else []
            tcid = int(tseq[0]) if tseq else None
            rhub = int(plan.rendezvous_hub) if (plan is not None and plan.rendezvous_hub is not None) else None
            mp_len = len(plan.macro_path) if (plan is not None and plan.macro_path) else 0
            mp_end = plan.macro_path[-1] if (plan is not None and plan.macro_path) else (px, py)
            rsumm = str(getattr(plan, "reason_summary", "")) if plan is not None else ""
            in_fb = bool(any(k in rsumm.lower() for k in ("fallback", "bootstrap", "heuristic", "recall_sweep")))

            if tcid != self._last_target_cid[r]:
                if self._last_target_cid[r] is not None:
                    self._target_switch_cnt[r] += 1
                self._last_target_cid[r] = tcid
                self._target_dwell[r] = 1
            else:
                self._target_dwell[r] += 1

            # Frontiers & cluster tracking
            raw_fr = env.frontiers[r]
            val_fr = env.valid_frontiers[r]
            raw_cnt = int(len(raw_fr)) if raw_fr is not None else 0
            val_cnt = int(len(val_fr)) if val_fr is not None else 0

            cg = env.topo_managers[r].community_graph
            cg_nodes = getattr(cg, "nodes", None) or {}
            curr_cid = (
                int(
                    min(
                        cg_nodes.keys(),
                        key=lambda c: math.hypot(
                            float(cg_nodes[c].centroid[0]) - px,
                            float(cg_nodes[c].centroid[1]) - py,
                        ),
                    )
                )
                if cg_nodes
                else None
            )
            self.cluster_trackers[r].update(
                step=s,
                valid_fr_xy=val_fr,
                community_nodes=cg_nodes,
                self_scan_new_px=self_scan,
                sync_new_px=sync_new,
            )

            # Cached utilities on node_coords & global_graph (fast vectorized numpy)
            coords = gg.node_coords
            n_all = int(len(coords)) if coords is not None else 0
            cu = (
                np.asarray(gg.node_utility, dtype=np.float64).reshape(-1)
                if (gg.node_utility is not None and len(gg.node_utility) == n_all)
                else np.zeros(0, dtype=np.float64)
            )
            all_gt0 = int(np.count_nonzero(cu > 0.0)) if len(cu) > 0 else 0
            all_ge3 = int(np.count_nonzero(cu >= 3.0)) if len(cu) > 0 else 0
            all_ge5 = int(np.count_nonzero(cu >= 5.0)) if len(cu) > 0 else 0
            all_max_u = float(np.max(cu)) if len(cu) > 0 else 0.0
            all_sum_u = float(np.sum(cu)) if len(cu) > 0 else 0.0
            vis_set = gg.visited_nodes_set
            n_vis = int(len(vis_set))
            all_unvis_gt0 = 0
            if all_gt0 > 0 and coords is not None:
                pos_idxs = np.nonzero(cu > 0.0)[0]
                for idx_p in pos_idxs:
                    if pt_tuple(coords[idx_p]) not in vis_set:
                        all_unvis_gt0 += 1

            # Global graph stats via coord index map
            gg_pts = list(gg.global_graph.nodes) if getattr(gg.global_graph, "nodes", None) else []
            n_gg = len(gg_pts)
            coord_map = {pt_tuple(coords[idx_c]): idx_c for idx_c in range(n_all)} if n_all > 0 else {}
            gg_gt0 = 0
            gg_unvis_gt0 = 0
            gg_max_u = 0.0
            gg_sum_u = 0.0
            for gp in gg_pts:
                gpt = pt_tuple(gp)
                idx_c = coord_map.get(gpt)
                if idx_c is not None and idx_c < len(cu):
                    uv = float(cu[idx_c])
                    if uv > 0.0:
                        gg_gt0 += 1
                        gg_sum_u += uv
                        if uv > gg_max_u:
                            gg_max_u = uv
                        if gpt not in vis_set:
                            gg_unvis_gt0 += 1

            # CommunityGraph stats (Section 5.5)
            comm_sum_u = sum(float(getattr(cn, "total_utility", 0.0)) for cn in cg_nodes.values())
            comm_sum_raw_fc = sum(int(getattr(cn, "frontier_count", 0)) for cn in cg_nodes.values())
            comm_sum_val_fc = sum(int(getattr(cn, "valid_frontier_count", 0)) for cn in cg_nodes.values())
            comm_eff_list = [
                int(env._node_effective_frontiers(r, cn, cg_nodes)) for cn in cg_nodes.values()
            ]
            comm_sum_eff = int(sum(comm_eff_list))
            comm_val_pos_raw0 = int(
                sum(
                    1
                    for cn in cg_nodes.values()
                    if int(getattr(cn, "valid_frontier_count", 0)) > 0
                    and int(getattr(cn, "frontier_count", 0)) <= 0
                )
            )
            comm_cleared_cnt = int(sum(1 for cn in cg_nodes.values() if bool(getattr(cn, "is_cleared", False))))

            t_cn = cg_nodes.get(tcid) if tcid is not None else None
            t_u = float(getattr(t_cn, "total_utility", 0.0)) if t_cn is not None else -1.0
            t_fc = int(getattr(t_cn, "frontier_count", 0)) if t_cn is not None else -1
            t_vfc = int(getattr(t_cn, "valid_frontier_count", 0)) if t_cn is not None else -1
            t_eff = int(env._node_effective_frontiers(r, t_cn, cg_nodes)) if t_cn is not None else -1
            t_vis_r = float(getattr(t_cn, "visited_ratio", 0.0)) if t_cn is not None else -1.0
            t_clr = bool(getattr(t_cn, "is_cleared", False)) if t_cn is not None else False
            t_upd = int(getattr(t_cn, "last_updated_step", -1)) if t_cn is not None else -1

            role_s = str(env.team_roles[r])
            clear_s = str(env.role_specs[r].clearance)
            if (
                clear_s == "heavy"
                and val_cnt > 0
                and self._zero_team_gain_streak >= 15
                and union_rate >= 0.99
                and (not env.host_confirmed[r])
            ):
                any_heavy_stalled_with_vf = True

            # Nearest valid frontier Euclidean distance & macro_end alignment
            near_vf_d = -1.0
            macro_vs_vf_cos = float("nan")
            if val_cnt > 0:
                vf_arr = np.asarray(val_fr, dtype=np.float64).reshape(-1, 2)
                d_v = np.hypot(vf_arr[:, 0] - px, vf_arr[:, 1] - py)
                near_idx = int(np.argmin(d_v))
                near_vf_d = float(d_v[near_idx])
                vx = float(vf_arr[near_idx, 0]) - px
                vy = float(vf_arr[near_idx, 1]) - py
                mx = float(mp_end[0]) - px
                my = float(mp_end[1]) - py
                vn = math.hypot(vx, vy)
                mn = math.hypot(mx, my)
                if vn > 1e-3 and mn > 1e-3:
                    macro_vs_vf_cos = float((vx * mx + vy * my) / (vn * mn))

            llm_obj = env.slow_planner
            llm_calls = int(getattr(llm_obj, "llm_calls", 0)) if llm_obj is not None else 0
            llm_fb = int(getattr(llm_obj, "llm_fallback_calls", 0)) if llm_obj is not None else 0

            row = {
                "case_id": self.case_id,
                "trial_id": self.trial_id,
                "step": s,
                "robot_id": r,
                "role": role_s,
                "clearance": clear_s,
                "pos_x": round(px, 2),
                "pos_y": round(py, 2),
                "prev_x": round(prevx, 2),
                "prev_y": round(prevy, 2),
                "step_dist": round(d_step, 3),
                "travel_dist": round(float(env.travel_dists[r]), 2),
                "action_idx": int(self._step_actions[r]) if r < len(self._step_actions) else 0,
                "current_mode": mode_s,
                "current_cid": -1 if curr_cid is None else int(curr_cid),
                "target_cid": -1 if tcid is None else int(tcid),
                "rendezvous_hub": -1 if rhub is None else int(rhub),
                "target_seq": json.dumps(tseq),
                "macro_end_x": round(float(mp_end[0]), 2),
                "macro_end_y": round(float(mp_end[1]), 2),
                "macro_path_len": int(mp_len),
                "fast_behavior": str(env.fast_behaviors[r]),
                "b_eff_nonzero": int(self._step_b_stats[r]["nonzero"]),
                "b_eff_max": round(float(self._step_b_stats[r]["max"]), 4),
                "host_confirmed": bool(env.host_confirmed[r]),
                "recall_received": bool(env.recall_received[r]),
                "stand_down": bool(env.stand_down[r]),
                "closure_confirm_streak": int(env.closure_confirm_streak[r]),
                "recall_host_id": -1 if env.recall_host_id is None else int(env.recall_host_id),
                "decentralized_done": dec_done,
                "host_explored_rate": round(host_rate, 6),
                "team_union_explored_rate": round(union_rate, 6),
                "individual_explored_rate": round(ind_rates[r], 6),
                "min_ind_explored_rate": round(min_ind, 6),
                "self_scan_new_px": self_scan,
                "sync_new_px": sync_new,
                "team_scan_new_px": int(self._step_team_scan_px),
                "newly_obs_frontiers": int(self._step_newly_obs_fr[r]),
                "zero_self_scan_streak": int(self._zero_self_scan_streak[r]),
                "zero_map_gain_streak": int(self._zero_map_gain_streak[r]),
                "zero_team_gain_streak": int(self._zero_team_gain_streak),
                "unsynced_peers_cnt": int(len(env._get_unsynced_peers(r))),
                "raw_frontier_count": raw_cnt,
                "valid_frontier_count": val_cnt,
                "active_vf_clusters": int(len(self.cluster_trackers[r].active_track_ids)),
                "nearest_vf_dist": round(near_vf_d, 2),
                "macro_vs_vf_cos": "" if math.isnan(macro_vs_vf_cos) else round(macro_vs_vf_cos, 4),
                "all_n_nodes": n_all,
                "all_visited_nodes": n_vis,
                "all_cached_u_gt0": all_gt0,
                "all_cached_u_ge3": all_ge3,
                "all_cached_u_ge5": all_ge5,
                "all_cached_u_max": round(all_max_u, 2),
                "all_cached_u_sum": round(all_sum_u, 2),
                "all_unvisited_cached_u_gt0": all_unvis_gt0,
                "gg_n_nodes": n_gg,
                "gg_cached_u_gt0": gg_gt0,
                "gg_unvisited_cached_u_gt0": gg_unvis_gt0,
                "gg_cached_u_max": round(gg_max_u, 2),
                "gg_cached_u_sum": round(gg_sum_u, 2),
                "vf_gt0_and_all_cached_u0": bool(val_cnt > 0 and all_max_u <= 0.0),
                "vf_gt0_and_unvis_cached_u0": bool(val_cnt > 0 and all_unvis_gt0 == 0),
                "comm_count": int(len(cg_nodes)),
                "comm_sum_total_utility": round(comm_sum_u, 2),
                "comm_sum_frontier_count": int(comm_sum_raw_fc),
                "comm_sum_valid_frontier_count": int(comm_sum_val_fc),
                "comm_sum_effective_frontier_count": int(comm_sum_eff),
                "comm_val_pos_but_raw_fc0_cnt": int(comm_val_pos_raw0),
                "comm_cleared_cnt": int(comm_cleared_cnt),
                "vf_gt0_and_all_comm_eff0": bool(val_cnt > 0 and comm_sum_eff == 0),
                "tgt_total_utility": round(t_u, 2),
                "tgt_frontier_count": t_fc,
                "tgt_valid_frontier_count": t_vfc,
                "tgt_effective_frontier_count": t_eff,
                "tgt_visited_ratio": round(t_vis_r, 4),
                "tgt_is_cleared": t_clr,
                "tgt_last_updated_step": t_upd,
                "plan_update_cnt": int(self._plan_update_cnt[r]),
                "target_switch_cnt": int(self._target_switch_cnt[r]),
                "target_dwell_steps": int(self._target_dwell[r]),
                "curr_eq_target": bool(curr_cid is not None and tcid is not None and curr_cid == tcid),
                "in_fallback_plan": in_fb,
                "unique_nodes_last20": int(uniq20),
                "revisit_ratio_last20": round(revisit_ratio20, 4),
                "oscillation_2node": osc2,
                "blackout_now": blackout_now,
                "num_dropped_links": num_dropped_now,
                "llm_calls_cum": llm_calls,
                "llm_fallback_cum": llm_fb,
                "tx_anomaly_flag": int(self._step_pkt_tx_flags[r]),
            }
            self.step_rows.append(row)

            # Section 8 recall trace whenever any robot confirmed OR during recall phase
            if any(env.host_confirmed) or any(env.recall_received):
                self._record_recall_trace_for_robot(s, r, cr, blackout_now, num_dropped_now)

        if any_heavy_stalled_with_vf and self.stall_onset_step is None:
            self.stall_onset_step = s

    def _record_recall_trace_for_robot(
        self,
        step: int,
        r: int,
        cr: Any,
        blackout_now: bool,
        num_dropped_now: int,
    ) -> None:
        env = self.env
        links_r = cr.link_states[r] if cr is not None else []
        eff_links_r = cr.effective_link_states[r] if cr is not None else []
        dists_r = [
            round(
                math.hypot(
                    float(env.robot_positions[r][0]) - float(env.robot_positions[k][0]),
                    float(env.robot_positions[r][1]) - float(env.robot_positions[k][1]),
                ),
                1,
            )
            for k in range(self.n_agent)
        ]
        unacked = env._get_unacked_recall_peers(r)
        cur_tgt = env._recall_sweep_target_pid[r]
        switched_tgt = bool(
            self._last_recall_tgt[r] is not None and cur_tgt != self._last_recall_tgt[r]
        )
        self._last_recall_tgt[r] = cur_tgt
        cg = env.topo_managers[r].community_graph
        nodes = getattr(cg, "nodes", None) or {}
        tgt_xy = None
        tgt_age = None
        if cur_tgt is not None:
            tgt_xy, _ = env._resolve_peer_comm_xy_and_cid(r, int(cur_tgt), nodes)
            if env.teammate_known_positions[r][int(cur_tgt)] is not None:
                tgt_age = 0
            else:
                lc = int((env.teammate_intent_beliefs[r].get(int(cur_tgt)) or {}).get("last_comm_step", -1))
                tgt_age = int(step - lc) if lc >= 0 else -1

        plan = env.current_plans[r]
        mp_end = plan.macro_path[-1] if (plan is not None and plan.macro_path) else (0.0, 0.0)
        rx_log = self._step_pkt_rx_log[r]
        rx_recall_from = [x["from"] for x in rx_log if x["anom"] == ANOMALY_MISSION_COMPLETE_RECALL]
        rx_ack_from = [x["from"] for x in rx_log if x["anom"] == ANOMALY_RECALL_ACK]
        rx_relay_from = [x["from"] for x in rx_log if x["via_relay"] is not None]

        self.recall_trace_rows.append(
            {
                "case_id": self.case_id,
                "trial_id": self.trial_id,
                "step": step,
                "robot_id": r,
                "role": str(env.team_roles[r]),
                "clearance": str(env.role_specs[r].clearance),
                "pos_x": round(float(env.robot_positions[r][0]), 2),
                "pos_y": round(float(env.robot_positions[r][1]), 2),
                "host_confirmed": bool(env.host_confirmed[r]),
                "recall_received": bool(env.recall_received[r]),
                "stand_down": bool(env.stand_down[r]),
                "recall_host_id": -1 if env.recall_host_id is None else int(env.recall_host_id),
                "peer_recall_confirmed": json.dumps([bool(x) for x in env.peer_recall_confirmed[r]]),
                "unacked_peers": json.dumps(unacked),
                "tx_anomaly_flag": int(self._step_pkt_tx_flags[r]),
                "rx_recall_from": json.dumps(rx_recall_from),
                "rx_ack_from": json.dumps(rx_ack_from),
                "rx_relayed_from": json.dumps(rx_relay_from),
                "blackout_now": blackout_now,
                "num_dropped_links": num_dropped_now,
                "link_states": json.dumps(links_r),
                "effective_link_states": json.dumps(eff_links_r),
                "peer_distances_px": json.dumps(dists_r),
                "recall_target_pid": -1 if cur_tgt is None else int(cur_tgt),
                "recall_target_switched": switched_tgt,
                "recall_target_xy": json.dumps(
                    [round(tgt_xy[0], 1), round(tgt_xy[1], 1)] if tgt_xy is not None else []
                ),
                "recall_target_comm_age": -1 if tgt_age is None else int(tgt_age),
                "checked_peers": json.dumps(sorted(env._recall_checked_peer_coords[r].keys())),
                "active_patrol_hub": (
                    -1 if env._recall_active_patrol_hub[r] is None else int(env._recall_active_patrol_hub[r])
                ),
                "macro_end_x": round(float(mp_end[0]), 2),
                "macro_end_y": round(float(mp_end[1]), 2),
                "decentralized_done": bool(env._check_decentralized_done()),
            }
        )


# ---------------------------------------------------------------------------
# 4. Exact Snapshot Capture & Restore (No Forced Flag Overrides!)
# ---------------------------------------------------------------------------


_IMMUTABLE_ENV_ATTRS: Tuple[str, ...] = (
    "building",
    "ground_truth",
    "_gt_room_type_grid",
    "_gt_rf_shield_grid",
    "_gt_hazard_grid",
    "_rf_attenuation_grid",
)


def capture_audit_snapshot(
    env: FastSlowEnv,
    include_comm_log: bool = True,
    copy_nodes_list: bool = True,
) -> Dict[str, Any]:
    """Deep-copy mutable FastSlowEnv state cleanly, preserving all closure/stand-down flags."""
    rng_state = capture_global_rng_states()
    saved_sp = env.slow_planner
    proxy_state = None
    sp_kind = "other"
    if hasattr(saved_sp, "snapshot_state") and hasattr(saved_sp, "restore_state"):
        sp_kind = "proxy"
        proxy_state = saved_sp.snapshot_state()
        env.slow_planner = None
    elif isinstance(saved_sp, HeuristicSlowPlanner):
        sp_kind = "heuristic"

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
                "lf": set(gg._los_free_cache) if gg._los_free_cache is not None else set(),
                "lw": set(gg._los_wall_cache) if gg._los_wall_cache is not None else set(),
                "g": gg.graph,
                "gg": gg.global_graph,
                "nl": gg.nodes_list,
            }
        )
        gg.uniform_points = None
        gg.graph = None
        gg.global_graph = None
        gg.nodes_list = None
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
            gg._los_free_cache = set(sv["lf"])
            gg._los_wall_cache = set(sv["lw"])
            gg.graph = sv["g"]
            gg.global_graph = sv["gg"]
            gg.nodes_list = sv["nl"]

            cgg = env_clone.graph_generators[idx]
            cgg.uniform_points = sv["uni"]
            cgg.graph = _fast_clone_graph(sv["g"])
            cgg.global_graph = _fast_clone_graph(sv["gg"])
            cgg.nodes_list = _fast_clone_nodes_list(sv["nl"]) if copy_nodes_list else []
            cgg._los_free_cache = set(sv["lf"]) if include_comm_log else set()
            cgg._los_wall_cache = set(sv["lw"]) if include_comm_log else set()
        if saved_step_log is not None:
            env.comm_channel.step_bits_log = saved_step_log

    # Strip any instance-bound hooks from cloned env
    for _hook_attr in (
        "_update_host_closure_state",
        "_update_communities_and_slow_plans",
        "_scan_and_reveal_local_layers",
        "prepare_step_observations",
        "step",
    ):
        env_clone.__dict__.pop(_hook_attr, None)

    return {
        "env_clone": env_clone,
        "sp_kind": sp_kind,
        "proxy_state": proxy_state,
        "rng_state": rng_state,
        "step_count": int(env.step_count),
        "direct_submit_step": copy.deepcopy(getattr(env, "_direct_submit_step", {})),
        "pending_direct_force": copy.deepcopy(getattr(env, "_pending_direct_force", {})),
    }


def restore_audit_snapshot(
    snap: Dict[str, Any],
    proxy: Optional[Any] = None,
    attach_proxy: bool = True,
) -> FastSlowEnv:
    """Restore isolated FastSlowEnv clone with exact state (flags & RNG preserved)."""
    src_env: FastSlowEnv = snap["env_clone"]
    saved_imm: Dict[str, Any] = {}
    for attr in _IMMUTABLE_ENV_ATTRS:
        if hasattr(src_env, attr):
            saved_imm[attr] = getattr(src_env, attr)
            setattr(src_env, attr, None)
    saved_gg: List[Dict[str, Any]] = []
    for gg in src_env.graph_generators:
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
        gg._los_free_cache = None
        gg._los_wall_cache = None
    try:
        env_b: FastSlowEnv = copy.deepcopy(src_env)
    finally:
        for attr, val in saved_imm.items():
            setattr(src_env, attr, val)
            setattr(env_b, attr, val)
        for idx, gg in enumerate(src_env.graph_generators):
            sv = saved_gg[idx]
            gg.uniform_points = sv["uni"]
            gg._los_free_cache = sv["lf"]
            gg._los_wall_cache = sv["lw"]
            gg.graph = sv["g"]
            gg.global_graph = sv["gg"]
            gg.nodes_list = sv["nl"]

            bgg = env_b.graph_generators[idx]
            bgg.uniform_points = sv["uni"]
            bgg.graph = _fast_clone_graph(sv["g"])
            bgg.global_graph = _fast_clone_graph(sv["gg"])
            bgg.nodes_list = _fast_clone_nodes_list(sv["nl"]) if sv["nl"] else []
            bgg._los_free_cache = set(sv["lf"]) if sv["lf"] is not None else set()
            bgg._los_wall_cache = set(sv["lw"]) if sv["lw"] is not None else set()

    if snap.get("sp_kind") == "proxy" and attach_proxy:
        assert proxy is not None
        proxy.restore_state(snap["proxy_state"])
        proxy.bind_step_getter(lambda e=env_b: int(e.step_count))
        env_b.slow_planner = proxy

    env_b._direct_submit_step = copy.deepcopy(snap["direct_submit_step"])
    env_b._pending_direct_force = copy.deepcopy(snap["pending_direct_force"])
    for _hook_attr in (
        "_update_host_closure_state",
        "_update_communities_and_slow_plans",
        "_scan_and_reveal_local_layers",
        "prepare_step_observations",
        "step",
    ):
        env_b.__dict__.pop(_hook_attr, None)
    restore_global_rng_states(snap["rng_state"])
    return env_b


def save_portable_snapshot(
    snap: Dict[str, Any],
    out_path: str,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Save compressed portable checkpoint stripping ground_truth/static grids to keep compact."""
    env_c: FastSlowEnv = snap["env_clone"]
    saved_imm: Dict[str, Any] = {}
    for attr in _IMMUTABLE_ENV_ATTRS:
        if hasattr(env_c, attr):
            saved_imm[attr] = getattr(env_c, attr)
            setattr(env_c, attr, None)
    # Also strip large LOS string/tuple caches that rebuild lazily if needed
    saved_caches: List[Tuple[Any, Any]] = []
    for gg in env_c.graph_generators:
        saved_caches.append((gg._los_free_cache, gg._los_wall_cache))
        gg._los_free_cache = set()
        gg._los_wall_cache = set()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "snap": snap,
        "meta": dict(meta or {}),
    }
    try:
        with gzip.open(out_path, "wb", compresslevel=3) as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        for attr, val in saved_imm.items():
            setattr(env_c, attr, val)
        for idx, gg in enumerate(env_c.graph_generators):
            gg._los_free_cache, gg._los_wall_cache = saved_caches[idx]
    return out_path


def load_portable_snapshot(
    in_path: str,
    building: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load portable snapshot and re-attach immutable building & GT reference grids cleanly."""
    with gzip.open(in_path, "rb") as f:
        payload = pickle.load(f)
    snap: Dict[str, Any] = payload["snap"]
    env_c: FastSlowEnv = snap["env_clone"]
    # Reconstruct immutable GT grids identically to FastSlowEnv._apply_map_source
    if building is not None:
        env_c.building = building
        occ = np.asarray(building.occupancy, dtype=np.int32)
        gt = ((occ > 150).astype(np.int32) * 254 + 1).astype(np.int32)
        env_c.ground_truth = gt
        env_c._gt_room_type_grid = np.asarray(building.room_type_grid, dtype=np.uint8).copy()
        env_c._gt_rf_shield_grid = np.asarray(building.rf_shield_grid, dtype=np.float32).copy()
        env_c._gt_hazard_grid = np.asarray(building.hazard_grid, dtype=np.uint8).copy()
        env_c._rf_attenuation_grid = np.where(
            gt == 1,
            np.maximum(env_c._gt_rf_shield_grid, 1.0),
            env_c._gt_rf_shield_grid,
        ).astype(np.float32)
    return snap, dict(payload.get("meta") or {})


# ---------------------------------------------------------------------------
# 5. Offline 3-Level Residual Frontier Reachability & F1-F8 Classifier
# ---------------------------------------------------------------------------


def _build_belief_free_bfs_distance(
    belief: np.ndarray,
    own_pos: Sequence[float],
    local_hazard: Optional[np.ndarray],
    clearance: str,
    resolution: int = 4,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Run 8-connected BFS on res=4 belief free grid respecting obstacle & clearance."""
    res = int(resolution)
    h, w = belief.shape[:2]
    down_free = _downsample_min(belief, res) == 255
    if str(clearance).lower() == "light" and local_hazard is not None:
        # Block 4x4 block if any pixel has revealed heavy-only hazard
        hd, wd = down_free.shape
        haz_clip = local_hazard[: hd * res, : wd * res]
        haz_blk = (haz_clip.reshape(hd, res, wd, res) == HAZARD_HEAVY_ONLY).any(axis=(1, 3))
        down_free = down_free & (~haz_blk)

    hd, wd = down_free.shape
    sx = int(np.clip(round(float(own_pos[0])) // res, 0, wd - 1))
    sy = int(np.clip(round(float(own_pos[1])) // res, 0, hd - 1))
    if not down_free[sy, sx]:
        # Snap to closest free 4x4 cell within 5 blocks
        ys_f, xs_f = np.nonzero(down_free)
        if len(xs_f) > 0:
            d2 = (xs_f - sx) ** 2 + (ys_f - sy) ** 2
            idx0 = int(np.argmin(d2))
            if d2[idx0] <= 25:
                sx, sy = int(xs_f[idx0]), int(ys_f[idx0])

    dist_grid = np.full((hd, wd), np.inf, dtype=np.float64)
    if not down_free[sy, sx]:
        return dist_grid, (sx, sy)

    dist_grid[sy, sx] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, sx, sy)]
    nbrs = [
        (1, 0, float(res)),
        (-1, 0, float(res)),
        (0, 1, float(res)),
        (0, -1, float(res)),
        (1, 1, float(res) * math.sqrt(2.0)),
        (1, -1, float(res) * math.sqrt(2.0)),
        (-1, 1, float(res) * math.sqrt(2.0)),
        (-1, -1, float(res) * math.sqrt(2.0)),
    ]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist_grid[y, x] + 1e-9:
            continue
        for dx, dy, step_len in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < wd and 0 <= ny < hd):
                continue
            if not down_free[ny, nx]:
                continue
            # Prevent diagonal corner-cutting through walls/unknown
            if dx != 0 and dy != 0 and (not down_free[y, nx] or not down_free[ny, x]):
                continue
            nd = d + step_len
            if nd < dist_grid[ny, nx]:
                dist_grid[ny, nx] = nd
                heapq.heappush(pq, (nd, nx, ny))
    return dist_grid, (sx, sy)


def _eval_ray_clear_toward_frontier(
    vp_xy: Sequence[float],
    target_xy: Sequence[float],
    robot_belief: np.ndarray,
) -> bool:
    """True if ray from free vp_xy toward target_xy is clear of walls/unknown before reaching target cell."""
    h, w = robot_belief.shape[:2]
    x0 = int(round(float(vp_xy[0])))
    y0 = int(round(float(vp_xy[1])))
    x1 = int(round(float(target_xy[0])))
    y1 = int(round(float(target_xy[1])))
    if not (0 <= x0 < w and 0 <= y0 < h and 0 <= x1 < w and 0 <= y1 < h):
        return False
    if int(robot_belief[y0, x0]) != 255:
        return False
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    n_steps = max(dx, dy, 1)
    xs = np.rint(np.linspace(x0, x1, n_steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, n_steps + 1)).astype(np.int32)
    # Allow stopping cleanly upon entering target's 4x4 frontier block neighborhood (<= 3 px)
    dist_to_end = np.maximum(np.abs(xs - x1), np.abs(ys - y1))
    interior = dist_to_end > 3
    if not np.any(interior):
        return True
    return bool(np.all(robot_belief[ys[interior], xs[interior]] == 255))


def _run_level3_sensor_probe(
    vp_xy: Sequence[float],
    cluster_mask_px: np.ndarray,
    robot_belief: np.ndarray,
    ground_truth: np.ndarray,
    cluster_bbox_pad: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """Offline Level-3 real LiDAR probe on a disposable belief copy (strictly offline eval!)."""
    b_copy = robot_belief.copy()
    _fast_sensor_scan(vp_xy, float(SENSOR_RANGE), ground_truth, b_copy)
    new_gt_free = int(np.count_nonzero((robot_belief != 255) & (b_copy == 255) & (ground_truth == 255)))
    new_known_any = int(np.count_nonzero((robot_belief == 127) & (b_copy != 127)))

    x0, y0, x1, y1 = cluster_bbox_pad
    h, w = b_copy.shape[:2]
    rx0, ry0 = max(0, x0 - 96), max(0, y0 - 96)
    rx1, ry1 = min(w, x1 + 96), min(h, y1 + 96)
    # Align ROI to 4-pixel grid for exact extract_valid_frontiers equivalence
    rx0 = (rx0 // 4) * 4
    ry0 = (ry0 // 4) * 4
    rx1 = min(w, ((rx1 + 3) // 4) * 4)
    ry1 = min(h, ((ry1 + 3) // 4) * 4)

    sub_after, _, _ = extract_valid_frontiers(b_copy[ry0:ry1, rx0:rx1])
    sub_before, _, _ = extract_valid_frontiers(robot_belief[ry0:ry1, rx0:rx1])
    dil_mask = ndimage.binary_dilation(cluster_mask_px[ry0:ry1, rx0:rx1], structure=_STRUCT8, iterations=6)

    def _cnt_in_region(pts: np.ndarray) -> int:
        if pts is None or len(pts) == 0:
            return 0
        lx = np.clip(pts[:, 0].astype(np.int64), 0, (rx1 - rx0) - 1)
        ly = np.clip(pts[:, 1].astype(np.int64), 0, (ry1 - ry0) - 1)
        return int(np.count_nonzero(dil_mask[ly, lx]))

    rem_before = _cnt_in_region(sub_before)
    rem_after = _cnt_in_region(sub_after)
    return {
        "vp_xy": (float(vp_xy[0]), float(vp_xy[1])),
        "new_gt_free_px": new_gt_free,
        "new_known_any_px": new_known_any,
        "vf_before_local": rem_before,
        "vf_after_local": rem_after,
        "vf_eliminated": bool(rem_before > 0 and rem_after == 0),
        "vf_reduced": bool(rem_after < rem_before),
    }


def _classify_cluster_f_codes(rec: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Assign primary & secondary F1-F8 classification from quantitative Level 1-3 + GT audit."""
    flags: List[str] = []

    gt_free_pocket = int(rec["pocket_gt_free_px"])
    max_wall_edt = float(rec["pocket_max_free_wall_edt"])
    teammate_ov = int(rec["pocket_teammate_already_known_free_px"])
    g_best_free = int(rec["best_graph_new_gt_free_px"])
    g_best_elim = bool(rec["best_graph_vf_eliminated"])
    b_best_free = int(rec["best_belief_new_gt_free_px"])
    b_best_elim = bool(rec["best_belief_vf_eliminated"])
    n_l1_reach = int(rec["n_level1_reach_within_80"])
    n_l1_unvis = int(rec["n_level1_unvisited_within_80"])
    n_l1_pos_u = int(rec["n_level1_pos_cached_util"])
    comm_eff0 = bool(rec["assoc_comm_eff0"])
    comm_fc0_vfgt0 = bool(rec["assoc_comm_raw_fc0_while_vf_gt0"])
    visited_zeroed = bool(rec["visited_zeroed_while_valid_fr"])
    was_assigned = bool(rec["was_targeted_recently"])
    robot_near_ever = bool(rec["min_dist_robot_last20"] <= 28.0)

    has_sync_lag = bool(gt_free_pocket > 0 and teammate_ov >= max(8, int(0.65 * gt_free_pocket)))
    has_real_value = bool(
        (gt_free_pocket > 0 and (g_best_free >= 4 or b_best_free >= 4))
        or (gt_free_pocket >= 8 and (g_best_elim or b_best_elim))
    )
    has_graph_view = bool(has_real_value and n_l1_reach > 0 and (g_best_free >= 4 or g_best_elim))
    has_belief_view = bool(has_real_value and (b_best_free >= 4 or b_best_elim))

    is_pseudo_f7 = bool(gt_free_pocket == 0 and g_best_free == 0 and b_best_free == 0) or bool(
        (not has_real_value) and max_wall_edt <= 2.2
    )
    if is_pseudo_f7:
        flags.append("F7")
    if has_sync_lag:
        flags.append("F6")
    if visited_zeroed or comm_fc0_vfgt0 or bool(rec["stale_or_prepost_diff"]):
        flags.append("F8")

    if is_pseudo_f7:
        # Keep primary F7 (zero free-space value), add secondary context on clearability/blocking
        if n_l1_reach > 0 and g_best_elim:
            if (n_l1_unvis == 0 and visited_zeroed) or comm_eff0 or (not was_assigned):
                flags.append("F3")
        elif not g_best_elim and not b_best_elim:
            flags.append("F5")
    elif has_graph_view:
        if (n_l1_unvis == 0 and visited_zeroed) or comm_eff0 or (not was_assigned):
            flags.insert(0, "F3")
        elif was_assigned and not robot_near_ever:
            flags.insert(0, "F4")
        elif n_l1_pos_u > 0:
            flags.insert(0, "F1")
        else:
            flags.insert(0, "F3")
    elif has_belief_view:
        flags.insert(0, "F2")
    else:
        if "F7" not in flags:
            flags.insert(0, "F5")

    # Deduplicate while preserving order; make primary the strongest root cause
    ordered: List[str] = []
    for f in flags:
        if f not in ordered:
            ordered.append(f)
    primary = ordered[0] if ordered else "F7"
    return primary, ordered[1:]


def audit_snapshot_full(
    env: FastSlowEnv,
    case_id: str,
    trial_id: int,
    step_tag: str,
    step_history: Optional[Sequence[Dict[str, Any]]] = None,
    cluster_trackers: Optional[Sequence[FrontierClusterTracker]] = None,
) -> Dict[str, Any]:
    """Perform deep offline 3-Level residual frontier & pre/post graph update audit at snapshot."""
    s = int(env.step_count)
    gt = env.ground_truth
    gt_free = gt == 255
    gt_wall = gt == 1
    wall_edt = (
        ndimage.distance_transform_edt(~gt_wall)
        if np.any(gt_wall)
        else np.full_like(gt, 999.0, dtype=np.float64)
    )

    robot_summaries: List[Dict[str, Any]] = []
    cluster_rows: List[Dict[str, Any]] = []

    # Recent target history per robot (over last 25 steps) for F3/F4 attribution
    recent_targets_by_r: Dict[int, Set[int]] = {r: set() for r in range(env.n_agent)}
    min_dist_hist: Dict[Tuple[int, PtTuple], float] = {}
    if step_history:
        cutoff = max(0, s - 25)
        for hr in step_history:
            if int(hr["step"]) >= cutoff:
                rr = int(hr["robot_id"])
                tc = int(hr["target_cid"])
                if tc >= 0:
                    recent_targets_by_r[rr].add(tc)

    for r in range(env.n_agent):
        belief = env.robot_beliefs[r]
        frontiers = env.frontiers[r]
        env._sync_valid_frontiers(r, force=True)
        valid_fr = env.valid_frontiers[r]
        gg = env.graph_generators[r]
        own_pos = (float(env.robot_positions[r][0]), float(env.robot_positions[r][1]))
        clr = str(env.role_specs[r].clearance)

        coords = (
            np.asarray(gg.node_coords, dtype=np.int64).reshape(-1, 2)
            if gg.node_coords is not None
            else np.zeros((0, 2), dtype=np.int64)
        )
        cached_u = (
            np.asarray(gg.node_utility, dtype=np.float64).reshape(-1)
            if (gg.node_utility is not None and len(gg.node_utility) == len(coords))
            else np.zeros(len(coords), dtype=np.float64)
        )
        visited_set = {pt_tuple(v) for v in gg.visited_nodes_set}

        raw_geom_u, fresh_masked_u, raw_obs_sets = _compute_fresh_nodes_and_obs(
            coords, frontiers, belief, visited_set=visited_set
        )
        val_fr_set = {pt_tuple(p) for p in valid_fr} if (valid_fr is not None and len(valid_fr) > 0) else set()
        valid_vis_node_cnt = 0
        unvis_valid_vis_node_cnt = 0
        visited_masking_vf_cnt = 0
        for idx_n, obs_s in enumerate(raw_obs_sets):
            if obs_s & val_fr_set:
                valid_vis_node_cnt += 1
                if pt_tuple(coords[idx_n]) in visited_set:
                    visited_masking_vf_cnt += 1
                else:
                    unvis_valid_vis_node_cnt += 1

        # Global graph vs all node_coords reachability
        own_idx = (
            gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64))
            if len(coords) > 0
            else 0
        )
        start_node = pt_tuple(coords[own_idx]) if len(coords) > 0 else pt_tuple(own_pos)
        dist_map, _ = dijkstra_graph_distances(gg.graph, start_node)

        reach_unvis_cached = 0
        reach_unvis_fresh = 0
        stale_pos_diff = 0
        for idx_n in range(len(coords)):
            ct = pt_tuple(coords[idx_n])
            is_reach = ct in dist_map
            is_vis = ct in visited_set
            if abs(float(cached_u[idx_n]) - float(fresh_masked_u[idx_n])) > 0.5:
                stale_pos_diff += 1
            if is_reach and not is_vis:
                if float(cached_u[idx_n]) > 0.0:
                    reach_unvis_cached += 1
                if float(fresh_masked_u[idx_n]) > 0.0:
                    reach_unvis_fresh += 1

        # Hypothesis #9 pre/post update check on a disposable copy of gg + tm
        # Does running update_decentralized_graph + _update_topo_for_robot change utility or frontier_count?
        cg_pre = env.topo_managers[r].community_graph
        pre_comm_eff = sum(
            env._node_effective_frontiers(r, cn, getattr(cg_pre, "nodes", {}))
            for cn in (getattr(cg_pre, "nodes", {}) or {}).values()
        )
        pre_cached_pos = int(np.count_nonzero(cached_u > 0.0))

        # Test post-graph on disposable copy of gg & tm
        gg_tmp = copy.copy(gg)
        gg_tmp.graph = _fast_clone_graph(gg.graph)
        gg_tmp.global_graph = _fast_clone_graph(gg.global_graph)
        gg_tmp.nodes_list = _fast_clone_nodes_list(gg.nodes_list) if gg.nodes_list else []
        gg_tmp.node_coords = coords.copy() if len(coords) > 0 else coords
        gg_tmp.node_utility = cached_u.copy()
        gg_tmp.visited_nodes_set = set(gg.visited_nodes_set)
        gg_tmp._los_free_cache = set(gg._los_free_cache) if gg._los_free_cache else set()
        gg_tmp._los_wall_cache = set(gg._los_wall_cache) if gg._los_wall_cache else set()
        gg_tmp.update_decentralized_graph(
            own_pos=env.robot_positions[r],
            robot_belief=belief,
            frontiers=frontiers,
            known_teammate_positions=env.teammate_known_positions[r],
            step=s,
        )
        post_cached_pos = (
            int(np.count_nonzero(np.asarray(gg_tmp.node_utility) > 0.0))
            if gg_tmp.node_utility is not None and len(gg_tmp.node_utility) > 0
            else 0
        )

        # Level-2 belief free-space BFS distance
        bfs_dist, _ = _build_belief_free_bfs_distance(
            belief, own_pos, env.known_hazard_grids[r], clearance=clr, resolution=4
        )
        free_4 = _downsample_min(belief, 4) == 255
        if clr == "light" and env.known_hazard_grids[r] is not None:
            hd4, wd4 = free_4.shape
            hz = (env.known_hazard_grids[r][: hd4 * 4, : wd4 * 4].reshape(hd4, 4, wd4, 4) == HAZARD_HEAVY_ONLY).any(axis=(1, 3))
            free_4 = free_4 & (~hz)

        # Teammate beliefs union excluding robot r
        mates_free = np.zeros_like(gt_free, dtype=bool)
        for k in range(env.n_agent):
            if k != r:
                mates_free |= (env.robot_beliefs[k] == 255) & gt_free

        # Cluster extraction + deep audit
        clusters = _extract_vf_cluster_components(valid_fr, env.map_h, env.map_w, resolution=4)
        cg_nodes = getattr(cg_pre, "nodes", {}) or {}
        unk_full_lbl, _ = ndimage.label(belief == 127, structure=_STRUCT4)

        robot_pos_hist: List[Tuple[float, float]] = []
        if step_history:
            cutoff = max(0, s - 20)
            for hr in step_history:
                if int(hr["robot_id"]) == r and int(hr["step"]) >= cutoff:
                    robot_pos_hist.append((float(hr["pos_x"]), float(hr["pos_y"])))

        # Build KDTree for all graph nodes
        coord_tree = KDTree(coords.astype(np.float64)) if len(coords) > 0 else None

        f_code_counts: Dict[str, int] = {f"F{i}": 0 for i in range(1, 9)}
        for cl_idx, comp in enumerate(clusters):
            cx, cy = comp["centroid"]
            bx0, by0, bx1, by1 = comp["bbox_px"]
            pts_xy = comp["points_xy"]

            # Track match from FrontierClusterTracker if available
            tr = (
                cluster_trackers[r].match_point_centroid(cx, cy, comp["grid_cells"])
                if (cluster_trackers is not None and r < len(cluster_trackers))
                else None
            )

            # Build full-res cluster mask & contiguous adjacent unknown pocket
            cl_mask_px = np.zeros((env.map_h, env.map_w), dtype=bool)
            for gx, gy in comp["grid_cells"]:
                x_a, x_b = max(0, gx * 4), min(env.map_w, (gx + 1) * 4)
                y_a, y_b = max(0, gy * 4), min(env.map_h, (gy + 1) * 4)
                cl_mask_px[y_a:y_b, x_a:x_b] = belief[y_a:y_b, x_a:x_b] == 127

            # Limit pocket extent to same connected unknown component overlapping cluster within 120px local ROI
            dil_cl = ndimage.binary_dilation(cl_mask_px, structure=_STRUCT8, iterations=2)
            unk_ids = np.unique(unk_full_lbl[dil_cl & (unk_full_lbl > 0)])
            if len(unk_ids) > 0:
                pocket_mask = np.isin(unk_full_lbl, unk_ids)
                # Restrict to connected pixels within L_inf<=160px if huge exterior sea connected via corner
                yy_p, xx_p = np.nonzero(pocket_mask)
                if len(xx_p) > 4000:
                    box_m = np.zeros_like(pocket_mask)
                    box_m[max(0, by0 - 96) : min(env.map_h, by1 + 96), max(0, bx0 - 96) : min(env.map_w, bx1 + 96)] = True
                    pocket_mask = pocket_mask & box_m
            else:
                pocket_mask = cl_mask_px

            pocket_unk_px = int(np.count_nonzero(pocket_mask))
            pocket_gt_free_mask = pocket_mask & gt_free
            pocket_gt_free_px = int(np.count_nonzero(pocket_gt_free_mask))
            pocket_gt_wall_px = int(np.count_nonzero(pocket_mask & gt_wall))
            pocket_teammate_known_px = int(np.count_nonzero(pocket_gt_free_mask & mates_free))
            max_free_wall_edt = (
                float(np.max(wall_edt[pocket_gt_free_mask]))
                if pocket_gt_free_px > 0
                else 0.0
            )

            # Graph nodes within 80 px of cluster points
            near_idxs: List[int] = []
            if coord_tree is not None and len(pts_xy) > 0:
                cand_sets = coord_tree.query_ball_point(pts_xy.astype(np.float64), float(SENSOR_RANGE))
                near_set: Set[int] = set()
                for sub_l in cand_sets:
                    near_set.update(sub_l)
                near_idxs = sorted(near_set)

            l1_reach_idxs: List[int] = []
            l1_unvis_idxs: List[int] = []
            l1_pos_cu_idxs: List[int] = []
            l1_los_idxs: List[int] = []
            sample_pt = pts_xy[len(pts_xy) // 2] if len(pts_xy) > 0 else np.array([cx, cy])

            for n_i in near_idxs:
                pt_n = pt_tuple(coords[n_i])
                if pt_n not in dist_map:
                    continue
                if clr == "light" and env.known_hazard_grids[r] is not None:
                    hits_h, _, _ = _segment_heavy_only_info(own_pos, pt_n, env.known_hazard_grids[r], robot_belief=belief)
                    if hits_h:
                        continue
                # Level 2 check at node 4x4 cell too
                gx_n = int(np.clip(pt_n[0] // 4, 0, bfs_dist.shape[1] - 1))
                gy_n = int(np.clip(pt_n[1] // 4, 0, bfs_dist.shape[0] - 1))
                if not math.isfinite(float(bfs_dist[gy_n, gx_n])):
                    continue
                l1_reach_idxs.append(n_i)
                if pt_n not in visited_set:
                    l1_unvis_idxs.append(n_i)
                if pt_n not in visited_set and float(cached_u[n_i]) > 0.0:
                    l1_pos_cu_idxs.append(n_i)
                if raw_obs_sets[n_i] & val_fr_set or _eval_ray_clear_toward_frontier(pt_n, sample_pt, belief):
                    l1_los_idxs.append(n_i)

            # Level 3 on top graph viewpoints (both unvisited & visited nearest LOS nodes)
            probe_graph_idxs = sorted(
                l1_los_idxs or l1_reach_idxs,
                key=lambda ni: (
                    0 if pt_tuple(coords[ni]) not in visited_set else 1,
                    math.hypot(float(coords[ni][0]) - cx, float(coords[ni][1]) - cy),
                ),
            )[:4]
            best_g_probe = {
                "new_gt_free_px": 0,
                "vf_eliminated": False,
                "vf_reduced": False,
                "vp_xy": (float("nan"), float("nan")),
            }
            for ni in probe_graph_idxs:
                pr = _run_level3_sensor_probe(
                    coords[ni], cl_mask_px, belief, gt, comp["bbox_px"]
                )
                if (pr["vf_eliminated"], pr["new_gt_free_px"], pr["new_known_any_px"]) > (
                    best_g_probe["vf_eliminated"],
                    best_g_probe["new_gt_free_px"],
                    0,
                ):
                    best_g_probe = pr

            # Level 2 belief free-space viewpoints within [8, SENSOR_RANGE] of cluster centroid/points
            hd4, wd4 = bfs_dist.shape
            c_gx0 = max(0, int((bx0 - SENSOR_RANGE) // 4))
            c_gx1 = min(wd4, int((bx1 + SENSOR_RANGE) // 4) + 1)
            c_gy0 = max(0, int((by0 - SENSOR_RANGE) // 4))
            c_gy1 = min(hd4, int((by1 + SENSOR_RANGE) // 4) + 1)
            sub_bfs = bfs_dist[c_gy0:c_gy1, c_gx0:c_gx1]
            sub_free_ys, sub_free_xs = np.nonzero(np.isfinite(sub_bfs))
            l2_cands: List[Tuple[int, float, Tuple[float, float]]] = []
            for sy_i, sx_i in zip(sub_free_ys, sub_free_xs):
                gx = c_gx0 + int(sx_i)
                gy = c_gy0 + int(sy_i)
                vx = float(gx * 4 + 2)
                vy = float(gy * 4 + 2)
                dc = math.hypot(vx - cx, vy - cy)
                if not (6.0 <= dc <= float(SENSOR_RANGE)):
                    continue
                # Quick LOS count against up to 6 sampled frontier points in cluster
                step_p = max(1, len(pts_xy) // 6)
                vis_hits = 0
                for p_s in pts_xy[::step_p]:
                    if _eval_ray_clear_toward_frontier((vx, vy), p_s, belief):
                        vis_hits += 1
                if vis_hits > 0:
                    l2_cands.append((vis_hits, -dc, (vx, vy)))

            l2_cands.sort(reverse=True)
            best_b_probe = {
                "new_gt_free_px": 0,
                "vf_eliminated": False,
                "vf_reduced": False,
                "vp_xy": (float("nan"), float("nan")),
            }
            for _, _, vp in l2_cands[:5]:
                pr = _run_level3_sensor_probe(vp, cl_mask_px, belief, gt, comp["bbox_px"])
                if (pr["vf_eliminated"], pr["new_gt_free_px"], pr["new_known_any_px"]) > (
                    best_b_probe["vf_eliminated"],
                    best_b_probe["new_gt_free_px"],
                    0,
                ):
                    best_b_probe = pr

            # Associate community & check F3/F4/F8 causes
            assoc_cid = -1
            assoc_eff0 = False
            assoc_fc0_vfgt0 = False
            was_targeted = False
            if cg_nodes:
                assoc_cid = int(
                    min(
                        cg_nodes.keys(),
                        key=lambda cid: math.hypot(
                            float(cg_nodes[cid].centroid[0]) - cx,
                            float(cg_nodes[cid].centroid[1]) - cy,
                        ),
                    )
                )
                acn = cg_nodes[assoc_cid]
                assoc_eff0 = env._node_effective_frontiers(r, acn, cg_nodes) == 0
                assoc_fc0_vfgt0 = (int(getattr(acn, "frontier_count", 0)) <= 0) and (
                    int(getattr(acn, "valid_frontier_count", 0)) > 0
                )
                was_targeted = assoc_cid in recent_targets_by_r[r]

            min_d_recent = (
                min(math.hypot(px_h - cx, py_h - cy) for px_h, py_h in robot_pos_hist)
                if robot_pos_hist
                else math.hypot(own_pos[0] - cx, own_pos[1] - cy)
            )
            visited_zeroed_vf = bool(
                any(pt_tuple(coords[ni]) in visited_set for ni in l1_los_idxs)
                and len(l1_unvis_idxs) == 0
            )
            pre_post_diff = bool(pre_cached_pos != post_cached_pos)

            cl_rec: Dict[str, Any] = {
                "case_id": case_id,
                "trial_id": int(trial_id),
                "step_tag": step_tag,
                "step": s,
                "robot_id": r,
                "role": str(env.team_roles[r]),
                "clearance": clr,
                "cluster_idx": cl_idx,
                "track_id": int(tr["track_id"]) if tr is not None else -1,
                "first_seen_step": int(tr["first_seen_step"]) if tr is not None else s,
                "cum_steps": int(tr["cum_steps"]) if tr is not None else 1,
                "reappeared_count": int(tr["reappeared_count"]) if tr is not None else 0,
                "survived_after_self_scan": int(tr["survived_after_self_scan_count"]) if tr is not None else 0,
                "size_blocks": int(comp["size_cells"]),
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "assoc_cid": assoc_cid,
                "assoc_comm_eff0": assoc_eff0,
                "assoc_comm_raw_fc0_while_vf_gt0": assoc_fc0_vfgt0,
                "was_targeted_recently": was_targeted,
                "min_dist_robot_last20": round(float(min_d_recent), 2),
                "pocket_unk_px": pocket_unk_px,
                "pocket_gt_free_px": pocket_gt_free_px,
                "pocket_gt_wall_px": pocket_gt_wall_px,
                "pocket_teammate_already_known_free_px": pocket_teammate_known_px,
                "pocket_max_free_wall_edt": round(max_free_wall_edt, 2),
                "n_graph_nodes_within_80": len(near_idxs),
                "n_level1_reach_within_80": len(l1_reach_idxs),
                "n_level1_unvisited_within_80": len(l1_unvis_idxs),
                "n_level1_pos_cached_util": len(l1_pos_cu_idxs),
                "n_level1_los_within_80": len(l1_los_idxs),
                "visited_zeroed_while_valid_fr": visited_zeroed_vf,
                "stale_or_prepost_diff": pre_post_diff,
                "best_graph_new_gt_free_px": int(best_g_probe["new_gt_free_px"]),
                "best_graph_vf_eliminated": bool(best_g_probe["vf_eliminated"]),
                "best_belief_cands_cnt": len(l2_cands),
                "best_belief_new_gt_free_px": int(best_b_probe["new_gt_free_px"]),
                "best_belief_vf_eliminated": bool(best_b_probe["vf_eliminated"]),
                "best_belief_vp_x": "" if math.isnan(best_b_probe["vp_xy"][0]) else round(best_b_probe["vp_xy"][0], 1),
                "best_belief_vp_y": "" if math.isnan(best_b_probe["vp_xy"][1]) else round(best_b_probe["vp_xy"][1], 1),
            }
            primary_f, secondary_f = _classify_cluster_f_codes(cl_rec)
            cl_rec["primary_f_code"] = primary_f
            cl_rec["secondary_f_codes"] = json.dumps(secondary_f)
            cluster_rows.append(cl_rec)
            f_code_counts[primary_f] = f_code_counts.get(primary_f, 0) + 1

        robot_summaries.append(
            {
                "case_id": case_id,
                "trial_id": int(trial_id),
                "step_tag": step_tag,
                "step": s,
                "robot_id": r,
                "role": str(env.team_roles[r]),
                "clearance": clr,
                "valid_frontier_count": int(len(valid_fr)) if valid_fr is not None else 0,
                "valid_cluster_count": int(len(clusters)),
                "all_n_nodes": int(len(coords)),
                "all_cached_u_gt0": int(np.count_nonzero(cached_u > 0.0)),
                "all_fresh_masked_u_gt0": int(np.count_nonzero(fresh_masked_u > 0.0)),
                "all_fresh_raw_geom_u_gt0": int(np.count_nonzero(raw_geom_u > 0.0)),
                "reach_unvisited_cached_u_gt0": int(reach_unvis_cached),
                "reach_unvisited_fresh_u_gt0": int(reach_unvis_fresh),
                "valid_vis_node_cnt": int(valid_vis_node_cnt),
                "unvis_valid_vis_node_cnt": int(unvis_valid_vis_node_cnt),
                "visited_masking_valid_fr_cnt": int(visited_masking_vf_cnt),
                "stale_pos_diff_nodes": int(stale_pos_diff),
                "pre_graph_cached_pos": int(pre_cached_pos),
                "post_graph_cached_pos": int(post_cached_pos),
                "pre_comm_sum_eff": int(pre_comm_eff),
                **{f"cnt_{k}": int(v) for k, v in f_code_counts.items()},
            }
        )

    return {
        "robot_summaries": robot_summaries,
        "cluster_rows": cluster_rows,
    }


# ---------------------------------------------------------------------------
# 6. Zero-GT Counterfactual Hooks (H1, Optional H1b, Gated H2)
# ---------------------------------------------------------------------------


def _bfs_belief_path_waypoints(
    belief: np.ndarray,
    own_pos: Sequence[float],
    target_xy: Sequence[float],
    local_hazard: Optional[np.ndarray],
    clearance: str,
    resolution: int = 4,
    spacing_px: float = 28.0,
) -> List[Tuple[float, float]]:
    """Construct Zero-GT obstacle-respecting path waypoints from own_pos to target_xy inside belief."""
    res = int(resolution)
    hd, wd = _downsample_min(belief, res).shape
    down_free = _downsample_min(belief, res) == 255
    if str(clearance).lower() == "light" and local_hazard is not None:
        haz_blk = (
            local_hazard[: hd * res, : wd * res].reshape(hd, res, wd, res) == HAZARD_HEAVY_ONLY
        ).any(axis=(1, 3))
        down_free = down_free & (~haz_blk)

    sx = int(np.clip(round(float(own_pos[0])) // res, 0, wd - 1))
    sy = int(np.clip(round(float(own_pos[1])) // res, 0, hd - 1))
    tx = int(np.clip(round(float(target_xy[0])) // res, 0, wd - 1))
    ty = int(np.clip(round(float(target_xy[1])) // res, 0, hd - 1))
    if not down_free[sy, sx]:
        ys_f, xs_f = np.nonzero(down_free)
        if len(xs_f) == 0:
            return []
        d2 = (xs_f - sx) ** 2 + (ys_f - sy) ** 2
        idx0 = int(np.argmin(d2))
        sx, sy = int(xs_f[idx0]), int(ys_f[idx0])
    if not down_free[ty, tx]:
        return []

    dist = {(sx, sy): 0.0}
    parent: Dict[PtTuple, PtTuple] = {}
    pq: List[Tuple[float, int, int]] = [(0.0, sx, sy)]
    nbrs = [
        (1, 0, float(res)),
        (-1, 0, float(res)),
        (0, 1, float(res)),
        (0, -1, float(res)),
        (1, 1, float(res) * math.sqrt(2.0)),
        (1, -1, float(res) * math.sqrt(2.0)),
        (-1, 1, float(res) * math.sqrt(2.0)),
        (-1, -1, float(res) * math.sqrt(2.0)),
    ]
    found = False
    while pq:
        d, x, y = heapq.heappop(pq)
        if (x, y) == (tx, ty):
            found = True
            break
        if d > dist.get((x, y), float("inf")) + 1e-9:
            continue
        for dx, dy, step_l in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < wd and 0 <= ny < hd):
                continue
            if not down_free[ny, nx]:
                continue
            if dx != 0 and dy != 0 and (not down_free[y, nx] or not down_free[ny, x]):
                continue
            nd = d + step_l
            if nd < dist.get((nx, ny), float("inf")):
                dist[(nx, ny)] = nd
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nd, nx, ny))
    if not found:
        return []

    cells: List[PtTuple] = []
    cur = (tx, ty)
    while cur != (sx, sy):
        cells.append(cur)
        cur = parent[cur]
    cells.reverse()

    waypoints: List[Tuple[float, float]] = [(float(own_pos[0]), float(own_pos[1]))]
    for cx, cy in cells:
        wx, wy = float(cx * res + res // 2), float(cy * res + res // 2)
        if math.hypot(wx - waypoints[-1][0], wy - waypoints[-1][1]) >= spacing_px:
            waypoints.append((wx, wy))
    end_xy = (float(target_xy[0]), float(target_xy[1]))
    if math.hypot(end_xy[0] - waypoints[-1][0], end_xy[1] - waypoints[-1][1]) > 4.0:
        waypoints.append(end_xy)
    return waypoints


def select_residual_frontier_target_zero_gt(
    env: FastSlowEnv,
    robot_id: int,
    allow_belief_free_fallback: bool = False,
    visited_vp_memory: Optional[Dict[PtTuple, int]] = None,
    inactive_clusters: Optional[Set[PtTuple]] = None,
) -> Dict[str, Any]:
    """Select Zero-GT candidate viewpoint targeting remaining valid_frontiers[robot_id].

    strict Zero-GT: inspects ONLY env.robot_beliefs[robot_id], env.valid_frontiers[robot_id],
    env.graph_generators[robot_id], and env.known_hazard_grids[robot_id].
    H1 (allow_belief_free_fallback=False): uses ONLY existing topology graph nodes.
    H1b (allow_belief_free_fallback=True): falls back to local belief free-space viewpoint
        if existing graph lacks an unvisited reachable viewpoint node.
    """
    rid = int(robot_id)
    belief = env.robot_beliefs[rid]
    env._sync_valid_frontiers(rid)
    val_fr = env.valid_frontiers[rid]
    if val_fr is None or len(val_fr) == 0:
        return {"has_candidate": False, "reason": "no_valid_frontiers", "source": "none", "path": []}

    gg = env.graph_generators[rid]
    own_pos = (float(env.robot_positions[rid][0]), float(env.robot_positions[rid][1]))
    clr = str(env.role_specs[rid].clearance)
    local_haz = env.known_hazard_grids[rid]
    coords = (
        np.asarray(gg.node_coords, dtype=np.int64).reshape(-1, 2)
        if gg.node_coords is not None
        else np.zeros((0, 2), dtype=np.int64)
    )
    visited_set = {pt_tuple(v) for v in gg.visited_nodes_set}

    clusters = _extract_vf_cluster_components(val_fr, env.map_h, env.map_w, resolution=4)
    if inactive_clusters:
        # Filter clusters whose discretized centroid key is verified inactive
        filtered_cl = []
        for c in clusters:
            key = (int(round(c["centroid"][0] / 16.0)), int(round(c["centroid"][1] / 16.0)))
            if key not in inactive_clusters:
                filtered_cl.append(c)
        clusters = filtered_cl

    if not clusters:
        return {"has_candidate": False, "reason": "all_clusters_inactive", "source": "none", "path": []}

    # Flatten candidate frontier points from active clusters
    active_pts = np.vstack([c["points_xy"] for c in clusters]) if clusters else np.zeros((0, 2), dtype=np.int64)

    # Graph reachability + hazard screening
    own_idx = (
        gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64))
        if len(coords) > 0
        else 0
    )
    start_node = pt_tuple(coords[own_idx]) if len(coords) > 0 else pt_tuple(own_pos)
    dist_map, parent_map = dijkstra_graph_distances(gg.graph, start_node)
    bfs_dist, _ = _build_belief_free_bfs_distance(belief, own_pos, local_haz, clearance=clr, resolution=4)

    graph_cands: List[Tuple[float, PtTuple, List[PtTuple], int]] = []
    if len(coords) > 0 and len(active_pts) > 0:
        coord_tree = KDTree(coords.astype(np.float64))
        vf_hits_by_node: Dict[int, int] = {}
        # Group active frontier points per graph node within SENSOR_RANGE=80px
        step_pts = max(1, len(active_pts) // 48)
        for p_f in active_pts[::step_pts]:
            idxs = coord_tree.query_ball_point(p_f.astype(np.float64), float(SENSOR_RANGE))
            for ni in idxs:
                pt_n = pt_tuple(coords[ni])
                if pt_n not in dist_map:
                    continue
                if _eval_ray_clear_toward_frontier(pt_n, p_f, belief):
                    vf_hits_by_node[ni] = vf_hits_by_node.get(ni, 0) + 1

        for ni, hits in vf_hits_by_node.items():
            pt_n = pt_tuple(coords[ni])
            if clr == "light" and local_haz is not None:
                hh, _, _ = _segment_heavy_only_info(own_pos, pt_n, local_haz, robot_belief=belief)
                if hh:
                    continue
            gx_n = int(np.clip(pt_n[0] // 4, 0, bfs_dist.shape[1] - 1))
            gy_n = int(np.clip(pt_n[1] // 4, 0, bfs_dist.shape[0] - 1))
            if not math.isfinite(float(bfs_dist[gy_n, gx_n])):
                continue
            d_g = float(dist_map[pt_n])
            if d_g < 4.0:
                continue
            vis_pen = 0.2 if pt_n in visited_set else 1.0
            mem_pen = 0.35 ** float((visited_vp_memory or {}).get(pt_n, 0))
            score = float(hits) * vis_pen * mem_pen / (1.0 + d_g / 80.0)
            path = reconstruct_graph_path(parent_map, start_node, pt_n)
            if path:
                # Anchor from own_pos so b_j illuminates local edge cleanly
                mp = [own_pos] + [
                    (float(x), float(y))
                    for x, y in path
                    if math.hypot(float(x) - own_pos[0], float(y) - own_pos[1]) > 12.0
                ]
                if len(mp) == 1:
                    mp.append((float(pt_n[0]), float(pt_n[1])))
                graph_cands.append((score, pt_n, mp, int(hits)))

    if graph_cands:
        graph_cands.sort(key=lambda x: -x[0])
        best_s, best_pt, best_mp, best_hits = graph_cands[0]
        return {
            "has_candidate": True,
            "reason": "ok_graph_viewpoint",
            "source": "graph_node",
            "target_xy": (float(best_pt[0]), float(best_pt[1])),
            "path": best_mp,
            "score": float(best_s),
            "los_hits": int(best_hits),
            "target_was_visited": bool(best_pt in visited_set),
        }

    if not allow_belief_free_fallback:
        return {
            "has_candidate": False,
            "reason": "missing_graph_viewpoint",
            "source": "none",
            "path": [],
        }

    # H1b: Search belief free-space 4x4 grid cells for legal LOS viewpoint toward clusters
    hd4, wd4 = bfs_dist.shape
    belief_cands: List[Tuple[float, Tuple[float, float], int]] = []
    for cl in clusters[:4]:
        bx0, by0, bx1, by1 = cl["bbox_px"]
        pts_c = cl["points_xy"]
        c_gx0 = max(0, int((bx0 - SENSOR_RANGE) // 4))
        c_gx1 = min(wd4, int((bx1 + SENSOR_RANGE) // 4) + 1)
        c_gy0 = max(0, int((by0 - SENSOR_RANGE) // 4))
        c_gy1 = min(hd4, int((by1 + SENSOR_RANGE) // 4) + 1)
        sub_b = bfs_dist[c_gy0:c_gy1, c_gx0:c_gx1]
        ys_b, xs_b = np.nonzero(np.isfinite(sub_b))
        for sy_i, sx_i in zip(ys_b, xs_b):
            gx = c_gx0 + int(sx_i)
            gy = c_gy0 + int(sy_i)
            d_b = float(bfs_dist[gy, gx])
            if d_b < 8.0:
                continue
            vx, vy = float(gx * 4 + 2), float(gy * 4 + 2)
            dc = math.hypot(vx - cl["centroid"][0], vy - cl["centroid"][1])
            if not (8.0 <= dc <= float(SENSOR_RANGE)):
                continue
            step_p = max(1, len(pts_c) // 6)
            hits = sum(
                1 for p_s in pts_c[::step_p] if _eval_ray_clear_toward_frontier((vx, vy), p_s, belief)
            )
            if hits > 0:
                vp_k = (int(round(vx / 4.0)), int(round(vy / 4.0)))
                mem_pen = 0.25 ** float((visited_vp_memory or {}).get(vp_k, 0))
                score = float(hits) * mem_pen / (1.0 + d_b / 80.0)
                belief_cands.append((score, (vx, vy), int(hits)))

    if not belief_cands:
        return {
            "has_candidate": False,
            "reason": "no_belief_free_viewpoint",
            "source": "none",
            "path": [],
        }

    belief_cands.sort(key=lambda x: -x[0])
    for best_s, vp_xy, best_hits in belief_cands[:4]:
        mp = _bfs_belief_path_waypoints(belief, own_pos, vp_xy, local_haz, clearance=clr, resolution=4)
        if mp:
            return {
                "has_candidate": True,
                "reason": "ok_belief_viewpoint",
                "source": "belief_free_h1b",
                "target_xy": vp_xy,
                "path": mp,
                "score": float(best_s),
                "los_hits": int(best_hits),
                "target_was_visited": False,
            }

    return {
        "has_candidate": False,
        "reason": "no_belief_path_found",
        "source": "none",
        "path": [],
    }


class ResidualFrontierVerifier:
    """Strictly Zero-GT local residual frontier verification FSM (Section 7 H2).

    Maintains per-cluster verification states:
      ACTIVE -> VERIFYING -> TEMPORARILY_INACTIVE <-> REACTIVATED
    Transitions rely SOLELY on local belief hashes, robot positions, self-scan
    deltas, and valid_frontier cluster presence (never ground truth).
    """

    def __init__(self, robot_id: int, visits_to_deactivate: int = 2, revisit_dist_px: float = 22.0) -> None:
        self.robot_id = int(robot_id)
        self.visits_to_deactivate = int(visits_to_deactivate)
        self.revisit_dist_px = float(revisit_dist_px)
        self.states: Dict[PtTuple, Dict[str, Any]] = {}
        self._last_belief_digest: Optional[str] = None
        self._visited_viewpoints: Dict[PtTuple, int] = {}

    @staticmethod
    def cluster_key(centroid: Tuple[float, float]) -> PtTuple:
        return (int(round(centroid[0] / 16.0)), int(round(centroid[1] / 16.0)))

    def inactive_keys(self) -> Set[PtTuple]:
        return {k for k, st in self.states.items() if st["state"] == "TEMPORARILY_INACTIVE"}

    def update(
        self,
        step: int,
        belief: np.ndarray,
        valid_fr_xy: Optional[np.ndarray],
        own_pos: Sequence[float],
        target_xy: Optional[Tuple[float, float]],
        sync_new_px: int,
        scan_new_px: int,
    ) -> Dict[str, Any]:
        """Update verification state strictly from local belief, scans, and sync events."""
        # Hash local belief near active clusters / full belief to detect topological reactivation
        digest = hashlib.blake2b(belief.tobytes(), digest_size=8).hexdigest()
        belief_changed_by_sync = bool(sync_new_px > 0)
        self._last_belief_digest = digest

        clusters = _extract_vf_cluster_components(
            valid_fr_xy, belief.shape[0], belief.shape[1], resolution=4
        )
        cur_keys: Set[PtTuple] = set()
        for cl in clusters:
            ck = self.cluster_key(cl["centroid"])
            cur_keys.add(ck)
            if ck not in self.states:
                self.states[ck] = {
                    "state": "ACTIVE",
                    "first_step": int(step),
                    "last_step": int(step),
                    "verify_attempts": 0,
                    "zero_gain_attempts": 0,
                    "was_at_vp_prev": False,
                }
            st = self.states[ck]
            st["last_step"] = int(step)

            # Reactivate TEMPORARILY_INACTIVE cluster if map sync brought significant info
            if st["state"] == "TEMPORARILY_INACTIVE" and belief_changed_by_sync:
                st["state"] = "REACTIVATED"
                st["zero_gain_attempts"] = 0

            if target_xy is not None:
                d_to_cl = math.hypot(target_xy[0] - cl["centroid"][0], target_xy[1] - cl["centroid"][1])
                at_vp = math.hypot(float(own_pos[0]) - target_xy[0], float(own_pos[1]) - target_xy[1]) <= self.revisit_dist_px
                if d_to_cl <= float(SENSOR_RANGE) + 12.0:
                    if st["state"] in ("ACTIVE", "REACTIVATED"):
                        st["state"] = "VERIFYING"
                    if at_vp and not st["was_at_vp_prev"]:
                        st["verify_attempts"] += 1
                        vp_k = (int(round(target_xy[0] / 4.0)), int(round(target_xy[1] / 4.0)))
                        self._visited_viewpoints[vp_k] = self._visited_viewpoints.get(vp_k, 0) + 1
                        if scan_new_px <= 2:
                            st["zero_gain_attempts"] += 1
                        else:
                            st["zero_gain_attempts"] = 0
                        if st["zero_gain_attempts"] >= self.visits_to_deactivate:
                            st["state"] = "TEMPORARILY_INACTIVE"
                    st["was_at_vp_prev"] = at_vp
                else:
                    st["was_at_vp_prev"] = False

        # Clean up clusters that genuinely vanished
        for old_k in list(self.states.keys()):
            if old_k not in cur_keys:
                self.states.pop(old_k, None)

        executable_cnt = sum(
            c["points_xy"].shape[0]
            for c in clusters
            if self.states.get(self.cluster_key(c["centroid"]), {}).get("state", "ACTIVE") != "TEMPORARILY_INACTIVE"
        )
        return {
            "total_vf": int(len(valid_fr_xy)) if valid_fr_xy is not None else 0,
            "executable_vf": int(executable_cnt),
            "inactive_clusters": len(self.inactive_keys()),
        }


class CounterfactualInterventionController:
    """Strictly Zero-GT runtime hook controller for paired H0/H1/H1b/H2 experiments.

    Attached strictly to a snapshot-restored FastSlowEnv instance. Never reads
    ground_truth, total_gt_free, team_union_belief, or uncommunicated peer state.
    """

    def __init__(
        self,
        env: FastSlowEnv,
        strategy: str,
        stall_step_min: int = 50,
        stall_streak_thresh: int = 10,
        target_hold_steps: int = 18,
        h2_visits_to_deactivate: int = 2,
    ) -> None:
        self.env = env
        self.strategy = str(strategy)
        self.n_agent = int(env.n_agent)
        self.stall_step_min = int(stall_step_min)
        self.stall_streak_thresh = int(stall_streak_thresh)
        self.target_hold_steps = int(target_hold_steps)

        # Strictly Zero-GT known-pixel counters (belief != 127, no GT access)
        self._last_known_cnt = [int(np.count_nonzero(env.robot_beliefs[r] != 127)) for r in range(self.n_agent)]
        self._last_prepare_known_cnt = list(self._last_known_cnt)
        self._zero_gain_streak = [self.stall_streak_thresh if int(env.step_count) >= self.stall_step_min else 0 for _ in range(self.n_agent)]
        self._step_self_known_delta = [0] * self.n_agent
        self._step_sync_known_delta = [0] * self.n_agent

        self._active_target_xy: List[Optional[Tuple[float, float]]] = [None] * self.n_agent
        self._active_path: List[List[Tuple[float, float]]] = [[] for _ in range(self.n_agent)]
        self._target_set_step: List[int] = [-1] * self.n_agent
        self._visited_vp_memory: List[Dict[PtTuple, int]] = [{} for _ in range(self.n_agent)]

        self.verifiers: Optional[List[ResidualFrontierVerifier]] = (
            [ResidualFrontierVerifier(r, visits_to_deactivate=h2_visits_to_deactivate) for r in range(self.n_agent)]
            if self.strategy == "H2_ResidualVerify"
            else None
        )
        self._raw_vf_cache: List[np.ndarray] = [
            extract_valid_frontiers(env.robot_beliefs[r])[0] for r in range(self.n_agent)
        ]
        self._raw_vf_digest: List[str] = [
            hashlib.blake2b(env.robot_beliefs[r].tobytes(), digest_size=8).hexdigest()
            for r in range(self.n_agent)
        ]

        # Telemetry metrics (offline analysis only reads these after rollout)
        self.telemetry: Dict[str, Any] = {
            "strategy": self.strategy,
            "intervention_steps": 0,
            "target_select_count": 0,
            "no_candidate_count": 0,
            "target_arrival_count": 0,
            "h1b_injected_nodes": 0,
            "h2_deactivated_clusters_ever": 0,
            "h2_zero_exec_closure_triggered": False,
        }
        self._isolated_uniform_copied = [False] * self.n_agent

        self._orig_update_plans = None
        self._orig_sync_vf = None
        self._orig_prepare = None
        self._orig_scan = None
        self._attached = False

    def attach(self) -> None:
        if self._attached or self.strategy == "H0_Original":
            return
        env = self.env
        cls_type = type(env)
        orig_update_plans = cls_type._update_communities_and_slow_plans.__get__(env, cls_type)
        orig_sync_vf = cls_type._sync_valid_frontiers.__get__(env, cls_type)
        orig_prepare = cls_type.prepare_step_observations.__get__(env, cls_type)
        orig_scan = cls_type._scan_and_reveal_local_layers.__get__(env, cls_type)

        self._orig_update_plans = orig_update_plans
        self._orig_sync_vf = orig_sync_vf
        self._orig_prepare = orig_prepare
        self._orig_scan = orig_scan
        ctrl = self

        def _hooked_scan(robot_id: int, pos: Sequence[float]) -> Tuple[int, int]:
            rid = int(robot_id)
            k_before = int(np.count_nonzero(env.robot_beliefs[rid] == 255))
            res = orig_scan(rid, pos)
            k_after = int(np.count_nonzero(env.robot_beliefs[rid] == 255))
            ctrl._step_self_known_delta[rid] += max(0, k_after - k_before)
            return res

        def _hooked_sync_vf(robot_id: int, force: bool = False) -> np.ndarray:
            rid = int(robot_id)
            if ctrl.strategy != "H2_ResidualVerify" or ctrl.verifiers is None:
                return orig_sync_vf(rid, force=force)

            raw_res = orig_sync_vf(rid, force=force)
            dig = hashlib.blake2b(env.robot_beliefs[rid].tobytes(), digest_size=8).hexdigest()
            if force or dig != ctrl._raw_vf_digest[rid]:
                ctrl._raw_vf_cache[rid], _, _ = extract_valid_frontiers(env.robot_beliefs[rid])
                ctrl._raw_vf_digest[rid] = dig

            raw_vf = ctrl._raw_vf_cache[rid]
            if env.role_specs[rid].clearance != "heavy":
                return raw_res
            inactive = ctrl.verifiers[rid].inactive_keys()
            if not inactive or len(raw_vf) == 0:
                env.valid_frontiers[rid] = raw_vf
                return raw_vf
            keep_pts = [
                pt
                for pt in raw_vf
                if ResidualFrontierVerifier.cluster_key((float(pt[0]), float(pt[1]))) not in inactive
            ]
            filtered = (
                np.asarray(keep_pts, dtype=np.int32).reshape(-1, 2)
                if keep_pts
                else np.zeros((0, 2), dtype=np.int32)
            )
            env.valid_frontiers[rid] = filtered
            if len(filtered) == 0 and len(raw_vf) > 0:
                ctrl.telemetry["h2_zero_exec_closure_triggered"] = True
            return filtered

        def _hooked_prepare(policy_net: Optional[Any] = None, device: Any = "cpu") -> List[Dict[str, Any]]:
            pre_k = [int(np.count_nonzero(env.robot_beliefs[r] == 255)) for r in range(ctrl.n_agent)]
            obs = orig_prepare(policy_net=policy_net, device=device)
            for r in range(ctrl.n_agent):
                post_k = int(np.count_nonzero(env.robot_beliefs[r] == 255))
                sync_d = max(0, post_k - pre_k[r])
                ctrl._step_sync_known_delta[r] = sync_d
                tot_k_gain = ctrl._step_self_known_delta[r] + sync_d
                if tot_k_gain <= 4:
                    ctrl._zero_gain_streak[r] += 1
                else:
                    ctrl._zero_gain_streak[r] = 0
                if (
                    ctrl.strategy == "H2_ResidualVerify"
                    and ctrl.verifiers is not None
                    and sync_d > 0
                    and env.role_specs[r].clearance == "heavy"
                ):
                    dig = hashlib.blake2b(env.robot_beliefs[r].tobytes(), digest_size=8).hexdigest()
                    if dig != ctrl._raw_vf_digest[r]:
                        ctrl._raw_vf_cache[r], _, _ = extract_valid_frontiers(env.robot_beliefs[r])
                        ctrl._raw_vf_digest[r] = dig
                    ctrl.verifiers[r].update(
                        step=int(env.step_count),
                        belief=env.robot_beliefs[r],
                        valid_fr_xy=ctrl._raw_vf_cache[r],
                        own_pos=env.robot_positions[r],
                        target_xy=ctrl._active_target_xy[r],
                        sync_new_px=sync_d,
                        scan_new_px=0,
                    )
                    _hooked_sync_vf(r, force=True)
                ctrl._step_self_known_delta[r] = 0
            return obs

        def _hooked_update_plans(apply_host_portal: bool = True) -> None:
            orig_update_plans(apply_host_portal=apply_host_portal)
            s = int(env.step_count)
            allow_belief = ctrl.strategy in ("H1b_BeliefViewpoint", "H2_ResidualVerify")
            for r in range(ctrl.n_agent):
                if env.role_specs[r].clearance != "heavy":
                    continue
                if env.host_confirmed[r] or env.recall_received[r] or env.stand_down[r]:
                    ctrl._active_target_xy[r] = None
                    continue

                if ctrl.strategy == "H2_ResidualVerify" and ctrl.verifiers is not None:
                    dig = hashlib.blake2b(env.robot_beliefs[r].tobytes(), digest_size=8).hexdigest()
                    if dig != ctrl._raw_vf_digest[r]:
                        ctrl._raw_vf_cache[r], _, _ = extract_valid_frontiers(env.robot_beliefs[r])
                        ctrl._raw_vf_digest[r] = dig
                    h2_stat = ctrl.verifiers[r].update(
                        step=s,
                        belief=env.robot_beliefs[r],
                        valid_fr_xy=ctrl._raw_vf_cache[r],
                        own_pos=env.robot_positions[r],
                        target_xy=ctrl._active_target_xy[r],
                        sync_new_px=ctrl._step_sync_known_delta[r],
                        scan_new_px=ctrl._step_self_known_delta[r],
                    )
                    ctrl.telemetry["h2_deactivated_clusters_ever"] = max(
                        ctrl.telemetry["h2_deactivated_clusters_ever"],
                        int(h2_stat["inactive_clusters"]),
                    )
                    _hooked_sync_vf(r, force=False)

                vf = env.valid_frontiers[r]
                if vf is None or len(vf) == 0:
                    ctrl._active_target_xy[r] = None
                    continue

                own_pos = (float(env.robot_positions[r][0]), float(env.robot_positions[r][1]))
                if ctrl._active_target_xy[r] is not None:
                    tx, ty = ctrl._active_target_xy[r]
                    if math.hypot(own_pos[0] - tx, own_pos[1] - ty) <= 22.0:
                        ctrl.telemetry["target_arrival_count"] += 1
                        vp_k = (int(round(tx / 4.0)), int(round(ty / 4.0)))
                        ctrl._visited_vp_memory[r][vp_k] = ctrl._visited_vp_memory[r].get(vp_k, 0) + 1
                        ctrl._active_target_xy[r] = None
                    elif (s - ctrl._target_set_step[r]) >= ctrl.target_hold_steps:
                        vp_k = (int(round(tx / 4.0)), int(round(ty / 4.0)))
                        ctrl._visited_vp_memory[r][vp_k] = ctrl._visited_vp_memory[r].get(vp_k, 0) + 1
                        ctrl._active_target_xy[r] = None

                is_stalled = s >= ctrl.stall_step_min and ctrl._zero_gain_streak[r] >= ctrl.stall_streak_thresh
                if ctrl._active_target_xy[r] is None and is_stalled:
                    inact = ctrl.verifiers[r].inactive_keys() if ctrl.verifiers is not None else None
                    cand = select_residual_frontier_target_zero_gt(
                        env=env,
                        robot_id=r,
                        allow_belief_free_fallback=allow_belief,
                        visited_vp_memory=ctrl._visited_vp_memory[r],
                        inactive_clusters=inact,
                    )
                    if cand["has_candidate"] and cand["path"]:
                        ctrl.telemetry["target_select_count"] += 1
                        ctrl._active_target_xy[r] = tuple(cand["target_xy"])
                        ctrl._active_path[r] = [tuple(p) for p in cand["path"]]
                        ctrl._target_set_step[r] = s
                        if (
                            cand.get("source") == "belief_free_h1b"
                            and ctrl.strategy in ("H1b_BeliefViewpoint", "H2_ResidualVerify")
                        ):
                            gg_r = env.graph_generators[r]
                            if not ctrl._isolated_uniform_copied[r] and gg_r.uniform_points is not None:
                                gg_r.uniform_points = gg_r.uniform_points.copy()
                                ctrl._isolated_uniform_copied[r] = True
                            tx_i = int(np.clip(round(cand["target_xy"][0]), 0, env.map_w - 1))
                            ty_i = int(np.clip(round(cand["target_xy"][1]), 0, env.map_h - 1))
                            if int(env.robot_beliefs[r][ty_i, tx_i]) == 255:
                                new_pt = np.array([[tx_i, ty_i]], dtype=gg_r.uniform_points.dtype)
                                if gg_r.uniform_points is not None:
                                    d_u = np.hypot(
                                        gg_r.uniform_points[:, 0].astype(np.float64) - tx_i,
                                        gg_r.uniform_points[:, 1].astype(np.float64) - ty_i,
                                    )
                                    if len(d_u) == 0 or float(np.min(d_u)) > 1.5:
                                        gg_r.uniform_points = np.vstack([gg_r.uniform_points, new_pt])
                                        ctrl.telemetry["h1b_injected_nodes"] += 1
                                g_pts_ex = gg_r.global_graph_nodes
                                d_g = (
                                    min(math.hypot(float(p[0]) - tx_i, float(p[1]) - ty_i) for p in g_pts_ex)
                                    if g_pts_ex
                                    else 1e9
                                )
                                if d_g >= 8.0:
                                    gg_r.global_graph_nodes.append(np.array([tx_i, ty_i], dtype=np.int64))
                                gg_r.update_decentralized_graph(
                                    own_pos=env.robot_positions[r],
                                    robot_belief=env.robot_beliefs[r],
                                    frontiers=env.frontiers[r],
                                    known_teammate_positions=env.teammate_known_positions[r],
                                    step=s,
                                )
                    else:
                        ctrl.telemetry["no_candidate_count"] += 1

                if ctrl._active_target_xy[r] is not None and ctrl._active_path[r]:
                    ctrl.telemetry["intervention_steps"] += 1
                    tx, ty = ctrl._active_target_xy[r]
                    # Advance strictly past already-passed prefix so b_j peaks ahead rather than behind own_pos
                    raw_path = ctrl._active_path[r]
                    first_fwd = len(raw_path) - 1
                    for idx_p, pt_p in enumerate(raw_path):
                        if math.hypot(pt_p[0] - own_pos[0], pt_p[1] - own_pos[1]) > 14.0:
                            first_fwd = idx_p
                            break
                    mp = list(raw_path[first_fwd:])
                    if not mp or math.hypot(mp[-1][0] - tx, mp[-1][1] - ty) > 4.0:
                        mp.append((tx, ty))
                    cg = env.topo_managers[r].community_graph
                    nodes = getattr(cg, "nodes", None) or {}
                    tcid = (
                        int(
                            min(
                                nodes.keys(),
                                key=lambda c: math.hypot(
                                    float(nodes[c].centroid[0]) - tx,
                                    float(nodes[c].centroid[1]) - ty,
                                ),
                            )
                        )
                        if nodes
                        else 0
                    )
                    env.current_plans[r] = SlowPlan(
                        mode="EXPLORE",
                        target_sequence=[tcid] if nodes else [],
                        rendezvous_hub=None,
                        predicted_teammate_cleared=[],
                        switch_to_rdv_after_first_comm=False,
                        reason_summary=f"cf_{ctrl.strategy}",
                        macro_path=mp,
                        created_step=s,
                        fast_behavior="THOROUGH_CLOSURE",
                    )
                    env.fast_behaviors[r] = "THOROUGH_CLOSURE"
                    env.i_rdv[r] = 0.0
                    env.anchor_b_from_first[r] = True

        env._scan_and_reveal_local_layers = _hooked_scan  # type: ignore[method-assign]
        env._sync_valid_frontiers = _hooked_sync_vf  # type: ignore[method-assign]
        env.prepare_step_observations = _hooked_prepare  # type: ignore[method-assign]
        env._update_communities_and_slow_plans = _hooked_update_plans  # type: ignore[method-assign]
        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return
        if self._orig_scan is not None:
            self.env._scan_and_reveal_local_layers = self._orig_scan  # type: ignore[method-assign]
        if self._orig_sync_vf is not None:
            self.env._sync_valid_frontiers = self._orig_sync_vf  # type: ignore[method-assign]
        if self._orig_prepare is not None:
            self.env.prepare_step_observations = self._orig_prepare  # type: ignore[method-assign]
        if self._orig_update_plans is not None:
            self.env._update_communities_and_slow_plans = self._orig_update_plans  # type: ignore[method-assign]
        self._attached = False
