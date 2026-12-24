"""Round-2 Equal-Time-Budget Closure Validation Utilities.

Provides non-invasive instrumentation and strictly Zero-GT online counterfactual
scorers alongside offline ground-truth audits, exact pixel-conservation
tracking, multi-host official outcome extraction, ProcTHOR physical scale
reconciliation, and statistical comparison helpers.

Strictly protects all formal modules under env/, planner/, config/, model/,
train_and_eval/, results_v2/, and results_closure_diagnosis/.
"""

from __future__ import annotations

import gzip
import heapq
import json
import math
import os
import random
import sys
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, stats
from scipy.spatial import KDTree

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import PX_PER_M  # noqa: E402
from maps.procthor_adapter import (  # noqa: E402
    ROOM_ID_TO_NAME,
    _rasterize_rooms_and_bbox,
)

PtTuple = Tuple[int, int]
_STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)


def pt_tuple(pt: Sequence[float]) -> PtTuple:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


# ---------------------------------------------------------------------------
# 1. Global RNG Snapshot / Restore Helpers
# ---------------------------------------------------------------------------


def capture_global_rng_states() -> Dict[str, Any]:
    """Capture Python random, NumPy global RNG, and PyTorch CPU/CUDA RNG states."""
    import torch

    state: Dict[str, Any] = {
        "py_random": random.getstate(),
        "np_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def restore_global_rng_states(state: Dict[str, Any]) -> None:
    """Restore Python random, NumPy global RNG, and PyTorch CPU/CUDA RNG states."""
    import torch

    if not state:
        return
    if "py_random" in state:
        random.setstate(state["py_random"])
    if "np_random" in state:
        np.random.set_state(state["np_random"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].clone())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.clone() for s in state["torch_cuda"]])


# ---------------------------------------------------------------------------
# 2. ProcTHOR Physical Scale & Room Polygon Metadata (Offline Reconciliation)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def get_procthor_scale_metadata(
    split: str,
    house_id: str,
    target_size: int,
) -> Dict[str, Any]:
    """Load exact dynamic px_per_m and room polygons for a ProcTHOR house raster."""
    sim_ppm = float(PX_PER_M)
    default_out = {
        "found": False,
        "split": str(split),
        "house_id": str(house_id),
        "target_size": int(target_size),
        "sim_px_per_m": sim_ppm,
        "procthor_px_per_m": sim_ppm,
        "linear_scale_ratio": 1.0,
        "procthor_m2_per_px": 1.0 / (sim_ppm * sim_ppm),
        "sim_m2_per_px": 1.0 / (sim_ppm * sim_ppm),
        "rooms": [],
    }
    try:
        idx_str = str(house_id).split("_")[-1]
        target_line = int(idx_str)
    except Exception:
        return default_out

    jsonl_path = os.path.join(_PROJECT_ROOT, "data", "procthor-10k", f"{split}.jsonl.gz")
    if not os.path.isfile(jsonl_path):
        return default_out

    house = None
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx == target_line:
                house = json.loads(line)
                break
    if house is None:
        return default_out

    rr = _rasterize_rooms_and_bbox(house, int(target_size))
    if rr is None:
        return default_out

    ppm = float(rr["px_per_m"])
    rooms_meta: List[Dict[str, Any]] = []
    raw_rooms = house.get("rooms", [])
    for idx_r, pr in enumerate(rr["parsed_rooms"]):
        img = Image.new("L", (int(target_size), int(target_size)), 0)
        draw = ImageDraw.Draw(img)
        draw.polygon([(float(x), float(y)) for x, y in pr["pts_px"]], fill=1)
        poly_mask = np.asarray(img, dtype=np.uint8) > 0
        raw_r = raw_rooms[pr["idx"]] if pr["idx"] < len(raw_rooms) else {}
        rooms_meta.append(
            {
                "room_idx": int(pr["idx"]),
                "room_id": str(pr["id"]),
                "room_type_raw": str(raw_r.get("roomType", "Unknown")),
                "room_type_canonical": ROOM_ID_TO_NAME.get(int(pr["rtype"]), "UNK"),
                "mask": poly_mask,
                "poly_area_px": int(np.count_nonzero(poly_mask)),
            }
        )

    return {
        "found": True,
        "split": str(split),
        "house_id": str(house_id),
        "target_size": int(target_size),
        "sim_px_per_m": sim_ppm,
        "procthor_px_per_m": ppm,
        "linear_scale_ratio": ppm / max(1e-6, sim_ppm),
        "procthor_m2_per_px": 1.0 / max(1e-9, ppm * ppm),
        "sim_m2_per_px": 1.0 / (sim_ppm * sim_ppm),
        "rooms": rooms_meta,
    }


def parse_split_and_house_from_building(env: Any, map_name: str = "") -> Tuple[str, str, int]:
    """Extract (split, house_id, target_size) cleanly from env or map_name."""
    bld = getattr(env, "building", None)
    sz = int(getattr(env, "map_h", 500))
    if bld is not None:
        return (
            str(getattr(bld, "split", "val")),
            str(getattr(bld, "house_id", map_name or "val_00000")),
            int(getattr(bld, "map_h", sz)),
        )
    sp = "test" if str(map_name).startswith("test_") else "val"
    return sp, str(map_name), sz


# ---------------------------------------------------------------------------
# 3. Exact Per-Phase Free-Pixel Conservation Tracker
# ---------------------------------------------------------------------------


class PixelDecompositionTracker:
    """Tracks every scan & map-sync event after T_c with zero-tolerance conservation checks.

    Hooks BOTH `_scan_and_reveal_local_layers` (sequential per-robot scans inside `step()`)
    AND `prepare_step_observations` (including the very first call right after restoring T_c)
    so no scan or CommChannel belief merge goes unattributed.
    """

    def __init__(self, env: Any, host_id: int, gt_free: np.ndarray) -> None:
        self.env = env
        self.host_id = int(host_id)
        self.gt_free = np.asarray(gt_free, dtype=bool)
        self.union_Tc_mask = (env._team_union_belief == 255) & self.gt_free
        self.host_Tc_mask = (env.robot_beliefs[self.host_id] == 255) & self.gt_free
        self.host_Tc_px = int(np.count_nonzero(self.host_Tc_mask))
        self.union_Tc_px = int(np.count_nonzero(self.union_Tc_mask))

        # Cumulative disjoint pixel sets / counters relative to T_c
        self.host_scan_new_px: int = 0
        self.host_sync_new_px: int = 0
        self.host_genuine_team_new_px: int = 0
        self.host_rescan_team_known_px: int = 0
        self.teammate_genuine_team_new_px: int = 0
        self.team_union_new_px: int = 0
        self.sync_preexisting_team_px: int = 0
        self.sync_after_Tc_team_px: int = 0
        self.overlap_new_px: int = 0

        # Telemetry & events
        self.valid_frontiers_reappeared_ever: bool = len(env.valid_frontiers[self.host_id]) > 0
        self.host_high_bw_sync_events: int = 0
        self.time_to_first_sync: int = -1
        self.sync_event_positions: List[Tuple[int, float, float, int]] = []  # (step, hx, hy, delta_px)
        self.non_conservation_errors: List[str] = []

        # Trajectory & discovery masks (offline diagnostics & Fig 6)
        self.host_scan_mask_accum = np.zeros_like(self.gt_free, dtype=bool)
        self.host_sync_mask_accum = np.zeros_like(self.gt_free, dtype=bool)
        self.teammate_gen_mask_accum = np.zeros_like(self.gt_free, dtype=bool)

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
        tracker = self
        hid = self.host_id
        gt_free = self.gt_free

        def _hooked_scan(robot_id: int, pos: Sequence[float]) -> Tuple[int, int]:
            rid = int(robot_id)
            host_before = (env.robot_beliefs[hid] == 255) & gt_free
            union_before = (env._team_union_belief == 255) & gt_free
            res = orig_scan(rid, pos)
            host_after = (env.robot_beliefs[hid] == 255) & gt_free
            union_after = (env._team_union_belief == 255) & gt_free

            if np.any(host_before & (~host_after)):
                tracker.non_conservation_errors.append(
                    f"step={env.step_count} robot={rid}: host belief lost GT free cells during scan"
                )
            if np.any(union_before & (~union_after)):
                tracker.non_conservation_errors.append(
                    f"step={env.step_count} robot={rid}: team_union lost GT free cells during scan"
                )

            if rid == hid:
                scan_new = host_after & (~host_before)
                gen_team = scan_new & (~union_before)
                rescan_known = scan_new & union_before
                n_scan = int(np.count_nonzero(scan_new))
                n_gen = int(np.count_nonzero(gen_team))
                n_rescan = int(np.count_nonzero(rescan_known))
                tracker.host_scan_new_px += n_scan
                tracker.host_genuine_team_new_px += n_gen
                tracker.host_rescan_team_known_px += n_rescan
                tracker.host_scan_mask_accum |= scan_new
            else:
                if np.any(host_after & (~host_before)):
                    tracker.non_conservation_errors.append(
                        f"step={env.step_count} robot={rid}: non-host scan mutated host belief!"
                    )
                tm_gen = union_after & (~union_before)
                n_tm = int(np.count_nonzero(tm_gen))
                tracker.teammate_genuine_team_new_px += n_tm
                tracker.teammate_gen_mask_accum |= tm_gen

            tracker.team_union_new_px += int(np.count_nonzero(union_after & (~union_before)))
            return res

        def _hooked_step(actions: Sequence[int]):
            # Capture pre-step self beliefs vs union to measure same-step multi-robot overlap
            pre_union_step = (env._team_union_belief == 255) & gt_free
            pre_self_masks = [(env.self_only_beliefs[r] == 255) & gt_free for r in range(env.n_agent)]
            out = orig_step(actions)
            post_union_step = (env._team_union_belief == 255) & gt_free
            union_step_gain = int(np.count_nonzero(post_union_step & (~pre_union_step)))
            sum_ind_team_gains = 0
            for r in range(env.n_agent):
                post_self_r = (env.self_only_beliefs[r] == 255) & gt_free
                sum_ind_team_gains += int(
                    np.count_nonzero((post_self_r & (~pre_self_masks[r])) & (~pre_union_step))
                )
            if sum_ind_team_gains > union_step_gain:
                tracker.overlap_new_px += int(sum_ind_team_gains - union_step_gain)

            if len(env.valid_frontiers[hid]) > 0:
                tracker.valid_frontiers_reappeared_ever = True
            tracker.assert_conservation(context=f"after_step_{env.step_count}")
            return out

        def _hooked_prepare(*args: Any, **kwargs: Any):
            host_before = (env.robot_beliefs[hid] == 255) & gt_free
            union_before = (env._team_union_belief == 255) & gt_free
            out = orig_prepare(*args, **kwargs)
            host_after = (env.robot_beliefs[hid] == 255) & gt_free
            union_after = (env._team_union_belief == 255) & gt_free

            if np.any(host_before & (~host_after)):
                tracker.non_conservation_errors.append(
                    f"step={env.step_count}: host belief lost GT free cells during prepare_step_observations"
                )
            if not np.array_equal(union_before, union_after):
                # step == 0 never occurs post-T_c since T_c >= 15
                tracker.non_conservation_errors.append(
                    f"step={env.step_count}: _team_union_belief changed inside prepare_step_observations!"
                )

            sync_new = host_after & (~host_before)
            n_sync = int(np.count_nonzero(sync_new))
            if n_sync > 0:
                sync_pre = sync_new & tracker.union_Tc_mask
                sync_post = sync_new & (~tracker.union_Tc_mask)
                tracker.host_sync_new_px += n_sync
                tracker.sync_preexisting_team_px += int(np.count_nonzero(sync_pre))
                tracker.sync_after_Tc_team_px += int(np.count_nonzero(sync_post))
                tracker.host_sync_mask_accum |= sync_new

            # Detect any HIGH_BW sync event involving host
            cr = getattr(env, "last_comm_result", None)
            reconn_host = bool(
                cr is not None
                and (
                    any(a == hid or b == hid for a, b in getattr(cr, "reconnected_pairs", []))
                    or any(
                        k != hid and cr.link_states[hid][k] == "HIGH_BW"
                        for k in range(env.n_agent)
                    )
                )
            )
            if reconn_host or n_sync > 0 or int(env.last_delta_m_synced[hid]) > 0:
                tracker.host_high_bw_sync_events += 1
                if tracker.time_to_first_sync < 0:
                    tracker.time_to_first_sync = int(env.step_count)
                hp = env.robot_positions[hid]
                tracker.sync_event_positions.append(
                    (int(env.step_count), float(hp[0]), float(hp[1]), int(n_sync))
                )

            if len(env.valid_frontiers[hid]) > 0:
                tracker.valid_frontiers_reappeared_ever = True
            tracker.assert_conservation(context=f"after_prepare_{env.step_count}")
            return out

        env._scan_and_reveal_local_layers = _hooked_scan  # type: ignore[method-assign]
        env.prepare_step_observations = _hooked_prepare  # type: ignore[method-assign]
        env.step = _hooked_step  # type: ignore[method-assign]
        self._attached = True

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

    def current_totals(self) -> Dict[str, int]:
        host_now_px = int(np.count_nonzero((self.env.robot_beliefs[self.host_id] == 255) & self.gt_free))
        union_now_px = int(np.count_nonzero((self.env._team_union_belief == 255) & self.gt_free))
        return {
            "host_total_new_px": int(host_now_px - self.host_Tc_px),
            "host_scan_new_px": int(self.host_scan_new_px),
            "host_sync_new_px": int(self.host_sync_new_px),
            "host_genuine_team_new_px": int(self.host_genuine_team_new_px),
            "host_rescan_team_known_px": int(self.host_rescan_team_known_px),
            "teammate_genuine_team_new_px": int(self.teammate_genuine_team_new_px),
            "sync_preexisting_team_px": int(self.sync_preexisting_team_px),
            "sync_after_Tc_team_px": int(self.sync_after_Tc_team_px),
            "team_union_new_px": int(self.team_union_new_px),
            "union_now_minus_Tc_px": int(union_now_px - self.union_Tc_px),
            "overlap_new_px": int(self.overlap_new_px),
        }

    def assert_conservation(self, context: str = "") -> None:
        t = self.current_totals()
        errs = list(self.non_conservation_errors)
        if t["host_total_new_px"] != t["host_scan_new_px"] + t["host_sync_new_px"]:
            errs.append(
                f"{context}: host_total({t['host_total_new_px']}) != "
                f"scan({t['host_scan_new_px']}) + sync({t['host_sync_new_px']})"
            )
        if t["host_scan_new_px"] != t["host_genuine_team_new_px"] + t["host_rescan_team_known_px"]:
            errs.append(
                f"{context}: host_scan({t['host_scan_new_px']}) != "
                f"genuine({t['host_genuine_team_new_px']}) + rescan({t['host_rescan_team_known_px']})"
            )
        if t["host_sync_new_px"] != t["sync_preexisting_team_px"] + t["sync_after_Tc_team_px"]:
            errs.append(
                f"{context}: host_sync({t['host_sync_new_px']}) != "
                f"pre({t['sync_preexisting_team_px']}) + after({t['sync_after_Tc_team_px']})"
            )
        if t["team_union_new_px"] != t["host_genuine_team_new_px"] + t["teammate_genuine_team_new_px"]:
            errs.append(
                f"{context}: union_new({t['team_union_new_px']}) != "
                f"host_gen({t['host_genuine_team_new_px']}) + mate_gen({t['teammate_genuine_team_new_px']})"
            )
        if t["union_now_minus_Tc_px"] != t["team_union_new_px"]:
            errs.append(
                f"{context}: union_delta({t['union_now_minus_Tc_px']}) != "
                f"tracked_union_new({t['team_union_new_px']})"
            )
        if errs:
            raise AssertionError("Pixel conservation violation: " + " | ".join(errs))


# ---------------------------------------------------------------------------
# 4. Official Metrics & Multi-Host Classification + Comm Bit Breakdown
# ---------------------------------------------------------------------------


def extract_official_outcome(env: Any, first_host_id: int) -> Dict[str, Any]:
    """Read official env.get_episode_metrics() and classify multi-host termination explicitly."""
    metrics = env.get_episode_metrics()
    gt_free = env.ground_truth == 255
    denom = float(max(1, int(env.total_gt_free)))
    per_robot_rates = [
        float(np.count_nonzero((env.robot_beliefs[r] == 255) & gt_free)) / denom
        for r in range(env.n_agent)
    ]
    first_host_rate = float(per_robot_rates[int(first_host_id)])
    official_host_rate = float(metrics["host_explored_rate"])
    union_rate = float(metrics["team_union_explored_rate"])
    min_ind_rate = float(metrics["min_ind_explored_rate"])

    dec_done = bool(metrics["decentralized_done"])
    success = bool(metrics["success"])
    host_99 = bool(metrics["host_99_success"])
    premature = bool(metrics["premature_closure"])
    timeout = not dec_done

    confirmed_ids = [r for r in range(env.n_agent) if bool(env.host_confirmed[r])]
    recalled_ids = [r for r in range(env.n_agent) if bool(env.recall_received[r])]
    stand_down_ids = [r for r in range(env.n_agent) if bool(env.stand_down[r])]

    if success:
        term_reason = "official_success"
    elif premature:
        term_reason = "official_premature_closure"
    elif timeout and official_host_rate >= float(env.done_explored_thresh):
        term_reason = "timeout_ge99_incomplete_closure"
    elif timeout:
        term_reason = "timeout_lt99"
    else:
        term_reason = "other_termination"

    return {
        "metrics": metrics,
        "success": success,
        "decentralized_done": dec_done,
        "host_99_success": host_99,
        "premature_closure": premature,
        "timeout": timeout,
        "reached_99_host": bool(official_host_rate >= 0.99),
        "reached_99_first_host": bool(first_host_rate >= 0.99),
        "reached_99_union": bool(union_rate >= 0.99),
        "termination_reason": term_reason,
        "first_host_id": int(first_host_id),
        "first_host_explored_rate": first_host_rate,
        "official_host_explored_rate": official_host_rate,
        "team_union_explored_rate": union_rate,
        "min_ind_explored_rate": min_ind_rate,
        "steps": int(metrics["steps"]),
        "max_steps": int(env.max_steps),
        "steps_to_host_closure": int(metrics["steps_to_host_closure"]),
        "recall_propagation_steps": int(metrics["recall_propagation_steps"]),
        "host_confirmed_list": json.dumps([bool(x) for x in env.host_confirmed]),
        "recall_received_list": json.dumps([bool(x) for x in env.recall_received]),
        "stand_down_list": json.dumps([bool(x) for x in env.stand_down]),
        "confirmed_host_ids": json.dumps(confirmed_ids),
        "recall_host_id": -1 if env.recall_host_id is None else int(env.recall_host_id),
        "per_robot_final_rates": json.dumps([round(x, 6) for x in per_robot_rates]),
        "total_travel_dist": float(metrics["total_travel_dist"]),
        "max_travel_dist": float(metrics["max_travel_dist"]),
        "high_bw_sync_pair_steps": int(metrics["high_bw_sync_pair_steps"]),
        "total_bits": int(metrics["total_bits"]),
        "llm_calls": int(metrics["llm_calls"]),
        "recalled_ids": recalled_ids,
        "stand_down_ids": stand_down_ids,
    }


def compute_comm_bits_breakdown(env: Any, start_log_idx: int = 0) -> Dict[str, int]:
    """Sum narrowband, high-bandwidth, total bits, and high-BW pair steps from step_bits_log."""
    log = list(getattr(env.comm_channel, "step_bits_log", []) or [])
    sub = log[int(start_log_idx) :]
    nb = int(sum(int(e.get("narrowband_bits", 0)) for e in sub))
    hbw = int(sum(int(e.get("high_bw_bits", 0)) for e in sub))
    tot = int(sum(int(e.get("total_bits", 0)) for e in sub))
    hbw_pairs = int(sum(int(e.get("num_high_bw_links", 0)) // 2 for e in sub))
    return {
        "narrowband_bits": nb,
        "high_bandwidth_bits": hbw,
        "total_bits": tot,
        "high_bw_pair_steps": hbw_pairs,
        "logged_steps": int(len(sub)),
    }


def classify_coverage_gap(host_exp: float, union_exp: float, thresh: float = 0.99) -> str:
    """Offline Gap Type I/II/III taxonomy at T_c (Section 6.5)."""
    if host_exp >= thresh:
        return "Type_III_host_ge99"
    if union_exp >= thresh:
        return "Type_II_host_lagging_sync"
    return "Type_I_team_incomplete"


def evaluate_r4d_rule(row_meas: Dict[str, Any]) -> bool:
    """Fixed candidate gating R4d: rej_exterior_hull_clusters >= 3 and all_cached_u_gt0 >= 12."""
    return bool(
        int(row_meas.get("rej_exterior_hull_clusters", 0)) >= 3
        and int(row_meas.get("all_cached_u_gt0", 0)) >= 12
    )


# ---------------------------------------------------------------------------
# 5. Strictly Zero-GT Candidate Scorers for C_MaxUtil20 & D_Sync20
# ---------------------------------------------------------------------------


def score_maxutil_candidates(
    env: Any,
    host_id: int,
    robot_clearance: Optional[str] = None,
) -> Dict[str, Any]:
    """Select reachable unvisited node in host_id's known graph maximizing cached node_utility.

    Strictly Zero-GT: uses ONLY host_id's local gg, node_coords, node_utility,
    visited_nodes_set, guidepost, known_hazard_grid, and own belief.
    """
    from env.graph_generator import _segment_heavy_only_info
    from scripts.closure_diag_utils import dijkstra_graph_distances, pt_tuple, reconstruct_graph_path

    gg = env.graph_generators[host_id]
    belief = env.robot_beliefs[host_id]
    own_pos = env.robot_positions[host_id]
    local_hazard = env.known_hazard_grids[host_id]
    if robot_clearance is None:
        robot_clearance = env.role_specs[host_id].clearance

    coords = gg.node_coords
    if coords is None or len(coords) == 0:
        return {"target_node": None, "path": [], "chosen": None, "num_candidates": 0, "reason": "empty_graph"}

    own_idx = gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64))
    start_node = pt_tuple(coords[own_idx])
    dist_map, parent_map = dijkstra_graph_distances(gg.graph, start_node)

    cached_utils = (
        np.asarray(gg.node_utility, dtype=np.float64).reshape(-1)
        if gg.node_utility is not None and len(gg.node_utility) == len(coords)
        else np.zeros(len(coords), dtype=np.float64)
    )
    visited_set = gg.visited_nodes_set

    gg_nodes_set: Set[PtTuple] = set()
    if getattr(gg.global_graph, "nodes", None):
        gg_nodes_set = {pt_tuple(p) for p in gg.global_graph.nodes}

    cands: List[Dict[str, Any]] = []
    gg_cands_count = 0
    for i, c in enumerate(coords):
        ct = pt_tuple(c)
        if ct not in dist_map:
            continue
        d_geo = float(dist_map[ct])
        if d_geo <= 1.0:
            continue
        u_cached = float(cached_utils[i])
        if u_cached <= 0.0:
            continue
        is_vis = bool(
            (ct in visited_set)
            or (gg.guidepost is not None and i < len(gg.guidepost) and float(gg.guidepost[i, 0]) > 0.0)
        )
        if is_vis:
            continue
        if str(robot_clearance).lower() == "light" and local_hazard is not None:
            hits_h, _, _ = _segment_heavy_only_info(own_pos, ct, local_hazard, robot_belief=belief)
            if hits_h:
                continue
        path_c = reconstruct_graph_path(parent_map, start_node, ct)
        if not path_c:
            continue
        in_gg = ct in gg_nodes_set
        if in_gg:
            gg_cands_count += 1
        cands.append(
            {
                "idx": int(i),
                "node": ct,
                "d_geo": d_geo,
                "u_cached": u_cached,
                "in_global_graph": in_gg,
                "path": path_c,
            }
        )

    # Sort by max node_utility, tie-breaking smallest geodesic distance
    cands.sort(key=lambda r: (-r["u_cached"], r["d_geo"], r["node"][0], r["node"][1]))
    chosen = cands[0] if cands else None
    return {
        "target_node": chosen["node"] if chosen else None,
        "path": chosen["path"] if chosen else [],
        "chosen": chosen,
        "num_candidates": int(len(cands)),
        "num_gg_candidates": int(gg_cands_count),
        "reason": "ok" if chosen else "no_candidate",
    }


def score_sync_candidates(
    env: Any,
    host_id: int,
    checked_peer_nodes: Optional[Dict[int, Set[PtTuple]]] = None,
    checked_hubs: Optional[Set[PtTuple]] = None,
) -> Dict[str, Any]:
    """Select reachable active rendezvous target toward an unsynced teammate (strict Zero-GT).

    Only reads host_id's decentralized local state:
      - env._get_unsynced_peers(host_id) (pair_unsynced & last_highbw_sync_matrix)
      - env.teammate_known_positions[host_id] (HIGH_BW only)
      - env.teammate_intent_beliefs[host_id] (received 32-bit packets)
      - env._resolve_peer_comm_xy_and_cid(host_id, peer_id, tm_nodes)
      - env.graph_generators[host_id].graph (local belief graph shortest path)
      - env.topo_managers[host_id].communities (hubs)

    Scoring:
      Score_sync(k) = normalized_staleness(k) / (1.0 + normalized_graph_distance(k))
    """
    from scripts.closure_diag_utils import dijkstra_graph_distances, pt_tuple, reconstruct_graph_path

    if env._is_ideal_comm():
        return {"target_node": None, "path": [], "chosen": None, "reason": "ideal_comm_all_synced"}

    unsynced_peers = list(env._get_unsynced_peers(host_id))
    if not unsynced_peers:
        return {"target_node": None, "path": [], "chosen": None, "reason": "no_unsynced_peers"}

    gg = env.graph_generators[host_id]
    coords = gg.node_coords
    if coords is None or len(coords) == 0 or not getattr(gg.graph, "nodes", None):
        return {"target_node": None, "path": [], "chosen": None, "reason": "empty_graph"}

    own_pos = env.robot_positions[host_id]
    own_idx = gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64))
    start_node = pt_tuple(coords[own_idx])
    dist_map, parent_map = dijkstra_graph_distances(gg.graph, start_node)
    reach_nodes = [n for n in dist_map.keys() if float(dist_map[n]) > 1.0]
    if not reach_nodes:
        return {"target_node": None, "path": [], "chosen": None, "reason": "no_reachable_nodes"}

    reach_arr = np.asarray(reach_nodes, dtype=np.float64)
    reach_tree = KDTree(reach_arr)

    tm = env.topo_managers[host_id]
    tm_nodes = getattr(tm.community_graph, "nodes", None) or {}
    cg_adj = getattr(tm.community_graph, "adj", None) or {}
    visited_set = gg.visited_nodes_set
    chk_peer = checked_peer_nodes or {}
    chk_hubs = checked_hubs or set()

    raw_cands: List[Dict[str, Any]] = []
    for peer_id in unsynced_peers:
        pid = int(peer_id)
        last_sync = int(env.last_highbw_sync_matrix[host_id, pid])
        staleness = float(env.step_count + 1) if last_sync < 0 else float(max(0, env.step_count - last_sync))
        peer_xy, peer_cid = env._resolve_peer_comm_xy_and_cid(host_id, pid, tm_nodes)

        target_node: Optional[PtTuple] = None
        source_type = "none"
        excl_p = chk_peer.get(pid, set())

        if peer_xy is not None:
            # Query top closest reachable graph nodes not yet checked for this peer
            kq = min(8, len(reach_nodes))
            _, idxs = reach_tree.query([float(peer_xy[0]), float(peer_xy[1])], k=kq)
            idx_list = [int(idxs)] if np.ndim(idxs) == 0 else [int(ix) for ix in idxs]
            for ix in idx_list:
                cand_pt = reach_nodes[ix]
                if cand_pt not in excl_p:
                    target_node = cand_pt
                    source_type = "known_or_nb_pos"
                    break

        if target_node is None and peer_cid is not None and peer_cid in tm_nodes:
            cxy = tm_nodes[peer_cid].centroid
            kq = min(8, len(reach_nodes))
            _, idxs = reach_tree.query([float(cxy[0]), float(cxy[1])], k=kq)
            idx_list = [int(idxs)] if np.ndim(idxs) == 0 else [int(ix) for ix in idxs]
            for ix in idx_list:
                cand_pt = reach_nodes[ix]
                if cand_pt not in excl_p:
                    target_node = cand_pt
                    source_type = "peer_comm_centroid"
                    break

        if target_node is None and tm_nodes:
            # Fallback to highest-degree central hub in local topology not yet checked
            hub_order = sorted(
                tm_nodes.keys(),
                key=lambda c: (len(cg_adj.get(c, [])), float(dist_map.get(pt_tuple(tm_nodes[c].centroid), 0.0))),
                reverse=True,
            )
            for hc in hub_order:
                cxy = tm_nodes[hc].centroid
                _, ix = reach_tree.query([float(cxy[0]), float(cxy[1])], k=1)
                cand_pt = reach_nodes[int(ix)]
                if cand_pt not in chk_hubs and cand_pt not in excl_p:
                    target_node = cand_pt
                    source_type = "central_hub_fallback"
                    break

        if target_node is None:
            # Last resort: farthest unvisited/any reachable node from start if not checked
            far_nodes = sorted(reach_nodes, key=lambda n: dist_map[n], reverse=True)
            for fn in far_nodes:
                if fn not in excl_p and fn not in chk_hubs:
                    target_node = fn
                    source_type = "far_reachable_fallback"
                    break

        if target_node is None:
            continue

        d_geo = float(dist_map[target_node])
        path = reconstruct_graph_path(parent_map, start_node, target_node)
        if not path:
            continue

        cid_mapped = int(
            min(
                tm_nodes.keys(),
                key=lambda c: math.hypot(
                    float(tm_nodes[c].centroid[0]) - target_node[0],
                    float(tm_nodes[c].centroid[1]) - target_node[1],
                ),
            )
        ) if tm_nodes else None

        tb = env.teammate_intent_beliefs[host_id].get(pid, {})
        raw_cands.append(
            {
                "peer_id": pid,
                "staleness": staleness,
                "d_geo": d_geo,
                "target_node": target_node,
                "target_cid": cid_mapped,
                "source_type": source_type,
                "unsynced_gain_lvl": int(tb.get("unsynced_gain_lvl", 0)),
                "last_comm_step": int(tb.get("last_comm_step", -1)),
                "path": path,
            }
        )

    if not raw_cands:
        return {"target_node": None, "path": [], "chosen": None, "reason": "all_candidates_checked_or_unreachable"}

    max_stale = max(1.0, max(c["staleness"] for c in raw_cands))
    max_dist = max(80.0, max(c["d_geo"] for c in raw_cands))
    for c in raw_cands:
        ns = float(c["staleness"]) / max_stale
        nd = float(c["d_geo"]) / max_dist
        c["norm_staleness"] = ns
        c["norm_graph_distance"] = nd
        c["score_sync"] = ns / (1.0 + nd)

    raw_cands.sort(key=lambda r: (-r["score_sync"], r["d_geo"], r["peer_id"]))
    chosen = raw_cands[0]
    return {
        "target_node": chosen["target_node"],
        "path": chosen["path"],
        "chosen": chosen,
        "candidates": raw_cands,
        "reason": "ok",
    }


# ---------------------------------------------------------------------------
# 6. Offline GT Component, ProcTHOR Room Overlap & Rejected-Cluster Audit (Section VIII)
# ---------------------------------------------------------------------------


def audit_gt_and_frontier_correspondence(
    env: Any,
    host_id: int,
    map_name: str = "",
) -> Dict[str, Any]:
    """Reconcile GT unknown pockets, ProcTHOR dynamic physical area, room overlap, and rejected frontier clusters."""
    from scripts.closure_diag_utils import dijkstra_graph_distances, inspect_frontier_filtering, pt_tuple

    _STRUCT8_LOCAL = np.ones((3, 3), dtype=np.int32)
    split, hid_str, sz = parse_split_and_house_from_building(env, map_name=map_name)
    scale_meta = get_procthor_scale_metadata(split, hid_str, sz)
    sim_m2_per_px = float(scale_meta["sim_m2_per_px"])
    procthor_m2_per_px = float(scale_meta["procthor_m2_per_px"])

    gt = env.ground_truth
    belief = env.robot_beliefs[host_id]
    union_b = env._team_union_belief
    gt_free = gt == 255
    gt_wall = gt == 1
    host_pos = np.asarray(env.robot_positions[host_id], dtype=np.float64)

    rem_host_free = gt_free & (belief != 255)
    rem_team_free = gt_free & (union_b != 255)
    host_only_unsynced = rem_host_free & (union_b == 255)

    total_rem_px = int(np.count_nonzero(rem_host_free))
    team_rem_px = int(np.count_nonzero(rem_team_free))
    unsynced_host_px = int(np.count_nonzero(host_only_unsynced))

    # Distance to GT walls across GT free space
    wall_edt = ndimage.distance_transform_edt(~gt_wall) if np.any(gt_wall) else np.full_like(gt, 999.0, dtype=np.float64)
    lbl, n_comp = ndimage.label(rem_host_free, structure=_STRUCT4)
    slices = ndimage.find_objects(lbl)

    # Precompute walkable-free pixels per ProcTHOR room (intersected with gt_free so furniture walls excluded)
    room_gt_stats: List[Tuple[Dict[str, Any], int]] = []
    for rm in scale_meta.get("rooms", []):
        rf_cnt = int(np.count_nonzero(rm["mask"] & gt_free))
        if rf_cnt > 0:
            room_gt_stats.append((rm, rf_cnt))

    components: List[Dict[str, Any]] = []
    comp_by_id: Dict[int, Dict[str, Any]] = {}
    area_by_geom: Dict[str, int] = {
        "wall_sliver": 0,
        "doorway_bottleneck": 0,
        "unvisited_small_room_heuristic": 0,
        "large_unexplored_region": 0,
    }
    area_by_room_truth: Dict[str, int] = {
        "whole_unentered_procthor_room": 0,
        "partial_room_corner_or_furniture_gap": 0,
        "wall_edge_or_sliver": 0,
    }

    for cid in range(1, n_comp + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        sub_mask = lbl[sl] == cid
        area_px = int(np.count_nonzero(sub_mask))
        if area_px <= 0:
            continue
        comp_full_mask = lbl == cid
        ys, xs = np.nonzero(sub_mask)
        xs_g = xs + sl[1].start
        ys_g = ys + sl[0].start
        cx, cy = float(np.mean(xs_g)), float(np.mean(ys_g))
        d_host = float(math.hypot(cx - float(host_pos[0]), cy - float(host_pos[1])))
        max_edt = float(np.max(wall_edt[ys_g, xs_g]))
        mean_edt = float(np.mean(wall_edt[ys_g, xs_g]))
        unsynced_in_comp = int(np.count_nonzero(host_only_unsynced[ys_g, xs_g]))
        team_unexp_in_comp = area_px - unsynced_in_comp
        bw = int(sl[1].stop - sl[1].start)
        bh = int(sl[0].stop - sl[0].start)

        if area_px < 160 and max_edt <= 3.5:
            geom_cat = "wall_sliver"
        elif area_px < 160 or (min(bw, bh) <= 14 and max_edt <= 7.0 and area_px < 480):
            geom_cat = "doorway_bottleneck"
        elif area_px < 1500:
            geom_cat = "unvisited_small_room_heuristic"
        else:
            geom_cat = "large_unexplored_region"
        area_by_geom[geom_cat] += area_px

        # Check true ProcTHOR room overlap
        max_room_unexp_frac = 0.0
        best_room_type = "UNK"
        best_room_id = ""
        best_room_free_px = 0
        for rm, rf_cnt in room_gt_stats:
            ov = int(np.count_nonzero(comp_full_mask[sl] & rm["mask"][sl]))
            if ov > 0:
                total_rm_rem = int(np.count_nonzero(rem_host_free & rm["mask"]))
                frac = float(total_rm_rem) / float(rf_cnt)
                if frac > max_room_unexp_frac:
                    max_room_unexp_frac = frac
                    best_room_type = rm["room_type_canonical"]
                    best_room_id = rm["room_id"]
                    best_room_free_px = rf_cnt

        if area_px < 160 and max_edt <= 4.5:
            truth_cat = "wall_edge_or_sliver"
        elif max_room_unexp_frac >= 0.70 and best_room_free_px >= 120:
            truth_cat = "whole_unentered_procthor_room"
        else:
            truth_cat = "partial_room_corner_or_furniture_gap"
        area_by_room_truth[truth_cat] += area_px

        rec = {
            "comp_id": int(cid),
            "area_px": area_px,
            "sim_area_m2": float(area_px) * sim_m2_per_px,
            "procthor_area_m2": float(area_px) * procthor_m2_per_px,
            "team_unexp_px": team_unexp_in_comp,
            "host_unsynced_px": unsynced_in_comp,
            "centroid": (cx, cy),
            "dist_to_host": d_host,
            "max_wall_edt": max_edt,
            "geom_heuristic_cat": geom_cat,
            "procthor_truth_cat": truth_cat,
            "best_room_id": best_room_id,
            "best_room_type": best_room_type,
            "room_unexp_frac": float(max_room_unexp_frac),
        }
        components.append(rec)
        comp_by_id[int(cid)] = rec

    components.sort(key=lambda d: -d["area_px"])
    largest = components[0] if components else None

    # Map rejected frontier clusters from inspect_frontier_filtering to GT unknown components
    fdiag = inspect_frontier_filtering(belief)
    gg = env.graph_generators[host_id]
    coords = np.asarray(gg.node_coords, dtype=np.int64).reshape(-1, 2) if gg.node_coords is not None else np.zeros((0, 2), dtype=np.int64)
    own_pos = env.robot_positions[host_id]
    own_idx = gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64)) if len(coords) > 0 else 0
    start_node = pt_tuple(coords[own_idx]) if len(coords) > 0 else pt_tuple(own_pos)
    dist_map, _ = dijkstra_graph_distances(gg.graph, start_node)
    reach_pts = list(dist_map.keys())
    reach_tree = KDTree(np.asarray(reach_pts, dtype=np.float64)) if reach_pts else None

    rej_cluster_links: List[Dict[str, Any]] = []
    # Find nearest nonzero label inside rem_host_free for every cluster point
    unknown_ys, unknown_xs = np.nonzero(rem_host_free)
    unk_tree = (
        KDTree(np.column_stack([unknown_xs, unknown_ys]).astype(np.float64))
        if len(unknown_xs) > 0
        else None
    )

    h_im, w_im = gt.shape[:2]
    for reason, pts in fdiag["points_by_reason"].items():
        if len(pts) == 0:
            continue
        # Cluster points by proximity (single-linkage 12 px) so each cluster corresponds cleanly
        pts_arr = np.asarray(pts, dtype=np.float64)
        mask_d = np.zeros((h_im // 4 + 2, w_im // 4 + 2), dtype=np.int32)
        for px_x, px_y in pts_arr:
            mask_d[int(px_y // 4), int(px_x // 4)] = 1
        clbl, n_cl = ndimage.label(mask_d, structure=_STRUCT8_LOCAL)
        for cl_i in range(1, n_cl + 1):
            cy_b, cx_b = np.nonzero(clbl == cl_i)
            pts_c_x = cx_b.astype(np.float64) * 4.0 + 2.0
            pts_c_y = cy_b.astype(np.float64) * 4.0 + 2.0
            mcx, mcy = float(np.mean(pts_c_x)), float(np.mean(pts_c_y))

            adj_cids: Set[int] = set()
            if unk_tree is not None:
                dists_u, idxs_u = unk_tree.query(np.column_stack([pts_c_x, pts_c_y]), distance_upper_bound=12.0)
                for du, iu in zip(np.atleast_1d(dists_u), np.atleast_1d(idxs_u)):
                    if np.isfinite(du) and int(iu) < len(unknown_xs):
                        c_id = int(lbl[int(unknown_ys[int(iu)]), int(unknown_xs[int(iu)])])
                        if c_id > 0:
                            adj_cids.add(c_id)

            matched_comps = [comp_by_id[c_id] for c_id in adj_cids if c_id in comp_by_id]
            pot_rem_px = int(sum(mc["area_px"] for mc in matched_comps))
            pot_team_unexp_px = int(sum(mc["team_unexp_px"] for mc in matched_comps))
            pot_unsynced_px = int(sum(mc["host_unsynced_px"] for mc in matched_comps))
            any_whole_room = any(mc["procthor_truth_cat"] == "whole_unentered_procthor_room" for mc in matched_comps)
            any_partial = any(mc["procthor_truth_cat"] == "partial_room_corner_or_furniture_gap" for mc in matched_comps)

            d_to_reach = float(reach_tree.query([mcx, mcy])[0]) if reach_tree is not None else float("inf")
            rej_cluster_links.append(
                {
                    "reason": str(reason),
                    "cluster_blocks": int(len(pts_c_x)),
                    "centroid_xy": (mcx, mcy),
                    "nearest_reach_node_dist": d_to_reach,
                    "reachable_near_90px": bool(d_to_reach <= 90.0),
                    "matched_gt_comps": len(matched_comps),
                    "adj_total_rem_px": pot_rem_px,
                    "adj_team_unexp_px": pot_team_unexp_px,
                    "adj_host_unsynced_px": pot_unsynced_px,
                    "adj_sim_m2": float(pot_rem_px) * sim_m2_per_px,
                    "adj_procthor_m2": float(pot_rem_px) * procthor_m2_per_px,
                    "overlaps_whole_procthor_room": bool(any_whole_room),
                    "overlaps_partial_room": bool(any_partial),
                }
            )

    return {
        "split": split,
        "house_id": hid_str,
        "target_size": int(sz),
        "sim_px_per_m": float(scale_meta["sim_px_per_m"]),
        "procthor_px_per_m": float(scale_meta["procthor_px_per_m"]),
        "linear_scale_ratio": float(scale_meta["linear_scale_ratio"]),
        "total_rem_host_px": total_rem_px,
        "total_rem_host_sim_m2": float(total_rem_px) * sim_m2_per_px,
        "total_rem_host_procthor_m2": float(total_rem_px) * procthor_m2_per_px,
        "team_unexplored_px": team_rem_px,
        "team_unexplored_sim_m2": float(team_rem_px) * sim_m2_per_px,
        "team_unexplored_procthor_m2": float(team_rem_px) * procthor_m2_per_px,
        "host_only_unsynced_px": unsynced_host_px,
        "host_only_unsynced_sim_m2": float(unsynced_host_px) * sim_m2_per_px,
        "host_only_unsynced_procthor_m2": float(unsynced_host_px) * procthor_m2_per_px,
        "largest_comp_px": int(largest["area_px"]) if largest else 0,
        "largest_comp_sim_m2": float(largest["sim_area_m2"]) if largest else 0.0,
        "largest_comp_procthor_m2": float(largest["procthor_area_m2"]) if largest else 0.0,
        "largest_comp_geom_cat": str(largest["geom_heuristic_cat"]) if largest else "none",
        "largest_comp_truth_cat": str(largest["procthor_truth_cat"]) if largest else "none",
        "area_by_geom": area_by_geom,
        "area_by_room_truth": area_by_room_truth,
        "components": components[:20],
        "rejected_cluster_links": rej_cluster_links,
    }


# ---------------------------------------------------------------------------
# 7. Statistical Tests & Paired Bootstrap Helpers (Section X)
# ---------------------------------------------------------------------------


def exact_mcnemar_test(n_01: int, n_10: int) -> Dict[str, Any]:
    """Two-sided exact binomial McNemar test on paired discordant cells."""
    discordant = int(n_01) + int(n_10)
    if discordant == 0:
        return {"n_01_recovered": int(n_01), "n_10_regressed": int(n_10), "discordant": 0, "p_value": 1.0}
    res = stats.binomtest(k=min(int(n_01), int(n_10)), n=discordant, p=0.5, alternative="two-sided")
    return {
        "n_01_recovered": int(n_01),
        "n_10_regressed": int(n_10),
        "discordant": discordant,
        "p_value": float(res.pvalue),
    }


def summarize_array(vals: Sequence[float]) -> Dict[str, float]:
    """Summary stats: n, mean, median, min, max, std."""
    arr = np.asarray(list(vals), dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan"), "std": float("nan")}
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def map_clustered_bootstrap_ci(
    values: Sequence[float],
    map_names: Sequence[str],
    n_boot: int = 5000,
    seed: int = 20261220,
) -> Tuple[float, float, float, int]:
    """Map-clustered bootstrap 95% CI (returns (mean, ci_lo, ci_hi, n_unique_maps))."""
    vals = np.asarray(list(values), dtype=np.float64)
    maps = list(map_names)
    if len(vals) == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    by_map: Dict[str, List[float]] = {}
    for v, m in zip(vals, maps):
        by_map.setdefault(str(m), []).append(float(v))
    keys = sorted(by_map.keys())
    k_maps = len(keys)
    mean_obs = float(np.mean(vals))
    if k_maps <= 1:
        return (mean_obs, mean_obs, mean_obs, k_maps)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    clusters = [np.asarray(by_map[k], dtype=np.float64) for k in keys]
    for b in range(int(n_boot)):
        picks = rng.integers(0, k_maps, size=k_maps)
        sample = np.concatenate([clusters[idx] for idx in picks])
        boot_means[b] = float(np.mean(sample))
    return (
        mean_obs,
        float(np.percentile(boot_means, 2.5)),
        float(np.percentile(boot_means, 97.5)),
        int(k_maps),
    )
