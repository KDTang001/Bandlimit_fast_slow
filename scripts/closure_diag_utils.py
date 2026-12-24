"""Shared measurement, belief-pocket scoring, GT component audit, and plotting
utilities for the distributed exploration closure diagnostic experiment.

Strictly non-invasive: never modifies formal env/planner/model modules or
results_v2/. Ground truth is accessed ONLY inside offline analysis/logging helpers.
"""

from __future__ import annotations

import copy
import heapq
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import (  # noqa: E402
    GLOBAL_GRAPH_UNIQUE_RAD,
    UTILITY_CALC_RANGE,
)
from env.graph_generator import _check_collision_belief, _segment_heavy_only_info  # noqa: E402
from env.topo_community import (  # noqa: E402
    _STRUCT4,
    _STRUCT8,
    _downsample_min,
    _extract_frontiers,
    _has_nbr8,
    extract_valid_frontiers,
)
from node import Node  # noqa: E402


PtTuple = Tuple[int, int]


def pt_tuple(pt: Sequence[float]) -> PtTuple:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


# ---------------------------------------------------------------------------
# 1. Zero-GT Frontier Filter Breakdown & Belief Unknown Pocket Analysis
# ---------------------------------------------------------------------------


def inspect_frontier_filtering(
    robot_belief: np.ndarray,
    resolution: int = 4,
    min_cluster_cells: int = 8,
    min_unk_pocket_blocks: int = 12,
    min_wall_clearance_blocks: int = 2,
) -> Dict[str, Any]:
    """Mirror extract_valid_frontiers() and attribute rejection reasons per cluster.

    Returns exact kept clusters/points plus rejected clusters separated into:
      - rej_wall_clearance  : fails to reach >=2-block wall-clear unknown within 3 hops
      - rej_small_raw       : wide/open-mouth size criterion not met & < min_unk_pocket_blocks
      - rej_exterior_hull   : has raw unknown pocket >=12, but leaked outside interior_hull
      - rej_small_int_pocket: inside interior_hull, yet interior unknown pocket < 12 blocks
    """
    belief = np.asarray(robot_belief)
    res = int(resolution)
    h, w = belief.shape[:2]
    half = res // 2

    down = _downsample_min(belief, res)
    h_d, w_d = down.shape
    is_free = down == 255
    is_unk = down == 127
    is_wall = down == 1

    frontier_mask = is_unk & _has_nbr8(is_free)
    f_ys, f_xs = np.nonzero(frontier_mask)

    empty_ret = {
        "down": down,
        "interior_hull": np.zeros_like(is_unk, dtype=bool),
        "raw_lbl": np.zeros_like(down, dtype=np.int32),
        "raw_pocket_sizes": np.zeros(1, dtype=np.int64),
        "int_lbl": np.zeros_like(down, dtype=np.int32),
        "int_pocket_sizes": np.zeros(1, dtype=np.int64),
        "wall_cheb": np.zeros_like(down, dtype=np.int32),
        "raw_down_frontiers_xy": _extract_frontiers(down) * res,
        "valid_xy": np.zeros((0, 2), dtype=np.int32),
        "num_raw_clusters": 0,
        "num_valid_clusters": 0,
        "points_by_reason": {
            "kept_valid": np.zeros((0, 2), dtype=np.int32),
            "rej_wall_clearance": np.zeros((0, 2), dtype=np.int32),
            "rej_small_pocket_raw": np.zeros((0, 2), dtype=np.int32),
            "rej_exterior_hull": np.zeros((0, 2), dtype=np.int32),
            "rej_small_int_pocket": np.zeros((0, 2), dtype=np.int32),
        },
        "cluster_counts_by_reason": {
            "kept_valid": 0,
            "rej_wall_clearance": 0,
            "rej_small_pocket_raw": 0,
            "rej_exterior_hull": 0,
            "rej_small_int_pocket": 0,
        },
        "cluster_records": [],
    }
    if not (np.any(is_free) and np.any(is_unk)) or len(f_xs) == 0:
        return empty_ret

    labels, num_raw = ndimage.label(frontier_mask, structure=_STRUCT8)
    f_lbls = labels[f_ys, f_xs]
    raw_sizes = np.bincount(f_lbls, minlength=num_raw + 1)

    mwc = int(min_wall_clearance_blocks)
    if np.any(is_wall):
        wall_cheb = ndimage.distance_transform_cdt(~is_wall, metric="chessboard")
    else:
        wall_cheb = np.full_like(down, 999, dtype=np.int32)

    if mwc <= 1 or not np.any(is_wall):
        eligible_unk = is_unk
    elif mwc == 2:
        eligible_unk = is_unk & ~_has_nbr8(is_wall)
    else:
        eligible_unk = is_unk & (wall_cheb >= mwc)

    obs_known = is_free | is_wall
    pad_w = 5
    obs_padded = np.pad(obs_known, pad_w, mode="constant", constant_values=False)
    interior_padded = ndimage.binary_fill_holes(
        ndimage.binary_closing(obs_padded, structure=_STRUCT8, iterations=5)
    )
    interior_hull = interior_padded[pad_w:-pad_w, pad_w:-pad_w]

    unwalled_fr = frontier_mask & ~_has_nbr8(is_wall)
    uw_sizes = np.bincount(labels[unwalled_fr], minlength=num_raw + 1)

    if np.any(eligible_unk):
        raw_lbl, _ = ndimage.label(eligible_unk, structure=_STRUCT4)
        raw_pocket_sizes = np.bincount(raw_lbl.ravel())
    else:
        raw_lbl = np.zeros_like(down, dtype=np.int32)
        raw_pocket_sizes = np.zeros(1, dtype=np.int64)

    elig_int = eligible_unk & interior_hull
    has_interior = bool(np.any(elig_int))
    if has_interior:
        int_lbl, _ = ndimage.label(elig_int, structure=_STRUCT4)
        int_pocket_sizes = np.bincount(int_lbl.ravel())
    else:
        int_lbl = np.zeros_like(down, dtype=np.int32)
        int_pocket_sizes = np.zeros(1, dtype=np.int64)

    slices = ndimage.find_objects(labels)
    reasons_by_cid: Dict[int, str] = {}
    cluster_records: List[Dict[str, Any]] = []

    for cid in range(1, num_raw + 1):
        sz = int(raw_sizes[cid])
        if sz == 0:
            continue
        sl = slices[cid - 1]
        if sl is None:
            continue

        y0, y1 = max(0, sl[0].start - 3), min(h_d, sl[0].stop + 3)
        x0, x1 = max(0, sl[1].start - 3), min(w_d, sl[1].stop + 3)
        sub_cm = labels[y0:y1, x0:x1] == cid
        sub_unk = is_unk[y0:y1, x0:x1]
        seed = sub_cm.copy()
        for _ in range(3):
            seed = seed | (ndimage.binary_dilation(seed, structure=_STRUCT4) & sub_unk)

        r_ids = np.unique(raw_lbl[y0:y1, x0:x1][seed])
        r_ids = r_ids[r_ids > 0]
        raw_pocket_area = int(raw_pocket_sizes[r_ids].sum()) if len(r_ids) > 0 else 0

        if has_interior:
            i_ids = np.unique(int_lbl[y0:y1, x0:x1][seed])
            i_ids = i_ids[i_ids > 0]
            int_pocket_area = int(int_pocket_sizes[i_ids].sum()) if len(i_ids) > 0 else 0
        else:
            int_pocket_area = 0

        uw_sz = int(uw_sizes[cid])
        wide_or_mouth = bool(sz >= min_cluster_cells or (sz >= 5 and uw_sz >= 3))

        kept = False
        if wide_or_mouth and raw_pocket_area >= min_unk_pocket_blocks:
            kept = True
        elif has_interior and int_pocket_area >= min_unk_pocket_blocks:
            kept = True

        if kept:
            reason = "kept_valid"
        elif raw_pocket_area == 0:
            reason = "rej_wall_clearance"
        elif raw_pocket_area >= min_unk_pocket_blocks and int_pocket_area < min_unk_pocket_blocks:
            # Passed clearance & raw unknown size, but failed wide_or_mouth AND fell outside interior_hull
            reason = "rej_exterior_hull"
        elif int_pocket_area > 0 and int_pocket_area < min_unk_pocket_blocks:
            reason = "rej_small_int_pocket"
        else:
            reason = "rej_small_pocket_raw"

        reasons_by_cid[cid] = reason
        c_ys, c_xs = np.nonzero(labels == cid)
        cx = float(np.mean(c_xs) * res + half)
        cy = float(np.mean(c_ys) * res + half)
        cluster_records.append(
            {
                "cid": int(cid),
                "size_blocks": sz,
                "unwalled_blocks": uw_sz,
                "raw_pocket_blocks": raw_pocket_area,
                "int_pocket_blocks": int_pocket_area,
                "centroid": (cx, cy),
                "reason": reason,
            }
        )

    pts_by_reason: Dict[str, List[np.ndarray]] = {
        k: [] for k in empty_ret["points_by_reason"].keys()
    }
    cnts_by_reason: Dict[str, int] = {
        k: 0 for k in empty_ret["cluster_counts_by_reason"].keys()
    }
    for cid, reason in reasons_by_cid.items():
        cnts_by_reason[reason] += 1
        mask_c = f_lbls == cid
        pts = np.column_stack(
            [
                np.clip(f_xs[mask_c] * res + half, 0, w - 1),
                np.clip(f_ys[mask_c] * res + half, 0, h - 1),
            ]
        ).astype(np.int32)
        pts_by_reason[reason].append(pts)

    pts_arrays = {
        k: (np.vstack(v) if v else np.zeros((0, 2), dtype=np.int32))
        for k, v in pts_by_reason.items()
    }
    valid_xy, n_val_c, _ = extract_valid_frontiers(
        belief,
        resolution=res,
        min_cluster_cells=min_cluster_cells,
        min_unk_pocket_blocks=min_unk_pocket_blocks,
        min_wall_clearance_blocks=min_wall_clearance_blocks,
    )

    return {
        "down": down,
        "interior_hull": interior_hull,
        "raw_lbl": raw_lbl,
        "raw_pocket_sizes": raw_pocket_sizes,
        "int_lbl": int_lbl,
        "int_pocket_sizes": int_pocket_sizes,
        "wall_cheb": wall_cheb,
        "raw_down_frontiers_xy": _extract_frontiers(down) * res,
        "valid_xy": valid_xy,
        "num_raw_clusters": int(len(cluster_records)),
        "num_valid_clusters": int(n_val_c),
        "points_by_reason": pts_arrays,
        "cluster_counts_by_reason": cnts_by_reason,
        "cluster_records": cluster_records,
    }


# ---------------------------------------------------------------------------
# 2. Graph Shortest-Path & Fresh Node Utility Helpers
# ---------------------------------------------------------------------------


def dijkstra_graph_distances(
    graph: Any,
    start_node: PtTuple,
) -> Tuple[Dict[PtTuple, float], Dict[PtTuple, PtTuple]]:
    """Run Dijkstra on Graph.edges starting from start_node."""
    if graph is None or not hasattr(graph, "edges") or start_node not in graph.edges:
        return {start_node: 0.0}, {start_node: start_node}

    dist: Dict[PtTuple, float] = {start_node: 0.0}
    parent: Dict[PtTuple, PtTuple] = {start_node: start_node}
    pq: List[Tuple[float, PtTuple]] = [(0.0, start_node)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")) + 1e-9:
            continue
        nbrs = graph.edges.get(u, {})
        for v_raw, edge_obj in nbrs.items():
            v = pt_tuple(v_raw)
            w = float(getattr(edge_obj, "length", math.hypot(v[0] - u[0], v[1] - u[1])))
            nd = d + max(w, 1e-3)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent


def reconstruct_graph_path(
    parent: Dict[PtTuple, PtTuple],
    start_node: PtTuple,
    target_node: PtTuple,
) -> List[PtTuple]:
    if target_node not in parent:
        return []
    path: List[PtTuple] = [target_node]
    cur = target_node
    seen = {cur}
    while cur != start_node and cur in parent:
        nxt = parent[cur]
        if nxt in seen and nxt != start_node:
            break
        path.append(nxt)
        seen.add(nxt)
        if nxt == start_node:
            break
        cur = nxt
    path.reverse()
    return path


def _compute_fresh_nodes_and_obs(
    node_coords: np.ndarray,
    frontiers: np.ndarray,
    robot_belief: np.ndarray,
    visited_set: Optional[Set[PtTuple]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Set[PtTuple]]]:
    """Recompute exact Node(c, frontiers, belief) utilities with & without visited mask."""
    n = len(node_coords)
    raw_geom_utils = np.zeros(n, dtype=np.float32)
    fresh_masked_utils = np.zeros(n, dtype=np.float32)
    raw_obs_sets: List[Set[PtTuple]] = []
    cur_f = frontiers if (frontiers is not None and len(frontiers) > 0) else np.zeros((0, 2), dtype=np.int32)
    vset = visited_set or set()

    for i, c in enumerate(node_coords):
        n_obj = Node(c, cur_f, robot_belief)
        obs = {pt_tuple(p) for p in n_obj.observable_frontiers}
        u_raw = float(len(obs))
        raw_geom_utils[i] = u_raw
        ct = pt_tuple(c)
        if ct in vset:
            fresh_masked_utils[i] = 0.0
        else:
            fresh_masked_utils[i] = u_raw
        raw_obs_sets.append(obs)
    return raw_geom_utils, fresh_masked_utils, raw_obs_sets


def _utility_stats(arr: np.ndarray) -> Dict[str, Any]:
    if arr is None or len(arr) == 0:
        return {
            "count": 0,
            "cnt_gt0": 0,
            "cnt_ge3": 0,
            "cnt_ge5": 0,
            "cnt_ge8": 0,
            "cnt_ge10": 0,
            "max": 0.0,
            "mean_all": 0.0,
            "mean_pos": 0.0,
            "sum": 0.0,
            "p90_all": 0.0,
            "p90_pos": 0.0,
        }
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    pos = a[a > 0.0]
    return {
        "count": int(len(a)),
        "cnt_gt0": int(np.count_nonzero(a > 0.0)),
        "cnt_ge3": int(np.count_nonzero(a >= 3.0)),
        "cnt_ge5": int(np.count_nonzero(a >= 5.0)),
        "cnt_ge8": int(np.count_nonzero(a >= 8.0)),
        "cnt_ge10": int(np.count_nonzero(a >= 10.0)),
        "max": float(np.max(a)),
        "mean_all": float(np.mean(a)),
        "mean_pos": float(np.mean(pos)) if len(pos) > 0 else 0.0,
        "sum": float(np.sum(a)),
        "p90_all": float(np.percentile(a, 90)),
        "p90_pos": float(np.percentile(pos, 90)) if len(pos) > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Offline Zero-GT Candidate Scorers (Strategies C, D, E)
# ---------------------------------------------------------------------------


def score_counterfactual_candidates(
    env: Any,
    host_id: int,
    strategy: str,
    robot_clearance: Optional[str] = None,
) -> Dict[str, Any]:
    """Score reachable candidate target nodes from host_id's current belief/graph only.

    Strategies:
      - C_max_util  : Reachable, unvisited, max cached raw node_utility
      - D_util_dist : Reachable, unvisited, cached raw node_utility / (1 + d_geo / 80)
      - E_res_pocket: Zero-GT belief interior unknown pocket + fresh LOS visibility + reachability
    """
    gg = env.graph_generators[host_id]
    belief = env.robot_beliefs[host_id]
    frontiers = env.frontiers[host_id]
    own_pos = env.robot_positions[host_id]
    local_hazard = env.known_hazard_grids[host_id]
    if robot_clearance is None:
        robot_clearance = env.role_specs[host_id].clearance

    coords = gg.node_coords
    if coords is None or len(coords) == 0:
        return {"target_node": None, "path": [], "candidates": []}

    own_idx = gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64))
    start_node = pt_tuple(coords[own_idx])
    dist_map, parent_map = dijkstra_graph_distances(gg.graph, start_node)

    # Also build shortest distances across local_hazard check for light vs heavy clearance (host is always heavy, keep general)
    cached_utils = (
        np.asarray(gg.node_utility, dtype=np.float64).reshape(-1)
        if gg.node_utility is not None and len(gg.node_utility) == len(coords)
        else np.zeros(len(coords), dtype=np.float64)
    )
    nodes_list = gg.nodes_list if len(gg.nodes_list) == len(coords) else []
    visited_set = gg.visited_nodes_set

    # Compute filter/hull & fresh utilities when evaluating Residual-Pocket (or for diagnostics)
    fdiag = inspect_frontier_filtering(belief)
    down = fdiag["down"]
    interior_hull = fdiag["interior_hull"]
    int_lbl = fdiag["int_lbl"]
    int_pocket_sizes = fdiag["int_pocket_sizes"]
    raw_lbl = fdiag["raw_lbl"]
    raw_pocket_sizes = fdiag["raw_pocket_sizes"]
    wall_cheb = fdiag["wall_cheb"]
    h_d, w_d = down.shape
    is_unk_d = down == 127

    raw_geom_utils, fresh_masked_utils, raw_obs_sets = _compute_fresh_nodes_and_obs(
        coords, frontiers, belief, visited_set=visited_set
    )

    cands_c: List[Dict[str, Any]] = []
    cands_d: List[Dict[str, Any]] = []
    cands_e: List[Dict[str, Any]] = []

    for i, c in enumerate(coords):
        ct = pt_tuple(c)
        if ct not in dist_map:
            continue
        d_geo = float(dist_map[ct])
        is_vis = bool(
            (ct in visited_set)
            or (gg.guidepost is not None and i < len(gg.guidepost) and float(gg.guidepost[i, 0]) > 0.0)
        )
        u_cached = float(cached_utils[i])
        u_fresh_m = float(fresh_masked_utils[i])
        u_fresh_raw = float(raw_geom_utils[i])

        if str(robot_clearance).lower() == "light" and local_hazard is not None:
            hits_h, _, _ = _segment_heavy_only_info(own_pos, ct, local_hazard, robot_belief=belief)
            if hits_h:
                continue

        # C & D operate strictly on reachable, unvisited nodes with positive raw node_utility
        if (not is_vis) and u_cached > 0.0 and d_geo > 1.0:
            path_c = reconstruct_graph_path(parent_map, start_node, ct)
            if path_c:
                s_c = u_cached - 1e-4 * d_geo
                s_d = u_cached / (1.0 + d_geo / 80.0)
                rec_cd = {
                    "idx": int(i),
                    "node": ct,
                    "d_geo": d_geo,
                    "u_cached": u_cached,
                    "u_fresh_raw": u_fresh_raw,
                    "visited": is_vis,
                    "score_C": s_c,
                    "score_D": s_d,
                    "path": path_c,
                }
                cands_c.append(rec_cd)
                cands_d.append(rec_cd)

        # E evaluates reachable nodes with FRESH belief visibility (preferring unvisited, fallback visited only if u_fresh_raw >= 2)
        if d_geo > 1.0 and u_fresh_raw > 0.0 and ((not is_vis) or u_fresh_raw >= 2.0):
            obs_f = raw_obs_sets[i]
            seen_int_ids: Set[int] = set()
            seen_raw_ids: Set[int] = set()
            max_f_wall_cheb = 0
            local_int_unk_blocks = 0
            for fx, fy in obs_f:
                bx = int(np.clip(fx // 4, 0, w_d - 1))
                by = int(np.clip(fy // 4, 0, h_d - 1))
                # Inspect local 5x5 block neighborhood for adjacent unknown pocket IDs & wall clearance
                y0, y1 = max(0, by - 2), min(h_d, by + 3)
                x0, x1 = max(0, bx - 2), min(w_d, bx + 3)
                sub_unk = is_unk_d[y0:y1, x0:x1]
                if np.any(sub_unk):
                    max_f_wall_cheb = max(max_f_wall_cheb, int(wall_cheb[y0:y1, x0:x1][sub_unk].max()))
                    local_int_unk_blocks += int(np.count_nonzero(sub_unk & interior_hull[y0:y1, x0:x1]))
                for rid in np.unique(raw_lbl[y0:y1, x0:x1]):
                    if rid > 0:
                        seen_raw_ids.add(int(rid))
                for iid in np.unique(int_lbl[y0:y1, x0:x1]):
                    if iid > 0:
                        seen_int_ids.add(int(iid))

            pocket_int_blocks = int(sum(int_pocket_sizes[iid] for iid in seen_int_ids))
            pocket_raw_blocks = int(sum(raw_pocket_sizes[rid] for rid in seen_raw_ids))
            # Prefer interior pockets strongly; bounded local unknown if exterior leak occurred; penalize visited & zero-clearance slivers
            eff_pocket_blocks = float(pocket_int_blocks)
            if eff_pocket_blocks <= 0.0 and local_int_unk_blocks > 0:
                eff_pocket_blocks = 0.5 * float(local_int_unk_blocks)
            if eff_pocket_blocks <= 0.0 and pocket_raw_blocks > 0:
                # Cap leak-prone raw pocket contribution so huge border voids never hijack score_E
                eff_pocket_blocks = 0.15 * float(min(pocket_raw_blocks, 16))

            clearance_mult = 1.0 if max_f_wall_cheb >= 2 else (0.25 if max_f_wall_cheb == 1 else 0.05)
            unvisited_mult = 1.0 if not is_vis else 0.35
            area_m2_eff = eff_pocket_blocks * 1.0  # each 4x4 block = 16 px^2 = 1 m^2
            s_e = (
                unvisited_mult
                * clearance_mult
                * area_m2_eff
                * math.log1p(u_fresh_raw)
                / (1.0 + d_geo / 80.0)
            )
            if s_e > 0.0:
                path_e = reconstruct_graph_path(parent_map, start_node, ct)
                if path_e:
                    cands_e.append(
                        {
                            "idx": int(i),
                            "node": ct,
                            "d_geo": d_geo,
                            "u_cached": u_cached,
                            "u_fresh_raw": u_fresh_raw,
                            "visited": is_vis,
                            "pocket_int_blocks": pocket_int_blocks,
                            "pocket_raw_blocks": pocket_raw_blocks,
                            "max_wall_cheb": max_f_wall_cheb,
                            "score_E": s_e,
                            "path": path_e,
                        }
                    )

    cands_c.sort(key=lambda r: (-r["score_C"], r["d_geo"]))
    cands_d.sort(key=lambda r: (-r["score_D"], r["d_geo"]))
    cands_e.sort(key=lambda r: (-r["score_E"], r["d_geo"]))

    st = str(strategy).upper()
    if st.startswith("C"):
        chosen = cands_c[0] if cands_c else None
        ranked = cands_c
    elif st.startswith("D"):
        chosen = cands_d[0] if cands_d else None
        ranked = cands_d
    elif st.startswith("E"):
        chosen = cands_e[0] if cands_e else None
        ranked = cands_e
    else:
        chosen = None
        ranked = []

    return {
        "target_node": chosen["node"] if chosen else None,
        "path": chosen["path"] if chosen else [],
        "chosen": chosen,
        "top_C": cands_c[0] if cands_c else None,
        "top_D": cands_d[0] if cands_d else None,
        "top_E": cands_e[0] if cands_e else None,
        "candidates": ranked[:10],
        "num_reachable_unvisited_u_gt0": len(cands_c),
        "num_E_candidates": len(cands_e),
    }


# ---------------------------------------------------------------------------
# 4. Offline Ground-Truth Unknown Component Audit & Classification
# ---------------------------------------------------------------------------


def analyze_gt_unknown_components(
    env: Any,
    host_id: int,
    fresh_pos_nodes_xy: np.ndarray,
    cached_pos_nodes_xy: np.ndarray,
) -> Dict[str, Any]:
    """Audit GT free space missing from host belief and classify spatial causes (offline only)."""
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

    # Distance from GT walls across free pixels measures passage/pocket width
    wall_edt = ndimage.distance_transform_edt(~gt_wall) if np.any(gt_wall) else np.full_like(gt, 999.0, dtype=np.float64)
    lbl, n_comp = ndimage.label(rem_host_free, structure=_STRUCT4)
    slices = ndimage.find_objects(lbl)

    f_tree = KDTree(fresh_pos_nodes_xy.astype(np.float64)) if len(fresh_pos_nodes_xy) > 0 else None
    c_tree = KDTree(cached_pos_nodes_xy.astype(np.float64)) if len(cached_pos_nodes_xy) > 0 else None

    components: List[Dict[str, Any]] = []
    area_by_type: Dict[str, int] = {
        "wall_sliver": 0,
        "doorway_bottleneck": 0,
        "unvisited_small_room": 0,
        "large_unexplored_region": 0,
    }
    for cid in range(1, n_comp + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        sub_mask = lbl[sl] == cid
        area_px = int(np.count_nonzero(sub_mask))
        if area_px <= 0:
            continue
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
            ctype = "wall_sliver"
        elif area_px < 160 or (min(bw, bh) <= 14 and max_edt <= 7.0 and area_px < 480):
            ctype = "doorway_bottleneck"
        elif area_px < 1500:
            ctype = "unvisited_small_room"
        else:
            ctype = "large_unexplored_region"
        area_by_type[ctype] += area_px

        d_near_fresh = float(f_tree.query([cx, cy])[0]) if f_tree is not None else float("inf")
        d_near_cached = float(c_tree.query([cx, cy])[0]) if c_tree is not None else float("inf")

        components.append(
            {
                "comp_id": int(cid),
                "area_px": area_px,
                "area_m2": float(area_px) / 16.0,
                "team_unexp_px": team_unexp_in_comp,
                "host_unsynced_px": unsynced_in_comp,
                "centroid": (cx, cy),
                "bbox": (int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)),
                "max_wall_edt": max_edt,
                "mean_wall_edt": mean_edt,
                "dist_to_host": d_host,
                "dist_to_fresh_u_pos": d_near_fresh,
                "dist_to_cached_u_pos": d_near_cached,
                "category": ctype,
            }
        )

    components.sort(key=lambda d: -d["area_px"])
    sig_comps = [c for c in components if c["area_px"] >= 16]
    largest = components[0] if components else None
    dominant_geom_cat = largest["category"] if largest is not None else "none"

    return {
        "total_rem_gt_free_px": total_rem_px,
        "total_rem_gt_free_m2": float(total_rem_px) / 16.0,
        "team_unexplored_gt_free_px": team_rem_px,
        "team_unexplored_gt_free_m2": float(team_rem_px) / 16.0,
        "host_only_unsynced_gt_free_px": unsynced_host_px,
        "host_only_unsynced_gt_free_m2": float(unsynced_host_px) / 16.0,
        "num_components": int(len(components)),
        "num_components_ge16px": int(len(sig_comps)),
        "largest_comp_px": int(largest["area_px"]) if largest else 0,
        "largest_comp_m2": float(largest["area_m2"]) if largest else 0.0,
        "largest_comp_category": dominant_geom_cat,
        "area_by_type_px": area_by_type,
        "components": components[:20],
        "rem_host_free_mask": rem_host_free,
        "rem_team_free_mask": rem_team_free,
        "host_only_unsynced_mask": host_only_unsynced,
    }


# ---------------------------------------------------------------------------
# 5. Full Single-Step State Measurement (Part 3)
# ---------------------------------------------------------------------------


def _eval_node_subset(
    sub_coords: np.ndarray,
    sub_cached_u: np.ndarray,
    sub_fresh_masked_u: np.ndarray,
    sub_fresh_raw_u: np.ndarray,
    sub_obs_sets: List[Set[PtTuple]],
    dist_map: Dict[PtTuple, float],
    visited_set: Set[PtTuple],
    belief: np.ndarray,
    frontiers: np.ndarray,
) -> Dict[str, Any]:
    """Compute full cached, fresh, deduplicated, reachable & shortest-path stats for a node set."""
    cached_stats = _utility_stats(sub_cached_u)
    fresh_m_stats = _utility_stats(sub_fresh_masked_u)
    fresh_r_stats = _utility_stats(sub_fresh_raw_u)

    dedup_cached_u_gt0_fr: Set[PtTuple] = set()
    dedup_fresh_u_gt0_fr: Set[PtTuple] = set()
    dedup_reach_cached_fr: Set[PtTuple] = set()
    dedup_reach_fresh_fr: Set[PtTuple] = set()

    cur_f = frontiers if (frontiers is not None and len(frontiers) > 0) else np.zeros((0, 2), dtype=np.int32)
    reach_cached_dists: List[float] = []
    reach_fresh_dists: List[float] = []
    reach_cached_cnt = 0
    unreach_cached_cnt = 0
    reach_fresh_cnt = 0
    unreach_fresh_cnt = 0
    stale_pos_to_zero = 0
    stale_diff_sum = 0.0
    unvisited_cached_gt0 = 0
    unvisited_fresh_gt0 = 0
    reach_unvisited_cached_gt0 = 0

    best_cached_idx = int(np.argmax(sub_cached_u)) if len(sub_cached_u) > 0 else -1
    dist_to_max_cached = (
        float(dist_map.get(pt_tuple(sub_coords[best_cached_idx]), float("inf")))
        if best_cached_idx >= 0
        else float("inf")
    )

    for i, c in enumerate(sub_coords):
        ct = pt_tuple(c)
        uc = float(sub_cached_u[i])
        ufm = float(sub_fresh_masked_u[i])
        ufr = float(sub_fresh_raw_u[i])
        is_vis = ct in visited_set
        is_reach = ct in dist_map
        d_g = float(dist_map.get(ct, float("inf")))
        obs_s = sub_obs_sets[i]

        stale_diff_sum += abs(uc - ufm)
        if uc > 0.0 and ufm == 0.0:
            stale_pos_to_zero += 1

        if uc > 0.0:
            if not is_vis:
                unvisited_cached_gt0 += 1
            dedup_cached_u_gt0_fr.update(obs_s)
            if is_reach:
                reach_cached_cnt += 1
                reach_cached_dists.append(d_g)
                dedup_reach_cached_fr.update(obs_s)
                if not is_vis:
                    reach_unvisited_cached_gt0 += 1
            else:
                unreach_cached_cnt += 1

        if ufm > 0.0:
            if not is_vis:
                unvisited_fresh_gt0 += 1
            dedup_fresh_u_gt0_fr.update(obs_s)
            if is_reach:
                reach_fresh_cnt += 1
                reach_fresh_dists.append(d_g)
                dedup_reach_fresh_fr.update(obs_s)
            else:
                unreach_fresh_cnt += 1

    # NOTE: for cached nodes that had uc > 0 while fresh u == 0 (stale), also compute cached Node obs count vs fresh obs
    return {
        "n_nodes": int(len(sub_coords)),
        "cached": cached_stats,
        "fresh_masked": fresh_m_stats,
        "fresh_raw_geom": fresh_r_stats,
        "dedup_fr_on_cached_gt0": int(len(dedup_cached_u_gt0_fr)),
        "dedup_fr_on_fresh_gt0": int(len(dedup_fresh_u_gt0_fr)),
        "dedup_fr_on_reach_cached_gt0": int(len(dedup_reach_cached_fr)),
        "dedup_fr_on_reach_fresh_gt0": int(len(dedup_reach_fresh_fr)),
        "reach_cached_gt0": int(reach_cached_cnt),
        "unreach_cached_gt0": int(unreach_cached_cnt),
        "reach_fresh_gt0": int(reach_fresh_cnt),
        "unreach_fresh_gt0": int(unreach_fresh_cnt),
        "unvisited_cached_gt0": int(unvisited_cached_gt0),
        "unvisited_fresh_gt0": int(unvisited_fresh_gt0),
        "reach_unvisited_cached_gt0": int(reach_unvisited_cached_gt0),
        "min_dist_cached_gt0": float(min(reach_cached_dists)) if reach_cached_dists else float("inf"),
        "mean_dist_cached_gt0": float(np.mean(reach_cached_dists)) if reach_cached_dists else float("inf"),
        "dist_to_max_cached": float(dist_to_max_cached) if cached_stats["max"] > 0 else float("inf"),
        "min_dist_fresh_gt0": float(min(reach_fresh_dists)) if reach_fresh_dists else float("inf"),
        "mean_dist_fresh_gt0": float(np.mean(reach_fresh_dists)) if reach_fresh_dists else float("inf"),
        "stale_pos_to_zero_cnt": int(stale_pos_to_zero),
        "stale_abs_diff_sum": float(stale_diff_sum),
    }


def _collect_community_stats(cg: Any) -> Dict[str, Any]:
    nodes = getattr(cg, "nodes", None) or {}
    if not nodes:
        return {
            "comm_count": 0,
            "comm_sum_total_utility": 0.0,
            "comm_max_total_utility": 0.0,
            "comm_pos_util_count": 0,
            "comm_sum_frontier_count": 0,
            "comm_pos_frontier_count": 0,
            "comm_sum_valid_frontier_count": 0,
            "comm_pos_valid_frontier_count": 0,
            "per_comm": [],
        }
    tot_utils = [float(getattr(cn, "total_utility", 0.0)) for cn in nodes.values()]
    raw_fc = [int(getattr(cn, "frontier_count", 0)) for cn in nodes.values()]
    val_fc = [int(getattr(cn, "valid_frontier_count", 0)) for cn in nodes.values()]
    per_c = [
        {
            "cid": int(cid),
            "total_utility": float(getattr(cn, "total_utility", 0.0)),
            "frontier_count": int(getattr(cn, "frontier_count", 0)),
            "valid_frontier_count": int(getattr(cn, "valid_frontier_count", 0)),
            "is_cleared": bool(getattr(cn, "is_cleared", False)),
            "last_updated_step": int(getattr(cn, "last_updated_step", -1)),
        }
        for cid, cn in sorted(nodes.items())
    ]
    return {
        "comm_count": int(len(nodes)),
        "comm_sum_total_utility": float(sum(tot_utils)),
        "comm_max_total_utility": float(max(tot_utils)),
        "comm_pos_util_count": int(sum(1 for u in tot_utils if u > 0.0)),
        "comm_sum_frontier_count": int(sum(raw_fc)),
        "comm_pos_frontier_count": int(sum(1 for f in raw_fc if f > 0)),
        "comm_sum_valid_frontier_count": int(sum(val_fc)),
        "comm_pos_valid_frontier_count": int(sum(1 for f in val_fc if f > 0)),
        "per_comm": per_c,
    }


def measure_robot_snapshot(
    env: Any,
    host_id: int,
    stage_tag: str,
    include_gt_components: bool = True,
    include_fresh_topo_sync: bool = False,
) -> Dict[str, Any]:
    """Capture comprehensive closure state metrics for robot host_id."""
    belief = env.robot_beliefs[host_id]
    frontiers = env.frontiers[host_id]
    valid_fr = env.valid_frontiers[host_id]
    gg = env.graph_generators[host_id]
    tm = env.topo_managers[host_id]
    own_pos = env.robot_positions[host_id]

    all_ind_rates = [
        float(np.count_nonzero(env.robot_beliefs[i] == 255)) / float(env.total_gt_free)
        for i in range(env.n_agent)
    ]
    host_exp = float(all_ind_rates[host_id])
    union_exp = float(np.count_nonzero(env._team_union_belief == 255)) / float(env.total_gt_free)
    min_ind_exp = float(min(all_ind_rates)) if all_ind_rates else 0.0
    unsynced_peers = env._get_unsynced_peers(host_id)

    fdiag = inspect_frontier_filtering(belief)

    coords = np.asarray(gg.node_coords, dtype=np.int64).reshape(-1, 2) if gg.node_coords is not None else np.zeros((0, 2), dtype=np.int64)
    cached_u = (
        np.asarray(gg.node_utility, dtype=np.float32).reshape(-1)
        if gg.node_utility is not None and len(gg.node_utility) == len(coords)
        else np.zeros(len(coords), dtype=np.float32)
    )
    visited_set = {pt_tuple(v) for v in gg.visited_nodes_set}

    own_idx = gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64)) if len(coords) > 0 else 0
    start_node = pt_tuple(coords[own_idx]) if len(coords) > 0 else pt_tuple(own_pos)
    dist_map, _ = dijkstra_graph_distances(gg.graph, start_node)

    # Fresh utilities from current belief & current frontiers
    raw_geom_u, fresh_masked_u, raw_obs_sets = _compute_fresh_nodes_and_obs(
        coords, frontiers, belief, visited_set=visited_set
    )

    all_eval = _eval_node_subset(
        coords,
        cached_u,
        fresh_masked_u,
        raw_geom_u,
        raw_obs_sets,
        dist_map,
        visited_set,
        belief,
        frontiers,
    )

    # Also evaluate strict global_graph nodes subset (mapped onto node_coords or standalone fresh)
    gg_node_pts: List[PtTuple] = []
    seen_gg: Set[PtTuple] = set()
    if getattr(gg.global_graph, "nodes", None):
        raw_g_pts = list(gg.global_graph.nodes)
    else:
        raw_g_pts = [pt_tuple(c) for c in (gg.global_graph_nodes or [])]
    for gp in raw_g_pts:
        gtp = pt_tuple(gp)
        if gtp not in seen_gg:
            seen_gg.add(gtp)
            gg_node_pts.append(gtp)

    coord_idx_map = {pt_tuple(c): idx for idx, c in enumerate(coords)}
    gg_coords = np.asarray(gg_node_pts, dtype=np.int64).reshape(-1, 2) if gg_node_pts else np.zeros((0, 2), dtype=np.int64)
    gg_cached = np.zeros(len(gg_coords), dtype=np.float32)
    gg_fresh_m = np.zeros(len(gg_coords), dtype=np.float32)
    gg_fresh_r = np.zeros(len(gg_coords), dtype=np.float32)
    gg_obs: List[Set[PtTuple]] = []
    in_all_cnt = 0
    for gi, gpt in enumerate(gg_node_pts):
        if gpt in coord_idx_map:
            idx = coord_idx_map[gpt]
            in_all_cnt += 1
            gg_cached[gi] = cached_u[idx]
            gg_fresh_m[gi] = fresh_masked_u[idx]
            gg_fresh_r[gi] = raw_geom_u[idx]
            gg_obs.append(raw_obs_sets[idx])
        else:
            n_obj = Node(np.array(gpt, dtype=np.int64), frontiers, belief)
            obs = {pt_tuple(p) for p in n_obj.observable_frontiers}
            u_r = float(len(obs))
            gg_cached[gi] = 0.0
            gg_fresh_r[gi] = u_r
            gg_fresh_m[gi] = 0.0 if gpt in visited_set else u_r
            gg_obs.append(obs)

    # Also compute distances in standalone global_graph (snapped to nearest gg node)
    gg_eval = _eval_node_subset(
        gg_coords,
        gg_cached,
        gg_fresh_m,
        gg_fresh_r,
        gg_obs,
        dist_map,
        visited_set,
        belief,
        frontiers,
    )
    gg_eval["in_all_nodes_count"] = int(in_all_cnt)
    gg_eval["n_global_graph_edges_nodes"] = int(len(getattr(gg.global_graph, "nodes", set())))

    # Check stale lag in Cached vs Actual Cached in gg.nodes_list (when belief/node_coords mismatches exist)
    comm_cached = _collect_community_stats(tm.community_graph)
    comm_fresh = None
    if include_fresh_topo_sync:
        tm_copy = copy.deepcopy(tm)
        tm_copy.update(
            global_graph=gg.global_graph,
            node_coords=gg.node_coords,
            node_utility=gg.node_utility,
            robot_belief=belief,
            own_pos=own_pos,
            step=env.step_count,
            guidepost=gg.guidepost,
            frontiers=frontiers,
            visited_coords=gg.visited_nodes_set,
            local_room_grid=env.known_room_grids[host_id],
            local_shield_grid=env.known_shield_grids[host_id],
            local_hazard_grid=env.known_hazard_grids[host_id],
            valid_frontiers=valid_fr,
        )
        comm_fresh = _collect_community_stats(tm_copy.community_graph)

    # Residual pocket summary from E scorer
    e_info = score_counterfactual_candidates(env, host_id, "E_res_pocket")
    c_info = score_counterfactual_candidates(env, host_id, "C_max_util")
    d_info = score_counterfactual_candidates(env, host_id, "D_util_dist")

    # Zero-GT belief unknown interior pocket summary
    int_unk_mask = (fdiag["down"] == 127) & fdiag["interior_hull"] & (fdiag["wall_cheb"] >= 1)
    belief_int_unk_blocks = int(np.count_nonzero(int_unk_mask))
    elig_int_blocks = int(np.count_nonzero(fdiag["int_lbl"] > 0))
    largest_elig_int_pocket = int(fdiag["int_pocket_sizes"][1:].max()) if len(fdiag["int_pocket_sizes"]) > 1 else 0

    gt_audit = None
    if include_gt_components:
        fresh_pos_xy = coords[fresh_masked_u > 0.0] if len(coords) > 0 else np.zeros((0, 2), dtype=np.int64)
        cached_pos_xy = coords[cached_u > 0.0] if len(coords) > 0 else np.zeros((0, 2), dtype=np.int64)
        gt_audit = analyze_gt_unknown_components(env, host_id, fresh_pos_xy, cached_pos_xy)

    return {
        "stage": stage_tag,
        "step": int(env.step_count),
        "host_id": int(host_id),
        "host_pos": (float(own_pos[0]), float(own_pos[1])),
        "host_explored_rate": host_exp,
        "team_union_explored_rate": union_exp,
        "min_ind_explored_rate": min_ind_exp,
        "unsynced_peers_cnt": int(len(unsynced_peers)),
        "raw_frontier_count": int(len(frontiers)),
        "valid_frontier_count": int(len(valid_fr)),
        "raw_clusters": int(fdiag["num_raw_clusters"]),
        "valid_clusters": int(fdiag["num_valid_clusters"]),
        "cluster_counts_by_reason": dict(fdiag["cluster_counts_by_reason"]),
        "belief_int_unk_blocks": belief_int_unk_blocks,
        "belief_elig_int_blocks": elig_int_blocks,
        "belief_largest_elig_int_pocket_blocks": largest_elig_int_pocket,
        "all_nodes": all_eval,
        "global_graph": gg_eval,
        "comm_cached": comm_cached,
        "comm_fresh_sync": comm_fresh,
        "top_C": {k: v for k, v in c_info["top_C"].items() if k != "path"} if c_info["top_C"] else None,
        "top_D": {k: v for k, v in d_info["top_D"].items() if k != "path"} if d_info["top_D"] else None,
        "top_E": {k: v for k, v in e_info["top_E"].items() if k != "path"} if e_info["top_E"] else None,
        "gt_audit": gt_audit,
        "_arrays": {
            "coords": coords,
            "cached_u": cached_u,
            "fresh_masked_u": fresh_masked_u,
            "fresh_raw_u": raw_geom_u,
            "visited_mask": np.array([pt_tuple(c) in visited_set for c in coords], dtype=bool) if len(coords) > 0 else np.zeros(0, dtype=bool),
            "reach_mask": np.array([pt_tuple(c) in dist_map for c in coords], dtype=bool) if len(coords) > 0 else np.zeros(0, dtype=bool),
            "gg_set": seen_gg,
            "fdiag": fdiag,
            "path_C": c_info["top_C"]["path"] if c_info["top_C"] else [],
            "path_D": d_info["top_D"]["path"] if d_info["top_D"] else [],
            "path_E": e_info["top_E"]["path"] if e_info["top_E"] else [],
        },
    }


# ---------------------------------------------------------------------------
# 6. Per-Episode Spatial Diagnostic Visualization (Part 4)
# ---------------------------------------------------------------------------


def render_case_diagnostic_figure(
    out_png_path: str,
    case_meta: Dict[str, Any],
    env: Any,
    host_id: int,
    diag_pre: Dict[str, Any],
    diag_post: Dict[str, Any],
) -> None:
    """Render 6-panel spatial diagnostic figure at closure confirmation T_c."""
    gt = env.ground_truth
    belief = env.robot_beliefs[host_id]
    h, w = gt.shape[:2]

    gt_audit = diag_post["gt_audit"]
    arrs = diag_post["_arrays"]
    fdiag = arrs["fdiag"]
    coords = arrs["coords"]
    cached_u = arrs["cached_u"]
    fresh_u = arrs["fresh_masked_u"]
    visited_mask = arrs["visited_mask"]
    reach_mask = arrs["reach_mask"]
    gg_set = arrs["gg_set"]

    # Build RGB map canvases
    gt_rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    gt_rgb[gt == 1] = [40, 44, 52]
    gt_rgb[gt == 127] = [210, 214, 220]
    if gt_audit is not None:
        gt_rgb[gt_audit["rem_team_free_mask"]] = [225, 50, 50]       # red: team unexplored
        gt_rgb[gt_audit["host_only_unsynced_mask"]] = [245, 165, 35] # orange: host unsynced

    bel_rgb = np.full((h, w, 3), 185, dtype=np.uint8)  # 127 unknown -> mid gray
    bel_rgb[belief == 255] = [248, 250, 252]
    bel_rgb[belief == 1] = [30, 34, 42]

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 12.0), dpi=150)
    ax1, ax2, ax3, ax4, ax5, ax6 = axes.ravel()

    # Helper to plot robots
    def _plot_robots(ax):
        for r in range(env.n_agent):
            rx, ry = float(env.robot_positions[r][0]), float(env.robot_positions[r][1])
            if r == host_id:
                ax.scatter([rx], [ry], s=140, c="gold", edgecolors="black", marker="*", zorder=10, label="Host" if r == host_id else None)
            else:
                ax.scatter([rx], [ry], s=55, c="deepskyblue", edgecolors="black", marker="o", zorder=9)
                ax.text(rx + 4, ry - 4, f"R{r}", fontsize=7, color="navy", weight="bold", zorder=10)

    # Panel 1: Ground truth + unvisited GT free
    ax1.imshow(gt_rgb, origin="upper")
    _plot_robots(ax1)
    rem_m2 = gt_audit["total_rem_gt_free_m2"] if gt_audit else 0.0
    team_m2 = gt_audit["team_unexplored_gt_free_m2"] if gt_audit else 0.0
    ax1.set_title(
        f"1. GT + Remaining Free (HostRem={rem_m2:.1f}m2, TeamRem={team_m2:.1f}m2)",
        fontsize=10,
        weight="bold",
    )
    ax1.legend(
        handles=[
            Patch(facecolor=(225 / 255, 50 / 255, 50 / 255), label="Team Unexplored"),
            Patch(facecolor=(245 / 255, 165 / 255, 35 / 255), label="Host Unsynced"),
        ],
        loc="lower right",
        fontsize=7,
    )

    # Panel 2: Host belief + annotated GT remaining components
    ax2.imshow(bel_rgb, origin="upper")
    if gt_audit is not None:
        # Overlay subtle contour of remaining GT free components
        ax2.contour(gt_audit["rem_host_free_mask"].astype(float), levels=[0.5], colors=["crimson"], linewidths=0.9, alpha=0.85)
        for comp in gt_audit["components"][:5]:
            if comp["area_px"] >= 16:
                cx, cy = comp["centroid"]
                short_cat = {
                    "wall_sliver": "sliv",
                    "doorway_bottleneck": "door",
                    "unvisited_small_room": "smRm",
                    "large_unexplored_region": "lgArea",
                }.get(comp["category"], comp["category"])
                ax2.text(
                    cx,
                    cy,
                    f"{short_cat}:{comp['area_px']}px",
                    fontsize=7,
                    color="crimson",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, lw=0.5),
                    zorder=11,
                )
    _plot_robots(ax2)
    ax2.set_title(
        f"2. Host Belief (host={diag_post['host_explored_rate']*100:.2f}%, union={diag_post['team_union_explored_rate']*100:.2f}%)",
        fontsize=10,
        weight="bold",
    )

    # Panel 3: Frontiers & geometric filter breakdown
    ax3.imshow(bel_rgb, origin="upper")
    reason_styles = [
        ("rej_wall_clearance", "red", "s", "WallClear"),
        ("rej_small_pocket_raw", "darkorange", "^", "SmallRaw"),
        ("rej_exterior_hull", "magenta", "v", "ExtHull"),
        ("rej_small_int_pocket", "royalblue", "D", "SmallInt"),
        ("kept_valid", "lime", "o", "Valid"),
    ]
    pts_by_r = fdiag["points_by_reason"]
    cnts_by_r = fdiag["cluster_counts_by_reason"]
    for key, col, mk, lbl_txt in reason_styles:
        pts = pts_by_r.get(key)
        if pts is not None and len(pts) > 0:
            ax3.scatter(
                pts[:, 0],
                pts[:, 1],
                s=18 if key != "kept_valid" else 24,
                c=col,
                marker=mk,
                alpha=0.88,
                label=f"{lbl_txt} ({len(pts)}p/{cnts_by_r.get(key, 0)}c)",
                zorder=8,
            )
    ax3.legend(loc="lower right", fontsize=6.5, framealpha=0.85)
    ax3.set_title(
        f"3. Frontiers Filter (raw={diag_post['raw_frontier_count']}, valid={diag_post['valid_frontier_count']})",
        fontsize=10,
        weight="bold",
    )

    # Panel 4: Cached node utility heatmap
    ax4.imshow(bel_rgb, origin="upper")
    if len(coords) > 0:
        z_m = cached_u <= 0
        p_m = cached_u > 0
        if np.any(z_m):
            ax4.scatter(coords[z_m, 0], coords[z_m, 1], s=8, c="silver", alpha=0.5, zorder=4)
        if np.any(p_m):
            sc4 = ax4.scatter(
                coords[p_m, 0],
                coords[p_m, 1],
                s=40,
                c=cached_u[p_m],
                cmap="plasma",
                vmin=1,
                vmax=max(10.0, float(np.max(cached_u[p_m]))),
                edgecolors="black",
                linewidths=0.4,
                zorder=7,
            )
            plt.colorbar(sc4, ax=ax4, fraction=0.042, pad=0.02)
        is_gg = np.array([pt_tuple(c) in gg_set for c in coords], dtype=bool)
        if np.any(is_gg & p_m):
            ax4.scatter(coords[is_gg & p_m, 0], coords[is_gg & p_m, 1], s=75, facecolors="none", edgecolors="cyan", linewidths=1.1, zorder=8, label="global_graph u>0")
    _plot_robots(ax4)
    all_c = diag_post["all_nodes"]["cached"]
    ax4.set_title(
        f"4. Cached node_utility (u>0: {all_c['cnt_gt0']}, max={all_c['max']:.0f}, sum={all_c['sum']:.0f})",
        fontsize=10,
        weight="bold",
    )

    # Panel 5: Fresh recomputed utility & stale diffs + unreachable markers
    ax5.imshow(bel_rgb, origin="upper")
    if len(coords) > 0:
        z_f = fresh_u <= 0
        p_f = fresh_u > 0
        if np.any(z_f):
            ax5.scatter(coords[z_f, 0], coords[z_f, 1], s=8, c="silver", alpha=0.45, zorder=4)
        if np.any(p_f):
            sc5 = ax5.scatter(
                coords[p_f, 0],
                coords[p_f, 1],
                s=40,
                c=fresh_u[p_f],
                cmap="viridis",
                vmin=1,
                vmax=max(10.0, float(np.max(fresh_u[p_f]))),
                edgecolors="black",
                linewidths=0.4,
                zorder=7,
            )
            plt.colorbar(sc5, ax=ax5, fraction=0.042, pad=0.02)
        stale_m = (cached_u > 0) & (fresh_u == 0)
        if np.any(stale_m):
            ax5.scatter(coords[stale_m, 0], coords[stale_m, 1], s=60, c="none", edgecolors="red", marker="o", linewidths=1.5, zorder=9, label=f"Stale>0 ({int(np.count_nonzero(stale_m))})")
        unreach_m = ((cached_u > 0) | (fresh_u > 0)) & (~reach_mask)
        if np.any(unreach_m):
            ax5.scatter(coords[unreach_m, 0], coords[unreach_m, 1], s=65, c="black", marker="x", linewidths=1.4, zorder=9, label=f"Unreach ({int(np.count_nonzero(unreach_m))})")
        if np.any(stale_m) or np.any(unreach_m):
            ax5.legend(loc="lower right", fontsize=7)
    _plot_robots(ax5)
    all_f = diag_post["all_nodes"]["fresh_masked"]
    ax5.set_title(
        f"5. Fresh Utility (u>0: {all_f['cnt_gt0']}, stale={diag_post['all_nodes']['stale_pos_to_zero_cnt']}, dedup={diag_post['all_nodes']['dedup_fr_on_fresh_gt0']})",
        fontsize=10,
        weight="bold",
    )

    # Panel 6: Candidate targets & A* shortest paths (C, D, E)
    ax6.imshow(bel_rgb, origin="upper")
    if len(coords) > 0:
        reach_pos = (cached_u > 0) & reach_mask & (~visited_mask)
        if np.any(reach_pos):
            ax6.scatter(coords[reach_pos, 0], coords[reach_pos, 1], s=32, c="royalblue", alpha=0.8, zorder=6, label="Reach Unvis u>0")
    for name, path_key, col, ls in [
        ("C MaxUtil", "path_C", "red", "-"),
        ("D UtilDist", "path_D", "darkorange", "--"),
        ("E ResPocket", "path_E", "limegreen", "-."),
    ]:
        p = arrs.get(path_key) or []
        if len(p) >= 2:
            xs = [pt[0] for pt in p]
            ys = [pt[1] for pt in p]
            ax6.plot(xs, ys, color=col, linestyle=ls, linewidth=2.0, zorder=8, label=f"{name} -> {p[-1]}")
            ax6.scatter([xs[-1]], [ys[-1]], s=90, c=col, edgecolors="black", marker="D", zorder=9)
    _plot_robots(ax6)
    ax6.legend(loc="lower right", fontsize=6.5, framealpha=0.85)
    pre_u_cnt = diag_pre["all_nodes"]["cached"]["cnt_gt0"]
    post_u_cnt = diag_post["all_nodes"]["cached"]["cnt_gt0"]
    gg_u_cnt = diag_post["global_graph"]["cached"]["cnt_gt0"]
    ax6.set_title(
        f"6. Candidate Paths (preGG u>0={pre_u_cnt}, postGG={post_u_cnt}, GG={gg_u_cnt})",
        fontsize=10,
        weight="bold",
    )

    for ax in (ax1, ax2, ax3, ax4, ax5, ax6):
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.tick_params(labelsize=7)

    fig.suptitle(
        f"{case_meta['case_id']} | {case_meta['config']} / {case_meta['regime']} / {case_meta['map_name']} (seed={case_meta['seed']}) "
        f"| T_c={diag_post['step']} | Replay={case_meta.get('replay_class', '?')}",
        fontsize=12,
        weight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    plt.savefig(out_png_path, dpi=150)
    plt.close(fig)
