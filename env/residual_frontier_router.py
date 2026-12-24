"""Zero-GT Residual Valid Frontier Viewpoint Router (Direction B + On-Demand Direction C).

Strictly decentralized and Zero-GT: inspects ONLY the owning robot's own
`robot_belief[i]`, `valid_frontiers[i]`, `graph_generators[i]`,
`known_hazard_grids[i]`, and `role_specs[i].clearance`.
Never reads Ground Truth, un-synced teammate maps, or future channel state.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

from config.fs_config import SENSOR_RANGE
from env.graph_generator import _segment_heavy_only_info
from maps.procthor_adapter import HAZARD_HEAVY_ONLY


PtTuple = Tuple[int, int]
_STRUCT8 = np.ones((3, 3), dtype=bool)


def _pt_tuple(pt: Sequence[float]) -> PtTuple:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


def _downsample_free_mask(
    belief: np.ndarray,
    local_hazard: Optional[np.ndarray],
    clearance: str,
    resolution: int = 4,
) -> np.ndarray:
    """Downsample robot_belief == 255 to resolution x resolution obstacle-safe free cells."""
    res = int(resolution)
    h, w = belief.shape[:2]
    hd = max(1, h // res)
    wd = max(1, w // res)
    trimmed = belief[: hd * res, : wd * res].reshape(hd, res, wd, res)
    down_free = np.all(trimmed == 255, axis=(1, 3))
    if str(clearance).lower() == "light" and local_hazard is not None:
        haz_clip = local_hazard[: hd * res, : wd * res].reshape(hd, res, wd, res)
        down_free = down_free & (~np.any(haz_clip == HAZARD_HEAVY_ONLY, axis=(1, 3)))
    return down_free


def extract_vf_cluster_components(
    valid_fr_xy: Optional[np.ndarray],
    map_h: int,
    map_w: int,
    resolution: int = 4,
) -> List[Dict[str, Any]]:
    """Group 2D valid_frontiers coordinates into 8-connected components on res=4 grid."""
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
    half = res // 2
    out: List[Dict[str, Any]] = []
    for cid in range(1, n_c + 1):
        c_mask = lbl == cid
        bys, bxs = np.nonzero(c_mask)
        pts_c = arr[pt_lbls == cid]
        out.append(
            {
                "points_xy": pts_c,
                "size_cells": int(len(bxs)),
                "centroid": (float(np.mean(bxs) * res + half), float(np.mean(bys) * res + half)),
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


def _dijkstra_graph(
    graph: Any,
    start_node: PtTuple,
) -> Tuple[Dict[PtTuple, float], Dict[PtTuple, PtTuple]]:
    if graph is None or not hasattr(graph, "edges") or start_node not in graph.edges:
        return {start_node: 0.0}, {start_node: start_node}
    dist: Dict[PtTuple, float] = {start_node: 0.0}
    parent: Dict[PtTuple, PtTuple] = {start_node: start_node}
    pq: List[Tuple[float, PtTuple]] = [(0.0, start_node)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")) + 1e-9:
            continue
        for v_raw, edge_obj in graph.edges.get(u, {}).items():
            v = _pt_tuple(v_raw)
            w = float(getattr(edge_obj, "length", math.hypot(v[0] - u[0], v[1] - u[1])))
            nd = d + max(w, 1e-3)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent


def _reconstruct_graph_path(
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


def _snap_start_cell(down_free: np.ndarray, sx: int, sy: int) -> Tuple[int, int, bool]:
    if down_free[sy, sx]:
        return sx, sy, True
    ys_f, xs_f = np.nonzero(down_free)
    if len(xs_f) == 0:
        return sx, sy, False
    d2 = (xs_f - sx) ** 2 + (ys_f - sy) ** 2
    idx0 = int(np.argmin(d2))
    return int(xs_f[idx0]), int(ys_f[idx0]), True


def _run_belief_bfs(
    down_free: np.ndarray,
    own_pos: Sequence[float],
    target_cell: Optional[Tuple[int, int]] = None,
    resolution: int = 4,
) -> Tuple[np.ndarray, Tuple[int, int], Dict[Tuple[int, int], Tuple[int, int]]]:
    """Run corner-safe 8-connected Dijkstra on downsampled known free grid."""
    res = int(resolution)
    hd, wd = down_free.shape
    sx0 = int(np.clip(round(float(own_pos[0])) // res, 0, wd - 1))
    sy0 = int(np.clip(round(float(own_pos[1])) // res, 0, hd - 1))
    sx, sy, ok = _snap_start_cell(down_free, sx0, sy0)
    dist_grid = np.full((hd, wd), np.inf, dtype=np.float64)
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    if not ok:
        return dist_grid, (sx, sy), parent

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
        if target_cell is not None and (x, y) == target_cell:
            break
        if d > dist_grid[y, x] + 1e-9:
            continue
        for dx, dy, step_len in nbrs:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < wd and 0 <= ny < hd) or not down_free[ny, nx]:
                continue
            if dx != 0 and dy != 0 and (not down_free[y, nx] or not down_free[ny, x]):
                continue
            nd = d + step_len
            if nd < dist_grid[ny, nx]:
                dist_grid[ny, nx] = nd
                if target_cell is not None:
                    parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nd, nx, ny))
    return dist_grid, (sx, sy), parent


def eval_ray_clear_toward_frontier(
    vp_xy: Sequence[float],
    target_xy: Sequence[float],
    robot_belief: np.ndarray,
) -> bool:
    """True iff ray from known-free vp_xy toward target_xy avoids obstacles and unknown interior."""
    h, w = robot_belief.shape[:2]
    x0 = int(round(float(vp_xy[0])))
    y0 = int(round(float(vp_xy[1])))
    x1 = int(round(float(target_xy[0])))
    y1 = int(round(float(target_xy[1])))
    if not (0 <= x0 < w and 0 <= y0 < h and 0 <= x1 < w and 0 <= y1 < h):
        return False
    if int(robot_belief[y0, x0]) != 255:
        return False
    n_steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.rint(np.linspace(x0, x1, n_steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, n_steps + 1)).astype(np.int32)
    interior = np.maximum(np.abs(xs - x1), np.abs(ys - y1)) > 3
    if not np.any(interior):
        return True
    return bool(np.all(robot_belief[ys[interior], xs[interior]] == 255))


def _bfs_belief_path_waypoints(
    down_free: np.ndarray,
    own_pos: Sequence[float],
    target_xy: Sequence[float],
    resolution: int = 4,
    spacing_px: float = 28.0,
) -> List[Tuple[float, float]]:
    res = int(resolution)
    hd, wd = down_free.shape
    tx = int(np.clip(round(float(target_xy[0])) // res, 0, wd - 1))
    ty = int(np.clip(round(float(target_xy[1])) // res, 0, hd - 1))
    if not down_free[ty, tx]:
        return []
    dist_grid, (sx, sy), parent = _run_belief_bfs(
        down_free, own_pos, target_cell=(tx, ty), resolution=res
    )
    if not math.isfinite(float(dist_grid[ty, tx])):
        return []
    cells: List[Tuple[int, int]] = []
    cur = (tx, ty)
    while cur != (sx, sy):
        cells.append(cur)
        if cur not in parent:
            return []
        cur = parent[cur]
    cells.reverse()

    waypoints: List[Tuple[float, float]] = [(float(own_pos[0]), float(own_pos[1]))]
    half = res // 2
    for cx, cy in cells:
        wx, wy = float(cx * res + half), float(cy * res + half)
        if math.hypot(wx - waypoints[-1][0], wy - waypoints[-1][1]) >= spacing_px:
            waypoints.append((wx, wy))
    end_xy = (float(target_xy[0]), float(target_xy[1]))
    if math.hypot(end_xy[0] - waypoints[-1][0], end_xy[1] - waypoints[-1][1]) > 4.0:
        waypoints.append(end_xy)
    return waypoints


def select_residual_frontier_target(
    env: Any,
    robot_id: int,
    allow_belief_free_fallback: bool = True,
    visited_vp_memory: Optional[Dict[PtTuple, int]] = None,
    max_graph_retries: int = 1,
) -> Dict[str, Any]:
    """Select Zero-GT viewpoint targeting remaining valid_frontiers[robot_id].

    Stage I (Direction B / H1): Existing topology graph nodes within SENSOR_RANGE
        whose ray to valid_frontiers is unobstructed in robot_belief and not
        previously exhausted (`tries < max_graph_retries` when fallback is enabled).
    Stage II (On-Demand Direction C / H1b): Sample a safe known-free LOS viewpoint
        when Stage I yields no un-exhausted candidate.
    """
    rid = int(robot_id)
    belief = env.robot_beliefs[rid]
    env._sync_valid_frontiers(rid)
    val_fr = env.valid_frontiers[rid]
    if val_fr is None or len(val_fr) == 0:
        return {"has_candidate": False, "reason": "no_valid_frontiers", "source": "none", "path": []}

    clusters = extract_vf_cluster_components(val_fr, env.map_h, env.map_w, resolution=4)
    if not clusters:
        return {"has_candidate": False, "reason": "no_valid_clusters", "source": "none", "path": []}

    gg = env.graph_generators[rid]
    own_pos = (float(env.robot_positions[rid][0]), float(env.robot_positions[rid][1]))
    clr = str(env.role_specs[rid].clearance)
    local_haz = env.known_hazard_grids[rid]
    mem = visited_vp_memory or {}
    coords = (
        np.asarray(gg.node_coords, dtype=np.int64).reshape(-1, 2)
        if gg.node_coords is not None
        else np.zeros((0, 2), dtype=np.int64)
    )
    visited_set = {_pt_tuple(v) for v in gg.visited_nodes_set}

    own_idx = (
        gg.find_closest_index_from_coords(coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64))
        if len(coords) > 0
        else 0
    )
    start_node = _pt_tuple(coords[own_idx]) if len(coords) > 0 else _pt_tuple(own_pos)
    dist_map, parent_map = _dijkstra_graph(gg.graph, start_node)
    down_free = _downsample_free_mask(belief, local_haz, clearance=clr, resolution=4)
    bfs_dist, _, _ = _run_belief_bfs(down_free, own_pos, target_cell=None, resolution=4)
    hd4, wd4 = bfs_dist.shape

    active_pts = np.vstack([c["points_xy"] for c in clusters])
    graph_cands: List[Tuple[float, PtTuple, List[Tuple[float, float]], int]] = []
    if len(coords) > 0 and len(active_pts) > 0:
        coord_tree = KDTree(coords.astype(np.float64))
        vf_hits_by_node: Dict[int, int] = {}
        step_pts = max(1, len(active_pts) // 48)
        for p_f in active_pts[::step_pts]:
            for ni in coord_tree.query_ball_point(p_f.astype(np.float64), float(SENSOR_RANGE)):
                pt_n = _pt_tuple(coords[ni])
                if pt_n in dist_map and eval_ray_clear_toward_frontier(pt_n, p_f, belief):
                    vf_hits_by_node[ni] = vf_hits_by_node.get(ni, 0) + 1

        for ni, hits in vf_hits_by_node.items():
            pt_n = _pt_tuple(coords[ni])
            tries_px = max(mem.get(pt_n, 0), mem.get((int(round(pt_n[0] / 4.0)), int(round(pt_n[1] / 4.0))), 0))
            if allow_belief_free_fallback and tries_px >= int(max_graph_retries):
                continue
            if clr == "light" and local_haz is not None:
                hh, _, _ = _segment_heavy_only_info(own_pos, pt_n, local_haz, robot_belief=belief)
                if hh:
                    continue
            gx_n = int(np.clip(pt_n[0] // 4, 0, wd4 - 1))
            gy_n = int(np.clip(pt_n[1] // 4, 0, hd4 - 1))
            if not math.isfinite(float(bfs_dist[gy_n, gx_n])):
                continue
            d_g = float(dist_map[pt_n])
            if d_g < 4.0:
                continue
            vis_pen = 0.25 if pt_n in visited_set else 1.0
            score = float(hits) * vis_pen * (0.35 ** float(tries_px)) / (1.0 + d_g / 80.0)
            path = _reconstruct_graph_path(parent_map, start_node, pt_n)
            if path:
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
        }

    if not allow_belief_free_fallback:
        return {"has_candidate": False, "reason": "missing_graph_viewpoint", "source": "none", "path": []}

    belief_cands: List[Tuple[float, Tuple[float, float], int]] = []
    for cl in clusters[:4]:
        bx0, by0, bx1, by1 = cl["bbox_px"]
        pts_c = cl["points_xy"]
        c_gx0 = max(0, int((bx0 - SENSOR_RANGE) // 4))
        c_gx1 = min(wd4, int((bx1 + SENSOR_RANGE) // 4) + 1)
        c_gy0 = max(0, int((by0 - SENSOR_RANGE) // 4))
        c_gy1 = min(hd4, int((by1 + SENSOR_RANGE) // 4) + 1)
        ys_b, xs_b = np.nonzero(np.isfinite(bfs_dist[c_gy0:c_gy1, c_gx0:c_gx1]))
        for sy_i, sx_i in zip(ys_b, xs_b):
            gx, gy = c_gx0 + int(sx_i), c_gy0 + int(sy_i)
            d_b = float(bfs_dist[gy, gx])
            if d_b < 8.0:
                continue
            vx, vy = float(gx * 4 + 2), float(gy * 4 + 2)
            dc = math.hypot(vx - cl["centroid"][0], vy - cl["centroid"][1])
            if not (8.0 <= dc <= float(SENSOR_RANGE)):
                continue
            vp_k = (int(round(vx / 4.0)), int(round(vy / 4.0)))
            tries_b = mem.get(vp_k, 0)
            if tries_b >= 2:
                continue
            step_p = max(1, len(pts_c) // 6)
            hits = sum(
                1 for p_s in pts_c[::step_p] if eval_ray_clear_toward_frontier((vx, vy), p_s, belief)
            )
            if hits > 0:
                score = float(hits) * (0.25 ** float(tries_b)) / (1.0 + d_b / 80.0)
                belief_cands.append((score, (vx, vy), int(hits)))

    if not belief_cands:
        return {"has_candidate": False, "reason": "no_belief_free_viewpoint", "source": "none", "path": []}

    belief_cands.sort(key=lambda x: -x[0])
    for best_s, vp_xy, best_hits in belief_cands[:4]:
        mp = _bfs_belief_path_waypoints(down_free, own_pos, vp_xy, resolution=4)
        if mp:
            return {
                "has_candidate": True,
                "reason": "ok_belief_viewpoint",
                "source": "belief_free_viewpoint",
                "target_xy": vp_xy,
                "path": mp,
                "score": float(best_s),
                "los_hits": int(best_hits),
            }

    return {"has_candidate": False, "reason": "no_belief_path_found", "source": "none", "path": []}


def inject_belief_viewpoint_node(
    env: Any,
    robot_id: int,
    target_xy: Sequence[float],
) -> bool:
    """Safely register a known-free local viewpoint into robot_id's decentralized graph."""
    rid = int(robot_id)
    tx_i = int(np.clip(round(float(target_xy[0])), 0, env.map_w - 1))
    ty_i = int(np.clip(round(float(target_xy[1])), 0, env.map_h - 1))
    if int(env.robot_beliefs[rid][ty_i, tx_i]) != 255:
        return False

    gg_r = env.graph_generators[rid]
    if not env._residual_uniform_copied[rid] and gg_r.uniform_points is not None:
        gg_r.uniform_points = gg_r.uniform_points.copy()
        env._residual_uniform_copied[rid] = True

    added = False
    if gg_r.uniform_points is not None:
        d_u = np.hypot(
            gg_r.uniform_points[:, 0].astype(np.float64) - tx_i,
            gg_r.uniform_points[:, 1].astype(np.float64) - ty_i,
        )
        if len(d_u) == 0 or float(np.min(d_u)) > 1.5:
            new_pt = np.array([[tx_i, ty_i]], dtype=gg_r.uniform_points.dtype)
            gg_r.uniform_points = np.vstack([gg_r.uniform_points, new_pt])
            added = True

    g_pts_ex = gg_r.global_graph_nodes
    d_g = (
        min(math.hypot(float(p[0]) - tx_i, float(p[1]) - ty_i) for p in g_pts_ex)
        if g_pts_ex
        else 1e9
    )
    if d_g >= 8.0:
        gg_r.global_graph_nodes.append(np.array([tx_i, ty_i], dtype=np.int64))
        added = True

    gg_r.update_decentralized_graph(
        own_pos=env.robot_positions[rid],
        robot_belief=env.robot_beliefs[rid],
        frontiers=env.frontiers[rid],
        known_teammate_positions=env.teammate_known_positions[rid],
        step=int(env.step_count),
    )
    return added
