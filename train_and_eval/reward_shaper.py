"""Privileged training reward shaping & Lipschitz geodesic portal detection (R2).

Strictly training-only module: may inspect `ground_truth` / `agents_merged_belief`
for privileged expert waypoint w_t* and team completion/exploration rewards.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import KDTree

from config.fs_config import (
    CUR_AGENT_KNN_RAD,
    LIPSCHITZ_RHO_THRESH,
    RewardConfig,
)
from env.graph_generator import _check_collision_belief
from graph import Graph, a_star


def greedy_nn_2opt(
    start_pos: Sequence[float],
    points: Sequence[Sequence[float]],
    max_2opt_iters: int = 32,
) -> List[Tuple[float, float]]:
    """Compute open-path tour over `points` from `start_pos` via Greedy NN + 2-opt."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    n = len(pts)
    if n <= 1:
        return pts

    # 1. Greedy Nearest Neighbor from start_pos
    remaining = list(range(n))
    tour: List[Tuple[float, float]] = []
    cur = (float(start_pos[0]), float(start_pos[1]))
    while remaining:
        best_i = min(
            remaining,
            key=lambda idx: math.hypot(pts[idx][0] - cur[0], pts[idx][1] - cur[1]),
        )
        tour.append(pts[best_i])
        cur = pts[best_i]
        remaining.remove(best_i)

    if n <= 2:
        return tour

    # 2. 2-opt open-path refinement (start_pos is fixed as anchor before tour[0])
    sx, sy = float(start_pos[0]), float(start_pos[1])

    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    for _ in range(max_2opt_iters):
        improved = False
        for i in range(n - 1):
            prev_pt = (sx, sy) if i == 0 else tour[i - 1]
            a = tour[i]
            for j in range(i + 1, n):
                b = tour[j]
                if j + 1 < n:
                    next_pt = tour[j + 1]
                    old_len = _dist(prev_pt, a) + _dist(b, next_pt)
                    new_len = _dist(prev_pt, b) + _dist(a, next_pt)
                else:
                    old_len = _dist(prev_pt, a)
                    new_len = _dist(prev_pt, b)
                if new_len + 1e-6 < old_len:
                    tour[i : j + 1] = reversed(tour[i : j + 1])
                    improved = True
        if not improved:
            break

    return tour


def _grid_astar_path(
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    free_mask: np.ndarray,
    stride: int = 4,
) -> Optional[List[Tuple[float, float]]]:
    """Fast 8-connected A* on downsampled free_mask (True=traversable) in world coords."""
    h, w = free_mask.shape[:2]
    hs = max(1, h // stride)
    ws = max(1, w // stride)

    # Downsample with any-free so narrow corridors stay passable
    trimmed = free_mask[: hs * stride, : ws * stride]
    coarse = trimmed.reshape(hs, stride, ws, stride).any(axis=(1, 3))

    sx = int(np.clip(round(float(start_xy[0]) / stride), 0, ws - 1))
    sy = int(np.clip(round(float(start_xy[1]) / stride), 0, hs - 1))
    gx = int(np.clip(round(float(goal_xy[0]) / stride), 0, ws - 1))
    gy = int(np.clip(round(float(goal_xy[1]) / stride), 0, hs - 1))

    # Snap start/goal to nearest coarse free cell if on boundary
    def _snap_free(cx: int, cy: int) -> Optional[Tuple[int, int]]:
        if coarse[cy, cx]:
            return (cx, cy)
        for r in range(1, 6):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < ws and 0 <= ny < hs and coarse[ny, nx]:
                        return (nx, ny)
        return None

    s_cell = _snap_free(sx, sy)
    g_cell = _snap_free(gx, gy)
    if s_cell is None or g_cell is None:
        return None
    if s_cell == g_cell:
        return [(float(start_xy[0]), float(start_xy[1])), (float(goal_xy[0]), float(goal_xy[1]))]

    neighbors = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    ]

    g_cost: Dict[Tuple[int, int], float] = {s_cell: 0.0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq: List[Tuple[float, Tuple[int, int]]] = [
        (math.hypot(g_cell[0] - s_cell[0], g_cell[1] - s_cell[1]), s_cell)
    ]
    closed = set()

    while pq:
        _, u = heapq.heappop(pq)
        if u == g_cell:
            cells = [u]
            while u in came_from:
                u = came_from[u]
                cells.append(u)
            cells.reverse()
            world_pts = [(float(start_xy[0]), float(start_xy[1]))]
            for cx, cy in cells[1:-1]:
                world_pts.append((float(cx * stride + stride * 0.5), float(cy * stride + stride * 0.5)))
            world_pts.append((float(goal_xy[0]), float(goal_xy[1])))
            return world_pts
        if u in closed:
            continue
        closed.add(u)
        ux, uy = u
        gu = g_cost[u]
        for dx, dy, step_c in neighbors:
            vx, vy = ux + dx, uy + dy
            if 0 <= vx < ws and 0 <= vy < hs and coarse[vy, vx]:
                v = (vx, vy)
                if v in closed:
                    continue
                ng = gu + step_c
                if ng < g_cost.get(v, float("inf")):
                    g_cost[v] = ng
                    came_from[v] = u
                    h_val = math.hypot(g_cell[0] - vx, g_cell[1] - vy)
                    heapq.heappush(pq, (ng + h_val, v))
    return None


def _path_length(pts: Sequence[Tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    return float(
        sum(
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        )
    )


class RewardShaper:
    """Privileged expert waypoint computation, deviation shaping, and Lipschitz portal detector."""

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config = config if config is not None else RewardConfig()

    @staticmethod
    def extract_frontier_subclusters(
        frontiers: Optional[np.ndarray],
        community_node: Optional[Any] = None,
        cluster_cell_px: float = 40.0,
        max_clusters: int = 8,
    ) -> List[Tuple[float, float]]:
        """Cluster frontier pixels within `community_node` (or globally) into <= max_clusters centroids."""
        if frontiers is None or len(frontiers) == 0:
            return []
        fr = np.asarray(frontiers, dtype=np.float64).reshape(-1, 2)

        if community_node is not None:
            members = getattr(community_node, "member_coords", None)
            if members is None and isinstance(community_node, dict):
                members = community_node.get("member_coords")
            centroid = getattr(community_node, "centroid", None)
            if centroid is None and isinstance(community_node, dict):
                centroid = community_node.get("centroid")

            if members:
                m_arr = np.asarray(members, dtype=np.float64).reshape(-1, 2)
                m_tree = KDTree(m_arr)
                d_to_m, _ = m_tree.query(fr)
                sub_fr = fr[d_to_m <= 80.0]
                if len(sub_fr) == 0:
                    return []
                fr = sub_fr
            elif centroid is not None:
                c_arr = np.asarray(centroid, dtype=np.float64).reshape(2)
                d_to_c = np.linalg.norm(fr - c_arr, axis=1)
                sub_fr = fr[d_to_c <= 140.0]
                if len(sub_fr) == 0:
                    return []
                fr = sub_fr

        # Spatial grid binning into sub-clusters
        bins: Dict[Tuple[int, int], List[np.ndarray]] = {}
        for pt in fr:
            key = (int(pt[0] // cluster_cell_px), int(pt[1] // cluster_cell_px))
            bins.setdefault(key, []).append(pt)

        centroids = [
            (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
            for pts in bins.values()
        ]
        if len(centroids) > max_clusters:
            # Sort by bin density descending
            ranked = sorted(bins.values(), key=len, reverse=True)[:max_clusters]
            centroids = [
                (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
                for pts in ranked
            ]
        return centroids

    def compute_expert_waypoint(
        self,
        robot_pos: Sequence[float],
        local_graph: Graph,
        node_coords: np.ndarray,
        mode: str = "EXPLORE",
        target_community: Optional[Any] = None,
        rendezvous_pos: Optional[Sequence[float]] = None,
        frontiers: Optional[np.ndarray] = None,
        ground_truth: Optional[np.ndarray] = None,
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Compute (w_t*, g_head) where w_t* is the 1-hop next local graph waypoint."""
        pos_xy = (float(robot_pos[0]), float(robot_pos[1]))
        if node_coords is None or len(node_coords) == 0:
            return pos_xy, pos_xy

        coords_f = np.asarray(node_coords, dtype=np.float64).reshape(-1, 2)
        cur_idx = int(np.argmin(np.linalg.norm(coords_f - np.asarray(pos_xy), axis=1)))
        cur_node = (int(coords_f[cur_idx, 0]), int(coords_f[cur_idx, 1]))

        # 1. Determine tour head g_head
        g_head: Optional[Tuple[float, float]] = None
        if mode in ("RENDEZVOUS", "CLOSURE_RDV") and rendezvous_pos is not None:
            g_head = (float(rendezvous_pos[0]), float(rendezvous_pos[1]))
        else:
            sub_clusters = self.extract_frontier_subclusters(frontiers, community_node=target_community)
            if sub_clusters:
                tour = greedy_nn_2opt(pos_xy, sub_clusters)
                g_head = tour[0]
            elif target_community is not None:
                c_xy = getattr(target_community, "centroid", None)
                if c_xy is None and isinstance(target_community, dict):
                    c_xy = target_community.get("centroid")
                if c_xy is not None:
                    g_head = (float(c_xy[0]), float(c_xy[1]))
            if g_head is None and frontiers is not None and len(frontiers) > 0:
                fr = np.asarray(frontiers, dtype=np.float64).reshape(-1, 2)
                nearest_f = fr[int(np.argmin(np.linalg.norm(fr - np.asarray(pos_xy), axis=1)))]
                g_head = (float(nearest_f[0]), float(nearest_f[1]))

        if g_head is None:
            return cur_node, pos_xy

        # 2. Find 1-hop next local graph neighbor along shortest path toward g_head
        end_idx = int(np.argmin(np.linalg.norm(coords_f - np.asarray(g_head), axis=1)))
        end_node = (int(coords_f[end_idx, 0]), int(coords_f[end_idx, 1]))

        if cur_node in local_graph.edges and end_node in local_graph.edges and cur_node != end_node:
            route, _, _, _ = a_star(cur_node, end_node, local_graph)
            if route and len(route) >= 2:
                w_node = route[1]
                w_dx = float(w_node[0] - cur_node[0])
                w_dy = float(w_node[1] - cur_node[1])
                w_dist = math.hypot(w_dx, w_dy)
                # If A* picked a long highway hop (> 75px) to a visited global node, snap
                # w_star to a collinear mid-range 1-hop neighbor (~55px) when available so
                # smooth unvisited forward steps along b_j are not penalized relative to vis=1.
                if w_dist > 75.0:
                    best_mid = None
                    best_mid_err = float("inf")
                    for e in local_graph.edges.get(cur_node, {}).values():
                        nb = e.to_node
                        if nb == cur_node:
                            continue
                        ndx = float(nb[0] - cur_node[0])
                        ndy = float(nb[1] - cur_node[1])
                        nd = math.hypot(ndx, ndy)
                        if 35.0 <= nd <= 75.0:
                            cos_v = (ndx * w_dx + ndy * w_dy) / (nd * w_dist)
                            if cos_v >= 0.90:
                                err = abs(nd - 58.0) - 20.0 * (cos_v - 0.90)
                                if err < best_mid_err:
                                    best_mid_err = err
                                    best_mid = nb
                    if best_mid is not None:
                        w_node = best_mid
                w_star = (float(w_node[0]), float(w_node[1]))
                return w_star, g_head

        # Privileged fallback via ground_truth coarse A* if local_graph didn't reach end_node
        nbr_edges = list(local_graph.edges.get(cur_node, {}).values())
        if not nbr_edges:
            return cur_node, g_head

        steer_target = g_head
        if ground_truth is not None:
            gt_free = ground_truth > 150
            gt_path = _grid_astar_path(pos_xy, g_head, gt_free, stride=4)
            if gt_path and len(gt_path) >= 2:
                # Pick first point along privileged gt_path >= 25 px ahead
                for wp in gt_path[1:]:
                    if math.hypot(wp[0] - pos_xy[0], wp[1] - pos_xy[1]) >= 25.0:
                        steer_target = wp
                        break
                else:
                    steer_target = gt_path[-1]

        best_nbr = min(
            [e.to_node for e in nbr_edges if tuple(e.to_node) != cur_node] or [cur_node],
            key=lambda nb: math.hypot(nb[0] - steer_target[0], nb[1] - steer_target[1]),
        )
        return (float(best_nbr[0]), float(best_nbr[1])), g_head

    def compute_deviation_penalty(
        self,
        next_pos: Sequence[float],
        expert_waypoint: Sequence[float],
        d_n: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Compute r_t^dev = -(exp(clip(d_t / d_n, 0, 2)) - 1) / (e - 1)."""
        norm_r = float(self.config.dev_norm_radius if d_n is None else d_n)
        norm_r = max(norm_r, 1e-6)
        d_t = math.hypot(float(next_pos[0]) - float(expert_waypoint[0]), float(next_pos[1]) - float(expert_waypoint[1]))
        ratio = min(max(d_t / norm_r, 0.0), 2.0)
        r_dev = -float((math.exp(ratio) - 1.0) / (math.e - 1.0))
        return r_dev, d_t

    @staticmethod
    def compute_terminal_closure_bonus(
        decentralized_done: bool,
        host_explored_rate: float,
        done_explored_thresh: float = 0.99,
        team_completion_bonus: float = 40.0,
    ) -> float:
        """Compute privileged terminal bonus/penalty gated on decentralized closure and host coverage."""
        if not bool(decentralized_done):
            return 0.0
        if float(host_explored_rate) >= float(done_explored_thresh):
            return float(team_completion_bonus)
        return -10.0

    def compute_step_reward(
        self,
        robot_pos_prev: Sequence[float],
        robot_pos_next: Sequence[float],
        step_dist: float,
        newly_revealed_team_cells: int,
        newly_observed_frontiers: int,
        local_graph: Graph,
        node_coords: np.ndarray,
        mode: str = "EXPLORE",
        target_community: Optional[Any] = None,
        rendezvous_pos: Optional[Sequence[float]] = None,
        frontiers: Optional[np.ndarray] = None,
        ground_truth: Optional[np.ndarray] = None,
        delta_m_synced_cells: int = 0,
        map_area: float = 250000.0,
        done: bool = False,
        next_node_explore_util: float = 0.0,
        fast_behavior: str = "BALANCED_SWEEP",
        entered_heavy_hazard: bool = False,
        zone_priority_gain: float = 0.0,
        exit_degree_bonus: float = 0.0,
        prev_valid_fr: Optional[int] = None,
        next_valid_fr: Optional[int] = None,
        host_explored_rate: Optional[float] = None,
        done_explored_thresh: float = 0.99,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute full shaped step reward r_t and diagnostic breakdown."""
        w_star, g_head = self.compute_expert_waypoint(
            robot_pos=robot_pos_prev,
            local_graph=local_graph,
            node_coords=node_coords,
            mode=mode,
            target_community=target_community,
            rendezvous_pos=rendezvous_pos,
            frontiers=frontiers,
            ground_truth=ground_truth,
        )
        r_dev, d_t = self.compute_deviation_penalty(robot_pos_next, w_star)

        # Exploration reward (non-overlapping newly revealed team cells + frontier signal)
        raw_explore = (
            float(newly_revealed_team_cells) / 500.0
            + float(max(0, newly_observed_frontiers)) / 25.0
            + float(max(0.0, next_node_explore_util)) / 100.0
        )
        raw_explore = min(raw_explore, 5.0)

        # Directional-cone alignment toward geodesic A* 1-hop expert waypoint w_t*
        # (works cleanly around dungeon walls without Euclidean corner distortion, while
        # strictly gating 90-deg off-path decoy detours to explore_gate = 0.20).
        vx = float(w_star[0]) - float(robot_pos_prev[0])
        vy = float(w_star[1]) - float(robot_pos_prev[1])
        sx = float(robot_pos_next[0]) - float(robot_pos_prev[0])
        sy = float(robot_pos_next[1]) - float(robot_pos_prev[1])
        prev_d_to_w = math.hypot(vx, vy)
        step_norm = math.hypot(sx, sy)
        cos_align = ((vx * sx + vy * sy) / (prev_d_to_w * step_norm)) if (prev_d_to_w > 1e-6 and step_norm > 1e-6) else 1.0
        is_aligned = (d_t <= 15.0) or (cos_align >= 0.65 and d_t <= max(prev_d_to_w, 45.0))

        if is_aligned:
            explore_gate = 1.0
            denom = max(prev_d_to_w, 40.0)
            r_align = 1.0 * max(0.0, 1.0 - d_t / denom)
        else:
            explore_gate = 0.20
            r_align = 0.0

        r_explore = raw_explore * explore_gate + r_align

        # Rendezvous surplus capture reward on high-BW sync
        r_rdv = 0.0
        if delta_m_synced_cells > 0:
            r_rdv = min(float(delta_m_synced_cells) / max(0.03 * float(map_area), 1.0), 2.5)
            if mode in ("RENDEZVOUS", "CLOSURE_RDV"):
                r_rdv *= 1.5

        # Behavior-conditioned & physical hazard avoidance shaping (privileged RL training only)
        beh = str(fast_behavior or "BALANCED_SWEEP").strip().upper()
        z_gain = float(np.clip(float(zone_priority_gain), -1.0, 1.0))
        e_bonus = float(np.clip(float(exit_degree_bonus), 0.0, 1.0))
        closure_vf = 0.0
        if beh == "BACKBONE_FAST":
            stride_bonus = (
                0.15 * max(0.0, 1.0 - d_t / 60.0)
                if (is_aligned and float(step_dist) >= 30.0)
                else 0.0
            )
            r_behavior = 0.35 * z_gain + 0.25 * e_bonus + stride_bonus
        elif beh == "THOROUGH_CLOSURE":
            closure_fr = 0.30 * min(float(max(0, newly_observed_frontiers)), 15.0) / 15.0
            if prev_valid_fr is not None and next_valid_fr is not None:
                vf_drop = max(0, int(prev_valid_fr) - int(next_valid_fr))
                if vf_drop > 0:
                    closure_vf = 0.35 * min(1.0, float(vf_drop) / 8.0)
                    if int(prev_valid_fr) <= 24:
                        closure_vf += 0.25 * (float(vf_drop) / float(max(1, int(prev_valid_fr))))
            closure_sync = 0.25 if (delta_m_synced_cells > 0 and mode == "CLOSURE_RDV") else 0.0
            r_behavior = closure_fr + closure_vf + 0.20 * z_gain + closure_sync
        else:
            r_behavior = 0.15 * z_gain + 0.10 * e_bonus

        r_hazard = -0.60 if entered_heavy_hazard else 0.0

        if done:
            if host_explored_rate is not None:
                r_team = self.compute_terminal_closure_bonus(
                    decentralized_done=True,
                    host_explored_rate=float(host_explored_rate),
                    done_explored_thresh=float(done_explored_thresh),
                    team_completion_bonus=float(self.config.team_completion_bonus),
                )
            else:
                r_team = float(self.config.team_completion_bonus)
        else:
            r_team = 0.0
        dist_pen = float(self.config.lambda_dist) * float(step_dist)

        total_r = (
            float(self.config.lambda_explore) * r_explore
            + float(self.config.lambda_dev) * r_dev
            + float(self.config.lambda_rdv) * r_rdv
            + r_behavior
            + r_hazard
            - dist_pen
            + r_team
        )

        info = {
            "r_explore": float(r_explore),
            "r_dev": float(r_dev),
            "d_t": float(d_t),
            "r_rdv": float(r_rdv),
            "r_behavior": float(r_behavior),
            "r_closure_vf": float(closure_vf),
            "r_hazard": float(r_hazard),
            "dist_pen": float(dist_pen),
            "r_team": float(r_team),
            "w_star_x": float(w_star[0]),
            "w_star_y": float(w_star[1]),
            "g_head_x": float(g_head[0]),
            "g_head_y": float(g_head[1]),
        }
        return float(total_r), info

    # ------------------------------------------------------------------
    # Lipschitz Geodesic Degeneration Detection & Portal Insertion
    # ------------------------------------------------------------------

    def check_and_insert_lipschitz_portal(
        self,
        robot_pos: Sequence[float],
        macro_path: Optional[Sequence[Sequence[float]]],
        robot_belief: Optional[np.ndarray],
        local_graph: Optional[Graph] = None,
        node_coords: Optional[np.ndarray] = None,
        ground_truth: Optional[np.ndarray] = None,
        rho_thresh: Optional[float] = None,
        min_sep_px: Optional[float] = None,
    ) -> Tuple[bool, float, Optional[Tuple[float, float]], List[Tuple[float, float]]]:
        """Detect rho = d_geo / d_euc > 1.8 and prepend LOS bottleneck portal v_p to P_g.

        Returns (triggered, rho, portal_pt, updated_macro_path).
        """
        if not macro_path:
            return False, 1.0, None, []

        pg = [(float(p[0]), float(p[1])) for p in macro_path]
        pos_xy = (float(robot_pos[0]), float(robot_pos[1]))
        # Strip any self-pose anchor at pg[0] so Lipschitz checks target_next ahead of robot_pos.
        pg_eff = pg[1:] if (len(pg) >= 2 and math.hypot(pg[0][0] - pos_xy[0], pg[0][1] - pos_xy[1]) < 10.0) else pg
        target_next = pg_eff[0]

        d_euc = math.hypot(target_next[0] - pos_xy[0], target_next[1] - pos_xy[1])
        if d_euc < 10.0:
            return False, 1.0, None, pg

        thresh = float(self.config.lipschitz_rho_thresh if rho_thresh is None else rho_thresh)
        sep_px = float(self.config.portal_min_sep_px if min_sep_px is None else min_sep_px)

        # Compute geodesic A* path from robot_pos to target_next
        geo_path: Optional[List[Tuple[float, float]]] = None

        # Prefer belief-only free grid first for accurate wall-contouring geometry
        if robot_belief is not None:
            belief_free = robot_belief == 255
            h, w = robot_belief.shape[:2]
            tx = int(np.clip(round(target_next[0]), 0, w - 1))
            ty = int(np.clip(round(target_next[1]), 0, h - 1))
            if robot_belief[ty, tx] == 255:
                geo_path = _grid_astar_path(pos_xy, target_next, belief_free, stride=4)

        if geo_path is None and local_graph is not None and node_coords is not None and len(node_coords) > 0:
            coords_f = np.asarray(node_coords, dtype=np.float64).reshape(-1, 2)
            s_idx = int(np.argmin(np.linalg.norm(coords_f - np.asarray(pos_xy), axis=1)))
            e_idx = int(np.argmin(np.linalg.norm(coords_f - np.asarray(target_next), axis=1)))
            s_node = (int(coords_f[s_idx, 0]), int(coords_f[s_idx, 1]))
            e_node = (int(coords_f[e_idx, 0]), int(coords_f[e_idx, 1]))
            if (
                math.hypot(e_node[0] - target_next[0], e_node[1] - target_next[1]) <= 60.0
                and s_node in local_graph.edges
                and e_node in local_graph.edges
            ):
                route, _, _, _ = a_star(s_node, e_node, local_graph)
                if route and len(route) >= 2:
                    geo_path = [(float(p[0]), float(p[1])) for p in route]

        if geo_path is None and ground_truth is not None:
            geo_path = _grid_astar_path(pos_xy, target_next, ground_truth > 150, stride=4)

        if not geo_path or len(geo_path) < 2:
            return False, 1.0, None, pg

        d_geo = _path_length(geo_path)
        rho = float(d_geo / max(d_euc, 1e-6))
        if rho <= thresh:
            return False, rho, None, pg

        # Select first line-of-sight corner/bottleneck vertex v_p along geo_path
        check_map = robot_belief if robot_belief is not None else (
            np.where(ground_truth > 150, 255, 1).astype(np.uint8) if ground_truth is not None else None
        )

        v_p: Optional[Tuple[float, float]] = None
        if check_map is not None:
            last_los_pt: Optional[Tuple[float, float]] = None
            for pt in geo_path[1:]:
                if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) < 6.0:
                    continue
                if not _check_collision_belief(pos_xy, pt, check_map):
                    last_los_pt = pt
                else:
                    if last_los_pt is not None:
                        v_p = last_los_pt
                        break
            if v_p is None:
                v_p = last_los_pt if last_los_pt is not None else geo_path[1]
        else:
            # Angle-turn fallback if no occupancy map passed
            v_p = geo_path[min(1, len(geo_path) - 1)]

        if v_p is None:
            return False, rho, None, pg

        if math.hypot(v_p[0] - pg_eff[0][0], v_p[1] - pg_eff[0][1]) <= sep_px:
            return False, rho, None, pg

        updated_pg = [v_p] + pg_eff
        return True, rho, v_p, updated_pg
