"""Decentralized cross-scale graph generator with 8/11-dim Fast-Slow node features (R2/ProcTHOR).

Extends native IR2 `Graph_generator` while strictly enforcing:
1. `sys.modules.setdefault('TRAINING', False)` before importing root IR2 modules.
2. Strictly decentralized per-robot operation (never accesses `ground_truth` or
   `agents_merged_belief`, and masks all semantic/shield/hazard reads by `robot_belief != 127`).
3. 8-dim legacy or 11-dim semantic/behavior-modulated node feature vector:
   h_j = [dx, dy, visited, u, b_eff, e, s_gated, I_RDV, zone_priority, fast_behavior, rf_risk].
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Must be set before importing root graph_generator / node / graph
sys.modules.setdefault("TRAINING", False)

from graph import Graph, a_star  # noqa: E402
from graph_generator import Graph_generator  # noqa: E402
from node import Node  # noqa: E402

from config.fs_config import (  # noqa: E402
    CUR_AGENT_KNN_RAD,
    DELTA_M_MIN_RATIO,
    GLOBAL_GRAPH_KNN_RAD,
    GLOBAL_GRAPH_UNIQUE_RAD,
    K_SIZE,
    NODE_COORDS_SCALING_FACTOR,
    NODE_INPUT_DIM,
    NODE_UTILITY_SCALING_FACTOR,
    OTHER_AGENT_KNN_RAD,
    RENDEZVOUS_OWN_POSE_NO_UTIL_RAD,
    SEMANTIC_NODE_INPUT_DIM,
    SENSOR_RANGE,
    UTILITY_CALC_RANGE,
)
from maps.procthor_adapter import (  # noqa: E402
    HAZARD_HEAVY_ONLY,
    ROOM_ID_TO_NAME,
    canonicalize_room_type,
)

FAST_BEHAVIOR_FLAGS: Dict[str, float] = {
    "BACKBONE_FAST": 1.0,
    "BALANCED_SWEEP": 0.0,
    "THOROUGH_CLOSURE": -1.0,
}

# Constants matching native IR2 parameter.py / test_parameter.py
NUM_DENSE_COORDS_WIDTH: int = 50
NUM_DENSE_COORDS_HEIGHT: int = 50
GLOBAL_GRAPH_OFFSHOOT_UNIQUE_RAD: float = 40.0
GLOBAL_GRAPH_OFFSHOOT_FRONTIER_NODES: int = 6
GLOBAL_GRAPH_OFFSHOOT_MAX_RAD: float = 80.0
RENDEZVOUS_ASTAR_DENSIFY_PATH_RAD: float = 30.0
RENDEZVOUS_ASTAR_MAP_DELTA_INFLATION_RAD: float = 50.0


def _check_collision_belief(
    start: Sequence[float],
    end: Sequence[float],
    robot_belief: np.ndarray,
    return_reason: bool = False,
) -> Any:
    """Bresenham LOS check against obstacle (1) and unknown (127) in robot_belief."""
    h, w = robot_belief.shape[:2]
    x0 = int(round(float(start[0])))
    y0 = int(round(float(start[1])))
    x1 = int(round(float(end[0])))
    y1 = int(round(float(end[1])))
    if not (0 <= x0 < w and 0 <= y0 < h and 0 <= x1 < w and 0 <= y1 < h):
        return (True, "oob") if return_reason else True

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    while 0 <= x < w and 0 <= y < h:
        val = int(robot_belief[y, x])
        if x == x1 and y == y1:
            blocked = val != 255
            if return_reason:
                return blocked, ("wall" if val == 1 else ("unk" if val == 127 else "ok"))
            return blocked
        if val == 1 or val == 127:
            if return_reason:
                return True, ("wall" if val == 1 else "unk")
            return True
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return (True, "oob") if return_reason else True


def _to_coord_tuple(pt: Sequence[float]) -> Tuple[int, int]:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


def _segment_heavy_only_info(
    start: Sequence[float],
    end: Sequence[float],
    local_hazard_grid: np.ndarray,
    robot_belief: Optional[np.ndarray] = None,
) -> Tuple[bool, int, bool]:
    """Sample Bresenham segment between start and end for scanned HAZARD_HEAVY_ONLY cells.

    Returns (hits_heavy_only, heavy_pixel_count, dest_is_heavy_only).
    """
    h, w = local_hazard_grid.shape[:2]
    x0 = int(round(float(start[0])))
    y0 = int(round(float(start[1])))
    x1 = int(round(float(end[0])))
    y1 = int(round(float(end[1])))
    if not (0 <= x0 < w and 0 <= y0 < h and 0 <= x1 < w and 0 <= y1 < h):
        return (False, 0, False)

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    heavy_count = 0
    dest_is_heavy = False
    while 0 <= x < w and 0 <= y < h:
        scanned = True if robot_belief is None else (int(robot_belief[y, x]) != 127)
        if scanned and int(local_hazard_grid[y, x]) == HAZARD_HEAVY_ONLY:
            heavy_count += 1
            if x == x1 and y == y1:
                dest_is_heavy = True
        if x == x1 and y == y1:
            break
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return (heavy_count > 0, heavy_count, dest_is_heavy)


class FSGraphGenerator(Graph_generator):
    """Per-robot decentralized local/global graph generator & 8/11-dim feature builder."""

    def __init__(
        self,
        robot_id: int,
        map_size: Tuple[int, int],
        k_size: int = K_SIZE,
        sensor_range: float = SENSOR_RANGE,
        file_path: str = "",
        node_padding_size: int = 400,
        plot: bool = False,
        node_input_dim: Optional[int] = None,
    ) -> None:
        super().__init__(
            robot_id=robot_id,
            map_size=map_size,
            k_size=k_size,
            sensor_range=sensor_range,
            file_path=file_path,
            plot=plot,
        )
        self.node_padding_size = int(node_padding_size)
        if node_input_dim is not None and int(node_input_dim) not in (8, SEMANTIC_NODE_INPUT_DIM):
            raise ValueError(
                f"Unsupported node_input_dim={node_input_dim}; expected 8 or {SEMANTIC_NODE_INPUT_DIM}"
            )
        self.node_input_dim: Optional[int] = int(node_input_dim) if node_input_dim is not None else None
        self.visited_nodes_set: Set[Tuple[int, int]] = set()
        self.prev_frontiers: np.ndarray = np.zeros((0, 2), dtype=np.int32)
        self.last_b_field: np.ndarray = np.zeros(0, dtype=np.float32)
        self.last_s_field: np.ndarray = np.zeros(0, dtype=np.float32)
        self.last_e_field: np.ndarray = np.zeros(0, dtype=np.float32)

        # Forward cursor tracking for macro guidance path P_g
        self._last_macro_signature: Optional[Tuple[Tuple[int, int], ...]] = None
        self._macro_cursor_idx: int = 0

        # Monotonic LOS cache (robot_belief only transitions 127 -> {1, 255})
        self._los_free_cache: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        self._los_wall_cache: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
        self._last_global_sig: Optional[Tuple[Tuple[int, int], ...]] = None

    def _is_blocked_cached(
        self,
        a: Tuple[int, int],
        b: Tuple[int, int],
        robot_belief: np.ndarray,
    ) -> bool:
        key = (a, b) if a <= b else (b, a)
        if key in self._los_free_cache:
            return False
        if key in self._los_wall_cache:
            return True
        blocked, reason = _check_collision_belief(a, b, robot_belief, return_reason=True)
        if not blocked:
            self._los_free_cache.add(key)
        elif reason == "wall":
            self._los_wall_cache.add(key)
        return bool(blocked)

    def generate_uniform_points(self) -> np.ndarray:
        """Generate uniform grid points across map dimensions (>= 10px spacing)."""
        nx_pts = min(NUM_DENSE_COORDS_WIDTH, max(16, int(round(self.map_x / 10.0))))
        ny_pts = min(NUM_DENSE_COORDS_HEIGHT, max(16, int(round(self.map_y / 10.0))))
        x = np.linspace(0, self.map_x - 1, nx_pts).round().astype(int)
        y = np.linspace(0, self.map_y - 1, ny_pts).round().astype(int)
        t1, t2 = np.meshgrid(x, y)
        return np.vstack([t1.T.ravel(), t2.T.ravel()]).T

    def mark_visited(self, position: Sequence[float]) -> None:
        """Record visited trajectory position and mark nearby graph node visited."""
        pt = _to_coord_tuple(position)
        self.route_node.append(np.array(pt, dtype=np.int64))
        self.visited_nodes_set.add(pt)
        if self.node_coords is not None and len(self.node_coords) > 0:
            idx = self.find_closest_index_from_coords(self.node_coords, np.asarray(pt, dtype=float))
            closest = self.node_coords[idx]
            if float(np.linalg.norm(closest - np.asarray(pt, dtype=float))) <= 25.0:
                self.visited_nodes_set.add(_to_coord_tuple(closest))
                if idx < len(self.nodes_list):
                    self.nodes_list[idx].set_visited()

    def _ensure_bidirectional(self, graph: Graph) -> None:
        for node in list(graph.nodes):
            edges = graph.edges.get(tuple(node), {})
            for edge in list(edges.values()):
                graph.add_edge(edge.to_node, node, edge.length)

    def _rebuild_graph_edges(
        self,
        node_coords: np.ndarray,
        robot_belief: np.ndarray,
        target_graph: Graph,
        max_edge_len: Optional[float] = None,
        global_graph: Optional[Graph] = None,
    ) -> None:
        """Clean, fast KDTree-based collision-free graph edge builder.

        Matches native IR2 express connectivity by adding long-range global_graph
        highway edges (CUR_AGENT_KNN_RAD < dist <= GLOBAL_GRAPH_KNN_RAD) first,
        then filling remaining slots up to k_size with nearest collision-free
        local/global neighbors.
        """
        target_graph.nodes = set()
        target_graph.edges = dict()
        n = len(node_coords)
        if n == 0:
            return
        coords_tuples = [tuple(int(v) for v in c) for c in node_coords]
        coord_to_idx: Dict[Tuple[int, int], int] = {}
        for idx, ct in enumerate(coords_tuples):
            target_graph.add_node(ct)
            target_graph.edges[ct] = {}
            coord_to_idx[ct] = idx

        if n == 1:
            return

        coords_f = node_coords.astype(np.float64)
        tree = KDTree(coords_f)
        k_query = min(n, max(self.k_size * 2, 48))

        # Pre-index global_graph nodes present in node_coords for fast express highway lookup
        g_present_tuples: List[Tuple[int, int]] = []
        g_tree: Optional[KDTree] = None
        if global_graph is not None and len(global_graph.nodes) > 0:
            for gn in global_graph.nodes:
                gt = (int(gn[0]), int(gn[1]))
                if gt in coord_to_idx:
                    g_present_tuples.append(gt)
            if g_present_tuples:
                g_tree = KDTree(np.asarray(g_present_tuples, dtype=np.float64))

        max_highway = min(4, max(2, self.k_size // 6))
        eff_max_len = GLOBAL_GRAPH_KNN_RAD if max_edge_len is None else float(max_edge_len)
        # Keep local action-graph highway hops <= 115px (< 1.5 * SENSOR_RANGE) so robots
        # traverse corridors rapidly without skipping sensor coverage or jumping across
        # distant side-corridor walls; sparse global_graph keeps full GLOBAL_GRAPH_KNN_RAD.
        hw_max_len = min(eff_max_len, 115.0) if global_graph is not None else eff_max_len
        reserve_hw = max_highway if (g_tree is not None and hw_max_len > CUR_AGENT_KNN_RAD) else 0

        for i, p in enumerate(coords_f):
            ct = coords_tuples[i]
            added: Set[Tuple[int, int]] = set()

            # 1. Preserve direct global_graph connectivity edges if ct is a global node (capped)
            if global_graph is not None and ct in global_graph.edges:
                g_edges = sorted(
                    global_graph.edges[ct].values(),
                    key=lambda e: float(e.length),
                )
                g_added = 0
                for e in g_edges:
                    if g_added >= max_highway or len(added) >= self.k_size:
                        break
                    nb = tuple(int(v) for v in e.to_node)
                    if nb == ct or nb in added or nb not in target_graph.edges:
                        continue
                    dist = float(math.hypot(p[0] - nb[0], p[1] - nb[1]))
                    if dist > hw_max_len:
                        continue
                    if not self._is_blocked_cached(ct, nb, robot_belief):
                        target_graph.add_edge(ct, nb, dist)
                        target_graph.add_edge(nb, ct, dist)
                        added.add(nb)
                        g_added += 1

            # 2. Fill nearest collision-free local neighbors first so dense grids never lose
            #    local reach around T-junctions; reserve up to `reserve_hw` slots for express
            #    corridor highways only when local reach already exceeds 35px.
            _, indices = tree.query(p, k=k_query)
            if np.isscalar(indices):
                indices = [int(indices)]
            local_cap = max(1, self.k_size - reserve_hw)
            max_local_d = 0.0
            overflow_local: List[Tuple[float, Tuple[int, int]]] = []
            for idx in indices:
                nb = coords_tuples[int(idx)]
                if nb == ct or nb in added:
                    continue
                dist = float(math.hypot(p[0] - nb[0], p[1] - nb[1]))
                lim = eff_max_len if len(added) == 0 else hw_max_len
                if dist > lim:
                    continue
                if len(added) < local_cap:
                    if not self._is_blocked_cached(ct, nb, robot_belief):
                        target_graph.add_edge(ct, nb, dist)
                        target_graph.add_edge(nb, ct, dist)
                        added.add(nb)
                        if dist > max_local_d:
                            max_local_d = dist
                elif len(overflow_local) < reserve_hw * 2:
                    overflow_local.append((dist, nb))
                else:
                    break

            # 3. Use remaining slots for express highway edges (80..115px) on sparse/large maps,
            #    or top up with local neighbors on dense small maps (max_local_d < 35px).
            if reserve_hw > 0 and max_local_d >= 35.0 and len(added) < self.k_size:
                cand_g = g_tree.query_ball_point(p, r=hw_max_len)
                long_cands: List[Tuple[float, Tuple[int, int]]] = []
                for gi in cand_g:
                    nb = g_present_tuples[int(gi)]
                    if nb == ct or nb in added:
                        continue
                    dist = float(math.hypot(p[0] - nb[0], p[1] - nb[1]))
                    if CUR_AGENT_KNN_RAD < dist <= hw_max_len:
                        long_cands.append((dist, nb))
                if long_cands:
                    long_cands.sort(key=lambda x: x[0])
                    for dist, nb in long_cands:
                        if len(added) >= self.k_size:
                            break
                        if not self._is_blocked_cached(ct, nb, robot_belief):
                            target_graph.add_edge(ct, nb, dist)
                            target_graph.add_edge(nb, ct, dist)
                            added.add(nb)

            for dist, nb in overflow_local:
                if len(added) >= self.k_size:
                    break
                if nb in added:
                    continue
                if not self._is_blocked_cached(ct, nb, robot_belief):
                    target_graph.add_edge(ct, nb, dist)
                    target_graph.add_edge(nb, ct, dist)
                    added.add(nb)

    def _connect_isolated_node(
        self,
        pt: Tuple[int, int],
        node_coords: np.ndarray,
        robot_belief: np.ndarray,
        target_graph: Graph,
        max_rad: float = 160.0,
    ) -> None:
        if len(node_coords) <= 1:
            return
        dists = np.linalg.norm(node_coords.astype(float) - np.asarray(pt, dtype=float), axis=1)
        order = np.argsort(dists)
        count = 0
        for idx in order:
            nb = tuple(int(v) for v in node_coords[idx])
            if nb == pt:
                continue
            d = float(dists[idx])
            if d > max_rad and count > 0:
                break
            if not _check_collision_belief(pt, nb, robot_belief):
                target_graph.add_edge(pt, nb, d)
                target_graph.add_edge(nb, pt, d)
                count += 1
                if count >= 4:
                    break

    def initialize_graph(
        self,
        own_pos: Sequence[float],
        robot_belief: np.ndarray,
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray]:
        """Initialize robot i's local and global graph from robot_belief."""
        self.visited_nodes_set.clear()
        self._los_free_cache.clear()
        self._los_wall_cache.clear()
        self._last_global_sig = None
        self.nodes_list = []
        self.global_graph = Graph()
        self.global_graph_nodes = []

        own_pt = _to_coord_tuple(own_pos)
        self.route_node = [np.array(own_pt, dtype=np.int64)]
        self.visited_nodes_set.add(own_pt)

        free_pts = self.free_area(robot_belief)
        if len(free_pts) > 0:
            free_c = free_pts[:, 0] + free_pts[:, 1] * 1j
            uni_c = self.uniform_points[:, 0] + self.uniform_points[:, 1] * 1j
            _, _, cand_idx = np.intersect1d(free_c, uni_c, return_indices=True)
            uni_free = self.uniform_points[cand_idx]
        else:
            uni_free = np.zeros((0, 2), dtype=np.int64)

        if len(uni_free) > 0:
            all_coords = np.vstack([np.array([own_pt], dtype=np.int64), uni_free])
            all_coords = self.unique_coords(all_coords).reshape(-1, 2).astype(np.int64)
        else:
            all_coords = np.array([own_pt], dtype=np.int64)

        if len(all_coords) > self.node_padding_size - 1:
            dists = np.linalg.norm(all_coords.astype(float) - np.asarray(own_pt, dtype=float), axis=1)
            local_mask = dists <= CUR_AGENT_KNN_RAD
            local_pts = all_coords[local_mask]
            far_pts = all_coords[~local_mask]
            max_local_cap = (self.node_padding_size - 1) // 2
            if len(local_pts) > max_local_cap:
                keep_idx = np.linspace(0, len(local_pts) - 1, max_local_cap, dtype=int)
                local_pts = local_pts[keep_idx]
            # Sparsify far_pts at GLOBAL_GRAPH_UNIQUE_RAD so entire explored map is covered
            kept_far: List[np.ndarray] = []
            for fp in far_pts:
                if not kept_far:
                    kept_far.append(fp)
                else:
                    min_d = float(np.min(np.linalg.norm(np.asarray(kept_far, dtype=float) - fp.astype(float), axis=1)))
                    if min_d >= GLOBAL_GRAPH_UNIQUE_RAD:
                        kept_far.append(fp)
                if len(local_pts) + len(kept_far) >= self.node_padding_size - 1:
                    break
            if kept_far:
                all_coords = np.vstack([np.array([own_pt], dtype=np.int64), local_pts, np.asarray(kept_far, dtype=np.int64)])
            else:
                all_coords = np.vstack([np.array([own_pt], dtype=np.int64), local_pts])
            all_coords = self.unique_coords(all_coords).reshape(-1, 2).astype(np.int64)[: self.node_padding_size - 1]
            # Also register far points in global_graph_nodes so long-range corridors stay connected
            self.global_graph_nodes = [np.array(_to_coord_tuple(c), dtype=np.int64) for c in kept_far]
        else:
            self.global_graph_nodes = [np.array(own_pt, dtype=np.int64)]

        self.node_coords = all_coords
        if not self.global_graph_nodes:
            self.global_graph_nodes = [np.array(own_pt, dtype=np.int64)]
        self.global_graph.add_node(own_pt)
        self.global_graph.edges[own_pt] = {}

        self._rebuild_graph_edges(
            self.node_coords,
            robot_belief,
            self.graph,
            max_edge_len=GLOBAL_GRAPH_KNN_RAD,
            global_graph=self.global_graph,
        )

        self.nodes_list = []
        utils = []
        for c in self.node_coords:
            n_obj = Node(c, frontiers, robot_belief)
            if _to_coord_tuple(c) in self.visited_nodes_set:
                n_obj.set_visited()
            self.nodes_list.append(n_obj)
            utils.append(n_obj.utility)
        self.node_utility = np.asarray(utils, dtype=np.float32)

        self.guidepost = np.zeros((len(self.node_coords), 1), dtype=np.float32)
        for i, c in enumerate(self.node_coords):
            if _to_coord_tuple(c) in self.visited_nodes_set:
                self.guidepost[i, 0] = 1.0

        self.prev_frontiers = frontiers.copy() if frontiers is not None else np.zeros((0, 2), dtype=np.int32)
        return self.node_coords, self.graph.edges, self.node_utility, self.guidepost

    def update_decentralized_graph(
        self,
        own_pos: Sequence[float],
        robot_belief: np.ndarray,
        frontiers: np.ndarray,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        synced_route_nodes: Optional[Iterable[Sequence[float]]] = None,
        step: int = 0,
    ) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray]:
        """Update robot i's local + sparse global graph strictly from robot_belief."""
        own_pt = _to_coord_tuple(own_pos)
        self.mark_visited(own_pt)
        h, w = robot_belief.shape[:2]

        # 1. Update global graph nodes from own trajectory + synced teammate trajectories
        new_global_pts: List[Tuple[int, int]] = [own_pt]
        if synced_route_nodes is not None:
            for pt in synced_route_nodes:
                if pt is None:
                    continue
                ct = _to_coord_tuple(pt)
                if 0 <= ct[0] < w and 0 <= ct[1] < h and int(robot_belief[ct[1], ct[0]]) == 255:
                    new_global_pts.append(ct)

        existing_g_set = {_to_coord_tuple(c) for c in self.global_graph_nodes}
        for ct in new_global_pts:
            if ct not in existing_g_set:
                # Enforce spacing >= GLOBAL_GRAPH_UNIQUE_RAD unless it's own_pt or >50px away
                if len(existing_g_set) == 0:
                    self.global_graph_nodes.append(np.array(ct, dtype=np.int64))
                    existing_g_set.add(ct)
                else:
                    g_arr = np.asarray(self.global_graph_nodes, dtype=float)
                    min_d = float(np.min(np.linalg.norm(g_arr - np.asarray(ct, dtype=float), axis=1)))
                    if min_d >= GLOBAL_GRAPH_UNIQUE_RAD * 0.85:
                        self.global_graph_nodes.append(np.array(ct, dtype=np.int64))
                        existing_g_set.add(ct)

        # Add frontier offshoots in robot_belief around own_pos into global_graph_nodes
        if self.node_coords is not None and len(self.node_coords) > 0 and len(self.nodes_list) == len(self.node_coords):
            dists_own = np.linalg.norm(self.node_coords.astype(float) - np.asarray(own_pt, dtype=float), axis=1)
            local_cand_idx = np.where(dists_own <= GLOBAL_GRAPH_OFFSHOOT_MAX_RAD)[0]
            if len(local_cand_idx) > 0:
                ranked = sorted(
                    local_cand_idx,
                    key=lambda idx: float(self.nodes_list[int(idx)].utility),
                    reverse=True,
                )
                added_offshoots = 0
                g_arr = np.asarray(self.global_graph_nodes, dtype=float) if self.global_graph_nodes else np.zeros((0, 2))
                for idx in ranked:
                    if added_offshoots >= GLOBAL_GRAPH_OFFSHOOT_FRONTIER_NODES:
                        break
                    u_val = float(self.nodes_list[int(idx)].utility)
                    if u_val <= 0.0:
                        break
                    cand_pt = _to_coord_tuple(self.node_coords[int(idx)])
                    if cand_pt in existing_g_set:
                        continue
                    if len(g_arr) > 0:
                        min_d = float(np.min(np.linalg.norm(g_arr - np.asarray(cand_pt, dtype=float), axis=1)))
                        if min_d < GLOBAL_GRAPH_OFFSHOOT_UNIQUE_RAD:
                            continue
                    if not _check_collision_belief(own_pt, cand_pt, robot_belief):
                        self.global_graph_nodes.append(np.array(cand_pt, dtype=np.int64))
                        existing_g_set.add(cand_pt)
                        g_arr = np.asarray(self.global_graph_nodes, dtype=float)
                        added_offshoots += 1

        # Add decentralized belief-only frontier anchor offshoots for uncovered frontiers
        # (e.g. frontiers revealed via HIGH_BW teammate map merge or narrow doorway openings)
        if frontiers is not None and len(frontiers) > 0:
            fr_arr = np.asarray(frontiers, dtype=np.float64).reshape(-1, 2)
            if len(self.global_graph_nodes) > 0:
                g_tree_fr = KDTree(np.asarray(self.global_graph_nodes, dtype=np.float64))
                d_fr_to_g, _ = g_tree_fr.query(fr_arr)
                uncovered_fr = fr_arr[d_fr_to_g > UTILITY_CALC_RANGE * 0.72]
            else:
                uncovered_fr = fr_arr

            if len(uncovered_fr) > 0:
                # Bin uncovered frontiers spatially and place clearance-maximizing free anchors
                bins: Dict[Tuple[int, int], List[np.ndarray]] = {}
                cell_sz = GLOBAL_GRAPH_OFFSHOOT_UNIQUE_RAD
                for fpt in uncovered_fr:
                    bkey = (int(fpt[0] // cell_sz), int(fpt[1] // cell_sz))
                    bins.setdefault(bkey, []).append(fpt)

                g_arr = (
                    np.asarray(self.global_graph_nodes, dtype=float)
                    if self.global_graph_nodes
                    else np.zeros((0, 2))
                )
                added_fr_anchors = 0
                for pts_bin in sorted(bins.values(), key=len, reverse=True):
                    if added_fr_anchors >= 12:
                        break
                    # Pick bin member closest to bin centroid, then maximize free clearance locally
                    b_arr = np.asarray(pts_bin, dtype=np.float64)
                    b_cent = b_arr.mean(axis=0)
                    seed_pt = b_arr[int(np.argmin(np.linalg.norm(b_arr - b_cent, axis=1)))]
                    anchor = self._snap_to_clear_free_pixel(
                        int(round(seed_pt[0])), int(round(seed_pt[1])), robot_belief, search_rad=8
                    )
                    if anchor is None or anchor in existing_g_set:
                        continue
                    if len(g_arr) > 0:
                        min_d = float(np.min(np.linalg.norm(g_arr - np.asarray(anchor, dtype=float), axis=1)))
                        if min_d < GLOBAL_GRAPH_OFFSHOOT_UNIQUE_RAD * 0.75:
                            continue
                    self.global_graph_nodes.append(np.array(anchor, dtype=np.int64))
                    existing_g_set.add(anchor)
                    g_arr = np.asarray(self.global_graph_nodes, dtype=float)
                    added_fr_anchors += 1

        # Cap global graph nodes smoothly if growing large (always preserving frontier-near nodes first)
        max_global_cap = max(80, self.node_padding_size - 140)
        if len(self.global_graph_nodes) > max_global_cap:
            self._sparsify_global_nodes(robot_belief, frontiers, own_pt, max_global_cap)

        # Rebuild global_graph edges only if global_graph_nodes changed
        if len(self.global_graph_nodes) > 0:
            g_sig = tuple(_to_coord_tuple(c) for c in self.global_graph_nodes)
            if g_sig != self._last_global_sig:
                g_np = np.asarray(self.global_graph_nodes, dtype=np.int64).reshape(-1, 2)
                self._rebuild_graph_edges(
                    g_np,
                    robot_belief,
                    self.global_graph,
                    max_edge_len=GLOBAL_GRAPH_KNN_RAD,
                    global_graph=None,
                )
                self._last_global_sig = g_sig

        # 2. Sample local dense uniform nodes around own_pos (CUR_AGENT_KNN_RAD)
        #    and known free-space teammates (OTHER_AGENT_KNN_RAD)
        local_node_set: Set[Tuple[int, int]] = {own_pt}
        agent_windows: List[Tuple[Tuple[int, int], float]] = [(own_pt, CUR_AGENT_KNN_RAD)]
        if known_teammate_positions is not None:
            for pos in known_teammate_positions:
                if pos is None:
                    continue
                tp = _to_coord_tuple(pos)
                if 0 <= tp[0] < w and 0 <= tp[1] < h and int(robot_belief[tp[1], tp[0]]) == 255:
                    agent_windows.append((tp, OTHER_AGENT_KNN_RAD))
                    local_node_set.add(tp)

        uni_x = self.uniform_points[:, 0]
        uni_y = self.uniform_points[:, 1]
        own_labeled = None
        own_box = None
        own_center_lbl = 0
        for w_idx, (center_pt, rad) in enumerate(agent_windows):
            x0 = max(0, int(center_pt[0] - rad))
            x1 = min(w, int(center_pt[0] + rad) + 1)
            y0 = max(0, int(center_pt[1] - rad))
            y1 = min(h, int(center_pt[1] + rad) + 1)
            sub_belief = robot_belief[y0:y1, x0:x1]
            labeled, _ = ndimage_label(sub_belief == 255)
            cy_rel = int(np.clip(center_pt[1] - y0, 0, max(0, sub_belief.shape[0] - 1)))
            cx_rel = int(np.clip(center_pt[0] - x0, 0, max(0, sub_belief.shape[1] - 1)))
            center_lbl = int(labeled[cy_rel, cx_rel]) if labeled.size > 0 else 0
            if w_idx == 0:
                own_labeled = labeled
                own_box = (x0, y0, x1, y1)
                own_center_lbl = center_lbl
            if center_lbl == 0:
                continue

            in_box = (uni_x >= x0) & (uni_x < x1) & (uni_y >= y0) & (uni_y < y1)
            cand_pts = self.uniform_points[in_box]
            if len(cand_pts) == 0:
                continue
            d_cand = np.hypot(cand_pts[:, 0] - center_pt[0], cand_pts[:, 1] - center_pt[1])
            cand_pts = cand_pts[d_cand <= rad]
            if len(cand_pts) == 0:
                continue
            lbls = labeled[cand_pts[:, 1] - y0, cand_pts[:, 0] - x0]
            conn_pts = cand_pts[lbls == center_lbl]
            for pt in conn_pts:
                local_node_set.add((int(pt[0]), int(pt[1])))

        # Adaptive local bottleneck/doorway sampling strictly from own robot_belief:
        # If a frontier inside own_pt's connected free component has no local node within 24px
        # (e.g. a narrow doorway narrower than the 50x50 uniform grid spacing), add a clear
        # free-space bridge node so robots can traverse narrow passages cleanly.
        if (
            own_labeled is not None
            and own_box is not None
            and own_center_lbl > 0
            and frontiers is not None
            and len(frontiers) > 0
        ):
            x0, y0, x1, y1 = own_box
            fr_arr = np.asarray(frontiers, dtype=np.float64).reshape(-1, 2)
            d_own_fr = np.hypot(fr_arr[:, 0] - own_pt[0], fr_arr[:, 1] - own_pt[1])
            near_fr = fr_arr[d_own_fr <= CUR_AGENT_KNN_RAD]
            if len(near_fr) > 0:
                local_arr = np.asarray(list(local_node_set), dtype=np.float64).reshape(-1, 2)
                loc_tree = KDTree(local_arr)
                d_to_loc, _ = loc_tree.query(near_fr)
                gap_fr = near_fr[d_to_loc > 22.0]
                if len(gap_fr) > 0:
                    gap_bins: Dict[Tuple[int, int], List[np.ndarray]] = {}
                    for fp in gap_fr:
                        gap_bins.setdefault((int(fp[0] // 24.0), int(fp[1] // 24.0)), []).append(fp)
                    added_door = 0
                    for g_pts in sorted(gap_bins.values(), key=len, reverse=True):
                        if added_door >= 6:
                            break
                        gp_arr = np.asarray(g_pts, dtype=np.float64)
                        gc = gp_arr.mean(axis=0)
                        seed_p = gp_arr[int(np.argmin(np.linalg.norm(gp_arr - gc, axis=1)))]
                        bridge = self._snap_to_clear_free_pixel(
                            int(round(seed_p[0])),
                            int(round(seed_p[1])),
                            robot_belief,
                            search_rad=6,
                            labeled_comp=own_labeled,
                            comp_box=own_box,
                            target_lbl=own_center_lbl,
                        )
                        if bridge is not None and bridge not in local_node_set:
                            local_node_set.add(bridge)
                            if bridge not in existing_g_set:
                                self.global_graph_nodes.append(np.array(bridge, dtype=np.int64))
                                existing_g_set.add(bridge)
                            added_door += 1

        # Combine global + local nodes, keeping under node_padding_size - 1
        # Prioritize own_pt + local nodes + frontier-near global nodes before zero-utility far nodes
        combined_list: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()
        for pt in [own_pt] + list(local_node_set) + [_to_coord_tuple(c) for c in self.global_graph_nodes]:
            if pt not in seen:
                if 0 <= pt[0] < w and 0 <= pt[1] < h and int(robot_belief[pt[1], pt[0]]) == 255:
                    seen.add(pt)
                    combined_list.append(pt)

        max_nodes = self.node_padding_size - 1
        if len(combined_list) > max_nodes:
            local_priority = [pt for pt in combined_list if pt in local_node_set]
            global_rest = [pt for pt in combined_list if pt not in local_node_set]
            rem_slots = max(0, max_nodes - len(local_priority))
            if len(global_rest) > rem_slots:
                if frontiers is not None and len(frontiers) > 0 and rem_slots > 0:
                    f_tree = KDTree(np.asarray(frontiers, dtype=np.float64).reshape(-1, 2))
                    g_arr = np.asarray(global_rest, dtype=np.float64)
                    d_f, _ = f_tree.query(g_arr)
                    fr_near_g = [global_rest[idx] for idx in range(len(global_rest)) if float(d_f[idx]) < UTILITY_CALC_RANGE * 1.5]
                    far_zero_g = [global_rest[idx] for idx in range(len(global_rest)) if float(d_f[idx]) >= UTILITY_CALC_RANGE * 1.5]
                    if len(fr_near_g) >= rem_slots:
                        idxs = np.linspace(0, len(fr_near_g) - 1, rem_slots, dtype=int)
                        global_rest = [fr_near_g[i] for i in idxs]
                    else:
                        left_slots = rem_slots - len(fr_near_g)
                        if len(far_zero_g) > left_slots:
                            idxs = np.linspace(0, len(far_zero_g) - 1, left_slots, dtype=int) if left_slots > 0 else []
                            far_zero_g = [far_zero_g[i] for i in idxs]
                        global_rest = fr_near_g + far_zero_g
                else:
                    idxs = np.linspace(0, len(global_rest) - 1, rem_slots, dtype=int) if rem_slots > 0 else []
                    global_rest = [global_rest[i] for i in idxs]
            combined_list = (local_priority + global_rest)[:max_nodes]

        new_node_coords = np.asarray(combined_list, dtype=np.int64).reshape(-1, 2)

        # 3. Incrementally update Node utilities where frontiers changed
        old_nodes_map: Dict[Tuple[int, int], Node] = {}
        for n_obj in self.nodes_list:
            old_nodes_map[_to_coord_tuple(n_obj.coords)] = n_obj

        old_f = self.prev_frontiers if self.prev_frontiers is not None else np.zeros((0, 2), dtype=np.int32)
        cur_f = frontiers if frontiers is not None else np.zeros((0, 2), dtype=np.int32)

        if len(old_f) > 0 and len(cur_f) > 0:
            old_c = old_f[:, 0] + old_f[:, 1] * 1j
            cur_c = cur_f[:, 0] + cur_f[:, 1] * 1j
            obs_f = old_f[~np.isin(old_c, cur_c)]
            new_f = cur_f[~np.isin(cur_c, old_c)]
        elif len(old_f) > 0:
            obs_f = old_f
            new_f = np.zeros((0, 2), dtype=np.int32)
        else:
            obs_f = np.zeros((0, 2), dtype=np.int32)
            new_f = cur_f

        obs_set = {tuple(map(int, p)) for p in obs_f} if len(obs_f) > 0 else set()
        changed_pts = (
            np.vstack([obs_f, new_f])
            if (len(obs_f) > 0 and len(new_f) > 0)
            else (obs_f if len(obs_f) > 0 else new_f)
        )
        changed_tree = KDTree(changed_pts.astype(np.float64)) if len(changed_pts) > 0 else None

        new_nodes_list: List[Node] = []
        utils = np.zeros(len(new_node_coords), dtype=np.float32)
        guidepost = np.zeros((len(new_node_coords), 1), dtype=np.float32)

        for i, c in enumerate(new_node_coords):
            ct = (int(c[0]), int(c[1]))
            if ct in old_nodes_map:
                n_obj = old_nodes_map[ct]
                if changed_tree is not None and ct not in self.visited_nodes_set:
                    if (not n_obj.zero_utility_node) or len(new_f) > 0:
                        d_near, _ = changed_tree.query(c.astype(np.float64))
                        if float(d_near) < UTILITY_CALC_RANGE:
                            if n_obj.zero_utility_node:
                                n_obj = Node(c, cur_f, robot_belief)
                            else:
                                n_obj.update_observable_frontiers(obs_set, new_f, robot_belief)
            else:
                n_obj = Node(c, cur_f, robot_belief)

            if ct in self.visited_nodes_set:
                n_obj.set_visited()
                guidepost[i, 0] = 1.0
            new_nodes_list.append(n_obj)
            utils[i] = float(n_obj.utility)

        self.node_coords = new_node_coords
        self.nodes_list = new_nodes_list
        self.node_utility = utils
        self.guidepost = guidepost
        self.prev_frontiers = cur_f.copy() if len(cur_f) > 0 else np.zeros((0, 2), dtype=np.int32)

        # 4. Rebuild collision-free local+global graph edges
        self._rebuild_graph_edges(
            self.node_coords,
            robot_belief,
            self.graph,
            max_edge_len=GLOBAL_GRAPH_KNN_RAD,
            global_graph=self.global_graph,
        )
        if own_pt in self.graph.edges and len(self.graph.edges[own_pt]) == 0 and len(self.node_coords) > 1:
            self._connect_isolated_node(own_pt, self.node_coords, robot_belief, self.graph, max_rad=240.0)

        return self.node_coords, self.graph.edges, self.node_utility, self.guidepost

    @staticmethod
    def _snap_to_clear_free_pixel(
        cx: int,
        cy: int,
        robot_belief: np.ndarray,
        search_rad: int = 8,
        labeled_comp: Optional[np.ndarray] = None,
        comp_box: Optional[Tuple[int, int, int, int]] = None,
        target_lbl: int = 0,
    ) -> Optional[Tuple[int, int]]:
        """Find a free (255) pixel near (cx, cy) maximizing local clearance from walls (1)."""
        h, w = robot_belief.shape[:2]
        x_lo = max(1, cx - search_rad)
        x_hi = min(w - 1, cx + search_rad + 1)
        y_lo = max(1, cy - search_rad)
        y_hi = min(h - 1, cy + search_rad + 1)
        if x_lo >= x_hi or y_lo >= y_hi:
            return None

        sub = robot_belief[y_lo:y_hi, x_lo:x_hi]
        free_mask = sub == 255
        if labeled_comp is not None and comp_box is not None and target_lbl > 0:
            bx0, by0, bx1, by1 = comp_box
            iy0 = max(y_lo, by0)
            iy1 = min(y_hi, by1)
            ix0 = max(x_lo, bx0)
            ix1 = min(x_hi, bx1)
            if iy0 >= iy1 or ix0 >= ix1:
                return None
            comp_ok = np.zeros_like(free_mask)
            comp_ok[iy0 - y_lo : iy1 - y_lo, ix0 - x_lo : ix1 - x_lo] = (
                labeled_comp[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] == target_lbl
            )
            free_mask = free_mask & comp_ok

        fys, fxs = np.nonzero(free_mask)
        if len(fxs) == 0:
            return None

        # Score candidate free pixels by 3x3/5x5 free neighborhood count minus distance to (cx, cy)
        best_pt: Optional[Tuple[int, int]] = None
        best_score = -1e9
        for ry, rx in zip(fys, fxs):
            wx, wy = x_lo + int(rx), y_lo + int(ry)
            patch = robot_belief[max(0, wy - 2) : min(h, wy + 3), max(0, wx - 2) : min(w, wx + 3)]
            n_wall = int(np.count_nonzero(patch == 1))
            n_free = int(np.count_nonzero(patch == 255))
            d_c = math.hypot(wx - cx, wy - cy)
            score = float(n_free) - 3.0 * float(n_wall) - 0.35 * d_c
            if score > best_score:
                best_score = score
                best_pt = (wx, wy)
        return best_pt

    def _sparsify_global_nodes(
        self,
        robot_belief: np.ndarray,
        frontiers: np.ndarray,
        own_pt: Tuple[int, int],
        max_cap: int,
    ) -> None:
        """Merge dense zero-utility global nodes while strictly prioritizing frontier & own nodes."""
        if len(self.global_graph_nodes) <= max_cap:
            return
        frontier_tree = (
            KDTree(np.asarray(frontiers, dtype=np.float64).reshape(-1, 2))
            if frontiers is not None and len(frontiers) > 0
            else None
        )

        # Partition so frontier-near nodes are ALWAYS kept first before interior zero-utility nodes
        frontier_near_nodes: List[Tuple[int, int]] = []
        interior_nodes: List[Tuple[int, int]] = []
        for c in self.global_graph_nodes:
            ct = _to_coord_tuple(c)
            if ct == own_pt:
                continue
            if frontier_tree is not None:
                d_f, _ = frontier_tree.query(np.asarray(ct, dtype=float))
                if float(d_f) < UTILITY_CALC_RANGE * 1.5:
                    frontier_near_nodes.append(ct)
                    continue
            interior_nodes.append(ct)

        kept: List[np.ndarray] = [np.array(own_pt, dtype=np.int64)]
        kept_arr = np.asarray(kept, dtype=float)

        # Pass 1: keep frontier-near global nodes first (spacing GLOBAL_GRAPH_UNIQUE_RAD)
        for ct in frontier_near_nodes:
            if len(kept) >= max_cap:
                break
            d_k = float(np.min(np.linalg.norm(kept_arr - np.asarray(ct, dtype=float), axis=1)))
            if d_k >= GLOBAL_GRAPH_UNIQUE_RAD * 0.85:
                kept.append(np.array(ct, dtype=np.int64))
                kept_arr = np.asarray(kept, dtype=float)

        # Pass 2: fill remaining backbone slots with well-spaced interior nodes
        for ct in interior_nodes:
            if len(kept) >= max_cap:
                break
            d_k = float(np.min(np.linalg.norm(kept_arr - np.asarray(ct, dtype=float), axis=1)))
            if d_k >= GLOBAL_GRAPH_UNIQUE_RAD * 1.6:
                kept.append(np.array(ct, dtype=np.int64))
                kept_arr = np.asarray(kept, dtype=float)

        self.global_graph_nodes = kept

    # ------------------------------------------------------------------
    # Cross-Scale Feature Fields: b_j, e_j, s_j, I_RDV -> R^8
    # ------------------------------------------------------------------

    def densify_macro_path(
        self,
        macro_path: Optional[Sequence[Sequence[float]]],
        robot_belief: Optional[np.ndarray],
        max_spacing: float = 20.0,
    ) -> List[Tuple[float, float]]:
        """Densify macro path P_g into LOS collision-free segments at <= 20 px spacing."""
        if not macro_path:
            return []

        raw_pts = [(float(p[0]), float(p[1])) for p in macro_path]
        if len(raw_pts) == 1:
            return raw_pts

        # First expand any non-LOS segment along robot i's collision-free graph if possible
        los_waypoints: List[Tuple[float, float]] = [raw_pts[0]]
        for idx in range(len(raw_pts) - 1):
            a = los_waypoints[-1]
            b = raw_pts[idx + 1]
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-3:
                continue
            if (
                robot_belief is not None
                and _check_collision_belief(a, b, robot_belief)
                and self.node_coords is not None
                and len(self.node_coords) > 0
                and len(self.graph.nodes) > 0
            ):
                start_node = tuple(
                    int(v)
                    for v in self.node_coords[
                        self.find_closest_index_from_coords(self.node_coords, np.asarray(a, dtype=float))
                    ]
                )
                end_node = tuple(
                    int(v)
                    for v in self.node_coords[
                        self.find_closest_index_from_coords(self.node_coords, np.asarray(b, dtype=float))
                    ]
                )
                if start_node in self.graph.edges and end_node in self.graph.edges:
                    route, _, _, _ = a_star(start_node, end_node, self.graph)
                    if route:
                        for rp in route:
                            rp_f = (float(rp[0]), float(rp[1]))
                            if math.hypot(rp_f[0] - los_waypoints[-1][0], rp_f[1] - los_waypoints[-1][1]) > 1e-3:
                                los_waypoints.append(rp_f)
            if math.hypot(b[0] - los_waypoints[-1][0], b[1] - los_waypoints[-1][1]) > 1e-3:
                los_waypoints.append(b)

        # Densify each segment at <= max_spacing px
        dense: List[Tuple[float, float]] = [los_waypoints[0]]
        for idx in range(len(los_waypoints) - 1):
            ax, ay = los_waypoints[idx]
            bx, by = los_waypoints[idx + 1]
            dist = math.hypot(bx - ax, by - ay)
            if dist <= 1e-3:
                continue
            n_sub = max(1, int(math.ceil(dist / max_spacing)))
            for s in range(1, n_sub + 1):
                frac = float(s) / float(n_sub)
                dense.append((ax + frac * (bx - ax), ay + frac * (by - ay)))
        return dense

    def compute_macro_guidance_field(
        self,
        own_pos: Sequence[float],
        macro_path: Optional[Sequence[Sequence[float]]],
        robot_belief: Optional[np.ndarray],
        node_coords: Optional[np.ndarray] = None,
        d_reach: float = 20.0,
        proj_radius: float = 30.0,
        reset_cursor: bool = False,
        anchor_from_first: bool = False,
    ) -> np.ndarray:
        """Compute b_j in [0, 1] via LOS densification, forward cursor, & 1.0->0.3 decay."""
        coords = self.node_coords if node_coords is None else node_coords
        if coords is None or len(coords) == 0:
            return np.zeros(0, dtype=np.float32)

        b_field = np.zeros(len(coords), dtype=np.float32)
        if not macro_path:
            self._last_macro_signature = None
            self._macro_cursor_idx = 0
            return b_field

        sig = tuple(_to_coord_tuple(p) for p in macro_path)
        if reset_cursor or sig != self._last_macro_signature:
            self._last_macro_signature = sig
            self._macro_cursor_idx = 0

        dense = self.densify_macro_path(macro_path, robot_belief, max_spacing=d_reach)
        if not dense:
            return b_field

        pos_x, pos_y = float(own_pos[0]), float(own_pos[1])

        if anchor_from_first:
            start_idx = 0
            self._macro_cursor_idx = 0
        else:
            # Find nearest waypoint from current cursor onward, then advance past < d_reach
            c0 = min(self._macro_cursor_idx, len(dense) - 1)
            dists_from_c0 = [math.hypot(dense[i][0] - pos_x, dense[i][1] - pos_y) for i in range(c0, len(dense))]
            rel_near = int(np.argmin(dists_from_c0))
            k = c0 + rel_near
            while k < len(dense) and math.hypot(dense[k][0] - pos_x, dense[k][1] - pos_y) < d_reach:
                k += 1
            # Also advance past any prefix strictly within d_reach if cursor hadn't moved
            if k == c0 and math.hypot(dense[0][0] - pos_x, dense[0][1] - pos_y) < d_reach:
                k = 1
                while k < len(dense) and math.hypot(dense[k][0] - pos_x, dense[k][1] - pos_y) < d_reach:
                    k += 1
            self._macro_cursor_idx = min(k, len(dense))
            start_idx = self._macro_cursor_idx

        rem = dense[start_idx:]
        if not rem:
            return b_field

        coords_f = coords.astype(np.float64)
        tree = KDTree(coords_f)
        l_rem = len(rem)

        for idx, wp in enumerate(rem):
            w = 1.0 - 0.7 * (float(idx) / float(max(l_rem - 1, 1)))
            wp_arr = np.array([wp[0], wp[1]], dtype=np.float64)
            cand_indices = tree.query_ball_point(wp_arr, r=proj_radius)
            for j in cand_indices:
                if robot_belief is None or not _check_collision_belief(coords_f[j], wp, robot_belief):
                    d_perp = float(np.linalg.norm(coords_f[j] - wp_arr))
                    w_eff = w * (1.0 - 0.12 * min(d_perp / max(proj_radius, 1e-6), 1.0))
                    if w_eff > b_field[j]:
                        b_field[j] = float(w_eff)

        # Enforce b_j = 0.0 at current node and strictly already-passed nodes behind cursor
        cur_idx = self.find_closest_index_from_coords(coords_f, np.array([pos_x, pos_y], dtype=float))
        b_field[cur_idx] = 0.0
        if start_idx > 0:
            fwd_vec = np.array([rem[0][0] - pos_x, rem[0][1] - pos_y], dtype=np.float64)
            past_pts = dense[:start_idx]
            for j in range(len(coords_f)):
                if j == cur_idx or b_field[j] <= 0.0:
                    continue
                rel = coords_f[j] - np.array([pos_x, pos_y], dtype=np.float64)
                if float(np.dot(rel, fwd_vec)) <= 0.0:
                    min_past_d = min(math.hypot(coords_f[j][0] - p[0], coords_f[j][1] - p[1]) for p in past_pts)
                    if min_past_d < 15.0:
                        b_field[j] = 0.0

        return b_field

    def compute_occupancy_feature(
        self,
        own_pos: Sequence[float],
        node_coords: Optional[np.ndarray] = None,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        narrowband_anchors: Optional[Sequence[Sequence[float]]] = None,
        anchor_snap_rad: float = 120.0,
    ) -> np.ndarray:
        """Compute e_j in {-1, 0, +1}: -1 self, +1 known teammate / narrowband anchor."""
        coords = self.node_coords if node_coords is None else node_coords
        if coords is None or len(coords) == 0:
            return np.zeros(0, dtype=np.float32)

        e_field = np.zeros(len(coords), dtype=np.float32)
        coords_f = coords.astype(np.float64)
        own_idx = self.find_closest_index_from_coords(coords_f, np.asarray(own_pos, dtype=np.float64))

        if known_teammate_positions is not None:
            for pos in known_teammate_positions:
                if pos is None:
                    continue
                p_arr = np.asarray(pos, dtype=np.float64)
                d_all = np.linalg.norm(coords_f - p_arr, axis=1)
                idx = int(np.argmin(d_all))
                if idx != own_idx and d_all[idx] <= anchor_snap_rad:
                    e_field[idx] = 1.0

        if narrowband_anchors is not None:
            for anc in narrowband_anchors:
                if anc is None:
                    continue
                a_arr = np.asarray(anc, dtype=np.float64)
                d_all = np.linalg.norm(coords_f - a_arr, axis=1)
                idx = int(np.argmin(d_all))
                if idx != own_idx:
                    e_field[idx] = 1.0

        e_field[own_idx] = -1.0
        return e_field

    def compute_surplus_utility_field(
        self,
        own_pos: Sequence[float],
        robot_belief: Optional[np.ndarray],
        node_coords: Optional[np.ndarray] = None,
        surplus_targets: Optional[Sequence[Dict[str, Any]]] = None,
        mode: str = "EXPLORE",
        rendezvous_target: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Compute surplus utility field s_j in [0, 1], increasing 0.1 -> 1.0 toward target.

        Strictly zero everywhere when mode is not in ("RENDEZVOUS", "CLOSURE_RDV").
        When active, triggered when delta_m >= delta_m_min (or narrowband
        unsynced_gain_lvl >= 1) or when rendezvous_target is provided.
        Zero within RENDEZVOUS_OWN_POSE_NO_UTIL_RAD (30 px) of own_pos.
        """
        coords = self.node_coords if node_coords is None else node_coords
        if coords is None or len(coords) == 0:
            return np.zeros(0, dtype=np.float32)

        s_field = np.zeros(len(coords), dtype=np.float32)
        mode_up = str(mode or "EXPLORE").strip().upper()
        if mode_up not in ("RENDEZVOUS", "CLOSURE_RDV"):
            return s_field

        coords_f = coords.astype(np.float64)
        own_arr = np.asarray(own_pos, dtype=np.float64)
        map_area = float(self.map_x * self.map_y)
        delta_m_min = map_area * DELTA_M_MIN_RATIO

        targets_to_route: List[Tuple[float, float]] = []
        if surplus_targets:
            for entry in surplus_targets:
                pos = entry.get("target_pos")
                if pos is None:
                    continue
                dm = float(entry.get("delta_m", 0.0))
                gain_lvl = int(entry.get("unsynced_gain_lvl", 0))
                if dm >= delta_m_min or gain_lvl >= 1:
                    targets_to_route.append((float(pos[0]), float(pos[1])))

        if rendezvous_target is not None:
            rt = (float(rendezvous_target[0]), float(rendezvous_target[1]))
            if not targets_to_route:
                targets_to_route.append(rt)
            elif all(math.hypot(t[0] - rt[0], t[1] - rt[1]) > 15.0 for t in targets_to_route):
                targets_to_route.insert(0, rt)

        if not targets_to_route:
            return s_field

        tree = KDTree(coords_f)
        start_node = tuple(int(v) for v in coords[self.find_closest_index_from_coords(coords_f, own_arr)])

        for dst_xy in targets_to_route:
            dst_arr = np.asarray(dst_xy, dtype=np.float64)
            end_node = tuple(int(v) for v in coords[self.find_closest_index_from_coords(coords_f, dst_arr)])

            route_pts: Optional[List[Tuple[float, float]]] = None
            if start_node in self.graph.edges and end_node in self.graph.edges and start_node != end_node:
                r, _, _, _ = a_star(start_node, end_node, self.graph)
                if r:
                    route_pts = [(float(p[0]), float(p[1])) for p in r]

            if not route_pts:
                # Fallback via global graph or direct line
                if (
                    len(self.global_graph.nodes) > 0
                    and start_node in self.global_graph.edges
                    and end_node in self.global_graph.edges
                ):
                    r, _, _, _ = a_star(start_node, end_node, self.global_graph)
                    if r:
                        route_pts = [(float(p[0]), float(p[1])) for p in r]
            if not route_pts:
                route_pts = [(float(own_arr[0]), float(own_arr[1])), (float(end_node[0]), float(end_node[1]))]

            # Densify route from self -> target at <= RENDEZVOUS_ASTAR_DENSIFY_PATH_RAD
            dense_r: List[Tuple[float, float]] = [route_pts[0]]
            for idx in range(len(route_pts) - 1):
                ax, ay = route_pts[idx]
                bx, by = route_pts[idx + 1]
                d = math.hypot(bx - ax, by - ay)
                n_ins = max(1, int(math.ceil(d / RENDEZVOUS_ASTAR_DENSIFY_PATH_RAD)))
                for step_i in range(1, n_ins + 1):
                    frac = float(step_i) / float(n_ins)
                    dense_r.append((ax + frac * (bx - ax), ay + frac * (by - ay)))

            m_len = len(dense_r)
            for m, pt in enumerate(dense_r):
                # Monotonically increasing 0.1 -> 1.0 along path toward target
                val = 0.1 + 0.9 * (float(m) / float(max(m_len - 1, 1)))
                nbr_idxs = tree.query_ball_point(
                    np.array([pt[0], pt[1]], dtype=np.float64),
                    r=RENDEZVOUS_ASTAR_MAP_DELTA_INFLATION_RAD,
                )
                for j in nbr_idxs:
                    if robot_belief is None or not _check_collision_belief(coords_f[j], pt, robot_belief):
                        if val > s_field[j]:
                            s_field[j] = float(val)

        # Suppress within RENDEZVOUS_OWN_POSE_NO_UTIL_RAD around own_pos
        own_dists = np.linalg.norm(coords_f - own_arr, axis=1)
        s_field[own_dists <= RENDEZVOUS_OWN_POSE_NO_UTIL_RAD] = 0.0
        return s_field

    def _resolve_node_input_dim(self, node_input_dim: Optional[int]) -> int:
        dim = int(
            node_input_dim
            if node_input_dim is not None
            else (self.node_input_dim if self.node_input_dim is not None else NODE_INPUT_DIM)
        )
        if dim not in (8, SEMANTIC_NODE_INPUT_DIM):
            raise ValueError(
                f"Unsupported node_input_dim={dim}; expected 8 or {SEMANTIC_NODE_INPUT_DIM}"
            )
        return dim

    @staticmethod
    def _resolve_node_cids(
        coords_f: np.ndarray,
        community_graph: Optional[Any],
        topo_manager: Optional[Any],
    ) -> Optional[np.ndarray]:
        cg = community_graph
        if cg is None and topo_manager is not None:
            cg = getattr(topo_manager, "community_graph", None)
        if cg is None:
            return None

        node_to_cid = getattr(cg, "node_to_cid", None)
        if node_to_cid is None and isinstance(cg, dict):
            node_to_cid = cg.get("node_to_cid")

        n = len(coords_f)
        out = np.full(n, -1, dtype=np.int64)
        if node_to_cid:
            keys_list = list(node_to_cid.keys())
            raw_pts = np.asarray(keys_list, dtype=np.float64).reshape(-1, 2)
            raw_cids = [int(node_to_cid[k]) for k in keys_list]
            tree = KDTree(raw_pts)
            _, nn_idxs = tree.query(coords_f)
            for j in range(n):
                ct = _to_coord_tuple(coords_f[j])
                if ct in node_to_cid:
                    out[j] = int(node_to_cid[ct])
                else:
                    out[j] = raw_cids[int(nn_idxs[j])]
            return out

        nodes_dict = getattr(cg, "nodes", None)
        if nodes_dict is None:
            nodes_dict = getattr(cg, "communities", None)
        if nodes_dict is None and isinstance(cg, dict):
            nodes_dict = cg.get("nodes")
        if nodes_dict:
            cids: List[int] = []
            cents: List[np.ndarray] = []
            for cid_k, cn in nodes_dict.items():
                c_val = cn.get("centroid") if isinstance(cn, dict) else getattr(cn, "centroid", None)
                if c_val is not None:
                    cids.append(int(cid_k))
                    cents.append(np.asarray(c_val, dtype=np.float64).reshape(2))
            if cents:
                tree = KDTree(np.asarray(cents, dtype=np.float64))
                _, nn_idxs = tree.query(coords_f)
                for j in range(n):
                    out[j] = cids[int(nn_idxs[j])]
                return out
        return None

    def _compute_semantic_columns(
        self,
        coords_f: np.ndarray,
        robot_belief: Optional[np.ndarray],
        fast_behavior: str,
        local_room_grid: Optional[np.ndarray],
        local_shield_grid: Optional[np.ndarray],
        local_hazard_grid: Optional[np.ndarray],
        zone_priority_cids: Optional[Any],
        robot_clearance: str,
        community_graph: Optional[Any],
        topo_manager: Optional[Any],
        priority_room_types: Optional[Sequence[str]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute cols 8..10: (zone_priority_j, fast_behavior_flag, rf_risk_j)."""
        n = len(coords_f)
        clearance_norm = str(robot_clearance or "heavy").strip().lower()
        if clearance_norm not in ("light", "heavy"):
            raise ValueError(
                f"robot_clearance must be 'light' or 'heavy', got {robot_clearance!r}"
            )

        beh_key = str(fast_behavior or "BALANCED_SWEEP").strip().upper()
        if beh_key not in FAST_BEHAVIOR_FLAGS:
            raise ValueError(
                f"Unknown fast_behavior {fast_behavior!r}; expected one of {tuple(FAST_BEHAVIOR_FLAGS.keys())}"
            )
        beh_col = np.full(n, FAST_BEHAVIOR_FLAGS[beh_key], dtype=np.float32)

        zone_priority = np.zeros(n, dtype=np.float32)
        rf_risk = np.zeros(n, dtype=np.float32)

        if robot_belief is not None:
            h, w = robot_belief.shape[:2]
            for gname, g in (
                ("local_room_grid", local_room_grid),
                ("local_shield_grid", local_shield_grid),
                ("local_hazard_grid", local_hazard_grid),
            ):
                if g is not None and g.shape[:2] != (h, w):
                    raise ValueError(f"{gname} shape {g.shape[:2]} != robot_belief shape {(h, w)}")

        if zone_priority_cids is not None:
            node_cids = self._resolve_node_cids(coords_f, community_graph, topo_manager)
            if isinstance(zone_priority_cids, dict):
                cid_weights: Dict[int, float] = {}
                pt_weights: Dict[Tuple[int, int], float] = {}
                for k, v in zone_priority_cids.items():
                    w_val = float(np.clip(float(v), -1.0, 1.0))
                    if isinstance(k, (tuple, list, np.ndarray)):
                        pt_weights[_to_coord_tuple(k)] = w_val
                    else:
                        cid_weights[int(k)] = w_val
                for j in range(n):
                    ct = _to_coord_tuple(coords_f[j])
                    if ct in pt_weights:
                        zone_priority[j] = np.float32(pt_weights[ct])
                    elif node_cids is not None and int(node_cids[j]) in cid_weights:
                        zone_priority[j] = np.float32(cid_weights[int(node_cids[j])])
            else:
                prio_cids: Set[int] = set()
                prio_pts: Set[Tuple[int, int]] = set()
                for item in zone_priority_cids:
                    if isinstance(item, (tuple, list, np.ndarray)):
                        prio_pts.add(_to_coord_tuple(item))
                    else:
                        prio_cids.add(int(item))
                for j in range(n):
                    ct = _to_coord_tuple(coords_f[j])
                    if ct in prio_pts or (node_cids is not None and int(node_cids[j]) in prio_cids):
                        zone_priority[j] = 1.0

        # Strictly mask all grid reads by robot_belief != 127 (zero god's-eye leak)
        if robot_belief is not None:
            h, w = robot_belief.shape[:2]
            if priority_room_types and local_room_grid is not None:
                prio_rooms = {canonicalize_room_type(r) for r in priority_room_types}
                for j in range(n):
                    nx = int(np.clip(round(float(coords_f[j, 0])), 0, w - 1))
                    ny = int(np.clip(round(float(coords_f[j, 1])), 0, h - 1))
                    if int(robot_belief[ny, nx]) != 127:
                        rname = ROOM_ID_TO_NAME.get(int(local_room_grid[ny, nx]), "WALL")
                        if rname in prio_rooms:
                            zone_priority[j] = max(zone_priority[j], np.float32(1.0))

            if clearance_norm == "light" and local_hazard_grid is not None:
                r_hz = 4
                for j in range(n):
                    nx = int(np.clip(round(float(coords_f[j, 0])), 0, w - 1))
                    ny = int(np.clip(round(float(coords_f[j, 1])), 0, h - 1))
                    y0, y1 = max(0, ny - r_hz), min(h, ny + r_hz + 1)
                    x0, x1 = max(0, nx - r_hz), min(w, nx + r_hz + 1)
                    scanned = robot_belief[y0:y1, x0:x1] != 127
                    if np.any(scanned & (local_hazard_grid[y0:y1, x0:x1] == HAZARD_HEAVY_ONLY)):
                        zone_priority[j] = -1.0

            if local_shield_grid is not None:
                r_rf = 12
                shield_f = np.asarray(local_shield_grid, dtype=np.float32)
                for j in range(n):
                    nx = int(np.clip(round(float(coords_f[j, 0])), 0, w - 1))
                    ny = int(np.clip(round(float(coords_f[j, 1])), 0, h - 1))
                    y0, y1 = max(0, ny - r_rf), min(h, ny + r_rf + 1)
                    x0, x1 = max(0, nx - r_rf), min(w, nx + r_rf + 1)
                    scanned = robot_belief[y0:y1, x0:x1] != 127
                    if np.any(scanned):
                        vals = np.maximum(
                            np.nan_to_num(
                                shield_f[y0:y1, x0:x1][scanned],
                                nan=0.0,
                                posinf=4.0,
                                neginf=0.0,
                            ),
                            0.0,
                        )
                        rf_risk[j] = np.float32(np.clip(float(np.mean(vals)) / 2.0, 0.0, 1.0))

        return zone_priority, beh_col, rf_risk

    def build_node_features(
        self,
        own_pos: Sequence[float],
        robot_belief: Optional[np.ndarray],
        macro_path: Optional[Sequence[Sequence[float]]] = None,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        narrowband_anchors: Optional[Sequence[Sequence[float]]] = None,
        surplus_targets: Optional[Sequence[Dict[str, Any]]] = None,
        mode: str = "EXPLORE",
        rendezvous_target: Optional[Sequence[float]] = None,
        reset_macro_cursor: bool = False,
        anchor_b_from_first: bool = False,
        guidance_confidence: float = 1.0,
        fast_behavior: str = "BALANCED_SWEEP",
        local_room_grid: Optional[np.ndarray] = None,
        local_shield_grid: Optional[np.ndarray] = None,
        local_hazard_grid: Optional[np.ndarray] = None,
        zone_priority_cids: Optional[Any] = None,
        robot_clearance: str = "heavy",
        community_graph: Optional[Any] = None,
        topo_manager: Optional[Any] = None,
        priority_room_types: Optional[Sequence[str]] = None,
        node_input_dim: Optional[int] = None,
    ) -> np.ndarray:
        """Construct the (N, 8) or (N, 11) node feature matrix."""
        dim = self._resolve_node_input_dim(node_input_dim)
        if self.node_coords is None or len(self.node_coords) == 0:
            return np.zeros((0, dim), dtype=np.float32)

        n = len(self.node_coords)
        coords_f = self.node_coords.astype(np.float64)
        own_x, own_y = float(own_pos[0]), float(own_pos[1])
        mode_up = str(mode or "EXPLORE").strip().upper()

        dx = ((coords_f[:, 0] - own_x) * NODE_COORDS_SCALING_FACTOR).astype(np.float32)
        dy = ((coords_f[:, 1] - own_y) * NODE_COORDS_SCALING_FACTOR).astype(np.float32)

        if self.guidepost is not None and len(self.guidepost) == n:
            visited = (self.guidepost.reshape(-1) > 0.0).astype(np.float32)
        else:
            visited = np.zeros(n, dtype=np.float32)

        if self.node_utility is not None and len(self.node_utility) == n:
            u_feat = (self.node_utility.reshape(-1) * NODE_UTILITY_SCALING_FACTOR).astype(np.float32)
        else:
            u_feat = np.zeros(n, dtype=np.float32)

        b_raw = self.compute_macro_guidance_field(
            own_pos=own_pos,
            macro_path=macro_path,
            robot_belief=robot_belief,
            node_coords=self.node_coords,
            reset_cursor=reset_macro_cursor,
            anchor_from_first=anchor_b_from_first,
        )
        gamma_eff = float(np.clip(float(guidance_confidence), 0.2, 1.0))
        b_feat = (b_raw * np.float32(gamma_eff)).astype(np.float32)

        e_feat = self.compute_occupancy_feature(
            own_pos=own_pos,
            node_coords=self.node_coords,
            known_teammate_positions=known_teammate_positions,
            narrowband_anchors=narrowband_anchors,
        )
        s_feat = self.compute_surplus_utility_field(
            own_pos=own_pos,
            robot_belief=robot_belief,
            node_coords=self.node_coords,
            surplus_targets=surplus_targets,
            mode=mode_up,
            rendezvous_target=rendezvous_target,
        )
        i_rdv = np.full(
            n,
            1.0 if mode_up in ("RENDEZVOUS", "CLOSURE_RDV") else 0.0,
            dtype=np.float32,
        )

        self.last_b_field = b_feat
        self.last_e_field = e_feat
        self.last_s_field = s_feat

        cols: List[np.ndarray] = [dx, dy, visited, u_feat, b_feat, e_feat, s_feat, i_rdv]
        if dim == SEMANTIC_NODE_INPUT_DIM:
            zone_prio, beh_col, rf_risk = self._compute_semantic_columns(
                coords_f=coords_f,
                robot_belief=robot_belief,
                fast_behavior=fast_behavior,
                local_room_grid=local_room_grid,
                local_shield_grid=local_shield_grid,
                local_hazard_grid=local_hazard_grid,
                zone_priority_cids=zone_priority_cids,
                robot_clearance=robot_clearance,
                community_graph=community_graph,
                topo_manager=topo_manager,
                priority_room_types=priority_room_types,
            )
            cols.extend([zone_prio, beh_col, rf_risk])

        feats = np.stack(cols, axis=1)
        return feats.astype(np.float32)

    def build_graph_observation_tensors(
        self,
        own_pos: Sequence[float],
        node_features: np.ndarray,
        robot_clearance: str = "heavy",
        local_hazard_grid: Optional[np.ndarray] = None,
        robot_belief: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Convert node features + graph edges to padded numpy/torch-ready arrays."""
        n = len(self.node_coords)
        pad_n = self.node_padding_size
        if n == 0 or n >= pad_n:
            raise ValueError(f"Invalid node count {n} for node_padding_size={pad_n}")

        clearance_norm = str(robot_clearance or "heavy").strip().lower()
        if clearance_norm not in ("light", "heavy"):
            raise ValueError(
                f"robot_clearance must be 'light' or 'heavy', got {robot_clearance!r}"
            )
        if local_hazard_grid is not None and robot_belief is not None:
            if local_hazard_grid.shape[:2] != robot_belief.shape[:2]:
                raise ValueError(
                    f"local_hazard_grid shape {local_hazard_grid.shape[:2]} != robot_belief shape {robot_belief.shape[:2]}"
                )

        feat_arr = np.asarray(node_features, dtype=np.float32)
        if feat_arr.ndim != 2:
            raise ValueError(f"node_features must be 2D, got shape {feat_arr.shape}")
        if len(feat_arr) > 0:
            feat_dim = int(feat_arr.shape[1])
        else:
            feat_dim = int(self.node_input_dim if self.node_input_dim is not None else NODE_INPUT_DIM)
        if len(feat_arr) < n:
            raise ValueError(f"node_features rows ({len(feat_arr)}) < node_coords count ({n})")

        coord_to_idx = {_to_coord_tuple(c): i for i, c in enumerate(self.node_coords)}
        current_idx = int(
            self.find_closest_index_from_coords(
                self.node_coords.astype(np.float64), np.asarray(own_pos, dtype=np.float64)
            )
        )

        # Pad node features to (pad_n, feat_dim)
        node_inputs = np.zeros((pad_n, feat_dim), dtype=np.float32)
        node_inputs[:n, :] = feat_arr[:n, :]

        node_padding_mask = np.ones((1, pad_n), dtype=np.int64)
        node_padding_mask[0, :n] = 0

        # Adjacency matrix bias mask: 0 = edge exists, 1 = no edge
        edge_mask = np.ones((pad_n, pad_n), dtype=np.float32)
        edge_lists: List[List[int]] = [[] for _ in range(n)]
        for i in range(n):
            ct = _to_coord_tuple(self.node_coords[i])
            nbr_indices: List[int] = []
            for e in self.graph.edges.get(ct, {}).values():
                nb_idx = coord_to_idx.get(_to_coord_tuple(e.to_node))
                if nb_idx is not None and nb_idx != i:
                    nbr_indices.append(nb_idx)
                    edge_mask[i, nb_idx] = 0.0
            edge_mask[i, i] = 0.0
            edge_lists[i] = nbr_indices

        cur_nbrs = list(edge_lists[current_idx])
        if cur_nbrs and clearance_norm == "light" and local_hazard_grid is not None:
            cur_pt = self.node_coords[current_idx]
            passable_nbrs: List[int] = []
            blocked_meta: List[Tuple[int, int, int, int, float]] = []
            for nb_idx in cur_nbrs:
                nb_pt = self.node_coords[nb_idx]
                hits_heavy, heavy_cnt, dest_heavy = _segment_heavy_only_info(
                    cur_pt, nb_pt, local_hazard_grid, robot_belief=robot_belief
                )
                if not hits_heavy:
                    passable_nbrs.append(nb_idx)
                else:
                    nb_ct = _to_coord_tuple(nb_pt)
                    is_visited = (nb_ct in self.visited_nodes_set) or (
                        self.guidepost is not None
                        and nb_idx < len(self.guidepost)
                        and float(self.guidepost[nb_idx, 0]) > 0.0
                    )
                    dist = float(
                        math.hypot(float(nb_pt[0]) - float(cur_pt[0]), float(nb_pt[1]) - float(cur_pt[1]))
                    )
                    blocked_meta.append(
                        (1 if dest_heavy else 0, heavy_cnt, 0 if is_visited else 1, nb_idx, dist)
                    )

            if passable_nbrs:
                kept_set = set(passable_nbrs[: self.k_size])
                for nb_idx in cur_nbrs:
                    if nb_idx not in kept_set:
                        edge_mask[current_idx, nb_idx] = 1.0
                cur_nbrs = passable_nbrs
            else:
                # All outgoing edges hit heavy_only: retain safest lowest-distance visited/valid edge
                best_item = min(blocked_meta, key=lambda t: (t[0], t[1], t[2], t[4], t[3]))
                best_nb = best_item[3]
                for nb_idx in cur_nbrs:
                    if nb_idx != best_nb:
                        edge_mask[current_idx, nb_idx] = 1.0
                cur_nbrs = [best_nb]

        if not cur_nbrs:
            # Isolated node fallback: allow staying at current_idx so softmax is never all-masked
            cur_nbrs = [current_idx]

        cur_nbrs = cur_nbrs[: self.k_size]
        n_valid_edges = len(cur_nbrs)

        edge_inputs = np.zeros((1, self.k_size), dtype=np.int64)
        edge_inputs[0, :n_valid_edges] = np.asarray(cur_nbrs, dtype=np.int64)

        edge_padding_mask = np.ones((1, self.k_size), dtype=np.int64)
        edge_padding_mask[0, :n_valid_edges] = 0

        return {
            "node_inputs": node_inputs,
            "edge_inputs": edge_inputs,
            "current_index": np.array([[current_idx]], dtype=np.int64),
            "node_padding_mask": node_padding_mask,
            "edge_padding_mask": edge_padding_mask,
            "edge_mask": edge_mask,
            "n_nodes": n,
            "n_valid_edges": n_valid_edges,
        }
