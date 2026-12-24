"""Decentralized topological community graph compression (R1)."""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree
from skimage.measure import block_reduce

from config.fs_config import (
    GLOBAL_GRAPH_KNN_RAD,
    GLOBAL_GRAPH_UNIQUE_RAD,
    MAX_COMMUNITIES,
    MIN_COMMUNITIES,
    PX_PER_M,
    UTILITY_CALC_RANGE,
)
from maps.procthor_adapter import (
    HAZARD_DEBRIS_SLOW,
    HAZARD_HEAVY_ONLY,
    ROOM_ID_TO_NAME,
    ROOM_TYPE_IDS,
)


CoordTuple = Tuple[int, int]


def _to_coord_tuple(pt: Any) -> Tuple[Any, Any]:
    """Convert coordinate array/sequence into a hashable Python (x, y) tuple."""
    x_raw, y_raw = pt[0], pt[1]
    if isinstance(x_raw, (int, np.integer)) and isinstance(y_raw, (int, np.integer)):
        return (int(x_raw), int(y_raw))
    x_f, y_f = float(x_raw), float(y_raw)
    if x_f.is_integer() and y_f.is_integer():
        return (int(x_f), int(y_f))
    return (x_f, y_f)


def _check_collision(start: Tuple[float, float], end: Tuple[float, float], belief: np.ndarray) -> bool:
    """Bresenham line-of-sight collision check against obstacles (1) and unknown (127)."""
    h, w = belief.shape[:2]
    x0, y0 = int(round(start[0])), int(round(start[1]))
    x1, y1 = int(round(end[0])), int(round(end[1]))
    if not (0 <= x0 < w and 0 <= y0 < h and 0 <= x1 < w and 0 <= y1 < h):
        return True

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    while 0 <= x < w and 0 <= y < h:
        val = int(belief[y, x])
        if x == x1 and y == y1:
            return False
        if val == 1 or val == 127:
            return True
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return True


_STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_STRUCT8 = np.ones((3, 3), dtype=bool)


def _has_nbr8(mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of cells having at least one 8-connected True neighbor."""
    h, w = mask.shape[:2]
    pad = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    return (
        pad[0:h, 0:w]
        | pad[0:h, 1 : w + 1]
        | pad[0:h, 2 : w + 2]
        | pad[1 : h + 1, 0:w]
        | pad[1 : h + 1, 2 : w + 2]
        | pad[2 : h + 2, 0:w]
        | pad[2 : h + 2, 1 : w + 1]
        | pad[2 : h + 2, 2 : w + 2]
    )


def _downsample_min(grid: np.ndarray, resolution: int) -> np.ndarray:
    """Downsample 2D belief map via exact min pooling over resolution x resolution blocks."""
    if resolution == 1:
        return grid
    h, w = grid.shape[:2]
    if h % resolution == 0 and w % resolution == 0:
        rows = np.minimum(grid[0:h:resolution], grid[1:h:resolution])
        for r in range(2, resolution):
            np.minimum(rows, grid[r:h:resolution], out=rows)
        out = np.minimum(rows[:, 0:w:resolution], rows[:, 1:w:resolution])
        for c in range(2, resolution):
            np.minimum(out, rows[:, c:w:resolution], out=out)
        return out
    return block_reduce(
        grid, block_size=(resolution, resolution), func=np.min, cval=127
    )


def _extract_frontiers(belief: np.ndarray) -> np.ndarray:
    """Extract frontier (x, y) pixels where free (255) borders unknown (127)."""
    if belief is None or belief.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    mask = (belief == 255) & _has_nbr8(belief == 127)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    return np.column_stack([xs, ys]).astype(np.int32)


def extract_valid_frontiers(
    robot_belief: np.ndarray,
    resolution: int = 4,
    min_cluster_cells: int = 8,
    min_unk_pocket_blocks: int = 12,
    min_wall_clearance_blocks: int = 2,
) -> Tuple[np.ndarray, int, List[int]]:
    """Calibrated zero-GT valid frontier extraction filtering corner slivers while keeping doorway pockets.

    Clusters downsampled unknown frontier cells (down == 127 adjacent to 255) and keeps
    either large frontier arcs (>= min_cluster_cells, calibrated=8 on ProcTHOR train) or
    smaller doorway/wing arcs whose 4-connected unknown pocket (>= min_unk_pocket_blocks,
    calibrated=12) maintains >= min_wall_clearance_blocks (calibrated=2) Chebyshev distance
    from known walls (down == 1). Never accesses ground truth.
    """
    if robot_belief is None or int(resolution) <= 0:
        return np.zeros((0, 2), dtype=np.int32), 0, []
    belief = np.asarray(robot_belief)
    res = int(resolution)
    if belief.ndim != 2 or belief.shape[0] < res or belief.shape[1] < res:
        return np.zeros((0, 2), dtype=np.int32), 0, []

    down = _downsample_min(belief, res)
    is_free = down == 255
    is_unk = down == 127
    if not (np.any(is_free) and np.any(is_unk)):
        return np.zeros((0, 2), dtype=np.int32), 0, []

    frontier_mask = is_unk & _has_nbr8(is_free)
    f_ys, f_xs = np.nonzero(frontier_mask)
    if len(f_xs) == 0:
        return np.zeros((0, 2), dtype=np.int32), 0, []

    labels, num_raw = ndimage.label(frontier_mask, structure=_STRUCT8)
    f_lbls = labels[f_ys, f_xs]
    raw_sizes = np.bincount(f_lbls, minlength=num_raw + 1)

    keep_flags = np.zeros(num_raw + 1, dtype=bool)
    is_wall = down == 1
    mwc = int(min_wall_clearance_blocks)
    if mwc <= 1 or not np.any(is_wall):
        eligible_unk = is_unk
    elif mwc == 2:
        # Chebyshev distance >= 2 from known walls equals no 8-connected wall neighbor.
        eligible_unk = is_unk & ~_has_nbr8(is_wall)
    else:
        wall_cheb = ndimage.distance_transform_cdt(~is_wall, metric="chessboard")
        eligible_unk = is_unk & (wall_cheb >= mwc)

    if np.any(eligible_unk):
        # Morphological closing + hole fill estimates enclosed interior space (seals <=10-block gaps
        # while excluding outer-wall pinholes/cracks that leak out to unbounded border void).
        # Zero-pad before closing so outer walls within <5 blocks of map borders never erode away.
        obs_known = is_free | is_wall
        pad_w = 5
        obs_padded = np.pad(obs_known, pad_w, mode="constant", constant_values=False)
        interior_padded = ndimage.binary_fill_holes(
            ndimage.binary_closing(obs_padded, structure=_STRUCT8, iterations=5)
        )
        interior_hull = interior_padded[pad_w:-pad_w, pad_w:-pad_w]

        unwalled_fr = frontier_mask & ~_has_nbr8(is_wall)
        uw_sizes = np.bincount(labels[unwalled_fr], minlength=num_raw + 1)

        raw_lbl, _ = ndimage.label(eligible_unk, structure=_STRUCT4)
        raw_pocket_sizes = np.bincount(raw_lbl.ravel())

        elig_int = eligible_unk & interior_hull
        has_interior = bool(np.any(elig_int))
        if has_interior:
            int_lbl, _ = ndimage.label(elig_int, structure=_STRUCT4)
            int_pocket_sizes = np.bincount(int_lbl.ravel())
        else:
            int_lbl = np.zeros_like(raw_lbl)
            int_pocket_sizes = np.zeros(1, dtype=np.int64)

        slices = ndimage.find_objects(labels)
        h_d, w_d = down.shape
        for cid in range(1, num_raw + 1):
            sz = int(raw_sizes[cid])
            if sz == 0:
                continue
            sl = slices[cid - 1]
            if sl is None:
                continue
            # Bounded 3-hop traversal inside is_unk so doorway clusters on 8-12px doorframe walls
            # (wall_cheb == 1) reach eligible interior room pockets behind the doorway.
            y0, y1 = max(0, sl[0].start - 3), min(h_d, sl[0].stop + 3)
            x0, x1 = max(0, sl[1].start - 3), min(w_d, sl[1].stop + 3)
            sub_cm = labels[y0:y1, x0:x1] == cid
            sub_unk = is_unk[y0:y1, x0:x1]
            seed = sub_cm.copy()
            for _ in range(3):
                seed = seed | (ndimage.binary_dilation(seed, structure=_STRUCT4) & sub_unk)

            # Wide fronts (>=min_cluster_cells) OR open-mouth wing doorways (>=5 blocks with >=3
            # unwalled center cells, e.g. protruding unvisited wings) qualify via raw pockets.
            if sz >= min_cluster_cells or (sz >= 5 and int(uw_sizes[cid]) >= 3):
                r_ids = np.unique(raw_lbl[y0:y1, x0:x1][seed])
                r_ids = r_ids[r_ids > 0]
                if len(r_ids) > 0 and int(raw_pocket_sizes[r_ids].sum()) >= min_unk_pocket_blocks:
                    keep_flags[cid] = True
                    continue

            if has_interior:
                i_ids = np.unique(int_lbl[y0:y1, x0:x1][seed])
                i_ids = i_ids[i_ids > 0]
                if len(i_ids) > 0 and int(int_pocket_sizes[i_ids].sum()) >= min_unk_pocket_blocks:
                    keep_flags[cid] = True

    valid_cids = [cid for cid in range(1, num_raw + 1) if keep_flags[cid]]
    if not valid_cids:
        return np.zeros((0, 2), dtype=np.int32), 0, []

    cluster_sizes = [int(raw_sizes[cid]) for cid in valid_cids]
    keep_pts = keep_flags[f_lbls]
    h, w = belief.shape[:2]
    half = res // 2
    valid_xy = np.column_stack(
        [
            np.clip(f_xs[keep_pts] * res + half, 0, w - 1),
            np.clip(f_ys[keep_pts] * res + half, 0, h - 1),
        ]
    ).astype(np.int32)
    return valid_xy, len(valid_cids), cluster_sizes


@dataclass
class CommunityNode:
    """Represents a single topological community in G_{g,i}."""

    cid: int
    centroid: np.ndarray
    member_coords: List[CoordTuple]
    area: float
    frontier_count: int
    total_utility: float
    visited_ratio: float
    is_cleared: bool
    last_updated_step: int
    dominant_room_type: str = "UNKNOWN"
    exit_degree: int = 0
    mean_rf_shield: float = 0.0
    has_heavy_only: bool = False
    has_debris: bool = False
    corridor_open_frontiers: int = 0
    known_free_m2: float = 0.0
    valid_frontier_count: int = 0

    @property
    def has_heavy_only_hazard(self) -> bool:
        """Alias for has_heavy_only matching design spec naming."""
        return bool(self.has_heavy_only)


@dataclass
class CommunityGraph:
    """Compressed decentralized topological community graph G_{g,i}."""

    nodes: Dict[int, CommunityNode] = field(default_factory=dict)
    adj: Dict[int, Dict[int, float]] = field(default_factory=dict)
    node_to_cid: Dict[CoordTuple, int] = field(default_factory=dict)


class TopoCommunityManager:
    """Maintains robot-local sparse topological community graph (10..25 nodes).

    Strictly decentralized: operates solely on robot i's own local global graph,
    node utilities, and local map belief (never accesses ground_truth).
    """

    def __init__(
        self,
        robot_id: int,
        map_shape: Optional[Tuple[int, int]] = None,
        min_communities: int = MIN_COMMUNITIES,
        max_communities: int = MAX_COMMUNITIES,
        leiden_resolution: float = 1.0,
        global_graph_knn_rad: float = GLOBAL_GRAPH_KNN_RAD,
        utility_calc_range: float = UTILITY_CALC_RANGE,
        leiden_seed: int = 42,
    ) -> None:
        if min_communities < 1 or max_communities < min_communities:
            raise ValueError(
                f"Invalid community bounds: min={min_communities}, max={max_communities}"
            )
        self.robot_id = int(robot_id)
        self.map_shape = tuple(map_shape) if map_shape is not None else None
        self.min_communities = int(min_communities)
        self.max_communities = int(max_communities)
        self.leiden_resolution = float(leiden_resolution)
        self.global_graph_knn_rad = float(global_graph_knn_rad)
        self.utility_calc_range = float(utility_calc_range)
        self.leiden_seed = int(leiden_seed)

        self.prev_communities: Dict[int, CommunityNode] = {}
        self.communities: Dict[int, CommunityNode] = {}
        self.community_graph: CommunityGraph = CommunityGraph()
        self.next_cid: int = 0

    def reset(self) -> None:
        """Reset episode-local community history."""
        self.prev_communities.clear()
        self.communities.clear()
        self.community_graph = CommunityGraph()
        self.next_cid = 0

    # ------------------------------------------------------------------
    # Graph Construction & Partitioning
    # ------------------------------------------------------------------

    def _build_raw_nx_graph(
        self,
        global_graph: Any,
        node_coords: Optional[np.ndarray],
    ) -> nx.Graph:
        """Build weighted undirected NetworkX graph G_raw from robot i's global_graph."""
        g_raw = nx.Graph()

        if global_graph is None:
            if node_coords is None or len(node_coords) == 0:
                return g_raw
            coords_arr = np.asarray(node_coords, dtype=float).reshape(-1, 2)
            nodes = [_to_coord_tuple(c) for c in coords_arr]
            for u in nodes:
                g_raw.add_node(u)
            if len(nodes) > 1:
                tree = KDTree(coords_arr)
                pairs = tree.query_pairs(r=self.global_graph_knn_rad)
                for i, j in pairs:
                    u, v = nodes[i], nodes[j]
                    if u != v:
                        dist = float(math.hypot(u[0] - v[0], u[1] - v[1]))
                        g_raw.add_edge(u, v, weight=1.0 / max(dist, 1.0), dist=dist)
            return g_raw

        if isinstance(global_graph, nx.Graph):
            for u_raw in global_graph.nodes():
                g_raw.add_node(_to_coord_tuple(u_raw))
            for u_raw, v_raw, data in global_graph.edges(data=True):
                u, v = _to_coord_tuple(u_raw), _to_coord_tuple(v_raw)
                if u == v:
                    continue
                dist = float(data.get("dist", math.hypot(u[0] - v[0], u[1] - v[1])))
                w = float(data.get("weight", 1.0 / max(dist, 1.0)))
                g_raw.add_edge(u, v, weight=w, dist=dist)
            return g_raw

        # Native IR2 Graph (.nodes, .edges) or dict-of-edges
        if hasattr(global_graph, "nodes") and hasattr(global_graph, "edges"):
            raw_nodes = global_graph.nodes
            raw_edges = global_graph.edges
        elif isinstance(global_graph, dict):
            raw_nodes = global_graph.keys()
            raw_edges = global_graph
        else:
            raise TypeError(f"Unsupported global_graph type: {type(global_graph)}")

        for u_raw in raw_nodes:
            g_raw.add_node(_to_coord_tuple(u_raw))

        for u_raw, nbr_map in raw_edges.items():
            u = _to_coord_tuple(u_raw)
            g_raw.add_node(u)
            if isinstance(nbr_map, dict):
                items = nbr_map.items()
                for v_raw, edge_obj in items:
                    v = _to_coord_tuple(v_raw)
                    if u == v:
                        continue
                    g_raw.add_node(v)
                    if hasattr(edge_obj, "length"):
                        dist = float(edge_obj.length)
                    elif isinstance(edge_obj, (int, float, np.number)):
                        dist = float(edge_obj)
                    else:
                        dist = float(math.hypot(u[0] - v[0], u[1] - v[1]))
                    g_raw.add_edge(u, v, weight=1.0 / max(dist, 1.0), dist=dist)
            else:
                for v_raw in nbr_map:
                    v = _to_coord_tuple(v_raw)
                    if u == v:
                        continue
                    g_raw.add_node(v)
                    dist = float(math.hypot(u[0] - v[0], u[1] - v[1]))
                    g_raw.add_edge(u, v, weight=1.0 / max(dist, 1.0), dist=dist)

        return g_raw

    def _run_leiden(self, g_raw: nx.Graph, resolution: float) -> List[List[CoordTuple]]:
        """Run weighted Leiden community detection on G_raw."""
        nodes = list(g_raw.nodes())
        n = len(nodes)
        if n == 0:
            return []
        if g_raw.number_of_edges() == 0:
            return [[u] for u in nodes]

        idx_map = {u: i for i, u in enumerate(nodes)}
        edges_idx = []
        weights = []
        for u, v, data in g_raw.edges(data=True):
            edges_idx.append((idx_map[u], idx_map[v]))
            weights.append(float(data.get("weight", 1.0)))

        ig_graph = ig.Graph(n=n, edges=edges_idx, directed=False)
        ig_graph.es["weight"] = weights

        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(resolution),
            seed=self.leiden_seed,
        )
        clusters: List[List[CoordTuple]] = []
        for comm in partition:
            if comm:
                clusters.append([nodes[i] for i in comm])
        return clusters

    def _adaptive_leiden(self, g_raw: nx.Graph) -> List[List[CoordTuple]]:
        """Tune Leiden resolution parameter to aim for [min_communities, max_communities]."""
        best_clusters = self._run_leiden(g_raw, self.leiden_resolution)
        k = len(best_clusters)
        if self.min_communities <= k <= self.max_communities:
            return best_clusters

        def _dist_to_band(count: int) -> int:
            if count < self.min_communities:
                return self.min_communities - count
            if count > self.max_communities:
                return count - self.max_communities
            return 0

        best_score = _dist_to_band(k)
        if k < self.min_communities:
            candidates = [1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0]
        else:
            candidates = [0.65, 0.4, 0.25, 0.15, 0.08, 0.03, 0.01]

        for gamma in candidates:
            clusters = self._run_leiden(g_raw, gamma)
            ck = len(clusters)
            score = _dist_to_band(ck)
            if score < best_score:
                best_score = score
                best_clusters = clusters
            if score == 0:
                break

        return best_clusters

    @staticmethod
    def _fiedler_bisect(g_raw: nx.Graph, cluster: List[CoordTuple]) -> Tuple[List[CoordTuple], List[CoordTuple]]:
        """Bisect a cluster using the combinatorial Laplacian Fiedler vector (2nd eigenvector)."""
        if len(cluster) < 2:
            return cluster, []
        if len(cluster) == 2:
            return [cluster[0]], [cluster[1]]

        sub = g_raw.subgraph(cluster)
        comps = list(nx.connected_components(sub))
        if len(comps) > 1:
            # Disconnected subgraph: lambda_2 == 0 -> separate largest/sorted components cleanly
            comps_sorted = sorted((list(c) for c in comps), key=len, reverse=True)
            left = comps_sorted[0]
            right = [node for comp in comps_sorted[1:] for node in comp]
            return left, right

        nodes = list(cluster)
        n = len(nodes)
        idx_map = {u: i for i, u in enumerate(nodes)}
        adj = np.zeros((n, n), dtype=np.float64)
        for u, v, data in sub.edges(data=True):
            i, j = idx_map[u], idx_map[v]
            w = float(data.get("weight", 1.0))
            adj[i, j] = w
            adj[j, i] = w
        deg = np.diag(adj.sum(axis=1))
        laplacian = deg - adj

        evals, evecs = np.linalg.eigh(laplacian)
        fiedler = evecs[:, 1]

        # Try zero-crossing first, then median, then deterministic tie-broken half split
        left = [nodes[i] for i in range(n) if fiedler[i] <= 0.0]
        right = [nodes[i] for i in range(n) if fiedler[i] > 0.0]
        if len(left) == 0 or len(right) == 0:
            med = float(np.median(fiedler))
            left = [nodes[i] for i in range(n) if fiedler[i] <= med]
            right = [nodes[i] for i in range(n) if fiedler[i] > med]
        if len(left) == 0 or len(right) == 0:
            order = sorted(range(n), key=lambda i: (float(fiedler[i]), float(nodes[i][0]), float(nodes[i][1])))
            mid = n // 2
            left = [nodes[i] for i in order[:mid]]
            right = [nodes[i] for i in order[mid:]]
        return left, right

    def _split_until_min(self, g_raw: nx.Graph, clusters: List[List[CoordTuple]]) -> List[List[CoordTuple]]:
        """Apply Fiedler splitting until at least min_communities exist (if |V_raw| >= min)."""
        clusters = [list(c) for c in clusters if len(c) > 0]
        while len(clusters) < self.min_communities:
            splittable = [idx for idx, c in enumerate(clusters) if len(c) >= 2]
            if not splittable:
                break
            # Prefer splitting largest cluster (or disconnected cluster first)
            def _split_priority(idx: int) -> Tuple[int, int]:
                c = clusters[idx]
                n_comp = nx.number_connected_components(g_raw.subgraph(c))
                return (1 if n_comp > 1 else 0, len(c))

            target_idx = max(splittable, key=_split_priority)
            left, right = self._fiedler_bisect(g_raw, clusters[target_idx])
            if not left or not right:
                break
            clusters[target_idx] = left
            clusters.append(right)
        return clusters

    def _compute_node_utilities(
        self,
        g_raw: nx.Graph,
        node_coords: Optional[np.ndarray],
        node_utility: Optional[np.ndarray],
        robot_belief: Optional[np.ndarray],
        frontiers: Optional[np.ndarray],
    ) -> Dict[CoordTuple, float]:
        """Map node utilities onto G_raw nodes without leaking across distinct G_raw nodes."""
        raw_nodes = list(g_raw.nodes())
        util_map: Dict[CoordTuple, float] = {u: 0.0 for u in raw_nodes}
        if not raw_nodes:
            return util_map

        if node_coords is not None and node_utility is not None and len(node_coords) > 0:
            coords_arr = np.asarray(node_coords, dtype=float).reshape(-1, 2)
            utils_arr = np.asarray(node_utility, dtype=float).reshape(-1)
            n_items = min(len(coords_arr), len(utils_arr))
            coords_arr = coords_arr[:n_items]
            utils_arr = utils_arr[:n_items]

            raw_arr = np.asarray(raw_nodes, dtype=float).reshape(-1, 2)
            raw_tree = KDTree(raw_arr)
            raw_set = set(raw_nodes)

            # Exact or near-exact matches first
            coord_tuples = [_to_coord_tuple(c) for c in coords_arr]
            for ct, uval in zip(coord_tuples, utils_arr):
                if ct in raw_set:
                    util_map[ct] = max(util_map[ct], float(uval))

            # Attribute non-raw dense positive-utility nodes to nearest G_raw node within 2*UNIQUE_RAD
            max_attr_rad = max(GLOBAL_GRAPH_UNIQUE_RAD * 2.0, self.utility_calc_range)
            for ct, pt, uval in zip(coord_tuples, coords_arr, utils_arr):
                if ct in raw_set or uval <= 0.0:
                    continue
                dist, idx = raw_tree.query(pt)
                if dist <= max_attr_rad:
                    target = raw_nodes[int(idx)]
                    if util_map[target] <= 0.0:
                        util_map[target] = max(util_map[target], float(uval))
            return util_map

        # Fallback: compute local frontier counts directly from robot_belief if node_utility absent
        if robot_belief is not None:
            fr = frontiers if frontiers is not None else _extract_frontiers(robot_belief)
            if len(fr) > 0:
                fr_arr = np.asarray(fr, dtype=float).reshape(-1, 2)
                fr_tree = KDTree(fr_arr)
                for u in raw_nodes:
                    idxs = fr_tree.query_ball_point(np.asarray(u, dtype=float), r=self.utility_calc_range)
                    cnt = 0
                    for fi in idxs:
                        if not _check_collision(u, tuple(fr_arr[fi]), robot_belief):
                            cnt += 1
                    util_map[u] = float(cnt)
        return util_map

    @staticmethod
    def _utility_to_frontier_count(total_utility: float, member_utils: List[float]) -> int:
        """Convert node utilities in a cluster to a clean non-negative frontier count."""
        pos = [u for u in member_utils if u > 1e-6]
        if not pos:
            return 0
        # If utilities are integer-like frontier counts (>= 1.0), sum them; else count positive nodes
        if all(u >= 0.999 for u in pos):
            return max(1, int(round(total_utility)))
        return len(pos)

    def _merge_until_max(
        self,
        g_raw: nx.Graph,
        clusters: List[List[CoordTuple]],
        util_map: Dict[CoordTuple, float],
        own_pos: Optional[np.ndarray],
    ) -> List[List[CoordTuple]]:
        """Two-pass merge: (1) zero-frontier pairs, (2) lowest-utility adjacent pairs."""
        clusters = [list(c) for c in clusters if len(c) > 0]
        if len(clusters) <= self.max_communities:
            return clusters

        # Identify which node is nearest own_pos so we prefer not merging occupied cluster unnecessarily
        occupied_node: Optional[CoordTuple] = None
        if own_pos is not None and g_raw.number_of_nodes() > 0:
            pos_arr = np.asarray(own_pos, dtype=float).reshape(2)
            raw_nodes = list(g_raw.nodes())
            raw_arr = np.asarray(raw_nodes, dtype=float)
            occupied_node = raw_nodes[int(np.argmin(np.linalg.norm(raw_arr - pos_arr, axis=1)))]

        def _stats(c: List[CoordTuple]):
            arr = np.asarray(c, dtype=float).reshape(-1, 2)
            cent = arr.mean(axis=0)
            m_utils = [util_map.get(u, 0.0) for u in c]
            tot_u = float(sum(m_utils))
            f_cnt = self._utility_to_frontier_count(tot_u, m_utils)
            occ = occupied_node in c if occupied_node is not None else False
            return cent, tot_u, f_cnt, occ

        def _adjacent_pairs(cur_clusters: List[List[CoordTuple]]) -> Set[Tuple[int, int]]:
            n_to_idx: Dict[CoordTuple, int] = {}
            for idx, c in enumerate(cur_clusters):
                for u in c:
                    n_to_idx[u] = idx
            pairs: Set[Tuple[int, int]] = set()
            for u, v in g_raw.edges():
                ia, ib = n_to_idx[u], n_to_idx[v]
                if ia != ib:
                    pairs.add((min(ia, ib), max(ia, ib)))
            return pairs

        # Pass 1: merge adjacent zero-frontier communities first
        while len(clusters) > self.max_communities:
            adj_pairs = _adjacent_pairs(clusters)
            if not adj_pairs:
                break
            stats = [_stats(c) for c in clusters]
            best_pair = None
            best_key = None
            for a, b in adj_pairs:
                ca, ua, fa, occ_a = stats[a]
                cb, ub, fb, occ_b = stats[b]
                if fa == 0 and fb == 0:
                    occ_pen = 1 if (occ_a or occ_b) else 0
                    dist = float(np.linalg.norm(ca - cb))
                    key = (occ_pen, ua + ub, dist)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            clusters[a] = clusters[a] + clusters[b]
            clusters.pop(b)

        # Pass 2: secondary merge pass (adjacent lowest frontier/utility pairs; fallback closest centroids)
        while len(clusters) > self.max_communities:
            adj_pairs = _adjacent_pairs(clusters)
            stats = [_stats(c) for c in clusters]
            candidates = list(adj_pairs)
            is_adj_flag = 0
            if not candidates:
                is_adj_flag = 1
                candidates = [(i, j) for i in range(len(clusters)) for j in range(i + 1, len(clusters))]

            best_pair = None
            best_key = None
            for a, b in candidates:
                ca, ua, fa, occ_a = stats[a]
                cb, ub, fb, occ_b = stats[b]
                occ_pen = 1 if (occ_a or occ_b) else 0
                dist = float(np.linalg.norm(ca - cb))
                key = (is_adj_flag, occ_pen, fa + fb, ua + ub, dist)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            clusters[a] = clusters[a] + clusters[b]
            clusters.pop(b)

        return clusters

    # ------------------------------------------------------------------
    # Incremental CID Persistence
    # ------------------------------------------------------------------

    def _assign_persistent_cids(self, clusters: List[List[CoordTuple]]) -> List[int]:
        """Match clusters to prev_communities via Jaccard overlap + centroid distance tie-break."""
        n_new = len(clusters)
        if n_new == 0:
            return []

        if not self.prev_communities:
            cids = []
            for _ in range(n_new):
                cids.append(self.next_cid)
                self.next_cid += 1
            return cids

        prev_cids = list(self.prev_communities.keys())
        n_prev = len(prev_cids)
        new_sets = [set(c) for c in clusters]
        new_centroids = [np.asarray(c, dtype=float).reshape(-1, 2).mean(axis=0) for c in clusters]
        prev_sets = [set(self.prev_communities[cid].member_coords) for cid in prev_cids]
        prev_centroids = [np.asarray(self.prev_communities[cid].centroid, dtype=float) for cid in prev_cids]

        invalid_cost = 1e6
        cost_matrix = np.full((n_new, n_prev), invalid_cost, dtype=np.float64)
        jaccard_matrix = np.zeros((n_new, n_prev), dtype=np.float64)

        for i in range(n_new):
            s_new = new_sets[i]
            for j in range(n_prev):
                s_prev = prev_sets[j]
                inter = len(s_new & s_prev)
                if inter > 0:
                    union = len(s_new | s_prev)
                    jacc = inter / max(union, 1)
                    cdist = float(np.linalg.norm(new_centroids[i] - prev_centroids[j]))
                    jaccard_matrix[i, j] = jacc
                    # Primary: maximize Jaccard; tie-break: minimize centroid distance within KNN rad
                    tie = min(cdist / max(self.global_graph_knn_rad, 1.0), 10.0) * 1e-4
                    cost_matrix[i, j] = -jacc + tie

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assigned: List[Optional[int]] = [None] * n_new
        for r, c in zip(row_ind, col_ind):
            if jaccard_matrix[r, c] > 0.0:
                assigned[r] = prev_cids[c]

        final_cids: List[int] = []
        for a in assigned:
            if a is not None:
                final_cids.append(a)
            else:
                final_cids.append(self.next_cid)
                self.next_cid += 1
        return final_cids

    # ------------------------------------------------------------------
    # Public Update & Alignment APIs
    # ------------------------------------------------------------------

    def update(
        self,
        global_graph: Any,
        node_coords: Optional[np.ndarray],
        node_utility: Optional[np.ndarray],
        robot_belief: Optional[np.ndarray],
        own_pos: Optional[np.ndarray],
        step: int,
        guidepost: Optional[np.ndarray] = None,
        frontiers: Optional[np.ndarray] = None,
        visited_coords: Optional[Iterable[Any]] = None,
        local_room_grid: Optional[np.ndarray] = None,
        local_shield_grid: Optional[np.ndarray] = None,
        local_hazard_grid: Optional[np.ndarray] = None,
        valid_frontiers: Optional[np.ndarray] = None,
    ) -> CommunityGraph:
        """Update robot i's topological community graph G_{g,i}."""
        g_raw = self._build_raw_nx_graph(global_graph, node_coords)
        n_raw = g_raw.number_of_nodes()
        if n_raw == 0:
            self.communities = {}
            self.community_graph = CommunityGraph()
            return self.community_graph

        util_map = self._compute_node_utilities(
            g_raw, node_coords, node_utility, robot_belief, frontiers
        )

        # Build visited node lookup
        visited_set: Set[CoordTuple] = set()
        if visited_coords is not None:
            for vc in visited_coords:
                visited_set.add(_to_coord_tuple(vc))
        elif guidepost is not None and node_coords is not None and len(node_coords) > 0:
            gp_arr = np.asarray(guidepost, dtype=float).reshape(-1)
            coords_arr = np.asarray(node_coords, dtype=float).reshape(-1, 2)
            for idx in range(min(len(gp_arr), len(coords_arr))):
                if gp_arr[idx] > 0:
                    visited_set.add(_to_coord_tuple(coords_arr[idx]))

        if n_raw < self.min_communities:
            clusters = [[u] for u in g_raw.nodes()]
        else:
            clusters = self._adaptive_leiden(g_raw)
            if len(clusters) < self.min_communities:
                clusters = self._split_until_min(g_raw, clusters)
            if len(clusters) > self.max_communities:
                clusters = self._merge_until_max(g_raw, clusters, util_map, own_pos)

        cids = self._assign_persistent_cids(clusters)

        nodes_dict: Dict[int, CommunityNode] = {}
        node_to_cid: Dict[CoordTuple, int] = {}
        rep_nodes: Dict[int, CoordTuple] = {}

        for cid, members in zip(cids, clusters):
            coords_arr = np.asarray(members, dtype=np.float64).reshape(-1, 2)
            centroid = coords_arr.mean(axis=0)
            m_utils = [util_map.get(u, 0.0) for u in members]
            total_util = float(sum(m_utils))
            frontier_count = self._utility_to_frontier_count(total_util, m_utils)

            if visited_set:
                vis_cnt = sum(1 for u in members if u in visited_set)
            elif robot_belief is not None:
                h, w = robot_belief.shape[:2]
                vis_cnt = 0
                for u in members:
                    ix = int(np.clip(round(u[0]), 0, w - 1))
                    iy = int(np.clip(round(u[1]), 0, h - 1))
                    if robot_belief[iy, ix] == 255 and util_map.get(u, 0.0) <= 1e-6:
                        vis_cnt += 1
            else:
                vis_cnt = sum(1 for u in members if util_map.get(u, 0.0) <= 1e-6)
            visited_ratio = float(vis_cnt) / float(max(len(members), 1))

            # Spatial footprint estimate
            span_w = float(coords_arr[:, 0].max() - coords_arr[:, 0].min())
            span_h = float(coords_arr[:, 1].max() - coords_arr[:, 1].min())
            area = max(
                float(len(members)) * (GLOBAL_GRAPH_UNIQUE_RAD ** 2),
                span_w * span_h,
            )

            cnode = CommunityNode(
                cid=int(cid),
                centroid=centroid,
                member_coords=list(members),
                area=float(area),
                frontier_count=int(frontier_count),
                total_utility=float(total_util),
                visited_ratio=float(visited_ratio),
                is_cleared=bool(frontier_count == 0),
                last_updated_step=int(step),
            )
            nodes_dict[int(cid)] = cnode
            for u in members:
                node_to_cid[u] = int(cid)

            # Representative node closest to centroid for geodesic edge weights
            dists = np.linalg.norm(coords_arr - centroid, axis=1)
            rep_nodes[int(cid)] = members[int(np.argmin(dists))]

        # Build community adjacency edges from G_raw boundary crossings
        adj_pairs: Set[Tuple[int, int]] = set()
        for u, v in g_raw.edges():
            ca, cb = node_to_cid[u], node_to_cid[v]
            if ca != cb:
                adj_pairs.add((min(ca, cb), max(ca, cb)))

        adj: Dict[int, Dict[int, float]] = {cid: {} for cid in nodes_dict}
        geodesic_cache: Dict[int, Dict[CoordTuple, float]] = {}
        for ca, cb in adj_pairs:
            rep_a, rep_b = rep_nodes[ca], rep_nodes[cb]
            if ca not in geodesic_cache:
                geodesic_cache[ca] = nx.single_source_dijkstra_path_length(
                    g_raw, rep_a, weight="dist"
                )
            geo_dist = geodesic_cache[ca].get(rep_b)
            if geo_dist is None:
                geo_dist = float(
                    np.linalg.norm(nodes_dict[ca].centroid - nodes_dict[cb].centroid)
                )
            adj[ca][cb] = float(geo_dist)
            adj[cb][ca] = float(geo_dist)

        self._populate_semantic_attributes(
            nodes_dict=nodes_dict,
            adj=adj,
            node_to_cid=node_to_cid,
            robot_belief=robot_belief,
            frontiers=frontiers,
            local_room_grid=local_room_grid,
            local_shield_grid=local_shield_grid,
            local_hazard_grid=local_hazard_grid,
            valid_frontiers=valid_frontiers,
        )

        cg = CommunityGraph(nodes=nodes_dict, adj=adj, node_to_cid=node_to_cid)
        self.prev_communities = nodes_dict
        self.communities = nodes_dict
        self.community_graph = cg
        return cg

    def _populate_semantic_attributes(
        self,
        nodes_dict: Dict[int, CommunityNode],
        adj: Dict[int, Dict[int, float]],
        node_to_cid: Dict[CoordTuple, int],
        robot_belief: Optional[np.ndarray],
        frontiers: Optional[np.ndarray],
        local_room_grid: Optional[np.ndarray],
        local_shield_grid: Optional[np.ndarray],
        local_hazard_grid: Optional[np.ndarray],
        valid_frontiers: Optional[np.ndarray] = None,
    ) -> None:
        """Populate decentralized semantic metadata strictly masked by robot_belief != 127."""
        for cid, cnode in nodes_dict.items():
            cnode.exit_degree = int(len(adj.get(cid, {})))

        # Never inspect local semantic/hazard/shield grids without a scanned belief mask
        if robot_belief is None or not nodes_dict or not node_to_cid:
            return

        h, w = robot_belief.shape[:2]
        for grid_name, grid in (
            ("local_room_grid", local_room_grid),
            ("local_shield_grid", local_shield_grid),
            ("local_hazard_grid", local_hazard_grid),
        ):
            if grid is not None and grid.shape[:2] != (h, w):
                raise ValueError(
                    f"{grid_name} shape {grid.shape[:2]} != robot_belief shape {(h, w)}"
                )

        scanned_mask = robot_belief != 127
        ys_s, xs_s = np.nonzero(scanned_mask)
        if len(xs_s) == 0:
            return

        max_room_assign_rad = max(50.0, float(GLOBAL_GRAPH_UNIQUE_RAD) * 1.5)
        max_fr_assign_rad = max(max_room_assign_rad, float(self.utility_calc_range))
        max_vfr_assign_rad = max(max_fr_assign_rad, 88.0)
        r_pad = int(math.ceil(max_vfr_assign_rad)) + 1

        y0 = max(0, int(ys_s.min()) - r_pad)
        y1 = min(h, int(ys_s.max()) + r_pad + 1)
        x0 = max(0, int(xs_s.min()) - r_pad)
        x1 = min(w, int(xs_s.max()) + r_pad + 1)
        sub_h, sub_w = y1 - y0, x1 - x0
        if sub_h <= 0 or sub_w <= 0:
            return

        cid_list = list(nodes_dict.keys())
        cid_to_k = {cid: idx for idx, cid in enumerate(cid_list)}
        num_k = len(cid_list)

        sub_seed_mask = np.ones((sub_h, sub_w), dtype=bool)
        sub_seed_k = np.full((sub_h, sub_w), -1, dtype=np.int32)
        any_seed = False
        for u, cid in node_to_cid.items():
            ix = int(round(u[0]))
            iy = int(round(u[1]))
            if x0 <= ix < x1 and y0 <= iy < y1 and cid in cid_to_k:
                sub_seed_mask[iy - y0, ix - x0] = False
                sub_seed_k[iy - y0, ix - x0] = cid_to_k[cid]
                any_seed = True
        if not any_seed:
            return

        dists, (ny, nx) = ndimage.distance_transform_edt(
            sub_seed_mask, return_distances=True, return_indices=True
        )
        sub_pixel_k = sub_seed_k[ny, nx]
        sub_scanned = scanned_mask[y0:y1, x0:x1]
        sub_free = robot_belief[y0:y1, x0:x1] == 255
        valid_pix = sub_scanned & (dists <= max_room_assign_rad) & (sub_pixel_k >= 0)
        pix_k = sub_pixel_k[valid_pix]

        # Known free area (m^2) strictly from scanned free cells
        free_counts = np.bincount(sub_pixel_k[valid_pix & sub_free], minlength=num_k)
        px2_per_m2 = float(PX_PER_M * PX_PER_M)
        for k, cid in enumerate(cid_list):
            nodes_dict[cid].known_free_m2 = float(free_counts[k]) / px2_per_m2

        if local_shield_grid is not None and len(pix_k) > 0:
            sh_sub = np.asarray(local_shield_grid[y0:y1, x0:x1], dtype=np.float64)
            sh_vals = np.maximum(
                np.nan_to_num(sh_sub[valid_pix], nan=0.0, posinf=0.0, neginf=0.0),
                0.0,
            )
            tot_counts = np.bincount(pix_k, minlength=num_k)
            sh_sums = np.bincount(pix_k, weights=sh_vals, minlength=num_k)
            for k, cid in enumerate(cid_list):
                nodes_dict[cid].mean_rf_shield = (
                    float(sh_sums[k] / tot_counts[k]) if tot_counts[k] > 0 else 0.0
                )

        if local_hazard_grid is not None and len(pix_k) > 0:
            hz_vals = local_hazard_grid[y0:y1, x0:x1][valid_pix]
            heavy_counts = np.bincount(
                pix_k[hz_vals == HAZARD_HEAVY_ONLY], minlength=num_k
            )
            debris_counts = np.bincount(
                pix_k[hz_vals == HAZARD_DEBRIS_SLOW], minlength=num_k
            )
            for k, cid in enumerate(cid_list):
                nodes_dict[cid].has_heavy_only = bool(heavy_counts[k] > 0)
                nodes_dict[cid].has_debris = bool(debris_counts[k] > 0)

        if local_room_grid is not None and len(pix_k) > 0:
            rm_vals = local_room_grid[y0:y1, x0:x1][valid_pix]
            rm_pos = rm_vals > 0
            if np.any(rm_pos):
                rk = pix_k[rm_pos]
                rv = rm_vals[rm_pos].astype(np.int64)
                max_rid = int(rv.max())
                counts_2d = np.zeros((num_k, max_rid + 1), dtype=np.int64)
                np.add.at(counts_2d, (rk, rv), 1)
                for k, cid in enumerate(cid_list):
                    row = counts_2d[k, 1:]
                    if int(row.sum()) > 0:
                        best_rid = int(np.argmax(row)) + 1
                        nodes_dict[cid].dominant_room_type = ROOM_ID_TO_NAME.get(
                            best_rid, "UNKNOWN"
                        )

        if local_room_grid is not None:
            fr_pts = (
                _extract_frontiers(robot_belief)
                if frontiers is None
                else np.rint(np.asarray(frontiers, dtype=float))
                .astype(np.int32)
                .reshape(-1, 2)
            )
            if len(fr_pts) > 0:
                corr_id = ROOM_TYPE_IDS["CORRIDOR"]
                living_id = ROOM_TYPE_IDS["LIVING_HALL"]
                r_win = 4
                corr_counts = np.zeros(num_k, dtype=np.int64)
                for fx_raw, fy_raw in fr_pts:
                    fx, fy = int(fx_raw), int(fy_raw)
                    if not (0 <= fx < w and 0 <= fy < h):
                        continue
                    if int(robot_belief[fy, fx]) == 127:
                        continue
                    if not (x0 <= fx < x1 and y0 <= fy < y1):
                        continue
                    sy_loc, sx_loc = fy - y0, fx - x0
                    if float(dists[sy_loc, sx_loc]) > max_fr_assign_rad:
                        continue
                    k_fr = int(sub_pixel_k[sy_loc, sx_loc])
                    if k_fr < 0:
                        continue
                    wy0, wy1 = max(0, fy - r_win), min(h, fy + r_win + 1)
                    wx0, wx1 = max(0, fx - r_win), min(w, fx + r_win + 1)
                    win_scanned = robot_belief[wy0:wy1, wx0:wx1] != 127
                    win_rooms = local_room_grid[wy0:wy1, wx0:wx1]
                    if np.any(
                        win_scanned & ((win_rooms == corr_id) | (win_rooms == living_id))
                    ):
                        corr_counts[k_fr] += 1
                for k, cid in enumerate(cid_list):
                    nodes_dict[cid].corridor_open_frontiers = int(corr_counts[k])

        vfr_pts = (
            extract_valid_frontiers(robot_belief)[0]
            if valid_frontiers is None
            else np.rint(np.asarray(valid_frontiers, dtype=float))
            .astype(np.int32)
            .reshape(-1, 2)
        )
        vfr_counts = np.zeros(num_k, dtype=np.int64)
        for fx_raw, fy_raw in vfr_pts:
            fx, fy = int(fx_raw), int(fy_raw)
            if not (x0 <= fx < x1 and y0 <= fy < y1):
                continue
            sy_loc, sx_loc = fy - y0, fx - x0
            if float(dists[sy_loc, sx_loc]) > max_vfr_assign_rad:
                continue
            k_vfr = int(sub_pixel_k[sy_loc, sx_loc])
            if k_vfr >= 0:
                vfr_counts[k_vfr] += 1
        for k, cid in enumerate(cid_list):
            nodes_dict[cid].valid_frontier_count = int(vfr_counts[k])

    def _is_region_cleared_in_belief(
        self,
        comm: CommunityNode,
        belief: np.ndarray,
        frontier_arr: np.ndarray,
        frontier_tree: Optional[KDTree],
    ) -> bool:
        """Check whether a community's member coords are explored with no visible frontiers."""
        if belief is None or not comm.member_coords:
            return False
        h, w = belief.shape[:2]
        known_free = 0
        for u in comm.member_coords:
            ix = int(np.clip(round(u[0]), 0, w - 1))
            iy = int(np.clip(round(u[1]), 0, h - 1))
            if belief[iy, ix] == 255:
                known_free += 1
        if known_free == 0:
            return False

        if frontier_tree is None or len(frontier_arr) == 0:
            return True

        for u in comm.member_coords:
            idxs = frontier_tree.query_ball_point(
                np.asarray(u, dtype=float), r=self.utility_calc_range
            )
            for fi in idxs:
                if not _check_collision(u, tuple(frontier_arr[fi]), belief):
                    return False
        return True

    def get_cleared_communities_since(
        self,
        prev_belief: Optional[np.ndarray],
        merged_belief: np.ndarray,
        target_cids: Iterable[int],
    ) -> Set[int]:
        """Identify communities in target_cids cleared in merged_belief since prev_belief.

        Provides spatial alignment for Event B even when map merge re-partitions G_{g,i}.
        """
        if merged_belief is None:
            return set()

        merged_frontiers = _extract_frontiers(merged_belief)
        merged_tree = KDTree(merged_frontiers) if len(merged_frontiers) > 0 else None

        prev_frontiers = _extract_frontiers(prev_belief) if prev_belief is not None else np.zeros((0, 2))
        prev_tree = KDTree(prev_frontiers) if len(prev_frontiers) > 0 else None

        cleared: Set[int] = set()
        for cid in target_cids:
            comm = self.prev_communities.get(cid) or self.communities.get(cid)
            if comm is None:
                continue
            cleared_now = self._is_region_cleared_in_belief(
                comm, merged_belief, merged_frontiers, merged_tree
            )
            if not cleared_now:
                continue
            if prev_belief is None:
                cleared.add(int(cid))
            else:
                was_cleared = self._is_region_cleared_in_belief(
                    comm, prev_belief, prev_frontiers, prev_tree
                )
                if not was_cleared:
                    cleared.add(int(cid))
        return cleared

    def match_coord_to_community(
        self,
        x_world: float,
        y_world: float,
        robot_belief: Optional[np.ndarray] = None,
    ) -> Tuple[int, np.ndarray, bool]:
        """Reverse-match decoded 24-bit teammate coordinate onto local G_{g,i}.

        Returns (cid, target_coord, is_in_unknown).
        If (x_world, y_world) falls in unexplored space (127), matches to the
        nearest frontier-bearing community in G_{g,i}.
        """
        query = np.array([float(x_world), float(y_world)], dtype=np.float64)
        if not self.communities:
            return (-1, query, True)

        is_in_unknown = False
        if robot_belief is not None:
            h, w = robot_belief.shape[:2]
            ix = int(np.clip(round(x_world), 0, w - 1))
            iy = int(np.clip(round(y_world), 0, h - 1))
            is_in_unknown = int(robot_belief[iy, ix]) == 127

        candidates = list(self.communities.values())
        if is_in_unknown:
            frontier_candidates = [c for c in candidates if c.frontier_count > 0]
            if not frontier_candidates:
                frontier_candidates = [
                    c for c in candidates if int(getattr(c, "valid_frontier_count", 0) or 0) > 0
                ]
            if frontier_candidates:
                candidates = frontier_candidates

        best_comm = min(
            candidates,
            key=lambda c: float(np.linalg.norm(np.asarray(c.centroid, dtype=float) - query)),
        )
        return (best_comm.cid, np.asarray(best_comm.centroid, dtype=np.float64).copy(), is_in_unknown)
