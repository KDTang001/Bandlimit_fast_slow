"""MockSlowPlanner: Fast heuristic + OR-Tools TSP slow planner for RL training (zero LLM calls)."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2


@dataclass
class SlowPlan:
    mode: str  # "EXPLORE" | "RENDEZVOUS" | "CLOSURE_RDV"
    target_sequence: List[int]
    rendezvous_hub: Optional[int]
    predicted_teammate_cleared: List[int]
    switch_to_rdv_after_first_comm: bool
    reason_summary: str
    macro_path: List[Tuple[float, float]] = field(default_factory=list)
    created_step: int = 0
    fast_behavior: str = "BALANCED_SWEEP"
    guidance_confidence: float = 1.0
    unseen_branch_forecast: Dict[str, str] = field(default_factory=dict)
    divergence_diagnosis: str = "none"


def _extract_communities_and_adj(
    community_graph: Any,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[int, float]]]:
    """Duck-type adapter for CommunityGraph, dict, or NetworkX-backed community objects."""
    raw_nodes = None
    if isinstance(community_graph, dict):
        raw_nodes = community_graph.get("nodes", community_graph.get("communities", community_graph))
    elif hasattr(community_graph, "nodes"):
        raw_nodes = community_graph.nodes
    elif hasattr(community_graph, "communities"):
        raw_nodes = community_graph.communities

    communities: Dict[int, Dict[str, Any]] = {}
    if isinstance(raw_nodes, dict):
        items = raw_nodes.items()
    elif isinstance(raw_nodes, (list, tuple)):
        items = ((getattr(n, "cid", i), n) for i, n in enumerate(raw_nodes))
    else:
        items = ()

    for key, obj in items:
        if isinstance(obj, dict):
            cid = int(obj.get("cid", key))
            centroid = np.asarray(obj.get("centroid", obj.get("xy", (0.0, 0.0))), dtype=float)
            f_cnt = int(obj.get("frontier_count", obj.get("frontiers", 0)))
            raw_vfr = obj.get("valid_frontier_count")
            communities[cid] = {
                "cid": cid,
                "centroid": (float(centroid[0]), float(centroid[1])),
                "frontier_count": f_cnt,
                "valid_frontier_count": int(raw_vfr) if raw_vfr is not None else None,
                "total_utility": float(obj.get("total_utility", obj.get("utility", f_cnt))),
                "visited_ratio": float(obj.get("visited_ratio", 0.0)),
                "is_cleared": bool(obj.get("is_cleared", f_cnt == 0)),
                "member_coords": obj.get("member_coords", []),
                "dominant_room_type": str(obj.get("dominant_room_type", obj.get("room_type", "UNKNOWN"))),
                "exit_degree": int(obj.get("exit_degree", 0)),
                "mean_rf_shield": float(obj.get("mean_rf_shield", obj.get("rf_shield", 0.0))),
                "has_heavy_only": bool(obj.get("has_heavy_only", obj.get("has_heavy_only_hazard", False))),
                "has_debris": bool(obj.get("has_debris", False)),
                "corridor_open_frontiers": int(obj.get("corridor_open_frontiers", 0)),
            }
        else:
            cid = int(getattr(obj, "cid", key))
            centroid_arr = np.asarray(getattr(obj, "centroid", (0.0, 0.0)), dtype=float)
            f_cnt = int(getattr(obj, "frontier_count", 0))
            raw_vfr = getattr(obj, "valid_frontier_count", None)
            communities[cid] = {
                "cid": cid,
                "centroid": (float(centroid_arr[0]), float(centroid_arr[1])),
                "frontier_count": f_cnt,
                "valid_frontier_count": int(raw_vfr) if raw_vfr is not None else None,
                "total_utility": float(getattr(obj, "total_utility", f_cnt)),
                "visited_ratio": float(getattr(obj, "visited_ratio", 0.0)),
                "is_cleared": bool(getattr(obj, "is_cleared", f_cnt == 0)),
                "member_coords": getattr(obj, "member_coords", []),
                "dominant_room_type": str(getattr(obj, "dominant_room_type", "UNKNOWN")),
                "exit_degree": int(getattr(obj, "exit_degree", 0)),
                "mean_rf_shield": float(getattr(obj, "mean_rf_shield", 0.0)),
                "has_heavy_only": bool(getattr(obj, "has_heavy_only", getattr(obj, "has_heavy_only_hazard", False))),
                "has_debris": bool(getattr(obj, "has_debris", False)),
                "corridor_open_frontiers": int(getattr(obj, "corridor_open_frontiers", 0)),
            }

    adj: Dict[int, Dict[int, float]] = {cid: {} for cid in communities}
    raw_edges = None
    if isinstance(community_graph, dict):
        raw_edges = community_graph.get("edges", community_graph.get("adj"))
    elif hasattr(community_graph, "edges"):
        raw_edges = community_graph.edges
    elif hasattr(community_graph, "adj"):
        raw_edges = community_graph.adj

    if isinstance(raw_edges, dict):
        for u, nbrs in raw_edges.items():
            u_id = int(u)
            if u_id not in adj:
                continue
            if isinstance(nbrs, dict):
                for v, w in nbrs.items():
                    v_id = int(v)
                    if v_id in communities and v_id != u_id:
                        w_val = float(w.get("weight", w.get("length", 1.0)) if isinstance(w, dict) else w)
                        adj[u_id][v_id] = w_val
                        adj[v_id][u_id] = w_val
            elif isinstance(nbrs, (list, tuple, set)):
                for v in nbrs:
                    v_id = int(v)
                    if v_id in communities and v_id != u_id:
                        d = math.hypot(
                            communities[u_id]["centroid"][0] - communities[v_id]["centroid"][0],
                            communities[u_id]["centroid"][1] - communities[v_id]["centroid"][1],
                        )
                        adj[u_id][v_id] = d
                        adj[v_id][u_id] = d
    elif hasattr(community_graph, "graph") and hasattr(community_graph.graph, "edges"):
        for u, v, data in community_graph.graph.edges(data=True):
            u_id, v_id = int(u), int(v)
            if u_id in adj and v_id in adj and u_id != v_id:
                d = float(
                    data.get(
                        "weight",
                        math.hypot(
                            communities[u_id]["centroid"][0] - communities[v_id]["centroid"][0],
                            communities[u_id]["centroid"][1] - communities[v_id]["centroid"][1],
                        ),
                    )
                )
                adj[u_id][v_id] = d
                adj[v_id][u_id] = d

    # Fallback KNN edges if no edges provided
    has_any_edge = any(len(nbrs) > 0 for nbrs in adj.values())
    if not has_any_edge and len(communities) > 1:
        cids = list(communities.keys())
        for u_id in cids:
            ux, uy = communities[u_id]["centroid"]
            dists = []
            for v_id in cids:
                if u_id == v_id:
                    continue
                vx, vy = communities[v_id]["centroid"]
                dists.append((math.hypot(ux - vx, uy - vy), v_id))
            dists.sort()
            for d, v_id in dists[: min(3, len(dists))]:
                adj[u_id][v_id] = d
                adj[v_id][u_id] = d

    return communities, adj


def _bfs_reachable(
    start_cid: Optional[int],
    communities: Dict[int, Dict[str, Any]],
    adj: Dict[int, Dict[int, float]],
    blocked_cids: Optional[Set[int]] = None,
) -> Set[int]:
    if not communities:
        return set()
    blocked = set(blocked_cids or ())
    if start_cid is None or start_cid not in communities:
        safe = {c for c in communities if c not in blocked}
        return safe if safe else set(communities.keys())
    if not any(adj.get(c) for c in communities):
        safe = {c for c in communities if c not in blocked}
        return safe if safe else set(communities.keys())
    visited: Set[int] = {start_cid}
    queue: List[int] = [start_cid]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj.get(u, {}):
            if v in communities and v not in visited and v not in blocked:
                visited.add(v)
                queue.append(v)
    return visited


def _dijkstra_all(
    start_cid: int,
    communities: Dict[int, Dict[str, Any]],
    adj: Dict[int, Dict[int, float]],
    blocked_cids: Optional[Set[int]] = None,
) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    blocked = set(blocked_cids or ())
    dist: Dict[int, float] = {start_cid: 0.0}
    prev: Dict[int, Optional[int]] = {start_cid: None}
    pq: List[Tuple[float, int]] = [(0.0, start_cid)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, {}).items():
            if v not in communities or v in blocked:
                continue
            nd = d + max(float(w), 1e-3)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def _astar_community_path(
    src_cid: int,
    dst_cid: int,
    communities: Dict[int, Dict[str, Any]],
    adj: Dict[int, Dict[int, float]],
    blocked_cids: Optional[Set[int]] = None,
) -> List[int]:
    if src_cid == dst_cid:
        return [src_cid]
    blocked = set(blocked_cids or ())
    if src_cid not in communities or dst_cid not in communities:
        return [dst_cid] if (dst_cid in communities and dst_cid not in blocked) else []
    if dst_cid in blocked:
        return [src_cid]
    dst_xy = communities[dst_cid]["centroid"]
    g_score: Dict[int, float] = {src_cid: 0.0}
    came_from: Dict[int, int] = {}
    pq: List[Tuple[float, int]] = [
        (
            math.hypot(
                communities[src_cid]["centroid"][0] - dst_xy[0],
                communities[src_cid]["centroid"][1] - dst_xy[1],
            ),
            src_cid,
        )
    ]
    closed: Set[int] = set()
    while pq:
        _, u = heapq.heappop(pq)
        if u == dst_cid:
            path = [u]
            while u in came_from:
                u = came_from[u]
                path.append(u)
            path.reverse()
            return path
        if u in closed:
            continue
        closed.add(u)
        for v, w in adj.get(u, {}).items():
            if v in closed or v not in communities:
                continue
            if v in blocked and v != src_cid:
                continue
            tentative_g = g_score[u] + max(float(w), 1e-3)
            if tentative_g < g_score.get(v, float("inf")):
                came_from[v] = u
                g_score[v] = tentative_g
                h = math.hypot(
                    communities[v]["centroid"][0] - dst_xy[0],
                    communities[v]["centroid"][1] - dst_xy[1],
                )
                heapq.heappush(pq, (tentative_g + h, v))
    if blocked:
        return [src_cid]
    return [src_cid, dst_cid]


def _nearest_community(
    pos: Tuple[float, float], communities: Dict[int, Dict[str, Any]]
) -> int:
    px, py = float(pos[0]), float(pos[1])
    best_cid = -1
    best_d = float("inf")
    for cid, info in communities.items():
        cx, cy = info["centroid"]
        d = math.hypot(cx - px, cy - py)
        if d < best_d:
            best_d = d
            best_cid = cid
    return best_cid


def _solve_open_tsp_ortools(
    start_pos: Tuple[float, float],
    waypoints: Sequence[Tuple[float, float]],
    pairwise_dist_fn=None,
) -> List[int]:
    """Solve open-path TSP starting at start_pos over waypoint indices [0..m-1].

    Uses scaled integer transit costs `int(round(dist * 100))` in OR-Tools pywrapcp.
    Returns ordered list of indices into `waypoints`.
    """
    m = len(waypoints)
    if m <= 1:
        return list(range(m))

    all_pts = [start_pos] + list(waypoints)
    dist_f = [[0.0] * (m + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for j in range(1, m + 1):
            if i == j:
                continue
            if pairwise_dist_fn is not None:
                dist_f[i][j] = float(pairwise_dist_fn(i, j, all_pts[i], all_pts[j]))
            else:
                dist_f[i][j] = math.hypot(all_pts[i][0] - all_pts[j][0], all_pts[i][1] - all_pts[j][1])

    if m <= 6:
        best_cost = float("inf")
        best_order: Optional[List[int]] = None
        for perm in itertools.permutations(range(m)):
            cost = dist_f[0][perm[0] + 1]
            for a, b in zip(perm, perm[1:]):
                cost += dist_f[a + 1][b + 1]
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_order = list(perm)
        return best_order if best_order is not None else list(range(m))

    # Node 0 = start_pos, Nodes 1..m = waypoints, Node m+1 = dummy end (zero-cost sink)
    n_nodes = m + 2
    end_idx = m + 1
    cost_matrix = [[0] * n_nodes for _ in range(n_nodes)]
    for i in range(m + 1):
        for j in range(1, m + 1):
            if i != j:
                cost_matrix[i][j] = int(round(dist_f[i][j] * 100.0))
        cost_matrix[i][end_idx] = 0

    manager = pywrapcp.RoutingIndexManager(n_nodes, 1, [0], [end_idx])
    routing = pywrapcp.RoutingModel(manager)

    def transit_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return cost_matrix[from_node][to_node]

    transit_cb_idx = routing.RegisterTransitCallback(transit_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.time_limit.FromMilliseconds(15)

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        # Deterministic nearest-neighbor fallback
        remaining = list(range(m))
        order = []
        cur_node = 0
        while remaining:
            best_i = min(remaining, key=lambda idx: (dist_f[cur_node][idx + 1], idx))
            order.append(best_i)
            cur_node = best_i + 1
            remaining.remove(best_i)
        return order

    order: List[int] = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        if 1 <= node <= m:
            order.append(node - 1)
        index = solution.Value(routing.NextVar(index))
    return order


def _normalize_packet_mode(raw_mode: Any) -> str:
    if isinstance(raw_mode, (int, np.integer)):
        iv = int(raw_mode)
        if iv == 1:
            return "RENDEZVOUS"
        if iv == 2:
            return "CLOSURE_RDV"
        return "EXPLORE"
    s = str(raw_mode or "EXPLORE").strip().upper()
    if s in ("CLOSURE_RDV", "2"):
        return "CLOSURE_RDV"
    if s in ("RENDEZVOUS", "1"):
        return "RENDEZVOUS"
    return "EXPLORE"


def _parse_teammate_beliefs(
    teammate_beliefs: Optional[Any],
    robot_id: int,
    communities: Dict[int, Dict[str, Any]],
    step: int = 0,
) -> Tuple[List[Dict[str, Any]], Set[int], List[Tuple[float, float]]]:
    """Normalize 24-bit/32-bit teammate packet dicts into structured records + target cids/anchors."""
    teammate_list: List[Dict[str, Any]] = []
    if isinstance(teammate_beliefs, dict):
        items = sorted(teammate_beliefs.items(), key=lambda kv: int(kv[0]))
        for k, v in items:
            if int(k) == int(robot_id):
                continue
            if isinstance(v, dict):
                entry = dict(v)
                entry.setdefault("robot_id", int(k))
            else:
                entry = {
                    "robot_id": int(getattr(v, "robot_id", k)),
                    "matched_cid": getattr(v, "matched_cid", getattr(v, "target_cid", getattr(v, "cid", None))),
                    "unsynced_gain_lvl": getattr(v, "unsynced_gain_lvl", 0),
                    "known_free_lvl": getattr(v, "known_free_lvl", 0),
                    "anomaly_flag": getattr(v, "anomaly_flag", 0),
                    "pos": getattr(v, "pos", getattr(v, "xy", None)),
                    "mode": getattr(v, "mode", "EXPLORE"),
                    "age_steps": getattr(v, "age_steps", getattr(v, "age", 0)),
                }
            teammate_list.append(entry)
    elif isinstance(teammate_beliefs, (list, tuple)):
        for v in teammate_beliefs:
            if isinstance(v, dict):
                rid_v = int(v.get("robot_id", v.get("rid", -1)))
                if rid_v != int(robot_id):
                    entry = dict(v)
                    entry.setdefault("robot_id", rid_v)
                    teammate_list.append(entry)

    target_cids: Set[int] = set()
    target_pts: List[Tuple[float, float]] = []
    for tb in teammate_list:
        tb["mode_norm"] = _normalize_packet_mode(tb.get("mode", "EXPLORE"))
        if "age_steps" not in tb and "age" not in tb and "last_comm_step" in tb:
            tb["age_steps"] = max(0, int(step) - int(tb.get("last_comm_step", step)))
        tb.setdefault("age_steps", int(tb.get("age", 0)))
        mc = tb.get("matched_cid", tb.get("target_cid", tb.get("cid")))
        wx = tb.get("wx")
        wy = tb.get("wy")
        pos_raw = tb.get("pos", tb.get("xy", tb.get("target_coord")))
        if (wx is None or wy is None) and pos_raw is not None and len(pos_raw) >= 2:
            wx, wy = float(pos_raw[0]), float(pos_raw[1])
        if mc is not None and int(mc) in communities:
            target_cids.add(int(mc))
            if wx is None or wy is None:
                wx, wy = communities[int(mc)]["centroid"]
        elif wx is not None and wy is not None and communities:
            near_c = _nearest_community((float(wx), float(wy)), communities)
            if near_c in communities:
                tb["matched_cid"] = near_c
                target_cids.add(near_c)
        if wx is not None and wy is not None:
            target_pts.append((float(wx), float(wy)))
    return teammate_list, target_cids, target_pts


def _accessible_and_blocked(
    communities: Dict[int, Dict[str, Any]],
    robot_clearance: str,
    curr_cid: Optional[int] = None,
    adj: Optional[Dict[int, Dict[int, float]]] = None,
) -> Tuple[List[int], Set[int]]:
    """Split communities into safely reachable accessible list and heavy_only blocked set."""
    if not communities:
        return [], set()
    clr = str(robot_clearance or "heavy").strip().lower()
    if clr != "light":
        if curr_cid is not None and adj is not None and curr_cid in communities:
            reach = _bfs_reachable(curr_cid, communities, adj)
            return (sorted(reach) if reach else list(communities.keys())), set()
        return list(communities.keys()), set()

    blocked = {
        cid
        for cid, info in communities.items()
        if info.get("has_heavy_only", False) and cid != curr_cid
    }
    if curr_cid is not None and adj is not None and curr_cid in communities:
        reachable = _bfs_reachable(curr_cid, communities, adj, blocked_cids=blocked)
    else:
        reachable = {c for c in communities if c not in blocked}

    safe_pool = [cid for cid in sorted(reachable) if not communities[cid].get("has_heavy_only", False)]
    if safe_pool:
        return safe_pool, blocked

    if curr_cid is not None and curr_cid in communities and not communities[curr_cid].get("has_heavy_only", False):
        return [curr_cid], blocked

    safe_all = [cid for cid in sorted(communities) if not communities[cid].get("has_heavy_only", False)]
    if safe_all:
        if curr_cid is not None and curr_cid in communities:
            cx0, cy0 = communities[curr_cid]["centroid"]
            nearest = min(
                safe_all,
                key=lambda c: math.hypot(communities[c]["centroid"][0] - cx0, communities[c]["centroid"][1] - cy0),
            )
            return [nearest], set()
        return safe_all, set()
    return (sorted(reachable) if reachable else list(communities.keys())), set()


def _select_bridge_hub(
    curr_cid: int,
    tm_cid: Optional[int],
    communities: Dict[int, Dict[str, Any]],
    adj: Dict[int, Dict[int, float]],
    blocked_cids: Set[int],
    accessible_cids: Optional[Sequence[int]] = None,
) -> int:
    """Pick a safely reachable bridge hub (preferring high exit_degree near geodesic midpoint)."""
    if accessible_cids:
        accessible = list(accessible_cids)
    else:
        accessible, _ = _accessible_and_blocked(
            communities,
            "light" if blocked_cids else "heavy",
            curr_cid=curr_cid,
            adj=adj,
        )
    accessible_set = set(accessible)
    if tm_cid is None or tm_cid not in communities:
        return curr_cid if curr_cid in accessible_set else accessible[0]
    if tm_cid in accessible_set:
        path = _astar_community_path(curr_cid, tm_cid, communities, adj, blocked_cids=blocked_cids)
        safe_path = [c for c in path if c in accessible_set]
        if len(safe_path) >= 3:
            mid = len(safe_path) // 2
            cands = safe_path[max(1, mid - 1) : min(len(safe_path), mid + 2)]
            return int(
                max(
                    cands,
                    key=lambda c: (
                        int(communities[c].get("exit_degree", len(adj.get(c, {})))),
                        -abs(safe_path.index(c) - mid),
                    ),
                )
            )
        if safe_path:
            return int(safe_path[len(safe_path) // 2])
    tx, ty = communities[tm_cid]["centroid"]
    return int(
        min(
            accessible,
            key=lambda c: math.hypot(
                communities[c]["centroid"][0] - tx,
                communities[c]["centroid"][1] - ty,
            ),
        )
    )


def _order_and_expand_macro_path(
    curr_cid: int,
    pos_xy: Tuple[float, float],
    selected_cids: List[int],
    communities: Dict[int, Dict[str, Any]],
    adj: Dict[int, Dict[int, float]],
    geo_dists: Dict[int, float],
    frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
    blocked_cids: Optional[Set[int]] = None,
    order_tsp: bool = True,
) -> Tuple[List[int], List[Tuple[float, float]]]:
    """Optionally order selected_cids via OR-Tools open-path TSP and expand A* macro_path."""
    ordered = list(selected_cids)
    if order_tsp and len(ordered) >= 2:
        cid_dijk_cache: Dict[int, Dict[int, float]] = {curr_cid: geo_dists}
        for cid in ordered:
            cid_dijk_cache[cid], _ = _dijkstra_all(
                cid, communities, adj, blocked_cids=blocked_cids
            )

        def _pair_dist(i: int, j: int, pt_i: Tuple[float, float], pt_j: Tuple[float, float]) -> float:
            src_c = curr_cid if i == 0 else ordered[i - 1]
            dst_c = ordered[j - 1]
            d_geo = cid_dijk_cache.get(src_c, {}).get(dst_c)
            if d_geo is not None:
                return d_geo
            return math.hypot(pt_i[0] - pt_j[0], pt_i[1] - pt_j[1]) + 400.0

        wp_coords = [communities[c]["centroid"] for c in ordered]
        order_idx = _solve_open_tsp_ortools(pos_xy, wp_coords, pairwise_dist_fn=_pair_dist)
        ordered = [ordered[idx] for idx in order_idx]

    macro_path: List[Tuple[float, float]] = []
    cur_node = curr_cid
    for target_cid in ordered:
        seg = _astar_community_path(cur_node, target_cid, communities, adj, blocked_cids=blocked_cids)
        for node_cid in seg:
            pt = communities[node_cid]["centroid"]
            if not macro_path or math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                macro_path.append(pt)
        if frontier_sub_clusters and target_cid in frontier_sub_clusters:
            sub_pts = [(float(p[0]), float(p[1])) for p in frontier_sub_clusters[target_cid]]
            if len(sub_pts) >= 2:
                anchor = macro_path[-1] if macro_path else pos_xy
                sub_order = _solve_open_tsp_ortools(anchor, sub_pts)
                sub_pts = [sub_pts[idx] for idx in sub_order]
            for pt in sub_pts:
                if not macro_path or math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append(pt)
        cur_node = seg[-1] if seg else cur_node

    if not macro_path:
        macro_path = [communities[ordered[0]]["centroid"]] if ordered else [pos_xy]
    return ordered, macro_path


def _effective_node_frontiers(
    communities: Dict[int, Dict[str, Any]],
    cid: int,
    valid_fr: Optional[int] = None,
    has_vfr: Optional[bool] = None,
) -> int:
    """Return community frontier count honoring valid_fr==0 and populated valid_frontier_count."""
    if valid_fr is not None and int(valid_fr) == 0:
        return 0
    info = communities.get(cid)
    if not info:
        return 0
    raw_fr = int(info.get("frontier_count", 0))
    if has_vfr is None:
        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in communities.values())
    vfr_raw = info.get("valid_frontier_count")
    if has_vfr and vfr_raw is not None:
        return int(vfr_raw)
    return raw_fr


def _has_unsynced_peer(
    teammate_list: Sequence[Dict[str, Any]],
    step: int = 0,
    stale_lag: Optional[int] = None,
) -> bool:
    """Determine if at least one peer has unsynced map state or high-BW sync lag."""
    if not teammate_list:
        return False
    if stale_lag is not None:
        if int(stale_lag) > 0:
            return True
        if int(step) > 0:
            return False
    return any(
        int(tb.get("unsynced_gain_lvl", 0)) > 0
        or int(tb.get("age_steps", 0)) > 0
        or int(tb.get("last_hbw_sync_ago", 0)) > 0
        or int(tb.get("steps_since_high_bw", 0)) > 0
        or tb.get("mode_norm") in ("RENDEZVOUS", "CLOSURE_RDV")
        or int(tb.get("anomaly_flag", 0)) >= 5
        for tb in teammate_list
    )


def _should_replan_common(
    state: Optional[Dict[str, Any]],
    community_graph: Any,
    step: int,
    robot_clearance: str = "heavy",
    valid_fr: Optional[int] = None,
    check_all_accessible_cleared: bool = False,
) -> bool:
    """Shared cadence, hazard-safety, and valid-frontier replan trigger check."""
    if state is None or state.get("plan") is None:
        return True
    if step >= state["next_replan_step"]:
        return True

    plan: SlowPlan = state["plan"]
    communities, _ = _extract_communities_and_adj(community_graph)
    if not communities:
        return False
    if not plan.target_sequence:
        return True
    target_cid = plan.target_sequence[0]
    if target_cid not in communities:
        return True
    if str(robot_clearance or "heavy").strip().lower() == "light" and communities[target_cid].get("has_heavy_only", False):
        return True
    if plan.mode == "EXPLORE":
        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in communities.values())
        if _effective_node_frontiers(communities, target_cid, valid_fr=valid_fr, has_vfr=has_vfr) <= 0:
            return True
        if check_all_accessible_cleared:
            accessible, _ = _accessible_and_blocked(communities, robot_clearance)
            if all(_effective_node_frontiers(communities, c, valid_fr=valid_fr, has_vfr=has_vfr) <= 0 for c in accessible):
                return True
    return False


class MockSlowPlanner:
    """Pure-Python + OR-Tools fast curriculum slow planner for RL training (zero LLM calls)."""

    def __init__(
        self,
        rng_seed: int = 0,
        replan_interval_range: Tuple[int, int] = (15, 25),
        d0: float = 100.0,
    ):
        self.rng = np.random.default_rng(rng_seed)
        self.replan_interval_range = (int(replan_interval_range[0]), int(replan_interval_range[1]))
        self.d0 = float(d0)
        self._robot_state: Dict[int, Dict[str, Any]] = {}

    def reset(self, rng_seed: Optional[int] = None) -> None:
        if rng_seed is not None:
            self.rng = np.random.default_rng(rng_seed)
        self._robot_state.clear()

    def should_replan(
        self,
        robot_id: int,
        community_graph: Any,
        step: int,
        robot_clearance: str = "heavy",
        valid_fr: Optional[int] = None,
    ) -> bool:
        return _should_replan_common(
            state=self._robot_state.get(robot_id),
            community_graph=community_graph,
            step=step,
            robot_clearance=robot_clearance,
            valid_fr=valid_fr,
            check_all_accessible_cleared=False,
        )

    def update(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Sequence[float],
        step: int,
        teammate_beliefs: Optional[Any] = None,
        frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        force_replan: bool = False,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        robot_clearance: str = "heavy",
        allow_rendezvous: bool = True,
        is_ideal_comm: bool = False,
        local_frontier_cnt: Optional[int] = None,
        valid_fr: Optional[int] = None,
        stale_lag: Optional[int] = None,
    ) -> SlowPlan:
        """Return cached plan unless cadence T_plan elapsed or current target cleared."""
        if force_replan or self.should_replan(
            robot_id, community_graph, step, robot_clearance=robot_clearance, valid_fr=valid_fr
        ):
            return self.plan(
                robot_id=robot_id,
                community_graph=community_graph,
                own_pos=own_pos,
                step=step,
                teammate_beliefs=teammate_beliefs,
                frontier_sub_clusters=frontier_sub_clusters,
                known_teammate_positions=known_teammate_positions,
                robot_clearance=robot_clearance,
                allow_rendezvous=allow_rendezvous,
                is_ideal_comm=is_ideal_comm,
                local_frontier_cnt=local_frontier_cnt,
                valid_fr=valid_fr,
                stale_lag=stale_lag,
            )
        return self._robot_state[robot_id]["plan"]

    def _sample_curriculum_behavior(
        self,
        mode: str,
        selected_cids: Sequence[int],
        communities: Dict[int, Dict[str, Any]],
    ) -> str:
        if mode == "CLOSURE_RDV":
            return "THOROUGH_CLOSURE"
        if mode == "RENDEZVOUS":
            return "BACKBONE_FAST" if float(self.rng.random()) < 0.7 else "BALANCED_SWEEP"
        # EXPLORE curriculum across BACKBONE_FAST / BALANCED_SWEEP / THOROUGH_CLOSURE
        if selected_cids and selected_cids[0] in communities:
            lead = communities[selected_cids[0]]
            rt = str(lead.get("dominant_room_type", "UNKNOWN"))
            exits = int(lead.get("exit_degree", 0))
            if rt in ("CORRIDOR", "LIVING_HALL") or exits >= 3:
                return str(self.rng.choice(["BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"], p=[0.6, 0.25, 0.15]))
            if rt in ("BEDROOM", "BATHROOM", "UTILITY_STORAGE"):
                return str(self.rng.choice(["BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"], p=[0.15, 0.35, 0.50]))
        return str(self.rng.choice(["BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"], p=[0.35, 0.35, 0.30]))

    def plan(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Sequence[float],
        step: int,
        teammate_beliefs: Optional[Any] = None,
        frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        robot_clearance: str = "heavy",
        allow_rendezvous: bool = True,
        is_ideal_comm: bool = False,
        local_frontier_cnt: Optional[int] = None,
        valid_fr: Optional[int] = None,
        stale_lag: Optional[int] = None,
    ) -> SlowPlan:
        """Compute a fresh SlowPlan via ProcTHOR curriculum mixture + OR-Tools open-path TSP."""
        del known_teammate_positions
        communities, adj = _extract_communities_and_adj(community_graph)
        pos_xy = (float(own_pos[0]), float(own_pos[1]))

        if not communities:
            empty_plan = SlowPlan(
                mode="EXPLORE",
                target_sequence=[],
                rendezvous_hub=None,
                predicted_teammate_cleared=[],
                switch_to_rdv_after_first_comm=False,
                reason_summary="empty_community_graph",
                macro_path=[pos_xy],
                created_step=int(step),
                fast_behavior="BALANCED_SWEEP",
                guidance_confidence=1.0,
            )
            t_plan = int(self.rng.integers(self.replan_interval_range[0], self.replan_interval_range[1] + 1))
            self._robot_state[robot_id] = {"plan": empty_plan, "next_replan_step": int(step) + t_plan}
            return empty_plan

        curr_cid = _nearest_community(pos_xy, communities)
        accessible_cids, blocked_cids = _accessible_and_blocked(
            communities, robot_clearance, curr_cid=curr_cid, adj=adj
        )
        accessible_set = set(accessible_cids)
        geo_dists, _ = _dijkstra_all(curr_cid, communities, adj, blocked_cids=blocked_cids)
        teammate_list, teammate_target_cids, _ = _parse_teammate_beliefs(
            teammate_beliefs, robot_id=robot_id, communities=communities, step=step
        )

        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in communities.values())
        accessible_frontiers = [
            c for c in accessible_cids
            if _effective_node_frontiers(communities, c, valid_fr=valid_fr, has_vfr=has_vfr) > 0
        ]
        raw_local_fr = (
            int(local_frontier_cnt)
            if local_frontier_cnt is not None
            else sum(communities[c]["frontier_count"] for c in accessible_cids)
        )
        eff_valid_fr = int(valid_fr) if valid_fr is not None else raw_local_fr
        frontier_cids = accessible_frontiers if accessible_frontiers else list(accessible_cids)

        mode = "EXPLORE"
        rendezvous_hub: Optional[int] = None
        selected_cids: List[int] = []
        reason_summary = ""
        rdv_allowed = bool(allow_rendezvous and not is_ideal_comm and len(teammate_list) > 0)
        has_unsynced_peer = _has_unsynced_peer(teammate_list, step=step, stale_lag=stale_lag)

        # 1) Closure RDV when valid frontiers are 0 and un-synced teammates exist
        if rdv_allowed and eff_valid_fr == 0 and not accessible_frontiers and (stale_lag is None or has_unsynced_peer):
            best_tm = max(
                teammate_list,
                key=lambda tb: (
                    1.0 if tb.get("mode_norm") in ("CLOSURE_RDV", "RENDEZVOUS") else 0.0,
                    float(tb.get("unsynced_gain_lvl", 0)),
                    -float(tb.get("age_steps", 0)),
                ),
            )
            tm_cid = best_tm.get("matched_cid")
            hub_cid = _select_bridge_hub(
                curr_cid, tm_cid, communities, adj, blocked_cids, accessible_cids=accessible_cids
            )
            mode = "CLOSURE_RDV"
            rendezvous_hub = int(hub_cid)
            selected_cids = [rendezvous_hub]
            reason_summary = f"closure_rdv: hub={rendezvous_hub} toward r{best_tm.get('robot_id', '?')}"
        else:
            # 2) 60% heuristic explore, 20% random frontier, 20% active rendezvous (boosted under high stale_lag)
            u_draw = float(self.rng.random())
            rdv_thresh = 0.50 if (stale_lag is not None and int(stale_lag) >= 28) else 0.80
            if rdv_allowed and u_draw >= rdv_thresh:
                best_tm = max(
                    teammate_list,
                    key=lambda tb: (
                        float(tb.get("unsynced_gain_lvl", 0)),
                        -float(tb.get("age_steps", 0)),
                    ),
                )
                tm_cid = best_tm.get("matched_cid")
                if tm_cid is not None:
                    mode = "RENDEZVOUS"
                    hub_cid = _select_bridge_hub(
                        curr_cid, tm_cid, communities, adj, blocked_cids, accessible_cids=accessible_cids
                    )
                    rendezvous_hub = int(hub_cid)
                    selected_cids = [rendezvous_hub]
                    if (
                        tm_cid != rendezvous_hub
                        and tm_cid in accessible_set
                        and _effective_node_frontiers(communities, tm_cid, valid_fr=valid_fr, has_vfr=has_vfr) > 0
                    ):
                        selected_cids.append(int(tm_cid))
                    reason_summary = (
                        f"active_rdv: hub={rendezvous_hub} toward r{best_tm.get('robot_id', '?')} "
                        f"(gain={best_tm.get('unsynced_gain_lvl', 0)})"
                    )

            if not selected_cids and 0.60 <= u_draw < rdv_thresh:
                reachable_frontiers = [c for c in frontier_cids if c in geo_dists]
                pool = reachable_frontiers if reachable_frontiers else frontier_cids
                k_pick = min(int(self.rng.integers(1, 4)), len(pool))
                chosen = self.rng.choice(pool, size=k_pick, replace=False)
                selected_cids = [int(c) for c in chosen]
                reason_summary = f"random_frontier: cids={selected_cids}"

            if not selected_cids:
                unclaimed = [c for c in frontier_cids if c not in teammate_target_cids]
                candidates = unclaimed if unclaimed else frontier_cids

                def _score_cid(cid: int) -> float:
                    info = communities[cid]
                    eff_fr = _effective_node_frontiers(communities, cid, valid_fr=valid_fr, has_vfr=has_vfr)
                    util = max(float(eff_fr), 1.0) if has_vfr else max(float(info["total_utility"]), float(eff_fr), 1.0)
                    d = geo_dists.get(
                        cid,
                        math.hypot(info["centroid"][0] - pos_xy[0], info["centroid"][1] - pos_xy[1]) + 500.0,
                    )
                    penalty = 0.35 if cid in teammate_target_cids else 1.0
                    return penalty * util / (d + self.d0)

                ranked = sorted(candidates, key=_score_cid, reverse=True)
                selected_cids = ranked[: min(3, len(ranked))]
                reason_summary = f"heuristic_explore: cids={selected_cids}, avoided={sorted(teammate_target_cids)}"

        selected_cids, macro_path = _order_and_expand_macro_path(
            curr_cid=curr_cid,
            pos_xy=pos_xy,
            selected_cids=selected_cids,
            communities=communities,
            adj=adj,
            geo_dists=geo_dists,
            frontier_sub_clusters=frontier_sub_clusters,
            blocked_cids=blocked_cids,
            order_tsp=(mode == "EXPLORE"),
        )
        is_residual_pocket = mode == "EXPLORE" and (
            (valid_fr is not None and 0 < int(valid_fr) <= 16)
            or (0 < len(accessible_frontiers) <= 2 and eff_valid_fr <= 20)
        )
        fast_behavior = (
            "THOROUGH_CLOSURE"
            if is_residual_pocket
            else self._sample_curriculum_behavior(mode, selected_cids, communities)
        )
        guidance_confidence = float(np.clip(self.rng.uniform(0.55, 1.0), 0.2, 1.0))

        plan = SlowPlan(
            mode=mode,
            target_sequence=selected_cids,
            rendezvous_hub=rendezvous_hub,
            predicted_teammate_cleared=sorted(teammate_target_cids),
            switch_to_rdv_after_first_comm=False,
            reason_summary=reason_summary[:160],
            macro_path=macro_path,
            created_step=int(step),
            fast_behavior=fast_behavior,
            guidance_confidence=guidance_confidence,
        )
        t_plan = int(self.rng.integers(self.replan_interval_range[0], self.replan_interval_range[1] + 1))
        self._robot_state[robot_id] = {"plan": plan, "next_replan_step": int(step) + t_plan}
        return plan


class HeuristicSlowPlanner:
    """Fair zero-NLP geometric slow planner baseline (32-bit packets + clearance + RDV/Closure).

    Strictly zero LLM imports and zero natural-language directive parsing:
    - Uses robot i's local community graph G_{g,i}, HIGH_BW visible positions, AND decoded
      32-bit teammate micro-packets (`teammate_beliefs`) to avoid branch overlap.
    - Respects heterogeneous `robot_clearance` (`light` avoids `has_heavy_only` rooms/hubs).
    - Supports non-LLM geometric bilateral `RENDEZVOUS` (when local unsynced gain/ratio or
      stale steps/lag cross threshold or nearby peer broadcasts RDV) and geometric `CLOSURE_RDV`
      (when valid remaining frontiers == 0 while un-synced teammates exist).
    - Drives Fast-RL at `BALANCED_SWEEP` during EXPLORE/RENDEZVOUS (`THOROUGH_CLOSURE` on `CLOSURE_RDV`).
    """

    def __init__(
        self,
        rng_seed: int = 0,
        replan_interval: int = 20,
        d0: float = 100.0,
    ):
        self.rng = np.random.default_rng(rng_seed)
        self.replan_interval = int(replan_interval)
        self.d0 = float(d0)
        self._robot_state: Dict[int, Dict[str, Any]] = {}

    def reset(self, rng_seed: Optional[int] = None) -> None:
        if rng_seed is not None:
            self.rng = np.random.default_rng(rng_seed)
        self._robot_state.clear()

    def should_replan(
        self,
        robot_id: int,
        community_graph: Any,
        step: int,
        robot_clearance: str = "heavy",
        valid_fr: Optional[int] = None,
    ) -> bool:
        return _should_replan_common(
            state=self._robot_state.get(robot_id),
            community_graph=community_graph,
            step=step,
            robot_clearance=robot_clearance,
            valid_fr=valid_fr,
            check_all_accessible_cleared=True,
        )

    def update(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Sequence[float],
        step: int,
        teammate_beliefs: Optional[Any] = None,
        frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        force_replan: bool = False,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        robot_clearance: str = "heavy",
        local_unsynced_area_ratio: Optional[float] = None,
        local_unsynced_gain_lvl: Optional[int] = None,
        steps_since_sync: int = 0,
        allow_rendezvous: bool = True,
        is_ideal_comm: bool = False,
        local_frontier_cnt: Optional[int] = None,
        valid_fr: Optional[int] = None,
        stale_lag: Optional[int] = None,
        allow_mid_rdv: bool = True,
    ) -> SlowPlan:
        """Return cached geometric/TSP plan unless cadence elapsed, target cleared, or forced."""
        if force_replan or self.should_replan(
            robot_id, community_graph, step, robot_clearance=robot_clearance, valid_fr=valid_fr
        ):
            return self.plan(
                robot_id=robot_id,
                community_graph=community_graph,
                own_pos=own_pos,
                step=step,
                teammate_beliefs=teammate_beliefs,
                frontier_sub_clusters=frontier_sub_clusters,
                known_teammate_positions=known_teammate_positions,
                robot_clearance=robot_clearance,
                local_unsynced_area_ratio=local_unsynced_area_ratio,
                local_unsynced_gain_lvl=local_unsynced_gain_lvl,
                steps_since_sync=steps_since_sync,
                allow_rendezvous=allow_rendezvous,
                is_ideal_comm=is_ideal_comm,
                local_frontier_cnt=local_frontier_cnt,
                valid_fr=valid_fr,
                stale_lag=stale_lag,
                allow_mid_rdv=allow_mid_rdv,
            )
        return self._robot_state[robot_id]["plan"]

    def plan(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Sequence[float],
        step: int,
        teammate_beliefs: Optional[Any] = None,
        frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        known_teammate_positions: Optional[Sequence[Optional[Sequence[float]]]] = None,
        robot_clearance: str = "heavy",
        local_unsynced_area_ratio: Optional[float] = None,
        local_unsynced_gain_lvl: Optional[int] = None,
        steps_since_sync: int = 0,
        allow_rendezvous: bool = True,
        is_ideal_comm: bool = False,
        local_frontier_cnt: Optional[int] = None,
        valid_fr: Optional[int] = None,
        stale_lag: Optional[int] = None,
        allow_mid_rdv: bool = True,
    ) -> SlowPlan:
        """Fair zero-NLP planner using 32-bit packets, clearance safety, and geometric RDV/Closure."""
        communities, adj = _extract_communities_and_adj(community_graph)
        pos_xy = (float(own_pos[0]), float(own_pos[1]))

        if not communities:
            empty_plan = SlowPlan(
                mode="EXPLORE",
                target_sequence=[],
                rendezvous_hub=None,
                predicted_teammate_cleared=[],
                switch_to_rdv_after_first_comm=False,
                reason_summary="heuristic_empty_graph",
                macro_path=[pos_xy],
                created_step=int(step),
                fast_behavior="BALANCED_SWEEP",
                guidance_confidence=1.0,
            )
            self._robot_state[robot_id] = {
                "plan": empty_plan,
                "next_replan_step": int(step) + self.replan_interval,
            }
            return empty_plan

        curr_cid = _nearest_community(pos_xy, communities)
        accessible_cids, blocked_cids = _accessible_and_blocked(
            communities, robot_clearance, curr_cid=curr_cid, adj=adj
        )
        accessible_set = set(accessible_cids)
        geo_dists, _ = _dijkstra_all(curr_cid, communities, adj, blocked_cids=blocked_cids)

        # Combine HIGH_BW visible positions + 32-bit teammate packet intent beliefs
        visible_teammate_cids: Set[int] = set()
        visible_teammate_pts: List[Tuple[float, float]] = []
        if known_teammate_positions is not None:
            for k, kp in enumerate(known_teammate_positions):
                if k == int(robot_id) or kp is None:
                    continue
                tx, ty = float(kp[0]), float(kp[1])
                visible_teammate_pts.append((tx, ty))
                visible_teammate_cids.add(_nearest_community((tx, ty), communities))

        teammate_list, pkt_target_cids, pkt_target_pts = _parse_teammate_beliefs(
            teammate_beliefs, robot_id=robot_id, communities=communities, step=step
        )
        all_avoid_cids = visible_teammate_cids | pkt_target_cids
        all_avoid_pts = visible_teammate_pts + pkt_target_pts

        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in communities.values())
        accessible_frontiers = [
            c for c in accessible_cids
            if _effective_node_frontiers(communities, c, valid_fr=valid_fr, has_vfr=has_vfr) > 0
        ]
        raw_local_fr = (
            int(local_frontier_cnt)
            if local_frontier_cnt is not None
            else sum(communities[c]["frontier_count"] for c in accessible_cids)
        )
        eff_valid_fr = int(valid_fr) if valid_fr is not None else raw_local_fr

        # Check geometric CLOSURE_RDV or bilateral RENDEZVOUS triggers
        rdv_allowed = bool(allow_rendezvous and not is_ideal_comm and len(teammate_list) > 0)
        has_unsynced_peer = _has_unsynced_peer(teammate_list, step=step, stale_lag=stale_lag)
        eff_sync_lag = (
            max(int(steps_since_sync), int(stale_lag))
            if stale_lag is not None
            else int(steps_since_sync)
        )
        best_tm = (
            max(
                teammate_list,
                key=lambda tb: (
                    2.0 if tb.get("mode_norm") in ("RENDEZVOUS", "CLOSURE_RDV") else 1.0,
                    float(tb.get("unsynced_gain_lvl", 0)),
                    -float(tb.get("age_steps", 0)),
                ),
            )
            if teammate_list
            else None
        )

        mode = "EXPLORE"
        rendezvous_hub: Optional[int] = None
        selected_cids: List[int] = []
        reason_summary = ""

        if rdv_allowed and eff_valid_fr == 0 and has_unsynced_peer and best_tm is not None:
            hub_cid = _select_bridge_hub(
                curr_cid, best_tm.get("matched_cid"), communities, adj, blocked_cids, accessible_cids=accessible_cids
            )
            mode = "CLOSURE_RDV"
            rendezvous_hub = int(hub_cid)
            selected_cids = [rendezvous_hub]
            reason_summary = f"heuristic_closure_rdv: hub={rendezvous_hub} peer=r{best_tm.get('robot_id', '?')}"
        elif rdv_allowed and allow_mid_rdv and best_tm is not None:
            local_gain_hit = (local_unsynced_gain_lvl is not None and int(local_unsynced_gain_lvl) >= 6)
            local_ratio_hit = (local_unsynced_area_ratio is not None and float(local_unsynced_area_ratio) >= 0.10)
            stale_sync_hit = (eff_sync_lag >= 28 and int(best_tm.get("unsynced_gain_lvl", 0)) >= 3)
            peer_rdv_hit = (
                best_tm.get("mode_norm") in ("RENDEZVOUS", "CLOSURE_RDV")
                and int(best_tm.get("age_steps", 0)) <= 12
                and (
                    eff_sync_lag >= 10
                    or (local_unsynced_gain_lvl is not None and int(local_unsynced_gain_lvl) >= 3)
                    or (local_unsynced_area_ratio is not None and float(local_unsynced_area_ratio) >= 0.05)
                    or int(best_tm.get("unsynced_gain_lvl", 0)) >= 4
                )
            )
            if local_gain_hit or local_ratio_hit or stale_sync_hit or peer_rdv_hit:
                tm_cid = best_tm.get("matched_cid")
                if best_tm.get("mode_norm") in ("RENDEZVOUS", "CLOSURE_RDV") and tm_cid is not None and int(tm_cid) in accessible_set:
                    hub_cid = int(tm_cid)
                else:
                    hub_cid = _select_bridge_hub(
                        curr_cid, tm_cid, communities, adj, blocked_cids, accessible_cids=accessible_cids
                    )
                mode = "RENDEZVOUS"
                rendezvous_hub = int(hub_cid)
                selected_cids = [rendezvous_hub]
                reason_summary = f"heuristic_rdv: hub={rendezvous_hub} peer=r{best_tm.get('robot_id', '?')}"

        if not selected_cids:
            frontier_cids = accessible_frontiers if accessible_frontiers else list(accessible_cids)

            def _score_cid(cid: int) -> float:
                info = communities[cid]
                util = max(float(info["total_utility"]), float(info["frontier_count"]), 1.0)
                d = geo_dists.get(
                    cid,
                    math.hypot(info["centroid"][0] - pos_xy[0], info["centroid"][1] - pos_xy[1]) + 500.0,
                )
                pen = 1.0
                if cid in pkt_target_cids and cid != curr_cid:
                    pen *= 0.25
                elif cid in visible_teammate_cids and cid != curr_cid:
                    pen *= 0.50
                if all_avoid_pts and cid != curr_cid:
                    cx, cy = info["centroid"]
                    min_tm_d = min(math.hypot(cx - tx, cy - ty) for tx, ty in all_avoid_pts)
                    if min_tm_d < 85.0 and d > min_tm_d + 15.0:
                        pen *= 0.55
                return pen * util / (d + self.d0)

            ranked = sorted(frontier_cids, key=_score_cid, reverse=True)
            n_peers = max(len(visible_teammate_pts), len(teammate_list))
            if step <= 1 and n_peers >= 1 and len(ranked) >= 2:
                shift = int(robot_id) % min(len(ranked), n_peers + 1)
                top_k = ranked[: min(len(ranked), n_peers + 1)]
                ranked = top_k[shift:] + top_k[:shift] + ranked[len(top_k):]
            selected_cids = ranked[: min(3, len(ranked))]
            reason_summary = f"heuristic_tsp: cids={selected_cids}, avoided={sorted(all_avoid_cids)}"

        selected_cids, macro_path = _order_and_expand_macro_path(
            curr_cid=curr_cid,
            pos_xy=pos_xy,
            selected_cids=selected_cids,
            communities=communities,
            adj=adj,
            geo_dists=geo_dists,
            frontier_sub_clusters=frontier_sub_clusters,
            blocked_cids=blocked_cids,
            order_tsp=(mode == "EXPLORE"),
        )

        plan = SlowPlan(
            mode=mode,
            target_sequence=selected_cids,
            rendezvous_hub=rendezvous_hub,
            predicted_teammate_cleared=sorted(pkt_target_cids),
            switch_to_rdv_after_first_comm=False,
            reason_summary=reason_summary[:160],
            macro_path=macro_path,
            created_step=int(step),
            fast_behavior="THOROUGH_CLOSURE" if mode == "CLOSURE_RDV" else "BALANCED_SWEEP",
            guidance_confidence=1.0,
        )
        self._robot_state[robot_id] = {
            "plan": plan,
            "next_replan_step": int(step) + self.replan_interval,
        }
        return plan
