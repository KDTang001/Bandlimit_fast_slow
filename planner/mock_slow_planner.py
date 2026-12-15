"""MockSlowPlanner: Fast heuristic + OR-Tools TSP slow planner for RL training (zero LLM calls)."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2


@dataclass
class SlowPlan:
    mode: str  # "EXPLORE" | "RENDEZVOUS"
    target_sequence: List[int]
    rendezvous_hub: Optional[int]
    predicted_teammate_cleared: List[int]
    switch_to_rdv_after_first_comm: bool
    reason_summary: str
    macro_path: List[Tuple[float, float]] = field(default_factory=list)
    created_step: int = 0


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
            communities[cid] = {
                "cid": cid,
                "centroid": (float(centroid[0]), float(centroid[1])),
                "frontier_count": int(obj.get("frontier_count", obj.get("frontiers", 0))),
                "total_utility": float(obj.get("total_utility", obj.get("utility", obj.get("frontier_count", 0)))),
                "visited_ratio": float(obj.get("visited_ratio", 0.0)),
                "is_cleared": bool(obj.get("is_cleared", int(obj.get("frontier_count", 0)) == 0)),
                "member_coords": obj.get("member_coords", []),
            }
        else:
            cid = int(getattr(obj, "cid", key))
            centroid_arr = np.asarray(getattr(obj, "centroid", (0.0, 0.0)), dtype=float)
            f_cnt = int(getattr(obj, "frontier_count", 0))
            communities[cid] = {
                "cid": cid,
                "centroid": (float(centroid_arr[0]), float(centroid_arr[1])),
                "frontier_count": f_cnt,
                "total_utility": float(getattr(obj, "total_utility", f_cnt)),
                "visited_ratio": float(getattr(obj, "visited_ratio", 0.0)),
                "is_cleared": bool(getattr(obj, "is_cleared", f_cnt == 0)),
                "member_coords": getattr(obj, "member_coords", []),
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


def _dijkstra_all(
    start_cid: int, communities: Dict[int, Dict[str, Any]], adj: Dict[int, Dict[int, float]]
) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    dist: Dict[int, float] = {start_cid: 0.0}
    prev: Dict[int, Optional[int]] = {start_cid: None}
    pq: List[Tuple[float, int]] = [(0.0, start_cid)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, {}).items():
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
) -> List[int]:
    if src_cid == dst_cid:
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
            if v in closed:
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

    # Node 0 = start_pos, Nodes 1..m = waypoints, Node m+1 = dummy end (zero-cost sink)
    n_nodes = m + 2
    end_idx = m + 1
    cost_matrix = [[0] * n_nodes for _ in range(n_nodes)]
    all_pts = [start_pos] + list(waypoints)

    for i in range(m + 1):
        for j in range(1, m + 1):
            if i == j:
                cost_matrix[i][j] = 0
            else:
                if pairwise_dist_fn is not None:
                    d = float(pairwise_dist_fn(i, j, all_pts[i], all_pts[j]))
                else:
                    d = math.hypot(all_pts[i][0] - all_pts[j][0], all_pts[i][1] - all_pts[j][1])
                cost_matrix[i][j] = int(round(d * 100.0))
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
    search_params.time_limit.FromMilliseconds(2)

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        # Fallback greedy nearest neighbor
        remaining = list(range(m))
        order = []
        cur = start_pos
        while remaining:
            best_i = min(remaining, key=lambda idx: math.hypot(waypoints[idx][0] - cur[0], waypoints[idx][1] - cur[1]))
            order.append(best_i)
            cur = waypoints[best_i]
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


class MockSlowPlanner:
    """Pure-Python + OR-Tools fast heuristic slow planner (60% explore / 20% random / 20% rdv)."""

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
    ) -> bool:
        state = self._robot_state.get(robot_id)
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
        if plan.mode == "EXPLORE" and communities[target_cid]["frontier_count"] <= 0:
            return True
        return False

    def update(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Sequence[float],
        step: int,
        teammate_beliefs: Optional[Any] = None,
        frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        force_replan: bool = False,
    ) -> SlowPlan:
        """Return cached plan unless cadence T_plan elapsed or current target cleared."""
        if force_replan or self.should_replan(robot_id, community_graph, step):
            return self.plan(
                robot_id=robot_id,
                community_graph=community_graph,
                own_pos=own_pos,
                step=step,
                teammate_beliefs=teammate_beliefs,
                frontier_sub_clusters=frontier_sub_clusters,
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
    ) -> SlowPlan:
        """Compute a fresh SlowPlan via 60/20/20 mixture + OR-Tools open-path TSP."""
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
            )
            t_plan = int(self.rng.integers(self.replan_interval_range[0], self.replan_interval_range[1] + 1))
            self._robot_state[robot_id] = {"plan": empty_plan, "next_replan_step": int(step) + t_plan}
            return empty_plan

        curr_cid = _nearest_community(pos_xy, communities)
        geo_dists, _ = _dijkstra_all(curr_cid, communities, adj)

        # Parse teammate beliefs (from 24-bit packets or direct state dicts)
        teammate_list: List[Dict[str, Any]] = []
        if isinstance(teammate_beliefs, dict):
            for k, v in teammate_beliefs.items():
                if int(k) == int(robot_id):
                    continue
                if isinstance(v, dict):
                    entry = dict(v)
                    entry.setdefault("robot_id", int(k))
                    teammate_list.append(entry)
                else:
                    teammate_list.append(
                        {
                            "robot_id": int(getattr(v, "robot_id", k)),
                            "matched_cid": getattr(v, "matched_cid", getattr(v, "target_cid", None)),
                            "unsynced_gain_lvl": getattr(v, "unsynced_gain_lvl", 0),
                            "pos": getattr(v, "pos", getattr(v, "xy", None)),
                            "mode": getattr(v, "mode", "EXPLORE"),
                        }
                    )
        elif isinstance(teammate_beliefs, (list, tuple)):
            for v in teammate_beliefs:
                if isinstance(v, dict):
                    if int(v.get("robot_id", -1)) != int(robot_id):
                        teammate_list.append(v)

        teammate_target_cids: Set[int] = set()
        for tb in teammate_list:
            mc = tb.get("matched_cid", tb.get("target_cid"))
            if mc is not None and int(mc) in communities:
                teammate_target_cids.add(int(mc))

        frontier_cids = [cid for cid, info in communities.items() if info["frontier_count"] > 0]
        if not frontier_cids:
            frontier_cids = list(communities.keys())

        # Draw mixture branch: 60% heuristic explore, 20% random frontier, 20% active rendezvous
        u_draw = float(self.rng.random())
        mode = "EXPLORE"
        rendezvous_hub: Optional[int] = None
        selected_cids: List[int] = []
        reason_summary = ""

        if u_draw >= 0.80 and len(teammate_list) > 0:
            # 20% Active Rendezvous
            best_tm = max(
                teammate_list,
                key=lambda tb: (
                    float(tb.get("unsynced_gain_lvl", 0)),
                    -float(tb.get("age_steps", 0)),
                ),
            )
            tm_cid = best_tm.get("matched_cid", best_tm.get("target_cid"))
            tm_pos = best_tm.get("pos", best_tm.get("xy"))
            if tm_cid is not None and int(tm_cid) in communities:
                tm_cid = int(tm_cid)
            elif tm_pos is not None:
                tm_cid = _nearest_community((float(tm_pos[0]), float(tm_pos[1])), communities)
            else:
                tm_cid = None

            if tm_cid is not None:
                mode = "RENDEZVOUS"
                path_to_tm = _astar_community_path(curr_cid, tm_cid, communities, adj)
                hub_cid = path_to_tm[len(path_to_tm) // 2] if len(path_to_tm) >= 2 else tm_cid
                rendezvous_hub = int(hub_cid)
                selected_cids = [rendezvous_hub]
                # Optionally chain a nearby frontier community after hub if available
                if tm_cid != rendezvous_hub and communities[tm_cid]["frontier_count"] > 0:
                    selected_cids.append(tm_cid)
                reason_summary = (
                    f"active_rdv: hub={rendezvous_hub} toward r{best_tm.get('robot_id', '?')} "
                    f"(gain={best_tm.get('unsynced_gain_lvl', 0)})"
                )

        if not selected_cids and 0.60 <= u_draw < 0.80:
            # 20% Random Legal Frontier Explore
            reachable_frontiers = [c for c in frontier_cids if c in geo_dists]
            pool = reachable_frontiers if reachable_frontiers else frontier_cids
            k_pick = min(int(self.rng.integers(1, 4)), len(pool))
            chosen = self.rng.choice(pool, size=k_pick, replace=False)
            selected_cids = [int(c) for c in chosen]
            reason_summary = f"random_frontier: cids={selected_cids}"

        if not selected_cids:
            # 60% Heuristic Rational Explore (and deterministic fallback for active RDV when no teammates)
            unclaimed = [c for c in frontier_cids if c not in teammate_target_cids]
            candidates = unclaimed if unclaimed else frontier_cids

            def _score_cid(cid: int) -> float:
                info = communities[cid]
                util = max(float(info["total_utility"]), float(info["frontier_count"]), 1.0)
                d = geo_dists.get(
                    cid,
                    math.hypot(info["centroid"][0] - pos_xy[0], info["centroid"][1] - pos_xy[1]) + 500.0,
                )
                penalty = 0.35 if cid in teammate_target_cids else 1.0
                return penalty * util / (d + self.d0)

            ranked = sorted(candidates, key=_score_cid, reverse=True)
            k_pick = min(3, len(ranked))
            selected_cids = ranked[:k_pick]
            reason_summary = f"heuristic_explore: cids={selected_cids}, avoided={sorted(teammate_target_cids)}"

        # Order selected_cids via OR-Tools open-path TSP
        if len(selected_cids) >= 2:
            cid_dijk_cache: Dict[int, Dict[int, float]] = {curr_cid: geo_dists}
            for cid in selected_cids:
                cid_dijk_cache[cid], _ = _dijkstra_all(cid, communities, adj)

            def _pair_dist(i: int, j: int, pt_i: Tuple[float, float], pt_j: Tuple[float, float]) -> float:
                src_c = curr_cid if i == 0 else selected_cids[i - 1]
                dst_c = selected_cids[j - 1]
                d_geo = cid_dijk_cache.get(src_c, {}).get(dst_c)
                if d_geo is not None:
                    return d_geo
                return math.hypot(pt_i[0] - pt_j[0], pt_i[1] - pt_j[1]) + 400.0

            wp_coords = [communities[c]["centroid"] for c in selected_cids]
            order = _solve_open_tsp_ortools(pos_xy, wp_coords, pairwise_dist_fn=_pair_dist)
            selected_cids = [selected_cids[idx] for idx in order]

        # Expand ordered target_sequence via A* into macro_path P_g
        macro_path: List[Tuple[float, float]] = []
        cur_node = curr_cid
        for target_cid in selected_cids:
            seg = _astar_community_path(cur_node, target_cid, communities, adj)
            for node_cid in seg:
                pt = communities[node_cid]["centroid"]
                if not macro_path or math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append(pt)
            # Optional OR-Tools TSP ordering over internal frontier sub-clusters within target_cid
            if frontier_sub_clusters and target_cid in frontier_sub_clusters:
                sub_pts = [(float(p[0]), float(p[1])) for p in frontier_sub_clusters[target_cid]]
                if len(sub_pts) >= 2:
                    anchor = macro_path[-1] if macro_path else pos_xy
                    sub_order = _solve_open_tsp_ortools(anchor, sub_pts)
                    sub_pts = [sub_pts[idx] for idx in sub_order]
                for pt in sub_pts:
                    if not macro_path or math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                        macro_path.append(pt)
            cur_node = target_cid

        if not macro_path:
            macro_path = [communities[selected_cids[0]]["centroid"]] if selected_cids else [pos_xy]

        plan = SlowPlan(
            mode=mode,
            target_sequence=selected_cids,
            rendezvous_hub=rendezvous_hub,
            predicted_teammate_cleared=sorted(teammate_target_cids),
            switch_to_rdv_after_first_comm=False,
            reason_summary=reason_summary[:160],
            macro_path=macro_path,
            created_step=int(step),
        )
        t_plan = int(self.rng.integers(self.replan_interval_range[0], self.replan_interval_range[1] + 1))
        self._robot_state[robot_id] = {"plan": plan, "next_replan_step": int(step) + t_plan}
        return plan


class HeuristicSlowPlanner:
    """Pure rule-based greedy/TSP slow planner baseline (Table 5.1: Heuristic-FS).

    Strictly zero LLM, zero 24-bit narrowband ToM packets, and zero active slow-RDV:
    - Uses only robot i's local community graph G_{g,i} plus currently HIGH_BW-connected
      teammates' positions (`known_teammate_positions`, None when disconnected).
    - Under ideal communication (all teammates HIGH_BW-connected), avoids currently
      occupied teammate communities and applies deterministic start-room tie-breaking.
    - Under disconnection, has no teammate intent prediction (ToM) and greedily selects
      local utility/distance frontier communities ordered via OR-Tools open-path TSP.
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
    ) -> bool:
        state = self._robot_state.get(robot_id)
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
        if communities[target_cid]["frontier_count"] <= 0:
            return True
        return False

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
    ) -> SlowPlan:
        """Return cached greedy/TSP plan unless cadence elapsed or lead target cleared."""
        del teammate_beliefs  # Strictly ignores 24-bit narrowband ToM packets
        if force_replan or self.should_replan(robot_id, community_graph, step):
            return self.plan(
                robot_id=robot_id,
                community_graph=community_graph,
                own_pos=own_pos,
                step=step,
                frontier_sub_clusters=frontier_sub_clusters,
                known_teammate_positions=known_teammate_positions,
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
    ) -> SlowPlan:
        """Greedy utility/distance community selection + OR-Tools open-path TSP (EXPLORE only)."""
        del teammate_beliefs  # Strictly no 24-bit narrowband ToM packets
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
            )
            self._robot_state[robot_id] = {
                "plan": empty_plan,
                "next_replan_step": int(step) + self.replan_interval,
            }
            return empty_plan

        curr_cid = _nearest_community(pos_xy, communities)
        geo_dists, _ = _dijkstra_all(curr_cid, communities, adj)

        # Only currently HIGH_BW-connected teammate positions are visible (None when disconnected)
        visible_teammate_cids: Set[int] = set()
        visible_teammate_pts: List[Tuple[float, float]] = []
        if known_teammate_positions is not None:
            for k, kp in enumerate(known_teammate_positions):
                if k == int(robot_id) or kp is None:
                    continue
                tx, ty = float(kp[0]), float(kp[1])
                visible_teammate_pts.append((tx, ty))
                visible_teammate_cids.add(_nearest_community((tx, ty), communities))

        frontier_cids = [cid for cid, info in communities.items() if info["frontier_count"] > 0]
        if not frontier_cids:
            frontier_cids = list(communities.keys())

        def _score_cid(cid: int) -> float:
            info = communities[cid]
            util = max(float(info["total_utility"]), float(info["frontier_count"]), 1.0)
            d = geo_dists.get(
                cid,
                math.hypot(info["centroid"][0] - pos_xy[0], info["centroid"][1] - pos_xy[1]) + 500.0,
            )
            # Only penalize communities currently occupied by a HIGH_BW-visible teammate
            pen = 0.55 if (cid in visible_teammate_cids and cid != curr_cid) else 1.0
            if visible_teammate_pts and cid != curr_cid:
                cx, cy = info["centroid"]
                min_tm_d = min(math.hypot(cx - tx, cy - ty) for tx, ty in visible_teammate_pts)
                if min_tm_d < 70.0 and d > min_tm_d + 20.0:
                    pen *= 0.65
            return pen * util / (d + self.d0)

        ranked = sorted(frontier_cids, key=_score_cid, reverse=True)
        # Under continuous high-BW visibility at step 0, disperse start choices across visible peers
        if step <= 1 and len(visible_teammate_pts) >= 1 and len(ranked) >= 2:
            shift = int(robot_id) % min(len(ranked), len(visible_teammate_pts) + 1)
            top_k = ranked[: min(len(ranked), len(visible_teammate_pts) + 1)]
            ranked = top_k[shift:] + top_k[:shift] + ranked[len(top_k):]

        selected_cids = ranked[: min(3, len(ranked))]

        if len(selected_cids) >= 2:
            cid_dijk_cache: Dict[int, Dict[int, float]] = {curr_cid: geo_dists}
            for cid in selected_cids:
                cid_dijk_cache[cid], _ = _dijkstra_all(cid, communities, adj)

            def _pair_dist(i: int, j: int, pt_i: Tuple[float, float], pt_j: Tuple[float, float]) -> float:
                src_c = curr_cid if i == 0 else selected_cids[i - 1]
                dst_c = selected_cids[j - 1]
                d_geo = cid_dijk_cache.get(src_c, {}).get(dst_c)
                if d_geo is not None:
                    return d_geo
                return math.hypot(pt_i[0] - pt_j[0], pt_i[1] - pt_j[1]) + 400.0

            wp_coords = [communities[c]["centroid"] for c in selected_cids]
            order = _solve_open_tsp_ortools(pos_xy, wp_coords, pairwise_dist_fn=_pair_dist)
            selected_cids = [selected_cids[idx] for idx in order]

        macro_path: List[Tuple[float, float]] = []
        cur_node = curr_cid
        for target_cid in selected_cids:
            seg = _astar_community_path(cur_node, target_cid, communities, adj)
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
            cur_node = target_cid

        if not macro_path:
            macro_path = [communities[selected_cids[0]]["centroid"]] if selected_cids else [pos_xy]

        plan = SlowPlan(
            mode="EXPLORE",
            target_sequence=selected_cids,
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary=f"heuristic_tsp: cids={selected_cids}",
            macro_path=macro_path,
            created_step=int(step),
        )
        self._robot_state[robot_id] = {
            "plan": plan,
            "next_replan_step": int(step) + self.replan_interval,
        }
        return plan
