"""LLMSlowPlanner: Asynchronous vLLM Slow-Loop Strategic Planner (R3).

Features:
- Pydantic v2 `SlowPlanSchema` with vLLM `guided_json` structured output.
- Graph-to-Text compact JSON prompt builder calibrated to `[600, 1000]` Qwen2.5
  tokens from `step=0` (<10 communities, 0 memories) through full 25-community graphs.
- Non-blocking async inference via `aiohttp` inside a dedicated background event-loop
  thread (`submit_plan_request` < 1 ms, `poll_completed_plan` atomic swap).
- Reachability validation & deterministic repair against decentralized community graph
  `G_{g,i}`, plus OR-Tools open-path TSP + A* macro path `P_g` generation.
- Deterministic runtime state machine for `switch_to_rdv_after_first_comm` and
  `allow_rendezvous=False` ablation support (`w/o Slow-RDV`).
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import heapq
import json
import math
import os
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import aiohttp
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from pydantic import BaseModel, Field, ValidationError


class SlowPlanSchema(BaseModel):
    predicted_teammate_cleared: List[int] = Field(default_factory=list)
    mode: Literal["EXPLORE", "RENDEZVOUS"]
    target_sequence: List[int] = Field(..., min_length=1, max_length=3)
    rendezvous_hub: Optional[int] = Field(default=None)
    switch_to_rdv_after_first_comm: bool = Field(default=False)
    reason_summary: str = Field(..., max_length=160)


@dataclass
class SlowPlanResult:
    robot_id: int
    request_id: int
    plan: SlowPlanSchema
    raw_plan: SlowPlanSchema
    repaired: bool
    macro_path: List[Tuple[float, float]]
    ordered_target_cids: List[int]
    target_community_id: int
    mode: str
    i_rdv: float
    async_llm_latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    used_fallback: bool = False
    error_message: str = ""
    raw_response_text: str = ""


@dataclass
class RobotPlanRuntimeState:
    robot_id: int
    mode: str = "EXPLORE"
    i_rdv: float = 0.0
    target_sequence: List[int] = field(default_factory=list)
    rendezvous_hub: Optional[int] = None
    awaiting_first_comm_switch: bool = False
    macro_path: List[Tuple[float, float]] = field(default_factory=list)
    adopted_step: int = -1
    plan_version: int = 0


_SYSTEM_PROMPT = (
    "Decentralized Strategic Slow Planner for one bandwidth-limited robot using local G_g (<=25 regions), 24-bit packets, and FIFO memories.\n"
    "communities:[cid,dist,frontiers,vis,clm,adj]; teammate_beliefs{rid,mode,cid,gain_lvl,eta,age}.\n"
    "1. ToM: infer predicted_teammate_cleared from teammate_beliefs & reflection_memories (never mark 'unclr' cids done).\n"
    "2. EXPLORE: chain 2..3 cids (1 if only 1) from top free_frontier_cids (unclaimed, low dist, high frontiers, away from teammate branches).\n"
    "3. RDV: follow rdv_signal ('IMMEDIATE_RDV'->mode='RENDEZVOUS',hub=rdv_hub_hint; 'SWITCH_ON_COMM'->mode='EXPLORE',switch_to_rdv_after_first_comm=true,hub=rdv_hub_hint; 'EXPLORE_ONLY'->mode='EXPLORE',switch=false,hub=null).\n"
    '4. All cids must exist in communities; reason_summary<=35 chars. Output strict JSON only: '
    '{"predicted_teammate_cleared":[int],"mode":"EXPLORE"|"RENDEZVOUS","target_sequence":[int],"rendezvous_hub":int|null,"switch_to_rdv_after_first_comm":bool,"reason_summary":"str"}.'
)


def _is_local_base_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except Exception:
        return True
    return host in ("", "localhost", "127.0.0.1", "0.0.0.0", "::1")


def _coerce_int_cid(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, float):
        return int(round(val))
    s = str(val).strip()
    m = re.search(r"-?\d+", s)
    return int(m.group(0)) if m else None

_RECLAIM_RE = re.compile(r"C(\d+)\s+unclr", re.IGNORECASE)
_CONFIRMED_CLR_RE = re.compile(r"C(\d+)\s+clr\b", re.IGNORECASE)


def _parse_reflection_hints(
    reflection_memories: Optional[Sequence[str]],
) -> Tuple[Set[int], Set[int]]:
    """Extract Event-B ToM calibration cid hints ('C<id> unclr' / 'C<id> clr') from FIFO memories."""
    reclaim_cids: Set[int] = set()
    confirmed_cleared: Set[int] = set()
    for mem in (reflection_memories or []):
        s = str(mem)
        for m in _RECLAIM_RE.finditer(s):
            reclaim_cids.add(int(m.group(1)))
        for m in _CONFIRMED_CLR_RE.finditer(s):
            confirmed_cleared.add(int(m.group(1)))
    confirmed_cleared -= reclaim_cids
    return reclaim_cids, confirmed_cleared

_STEP0_PROTOCOL_HINT = (
    "Strategic checklist: (1) Prioritize reachable communities with frontiers>0 and low "
    "visited ratio near your current region; (2) Avoid duplicating communities already "
    "targeted by active teammates; (3) Early at step=0 when rdv_signal='EXPLORE_ONLY' "
    "and no teammates exist, explore adjacent expanding frontiers with rendezvous_hub=null; "
    "(4) When reflection_memories report ToM underestimation or communication blackout, "
    "avoid assuming uncleared remote areas are done and prepare rendezvous on sync."
)


def _approx_qwen_tokens(text: str) -> int:
    """Calibrated Qwen2.5 BPE token estimator (1 token/digit + BPE word/punct estimate)."""
    if not text:
        return 0
    digits = sum(1 for ch in text if ch.isdigit())
    non_digit = re.sub(r"\d", " ", text)
    toks = digits
    for tok in re.findall(r"[A-Za-z_]+|[^\sA-Za-z_]+", non_digit):
        if tok.replace("_", "").isalpha():
            toks += max(1, (len(tok) + 5) // 6)
        else:
            toks += max(1, (len(tok) + 2) // 3)
    return toks


def _extract_graph_structures(
    community_graph: Any,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, List[int]]]:
    """Extract normalized community dict and adjacency list from any CommunityGraph/dict/list."""
    comms: Dict[int, Dict[str, Any]] = {}
    adj: Dict[int, List[int]] = {}

    if community_graph is None:
        return comms, adj

    # Extract nodes
    raw_nodes: Iterable[Any]
    if hasattr(community_graph, "communities") and isinstance(
        community_graph.communities, dict
    ):
        raw_nodes = community_graph.communities.values()
    elif hasattr(community_graph, "nodes") and isinstance(community_graph.nodes, dict):
        raw_nodes = community_graph.nodes.values()
    elif isinstance(community_graph, dict) and "communities" in community_graph:
        c_obj = community_graph["communities"]
        raw_nodes = c_obj.values() if isinstance(c_obj, dict) else c_obj
    elif isinstance(community_graph, dict):
        raw_nodes = community_graph.values()
    elif isinstance(community_graph, (list, tuple)):
        raw_nodes = community_graph
    else:
        raw_nodes = []

    for idx, item in enumerate(raw_nodes):
        if isinstance(item, dict):
            cid = int(item.get("cid", item.get("id", idx)))
            centroid = item.get("centroid", item.get("xy", (0.0, 0.0)))
            frontiers = int(item.get("frontier_count", item.get("frontiers", 0)))
            visited = float(item.get("visited_ratio", item.get("v", 0.0)))
            utility = float(item.get("total_utility", item.get("utility", frontiers)))
            neighbors = item.get("adj_cids", item.get("neighbors", []))
        else:
            cid = int(getattr(item, "cid", getattr(item, "id", idx)))
            centroid = getattr(item, "centroid", (0.0, 0.0))
            frontiers = int(getattr(item, "frontier_count", 0))
            visited = float(getattr(item, "visited_ratio", 0.0))
            utility = float(getattr(item, "total_utility", float(frontiers)))
            neighbors = getattr(item, "adj_cids", getattr(item, "neighbors", []))

        arr = np.asarray(centroid, dtype=np.float64).reshape(-1)
        cx = float(arr[0]) if arr.size >= 1 else 0.0
        cy = float(arr[1]) if arr.size >= 2 else 0.0
        comms[cid] = {
            "cid": cid,
            "centroid": (cx, cy),
            "frontier_count": frontiers,
            "visited_ratio": visited,
            "total_utility": utility,
        }
        adj[cid] = [int(n) for n in (neighbors or []) if int(n) != cid]

    # Extract edges if present on container
    raw_edges = None
    if hasattr(community_graph, "edges"):
        raw_edges = community_graph.edges
    elif hasattr(community_graph, "adj"):
        raw_edges = community_graph.adj
    elif isinstance(community_graph, dict) and "edges" in community_graph:
        raw_edges = community_graph["edges"]

    if isinstance(raw_edges, dict):
        for u_raw, nbrs in raw_edges.items():
            u = int(u_raw)
            if u not in comms:
                continue
            if isinstance(nbrs, dict):
                v_list = [int(v) for v in nbrs.keys()]
            else:
                v_list = [int(v) for v in nbrs]
            for v in v_list:
                if v in comms and v != u:
                    if v not in adj[u]:
                        adj[u].append(v)
                    if u not in adj[v]:
                        adj[v].append(u)
    elif isinstance(raw_edges, (list, tuple, set)):
        for edge in raw_edges:
            if len(edge) >= 2:
                u, v = int(edge[0]), int(edge[1])
                if u in comms and v in comms and u != v:
                    if v not in adj[u]:
                        adj[u].append(v)
                    if u not in adj[v]:
                        adj[v].append(u)

    # Check networkx graph attribute if present
    nx_g = getattr(community_graph, "graph", None)
    if nx_g is not None and hasattr(nx_g, "edges"):
        for u_raw, v_raw in nx_g.edges():
            u, v = int(u_raw), int(v_raw)
            if u in comms and v in comms and u != v:
                if v not in adj[u]:
                    adj[u].append(v)
                if u not in adj[v]:
                    adj[v].append(u)

    # Ensure deterministic sorted adjacency
    for cid in list(adj.keys()):
        adj[cid] = sorted({v for v in adj[cid] if v in comms and v != cid})

    return comms, adj


def _bfs_reachable(start_cid: Optional[int], comms: Dict[int, Any], adj: Dict[int, List[int]]) -> Set[int]:
    if not comms:
        return set()
    if start_cid is None or start_cid not in comms:
        return set(comms.keys())
    # If graph has no edges at all yet (early episode), treat all communities as reachable
    if not any(adj.get(c) for c in comms):
        return set(comms.keys())
    visited: Set[int] = {start_cid}
    q: deque[int] = deque([start_cid])
    while q:
        cur = q.popleft()
        for nbr in adj.get(cur, []):
            if nbr in comms and nbr not in visited:
                visited.add(nbr)
                q.append(nbr)
    return visited


def _astar_on_global_graph(
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    global_graph: Any,
) -> Optional[List[Tuple[float, float]]]:
    """Run A* on local global_graph (native Graph or networkx.Graph) between nearest nodes."""
    if global_graph is None:
        return None

    # Support native graph.Graph (nodes set + edges dict[node, dict[to_node, Edge]])
    # and networkx.Graph
    if hasattr(global_graph, "nodes") and hasattr(global_graph, "edges"):
        nodes_obj = global_graph.nodes
        if callable(nodes_obj):
            nodes_list = list(nodes_obj())
            is_nx = True
        else:
            nodes_list = list(nodes_obj)
            is_nx = False
    else:
        return None

    if not nodes_list:
        return None

    coords = np.asarray(nodes_list, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        return None

    s_idx = int(np.argmin(np.sum((coords[:, :2] - np.asarray(start_xy)) ** 2, axis=1)))
    g_idx = int(np.argmin(np.sum((coords[:, :2] - np.asarray(goal_xy)) ** 2, axis=1)))
    s_node = tuple(nodes_list[s_idx])
    g_node = tuple(nodes_list[g_idx])

    if s_node == g_node:
        return [(float(s_node[0]), float(s_node[1]))]

    def _neighbors(u: Tuple[Any, ...]) -> Iterable[Tuple[Tuple[Any, ...], float]]:
        if is_nx:
            for v, data in global_graph[u].items():
                vt = tuple(v)
                w = float(data.get("weight", data.get("length", math.hypot(vt[0] - u[0], vt[1] - u[1]))))
                yield vt, w
        else:
            for v, edge in global_graph.edges.get(u, {}).items():
                vt = tuple(v)
                w = float(getattr(edge, "length", math.hypot(vt[0] - u[0], vt[1] - u[1])))
                yield vt, w

    pq: List[Tuple[float, Tuple[Any, ...]]] = [(0.0, s_node)]
    g_cost: Dict[Tuple[Any, ...], float] = {s_node: 0.0}
    parent: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {s_node: s_node}
    closed: Set[Tuple[Any, ...]] = set()

    while pq:
        _, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        if cur == g_node:
            path: List[Tuple[float, float]] = []
            node = cur
            while parent[node] != node:
                path.append((float(node[0]), float(node[1])))
                node = parent[node]
            path.append((float(s_node[0]), float(s_node[1])))
            path.reverse()
            return path
        closed.add(cur)
        for nxt, w in _neighbors(cur):
            if nxt in closed:
                continue
            cand = g_cost[cur] + w
            if cand < g_cost.get(nxt, float("inf")):
                g_cost[nxt] = cand
                parent[nxt] = cur
                h = math.hypot(g_node[0] - nxt[0], g_node[1] - nxt[1])
                heapq.heappush(pq, (cand + h, nxt))
    return None


def _dijkstra_community_dists(
    start_cid: Optional[int],
    comms: Dict[int, Dict[str, Any]],
    adj: Dict[int, List[int]],
) -> Dict[int, float]:
    """Compute exact shortest geodesic distances on G_{g,i} from start_cid."""
    if start_cid is None or start_cid not in comms:
        return {}
    pq: List[Tuple[float, int]] = [(0.0, start_cid)]
    dist: Dict[int, float] = {start_cid: 0.0}
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        ux, uy = comms[u]["centroid"]
        for v in adj.get(u, []):
            if v not in comms:
                continue
            vx, vy = comms[v]["centroid"]
            w = math.hypot(vx - ux, vy - uy)
            nd = d + max(w, 1e-3)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _shortest_community_path(
    start_cid: int,
    goal_cid: int,
    comms: Dict[int, Dict[str, Any]],
    adj: Dict[int, List[int]],
) -> List[int]:
    if start_cid == goal_cid:
        return [start_cid]
    if start_cid not in comms or goal_cid not in comms:
        return [goal_cid] if goal_cid in comms else []
    pq: List[Tuple[float, int]] = [(0.0, start_cid)]
    dist: Dict[int, float] = {start_cid: 0.0}
    parent: Dict[int, int] = {start_cid: start_cid}
    while pq:
        d, u = heapq.heappop(pq)
        if u == goal_cid:
            out: List[int] = []
            cur = u
            while parent[cur] != cur:
                out.append(cur)
                cur = parent[cur]
            out.append(start_cid)
            out.reverse()
            return out
        if d > dist.get(u, float("inf")):
            continue
        ux, uy = comms[u]["centroid"]
        for v in adj.get(u, []):
            if v not in comms:
                continue
            vx, vy = comms[v]["centroid"]
            w = math.hypot(vx - ux, vy - uy)
            nd = d + max(w, 1e-3)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return [start_cid, goal_cid]


class _AsyncLoopThread:
    """Dedicated daemon thread running an asyncio loop + persistent aiohttp session."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._session: Optional[aiohttp.ClientSession] = None
        self._thread = threading.Thread(target=self._run, name="LLMSlowPlannerLoop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=16)
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    def submit(self, coro: Any) -> Future:
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def close(self) -> None:
        async def _shutdown() -> None:
            if self._session is not None and not self._session.closed:
                await self._session.close()

        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_shutdown(), self._loop)
            try:
                fut.result(timeout=2.0)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2.0)


def _strip_xgrammar_unsupported(obj: Any) -> Any:
    """Remove JSON-schema length/item bounds that cause xgrammar->outlines 28s fallback."""
    if isinstance(obj, dict):
        skip_keys = {"minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum"}
        return {
            k: _strip_xgrammar_unsupported(v)
            for k, v in obj.items()
            if k not in skip_keys
        }
    if isinstance(obj, list):
        return [_strip_xgrammar_unsupported(x) for x in obj]
    return obj


class LLMSlowPlanner:
    """Async vLLM Slow Planner with Graph-to-Text JSON prompt and OR-Tools TSP."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        timeout_sec: float = 8.0,
        temperature: float = 0.1,
        max_tokens: int = 140,
        allow_rendezvous: bool = True,
        token_budget_min: int = 600,
        token_budget_max: int = 1000,
        use_guided_json: bool = True,
        or_tools_time_limit_ms: int = 5,
        config: Optional[Any] = None,
        api_key: Optional[str] = None,
        enable_tom_packet: bool = True,
    ) -> None:
        if config is not None:
            base_url = str(getattr(config, "vllm_base_url", base_url))
            model_name = str(getattr(config, "model_name", model_name))
            timeout_sec = float(getattr(config, "request_timeout_s", timeout_sec))
            temperature = float(getattr(config, "temperature", temperature))
            max_tokens = int(getattr(config, "max_tokens", max_tokens))
            token_budget_min = int(getattr(config, "prompt_token_min", token_budget_min))
            token_budget_max = int(getattr(config, "prompt_token_max", token_budget_max))
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_sec = float(timeout_sec)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.allow_rendezvous = bool(allow_rendezvous)
        self.enable_tom_packet = bool(enable_tom_packet)
        self.token_budget_min = int(token_budget_min)
        self.token_budget_max = int(token_budget_max)
        self._is_local = _is_local_base_url(self.base_url)
        self.use_guided_json = bool(use_guided_json) and self._is_local
        if api_key is not None:
            self.api_key = str(api_key).strip()
        elif not self._is_local:
            self.api_key = (
                os.environ.get("LLM_API_KEY")
                or os.environ.get("DEEPSEEK_API_KEY")
                or ""
            ).strip()
        else:
            self.api_key = ""
        self.or_tools_time_limit_ms = int(or_tools_time_limit_ms)

        self._schema = SlowPlanSchema.model_json_schema()
        self._guided_schema = _strip_xgrammar_unsupported(self._schema)
        self._loop_thread = _AsyncLoopThread()
        self._lock = threading.Lock()
        self._next_request_id = 0
        self._inflight: Dict[int, Dict[str, Any]] = {}
        self._runtime_states: Dict[int, RobotPlanRuntimeState] = {}

    # ------------------------------------------------------------------
    # Graph-to-Text Prompt Construction & Token Budget Enforcement [600, 1000]
    # ------------------------------------------------------------------
    @staticmethod
    def _select_top_communities(
        comms: Dict[int, Dict[str, Any]],
        curr_cid: Optional[int],
        own_pos: Tuple[float, float],
        teammate_cids: Set[int],
        max_count: int,
    ) -> List[Dict[str, Any]]:
        """Prioritize curr_cid, frontier-bearing, teammate-matched, and nearby communities."""
        if len(comms) <= max_count:
            items = list(comms.values())
            items.sort(key=lambda c: c["cid"])
            return items

        def _priority(c: Dict[str, Any]) -> Tuple[int, float, int]:
            cid = c["cid"]
            is_curr = 1 if cid == curr_cid else 0
            has_front = 1 if c["frontier_count"] > 0 else 0
            is_mate = 1 if cid in teammate_cids else 0
            cx, cy = c["centroid"]
            dist = math.hypot(cx - own_pos[0], cy - own_pos[1])
            tier = 3 * is_curr + 2 * has_front + is_mate
            return (-tier, dist, cid)

        ranked = sorted(comms.values(), key=_priority)[:max_count]
        ranked.sort(key=lambda c: c["cid"])
        return ranked

    def build_messages(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
        reflection_memories: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, str]]:
        comms, adj = _extract_graph_structures(community_graph)
        curr_cid = self_state.get("curr_cid")
        if curr_cid is not None:
            curr_cid = int(curr_cid)
        own_pos_raw = self_state.get("own_pos", (0.0, 0.0))
        own_pos = (float(own_pos_raw[0]), float(own_pos_raw[1]))

        mates_iter = (
            teammate_beliefs.values()
            if isinstance(teammate_beliefs, dict)
            else (teammate_beliefs or [])
        )
        rid_int = int(self_state.get("robot_id", 0))
        mates_clean: List[Dict[str, Any]] = []
        teammate_cids: Set[int] = set()
        claim_counts: Dict[int, int] = {}
        lower_id_claims: Set[int] = set()
        mate_1hop_nbrs: Set[int] = set()
        mate_branch_anchors: List[Tuple[float, float, float, int]] = []  # (wx, wy, fresh_w, rid)
        for m in list(mates_iter)[:5]:
            mcid = m.get("matched_cid", m.get("cid"))
            age_val = int(m.get("age", m.get("age_steps", 0)))
            m_rid = int(m.get("rid", m.get("robot_id", 0)))
            m_mode = str(m.get("mode", "EXPLORE")).upper()
            if mcid is not None:
                mc_i = int(mcid)
                teammate_cids.add(mc_i)
                if age_val <= 25 and m_mode == "EXPLORE":
                    claim_counts[mc_i] = claim_counts.get(mc_i, 0) + 1
                    if m_rid < rid_int:
                        lower_id_claims.add(mc_i)
                    if mc_i != curr_cid:
                        for nbr in adj.get(mc_i, []):
                            if nbr != curr_cid:
                                mate_1hop_nbrs.add(int(nbr))
            # Extract dequantized 24-bit (wx, wy) target anchor for branch repulsion (zero extra bits)
            if age_val <= 25 and m_mode == "EXPLORE":
                wx_val = m.get("wx")
                wy_val = m.get("wy")
                if wx_val is None or wy_val is None:
                    tc = m.get("target_coord")
                    if tc is not None and len(tc) >= 2:
                        wx_val, wy_val = tc[0], tc[1]
                    elif mcid is not None and int(mcid) in comms:
                        wx_val, wy_val = comms[int(mcid)]["centroid"]
                if wx_val is not None and wy_val is not None:
                    fresh_w = 1.0 / (1.0 + 0.05 * float(max(0, age_val)))
                    mate_branch_anchors.append((float(wx_val), float(wy_val), fresh_w, m_rid))
            mates_clean.append(
                {
                    "rid": m_rid,
                    "mode": m_mode,
                    "cid": None if mcid is None else int(mcid),
                    "gain_lvl": int(m.get("gain_lvl", m.get("unsynced_gain_lvl", 0))),
                    "eta": int(m.get("eta", m.get("eta_bucket", 0))),
                    "age": age_val,
                }
            )

        # Decentralized geodesic distances on G_{g,i} from curr_cid
        geo_dists = _dijkstra_community_dists(curr_cid, comms, adj)

        def _comm_dist(cid: int) -> float:
            if cid in geo_dists:
                return float(geo_dists[cid])
            cx, cy = comms[cid]["centroid"]
            return float(math.hypot(cx - own_pos[0], cy - own_pos[1]))

        mems_clean = [str(x)[:30] for x in (reflection_memories or [])][-5:]
        reclaim_cids, _ = _parse_reflection_hints(mems_clean)
        step_val = int(self_state.get("step", 0))
        last_sync_val = int(self_state.get("last_sync_step", 0))
        unsynced_val = int(self_state.get("unsynced_gain", 0))
        delta_m_min_val = max(1, int(self_state.get("delta_m_min", 1500)))
        steps_since_sync = max(0, step_val - last_sync_val)
        gain_ratio = round(float(unsynced_val) / float(delta_m_min_val), 2)
        curr_mode = str(self_state.get("mode", "EXPLORE")).upper()
        is_ideal_comm = bool(self_state.get("is_ideal_comm", False))

        # Compute opportunistic midpoint bottleneck hub toward nearest fresh high-gain teammate
        reachable = _bfs_reachable(curr_cid, comms, adj)
        best_mate_cid: Optional[int] = None
        best_mate_dist = float("inf")
        best_mate_gain = 0
        best_mate_age = 999
        best_mate_rdv = False
        best_mate_score = -1.0
        for m in mates_clean:
            mc = m["cid"]
            age_m = int(m["age"])
            if mc is None or mc not in reachable or mc not in comms or age_m > 25:
                continue
            d_m = _comm_dist(mc)
            g_m = float(m["gain_lvl"])
            is_m_rdv = str(m["mode"]).upper() == "RENDEZVOUS"
            fresh_w = 1.0 / (1.0 + 0.04 * float(age_m))
            score = fresh_w * (2.0 if is_m_rdv else 1.0) * (g_m + 1.0) / (d_m + 120.0)
            if score > best_mate_score:
                best_mate_score = score
                best_mate_cid = mc
                best_mate_dist = d_m
                best_mate_gain = int(m["gain_lvl"])
                best_mate_age = age_m
                best_mate_rdv = is_m_rdv

        rdv_hub_hint: Optional[int] = None
        if best_mate_cid is not None:
            if best_mate_rdv:
                # Teammate is already in RENDEZVOUS mode broadcasting the agreed hub H in its 24-bit packet
                rdv_hub_hint = best_mate_cid
            elif curr_cid is not None and curr_cid in comms:
                hop_path = _shortest_community_path(curr_cid, best_mate_cid, comms, adj)
                if len(hop_path) >= 3:
                    mid_idx = len(hop_path) // 2
                    cand_hops = hop_path[max(1, mid_idx - 1) : min(len(hop_path), mid_idx + 2)]
                    # Prefer central high-degree bottleneck hub near midpoint
                    rdv_hub_hint = int(max(cand_hops, key=lambda hc: (len(adj.get(hc, [])), -abs(hop_path.index(hc) - mid_idx))))
                elif len(hop_path) == 2:
                    rdv_hub_hint = int(hop_path[1])
                else:
                    rdv_hub_hint = best_mate_cid
            else:
                rdv_hub_hint = best_mate_cid

        unclaimed_fr_dists = [
            _comm_dist(c)
            for c in reachable
            if c in comms and comms[c]["frontier_count"] > 0 and claim_counts.get(c, 0) == 0
        ]
        min_unclaimed_fr_dist = min(unclaimed_fr_dists) if unclaimed_fr_dists else float("inf")

        if not self.allow_rendezvous or curr_mode == "RENDEZVOUS" or is_ideal_comm:
            rdv_signal = "EXPLORE_ONLY"
            rdv_hub_hint = None
        elif (
            # Bilateral RDV responder: meet a nearby teammate already broadcasting mode=RENDEZVOUS at its hub H
            best_mate_cid is not None
            and best_mate_rdv
            and best_mate_age <= 12
            and steps_since_sync >= 10
            and unsynced_val >= 2500
            and gain_ratio >= 0.75
            and best_mate_dist <= 250.0
        ):
            rdv_signal = "IMMEDIATE_RDV"
        elif (
            best_mate_cid is not None
            and best_mate_age <= 18
            and best_mate_gain >= 2
            and unsynced_val >= 8500
            and steps_since_sync >= 28
            and gain_ratio >= 2.2
            and best_mate_dist <= 190.0
            and min_unclaimed_fr_dist >= 110.0
        ):
            rdv_signal = "IMMEDIATE_RDV"
        elif (
            # Large-scale mutual opportunistic sync: require meaningful physical unsynced area
            # (>=10000 cells, ~2+ rooms rather than 1 sensor disk) on self and gain_lvl>=2 on peer.
            best_mate_cid is not None
            and best_mate_age <= 22
            and best_mate_gain >= 2
            and steps_since_sync >= 16
            and gain_ratio >= 1.2
            and unsynced_val >= 10000
            and best_mate_dist <= 210.0
        ):
            rdv_signal = "SWITCH_ON_COMM"
        else:
            rdv_signal = "EXPLORE_ONLY"
            rdv_hub_hint = None

        compact_self = {
            "robot_id": rid_int,
            "curr_cid": curr_cid,
            "mode": curr_mode,
            "unsynced_gain": unsynced_val,
            "delta_m_min": delta_m_min_val,
            "gain_ratio": gain_ratio,
            "steps_since_sync": steps_since_sync,
            "rdv_signal": rdv_signal,
            "rdv_hub_hint": rdv_hub_hint,
            "step": step_val,
        }

        # Compute top decentralized unclaimed reachable frontier candidates
        # using local G_{g,i} geodesic distance, 24-bit packet branch repulsion, and Event-B calibration.
        unclaimed_fr = [
            c for c in reachable
            if c in comms and comms[c]["frontier_count"] > 0 and claim_counts.get(c, 0) == 0
        ]
        cand_pool = unclaimed_fr if unclaimed_fr else [
            c for c in reachable if c in comms and comms[c]["frontier_count"] > 0
        ]

        def _branch_score(cid: int) -> float:
            d_own = _comm_dist(cid)
            base = float(comms[cid]["frontier_count"] + 1.0) / (d_own + 80.0)
            if cid in lower_id_claims:
                base *= 0.15
            elif claim_counts.get(cid, 0) > 0:
                base *= 0.30
            if mate_branch_anchors and cid != curr_cid and d_own >= 90.0:
                cx, cy = comms[cid]["centroid"]
                rep_mult = 1.0
                if cid in mate_1hop_nbrs and len(cand_pool) > 1:
                    rep_mult *= 0.72
                for wx, wy, fw, m_rid in mate_branch_anchors:
                    d_anchor = math.hypot(cx - wx, cy - wy)
                    if d_anchor < 130.0:
                        # Stronger repulsion from lower-ID teammates' branches
                        strength = (0.45 if m_rid < rid_int else 0.30) * fw
                        closeness = 1.0 - (d_anchor / 130.0)
                        rep_mult *= max(0.35, 1.0 - strength * closeness)
                base *= rep_mult
            return base

        cand_pool.sort(key=_branch_score, reverse=True)
        # Break initial launch symmetry from shared start room only when team ToM coordination is enabled
        if self.enable_tom_packet and len(cand_pool) >= 2 and step_val <= 2 and not claim_counts:
            shift = rid_int % min(len(cand_pool), 5)
            top_k = cand_pool[: min(len(cand_pool), 5)]
            cand_pool = top_k[shift:] + top_k[:shift] + cand_pool[len(top_k):]
        free_frontier_cids = cand_pool[:6]

        def _render_user(max_comms: int, include_hint: bool, adj_cap: int = 4) -> str:
            selected = self._select_top_communities(
                comms=comms,
                curr_cid=curr_cid,
                own_pos=own_pos,
                teammate_cids=teammate_cids,
                max_count=max_comms,
            )
            kept_ids = {c["cid"] for c in selected}
            comm_rows = []
            for c in selected:
                cid = c["cid"]
                nbrs = [n for n in adj.get(cid, []) if n in kept_ids][:adj_cap]
                comm_rows.append(
                    [
                        cid,
                        int(round(_comm_dist(cid))),
                        int(c["frontier_count"]),
                        round(float(c["visited_ratio"]), 1),
                        int(claim_counts.get(cid, 0)),
                        nbrs,
                    ]
                )

            state_obj: Dict[str, Any] = {
                "self_state": compact_self,
                "free_frontier_cids": [c for c in free_frontier_cids if c in kept_ids],
                "communities_schema": ["cid", "dist", "frontiers", "vis", "clm", "adj"],
                "communities": comm_rows,
                "teammate_beliefs": mates_clean,
                "reflection_memories": mems_clean,
            }
            if not self.allow_rendezvous:
                state_obj["constraint"] = "EXPLORE_ONLY_NO_RDV"
            elif rdv_signal == "EXPLORE_ONLY":
                state_obj["constraint"] = "EXPLORE_ONLY"
            state_json = json.dumps(state_obj, separators=(",", ":"), ensure_ascii=False)
            directive = ""
            if rdv_signal == "SWITCH_ON_COMM":
                directive = (
                    f"\nDirective: rdv_signal=SWITCH_ON_COMM; set mode='EXPLORE', "
                    f"switch_to_rdv_after_first_comm=true, and rendezvous_hub={rdv_hub_hint}."
                )
            elif rdv_signal == "IMMEDIATE_RDV":
                directive = (
                    f"\nDirective: rdv_signal=IMMEDIATE_RDV; set mode='RENDEZVOUS', "
                    f"target_sequence=[{rdv_hub_hint}], and rendezvous_hub={rdv_hub_hint}."
                )
            else:
                directive = (
                    "\nDirective: rdv_signal=EXPLORE_ONLY; set mode='EXPLORE', "
                    "switch_to_rdv_after_first_comm=false, rendezvous_hub=null. "
                    "Chain 2..3 cids from free_frontier_cids (or 1 if only 1)."
                )
            if include_hint:
                return f"{_STEP0_PROTOCOL_HINT}\nSTATE_JSON:{state_json}{directive}"
            return f"STATE_JSON:{state_json}{directive}"

        # Start with up to 25 communities and hint enabled when small
        max_comms = min(25, len(comms))
        include_hint = len(comms) < 10 and step_val == 0 and not mates_clean
        user_msg = _render_user(max_comms=max_comms, include_hint=include_hint, adj_cap=3)
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        est = self.estimate_prompt_tokens(messages)

        # Trim gracefully if above upper budget (extra safety margin for both Qwen2.5 and DeepSeek tokenizers)
        upper_trim_margin = 165 if not self._is_local else 75
        if est > self.token_budget_max - (upper_trim_margin - 20) and include_hint:
            include_hint = False
            user_msg = _render_user(max_comms=max_comms, include_hint=False, adj_cap=3)
            messages[1]["content"] = user_msg
            est = self.estimate_prompt_tokens(messages)

        while est > self.token_budget_max - upper_trim_margin and max_comms > 8:
            max_comms -= 1
            user_msg = _render_user(max_comms=max_comms, include_hint=False, adj_cap=2)
            messages[1]["content"] = user_msg
            est = self.estimate_prompt_tokens(messages)

        # Pad concisely if below lower budget (e.g. step=0 with 1-8 communities & 0 memories)
        if est < self.token_budget_min + 35:
            pad_clauses = [
                "Protocol notes: (a) target_sequence length must be 1..3 valid reachable cids from communities;",
                "(b) if teammate packet age is large or blackout suspected, hedge predicted_teammate_cleared conservatively;",
                "(c) honor rdv_signal: SWITCH_ON_COMM sets switch_to_rdv_after_first_comm=true with rendezvous_hub=rdv_hub_hint;",
                "(d) prioritize closest unclaimed (clm=0) frontier-rich communities to minimize travel distance and overlap;",
                "(e) chain nearby adjacent communities into a coherent non-backtracking forward exploration tour;",
                "(f) break ties across equal-distance unclaimed frontiers using robot_id so teammates disperse immediately.",
            ]
            extra = ""
            for clause in pad_clauses:
                if self.estimate_prompt_tokens(messages) >= self.token_budget_min + 45:
                    break
                extra = f"{extra} {clause}".strip()
                messages[1]["content"] = f"{user_msg}\n{extra}"

        return messages

    @staticmethod
    def estimate_prompt_tokens(messages: Sequence[Dict[str, str]]) -> int:
        # Qwen2.5 chat template adds ~13-15 tokens across system+user+assistant framing
        total = 14
        for msg in messages:
            total += _approx_qwen_tokens(msg.get("content", ""))
        return total

    # ------------------------------------------------------------------
    # Reachability Validation, Repair & OR-Tools TSP Macro Path P_g
    # ------------------------------------------------------------------
    def validate_and_repair_plan(
        self,
        raw_plan: SlowPlanSchema,
        curr_cid: Optional[int],
        own_pos: Tuple[float, float],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
        is_ideal_comm: bool = False,
        robot_id: Optional[int] = None,
        reflection_memories: Optional[Sequence[str]] = None,
    ) -> Tuple[SlowPlanSchema, bool]:
        comms, adj = _extract_graph_structures(community_graph)
        disallow_rdv = (not self.allow_rendezvous) or bool(is_ideal_comm)
        if not comms:
            if disallow_rdv and (
                raw_plan.mode != "EXPLORE"
                or raw_plan.switch_to_rdv_after_first_comm
                or raw_plan.rendezvous_hub is not None
            ):
                fixed = SlowPlanSchema(
                    predicted_teammate_cleared=list(raw_plan.predicted_teammate_cleared),
                    mode="EXPLORE",
                    target_sequence=list(raw_plan.target_sequence),
                    rendezvous_hub=None,
                    switch_to_rdv_after_first_comm=False,
                    reason_summary=raw_plan.reason_summary[:160],
                )
                return fixed, True
            return raw_plan, False

        reachable = _bfs_reachable(curr_cid, comms, adj)
        if not reachable:
            reachable = set(comms.keys())

        reclaim_cids, _ = _parse_reflection_hints(reflection_memories)
        teammate_targets: Set[int] = set()
        lower_id_fresh_claims: Set[int] = set()
        mate_1hop_rep: Set[int] = set()
        mate_anchors_rep: List[Tuple[float, float, float, int]] = []
        best_mate_cid: Optional[int] = None
        best_mate_gain = -1
        for m in (teammate_beliefs or []):
            mc = m.get("matched_cid", m.get("cid"))
            age_m = int(m.get("age", m.get("age_steps", 0)))
            m_rid = int(m.get("rid", m.get("robot_id", 0)))
            m_mode = str(m.get("mode", "EXPLORE")).upper()
            if mc is not None and int(mc) in comms:
                mc_i = int(mc)
                if age_m <= 25:
                    teammate_targets.add(mc_i)
                    if (
                        robot_id is not None
                        and m_rid < int(robot_id)
                        and age_m <= 18
                        and m_mode == "EXPLORE"
                    ):
                        lower_id_fresh_claims.add(mc_i)
                    if m_mode == "EXPLORE" and mc_i != curr_cid:
                        for nbr in adj.get(mc_i, []):
                            if nbr != curr_cid:
                                mate_1hop_rep.add(int(nbr))
                g = int(m.get("gain_lvl", m.get("unsynced_gain_lvl", 0)))
                if g > best_mate_gain:
                    best_mate_gain = g
                    best_mate_cid = mc_i
            if age_m <= 25 and m_mode == "EXPLORE":
                wx_val = m.get("wx")
                wy_val = m.get("wy")
                if wx_val is None or wy_val is None:
                    tc = m.get("target_coord")
                    if tc is not None and len(tc) >= 2:
                        wx_val, wy_val = tc[0], tc[1]
                    elif mc is not None and int(mc) in comms:
                        wx_val, wy_val = comms[int(mc)]["centroid"]
                if wx_val is not None and wy_val is not None:
                    fresh_w = 1.0 / (1.0 + 0.05 * float(max(0, age_m)))
                    mate_anchors_rep.append((float(wx_val), float(wy_val), fresh_w, m_rid))

        # Enforce w/o Slow-RDV ablation constraint or continuous high-BW ideal comm
        mode: Literal["EXPLORE", "RENDEZVOUS"] = raw_plan.mode
        switch_rdv = bool(raw_plan.switch_to_rdv_after_first_comm)
        rdv_hub = raw_plan.rendezvous_hub
        if disallow_rdv:
            mode = "EXPLORE"
            switch_rdv = False
            rdv_hub = None

        # Filter target_sequence to reachable valid IDs (dedup preserving order)
        valid_seq: List[int] = []
        seen: Set[int] = set()
        for cid in raw_plan.target_sequence:
            c_int = int(cid)
            if c_int in reachable and c_int not in seen:
                valid_seq.append(c_int)
                seen.add(c_int)

        if mode == "EXPLORE":
            geo_dists_rep = _dijkstra_community_dists(curr_cid, comms, adj)

            def _rep_dist(c: int) -> float:
                if c in geo_dists_rep:
                    return float(geo_dists_rep[c])
                cx, cy = comms[c]["centroid"]
                return float(math.hypot(cx - own_pos[0], cy - own_pos[1]))

            def _score_rep(c: int) -> float:
                base = (comms[c]["frontier_count"] + 1.0) / (_rep_dist(c) + 80.0)
                if c in lower_id_fresh_claims:
                    base *= 0.15
                elif c in teammate_targets:
                    base *= 0.35
                if mate_anchors_rep and c != curr_cid and _rep_dist(c) >= 90.0:
                    cx, cy = comms[c]["centroid"]
                    rep_mult = 0.72 if c in mate_1hop_rep else 1.0
                    for wx, wy, fw, m_rid in mate_anchors_rep:
                        d_a = math.hypot(cx - wx, cy - wy)
                        if d_a < 130.0:
                            strength = (0.45 if (robot_id is not None and m_rid < int(robot_id)) else 0.30) * fw
                            rep_mult *= max(0.35, 1.0 - strength * (1.0 - d_a / 130.0))
                    base *= rep_mult
                return base

            # Prefer frontier-bearing reachable targets
            frontier_reachable = [
                c for c in reachable if comms[c]["frontier_count"] > 0
            ]
            if frontier_reachable:
                seq_with_frontiers = [c for c in valid_seq if comms[c]["frontier_count"] > 0]
                if seq_with_frontiers:
                    valid_seq = seq_with_frontiers[:3]
                else:
                    best_c = max(frontier_reachable, key=_score_rep)
                    valid_seq = [best_c]

                # In-flight 24-bit packet deconfliction: if a lower-ID teammate freshly claimed
                # our lead target while async vLLM was in flight, pivot to an unclaimed frontier.
                if (
                    valid_seq
                    and valid_seq[0] in lower_id_fresh_claims
                    and valid_seq[0] != curr_cid
                ):
                    unclaimed_alts = [
                        c for c in frontier_reachable
                        if c not in teammate_targets and c not in lower_id_fresh_claims
                    ]
                    if unclaimed_alts:
                        best_alt = max(unclaimed_alts, key=_score_rep)
                        rest = [c for c in valid_seq[1:] if c != best_alt and c not in lower_id_fresh_claims]
                        valid_seq = ([best_alt] + rest)[:3]

                # Avoid degenerate single-node plan when additional unclaimed frontiers exist nearby
                if len(valid_seq) == 1:
                    lead_c = valid_seq[0]
                    other_fr = [c for c in frontier_reachable if c != lead_c]
                    if other_fr:
                        unclaimed_other = [c for c in other_fr if c not in teammate_targets]
                        pool_next = unclaimed_other if unclaimed_other else other_fr
                        if lead_c == curr_cid or unclaimed_other:
                            lead_xy = comms[lead_c]["centroid"]
                            next_c = max(
                                pool_next,
                                key=lambda c: _score_rep(c)
                                * (
                                    1.25
                                    if math.hypot(
                                        comms[c]["centroid"][0] - lead_xy[0],
                                        comms[c]["centroid"][1] - lead_xy[1],
                                    )
                                    <= 180.0
                                    else 1.0
                                ),
                            )
                            valid_seq.append(next_c)
            elif not valid_seq:
                nearest_c = min(reachable, key=_rep_dist)
                valid_seq = [nearest_c]

            if switch_rdv and (rdv_hub is None or int(rdv_hub) not in reachable):
                if best_mate_cid is not None and best_mate_cid in reachable:
                    rdv_hub = best_mate_cid
                else:
                    rdv_hub = valid_seq[-1]
        else:
            # RENDEZVOUS mode
            if rdv_hub is None or int(rdv_hub) not in reachable:
                if valid_seq:
                    rdv_hub = valid_seq[-1]
                elif best_mate_cid is not None and best_mate_cid in reachable:
                    rdv_hub = best_mate_cid
                else:
                    rdv_hub = min(
                        reachable,
                        key=lambda c: math.hypot(
                            comms[c]["centroid"][0] - own_pos[0],
                            comms[c]["centroid"][1] - own_pos[1],
                        ),
                    )
            else:
                rdv_hub = int(rdv_hub)
            if not valid_seq:
                valid_seq = [rdv_hub]
            elif rdv_hub not in valid_seq:
                if len(valid_seq) >= 3:
                    valid_seq = valid_seq[:2] + [rdv_hub]
                else:
                    valid_seq.append(rdv_hub)

        pred_cleared = [
            int(c) for c in raw_plan.predicted_teammate_cleared if int(c) in comms
        ]
        repaired_plan = SlowPlanSchema(
            predicted_teammate_cleared=pred_cleared,
            mode=mode,
            target_sequence=valid_seq[:3],
            rendezvous_hub=None if rdv_hub is None else int(rdv_hub),
            switch_to_rdv_after_first_comm=switch_rdv,
            reason_summary=raw_plan.reason_summary[:160],
        )
        repaired = repaired_plan.model_dump() != raw_plan.model_dump()
        return repaired_plan, repaired

    def solve_tsp_macro_path(
        self,
        own_pos: Tuple[float, float],
        target_cids: Sequence[int],
        community_graph: Any,
        curr_cid: Optional[int] = None,
        global_graph: Any = None,
    ) -> Tuple[List[int], List[Tuple[float, float]]]:
        """Order target_cids via OR-Tools open-path TSP and expand into macro path P_g."""
        comms, adj = _extract_graph_structures(community_graph)
        cids = [int(c) for c in target_cids if int(c) in comms]
        if not cids:
            return [], [(float(own_pos[0]), float(own_pos[1]))]

        # Deduplicate preserving order
        unique_cids: List[int] = []
        for c in cids:
            if c not in unique_cids:
                unique_cids.append(c)

        ordered_cids = list(unique_cids)
        if len(unique_cids) >= 2:
            # Open-path TSP over GEODESIC distances on G_{g,i}:
            # node 0 = own_pos (curr_cid), nodes 1..K = targets, node K+1 = dummy end (0 cost)
            points: List[Tuple[float, float]] = [(float(own_pos[0]), float(own_pos[1]))] + [
                comms[c]["centroid"] for c in unique_cids
            ]
            start_cid_eff = curr_cid if (curr_cid is not None and curr_cid in comms) else min(
                comms.keys(),
                key=lambda c: math.hypot(comms[c]["centroid"][0] - own_pos[0], comms[c]["centroid"][1] - own_pos[1]),
            )
            node_cids: List[int] = [int(start_cid_eff)] + list(unique_cids)
            dijk_cache: Dict[int, Dict[int, float]] = {}
            for cid_k in set(node_cids):
                dijk_cache[cid_k] = _dijkstra_community_dists(cid_k, comms, adj)

            n_real = len(points)
            dummy_end = n_real
            n_total = n_real + 1

            manager = pywrapcp.RoutingIndexManager(n_total, 1, [0], [dummy_end])
            routing = pywrapcp.RoutingModel(manager)

            def _transit_cb(from_index: int, to_index: int) -> int:
                u = manager.IndexToNode(from_index)
                v = manager.IndexToNode(to_index)
                if u == dummy_end or v == dummy_end or u == v:
                    return 0
                c_u, c_v = node_cids[u], node_cids[v]
                d_geo = dijk_cache.get(c_u, {}).get(c_v)
                if d_geo is not None:
                    d = float(d_geo)
                    if u == 0:
                        d += math.hypot(
                            comms[c_u]["centroid"][0] - own_pos[0],
                            comms[c_u]["centroid"][1] - own_pos[1],
                        )
                else:
                    d = math.hypot(points[u][0] - points[v][0], points[u][1] - points[v][1]) + 300.0
                return int(round(d * 100.0))

            cb_idx = routing.RegisterTransitCallback(_transit_cb)
            routing.SetArcCostEvaluatorOfAllVehicles(cb_idx)

            search_params = pywrapcp.DefaultRoutingSearchParameters()
            search_params.first_solution_strategy = (
                routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
            )
            search_params.time_limit.FromMilliseconds(max(1, self.or_tools_time_limit_ms))
            solution = routing.SolveWithParameters(search_params)
            if solution is not None:
                index = routing.Start(0)
                tsp_order: List[int] = []
                while not routing.IsEnd(index):
                    node = manager.IndexToNode(index)
                    if 1 <= node <= len(unique_cids):
                        tsp_order.append(unique_cids[node - 1])
                    index = solution.Value(routing.NextVar(index))
                if len(tsp_order) == len(unique_cids):
                    ordered_cids = tsp_order

        # Expand ordered community centroids via A* on global_graph or community graph
        macro_path: List[Tuple[float, float]] = [(float(own_pos[0]), float(own_pos[1]))]
        prev_xy = (float(own_pos[0]), float(own_pos[1]))
        prev_cid = curr_cid if (curr_cid is not None and curr_cid in comms) else None

        for tcid in ordered_cids:
            goal_xy = comms[tcid]["centroid"]
            seg = _astar_on_global_graph(prev_xy, goal_xy, global_graph)
            if seg is not None and len(seg) >= 1:
                for pt in seg:
                    if math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                        macro_path.append(pt)
                if math.hypot(goal_xy[0] - macro_path[-1][0], goal_xy[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append((float(goal_xy[0]), float(goal_xy[1])))
            elif prev_cid is not None:
                cid_hop_seq = _shortest_community_path(prev_cid, tcid, comms, adj)
                for hop_cid in cid_hop_seq:
                    pt = comms[hop_cid]["centroid"]
                    if math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                        macro_path.append((float(pt[0]), float(pt[1])))
            else:
                if math.hypot(goal_xy[0] - macro_path[-1][0], goal_xy[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append((float(goal_xy[0]), float(goal_xy[1])))
            prev_xy = goal_xy
            prev_cid = tcid

        return ordered_cids, macro_path

    # ------------------------------------------------------------------
    # Fallback Deterministic Heuristic (only if vLLM server unavailable)
    # ------------------------------------------------------------------
    def _fallback_heuristic_plan(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]],
    ) -> SlowPlanSchema:
        comms, adj = _extract_graph_structures(community_graph)
        curr_cid = self_state.get("curr_cid")
        curr_cid = None if curr_cid is None else int(curr_cid)
        if not comms:
            safe_cid = 0 if curr_cid is None else curr_cid
            return SlowPlanSchema(
                predicted_teammate_cleared=[],
                mode="EXPLORE",
                target_sequence=[safe_cid],
                rendezvous_hub=None,
                switch_to_rdv_after_first_comm=False,
                reason_summary="Fallback heuristic on empty community graph.",
            )
        own_pos_raw = self_state.get("own_pos", (0.0, 0.0))
        own_pos = (float(own_pos_raw[0]), float(own_pos_raw[1]))
        reachable = _bfs_reachable(curr_cid, comms, adj) or set(comms.keys())
        frontiers = [c for c in reachable if comms[c]["frontier_count"] > 0]
        if not frontiers:
            frontiers = sorted(reachable)
        frontiers.sort(
            key=lambda c: -comms[c]["frontier_count"]
            / (math.hypot(comms[c]["centroid"][0] - own_pos[0], comms[c]["centroid"][1] - own_pos[1]) + 50.0)
        )
        return SlowPlanSchema(
            predicted_teammate_cleared=[],
            mode="EXPLORE",
            target_sequence=frontiers[: min(2, len(frontiers))],
            rendezvous_hub=None,
            switch_to_rdv_after_first_comm=False,
            reason_summary="Fallback heuristic due to async LLM timeout/error.",
        )

    # ------------------------------------------------------------------
    # Async vLLM Execution (Non-Blocking Submit & Poll)
    # ------------------------------------------------------------------
    async def _async_call_vllm(
        self,
        messages: List[Dict[str, str]],
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_guided_json:
            payload["guided_json"] = self._guided_schema
        else:
            # OpenAI / DeepSeek compatible strict JSON object output mode
            payload["response_format"] = {"type": "json_object"}

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        session = await self._loop_thread._get_session()
        timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
        max_attempts = 5 if not self._is_local else 1
        last_exc: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                async with session.post(url, json=payload, headers=headers, timeout=timeout) as resp:
                    if resp.status in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                        await asyncio.sleep(min(5.0, 0.8 * (2 ** attempt)))
                        continue
                    resp.raise_for_status()
                    data = await resp.json()
                latency = time.perf_counter() - t0
                content = str(data["choices"][0]["message"]["content"]).strip()
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
                    content = re.sub(r"\s*```$", "", content).strip()
                usage = data.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", self.estimate_prompt_tokens(messages)))
                completion_tokens = int(usage.get("completion_tokens", 0))
                parsed_dict = json.loads(content)
                if isinstance(parsed_dict, dict):
                    if not isinstance(parsed_dict.get("reason_summary"), str) or not parsed_dict["reason_summary"].strip():
                        parsed_dict["reason_summary"] = "Planned by LLM."
                    else:
                        parsed_dict["reason_summary"] = parsed_dict["reason_summary"][:160]
                    raw_pred = parsed_dict.get("predicted_teammate_cleared")
                    if isinstance(raw_pred, dict):
                        flat_pred: List[int] = []
                        for vals in raw_pred.values():
                            if isinstance(vals, (list, tuple)):
                                for v in vals:
                                    ci = _coerce_int_cid(v)
                                    if ci is not None:
                                        flat_pred.append(ci)
                            else:
                                ci = _coerce_int_cid(vals)
                                if ci is not None:
                                    flat_pred.append(ci)
                        parsed_dict["predicted_teammate_cleared"] = flat_pred
                    elif isinstance(raw_pred, (list, tuple)):
                        parsed_dict["predicted_teammate_cleared"] = [
                            ci for ci in (_coerce_int_cid(v) for v in raw_pred) if ci is not None
                        ]
                    else:
                        parsed_dict["predicted_teammate_cleared"] = []

                    parsed_dict["rendezvous_hub"] = _coerce_int_cid(parsed_dict.get("rendezvous_hub"))
                    mode_str = str(parsed_dict.get("mode", "EXPLORE")).strip().upper()
                    parsed_dict["mode"] = "RENDEZVOUS" if mode_str == "RENDEZVOUS" else "EXPLORE"
                    parsed_dict["switch_to_rdv_after_first_comm"] = bool(
                        parsed_dict.get("switch_to_rdv_after_first_comm", False)
                    )

                    t_seq_raw = parsed_dict.get("target_sequence")
                    t_seq: List[int] = []
                    if isinstance(t_seq_raw, (list, tuple)):
                        t_seq = [ci for ci in (_coerce_int_cid(v) for v in t_seq_raw) if ci is not None]
                    if not t_seq:
                        rdv_h = parsed_dict.get("rendezvous_hub")
                        fallback_cid = (
                            int(rdv_h)
                            if isinstance(rdv_h, int)
                            else int(self_state.get("curr_cid") or 0)
                        )
                        parsed_dict["target_sequence"] = [fallback_cid]
                    else:
                        parsed_dict["target_sequence"] = t_seq[:3]
                raw_plan = SlowPlanSchema.model_validate(parsed_dict)
                return {
                    "raw_plan": raw_plan,
                    "latency": latency,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "used_fallback": False,
                    "error_message": "",
                    "raw_response_text": content,
                }
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(min(5.0, 0.8 * (2 ** attempt)))
                    continue
        latency = time.perf_counter() - t0
        fb_plan = self._fallback_heuristic_plan(
            self_state=self_state,
            community_graph=community_graph,
            teammate_beliefs=teammate_beliefs,
        )
        return {
            "raw_plan": fb_plan,
            "latency": latency,
            "prompt_tokens": self.estimate_prompt_tokens(messages),
            "completion_tokens": 0,
            "used_fallback": True,
            "error_message": repr(last_exc),
            "raw_response_text": "",
        }

    def submit_plan_request(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
        reflection_memories: Optional[Sequence[str]] = None,
        global_graph: Any = None,
    ) -> int:
        """Non-blocking (< 1 ms) async LLM request submission."""
        robot_id = int(self_state.get("robot_id", 0))
        messages = self.build_messages(
            self_state=self_state,
            community_graph=community_graph,
            teammate_beliefs=teammate_beliefs,
            reflection_memories=reflection_memories,
        )
        with self._lock:
            self._next_request_id += 1
            req_id = self._next_request_id
            fut = self._loop_thread.submit(
                self._async_call_vllm(
                    messages=messages,
                    self_state=dict(self_state),
                    community_graph=community_graph,
                    teammate_beliefs=list(teammate_beliefs or []),
                )
            )
            self._inflight[robot_id] = {
                "request_id": req_id,
                "future": fut,
                "self_state": dict(self_state),
                "community_graph": community_graph,
                "teammate_beliefs": list(teammate_beliefs or []),
                "reflection_memories": list(reflection_memories or []),
                "global_graph": global_graph,
            }
            return req_id

    def is_request_pending(self, robot_id: int = 0) -> bool:
        with self._lock:
            entry = self._inflight.get(int(robot_id))
            return entry is not None and not entry["future"].done()

    def poll_completed_plan(
        self,
        robot_id: int = 0,
        current_community_graph: Any = None,
        current_global_graph: Any = None,
        current_own_pos: Optional[Tuple[float, float]] = None,
        current_teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[SlowPlanResult]:
        """Non-blocking poll; returns SlowPlanResult once async future resolves, else None."""
        rid = int(robot_id)
        with self._lock:
            entry = self._inflight.get(rid)
            if entry is None or not entry["future"].done():
                return None
            self._inflight.pop(rid, None)

        res = entry["future"].result()
        raw_plan: SlowPlanSchema = res["raw_plan"]
        self_state = entry["self_state"]
        cgraph = (
            current_community_graph
            if current_community_graph is not None
            else entry["community_graph"]
        )
        ggraph = (
            current_global_graph
            if current_global_graph is not None
            else entry["global_graph"]
        )
        own_pos_raw = (
            current_own_pos
            if current_own_pos is not None
            else self_state.get("own_pos", (0.0, 0.0))
        )
        own_pos = (float(own_pos_raw[0]), float(own_pos_raw[1]))
        curr_cid = self_state.get("curr_cid")
        curr_cid = None if curr_cid is None else int(curr_cid)
        if current_community_graph is not None and current_own_pos is not None:
            comms_cur, _ = _extract_graph_structures(cgraph)
            if comms_cur:
                curr_cid = int(
                    min(
                        comms_cur.keys(),
                        key=lambda c: math.hypot(
                            comms_cur[c]["centroid"][0] - own_pos[0],
                            comms_cur[c]["centroid"][1] - own_pos[1],
                        ),
                    )
                )
        mates_eval = (
            list(current_teammate_beliefs)
            if current_teammate_beliefs is not None
            else entry["teammate_beliefs"]
        )

        validated_plan, repaired = self.validate_and_repair_plan(
            raw_plan=raw_plan,
            curr_cid=curr_cid,
            own_pos=own_pos,
            community_graph=cgraph,
            teammate_beliefs=mates_eval,
            is_ideal_comm=bool(self_state.get("is_ideal_comm", False)),
            robot_id=rid,
            reflection_memories=entry.get("reflection_memories"),
        )
        ordered_cids, macro_path = self.solve_tsp_macro_path(
            own_pos=own_pos,
            target_cids=validated_plan.target_sequence,
            community_graph=cgraph,
            curr_cid=curr_cid,
            global_graph=ggraph,
        )
        target_cid = (
            ordered_cids[0]
            if ordered_cids
            else (validated_plan.target_sequence[0] if validated_plan.target_sequence else 0)
        )
        i_rdv = 1.0 if validated_plan.mode == "RENDEZVOUS" else 0.0

        return SlowPlanResult(
            robot_id=rid,
            request_id=entry["request_id"],
            plan=validated_plan,
            raw_plan=raw_plan,
            repaired=repaired,
            macro_path=macro_path,
            ordered_target_cids=ordered_cids,
            target_community_id=target_cid,
            mode=validated_plan.mode,
            i_rdv=i_rdv,
            async_llm_latency_sec=float(res["latency"]),
            prompt_tokens=int(res["prompt_tokens"]),
            completion_tokens=int(res["completion_tokens"]),
            used_fallback=bool(res["used_fallback"]),
            error_message=str(res["error_message"]),
            raw_response_text=str(res["raw_response_text"]),
        )

    def plan_sync(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
        reflection_memories: Optional[Sequence[str]] = None,
        global_graph: Any = None,
        poll_interval_sec: float = 0.01,
    ) -> SlowPlanResult:
        """Convenience blocking wrapper around submit_plan_request + poll_completed_plan."""
        rid = int(self_state.get("robot_id", 0))
        self.submit_plan_request(
            self_state=self_state,
            community_graph=community_graph,
            teammate_beliefs=teammate_beliefs,
            reflection_memories=reflection_memories,
            global_graph=global_graph,
        )
        deadline = time.perf_counter() + self.timeout_sec + 2.0
        while time.perf_counter() < deadline:
            out = self.poll_completed_plan(robot_id=rid)
            if out is not None:
                return out
            time.sleep(poll_interval_sec)
        raise TimeoutError("Timed out waiting for async LLM plan result.")

    # ------------------------------------------------------------------
    # Runtime `switch_to_rdv_after_first_comm` State Machine (§3.7)
    # ------------------------------------------------------------------
    def get_runtime_state(self, robot_id: int = 0) -> RobotPlanRuntimeState:
        rid = int(robot_id)
        if rid not in self._runtime_states:
            self._runtime_states[rid] = RobotPlanRuntimeState(robot_id=rid)
        return self._runtime_states[rid]

    def adopt_plan(
        self,
        robot_id: int,
        plan_result: SlowPlanResult,
        step: int = 0,
    ) -> RobotPlanRuntimeState:
        st = self.get_runtime_state(robot_id)
        plan = plan_result.plan
        st.mode = plan.mode
        st.i_rdv = 1.0 if plan.mode == "RENDEZVOUS" else 0.0
        st.target_sequence = list(plan_result.ordered_target_cids or plan.target_sequence)
        st.rendezvous_hub = plan.rendezvous_hub
        st.awaiting_first_comm_switch = (
            self.allow_rendezvous
            and plan.mode == "EXPLORE"
            and bool(plan.switch_to_rdv_after_first_comm)
        )
        st.macro_path = list(plan_result.macro_path)
        st.adopted_step = int(step)
        st.plan_version += 1
        return st

    def step_runtime_transition(
        self,
        robot_id: int,
        received_comm_event: bool,
        first_target_completed: bool,
        estimated_map_delta: float,
        min_map_delta: float,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]],
        community_graph: Any,
        own_pos: Tuple[float, float],
        curr_cid: Optional[int] = None,
        global_graph: Any = None,
    ) -> Optional[RobotPlanRuntimeState]:
        """Deterministic transition for `switch_to_rdv_after_first_comm`."""
        st = self.get_runtime_state(robot_id)
        if not self.allow_rendezvous or not st.awaiting_first_comm_switch:
            return None

        cond_a = bool(received_comm_event)
        cond_b = bool(first_target_completed) and (
            float(estimated_map_delta) >= float(min_map_delta)
        )
        if not (cond_a or cond_b):
            return None

        comms, adj = _extract_graph_structures(community_graph)
        reachable = _bfs_reachable(curr_cid, comms, adj) or set(comms.keys())

        mates_iter = (
            teammate_beliefs.values()
            if isinstance(teammate_beliefs, dict)
            else (teammate_beliefs or [])
        )
        hub = st.rendezvous_hub
        if hub is None or hub not in reachable:
            # Fallback: matched community of highest-gain teammate
            best_cid = None
            best_gain = -1
            for m in mates_iter:
                mc = m.get("matched_cid", m.get("cid"))
                g = int(m.get("gain_lvl", m.get("unsynced_gain_lvl", 0)))
                if mc is not None and int(mc) in reachable and g > best_gain:
                    best_gain = g
                    best_cid = int(mc)
            if best_cid is not None:
                hub = best_cid
            elif reachable:
                hub = min(
                    reachable,
                    key=lambda c: math.hypot(
                        comms[c]["centroid"][0] - own_pos[0],
                        comms[c]["centroid"][1] - own_pos[1],
                    ),
                )

        if hub is not None:
            _, macro_path = self.solve_tsp_macro_path(
                own_pos=own_pos,
                target_cids=[hub],
                community_graph=community_graph,
                curr_cid=curr_cid,
                global_graph=global_graph,
            )
            st.target_sequence = [hub]
            st.rendezvous_hub = hub
            st.macro_path = macro_path

        st.mode = "RENDEZVOUS"
        st.i_rdv = 1.0
        st.awaiting_first_comm_switch = False
        st.plan_version += 1
        return st

    def close(self) -> None:
        self._loop_thread.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
