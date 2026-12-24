"""LLMSlowPlanner: Asynchronous vLLM Slow-Loop Strategic Planner (R3).

Features:
- Pydantic v2 `SlowPlanSchema` with vLLM `guided_json` structured output.
- Graph-to-Text compact JSON prompt builder calibrated to `[700, 1200]` Qwen2.5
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
from pydantic import BaseModel, Field, ValidationError, field_validator


_VALID_MODES: Set[str] = {"EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"}
_VALID_FAST_BEHAVIORS: Set[str] = {"BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"}
_VALID_DIAGNOSES: Set[str] = {
    "none",
    "teammate_faster_than_expected",
    "teammate_stalled_or_blocked",
    "missed_rdv_timeout",
    "overlap_risk",
}


def _normalize_diagnosis(val: Any) -> str:
    s = str(val or "none").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _VALID_DIAGNOSES:
        return s
    if s in ("", "normal", "ok", "no_divergence", "healthy"):
        return "none"
    if any(k in s for k in ("missed", "timeout", "no_show")):
        return "missed_rdv_timeout"
    if any(k in s for k in ("faster", "ahead", "exceeded")):
        return "teammate_faster_than_expected"
    if any(k in s for k in ("stall", "block", "debris", "blackout", "shield", "delay", "slow", "heavy")):
        return "teammate_stalled_or_blocked"
    if any(k in s for k in ("overlap", "duplicate", "conflict", "mismatch")):
        return "overlap_risk"
    return "none"


def _normalize_forecast_label(val: Any) -> str:
    s = str(val or "DEEP_WING").strip().upper().replace("-", "_").replace(" ", "_")
    if s in ("SHALLOW_DEADEND", "DEEP_WING", "CORRIDOR_SPINE"):
        return s
    if "DEAD" in s or "SHALLOW" in s or "ENCLOSED" in s or "BATH" in s:
        return "SHALLOW_DEADEND"
    if "CORR" in s or "SPINE" in s or "HUB" in s or "HALL" in s:
        return "CORRIDOR_SPINE"
    if "DEEP" in s or "WING" in s or "BRANCH" in s:
        return "DEEP_WING"
    return s[:32] or "DEEP_WING"


class SlowPlanSchema(BaseModel):
    unseen_branch_forecast: Dict[str, str] = Field(default_factory=dict)
    predicted_teammate_cleared: List[int] = Field(default_factory=list)
    divergence_diagnosis: Literal[
        "none",
        "teammate_faster_than_expected",
        "teammate_stalled_or_blocked",
        "missed_rdv_timeout",
        "overlap_risk",
    ] = Field(default="none")
    mode: Literal["EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"]
    fast_behavior: Literal["BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"] = Field(
        default="BALANCED_SWEEP"
    )
    guidance_confidence: float = Field(default=0.8, ge=0.2, le=1.0)
    target_sequence: List[int] = Field(..., min_length=1, max_length=3)
    rendezvous_hub: Optional[int] = Field(default=None)
    switch_to_rdv_after_first_comm: bool = Field(default=False)
    reason_summary: str = Field(..., max_length=160)

    @field_validator("unseen_branch_forecast", mode="before")
    @classmethod
    def _val_forecast(cls, v: Any) -> Dict[str, str]:
        if not isinstance(v, dict):
            return {}
        out: Dict[str, str] = {}
        for k, fv in v.items():
            ci = _coerce_int_cid(k)
            key_str = f"C{ci}" if ci is not None else str(k).strip()[:16]
            if key_str:
                out[key_str] = _normalize_forecast_label(fv)
        return out

    @field_validator("predicted_teammate_cleared", mode="before")
    @classmethod
    def _val_pred_cleared(cls, v: Any) -> List[int]:
        if v is None:
            return []
        flat: List[int] = []
        if isinstance(v, dict):
            for vals in v.values():
                if isinstance(vals, (list, tuple, set)):
                    for item in vals:
                        ci = _coerce_int_cid(item)
                        if ci is not None and ci not in flat:
                            flat.append(ci)
                else:
                    ci = _coerce_int_cid(vals)
                    if ci is not None and ci not in flat:
                        flat.append(ci)
            return flat
        if isinstance(v, (list, tuple, set)):
            for item in v:
                ci = _coerce_int_cid(item)
                if ci is not None and ci not in flat:
                    flat.append(ci)
            return flat
        ci = _coerce_int_cid(v)
        return [ci] if ci is not None else []

    @field_validator("divergence_diagnosis", mode="before")
    @classmethod
    def _val_diagnosis(cls, v: Any) -> str:
        return _normalize_diagnosis(v)

    @field_validator("mode", mode="before")
    @classmethod
    def _val_mode(cls, v: Any) -> str:
        s = "" if v is None else str(v).strip().upper()
        if s in ("CLOSURE_RDV", "CLOSURE", "MERGE_CLOSURE"):
            return "CLOSURE_RDV"
        if s in ("RENDEZVOUS", "RDV"):
            return "RENDEZVOUS"
        if s == "EXPLORE":
            return "EXPLORE"
        return s

    @field_validator("fast_behavior", mode="before")
    @classmethod
    def _val_behavior(cls, v: Any) -> str:
        if v is None or str(v).strip() == "":
            return "BALANCED_SWEEP"
        s = str(v).strip().upper()
        if s in _VALID_FAST_BEHAVIORS:
            return s
        if "BACKBONE" in s or "FAST" in s or "CORRIDOR" in s:
            return "BACKBONE_FAST"
        if "THOROUGH" in s or "CLOSURE" in s or "SWEEP_FINE" in s:
            return "THOROUGH_CLOSURE"
        return s

    @field_validator("guidance_confidence", mode="before")
    @classmethod
    def _val_confidence(cls, v: Any) -> float:
        if v is None or isinstance(v, bool):
            return 0.8
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.8
        if not math.isfinite(f):
            return 0.8
        return float(min(1.0, max(0.2, f)))

    @field_validator("target_sequence", mode="before")
    @classmethod
    def _val_target_seq(cls, v: Any) -> List[int]:
        if not isinstance(v, (list, tuple)):
            ci = _coerce_int_cid(v)
            return [ci] if ci is not None else []
        out: List[int] = []
        for item in v:
            ci = _coerce_int_cid(item)
            if ci is not None:
                out.append(ci)
        return out

    @field_validator("rendezvous_hub", mode="before")
    @classmethod
    def _val_rdv_hub(cls, v: Any) -> Optional[int]:
        return _coerce_int_cid(v)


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
    fast_behavior: str = "BALANCED_SWEEP"
    guidance_confidence: float = 0.8
    unseen_branch_forecast: Dict[str, str] = field(default_factory=dict)
    divergence_diagnosis: str = "none"
    robot_clearance: str = "heavy"
    zone_priority_cids: List[int] = field(default_factory=list)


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
    fast_behavior: str = "BALANCED_SWEEP"
    guidance_confidence: float = 0.8
    robot_clearance: str = "heavy"


_SYSTEM_PROMPT = (
    "Slow Planner(<=25 comms,32b pkts).\n"
    "Comms: cid+R(C/L/B/K/T/O/U/?=CORR/LIV/BED/KIT/BATH/OFF/UTIL/UNK) d(10px) f(fr/cfr) e(exits) r(rf>=4) v(vis) HVY DEB c(clm) >adj.\n"
    "Mates: R<id>:role mode C<cid> g<gain> k<free> e<eta> [anom] [b<bias>] a<age>.\n"
    "1.Forecast<=3 fr cids->SHALLOW_DEADEND|DEEP_WING|CORRIDOR_SPINE.\n"
    "2.Obey dir; clr=light SCOUT avoids HVY&bridges; mind r.\n"
    "3.EXPLORE=1..3 unclaimed fr cids(BACKBONE_FAST=corr,BALANCED_SWEEP=mix,THOROUGH_CLOSURE=end), set switch_to_rdv_after_first_comm=true if mid_rdv&unsync>=3*d_min; "
    "RENDEZVOUS=sync@hub if mid_rdv&unsync>=4*d_min&hbw_ago>=35; "
    "CLOSURE_RDV=merge@hub if allow_rdv&stale_p>0&(valid_fr==0 or (step>=90&stale_p>=2&unsync>=2*d_min)).\n"
    "4.conf[0.2,1]; predicted_teammate_cleared=[int](never 'unclr').\n"
    "JSON:{\"unseen_branch_forecast\":{\"C0\":\"CORRIDOR_SPINE\"},\"predicted_teammate_cleared\":[int],"
    "\"divergence_diagnosis\":\"none|teammate_faster_than_expected|teammate_stalled_or_blocked|missed_rdv_timeout|overlap_risk\","
    "\"mode\":\"EXPLORE|RENDEZVOUS|CLOSURE_RDV\",\"fast_behavior\":\"BACKBONE_FAST|BALANCED_SWEEP|THOROUGH_CLOSURE\","
    "\"guidance_confidence\":0.85,\"target_sequence\":[int],\"rendezvous_hub\":int|null,"
    "\"switch_to_rdv_after_first_comm\":false,\"reason_summary\":\"<=40c\"}"
)

_ABLATED_SYSTEM_PROMPT = (
    "Slow Planner(<=25 comms,32b pkts).\n"
    "Comms: cid+R(C/L/B/K/T/O/U/?=CORR/LIV/BED/KIT/BATH/OFF/UTIL/UNK) d(10px) f(fr/cfr) e(exits) r(rf>=4) v(vis) HVY DEB c(clm) >adj.\n"
    "Mates: R<id>:role mode C<cid> g<gain> k<free> e<eta> [anom] a<age>.\n"
    "1.Obey dir; clr=light SCOUT avoids HVY&bridges; mind r.\n"
    "2.EXPLORE=1..3 unclaimed fr cids, set switch_to_rdv_after_first_comm=true if mid_rdv&unsync>=3*d_min; "
    "RENDEZVOUS=sync@hub if mid_rdv&unsync>=4*d_min&hbw_ago>=35; "
    "CLOSURE_RDV=merge@hub if allow_rdv&stale_p>0&(valid_fr==0 or (step>=90&stale_p>=2&unsync>=2*d_min)).\n"
    "3.predicted_teammate_cleared=[int](never 'unclr').\n"
    "JSON:{\"predicted_teammate_cleared\":[int],"
    "\"mode\":\"EXPLORE|RENDEZVOUS|CLOSURE_RDV\","
    "\"target_sequence\":[int],\"rendezvous_hub\":int|null,"
    "\"switch_to_rdv_after_first_comm\":false,\"reason_summary\":\"<=40c\"}"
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
    "Strategic notes: (1) Prioritize accessible reachable communities with frontiers>0 "
    "aligned with mission.directive while avoiding peer-claimed targets; (2) For light SCOUT "
    "robots, never enter has_heavy_only=1 communities; (3) If valid_fr==0 while "
    "stale_peers_count>0 or teammates hold unsynced map slices (and allow_rendezvous=true), "
    "choose CLOSURE_RDV toward a central accessible hub; (4) Scale guidance_confidence down "
    "when reflection_memories or divergence_log indicate staleness or blockage."
)


def _approx_qwen_tokens(text: str) -> int:
    """Calibrated Qwen2.5/DeepSeek BPE token estimator (1 token/digit + BPE word/punct estimate)."""
    if not text:
        return 0
    digits = sum(1 for ch in text if ch.isdigit())
    non_digit = re.sub(r"\d", " ", text)
    toks = digits
    for tok in re.findall(r"[A-Za-z_]+|[^\sA-Za-z_]+", non_digit):
        if "_" in tok:
            parts = [p for p in tok.split("_") if p]
            toks += max(1, sum(max(1, (len(p) + 4) // 5) for p in parts))
        elif tok.isupper():
            toks += max(1, (len(tok) + 3) // 4)
        elif tok.isalpha():
            toks += max(1, (len(tok) + 4) // 5)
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
    elif isinstance(community_graph, dict) and (
        "communities" in community_graph or "nodes" in community_graph
    ):
        c_obj = community_graph.get("communities", community_graph.get("nodes"))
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
            room_type = str(item.get("dominant_room_type", item.get("room_type", "UNKNOWN")))
            exit_degree = int(item.get("exit_degree", 0))
            mean_rf_shield = float(item.get("mean_rf_shield", item.get("rf_shield", 0.0)))
            has_heavy_only = bool(item.get("has_heavy_only", item.get("has_heavy_only_hazard", False)))
            has_debris = bool(item.get("has_debris", False))
            corr_open_fr = int(item.get("corridor_open_frontiers", 0))
            known_free_m2 = float(item.get("known_free_m2", 0.0))
            valid_frontiers_raw = item.get("valid_frontier_count")
            member_coords = item.get("member_coords", [])
        else:
            cid = int(getattr(item, "cid", getattr(item, "id", idx)))
            centroid = getattr(item, "centroid", (0.0, 0.0))
            frontiers = int(getattr(item, "frontier_count", 0))
            visited = float(getattr(item, "visited_ratio", 0.0))
            utility = float(getattr(item, "total_utility", float(frontiers)))
            neighbors = getattr(item, "adj_cids", getattr(item, "neighbors", []))
            room_type = str(getattr(item, "dominant_room_type", "UNKNOWN"))
            exit_degree = int(getattr(item, "exit_degree", 0))
            mean_rf_shield = float(getattr(item, "mean_rf_shield", 0.0))
            has_heavy_only = bool(getattr(item, "has_heavy_only", getattr(item, "has_heavy_only_hazard", False)))
            has_debris = bool(getattr(item, "has_debris", False))
            corr_open_fr = int(getattr(item, "corridor_open_frontiers", 0))
            known_free_m2 = float(getattr(item, "known_free_m2", 0.0))
            valid_frontiers_raw = getattr(item, "valid_frontier_count", None)
            member_coords = getattr(item, "member_coords", [])

        arr = np.asarray(centroid, dtype=np.float64).reshape(-1)
        cx = float(arr[0]) if arr.size >= 1 else 0.0
        cy = float(arr[1]) if arr.size >= 2 else 0.0
        comms[cid] = {
            "cid": cid,
            "centroid": (cx, cy),
            "frontier_count": frontiers,
            "valid_frontier_count": (
                int(valid_frontiers_raw) if valid_frontiers_raw is not None else None
            ),
            "visited_ratio": visited,
            "total_utility": utility,
            "dominant_room_type": room_type,
            "exit_degree": exit_degree,
            "mean_rf_shield": mean_rf_shield,
            "has_heavy_only": has_heavy_only,
            "has_debris": has_debris,
            "corridor_open_frontiers": corr_open_fr,
            "known_free_m2": known_free_m2,
            "member_coords": list(member_coords or []),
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


def _effective_comm_frontiers(node_info: Dict[str, Any], use_valid: bool) -> int:
    """Return effective frontier count honoring valid_frontier_count when populated."""
    if use_valid and node_info.get("valid_frontier_count") is not None:
        return int(node_info["valid_frontier_count"])
    return int(node_info.get("frontier_count", 0))


def _bfs_reachable(
    start_cid: Optional[int],
    comms: Dict[int, Any],
    adj: Dict[int, List[int]],
    blocked_cids: Optional[Set[int]] = None,
) -> Set[int]:
    if not comms:
        return set()
    blocked = set(blocked_cids or ())
    if start_cid is None or start_cid not in comms:
        safe = {c for c in comms if c not in blocked}
        return safe if safe else set(comms.keys())
    # If graph has no edges at all yet (early episode), treat all non-blocked communities as reachable
    if not any(adj.get(c) for c in comms):
        safe = {c for c in comms if c not in blocked}
        return safe if safe else set(comms.keys())
    visited: Set[int] = {start_cid}
    q: deque[int] = deque([start_cid])
    while q:
        cur = q.popleft()
        for nbr in adj.get(cur, []):
            if nbr in comms and nbr not in visited and nbr not in blocked:
                visited.add(nbr)
                q.append(nbr)
    return visited


def _resolve_clearance_reachability(
    curr_cid: Optional[int],
    own_pos: Tuple[float, float],
    comms: Dict[int, Dict[str, Any]],
    adj: Dict[int, List[int]],
    robot_clearance: str,
) -> Tuple[Set[int], Set[int]]:
    """Compute safely accessible communities and blocked heavy_only communities."""
    if not comms:
        return set(), set()
    clr = str(robot_clearance or "heavy").strip().lower()
    if clr != "light":
        reachable = _bfs_reachable(curr_cid, comms, adj) or set(comms.keys())
        return reachable, set()

    blocked_cids = {
        c for c, info in comms.items() if info.get("has_heavy_only", False) and c != curr_cid
    }
    reachable = _bfs_reachable(curr_cid, comms, adj, blocked_cids=blocked_cids)
    if not reachable:
        reachable = {c for c in comms if c not in blocked_cids} or set(comms.keys())

    safe_pool = {c for c in reachable if not comms[c].get("has_heavy_only", False)}
    if safe_pool:
        return safe_pool, blocked_cids

    if curr_cid is not None and curr_cid in comms and not comms[curr_cid].get("has_heavy_only", False):
        return {curr_cid}, blocked_cids

    safe_all = {c for c in comms if not comms[c].get("has_heavy_only", False)}
    if safe_all:
        cx0, cy0 = comms[curr_cid]["centroid"] if (curr_cid is not None and curr_cid in comms) else own_pos
        nearest_safe = min(
            safe_all,
            key=lambda c: math.hypot(comms[c]["centroid"][0] - cx0, comms[c]["centroid"][1] - cy0),
        )
        return {nearest_safe}, set()
    return set(reachable), set()


def _extract_blocked_global_points(
    community_graph: Any,
    comms: Dict[int, Dict[str, Any]],
    blocked_cids: Set[int],
) -> Set[Tuple[int, int]]:
    pts: Set[Tuple[int, int]] = set()
    if not blocked_cids:
        return pts
    for cid in blocked_cids:
        info = comms.get(cid)
        if not info:
            continue
        for pt in info.get("member_coords", ()):
            if len(pt) >= 2:
                pts.add((int(round(pt[0])), int(round(pt[1]))))
        cx, cy = info["centroid"]
        pts.add((int(round(cx)), int(round(cy))))
    n2c = getattr(community_graph, "node_to_cid", None)
    if isinstance(n2c, dict):
        for pt, cid in n2c.items():
            if int(cid) in blocked_cids and len(pt) >= 2:
                pts.add((int(round(pt[0])), int(round(pt[1]))))
    return pts


def _astar_on_global_graph(
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    global_graph: Any,
    blocked_pts: Optional[Set[Tuple[int, int]]] = None,
    blocked_cids: Optional[Set[int]] = None,
    comms: Optional[Dict[int, Dict[str, Any]]] = None,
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

    def _is_blocked_gnode(node: Tuple[Any, ...]) -> bool:
        if not blocked_cids and not blocked_pts:
            return False
        pt_i = (int(round(float(node[0]))), int(round(float(node[1]))))
        if blocked_pts and pt_i in blocked_pts:
            return True
        if blocked_cids and comms:
            nx_f, ny_f = float(node[0]), float(node[1])
            nearest_c = min(
                comms.keys(),
                key=lambda c: (comms[c]["centroid"][0] - nx_f) ** 2 + (comms[c]["centroid"][1] - ny_f) ** 2,
            )
            if nearest_c in blocked_cids:
                return True
        return False

    if (blocked_cids or blocked_pts) and g_node != s_node and _is_blocked_gnode(g_node):
        return None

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
            if nxt != s_node and _is_blocked_gnode(nxt):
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
    blocked_cids: Optional[Set[int]] = None,
) -> Dict[int, float]:
    """Compute exact shortest geodesic distances on G_{g,i} from start_cid."""
    if start_cid is None or start_cid not in comms:
        return {}
    blocked = set(blocked_cids or ())
    pq: List[Tuple[float, int]] = [(0.0, start_cid)]
    dist: Dict[int, float] = {start_cid: 0.0}
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        ux, uy = comms[u]["centroid"]
        for v in adj.get(u, []):
            if v not in comms or v in blocked:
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


_ANOMALY_NAMES: Dict[int, str] = {
    0: "none",
    1: "blocked_heavy",
    2: "deep_wing",
    3: "heavy_rf_shield",
    4: "stall_need_assist",
    5: "local_frontiers_cleared",
}


def _decode_packet_mode(raw_mode: Any) -> str:
    if isinstance(raw_mode, (int, np.integer)):
        iv = int(raw_mode)
        if iv == 1:
            return "RENDEZVOUS"
        if iv == 2:
            return "CLOSURE_RDV"
        return "EXPLORE"
    s = str(raw_mode or "EXPLORE").strip().upper()
    if s in ("CLOSURE_RDV", "CLOSURE", "2"):
        return "CLOSURE_RDV"
    if s in ("RENDEZVOUS", "RDV", "1"):
        return "RENDEZVOUS"
    return "EXPLORE"


def _decode_anomaly_label(raw_anom: Any) -> str:
    if isinstance(raw_anom, (int, np.integer)):
        return _ANOMALY_NAMES.get(int(raw_anom), "none")
    s = str(raw_anom or "none").strip()
    if s.isdigit():
        return _ANOMALY_NAMES.get(int(s), "none")
    return s or "none"


def _shortest_community_path_safe(
    start_cid: int,
    goal_cid: int,
    comms: Dict[int, Dict[str, Any]],
    adj: Dict[int, List[int]],
    blocked_cids: Optional[Set[int]] = None,
) -> List[int]:
    if not blocked_cids:
        return _shortest_community_path(start_cid, goal_cid, comms, adj)
    if start_cid == goal_cid:
        return [start_cid]
    if start_cid not in comms or goal_cid not in comms:
        return [goal_cid] if (goal_cid in comms and goal_cid not in blocked_cids) else []
    if goal_cid in blocked_cids:
        return [start_cid]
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
            if v in blocked_cids and v != start_cid:
                continue
            vx, vy = comms[v]["centroid"]
            w = math.hypot(vx - ux, vy - uy)
            nd = d + max(w, 1e-3)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return [start_cid]


class LLMSlowPlanner:
    """Async vLLM Slow Planner with Graph-to-Text JSON prompt and OR-Tools TSP."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        timeout_sec: float = 15.0,
        temperature: float = 0.1,
        max_tokens: int = 420,
        allow_rendezvous: bool = True,
        token_budget_min: int = 700,
        token_budget_max: int = 1200,
        use_guided_json: bool = True,
        or_tools_time_limit_ms: int = 5,
        config: Optional[Any] = None,
        api_key: Optional[str] = None,
        enable_tom_packet: bool = True,
        allow_closure_rdv: bool = True,
        use_forecast_mode_mod: bool = True,
    ) -> None:
        if config is not None:
            base_url = str(getattr(config, "vllm_base_url", base_url))
            model_name = str(getattr(config, "model_name", model_name))
            timeout_sec = float(getattr(config, "request_timeout_s", timeout_sec))
            temperature = float(getattr(config, "temperature", temperature))
            max_tokens = max(int(getattr(config, "max_tokens", max_tokens)), 400)
            token_budget_min = max(700, int(getattr(config, "prompt_token_min", token_budget_min)))
            token_budget_max = max(1200, int(getattr(config, "prompt_token_max", token_budget_max)))
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_sec = float(timeout_sec)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.allow_rendezvous = bool(allow_rendezvous)
        self.allow_closure_rdv = bool(allow_closure_rdv) and self.allow_rendezvous
        self.use_forecast_mode_mod = bool(use_forecast_mode_mod)
        self.enable_tom_packet = bool(enable_tom_packet)
        self.token_budget_min = int(token_budget_min)
        self.token_budget_max = int(token_budget_max)
        self._is_local = _is_local_base_url(self.base_url)
        env_guided = os.environ.get("VLLM_GUIDED_JSON")
        if env_guided is not None and env_guided.strip().lower() in ("0", "false", "no"):
            use_guided_json = False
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
        self._retired_futures: List[Any] = []
        self._runtime_states: Dict[int, RobotPlanRuntimeState] = {}
        self.llm_success_calls: int = 0
        self.llm_fallback_calls: int = 0
        self.prompt_tokens_list: List[int] = []

    def reset(self) -> None:
        """Reset per-episode in-flight queues, runtime state, and call telemetry."""
        with self._lock:
            self._inflight.clear()
            self._retired_futures.clear()
            self._runtime_states.clear()
        self.llm_success_calls = 0
        self.llm_fallback_calls = 0
        self.prompt_tokens_list.clear()

    def drain_inflight_outcomes(self) -> None:
        """Resolve trailing unpolled in-flight and retired futures after an episode ends."""
        with self._lock:
            futs_to_resolve = [entry["future"] for entry in self._inflight.values()]
            futs_to_resolve.extend(self._retired_futures)
            self._inflight.clear()
            self._retired_futures.clear()
        for fut in futs_to_resolve:
            try:
                res = fut.result(timeout=float(self.timeout_sec) + 2.0)
                if res.get("used_fallback", False):
                    self.llm_fallback_calls += 1
                else:
                    self.llm_success_calls += 1
                pt = int(res.get("prompt_tokens", 0) or 0)
                if pt > 0:
                    self.prompt_tokens_list.append(pt)
            except Exception:
                self.llm_fallback_calls += 1

    # ------------------------------------------------------------------
    # Graph-to-Text Prompt Construction & Token Budget Enforcement [700, 1200]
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

        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in comms.values())

        def _priority(c: Dict[str, Any]) -> Tuple[int, float, int]:
            cid = c["cid"]
            is_curr = 1 if cid == curr_cid else 0
            has_front = 1 if _effective_comm_frontiers(c, has_vfr) > 0 else 0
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

        role_str = str(self_state.get("role", "HEAVY")).strip().upper()
        clearance_str = str(
            self_state.get(
                "clearance",
                self_state.get("robot_clearance", "light" if role_str == "SCOUT" else "heavy"),
            )
        ).strip().lower()
        mission_directive = str(
            self_state.get("mission_directive")
            or self_state.get("mission")
            or "Map reachable rooms efficiently, obey role clearance limits, and merge full building maps across the team."
        ).strip()

        speed_bias_map = self_state.get("teammate_speed_bias")
        if not isinstance(speed_bias_map, dict):
            speed_bias_map = {}

        mates_iter = (
            teammate_beliefs.values()
            if isinstance(teammate_beliefs, dict)
            else (teammate_beliefs or [])
        )
        mates_clean: List[Dict[str, Any]] = []
        teammate_cids: Set[int] = set()
        claim_counts: Dict[int, int] = {}
        stale_computed = 0
        max_mate_lag = 0
        for m in list(mates_iter)[:5]:
            mcid = m.get("matched_cid", m.get("cid"))
            age_val = int(m.get("age", m.get("age_steps", 0)))
            m_rid = int(m.get("rid", m.get("robot_id", 0)))
            m_mode = _decode_packet_mode(m.get("mode", "EXPLORE"))
            if mcid is not None:
                mc_i = int(mcid)
                teammate_cids.add(mc_i)
                if age_val <= 25 and m_mode == "EXPLORE":
                    claim_counts[mc_i] = claim_counts.get(mc_i, 0) + 1
            gain_lvl = int(m.get("gain_lvl", m.get("unsynced_gain_lvl", 0)))
            kfree_lvl = int(m.get("known_free_lvl", 0))
            eta_or_stall = int(m.get("eta_or_stall", m.get("eta", m.get("eta_bucket", 0))))
            anom_label = _decode_anomaly_label(m.get("anomaly_flag", m.get("anomaly", 0)))
            bias_raw = m.get("speed_bias", speed_bias_map.get(m_rid, speed_bias_map.get(str(m_rid), 1.0)))
            bias_val = round(float(min(1.5, max(0.5, float(bias_raw)))), 2)
            last_hbw_ago = int(m.get("steps_since_high_bw", m.get("last_hbw_sync_ago", age_val)))
            if age_val > 10 or last_hbw_ago > 15 or gain_lvl > 0:
                stale_computed += 1
            if last_hbw_ago > max_mate_lag:
                max_mate_lag = last_hbw_ago
            mates_clean.append(
                {
                    "rid": m_rid,
                    "role": str(m.get("role", "UNKNOWN")).upper(),
                    "mode": m_mode,
                    "cid": None if mcid is None else int(mcid),
                    "gain_lvl": gain_lvl,
                    "known_free_lvl": kfree_lvl,
                    "eta_or_stall": eta_or_stall,
                    "anomaly": anom_label,
                    "speed_bias": bias_val,
                    "age": age_val,
                }
            )

        # Decentralized geodesic distances on G_{g,i} from curr_cid (respecting clearance)
        _, prompt_blocked_cids = _resolve_clearance_reachability(
            curr_cid=curr_cid,
            own_pos=own_pos,
            comms=comms,
            adj=adj,
            robot_clearance=clearance_str,
        )
        geo_dists = _dijkstra_community_dists(
            curr_cid, comms, adj, blocked_cids=prompt_blocked_cids
        )

        def _comm_dist(cid: int) -> float:
            if cid in geo_dists:
                return float(geo_dists[cid])
            cx, cy = comms[cid]["centroid"]
            return float(math.hypot(cx - own_pos[0], cy - own_pos[1]))

        mems_clean = [str(x)[:40] for x in (reflection_memories or [])][-5:]
        raw_div_log = self_state.get("divergence_log")
        div_clean: List[str] = []
        if isinstance(raw_div_log, (list, tuple)):
            seen_div: Set[str] = set()
            for item in raw_div_log:
                s = str(item).strip()[:64]
                if s and s not in seen_div:
                    seen_div.add(s)
                    div_clean.append(s)
            div_clean = div_clean[-5:]
        if div_clean:
            div_seen = set(div_clean)
            mems_clean = [m for m in mems_clean if m not in div_seen]

        step_val = int(self_state.get("step", 0))
        last_sync_val = int(self_state.get("last_sync_step", 0))
        unsynced_val = int(self_state.get("unsynced_gain", 0))
        steps_since_hbw = int(
            self_state.get("steps_since_last_high_bw_sync", max(0, step_val - last_sync_val))
        )
        curr_mode = _decode_packet_mode(self_state.get("mode", "EXPLORE"))
        is_ideal_comm = bool(self_state.get("is_ideal_comm", False))
        known_free_m2 = round(
            float(
                self_state.get(
                    "known_free_m2",
                    sum(float(c.get("known_free_m2", 0.0)) for c in comms.values()),
                )
            ),
            1,
        )
        local_frontier_cnt = int(
            self_state.get(
                "local_frontier_cnt",
                sum(int(c.get("frontier_count", 0)) for c in comms.values()),
            )
        )
        raw_valid_fr = self_state.get("valid_fr")
        valid_fr_cnt = int(raw_valid_fr) if raw_valid_fr is not None else local_frontier_cnt
        stale_peers_cnt = int(self_state.get("stale_peers_count", stale_computed))
        raw_stale_lag = self_state.get("stale_lag")
        stale_lag_val = (
            max(0, int(raw_stale_lag))
            if raw_stale_lag is not None
            else (max(steps_since_hbw, max_mate_lag) if stale_peers_cnt > 0 else 0)
        )
        rssi_summary = self_state.get("rssi_summary", {})

        allow_mid_rdv = bool(self.allow_rendezvous and (not is_ideal_comm) and bool(self_state.get("allow_mid_rdv", True)))
        rdv_cooldown_rem = max(0, int(self_state.get("rdv_cooldown_rem", 0)))
        compact_mission = {
            "dir": mission_directive,
            "role": role_str,
            "clr": clearance_str,
            "allow_rdv": bool(self.allow_rendezvous and (not is_ideal_comm)),
            "mid_rdv": allow_mid_rdv,
        }
        delta_m_min_val = int(self_state.get("delta_m_min", 1500))
        compact_self = {
            "rid": int(self_state.get("robot_id", 0)),
            "cid": curr_cid,
            "kf_m2": known_free_m2,
            "local_fr": local_frontier_cnt,
            "valid_fr": valid_fr_cnt,
            "unsync": unsynced_val,
            "d_min": delta_m_min_val,
            "hbw_ago": steps_since_hbw,
            "stale_p": stale_peers_cnt,
            "stale_lag": stale_lag_val,
            "rssi": rssi_summary,
            "mode": curr_mode,
            "step": step_val,
        }
        if rdv_cooldown_rem > 0:
            compact_self["rdv_cd"] = rdv_cooldown_rem

        room_abbr = {
            "CORRIDOR": "C",
            "LIVING_HALL": "L",
            "BEDROOM": "B",
            "KITCHEN": "K",
            "BATHROOM": "T",
            "OFFICE_STUDY": "O",
            "UTILITY_STORAGE": "U",
            "UNKNOWN": "?",
        }
        anom_abbr = {
            "none": "",
            "blocked_heavy": "blk_hvy",
            "deep_wing": "deep",
            "heavy_rf_shield": "rf_shld",
            "stall_need_assist": "stall",
            "local_frontiers_cleared": "fr0",
        }

        has_vfr = any(int(x.get("valid_frontier_count") or 0) > 0 for x in comms.values())

        def _render_user(
            max_comms: int,
            adj_cap: int = 2,
            compact_dir: bool = False,
            note_cap: Optional[int] = None,
            note_limit: Optional[int] = None,
            dir_cap: int = 75,
        ) -> str:
            selected = self._select_top_communities(
                comms=comms,
                curr_cid=curr_cid,
                own_pos=own_pos,
                teammate_cids=teammate_cids,
                max_count=max_comms,
            )
            kept_ids = {c["cid"] for c in selected}
            comm_rows: List[str] = []
            for c in selected:
                cid = c["cid"]
                nbrs = [n for n in adj.get(cid, []) if n in kept_ids][:adj_cap]
                exits = int(c.get("exit_degree", 0)) or len(adj.get(cid, []))
                rt_raw = str(c.get("dominant_room_type", "UNKNOWN"))
                rt_str = room_abbr.get(rt_raw, rt_raw[:1] or "?")
                parts = [
                    f"{cid}{rt_str}",
                    f"d{int(round(_comm_dist(cid) / 10.0))}",
                ]
                if valid_fr_cnt == 0:
                    fr_val = 0
                else:
                    fr_val = _effective_comm_frontiers(c, has_vfr)
                cfr_val = int(c.get("corridor_open_frontiers", 0))
                if fr_val > 0:
                    parts.append(f"f{fr_val}/{cfr_val}" if cfr_val > 0 else f"f{fr_val}")
                parts.append(f"e{exits}")
                rf10 = int(round(float(c.get("mean_rf_shield", 0.0)) * 10.0))
                if rf10 >= 4:
                    parts.append(f"r{rf10}")
                vis10 = int(round(float(c["visited_ratio"]) * 10.0))
                if vis10 > 0:
                    parts.append(f"v{vis10}")
                if c.get("has_heavy_only", False):
                    parts.append("HVY")
                if c.get("has_debris", False):
                    parts.append("DEB")
                clm_val = int(claim_counts.get(cid, 0))
                if clm_val > 0:
                    parts.append(f"c{clm_val}")
                nbr_str = ",".join(str(n) for n in nbrs)
                row_s = " ".join(parts) + (f">{nbr_str}" if nbr_str else "")
                comm_rows.append(row_s)

            mate_rows: List[str] = []
            for m in mates_clean:
                cid_tag = f"C{m['cid']}" if m["cid"] is not None else "C?"
                m_parts = [
                    f"R{m['rid']}:{m['role'][:3]}",
                    m["mode"][:3],
                    cid_tag,
                    f"g{m['gain_lvl']}",
                    f"k{m['known_free_lvl']}",
                    f"e{m['eta_or_stall']}",
                ]
                a_tag = anom_abbr.get(m["anomaly"], m["anomaly"][:8])
                if a_tag:
                    m_parts.append(a_tag)
                if self.use_forecast_mode_mod and abs(m["speed_bias"] - 1.0) >= 0.01:
                    m_parts.append(f"b{m['speed_bias']:.2f}")
                m_parts.append(f"a{m['age']}")
                mate_rows.append(" ".join(m_parts))

            mission_payload = dict(compact_mission)
            if compact_dir and len(mission_payload["dir"]) > dir_cap:
                mission_payload["dir"] = mission_payload["dir"][:dir_cap]

            div_src = div_clean[-note_limit:] if note_limit else div_clean
            mem_src = mems_clean[-note_limit:] if note_limit else mems_clean
            div_out = (
                ([d[:note_cap] for d in div_src] if note_cap else div_src)
                if self.use_forecast_mode_mod
                else []
            )
            mem_out = [m[:note_cap] for m in mem_src] if note_cap else mem_src

            state_obj: Dict[str, Any] = {
                "mission": mission_payload,
                "self_state": compact_self,
                "semantic_communities": comm_rows,
                "teammate_beliefs": mate_rows,
                "reflection_memories": mem_out,
            }
            if self.use_forecast_mode_mod and div_out:
                state_obj["divergence_log"] = div_out
            state_json = json.dumps(state_obj, separators=(",", ":"), ensure_ascii=False)
            return f"STATE_JSON:{state_json}"

        sys_prompt = _SYSTEM_PROMPT if self.use_forecast_mode_mod else _ABLATED_SYSTEM_PROMPT
        max_comms = min(25, len(comms))
        user_msg = _render_user(max_comms=max_comms, adj_cap=2)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]
        est = self.estimate_prompt_tokens(messages)
        target_cap = self.token_budget_max - 55

        def _apply_trim(**render_kw: Any) -> None:
            nonlocal user_msg, est
            user_msg = _render_user(**render_kw)
            messages[1]["content"] = user_msg
            est = self.estimate_prompt_tokens(messages)

        if est > target_cap:
            _apply_trim(max_comms=max_comms, adj_cap=1, compact_dir=True)
        if est > target_cap:
            _apply_trim(max_comms=max_comms, adj_cap=1, compact_dir=True, note_cap=48)
        while est > target_cap and max_comms > 18:
            max_comms -= 1
            _apply_trim(max_comms=max_comms, adj_cap=1, compact_dir=True, note_cap=48)
        if est > target_cap:
            _apply_trim(
                max_comms=max_comms, adj_cap=1, compact_dir=True, note_cap=32, note_limit=3, dir_cap=48
            )
        while est > target_cap and max_comms > 12:
            max_comms -= 1
            _apply_trim(
                max_comms=max_comms, adj_cap=1, compact_dir=True, note_cap=32, note_limit=3, dir_cap=48
            )

        # Pad concisely when below lower budget (e.g., initial/small graphs)
        if est < self.token_budget_min + 45:
            if self.use_forecast_mode_mod:
                pad_clauses = [
                    "Decision notes: (a) target_sequence holds 1..3 reachable accessible cids from semantic_communities;",
                    "(b) forecast unseen branches via room R, exits e, frontiers f, and corridor open frontiers cfr (CORRIDOR_SPINE vs SHALLOW_DEADEND);",
                    "(c) keep light SCOUT clearance out of HVY rooms/bridges and choose THOROUGH_CLOSURE or CLOSURE_RDV when valid_fr==0;",
                    "(d) calibrate guidance_confidence in [0.2,1.0] against peer age, rssi, and divergence_log;",
                    "(e) diversify initial frontier branches across teammates to minimize redundant travel and overlap;",
                    "(f) prefer nearest unclaimed frontier-rich hubs when all local regions are balanced;",
                    "(g) select RENDEZVOUS when unsynced peer gains and hbw_ago/stale_lag indicate stale map divergence;",
                    "(h) never mark any 'unclr' community from reflection_memories as cleared in predicted_teammate_cleared;",
                    "(i) align fast_behavior to room topology: BACKBONE_FAST for multi-exit corridors, THOROUGH_CLOSURE for enclosed rooms.",
                ]
            else:
                pad_clauses = [
                    "Decision notes: (a) target_sequence holds 1..3 reachable accessible cids listed inside semantic_communities;",
                    "(b) keep light SCOUT clearance units out of HVY rooms and bridges so robots never stall on blocked edges;",
                    "(c) choose CLOSURE_RDV toward a central accessible hub whenever valid_fr==0 and stale_p>0 with allow_rdv true;",
                    "(d) diversify frontier target branches across teammates using claimed counts c and mate cids to reduce redundant overlap;",
                    "(e) select RENDEZVOUS when unsynced peer gain g and high-bw sync lag hbw_ago/stale_lag indicate stale map divergence across units;",
                    "(f) prefer nearest unclaimed frontier-rich accessible hubs when local regions appear evenly balanced across peers;",
                    "(g) never mark any 'unclr' community noted in reflection_memories as cleared inside predicted_teammate_cleared;",
                    "(h) account for RF shielding weights r and offline peer links when picking safe rendezvous meeting hubs;",
                    "(i) plan along valid community adjacency >adj links and avoid disconnected isolated community identifiers;",
                    "(j) emit strictly compact valid JSON matching the exact schema keys with no extra prose or markdown wrappers.",
                ]
            extra = ""
            for clause in pad_clauses:
                if self.estimate_prompt_tokens(messages) >= self.token_budget_min + 55:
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
    # Reachability Validation, Safety Repair & OR-Tools TSP Macro Path P_g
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
        robot_clearance: str = "heavy",
        allow_closure_rdv: bool = True,
        allow_mid_rdv: bool = True,
    ) -> Tuple[SlowPlanSchema, bool]:
        del reflection_memories
        comms, adj = _extract_graph_structures(community_graph)
        disallow_rdv = (not self.allow_rendezvous) or bool(is_ideal_comm)
        clr = str(robot_clearance or "heavy").strip().lower()
        mode: Literal["EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"] = raw_plan.mode
        switch_rdv = bool(raw_plan.switch_to_rdv_after_first_comm)
        rdv_hub = raw_plan.rendezvous_hub

        eff_allow_closure = bool(allow_closure_rdv) and bool(self.allow_closure_rdv)
        eff_allow_mid_rdv = bool(allow_mid_rdv) and (not disallow_rdv)
        if disallow_rdv:
            mode = "EXPLORE"
            switch_rdv = False
            rdv_hub = None
        elif mode == "CLOSURE_RDV" and not eff_allow_closure:
            if eff_allow_mid_rdv:
                mode = "RENDEZVOUS"
            else:
                mode = "EXPLORE"
                switch_rdv = False
                rdv_hub = None
        elif mode == "RENDEZVOUS" and not eff_allow_mid_rdv:
            mode = "EXPLORE"
            switch_rdv = False
            rdv_hub = None
        elif mode == "EXPLORE" and switch_rdv and not eff_allow_mid_rdv:
            switch_rdv = False

        forecast_out = dict(raw_plan.unseen_branch_forecast) if self.use_forecast_mode_mod else {}
        diag_out = raw_plan.divergence_diagnosis if self.use_forecast_mode_mod else "none"
        beh_out = raw_plan.fast_behavior if self.use_forecast_mode_mod else "BALANCED_SWEEP"
        conf_out = (
            float(min(1.0, max(0.2, float(raw_plan.guidance_confidence))))
            if self.use_forecast_mode_mod
            else 1.0
        )

        if not comms:
            fixed = SlowPlanSchema(
                unseen_branch_forecast=forecast_out,
                predicted_teammate_cleared=list(raw_plan.predicted_teammate_cleared),
                divergence_diagnosis=diag_out,
                mode=mode,
                fast_behavior=beh_out,
                guidance_confidence=conf_out,
                target_sequence=list(raw_plan.target_sequence),
                rendezvous_hub=rdv_hub,
                switch_to_rdv_after_first_comm=switch_rdv,
                reason_summary=raw_plan.reason_summary[:160],
            )
            return fixed, (fixed.model_dump() != raw_plan.model_dump())

        accessible, blocked_cids = _resolve_clearance_reachability(
            curr_cid=curr_cid,
            own_pos=own_pos,
            comms=comms,
            adj=adj,
            robot_clearance=clr,
        )

        teammate_targets: Set[int] = set()
        best_mate_cid: Optional[int] = None
        best_mate_gain = -1
        for m in (teammate_beliefs or []):
            mc = m.get("matched_cid", m.get("cid"))
            age_m = int(m.get("age", m.get("age_steps", 0)))
            if mc is not None and int(mc) in comms:
                mc_i = int(mc)
                if age_m <= 25:
                    teammate_targets.add(mc_i)
                g = int(m.get("gain_lvl", m.get("unsynced_gain_lvl", 0)))
                if g > best_mate_gain and mc_i in accessible:
                    best_mate_gain = g
                    best_mate_cid = mc_i

        # Repair ONLY invalid / disconnected / clearance-blocked community IDs
        valid_seq: List[int] = []
        seen: Set[int] = set()
        for cid in raw_plan.target_sequence:
            c_int = int(cid)
            if c_int in accessible and c_int not in seen:
                valid_seq.append(c_int)
                seen.add(c_int)

        geo_dists_rep = _dijkstra_community_dists(
            curr_cid, comms, adj, blocked_cids=blocked_cids
        )

        def _rep_dist(c: int) -> float:
            if c in geo_dists_rep:
                return float(geo_dists_rep[c])
            cx, cy = comms[c]["centroid"]
            return float(math.hypot(cx - own_pos[0], cy - own_pos[1]))

        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in comms.values())
        if mode == "EXPLORE":
            frontier_acc = [
                c for c in accessible if _effective_comm_frontiers(comms[c], has_vfr) > 0
            ]
            if frontier_acc:
                seq_with_fr = [
                    c for c in valid_seq if _effective_comm_frontiers(comms[c], has_vfr) > 0
                ]
                if seq_with_fr:
                    valid_seq = seq_with_fr[:3]
                elif not valid_seq or all(
                    _effective_comm_frontiers(comms[c], has_vfr) == 0 for c in valid_seq
                ):
                    best_c = max(
                        frontier_acc,
                        key=lambda c: (0.35 if c in teammate_targets else 1.0)
                        * (_effective_comm_frontiers(comms[c], has_vfr) + 1.0)
                        / (_rep_dist(c) + 80.0),
                    )
                    valid_seq = [best_c]
            elif not valid_seq:
                valid_seq = [min(accessible, key=_rep_dist)]

            if switch_rdv and (rdv_hub is None or int(rdv_hub) not in accessible):
                if best_mate_cid is not None and best_mate_cid in accessible:
                    rdv_hub = best_mate_cid
                else:
                    rdv_hub = valid_seq[-1]
        else:
            # RENDEZVOUS / CLOSURE_RDV: preserve LLM mode, ensure reachable accessible hub
            if rdv_hub is None or int(rdv_hub) not in accessible:
                if valid_seq:
                    rdv_hub = valid_seq[-1]
                elif best_mate_cid is not None and best_mate_cid in accessible:
                    rdv_hub = best_mate_cid
                else:
                    rdv_hub = min(
                        accessible,
                        key=lambda c: (-len(adj.get(c, [])), _rep_dist(c)),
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
            unseen_branch_forecast=forecast_out,
            predicted_teammate_cleared=pred_cleared,
            divergence_diagnosis=diag_out,
            mode=mode,
            fast_behavior=beh_out,
            guidance_confidence=conf_out,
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
        fast_behavior: str = "BALANCED_SWEEP",
        mode: str = "EXPLORE",
        robot_clearance: str = "heavy",
    ) -> Tuple[List[int], List[Tuple[float, float]]]:
        """Order target_cids via behavior-aware OR-Tools open-path TSP and expand into macro path P_g."""
        comms, adj = _extract_graph_structures(community_graph)
        cids = [int(c) for c in target_cids if int(c) in comms]
        if not cids:
            return [], [(float(own_pos[0]), float(own_pos[1]))]

        unique_cids: List[int] = []
        for c in cids:
            if c not in unique_cids:
                unique_cids.append(c)

        beh = str(fast_behavior or "BALANCED_SWEEP").strip().upper()
        mode_up = str(mode or "EXPLORE").strip().upper()
        clr = str(robot_clearance or "heavy").strip().lower()
        accessible_tsp, blocked_cids = _resolve_clearance_reachability(
            curr_cid=curr_cid,
            own_pos=(float(own_pos[0]), float(own_pos[1])),
            comms=comms,
            adj=adj,
            robot_clearance=clr,
        )
        if clr == "light" and curr_cid is not None and curr_cid in comms:
            filtered = [c for c in unique_cids if c in accessible_tsp and c not in blocked_cids]
            if filtered:
                unique_cids = filtered
            elif not comms[curr_cid].get("has_heavy_only", False):
                unique_cids = [int(curr_cid)]
            else:
                unique_cids = sorted(accessible_tsp)[:1]

        ordered_cids = list(unique_cids)
        if len(unique_cids) >= 2 and mode_up == "EXPLORE":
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
                dijk_cache[cid_k] = _dijkstra_community_dists(
                    cid_k, comms, adj, blocked_cids=blocked_cids
                )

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
                if u == 0:
                    dst_info = comms[c_v]
                    rt = str(dst_info.get("dominant_room_type", "UNKNOWN"))
                    exits = int(dst_info.get("exit_degree", 0)) or len(adj.get(c_v, []))
                    if beh == "BACKBONE_FAST" and (rt in ("CORRIDOR", "LIVING_HALL") or exits >= 3):
                        d *= 0.85
                    elif beh == "THOROUGH_CLOSURE" and (exits <= 1 or rt in ("BEDROOM", "BATHROOM", "OFFICE_STUDY")):
                        d *= 0.88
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

        # Expand ordered community centroids via A* on global_graph or accessible community graph
        blocked_gpts = _extract_blocked_global_points(community_graph, comms, blocked_cids)
        macro_path: List[Tuple[float, float]] = [(float(own_pos[0]), float(own_pos[1]))]
        prev_xy = (float(own_pos[0]), float(own_pos[1]))
        prev_cid = curr_cid if (curr_cid is not None and curr_cid in comms) else None

        for tcid in ordered_cids:
            if tcid in blocked_cids and tcid != prev_cid:
                continue
            goal_xy = comms[tcid]["centroid"]
            seg = _astar_on_global_graph(
                prev_xy,
                goal_xy,
                global_graph,
                blocked_pts=blocked_gpts,
                blocked_cids=blocked_cids,
                comms=comms,
            )
            if seg is not None and len(seg) >= 1:
                for pt in seg:
                    if math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                        macro_path.append(pt)
                if math.hypot(goal_xy[0] - macro_path[-1][0], goal_xy[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append((float(goal_xy[0]), float(goal_xy[1])))
                prev_xy = goal_xy
                prev_cid = tcid
            elif prev_cid is not None:
                cid_hop_seq = _shortest_community_path_safe(
                    prev_cid, tcid, comms, adj, blocked_cids=blocked_cids
                )
                for hop_cid in cid_hop_seq:
                    pt = comms[hop_cid]["centroid"]
                    if math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                        macro_path.append((float(pt[0]), float(pt[1])))
                if cid_hop_seq:
                    prev_cid = cid_hop_seq[-1]
                    prev_xy = comms[prev_cid]["centroid"]
            else:
                if math.hypot(goal_xy[0] - macro_path[-1][0], goal_xy[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append((float(goal_xy[0]), float(goal_xy[1])))
                prev_xy = goal_xy
                prev_cid = tcid

        return ordered_cids, macro_path

    # ------------------------------------------------------------------
    # Fallback Deterministic Heuristic (only if vLLM/DeepSeek server unavailable)
    # ------------------------------------------------------------------
    def _fallback_heuristic_plan(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]],
        allow_closure_rdv: bool = True,
    ) -> SlowPlanSchema:
        comms, adj = _extract_graph_structures(community_graph)
        curr_cid = self_state.get("curr_cid")
        curr_cid = None if curr_cid is None else int(curr_cid)
        if not comms:
            safe_cid = 0 if curr_cid is None else curr_cid
            return SlowPlanSchema(
                unseen_branch_forecast={},
                predicted_teammate_cleared=[],
                divergence_diagnosis="none",
                mode="EXPLORE",
                fast_behavior="BALANCED_SWEEP",
                guidance_confidence=0.6,
                target_sequence=[safe_cid],
                rendezvous_hub=None,
                switch_to_rdv_after_first_comm=False,
                reason_summary="Fallback heuristic on empty community graph.",
            )
        own_pos_raw = self_state.get("own_pos", (0.0, 0.0))
        own_pos = (float(own_pos_raw[0]), float(own_pos_raw[1]))
        role_str = str(self_state.get("role", "HEAVY")).strip().upper()
        clr = str(
            self_state.get(
                "clearance",
                self_state.get("robot_clearance", "light" if role_str == "SCOUT" else "heavy"),
            )
        ).strip().lower()
        reachable, _ = _resolve_clearance_reachability(
            curr_cid=curr_cid,
            own_pos=own_pos,
            comms=comms,
            adj=adj,
            robot_clearance=clr,
        )
        if not reachable:
            reachable = set(comms.keys())
        has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in comms.values())
        raw_vfr = self_state.get("valid_fr")
        vfr_zero = raw_vfr is not None and int(raw_vfr) == 0
        frontiers = (
            []
            if vfr_zero
            else [c for c in reachable if _effective_comm_frontiers(comms[c], has_vfr) > 0]
        )
        mates_list = (
            list(teammate_beliefs.values())
            if isinstance(teammate_beliefs, dict)
            else list(teammate_beliefs or [])
        )
        eff_allow_closure = (
            bool(self.allow_rendezvous)
            and bool(self.allow_closure_rdv)
            and bool(allow_closure_rdv)
            and bool(self_state.get("allow_closure_rdv", True))
        )
        raw_stale_cnt = self_state.get("stale_peers_count")
        raw_stale_lag = self_state.get("stale_lag")
        if raw_stale_cnt is None and raw_stale_lag is None:
            has_unsynced_peers = True
        else:
            has_unsynced_peers = (
                (raw_stale_cnt is not None and int(raw_stale_cnt) > 0)
                or (raw_stale_lag is not None and int(raw_stale_lag) > 0)
            )
        if (
            not frontiers
            and eff_allow_closure
            and clr != "light"
            and not bool(self_state.get("is_ideal_comm", False))
            and bool(mates_list)
            and has_unsynced_peers
        ):
            hub = min(
                reachable,
                key=lambda c: (-len(adj.get(c, [])), math.hypot(comms[c]["centroid"][0] - own_pos[0], comms[c]["centroid"][1] - own_pos[1])),
            )
            return SlowPlanSchema(
                unseen_branch_forecast={},
                predicted_teammate_cleared=[],
                divergence_diagnosis="none",
                mode="CLOSURE_RDV",
                fast_behavior="THOROUGH_CLOSURE",
                guidance_confidence=0.6,
                target_sequence=[hub],
                rendezvous_hub=hub,
                switch_to_rdv_after_first_comm=False,
                reason_summary="Fallback closure rendezvous due to timeout/error.",
            )
        if not frontiers:
            frontiers = sorted(reachable)
        frontiers.sort(
            key=lambda c: -(
                comms[c]["frontier_count"]
                if vfr_zero
                else _effective_comm_frontiers(comms[c], has_vfr)
            )
            / (math.hypot(comms[c]["centroid"][0] - own_pos[0], comms[c]["centroid"][1] - own_pos[1]) + 50.0)
        )
        return SlowPlanSchema(
            unseen_branch_forecast={},
            predicted_teammate_cleared=[],
            divergence_diagnosis="none",
            mode="EXPLORE",
            fast_behavior="BALANCED_SWEEP",
            guidance_confidence=0.6,
            target_sequence=frontiers[: min(2, len(frontiers))],
            rendezvous_hub=None,
            switch_to_rdv_after_first_comm=False,
            reason_summary="Fallback heuristic due to async LLM timeout/error.",
        )

    # ------------------------------------------------------------------
    # Async vLLM / DeepSeek Execution (Non-Blocking Submit & Poll)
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
                    parsed_dict.setdefault("unseen_branch_forecast", {})
                    parsed_dict.setdefault("predicted_teammate_cleared", [])
                    parsed_dict.setdefault("divergence_diagnosis", "none")
                    parsed_dict.setdefault("fast_behavior", "BALANCED_SWEEP")
                    parsed_dict.setdefault("guidance_confidence", 0.8)
                    parsed_dict["rendezvous_hub"] = _coerce_int_cid(parsed_dict.get("rendezvous_hub"))
                    raw_mode_val = parsed_dict.get("mode")
                    if isinstance(raw_mode_val, int) and not isinstance(raw_mode_val, bool):
                        parsed_dict["mode"] = _decode_packet_mode(raw_mode_val)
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
            allow_closure_rdv=bool(self_state.get("allow_closure_rdv", self.allow_closure_rdv)),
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
            prev_entry = self._inflight.get(robot_id)
            if prev_entry is not None:
                self._retired_futures.append(prev_entry["future"])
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

        role_str = str(self_state.get("role", "HEAVY")).strip().upper()
        clearance_str = str(
            self_state.get(
                "clearance",
                self_state.get("robot_clearance", "light" if role_str == "SCOUT" else "heavy"),
            )
        ).strip().lower()
        validated_plan, repaired = self.validate_and_repair_plan(
            raw_plan=raw_plan,
            curr_cid=curr_cid,
            own_pos=own_pos,
            community_graph=cgraph,
            teammate_beliefs=mates_eval,
            is_ideal_comm=bool(self_state.get("is_ideal_comm", False)),
            robot_id=rid,
            reflection_memories=entry.get("reflection_memories"),
            robot_clearance=clearance_str,
            allow_closure_rdv=bool(self_state.get("allow_closure_rdv", self.allow_closure_rdv)),
            allow_mid_rdv=bool(self_state.get("allow_mid_rdv", True)) and int(self_state.get("rdv_cooldown_rem", 0)) <= 0,
        )
        ordered_cids, macro_path = self.solve_tsp_macro_path(
            own_pos=own_pos,
            target_cids=validated_plan.target_sequence,
            community_graph=cgraph,
            curr_cid=curr_cid,
            global_graph=ggraph,
            fast_behavior=validated_plan.fast_behavior,
            mode=validated_plan.mode,
            robot_clearance=clearance_str,
        )
        target_cid = (
            ordered_cids[0]
            if ordered_cids
            else (validated_plan.target_sequence[0] if validated_plan.target_sequence else 0)
        )
        i_rdv = 1.0 if validated_plan.mode in ("RENDEZVOUS", "CLOSURE_RDV") else 0.0

        if res["used_fallback"]:
            self.llm_fallback_calls += 1
        else:
            self.llm_success_calls += 1
        pt = int(res["prompt_tokens"])
        if pt > 0:
            self.prompt_tokens_list.append(pt)

        zone_prio_cids: List[int] = []
        if self.use_forecast_mode_mod:
            if validated_plan.mode in ("RENDEZVOUS", "CLOSURE_RDV") and validated_plan.rendezvous_hub is not None:
                zone_prio_cids = [int(validated_plan.rendezvous_hub)]
            else:
                comms_zp, _ = _extract_graph_structures(cgraph)
                for cid_z in ordered_cids or validated_plan.target_sequence:
                    ci = int(cid_z)
                    if ci in comms_zp and ci not in zone_prio_cids:
                        if not (clearance_str == "light" and comms_zp[ci].get("has_heavy_only", False)):
                            zone_prio_cids.append(ci)
                for k_fc, lbl_fc in validated_plan.unseen_branch_forecast.items():
                    if len(zone_prio_cids) >= 4:
                        break
                    ci_fc = _coerce_int_cid(k_fc)
                    if ci_fc is None or ci_fc not in comms_zp or ci_fc in zone_prio_cids:
                        continue
                    if clearance_str == "light" and comms_zp[ci_fc].get("has_heavy_only", False):
                        continue
                    if (
                        (validated_plan.fast_behavior == "BACKBONE_FAST" and lbl_fc == "CORRIDOR_SPINE")
                        or (validated_plan.fast_behavior == "THOROUGH_CLOSURE" and lbl_fc in ("DEEP_WING", "SHALLOW_DEADEND"))
                    ):
                        zone_prio_cids.append(ci_fc)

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
            fast_behavior=validated_plan.fast_behavior if self.use_forecast_mode_mod else "BALANCED_SWEEP",
            guidance_confidence=float(validated_plan.guidance_confidence) if self.use_forecast_mode_mod else 1.0,
            unseen_branch_forecast=dict(validated_plan.unseen_branch_forecast) if self.use_forecast_mode_mod else {},
            divergence_diagnosis=str(validated_plan.divergence_diagnosis) if self.use_forecast_mode_mod else "none",
            robot_clearance=clearance_str,
            zone_priority_cids=zone_prio_cids,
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
        st.i_rdv = 1.0 if plan.mode in ("RENDEZVOUS", "CLOSURE_RDV") else 0.0
        st.target_sequence = list(plan_result.ordered_target_cids or plan.target_sequence)
        st.rendezvous_hub = plan.rendezvous_hub
        st.awaiting_first_comm_switch = (
            self.allow_rendezvous
            and plan.mode == "EXPLORE"
            and bool(plan.switch_to_rdv_after_first_comm)
        )
        st.macro_path = list(plan_result.macro_path)
        st.fast_behavior = str(plan.fast_behavior)
        st.guidance_confidence = float(plan.guidance_confidence)
        st.robot_clearance = str(getattr(plan_result, "robot_clearance", "heavy") or "heavy").strip().lower()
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
        robot_clearance: Optional[str] = None,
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

        clr = str(robot_clearance if robot_clearance is not None else st.robot_clearance).strip().lower()
        comms, adj = _extract_graph_structures(community_graph)
        reachable, _ = _resolve_clearance_reachability(
            curr_cid=curr_cid,
            own_pos=(float(own_pos[0]), float(own_pos[1])),
            comms=comms,
            adj=adj,
            robot_clearance=clr,
        )
        if not reachable:
            reachable = set(comms.keys())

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
                robot_clearance=clr,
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
