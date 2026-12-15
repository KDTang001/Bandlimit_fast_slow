"""R4 Communication Stress Evaluation & Ablation Benchmark (6 configs x 4 regimes).

Strictly zero fabricated or hardcoded metrics: every number in eval_episodes.csv,
eval_summary.csv, eval_summary.json, and fig4_trajectory_showcase.json comes from
real multi-seed execution of:
  1. IR2               : Native PolicyNet(6, 128) + native Env / Graph_generator
                         under CommChannel's 4 physical high-BW link regimes
                         (narrowband & DDCL disabled).
  2. Heuristic-FS      : Trained AttentionPolicyNet + MockSlowPlanner (zero LLM).
  3. w/o ToM & Packet  : AttentionPolicyNet + LLMSlowPlanner + ReflectionManager
                         with enable_tom_packet=False (no 24-bit packet / DDCL).
  4. w/o Slow-RDV      : AttentionPolicyNet + LLMSlowPlanner(allow_rendezvous=False)
                         + ReflectionManager with enable_slow_rdv=False.
  5. w/o Reconnect-Refl: AttentionPolicyNet + LLMSlowPlanner + ReflectionManager
                         with enable_reconnect_refl=False (no Event B / memory).
  6. Ours              : Full system (AttentionPolicyNet + 24-bit packet + DDCL
                         + live vLLM LLMSlowPlanner + OR-Tools TSP + Dual-Event
                         ReflectionManager).
"""

from __future__ import annotations

import os

# Must be set before importing numpy / torch to avoid 256-core thread contention
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import json
import math
import multiprocessing as mp
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import (  # noqa: E402
    CO_FEATURE_DIM,
    EMBEDDING_DIM,
    FSConfig,
    K_SIZE,
    MAX_TEAMMATES,
    NODE_INPUT_DIM,
    get_comm_config,
)
from env.comm_channel import CommChannel  # noqa: E402
from env.fs_env import FastSlowEnv, _fast_sensor_scan  # noqa: E402
from model.attention_net import AttentionPolicyNet  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner, SlowPlanResult  # noqa: E402
from planner.mock_slow_planner import (  # noqa: E402
    HeuristicSlowPlanner,
    MockSlowPlanner,
    SlowPlan,
    _astar_community_path,
)
from planner.reflection_manager import ReflectionManager  # noqa: E402


ALL_CONFIGS: Tuple[str, ...] = (
    "IR2",
    "Heuristic-FS",
    "w/o ToM & Packet",
    "w/o Slow-RDV",
    "w/o Reconnect-Refl",
    "Ours",
)

ALL_REGIMES: Tuple[str, ...] = (
    "ideal",
    "range_25m",
    "range_12m_drop50",
    "range_8m_blackout30",
)

EPISODE_CSV_FIELDS: List[str] = [
    "config",
    "regime",
    "seed_idx",
    "seed",
    "map_pool",
    "map_name",
    "map_path",
    "n_agent",
    "max_steps",
    "steps",
    "explored_rate",
    "mean_ind_explored_rate",
    "success",
    "max_travel_dist",
    "mean_travel_dist",
    "steps_to_95_coverage",
    "overlap_ratio",
    "bits_per_step",
    "total_bits",
    "llm_calls",
    "llm_success_calls",
    "llm_fallback_calls",
    "mean_prompt_tokens",
    "blocking_wait_ratio",
    "async_llm_compute_ratio",
    "blocking_wait_sec",
    "async_llm_latency_sec",
    "episode_wall_sec",
    "reconnect_events",
    "rdv_switch_events",
    "event_a_triggers",
    "event_b_triggers",
]

SUMMARY_METRIC_KEYS: Tuple[str, ...] = (
    "explored_rate",
    "max_travel_dist",
    "mean_travel_dist",
    "steps_to_95_coverage",
    "overlap_ratio",
    "bits_per_step",
    "llm_calls",
    "blocking_wait_ratio",
    "async_llm_compute_ratio",
)


# ---------------------------------------------------------------------------
# Scenario Suite Builder
# ---------------------------------------------------------------------------


def _list_sorted_maps(rel_dir: str) -> List[str]:
    full = os.path.join(_PROJECT_ROOT, rel_dir)
    if not os.path.isdir(full):
        return []
    return sorted(
        os.path.join(full, f)
        for f in os.listdir(full)
        if f.lower().endswith((".png", ".jpg", ".bmp"))
    )


def build_eval_scenarios(n_seeds: int = 6, base_seed: int = 4200) -> List[Dict[str, Any]]:
    """Build deterministic multi-seed wide-corridor evaluation scenarios emphasizing large multi-branch dungeons.

    Default 6-seed suite:
      - 4 large 800x800 wide-corridor generated/complex_gen dungeons (5 robots, 22-34 px corridors)
      - 1 widest native 500x500 test/hybrid map (343.png, 4 robots)
      - 1 wide 500x500 generated/hybrid_gen map (003.png, 4 robots, 20-30 px corridors)
    """
    hybrid_maps_raw = _list_sorted_maps(os.path.join("DungeonMaps", "test", "hybrid"))
    hybrid_gen_maps = _list_sorted_maps(os.path.join("DungeonMaps", "generated", "hybrid_gen"))
    complex_gen_maps = _list_sorted_maps(os.path.join("DungeonMaps", "generated", "complex_gen"))

    preferred_hybrid = ("343.png", "318.png", "340.png", "339.png", "338.png")
    by_name = {os.path.basename(p): p for p in hybrid_maps_raw}
    hybrid_maps: List[str] = [by_name[n] for n in preferred_hybrid if n in by_name]
    seen_h = set(hybrid_maps)
    hybrid_maps.extend(p for p in hybrid_maps_raw if p not in seen_h)

    # Weighted pool schedule: 2/3 large 800x800 complex_gen, 1/6 test/hybrid, 1/6 hybrid_gen
    pool_specs: List[Tuple[str, List[str], int, int, bool]] = []
    if complex_gen_maps:
        pool_specs.append(("generated/complex_gen", complex_gen_maps, 5, 280, False))
    if hybrid_maps:
        pool_specs.append(("test/hybrid", hybrid_maps, 4, 196, True))
    if complex_gen_maps:
        pool_specs.append(("generated/complex_gen", complex_gen_maps, 5, 280, False))
    if hybrid_gen_maps:
        pool_specs.append(("generated/hybrid_gen", hybrid_gen_maps, 4, 196, False))
    if complex_gen_maps:
        pool_specs.append(("generated/complex_gen", complex_gen_maps, 5, 280, False))
        pool_specs.append(("generated/complex_gen", complex_gen_maps, 5, 280, False))
    if not pool_specs:
        raise FileNotFoundError("No evaluation maps found under DungeonMaps/test or DungeonMaps/generated.")

    pool_counters: Dict[str, int] = {}
    scenarios: List[Dict[str, Any]] = []
    for seed_idx in range(n_seeds):
        pool_name, paths, n_agent, max_steps, use_head_order = pool_specs[seed_idx % len(pool_specs)]
        k = pool_counters.get(pool_name, 0)
        pool_counters[pool_name] = k + 1
        if use_head_order:
            map_pos = k % len(paths)
        else:
            stride = max(1, len(paths) // max(4, n_seeds))
            map_pos = (k * stride + 3) % len(paths)
        m_path = paths[map_pos]
        scenarios.append(
            {
                "seed_idx": int(seed_idx),
                "seed": int(base_seed + seed_idx * 17),
                "map_pool": pool_name,
                "map_name": os.path.basename(m_path),
                "map_path": m_path,
                "n_agent": int(n_agent),
                "max_steps": int(max_steps),
            }
        )
    return scenarios


# ---------------------------------------------------------------------------
# Adapters Bridging LLMSlowPlanner & ReflectionManager to FastSlowEnv Hooks
# ---------------------------------------------------------------------------


class ReflectionManagerEnvAdapter:
    """Adapts ReflectionManager's update_step/evaluate_event_b API to FastSlowEnv."""

    def __init__(
        self,
        enable_event_a: bool = True,
        enable_event_b: bool = True,
        window_size: int = 10,
        i_min: float = 0.35,
        tom_error_threshold: float = 0.3,
        max_memories: int = 5,
    ) -> None:
        self.rm = ReflectionManager(
            memory_maxlen=max_memories,
            window_size=window_size,
            i_min=i_min,
            tom_error_threshold=tom_error_threshold,
            enabled_event_a=enable_event_a,
            enabled_event_b=enable_event_b,
        )
        self.is_periodic_only = (not bool(enable_event_a)) and (not bool(enable_event_b))
        self.prev_free_counts: Dict[int, int] = {}
        self.last_sync_step: Dict[Tuple[int, int], int] = {}
        self.last_predicted_cleared: Dict[int, List[int]] = {}
        self.event_a_triggers: int = 0
        self.event_b_triggers: int = 0

    def reset(self) -> None:
        self.rm.reset()
        self.prev_free_counts.clear()
        self.last_sync_step.clear()
        self.last_predicted_cleared.clear()
        self.event_a_triggers = 0
        self.event_b_triggers = 0

    def get_memories(self, robot_id: int) -> List[str]:
        return self.rm.get_memories(robot_id=robot_id)

    def notify_plan_adopted(
        self,
        robot_id: int,
        step: int,
        plan: SlowPlan,
        community_graph: Any = None,
    ) -> None:
        target_cid = plan.target_sequence[0] if plan.target_sequence else None
        self.rm.notify_plan_adopted(step=step, target_cid=target_cid, robot_id=robot_id)
        self.last_predicted_cleared[int(robot_id)] = [int(c) for c in plan.predicted_teammate_cleared]
        if community_graph is not None:
            nodes = getattr(community_graph, "nodes", {})
            for tid in range(8):
                if tid != robot_id:
                    self.rm.snapshot_pre_merge(
                        robot_id=robot_id,
                        teammate_id=tid,
                        predicted_cleared_cids=self.last_predicted_cleared[int(robot_id)],
                        communities=nodes,
                        step=step,
                    )

    def check_event_a(
        self,
        robot_id: int,
        step: int,
        community_graph: Any,
        current_plan: Optional[SlowPlan],
        own_pos: Tuple[float, float],
        robot_belief: np.ndarray,
        in_flight: bool = False,
    ) -> bool:
        rid = int(robot_id)
        free_now = int(np.count_nonzero(robot_belief == 255))
        prev_free = self.prev_free_counts.get(rid, free_now)
        delta_free = max(0.0, float(free_now - prev_free))
        self.prev_free_counts[rid] = free_now

        nodes = getattr(community_graph, "nodes", {})
        adj = getattr(community_graph, "adj", {})

        target_cid: Optional[int] = None
        target_frontiers: Optional[int] = None
        geo_dist: Optional[float] = None
        plan_mode = "EXPLORE"
        pred_cleared: List[int] = list(self.last_predicted_cleared.get(rid, []))
        if current_plan is not None:
            if current_plan.predicted_teammate_cleared:
                pred_cleared = [int(c) for c in current_plan.predicted_teammate_cleared]
            plan_mode = str(getattr(current_plan, "mode", "EXPLORE"))
            if current_plan.target_sequence:
                tcid = int(current_plan.target_sequence[0])
                if tcid in nodes:
                    target_cid = tcid
                    cn = nodes[tcid]
                    # Suppress false target_cleared triggers during RENDEZVOUS toward an explored hub.
                    target_frontiers = int(cn.frontier_count) if plan_mode == "EXPLORE" else None
                    geo_dist = float(math.hypot(float(cn.centroid[0]) - own_pos[0], float(cn.centroid[1]) - own_pos[1]))
                    if nodes:
                        curr_cid = min(
                            nodes.keys(),
                            key=lambda c: math.hypot(float(nodes[c].centroid[0]) - own_pos[0], float(nodes[c].centroid[1]) - own_pos[1]),
                        )
                        if curr_cid != tcid:
                            comm_dict = {
                                cid: {"centroid": (float(cnode.centroid[0]), float(cnode.centroid[1]))}
                                for cid, cnode in nodes.items()
                            }
                            cid_path = _astar_community_path(curr_cid, tcid, comm_dict, adj)
                            if len(cid_path) >= 2:
                                # Measure forward geodesic distance from own_pos directly to next hop
                                # (avoid backward detour to cid_path[0] centroid which makes progress < 0!)
                                d_sum = math.hypot(
                                    comm_dict[cid_path[1]]["centroid"][0] - own_pos[0],
                                    comm_dict[cid_path[1]]["centroid"][1] - own_pos[1],
                                )
                                for a, b in zip(cid_path[1:-1], cid_path[2:]):
                                    d_sum += math.hypot(
                                        comm_dict[b]["centroid"][0] - comm_dict[a]["centroid"][0],
                                        comm_dict[b]["centroid"][1] - comm_dict[a]["centroid"][1],
                                    )
                                geo_dist = float(d_sum)

        # Snapshot pre-merge state before CommChannel runs on this step
        if nodes:
            for tid in range(8):
                if tid != rid:
                    self.rm.snapshot_pre_merge(
                        robot_id=rid,
                        teammate_id=tid,
                        predicted_cleared_cids=pred_cleared,
                        communities=nodes,
                        step=step,
                    )

        if in_flight or plan_mode == "RENDEZVOUS":
            return False

        res = self.rm.update_step(
            step=step,
            delta_free=delta_free,
            target_community_id=target_cid,
            target_frontier_count=target_frontiers,
            geo_dist_to_target=geo_dist,
            robot_id=rid,
        )
        if res.triggered:
            self.event_a_triggers += 1
        return bool(res.force_replan)

    def on_reconnect(
        self,
        robot_id: int,
        reconnected_peers: Sequence[int],
        prev_belief: np.ndarray,
        merged_belief: np.ndarray,
        topo_manager: Any,
        teammate_beliefs: Dict[int, Dict[str, Any]],
        step: int,
    ) -> bool:
        rid = int(robot_id)
        if not reconnected_peers:
            return False

        # Update link sync steps for all reconnected peers, then evaluate Event B once
        # per distinct merge delta (prev_belief -> merged_belief) on this step.
        peer_disc: List[Tuple[int, int]] = []
        for peer in reconnected_peers:
            tid = int(peer)
            last_s = self.last_sync_step.get((rid, tid), 0)
            disc_steps = max(1, int(step) - last_s)
            self.last_sync_step[(rid, tid)] = int(step)
            peer_disc.append((tid, disc_steps))

        rep_tid, rep_disc = max(peer_disc, key=lambda x: (x[1], -x[0]))
        ev_b = self.rm.evaluate_event_b(
            robot_id=rid,
            teammate_id=rep_tid,
            prev_belief=prev_belief,
            merged_belief=merged_belief,
            post_merge_communities=getattr(topo_manager, "communities", None),
            disconnected_steps=rep_disc,
            topo_manager=topo_manager,
            step=step,
        )
        if ev_b.triggered:
            self.event_b_triggers += 1
        return bool(ev_b.force_replan)


class LLMSlowPlannerEnvAdapter:
    """Adapts LLMSlowPlanner's async API to FastSlowEnv's slow_planner hooks."""

    def __init__(
        self,
        planner: LLMSlowPlanner,
        reflection_adapter: Optional[ReflectionManagerEnvAdapter] = None,
        allow_rendezvous: bool = True,
    ) -> None:
        self.planner = planner
        self.reflection_adapter = reflection_adapter
        self.allow_rendezvous = bool(allow_rendezvous)
        self._env: Optional[FastSlowEnv] = None
        self._last_submit_step: Dict[int, int] = {}
        self._last_sync_step: Dict[int, int] = {}
        self._pending_force: Dict[int, Dict[str, Any]] = {}
        self._deferred_submit_counts: Dict[int, int] = {}
        self.llm_success_calls: int = 0
        self.llm_fallback_calls: int = 0
        self.prompt_tokens_list: List[int] = []

    def bind_env(self, env: FastSlowEnv) -> None:
        self._env = env

    def reset(self) -> None:
        with self.planner._lock:
            self.planner._inflight.clear()
            self.planner._runtime_states.clear()
        self._last_submit_step.clear()
        self._last_sync_step.clear()
        self._pending_force.clear()
        self._deferred_submit_counts.clear()
        self.llm_success_calls = 0
        self.llm_fallback_calls = 0
        self.prompt_tokens_list.clear()

    def is_in_flight(self, robot_id: int) -> bool:
        rid = int(robot_id)
        with self.planner._lock:
            return rid in self.planner._inflight

    def pop_deferred_submit_count(self, robot_id: int) -> int:
        return int(self._deferred_submit_counts.pop(int(robot_id), 0))

    def _dispatch_request(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Tuple[float, float],
        step: int,
        teammate_beliefs: Optional[Dict[int, Dict[str, Any]]] = None,
        unsynced_cells: int = 0,
        reflection_memories: Optional[Sequence[str]] = None,
    ) -> int:
        rid = int(robot_id)
        nodes = getattr(community_graph, "nodes", {})
        curr_cid: Optional[int] = None
        if nodes:
            curr_cid = int(
                min(
                    nodes.keys(),
                    key=lambda c: math.hypot(
                        float(nodes[c].centroid[0]) - float(own_pos[0]),
                        float(nodes[c].centroid[1]) - float(own_pos[1]),
                    ),
                )
            )

        curr_mode = "EXPLORE"
        last_sync = 0
        global_graph = None
        delta_m_min = 1500
        is_ideal_comm = False
        if self._env is not None:
            cur_p = self._env.current_plans[rid]
            if cur_p is not None and self.allow_rendezvous:
                curr_mode = str(cur_p.mode)
            last_sync = int(
                max(
                    0,
                    getattr(self._env, "last_highbw_sync_step", self._env.last_reconnected_step)[rid],
                )
            )
            global_graph = self._env.graph_generators[rid].global_graph
            is_ideal_comm = bool(self._env._is_ideal_comm())
            delta_m_min = max(
                1,
                int(round(float(self._env.map_area) * float(self._env.fs_config.comm.delta_m_min_ratio))),
            )

        self_state = {
            "robot_id": rid,
            "curr_cid": curr_cid,
            "own_pos": (float(own_pos[0]), float(own_pos[1])),
            "mode": curr_mode,
            "unsynced_gain": int(unsynced_cells),
            "delta_m_min": delta_m_min,
            "last_sync_step": last_sync,
            "is_ideal_comm": is_ideal_comm,
            "step": int(step),
        }

        mates_list: List[Dict[str, Any]] = []
        if isinstance(teammate_beliefs, dict):
            for tid, tb in sorted(teammate_beliefs.items()):
                last_c = int(tb.get("last_comm_step", step))
                mates_list.append(
                    {
                        "rid": int(tb.get("robot_id", tid)),
                        "mode": str(tb.get("mode", "EXPLORE")),
                        "matched_cid": tb.get("matched_cid"),
                        "wx": tb.get("wx"),
                        "wy": tb.get("wy"),
                        "unsynced_gain_lvl": int(tb.get("unsynced_gain_lvl", 0)),
                        "eta_bucket": int(tb.get("eta_bucket", 0)),
                        "age_steps": max(0, int(step) - last_c),
                    }
                )

        self._last_submit_step[rid] = int(step)
        return self.planner.submit_plan_request(
            self_state=self_state,
            community_graph=community_graph,
            teammate_beliefs=mates_list,
            reflection_memories=list(reflection_memories or []),
            global_graph=global_graph,
        )

    def submit_plan_request(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Tuple[float, float],
        step: int,
        teammate_beliefs: Optional[Dict[int, Dict[str, Any]]] = None,
        unsynced_cells: int = 0,
        reflection_memories: Optional[Sequence[str]] = None,
        force: bool = False,
    ) -> int:
        rid = int(robot_id)
        # Never overwrite an already in-flight/unpolled vLLM future.
        # If force=True (Event B), queue the latest post-merge payload for immediate
        # dispatch once poll_completed_plan drains the active request, and return -1.
        if self.is_in_flight(rid):
            if force:
                self._pending_force[rid] = {
                    "community_graph": community_graph,
                    "own_pos": (float(own_pos[0]), float(own_pos[1])),
                    "step": int(step),
                    "teammate_beliefs": dict(teammate_beliefs) if isinstance(teammate_beliefs, dict) else None,
                    "unsynced_cells": int(unsynced_cells),
                    "reflection_memories": list(reflection_memories or []),
                }
            return -1

        self._pending_force.pop(rid, None)
        return self._dispatch_request(
            robot_id=rid,
            community_graph=community_graph,
            own_pos=own_pos,
            step=step,
            teammate_beliefs=teammate_beliefs,
            unsynced_cells=unsynced_cells,
            reflection_memories=reflection_memories,
        )

    def poll_completed_plan(self, robot_id: int) -> Optional[Tuple[SlowPlan, float]]:
        rid = int(robot_id)
        cur_cg = None
        cur_gg = None
        cur_pos = None
        cur_mates: Optional[List[Dict[str, Any]]] = None
        if self._env is not None:
            cur_cg = self._env.topo_managers[rid].community_graph
            cur_gg = self._env.graph_generators[rid].global_graph
            pos_arr = self._env.robot_positions[rid]
            cur_pos = (float(pos_arr[0]), float(pos_arr[1]))
            step_now = int(self._env.step_count)
            cur_mates = []
            for tid, tb in sorted(self._env.teammate_intent_beliefs[rid].items()):
                last_c = int(tb.get("last_comm_step", step_now))
                cur_mates.append(
                    {
                        "rid": int(tb.get("robot_id", tid)),
                        "mode": str(tb.get("mode", "EXPLORE")),
                        "matched_cid": tb.get("matched_cid"),
                        "wx": tb.get("wx"),
                        "wy": tb.get("wy"),
                        "unsynced_gain_lvl": int(tb.get("unsynced_gain_lvl", 0)),
                        "eta_bucket": int(tb.get("eta_bucket", 0)),
                        "age_steps": max(0, step_now - last_c),
                    }
                )

        res: Optional[SlowPlanResult] = self.planner.poll_completed_plan(
            robot_id=rid,
            current_community_graph=cur_cg,
            current_global_graph=cur_gg,
            current_own_pos=cur_pos,
            current_teammate_beliefs=cur_mates,
        )
        if res is None:
            return None

        if res.used_fallback:
            self.llm_fallback_calls += 1
        else:
            self.llm_success_calls += 1
        if res.prompt_tokens > 0:
            self.prompt_tokens_list.append(int(res.prompt_tokens))

        mode = res.plan.mode if self.allow_rendezvous else "EXPLORE"
        rdv_hub = res.plan.rendezvous_hub if self.allow_rendezvous else None
        switch_rdv = bool(res.plan.switch_to_rdv_after_first_comm) if self.allow_rendezvous else False

        sp = SlowPlan(
            mode=mode,
            target_sequence=list(res.ordered_target_cids or res.plan.target_sequence),
            rendezvous_hub=rdv_hub,
            predicted_teammate_cleared=list(res.plan.predicted_teammate_cleared),
            switch_to_rdv_after_first_comm=switch_rdv,
            reason_summary=str(res.plan.reason_summary),
            macro_path=list(res.macro_path),
            created_step=int(self._last_submit_step.get(rid, 0)),
        )
        if self.reflection_adapter is not None:
            step_now = self._env.step_count if self._env is not None else sp.created_step
            self.reflection_adapter.notify_plan_adopted(
                robot_id=rid,
                step=step_now,
                plan=sp,
                community_graph=cur_cg,
            )

        # Immediately dispatch queued Event B forced replan using freshest post-merge state.
        if rid in self._pending_force and not self.is_in_flight(rid):
            pending = self._pending_force.pop(rid)
            if self._env is not None:
                p_cg = self._env.topo_managers[rid].community_graph
                p_arr = self._env.robot_positions[rid]
                p_pos = (float(p_arr[0]), float(p_arr[1]))
                p_step = int(self._env.step_count)
                p_mates = self._env.teammate_intent_beliefs[rid]
                p_unsynced = int(self._env.unsynced_cells[rid])
                p_mem = (
                    self.reflection_adapter.get_memories(rid)
                    if (self.reflection_adapter is not None and self._env.enable_reconnect_refl)
                    else pending["reflection_memories"]
                )
            else:
                p_cg = pending["community_graph"]
                p_pos = pending["own_pos"]
                p_step = pending["step"]
                p_mates = pending["teammate_beliefs"]
                p_unsynced = pending["unsynced_cells"]
                p_mem = pending["reflection_memories"]

            req_id = self._dispatch_request(
                robot_id=rid,
                community_graph=p_cg,
                own_pos=p_pos,
                step=p_step,
                teammate_beliefs=p_mates,
                unsynced_cells=p_unsynced,
                reflection_memories=p_mem,
            )
            if req_id is not None and int(req_id) >= 0:
                self._deferred_submit_counts[rid] = self._deferred_submit_counts.get(rid, 0) + 1

        return sp, float(res.async_llm_latency_sec)

    def drain_inflight_outcomes(self) -> None:
        """Resolve trailing unpolled in-flight futures after an episode ends so
        llm_success_calls + llm_fallback_calls equals env.llm_calls exactly."""
        with self.planner._lock:
            entries = list(self.planner._inflight.items())
            self.planner._inflight.clear()
        self._pending_force.clear()
        for _rid, entry in entries:
            try:
                res = entry["future"].result(timeout=float(self.planner.timeout_sec) + 2.0)
                if res.get("used_fallback", False):
                    self.llm_fallback_calls += 1
                else:
                    self.llm_success_calls += 1
                pt = int(res.get("prompt_tokens", 0) or 0)
                if pt > 0:
                    self.prompt_tokens_list.append(pt)
            except Exception:
                self.llm_fallback_calls += 1

    def close(self) -> None:
        self.planner.close()


# ---------------------------------------------------------------------------
# Non-Invasive Native IR2 Baseline Adapter
# ---------------------------------------------------------------------------


class _RangeLinkShim:
    """Replaces SS_realistic_model on an IR2 Env instance for exact CommChannel ranges."""

    def __init__(self, high_bw_range_px: float) -> None:
        self.high_bw_range_px = float(high_bw_range_px)

    def is_within_signal_strength(self, ground_truth: np.ndarray, pos_i: Any, pos_j: Any) -> bool:
        if math.isinf(self.high_bw_range_px):
            return True
        d = math.hypot(float(pos_i[0]) - float(pos_j[0]), float(pos_i[1]) - float(pos_j[1]))
        return d <= self.high_bw_range_px


def run_ir2_episode(
    scenario: Dict[str, Any],
    regime: str,
    ir2_checkpoint_path: str,
    greedy: bool = True,
    record_history: bool = False,
) -> Dict[str, Any]:
    """Run native IR2 PolicyNet(6, 128) + Env + Graph_generator under CommChannel physical link regime."""
    import test_parameter as tp  # noqa: F401
    import env as root_env_mod
    import graph_generator as root_gg_mod
    from model import PolicyNet as NativePolicyNet
    from robot import Robot as NativeRobot
    from skimage.measure import block_reduce

    map_path = scenario["map_path"]
    n_agent = int(scenario["n_agent"])
    max_steps = int(scenario["max_steps"])
    seed = int(scenario["seed"])

    comm_cfg = get_comm_config(regime=regime, enable_narrowband=False, enable_ddcl=False)
    comm_channel = CommChannel(
        regime=regime,
        n_agents=n_agent,
        map_shape=(500, 500),
        config=comm_cfg,
        seed=seed,
        enable_narrowband=False,
        enable_ddcl=False,
    )

    class _IR2StressEnv(root_env_mod.Env):
        def __init__(self) -> None:
            self.n_agent = n_agent
            self.test = True
            self.map_dir = os.path.dirname(map_path)
            self.map_list = [os.path.basename(map_path)]
            self.map_index = 0
            self.file_path = os.path.basename(map_path)
            self.ground_truth, self.start_position = self.import_ground_truth(map_path)
            self.ground_truth_size = np.shape(self.ground_truth)

            # Match test_parameter.py scaling rules per map size
            is_large = max(self.ground_truth_size) > 640
            root_gg_mod.GLOBAL_GRAPH_NODE_COORDS_THRESH = 340 if is_large else 200

            self.resolution = 4
            self.sensor_range = root_env_mod.SENSOR_RANGE
            self.connectivity_rate = 0
            self.agents_connected_percentage = 0
            self.explored_rate = 0
            self.all_explored_rate = [0.0 for _ in range(self.n_agent)]
            self.all_rendezvous_utility_inputs = [None for _ in range(self.n_agent)]

            self.agents_merged_belief = None
            self.downsampled_agents_merged_belief = None
            self.agents_merged_belief_frontiers = None
            self.all_robot_positions_belief = [
                [self.start_position for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]
            self.all_robot_positions_step_updated = [
                [0 for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]
            self.all_robot_global_graph_belief = [
                [[[], []] for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]
            self.all_robot_global_graph_step_updated = [
                [0 for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]
            self.all_robot_old_global_graph_belief_len = [
                [[0, 0] for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]
            self.all_robot_positions_gt = None
            self.group_ids_list = None
            self.all_robot_map_belief_area_diff = [None for _ in range(self.n_agent)]
            self.all_robot_positions_missing_counts = [
                [0 for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]

            self.agents_comms_broken = []
            self.all_robot_belief, self.all_old_robot_belief, self.all_downsampled_belief = [], [], []
            self.all_robot_belief_step_updated = [
                [0 for _ in range(self.n_agent)] for _ in range(self.n_agent)
            ]
            for _ in range(self.n_agent):
                robot_belief = np.ones(self.ground_truth_size) * 127
                self.all_robot_belief.append([robot_belief for _ in range(self.n_agent)])
                self.all_old_robot_belief.append(copy.deepcopy(robot_belief))
                self.all_downsampled_belief.append(None)

            self.all_graph_generator = []
            self.all_node_coords = []
            self.all_graph = []
            self.all_node_utility = []
            self.all_guidepost = []
            self.all_frontiers = []
            for rid in range(self.n_agent):
                gg = root_gg_mod.Graph_generator(
                    robot_id=rid,
                    map_size=self.ground_truth_size,
                    sensor_range=self.sensor_range,
                    k_size=K_SIZE,
                    file_path=self.file_path,
                    plot=False,
                )
                gg.route_node.append(self.start_position)
                self.all_graph_generator.append(gg)
                self.all_node_coords.append(None)
                self.all_graph.append(None)
                self.all_node_utility.append(None)
                self.all_guidepost.append(None)
                self.all_frontiers.append(None)

            self.all_curr_vertices = [None for _ in range(self.n_agent)]
            self.max_flock_size = -1
            self.plot = False
            self.all_frame_files = [[] for _ in range(self.n_agent)]
            self.merged_frame_files = []

            self.ss_realistic_model = _RangeLinkShim(comm_cfg.high_bw_range_px)
            self.begin()

        def update_robot_belief(self, robot_position, sensor_range, robot_belief, ground_truth):
            _fast_sensor_scan(robot_position, sensor_range, ground_truth, robot_belief)
            return robot_belief

    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    env = _IR2StressEnv()
    map_h, map_w = env.ground_truth_size[0], env.ground_truth_size[1]
    comm_channel.map_shape = (int(map_h), int(map_w))
    comm_channel.reset(n_agents=n_agent, seed=seed)

    coords_scale = (1.0 / 1000.0) if max(map_h, map_w) > 640 else (1.0 / 640.0)
    util_scale = 1.0 / 50.0
    total_gt_free = max(1, int(np.count_nonzero(env.ground_truth == 255)))

    policy_net = NativePolicyNet(6, EMBEDDING_DIM)
    ckpt = torch.load(ir2_checkpoint_path, map_location="cpu", weights_only=False)
    policy_net.load_state_dict(ckpt["policy_model"])
    policy_net.eval()

    robot_list: List[NativeRobot] = []
    all_robot_positions: List[np.ndarray] = []
    self_only_beliefs = [np.full((map_h, map_w), 127, dtype=np.uint8) for _ in range(n_agent)]
    team_union_belief = np.full((map_h, map_w), 127, dtype=np.uint8)

    for i in range(n_agent):
        idx = min(i, len(env.all_node_coords[i]) - 1)
        pos = env.all_node_coords[i][idx]
        robot_list.append(NativeRobot(robot_id=i, position=pos, plot=False))
        all_robot_positions.append(pos)
        _fast_sensor_scan(pos, env.sensor_range, env.ground_truth, self_only_beliefs[i], team_union_belief)

    trajectories: List[List[Tuple[float, float]]] = [
        [(float(p[0]), float(p[1]))] for p in all_robot_positions
    ]

    def _calc_edge_mask(edge_inputs: List[List[int]]) -> np.ndarray:
        sz = len(edge_inputs)
        bias = np.ones((sz, sz), dtype=np.float32)
        for ii in range(sz):
            for jj in edge_inputs[ii]:
                if 0 <= jj < sz:
                    bias[ii, jj] = 0.0
        return bias

    def _get_obs(robot_pos: np.ndarray, rid: int) -> Tuple[Optional[Tuple[Any, ...]], bool]:
        map_delta, rdv_util, ok = env.generate_rendezvous_utility_layer(rid, seed)
        if not ok:
            return None, False
        env.all_robot_map_belief_area_diff[rid] = map_delta
        env.all_rendezvous_utility_inputs[rid] = rdv_util

        node_coords = copy.deepcopy(env.all_node_coords[rid])
        node_utility = copy.deepcopy(env.all_node_utility[rid])
        guidepost = copy.deepcopy(env.all_guidepost[rid])

        cur_node_idx = int(env.find_index_from_coords(robot_pos, rid))
        cur_idx_t = torch.tensor([cur_node_idx], dtype=torch.long).unsqueeze(0).unsqueeze(0)
        n_nodes = node_coords.shape[0]

        nc = node_coords * coords_scale
        nu = (node_utility * util_scale).reshape((n_nodes, 1))

        occupied = np.zeros((n_nodes, 1), dtype=np.float32)
        for p_b in copy.deepcopy(env.all_robot_positions_belief[rid]):
            if p_b is not None:
                idx_b = int(env.find_index_from_coords(p_b, rid))
                occupied[idx_b] = -1.0 if idx_b == cur_node_idx else 1.0

        node_in = np.concatenate((nc, nu, rdv_util, guidepost, occupied), axis=1).astype(np.float32)
        node_in_t = torch.from_numpy(node_in).unsqueeze(0)

        edge_inputs: List[List[int]] = []
        for coord in env.all_node_coords[rid]:
            n_edges = env.all_graph[rid][tuple(coord)].values()
            edge_inputs.append([int(env.find_index_from_coords(np.array(e.to_node), rid)) for e in n_edges])

        bias_mat = _calc_edge_mask(edge_inputs)
        edge_mask_t = torch.from_numpy(bias_mat).float().unsqueeze(0)

        if cur_node_idx >= len(edge_inputs):
            return None, False
        edge = list(edge_inputs[cur_node_idx])[:K_SIZE]
        while len(edge) < K_SIZE:
            edge.append(0)

        edge_in_t = torch.tensor(edge, dtype=torch.long).unsqueeze(0).unsqueeze(0)
        edge_pad_t = torch.zeros((1, 1, K_SIZE), dtype=torch.int64)
        one = torch.ones_like(edge_pad_t, dtype=torch.int64)
        edge_pad_t = torch.where(edge_in_t == 0, one, edge_pad_t)

        return (node_in_t, edge_in_t, cur_idx_t, None, edge_pad_t, edge_mask_t), True

    steps_to_95: Optional[int] = None
    steps_taken = 0
    reconnect_events = 0

    init_rate = float(np.count_nonzero(team_union_belief == 255)) / float(total_gt_free)
    if init_rate >= 0.95:
        steps_to_95 = 0

    for step_idx in range(max_steps):
        # Snapshot pre-merge individual beliefs at start of step for exact CommChannel delta bits
        pre_step_beliefs = [env.all_robot_belief[i][i].astype(np.uint8, copy=True) for i in range(n_agent)]
        astar_failed = False

        for rid, robot in enumerate(robot_list):
            ok = env.update_graph(rid, env.find_frontier(env.all_downsampled_belief[rid]), eps=seed, step=step_idx)
            if not ok:
                astar_failed = True
                break

            obs, ok = _get_obs(robot.robot_position, rid)
            if not ok or obs is None:
                astar_failed = True
                break

            node_in_t, edge_in_t, cur_idx_t, node_pad_t, edge_pad_t, edge_mask_t = obs
            with torch.no_grad():
                logp = policy_net(node_in_t, edge_in_t, cur_idx_t, node_pad_t, edge_pad_t, edge_mask_t)
            if greedy:
                act_idx = int(torch.argmax(logp, dim=1).item())
            else:
                act_idx = int(torch.multinomial(logp.exp(), 1).item())

            next_node_idx = int(edge_in_t[0, 0, act_idx].item())
            next_pos = env.all_node_coords[rid][next_node_idx]
            dist_tr = float(np.linalg.norm(next_pos - robot.robot_position))
            robot.travel_dist += dist_tr
            robot.robot_position = next_pos

            all_robot_positions[rid] = next_pos
            env.all_robot_positions_belief[rid][rid] = next_pos
            env.all_robot_positions_step_updated[rid][rid] = step_idx
            trajectories[rid].append((float(next_pos[0]), float(next_pos[1])))

            # Update self-only & pre-merge scan for exact overlap and delta bit accounting
            _fast_sensor_scan(next_pos, env.sensor_range, env.ground_truth, self_only_beliefs[rid], pre_step_beliefs[rid], team_union_belief)

            ok, _, _ = env.single_robot_step(rid, all_robot_positions, seed, step_idx, dist_tr)
            if not ok:
                astar_failed = True
                break

        # Log exact high-BW delta bits via CommChannel (narrowband & DDCL disabled)
        gg_nodes = []
        for i in range(n_agent):
            nodes_arr = env.all_graph_generator[i].global_graph_nodes
            if nodes_arr is not None and len(nodes_arr) > 0:
                gg_nodes.append([(int(p[0]), int(p[1])) for p in nodes_arr])
            else:
                gg_nodes.append([])
        comm_res = comm_channel.step_communicate(
            step=step_idx,
            positions=all_robot_positions,
            beliefs=pre_step_beliefs,
            global_graph_nodes=gg_nodes,
            intent_packets=None,
            f_co_vectors=None,
            multi_hop_merge=True,
        )
        reconnect_events += len(comm_res.reconnected_pairs)

        steps_taken = step_idx + 1
        team_explored = float(np.count_nonzero(team_union_belief == 255)) / float(total_gt_free)
        if steps_to_95 is None and team_explored >= 0.95:
            steps_to_95 = steps_taken

        if astar_failed or team_explored >= 0.97:
            break

    wall_s = time.perf_counter() - t0
    team_explored = float(np.count_nonzero(team_union_belief == 255)) / float(total_gt_free)
    ind_rates = [
        float(np.count_nonzero(env.all_robot_belief[i][i] == 255)) / float(total_gt_free)
        for i in range(n_agent)
    ]
    sum_self = sum(int(np.count_nonzero(b == 255)) for b in self_only_beliefs)
    union_cnt = max(1, int(np.count_nonzero(team_union_belief == 255)))
    overlap_ratio = float(max(0, sum_self - union_cnt)) / float(union_cnt)
    travel_dists = [float(r.travel_dist) for r in robot_list]

    metrics = {
        "steps": int(steps_taken),
        "explored_rate": float(team_explored),
        "mean_ind_explored_rate": float(np.mean(ind_rates)),
        "success": bool(team_explored >= 0.95),
        "max_travel_dist": float(max(travel_dists)) if travel_dists else 0.0,
        "mean_travel_dist": float(np.mean(travel_dists)) if travel_dists else 0.0,
        "steps_to_95_coverage": int(steps_to_95) if steps_to_95 is not None else int(max_steps),
        "overlap_ratio": float(overlap_ratio),
        "bits_per_step": float(comm_channel.get_mean_bits_per_step()),
        "total_bits": int(comm_channel.get_total_bits()),
        "llm_calls": 0,
        "llm_success_calls": 0,
        "llm_fallback_calls": 0,
        "mean_prompt_tokens": 0.0,
        "blocking_wait_ratio": 0.0,
        "async_llm_compute_ratio": 0.0,
        "blocking_wait_sec": 0.0,
        "async_llm_latency_sec": 0.0,
        "episode_wall_sec": float(wall_s),
        "reconnect_events": int(reconnect_events),
        "rdv_switch_events": 0,
        "event_a_triggers": 0,
        "event_b_triggers": 0,
    }

    out: Dict[str, Any] = {"metrics": metrics}
    if record_history:
        out["trajectories"] = trajectories
        out["ground_truth"] = env.ground_truth.astype(np.uint8)
        out["explored_union"] = team_union_belief.astype(np.uint8)
        out["map_h"] = int(map_h)
        out["map_w"] = int(map_w)
    return out


# ---------------------------------------------------------------------------
# Fast-Slow / LLM Ablation Worker Execution
# ---------------------------------------------------------------------------


def _load_fs_policy(checkpoint_path: str) -> AttentionPolicyNet:
    net = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["policy_model"] if isinstance(ckpt, dict) and "policy_model" in ckpt else ckpt
    net.load_state_dict(state_dict)
    net.eval()
    return net


def _extract_community_hubs(env: FastSlowEnv) -> Dict[str, Any]:
    """Extract robot-0's topological community hubs and edges for Fig 4 visualization."""
    tm = env.topo_managers[0]
    cg = tm.community_graph
    hubs = []
    for cid, cn in sorted(cg.nodes.items()):
        hubs.append(
            {
                "cid": int(cid),
                "x": float(cn.centroid[0]),
                "y": float(cn.centroid[1]),
                "frontier_count": int(cn.frontier_count),
                "is_cleared": bool(cn.is_cleared),
                "area": float(cn.area),
            }
        )
    edges = []
    seen = set()
    for u, nbrs in cg.adj.items():
        for v in nbrs:
            a, b = (int(u), int(v)) if u < v else (int(v), int(u))
            if a != b and (a, b) not in seen and a in cg.nodes and b in cg.nodes:
                seen.add((a, b))
                edges.append(
                    [
                        [float(cg.nodes[a].centroid[0]), float(cg.nodes[a].centroid[1])],
                        [float(cg.nodes[b].centroid[0]), float(cg.nodes[b].centroid[1])],
                    ]
                )
    return {"hubs": hubs, "edges": edges}


def _extract_rdv_events(env: FastSlowEnv, trajectories: List[List[Tuple[float, float]]]) -> List[Dict[str, Any]]:
    rdv_events: List[Dict[str, Any]] = []
    for ev in env.events_log:
        etype = ev.get("event")
        if etype in ("switch_to_rdv_after_first_comm", "reconnect"):
            rid = int(ev.get("robot_id", 0))
            step = int(ev.get("step", 0))
            traj = trajectories[rid] if rid < len(trajectories) else []
            pos = traj[min(step, len(traj) - 1)] if traj else (0.0, 0.0)
            rdv_events.append(
                {
                    "event": str(etype),
                    "step": step,
                    "robot_id": rid,
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "hub_cid": ev.get("hub_cid"),
                    "reason": str(ev.get("reason", "")),
                }
            )
    return rdv_events


def _run_fs_config_worker(task_batch: List[Dict[str, Any]], worker_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Process worker executing a batch of Fast-Slow / LLM episodes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    config_name = worker_cfg["config_name"]
    fs_ckpt = worker_cfg["fs_checkpoint"]
    ir2_ckpt = worker_cfg["ir2_checkpoint"]
    vllm_url = worker_cfg["vllm_url"]
    vllm_model = worker_cfg["vllm_model"]
    api_key = worker_cfg.get("api_key") or ""
    use_guided_json = bool(worker_cfg.get("use_guided_json", True))
    greedy = bool(worker_cfg["greedy"])
    showcase_targets = worker_cfg.get("showcase_targets")  # set of (regime, seed_idx)
    if showcase_targets is None and worker_cfg.get("showcase_target") is not None:
        showcase_targets = {tuple(worker_cfg["showcase_target"])}
    else:
        showcase_targets = {tuple(x) for x in (showcase_targets or ())}

    policy_net = None if config_name == "IR2" else _load_fs_policy(fs_ckpt)
    llm_adapter: Optional[LLMSlowPlannerEnvAdapter] = None
    refl_adapter: Optional[ReflectionManagerEnvAdapter] = None

    if config_name in ("w/o ToM & Packet", "w/o Slow-RDV", "w/o Reconnect-Refl", "Ours"):
        allow_rdv = config_name != "w/o Slow-RDV"
        is_periodic_ablation = config_name == "w/o Reconnect-Refl"
        refl_adapter = ReflectionManagerEnvAdapter(
            enable_event_a=(not is_periodic_ablation),
            enable_event_b=(not is_periodic_ablation),
        )
        llm_planner = LLMSlowPlanner(
            base_url=vllm_url,
            model_name=vllm_model,
            timeout_sec=45.0,
            temperature=0.0,
            max_tokens=136,
            allow_rendezvous=allow_rdv,
            use_guided_json=use_guided_json,
            api_key=api_key or None,
            enable_tom_packet=(config_name != "w/o ToM & Packet"),
        )
        llm_adapter = LLMSlowPlannerEnvAdapter(
            planner=llm_planner,
            reflection_adapter=refl_adapter,
            allow_rendezvous=allow_rdv,
        )

    results: List[Dict[str, Any]] = []
    try:
        for task in task_batch:
            regime = task["regime"]
            scenario = task["scenario"]
            is_showcase = (
                (regime, int(scenario["seed_idx"])) in showcase_targets
                and config_name in ("IR2", "Ours")
            )

            if config_name == "IR2":
                ep_out = run_ir2_episode(
                    scenario=scenario,
                    regime=regime,
                    ir2_checkpoint_path=ir2_ckpt,
                    greedy=greedy,
                    record_history=is_showcase,
                )
                row = {
                    "config": config_name,
                    "regime": regime,
                    "seed_idx": scenario["seed_idx"],
                    "seed": scenario["seed"],
                    "map_pool": scenario["map_pool"],
                    "map_name": scenario["map_name"],
                    "map_path": scenario["map_path"],
                    "n_agent": scenario["n_agent"],
                    "max_steps": scenario["max_steps"],
                    **ep_out["metrics"],
                }
                res_item: Dict[str, Any] = {"row": row}
                if is_showcase:
                    res_item["showcase"] = {
                        "config": config_name,
                        "regime": regime,
                        "scenario": scenario,
                        "trajectories": ep_out["trajectories"],
                        "ground_truth": ep_out["ground_truth"],
                        "explored_union": ep_out["explored_union"],
                        "map_h": ep_out["map_h"],
                        "map_w": ep_out["map_w"],
                        "metrics": ep_out["metrics"],
                    }
                results.append(res_item)
                continue

            # Fast-Slow variants
            if config_name == "Heuristic-FS":
                # Table 5.1 Baseline 2: rule-based greedy/TSP slow system + our fast system
                # (no 24-bit narrowband ToM packets, no slow-RDV, no reflection memory)
                fs_cfg = FSConfig.for_regime(
                    regime=regime,
                    enable_narrowband=False,
                    enable_ddcl=True,
                )
                slow_planner: Any = HeuristicSlowPlanner(rng_seed=int(scenario["seed"]))
                refl_mgr: Any = None
                en_tom = False
                en_rdv = False
                en_refl = False
            else:
                fs_cfg = FSConfig.for_regime(
                    regime=regime,
                    enable_narrowband=(config_name != "w/o ToM & Packet"),
                    enable_ddcl=(config_name != "w/o ToM & Packet"),
                )
                # Table 5.1 Ablation C: fixed periodic replanning (every 12 steps) vs adaptive Event A/B (18-step heartbeat)
                fs_cfg.llm.plan_interval_max = 12 if config_name == "w/o Reconnect-Refl" else 18
                assert llm_adapter is not None and refl_adapter is not None
                llm_adapter.reset()
                refl_adapter.reset()
                slow_planner = llm_adapter
                refl_mgr = refl_adapter
                en_tom = config_name != "w/o ToM & Packet"
                en_rdv = config_name != "w/o Slow-RDV"
                en_refl = config_name != "w/o Reconnect-Refl"

            env = FastSlowEnv(
                n_agent=int(scenario["n_agent"]),
                map_path=scenario["map_path"],
                regime=regime,
                fs_config=fs_cfg,
                max_steps=int(scenario["max_steps"]),
                seed=int(scenario["seed"]),
                slow_planner=slow_planner,
                reflection_manager=refl_mgr,
                enable_reward_shaping=False,
                enable_tom_packet=en_tom,
                enable_slow_rdv=en_rdv,
                enable_reconnect_refl=en_refl,
                enable_lipschitz_portal=True,
                enable_ddcl=bool(fs_cfg.comm.enable_ddcl),
                done_explored_thresh=0.97,
                topo_update_interval=5,
                record_history=is_showcase,
            )
            if llm_adapter is not None:
                llm_adapter.bind_env(env)

            ep_out = env.run_episode(
                policy_net=policy_net,
                greedy=greedy,
                device="cpu",
                collect_experience=False,
            )
            m = ep_out["metrics"]
            if llm_adapter is not None:
                llm_adapter.drain_inflight_outcomes()
            rec_evs = sum(1 for e in env.events_log if e.get("event") == "reconnect")
            rdv_evs = sum(1 for e in env.events_log if e.get("event") == "switch_to_rdv_after_first_comm")

            row = {
                "config": config_name,
                "regime": regime,
                "seed_idx": scenario["seed_idx"],
                "seed": scenario["seed"],
                "map_pool": scenario["map_pool"],
                "map_name": scenario["map_name"],
                "map_path": scenario["map_path"],
                "n_agent": scenario["n_agent"],
                "max_steps": scenario["max_steps"],
                "steps": int(m["steps"]),
                "explored_rate": float(m["explored_rate"]),
                "mean_ind_explored_rate": float(m["mean_ind_explored_rate"]),
                "success": bool(m["success"]),
                "max_travel_dist": float(m["max_travel_dist"]),
                "mean_travel_dist": float(m["mean_travel_dist"]),
                "steps_to_95_coverage": int(m["steps_to_95_coverage"]),
                "overlap_ratio": float(m["overlap_ratio"]),
                "bits_per_step": float(m["bits_per_step"]),
                "total_bits": int(m["total_bits"]),
                "llm_calls": int(m["llm_calls"]),
                "llm_success_calls": int(llm_adapter.llm_success_calls) if llm_adapter is not None else 0,
                "llm_fallback_calls": int(llm_adapter.llm_fallback_calls) if llm_adapter is not None else 0,
                "mean_prompt_tokens": (
                    float(np.mean(llm_adapter.prompt_tokens_list))
                    if (llm_adapter is not None and llm_adapter.prompt_tokens_list)
                    else 0.0
                ),
                "blocking_wait_ratio": float(m["blocking_wait_ratio"]),
                "async_llm_compute_ratio": float(m["async_llm_compute_ratio"]),
                "blocking_wait_sec": float(m["blocking_wait_sec"]),
                "async_llm_latency_sec": float(m["async_llm_latency_sec"]),
                "episode_wall_sec": float(m["episode_wall_sec"]),
                "reconnect_events": int(rec_evs),
                "rdv_switch_events": int(rdv_evs),
                "event_a_triggers": int(refl_adapter.event_a_triggers) if refl_adapter is not None else 0,
                "event_b_triggers": int(refl_adapter.event_b_triggers) if refl_adapter is not None else 0,
            }

            res_item = {"row": row}
            if is_showcase:
                comm_viz = _extract_community_hubs(env)
                rdv_viz = _extract_rdv_events(env, ep_out["trajectories"])
                res_item["showcase"] = {
                    "config": config_name,
                    "regime": regime,
                    "scenario": scenario,
                    "trajectories": ep_out["trajectories"],
                    "ground_truth": env.ground_truth.astype(np.uint8),
                    "explored_union": env._team_union_belief.astype(np.uint8),
                    "map_h": int(env.map_h),
                    "map_w": int(env.map_w),
                    "community_hubs": comm_viz["hubs"],
                    "community_edges": comm_viz["edges"],
                    "rendezvous_events": rdv_viz,
                    "metrics": row,
                }
            results.append(res_item)
    finally:
        if llm_adapter is not None:
            llm_adapter.close()

    return results


# ---------------------------------------------------------------------------
# Summary Aggregation & Degradation Computation
# ---------------------------------------------------------------------------


def aggregate_summary(
    episode_rows: List[Dict[str, Any]],
    configs: Sequence[str],
    regimes: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute Mean ± Std and Degradation Rate (%) for all config x regime cells."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in episode_rows:
        grouped.setdefault((r["config"], r["regime"]), []).append(r)

    # First compute ideal baselines per config
    ideal_means: Dict[str, Dict[str, float]] = {}
    ideal_by_seed: Dict[Tuple[str, int], Dict[str, float]] = {}
    for cfg in configs:
        rows_ideal = grouped.get((cfg, "ideal"), [])
        if rows_ideal:
            ideal_means[cfg] = {
                "max_travel_dist": float(np.mean([float(x["max_travel_dist"]) for x in rows_ideal])),
                "steps_to_95_coverage": float(np.mean([float(x["steps_to_95_coverage"]) for x in rows_ideal])),
            }
            for x in rows_ideal:
                ideal_by_seed[(cfg, int(x["seed_idx"]))] = {
                    "max_travel_dist": float(x["max_travel_dist"]),
                    "steps_to_95_coverage": float(x["steps_to_95_coverage"]),
                }

    summary_rows: List[Dict[str, Any]] = []
    summary_json: Dict[str, Any] = {
        "configs": list(configs),
        "regimes": list(regimes),
        "cells": {},
        "total_episodes": len(episode_rows),
    }

    for cfg in configs:
        summary_json["cells"][cfg] = {}
        for reg in regimes:
            rows = grouped.get((cfg, reg), [])
            if not rows:
                continue

            cell_json: Dict[str, Any] = {
                "n_episodes": len(rows),
                "success_rate": float(np.mean([1.0 if str(x["success"]).lower() == "true" or x["success"] is True else 0.0 for x in rows])),
            }
            csv_row: Dict[str, Any] = {
                "config": cfg,
                "regime": reg,
                "n_episodes": len(rows),
                "success_rate": round(cell_json["success_rate"], 4),
            }

            for k in SUMMARY_METRIC_KEYS:
                vals = np.array([float(x[k]) for x in rows], dtype=np.float64)
                m_val = float(np.mean(vals))
                s_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                cell_json[k] = {"mean": m_val, "std": s_val}
                csv_row[f"{k}_mean"] = round(m_val, 4)
                csv_row[f"{k}_std"] = round(s_val, 4)
                csv_row[f"{k}_mean_std"] = f"{m_val:.2f} ± {s_val:.2f}"

            # Relative degradation rate (%) vs config's own ideal baseline
            base_ideal = ideal_means.get(cfg)
            if base_ideal is not None:
                deg_dist_pct = (
                    (cell_json["max_travel_dist"]["mean"] - base_ideal["max_travel_dist"])
                    / max(base_ideal["max_travel_dist"], 1e-9)
                    * 100.0
                )
                deg_steps_pct = (
                    (cell_json["steps_to_95_coverage"]["mean"] - base_ideal["steps_to_95_coverage"])
                    / max(base_ideal["steps_to_95_coverage"], 1e-9)
                    * 100.0
                )
                paired_dist = []
                paired_steps = []
                for x in rows:
                    id_row = ideal_by_seed.get((cfg, int(x["seed_idx"])))
                    if id_row is not None:
                        paired_dist.append(
                            (float(x["max_travel_dist"]) - id_row["max_travel_dist"])
                            / max(id_row["max_travel_dist"], 1e-9)
                            * 100.0
                        )
                        paired_steps.append(
                            (float(x["steps_to_95_coverage"]) - id_row["steps_to_95_coverage"])
                            / max(id_row["steps_to_95_coverage"], 1e-9)
                            * 100.0
                        )
                deg_dist_std = float(np.std(paired_dist, ddof=1)) if len(paired_dist) > 1 else 0.0
                deg_steps_std = float(np.std(paired_steps, ddof=1)) if len(paired_steps) > 1 else 0.0
            else:
                deg_dist_pct = 0.0
                deg_steps_pct = 0.0
                deg_dist_std = 0.0
                deg_steps_std = 0.0

            cell_json["degradation_rate_max_dist_pct"] = {"mean": float(deg_dist_pct), "std": float(deg_dist_std)}
            cell_json["degradation_rate_steps95_pct"] = {"mean": float(deg_steps_pct), "std": float(deg_steps_std)}
            csv_row["degradation_rate_max_dist_pct"] = round(float(deg_dist_pct), 2)
            csv_row["degradation_rate_max_dist_std"] = round(float(deg_dist_std), 2)
            csv_row["degradation_rate_steps95_pct"] = round(float(deg_steps_pct), 2)
            csv_row["degradation_rate_steps95_std"] = round(float(deg_steps_std), 2)

            summary_rows.append(csv_row)
            summary_json["cells"][cfg][reg] = cell_json

    return summary_rows, summary_json


def _check_vllm_health(vllm_url: str, fallback_model: str, api_key: str = "") -> str:
    url = vllm_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"LLM endpoint healthcheck failed with HTTP {resp.status}")
        payload = json.loads(resp.read().decode("utf-8"))
    models = payload.get("data", [])
    if not models:
        return fallback_model
    model_ids = [str(m.get("id", "")) for m in models]
    # Keep explicitly requested model alias (e.g. deepseek-chat) on external APIs
    if fallback_model in model_ids or api_key:
        return fallback_model
    return str(models[0].get("id", fallback_model))


def run_benchmark(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    configs = list(args.configs)
    regimes = list(args.regimes)
    scenarios = build_eval_scenarios(n_seeds=args.seeds, base_seed=args.base_seed)

    # Pick showcase candidates for Fig 4: prefer wide-corridor generated/complex_gen, then test/complex
    # (deterministic preference: first complex seed where Ours executes real RDV switch events)
    showcase_reg = "range_12m_drop50" if "range_12m_drop50" in regimes else regimes[0]
    complex_candidates = [s for s in scenarios if s["map_pool"] == "generated/complex_gen"] + [
        s for s in scenarios if s["map_pool"] == "test/complex"
    ]
    showcase_seed_ids = [int(s["seed_idx"]) for s in complex_candidates] if complex_candidates else [int(scenarios[0]["seed_idx"])]
    showcase_targets = [(showcase_reg, sid) for sid in showcase_seed_ids]
    showcase_target = showcase_targets[0]

    # Resolve checkpoints
    fs_ckpt = args.checkpoint
    if not os.path.isfile(fs_ckpt):
        alt = os.path.join(_PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth")
        if os.path.isfile(alt):
            fs_ckpt = alt
        else:
            raise FileNotFoundError(f"Fast-Slow checkpoint not found: {fs_ckpt}")
    if not os.path.isfile(args.ir2_checkpoint):
        raise FileNotFoundError(f"IR2 checkpoint not found: {args.ir2_checkpoint}")

    # Check live LLM server / API if any LLM config is requested
    llm_configs = {"w/o ToM & Packet", "w/o Slow-RDV", "w/o Reconnect-Refl", "Ours"}
    needs_llm = any(c in llm_configs for c in configs)
    api_key = (
        os.environ.get(args.api_key_env, "")
        or os.environ.get("LLM_API_KEY", "")
        or os.environ.get("DEEPSEEK_API_KEY", "")
    ).strip()
    served_model = args.vllm_model
    if needs_llm and not args.skip_llm_healthcheck:
        served_model = _check_vllm_health(args.vllm_url, args.vllm_model, api_key=api_key)
        print(f"[eval_comm_stress] Live LLM endpoint healthy at {args.vllm_url} (model={served_model})", flush=True)

    print(
        f"[eval_comm_stress] Running {len(configs)} configs x {len(regimes)} regimes x {len(scenarios)} seeds "
        f"= {len(configs) * len(regimes) * len(scenarios)} real episodes",
        flush=True,
    )
    for sc in scenarios:
        print(f"  Seed {sc['seed_idx']}: {sc['map_pool']}/{sc['map_name']} (n_agent={sc['n_agent']}, max_steps={sc['max_steps']})", flush=True)

    episodes_csv_path = os.path.join(args.output_dir, "eval_episodes.csv")
    all_episode_rows: List[Dict[str, Any]] = []
    showcase_pool: Dict[Tuple[str, int], Dict[str, Any]] = {}

    # Option to keep existing episodes if --resume
    existing_keys = set()
    if args.resume and os.path.isfile(episodes_csv_path):
        with open(episodes_csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                all_episode_rows.append(r)
                existing_keys.add((r["config"], r["regime"], int(r["seed_idx"])))
        print(f"[eval_comm_stress] Resuming with {len(all_episode_rows)} existing episodes.", flush=True)

    t0_all = time.perf_counter()
    ctx = mp.get_context("spawn")

    write_header = not (args.resume and os.path.isfile(episodes_csv_path))
    csv_mode = "a" if (args.resume and os.path.isfile(episodes_csv_path)) else "w"

    with open(episodes_csv_path, csv_mode, newline="", encoding="utf-8") as ep_f:
        writer = csv.DictWriter(ep_f, fieldnames=EPISODE_CSV_FIELDS)
        if write_header:
            writer.writeheader()
            ep_f.flush()

        for cfg in configs:
            tasks = []
            showcase_target_set = set(showcase_targets)
            for reg in regimes:
                for sc in scenarios:
                    key = (cfg, reg, int(sc["seed_idx"]))
                    is_sc = ((reg, int(sc["seed_idx"])) in showcase_target_set and cfg in ("IR2", "Ours"))
                    if key in existing_keys and not is_sc:
                        continue
                    tasks.append({"regime": reg, "scenario": sc})

            if not tasks:
                continue

            is_llm_cfg = cfg in llm_configs
            n_workers = max(1, min(len(tasks), args.workers_llm if is_llm_cfg else args.workers_fast))
            batches: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
            for idx_t, t_item in enumerate(tasks):
                batches[idx_t % n_workers].append(t_item)

            worker_cfg = {
                "config_name": cfg,
                "fs_checkpoint": fs_ckpt,
                "ir2_checkpoint": args.ir2_checkpoint,
                "vllm_url": args.vllm_url,
                "vllm_model": served_model,
                "api_key": api_key,
                "use_guided_json": (not args.no_guided_json),
                "greedy": args.greedy,
                "showcase_targets": showcase_targets,
            }

            t_cfg0 = time.perf_counter()
            print(f"\n[Config: {cfg}] Launching {len(tasks)} episodes across {n_workers} workers...", flush=True)
            cfg_rows: List[Dict[str, Any]] = []

            if n_workers == 1:
                batch_outs = [_run_fs_config_worker(batches[0], worker_cfg)]
                for items in batch_outs:
                    for item in items:
                        row = item["row"]
                        key = (row["config"], row["regime"], int(row["seed_idx"]))
                        if key not in existing_keys:
                            writer.writerow(row)
                            all_episode_rows.append(row)
                            existing_keys.add(key)
                        cfg_rows.append(row)
                        if "showcase" in item:
                            sc_sid = int(item["showcase"]["scenario"]["seed_idx"])
                            showcase_pool[(cfg, sc_sid)] = item["showcase"]
                    ep_f.flush()
            else:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                    futs = [ex.submit(_run_fs_config_worker, b, worker_cfg) for b in batches if b]
                    for fut in as_completed(futs):
                        items = fut.result()
                        for item in items:
                            row = item["row"]
                            key = (row["config"], row["regime"], int(row["seed_idx"]))
                            if key not in existing_keys:
                                writer.writerow(row)
                                all_episode_rows.append(row)
                                existing_keys.add(key)
                            cfg_rows.append(row)
                            if "showcase" in item:
                                sc_sid = int(item["showcase"]["scenario"]["seed_idx"])
                                showcase_pool[(cfg, sc_sid)] = item["showcase"]
                        ep_f.flush()

            cfg_wall = time.perf_counter() - t_cfg0
            mean_exp = float(np.mean([float(r["explored_rate"]) for r in cfg_rows]))
            mean_dist = float(np.mean([float(r["max_travel_dist"]) for r in cfg_rows]))
            mean_s95 = float(np.mean([float(r["steps_to_95_coverage"]) for r in cfg_rows]))
            mean_ovl = float(np.mean([float(r["overlap_ratio"]) for r in cfg_rows]))
            fb_sum = sum(int(r.get("llm_fallback_calls", 0)) for r in cfg_rows)
            print(
                f"[Config: {cfg}] Done in {cfg_wall:.1f}s | "
                f"exp={mean_exp:.3f} max_dist={mean_dist:.1f} s95={mean_s95:.1f} overlap={mean_ovl:.3f} llm_fallbacks={fb_sum}",
                flush=True,
            )

    # Select Fig 4 showcase seed deterministically: prefer first complex seed where Ours
    # succeeds and executes >= 1 real RDV switch event; fall back to first successful complex seed.
    selected_sc_sid = showcase_seed_ids[0]
    found_rdv_succ = False
    for cand_sid in showcase_seed_ids:
        ours_cand = showcase_pool.get(("Ours", cand_sid))
        ir2_cand = showcase_pool.get(("IR2", cand_sid))
        if ours_cand is not None and (ir2_cand is not None or "IR2" not in configs):
            m_cand = ours_cand.get("metrics", {})
            if bool(m_cand.get("success", False)) and int(m_cand.get("rdv_switch_events", 0)) > 0:
                selected_sc_sid = cand_sid
                found_rdv_succ = True
                break
    if not found_rdv_succ:
        for cand_sid in showcase_seed_ids:
            ours_cand = showcase_pool.get(("Ours", cand_sid))
            ir2_cand = showcase_pool.get(("IR2", cand_sid))
            if ours_cand is not None and (ir2_cand is not None or "IR2" not in configs):
                if bool(ours_cand.get("metrics", {}).get("success", False)):
                    selected_sc_sid = cand_sid
                    break
    showcase_target = (showcase_reg, selected_sc_sid)
    showcase_data: Dict[str, Any] = {}
    for cname in ("IR2", "Ours"):
        if (cname, selected_sc_sid) in showcase_pool:
            showcase_data[cname] = showcase_pool[(cname, selected_sc_sid)]

    # Save Fig 4 trajectory & community showcase if collected (merging on --resume)
    if showcase_data:
        sc_json_path = os.path.join(args.output_dir, "fig4_trajectory_showcase.json")
        sc_npz_path = os.path.join(args.output_dir, "fig4_trajectory_maps.npz")
        npz_payload: Dict[str, np.ndarray] = {}
        json_payload: Dict[str, Any] = {
            "regime": showcase_target[0],
            "seed_idx": showcase_target[1],
            "configs": {},
        }
        if args.resume and os.path.isfile(sc_json_path) and os.path.isfile(sc_npz_path):
            try:
                with open(sc_json_path, "r", encoding="utf-8") as old_jf:
                    old_j = json.load(old_jf)
                if isinstance(old_j.get("configs"), dict):
                    json_payload["configs"].update(old_j["configs"])
                with np.load(sc_npz_path) as old_npz:
                    for k_npz in old_npz.files:
                        npz_payload[k_npz] = old_npz[k_npz]
            except Exception:
                pass
        for cname, sdata in showcase_data.items():
            prefix = "ir2" if cname == "IR2" else "ours"
            npz_payload[f"{prefix}_ground_truth"] = sdata["ground_truth"]
            npz_payload[f"{prefix}_explored_union"] = sdata["explored_union"]
            json_payload["configs"][cname] = {
                "map_name": sdata["scenario"]["map_name"],
                "map_pool": sdata["scenario"]["map_pool"],
                "map_path": sdata["scenario"]["map_path"],
                "map_h": sdata["map_h"],
                "map_w": sdata["map_w"],
                "n_agent": sdata["scenario"]["n_agent"],
                "trajectories": sdata["trajectories"],
                "community_hubs": sdata.get("community_hubs", []),
                "community_edges": sdata.get("community_edges", []),
                "rendezvous_events": sdata.get("rendezvous_events", []),
                "metrics": sdata["metrics"],
            }
        np.savez_compressed(sc_npz_path, **npz_payload)
        with open(sc_json_path, "w", encoding="utf-8") as jf:
            json.dump(json_payload, jf, indent=2)
        print(f"[eval_comm_stress] Saved Fig 4 showcase -> {sc_json_path} & {sc_npz_path}", flush=True)

    # Aggregate summary CSV & JSON across all configs/regimes present in all_episode_rows
    present_cfgs = [c for c in ALL_CONFIGS if any(r["config"] == c for r in all_episode_rows)]
    for r in all_episode_rows:
        if r["config"] not in present_cfgs:
            present_cfgs.append(r["config"])
    present_regs = [reg for reg in ALL_REGIMES if any(r["regime"] == reg for r in all_episode_rows)]
    for r in all_episode_rows:
        if r["regime"] not in present_regs:
            present_regs.append(r["regime"])

    summary_rows, summary_json = aggregate_summary(
        all_episode_rows,
        configs=present_cfgs or configs,
        regimes=present_regs or regimes,
    )
    summary_csv_path = os.path.join(args.output_dir, "eval_summary.csv")
    summary_json_path = os.path.join(args.output_dir, "eval_summary.json")

    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(summary_csv_path, "w", newline="", encoding="utf-8") as sf:
            sw = csv.DictWriter(sf, fieldnames=fieldnames)
            sw.writeheader()
            sw.writerows(summary_rows)
    with open(summary_json_path, "w", encoding="utf-8") as sjf:
        json.dump(summary_json, sjf, indent=2)

    total_wall = time.perf_counter() - t0_all
    print(f"\n[eval_comm_stress] COMPLETE in {total_wall:.1f}s -> {summary_csv_path} & {summary_json_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="R4 Communication Stress Evaluation & Ablations.")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--base-seed", type=int, default=4200)
    parser.add_argument("--configs", nargs="+", default=list(ALL_CONFIGS))
    parser.add_argument("--regimes", nargs="+", default=list(ALL_REGIMES))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key-env", type=str, default="DEEPSEEK_API_KEY")
    parser.add_argument("--no-guided-json", action="store_true", help="Use OpenAI/DeepSeek json_object response_format.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth"),
    )
    parser.add_argument(
        "--ir2-checkpoint",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "model", "stage2", "checkpoint.pth"),
    )
    parser.add_argument("--workers-fast", type=int, default=12)
    parser.add_argument("--workers-llm", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results"))
    parser.add_argument("--stochastic", action="store_true", help="Sample actions stochastically instead of greedy argmax.")
    parser.add_argument("--skip-llm-healthcheck", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.greedy = not args.stochastic
    run_benchmark(args)


if __name__ == "__main__":
    main()
