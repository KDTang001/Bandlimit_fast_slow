"""ProcTHOR Communication Stress Evaluation & Ablation Benchmark (8 configs x 4 regimes).

Strictly zero fabricated or hardcoded metrics: every number in eval_episodes.csv,
eval_summary.csv, eval_summary.json, and fig4_trajectory_showcase.json comes from
real multi-seed execution on held-out multi-room ProcTHOR-10K houses (val + test):
  1. IR2 (Native)      : Native PolicyNet(6, 128) + _IR2StressEnv under shared
                         ProcTHOR physics & native full-team min_ind >= 0.99 stop.
  2. IR2               : Same native PolicyNet(6, 128) exploration under the
                         identical zero-GT host-closure + 32-bit RECALL/ACK
                         decentralized stop protocol (Same Recall Stop).
  3. Heuristic-FS      : Trained 11-dim Fast-RL + zero-NLP HeuristicSlowPlanner
                         (32-bit packets, geometric RDV/CLOSURE_RDV, clearance).
  4. Fixed-30 LLM      : Live LLMSlowPlanner triggered purely on fixed 30-step
                         periods (adaptive Event A MI & Event B reflection off).
  5. Passive-Sync      : LLMSlowPlanner v2 + ReflectionManager v2 + 11-dim
                         Fast-RL with allow_rendezvous=False, allow_closure_rdv=False.
  6. w/o MI (Event A)  : Live LLMSlowPlanner v2 + Event B ToM reflection/memory `m`,
                         disabling adaptive Event A MI/execution-deviation triggers.
  7. w/o Reflection (m): Live LLMSlowPlanner v2 + Event A MI triggers, disabling
                         Event B calibration and persistent reflection memory `m`.
  8. Ours              : Complete v2 system (11-dim Fast-RL + 32-bit packets
                         + DDCL + RELAY RF bridging + live LLMSlowPlanner v2
                         + Event A/B ReflectionManager & `m` + RDV & CLOSURE_RDV
                         + zero-GT decentralized closure & 32-bit recall).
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
import heapq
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
    get_default_team_roles,
    get_role_spec,
)
from env.comm_channel import (  # noqa: E402
    ANOMALY_MISSION_COMPLETE_RECALL,
    ANOMALY_RECALL_ACK,
    MODE_CLOSURE_RDV,
    CommChannel,
    encode_semantic_packet,
    quantize_known_free,
    quantize_xy,
)
from env.fs_env import (  # noqa: E402
    FastSlowEnv,
    _extract_divergence_log,
    _fast_sensor_scan,
    _segment_has_debris,
    select_recall_peer_target,
)
from env.graph_generator import _segment_heavy_only_info  # noqa: E402
from env.topo_community import extract_valid_frontiers  # noqa: E402
from maps.procthor_adapter import (  # noqa: E402
    HAZARD_DEBRIS_SLOW,
    HAZARD_HEAVY_ONLY,
    ProcTHORBuilding,
    load_procthor_pool,
)
from model.attention_net import AttentionPolicyNet  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner, SlowPlanResult  # noqa: E402
from planner.mock_slow_planner import (  # noqa: E402
    HeuristicSlowPlanner,
    MockSlowPlanner,
    SlowPlan,
    _astar_community_path,
)
from planner.reflection_manager import ReflectionManager  # noqa: E402


DEFAULT_OUTPUT_DIR: str = os.path.join(_PROJECT_ROOT, "results_v3")

ALL_CONFIGS: Tuple[str, ...] = (
    "IR2 (Native)",
    "IR2",
    "Heuristic-FS",
    "Fixed-30 LLM",
    "Passive-Sync",
    "w/o MI (Event A)",
    "w/o Reflection (m)",
    "Ours",
)

LLM_ABLATION_SPECS: Dict[str, Dict[str, Any]] = {
    "Fixed-30 LLM": {
        "plan_interval_max": 30,
        "enable_event_a": False,
        "enable_event_b": False,
        "enable_memory": False,
        "allow_rendezvous": True,
        "allow_closure_rdv": True,
        "use_forecast_mode_mod": True,
        "enable_reconnect_refl": False,
    },
    "Passive-Sync": {
        "plan_interval_max": 30,
        "enable_event_a": True,
        "enable_event_b": True,
        "enable_memory": True,
        "allow_rendezvous": False,
        "allow_closure_rdv": False,
        "use_forecast_mode_mod": True,
        "enable_reconnect_refl": True,
    },
    "w/o MI (Event A)": {
        "plan_interval_max": 30,
        "enable_event_a": False,
        "enable_event_b": True,
        "enable_memory": True,
        "allow_rendezvous": True,
        "allow_closure_rdv": True,
        "use_forecast_mode_mod": True,
        "enable_reconnect_refl": True,
    },
    "w/o Reflection (m)": {
        "plan_interval_max": 30,
        "enable_event_a": True,
        "enable_event_b": False,
        "enable_memory": False,
        "allow_rendezvous": True,
        "allow_closure_rdv": True,
        "use_forecast_mode_mod": True,
        "enable_reconnect_refl": False,
    },
    "w/o Forecast & Mode-Mod": {
        "plan_interval_max": 30,
        "enable_event_a": True,
        "enable_event_b": False,
        "enable_memory": True,
        "allow_rendezvous": True,
        "allow_closure_rdv": True,
        "use_forecast_mode_mod": False,
        "enable_reconnect_refl": True,
    },
    "Ours": {
        "plan_interval_max": 30,
        "enable_event_a": True,
        "enable_event_b": True,
        "enable_memory": True,
        "allow_rendezvous": True,
        "allow_closure_rdv": True,
        "use_forecast_mode_mod": True,
        "enable_reconnect_refl": True,
    },
}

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
    "mission_directive",
    "team_roles",
    "explored_rate",
    "team_union_explored_rate",
    "host_explored_rate",
    "mean_ind_explored_rate",
    "min_ind_explored_rate",
    "decentralized_done",
    "host_99_success",
    "premature_closure",
    "all_merged_success_rate",
    "merged_95_success",
    "merged_99_success",
    "mission_compliance_rate",
    "scout_heavy_only_violations",
    "success",
    "max_travel_dist",
    "total_travel_dist",
    "mean_travel_dist",
    "steps_to_host_closure",
    "recall_propagation_steps",
    "steps_to_95_coverage",
    "steps_to_99_coverage",
    "steps_to_full_merge",
    "overlap_ratio",
    "target_overlap_rate_pct",
    "bits_per_step",
    "total_bits",
    "total_comm_mb",
    "high_bw_sync_pair_steps",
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
    "closure_rdv_events",
    "event_a_triggers",
    "event_b_triggers",
]

SUMMARY_METRIC_KEYS: Tuple[str, ...] = (
    "explored_rate",
    "team_union_explored_rate",
    "host_explored_rate",
    "mean_ind_explored_rate",
    "min_ind_explored_rate",
    "decentralized_done",
    "host_99_success",
    "premature_closure",
    "all_merged_success_rate",
    "merged_95_success",
    "merged_99_success",
    "mission_compliance_rate",
    "max_travel_dist",
    "total_travel_dist",
    "mean_travel_dist",
    "steps",
    "steps_to_host_closure",
    "recall_propagation_steps",
    "steps_to_95_coverage",
    "steps_to_99_coverage",
    "steps_to_full_merge",
    "overlap_ratio",
    "target_overlap_rate_pct",
    "bits_per_step",
    "total_comm_mb",
    "high_bw_sync_pair_steps",
    "llm_calls",
    "blocking_wait_ratio",
    "async_llm_compute_ratio",
    "reconnect_events",
    "rdv_switch_events",
    "closure_rdv_events",
    "event_a_triggers",
    "event_b_triggers",
)


# ---------------------------------------------------------------------------
# Held-Out ProcTHOR-10K Scenario Suite Builder
# ---------------------------------------------------------------------------

_PROCTHOR_POOL_CACHE: Dict[Tuple[str, int, int], List[ProcTHORBuilding]] = {}
_PROCTHOR_BY_ID: Dict[Tuple[str, str], ProcTHORBuilding] = {}


def _get_cached_procthor_pool(
    split: str,
    min_rooms: int = 6,
    limit: int = 180,
) -> List[ProcTHORBuilding]:
    key = (str(split), int(min_rooms), int(limit))
    if key not in _PROCTHOR_POOL_CACHE:
        pool = load_procthor_pool(split=str(split), min_rooms=int(min_rooms), limit=int(limit))
        _PROCTHOR_POOL_CACHE[key] = pool
        for b in pool:
            _PROCTHOR_BY_ID[(str(b.split), str(b.house_id))] = b
    return _PROCTHOR_POOL_CACHE[key]


def _resolve_procthor_building(split: str, house_id: str, limit: int = 180) -> ProcTHORBuilding:
    key = (str(split), str(house_id))
    if key not in _PROCTHOR_BY_ID:
        _get_cached_procthor_pool(split=str(split), min_rooms=6, limit=limit)
    if key not in _PROCTHOR_BY_ID:
        _get_cached_procthor_pool(split=str(split), min_rooms=4, limit=limit)
    return _PROCTHOR_BY_ID[key]


def build_eval_scenarios(n_seeds: int = 30, base_seed: int = 4200) -> List[Dict[str, Any]]:
    """Build balanced held-out ProcTHOR-10K scenarios (val + test, min_rooms >= 6).

    Selects distinct multi-room houses filtered for healthy navigable free area (>= 0.40),
    balanced across 800x800 (5 heterogeneous robots, max_steps=360) and 500x500
    (4 heterogeneous robots, max_steps=260), paired cleanly with Directives A/B/C.
    """
    pool_limit = 64 if int(n_seeds) <= 12 else max(180, int(n_seeds) * 5)
    val_pool = _get_cached_procthor_pool("val", min_rooms=6, limit=pool_limit)
    test_pool = _get_cached_procthor_pool("test", min_rooms=6, limit=pool_limit)

    def _free_ratio(b: ProcTHORBuilding) -> float:
        return float(np.count_nonzero(b.occupancy > 150)) / float(max(1, b.map_h * b.map_w))

    def _partition(pool: Sequence[ProcTHORBuilding]) -> Tuple[List[ProcTHORBuilding], List[ProcTHORBuilding]]:
        healthy = [b for b in pool if _free_ratio(b) >= 0.40]
        if len(healthy) < 4:
            healthy = [b for b in pool if _free_ratio(b) >= 0.25]
        large = [b for b in healthy if b.map_h > 550]
        medium = [b for b in healthy if b.map_h <= 550]
        return large, medium

    val_large, val_med = _partition(val_pool)
    test_large, test_med = _partition(test_pool)

    # Interleave test & val cleanly so even pairs preserve both split & size balance
    large_interleaved: List[ProcTHORBuilding] = []
    for idx in range(max(len(test_large), len(val_large))):
        if idx < len(test_large):
            large_interleaved.append(test_large[idx])
        if idx < len(val_large):
            large_interleaved.append(val_large[idx])

    med_interleaved: List[ProcTHORBuilding] = []
    for idx in range(max(len(test_med), len(val_med))):
        if idx < len(val_med):
            med_interleaved.append(val_med[idx])
        if idx < len(test_med):
            med_interleaved.append(test_med[idx])

    if not large_interleaved or not med_interleaved:
        combined = large_interleaved + med_interleaved
        if not combined:
            raise FileNotFoundError("No held-out ProcTHOR-10K buildings found in val/test pools.")
        schedule = combined
    else:
        schedule = []
        max_len = max(len(large_interleaved), len(med_interleaved))
        for idx in range(max_len):
            schedule.append(large_interleaved[idx % len(large_interleaved)])
            schedule.append(med_interleaved[idx % len(med_interleaved)])

    directives_cycle = ("A", "A", "B", "B", "C", "C")
    scenarios: List[Dict[str, Any]] = []
    for seed_idx in range(n_seeds):
        b = schedule[seed_idx % len(schedule)]
        is_large = int(b.map_h) > 550
        n_agent = 5 if is_large else 4
        max_steps = 360 if is_large else 260
        team_roles = list(get_default_team_roles(n_agent))
        directive = directives_cycle[seed_idx % len(directives_cycle)]
        scenarios.append(
            {
                "seed_idx": int(seed_idx),
                "seed": int(base_seed + seed_idx * 17),
                "building_split": str(b.split),
                "house_id": str(b.house_id),
                "building": b,
                "map_pool": f"procthor/{b.split}",
                "map_name": str(b.house_id),
                "map_path": f"procthor://{b.split}/{b.house_id}",
                "map_h": int(b.map_h),
                "map_w": int(b.map_w),
                "num_rooms": int(b.num_rooms),
                "n_agent": int(n_agent),
                "max_steps": int(max_steps),
                "team_roles": team_roles,
                "mission_directive": str(directive),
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
        enable_memory: bool = True,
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
            enable_memory=enable_memory,
        )
        self.is_periodic_only = (not bool(enable_event_a)) and (not bool(enable_event_b))
        self._env: Optional[FastSlowEnv] = None
        self.prev_free_counts: Dict[int, int] = {}
        self.last_sync_step: Dict[Tuple[int, int], int] = {}
        self.last_predicted_cleared: Dict[int, List[int]] = {}
        self.event_a_triggers: int = 0
        self.event_b_triggers: int = 0

    def bind_env(self, env: FastSlowEnv) -> None:
        self._env = env

    def reset(self) -> None:
        self.rm.reset()
        self.prev_free_counts.clear()
        self.last_sync_step.clear()
        self.last_predicted_cleared.clear()
        self.event_a_triggers = 0
        self.event_b_triggers = 0

    def get_memories(self, robot_id: int) -> List[str]:
        return self.rm.get_memories(robot_id=robot_id)

    def get_divergence_log(self, robot_id: int) -> List[str]:
        return self.rm.get_divergence_log(robot_id=robot_id)

    def get_teammate_speed_biases(self, robot_id: int) -> Dict[int, float]:
        return self.rm.get_teammate_speed_biases(robot_id=int(robot_id))

    def notify_plan_adopted(
        self,
        robot_id: int,
        step: int,
        plan: SlowPlan,
        community_graph: Any = None,
    ) -> None:
        target_cid = (
            int(plan.target_sequence[0])
            if (getattr(plan, "mode", "EXPLORE") == "EXPLORE" and plan.target_sequence)
            else None
        )
        self.rm.notify_plan_adopted(step=step, target_cid=target_cid, robot_id=robot_id)
        self.last_predicted_cleared[int(robot_id)] = [int(c) for c in plan.predicted_teammate_cleared]
        if community_graph is not None:
            nodes = getattr(community_graph, "nodes", {})
            n_peers = self._env.n_agent if self._env is not None else 8
            for tid in range(n_peers):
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
            plan_mode = str(getattr(current_plan, "mode", "EXPLORE")).upper()
            if current_plan.target_sequence:
                tcid = int(current_plan.target_sequence[0])
                if tcid in nodes:
                    target_cid = tcid
                    cn = nodes[tcid]
                    if plan_mode == "EXPLORE":
                        if self._env is not None and hasattr(self._env, "_node_effective_frontiers"):
                            target_frontiers = self._env._node_effective_frontiers(rid, cn, nodes)
                        else:
                            raw_fr = int(getattr(cn, "frontier_count", 0))
                            if raw_fr > 0 and nodes and any(int(getattr(n, "valid_frontier_count", 0)) > 0 for n in nodes.values()):
                                target_frontiers = min(raw_fr, int(getattr(cn, "valid_frontier_count", 0)))
                            else:
                                target_frontiers = raw_fr
                    else:
                        target_frontiers = None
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

        n_peers = self._env.n_agent if self._env is not None else 8
        if nodes:
            for tid in range(n_peers):
                if tid != rid:
                    self.rm.snapshot_pre_merge(
                        robot_id=rid,
                        teammate_id=tid,
                        predicted_cleared_cids=pred_cleared,
                        communities=nodes,
                        step=step,
                    )

        if in_flight or plan_mode in ("RENDEZVOUS", "CLOSURE_RDV"):
            return False

        blockage_disc = False
        rf_blackout = False
        local_frontiers_cleared = False
        has_unsynced_peers = False
        if self._env is not None:
            blockage_disc = bool(self._env._pending_blockage_discovered[rid])
            rf_blackout = bool(self._env._pending_rf_blackout_entry[rid])
            self._env._pending_blockage_discovered[rid] = False
            self._env._pending_rf_blackout_entry[rid] = False
            if hasattr(self._env, "_sync_valid_frontiers"):
                self._env._sync_valid_frontiers(rid)
            vf_list = getattr(self._env, "valid_frontiers", None)
            local_frontiers_cleared = bool(
                len(vf_list[rid]) == 0
                if vf_list is not None
                else len(self._env.frontiers[rid]) == 0
            )
            has_unsynced_peers = bool(len(self._env._get_unsynced_peers(rid)) > 0)

        target_comm_obj = nodes.get(target_cid) if (target_cid is not None and isinstance(nodes, dict)) else None
        res = self.rm.update_step(
            step=step,
            delta_free=delta_free,
            target_community_id=target_cid,
            target_frontier_count=target_frontiers,
            geo_dist_to_target=geo_dist,
            robot_id=rid,
            target_community=target_comm_obj,
            blockage_discovered=blockage_disc,
            rf_blackout_entry=rf_blackout,
            local_frontiers_cleared=local_frontiers_cleared,
            has_unsynced_peers=has_unsynced_peers,
        )
        if res.triggered:
            self.event_a_triggers += 1
        if self._env is not None and hasattr(self._env, "_record_event_a_stall"):
            return self._env._record_event_a_stall(rid, res, default_triggered=False)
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

        peer_disc: List[Tuple[int, int]] = []
        for peer in reconnected_peers:
            tid = int(peer)
            last_s = self.last_sync_step.get((rid, tid), 0)
            disc_steps = max(1, int(step) - last_s)
            self.last_sync_step[(rid, tid)] = int(step)
            peer_disc.append((tid, disc_steps))

        rep_tid, rep_disc = max(peer_disc, key=lambda x: (x[1], -x[0]))
        bias_out: Dict[int, float] = {}
        ev_b = self.rm.evaluate_event_b(
            robot_id=rid,
            teammate_id=rep_tid,
            prev_belief=prev_belief,
            merged_belief=merged_belief,
            post_merge_communities=getattr(topo_manager, "communities", None),
            disconnected_steps=rep_disc,
            topo_manager=topo_manager,
            step=step,
            teammate_speed_bias_out=bias_out,
        )
        if ev_b.triggered:
            self.event_b_triggers += 1
        return bool(ev_b.force_replan)


class LLMSlowPlannerEnvAdapter:
    """Adapts LLMSlowPlanner's async API to FastSlowEnv's slow_planner hooks with full v2 ProcTHOR forwarding."""

    def __init__(
        self,
        planner: LLMSlowPlanner,
        reflection_adapter: Optional[ReflectionManagerEnvAdapter] = None,
        allow_rendezvous: bool = True,
        allow_closure_rdv: bool = True,
        use_forecast_mode_mod: bool = True,
    ) -> None:
        self.planner = planner
        self.reflection_adapter = reflection_adapter
        self.allow_rendezvous = bool(allow_rendezvous)
        self.allow_closure_rdv = bool(allow_closure_rdv) and self.allow_rendezvous
        self.use_forecast_mode_mod = bool(use_forecast_mode_mod)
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
        if self.reflection_adapter is not None:
            self.reflection_adapter.bind_env(env)

    def reset(self) -> None:
        self.planner.reset()
        self._last_submit_step.clear()
        self._last_sync_step.clear()
        self._pending_force.clear()
        self._deferred_submit_counts.clear()
        self.llm_success_calls = 0
        self.llm_fallback_calls = 0
        self.prompt_tokens_list.clear()

    def is_in_flight(self, robot_id: int) -> bool:
        return self.planner.is_request_pending(robot_id=int(robot_id))

    def pop_deferred_submit_count(self, robot_id: int) -> int:
        return int(self._deferred_submit_counts.pop(int(robot_id), 0))

    def _build_inputs(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Tuple[float, float],
        step: int,
        teammate_beliefs: Optional[Dict[int, Dict[str, Any]]] = None,
        unsynced_cells: int = 0,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        rid = int(robot_id)
        if self._env is not None and hasattr(self._env, "_build_direct_llm_inputs"):
            self_state, mates_list = self._env._build_direct_llm_inputs(rid, community_graph, own_pos)
            if not self_state.get("divergence_log") and self.reflection_adapter is not None:
                div_log = _extract_divergence_log(self.reflection_adapter, rid, limit=3)
                if div_log:
                    self_state["divergence_log"] = div_log
            if not self.allow_rendezvous:
                self_state["mode"] = "EXPLORE"
            self_state["allow_closure_rdv"] = bool(
                self.allow_closure_rdv and (not self._env._is_ideal_comm())
            )
            if not mates_list and isinstance(teammate_beliefs, dict):
                mates_list = []
                for tid, tb in sorted(teammate_beliefs.items()):
                    last_c = int(tb.get("last_comm_step", step))
                    mates_list.append(
                        {
                            "rid": int(tb.get("robot_id", tid)),
                            "role": str(tb.get("role", "SCOUT" if str(tb.get("clearance", "heavy")) == "light" else "HEAVY")),
                            "clearance": str(tb.get("clearance", "heavy")),
                            "mode": str(tb.get("mode", "EXPLORE")),
                            "matched_cid": tb.get("matched_cid"),
                            "wx": tb.get("wx"),
                            "wy": tb.get("wy"),
                            "unsynced_gain_lvl": int(tb.get("unsynced_gain_lvl", 0)),
                            "known_free_lvl": int(tb.get("known_free_lvl", 0)),
                            "eta_bucket": int(tb.get("eta_bucket", 0)),
                            "eta_or_stall": int(tb.get("eta_or_stall", tb.get("eta_bucket", 0))),
                            "anomaly_flag": int(tb.get("anomaly_flag", 0)),
                            "age_steps": max(0, int(step) - last_c),
                        }
                    )
            return self_state, mates_list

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
        local_fr_cnt = sum(int(getattr(cn, "frontier_count", 0)) for cn in nodes.values()) if nodes else 0
        has_vfr_nodes = bool(nodes and any(int(getattr(cn, "valid_frontier_count", 0)) > 0 for cn in nodes.values()))
        valid_fr_fb = (
            sum(int(getattr(cn, "valid_frontier_count", 0)) for cn in nodes.values())
            if has_vfr_nodes
            else local_fr_cnt
        )
        stale_peers_fb = 0
        stale_lag_fb = 0
        if isinstance(teammate_beliefs, dict):
            for tb in teammate_beliefs.values():
                last_c = int(tb.get("last_comm_step", step))
                age_s = max(0, int(step) - last_c)
                if age_s > 10 or int(tb.get("unsynced_gain_lvl", 0)) > 0:
                    stale_peers_fb += 1
                    stale_lag_fb = max(stale_lag_fb, age_s)
        self_state = {
            "robot_id": rid,
            "curr_cid": curr_cid,
            "own_pos": (float(own_pos[0]), float(own_pos[1])),
            "mode": "EXPLORE",
            "unsynced_gain": int(unsynced_cells),
            "delta_m_min": 1500,
            "last_sync_step": 0,
            "is_ideal_comm": False,
            "step": int(step),
            "role": "HEAVY",
            "clearance": "heavy",
            "speed_mult": 1.0,
            "mission_directive": "",
            "mission_directive_id": "NONE",
            "priority_room_types": [],
            "known_free_cells": 0,
            "known_free_m2": 0.0,
            "local_frontier_cnt": int(local_fr_cnt),
            "valid_fr": int(valid_fr_fb),
            "stale_peers_count": int(stale_peers_fb),
            "stale_lag": int(stale_lag_fb),
            "rssi_summary": "ideal",
            "fast_behavior": "BALANCED_SWEEP",
            "teammate_speed_bias": {},
            "allow_closure_rdv": bool(self.allow_closure_rdv),
            "allow_mid_rdv": bool(self.allow_rendezvous),
            "rdv_cooldown_rem": 0,
        }
        if self.reflection_adapter is not None:
            div_log = _extract_divergence_log(self.reflection_adapter, rid, limit=3)
            if div_log:
                self_state["divergence_log"] = div_log
        mates_list = []
        if isinstance(teammate_beliefs, dict):
            for tid, tb in sorted(teammate_beliefs.items()):
                last_c = int(tb.get("last_comm_step", step))
                mates_list.append(
                    {
                        "rid": int(tb.get("robot_id", tid)),
                        "role": str(tb.get("role", "HEAVY")),
                        "clearance": str(tb.get("clearance", "heavy")),
                        "mode": str(tb.get("mode", "EXPLORE")),
                        "matched_cid": tb.get("matched_cid"),
                        "wx": tb.get("wx"),
                        "wy": tb.get("wy"),
                        "unsynced_gain_lvl": int(tb.get("unsynced_gain_lvl", 0)),
                        "known_free_lvl": int(tb.get("known_free_lvl", 0)),
                        "eta_bucket": int(tb.get("eta_bucket", 0)),
                        "eta_or_stall": int(tb.get("eta_or_stall", tb.get("eta_bucket", 0))),
                        "anomaly_flag": int(tb.get("anomaly_flag", 0)),
                        "age_steps": max(0, int(step) - last_c),
                    }
                )
        return self_state, mates_list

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
        self_state, mates_list = self._build_inputs(
            robot_id=rid,
            community_graph=community_graph,
            own_pos=own_pos,
            step=step,
            teammate_beliefs=teammate_beliefs,
            unsynced_cells=unsynced_cells,
        )
        global_graph = self._env.graph_generators[rid].global_graph if self._env is not None else None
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
            _, cur_mates = self._build_inputs(
                robot_id=rid,
                community_graph=cur_cg,
                own_pos=cur_pos,
                step=int(self._env.step_count),
                teammate_beliefs=self._env.teammate_intent_beliefs[rid],
                unsynced_cells=int(self._env.unsynced_cells[rid]),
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

        raw_mode = str(res.plan.mode).upper()
        if not self.allow_rendezvous or (raw_mode == "CLOSURE_RDV" and not self.allow_closure_rdv):
            mode = "EXPLORE"
            rdv_hub = None
            switch_rdv = False
        else:
            mode = raw_mode
            rdv_hub = res.plan.rendezvous_hub
            switch_rdv = bool(res.plan.switch_to_rdv_after_first_comm) if mode == "EXPLORE" else False

        sp_kwargs: Dict[str, Any] = {
            "mode": mode,
            "target_sequence": list(res.ordered_target_cids or res.plan.target_sequence),
            "rendezvous_hub": rdv_hub,
            "predicted_teammate_cleared": list(res.plan.predicted_teammate_cleared),
            "switch_to_rdv_after_first_comm": switch_rdv,
            "reason_summary": str(res.plan.reason_summary),
            "macro_path": list(res.macro_path),
            "created_step": int(self._last_submit_step.get(rid, 0)),
        }
        sp_fields = getattr(SlowPlan, "__dataclass_fields__", {})
        extra_v2 = {
            "fast_behavior": str(res.fast_behavior if self.use_forecast_mode_mod else "BALANCED_SWEEP"),
            "guidance_confidence": float(res.guidance_confidence if self.use_forecast_mode_mod else 1.0),
            "unseen_branch_forecast": dict(res.unseen_branch_forecast) if self.use_forecast_mode_mod else {},
            "divergence_diagnosis": str(res.divergence_diagnosis if self.use_forecast_mode_mod else "none"),
            "zone_priority_cids": list(getattr(res, "zone_priority_cids", []) or []) if self.use_forecast_mode_mod else [],
            "guidance_issued_step": int(self._last_submit_step.get(rid, 0)),
        }
        for k_v2, val_v2 in extra_v2.items():
            if k_v2 in sp_fields:
                sp_kwargs[k_v2] = val_v2
        sp = SlowPlan(**sp_kwargs)
        for k_v2, val_v2 in extra_v2.items():
            if not hasattr(sp, k_v2):
                setattr(sp, k_v2, val_v2)

        if self.reflection_adapter is not None:
            step_now = self._env.step_count if self._env is not None else sp.created_step
            self.reflection_adapter.notify_plan_adopted(
                robot_id=rid,
                step=step_now,
                plan=sp,
                community_graph=cur_cg,
            )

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
        self.planner.drain_inflight_outcomes()
        self._pending_force.clear()
        self.llm_success_calls = int(self.planner.llm_success_calls)
        self.llm_fallback_calls = int(self.planner.llm_fallback_calls)
        self.prompt_tokens_list = list(self.planner.prompt_tokens_list)

    def close(self) -> None:
        self.planner.close()


# ---------------------------------------------------------------------------
# Non-Invasive Native IR2 Baseline Adapter
# ---------------------------------------------------------------------------


class _RangeLinkShim:
    """Replaces SS_realistic_model on an IR2 Env instance using shared CommChannel RF physics."""

    def __init__(
        self,
        high_bw_range_px: Optional[float] = None,
        comm_channel: Optional[CommChannel] = None,
        rf_attenuation_grid: Optional[np.ndarray] = None,
        wall_mask: Optional[np.ndarray] = None,
        rf_bonus_by_robot: Optional[Sequence[float]] = None,
        positions_ref: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        self.comm_channel = comm_channel
        self.high_bw_range_px = (
            float(comm_channel.high_bw_range_px)
            if comm_channel is not None
            else float(high_bw_range_px if high_bw_range_px is not None else float("inf"))
        )
        self.rf_attenuation_grid = rf_attenuation_grid
        self.wall_mask = wall_mask
        self.rf_bonus_by_robot = [float(x) for x in rf_bonus_by_robot] if rf_bonus_by_robot is not None else None
        self.positions_ref = positions_ref

    def _bonus_for_pos(self, pos: Any) -> float:
        if not self.rf_bonus_by_robot or self.positions_ref is None:
            return 0.0
        px = float(pos[0])
        py = float(pos[1])
        for idx, ref in enumerate(self.positions_ref):
            if idx < len(self.rf_bonus_by_robot) and ref is not None:
                if abs(px - float(ref[0])) < 0.5 and abs(py - float(ref[1])) < 0.5:
                    return float(self.rf_bonus_by_robot[idx])
        return 0.0

    def is_within_signal_strength(self, ground_truth: np.ndarray, pos_i: Any, pos_j: Any) -> bool:
        if math.isinf(self.high_bw_range_px):
            return True
        if self.comm_channel is not None:
            return self.comm_channel.is_high_bw_connected(
                pos_i=pos_i,
                pos_j=pos_j,
                rf_bonus_i_px=self._bonus_for_pos(pos_i),
                rf_bonus_j_px=self._bonus_for_pos(pos_j),
                rf_attenuation_grid=self.rf_attenuation_grid,
                wall_mask=self.wall_mask,
            )
        d = math.hypot(float(pos_i[0]) - float(pos_j[0]), float(pos_i[1]) - float(pos_j[1]))
        return d <= self.high_bw_range_px


def _compute_ir2_host_explored_rate(
    ind_rates: Sequence[float],
    host_confirmed: Sequence[bool],
    role_specs: Sequence[Any],
) -> float:
    """Return explored rate of confirming host (or max heavy robot if unconfirmed)."""
    if not ind_rates:
        return 0.0
    confirmed_rates = [float(ind_rates[i]) for i in range(len(ind_rates)) if host_confirmed[i]]
    if confirmed_rates:
        return max(confirmed_rates)
    heavy_rates = [
        float(ind_rates[i])
        for i in range(len(ind_rates))
        if role_specs[i].clearance == "heavy"
    ]
    if heavy_rates:
        return max(heavy_rates)
    return max(float(r) for r in ind_rates)


def _build_ir2_recall_packet(
    rid: int,
    pos_xy: Sequence[float],
    belief: np.ndarray,
    map_w: int,
    map_h: int,
    anomaly_flag: int,
) -> bytes:
    """Encode 32-bit zero-GT RECALL(6) or RECALL_ACK(7) micro-packet."""
    qx, qy = quantize_xy(float(pos_xy[0]), float(pos_xy[1]), float(map_w), float(map_h))
    kfree = quantize_known_free(int(np.count_nonzero(belief == 255)), float(map_w * map_h))
    return encode_semantic_packet(
        robot_id=int(rid),
        mode=MODE_CLOSURE_RDV,
        qx=qx,
        qy=qy,
        unsynced_gain_lvl=0,
        eta_or_stall=0,
        anomaly_flag=int(anomaly_flag),
        known_free_lvl=kfree,
    )


def _pick_ir2_recall_sweep_next_node(
    cur_pos: np.ndarray,
    target_xy: Optional[Tuple[float, float]],
    node_coords: Optional[np.ndarray],
    graph_dict: Optional[Dict[Any, Dict[Any, Any]]],
    role_spec: Any,
    local_hazard: np.ndarray,
    local_belief: np.ndarray,
) -> Optional[np.ndarray]:
    """Select next safe native graph node along shortest path toward target_xy for recall sweep."""
    if node_coords is None or graph_dict is None or len(node_coords) <= 1:
        return None
    cur_idx = int(np.argmin(np.linalg.norm(node_coords - cur_pos, axis=1)))
    cur_pt = node_coords[cur_idx]
    cur_key = tuple(cur_pt)

    def _edge_safe(u_key: Tuple[Any, ...], v_key: Tuple[Any, ...]) -> bool:
        if role_spec.clearance != "light":
            return True
        has_hz, _, _ = _segment_heavy_only_info(
            np.asarray(u_key, dtype=np.float64),
            np.asarray(v_key, dtype=np.float64),
            local_hazard,
            robot_belief=local_belief,
        )
        return not has_hz

    dist_map: Dict[Tuple[Any, ...], float] = {cur_key: 0.0}
    parent: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
    pq: List[Tuple[float, Tuple[Any, ...]]] = [(0.0, cur_key)]
    while pq:
        d_u, u_key = heapq.heappop(pq)
        if d_u > dist_map.get(u_key, float("inf")) + 1e-9:
            continue
        for edge in graph_dict.get(u_key, {}).values():
            v_key = tuple(edge.to_node)
            if v_key == u_key or not _edge_safe(u_key, v_key):
                continue
            w = float(getattr(edge, "length", math.hypot(float(v_key[0]) - float(u_key[0]), float(v_key[1]) - float(u_key[1]))))
            nd = d_u + max(1e-6, w)
            if nd < dist_map.get(v_key, float("inf")):
                dist_map[v_key] = nd
                parent[v_key] = u_key
                heapq.heappush(pq, (nd, v_key))

    reach_keys = [k for k in dist_map.keys() if k != cur_key]
    if not reach_keys:
        nbr_edges = graph_dict.get(cur_key, {})
        safe_nbrs = [
            tuple(e.to_node)
            for e in nbr_edges.values()
            if tuple(e.to_node) != cur_key and _edge_safe(cur_key, tuple(e.to_node))
        ]
        if not safe_nbrs:
            return None
        if target_xy is not None:
            best_k = min(
                safe_nbrs,
                key=lambda k: math.hypot(float(k[0]) - target_xy[0], float(k[1]) - target_xy[1]),
            )
        else:
            best_k = safe_nbrs[0]
        return np.asarray(best_k, dtype=cur_pt.dtype).copy()

    if target_xy is not None:
        if math.hypot(float(cur_pt[0]) - target_xy[0], float(cur_pt[1]) - target_xy[1]) <= 20.0:
            return None
        goal_key = min(
            reach_keys,
            key=lambda k: math.hypot(float(k[0]) - target_xy[0], float(k[1]) - target_xy[1]),
        )
    else:
        goal_key = max(
            reach_keys,
            key=lambda k: (len(graph_dict.get(k, {})), -dist_map[k]),
        )

    step_key = goal_key
    while parent.get(step_key) is not None and parent[step_key] != cur_key:
        step_key = parent[step_key]
    if step_key == cur_key:
        return None
    return np.asarray(step_key, dtype=cur_pt.dtype).copy()


def _select_ir2_recall_target_and_sweep_hub(
    step_idx: int,
    cur_xy: Tuple[float, float],
    unacked: Sequence[int],
    peer_xy_map: Dict[int, Optional[Tuple[float, float]]],
    peer_last_comm_step: Dict[int, int],
    cur_tgt: Optional[int],
    last_rotate_step: int,
    checked_peer_coords: Dict[int, Tuple[float, float]],
    visited_hub_pts: List[Tuple[int, int]],
    node_coords: Optional[np.ndarray],
    graph_dict: Optional[Dict[Any, Dict[Any, Any]]],
    last_eval_step: int = -1,
    patrol_hub_state: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[int], Optional[Tuple[float, float]], int]:
    """Select active recall peer or patrol next unvisited native graph hub when stale coords yield no ACK."""
    if not unacked:
        return None, None, last_rotate_step

    ordered_unacked = sorted(int(p) for p in unacked)
    cur_tgt, last_rotate_step, has_unchecked = select_recall_peer_target(
        step_count=int(step_idx),
        pos_xy=cur_xy,
        ordered_peers=ordered_unacked,
        peer_xy_map=peer_xy_map,
        peer_comm_step=peer_last_comm_step,
        cur_tgt=cur_tgt,
        last_rotate_step=last_rotate_step,
        last_eval_step=int(last_eval_step),
        checked_coords=checked_peer_coords,
    )

    target_xy = peer_xy_map.get(int(cur_tgt)) if cur_tgt is not None else None
    if has_unchecked and target_xy is not None:
        if patrol_hub_state is not None:
            patrol_hub_state.clear()
        return cur_tgt, target_xy, int(last_rotate_step)

    # All un-ACKed peers checked or unknown without ACK: patrol native graph hubs spaced >= 90px apart.
    if node_coords is not None and len(node_coords) > 0:
        cur_int = (int(round(cur_xy[0])), int(round(cur_xy[1])))
        if not visited_hub_pts or all(math.hypot(hx - cur_int[0], hy - cur_int[1]) > 55.0 for hx, hy in visited_hub_pts):
            visited_hub_pts.append(cur_int)
        if patrol_hub_state is not None and "hub_xy" in patrol_hub_state:
            hx0, hy0 = patrol_hub_state["hub_xy"]
            hub_age = int(step_idx) - int(patrol_hub_state.get("set_step", step_idx))
            if math.hypot(hx0 - cur_xy[0], hy0 - cur_xy[1]) <= 65.0 or hub_age >= 20:
                hi = (int(round(hx0)), int(round(hy0)))
                if all(math.hypot(hi[0] - vx, hi[1] - vy) > 25.0 for vx, vy in visited_hub_pts):
                    visited_hub_pts.append(hi)
                patrol_hub_state.clear()
            else:
                return cur_tgt, (float(hx0), float(hy0)), int(last_rotate_step)
        cands = []
        for pt in node_coords:
            px, py = int(pt[0]), int(pt[1])
            if all(math.hypot(px - hx, py - hy) >= 90.0 for hx, hy in visited_hub_pts):
                deg = len(graph_dict.get(tuple(pt), {})) if graph_dict is not None else 0
                cands.append((math.hypot(px - cur_xy[0], py - cur_xy[1]) - 15.0 * deg, float(px), float(py)))
        if not cands:
            visited_hub_pts[:] = [cur_int]
            for pt in node_coords:
                px, py = int(pt[0]), int(pt[1])
                if math.hypot(px - cur_int[0], py - cur_int[1]) >= 90.0:
                    deg = len(graph_dict.get(tuple(pt), {})) if graph_dict is not None else 0
                    cands.append((math.hypot(px - cur_xy[0], py - cur_xy[1]) - 15.0 * deg, float(px), float(py)))
        if cands:
            cands.sort(key=lambda item: (item[0], item[1], item[2]))
            chosen_xy = (cands[0][1], cands[0][2])
            if patrol_hub_state is not None:
                patrol_hub_state["hub_xy"] = chosen_xy
                patrol_hub_state["set_step"] = int(step_idx)
            return cur_tgt, chosen_xy, int(last_rotate_step)

    return cur_tgt, target_xy, int(last_rotate_step)


def run_ir2_episode(
    scenario: Dict[str, Any],
    regime: str,
    ir2_checkpoint_path: str,
    greedy: bool = True,
    record_history: bool = False,
    done_explored_thresh: float = 0.99,
    ir2_stop_mode: str = "recall",
) -> Dict[str, Any]:
    """Run native IR2 PolicyNet(6, 128) under shared ProcTHOR physics & recall/native stopping."""
    stop_mode = str(ir2_stop_mode).strip().lower()
    if stop_mode not in ("recall", "native"):
        raise ValueError(f"ir2_stop_mode must be 'recall' or 'native', got {ir2_stop_mode!r}")

    import test_parameter as tp  # noqa: F401
    import env as root_env_mod
    import graph_generator as root_gg_mod
    from model import PolicyNet as NativePolicyNet
    from robot import Robot as NativeRobot

    map_path = str(scenario.get("map_path", ""))
    n_agent = int(scenario["n_agent"])
    max_steps = int(scenario["max_steps"])
    seed = int(scenario["seed"])

    building: Optional[ProcTHORBuilding] = scenario.get("building")
    if building is None and scenario.get("building_split") and scenario.get("house_id"):
        building = _resolve_procthor_building(
            str(scenario["building_split"]),
            str(scenario["house_id"]),
            limit=int(scenario.get("pool_limit", 180)),
        )
    eff_done_thresh = float(done_explored_thresh)

    roles = tuple(scenario.get("team_roles") or get_default_team_roles(n_agent))
    role_specs = [get_role_spec(r) for r in roles]
    rf_bonuses = [float(rs.rf_bonus_px) for rs in role_specs]

    comm_cfg = get_comm_config(regime=regime, enable_narrowband=False, enable_ddcl=False, packet_bits=32)
    comm_channel = CommChannel(
        regime=regime,
        n_agents=n_agent,
        map_shape=(500, 500),
        config=comm_cfg,
        seed=seed,
        enable_narrowband=False,
        enable_ddcl=False,
    )

    if building is not None:
        raw_occ = np.asarray(building.occupancy, dtype=np.int32)
        uniq = set(np.unique(raw_occ).tolist())
        if uniq.issubset({1, 255}):
            gt_bin = raw_occ.copy()
        else:
            gt_bin = ((raw_occ > 150).astype(np.int32) * 254 + 1).astype(np.int32)
        sp_xy = np.array([int(building.start_position[0]), int(building.start_position[1])], dtype=np.int64)
        gt_room_grid = np.asarray(building.room_type_grid, dtype=np.uint8).copy()
        gt_rf_shield = np.asarray(building.rf_shield_grid, dtype=np.float32).copy()
        gt_hazard_grid = np.asarray(building.hazard_grid, dtype=np.uint8).copy()
        rf_attenuation_grid: Optional[np.ndarray] = np.where(
            gt_bin == 1,
            np.maximum(gt_rf_shield, 1.0),
            gt_rf_shield,
        ).astype(np.float32)
        wall_mask = (gt_bin == 1)
    else:
        gt_bin = None
        sp_xy = None
        gt_room_grid = None
        gt_rf_shield = None
        gt_hazard_grid = None
        rf_attenuation_grid = None
        wall_mask = None

    class _IR2StressEnv(root_env_mod.Env):
        def __init__(self) -> None:
            self.n_agent = n_agent
            self.test = True
            self.map_dir = os.path.dirname(map_path) if map_path else ""
            self.map_list = [os.path.basename(map_path) or "procthor"]
            self.map_index = 0
            self.file_path = os.path.basename(map_path) or "procthor"
            if gt_bin is not None and sp_xy is not None:
                self.ground_truth = gt_bin.copy()
                self.start_position = sp_xy.copy()
            else:
                self.ground_truth, self.start_position = self.import_ground_truth(map_path)
            self.ground_truth_size = np.shape(self.ground_truth)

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

            self.ss_realistic_model = _RangeLinkShim(
                comm_channel=comm_channel,
                rf_attenuation_grid=rf_attenuation_grid,
                wall_mask=(self.ground_truth == 1),
                rf_bonus_by_robot=rf_bonuses,
            )
            self.begin()

        def update_robot_belief(self, robot_position, sensor_range, robot_belief, ground_truth):
            _fast_sensor_scan(robot_position, sensor_range, ground_truth, robot_belief)
            return robot_belief

        def check_done(self):
            total_free = max(1, int(np.count_nonzero(self.ground_truth == 255)))
            for idx in range(self.n_agent):
                if float(np.count_nonzero(self.all_robot_belief[idx][idx] == 255)) / float(total_free) < eff_done_thresh:
                    return False
            return True

    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    env = _IR2StressEnv()
    map_h, map_w = int(env.ground_truth_size[0]), int(env.ground_truth_size[1])
    if gt_hazard_grid is None:
        gt_hazard_grid = np.zeros((map_h, map_w), dtype=np.uint8)
    if gt_room_grid is None:
        gt_room_grid = np.zeros((map_h, map_w), dtype=np.uint8)
    if wall_mask is None:
        wall_mask = (env.ground_truth == 1)
    comm_channel.map_shape = (map_h, map_w)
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
    known_hazard_grids = [np.zeros((map_h, map_w), dtype=np.uint8) for _ in range(n_agent)]
    team_union_belief = np.full((map_h, map_w), 127, dtype=np.uint8)

    def _reveal_scanned_hazards(rid: int, old_self_b: np.ndarray, new_self_b: np.ndarray) -> None:
        newly_seen = (old_self_b != 255) & (new_self_b == 255)
        if np.any(newly_seen):
            known_hazard_grids[rid][newly_seen] = gt_hazard_grid[newly_seen]

    def _merge_known_hazards(group_ids: Sequence[int]) -> None:
        if len(group_ids) <= 1:
            return
        merged_hz = known_hazard_grids[int(group_ids[0])].copy()
        for gid in group_ids[1:]:
            merged_hz = np.maximum(merged_hz, known_hazard_grids[int(gid)])
        for gid in group_ids:
            known_hazard_grids[int(gid)] = merged_hz.copy()

    def _pick_ir2_scout_bonus_step(
        rid: int,
        prev_p: np.ndarray,
        cur_p: np.ndarray,
    ) -> Optional[np.ndarray]:
        node_coords = env.all_node_coords[rid]
        graph_dict = env.all_graph[rid]
        node_util = env.all_node_utility[rid]
        if node_coords is None or graph_dict is None or len(node_coords) <= 1:
            return None
        cur_idx = int(env.find_index_from_coords(cur_p, rid))
        cur_pt = node_coords[cur_idx]
        nbr_edges = graph_dict.get(tuple(cur_pt), {})
        if not nbr_edges:
            return None
        heading = cur_p.astype(np.float64) - prev_p.astype(np.float64)
        h_norm = float(np.linalg.norm(heading))
        if h_norm < 1e-6:
            return None
        heading = heading / h_norm

        best_pos: Optional[np.ndarray] = None
        best_score = -1e9
        local_hazard = known_hazard_grids[rid]
        local_belief = env.all_robot_belief[rid][rid]
        for edge in nbr_edges.values():
            cand = np.asarray(edge.to_node, dtype=cur_pt.dtype)
            step_vec = cand.astype(np.float64) - cur_p.astype(np.float64)
            dist = float(np.linalg.norm(step_vec))
            if dist < 1.0:
                continue
            has_hz, _, _ = _segment_heavy_only_info(
                cur_p, cand, local_hazard, robot_belief=local_belief
            )
            if has_hz or _segment_has_debris(cur_p, cand, local_hazard):
                continue
            cos_sim = float(np.dot(step_vec / dist, heading))
            nb_idx = int(env.find_index_from_coords(cand, rid))
            util = float(node_util[nb_idx]) if node_util is not None and nb_idx < len(node_util) else 0.0
            score = cos_sim + 0.02 * util
            if cos_sim > 0.0 and score > best_score:
                best_score = score
                best_pos = cand.copy()
        return best_pos

    for i in range(n_agent):
        idx = min(i, len(env.all_node_coords[i]) - 1)
        pos = env.all_node_coords[i][idx]
        if role_specs[i].clearance == "light" and int(gt_hazard_grid[int(pos[1]), int(pos[0])]) == HAZARD_HEAVY_ONLY:
            safe_cands = [
                c for c in env.all_node_coords[i]
                if int(gt_hazard_grid[int(c[1]), int(c[0])]) != HAZARD_HEAVY_ONLY
            ]
            if safe_cands:
                pos = safe_cands[0]
        robot_list.append(NativeRobot(robot_id=i, position=pos, plot=False))
        all_robot_positions.append(pos)
        old_sb = self_only_beliefs[i].copy()
        _fast_sensor_scan(pos, env.sensor_range, env.ground_truth, self_only_beliefs[i], team_union_belief)
        _reveal_scanned_hazards(i, old_sb, self_only_beliefs[i])
        # Reveal initial scan area from env's initial self belief too
        init_seen = env.all_robot_belief[i][i] == 255
        if np.any(init_seen):
            known_hazard_grids[i][init_seen] = gt_hazard_grid[init_seen]
            team_union_belief[init_seen] = 255

    env.ss_realistic_model.positions_ref = all_robot_positions
    move_budgets = [
        max(0.0, 1.0 - float(rs.speed_mult)) if float(rs.speed_mult) < 1.0 else 0.0
        for rs in role_specs
    ]
    scout_heavy_only_violations = 0
    scout_bonus_moves = 0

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

        if cur_node_idx >= len(edge_inputs):
            return None, False
        raw_nbrs = list(edge_inputs[cur_node_idx])
        if role_specs[rid].clearance == "light":
            other_safe_nbrs = [
                nb
                for nb in raw_nbrs
                if nb != cur_node_idx
                and not _segment_heavy_only_info(
                    robot_pos,
                    env.all_node_coords[rid][nb],
                    known_hazard_grids[rid],
                    robot_belief=env.all_robot_belief[rid][rid],
                )[0]
            ]
            kept_set = set(other_safe_nbrs[: max(0, K_SIZE - 1)]) | {cur_node_idx}
            for nb in raw_nbrs:
                if nb not in kept_set:
                    bias_mat[cur_node_idx, nb] = 1.0
            bias_mat[cur_node_idx, cur_node_idx] = 0.0
            raw_nbrs = [cur_node_idx] + other_safe_nbrs

        edge_mask_t = torch.from_numpy(bias_mat).float().unsqueeze(0)

        valid_edge = raw_nbrs[:K_SIZE]
        if not valid_edge:
            valid_edge = [cur_node_idx]
        n_valid = len(valid_edge)
        pad_idx = cur_node_idx
        edge = valid_edge + [pad_idx] * (K_SIZE - n_valid)

        edge_in_t = torch.tensor(edge, dtype=torch.long).unsqueeze(0).unsqueeze(0)
        edge_pad_t = torch.ones((1, 1, K_SIZE), dtype=torch.int64)
        edge_pad_t[0, 0, :n_valid] = 0

        return (node_in_t, edge_in_t, cur_idx_t, None, edge_pad_t, edge_mask_t), True

    steps_to_95: Optional[int] = None
    steps_to_99: Optional[int] = None
    steps_to_full_merge: Optional[int] = None
    steps_to_host_closure: Optional[int] = None
    recall_propagation_steps = 0
    steps_taken = 0
    ir2_checked_peer_coords: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(n_agent)]
    ir2_visited_hub_pts: List[List[Tuple[int, int]]] = [[] for _ in range(n_agent)]
    ir2_peer_last_comm_step: List[Dict[int, int]] = [
        {
            k: int(env.all_robot_positions_step_updated[i][k])
            for k in range(n_agent)
            if k != i and env.all_robot_positions_belief[i][k] is not None
        }
        for i in range(n_agent)
    ]
    ir2_last_sweep_step: List[int] = [-1 for _ in range(n_agent)]
    ir2_patrol_hub_state: List[Dict[str, Any]] = [{} for _ in range(n_agent)]
    reconnect_events = 0

    host_confirmed = [False] * n_agent
    recall_received = [False] * n_agent
    stand_down = [False] * n_agent
    closure_confirm_streak = [0] * n_agent
    peer_recall_confirmed = [[i == k for k in range(n_agent)] for i in range(n_agent)]
    recall_sweep_last_rotate_step = [-1] * n_agent
    recall_sweep_target_pid: List[Optional[int]] = [None] * n_agent
    last_known_peer_xy: List[List[Optional[Tuple[float, float]]]] = [
        [
            (float(env.all_robot_positions_belief[i][k][0]), float(env.all_robot_positions_belief[i][k][1]))
            if env.all_robot_positions_belief[i][k] is not None
            else None
            for k in range(n_agent)
        ]
        for i in range(n_agent)
    ]

    init_team = float(np.count_nonzero(team_union_belief == 255)) / float(total_gt_free)
    init_ind = [
        float(np.count_nonzero(env.all_robot_belief[i][i] == 255)) / float(total_gt_free)
        for i in range(n_agent)
    ]
    if init_team >= 0.95:
        steps_to_95 = 0
    if init_team >= 0.99:
        steps_to_99 = 0
    if init_ind and min(init_ind) >= eff_done_thresh:
        steps_to_full_merge = 0

    for step_idx in range(max_steps):
        pre_step_beliefs = [env.all_robot_belief[i][i].astype(np.uint8, copy=True) for i in range(n_agent)]
        astar_failed = False

        for rid, robot in enumerate(robot_list):
            if stop_mode == "recall" and stand_down[rid]:
                next_pos = robot.robot_position
                trajectories[rid].append((float(next_pos[0]), float(next_pos[1])))
                continue

            ok = env.update_graph(rid, env.find_frontier(env.all_downsampled_belief[rid]), eps=seed, step=step_idx)
            if not ok:
                astar_failed = True
                break

            if stop_mode == "recall" and host_confirmed[rid]:
                env.all_rendezvous_utility_inputs[rid] = np.zeros(
                    (len(env.all_node_coords[rid]), 1), dtype=np.float32
                )
                unacked = [k for k in range(n_agent) if k != rid and not peer_recall_confirmed[rid][k]]
                cur_xy = (float(robot.robot_position[0]), float(robot.robot_position[1]))
                peer_xy_map: Dict[int, Optional[Tuple[float, float]]] = {}
                for p_id in unacked:
                    p_raw = env.all_robot_positions_belief[rid][p_id]
                    if p_raw is not None:
                        p_xy: Optional[Tuple[float, float]] = (float(p_raw[0]), float(p_raw[1]))
                        last_known_peer_xy[rid][p_id] = p_xy
                        upd_s = int(env.all_robot_positions_step_updated[rid][p_id])
                        if upd_s >= 0:
                            ir2_peer_last_comm_step[rid][p_id] = upd_s
                    else:
                        p_xy = last_known_peer_xy[rid][p_id]
                    peer_xy_map[p_id] = p_xy
                if unacked:
                    (
                        recall_sweep_target_pid[rid],
                        target_xy,
                        recall_sweep_last_rotate_step[rid],
                    ) = _select_ir2_recall_target_and_sweep_hub(
                        step_idx=int(step_idx),
                        cur_xy=cur_xy,
                        unacked=unacked,
                        peer_xy_map=peer_xy_map,
                        peer_last_comm_step=ir2_peer_last_comm_step[rid],
                        cur_tgt=recall_sweep_target_pid[rid],
                        last_rotate_step=recall_sweep_last_rotate_step[rid],
                        checked_peer_coords=ir2_checked_peer_coords[rid],
                        visited_hub_pts=ir2_visited_hub_pts[rid],
                        node_coords=env.all_node_coords[rid],
                        graph_dict=env.all_graph[rid],
                        last_eval_step=ir2_last_sweep_step[rid],
                        patrol_hub_state=ir2_patrol_hub_state[rid],
                    )
                    ir2_last_sweep_step[rid] = int(step_idx)
                else:
                    recall_sweep_target_pid[rid] = None
                    target_xy = None
                cand_pos = _pick_ir2_recall_sweep_next_node(
                    cur_pos=np.asarray(robot.robot_position, dtype=np.float64),
                    target_xy=target_xy,
                    node_coords=env.all_node_coords[rid],
                    graph_dict=env.all_graph[rid],
                    role_spec=role_specs[rid],
                    local_hazard=known_hazard_grids[rid],
                    local_belief=env.all_robot_belief[rid][rid],
                )
                if cand_pos is None:
                    cand_pos = robot.robot_position
            else:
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
                cand_pos = env.all_node_coords[rid][next_node_idx]
            prev_pos = np.asarray(robot.robot_position, dtype=np.float64).copy()

            rs = role_specs[rid]
            has_heavy, _, _ = _segment_heavy_only_info(prev_pos, cand_pos, gt_hazard_grid)
            blocked_heavy = bool(rs.clearance == "light" and has_heavy)
            if blocked_heavy:
                scout_heavy_only_violations += 1
                next_pos = robot.robot_position
                dist_tr = 0.0
                old_sb = self_only_beliefs[rid].copy()
                _fast_sensor_scan(next_pos, env.sensor_range, env.ground_truth, self_only_beliefs[rid], pre_step_beliefs[rid], team_union_belief)
                _reveal_scanned_hazards(rid, old_sb, self_only_beliefs[rid])
            else:
                hits_debris = _segment_has_debris(prev_pos, cand_pos, gt_hazard_grid)
                debris_mult = 0.5 if (hits_debris and rs.name != "HEAVY") else 1.0
                move_budgets[rid] += float(rs.speed_mult) * debris_mult
                if move_budgets[rid] >= 1.0:
                    next_pos = cand_pos
                    move_budgets[rid] -= 1.0
                    dist_tr = float(np.linalg.norm(np.asarray(next_pos, dtype=np.float64) - prev_pos))
                    old_sb = self_only_beliefs[rid].copy()
                    _fast_sensor_scan(
                        next_pos,
                        env.sensor_range,
                        env.ground_truth,
                        self_only_beliefs[rid],
                        pre_step_beliefs[rid],
                        team_union_belief,
                        env.all_robot_belief[rid][rid],
                    )
                    _reveal_scanned_hazards(rid, old_sb, self_only_beliefs[rid])

                    moves_made = 1
                    while move_budgets[rid] >= 1.0 and moves_made < 2 and dist_tr > 1.0:
                        bonus_pos = _pick_ir2_scout_bonus_step(rid, prev_pos, np.asarray(next_pos, dtype=np.float64))
                        if bonus_pos is None:
                            break
                        b_heavy, _, _ = _segment_heavy_only_info(next_pos, bonus_pos, gt_hazard_grid)
                        if rs.clearance == "light" and b_heavy:
                            break
                        b_debris = _segment_has_debris(next_pos, bonus_pos, gt_hazard_grid)
                        if b_debris and rs.name != "HEAVY":
                            break
                        mid_idx = int(env.find_index_from_coords(next_pos, rid))
                        if mid_idx < len(env.all_graph_generator[rid].nodes_list):
                            env.all_graph_generator[rid].nodes_list[mid_idx].set_visited()
                        env.all_graph_generator[rid].route_node.append(copy.deepcopy(next_pos))
                        dist_tr += float(
                            np.linalg.norm(np.asarray(bonus_pos, dtype=np.float64) - np.asarray(next_pos, dtype=np.float64))
                        )
                        next_pos = bonus_pos
                        move_budgets[rid] -= 1.0
                        moves_made += 1
                        scout_bonus_moves += 1
                        old_sb2 = self_only_beliefs[rid].copy()
                        _fast_sensor_scan(
                            next_pos,
                            env.sensor_range,
                            env.ground_truth,
                            self_only_beliefs[rid],
                            pre_step_beliefs[rid],
                            team_union_belief,
                            env.all_robot_belief[rid][rid],
                        )
                        _reveal_scanned_hazards(rid, old_sb2, self_only_beliefs[rid])
                else:
                    next_pos = robot.robot_position
                    dist_tr = 0.0
                    old_sb = self_only_beliefs[rid].copy()
                    _fast_sensor_scan(next_pos, env.sensor_range, env.ground_truth, self_only_beliefs[rid], pre_step_beliefs[rid], team_union_belief)
                    _reveal_scanned_hazards(rid, old_sb, self_only_beliefs[rid])

            robot.travel_dist += dist_tr
            robot.robot_position = next_pos
            all_robot_positions[rid] = next_pos
            env.all_robot_positions_belief[rid][rid] = next_pos
            env.all_robot_positions_step_updated[rid][rid] = step_idx
            trajectories[rid].append((float(next_pos[0]), float(next_pos[1])))

            ok, _, _ = env.single_robot_step(rid, all_robot_positions, seed, step_idx, dist_tr)
            if not ok:
                astar_failed = True
                break
            for group_ids in getattr(env, "group_ids_list", None) or ():
                if rid in group_ids:
                    _merge_known_hazards(group_ids)
            for p_k in range(n_agent):
                if p_k != rid and env.all_robot_positions_belief[rid][p_k] is not None:
                    p_b = env.all_robot_positions_belief[rid][p_k]
                    last_known_peer_xy[rid][p_k] = (float(p_b[0]), float(p_b[1]))
                    upd_step = int(env.all_robot_positions_step_updated[rid][p_k])
                    if upd_step >= 0:
                        ir2_peer_last_comm_step[rid][p_k] = upd_step

        gg_nodes = []
        for i in range(n_agent):
            nodes_arr = env.all_graph_generator[i].global_graph_nodes
            if nodes_arr is not None and len(nodes_arr) > 0:
                gg_nodes.append([(int(p[0]), int(p[1])) for p in nodes_arr])
            else:
                gg_nodes.append([])

        recall_active = stop_mode == "recall" and (any(host_confirmed) or any(recall_received))
        recall_pkts: Optional[List[Optional[bytes]]] = None
        if recall_active:
            comm_channel.enable_narrowband = True
            recall_pkts = []
            for k in range(n_agent):
                if host_confirmed[k]:
                    recall_pkts.append(
                        _build_ir2_recall_packet(
                            k,
                            all_robot_positions[k],
                            env.all_robot_belief[k][k],
                            map_w,
                            map_h,
                            ANOMALY_MISSION_COMPLETE_RECALL,
                        )
                    )
                elif recall_received[k]:
                    recall_pkts.append(
                        _build_ir2_recall_packet(
                            k,
                            all_robot_positions[k],
                            env.all_robot_belief[k][k],
                            map_w,
                            map_h,
                            ANOMALY_RECALL_ACK,
                        )
                    )
                else:
                    recall_pkts.append(None)

        comm_res = comm_channel.step_communicate(
            step=step_idx,
            positions=all_robot_positions,
            beliefs=pre_step_beliefs,
            global_graph_nodes=gg_nodes,
            intent_packets=recall_pkts,
            f_co_vectors=None,
            multi_hop_merge=True,
            rf_attenuation_grid=rf_attenuation_grid,
            robot_roles=roles,
            agent_clearance_rf_px=rf_bonuses,
            surprise_gate=recall_active,
            wall_mask=wall_mask,
        )
        for comp in CommChannel._connected_components_from_high_bw(comm_res.link_states):
            _merge_known_hazards(comp)
        reconnect_events += len(comm_res.reconnected_pairs)

        steps_taken = step_idx + 1
        team_explored = float(np.count_nonzero(team_union_belief == 255)) / float(total_gt_free)
        ind_rates_step = [
            float(np.count_nonzero(env.all_robot_belief[i][i] == 255)) / float(total_gt_free)
            for i in range(n_agent)
        ]
        min_ind_step = float(min(ind_rates_step)) if ind_rates_step else 0.0
        if steps_to_95 is None and team_explored >= 0.95:
            steps_to_95 = steps_taken
        if steps_to_99 is None and team_explored >= 0.99:
            steps_to_99 = steps_taken
        if steps_to_full_merge is None and min_ind_step >= eff_done_thresh:
            steps_to_full_merge = steps_taken

        decentralized_done = False
        if stop_mode == "recall":
            if recall_active:
                for i in range(n_agent):
                    for k_sender, pkt_dict in comm_res.received_packets[i].items():
                        k_int = int(k_sender)
                        anom_k = int(pkt_dict.get("anomaly_flag", 0))
                        if anom_k == ANOMALY_MISSION_COMPLETE_RECALL:
                            peer_recall_confirmed[i][k_int] = True
                            if not host_confirmed[i]:
                                recall_received[i] = True
                                stand_down[i] = True
                        elif anom_k == ANOMALY_RECALL_ACK:
                            peer_recall_confirmed[i][k_int] = True

            for i in range(n_agent):
                if host_confirmed[i]:
                    stand_down[i] = all(
                        peer_recall_confirmed[i][k] for k in range(n_agent) if k != i
                    )
                    continue
                if recall_received[i] or role_specs[i].clearance != "heavy":
                    closure_confirm_streak[i] = 0
                    continue
                valid_fr, _, _ = extract_valid_frontiers(env.all_robot_belief[i][i].astype(np.uint8, copy=False))
                if steps_taken >= 15 and len(valid_fr) == 0:
                    closure_confirm_streak[i] += 1
                    if closure_confirm_streak[i] >= 2:
                        host_confirmed[i] = True
                        comm_channel.enable_narrowband = True
                        if steps_to_host_closure is None:
                            steps_to_host_closure = int(steps_taken)
                        stand_down[i] = all(
                            peer_recall_confirmed[i][k] for k in range(n_agent) if k != i
                        )
                else:
                    closure_confirm_streak[i] = 0

            if steps_to_host_closure is not None:
                recall_propagation_steps = max(0, int(steps_taken) - int(steps_to_host_closure))
            decentralized_done = bool(
                any(host_confirmed)
                and all(host_confirmed[k] or recall_received[k] for k in range(n_agent))
            )
            if astar_failed or decentralized_done:
                break
        else:
            if astar_failed or min_ind_step >= eff_done_thresh or env.check_done():
                break

    wall_s = time.perf_counter() - t0
    team_explored = float(np.count_nonzero(team_union_belief == 255)) / float(total_gt_free)
    ind_rates = [
        float(np.count_nonzero(env.all_robot_belief[i][i] == 255)) / float(total_gt_free)
        for i in range(n_agent)
    ]
    min_ind_rate = float(min(ind_rates)) if ind_rates else 0.0
    all_merged_ok = bool(min_ind_rate >= eff_done_thresh)
    decentralized_done_final = (
        bool(any(host_confirmed) and all(host_confirmed[k] or recall_received[k] for k in range(n_agent)))
        if stop_mode == "recall"
        else False
    )
    host_explored_rate = _compute_ir2_host_explored_rate(ind_rates, host_confirmed, role_specs)
    host_99_success = bool(decentralized_done_final and host_explored_rate >= 0.99)
    premature_closure = bool(decentralized_done_final and host_explored_rate < 0.99)
    ep_success = (
        bool(decentralized_done_final and host_explored_rate >= eff_done_thresh)
        if stop_mode == "recall"
        else all_merged_ok
    )
    mission_compliance = float(max(0.0, 1.0 - float(scout_heavy_only_violations) / float(max(1, steps_taken))))
    sum_self = sum(int(np.count_nonzero(b == 255)) for b in self_only_beliefs)
    union_cnt = max(1, int(np.count_nonzero(team_union_belief == 255)))
    overlap_ratio = float(max(0, sum_self - union_cnt)) / float(union_cnt)
    travel_dists = [float(r.travel_dist) for r in robot_list]
    total_bits = int(comm_channel.get_total_bits())
    narrowband_bits = int(sum(int(e.get("narrowband_bits", 0)) for e in comm_channel.step_bits_log))
    narrowband_packet_bits = int(
        sum(int(e.get("narrowband_packet_bits", 0)) for e in comm_channel.step_bits_log)
    )
    total_comm_mb = float(total_bits) / (8.0 * 1024.0 * 1024.0)
    high_bw_pair_steps = int(comm_channel.get_total_high_bw_pair_steps())

    metrics = {
        "steps": int(steps_taken),
        "mission_directive": str(scenario.get("mission_directive", "NONE")),
        "team_roles": ",".join(roles),
        "explored_rate": float(team_explored),
        "team_union_explored_rate": float(team_explored),
        "host_explored_rate": float(host_explored_rate),
        "mean_ind_explored_rate": float(np.mean(ind_rates)),
        "min_ind_explored_rate": float(min_ind_rate),
        "decentralized_done": decentralized_done_final,
        "host_99_success": host_99_success,
        "premature_closure": premature_closure,
        "all_merged_success_rate": 1.0 if all_merged_ok else 0.0,
        "merged_95_success": bool(min_ind_rate >= 0.95),
        "merged_99_success": bool(min_ind_rate >= 0.99),
        "mission_compliance_rate": float(mission_compliance),
        "scout_heavy_only_violations": int(scout_heavy_only_violations),
        "scout_bonus_moves": int(scout_bonus_moves),
        "success": ep_success,
        "max_travel_dist": float(max(travel_dists)) if travel_dists else 0.0,
        "total_travel_dist": float(sum(travel_dists)) if travel_dists else 0.0,
        "mean_travel_dist": float(np.mean(travel_dists)) if travel_dists else 0.0,
        "steps_to_host_closure": int(steps_to_host_closure) if steps_to_host_closure is not None else int(max_steps),
        "recall_propagation_steps": int(recall_propagation_steps) if stop_mode == "recall" else 0,
        "steps_to_95_coverage": int(steps_to_95) if steps_to_95 is not None else int(max_steps),
        "steps_to_99_coverage": int(steps_to_99) if steps_to_99 is not None else int(max_steps),
        "steps_to_full_merge": int(steps_to_full_merge) if steps_to_full_merge is not None else int(max_steps),
        "overlap_ratio": float(overlap_ratio),
        "target_overlap_rate_pct": float("nan"),
        "bits_per_step": float(comm_channel.get_mean_bits_per_step()),
        "total_bits": total_bits,
        "narrowband_bits": narrowband_bits,
        "narrowband_packet_bits": narrowband_packet_bits,
        "total_comm_mb": float(total_comm_mb),
        "high_bw_sync_pair_steps": high_bw_pair_steps,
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
        "closure_rdv_events": 0,
        "event_a_triggers": 0,
        "event_b_triggers": 0,
    }

    out: Dict[str, Any] = {"metrics": metrics}
    if record_history:
        out["trajectories"] = trajectories
        out["ground_truth"] = env.ground_truth.astype(np.uint8)
        out["explored_union"] = team_union_belief.astype(np.uint8)
        out["room_type_grid"] = gt_room_grid.astype(np.uint8)
        out["hazard_grid"] = gt_hazard_grid.astype(np.uint8)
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
    keep = (
        "switch_to_rdv_after_first_comm",
        "enter_rdv",
        "enter_closure_rdv",
        "closure_rdv_hub_rotated",
        "reconnect",
    )
    for ev in env.events_log:
        etype = ev.get("event")
        if etype in keep:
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


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _parse_metric_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return (1.0 if raw else 0.0) if isinstance(raw, bool) else None
    s = str(raw).strip()
    if not s or s.upper() == "N/A" or s.lower() == "nan":
        return None
    if s.lower() == "true":
        return 1.0
    if s.lower() == "false":
        return 0.0
    v = float(s)
    return v if math.isfinite(v) else None


def _run_fs_config_worker(task_batch: List[Dict[str, Any]], worker_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Process worker executing a batch of Fast-Slow / LLM / IR2 episodes."""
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
    done_thresh = float(worker_cfg.get("done_thresh", 0.99))
    pool_limit = int(worker_cfg.get("pool_limit", 180))
    showcase_targets = worker_cfg.get("showcase_targets")
    if showcase_targets is None and worker_cfg.get("showcase_target") is not None:
        showcase_targets = {tuple(worker_cfg["showcase_target"])}
    else:
        showcase_targets = {tuple(x) for x in (showcase_targets or ())}

    is_ir2 = config_name in ("IR2", "IR2 (Native)")
    policy_net = None if is_ir2 else _load_fs_policy(fs_ckpt)
    ir2_stop_mode = "native" if config_name == "IR2 (Native)" else "recall"
    llm_planner: Optional[LLMSlowPlanner] = None
    refl_mgr: Optional[ReflectionManager] = None
    llm_spec = LLM_ABLATION_SPECS.get(config_name)

    if llm_spec is not None:
        refl_mgr = ReflectionManager(
            enabled_event_a=bool(llm_spec["enable_event_a"]),
            enabled_event_b=bool(llm_spec["enable_event_b"]),
            enable_memory=bool(llm_spec["enable_memory"]),
        )
        llm_planner = LLMSlowPlanner(
            base_url=vllm_url,
            model_name=vllm_model,
            timeout_sec=45.0,
            temperature=0.0,
            max_tokens=420,
            allow_rendezvous=bool(llm_spec["allow_rendezvous"]),
            allow_closure_rdv=bool(llm_spec["allow_closure_rdv"]),
            use_forecast_mode_mod=bool(llm_spec["use_forecast_mode_mod"]),
            use_guided_json=use_guided_json,
            api_key=api_key or None,
            enable_tom_packet=True,
        )

    results: List[Dict[str, Any]] = []
    try:
        for task in task_batch:
            regime = task["regime"]
            scenario = dict(task["scenario"])
            scenario["pool_limit"] = pool_limit
            if scenario.get("building") is None and scenario.get("building_split") and scenario.get("house_id"):
                scenario["building"] = _resolve_procthor_building(
                    str(scenario["building_split"]),
                    str(scenario["house_id"]),
                    limit=pool_limit,
                )

            is_showcase = (
                (regime, int(scenario["seed_idx"])) in showcase_targets
                and config_name in ("IR2", "Ours")
            )

            if is_ir2:
                ep_out = run_ir2_episode(
                    scenario=scenario,
                    regime=regime,
                    ir2_checkpoint_path=ir2_ckpt,
                    greedy=greedy,
                    record_history=is_showcase,
                    done_explored_thresh=done_thresh,
                    ir2_stop_mode=ir2_stop_mode,
                )
                raw_row = {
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
                row = {k: raw_row[k] for k in EPISODE_CSV_FIELDS}
                res_item: Dict[str, Any] = {"row": row}
                if is_showcase:
                    res_item["showcase"] = {
                        "config": config_name,
                        "regime": regime,
                        "scenario": scenario,
                        "trajectories": ep_out["trajectories"],
                        "ground_truth": ep_out["ground_truth"],
                        "explored_union": ep_out["explored_union"],
                        "room_type_grid": ep_out["room_type_grid"],
                        "hazard_grid": ep_out["hazard_grid"],
                        "map_h": ep_out["map_h"],
                        "map_w": ep_out["map_w"],
                        "metrics": row,
                    }
                results.append(res_item)
                continue

            building = scenario["building"]
            roles = list(scenario["team_roles"])
            fs_cfg = FSConfig.for_regime(
                regime=regime,
                enable_narrowband=True,
                enable_ddcl=True,
                packet_bits=32,
                enable_surprise_gate=True,
            )
            if config_name == "Heuristic-FS":
                slow_planner: Any = HeuristicSlowPlanner(rng_seed=int(scenario["seed"]))
                ep_refl: Any = None
                directive_arg: Optional[str] = None
                en_rdv = True
                en_refl = False
            else:
                assert llm_spec is not None and llm_planner is not None and refl_mgr is not None
                fs_cfg.llm.plan_interval_max = int(llm_spec["plan_interval_max"])
                llm_planner.reset()
                refl_mgr.reset()
                slow_planner = llm_planner
                ep_refl = refl_mgr
                directive_arg = str(scenario["mission_directive"])
                en_rdv = bool(llm_spec["allow_rendezvous"])
                en_refl = bool(llm_spec["enable_reconnect_refl"])

            env = FastSlowEnv(
                n_agent=int(scenario["n_agent"]),
                building=building,
                team_roles=roles,
                mission_directive=directive_arg,
                regime=regime,
                fs_config=fs_cfg,
                max_steps=int(scenario["max_steps"]),
                seed=int(scenario["seed"]),
                slow_planner=slow_planner,
                reflection_manager=ep_refl,
                enable_reward_shaping=False,
                enable_tom_packet=True,
                enable_slow_rdv=en_rdv,
                enable_reconnect_refl=en_refl,
                enable_lipschitz_portal=True,
                enable_ddcl=bool(fs_cfg.comm.enable_ddcl),
                enable_surprise_comm=bool(fs_cfg.comm.enable_surprise_gate),
                packet_bits=32,
                done_explored_thresh=done_thresh,
                topo_update_interval=5,
                record_history=is_showcase,
            )

            ep_out = env.run_episode(
                policy_net=policy_net,
                greedy=greedy,
                device="cpu",
                collect_experience=False,
            )
            m = ep_out["metrics"]
            if llm_planner is not None:
                llm_planner.drain_inflight_outcomes()
            rec_evs = sum(1 for e in env.events_log if e.get("event") == "reconnect")
            rdv_evs = sum(
                1 for e in env.events_log if e.get("event") in ("switch_to_rdv_after_first_comm", "enter_rdv")
            )
            cls_evs = sum(
                1 for e in env.events_log if e.get("event") in ("enter_closure_rdv", "closure_rdv_hub_rotated")
            )
            team_union_exp = float(m.get("team_union_explored_rate", m.get("explored_rate", 0.0)))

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
                "mission_directive": str(scenario["mission_directive"]),
                "team_roles": ",".join(roles),
                "explored_rate": team_union_exp,
                "team_union_explored_rate": team_union_exp,
                "host_explored_rate": float(m["host_explored_rate"]),
                "mean_ind_explored_rate": float(m["mean_ind_explored_rate"]),
                "min_ind_explored_rate": float(m["min_ind_explored_rate"]),
                "decentralized_done": bool(m["decentralized_done"]),
                "host_99_success": bool(m["host_99_success"]),
                "premature_closure": bool(m["premature_closure"]),
                "all_merged_success_rate": float(m["all_merged_success_rate"]),
                "merged_95_success": bool(m["merged_95_success"]),
                "merged_99_success": bool(m["merged_99_success"]),
                "mission_compliance_rate": float(m["mission_compliance_rate"]),
                "scout_heavy_only_violations": int(m["scout_heavy_only_violations"]),
                "success": bool(m["success"]),
                "max_travel_dist": float(m["max_travel_dist"]),
                "total_travel_dist": float(m["total_travel_dist"]),
                "mean_travel_dist": float(m["mean_travel_dist"]),
                "steps_to_host_closure": int(m["steps_to_host_closure"]),
                "recall_propagation_steps": int(m["recall_propagation_steps"]),
                "steps_to_95_coverage": int(m["steps_to_95_coverage"]),
                "steps_to_99_coverage": int(m["steps_to_99_coverage"]),
                "steps_to_full_merge": int(m["steps_to_full_merge"]),
                "overlap_ratio": float(m["overlap_ratio"]),
                "target_overlap_rate_pct": float(m["target_overlap_rate_pct"]),
                "bits_per_step": float(m["bits_per_step"]),
                "total_bits": int(m["total_bits"]),
                "total_comm_mb": float(m["total_comm_mb"]),
                "high_bw_sync_pair_steps": int(m["high_bw_sync_pair_steps"]),
                "llm_calls": int(m["llm_calls"]),
                "llm_success_calls": int(llm_planner.llm_success_calls) if llm_planner is not None else 0,
                "llm_fallback_calls": int(llm_planner.llm_fallback_calls) if llm_planner is not None else 0,
                "mean_prompt_tokens": (
                    float(np.mean(llm_planner.prompt_tokens_list))
                    if (llm_planner is not None and llm_planner.prompt_tokens_list)
                    else 0.0
                ),
                "blocking_wait_ratio": float(m["blocking_wait_ratio"]),
                "async_llm_compute_ratio": float(m["async_llm_compute_ratio"]),
                "blocking_wait_sec": float(m["blocking_wait_sec"]),
                "async_llm_latency_sec": float(m["async_llm_latency_sec"]),
                "episode_wall_sec": float(m["episode_wall_sec"]),
                "reconnect_events": int(rec_evs),
                "rdv_switch_events": int(rdv_evs),
                "closure_rdv_events": int(m.get("closure_rdv_events", cls_evs)),
                "event_a_triggers": int(refl_mgr.event_a_triggers) if refl_mgr is not None else 0,
                "event_b_triggers": int(refl_mgr.event_b_triggers) if refl_mgr is not None else 0,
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
                    "room_type_grid": env._gt_room_type_grid.astype(np.uint8),
                    "hazard_grid": env._gt_hazard_grid.astype(np.uint8),
                    "map_h": int(env.map_h),
                    "map_w": int(env.map_w),
                    "community_hubs": comm_viz["hubs"],
                    "community_edges": comm_viz["edges"],
                    "rendezvous_events": rdv_viz,
                    "metrics": row,
                }
            results.append(res_item)
    finally:
        if llm_planner is not None:
            llm_planner.close()

    return results


# ---------------------------------------------------------------------------
# Summary Aggregation & Degradation Computation
# ---------------------------------------------------------------------------


def aggregate_summary(
    episode_rows: List[Dict[str, Any]],
    configs: Sequence[str],
    regimes: Sequence[str],
    done_thresh: float = 0.99,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute Mean ± Std, X/N counts, and Degradation Rate (%) for all config x regime cells."""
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
                "steps_to_full_merge": float(np.mean([float(x["steps_to_full_merge"]) for x in rows_ideal])),
            }
            for x in rows_ideal:
                ideal_by_seed[(cfg, int(x["seed_idx"]))] = {
                    "max_travel_dist": float(x["max_travel_dist"]),
                    "steps_to_95_coverage": float(x["steps_to_95_coverage"]),
                    "steps_to_full_merge": float(x["steps_to_full_merge"]),
                }

    summary_rows: List[Dict[str, Any]] = []
    summary_json: Dict[str, Any] = {
        "configs": list(configs),
        "regimes": list(regimes),
        "done_thresh": float(done_thresh),
        "cells": {},
        "total_episodes": len(episode_rows),
    }

    for cfg in configs:
        summary_json["cells"][cfg] = {}
        for reg in regimes:
            rows = grouped.get((cfg, reg), [])
            if not rows:
                continue

            n_ep = len(rows)
            succ_cnt = sum(1 for x in rows if (_parse_metric_float(x.get("success")) or 0.0) >= 0.5)
            m95_cnt = sum(
                1 for x in rows
                if (_parse_metric_float(x.get("merged_95_success")) or 0.0) >= 0.5
                or float(x.get("min_ind_explored_rate", 0.0)) >= 0.95
            )
            m99_cnt = sum(
                1 for x in rows
                if (_parse_metric_float(x.get("merged_99_success")) or 0.0) >= 0.5
                or float(x.get("min_ind_explored_rate", 0.0)) >= 0.99
            )
            host_99_cnt = sum(
                1 for x in rows
                if (_parse_metric_float(x.get("host_99_success")) or 0.0) >= 0.5
            )
            prem_cnt = sum(
                1 for x in rows
                if (_parse_metric_float(x.get("premature_closure")) or 0.0) >= 0.5
            )
            sr = float(succ_cnt) / float(n_ep)

            cell_json: Dict[str, Any] = {
                "n_episodes": n_ep,
                "full_merge_count": succ_cnt,
                "full_merge_fraction": f"{succ_cnt}/{n_ep}",
                "merged_95_count": m95_cnt,
                "merged_95_fraction": f"{m95_cnt}/{n_ep}",
                "merged_99_count": m99_cnt,
                "merged_99_fraction": f"{m99_cnt}/{n_ep}",
                "host_99_count": host_99_cnt,
                "host_99_fraction": f"{host_99_cnt}/{n_ep}",
                "premature_closure_count": prem_cnt,
                "premature_closure_fraction": f"{prem_cnt}/{n_ep}",
                "success_rate": sr,
            }
            csv_row: Dict[str, Any] = {
                "config": cfg,
                "regime": reg,
                "n_episodes": n_ep,
                "full_merge_count": succ_cnt,
                "full_merge_fraction": f"{succ_cnt}/{n_ep}",
                "merged_95_fraction": f"{m95_cnt}/{n_ep}",
                "merged_99_fraction": f"{m99_cnt}/{n_ep}",
                "host_99_count": host_99_cnt,
                "host_99_fraction": f"{host_99_cnt}/{n_ep}",
                "premature_closure_count": prem_cnt,
                "premature_closure_fraction": f"{prem_cnt}/{n_ep}",
                "success_rate": round(sr, 4),
            }

            for k in SUMMARY_METRIC_KEYS:
                parsed = [_parse_metric_float(x.get(k)) for x in rows]
                finite_vals = [v for v in parsed if v is not None]
                if not finite_vals:
                    cell_json[k] = {"mean": None, "std": None}
                    csv_row[f"{k}_mean"] = ""
                    csv_row[f"{k}_std"] = ""
                    csv_row[f"{k}_mean_std"] = "N/A"
                else:
                    vals = np.array(finite_vals, dtype=np.float64)
                    m_val = float(np.mean(vals))
                    s_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    cell_json[k] = {"mean": m_val, "std": s_val}
                    csv_row[f"{k}_mean"] = round(m_val, 4)
                    csv_row[f"{k}_std"] = round(s_val, 4)
                    csv_row[f"{k}_mean_std"] = f"{m_val:.2f} ± {s_val:.2f}"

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
                deg_merge_pct = (
                    (cell_json["steps_to_full_merge"]["mean"] - base_ideal["steps_to_full_merge"])
                    / max(base_ideal["steps_to_full_merge"], 1e-9)
                    * 100.0
                )
                paired_dist, paired_steps, paired_merge = [], [], []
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
                        paired_merge.append(
                            (float(x["steps_to_full_merge"]) - id_row["steps_to_full_merge"])
                            / max(id_row["steps_to_full_merge"], 1e-9)
                            * 100.0
                        )
                deg_dist_std = float(np.std(paired_dist, ddof=1)) if len(paired_dist) > 1 else 0.0
                deg_steps_std = float(np.std(paired_steps, ddof=1)) if len(paired_steps) > 1 else 0.0
                deg_merge_std = float(np.std(paired_merge, ddof=1)) if len(paired_merge) > 1 else 0.0
            else:
                deg_dist_pct = 0.0
                deg_steps_pct = 0.0
                deg_merge_pct = 0.0
                deg_dist_std = 0.0
                deg_steps_std = 0.0
                deg_merge_std = 0.0

            cell_json["degradation_rate_max_dist_pct"] = {"mean": float(deg_dist_pct), "std": float(deg_dist_std)}
            cell_json["degradation_rate_steps95_pct"] = {"mean": float(deg_steps_pct), "std": float(deg_steps_std)}
            cell_json["degradation_rate_full_merge_pct"] = {"mean": float(deg_merge_pct), "std": float(deg_merge_std)}
            csv_row["degradation_rate_max_dist_pct"] = round(float(deg_dist_pct), 2)
            csv_row["degradation_rate_max_dist_std"] = round(float(deg_dist_std), 2)
            csv_row["degradation_rate_steps95_pct"] = round(float(deg_steps_pct), 2)
            csv_row["degradation_rate_steps95_std"] = round(float(deg_steps_std), 2)
            csv_row["degradation_rate_full_merge_pct"] = round(float(deg_merge_pct), 2)
            csv_row["degradation_rate_full_merge_std"] = round(float(deg_merge_std), 2)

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

    # Strip heavy numpy arrays from IPC scenario copies (workers resolve cached ProcTHOR pools locally)
    worker_scenarios = [
        {k: v for k, v in sc.items() if k != "building"}
        for sc in scenarios
    ]

    showcase_reg = "range_12m_drop50" if "range_12m_drop50" in regimes else regimes[0]
    large_candidates = [s for s in scenarios if int(s.get("map_h", 500)) > 550]
    showcase_seed_ids = (
        [int(s["seed_idx"]) for s in large_candidates]
        if large_candidates
        else [int(scenarios[0]["seed_idx"])]
    )
    showcase_targets = [(showcase_reg, sid) for sid in showcase_seed_ids]
    showcase_target = showcase_targets[0]

    # Resolve Fast-Slow v2 checkpoint
    fs_ckpt = args.checkpoint
    if not os.path.isfile(fs_ckpt):
        for alt in (
            os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"),
            os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint.pth"),
        ):
            if os.path.isfile(alt):
                fs_ckpt = alt
                break
        else:
            raise FileNotFoundError(f"Fast-Slow v2 checkpoint not found: {fs_ckpt}")
    if not os.path.isfile(args.ir2_checkpoint):
        raise FileNotFoundError(f"IR2 checkpoint not found: {args.ir2_checkpoint}")

    llm_configs = set(LLM_ABLATION_SPECS.keys())
    needs_llm = any(c in llm_configs for c in configs)
    pool_limit = 64 if int(args.seeds) <= 12 else max(180, int(args.seeds) * 5)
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
        print(
            f"  Seed {sc['seed_idx']}: {sc['map_pool']}/{sc['map_name']} "
            f"({sc['map_h']}x{sc['map_w']}, {sc['num_rooms']}r, dir={sc['mission_directive']}, "
            f"n_agent={sc['n_agent']}, max_steps={sc['max_steps']})",
            flush=True,
        )

    episodes_csv_path = os.path.join(args.output_dir, "eval_episodes.csv")
    all_episode_rows: List[Dict[str, Any]] = []
    showcase_pool: Dict[Tuple[str, int], Dict[str, Any]] = {}

    existing_keys = set()
    key_to_row_idx: Dict[Tuple[str, str, int], int] = {}
    if args.resume and os.path.isfile(episodes_csv_path):
        with open(episodes_csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                k_row = (str(r["config"]), str(r["regime"]), int(r["seed_idx"]))
                key_to_row_idx[k_row] = len(all_episode_rows)
                all_episode_rows.append(r)
                existing_keys.add(k_row)
        print(f"[eval_comm_stress] Resuming with {len(all_episode_rows)} existing episodes.", flush=True)

    t0_all = time.perf_counter()
    ctx = mp.get_context("spawn")

    write_header = not (args.resume and os.path.isfile(episodes_csv_path))
    csv_mode = "a" if (args.resume and os.path.isfile(episodes_csv_path)) else "w"
    replaced_existing = False

    with open(episodes_csv_path, csv_mode, newline="", encoding="utf-8") as ep_f:
        writer = csv.DictWriter(ep_f, fieldnames=EPISODE_CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
            ep_f.flush()

        for cfg in configs:
            tasks = []
            showcase_target_set = set(showcase_targets)
            for reg in regimes:
                for sc in worker_scenarios:
                    key = (cfg, reg, int(sc["seed_idx"]))
                    is_sc = ((reg, int(sc["seed_idx"])) in showcase_target_set and cfg in ("IR2", "Ours"))
                    if key in existing_keys and not (is_sc and getattr(args, "refresh_showcase", False)):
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
                "done_thresh": float(args.done_thresh),
                "pool_limit": int(pool_limit),
                "showcase_targets": showcase_targets,
            }

            t_cfg0 = time.perf_counter()
            print(f"\n[Config: {cfg}] Launching {len(tasks)} episodes across {n_workers} workers...", flush=True)
            cfg_rows: List[Dict[str, Any]] = []

            def _record_item(item: Dict[str, Any]) -> None:
                nonlocal replaced_existing
                row = item["row"]
                key = (str(row["config"]), str(row["regime"]), int(row["seed_idx"]))
                if key in key_to_row_idx:
                    all_episode_rows[key_to_row_idx[key]] = row
                    replaced_existing = True
                else:
                    key_to_row_idx[key] = len(all_episode_rows)
                    all_episode_rows.append(row)
                    existing_keys.add(key)
                    writer.writerow(row)
                cfg_rows.append(row)
                if "showcase" in item:
                    sc_sid = int(item["showcase"]["scenario"]["seed_idx"])
                    showcase_pool[(cfg, sc_sid)] = item["showcase"]

            if n_workers == 1:
                batch_outs = [_run_fs_config_worker(batches[0], worker_cfg)]
                for items in batch_outs:
                    for item in items:
                        _record_item(item)
                    ep_f.flush()
            else:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                    futs = [ex.submit(_run_fs_config_worker, b, worker_cfg) for b in batches if b]
                    for fut in as_completed(futs):
                        items = fut.result()
                        for item in items:
                            _record_item(item)
                        ep_f.flush()

            cfg_wall = time.perf_counter() - t_cfg0
            mean_host_exp = float(np.mean([float(r["host_explored_rate"]) for r in cfg_rows]))
            mean_min_ind = float(np.mean([float(r["min_ind_explored_rate"]) for r in cfg_rows]))
            mean_union = float(np.mean([float(r["team_union_explored_rate"]) for r in cfg_rows]))
            mean_dist = float(np.mean([float(r["max_travel_dist"]) for r in cfg_rows]))
            mean_steps = float(np.mean([float(r["steps"]) for r in cfg_rows]))
            mean_ovl = float(np.mean([float(r["overlap_ratio"]) for r in cfg_rows]))
            h99_sum = sum(1 for r in cfg_rows if (_parse_metric_float(r.get("host_99_success")) or 0.0) >= 0.5)
            prem_sum = sum(1 for r in cfg_rows if (_parse_metric_float(r.get("premature_closure")) or 0.0) >= 0.5)
            fb_sum = sum(int(r.get("llm_fallback_calls", 0)) for r in cfg_rows)
            cls_sum = sum(int(r.get("closure_rdv_events", 0)) for r in cfg_rows)
            print(
                f"[Config: {cfg}] Done in {cfg_wall:.1f}s | "
                f"host_exp={mean_host_exp:.3f} host99={h99_sum}/{len(cfg_rows)} prem={prem_sum} "
                f"min_ind={mean_min_ind:.3f} union={mean_union:.3f} max_dist={mean_dist:.1f} "
                f"steps={mean_steps:.1f} overlap={mean_ovl:.3f} closure={cls_sum} fallbacks={fb_sum}",
                flush=True,
            )

    if replaced_existing:
        with open(episodes_csv_path, "w", newline="", encoding="utf-8") as rw_f:
            rw_writer = csv.DictWriter(rw_f, fieldnames=EPISODE_CSV_FIELDS, extrasaction="ignore")
            rw_writer.writeheader()
            rw_writer.writerows(all_episode_rows)

    selected_sc_sid = showcase_seed_ids[0]
    found_rdv_succ = False
    for cand_sid in showcase_seed_ids:
        ours_cand = showcase_pool.get(("Ours", cand_sid))
        ir2_cand = showcase_pool.get(("IR2", cand_sid))
        if ours_cand is not None and (ir2_cand is not None or "IR2" not in configs):
            m_cand = ours_cand.get("metrics", {})
            rdv_tot = int(m_cand.get("rdv_switch_events", 0)) + int(m_cand.get("closure_rdv_events", 0))
            if bool(m_cand.get("success", False)) and rdv_tot > 0:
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
                if (
                    old_j.get("regime") == showcase_target[0]
                    and int(old_j.get("seed_idx", -1)) == int(showcase_target[1])
                    and isinstance(old_j.get("configs"), dict)
                ):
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
            if "room_type_grid" in sdata:
                npz_payload[f"{prefix}_room_type"] = sdata["room_type_grid"]
            if "hazard_grid" in sdata:
                npz_payload[f"{prefix}_hazard_grid"] = sdata["hazard_grid"]
            json_payload["configs"][cname] = {
                "map_name": sdata["scenario"]["map_name"],
                "map_pool": sdata["scenario"]["map_pool"],
                "map_path": sdata["scenario"]["map_path"],
                "mission_directive": sdata["scenario"].get("mission_directive", "NONE"),
                "team_roles": list(sdata["scenario"].get("team_roles", [])),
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
            json.dump(_sanitize_json_obj(json_payload), jf, indent=2, allow_nan=False)
        print(f"[eval_comm_stress] Saved Fig 4 showcase -> {sc_json_path} & {sc_npz_path}", flush=True)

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
        done_thresh=float(args.done_thresh),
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
        json.dump(_sanitize_json_obj(summary_json), sjf, indent=2, allow_nan=False)

    total_wall = time.perf_counter() - t0_all
    print(f"\n[eval_comm_stress] COMPLETE in {total_wall:.1f}s -> {summary_csv_path} & {summary_json_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ProcTHOR Communication Stress Evaluation & Ablations.")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=4200)
    parser.add_argument("--done-thresh", type=float, default=0.99, help="Strict per-robot merged coverage threshold.")
    parser.add_argument("--configs", nargs="+", default=list(ALL_CONFIGS))
    parser.add_argument("--regimes", nargs="+", default=list(ALL_REGIMES))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key-env", type=str, default="DEEPSEEK_API_KEY")
    parser.add_argument("--no-guided-json", action="store_true", help="Use OpenAI/DeepSeek json_object response_format.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"),
    )
    parser.add_argument(
        "--ir2-checkpoint",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "model", "stage2", "checkpoint.pth"),
    )
    parser.add_argument("--workers-fast", type=int, default=16)
    parser.add_argument("--workers-llm", type=int, default=12)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions stochastically instead of greedy argmax.")
    parser.add_argument("--skip-llm-healthcheck", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--refresh-showcase",
        action="store_true",
        help="Re-run showcase episodes under --resume and replace their CSV rows atomically.",
    )
    args = parser.parse_args()
    args.greedy = not args.stochastic
    run_benchmark(args)


if __name__ == "__main__":
    main()
