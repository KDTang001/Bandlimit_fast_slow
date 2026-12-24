"""Round-2 Equal-Time-Budget Counterfactual Closure Validation Runner.

Implements:
  - Controlled Replay Mode (exact RNG + prompt-hash matched LLM replay + live
    temperature=0.0 fallback on strategy divergence) AND Real Async Mode
  - Strictly isolated snapshot & restore (Global RNGs + env + graph caches +
    topo + reflection + pending pre-T_c LLM requests)
  - Full A -> A replay consistency test
  - Paired counterfactuals at equal extra budget K = 20:
      A_Original, B_Delay20, C_MaxUtil20, D_Sync20
  - Zero-tolerance free-pixel conservation tracking
  - Multi-stage orchestration: smoke, primary, repeated, heldout, full

Strictly non-invasive: never alters formal env/planner/config/model files or
existing results_v2 / results_closure_diagnosis artifacts.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
import math
import multiprocessing as mp
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

torch.set_num_threads(1)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import FSConfig  # noqa: E402
from env.fs_env import FastSlowEnv  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner, SlowPlanResult  # noqa: E402
from planner.mock_slow_planner import HeuristicSlowPlanner, SlowPlan  # noqa: E402
from planner.reflection_manager import ReflectionManager  # noqa: E402
from scripts.closure_diag_utils import measure_robot_snapshot  # noqa: E402
from scripts.closure_validation_utils import (  # noqa: E402
    PixelDecompositionTracker,
    PtTuple,
    audit_gt_and_frontier_correspondence,
    capture_global_rng_states,
    classify_coverage_gap,
    compute_comm_bits_breakdown,
    evaluate_r4d_rule,
    extract_official_outcome,
    parse_split_and_house_from_building,
    pt_tuple,
    restore_global_rng_states,
    score_maxutil_candidates,
    score_sync_candidates,
)
from scripts.diagnose_closure_mechanism import (  # noqa: E402
    DEFAULT_COHORT_SPECS,
    _apply_pending_closures,
    _fast_clone_graph,
    _fast_clone_nodes_list,
    choose_actions,
    load_cohort_and_scenarios,
)
from train_and_eval.eval_comm_stress import (  # noqa: E402
    LLM_ABLATION_SPECS,
    _check_vllm_health,
    _load_fs_policy,
    _resolve_procthor_building,
    build_eval_scenarios,
)


# ---------------------------------------------------------------------------
# Constants & CSV Schemas (Section IX)
# ---------------------------------------------------------------------------

EXTRA_BUDGET_K: int = 20
CHECKPOINT_HORIZONS: Tuple[int, ...] = (0, 3, 5, 10, 15, 20)
STRATEGIES: Tuple[str, ...] = ("A_Original", "B_Delay20", "C_MaxUtil20", "D_Sync20")

FOCUS_REPEATED_SPECS: List[Tuple[str, str, int, str]] = [
    ("Ours", "ideal", 29, "focus_csv_prem"),
    ("Ours", "range_25m", 9, "focus_csv_prem"),
    ("Ours", "range_12m_drop50", 25, "focus_csv_prem"),
    ("Ours", "range_8m_blackout30", 25, "focus_csv_prem"),
    ("Ours", "range_25m", 29, "focus_r1_new_prem"),
]

REPLAY_CONSISTENCY_FIELDS: List[str] = [
    "case_id",
    "snapshot_id",
    "cohort_tag",
    "config",
    "regime",
    "seed_idx",
    "seed",
    "map_name",
    "trial_id",
    "replay_mode",
    "triggered_closure",
    "T_c",
    "exact_actions_match",
    "exact_positions_match",
    "exact_beliefs_match",
    "exact_links_drops_match",
    "exact_llm_resolve_match",
    "closure_step_A1",
    "closure_step_A2",
    "stop_step_A1",
    "stop_step_A2",
    "host_exp_A1",
    "host_exp_A2",
    "total_bits_A1",
    "total_bits_A2",
    "max_pos_diff_px",
    "first_mismatch_step",
    "first_mismatch_reason",
    "all_exact_parity",
]

EPISODE_SUMMARY_FIELDS: List[str] = [
    "case_id",
    "snapshot_id",
    "cohort_tag",
    "config",
    "regime",
    "seed_idx",
    "seed",
    "map_name",
    "n_agent",
    "max_steps",
    "trial_id",
    "replay_mode",
    "seen_in_round1",
    "triggered_closure",
    "T_c",
    "T_end",
    "first_host_id",
    "confirmed_host_ids",
    "recall_host_id",
    "csv_host_explored_rate",
    "csv_premature_closure",
    "first_host_explored_rate_Tc",
    "official_host_explored_rate_Tc",
    "team_union_explored_rate_Tc",
    "min_ind_explored_rate_Tc",
    "gap_type_Tc",
    "unexplored_union_gt_free_px_Tc",
    "host_unsynced_gt_free_px_Tc",
    "largest_comp_px_Tc",
    "largest_comp_sim_m2_Tc",
    "largest_comp_procthor_m2_Tc",
    "largest_comp_geom_cat_Tc",
    "largest_comp_truth_cat_Tc",
    "sim_px_per_m",
    "procthor_px_per_m",
    "raw_frontier_count_Tc",
    "valid_frontier_count_Tc",
    "all_cached_u_gt0_Tc",
    "gg_cached_u_gt0_Tc",
    "all_cached_u_max_Tc",
    "all_cached_u_sum_Tc",
    "reachable_positive_nodes_Tc",
    "reachable_dedup_frontiers_Tc",
    "rej_exterior_hull_clusters_Tc",
    "rej_small_int_pocket_clusters_Tc",
    "rej_wall_clearance_clusters_Tc",
    "r4d_triggered",
    "unsynced_peers_count_Tc",
    "last_sync_lag_Tc",
    "baseline_termination_reason",
    "baseline_success",
    "baseline_premature_closure",
    "baseline_host_exp",
    "baseline_union_exp",
    "baseline_llm_calls",
    "baseline_llm_success",
    "baseline_llm_fallback",
    "wall_time",
]

BRANCH_RESULTS_FIELDS: List[str] = [
    "case_id",
    "snapshot_id",
    "cohort_tag",
    "config",
    "regime",
    "seed",
    "seed_idx",
    "trial_id",
    "map_name",
    "seen_in_round1",
    "n_agent",
    "max_steps",
    "strategy",
    "replay_mode",
    "T_c",
    "T_end",
    "steps_to_host_closure",
    "executed_budget_steps",
    "budget_truncated",
    "controlled_counterfactual",
    "first_host_id",
    "confirmed_host_ids",
    "recall_host_id",
    "suppressed_hosts_list",
    "suppressed_host_events",
    "second_heavy_would_trigger_during_budget",
    "success",
    "decentralized_done",
    "premature_closure",
    "host_99_success",
    "reached_99_host",
    "reached_99_first_host",
    "reached_99_union",
    "timeout",
    "termination_reason",
    "recovered_official_success",
    "successful_baseline_regressed",
    "gap_type_Tc",
    "r4d_triggered",
    "first_host_explored_rate",
    "official_host_explored_rate",
    "team_union_explored_rate",
    "min_ind_explored_rate",
    "host_exp_at_Tc",
    "union_exp_at_Tc",
    "host_delta_pp",
    "union_delta_pp",
    "host_total_new_px",
    "host_scan_new_px",
    "host_sync_new_px",
    "host_genuine_team_new_px",
    "host_rescan_team_known_px",
    "teammate_genuine_team_new_px",
    "sync_preexisting_team_px",
    "sync_after_Tc_team_px",
    "team_union_new_px",
    "overlap_new_px",
    "conservation_verified",
    "raw_frontier_count_Tc",
    "valid_frontier_count_Tc",
    "all_cached_u_gt0_Tc",
    "gg_cached_u_gt0_Tc",
    "all_cached_u_max_Tc",
    "all_cached_u_sum_Tc",
    "reachable_positive_nodes_Tc",
    "reachable_deduplicated_frontiers_Tc",
    "rej_exterior_hull_clusters_Tc",
    "rej_small_int_pocket_clusters_Tc",
    "rej_wall_clearance_clusters_Tc",
    "valid_frontiers_reappeared",
    "high_bw_sync_pair_steps",
    "host_high_bw_sync_events",
    "time_to_first_sync",
    "last_sync_lag_Tc",
    "unsynced_peers_count_Tc",
    "reconnect_events",
    "total_bits",
    "narrowband_bits",
    "high_bandwidth_bits",
    "extra_comm_kb",
    "delta_comm_bits_vs_A",
    "delta_comm_kb_vs_A",
    "extra_steps_from_Tc",
    "steps_after_budget_release",
    "delta_steps_vs_A",
    "host_dist_total",
    "team_dist_total",
    "delta_host_dist_vs_A",
    "delta_team_dist_vs_A",
    "recall_propagation_steps",
    "llm_calls",
    "llm_success_calls",
    "llm_fallback_calls",
    "llm_cache_hits",
    "llm_cache_misses",
    "delta_llm_calls_vs_A",
    "init_target_x",
    "init_target_y",
    "init_target_d_geo",
    "init_target_u_cached",
    "target_switches",
    "target_arrivals",
    "arrived_self_scan_px",
    "arrived_sync_px",
    "no_candidate_fallback",
    "sync_init_peer",
    "sync_init_staleness",
    "sync_init_score",
    "sync_established_high_bw",
    "sync_switches",
    "sync_fallback_reason",
    "per_robot_final_rates",
    "wall_time",
]

STEP_MEAS_FIELDS: List[str] = [
    "case_id",
    "snapshot_id",
    "cohort_tag",
    "config",
    "regime",
    "seed_idx",
    "trial_id",
    "map_name",
    "strategy",
    "replay_mode",
    "horizon_k",
    "phase",
    "step_now",
    "extra_steps_from_Tc",
    "first_host_explored_rate",
    "official_host_explored_rate",
    "team_union_explored_rate",
    "min_ind_explored_rate",
    "host_delta_pp",
    "union_delta_pp",
    "host_total_new_px",
    "host_scan_new_px",
    "host_sync_new_px",
    "host_genuine_team_new_px",
    "host_rescan_team_known_px",
    "teammate_genuine_team_new_px",
    "sync_preexisting_team_px",
    "sync_after_Tc_team_px",
    "team_union_new_px",
    "overlap_new_px",
    "host_extra_dist",
    "team_extra_dist",
    "extra_comm_bits",
    "extra_narrowband_bits",
    "extra_high_bw_bits",
    "host_high_bw_sync_events",
    "valid_frontiers_now",
    "valid_frontiers_reappeared",
]


# ---------------------------------------------------------------------------
# Controlled & Async LLM Slow Planner Proxy (Zero Modifications to planner/)
# ---------------------------------------------------------------------------


def _hash_messages(messages: Sequence[Dict[str, Any]]) -> str:
    payload = json.dumps(list(messages), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clone_raw_plan_result(res: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(res)
    rp = out.get("raw_plan")
    if rp is not None and hasattr(rp, "model_copy"):
        out["raw_plan"] = rp.model_copy(deep=True)
    else:
        out["raw_plan"] = copy.deepcopy(rp)
    return out


class ValidationLLMProxy:
    """Non-invasive duck-typed proxy around LLMSlowPlanner for Controlled Replay & Real Async.

    - In `replay_mode='controlled'`:
      * Keys completed HTTP responses by `(robot_id, prompt_sha256)`.
      * Matched prompts replay exact cached raw JSON + poll delay (`target_polls`) with zero vLLM calls.
      * Diverged prompts after branch split NEVER reuse unmatched responses; they call base_llm live
        (stored only in branch-local cache with deterministic `target_polls=1`).
    - In `replay_mode='async'`:
      * Executes genuine non-blocking async vLLM HTTP requests without post-T_c response caching.
    """

    def __init__(
        self,
        base_llm: LLMSlowPlanner,
        replay_mode: str = "controlled",
        shared_trace_cache: Optional[Dict[Tuple[int, str], Dict[str, Any]]] = None,
        record_to_shared_cache: bool = False,
        force_sync_miss: bool = True,
    ) -> None:
        self.base_llm = base_llm
        self.replay_mode = str(replay_mode)
        self.shared_trace_cache: Dict[Tuple[int, str], Dict[str, Any]] = (
            shared_trace_cache if shared_trace_cache is not None else {}
        )
        self.branch_local_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self.record_to_shared_cache = bool(record_to_shared_cache)
        self.force_sync_miss = bool(force_sync_miss)

        # Forward policy flags expected by FastSlowEnv
        self.allow_rendezvous = bool(base_llm.allow_rendezvous)
        self.allow_closure_rdv = bool(base_llm.allow_closure_rdv)
        self.use_forecast_mode_mod = bool(base_llm.use_forecast_mode_mod)
        self.enable_tom_packet = bool(base_llm.enable_tom_packet)

        self._lock = threading.Lock()
        self._next_request_id: int = 0
        self._inflight: Dict[int, Dict[str, Any]] = {}
        self._retired_futures: List[Any] = []
        self._runtime_states: Dict[int, Any] = {}
        self.step_getter: Callable[[], int] = lambda: 0

        self.llm_success_calls: int = 0
        self.llm_fallback_calls: int = 0
        self.prompt_tokens_list: List[int] = []
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.resolve_log: List[Tuple[int, int, str, str, str]] = []

    def bind_step_getter(self, fn: Callable[[], int]) -> None:
        self.step_getter = fn

    def reset(self) -> None:
        with self._lock:
            self._inflight.clear()
            self._retired_futures.clear()
            self._runtime_states.clear()
        self.branch_local_cache.clear()
        self.llm_success_calls = 0
        self.llm_fallback_calls = 0
        self.prompt_tokens_list.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.resolve_log.clear()
        self.base_llm.reset()

    def build_messages(self, **kwargs: Any) -> List[Dict[str, str]]:
        return self.base_llm.build_messages(**kwargs)

    def _call_base_sync(
        self,
        messages: Sequence[Dict[str, Any]],
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        fut = self.base_llm._loop_thread.submit(
            self.base_llm._async_call_vllm(
                messages=list(messages),
                self_state=dict(self_state),
                community_graph=community_graph,
                teammate_beliefs=list(teammate_beliefs),
            )
        )
        return _clone_raw_plan_result(fut.result(timeout=float(self.base_llm.timeout_sec) + 5.0))

    def freeze_inflight_at_Tc(self) -> None:
        """Resolve any live pending HTTP futures cleanly right at T_c so snapshots hold zero Futures."""
        with self._lock:
            items = list(self._inflight.items())
        for rid, entry in items:
            if entry["mode"] == "live" and entry.get("future") is not None:
                res = _clone_raw_plan_result(
                    entry["future"].result(timeout=float(self.base_llm.timeout_sec) + 5.0)
                )
                ready_polls = max(1, int(entry["polls_seen"]) + 1)
                cached_rec = {"res": res, "target_polls": ready_polls}
                key = (int(rid), entry["pkey"])
                if self.record_to_shared_cache:
                    self.shared_trace_cache[key] = {
                        "res": _clone_raw_plan_result(res),
                        "target_polls": ready_polls,
                    }
                self.branch_local_cache[key] = cached_rec
                entry["mode"] = "replay"
                entry["cached_res"] = _clone_raw_plan_result(res)
                entry["target_polls"] = ready_polls
                entry["future"] = None

    def snapshot_state(self) -> Dict[str, Any]:
        """Serialize proxy runtime state cleanly without sharing Futures or mutable dicts."""
        self.freeze_inflight_at_Tc()
        with self._lock:
            inflight_snap = {}
            for rid, entry in self._inflight.items():
                e_copy = {k: copy.deepcopy(v) for k, v in entry.items() if k != "future"}
                e_copy["future"] = None
                inflight_snap[int(rid)] = e_copy
            return {
                "runtime_states": copy.deepcopy(self._runtime_states),
                "inflight": inflight_snap,
                "next_request_id": int(self._next_request_id),
                "llm_success_calls": int(self.llm_success_calls),
                "llm_fallback_calls": int(self.llm_fallback_calls),
                "prompt_tokens_list": list(self.prompt_tokens_list),
            }

    def restore_state(self, state: Dict[str, Any]) -> None:
        self.base_llm.reset()
        with self._lock:
            self._runtime_states = copy.deepcopy(state["runtime_states"])
            self._inflight = copy.deepcopy(state["inflight"])
            self._retired_futures.clear()
            self._next_request_id = int(state["next_request_id"])
        self.branch_local_cache.clear()
        self.llm_success_calls = int(state["llm_success_calls"])
        self.llm_fallback_calls = int(state["llm_fallback_calls"])
        self.prompt_tokens_list = list(state["prompt_tokens_list"])
        self.cache_hits = 0
        self.cache_misses = 0
        self.resolve_log = []

    def submit_plan_request(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
        reflection_memories: Optional[Sequence[str]] = None,
        global_graph: Any = None,
    ) -> int:
        robot_id = int(self_state.get("robot_id", 0))
        mates = list(teammate_beliefs or [])
        messages = self.base_llm.build_messages(
            self_state=self_state,
            community_graph=community_graph,
            teammate_beliefs=mates,
            reflection_memories=reflection_memories,
        )
        pkey = _hash_messages(messages)
        key = (robot_id, pkey)

        with self._lock:
            self._next_request_id += 1
            req_id = self._next_request_id

            cached_entry = None
            source_tag = "live"
            if self.replay_mode == "controlled":
                if key in self.shared_trace_cache:
                    cached_entry = self.shared_trace_cache[key]
                    self.cache_hits += 1
                    source_tag = "shared_cache"
                elif key in self.branch_local_cache:
                    cached_entry = self.branch_local_cache[key]
                    self.cache_hits += 1
                    source_tag = "local_cache"

            if cached_entry is not None:
                entry = {
                    "request_id": req_id,
                    "mode": "replay",
                    "future": None,
                    "cached_res": _clone_raw_plan_result(cached_entry["res"]),
                    "target_polls": int(cached_entry["target_polls"]),
                    "polls_seen": 0,
                    "pkey": pkey,
                    "source": source_tag,
                    "self_state": dict(self_state),
                    "community_graph": community_graph,
                    "teammate_beliefs": mates,
                    "reflection_memories": list(reflection_memories or []),
                    "global_graph": global_graph,
                }
            elif self.replay_mode == "controlled" and self.force_sync_miss:
                # Diverged prompt or initial pass: execute real deterministic vLLM call (temp=0.0)
                self.cache_misses += 1
                res = self._call_base_sync(messages, self_state, community_graph, mates)
                rec = {"res": _clone_raw_plan_result(res), "target_polls": 1}
                if self.record_to_shared_cache:
                    self.shared_trace_cache[key] = {
                        "res": _clone_raw_plan_result(res),
                        "target_polls": 1,
                    }
                else:
                    self.branch_local_cache[key] = rec
                entry = {
                    "request_id": req_id,
                    "mode": "replay",
                    "future": None,
                    "cached_res": _clone_raw_plan_result(res),
                    "target_polls": 1,
                    "polls_seen": 0,
                    "pkey": pkey,
                    "source": "sync_live_miss",
                    "self_state": dict(self_state),
                    "community_graph": community_graph,
                    "teammate_beliefs": mates,
                    "reflection_memories": list(reflection_memories or []),
                    "global_graph": global_graph,
                }
            else:
                self.cache_misses += 1
                fut = self.base_llm._loop_thread.submit(
                    self.base_llm._async_call_vllm(
                        messages=messages,
                        self_state=dict(self_state),
                        community_graph=community_graph,
                        teammate_beliefs=mates,
                    )
                )
                entry = {
                    "request_id": req_id,
                    "mode": "live",
                    "future": fut,
                    "cached_res": None,
                    "target_polls": -1,
                    "polls_seen": 0,
                    "pkey": pkey,
                    "source": "async_live",
                    "self_state": dict(self_state),
                    "community_graph": community_graph,
                    "teammate_beliefs": mates,
                    "reflection_memories": list(reflection_memories or []),
                    "global_graph": global_graph,
                }

            prev = self._inflight.get(robot_id)
            if prev is not None and prev.get("future") is not None:
                self._retired_futures.append(prev["future"])
            self._inflight[robot_id] = entry
            return req_id

    def is_request_pending(self, robot_id: int = 0) -> bool:
        with self._lock:
            entry = self._inflight.get(int(robot_id))
            if entry is None:
                return False
            if entry["mode"] == "replay":
                return int(entry["polls_seen"]) < int(entry["target_polls"])
            return not entry["future"].done()

    def poll_completed_plan(
        self,
        robot_id: int = 0,
        current_community_graph: Any = None,
        current_global_graph: Any = None,
        current_own_pos: Optional[Tuple[float, float]] = None,
        current_teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[SlowPlanResult]:
        rid = int(robot_id)
        with self._lock:
            entry = self._inflight.get(rid)
            if entry is None:
                return None
            entry["polls_seen"] = int(entry["polls_seen"]) + 1
            if entry["mode"] == "replay":
                if int(entry["polls_seen"]) < int(entry["target_polls"]):
                    return None
                self._inflight.pop(rid, None)
                res_dict = _clone_raw_plan_result(entry["cached_res"])
            else:
                fut = entry["future"]
                if not fut.done():
                    return None
                self._inflight.pop(rid, None)
                res_dict = _clone_raw_plan_result(fut.result())
                if self.record_to_shared_cache:
                    key = (rid, entry["pkey"])
                    if key not in self.shared_trace_cache:
                        self.shared_trace_cache[key] = {
                            "res": _clone_raw_plan_result(res_dict),
                            "target_polls": int(entry["polls_seen"]),
                        }

        # Reuse base_llm.poll_completed_plan post-processing cleanly via completed Future injection
        f_done: Future = Future()
        f_done.set_result(res_dict)
        base_entry = {
            "request_id": entry["request_id"],
            "future": f_done,
            "self_state": entry["self_state"],
            "community_graph": entry["community_graph"],
            "teammate_beliefs": entry["teammate_beliefs"],
            "reflection_memories": entry["reflection_memories"],
            "global_graph": entry["global_graph"],
        }
        with self.base_llm._lock:
            self.base_llm._runtime_states = self._runtime_states
            self.base_llm._inflight[rid] = base_entry
        prev_succ = self.base_llm.llm_success_calls
        prev_fb = self.base_llm.llm_fallback_calls
        prev_tok_len = len(self.base_llm.prompt_tokens_list)
        out = self.base_llm.poll_completed_plan(
            robot_id=rid,
            current_community_graph=current_community_graph,
            current_global_graph=current_global_graph,
            current_own_pos=current_own_pos,
            current_teammate_beliefs=current_teammate_beliefs,
        )
        self.llm_success_calls += max(0, self.base_llm.llm_success_calls - prev_succ)
        self.llm_fallback_calls += max(0, self.base_llm.llm_fallback_calls - prev_fb)
        if len(self.base_llm.prompt_tokens_list) > prev_tok_len:
            self.prompt_tokens_list.extend(self.base_llm.prompt_tokens_list[prev_tok_len:])
        if out is not None:
            self.resolve_log.append(
                (
                    int(self.step_getter()),
                    rid,
                    str(out.mode),
                    str(out.ordered_target_cids),
                    str(entry["pkey"][:12]),
                )
            )
        return out

    def drain_inflight_outcomes(self) -> None:
        with self._lock:
            futs = [e["future"] for e in self._inflight.values() if e.get("future") is not None]
            futs.extend(self._retired_futures)
            self._inflight.clear()
            self._retired_futures.clear()
        for f in futs:
            try:
                res = f.result(timeout=float(self.base_llm.timeout_sec) + 2.0)
                if res.get("used_fallback", False):
                    self.llm_fallback_calls += 1
                else:
                    self.llm_success_calls += 1
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Strict Environment + RNG Snapshot & Restore
# ---------------------------------------------------------------------------


_IMMUTABLE_ENV_ATTRS: Tuple[str, ...] = (
    "building",
    "ground_truth",
    "_gt_room_grid",
    "_gt_shield_grid",
    "_gt_hazard_grid",
    "_rf_attenuation_grid",
    "start_xy",
    "_gt_hazard_counts",
)


def capture_full_snapshot(env: FastSlowEnv, include_comm_log: bool = True, copy_nodes_list: bool = True) -> Dict[str, Any]:
    """Deep-copy mutable FastSlowEnv + graph caches + RNG states without sharing mutable containers."""
    rng_state = capture_global_rng_states()
    saved_sp = env.slow_planner
    is_proxy = isinstance(saved_sp, ValidationLLMProxy)
    proxy_state = None
    if is_proxy:
        proxy_state = saved_sp.snapshot_state()
        env.slow_planner = None

    saved_last_obs = env._last_prepared_obs
    env._last_prepared_obs = None

    saved_imm: Dict[str, Any] = {}
    for attr in _IMMUTABLE_ENV_ATTRS:
        if hasattr(env, attr):
            saved_imm[attr] = getattr(env, attr)
            setattr(env, attr, None)

    saved_gg: List[Dict[str, Any]] = []
    for gg in env.graph_generators:
        saved_gg.append(
            {
                "uni": gg.uniform_points,
                "lf": set(gg._los_free_cache) if gg._los_free_cache is not None else set(),
                "lw": set(gg._los_wall_cache) if gg._los_wall_cache is not None else set(),
                "g": gg.graph,
                "gg": gg.global_graph,
                "nl": gg.nodes_list,
            }
        )
        gg.uniform_points = None
        gg.graph = None
        gg.global_graph = None
        gg.nodes_list = None
        gg._los_free_cache = None
        gg._los_wall_cache = None

    saved_step_log = None
    if not include_comm_log and hasattr(env.comm_channel, "step_bits_log"):
        saved_step_log = env.comm_channel.step_bits_log
        env.comm_channel.step_bits_log = []

    try:
        env_clone = copy.deepcopy(env)
    finally:
        env.slow_planner = saved_sp
        env._last_prepared_obs = saved_last_obs
        for attr, val in saved_imm.items():
            setattr(env, attr, val)
            setattr(env_clone, attr, val)
        for idx, gg in enumerate(env.graph_generators):
            sv = saved_gg[idx]
            gg.uniform_points = sv["uni"]
            gg._los_free_cache = set(sv["lf"])
            gg._los_wall_cache = set(sv["lw"])
            gg.graph = sv["g"]
            gg.global_graph = sv["gg"]
            gg.nodes_list = sv["nl"]

            cgg = env_clone.graph_generators[idx]
            cgg.uniform_points = sv["uni"]
            cgg.graph = _fast_clone_graph(sv["g"])
            cgg.global_graph = _fast_clone_graph(sv["gg"])
            cgg.nodes_list = _fast_clone_nodes_list(sv["nl"]) if copy_nodes_list else []
            cgg._los_free_cache = set(sv["lf"]) if include_comm_log else set()
            cgg._los_wall_cache = set(sv["lw"]) if include_comm_log else set()
        if saved_step_log is not None:
            env.comm_channel.step_bits_log = saved_step_log

    return {
        "env_clone": env_clone,
        "is_proxy": is_proxy,
        "proxy_state": proxy_state,
        "rng_state": rng_state,
        "direct_submit_step": copy.deepcopy(getattr(env, "_direct_submit_step", {})),
        "pending_direct_force": copy.deepcopy(getattr(env, "_pending_direct_force", {})),
    }


def restore_full_snapshot(
    snap: Dict[str, Any],
    proxy: Optional[ValidationLLMProxy] = None,
    attach_proxy: bool = True,
) -> FastSlowEnv:
    """Restore an isolated FastSlowEnv + RNG states + proxy state cleanly from snap."""
    src_env: FastSlowEnv = snap["env_clone"]
    saved_imm: Dict[str, Any] = {}
    for attr in _IMMUTABLE_ENV_ATTRS:
        if hasattr(src_env, attr):
            saved_imm[attr] = getattr(src_env, attr)
            setattr(src_env, attr, None)
    saved_gg: List[Dict[str, Any]] = []
    for gg in src_env.graph_generators:
        saved_gg.append(
            {
                "uni": gg.uniform_points,
                "lf": gg._los_free_cache,
                "lw": gg._los_wall_cache,
                "g": gg.graph,
                "gg": gg.global_graph,
                "nl": gg.nodes_list,
            }
        )
        gg.uniform_points = None
        gg.graph = None
        gg.global_graph = None
        gg.nodes_list = None
        gg._los_free_cache = None
        gg._los_wall_cache = None
    try:
        env_b: FastSlowEnv = copy.deepcopy(src_env)
    finally:
        for attr, val in saved_imm.items():
            setattr(src_env, attr, val)
            setattr(env_b, attr, val)
        for idx, gg in enumerate(src_env.graph_generators):
            sv = saved_gg[idx]
            gg.uniform_points = sv["uni"]
            gg._los_free_cache = sv["lf"]
            gg._los_wall_cache = sv["lw"]
            gg.graph = sv["g"]
            gg.global_graph = sv["gg"]
            gg.nodes_list = sv["nl"]

            bgg = env_b.graph_generators[idx]
            bgg.uniform_points = sv["uni"]
            bgg.graph = _fast_clone_graph(sv["g"])
            bgg.global_graph = _fast_clone_graph(sv["gg"])
            bgg.nodes_list = _fast_clone_nodes_list(sv["nl"]) if sv["nl"] else []
            bgg._los_free_cache = set(sv["lf"]) if sv["lf"] is not None else set()
            bgg._los_wall_cache = set(sv["lw"]) if sv["lw"] is not None else set()

    if snap["is_proxy"] and attach_proxy:
        assert proxy is not None
        proxy.restore_state(snap["proxy_state"])
        proxy.bind_step_getter(lambda e=env_b: int(e.step_count))
        env_b.slow_planner = proxy

    env_b._direct_submit_step = copy.deepcopy(snap["direct_submit_step"])
    env_b._pending_direct_force = copy.deepcopy(snap["pending_direct_force"])
    # Purge any instance-level hook closures inherited from snapshot source
    for _hook_attr in (
        "_update_host_closure_state",
        "_update_communities_and_slow_plans",
        "_scan_and_reveal_local_layers",
        "prepare_step_observations",
        "step",
    ):
        env_b.__dict__.pop(_hook_attr, None)
    for r in range(env_b.n_agent):
        env_b.host_confirmed[r] = False
        env_b.stand_down[r] = False
    env_b.done = bool(int(env_b.step_count) >= int(env_b.max_steps))
    restore_global_rng_states(snap["rng_state"])
    return env_b


# ---------------------------------------------------------------------------
# Strategy Branch Runner (A, B, C, D) + Stepwise Trace
# ---------------------------------------------------------------------------


def _belief_digest(env: FastSlowEnv) -> str:
    h = hashlib.blake2b(digest_size=12)
    for b in env.robot_beliefs:
        h.update(b.tobytes())
    return h.hexdigest()


def run_counterfactual_branch(
    case_meta: Dict[str, Any],
    snapshot_id: str,
    trial_id: int,
    replay_mode: str,
    seen_in_round1: bool,
    snap_Tc: Dict[str, Any],
    diag_Tc_meta: Dict[str, Any],
    gt_audit_Tc: Dict[str, Any],
    proxy: Optional[ValidationLLMProxy],
    policy_net: Any,
    strategy_name: str,
    first_host_id: int,
    T_c: int,
    greedy: bool = True,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """Run one counterfactual branch (A_Original, B_Delay20, C_MaxUtil20, D_Sync20)."""
    t0 = time.perf_counter()
    env_b = restore_full_snapshot(snap_Tc, proxy)
    host_id = int(first_host_id)
    gt_free = env_b.ground_truth == 255

    # Baseline T_c scalar state
    log_idx_Tc = len(getattr(env_b.comm_channel, "step_bits_log", []) or [])
    comm_Tc = compute_comm_bits_breakdown(env_b, 0)
    dist_host_Tc = float(env_b.travel_dists[host_id])
    dist_team_Tc = float(sum(env_b.travel_dists))
    host_exp_Tc = float(diag_Tc_meta["first_host_explored_rate_Tc"])
    union_exp_Tc = float(diag_Tc_meta["team_union_explored_rate_Tc"])
    gap_type_Tc = str(diag_Tc_meta["gap_type_Tc"])
    r4d_flag = bool(diag_Tc_meta["r4d_triggered"])

    # Attach exact pixel conservation tracker BEFORE first prepare_step_observations
    tracker = PixelDecompositionTracker(env_b, host_id, gt_free)
    tracker.attach()

    suppressed_hosts_set: Set[int] = set()
    suppressed_events = 0
    cand_meta = {
        "init_target_x": -1,
        "init_target_y": -1,
        "init_target_d_geo": -1.0,
        "init_target_u_cached": 0.0,
        "target_switches": 0,
        "target_arrivals": 0,
        "arrived_self_scan_px": 0,
        "arrived_sync_px": 0,
        "no_candidate_fallback": False,
        "sync_init_peer": -1,
        "sync_init_staleness": -1.0,
        "sync_init_score": -1.0,
        "sync_switches": 0,
        "sync_fallback_reason": "",
    }
    trajectories: List[List[Tuple[float, float]]] = [
        [(float(env_b.robot_positions[r][0]), float(env_b.robot_positions[r][1]))]
        for r in range(env_b.n_agent)
    ]
    step_trace: List[Dict[str, Any]] = []
    horizon_rows: List[Dict[str, Any]] = []

    def _record_horizon(hk: Any, phase: str) -> None:
        t_pix = tracker.current_totals()
        c_delta = compute_comm_bits_breakdown(env_b, log_idx_Tc)
        denom = float(max(1, int(env_b.total_gt_free)))
        per_r = [
            float(np.count_nonzero((env_b.robot_beliefs[r] == 255) & gt_free)) / denom
            for r in range(env_b.n_agent)
        ]
        first_h = float(per_r[host_id])
        off_h = float(env_b._compute_host_explored_rate())
        union_h = float(np.count_nonzero((env_b._team_union_belief == 255) & gt_free)) / denom
        min_ind = float(min(per_r)) if per_r else 0.0
        horizon_rows.append(
            {
                "case_id": case_meta["case_id"],
                "snapshot_id": snapshot_id,
                "cohort_tag": case_meta["cohort_tag"],
                "config": case_meta["config"],
                "regime": case_meta["regime"],
                "seed_idx": int(case_meta["seed_idx"]),
                "trial_id": int(trial_id),
                "map_name": case_meta["map_name"],
                "strategy": strategy_name,
                "replay_mode": replay_mode,
                "horizon_k": str(hk),
                "phase": phase,
                "step_now": int(env_b.step_count),
                "extra_steps_from_Tc": int(env_b.step_count - T_c),
                "first_host_explored_rate": first_h,
                "official_host_explored_rate": off_h,
                "team_union_explored_rate": union_h,
                "min_ind_explored_rate": min_ind,
                "host_delta_pp": (first_h - host_exp_Tc) * 100.0,
                "union_delta_pp": (union_h - union_exp_Tc) * 100.0,
                "host_total_new_px": t_pix["host_total_new_px"],
                "host_scan_new_px": t_pix["host_scan_new_px"],
                "host_sync_new_px": t_pix["host_sync_new_px"],
                "host_genuine_team_new_px": t_pix["host_genuine_team_new_px"],
                "host_rescan_team_known_px": t_pix["host_rescan_team_known_px"],
                "teammate_genuine_team_new_px": t_pix["teammate_genuine_team_new_px"],
                "sync_preexisting_team_px": t_pix["sync_preexisting_team_px"],
                "sync_after_Tc_team_px": t_pix["sync_after_Tc_team_px"],
                "team_union_new_px": t_pix["team_union_new_px"],
                "overlap_new_px": t_pix["overlap_new_px"],
                "host_extra_dist": float(env_b.travel_dists[host_id]) - dist_host_Tc,
                "team_extra_dist": float(sum(env_b.travel_dists)) - dist_team_Tc,
                "extra_comm_bits": c_delta["total_bits"],
                "extra_narrowband_bits": c_delta["narrowband_bits"],
                "extra_high_bw_bits": c_delta["high_bandwidth_bits"],
                "host_high_bw_sync_events": int(tracker.host_high_bw_sync_events),
                "valid_frontiers_now": int(len(env_b.valid_frontiers[host_id])),
                "valid_frontiers_reappeared": bool(tracker.valid_frontiers_reappeared_ever),
            }
        )

    def _run_step(obs_in: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
        actions = choose_actions(env_b, obs_in, policy_net, greedy=greedy, device="cpu")
        env_b.step(actions)
        for r in range(env_b.n_agent):
            trajectories[r].append(
                (float(env_b.robot_positions[r][0]), float(env_b.robot_positions[r][1]))
            )
        if record_trace:
            cr = getattr(env_b, "last_comm_result", None)
            links_s = json.dumps(cr.link_states) if cr is not None else "[]"
            drops_s = int(cr.step_bits.get("num_dropped_links", 0)) if cr is not None else -1
            step_trace.append(
                {
                    "step": int(env_b.step_count),
                    "actions": list(actions),
                    "positions": [
                        (round(float(p[0]), 4), round(float(p[1]), 4))
                        for p in env_b.robot_positions
                    ],
                    "belief_hash": _belief_digest(env_b),
                    "links_and_drops": f"{links_s}|d={drops_s}",
                }
            )
        if not env_b.done:
            return env_b.prepare_step_observations(policy_net=policy_net, device="cpu")
        return None

    _record_horizon(0, "Tc_baseline")

    executed_budget_steps = 0
    if strategy_name == "A_Original":
        _apply_pending_closures(env_b)
        obs_list = env_b.prepare_step_observations(policy_net=policy_net, device="cpu") if not env_b.done else None
        while not env_b.done and obs_list is not None:
            obs_list = _run_step(obs_list)
            ek = int(env_b.step_count - T_c)
            if ek in (3, 5, 10, 15, 20):
                _record_horizon(ek, "natural_checkpoint")
    else:
        # B_Delay20, C_MaxUtil20, D_Sync20: controlled K=20 budget suppressing heavy confirmation
        def _suppress_closure_during_budget() -> None:
            nonlocal suppressed_events
            for r in range(env_b.n_agent):
                env_b._sync_valid_frontiers(r)
                if (
                    not env_b.host_confirmed[r]
                    and not env_b.recall_received[r]
                    and env_b.role_specs[r].clearance == "heavy"
                ):
                    if env_b.step_count >= 15 and len(env_b.valid_frontiers[r]) == 0:
                        env_b.closure_confirm_streak[r] += 1
                        if env_b.closure_confirm_streak[r] >= 2:
                            suppressed_hosts_set.add(int(r))
                            suppressed_events += 1
                    else:
                        env_b.closure_confirm_streak[r] = 0

        env_b._update_host_closure_state = _suppress_closure_during_budget  # type: ignore[method-assign]

        active_target: Optional[PtTuple] = None
        active_plan: Optional[SlowPlan] = None
        active_sync_peer: Optional[int] = None
        active_sync_selected_step: int = -1
        checked_peer_nodes: Dict[int, Set[PtTuple]] = defaultdict(set)
        checked_hubs: Set[PtTuple] = set()
        scan_at_select = 0
        sync_at_select = 0

        if strategy_name in ("C_MaxUtil20", "D_Sync20"):
            orig_comm_slow = FastSlowEnv._update_communities_and_slow_plans.__get__(env_b, FastSlowEnv)

            def _wrapped_comm_slow(apply_host_portal: bool = True) -> None:
                nonlocal active_target, active_plan, active_sync_peer, active_sync_selected_step
                nonlocal scan_at_select, sync_at_select
                orig_comm_slow(apply_host_portal=apply_host_portal)
                gg_h = env_b.graph_generators[host_id]
                pos_h = (float(env_b.robot_positions[host_id][0]), float(env_b.robot_positions[host_id][1]))
                need_refresh = active_target is None

                if active_target is not None:
                    d_to_t = math.hypot(pos_h[0] - active_target[0], pos_h[1] - active_target[1])
                    arrived = d_to_t <= 22.0 or (active_target in gg_h.visited_nodes_set)
                    if arrived:
                        cand_meta["target_arrivals"] += 1
                        cand_meta["arrived_self_scan_px"] += int(tracker.host_scan_new_px - scan_at_select)
                        cand_meta["arrived_sync_px"] += int(tracker.host_sync_new_px - sync_at_select)
                        if strategy_name == "D_Sync20" and active_sync_peer is not None:
                            checked_peer_nodes[active_sync_peer].add(active_target)
                            checked_hubs.add(active_target)
                        need_refresh = True

                if strategy_name == "C_MaxUtil20":
                    if need_refresh:
                        res_c = score_maxutil_candidates(env_b, host_id)
                        if res_c["target_node"] is not None:
                            t_new = res_c["target_node"]
                            chosen = res_c["chosen"]
                            if cand_meta["init_target_x"] < 0:
                                cand_meta["init_target_x"] = int(t_new[0])
                                cand_meta["init_target_y"] = int(t_new[1])
                                cand_meta["init_target_d_geo"] = float(chosen["d_geo"])
                                cand_meta["init_target_u_cached"] = float(chosen["u_cached"])
                            elif t_new != active_target:
                                cand_meta["target_switches"] += 1
                            active_target = t_new
                            scan_at_select = int(tracker.host_scan_new_px)
                            sync_at_select = int(tracker.host_sync_new_px)
                            p_pts = [(float(p[0]), float(p[1])) for p in res_c["path"]]
                            if p_pts and math.hypot(p_pts[0][0] - pos_h[0], p_pts[0][1] - pos_h[1]) > 5.0:
                                p_pts = [pos_h] + p_pts
                            elif len(p_pts) == 1:
                                p_pts = [pos_h, p_pts[0]]
                            tm_nodes = env_b.topo_managers[host_id].communities
                            tcid = (
                                min(
                                    tm_nodes.keys(),
                                    key=lambda c: math.hypot(float(tm_nodes[c].centroid[0]) - active_target[0], float(tm_nodes[c].centroid[1]) - active_target[1]),
                                )
                                if tm_nodes
                                else None
                            )
                            active_plan = SlowPlan(
                                mode="EXPLORE",
                                target_sequence=[int(tcid)] if tcid is not None else [],
                                rendezvous_hub=None,
                                predicted_teammate_cleared=[],
                                switch_to_rdv_after_first_comm=False,
                                reason_summary="cf_C_MaxUtil20",
                                macro_path=p_pts,
                                created_step=int(env_b.step_count),
                                fast_behavior="THOROUGH_CLOSURE",
                            )
                        else:
                            cand_meta["no_candidate_fallback"] = True
                            active_target = None
                            active_plan = None

                    if active_plan is not None:
                        env_b.current_plans[host_id] = active_plan
                        env_b.fast_behaviors[host_id] = "THOROUGH_CLOSURE"
                        env_b.guidance_confidences[host_id] = 1.0
                        env_b.i_rdv[host_id] = 0.0
                        env_b.anchor_b_from_first[host_id] = bool(need_refresh)
                    else:
                        env_b.anchor_b_from_first[host_id] = False

                else:  # D_Sync20
                    unsynced_now = set(env_b._get_unsynced_peers(host_id))
                    if active_sync_peer is not None:
                        last_hbw = int(env_b.last_highbw_sync_matrix[host_id, active_sync_peer])
                        if (active_sync_peer not in unsynced_now) or (last_hbw > active_sync_selected_step):
                            cand_meta["sync_switches"] += 1
                            need_refresh = True
                        else:
                            # Also refresh if communicated peer location shifted substantially
                            tm_nodes_chk = env_b.topo_managers[host_id].communities
                            pxy_new, _ = env_b._resolve_peer_comm_xy_and_cid(host_id, active_sync_peer, tm_nodes_chk)
                            if pxy_new is not None and active_target is not None:
                                if math.hypot(pxy_new[0] - active_target[0], pxy_new[1] - active_target[1]) > 65.0:
                                    need_refresh = True

                    if need_refresh:
                        res_d = score_sync_candidates(
                            env_b,
                            host_id,
                            checked_peer_nodes=checked_peer_nodes,
                            checked_hubs=checked_hubs,
                        )
                        if res_d["target_node"] is not None:
                            t_new = res_d["target_node"]
                            chosen = res_d["chosen"]
                            if cand_meta["sync_init_peer"] < 0:
                                cand_meta["sync_init_peer"] = int(chosen["peer_id"])
                                cand_meta["sync_init_staleness"] = float(chosen["staleness"])
                                cand_meta["sync_init_score"] = float(chosen["score_sync"])
                                cand_meta["init_target_x"] = int(t_new[0])
                                cand_meta["init_target_y"] = int(t_new[1])
                                cand_meta["init_target_d_geo"] = float(chosen["d_geo"])
                            elif t_new != active_target:
                                cand_meta["target_switches"] += 1
                            active_target = t_new
                            active_sync_peer = int(chosen["peer_id"])
                            active_sync_selected_step = int(env_b.step_count)
                            scan_at_select = int(tracker.host_scan_new_px)
                            sync_at_select = int(tracker.host_sync_new_px)
                            p_pts = [(float(p[0]), float(p[1])) for p in res_d["path"]]
                            if p_pts and math.hypot(p_pts[0][0] - pos_h[0], p_pts[0][1] - pos_h[1]) > 5.0:
                                p_pts = [pos_h] + p_pts
                            elif len(p_pts) == 1:
                                p_pts = [pos_h, p_pts[0]]
                            tcid = chosen.get("target_cid")
                            active_plan = SlowPlan(
                                mode="CLOSURE_RDV",
                                target_sequence=[int(tcid)] if tcid is not None else [],
                                rendezvous_hub=int(tcid) if tcid is not None else None,
                                predicted_teammate_cleared=[],
                                switch_to_rdv_after_first_comm=False,
                                reason_summary=f"cf_D_Sync20:p{active_sync_peer}",
                                macro_path=p_pts,
                                created_step=int(env_b.step_count),
                                fast_behavior="THOROUGH_CLOSURE",
                            )
                        else:
                            cand_meta["no_candidate_fallback"] = True
                            if not cand_meta["sync_fallback_reason"]:
                                cand_meta["sync_fallback_reason"] = str(res_d.get("reason", "none"))
                            active_target = None
                            active_sync_peer = None
                            active_plan = None

                    if active_plan is not None:
                        env_b.current_plans[host_id] = active_plan
                        env_b.fast_behaviors[host_id] = "THOROUGH_CLOSURE"
                        env_b.guidance_confidences[host_id] = 1.0
                        env_b.i_rdv[host_id] = 1.0
                        env_b.anchor_b_from_first[host_id] = bool(need_refresh)
                    else:
                        env_b.anchor_b_from_first[host_id] = False

            env_b._update_communities_and_slow_plans = _wrapped_comm_slow  # type: ignore[method-assign]

        obs_list = env_b.prepare_step_observations(policy_net=policy_net, device="cpu") if not env_b.done else None
        while executed_budget_steps < EXTRA_BUDGET_K and not env_b.done and obs_list is not None:
            obs_list = _run_step(obs_list)
            executed_budget_steps += 1
            if executed_budget_steps in (3, 5, 10, 15, 20):
                _record_horizon(executed_budget_steps, "budget_checkpoint")

        # Release temporary hooks cleanly at budget expiration
        env_b.__dict__.pop("_update_host_closure_state", None)
        if strategy_name in ("C_MaxUtil20", "D_Sync20"):
            env_b.__dict__.pop("_update_communities_and_slow_plans", None)
        env_b.anchor_b_from_first[host_id] = False
        # Require clean 2-step check against current post-budget valid_frontiers
        for r in range(env_b.n_agent):
            if not env_b.host_confirmed[r]:
                env_b.closure_confirm_streak[r] = 0

        # Restore host plan from forced C/D override if valid_frontiers remain after budget
        if strategy_name in ("C_MaxUtil20", "D_Sync20") and active_plan is not None:
            env_b._sync_valid_frontiers(host_id)
            if env_b.current_plans[host_id] is active_plan and len(env_b.valid_frontiers[host_id]) > 0:
                env_b.current_plans[host_id] = None
                env_b.i_rdv[host_id] = 0.0

        while not env_b.done and obs_list is not None:
            obs_list = _run_step(obs_list)

    if proxy is not None:
        proxy.drain_inflight_outcomes()
    tracker.assert_conservation(context=f"{strategy_name}_final")
    tracker.detach()

    _record_horizon("T_end", "final")

    off = extract_official_outcome(env_b, first_host_id=host_id)
    comm_tot = compute_comm_bits_breakdown(env_b, 0)
    comm_extra = compute_comm_bits_breakdown(env_b, log_idx_Tc)
    t_pix = tracker.current_totals()
    second_heavy_trig = any(r != host_id for r in suppressed_hosts_set)
    budget_trunc = bool(strategy_name != "A_Original" and executed_budget_steps < EXTRA_BUDGET_K)
    T_end = int(off["steps"])

    reconn_events = int(sum(1 for e in env_b.events_log if e.get("event") == "reconnect"))
    llm_succ = int(proxy.llm_success_calls) if proxy is not None else 0
    llm_fb = int(proxy.llm_fallback_calls) if proxy is not None else 0
    llm_hits = int(proxy.cache_hits) if proxy is not None else 0
    llm_misses = int(proxy.cache_misses) if proxy is not None else 0

    branch_row: Dict[str, Any] = {
        "case_id": case_meta["case_id"],
        "snapshot_id": snapshot_id,
        "cohort_tag": case_meta["cohort_tag"],
        "config": case_meta["config"],
        "regime": case_meta["regime"],
        "seed": int(case_meta["seed"]),
        "seed_idx": int(case_meta["seed_idx"]),
        "trial_id": int(trial_id),
        "map_name": case_meta["map_name"],
        "seen_in_round1": bool(seen_in_round1),
        "n_agent": int(env_b.n_agent),
        "max_steps": int(env_b.max_steps),
        "strategy": strategy_name,
        "replay_mode": replay_mode,
        "T_c": int(T_c),
        "T_end": T_end,
        "steps_to_host_closure": int(off["steps_to_host_closure"]),
        "executed_budget_steps": int(executed_budget_steps if strategy_name != "A_Original" else 0),
        "budget_truncated": budget_trunc,
        "controlled_counterfactual": bool(strategy_name != "A_Original"),
        "first_host_id": int(host_id),
        "confirmed_host_ids": off["confirmed_host_ids"],
        "recall_host_id": int(off["recall_host_id"]),
        "suppressed_hosts_list": json.dumps(sorted(suppressed_hosts_set)),
        "suppressed_host_events": int(suppressed_events),
        "second_heavy_would_trigger_during_budget": bool(second_heavy_trig),
        "success": bool(off["success"]),
        "decentralized_done": bool(off["decentralized_done"]),
        "premature_closure": bool(off["premature_closure"]),
        "host_99_success": bool(off["host_99_success"]),
        "reached_99_host": bool(off["reached_99_host"]),
        "reached_99_first_host": bool(off["reached_99_first_host"]),
        "reached_99_union": bool(off["reached_99_union"]),
        "timeout": bool(off["timeout"]),
        "termination_reason": off["termination_reason"],
        "recovered_official_success": False,  # Filled relative to paired A_Original below
        "successful_baseline_regressed": False,
        "gap_type_Tc": gap_type_Tc,
        "r4d_triggered": r4d_flag,
        "first_host_explored_rate": off["first_host_explored_rate"],
        "official_host_explored_rate": off["official_host_explored_rate"],
        "team_union_explored_rate": off["team_union_explored_rate"],
        "min_ind_explored_rate": off["min_ind_explored_rate"],
        "host_exp_at_Tc": host_exp_Tc,
        "union_exp_at_Tc": union_exp_Tc,
        "host_delta_pp": (off["first_host_explored_rate"] - host_exp_Tc) * 100.0,
        "union_delta_pp": (off["team_union_explored_rate"] - union_exp_Tc) * 100.0,
        "host_total_new_px": t_pix["host_total_new_px"],
        "host_scan_new_px": t_pix["host_scan_new_px"],
        "host_sync_new_px": t_pix["host_sync_new_px"],
        "host_genuine_team_new_px": t_pix["host_genuine_team_new_px"],
        "host_rescan_team_known_px": t_pix["host_rescan_team_known_px"],
        "teammate_genuine_team_new_px": t_pix["teammate_genuine_team_new_px"],
        "sync_preexisting_team_px": t_pix["sync_preexisting_team_px"],
        "sync_after_Tc_team_px": t_pix["sync_after_Tc_team_px"],
        "team_union_new_px": t_pix["team_union_new_px"],
        "overlap_new_px": t_pix["overlap_new_px"],
        "conservation_verified": True,
        "raw_frontier_count_Tc": int(diag_Tc_meta["raw_frontier_count_Tc"]),
        "valid_frontier_count_Tc": int(diag_Tc_meta["valid_frontier_count_Tc"]),
        "all_cached_u_gt0_Tc": int(diag_Tc_meta["all_cached_u_gt0_Tc"]),
        "gg_cached_u_gt0_Tc": int(diag_Tc_meta["gg_cached_u_gt0_Tc"]),
        "all_cached_u_max_Tc": float(diag_Tc_meta["all_cached_u_max_Tc"]),
        "all_cached_u_sum_Tc": float(diag_Tc_meta["all_cached_u_sum_Tc"]),
        "reachable_positive_nodes_Tc": int(diag_Tc_meta["reachable_positive_nodes_Tc"]),
        "reachable_deduplicated_frontiers_Tc": int(diag_Tc_meta["reachable_dedup_frontiers_Tc"]),
        "rej_exterior_hull_clusters_Tc": int(diag_Tc_meta["rej_exterior_hull_clusters_Tc"]),
        "rej_small_int_pocket_clusters_Tc": int(diag_Tc_meta["rej_small_int_pocket_clusters_Tc"]),
        "rej_wall_clearance_clusters_Tc": int(diag_Tc_meta["rej_wall_clearance_clusters_Tc"]),
        "valid_frontiers_reappeared": bool(tracker.valid_frontiers_reappeared_ever),
        "high_bw_sync_pair_steps": int(off["high_bw_sync_pair_steps"]),
        "host_high_bw_sync_events": int(tracker.host_high_bw_sync_events),
        "time_to_first_sync": int(tracker.time_to_first_sync - T_c) if tracker.time_to_first_sync >= 0 else -1,
        "last_sync_lag_Tc": int(diag_Tc_meta["last_sync_lag_Tc"]),
        "unsynced_peers_count_Tc": int(diag_Tc_meta["unsynced_peers_count_Tc"]),
        "reconnect_events": reconn_events,
        "total_bits": int(comm_tot["total_bits"]),
        "narrowband_bits": int(comm_tot["narrowband_bits"]),
        "high_bandwidth_bits": int(comm_tot["high_bandwidth_bits"]),
        "extra_comm_kb": float(comm_extra["total_bits"]) / 8192.0,
        "delta_comm_bits_vs_A": 0,
        "delta_comm_kb_vs_A": 0.0,
        "extra_steps_from_Tc": int(T_end - T_c),
        "steps_after_budget_release": int(max(0, (T_end - T_c) - (executed_budget_steps if strategy_name != "A_Original" else 0))),
        "delta_steps_vs_A": 0,
        "host_dist_total": float(env_b.travel_dists[host_id]),
        "team_dist_total": float(off["total_travel_dist"]),
        "delta_host_dist_vs_A": 0.0,
        "delta_team_dist_vs_A": 0.0,
        "recall_propagation_steps": int(off["recall_propagation_steps"]),
        "llm_calls": int(off["llm_calls"]),
        "llm_success_calls": llm_succ,
        "llm_fallback_calls": llm_fb,
        "llm_cache_hits": llm_hits,
        "llm_cache_misses": llm_misses,
        "delta_llm_calls_vs_A": 0,
        "init_target_x": int(cand_meta["init_target_x"]),
        "init_target_y": int(cand_meta["init_target_y"]),
        "init_target_d_geo": float(cand_meta["init_target_d_geo"]),
        "init_target_u_cached": float(cand_meta["init_target_u_cached"]),
        "target_switches": int(cand_meta["target_switches"]),
        "target_arrivals": int(cand_meta["target_arrivals"]),
        "arrived_self_scan_px": int(cand_meta["arrived_self_scan_px"]),
        "arrived_sync_px": int(cand_meta["arrived_sync_px"]),
        "no_candidate_fallback": bool(cand_meta["no_candidate_fallback"]),
        "sync_init_peer": int(cand_meta["sync_init_peer"]),
        "sync_init_staleness": float(cand_meta["sync_init_staleness"]),
        "sync_init_score": float(cand_meta["sync_init_score"]),
        "sync_established_high_bw": bool(tracker.time_to_first_sync >= 0),
        "sync_switches": int(cand_meta["sync_switches"]),
        "sync_fallback_reason": str(cand_meta["sync_fallback_reason"]),
        "per_robot_final_rates": off["per_robot_final_rates"],
        "wall_time": float(time.perf_counter() - t0),
    }

    return {
        "branch_row": branch_row,
        "horizon_rows": horizon_rows,
        "step_trace": step_trace,
        "llm_resolves": list(proxy.resolve_log) if proxy is not None else [],
        "trajectories": trajectories,
        "scan_mask": tracker.host_scan_mask_accum,
        "sync_mask": tracker.host_sync_mask_accum,
        "teammate_gen_mask": tracker.teammate_gen_mask_accum,
        "sync_events": list(tracker.sync_event_positions),
        "final_belief": env_b.robot_beliefs[host_id].copy(),
        "final_union": env_b._team_union_belief.copy(),
    }


def _compare_replay_traces(
    res_a1: Dict[str, Any],
    res_a2: Dict[str, Any],
    case_meta: Dict[str, Any],
    snapshot_id: str,
    trial_id: int,
    replay_mode: str,
    T_c: int,
) -> Dict[str, Any]:
    t1 = res_a1["step_trace"]
    t2 = res_a2["step_trace"]
    b1 = res_a1["branch_row"]
    b2 = res_a2["branch_row"]

    exact_act = len(t1) == len(t2)
    exact_pos = len(t1) == len(t2)
    exact_bel = len(t1) == len(t2)
    exact_lnk = len(t1) == len(t2)
    max_pos_diff = 0.0
    first_mis_step = -1
    first_mis_reason = ""

    for s1, s2 in zip(t1, t2):
        if s1["actions"] != s2["actions"]:
            exact_act = False
            if first_mis_step < 0:
                first_mis_step = int(s1["step"])
                first_mis_reason = "actions_mismatch"
        p_diff = max(
            math.hypot(p1[0] - p2[0], p1[1] - p2[1])
            for p1, p2 in zip(s1["positions"], s2["positions"])
        )
        max_pos_diff = max(max_pos_diff, p_diff)
        if p_diff > 1e-6:
            exact_pos = False
            if first_mis_step < 0:
                first_mis_step = int(s1["step"])
                first_mis_reason = f"pos_diff={p_diff:.4f}"
        if s1["belief_hash"] != s2["belief_hash"]:
            exact_bel = False
            if first_mis_step < 0:
                first_mis_step = int(s1["step"])
                first_mis_reason = "belief_hash_mismatch"
        if s1["links_and_drops"] != s2["links_and_drops"]:
            exact_lnk = False
            if first_mis_step < 0:
                first_mis_step = int(s1["step"])
                first_mis_reason = "links_or_drops_mismatch"

    if len(t1) != len(t2) and first_mis_step < 0:
        first_mis_step = min(len(t1), len(t2)) + T_c
        first_mis_reason = f"step_len_mismatch({len(t1)}_vs_{len(t2)})"

    llm_match = res_a1["llm_resolves"] == res_a2["llm_resolves"]
    all_ok = bool(
        exact_act
        and exact_pos
        and exact_bel
        and exact_lnk
        and llm_match
        and int(b1["T_end"]) == int(b2["T_end"])
        and int(b1["total_bits"]) == int(b2["total_bits"])
        and abs(float(b1["official_host_explored_rate"]) - float(b2["official_host_explored_rate"])) < 1e-9
    )

    return {
        "case_id": case_meta["case_id"],
        "snapshot_id": snapshot_id,
        "cohort_tag": case_meta["cohort_tag"],
        "config": case_meta["config"],
        "regime": case_meta["regime"],
        "seed_idx": int(case_meta["seed_idx"]),
        "seed": int(case_meta["seed"]),
        "map_name": case_meta["map_name"],
        "trial_id": int(trial_id),
        "replay_mode": replay_mode,
        "triggered_closure": True,
        "T_c": int(T_c),
        "exact_actions_match": exact_act,
        "exact_positions_match": exact_pos,
        "exact_beliefs_match": exact_bel,
        "exact_links_drops_match": exact_lnk,
        "exact_llm_resolve_match": llm_match,
        "closure_step_A1": int(b1["steps_to_host_closure"]),
        "closure_step_A2": int(b2["steps_to_host_closure"]),
        "stop_step_A1": int(b1["T_end"]),
        "stop_step_A2": int(b2["T_end"]),
        "host_exp_A1": float(b1["official_host_explored_rate"]),
        "host_exp_A2": float(b2["official_host_explored_rate"]),
        "total_bits_A1": int(b1["total_bits"]),
        "total_bits_A2": int(b2["total_bits"]),
        "max_pos_diff_px": float(max_pos_diff),
        "first_mismatch_step": int(first_mis_step),
        "first_mismatch_reason": first_mis_reason,
        "all_exact_parity": all_ok,
    }


# ---------------------------------------------------------------------------
# Per-Episode Orchestrator
# ---------------------------------------------------------------------------


def build_env_for_scenario(
    case_meta: Dict[str, Any],
    scenario: Dict[str, Any],
    base_llm: Optional[LLMSlowPlanner],
    replay_mode: str,
) -> Tuple[FastSlowEnv, Optional[ValidationLLMProxy], Optional[Dict[Tuple[int, str], Dict[str, Any]]]]:
    config_name = case_meta["config"]
    regime = case_meta["regime"]
    building = scenario.get("building")
    if building is None:
        building = _resolve_procthor_building(scenario["building_split"], scenario["house_id"], limit=180)
        scenario["building"] = building

    roles = list(scenario["team_roles"])
    fs_cfg = FSConfig.for_regime(
        regime=regime,
        enable_narrowband=True,
        enable_ddcl=True,
        packet_bits=32,
        enable_surprise_gate=True,
    )
    proxy: Optional[ValidationLLMProxy] = None
    shared_cache: Optional[Dict[Tuple[int, str], Dict[str, Any]]] = None

    if config_name == "Heuristic-FS":
        slow_planner: Any = HeuristicSlowPlanner(rng_seed=int(scenario["seed"]))
        refl_mgr: Any = None
        directive_arg: Optional[str] = None
        en_rdv = True
        en_refl = False
    else:
        spec = LLM_ABLATION_SPECS[config_name]
        assert base_llm is not None
        fs_cfg.llm.plan_interval_max = int(spec["plan_interval_max"])
        shared_cache = {}
        # Prefix [0, T_c] runs non-blocking async to match eval_comm_stress behavior & speed;
        # after T_c it switches cleanly to requested `replay_mode` ("controlled" or "async").
        proxy = ValidationLLMProxy(
            base_llm=base_llm,
            replay_mode="async",
            shared_trace_cache=shared_cache,
            record_to_shared_cache=(replay_mode == "controlled"),
            force_sync_miss=True,
        )
        proxy.reset()
        refl_mgr = ReflectionManager(
            enabled_event_a=bool(spec["enable_event_a"]),
            enabled_event_b=bool(spec["enable_event_b"]),
            enable_memory=bool(spec["enable_memory"]),
        )
        refl_mgr.reset()
        slow_planner = proxy
        directive_arg = str(scenario["mission_directive"])
        en_rdv = bool(spec["allow_rendezvous"])
        en_refl = bool(spec["enable_reconnect_refl"])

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
        reflection_manager=refl_mgr,
        enable_reward_shaping=False,
        enable_tom_packet=True,
        enable_slow_rdv=en_rdv,
        enable_reconnect_refl=en_refl,
        enable_lipschitz_portal=True,
        enable_ddcl=bool(fs_cfg.comm.enable_ddcl),
        enable_surprise_comm=bool(fs_cfg.comm.enable_surprise_gate),
        packet_bits=32,
        done_explored_thresh=0.99,
        topo_update_interval=5,
        record_history=True,
    )
    if proxy is not None:
        proxy.bind_step_getter(lambda e=env: int(e.step_count))
    return env, proxy, shared_cache


def run_single_validation_case(
    case_meta: Dict[str, Any],
    scenario: Dict[str, Any],
    policy_net: Any,
    base_llm: Optional[LLMSlowPlanner],
    output_dir: str,
    replay_mode: str = "controlled",
    trial_id: int = 1,
    seen_in_round1: bool = True,
    greedy: bool = True,
    verify_aa_replay: bool = True,
    save_case_bundle: bool = True,
) -> Dict[str, Any]:
    """Run one complete validation case: prefix -> T_c snapshot -> A->A check -> A/B/C/D counterfactuals."""
    t_case0 = time.perf_counter()
    env, proxy, _ = build_env_for_scenario(case_meta, scenario, base_llm, replay_mode=replay_mode)

    snapshot_id = f"{case_meta['case_id']}__{replay_mode}__t{int(trial_id)}"
    intercept: Dict[str, Any] = {}
    orig_closure = FastSlowEnv._update_host_closure_state.__get__(env, FastSlowEnv)

    def _intercept_at_Tc() -> None:
        if intercept:
            orig_closure()
            return
        for i in range(env.n_agent):
            env._sync_valid_frontiers(i)
            if env.host_confirmed[i]:
                continue
            if env.recall_received[i] or env.role_specs[i].clearance != "heavy":
                env.closure_confirm_streak[i] = 0
                continue
            if env.step_count >= 15 and len(env.valid_frontiers[i]) == 0:
                env.closure_confirm_streak[i] += 1
                if env.closure_confirm_streak[i] >= 2 and "host_id" not in intercept:
                    intercept["host_id"] = int(i)
                    intercept["T_c"] = int(env.step_count)
                    # Freeze pending closure right before line 3902 graph updates finish step(T_c)
            else:
                env.closure_confirm_streak[i] = 0

    env._update_host_closure_state = _intercept_at_Tc  # type: ignore[method-assign]

    prefix_trajs: List[List[Tuple[float, float]]] = [
        [(float(env.robot_positions[r][0]), float(env.robot_positions[r][1]))]
        for r in range(env.n_agent)
    ]

    snap_Tc: Optional[Dict[str, Any]] = None
    diag_Tc: Optional[Dict[str, Any]] = None
    gt_audit_Tc: Optional[Dict[str, Any]] = None

    obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")
    while not env.done:
        actions = choose_actions(env, obs_list, policy_net, greedy=greedy, device="cpu")
        env.step(actions)
        for r in range(env.n_agent):
            prefix_trajs[r].append(
                (float(env.robot_positions[r][0]), float(env.robot_positions[r][1]))
            )
        if intercept and snap_Tc is None:
            h_id = int(intercept["host_id"])
            # Purge interception hook BEFORE cloning snap_Tc so restored branches never bind to old env
            env.__dict__.pop("_update_host_closure_state", None)
            if proxy is not None:
                proxy.freeze_inflight_at_Tc()
                proxy.replay_mode = str(replay_mode)
                proxy.record_to_shared_cache = (replay_mode == "controlled")
            # Capture full snapshot AFTER step(T_c) graph update, BEFORE confirmation
            snap_Tc = capture_full_snapshot(env, include_comm_log=True, copy_nodes_list=True)
            diag_Tc = measure_robot_snapshot(
                env,
                h_id,
                "Tc_post_gg",
                include_gt_components=False,
                include_fresh_topo_sync=False,
            )
            gt_audit_Tc = audit_gt_and_frontier_correspondence(env, h_id, map_name=case_meta["map_name"])
            break
        if not env.done:
            obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")

    if proxy is not None and not intercept:
        proxy.drain_inflight_outcomes()

    if not intercept or snap_Tc is None or diag_Tc is None or gt_audit_Tc is None:
        # Episode never triggered closure up to max_steps
        off_nc = extract_official_outcome(env, first_host_id=0)
        gt_nc = audit_gt_and_frontier_correspondence(env, 0, map_name=case_meta["map_name"])
        ep_row = {
            "case_id": case_meta["case_id"],
            "snapshot_id": snapshot_id,
            "cohort_tag": case_meta["cohort_tag"],
            "config": case_meta["config"],
            "regime": case_meta["regime"],
            "seed_idx": int(case_meta["seed_idx"]),
            "seed": int(case_meta["seed"]),
            "map_name": case_meta["map_name"],
            "n_agent": int(case_meta["n_agent"]),
            "max_steps": int(case_meta["max_steps"]),
            "trial_id": int(trial_id),
            "replay_mode": replay_mode,
            "seen_in_round1": bool(seen_in_round1),
            "triggered_closure": False,
            "T_c": int(off_nc["steps"]),
            "T_end": int(off_nc["steps"]),
            "first_host_id": -1,
            "confirmed_host_ids": "[]",
            "recall_host_id": -1,
            "csv_host_explored_rate": float(case_meta.get("csv_host_explored_rate", -1.0)),
            "csv_premature_closure": case_meta.get("csv_premature_closure", "unknown"),
            "first_host_explored_rate_Tc": off_nc["official_host_explored_rate"],
            "official_host_explored_rate_Tc": off_nc["official_host_explored_rate"],
            "team_union_explored_rate_Tc": off_nc["team_union_explored_rate"],
            "min_ind_explored_rate_Tc": off_nc["min_ind_explored_rate"],
            "gap_type_Tc": classify_coverage_gap(off_nc["official_host_explored_rate"], off_nc["team_union_explored_rate"]),
            "unexplored_union_gt_free_px_Tc": gt_nc["team_unexplored_px"],
            "host_unsynced_gt_free_px_Tc": gt_nc["host_only_unsynced_px"],
            "largest_comp_px_Tc": gt_nc["largest_comp_px"],
            "largest_comp_sim_m2_Tc": gt_nc["largest_comp_sim_m2"],
            "largest_comp_procthor_m2_Tc": gt_nc["largest_comp_procthor_m2"],
            "largest_comp_geom_cat_Tc": gt_nc["largest_comp_geom_cat"],
            "largest_comp_truth_cat_Tc": gt_nc["largest_comp_truth_cat"],
            "sim_px_per_m": gt_nc["sim_px_per_m"],
            "procthor_px_per_m": gt_nc["procthor_px_per_m"],
            "raw_frontier_count_Tc": int(len(env.frontiers[0])),
            "valid_frontier_count_Tc": int(len(env.valid_frontiers[0])),
            "all_cached_u_gt0_Tc": 0,
            "gg_cached_u_gt0_Tc": 0,
            "all_cached_u_max_Tc": 0.0,
            "all_cached_u_sum_Tc": 0.0,
            "reachable_positive_nodes_Tc": 0,
            "reachable_dedup_frontiers_Tc": 0,
            "rej_exterior_hull_clusters_Tc": 0,
            "rej_small_int_pocket_clusters_Tc": 0,
            "rej_wall_clearance_clusters_Tc": 0,
            "r4d_triggered": False,
            "unsynced_peers_count_Tc": len(env._get_unsynced_peers(0)),
            "last_sync_lag_Tc": int(env.step_count - int(env.last_highbw_sync_step[0])),
            "baseline_termination_reason": off_nc["termination_reason"],
            "baseline_success": off_nc["success"],
            "baseline_premature_closure": False,
            "baseline_host_exp": off_nc["official_host_explored_rate"],
            "baseline_union_exp": off_nc["team_union_explored_rate"],
            "baseline_llm_calls": off_nc["llm_calls"],
            "baseline_llm_success": int(proxy.llm_success_calls) if proxy else 0,
            "baseline_llm_fallback": int(proxy.llm_fallback_calls) if proxy else 0,
            "wall_time": float(time.perf_counter() - t_case0),
        }
        return {
            "snapshot_id": snapshot_id,
            "triggered_closure": False,
            "episode_rows": [ep_row],
            "branch_rows": [],
            "step_rows": [],
            "replay_rows": [],
        }

    # Closure intercepted at T_c! Prepare metadata
    host_id = int(intercept["host_id"])
    T_c = int(intercept["T_c"])
    an = diag_Tc["all_nodes"]
    gn = diag_Tc["global_graph"]
    cbr = diag_Tc["cluster_counts_by_reason"]
    gt_free = env.ground_truth == 255
    denom = float(max(1, int(env.total_gt_free)))
    first_h_Tc = float(np.count_nonzero((env.robot_beliefs[host_id] == 255) & gt_free)) / denom
    off_h_Tc = float(env._compute_host_explored_rate())
    union_Tc = float(np.count_nonzero((env._team_union_belief == 255) & gt_free)) / denom
    min_ind_Tc = float(min(np.count_nonzero((env.robot_beliefs[r] == 255) & gt_free) / denom for r in range(env.n_agent)))
    last_sync_lag_Tc = int(T_c - int(env.last_highbw_sync_step[host_id]))

    diag_Tc_meta = {
        "first_host_explored_rate_Tc": first_h_Tc,
        "official_host_explored_rate_Tc": off_h_Tc,
        "team_union_explored_rate_Tc": union_Tc,
        "min_ind_explored_rate_Tc": min_ind_Tc,
        "gap_type_Tc": classify_coverage_gap(first_h_Tc, union_Tc),
        "raw_frontier_count_Tc": int(diag_Tc["raw_frontier_count"]),
        "valid_frontier_count_Tc": int(diag_Tc["valid_frontier_count"]),
        "all_cached_u_gt0_Tc": int(an["cached"]["cnt_gt0"]),
        "gg_cached_u_gt0_Tc": int(gn["cached"]["cnt_gt0"]),
        "all_cached_u_max_Tc": float(an["cached"]["max"]),
        "all_cached_u_sum_Tc": float(an["cached"]["sum"]),
        "reachable_positive_nodes_Tc": int(an["reach_cached_gt0"]),
        "reachable_dedup_frontiers_Tc": int(an["dedup_fr_on_reach_cached_gt0"]),
        "rej_exterior_hull_clusters_Tc": int(cbr.get("rej_exterior_hull", 0)),
        "rej_small_int_pocket_clusters_Tc": int(cbr.get("rej_small_int_pocket", 0)),
        "rej_wall_clearance_clusters_Tc": int(cbr.get("rej_wall_clearance", 0)),
        "unsynced_peers_count_Tc": int(diag_Tc["unsynced_peers_cnt"]),
        "last_sync_lag_Tc": last_sync_lag_Tc,
    }
    diag_Tc_meta["r4d_triggered"] = evaluate_r4d_rule(
        {
            "rej_exterior_hull_clusters": diag_Tc_meta["rej_exterior_hull_clusters_Tc"],
            "all_cached_u_gt0": diag_Tc_meta["all_cached_u_gt0_Tc"],
        }
    )

    # First run A_Original (recording to shared_trace_cache when controlled)
    do_trace = bool(verify_aa_replay and replay_mode == "controlled")
    res_by_strat: Dict[str, Dict[str, Any]] = {}
    res_by_strat["A_Original"] = run_counterfactual_branch(
        case_meta=case_meta,
        snapshot_id=snapshot_id,
        trial_id=trial_id,
        replay_mode=replay_mode,
        seen_in_round1=seen_in_round1,
        snap_Tc=snap_Tc,
        diag_Tc_meta=diag_Tc_meta,
        gt_audit_Tc=gt_audit_Tc,
        proxy=proxy,
        policy_net=policy_net,
        strategy_name="A_Original",
        first_host_id=host_id,
        T_c=T_c,
        greedy=greedy,
        record_trace=do_trace,
    )

    replay_rows: List[Dict[str, Any]] = []
    if do_trace:
        # Subsequent branches do not overwrite shared_trace_cache (they keep A's cache frozen)
        if proxy is not None:
            proxy.record_to_shared_cache = False
        res_a2 = run_counterfactual_branch(
            case_meta=case_meta,
            snapshot_id=snapshot_id,
            trial_id=trial_id,
            replay_mode=replay_mode,
            seen_in_round1=seen_in_round1,
            snap_Tc=snap_Tc,
            diag_Tc_meta=diag_Tc_meta,
            gt_audit_Tc=gt_audit_Tc,
            proxy=proxy,
            policy_net=policy_net,
            strategy_name="A_Original",
            first_host_id=host_id,
            T_c=T_c,
            greedy=greedy,
            record_trace=True,
        )
        replay_row = _compare_replay_traces(
            res_by_strat["A_Original"], res_a2, case_meta, snapshot_id, trial_id, replay_mode, T_c
        )
        replay_rows.append(replay_row)
    elif verify_aa_replay and replay_mode == "async":
        # In async mode we can still log A's natural variability vs A2 if requested, wait keep fast: only controlled tests exact A->A
        pass

    # Now freeze A's cache while running B, C, D
    if proxy is not None and replay_mode == "controlled":
        proxy.record_to_shared_cache = False

    for strat in ("B_Delay20", "C_MaxUtil20", "D_Sync20"):
        res_by_strat[strat] = run_counterfactual_branch(
            case_meta=case_meta,
            snapshot_id=snapshot_id,
            trial_id=trial_id,
            replay_mode=replay_mode,
            seen_in_round1=seen_in_round1,
            snap_Tc=snap_Tc,
            diag_Tc_meta=diag_Tc_meta,
            gt_audit_Tc=gt_audit_Tc,
            proxy=proxy,
            policy_net=policy_net,
            strategy_name=strat,
            first_host_id=host_id,
            T_c=T_c,
            greedy=greedy,
            record_trace=False,
        )

    # Compute exact paired net deltas relative to paired A_Original
    row_A = res_by_strat["A_Original"]["branch_row"]
    a_success = bool(row_A["success"])
    a_prem = bool(row_A["premature_closure"])

    branch_rows: List[Dict[str, Any]] = []
    step_rows: List[Dict[str, Any]] = []
    for strat in STRATEGIES:
        r_b = res_by_strat[strat]["branch_row"]
        b_success = bool(r_b["success"])
        r_b["recovered_official_success"] = bool(a_prem and b_success)
        r_b["successful_baseline_regressed"] = bool(a_success and (not b_success))
        r_b["delta_steps_vs_A"] = int(r_b["T_end"]) - int(row_A["T_end"])
        r_b["delta_host_dist_vs_A"] = float(r_b["host_dist_total"]) - float(row_A["host_dist_total"])
        r_b["delta_team_dist_vs_A"] = float(r_b["team_dist_total"]) - float(row_A["team_dist_total"])
        r_b["delta_comm_bits_vs_A"] = int(r_b["total_bits"]) - int(row_A["total_bits"])
        r_b["delta_comm_kb_vs_A"] = float(r_b["delta_comm_bits_vs_A"]) / 8192.0
        r_b["delta_llm_calls_vs_A"] = int(r_b["llm_calls"]) - int(row_A["llm_calls"])
        branch_rows.append(r_b)
        step_rows.extend(res_by_strat[strat]["horizon_rows"])

    ep_row = {
        "case_id": case_meta["case_id"],
        "snapshot_id": snapshot_id,
        "cohort_tag": case_meta["cohort_tag"],
        "config": case_meta["config"],
        "regime": case_meta["regime"],
        "seed_idx": int(case_meta["seed_idx"]),
        "seed": int(case_meta["seed"]),
        "map_name": case_meta["map_name"],
        "n_agent": int(case_meta["n_agent"]),
        "max_steps": int(case_meta["max_steps"]),
        "trial_id": int(trial_id),
        "replay_mode": replay_mode,
        "seen_in_round1": bool(seen_in_round1),
        "triggered_closure": True,
        "T_c": int(T_c),
        "T_end": int(row_A["T_end"]),
        "first_host_id": int(host_id),
        "confirmed_host_ids": row_A["confirmed_host_ids"],
        "recall_host_id": int(row_A["recall_host_id"]),
        "csv_host_explored_rate": float(case_meta.get("csv_host_explored_rate", -1.0)),
        "csv_premature_closure": case_meta.get("csv_premature_closure", "unknown"),
        **diag_Tc_meta,
        "unexplored_union_gt_free_px_Tc": int(gt_audit_Tc["team_unexplored_px"]),
        "host_unsynced_gt_free_px_Tc": int(gt_audit_Tc["host_only_unsynced_px"]),
        "largest_comp_px_Tc": int(gt_audit_Tc["largest_comp_px"]),
        "largest_comp_sim_m2_Tc": float(gt_audit_Tc["largest_comp_sim_m2"]),
        "largest_comp_procthor_m2_Tc": float(gt_audit_Tc["largest_comp_procthor_m2"]),
        "largest_comp_geom_cat_Tc": str(gt_audit_Tc["largest_comp_geom_cat"]),
        "largest_comp_truth_cat_Tc": str(gt_audit_Tc["largest_comp_truth_cat"]),
        "sim_px_per_m": float(gt_audit_Tc["sim_px_per_m"]),
        "procthor_px_per_m": float(gt_audit_Tc["procthor_px_per_m"]),
        "baseline_termination_reason": row_A["termination_reason"],
        "baseline_success": bool(row_A["success"]),
        "baseline_premature_closure": bool(row_A["premature_closure"]),
        "baseline_host_exp": float(row_A["official_host_explored_rate"]),
        "baseline_union_exp": float(row_A["team_union_explored_rate"]),
        "baseline_llm_calls": int(row_A["llm_calls"]),
        "baseline_llm_success": int(row_A["llm_success_calls"]),
        "baseline_llm_fallback": int(row_A["llm_fallback_calls"]),
        "wall_time": float(time.perf_counter() - t_case0),
    }

    if save_case_bundle:
        env_tc_only = restore_full_snapshot(snap_Tc, None, attach_proxy=False)
        gg_h = env_tc_only.graph_generators[host_id]
        coords_h = np.asarray(gg_h.node_coords, dtype=np.int64).reshape(-1, 2) if gg_h.node_coords is not None else np.zeros((0, 2), dtype=np.int64)
        utils_h = np.asarray(gg_h.node_utility, dtype=np.float32).reshape(-1) if gg_h.node_utility is not None else np.zeros(len(coords_h), dtype=np.float32)
        pos_nodes_xy = [[int(coords_h[i][0]), int(coords_h[i][1]), float(utils_h[i])] for i in range(len(coords_h)) if float(utils_h[i]) > 0.0]

        bundle_json = {
            "snapshot_id": snapshot_id,
            "case_meta": case_meta,
            "T_c": int(T_c),
            "first_host_id": int(host_id),
            "host_pos_Tc": [float(env_tc_only.robot_positions[host_id][0]), float(env_tc_only.robot_positions[host_id][1])],
            "diag_Tc_meta": diag_Tc_meta,
            "gt_audit_Tc": gt_audit_Tc,
            "positive_utility_nodes_Tc": pos_nodes_xy,
            "prefix_trajectories": prefix_trajs,
            "branch_summaries": {s: res_by_strat[s]["branch_row"] for s in STRATEGIES},
            "branch_trajectories": {s: res_by_strat[s]["trajectories"] for s in STRATEGIES},
            "branch_sync_events": {s: res_by_strat[s]["sync_events"] for s in STRATEGIES},
        }
        cjson_dir = os.path.join(output_dir, "cases_json")
        os.makedirs(cjson_dir, exist_ok=True)
        with open(os.path.join(cjson_dir, f"{snapshot_id}.json"), "w", encoding="utf-8") as jf:
            json.dump(bundle_json, jf, indent=2)

        # Save lightweight compressed masks for Fig 6 paired trajectory overlay when needed (or all premature + key maps)
        is_fig6_cand = (
            a_prem
            or (case_meta["map_name"] in ("val_00277", "val_00278", "test_00063", "val_00115"))
        )
        if is_fig6_cand:
            masks_dir = os.path.join(output_dir, "cases_masks")
            os.makedirs(masks_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(masks_dir, f"{snapshot_id}.npz"),
                ground_truth=env_tc_only.ground_truth.astype(np.uint8),
                host_belief_Tc=env_tc_only.robot_beliefs[host_id].astype(np.uint8),
                union_belief_Tc=env_tc_only._team_union_belief.astype(np.uint8),
                **{f"{s}_scan": res_by_strat[s]["scan_mask"] for s in STRATEGIES},
                **{f"{s}_sync": res_by_strat[s]["sync_mask"] for s in STRATEGIES},
                **{f"{s}_mate": res_by_strat[s]["teammate_gen_mask"] for s in STRATEGIES},
                **{f"{s}_belief": res_by_strat[s]["final_belief"].astype(np.uint8) for s in STRATEGIES},
                **{f"{s}_union": res_by_strat[s]["final_union"].astype(np.uint8) for s in STRATEGIES},
            )

    return {
        "snapshot_id": snapshot_id,
        "triggered_closure": True,
        "episode_rows": [ep_row],
        "branch_rows": branch_rows,
        "step_rows": step_rows,
        "replay_rows": replay_rows,
    }


# ---------------------------------------------------------------------------
# Cohort Builders & Incremental Writers
# ---------------------------------------------------------------------------


def _append_rows(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    need_hdr = (not os.path.isfile(path)) or (os.path.getsize(path) == 0)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if need_hdr:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def build_stage_tasks(
    stage: str,
    csv_path: str,
    n_repeats: int = 5,
    mode_override: Optional[str] = None,
    regimes_filter: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Construct list of task dicts cleanly partitioned by stage & Round-1 seen/unseen tags."""
    with open(csv_path, "r", encoding="utf-8") as f:
        csv_lookup = {(r["config"], r["regime"], int(r["seed_idx"])): r for r in csv.DictReader(f)}

    seen_maps_r1 = {m["map_name"] for m, _ in load_cohort_and_scenarios(csv_path)}
    scenarios_all = build_eval_scenarios(n_seeds=30, base_seed=4200)
    sc_by_idx = {int(sc["seed_idx"]): sc for sc in scenarios_all}

    def _make_meta(cfg: str, reg: str, sid: int, tag: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        sc = copy.deepcopy(sc_by_idx[sid])
        sc["building"] = None
        csv_r = csv_lookup.get((cfg, reg, sid), {})
        cid = f"{cfg.replace('-', '')}_{reg}_s{sid}_{sc['map_name']}"
        meta = {
            "case_id": cid,
            "config": cfg,
            "regime": reg,
            "seed_idx": int(sid),
            "seed": int(sc["seed"]),
            "map_name": sc["map_name"],
            "n_agent": int(sc["n_agent"]),
            "max_steps": int(sc["max_steps"]),
            "cohort_tag": tag,
            "csv_host_explored_rate": float(csv_r["host_explored_rate"]) if csv_r else -1.0,
            "csv_premature_closure": csv_r.get("premature_closure", "unknown"),
        }
        return meta, sc

    tasks: List[Dict[str, Any]] = []
    if stage == "smoke":
        for cfg, reg, sid, tag in [
            ("Heuristic-FS", "ideal", 11, "smoke"),
            ("Ours", "range_8m_blackout30", 25, "smoke"),
        ]:
            meta, sc = _make_meta(cfg, reg, sid, tag)
            rm = "controlled" if cfg == "Heuristic-FS" else (mode_override or "controlled")
            tasks.append({"meta": meta, "scenario": sc, "trial_id": 1, "replay_mode": rm, "seen": sc["map_name"] in seen_maps_r1, "subdir": "smoke"})

    elif stage == "primary":
        for cfg, reg, sid, tag in DEFAULT_COHORT_SPECS:
            meta, sc = _make_meta(cfg, reg, sid, f"primary_{tag}")
            rm = mode_override or ("controlled")
            tasks.append({"meta": meta, "scenario": sc, "trial_id": 1, "replay_mode": rm, "seen": sc["map_name"] in seen_maps_r1, "subdir": "primary_cohort"})

    elif stage == "repeated":
        for cfg, reg, sid, tag in FOCUS_REPEATED_SPECS:
            for t in range(1, int(n_repeats) + 1):
                meta, sc = _make_meta(cfg, reg, sid, tag)
                rm = mode_override or "async"
                tasks.append({"meta": meta, "scenario": sc, "trial_id": t, "replay_mode": rm, "seen": sc["map_name"] in seen_maps_r1, "subdir": "repeated_trials"})

    elif stage in ("heldout", "full"):
        target_regs = list(regimes_filter or ["ideal", "range_25m", "range_12m_drop50", "range_8m_blackout30"])
        for reg in target_regs:
            for sid in range(30):
                sc_tmp = sc_by_idx[sid]
                is_seen = sc_tmp["map_name"] in seen_maps_r1
                if stage == "heldout" and is_seen:
                    continue
                tag = "heldout_unseen" if not is_seen else "full_eval_seen"
                meta, sc = _make_meta("Ours", reg, sid, tag)
                rm = mode_override or "controlled"
                tasks.append({"meta": meta, "scenario": sc, "trial_id": 1, "replay_mode": rm, "seen": is_seen, "subdir": "heldout_validation"})

    return tasks


def _worker_exec(item: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    policy_net = _load_fs_policy(item["checkpoint"])
    base_llm: Optional[LLMSlowPlanner] = None
    if item["meta"]["config"] != "Heuristic-FS":
        spec = LLM_ABLATION_SPECS[item["meta"]["config"]]
        base_llm = LLMSlowPlanner(
            base_url=item["vllm_url"],
            model_name=item["vllm_model"],
            timeout_sec=45.0,
            temperature=0.0,
            max_tokens=420,
            allow_rendezvous=bool(spec["allow_rendezvous"]),
            allow_closure_rdv=bool(spec["allow_closure_rdv"]),
            use_forecast_mode_mod=bool(spec["use_forecast_mode_mod"]),
            use_guided_json=True,
            enable_tom_packet=True,
        )
    try:
        out_sub = os.path.join(item["output_dir"], item["subdir"])
        return run_single_validation_case(
            case_meta=item["meta"],
            scenario=item["scenario"],
            policy_net=policy_net,
            base_llm=base_llm,
            output_dir=out_sub,
            replay_mode=item["replay_mode"],
            trial_id=item["trial_id"],
            seen_in_round1=item["seen"],
            greedy=True,
            verify_aa_replay=bool(item["verify_aa"]),
            save_case_bundle=bool(item["save_bundles"]),
        )
    finally:
        if base_llm is not None:
            base_llm._loop_thread.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-2 Equal-Time-Budget Closure Validation Runner")
    parser.add_argument("--stage", type=str, required=True, choices=["smoke", "primary", "repeated", "heldout", "full"])
    parser.add_argument("--mode", type=str, default=None, choices=["controlled", "async"])
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--csv-path", type=str, default=os.path.join(_PROJECT_ROOT, "results_v2", "eval_episodes.csv"))
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"))
    parser.add_argument("--output-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_validation"))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--regimes", nargs="+", default=None)
    parser.add_argument("--case-ids", nargs="+", default=None)
    parser.add_argument("--no-aa-check", action="store_true")
    parser.add_argument("--no-bundles", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    raw_tasks = build_stage_tasks(
        stage=args.stage,
        csv_path=args.csv_path,
        n_repeats=args.n_repeats,
        mode_override=args.mode,
        regimes_filter=args.regimes,
    )
    if args.case_ids:
        raw_tasks = [t for t in raw_tasks if any(t["meta"]["case_id"].startswith(p) for p in args.case_ids)]

    sub_name = raw_tasks[0]["subdir"] if raw_tasks else args.stage
    sub_dir = os.path.join(args.output_dir, sub_name)
    ep_csv = os.path.join(sub_dir, "episode_summary.csv")
    br_csv = os.path.join(sub_dir, "branch_results.csv")
    st_csv = os.path.join(sub_dir, "step_measurements.csv")
    rp_csv = os.path.join(sub_dir, "replay_consistency.csv")

    done_snaps: Set[str] = set()
    if args.resume and os.path.isfile(ep_csv):
        with open(ep_csv, "r", encoding="utf-8") as f:
            done_snaps = {r["snapshot_id"] for r in csv.DictReader(f)}
        print(f"[val] Resuming {args.stage}: {len(done_snaps)} snapshots already done.", flush=True)

    pending = [
        t for t in raw_tasks
        if f"{t['meta']['case_id']}__{t['replay_mode']}__t{t['trial_id']}" not in done_snaps
    ]
    if not pending:
        print(f"[val] Stage {args.stage}: nothing left to run.", flush=True)
        return

    needs_llm = any(t["meta"]["config"] != "Heuristic-FS" for t in pending)
    served_model = _check_vllm_health(args.vllm_url, args.vllm_model) if needs_llm else args.vllm_model
    print(f"[val] Stage={args.stage} pending={len(pending)} workers={args.workers} model={served_model}", flush=True)

    work_items = [
        {
            **t,
            "checkpoint": args.checkpoint,
            "output_dir": args.output_dir,
            "vllm_url": args.vllm_url,
            "vllm_model": served_model,
            "verify_aa": (not args.no_aa_check) and (t["replay_mode"] == "controlled"),
            "save_bundles": (not args.no_bundles),
        }
        for t in pending
    ]

    t_all = time.perf_counter()
    if args.workers <= 1:
        policy_net = _load_fs_policy(args.checkpoint)
        base_llm = None
        if needs_llm:
            spec = LLM_ABLATION_SPECS["Ours"]
            base_llm = LLMSlowPlanner(
                base_url=args.vllm_url,
                model_name=served_model,
                timeout_sec=45.0,
                temperature=0.0,
                max_tokens=420,
                allow_rendezvous=bool(spec["allow_rendezvous"]),
                allow_closure_rdv=bool(spec["allow_closure_rdv"]),
                use_forecast_mode_mod=bool(spec["use_forecast_mode_mod"]),
                use_guided_json=True,
                enable_tom_packet=True,
            )
        try:
            for idx, item in enumerate(work_items, 1):
                res = run_single_validation_case(
                    case_meta=item["meta"],
                    scenario=item["scenario"],
                    policy_net=policy_net,
                    base_llm=base_llm,
                    output_dir=sub_dir,
                    replay_mode=item["replay_mode"],
                    trial_id=item["trial_id"],
                    seen_in_round1=item["seen"],
                    greedy=True,
                    verify_aa_replay=bool(item["verify_aa"]),
                    save_case_bundle=bool(item["save_bundles"]),
                )
                _append_rows(ep_csv, EPISODE_SUMMARY_FIELDS, res["episode_rows"])
                _append_rows(br_csv, BRANCH_RESULTS_FIELDS, res["branch_rows"])
                _append_rows(st_csv, STEP_MEAS_FIELDS, res["step_rows"])
                _append_rows(rp_csv, REPLAY_CONSISTENCY_FIELDS, res["replay_rows"])
                _log_done(idx, len(work_items), res)
        finally:
            if base_llm is not None:
                base_llm._loop_thread.close()
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
            futs = {ex.submit(_worker_exec, it): it for it in work_items}
            done_cnt = 0
            for fut in as_completed(futs):
                done_cnt += 1
                res = fut.result()
                _append_rows(ep_csv, EPISODE_SUMMARY_FIELDS, res["episode_rows"])
                _append_rows(br_csv, BRANCH_RESULTS_FIELDS, res["branch_rows"])
                _append_rows(st_csv, STEP_MEAS_FIELDS, res["step_rows"])
                _append_rows(rp_csv, REPLAY_CONSISTENCY_FIELDS, res["replay_rows"])
                _log_done(done_cnt, len(work_items), res)

    print(f"[val] Finished stage={args.stage} in {time.perf_counter() - t_all:.1f}s -> {sub_dir}", flush=True)


def _log_done(idx: int, total: int, res: Dict[str, Any]) -> None:
    ep = res["episode_rows"][0]
    rp_s = ""
    if res["replay_rows"]:
        rp = res["replay_rows"][0]
        rp_s = f" A->A_ok={rp['all_exact_parity']}"
    print(
        f"[{idx}/{total}] {res['snapshot_id']} | T_c={ep['T_c']} A={ep['baseline_termination_reason']} "
        f"host={ep['baseline_host_exp']*100:.2f}% union={ep['team_union_explored_rate_Tc']*100:.2f}%@Tc{rp_s}",
        flush=True,
    )
    for b in res["branch_rows"]:
        print(
            f"   {b['strategy']:12s}: {b['termination_reason']:32s} host={b['official_host_explored_rate']*100:.2f}% "
            f"(+{b['host_delta_pp']:.2f}pp: scan={b['host_scan_new_px']}px sync={b['host_sync_new_px']}px) "
            f"d_steps={b['delta_steps_vs_A']:+d} d_bits={b['delta_comm_bits_vs_A']:+d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
