"""Ray + SAC Fast-RL Training Loop for Bandlimit_fast_slow (R2).

Strictly zero LLM calls: runs MockSlowPlanner + RewardShaper + FastSlowEnv.
Uses 1-thread CPU Ray rollout workers + 1 global GPU SAC learner (< 3 GiB VRAM).
"""

from __future__ import annotations

import os

# Must be set before importing numpy / torch / ray to avoid 256-core thread contention
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")

import argparse
import csv
import math
import random
import shutil
import sys
import tempfile
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import ray
import torch
import torch.nn as nn
import torch.optim as optim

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
    SCENARIO_DIRECTIVES,
    ScenarioDirective,
    get_default_team_roles,
)
from env.fs_env import FastSlowEnv  # noqa: E402
from maps.procthor_adapter import ProcTHORBuilding, load_procthor_pool  # noqa: E402
from model.attention_net import (  # noqa: E402
    AttentionPolicyNet,
    AttentionQNet,
    warm_start_from_ir2_checkpoint,
)
from planner.mock_slow_planner import (  # noqa: E402
    MockSlowPlanner,
    SlowPlan,
    _accessible_and_blocked,
    _astar_community_path,
    _dijkstra_all,
    _effective_node_frontiers,
    _extract_communities_and_adj,
    _has_unsynced_peer,
    _nearest_community,
    _parse_teammate_beliefs,
    _select_bridge_hub,
)
from train_and_eval.reward_shaper import RewardShaper  # noqa: E402


def _resolve_directive(
    mission_directive: Optional[Union[str, ScenarioDirective]],
) -> Optional[ScenarioDirective]:
    if isinstance(mission_directive, ScenarioDirective):
        return mission_directive
    if isinstance(mission_directive, str) and mission_directive.strip():
        key = mission_directive.strip().upper()
        if key in SCENARIO_DIRECTIVES:
            return SCENARIO_DIRECTIVES[key]
    return None


class _CurriculumSlowPlanner(MockSlowPlanner):
    """Training-only MockSlowPlanner variant for ProcTHOR & Dungeon curriculum.

    Exercises heterogeneous clearance safety, ScenarioDirective (A/B/C), all 3 fast
    behaviors (BACKBONE_FAST/BALANCED_SWEEP/THOROUGH_CLOSURE), confidence variation
    [0.55, 1.0], bilateral RENDEZVOUS, CLOSURE_RDV, and distant-target traversals
    with strictly zero LLM calls.
    """

    def __init__(
        self,
        rng_seed: int = 0,
        distant_prob: float = 0.35,
        bilateral_rdv_prob: float = 0.50,
        mission_directive: Optional[Union[str, ScenarioDirective]] = None,
        team_roles: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(rng_seed=rng_seed, **kwargs)
        self.distant_prob = float(distant_prob)
        self.bilateral_rdv_prob = float(bilateral_rdv_prob)
        self.directive: Optional[ScenarioDirective] = _resolve_directive(mission_directive)
        self.team_roles: List[str] = list(team_roles) if team_roles is not None else []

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
        if self.directive is not None:
            did = str(self.directive.directive_id).upper()
            if did == "A":
                probs = [0.55, 0.25, 0.20]
            elif did == "C":
                probs = [0.20, 0.35, 0.45]
            else:
                probs = [0.35, 0.35, 0.30]
            if selected_cids and selected_cids[0] in communities:
                lead = communities[selected_cids[0]]
                rt = str(lead.get("dominant_room_type", "UNKNOWN"))
                exits = int(lead.get("exit_degree", 0))
                if rt in ("CORRIDOR", "LIVING_HALL") or exits >= 3:
                    probs = [min(0.70, probs[0] + 0.10), max(0.15, probs[1] - 0.05), max(0.15, probs[2] - 0.05)]
                elif rt in ("BEDROOM", "BATHROOM", "UTILITY_STORAGE"):
                    probs = [max(0.15, probs[0] - 0.10), probs[1], min(0.60, probs[2] + 0.10)]
            total = sum(probs)
            probs = [p / total for p in probs]
            return str(self.rng.choice(["BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"], p=probs))
        return super()._sample_curriculum_behavior(mode, selected_cids, communities)

    def _compute_priority_cids(
        self,
        accessible_cids: Sequence[int],
        communities: Dict[int, Dict[str, Any]],
    ) -> List[int]:
        if self.directive is None or not self.directive.priority_room_types:
            return []
        prio_types = {str(r).upper() for r in self.directive.priority_room_types}
        return [
            int(c)
            for c in accessible_cids
            if str(communities[c].get("dominant_room_type", "")).upper() in prio_types
        ][:4]

    def _cache_plan(self, robot_id: int, plan: SlowPlan, step: int, prio_cids: List[int]) -> SlowPlan:
        setattr(plan, "zone_priority_cids", list(prio_cids))
        t_plan = int(self.rng.integers(self.replan_interval_range[0], self.replan_interval_range[1] + 1))
        self._robot_state[robot_id] = {"plan": plan, "next_replan_step": int(step) + t_plan}
        return plan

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
        **kwargs: Any,
    ) -> SlowPlan:
        del kwargs
        plan = super().plan(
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
        communities, adj = _extract_communities_and_adj(community_graph)
        if not communities:
            return plan

        pos_xy = (float(own_pos[0]), float(own_pos[1]))
        curr_cid = _nearest_community(pos_xy, communities)
        accessible_cids, blocked_cids = _accessible_and_blocked(
            communities, robot_clearance, curr_cid=curr_cid, adj=adj
        )
        accessible_set = set(accessible_cids)
        prio_cids = self._compute_priority_cids(accessible_cids, communities)

        if plan.mode != "EXPLORE":
            return self._cache_plan(robot_id, plan, step, prio_cids)

        rdv_allowed = bool(allow_rendezvous and not is_ideal_comm)
        teammate_list, _, _ = _parse_teammate_beliefs(
            teammate_beliefs, robot_id=robot_id, communities=communities, step=step
        )
        eff_valid_fr: Optional[int] = (
            int(valid_fr)
            if valid_fr is not None
            else (int(local_frontier_cnt) if local_frontier_cnt is not None else None)
        )
        has_unsynced_peer = _has_unsynced_peer(teammate_list, step=step, stale_lag=stale_lag)

        # 1) Closure RDV fallback if valid_fr == 0 (even before next topo refresh)
        if rdv_allowed and eff_valid_fr == 0 and teammate_list and (stale_lag is None or has_unsynced_peer):
            best_tm = max(
                teammate_list,
                key=lambda tb: (
                    1.0 if tb.get("mode_norm") in ("CLOSURE_RDV", "RENDEZVOUS") else 0.0,
                    float(tb.get("unsynced_gain_lvl", 0)),
                    -float(tb.get("age_steps", 0)),
                ),
            )
            hub_cid = int(
                _select_bridge_hub(
                    curr_cid, best_tm.get("matched_cid"), communities, adj, blocked_cids, accessible_cids=accessible_cids
                )
            )
            cid_path = _astar_community_path(curr_cid, hub_cid, communities, adj, blocked_cids=blocked_cids)
            macro_path = [communities[c]["centroid"] for c in cid_path if c in communities] or [
                communities[hub_cid]["centroid"]
            ]
            cls_plan = SlowPlan(
                mode="CLOSURE_RDV",
                target_sequence=[hub_cid],
                rendezvous_hub=hub_cid,
                predicted_teammate_cleared=plan.predicted_teammate_cleared,
                switch_to_rdv_after_first_comm=False,
                reason_summary=f"curriculum_closure_rdv: hub={hub_cid}",
                macro_path=macro_path,
                created_step=int(step),
                fast_behavior="THOROUGH_CLOSURE",
                guidance_confidence=float(np.clip(self.rng.uniform(0.55, 1.0), 0.2, 1.0)),
            )
            return self._cache_plan(robot_id, cls_plan, step, prio_cids)

        # 2) Bilateral active RENDEZVOUS response when a peer is actively seeking sync
        if rdv_allowed and teammate_list:
            rdv_peers = [
                tb
                for tb in teammate_list
                if tb.get("mode_norm") in ("RENDEZVOUS", "CLOSURE_RDV") and int(tb.get("age_steps", 0)) <= 12
            ]
            if rdv_peers and float(self.rng.random()) < self.bilateral_rdv_prob:
                best_peer = max(
                    rdv_peers,
                    key=lambda tb: (
                        float(tb.get("unsynced_gain_lvl", 0)),
                        -float(tb.get("age_steps", 0)),
                    ),
                )
                tm_cid = best_peer.get("matched_cid")
                if tm_cid is not None and int(tm_cid) in accessible_set:
                    hub_cid = int(tm_cid)
                else:
                    hub_cid = int(
                        _select_bridge_hub(
                            curr_cid, tm_cid, communities, adj, blocked_cids, accessible_cids=accessible_cids
                        )
                    )
                cid_path = _astar_community_path(curr_cid, hub_cid, communities, adj, blocked_cids=blocked_cids)
                macro_path = [communities[c]["centroid"] for c in cid_path if c in communities] or [
                    communities[hub_cid]["centroid"]
                ]
                rdv_plan = SlowPlan(
                    mode="RENDEZVOUS",
                    target_sequence=[hub_cid],
                    rendezvous_hub=hub_cid,
                    predicted_teammate_cleared=plan.predicted_teammate_cleared,
                    switch_to_rdv_after_first_comm=False,
                    reason_summary=f"curriculum_bilateral_rdv: hub={hub_cid}",
                    macro_path=macro_path,
                    created_step=int(step),
                    fast_behavior=self._sample_curriculum_behavior("RENDEZVOUS", [hub_cid], communities),
                    guidance_confidence=float(np.clip(self.rng.uniform(0.55, 1.0), 0.2, 1.0)),
                )
                return self._cache_plan(robot_id, rdv_plan, step, prio_cids)

        # 3) Clearance-safe distant-target corridor traversal (never routes light robots into heavy_only)
        if (
            (eff_valid_fr is None or eff_valid_fr > 0)
            and float(self.rng.random()) < self.distant_prob
            and len(accessible_cids) >= 3
        ):
            geo_dists, _ = _dijkstra_all(curr_cid, communities, adj, blocked_cids=blocked_cids)
            has_vfr = any(int(c.get("valid_frontier_count") or 0) > 0 for c in communities.values())
            far_frontiers = [
                cid
                for cid in accessible_cids
                if _effective_node_frontiers(communities, cid, valid_fr=valid_fr, has_vfr=has_vfr) > 0
                and geo_dists.get(cid, 0.0) >= 180.0
            ]
            if far_frontiers:
                if self.directive is not None and self.directive.priority_room_types:
                    prio_types = {str(r).upper() for r in self.directive.priority_room_types}
                    prio_far = [
                        c
                        for c in far_frontiers
                        if str(communities[c].get("dominant_room_type", "")).upper() in prio_types
                    ]
                    if prio_far and float(self.rng.random()) < 0.60:
                        far_frontiers = prio_far
                far_frontiers.sort(key=lambda c: geo_dists.get(c, 0.0), reverse=True)
                chosen_cid = int(far_frontiers[int(self.rng.integers(0, min(3, len(far_frontiers))))])
                cid_path = _astar_community_path(curr_cid, chosen_cid, communities, adj, blocked_cids=blocked_cids)
                macro_path = [communities[c]["centroid"] for c in cid_path if c in communities]
                if macro_path:
                    is_residual_pocket = (
                        (valid_fr is not None and 0 < int(valid_fr) <= 16)
                        or (valid_fr is None and plan.fast_behavior == "THOROUGH_CLOSURE")
                    )
                    fast_beh = (
                        "THOROUGH_CLOSURE"
                        if is_residual_pocket
                        else self._sample_curriculum_behavior("EXPLORE", [chosen_cid], communities)
                    )
                    distant_plan = SlowPlan(
                        mode="EXPLORE",
                        target_sequence=[chosen_cid],
                        rendezvous_hub=None,
                        predicted_teammate_cleared=plan.predicted_teammate_cleared,
                        switch_to_rdv_after_first_comm=False,
                        reason_summary=f"curriculum_distant: cid={chosen_cid}",
                        macro_path=macro_path,
                        created_step=int(step),
                        fast_behavior=fast_beh,
                        guidance_confidence=float(np.clip(self.rng.uniform(0.55, 1.0), 0.2, 1.0)),
                    )
                    return self._cache_plan(robot_id, distant_plan, step, prio_cids)

        return self._cache_plan(robot_id, plan, step, prio_cids)


CSV_FIELDS = [
    "episode",
    "stage",
    "n_agent",
    "map_dir",
    "map_name",
    "comm_regime",
    "steps",
    "explored_rate",
    "host_explored_rate",
    "mean_ind_explored_rate",
    "min_ind_explored_rate",
    "decentralized_done",
    "host_99_success",
    "premature_closure",
    "steps_to_host_closure",
    "reward",
    "max_travel_dist",
    "mean_travel_dist",
    "overlap_ratio",
    "steps_to_95_coverage",
    "bits_per_step",
    "llm_calls",
    "policy_loss",
    "q_loss",
    "entropy",
    "log_alpha",
    "rollout_wall_s",
    "elapsed_wall_s",
]


def _list_maps(rel_dir: str) -> List[str]:
    full = os.path.join(_PROJECT_ROOT, rel_dir)
    if not os.path.isdir(full):
        return []
    return sorted(
        os.path.join(full, f)
        for f in os.listdir(full)
        if f.lower().endswith((".png", ".jpg", ".bmp"))
    )


def _select_curriculum_spec(
    episode_idx: int,
    total_episodes: int,
    stage_a_frac: float,
    rng: random.Random,
    stage_a_pools: Optional[Sequence[Tuple[str, List[str]]]] = None,
    stage_b_pools: Optional[Sequence[Tuple[str, List[str]]]] = None,
    dataset: str = "procthor",
    procthor_meta: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Choose curriculum stage, map/house index, robot roles/directive, max_steps, and comm regime."""
    stage_a_end = int(round(total_episodes * stage_a_frac))
    is_stage_a = episode_idx <= stage_a_end
    stage = "stage_a" if is_stage_a else "stage_b"

    if dataset == "procthor":
        if not procthor_meta:
            raise ValueError("procthor_meta must be non-empty when dataset='procthor'")
        small_pool = [m for m in procthor_meta if int(m["num_rooms"]) <= 6 and int(m["map_w"]) <= 550]
        if is_stage_a:
            chosen = rng.choice(small_pool if small_pool else procthor_meta)
            n_agent = rng.choice([3, 4])
            max_steps = 200
            regime = "ideal" if rng.random() < 0.70 else "range_25m"
            team_roles = list(get_default_team_roles(n_agent))
        else:
            chosen = rng.choice(procthor_meta)
            n_agent = rng.choice([4, 5])
            max_steps = 260 if int(chosen["map_w"]) <= 550 else 360
            u = rng.random()
            if u < 0.25:
                regime = "ideal"
            elif u < 0.55:
                regime = "range_25m"
            elif u < 0.80:
                regime = "range_12m_drop50"
            else:
                regime = "range_8m_blackout30"
            team_roles = list(get_default_team_roles(n_agent))
            if rng.random() < 0.50:
                rng.shuffle(team_roles)

        directive = rng.choice(["A", "B", "C"])
        return {
            "dataset": "procthor",
            "stage": stage,
            "pool_name": f"procthor/rooms_{int(chosen['num_rooms'])}_{int(chosen['map_w'])}",
            "pool_idx": int(chosen["pool_idx"]),
            "house_id": str(chosen["house_id"]),
            "n_agent": n_agent,
            "max_steps": max_steps,
            "regime": regime,
            "team_roles": team_roles,
            "mission_directive": directive,
        }

    # Backward-compatible DungeonMaps curriculum
    a_pools = list(stage_a_pools or ())
    b_pools = list(stage_b_pools or ())
    if is_stage_a:
        pools = [(name, paths) for name, paths in a_pools if paths]
        if not pools:
            pools = [(name, paths) for name, paths in b_pools if paths]
        pool_name, paths = rng.choice(pools)
        map_path = rng.choice(paths)
        n_agent = rng.choice([3, 4])
        max_steps = 160
        regime = "ideal" if rng.random() < 0.70 else "range_25m"
    else:
        pools = [(name, paths) for name, paths in b_pools if paths]
        if not pools:
            pools = [(name, paths) for name, paths in a_pools if paths]
        pool_name, paths = rng.choice(pools)
        map_path = rng.choice(paths)
        n_agent = rng.choice([4, 5])
        max_steps = 260 if ("complex" in pool_name or "difficult" in pool_name) else 196
        u = rng.random()
        if u < 0.30:
            regime = "ideal"
        elif u < 0.60:
            regime = "range_25m"
        elif u < 0.80:
            regime = "range_12m_drop50"
        else:
            regime = "range_8m_blackout30"

    return {
        "dataset": "dungeon",
        "stage": stage,
        "pool_name": pool_name,
        "map_path": map_path,
        "n_agent": n_agent,
        "max_steps": max_steps,
        "regime": regime,
    }


@ray.remote(num_cpus=1, num_gpus=0, max_restarts=3, max_task_retries=2)
class FastRLRolloutWorker:
    """CPU-only Ray actor running decentralized FastSlowEnv rollouts."""

    def __init__(
        self,
        worker_id: int,
        base_seed: int = 2026,
        distant_prob: float = 0.35,
        done_explored_thresh: float = 0.99,
        dataset: str = "procthor",
        procthor_split: str = "train",
        procthor_min_rooms: int = 4,
        procthor_limit: int = 120,
    ) -> None:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        torch.set_num_threads(1)

        self.worker_id = int(worker_id)
        self.base_seed = int(base_seed)
        self.distant_prob = float(distant_prob)
        self.done_explored_thresh = float(done_explored_thresh)
        self.dataset = str(dataset)
        self.policy_net = AttentionPolicyNet(
            node_input_dim=NODE_INPUT_DIM,
            embedding_dim=EMBEDDING_DIM,
            co_feature_dim=CO_FEATURE_DIM,
            k_size=K_SIZE,
            max_teammates=MAX_TEAMMATES,
        )
        self.policy_net.eval()
        self.fs_config = FSConfig()
        self.reward_shaper = RewardShaper(config=self.fs_config.reward)
        self.procthor_pool: List[ProcTHORBuilding] = (
            load_procthor_pool(
                split=procthor_split,
                min_rooms=procthor_min_rooms,
                limit=procthor_limit,
            )
            if self.dataset == "procthor"
            else []
        )

    def rollout(
        self,
        policy_weights: Dict[str, torch.Tensor],
        episode_spec: Dict[str, Any],
        episode_idx: int,
        explore_eps: float = 0.0,
    ) -> Dict[str, Any]:
        self.policy_net.load_state_dict(policy_weights)
        self.policy_net.eval()

        ep_seed = self.base_seed + episode_idx * 31 + self.worker_id
        directive = episode_spec.get("mission_directive")
        team_roles = episode_spec.get("team_roles")
        slow_planner = _CurriculumSlowPlanner(
            rng_seed=ep_seed,
            distant_prob=self.distant_prob,
            d0=120.0,
            mission_directive=directive,
            team_roles=team_roles,
        )
        env_kwargs: Dict[str, Any] = {
            "n_agent": int(episode_spec["n_agent"]),
            "regime": str(episode_spec["regime"]),
            "fs_config": self.fs_config,
            "max_steps": int(episode_spec["max_steps"]),
            "seed": ep_seed,
            "slow_planner": slow_planner,
            "reward_shaper": self.reward_shaper,
            "enable_reward_shaping": True,
            "fast_rl_mode": True,
            "enable_tom_packet": True,
            "enable_slow_rdv": True,
            "enable_reconnect_refl": True,
            "enable_lipschitz_portal": True,
            "done_explored_thresh": self.done_explored_thresh,
            "topo_update_interval": 5,
            "record_history": False,
        }
        if episode_spec.get("dataset", self.dataset) == "procthor":
            building = self.procthor_pool[int(episode_spec["pool_idx"])]
            env_kwargs.update(
                {
                    "building": building,
                    "team_roles": team_roles,
                    "mission_directive": directive,
                    "enable_surprise_comm": True,
                    "packet_bits": 32,
                }
            )
        else:
            env_kwargs["map_path"] = str(episode_spec["map_path"])

        env = FastSlowEnv(**env_kwargs)
        res = env.run_episode(
            policy_net=self.policy_net,
            greedy=False,
            device="cpu",
            collect_experience=True,
            explore_eps=float(explore_eps),
        )
        metrics = res["metrics"]
        assert int(metrics.get("llm_calls", 0)) == 0, f"Unexpected LLM calls in RL rollout: {metrics.get('llm_calls')}"
        metrics["stage"] = episode_spec["stage"]
        metrics["map_dir"] = episode_spec["pool_name"]
        metrics["comm_regime"] = episode_spec["regime"]

        # Pack replay tuples into compact trimmed stacked tensors (uint8 edge masks)
        # to reduce Ray Plasma IPC traffic by ~30x for 64-worker multi-thousand-ep runs.
        raw_buf = res["buffer"]
        packed_buf: Optional[List[torch.Tensor]] = None
        if raw_buf and len(raw_buf[0]) > 0:
            np_m = torch.stack(raw_buf[3], dim=0)
            nnp_m = torch.stack(raw_buf[14], dim=0)
            ep_max_n = max(1, int((np_m == 0).sum(dim=-1).max().item()))
            ep_max_nn = max(1, int((nnp_m == 0).sum(dim=-1).max().item()))
            packed_buf = []
            for slot in range(19):
                if slot == 0:
                    packed_buf.append(torch.stack([t[:ep_max_n, :] for t in raw_buf[0]], dim=0))
                elif slot == 3:
                    packed_buf.append(np_m[:, :, :ep_max_n].to(torch.uint8))
                elif slot == 5:
                    packed_buf.append(torch.stack([t[:ep_max_n, :ep_max_n].to(torch.uint8) for t in raw_buf[5]], dim=0))
                elif slot == 11:
                    packed_buf.append(torch.stack([t[:ep_max_nn, :] for t in raw_buf[11]], dim=0))
                elif slot == 14:
                    packed_buf.append(nnp_m[:, :, :ep_max_nn].to(torch.uint8))
                elif slot == 16:
                    packed_buf.append(torch.stack([t[:ep_max_nn, :ep_max_nn].to(torch.uint8) for t in raw_buf[16]], dim=0))
                else:
                    packed_buf.append(torch.stack(raw_buf[slot], dim=0))

        return {
            "worker_id": self.worker_id,
            "episode": int(episode_idx),
            "metrics": metrics,
            "packed_buffer": packed_buf,
        }


def _sac_update_step(
    policy_net: AttentionPolicyNet,
    q_net1: AttentionQNet,
    q_net2: AttentionQNet,
    target_q_net1: AttentionQNet,
    target_q_net2: AttentionQNet,
    log_alpha: torch.Tensor,
    policy_opt: optim.Optimizer,
    q1_opt: optim.Optimizer,
    q2_opt: optim.Optimizer,
    alpha_opt: optim.Optimizer,
    batch: List[torch.Tensor],
    device: torch.device,
    gamma: float,
    entropy_target: float,
    update_policy: bool = True,
    old_col_lr_ratio: float = 1.0,
    guide_reg_weight: float = 0.0,
    old_cols: Tuple[int, ...] = (0, 1, 2, 3, 5),
) -> Tuple[float, float, float]:
    (
        node_inputs,
        edge_inputs,
        current_index,
        node_padding_mask,
        edge_padding_mask,
        edge_mask,
        f_co_nbrs,
        coop_mask,
        action,
        reward,
        done,
        next_node_inputs,
        next_edge_inputs,
        next_current_index,
        next_node_padding_mask,
        next_edge_padding_mask,
        next_edge_mask,
        next_f_co_nbrs,
        next_coop_mask,
    ) = batch

    # Trim padding columns on CPU BEFORE PCIe transfer and cast uint8 masks on GPU.
    max_n = max(1, int((node_padding_mask == 0).sum(dim=-1).max().item()))
    max_nn = max(1, int((next_node_padding_mask == 0).sum(dim=-1).max().item()))

    node_inputs = node_inputs[:, :max_n, :].to(device, non_blocking=True)
    node_padding_mask = node_padding_mask[:, :, :max_n].to(device, non_blocking=True).long()
    edge_mask = edge_mask[:, :max_n, :max_n].to(device, non_blocking=True).float()

    next_node_inputs = next_node_inputs[:, :max_nn, :].to(device, non_blocking=True)
    next_node_padding_mask = next_node_padding_mask[:, :, :max_nn].to(device, non_blocking=True).long()
    next_edge_mask = next_edge_mask[:, :max_nn, :max_nn].to(device, non_blocking=True).float()

    edge_inputs = edge_inputs.to(device, non_blocking=True)
    current_index = current_index.to(device, non_blocking=True)
    edge_padding_mask = edge_padding_mask.to(device, non_blocking=True)
    f_co_nbrs = f_co_nbrs.to(device, non_blocking=True)
    coop_mask = coop_mask.to(device, non_blocking=True)
    action = action.to(device, non_blocking=True)
    reward = reward.to(device, non_blocking=True)
    done = done.to(device, non_blocking=True)
    next_edge_inputs = next_edge_inputs.to(device, non_blocking=True)
    next_current_index = next_current_index.to(device, non_blocking=True)
    next_edge_padding_mask = next_edge_padding_mask.to(device, non_blocking=True)
    next_f_co_nbrs = next_f_co_nbrs.to(device, non_blocking=True)
    next_coop_mask = next_coop_mask.to(device, non_blocking=True)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    alpha = log_alpha.exp().detach()

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            next_logp = policy_net(
                next_node_inputs,
                next_edge_inputs,
                next_current_index,
                next_node_padding_mask,
                next_edge_padding_mask,
                next_edge_mask,
                next_f_co_nbrs,
                next_coop_mask,
            )
            nq1 = target_q_net1(
                next_node_inputs,
                next_edge_inputs,
                next_current_index,
                next_node_padding_mask,
                next_edge_padding_mask,
                next_edge_mask,
                next_f_co_nbrs,
                next_coop_mask,
            )
            nq2 = target_q_net2(
                next_node_inputs,
                next_edge_inputs,
                next_current_index,
                next_node_padding_mask,
                next_edge_padding_mask,
                next_edge_mask,
                next_f_co_nbrs,
                next_coop_mask,
            )
        next_logp = next_logp.float()
        next_q = torch.min(nq1.float(), nq2.float())
        value_prime = torch.sum(
            next_logp.exp().unsqueeze(2) * (next_q - alpha * next_logp.unsqueeze(2)), dim=1
        ).unsqueeze(1)
        target_q = reward + gamma * (1.0 - done) * value_prime

    # Single forward pass through q_net1 / q_net2 reused for both critic loss and policy loss
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        q1_pred = q_net1(
            node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
        )
        q2_pred = q_net2(
            node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
        )
    q1_pred = q1_pred.float()
    q2_pred = q2_pred.float()
    min_q_detached = torch.min(q1_pred, q2_pred).detach()

    q1_act = torch.gather(q1_pred, 1, action)
    q2_act = torch.gather(q2_pred, 1, action)

    mse = nn.MSELoss()
    q1_loss = mse(q1_act, target_q.detach())
    q2_loss = mse(q2_act, target_q.detach())

    old_cols = tuple(int(c) for c in old_cols)
    damp_old = (old_col_lr_ratio < 0.999) and (len(old_cols) > 0)
    if damp_old:
        q1_w_old = q_net1.graph_encoder.initial_embedding.weight.data[:, old_cols].clone()
        q1_b_old = q_net1.graph_encoder.initial_embedding.bias.data.clone()
        q2_w_old = q_net2.graph_encoder.initial_embedding.weight.data[:, old_cols].clone()
        q2_b_old = q_net2.graph_encoder.initial_embedding.bias.data.clone()

    q1_opt.zero_grad()
    q1_loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net1.parameters(), max_norm=200.0)
    q1_opt.step()

    q2_opt.zero_grad()
    q2_loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net2.parameters(), max_norm=200.0)
    q2_opt.step()

    if damp_old:
        keep_frac = 1.0 - float(old_col_lr_ratio)
        with torch.no_grad():
            w1 = q_net1.graph_encoder.initial_embedding.weight.data
            w1[:, old_cols] = torch.lerp(w1[:, old_cols], q1_w_old, keep_frac)
            q_net1.graph_encoder.initial_embedding.bias.data.lerp_(q1_b_old, keep_frac)
            w2 = q_net2.graph_encoder.initial_embedding.weight.data
            w2[:, old_cols] = torch.lerp(w2[:, old_cols], q2_w_old, keep_frac)
            q_net2.graph_encoder.initial_embedding.bias.data.lerp_(q2_b_old, keep_frac)

    q_loss_mean = float(0.5 * (q1_loss.item() + q2_loss.item()))

    if not update_policy:
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                cur_logp = policy_net(
                    node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
                )
            cur_logp = cur_logp.float()
            neg_ent = (cur_logp * cur_logp.exp()).sum(dim=-1)
        return 0.0, q_loss_mean, float((-neg_ent).mean().item())

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logp = policy_net(
            node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
        )
    logp = logp.float()
    policy_loss = torch.sum(
        logp.exp().unsqueeze(2) * (alpha * logp.unsqueeze(2) - min_q_detached), dim=1
    ).mean()

    # Optional Macro-Path Support Consistency regularizer (training-only): breaks myopic IR2
    # prior lock-in at corridor junctions by encouraging probability mass onto macro-path
    # neighbors (b_j >= 0.25) while leaving SAC free to choose step length & frontier sweep.
    if guide_reg_weight > 0.0:
        bsz_cur = node_inputs.size(0)
        e_idx = edge_inputs.reshape(bsz_cur, -1).long().clamp(0, node_inputs.size(1) - 1)
        valid_e = edge_padding_mask.reshape(bsz_cur, -1) == 0
        nbr_vis = torch.gather(node_inputs[:, :, 2], 1, e_idx)
        nbr_b = torch.gather(node_inputs[:, :, 4], 1, e_idx)
        nbr_u = torch.gather(node_inputs[:, :, 3], 1, e_idx)
        nbr_dx = torch.gather(node_inputs[:, :, 0], 1, e_idx)
        nbr_dy = torch.gather(node_inputs[:, :, 1], 1, e_idx)
        nbr_d = torch.hypot(nbr_dx, nbr_dy)
        on_path = valid_e & (nbr_b >= 0.25)
        off_path = valid_e & (nbr_b < 0.10)
        # Prefer unvisited mid-range forward strides (20..75 px, vis=0) along the macro
        # path so the policy neither oscillates back to visited nodes nor chases 100px
        # backward express edges; clamp on_prob >= 0.05 to prevent outlier gradient spikes.
        node_valid = node_padding_mask.reshape(bsz_cur, -1) == 0
        node_d = torch.hypot(node_inputs[:, :, 0], node_inputs[:, :, 1])
        has_long_tail = (node_valid & (node_inputs[:, :, 4] >= 0.25) & (node_d >= 0.14)).any(dim=-1)
        stride_on_path = on_path & (nbr_d >= 0.020) & (nbr_d <= 0.075)
        unvis_stride = stride_on_path & (nbr_vis < 0.5) & (nbr_b >= 0.60)
        target_mask = torch.where(
            unvis_stride.any(dim=-1, keepdim=True),
            unvis_stride,
            torch.where(stride_on_path.any(dim=-1, keepdim=True), stride_on_path, on_path),
        )
        max_on_u = (nbr_u * on_path.float()).max(dim=-1).values
        max_off_u = (nbr_u * off_path.float()).max(dim=-1).values
        has_guidance = (
            has_long_tail
            & (valid_e & (nbr_b >= 0.85)).any(dim=-1)
            & off_path.any(dim=-1)
            & (max_on_u <= 1e-4)
            & (max_off_u < 0.18)
        )
        if has_guidance.any():
            on_prob = (logp.exp() * target_mask.float()).sum(dim=-1).clamp(min=0.05, max=1.0)
            guide_loss = (-torch.log(on_prob[has_guidance])).mean()
            small_decoy = has_guidance & (max_off_u > 1e-4)
            if small_decoy.any():
                guide_loss = guide_loss + 0.5 * (-torch.log(on_prob[small_decoy])).mean()
            policy_loss = policy_loss + float(guide_reg_weight) * guide_loss

    if damp_old:
        p_w_old = policy_net.graph_encoder.initial_embedding.weight.data[:, old_cols].clone()
        p_b_old = policy_net.graph_encoder.initial_embedding.bias.data.clone()

    policy_opt.zero_grad()
    policy_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=5.0)
    policy_opt.step()

    if damp_old:
        keep_frac = 1.0 - float(old_col_lr_ratio)
        with torch.no_grad():
            wp = policy_net.graph_encoder.initial_embedding.weight.data
            wp[:, old_cols] = torch.lerp(wp[:, old_cols], p_w_old, keep_frac)
            policy_net.graph_encoder.initial_embedding.bias.data.lerp_(p_b_old, keep_frac)

    neg_entropy = (logp * logp.exp()).sum(dim=-1)
    alpha_loss = -(log_alpha * (neg_entropy.detach() + entropy_target)).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    # Allow log_alpha to anneal down to -6.0 (matching IR2 Stage-2 sharp policy)
    with torch.no_grad():
        log_alpha.clamp_(-6.0, 0.5)

    return float(policy_loss.item()), q_loss_mean, float((-neg_entropy).mean().item())


def _build_differential_param_groups(
    net: nn.Module, lr: float, backbone_lr_scale: float
) -> List[Dict[str, Any]]:
    """Assign gentler LR to pretrained IR2 Transformer backbone vs new guidance/coop heads."""
    backbone_prefixes = (
        "graph_encoder.encoder.",
        "self_state_decoder.",
        "pointer.",
    )
    backbone_params: List[nn.Parameter] = []
    adapt_params: List[nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(backbone_prefixes):
            backbone_params.append(p)
        else:
            adapt_params.append(p)
    groups: List[Dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": float(lr) * float(backbone_lr_scale)})
    if adapt_params:
        groups.append({"params": adapt_params, "lr": float(lr)})
    return groups


def _collate_variable_graph_batch(
    replay_buffer: List[List[Optional[torch.Tensor]]],
    sample_idx: Sequence[int],
) -> List[torch.Tensor]:
    """Assemble a minibatch from trimmed variable-size graph tensors in O(B * max_n^2)."""
    b_sz = len(sample_idx)
    max_n = max(int(replay_buffer[0][idx].size(0)) for idx in sample_idx)
    max_nn = max(int(replay_buffer[11][idx].size(0)) for idx in sample_idx)

    node_in = torch.zeros((b_sz, max_n, NODE_INPUT_DIM), dtype=torch.float32)
    node_pad = torch.ones((b_sz, 1, max_n), dtype=torch.uint8)
    edge_m = torch.ones((b_sz, max_n, max_n), dtype=torch.uint8)

    n_node_in = torch.zeros((b_sz, max_nn, NODE_INPUT_DIM), dtype=torch.float32)
    n_node_pad = torch.ones((b_sz, 1, max_nn), dtype=torch.uint8)
    n_edge_m = torch.ones((b_sz, max_nn, max_nn), dtype=torch.uint8)

    for bi, idx in enumerate(sample_idx):
        t0 = replay_buffer[0][idx]
        ni = int(t0.size(0))
        node_in[bi, :ni, :] = t0
        node_pad[bi, :, :ni] = replay_buffer[3][idx]
        edge_m[bi, :ni, :ni] = replay_buffer[5][idx]

        t11 = replay_buffer[11][idx]
        nni = int(t11.size(0))
        n_node_in[bi, :nni, :] = t11
        n_node_pad[bi, :, :nni] = replay_buffer[14][idx]
        n_edge_m[bi, :nni, :nni] = replay_buffer[16][idx]

    batch: List[torch.Tensor] = []
    for slot in range(19):
        if slot == 0:
            batch.append(node_in)
        elif slot == 3:
            batch.append(node_pad)
        elif slot == 5:
            batch.append(edge_m)
        elif slot == 11:
            batch.append(n_node_in)
        elif slot == 14:
            batch.append(n_node_pad)
        elif slot == 16:
            batch.append(n_edge_m)
        else:
            batch.append(torch.stack([replay_buffer[slot][idx] for idx in sample_idx], dim=0))
    return batch


def _resolve_resume_best_score(resume_checkpoint: Optional[str], best_path: str) -> float:
    """Seed best_eval_score from an existing best checkpoint when resuming training."""
    if resume_checkpoint and os.path.exists(resume_checkpoint) and os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        return float(best_ckpt.get("best_score", -1e9))
    return -1e9


def train_fast_rl(
    episodes: int = 500,
    workers: int = 16,
    batch_size: int = 128,
    lr: float = 5e-5,
    gamma: float = 0.995,
    replay_size: int = 20000,
    min_buffer_size: int = 1000,
    updates_per_episode: int = 12,
    stage_a_frac: float = 0.50,
    seed: int = 2026,
    checkpoint_path: str = os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint.pth"),
    log_csv_path: str = os.path.join(_PROJECT_ROOT, "results_v2", "rl_training_log.csv"),
    resume_checkpoint: Optional[str] = None,
    append_log: bool = False,
    distant_prob: float = 0.35,
    reset_alpha: Optional[float] = None,
    warm_start_ir2: Optional[str] = None,
    warm_start_fs: Optional[str] = None,
    critic_warmup_eps: int = 0,
    backbone_lr_scale: float = 1.0,
    old_col_lr_ratio: float = 1.0,
    warmup_explore_eps: float = 0.22,
    save_interval: int = 80,
    done_explored_thresh: float = 0.99,
    guide_reg_weight: float = 0.0,
    dataset: str = "procthor",
    procthor_split: str = "train",
    procthor_min_rooms: int = 4,
    procthor_limit: int = 120,
) -> Dict[str, Any]:
    """Run Ray + SAC multi-stage curriculum Fast-RL training on ProcTHOR-10K or DungeonMaps."""
    dataset = str(dataset).strip().lower()
    if dataset not in ("procthor", "dungeon"):
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected 'procthor' or 'dungeon'.")

    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(os.path.dirname(log_csv_path), exist_ok=True)

    procthor_meta: List[Dict[str, Any]] = []
    stage_a_pools: List[Tuple[str, List[str]]] = []
    stage_b_pools: List[Tuple[str, List[str]]] = []
    if dataset == "procthor":
        # Load pool once to ensure .npz cache exists and extract lightweight metadata ONLY
        _pool = load_procthor_pool(
            split=procthor_split,
            min_rooms=procthor_min_rooms,
            limit=procthor_limit,
        )
        procthor_meta = [
            {
                "pool_idx": idx,
                "house_id": str(b.house_id),
                "num_rooms": int(b.num_rooms),
                "map_h": int(b.map_h),
                "map_w": int(b.map_w),
            }
            for idx, b in enumerate(_pool)
        ]
        del _pool
        if not procthor_meta:
            raise RuntimeError("Empty ProcTHOR training pool.")
    else:
        stage_a_pools = [
            ("train/easy", _list_maps(os.path.join("DungeonMaps", "train", "easy"))),
            ("generated/hybrid_gen", _list_maps(os.path.join("DungeonMaps", "generated", "hybrid_gen"))),
        ]
        stage_b_pools = [
            ("train/difficult", _list_maps(os.path.join("DungeonMaps", "train", "difficult"))),
            ("generated/complex_gen", _list_maps(os.path.join("DungeonMaps", "generated", "complex_gen"))),
        ]

    policy_net = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    q_net1 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    q_net2 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    target_q_net1 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    target_q_net2 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)

    start_ep_offset = 0
    wall_offset_s = 0.0
    log_alpha = torch.tensor([-2.0], dtype=torch.float32, device=device, requires_grad=True)
    old_cols: Tuple[int, ...] = tuple(range(8)) if dataset == "procthor" else (0, 1, 2, 3, 5)
    warm_start_src_dim = NODE_INPUT_DIM

    if resume_checkpoint and os.path.exists(resume_checkpoint):
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        policy_net.load_state_dict(ckpt["policy_model"])
        q_net1.load_state_dict(ckpt["q_net1_model"])
        q_net2.load_state_dict(ckpt["q_net2_model"])
        if reset_alpha is not None:
            with torch.no_grad():
                log_alpha.fill_(float(reset_alpha))
        elif "log_alpha" in ckpt:
            with torch.no_grad():
                log_alpha.copy_(ckpt["log_alpha"].to(device))
        start_ep_offset = int(ckpt.get("episode", 0)) if append_log else 0
        if "old_cols" in ckpt:
            old_cols = tuple(int(c) for c in ckpt["old_cols"])
        elif "warm_start_src_dim" in ckpt:
            old_cols = tuple(range(8)) if int(ckpt["warm_start_src_dim"]) >= 8 else (0, 1, 2, 3, 5)
        warm_start_src_dim = int(ckpt.get("warm_start_src_dim", warm_start_src_dim))
    elif warm_start_fs or warm_start_ir2:
        ws_path = warm_start_fs if warm_start_fs else warm_start_ir2
        if not os.path.exists(ws_path):
            raise FileNotFoundError(f"Warm-start checkpoint not found: {ws_path}")
        ws_stats = warm_start_from_ir2_checkpoint(
            policy_net=policy_net,
            q_net1=q_net1,
            q_net2=q_net2,
            ir2_checkpoint_path=ws_path,
            map_location=device,
            map_surplus_col=False,
        )
        warm_start_src_dim = int(ws_stats["src_input_dim"])
        old_cols = tuple(range(8)) if warm_start_src_dim >= 8 else (0, 1, 2, 3, 5)
        init_alpha = -3.0 if reset_alpha is None else float(reset_alpha)
        with torch.no_grad():
            log_alpha.fill_(init_alpha)
        ws_tag = "FS" if (warm_start_fs or warm_start_src_dim >= 8) else "IR2"
        print(
            f"[train_fast_rl] {ws_tag} warm-start loaded from {ws_path} "
            f"(src_dim={warm_start_src_dim}->{NODE_INPUT_DIM}, src_ep={ws_stats['source_episode']}, "
            f"old_cols={old_cols}, critic_warmup_eps={critic_warmup_eps}, backbone_lr_scale={backbone_lr_scale})",
            flush=True,
        )
    elif reset_alpha is not None:
        with torch.no_grad():
            log_alpha.fill_(float(reset_alpha))

    if backbone_lr_scale < 0.999:
        policy_opt = optim.Adam(_build_differential_param_groups(policy_net, lr, backbone_lr_scale))
        q1_opt = optim.Adam(_build_differential_param_groups(q_net1, lr * 1.2, backbone_lr_scale))
        q2_opt = optim.Adam(_build_differential_param_groups(q_net2, lr * 1.2, backbone_lr_scale))
    else:
        policy_opt = optim.Adam(policy_net.parameters(), lr=lr)
        q1_opt = optim.Adam(q_net1.parameters(), lr=lr)
        q2_opt = optim.Adam(q_net2.parameters(), lr=lr)

    alpha_lr = 5e-4 if episodes >= 1000 else 1e-3
    alpha_opt = optim.Adam([log_alpha], lr=alpha_lr)
    sched_step = max(120, episodes // 5)
    policy_sched = optim.lr_scheduler.StepLR(policy_opt, step_size=sched_step, gamma=0.80)
    q1_sched = optim.lr_scheduler.StepLR(q1_opt, step_size=sched_step, gamma=0.80)
    q2_sched = optim.lr_scheduler.StepLR(q2_opt, step_size=sched_step, gamma=0.80)

    if append_log and os.path.exists(log_csv_path):
        with open(log_csv_path, "r", newline="") as prev_f:
            prev_rows = list(csv.DictReader(prev_f))
        if prev_rows:
            start_ep_offset = max(start_ep_offset, int(float(prev_rows[-1]["episode"])))
            wall_offset_s = float(prev_rows[-1].get("elapsed_wall_s", 0.0))

    target_q_net1.load_state_dict(q_net1.state_dict())
    target_q_net2.load_state_dict(q_net2.state_dict())
    target_q_net1.eval()
    target_q_net2.eval()

    entropy_target = 0.05 * (-math.log(1.0 / float(K_SIZE)))

    n_workers = max(1, min(int(workers), int(episodes)))
    ray_tmp_dir: Optional[str] = None
    if not ray.is_initialized():
        ray_tmp_dir = tempfile.mkdtemp(prefix="ray_fast_slow_")
        ray.init(
            address="local",
            num_cpus=n_workers,
            num_gpus=0,
            ignore_reinit_error=True,
            include_dashboard=False,
            object_store_memory=4 * 1024 * 1024 * 1024,
            _node_ip_address="127.0.0.1",
            _temp_dir=ray_tmp_dir,
            runtime_env={
                "env_vars": {
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "RAY_USAGE_STATS_ENABLED": "0",
                    "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
                }
            },
        )

    def _spawn_worker(wid_idx: int):
        return FastRLRolloutWorker.remote(
            wid_idx,
            base_seed=seed,
            distant_prob=distant_prob,
            done_explored_thresh=done_explored_thresh,
            dataset=dataset,
            procthor_split=procthor_split,
            procthor_min_rooms=procthor_min_rooms,
            procthor_limit=procthor_limit,
        )

    rollout_workers = [_spawn_worker(i) for i in range(n_workers)]

    def _cpu_policy_weights() -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in policy_net.state_dict().items()}

    rng_sched = random.Random(seed)
    # O(1) circular list ring buffer storing compact trimmed variable-size tensors
    replay_buffer: List[List[Optional[torch.Tensor]]] = [[None] * replay_size for _ in range(19)]
    buf_ptr = 0
    buf_len = 0

    weights_ref = ray.put(_cpu_policy_weights())
    pending: Dict[Any, Tuple[int, Dict[str, Any], int, int]] = {}
    next_ep_to_launch = 1

    def _ep_explore_eps(ep_num: int) -> float:
        if critic_warmup_eps > 0 and ep_num <= critic_warmup_eps:
            return float(warmup_explore_eps)
        return 0.0

    for wid in range(n_workers):
        if next_ep_to_launch <= episodes:
            spec = _select_curriculum_spec(
                next_ep_to_launch,
                episodes,
                stage_a_frac,
                rng_sched,
                stage_a_pools=stage_a_pools,
                stage_b_pools=stage_b_pools,
                dataset=dataset,
                procthor_meta=procthor_meta,
            )
            fut = rollout_workers[wid].rollout.remote(
                weights_ref, spec, next_ep_to_launch, _ep_explore_eps(next_ep_to_launch)
            )
            pending[fut] = (wid, spec, next_ep_to_launch, 0)
            next_ep_to_launch += 1

    t0_wall = time.perf_counter()
    completed = 0
    grad_steps = 0
    best_path = checkpoint_path.replace(".pth", "_best.pth")
    best_eval_score = _resolve_resume_best_score(resume_checkpoint, best_path)
    recent_metrics: deque = deque(maxlen=50 if episodes >= 500 else 25)
    all_rows: List[Dict[str, Any]] = []
    weight_sync_interval = 4 if n_workers >= 16 else 1
    stage_a_end_ep = int(round(episodes * stage_a_frac))
    min_best_ep = (
        max(40, critic_warmup_eps + 60, stage_a_end_ep + 50, int(round(episodes * 0.65)))
        if episodes >= 300
        else max(1, episodes // 2)
    )

    csv_mode = "a" if (append_log and os.path.exists(log_csv_path)) else "w"
    with open(log_csv_path, csv_mode, newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS)
        if csv_mode == "w":
            writer.writeheader()
            csv_f.flush()

        try:
            while pending and completed < episodes:
                done_refs, _ = ray.wait(list(pending.keys()), num_returns=1)
                done_ref = done_refs[0]
                wid, spec_cur, ep_idx_cur, retries = pending.pop(done_ref)
                try:
                    res = ray.get(done_ref)
                except ray.exceptions.RayError as exc:
                    print(
                        f"[train_fast_rl] Worker {wid} RayError on ep {ep_idx_cur} (retry={retries}): {exc!r}; respawning",
                        flush=True,
                    )
                    try:
                        ray.kill(rollout_workers[wid], no_restart=True)
                    except Exception:
                        pass
                    if retries >= 4:
                        raise
                    rollout_workers[wid] = _spawn_worker(wid)
                    re_fut = rollout_workers[wid].rollout.remote(
                        weights_ref, spec_cur, ep_idx_cur, _ep_explore_eps(ep_idx_cur)
                    )
                    pending[re_fut] = (wid, spec_cur, ep_idx_cur, retries + 1)
                    continue
                completed += 1

                packed_buf = res.get("packed_buffer")
                if packed_buf is not None and packed_buf[0].size(0) > 0:
                    n_new = int(packed_buf[0].size(0))
                    # Unbind once per slot into tuple of per-step tensors (fast C++ view op)
                    slot_views = [packed_buf[slot].unbind(0) for slot in range(19)]
                    for k_item in range(n_new):
                        for slot in range(19):
                            replay_buffer[slot][buf_ptr] = slot_views[slot][k_item]
                        buf_ptr = (buf_ptr + 1) % replay_size
                        if buf_len < replay_size:
                            buf_len += 1

                # SAC gradient updates (critic-only during critic_warmup_eps to prevent warm-start shock)
                p_loss_val, q_loss_val, ent_val = 0.0, 0.0, 0.0
                do_policy_update = completed > critic_warmup_eps
                if buf_len >= min_buffer_size:
                    p_losses, q_losses, ents = [], [], []
                    b_sz = min(batch_size, buf_len)
                    n_upd = updates_per_episode
                    for _ in range(n_upd):
                        sample_idx = random.sample(range(buf_len), b_sz)
                        batch = _collate_variable_graph_batch(replay_buffer, sample_idx)
                        pl, ql, ent = _sac_update_step(
                            policy_net=policy_net,
                            q_net1=q_net1,
                            q_net2=q_net2,
                            target_q_net1=target_q_net1,
                            target_q_net2=target_q_net2,
                            log_alpha=log_alpha,
                            policy_opt=policy_opt,
                            q1_opt=q1_opt,
                            q2_opt=q2_opt,
                            alpha_opt=alpha_opt,
                            batch=batch,
                            device=device,
                            gamma=gamma,
                            entropy_target=entropy_target,
                            update_policy=do_policy_update,
                            old_col_lr_ratio=old_col_lr_ratio,
                            guide_reg_weight=guide_reg_weight,
                            old_cols=old_cols,
                        )
                        p_losses.append(pl)
                        q_losses.append(ql)
                        ents.append(ent)
                        grad_steps += 1
                        # Soft Polyak target network update (tau = 0.005)
                        tau = 0.005
                        with torch.no_grad():
                            for tp, p in zip(target_q_net1.parameters(), q_net1.parameters()):
                                tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
                            for tp, p in zip(target_q_net2.parameters(), q_net2.parameters()):
                                tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

                    if do_policy_update:
                        policy_sched.step()
                    q1_sched.step()
                    q2_sched.step()
                    p_loss_val = float(np.mean(p_losses))
                    q_loss_val = float(np.mean(q_losses))
                    ent_val = float(np.mean(ents))
                    if do_policy_update and (completed % weight_sync_interval == 0 or completed == critic_warmup_eps + 1):
                        weights_ref = ray.put(_cpu_policy_weights())

                # Keep worker pool continuously saturated until `completed == episodes`
                # so the final window is never biased by slow-episode drain-tail censoring.
                if completed < episodes:
                    spec = _select_curriculum_spec(
                        min(next_ep_to_launch, episodes),
                        episodes,
                        stage_a_frac,
                        rng_sched,
                        stage_a_pools=stage_a_pools,
                        stage_b_pools=stage_b_pools,
                        dataset=dataset,
                        procthor_meta=procthor_meta,
                    )
                    fut = rollout_workers[wid].rollout.remote(
                        weights_ref, spec, next_ep_to_launch, _ep_explore_eps(next_ep_to_launch)
                    )
                    pending[fut] = (wid, spec, next_ep_to_launch, 0)
                    next_ep_to_launch += 1

                m = res["metrics"]
                elapsed_s = wall_offset_s + (time.perf_counter() - t0_wall)
                global_ep = start_ep_offset + completed
                min_ind_val = float(m.get("min_ind_explored_rate", m["mean_ind_explored_rate"]))
                dec_done_bool = bool(m.get("decentralized_done", False))
                host_exp_val = float(m.get("host_explored_rate", m.get("explored_rate", 0.0)))
                host_99_ok = bool(dec_done_bool and host_exp_val >= float(done_explored_thresh))
                premature_ok = bool(dec_done_bool and host_exp_val < float(done_explored_thresh))
                row = {
                    "episode": global_ep,
                    "stage": m["stage"],
                    "n_agent": m["n_agent"],
                    "map_dir": m["map_dir"],
                    "map_name": m["map_name"],
                    "comm_regime": m["comm_regime"],
                    "steps": m["steps"],
                    "explored_rate": round(float(m["explored_rate"]), 5),
                    "host_explored_rate": round(host_exp_val, 5),
                    "mean_ind_explored_rate": round(float(m["mean_ind_explored_rate"]), 5),
                    "min_ind_explored_rate": round(min_ind_val, 5),
                    "decentralized_done": int(dec_done_bool),
                    "host_99_success": int(host_99_ok),
                    "premature_closure": int(premature_ok),
                    "steps_to_host_closure": int(m.get("steps_to_host_closure", m["steps"])),
                    "reward": round(float(m["reward"]), 4),
                    "max_travel_dist": round(float(m["max_travel_dist"]), 2),
                    "mean_travel_dist": round(float(m["mean_travel_dist"]), 2),
                    "overlap_ratio": round(float(m["overlap_ratio"]), 5),
                    "steps_to_95_coverage": int(m["steps_to_95_coverage"]),
                    "bits_per_step": round(float(m["bits_per_step"]), 2),
                    "llm_calls": int(m.get("llm_calls", 0)),
                    "policy_loss": round(p_loss_val, 5),
                    "q_loss": round(q_loss_val, 5),
                    "entropy": round(ent_val, 5),
                    "log_alpha": round(float(log_alpha.item()), 4),
                    "rollout_wall_s": round(float(m["episode_wall_sec"]), 3),
                    "elapsed_wall_s": round(elapsed_s, 2),
                }
                writer.writerow(row)
                csv_f.flush()
                all_rows.append(row)
                recent_metrics.append(row)

                log_every = 50 if episodes >= 1000 else 25
                if completed % log_every == 0 or completed == critic_warmup_eps or completed == episodes:
                    mean_exp = float(np.mean([r["explored_rate"] for r in recent_metrics]))
                    mean_host_exp = float(np.mean([r["host_explored_rate"] for r in recent_metrics]))
                    mean_host_99 = float(np.mean([r["host_99_success"] for r in recent_metrics]))
                    mean_premature = float(np.mean([r["premature_closure"] for r in recent_metrics]))
                    mean_min_ind = float(np.mean([r["min_ind_explored_rate"] for r in recent_metrics]))
                    mean_rew = float(np.mean([r["reward"] for r in recent_metrics]))
                    mean_dist = float(np.mean([r["max_travel_dist"] for r in recent_metrics]))
                    mean_s95 = float(np.mean([r["steps_to_95_coverage"] for r in recent_metrics]))
                    phase = "warmup" if not do_policy_update else m["stage"]
                    print(
                        f"[Ep {global_ep}/{start_ep_offset + episodes} | {phase} | {elapsed_s:.1f}s] "
                        f"buf={buf_len} exp={mean_exp:.3f} host_exp={mean_host_exp:.3f} "
                        f"host99={mean_host_99:.3f} prem={mean_premature:.3f} "
                        f"min_ind={mean_min_ind:.3f} rew={mean_rew:.2f} "
                        f"max_dist={mean_dist:.1f} s95={mean_s95:.1f} "
                        f"p_loss={p_loss_val:.4f} q_loss={q_loss_val:.4f} "
                        f"ent={ent_val:.3f} alpha={math.exp(float(log_alpha.item())):.4f}",
                        flush=True,
                    )

                if completed % save_interval == 0 or completed == episodes:
                    mean_min_ind = float(np.mean([r["min_ind_explored_rate"] for r in recent_metrics]))
                    mean_exp = float(np.mean([r["explored_rate"] for r in recent_metrics]))
                    mean_host_exp = float(np.mean([r["host_explored_rate"] for r in recent_metrics]))
                    mean_host_99 = float(np.mean([r["host_99_success"] for r in recent_metrics]))
                    mean_premature = float(np.mean([r["premature_closure"] for r in recent_metrics]))
                    mean_rew = float(np.mean([r["reward"] for r in recent_metrics]))
                    mean_dist = float(np.mean([r["max_travel_dist"] for r in recent_metrics]))
                    score = (
                        mean_host_99 * 120.0
                        + mean_exp * 80.0
                        + mean_rew * 0.1
                        - mean_dist * 0.001
                        - mean_premature * 50.0
                    )
                    ckpt_payload = {
                        "policy_model": policy_net.state_dict(),
                        "q_net1_model": q_net1.state_dict(),
                        "q_net2_model": q_net2.state_dict(),
                        "log_alpha": log_alpha.detach().cpu(),
                        "policy_optimizer": policy_opt.state_dict(),
                        "q_net1_optimizer": q1_opt.state_dict(),
                        "q_net2_optimizer": q2_opt.state_dict(),
                        "log_alpha_optimizer": alpha_opt.state_dict(),
                        "episode": global_ep,
                        "stage": m["stage"],
                        "dataset": dataset,
                        "old_cols": list(old_cols),
                        "warm_start_src_dim": warm_start_src_dim,
                        "mean_explored_rate_25": mean_exp,
                        "mean_host_explored_rate_25": mean_host_exp,
                        "mean_host_99_25": mean_host_99,
                        "mean_premature_25": mean_premature,
                        "mean_min_ind_explored_rate_25": mean_min_ind,
                        "mean_reward_25": mean_rew,
                        "best_score": score,
                    }
                    torch.save(ckpt_payload, checkpoint_path)
                    if (completed >= min_best_ep and score > best_eval_score) or (
                        completed == episodes and not os.path.exists(best_path)
                    ):
                        best_eval_score = score
                        torch.save(ckpt_payload, best_path)
        finally:
            for w in rollout_workers:
                try:
                    ray.kill(w)
                except Exception:
                    pass
            ray.shutdown()
            if ray_tmp_dir:
                shutil.rmtree(ray_tmp_dir, ignore_errors=True)

    total_wall_s = time.perf_counter() - t0_wall
    init_window = all_rows[: min(25, len(all_rows))]
    final_window = all_rows[max(0, len(all_rows) - 25) :]
    summary = {
        "episodes": completed,
        "wall_time_s": round(total_wall_s, 2),
        "init_explored_rate": float(np.mean([r["explored_rate"] for r in init_window])) if init_window else 0.0,
        "final_explored_rate": float(np.mean([r["explored_rate"] for r in final_window])) if final_window else 0.0,
        "init_host_explored_rate": (
            float(np.mean([r["host_explored_rate"] for r in init_window])) if init_window else 0.0
        ),
        "final_host_explored_rate": (
            float(np.mean([r["host_explored_rate"] for r in final_window])) if final_window else 0.0
        ),
        "final_host_99_success": (
            float(np.mean([r["host_99_success"] for r in final_window])) if final_window else 0.0
        ),
        "final_premature_closure": (
            float(np.mean([r["premature_closure"] for r in final_window])) if final_window else 0.0
        ),
        "init_min_ind_explored_rate": (
            float(np.mean([r["min_ind_explored_rate"] for r in init_window])) if init_window else 0.0
        ),
        "final_min_ind_explored_rate": (
            float(np.mean([r["min_ind_explored_rate"] for r in final_window])) if final_window else 0.0
        ),
        "init_reward": float(np.mean([r["reward"] for r in init_window])) if init_window else 0.0,
        "final_reward": float(np.mean([r["reward"] for r in final_window])) if final_window else 0.0,
        "init_max_travel_dist": float(np.mean([r["max_travel_dist"] for r in init_window])) if init_window else 0.0,
        "final_max_travel_dist": float(np.mean([r["max_travel_dist"] for r in final_window])) if final_window else 0.0,
        "checkpoint_path": checkpoint_path,
        "log_csv_path": log_csv_path,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Fast-RL policy for Bandlimit_fast_slow.")
    parser.add_argument("--dataset", type=str, default="procthor", choices=["procthor", "dungeon"])
    parser.add_argument("--procthor-split", type=str, default="train")
    parser.add_argument("--procthor-min-rooms", type=int, default=4)
    parser.add_argument("--procthor-limit", type=int, default=120)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--replay-size", type=int, default=20000)
    parser.add_argument("--min-buffer-size", type=int, default=1000)
    parser.add_argument("--updates-per-ep", type=int, default=12)
    parser.add_argument("--stage-a-frac", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint.pth"),
    )
    parser.add_argument(
        "--log-csv-path",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "results_v2", "rl_training_log.csv"),
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--distant-prob", type=float, default=0.35)
    parser.add_argument("--reset-alpha", type=float, default=None)
    parser.add_argument("--warm-start-ir2", type=str, default=None)
    parser.add_argument("--warm-start-fs", type=str, default=None)
    parser.add_argument("--critic-warmup-eps", type=int, default=0)
    parser.add_argument("--backbone-lr-scale", type=float, default=1.0)
    parser.add_argument("--old-col-lr-ratio", type=float, default=1.0)
    parser.add_argument("--warmup-explore-eps", type=float, default=0.22)
    parser.add_argument("--save-interval", type=int, default=80)
    parser.add_argument("--done-thresh", type=float, default=0.99)
    parser.add_argument("--guide-reg-weight", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    summary = train_fast_rl(
        episodes=args.episodes,
        workers=args.workers,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
        replay_size=args.replay_size,
        min_buffer_size=args.min_buffer_size,
        updates_per_episode=args.updates_per_ep,
        stage_a_frac=args.stage_a_frac,
        seed=args.seed,
        checkpoint_path=args.checkpoint_path,
        log_csv_path=args.log_csv_path,
        resume_checkpoint=args.resume,
        append_log=args.append_log,
        distant_prob=args.distant_prob,
        reset_alpha=args.reset_alpha,
        warm_start_ir2=args.warm_start_ir2,
        warm_start_fs=args.warm_start_fs,
        critic_warmup_eps=args.critic_warmup_eps,
        backbone_lr_scale=args.backbone_lr_scale,
        old_col_lr_ratio=args.old_col_lr_ratio,
        warmup_explore_eps=args.warmup_explore_eps,
        save_interval=args.save_interval,
        done_explored_thresh=args.done_thresh,
        guide_reg_weight=args.guide_reg_weight,
        dataset=args.dataset,
        procthor_split=args.procthor_split,
        procthor_min_rooms=args.procthor_min_rooms,
        procthor_limit=args.procthor_limit,
    )
    print("Training Summary:", summary)


if __name__ == "__main__":
    main()
