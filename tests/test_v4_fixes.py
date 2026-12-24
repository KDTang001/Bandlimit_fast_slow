"""TDD tests for v4 behavioral & metric fixes:
1. RDV thrashing cooldown & prompt tightening (without breaking adopt_plan autonomy or CLOSURE_RDV).
2. Fixed-30 LLM strict periodic_only wiring on direct ReflectionManager.
3. Event A vs w/o MI (Event A) clean isolation and unified coarse periodic heartbeat.
4. Calibrated active-phase pairwise Target Overlap metric.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from config.fs_config import DELTA_M_MIN_RATIO, FSConfig
from env.fs_env import FastSlowEnv
from env.topo_community import CommunityGraph, CommunityNode
from planner.llm_slow_planner import _ABLATED_SYSTEM_PROMPT, _SYSTEM_PROMPT, LLMSlowPlanner, SlowPlanSchema
from planner.mock_slow_planner import HeuristicSlowPlanner, SlowPlan
from planner.reflection_manager import ReflectionManager
from train_and_eval.eval_comm_stress import LLM_ABLATION_SPECS


def _make_open_map(size: int = 300) -> np.ndarray:
    gt = np.full((size, size), 255, dtype=np.uint8)
    gt[0:4, :] = 1
    gt[-4:, :] = 1
    gt[:, 0:4] = 1
    gt[:, -4:] = 1
    return gt


class _SpyAsyncLLMPlanner:
    """Minimal async-interface spy matching Direct LLMSlowPlanner methods called by FastSlowEnv."""

    def __init__(self) -> None:
        self.submitted: List[Tuple[int, int]] = []
        self._pending: Dict[int, int] = {}
        self._next_id: int = 1
        self.allow_closure_rdv: bool = True

    def is_request_pending(self, robot_id: int = 0) -> bool:
        return int(robot_id) in self._pending

    def submit_plan_request(
        self,
        self_state: Dict[str, Any],
        community_graph: Any,
        teammate_beliefs: Optional[Sequence[Dict[str, Any]]] = None,
        reflection_memories: Optional[Sequence[str]] = None,
        global_graph: Any = None,
    ) -> int:
        rid = int(self_state["robot_id"])
        step = int(self_state.get("step", 0))
        req_id = self._next_id
        self._next_id += 1
        self.submitted.append((rid, step))
        self._pending[rid] = req_id
        return req_id

    def poll_completed_plan(
        self,
        robot_id: int = 0,
        current_community_graph: Any = None,
        current_global_graph: Any = None,
        current_own_pos: Any = None,
        current_teammate_beliefs: Any = None,
    ) -> Optional[Any]:
        # Complete immediately on next poll via fake SlowPlanResult-like object
        rid = int(robot_id)
        if rid not in self._pending:
            return None
        self._pending.pop(rid)
        comms = getattr(current_community_graph, "nodes", {})
        cids = sorted(comms.keys())[:2] if comms else [0]
        pos = tuple(current_own_pos) if current_own_pos is not None else (50.0, 50.0)
        mpath = [tuple(comms[c].centroid) for c in cids if c in comms] or [pos]

        class _Res:
            pass

        r = _Res()
        r.plan = SlowPlanSchema(
            mode="EXPLORE",
            target_sequence=list(cids),
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="spy_explore",
        )
        r.ordered_target_cids = list(cids)
        r.macro_path = mpath
        r.fast_behavior = "BALANCED_SWEEP"
        r.guidance_confidence = 0.9
        r.unseen_branch_forecast = {}
        r.divergence_diagnosis = "none"
        r.zone_priority_cids = []
        r.async_llm_latency_sec = 0.01
        return r


def test_fixed30_direct_reflection_manager_sets_periodic_only_and_enforces_schedule():
    """Fixed-30 LLM (direct ReflectionManager) must expose is_periodic_only=True and avoid early off-schedule calls."""
    rm_f30 = ReflectionManager(enabled_event_a=False, enabled_event_b=False, enable_memory=False)
    assert getattr(rm_f30, "is_periodic_only", False) is True

    gt = _make_open_map(300)
    cfg = FSConfig.for_regime("range_25m")
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=3,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_25m",
        fs_config=cfg,
        seed=11,
        slow_planner=spy,
        reflection_manager=rm_f30,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()

    # Run steps 0..10 so initial plan at step 5 is submitted and adopted for robot 0
    for st in range(1, 11):
        env.step_count = st
        env.prepare_step_observations()
    r0_calls_init = [s for rid, s in spy.submitted if rid == 0]
    assert r0_calls_init == [5]

    # Force target_sequence exhaustion and an RDV exit at step 12: must NOT trigger an off-schedule replan before step 35!
    tm0 = env.topo_managers[0]
    for cn in tm0.communities.values():
        cn.frontier_count = 0
        cn.valid_frontier_count = 0
    env.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[sorted(tm0.communities.keys())[0]],
            rendezvous_hub=sorted(tm0.communities.keys())[0],
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="f30_rdv",
            macro_path=[(100.0, 100.0)],
            created_step=11,
        ),
        step=11,
    )
    env._exit_rdv_to_explore(0, reason="highbw_sync_complete", immediate_replan=True)

    for st in range(13, 34):
        env.step_count = st
        env.prepare_step_observations()
    r0_calls_mid = [s for rid, s in spy.submitted if rid == 0]
    assert r0_calls_mid == [5], f"Fixed-30 fired off-schedule LLM calls before step 35: {r0_calls_mid}"

    env.step_count = 35
    env.prepare_step_observations()
    r0_calls_due = [s for rid, s in spy.submitted if rid == 0]
    assert r0_calls_due == [5, 35]


def test_wo_mi_vs_ours_event_a_isolation_and_uniform_heartbeat():
    """All LLM specs must share 30-step heartbeat; w/o MI must not bypass enabled_event_a=False on target_cleared/exhausted."""
    for cfg_name, spec in LLM_ABLATION_SPECS.items():
        assert int(spec["plan_interval_max"]) == 30, f"{cfg_name} heartbeat mismatch: {spec['plan_interval_max']}"

    gt = _make_open_map(300)

    def _run_trace(enable_event_a: bool) -> List[int]:
        rm = ReflectionManager(enabled_event_a=enable_event_a, enabled_event_b=True, enable_memory=True)
        cfg = FSConfig.for_regime("ideal")
        cfg.llm.plan_interval_max = 30
        spy = _SpyAsyncLLMPlanner()
        env = FastSlowEnv(
            n_agent=2,
            ground_truth_array=gt,
            start_position=(50, 50),
            regime="ideal",
            fs_config=cfg,
            seed=19,
            slow_planner=spy,
            reflection_manager=rm,
            enable_lipschitz_portal=False,
            topo_update_interval=999,
        )
        env.prepare_step_observations()
        for st in range(1, 10):
            env.step_count = st
            env.prepare_step_observations()
        # Simulate robot 0 clearing its adopted target_sequence by step 16 while map still has valid frontiers elsewhere
        p0 = env.current_plans[0]
        assert p0 is not None and p0.target_sequence
        tm0 = env.topo_managers[0]
        for cid in p0.target_sequence:
            if cid in tm0.communities:
                tm0.communities[cid].frontier_count = 0
                tm0.communities[cid].valid_frontier_count = 0
        # Ensure at least one other community still has frontiers so valid_frontiers[0] > 0
        other_cids = [c for c in tm0.communities if c not in set(p0.target_sequence)]
        assert other_cids
        for oc in other_cids:
            tm0.communities[oc].frontier_count = 6
            tm0.communities[oc].valid_frontier_count = 6
        env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
        env.frontiers[0] = np.array([[220, 220]], dtype=np.int32)

        for st in range(10, 26):
            env.step_count = st
            env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
            env.prepare_step_observations()
        return [s for rid, s in spy.submitted if rid == 0]

    calls_wo_mi = _run_trace(enable_event_a=False)
    calls_ours = _run_trace(enable_event_a=True)
    assert calls_wo_mi == [5], f"w/o MI bypassed disabled Event A on target exhaustion: {calls_wo_mi}"
    assert len(calls_ours) >= 2 and any(15 <= s <= 25 for s in calls_ours), (
        f"Ours failed to trigger adaptive Event A replan on target clear: {calls_ours}"
    )


def test_rdv_cooldown_stops_thrashing_while_preserving_closure_and_adopt_plan():
    """Mid-episode RDV auto-switch & LLM/Heuristic RENDEZVOUS proposals obey 50-step cooldown; CLOSURE_RDV & adopt_plan stay free."""
    assert "hbw_ago>=20" not in _SYSTEM_PROMPT
    assert "mate RDV/CLS" not in _SYSTEM_PROMPT
    assert "valid_fr==0" in _SYSTEM_PROMPT
    assert "valid_fr==0" in _ABLATED_SYSTEM_PROMPT

    gt = _make_open_map(320)
    cfg = FSConfig.for_regime("range_25m")
    env = FastSlowEnv(
        n_agent=3,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_25m",
        fs_config=cfg,
        seed=23,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env.robot_positions[1] = np.array([250, 250], dtype=np.int64)
    env.robot_positions[2] = np.array([250, 80], dtype=np.int64)
    env.prepare_step_observations()
    cids = sorted(env.topo_managers[0].communities.keys())
    hub = cids[-1]

    # Enter and exit RDV at step 20 -> cooldown active until step 70
    env.step_count = 20
    env.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[hub],
            rendezvous_hub=hub,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="first_rdv",
            macro_path=[tuple(env.topo_managers[0].communities[hub].centroid)],
            created_step=19,
        ),
        step=19,
    )
    env._exit_rdv_to_explore(0, reason="highbw_sync_complete", immediate_replan=False)
    assert env.last_rdv_step[0] == 20

    # Deterministic auto-switch must be blocked during cooldown (< 70) even with high surplus + comm_rx
    env.step_count = 30
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[cids[0]],
            rendezvous_hub=hub,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=True,
            reason_summary="try_switch_early",
            macro_path=[tuple(env.topo_managers[0].communities[cids[0]].centroid)],
            created_step=30,
        ),
        step=30,
    )
    env.unsynced_cells[0] = int(env.map_area * DELTA_M_MIN_RATIO * 5.0)
    assert env._check_switch_to_rdv(0, comm_rx_this_step=True) is False
    assert env.current_plans[0].mode == "EXPLORE"

    # Prompt inputs advertise cooldown; LLMSlowPlanner repairs mid-RDV to EXPLORE during cooldown while keeping CLOSURE_RDV
    cg = env.topo_managers[0].community_graph
    self_st, _ = env._build_direct_llm_inputs(0, cg, (50.0, 50.0))
    assert self_st["allow_mid_rdv"] is False
    assert self_st["rdv_cooldown_rem"] == 50

    pl = LLMSlowPlanner()
    try:
        rep_mid, _ = pl.validate_and_repair_plan(
            SlowPlanSchema(
                mode="RENDEZVOUS",
                target_sequence=[hub],
                rendezvous_hub=hub,
                switch_to_rdv_after_first_comm=True,
                reason_summary="mid_rdv",
            ),
            curr_cid=cids[0],
            own_pos=(50.0, 50.0),
            community_graph=cg,
            allow_mid_rdv=bool(self_st["allow_mid_rdv"]),
        )
        assert rep_mid.mode == "EXPLORE"
        assert rep_mid.switch_to_rdv_after_first_comm is False

        rep_cls, _ = pl.validate_and_repair_plan(
            SlowPlanSchema(
                mode="CLOSURE_RDV",
                target_sequence=[hub],
                rendezvous_hub=hub,
                switch_to_rdv_after_first_comm=False,
                reason_summary="closure_urgent",
            ),
            curr_cid=cids[0],
            own_pos=(50.0, 50.0),
            community_graph=cg,
            allow_mid_rdv=bool(self_st["allow_mid_rdv"]),
        )
        assert rep_cls.mode == "CLOSURE_RDV"
    finally:
        pl.close()

    # HeuristicSlowPlanner also obeys allow_mid_rdv=False during cooldown while keeping CLOSURE_RDV
    hpl = HeuristicSlowPlanner(rng_seed=7, replan_interval=1)
    h_inputs = env._build_slow_planner_inputs(0, cg, (50.0, 50.0), unsynced_peers=[1, 2], closure_needed=False)
    assert h_inputs["allow_mid_rdv"] is False
    h_plan = hpl.update(**h_inputs)
    assert h_plan.mode == "EXPLORE"

    # Once cooldown expires (step >= 80), auto-switch is permitted again
    env.step_count = 82
    assert env._check_switch_to_rdv(0, comm_rx_this_step=True) is True
    assert env.current_plans[0].mode == "RENDEZVOUS"


def test_target_overlap_rate_uses_pairwise_fraction_tight_radius_and_active_phase():
    """target_overlap_rate_pct measures pairwise collisions <= 40-48 px during active exploration (< 0.85 explored)."""
    gt = _make_open_map(500)
    env = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_25m",
        seed=31,
        enable_lipschitz_portal=False,
    )
    # 1 of 6 pairs within 40 px; all others far apart -> 1/6 = 16.67% (NOT 100%)
    targets = [(100.0, 100.0), (125.0, 100.0), (400.0, 100.0), (100.0, 400.0)]
    for i, pt in enumerate(targets):
        env.current_plans[i] = SlowPlan(
            mode="EXPLORE",
            target_sequence=[],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary=f"p{i}",
            macro_path=[pt],
            created_step=0,
        )
    env.explored_rate = 0.25
    env._record_step_target_overlap()
    m1 = env.get_episode_metrics()
    assert abs(m1["target_overlap_rate_pct"] - (100.0 / 6.0)) < 1e-6

    # Two robots 60 px apart (adjacent rooms) must NOT count as overlapping on 500x500
    env.target_eval_steps = 0
    env.target_overlap_steps = 0
    for i, pt in enumerate([(100.0, 100.0), (160.0, 100.0), (400.0, 100.0), (100.0, 400.0)]):
        env.current_plans[i].macro_path = [pt]
    env._record_step_target_overlap()
    assert env.get_episode_metrics()["target_overlap_rate_pct"] == 0.0

    # Endgame residual cleanup (explored_rate >= 0.85) must NOT dilute active target dispersion
    before_eval = env.target_eval_steps
    before_ovlp = env.target_overlap_steps
    env.explored_rate = 0.92
    for i in range(4):
        env.current_plans[i].macro_path = [(100.0, 100.0)]
    env._record_step_target_overlap()
    assert env.target_eval_steps == before_eval
    assert env.target_overlap_steps == before_ovlp
