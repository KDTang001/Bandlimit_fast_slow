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
    """All LLM specs must share 30-step heartbeat; w/o MI must not fire Event A while Ours fires on true stall/exhaustion."""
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
        # Simulate robot 0 stalled in mid-exploration (>15 valid frontiers, open community exists)
        # so residual_vf_router does not preempt mid-exploration Event A (mi_stall).
        tm0 = env.topo_managers[0]
        for cid, cn in tm0.communities.items():
            cn.frontier_count = 10
            cn.valid_frontier_count = 10
        pts = np.column_stack([np.full(20, 220, dtype=np.int32), np.linspace(180, 240, 20, dtype=np.int32)])
        env.valid_frontiers[0] = pts
        env.frontiers[0] = pts.copy()

        for st in range(10, 26):
            env.step_count = st
            env.valid_frontiers[0] = pts
            env.frontiers[0] = pts.copy()
            env.prepare_step_observations()
        return [s for rid, s in spy.submitted if rid == 0]

    calls_wo_mi = _run_trace(enable_event_a=False)
    calls_ours = _run_trace(enable_event_a=True)
    assert calls_wo_mi == [5], f"w/o MI bypassed disabled Event A on mid-exploration stall: {calls_wo_mi}"
    assert len(calls_ours) >= 2 and any(15 <= s <= 25 for s in calls_ours), (
        f"Ours failed to trigger adaptive Event A (mi_stall) during mid-exploration stall: {calls_ours}"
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


def test_ours_receives_immediate_explore_fallback_when_exhausted_during_cooldown_or_inflight():
    """Ours must not fly blind on exhausted targets during Event-A cooldown or in-flight LLM calls."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    cfg = FSConfig.for_regime("ideal")
    cfg.llm.plan_interval_max = 30
    cfg.llm.plan_interval_min = 15
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="ideal",
        fs_config=cfg,
        seed=41,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 8):
        env.step_count = st
        env.prepare_step_observations()

    p0 = env.current_plans[0]
    assert p0 is not None and p0.target_sequence
    tm0 = env.topo_managers[0]
    cleared_cids = set(p0.target_sequence)
    other_cids = [c for c in tm0.communities if c not in cleared_cids]
    assert other_cids
    # Place the sole remaining frontier directly at the furthest non-cleared community's centroid
    # so even if _update_topo_for_robot refreshes communities, cleared_cids remain 0-frontier.
    ref_xy = tm0.communities[p0.target_sequence[0]].centroid
    far_cid = max(
        other_cids,
        key=lambda c: (tm0.communities[c].centroid[0] - ref_xy[0]) ** 2 + (tm0.communities[c].centroid[1] - ref_xy[1]) ** 2,
    )
    far_xy = tm0.communities[far_cid].centroid
    for c in cleared_cids:
        tm0.communities[c].frontier_count = 0
        tm0.communities[c].valid_frontier_count = 0
    for c in other_cids:
        cnt = 8 if c == far_cid else 0
        tm0.communities[c].frontier_count = cnt
        tm0.communities[c].valid_frontier_count = cnt
    fx, fy = int(round(far_xy[0])), int(round(far_xy[1]))
    env.valid_frontiers[0] = np.array([[fx, fy]], dtype=np.int32)
    env.frontiers[0] = np.array([[fx, fy]], dtype=np.int32)
    # Mark area around cleared_cids free in belief so recompute won't spawn pseudo-frontiers near them
    for c in cleared_cids:
        for mx, my in tm0.communities[c].member_coords:
            x0, x1 = max(4, int(mx) - 25), min(296, int(mx) + 25)
            y0, y1 = max(4, int(my) - 25), min(296, int(my) + 25)
            env.robot_beliefs[0][y0:y1, x0:x1] = 255
    env._last_vf_belief[0] = env.robot_beliefs[0].copy()

    # Step 8 is inside Event-A cooldown: target_sequence MUST immediately fall back to non-exhausted community
    env.step_count = 8
    env.prepare_step_observations()
    p0_after = env.current_plans[0]
    assert p0_after is not None and p0_after.target_sequence
    assert p0_after.target_sequence[0] not in cleared_cids, (
        f"Ours stayed on exhausted community {p0_after.target_sequence} during cooldown!"
    )
    assert len(p0_after.macro_path) >= 1


def test_rf_blackout_flicker_does_not_spam_event_a_while_sustained_blackout_triggers():
    """Single-step RF flickers must not trigger rf_blackout_entry; sustained offline + >=15s cooldown works."""
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True, window_size=10)
    ev1 = rm.update_step(step=3, delta_free=10.0, target_community_id=1, target_frontier_count=5, rf_blackout_entry=True)
    assert ev1.triggered is True and ev1.reason == "rf_blackout_entry"
    ev_early = rm.update_step(step=8, delta_free=10.0, target_community_id=1, target_frontier_count=5, rf_blackout_entry=True)
    assert ev_early.triggered is False, "rf_blackout_entry repeated before >=15-step cooldown"
    ev_late = rm.update_step(step=20, delta_free=10.0, target_community_id=1, target_frontier_count=5, rf_blackout_entry=True)
    assert ev_late.triggered is True and ev_late.reason == "rf_blackout_entry"

    gt = _make_open_map(300)
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_12m_drop50",
        seed=43,
        reflection_manager=ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True),
        enable_lipschitz_portal=False,
    )
    # Connect -> 1-step flicker -> reconnect -> 1-step flicker: must NOT queue _pending_rf_blackout_entry
    env.step_count = 5
    env._track_rf_blackout_state(robot_id=0, has_any_link_now=True)
    env.step_count = 6
    env._track_rf_blackout_state(robot_id=0, has_any_link_now=False)
    assert env._pending_rf_blackout_entry[0] is False
    env.step_count = 7
    env._track_rf_blackout_state(robot_id=0, has_any_link_now=True)
    env.step_count = 8
    env._track_rf_blackout_state(robot_id=0, has_any_link_now=False)
    assert env._pending_rf_blackout_entry[0] is False
    # Sustained 3 offline steps after active connection DOES fire once
    env.step_count = 9
    env._track_rf_blackout_state(robot_id=0, has_any_link_now=False)
    env.step_count = 10
    env._track_rf_blackout_state(robot_id=0, has_any_link_now=False)
    assert env._pending_rf_blackout_entry[0] is True


def test_event_a_cooldown_after_adopt_and_skip_on_residual_router():
    """Adopted LLM plans clear stale Event-A pending flags & keep grace gap; residual_vf_router skips target_cleared."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    cfg = FSConfig.for_regime("ideal")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="ideal",
        fs_config=cfg,
        seed=47,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    # Submit at step 5, hold pending until slow response returns at step 17
    for st in range(1, 6):
        env.step_count = st
        env.prepare_step_observations()
    assert [s for rid, s in spy.submitted if rid == 0] == [5]

    env.step_count = 17
    env._pending_event_a_replan[0] = True
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[sorted(env.topo_managers[0].communities.keys())[0]],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="delayed_llm",
            macro_path=[(120.0, 120.0)],
            created_step=5,
        ),
        step=17,
    )
    assert env._pending_event_a_replan[0] is False
    # Next step (18) must NOT immediately resubmit despite 18 - 5 = 13
    env.step_count = 18
    env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    env.frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    c0 = sorted(env.topo_managers[0].communities.keys())[0]
    env.topo_managers[0].communities[c0].frontier_count = 0
    env.topo_managers[0].communities[c0].valid_frontier_count = 0
    env.prepare_step_observations()
    assert [s for rid, s in spy.submitted if rid == 0] == [5], "Resubmitted immediately after delayed plan adoption!"

    # Also residual_vf_router plans must not spam Event A target_cleared
    ev_before = rm.event_a_triggers
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[c0],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="residual_vf_router",
            macro_path=[(220.0, 220.0)],
            created_step=25,
        ),
        step=25,
    )
    env.step_count = 26
    assert env._check_event_a_trigger(0, env.topo_managers[0].community_graph, (120.0, 120.0), in_flight=False) is False
    assert rm.event_a_triggers == ev_before


def test_event_b_filters_transient_single_step_reconnect_with_zero_delta():
    """Transient 1-step packet drop reconnects with zero belief delta must not trigger Event B spam."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_12m_drop50",
        seed=53,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
    )
    env.prepare_step_observations()
    cids = sorted(env.topo_managers[0].communities.keys())
    if len(cids) >= 2:
        env.adopt_plan(
            0,
            SlowPlan(
                mode="EXPLORE",
                target_sequence=[cids[0]],
                rendezvous_hub=None,
                predicted_teammate_cleared=[cids[1]],
                switch_to_rdv_after_first_comm=False,
                reason_summary="test_pred",
                macro_path=[(100.0, 100.0)],
            ),
            step=1,
        )
    env.step_count = 12
    pre_sync = np.array([12, 10], dtype=np.int32)
    peers = env._filter_meaningful_event_b_peers(
        robot_id=0,
        reconnected_peers=[1],
        pre_merge_last_hbw=pre_sync,
        delta_m_row=np.array([0, 0], dtype=np.int64),
    )
    assert peers == [], f"Transient 2-step zero-delta reconnect was not filtered: {peers}"

    peers_delta = env._filter_meaningful_event_b_peers(
        robot_id=0,
        reconnected_peers=[1],
        pre_merge_last_hbw=pre_sync,
        delta_m_row=np.array([0, 500], dtype=np.int64),
    )
    assert peers_delta == [1]

    peers_long = env._filter_meaningful_event_b_peers(
        robot_id=0,
        reconnected_peers=[1],
        pre_merge_last_hbw=np.array([12, 2], dtype=np.int32),
        delta_m_row=np.array([0, 0], dtype=np.int64),
    )
    assert peers_long == [1]


def test_stale_adopted_explore_plan_with_cleared_targets_repairs_via_fallback():
    """Adopting a delayed EXPLORE plan whose targets already cleared must immediately fall back to valid frontier cids."""
    gt = _make_open_map(300)
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="ideal",
        seed=59,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    tm0 = env.topo_managers[0]
    cids = sorted(tm0.communities.keys())
    assert len(cids) >= 2
    dead_cid, live_cid = cids[0], cids[1]
    tm0.communities[dead_cid].frontier_count = 0
    tm0.communities[dead_cid].valid_frontier_count = 0
    tm0.communities[live_cid].frontier_count = 9
    tm0.communities[live_cid].valid_frontier_count = 9
    for oc in cids[2:]:
        tm0.communities[oc].frontier_count = 0
        tm0.communities[oc].valid_frontier_count = 0
    env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    env.frontiers[0] = np.array([[220, 220]], dtype=np.int32)

    env.step_count = 20
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[dead_cid],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="stale_llm_explore",
            macro_path=[tuple(tm0.communities[dead_cid].centroid)],
            created_step=5,
        ),
        step=20,
    )
    assert env.current_plans[0].target_sequence == [live_cid]


def test_rf_blackout_entry_records_memory_without_interrupting_active_explore():
    """Sustained RF blackout writes FIFO memory cleanly without queueing off-schedule LLM interrupts during active EXPLORE."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    cfg = FSConfig.for_regime("range_8m_blackout30")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_8m_blackout30",
        fs_config=cfg,
        seed=61,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 7):
        env.step_count = st
        env.prepare_step_observations()
    assert [s for rid, s in spy.submitted if rid == 0] == [5]

    # Simulate sustained RF blackout at step 21 while robot 0 has valid open EXPLORE targets
    tm0 = env.topo_managers[0]
    p0 = env.current_plans[0]
    assert p0 is not None and p0.target_sequence
    for cid in p0.target_sequence:
        if cid in tm0.communities:
            tm0.communities[cid].frontier_count = 8
            tm0.communities[cid].valid_frontier_count = 8
    env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    env._pending_rf_blackout_entry[0] = True
    env.step_count = 21
    env.prepare_step_observations()

    assert any("RF" in m for m in rm.get_memories(0)), "RF blackout memory was not recorded"
    assert [s for rid, s in spy.submitted if rid == 0] == [5], (
        f"rf_blackout_entry forced unnecessary LLM call during healthy EXPLORE: {spy.submitted}"
    )


def test_pre_llm_bootstrap_phase_does_not_trigger_event_a_or_event_b_ambush():
    """Before initial staggered LLM submit (last_replan_step < 0), Event-A/B must not pollute m or ambush init_phase."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    cfg = FSConfig.for_regime("range_12m_drop50")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_12m_drop50",
        fs_config=cfg,
        seed=71,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    # Mark seed community cleared & queue blockage before init_phase (steps 1..4)
    cids = sorted(env.topo_managers[1].communities.keys())
    if cids:
        env.topo_managers[1].communities[cids[0]].frontier_count = 0
        env.topo_managers[1].communities[cids[0]].valid_frontier_count = 0
    for st in range(1, 5):
        env.step_count = st
        env._pending_blockage_discovered[0] = True
        env._pending_blockage_discovered[1] = True
        # Also simulate Stage 3 Event-B forced-replan check if reconnect happened at step 2
        env.prepare_step_observations()

    assert spy.submitted == [], f"Submitted LLM before init_phase: {spy.submitted}"
    assert rm.event_a_triggers == 0, f"Bootstrap phase fired Event-A spam: {rm.get_memories(1)}"
    assert rm.get_memories(0) == [] and rm.get_memories(1) == []

    # Direct Stage-3 forced replan guard when last_replan_step < 0 must NOT ambush r1 before init_phase=7
    assert env._can_fire_event_b_stage3(robot_id=1) is False
    env.step_count = 5
    env.prepare_step_observations()
    assert [rid for rid, _ in spy.submitted] == [0], f"r1 bypassed init_phase=7: {spy.submitted}"
    assert env._can_fire_event_b_stage3(robot_id=0) is True
    assert env._can_fire_event_b_stage3(robot_id=1) is False


def test_event_b_skips_empty_prediction_trivial_merge_and_enforces_pair_cooldown():
    """Empty predictions & trivial low-delta short reconnects must not spam Event B or break pair cooldown."""
    rm = ReflectionManager(robot_id=0, memory_maxlen=5, tom_error_threshold=0.30, max_memory_chars=30)
    ev_empty = rm.evaluate_event_b(
        robot_id=0,
        teammate_id=1,
        predicted_cleared_cids=set(),
        real_cleared_cids={2},
        disconnected_steps=3,
        step=12,
    )
    assert ev_empty.triggered is False, f"Empty pred_set falsely fired Event-B: {ev_empty}"
    assert ev_empty.force_replan is False

    gt = _make_open_map(300)
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_12m_drop50",
        seed=73,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
    )
    env.prepare_step_observations()
    pre_sync = np.array([12, 10], dtype=np.int32)
    env.step_count = 12
    # Trivial 1-step neighbor delta (<250 px) on 2-step reconnect must be filtered
    peers_trivial = env._filter_meaningful_event_b_peers(
        robot_id=0,
        reconnected_peers=[1],
        pre_merge_last_hbw=pre_sync,
        delta_m_row=np.array([0, 80], dtype=np.int64),
    )
    assert peers_trivial == [], f"Trivial 80px neighbor diff on 2-step drop passed filter: {peers_trivial}"

    # Per-(robot, peer) Event-B cooldown: after triggering for (0, 1) at step 20, step 27 must skip (0, 1)
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[sorted(env.topo_managers[0].communities.keys())[0]],
            rendezvous_hub=None,
            predicted_teammate_cleared=[sorted(env.topo_managers[0].communities.keys())[0]],
            switch_to_rdv_after_first_comm=False,
            reason_summary="pred",
            macro_path=[(100.0, 100.0)],
            created_step=15,
        ),
        step=15,
    )
    env.step_count = 20
    assert env._check_event_b_trigger(0, [1]) is True
    env.step_count = 27
    peers_cd = env._filter_meaningful_event_b_peers(
        robot_id=0,
        reconnected_peers=[1],
        pre_merge_last_hbw=np.array([27, 20], dtype=np.int32),
        delta_m_row=np.array([0, 600], dtype=np.int64),
    )
    assert peers_cd == [], f"Per-pair Event-B cooldown failed: {peers_cd}"


def test_rf_blackout_priority_and_residual_plan_exhausted_no_event_a_loop():
    """rf_blackout must not mask target_cleared/mi_stall cooldown; residual_vf_router skips plan_exhausted storm."""
    rm = ReflectionManager(robot_id=0, memory_maxlen=5, window_size=10, i_ref=200.0, i_min=0.35, d_progress_min=8.0)
    rm.notify_plan_adopted(step=0, target_cid=4, robot_id=0)
    for s in range(1, 10):
        rm.update_step(step=s, delta_free=0.0, target_community_id=4, target_frontier_count=5, geo_dist_to_target=200.0)
    # On step 10: RF blackout happens right alongside low MI stall -> stall_trigger must NOT be masked by rf_trigger!
    ev10 = rm.update_step(
        step=10,
        delta_free=0.0,
        target_community_id=4,
        target_frontier_count=5,
        geo_dist_to_target=200.0,
        rf_blackout_entry=True,
    )
    assert ev10.reason == "mi_stall", f"rf_blackout masked mi_stall: {ev10}"

    # If rf_blackout fires alone on step 9, it must NOT delay step-10 mi_stall cooldown!
    rm.reset()
    rm.notify_plan_adopted(step=0, target_cid=4, robot_id=0)
    for s in range(1, 9):
        rm.update_step(step=s, delta_free=0.0, target_community_id=4, target_frontier_count=5, geo_dist_to_target=200.0)
    ev9 = rm.update_step(
        step=9, delta_free=0.0, target_community_id=4, target_frontier_count=5, geo_dist_to_target=200.0, rf_blackout_entry=True
    )
    assert ev9.reason == "rf_blackout_entry"
    ev10b = rm.update_step(step=10, delta_free=0.0, target_community_id=4, target_frontier_count=5, geo_dist_to_target=200.0)
    assert ev10b.triggered is True and ev10b.reason == "mi_stall", f"rf_blackout reset stall cooldown: {ev10b}"

    # FastSlowEnv residual_vf_router plan must NOT submit off-schedule plan_exhausted LLM requests before interval_max
    gt = _make_open_map(300)
    rm2 = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    cfg = FSConfig.for_regime("range_8m_blackout30")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_8m_blackout30",
        fs_config=cfg,
        seed=79,
        slow_planner=spy,
        reflection_manager=rm2,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 7):
        env.step_count = st
        env.prepare_step_observations()
    assert [s for rid, s in spy.submitted if rid == 0] == [5]

    tm0 = env.topo_managers[0]
    for cn in tm0.communities.values():
        cn.frontier_count = 0
        cn.valid_frontier_count = 0
    c0 = sorted(tm0.communities.keys())[0]
    env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    env.frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    env.current_plans[0] = SlowPlan(
        mode="EXPLORE",
        target_sequence=[c0],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="residual_vf_router",
        macro_path=[(220.0, 220.0)],
        created_step=18,
    )
    env.plan_adopted_step[0] = 18
    for st in range(19, 28):
        env.step_count = st
        env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
        env.prepare_step_observations()
    assert [s for rid, s in spy.submitted if rid == 0] == [5], (
        f"residual_vf_router still triggered off-schedule plan_exhausted LLM calls: {spy.submitted}"
    )


def test_target_cleared_with_valid_fallback_does_not_spam_off_schedule_llm():
    """When _pick_explore_fallback supplies an open frontier community, target_cleared must not spam off-schedule LLM interrupts."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True)
    cfg = FSConfig.for_regime("ideal")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="ideal",
        fs_config=cfg,
        seed=83,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 10):
        env.step_count = st
        env.prepare_step_observations()
    p0 = env.current_plans[0]
    assert p0 is not None and p0.target_sequence
    tm0 = env.topo_managers[0]
    cleared_cids = set(p0.target_sequence)
    other_cids = [c for c in tm0.communities if c not in cleared_cids]
    assert other_cids
    oc_far = max(
        other_cids,
        key=lambda c: (tm0.communities[c].centroid[0] - tm0.communities[p0.target_sequence[0]].centroid[0]) ** 2
        + (tm0.communities[c].centroid[1] - tm0.communities[p0.target_sequence[0]].centroid[1]) ** 2,
    )
    fx, fy = int(round(tm0.communities[oc_far].centroid[0])), int(round(tm0.communities[oc_far].centroid[1]))
    for cid in cleared_cids:
        if cid in tm0.communities:
            tm0.communities[cid].frontier_count = 0
            tm0.communities[cid].valid_frontier_count = 0
            for mx, my in tm0.communities[cid].member_coords:
                x0, x1 = max(4, int(mx) - 25), min(296, int(mx) + 25)
                y0, y1 = max(4, int(my) - 25), min(296, int(my) + 25)
                env.robot_beliefs[0][y0:y1, x0:x1] = 255
    for oc in other_cids:
        cnt = 10 if oc == oc_far else 0
        tm0.communities[oc].frontier_count = cnt
        tm0.communities[oc].valid_frontier_count = cnt
    vf_arr = np.array([[fx, fy]], dtype=np.int32)
    env.valid_frontiers[0] = vf_arr.copy()
    env.frontiers[0] = vf_arr.copy()
    env._last_vf_belief[0] = env.robot_beliefs[0].copy()

    r0_mem_before = list(rm.get_memories(0))
    for st in range(10, 26):
        env.step_count = st
        env.valid_frontiers[0] = vf_arr.copy()
        env.frontiers[0] = vf_arr.copy()
        env.robot_beliefs[0][200 + (st - 10), 20:260] = 255  # healthy ongoing scan gain in far unknown strip
        env._last_vf_belief[0] = env.robot_beliefs[0].copy()
        env.prepare_step_observations()

    assert list(rm.get_memories(0)) == r0_mem_before, (
        f"target_cleared fired Event-A on robot 0 even though healthy fallback community existed: {rm.get_memories(0)}"
    )
    assert [s for rid, s in spy.submitted if rid == 0] == [5], (
        f"Healthy fallback transition triggered off-schedule LLM calls: {spy.submitted}"
    )


def test_delayed_explore_adopt_and_low_frontier_stall_preserve_residual_router():
    """Active residual_vf_router must resist stale delayed BACKBONE_FAST LLM overwrites and low-frontier mi_stall interrupts."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True, window_size=10)
    cfg = FSConfig.for_regime("range_8m_blackout30")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_8m_blackout30",
        fs_config=cfg,
        seed=89,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 7):
        env.step_count = st
        env.prepare_step_observations()

    tm0 = env.topo_managers[0]
    c0 = sorted(tm0.communities.keys())[0]
    for cn in tm0.communities.values():
        cn.frontier_count = 0
        cn.valid_frontier_count = 0
    env.valid_frontiers[0] = np.array([[220, 220], [222, 220]], dtype=np.int32)
    env.frontiers[0] = np.array([[220, 220], [222, 220]], dtype=np.int32)
    env._residual_active_target_xy[0] = (220.0, 220.0)
    env._residual_active_path[0] = [(220.0, 220.0)]
    env._residual_target_set_step[0] = 20
    env.current_plans[0] = SlowPlan(
        mode="EXPLORE",
        target_sequence=[c0],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="residual_vf_router",
        macro_path=[(220.0, 220.0)],
        created_step=20,
        fast_behavior="THOROUGH_CLOSURE",
    )
    env.fast_behaviors[0] = "THOROUGH_CLOSURE"

    # Delayed EXPLORE response generated at step 5 arrives at step 22 -> must NOT clobber active residual_vf_router!
    env.step_count = 22
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[c0],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="stale_reply",
            macro_path=[(80.0, 80.0)],
            created_step=5,
            fast_behavior="BACKBONE_FAST",
        ),
        step=22,
    )
    assert env.current_plans[0].reason_summary == "residual_vf_router", (
        f"Delayed EXPLORE plan overwrote active residual_vf_router: {env.current_plans[0]}"
    )
    assert env.fast_behaviors[0] == "THOROUGH_CLOSURE"

    # When tail valid_frontiers <= 15 on heavy robot without active target yet, mi_stall must NOT queue LLM call before residual engages
    env._residual_active_target_xy[0] = None
    tm0.communities[c0].frontier_count = 5
    tm0.communities[c0].valid_frontier_count = 5
    env.current_plans[0] = SlowPlan(
        mode="EXPLORE",
        target_sequence=[c0],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="<=40c",
        macro_path=[(220.0, 220.0)],
        created_step=5,
        fast_behavior="BACKBONE_FAST",
    )
    for st in range(10, 26):
        env.step_count = st
        env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
        env._residual_zero_gain_streak[0] = 0
        env.prepare_step_observations()
    assert [s for rid, s in spy.submitted if rid == 0] == [5], (
        f"Low-frontier tail fired off-schedule LLM instead of letting residual_vf_router sweep: {spy.submitted}"
    )


def test_zero_frontier_scout_and_heavy_no_closure_spam_or_repeated_event_a():
    """Zero-frontier SCOUT must not fire fast_closure_due, HEAVY fires once with backoff, and Event-A must not spam at vf==0."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True, window_size=10)
    cfg = FSConfig.for_regime("range_8m_blackout30")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_8m_blackout30",
        team_roles=("HEAVY", "SCOUT"),
        fs_config=cfg,
        seed=91,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=5,
    )
    env.prepare_step_observations()
    for st in range(1, 10):
        env.step_count = st
        env.prepare_step_observations()

    # Simulate unsynced peer gap & full belief exploration -> valid_frontiers[0]==0, valid_frontiers[1]==0
    # while leaving a stale valid_frontier_count on a community between topo intervals
    env.last_highbw_sync_matrix[:] = -1
    env.last_highbw_sync_matrix[0, 0] = 9
    env.last_highbw_sync_matrix[1, 1] = 9
    env.unsynced_cells = [500, 500]
    for r in range(2):
        env.robot_beliefs[r] = gt.copy()
        env.valid_frontiers[r] = np.empty((0, 2), dtype=np.int32)
        env.frontiers[r] = np.empty((0, 2), dtype=np.int32)
        for cn in env.topo_managers[r].communities.values():
            cn.frontier_count = 4
            cn.valid_frontier_count = 4

    # Check allow_closure_rdv is enabled for both HEAVY and SCOUT when slow RDV active & non-ideal
    # (so SCOUT at vf==0 can switch to CLOSURE_RDV hub instead of wandering away on EXPLORE during recall)
    st_heavy, _ = env._build_direct_llm_inputs(0, env.topo_managers[0].community_graph, (50.0, 50.0))
    st_scout, _ = env._build_direct_llm_inputs(1, env.topo_managers[1].community_graph, (50.0, 50.0))
    assert st_heavy["allow_closure_rdv"] is True
    assert st_scout["allow_closure_rdv"] is True

    ev_before = rm.event_a_triggers
    # Step 11 (off topo_update_interval=5) through Step 29
    for st in range(11, 30):
        env.step_count = st
        for r in range(2):
            env.robot_beliefs[r] = gt.copy()
            env.valid_frontiers[r] = np.empty((0, 2), dtype=np.int32)
            env.frontiers[r] = np.empty((0, 2), dtype=np.int32)
        env.prepare_step_observations()
        if st == 11:
            assert all(
                int(getattr(cn, "valid_frontier_count", 0) or 0) == 0
                for cn in env.topo_managers[0].communities.values()
            ), "need_topo did not refresh stale valid_frontier_count>0 when valid_frontiers==0"

    r0_subs = [s for rid, s in spy.submitted if rid == 0]
    r1_subs = [s for rid, s in spy.submitted if rid == 1]
    assert len(r0_subs) <= 2, f"HEAVY hammered fast_closure_due every 4 steps: {r0_subs}"
    assert len(r1_subs) <= 2, f"SCOUT hammered fast_closure_due every 4 steps: {r1_subs}"
    assert (rm.event_a_triggers - ev_before) <= 2, (
        f"Event-A spammed repeatedly while vf==0: delta={rm.event_a_triggers - ev_before}"
    )

    # Terminal recall/host_confirmed robots must not trigger Event-A
    env.host_confirmed[0] = True
    env.valid_frontiers[0] = np.array([[220, 220]], dtype=np.int32)
    env.step_count = 31
    assert env._check_event_a_trigger(0, env.topo_managers[0].community_graph, (50.0, 50.0)) is False


def test_exhausted_fallback_does_not_reanchor_or_clobber_path_every_step():
    """When no open frontier communities remain while valid_frontiers > 0, Fixed-30/Ours must NOT snap anchor_b_from_first backward every frame."""
    import math
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=False, enabled_event_b=False, enable_memory=False)
    rm.is_periodic_only = True
    cfg = FSConfig.for_regime("range_12m_drop50")
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_12m_drop50",
        fs_config=cfg,
        seed=93,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        enable_residual_router=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 10):
        env.step_count = st
        env.prepare_step_observations()

    import copy
    tm0 = env.topo_managers[0]
    for cn in tm0.communities.values():
        cn.frontier_count = 0
        cn.valid_frontier_count = 0
    c_curr = min(
        tm0.communities.keys(),
        key=lambda c: math.hypot(tm0.communities[c].centroid[0] - 50.0, tm0.communities[c].centroid[1] - 50.0),
    )
    c_far = max(
        tm0.communities.keys(),
        key=lambda c: math.hypot(tm0.communities[c].centroid[0] - 50.0, tm0.communities[c].centroid[1] - 50.0),
    )
    if c_curr == c_far:
        c_far = int(c_curr) + 1
        cn_far = copy.deepcopy(tm0.communities[c_curr])
        cn_far.community_id = c_far
        cn_far.centroid = (220.0, 220.0)
        cn_far.frontier_count = 0
        cn_far.valid_frontier_count = 0
        tm0.communities[c_far] = cn_far
        cg0 = tm0.community_graph
        cg0.nodes[c_far] = cn_far
        cg0.adj.setdefault(c_curr, {})[c_far] = 240.0
        cg0.adj.setdefault(c_far, {})[c_curr] = 240.0
    tm0.communities[c_curr].frontier_count = 3  # raw sliver count > 0, valid_frontier_count == 0
    env._update_topo_for_robot = lambda *args, **kwargs: None  # keep exact sliver community state

    env.current_plans[0] = SlowPlan(
        mode="EXPLORE",
        target_sequence=[c_far],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="tail_plan",
        macro_path=[(140.0, 140.0), (220.0, 220.0)],
        created_step=6,
    )
    anchor_seen: List[bool] = []
    for st in range(10, 14):
        env.step_count = st
        env.valid_frontiers[0] = np.array([[220, 220], [222, 220]], dtype=np.int32)
        env.frontiers[0] = env.valid_frontiers[0].copy()
        env._last_vf_belief[0] = env.robot_beliefs[0].copy()
        env._update_communities_and_slow_plans(apply_host_portal=False)
        anchor_seen.append(bool(env.anchor_b_from_first[0]))
        assert env.current_plans[0].target_sequence == [c_far], (
            f"Empty fallback clobbered target_sequence when no open community exists: {env.current_plans[0].target_sequence}"
        )
    assert not any(anchor_seen), f"Fallback repeatedly latched anchor_b_from_first=True across steps: {anchor_seen}"



def test_light_scout_low_frontier_tail_skips_offschedule_mi_stall():
    """Light SCOUT in low-frontier sliver tail (0 < vf <= 15) must not spam mi_stall Event-A every 15 steps."""
    gt = _make_open_map(300)
    rm = ReflectionManager(enabled_event_a=True, enabled_event_b=True, enable_memory=True, window_size=10)
    cfg = FSConfig.for_regime("range_8m_blackout30")
    cfg.llm.plan_interval_min = 15
    cfg.llm.plan_interval_max = 30
    spy = _SpyAsyncLLMPlanner()
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(50, 50),
        regime="range_8m_blackout30",
        team_roles=("HEAVY", "SCOUT"),
        fs_config=cfg,
        seed=92,
        slow_planner=spy,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=999,
    )
    env.prepare_step_observations()
    for st in range(1, 10):
        env.step_count = st
        env.prepare_step_observations()

    tm1 = env.topo_managers[1]
    c1 = sorted(tm1.communities.keys())[0]
    tm1.communities[c1].frontier_count = 5
    tm1.communities[c1].valid_frontier_count = 5
    for st in range(10, 28):
        env.step_count = st
        env.valid_frontiers[1] = np.array([[220, 220], [222, 220]], dtype=np.int32)
        env.prepare_step_observations()

    r1_subs = [s for rid, s in spy.submitted if rid == 1]
    assert r1_subs == [7], f"SCOUT low-frontier tail fired off-schedule mi_stall: {r1_subs}"


