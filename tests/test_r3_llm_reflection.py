"""Black-box acceptance tests for Milestone 3 (R3 Live vLLM + Dual-Event Reflection):
1. Live vLLM endpoint health & LLMSlowPlanner contract:
   - /v1/models healthy with Qwen/Qwen2.5-7B-Instruct
   - Graph-to-Text prompt token budget [700, 1200] across initial/mid/large graphs
   - 100% SlowPlanSchema validity, reachable target_sequence (1..3), fallback_used==False
   - Non-blocking async submit (< 5 ms) & poll while fast-loop dummy ticks advance
2. ReflectionManager unit & boundary checks:
   - Event A (W=10 MI proxy <= 0.35 or target cleared, cooldown, FIFO maxlen <= 5)
   - Event B (epsilon_ToM > 0.3 triggers <=30-char calibration memory + force_replan; <=0.3 does not)
3. End-to-end complex maze stepwise multi-robot trace -> results/r3_stepwise_trace.log
"""

import asyncio
import json
import math
import os
import sys
import time
import urllib.request

import networkx as nx
import numpy as np
import pytest
import torch
from pydantic import ValidationError

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.fs_config import (
    CO_FEATURE_DIM,
    EMBEDDING_DIM,
    FSConfig,
    K_SIZE,
    MAX_TEAMMATES,
    NODE_INPUT_DIM,
)
from env.fs_env import FastSlowEnv
from env.topo_community import CommunityGraph, CommunityNode
from model.attention_net import AttentionPolicyNet
from planner.llm_slow_planner import (
    LLMSlowPlanner,
    SlowPlanSchema,
    _ABLATED_SYSTEM_PROMPT,
    _SYSTEM_PROMPT,
    _bfs_reachable,
    _dijkstra_community_dists,
    _extract_graph_structures,
    _shortest_community_path_safe,
)
from planner.reflection_manager import ReflectionManager
from train_and_eval.eval_comm_stress import (
    LLMSlowPlannerEnvAdapter,
    ReflectionManagerEnvAdapter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_community_graph(n_comm: int, semantic: bool = False, all_cleared: bool = False) -> CommunityGraph:
    """Build a connected synthetic CommunityGraph with n_comm nodes."""
    nodes = {}
    adj = {i: {} for i in range(n_comm)}
    cols = max(2, int(np.ceil(np.sqrt(n_comm))))
    room_cycle = ("CORRIDOR", "LIVING_HALL", "BEDROOM", "KITCHEN", "BATHROOM", "OFFICE_STUDY", "UTILITY_STORAGE")
    for i in range(n_comm):
        r, c = i // cols, i % cols
        cx, cy = 80.0 + c * 90.0, 80.0 + r * 90.0
        f_cnt = 0 if (all_cleared or (i == 0 and n_comm > 4)) else (5 + (i % 7) * 3)
        kwargs = {}
        if semantic:
            rt = room_cycle[i % len(room_cycle)]
            is_corr = rt in ("CORRIDOR", "LIVING_HALL")
            kwargs = {
                "dominant_room_type": rt,
                "exit_degree": 0,
                "mean_rf_shield": 0.65 if rt == "UTILITY_STORAGE" else (0.15 if is_corr else 0.30),
                "has_heavy_only": bool(rt == "UTILITY_STORAGE" and i > 1),
                "has_debris": bool(i % 5 == 3),
                "corridor_open_frontiers": int(max(1, f_cnt // 2)) if (is_corr and f_cnt > 0) else 0,
                "known_free_m2": float(18.0 + (i % 4) * 6.0),
            }
        nodes[i] = CommunityNode(
            cid=i,
            centroid=np.array([cx, cy], dtype=np.float64),
            member_coords=[(int(cx), int(cy)), (int(cx + 10), int(cy))],
            area=2500.0,
            frontier_count=f_cnt,
            total_utility=float(f_cnt * 2.0),
            visited_ratio=1.0 if f_cnt == 0 else round(0.1 * (i % 5), 2),
            is_cleared=(f_cnt == 0),
            last_updated_step=0,
            **kwargs,
        )
    for i in range(n_comm):
        r, c = i // cols, i % cols
        for dr, dc in ((1, 0), (0, 1)):
            nr, nc = r + dr, c + dc
            j = nr * cols + nc
            if nr >= 0 and nc < cols and j < n_comm:
                adj[i][j] = 90.0
                adj[j][i] = 90.0
    # Ensure last node connects if grid row incomplete
    if n_comm >= 2 and not adj[n_comm - 1]:
        adj[n_comm - 1][n_comm - 2] = 90.0
        adj[n_comm - 2][n_comm - 1] = 90.0
    if semantic:
        for i, cn in nodes.items():
            cn.exit_degree = len(adj[i])
    node_to_cid = {pt: cid for cid, cn in nodes.items() for pt in cn.member_coords}
    return CommunityGraph(nodes=nodes, adj=adj, node_to_cid=node_to_cid)


# ---------------------------------------------------------------------------
# 1. Live vLLM Endpoint & LLMSlowPlanner Contract
# ---------------------------------------------------------------------------

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
VLLM_MODEL_NAME = os.environ.get("VLLM_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")


def test_vllm_endpoint_healthy():
    api_key = (os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(f"{VLLM_BASE_URL}/models", headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))
    model_ids = [item.get("id") for item in payload.get("data", [])]
    if api_key:
        assert len(model_ids) > 0, f"Empty model list from {VLLM_BASE_URL}"
    else:
        assert VLLM_MODEL_NAME in model_ids, f"Unexpected models: {model_ids}"


def test_llm_slow_planner_token_budget_schema_reachability_and_no_fallback():
    planner = LLMSlowPlanner(
        base_url=VLLM_BASE_URL,
        model_name=VLLM_MODEL_NAME,
        timeout_sec=30.0,
        use_guided_json=True,
    )
    try:
        cases = [
            (
                "initial",
                _make_synthetic_community_graph(10, semantic=True),
                {
                    "robot_id": 0,
                    "curr_cid": 0,
                    "own_pos": (80.0, 80.0),
                    "role": "HEAVY",
                    "clearance": "heavy",
                    "mission_directive": "Map multi-exit corridors first before sweeping dead-end rooms.",
                    "mode": "EXPLORE",
                    "unsynced_gain": 0,
                    "last_sync_step": 0,
                    "stale_peers_count": 0,
                    "step": 0,
                },
                [],
                [],
            ),
            (
                "mid",
                _make_synthetic_community_graph(16, semantic=True),
                {
                    "robot_id": 0,
                    "curr_cid": 0,
                    "own_pos": (80.0, 80.0),
                    "role": "SCOUT",
                    "clearance": "light",
                    "mission_directive": "Keep light SCOUT out of heavy-only rooms; pair with RELAY sync.",
                    "mode": "EXPLORE",
                    "unsynced_gain": 900,
                    "last_sync_step": 10,
                    "steps_since_last_high_bw_sync": 18,
                    "stale_peers_count": 2,
                    "rssi_summary": {"R1": 2, "R2": 1, "R3": 0},
                    "step": 28,
                },
                [
                    {"rid": 1, "role": "RELAY", "mode": "EXPLORE", "matched_cid": 5, "unsynced_gain_lvl": 4, "known_free_lvl": 9, "eta_or_stall": 3, "anomaly_flag": 0, "speed_bias": 0.92, "age_steps": 6},
                    {"rid": 2, "role": "HEAVY", "mode": "EXPLORE", "matched_cid": 9, "unsynced_gain_lvl": 3, "known_free_lvl": 7, "eta_or_stall": 5, "anomaly_flag": 2, "speed_bias": 1.10, "age_steps": 12},
                    {"rid": 3, "role": "SCOUT", "mode": "RENDEZVOUS", "matched_cid": 6, "unsynced_gain_lvl": 8, "known_free_lvl": 11, "eta_or_stall": 2, "anomaly_flag": 0, "speed_bias": 1.0, "age_steps": 2},
                ],
                ["C2 cleared; replan", "ToM 0.67:C4 unclr"],
            ),
            (
                "large",
                _make_synthetic_community_graph(25, semantic=True),
                {
                    "robot_id": 0,
                    "curr_cid": 0,
                    "own_pos": (80.0, 80.0),
                    "role": "HEAVY",
                    "clearance": "heavy",
                    "mission_directive": "Assign scouts to outer rooms and heavy units to obstructed corridors.",
                    "mode": "EXPLORE",
                    "unsynced_gain": 3200,
                    "last_sync_step": 20,
                    "steps_since_last_high_bw_sync": 55,
                    "stale_peers_count": 3,
                    "rssi_summary": {"R1": 1, "R2": 0, "R3": 1, "R4": 2},
                    "step": 75,
                },
                [
                    {"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 12, "unsynced_gain_lvl": 9, "known_free_lvl": 14, "eta_or_stall": 4, "anomaly_flag": 0, "speed_bias": 0.85, "age_steps": 15},
                    {"rid": 2, "role": "HEAVY", "mode": "EXPLORE", "matched_cid": 20, "unsynced_gain_lvl": 6, "known_free_lvl": 11, "eta_or_stall": 6, "anomaly_flag": 3, "speed_bias": 0.72, "age_steps": 20},
                    {"rid": 3, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 15, "unsynced_gain_lvl": 5, "known_free_lvl": 12, "eta_or_stall": 3, "anomaly_flag": 1, "speed_bias": 1.05, "age_steps": 10},
                    {"rid": 4, "role": "RELAY", "mode": "RENDEZVOUS", "matched_cid": 10, "unsynced_gain_lvl": 11, "known_free_lvl": 16, "eta_or_stall": 2, "anomaly_flag": 0, "speed_bias": 1.0, "age_steps": 4},
                ],
                [
                    "Stall C3 MI=0.22",
                    "ToM 0.67:C7 unclr",
                    "C11 cleared; replan",
                    "ToM 0.50:C14 clr",
                    "Stall C18 MI=0.18",
                ],
            ),
        ]

        valid_diagnoses = {
            "none",
            "teammate_faster_than_expected",
            "teammate_stalled_or_blocked",
            "missed_rdv_timeout",
            "overlap_risk",
        }
        for label, cg, self_state, mates, mems in cases:
            msgs = planner.build_messages(
                self_state=self_state,
                community_graph=cg,
                teammate_beliefs=mates,
                reflection_memories=mems,
            )
            joined_prompt = "\n".join(m["content"] for m in msgs)
            for forbidden_substr in ("Directive:", "rdv_signal", "rdv_hub_hint"):
                assert forbidden_substr not in joined_prompt, f"[{label}] Crutch substring {forbidden_substr!r} found in prompt"

            est_toks = planner.estimate_prompt_tokens(msgs)
            assert 700 <= est_toks <= 1200, f"[{label}] estimate_prompt_tokens={est_toks} out of [700, 1200]"

            res = planner.plan_sync(
                self_state=self_state,
                community_graph=cg,
                teammate_beliefs=mates,
                reflection_memories=mems,
            )
            print(
                f" [vLLM {label}] est_toks={est_toks} prompt_toks={res.prompt_tokens} "
                f"comp_toks={res.completion_tokens} latency_s={res.async_llm_latency_sec:.3f} "
                f"mode={res.plan.mode} beh={res.plan.fast_behavior} conf={res.plan.guidance_confidence:.2f} "
                f"targets={res.plan.target_sequence}"
            )
            assert res.used_fallback is False, f"[{label}] fallback used: {res.error_message}"
            assert 700 <= res.prompt_tokens <= 1200, f"[{label}] live LLM prompt_tokens={res.prompt_tokens} out of [700, 1200]"

            assert isinstance(res.plan, SlowPlanSchema)
            assert res.plan.mode in {"EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"}
            assert res.plan.fast_behavior in {"BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"}
            assert 0.2 <= res.plan.guidance_confidence <= 1.0
            assert isinstance(res.plan.unseen_branch_forecast, dict)
            assert res.plan.divergence_diagnosis in valid_diagnoses
            assert 1 <= len(res.plan.target_sequence) <= 3
            assert isinstance(res.plan.switch_to_rdv_after_first_comm, bool)
            expected_irdv = 1.0 if res.plan.mode in ("RENDEZVOUS", "CLOSURE_RDV") else 0.0
            assert res.i_rdv == expected_irdv

            comms, adj = _extract_graph_structures(cg)
            reachable = _bfs_reachable(self_state["curr_cid"], comms, adj)
            for cid in res.plan.target_sequence:
                assert cid in reachable, f"[{label}] target cid {cid} not reachable in G_g"
            assert len(res.macro_path) >= 1
    finally:
        planner.close()


def test_llm_slow_planner_v2_scout_safety_and_autonomous_closure_rdv():
    planner = LLMSlowPlanner(
        base_url=VLLM_BASE_URL,
        model_name=VLLM_MODEL_NAME,
        timeout_sec=30.0,
        use_guided_json=True,
    )
    try:
        # 1) Safety-only validate_and_repair_plan: never overrides LLM mode, removes heavy_only for SCOUT
        cg_safe = _make_synthetic_community_graph(6, semantic=True)
        for cid in cg_safe.nodes:
            cg_safe.nodes[cid].has_heavy_only = False
            cg_safe.nodes[cid].frontier_count = 6
        cg_safe.nodes[2].has_heavy_only = True
        cg_safe.nodes[2].frontier_count = 25

        raw_scout_heavy = SlowPlanSchema(
            unseen_branch_forecast={"C2": "DEEP_WING"},
            predicted_teammate_cleared={"1": ["C1"]},
            divergence_diagnosis="none",
            mode="EXPLORE",
            fast_behavior="BACKBONE_FAST",
            guidance_confidence=0.9,
            target_sequence=[2, 3],
            rendezvous_hub=None,
            switch_to_rdv_after_first_comm=False,
            reason_summary="scout test",
        )
        rep_scout, was_rep_scout = planner.validate_and_repair_plan(
            raw_scout_heavy,
            curr_cid=0,
            own_pos=(80.0, 80.0),
            community_graph=cg_safe,
            robot_clearance="light",
        )
        assert was_rep_scout is True
        assert rep_scout.mode == "EXPLORE"
        assert 2 not in rep_scout.target_sequence
        assert len(rep_scout.target_sequence) >= 1

        # Mode autonomy preserved: CLOSURE_RDV not overridden when allow_closure_rdv=True
        raw_closure = SlowPlanSchema(
            mode="CLOSURE_RDV",
            fast_behavior="THOROUGH_CLOSURE",
            guidance_confidence=0.85,
            target_sequence=[1],
            rendezvous_hub=1,
            switch_to_rdv_after_first_comm=False,
            reason_summary="closure test",
        )
        rep_closure, _ = planner.validate_and_repair_plan(
            raw_closure,
            curr_cid=0,
            own_pos=(80.0, 80.0),
            community_graph=cg_safe,
            robot_clearance="light",
            allow_closure_rdv=True,
        )
        assert rep_closure.mode == "CLOSURE_RDV"
        rep_demoted, _ = planner.validate_and_repair_plan(
            raw_closure,
            curr_cid=0,
            own_pos=(80.0, 80.0),
            community_graph=cg_safe,
            robot_clearance="light",
            allow_closure_rdv=False,
        )
        assert rep_demoted.mode == "RENDEZVOUS"

        # 2) Live DeepSeek SCOUT clearance compliance
        res_scout = planner.plan_sync(
            self_state={
                "robot_id": 1,
                "curr_cid": 0,
                "own_pos": (80.0, 80.0),
                "role": "SCOUT",
                "clearance": "light",
                "mission_directive": "Keep light SCOUT units out of heavy_only rooms; explore safe corridors.",
                "known_free_m2": 64.0,
                "local_frontier_cnt": 50,
                "stale_peers_count": 0,
                "step": 12,
            },
            community_graph=cg_safe,
            teammate_beliefs=[
                {"rid": 0, "role": "HEAVY", "mode": "EXPLORE", "matched_cid": 4, "unsynced_gain_lvl": 2, "known_free_lvl": 6, "eta_or_stall": 2, "anomaly_flag": 0, "speed_bias": 1.0, "age_steps": 3}
            ],
            reflection_memories=[],
        )
        assert res_scout.used_fallback is False, f"SCOUT fallback: {res_scout.error_message}"
        assert 2 not in res_scout.plan.target_sequence

        # 3) Live DeepSeek autonomous CLOSURE_RDV when local_frontier_cnt == 0 + un-synced teammates
        cg_cleared = _make_synthetic_community_graph(8, semantic=True, all_cleared=True)
        res_closure = planner.plan_sync(
            self_state={
                "robot_id": 0,
                "curr_cid": 1,
                "own_pos": (170.0, 80.0),
                "role": "HEAVY",
                "clearance": "heavy",
                "mission_directive": "Trigger CLOSURE_RDV to merge full map when local frontiers are 0 and teammates remain unsynced.",
                "mode": "EXPLORE",
                "known_free_m2": 140.0,
                "local_frontier_cnt": 0,
                "unsynced_gain": 4200,
                "steps_since_last_high_bw_sync": 45,
                "stale_peers_count": 2,
                "rssi_summary": {"R1": 0, "R2": 1},
                "step": 88,
            },
            community_graph=cg_cleared,
            teammate_beliefs=[
                {"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 5, "unsynced_gain_lvl": 8, "known_free_lvl": 14, "eta_or_stall": 3, "anomaly_flag": 5, "speed_bias": 1.0, "age_steps": 22},
                {"rid": 2, "role": "RELAY", "mode": "CLOSURE_RDV", "matched_cid": 3, "unsynced_gain_lvl": 7, "known_free_lvl": 12, "eta_or_stall": 2, "anomaly_flag": 5, "speed_bias": 0.95, "age_steps": 8},
            ],
            reflection_memories=["0 fr, peers unsynced; CLOSURE"],
        )
        assert res_closure.used_fallback is False, f"CLOSURE fallback: {res_closure.error_message}"
        assert 700 <= res_closure.prompt_tokens <= 1200
        assert res_closure.plan.mode in {"CLOSURE_RDV", "RENDEZVOUS"}
        assert res_closure.plan.mode == "CLOSURE_RDV", f"Expected autonomous CLOSURE_RDV, got {res_closure.plan}"
        assert res_closure.i_rdv == 1.0
        assert res_closure.plan.rendezvous_hub in cg_cleared.nodes
    finally:
        planner.close()


def test_llm_slow_planner_25_nodes_5_peers_explicit_divlog_retains_communities_and_budget():
    planner = LLMSlowPlanner(
        base_url=VLLM_BASE_URL,
        model_name=VLLM_MODEL_NAME,
        timeout_sec=30.0,
        use_guided_json=True,
    )
    try:
        cg = _make_synthetic_community_graph(25, semantic=True)
        mates_5 = [
            {"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 12, "unsynced_gain_lvl": 9, "known_free_lvl": 14, "eta_or_stall": 4, "anomaly_flag": 0, "speed_bias": 0.85, "age_steps": 15},
            {"rid": 2, "role": "HEAVY", "mode": "EXPLORE", "matched_cid": 20, "unsynced_gain_lvl": 6, "known_free_lvl": 11, "eta_or_stall": 6, "anomaly_flag": 3, "speed_bias": 0.72, "age_steps": 20},
            {"rid": 3, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 15, "unsynced_gain_lvl": 5, "known_free_lvl": 12, "eta_or_stall": 3, "anomaly_flag": 1, "speed_bias": 1.05, "age_steps": 10},
            {"rid": 4, "role": "RELAY", "mode": "RENDEZVOUS", "matched_cid": 10, "unsynced_gain_lvl": 11, "known_free_lvl": 16, "eta_or_stall": 2, "anomaly_flag": 0, "speed_bias": 1.00, "age_steps": 4},
            {"rid": 5, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 22, "unsynced_gain_lvl": 4, "known_free_lvl": 9, "eta_or_stall": 5, "anomaly_flag": 2, "speed_bias": 1.15, "age_steps": 18},
        ]
        div_log_5 = [
            "ToM R1 mismatch C12 unclr vs C11 clr; slow bias=0.85",
            "MissRDV R2 t=20 at C10 hub; rerouting around RF shield",
            "Blk C13 heavy debris stalled R3 scout; fallback to C15",
            "RF blackout C18 shield=0.72 dropped R2 narrowband link",
            "Overlap risk C20/C22 between R2 and R5; split outer wing",
        ]
        mems_5 = [
            "Stall C3 MI=0.22",
            "ToM 0.67:C7 unclr",
            "C11 cleared; replan",
            "ToM 0.50:C14 clr",
            "Stall C18 MI=0.18",
        ]
        self_state_explicit = {
            "robot_id": 0,
            "curr_cid": 0,
            "own_pos": (80.0, 80.0),
            "role": "HEAVY",
            "clearance": "heavy",
            "mission_directive": "Assign scouts to outer rooms and heavy units to obstructed corridors.",
            "mode": "EXPLORE",
            "unsynced_gain": 3200,
            "last_sync_step": 20,
            "steps_since_last_high_bw_sync": 55,
            "stale_peers_count": 4,
            "rssi_summary": {"R1": 1, "R2": 0, "R3": 1, "R4": 2, "R5": 1},
            "divergence_log": div_log_5,
            "step": 75,
        }
        msgs = planner.build_messages(
            self_state=self_state_explicit,
            community_graph=cg,
            teammate_beliefs=mates_5,
            reflection_memories=mems_5,
        )
        user_content = msgs[1]["content"]
        state_str = user_content.split("STATE_JSON:", 1)[1].split("\n", 1)[0]
        state_obj = json.loads(state_str)
        kept_comms = len(state_obj["semantic_communities"])
        assert kept_comms >= 16, f"Expected >= 16 communities retained (not truncated to 8), got {kept_comms}"

        est_toks = planner.estimate_prompt_tokens(msgs)
        assert 700 <= est_toks <= 1200, f"est_toks={est_toks} out of [700, 1200]"

        res = planner.plan_sync(
            self_state=self_state_explicit,
            community_graph=cg,
            teammate_beliefs=mates_5,
            reflection_memories=mems_5,
        )
        print(
            f" [vLLM 25n-6r-divlog] kept_comms={kept_comms} est_toks={est_toks} "
            f"prompt_toks={res.prompt_tokens} comp_toks={res.completion_tokens} "
            f"used_fallback={res.used_fallback}"
        )
        assert res.used_fallback is False, f"25-node 6-robot fallback: {res.error_message}"
        assert 700 <= res.prompt_tokens <= 1200, f"live prompt_tokens={res.prompt_tokens} out of [700, 1200]"

        # When divergence_log is omitted, reflection_memories must NOT be duplicated into divergence_log
        self_state_no_div = dict(self_state_explicit)
        self_state_no_div.pop("divergence_log", None)
        msgs_no_div = planner.build_messages(
            self_state=self_state_no_div,
            community_graph=cg,
            teammate_beliefs=mates_5,
            reflection_memories=mems_5,
        )
        state_no_div = json.loads(msgs_no_div[1]["content"].split("STATE_JSON:", 1)[1].split("\n", 1)[0])
        div_field = state_no_div.get("divergence_log", [])
        mem_field = state_no_div.get("reflection_memories", [])
        assert not (set(div_field) & set(mem_field)), (
            f"reflection_memories duplicated in divergence_log: div={div_field}, mem={mem_field}"
        )
    finally:
        planner.close()


def test_llm_slow_planner_scout_light_clearance_heavy_only_bridge_blocking():
    planner = LLMSlowPlanner(use_guided_json=False)
    try:
        # Linear bridge topology: C0 (safe) -- C1 (heavy_only) -- C2 (safe)
        nodes_lin = {
            0: CommunityNode(0, np.array([50.0, 50.0]), [(50, 50)], 200.0, 0, 0.0, 1.0, True, 0, "CORRIDOR", 1, 0.1, False, False, 0, 20.0),
            1: CommunityNode(1, np.array([150.0, 50.0]), [(150, 50)], 200.0, 15, 30.0, 0.0, False, 0, "UTILITY_STORAGE", 2, 0.8, True, False, 0, 20.0),
            2: CommunityNode(2, np.array([250.0, 50.0]), [(250, 50)], 200.0, 20, 40.0, 0.0, False, 0, "BEDROOM", 1, 0.1, False, False, 0, 20.0),
        }
        adj_lin = {0: {1: 100.0}, 1: {0: 100.0, 2: 100.0}, 2: {1: 100.0}}
        cg_lin = CommunityGraph(nodes=nodes_lin, adj=adj_lin, node_to_cid={(50, 50): 0, (150, 50): 1, (250, 50): 2})

        gg_lin = nx.Graph()
        gg_lin.add_edge((50, 50), (150, 50), weight=100.0)
        gg_lin.add_edge((150, 50), (250, 50), weight=100.0)

        comms_l, adj_l = _extract_graph_structures(cg_lin)
        assert _bfs_reachable(0, comms_l, adj_l, blocked_cids={1}) == {0}
        assert _dijkstra_community_dists(0, comms_l, adj_l, blocked_cids={1}) == {0: 0.0}
        assert _shortest_community_path_safe(0, 2, comms_l, adj_l, blocked_cids={1}) == [0]

        raw_exp = SlowPlanSchema(
            mode="EXPLORE",
            target_sequence=[2],
            rendezvous_hub=None,
            reason_summary="try crossing C1 to C2",
        )
        rep_exp, was_rep_exp = planner.validate_and_repair_plan(
            raw_exp, curr_cid=0, own_pos=(50.0, 50.0), community_graph=cg_lin, robot_clearance="light"
        )
        assert was_rep_exp is True
        assert rep_exp.target_sequence == [0]

        raw_rdv = SlowPlanSchema(
            mode="RENDEZVOUS",
            target_sequence=[2],
            rendezvous_hub=2,
            reason_summary="rdv across C1",
        )
        rep_rdv, was_rep_rdv = planner.validate_and_repair_plan(
            raw_rdv, curr_cid=0, own_pos=(50.0, 50.0), community_graph=cg_lin, robot_clearance="light"
        )
        assert was_rep_rdv is True
        assert rep_rdv.rendezvous_hub == 0
        assert rep_rdv.target_sequence == [0]

        ord_cids, macro_path = planner.solve_tsp_macro_path(
            (50.0, 50.0), [2], cg_lin, curr_cid=0, global_graph=gg_lin, robot_clearance="light"
        )
        assert 1 not in ord_cids and 2 not in ord_cids
        assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in macro_path)
        assert all(math.hypot(pt[0] - 250.0, pt[1] - 50.0) > 1.0 for pt in macro_path)

        # Runtime state transition threads robot_clearance="light" and does not cross C1
        from planner.llm_slow_planner import SlowPlanResult
        st_res = SlowPlanResult(
            robot_id=1,
            request_id=1,
            plan=SlowPlanSchema(
                mode="EXPLORE",
                target_sequence=[0],
                rendezvous_hub=2,
                switch_to_rdv_after_first_comm=True,
                reason_summary="init",
            ),
            raw_plan=raw_exp,
            repaired=False,
            macro_path=[(50.0, 50.0)],
            ordered_target_cids=[0],
            target_community_id=0,
            mode="EXPLORE",
            i_rdv=0.0,
            async_llm_latency_sec=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            robot_clearance="light",
        )
        rt = planner.adopt_plan(1, st_res, step=0)
        assert rt.robot_clearance == "light"
        tr = planner.step_runtime_transition(
            robot_id=1,
            received_comm_event=True,
            first_target_completed=False,
            estimated_map_delta=0.0,
            min_map_delta=100.0,
            teammate_beliefs=[{"rid": 0, "matched_cid": 2, "unsynced_gain_lvl": 8}],
            community_graph=cg_lin,
            own_pos=(50.0, 50.0),
            curr_cid=0,
            global_graph=gg_lin,
        )
        assert tr is not None
        assert tr.rendezvous_hub == 0
        assert tr.target_sequence == [0]
        assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in tr.macro_path)

        # Diamond graph: C0--C1(heavy)--C2 (200px) vs safe detour C0--C3(safe)--C2 (360px)
        nodes_dia = {
            0: CommunityNode(0, np.array([50.0, 50.0]), [(50, 50)], 200.0, 0, 0.0, 1.0, True, 0, "CORRIDOR", 2, 0.1, False, False, 0, 20.0),
            1: CommunityNode(1, np.array([150.0, 50.0]), [(150, 50)], 200.0, 0, 0.0, 0.0, True, 0, "UTILITY_STORAGE", 2, 0.8, True, False, 0, 20.0),
            2: CommunityNode(2, np.array([250.0, 50.0]), [(250, 50)], 200.0, 12, 24.0, 0.0, False, 0, "BEDROOM", 2, 0.1, False, False, 0, 20.0),
            3: CommunityNode(3, np.array([150.0, 200.0]), [(150, 200)], 200.0, 6, 12.0, 0.0, False, 0, "CORRIDOR", 2, 0.1, False, False, 0, 20.0),
        }
        adj_dia = {
            0: {1: 100.0, 3: 180.0},
            1: {0: 100.0, 2: 100.0},
            2: {1: 100.0, 3: 180.0},
            3: {0: 180.0, 2: 180.0},
        }
        cg_dia = CommunityGraph(nodes=nodes_dia, adj=adj_dia, node_to_cid={(50, 50): 0, (150, 50): 1, (250, 50): 2, (150, 200): 3})
        gg_dia = nx.Graph()
        gg_dia.add_edge((50, 50), (150, 50), weight=100.0)
        gg_dia.add_edge((150, 50), (250, 50), weight=100.0)
        gg_dia.add_edge((50, 50), (150, 200), weight=180.0)
        gg_dia.add_edge((150, 200), (250, 50), weight=180.0)

        comms_d, adj_d = _extract_graph_structures(cg_dia)
        assert _shortest_community_path_safe(0, 2, comms_d, adj_d, blocked_cids={1}) == [0, 3, 2]
        dists_d = _dijkstra_community_dists(0, comms_d, adj_d, blocked_cids={1})
        assert dists_d[2] > 300.0 and 1 not in dists_d

        ord_d, mp_d = planner.solve_tsp_macro_path(
            (50.0, 50.0), [2], cg_dia, curr_cid=0, global_graph=gg_dia, robot_clearance="light"
        )
        assert ord_d == [2]
        assert any(math.hypot(pt[0] - 150.0, pt[1] - 200.0) < 1.0 for pt in mp_d)
        assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in mp_d)
    finally:
        planner.close()


def test_slow_plan_schema_guided_json_and_system_prompt_alignment():
    schema = SlowPlanSchema.model_json_schema()
    ptc_schema = schema["properties"]["predicted_teammate_cleared"]
    assert ptc_schema["type"] == "array"
    assert ptc_schema["items"]["type"] == "integer"

    diag_prop = schema["properties"]["divergence_diagnosis"]
    expected_diags = {
        "none",
        "teammate_faster_than_expected",
        "teammate_stalled_or_blocked",
        "missed_rdv_timeout",
        "overlap_risk",
    }
    assert set(diag_prop.get("enum", [])) == expected_diags

    assert '"predicted_teammate_cleared":{"1":["C2"]}' not in _SYSTEM_PROMPT
    assert '"predicted_teammate_cleared":[int]' in _SYSTEM_PROMPT

    with pytest.raises(ValidationError):
        SlowPlanSchema(
            mode="HOLD_RELAY",
            target_sequence=[0],
            reason_summary="invalid mode must fail",
        )

    # _async_call_vllm must NOT coerce "HOLD_RELAY" into "EXPLORE" before SlowPlanSchema.model_validate
    class _FakeResp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def raise_for_status(self):
            return None

        async def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "mode": "HOLD_RELAY",
                                    "target_sequence": [0],
                                    "reason_summary": "legacy mode",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 800, "completion_tokens": 30},
            }

    class _FakeSession:
        def post(self, *args, **kwargs):
            return _FakeResp()

    planner = LLMSlowPlanner(base_url="http://127.0.0.1:8000/v1", use_guided_json=False)
    try:
        async def _fake_get_session():
            return _FakeSession()

        planner._loop_thread._get_session = _fake_get_session  # type: ignore[method-assign]
        cg = _make_synthetic_community_graph(4, semantic=True)
        res = asyncio.run(
            planner._async_call_vllm(
                messages=[{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": "x"}],
                self_state={"robot_id": 0, "curr_cid": 0, "own_pos": (80.0, 80.0)},
                community_graph=cg,
                teammate_beliefs=[],
            )
        )
        assert res["used_fallback"] is True
        assert "HOLD_RELAY" in res["error_message"] or "ValidationError" in res["error_message"]
    finally:
        planner.close()


def test_llm_slow_planner_non_blocking_async_execution():
    planner = LLMSlowPlanner(
        base_url=VLLM_BASE_URL,
        model_name=VLLM_MODEL_NAME,
        timeout_sec=30.0,
        use_guided_json=True,
    )
    cg = _make_synthetic_community_graph(12)
    self_state = {
        "robot_id": 0,
        "curr_cid": 0,
        "own_pos": (80.0, 80.0),
        "mode": "EXPLORE",
        "unsynced_gain": 600,
        "last_sync_step": 0,
        "step": 15,
    }
    try:
        t0 = time.perf_counter()
        req_id = planner.submit_plan_request(self_state=self_state, community_graph=cg)
        submit_ms = (time.perf_counter() - t0) * 1000.0
        assert req_id >= 1
        assert submit_ms < 5.0, f"submit_plan_request took {submit_ms:.2f} ms (>= 5 ms)"

        fast_ticks = 0
        res = None
        deadline = time.perf_counter() + 30.0
        while time.perf_counter() < deadline:
            res = planner.poll_completed_plan(robot_id=0)
            if res is not None:
                break
            fast_ticks += 1
            time.sleep(0.005)

        assert res is not None, "Async LLM plan did not resolve before deadline"
        print(
            f" [Async] submit_ms={submit_ms:.3f} fast_ticks={fast_ticks} "
            f"llm_latency_s={res.async_llm_latency_sec:.3f} prompt_toks={res.prompt_tokens}"
        )
        assert fast_ticks >= 1, "Fast loop never ticked while LLM request was in flight"
        assert res.used_fallback is False, f"Async call used fallback: {res.error_message}"
        assert len(res.macro_path) >= 1
    finally:
        planner.close()


# ---------------------------------------------------------------------------
# 2. ReflectionManager Unit & Boundary Checks
# ---------------------------------------------------------------------------

def test_reflection_manager_event_a_stall_cleared_cooldown_and_fifo():
    rm = ReflectionManager(
        robot_id=0,
        memory_maxlen=5,
        window_size=10,
        i_ref=200.0,
        i_min=0.35,
        d_progress_min=8.0,
        max_memory_chars=30,
    )
    rm.notify_plan_adopted(step=0, target_cid=4, robot_id=0)

    # Steps 0..9: cooldown (step - 0 < 10) -> no MI stall trigger yet
    for s in range(10):
        res = rm.update_step(
            step=s,
            delta_free=5.0,
            target_community_id=4,
            target_frontier_count=6,
            geo_dist_to_target=200.0,
            robot_id=0,
        )
        assert res.triggered is False

    # Step 10: window full (10 steps) and cooldown >= 10, mi_proxy = 50 / 2000 = 0.025 <= 0.35 -> triggers
    res10 = rm.update_step(
        step=10,
        delta_free=5.0,
        target_community_id=4,
        target_frontier_count=6,
        geo_dist_to_target=200.0,
        robot_id=0,
    )
    assert res10.triggered is True
    assert res10.reason == "mi_stall"
    assert res10.force_replan is True
    assert res10.mi_proxy <= 0.35
    assert res10.memory_entry is not None and len(res10.memory_entry) <= 30

    # Step 11: cooldown < 10 -> does not re-trigger MI stall immediately
    res11 = rm.update_step(
        step=11,
        delta_free=0.0,
        target_community_id=4,
        target_frontier_count=6,
        geo_dist_to_target=200.0,
        robot_id=0,
    )
    assert res11.triggered is False

    # Target cleared triggers immediately regardless of cooldown
    res12 = rm.update_step(
        step=12,
        delta_free=0.0,
        target_community_id=4,
        target_frontier_count=0,
        geo_dist_to_target=50.0,
        robot_id=0,
    )
    assert res12.triggered is True
    assert res12.reason == "target_cleared"
    assert res12.force_replan is True

    # FIFO maxlen=5 cap and <=30 char truncation
    for k in range(6):
        rm.push_memory(f"Note {k}: long diagnostic text exceeding thirty characters", robot_id=0)
    mems = rm.get_memories(robot_id=0)
    assert len(mems) == 5
    assert all(len(m) <= 30 for m in mems)


def test_reflection_manager_event_b_tom_error_boundary_and_spatial_alignment():
    rm = ReflectionManager(
        robot_id=0,
        memory_maxlen=5,
        tom_error_threshold=0.30,
        max_memory_chars=30,
    )

    # Boundary <= 0.30: |inter|=3, |union|=4 -> epsilon_ToM = 0.25 -> no Event B
    ev_low = rm.evaluate_event_b(
        robot_id=0,
        teammate_id=1,
        predicted_cleared_cids={1, 2, 3, 4},
        real_cleared_cids={1, 2, 3},
        disconnected_steps=8,
        step=20,
    )
    assert ev_low.tom_error == pytest.approx(0.25)
    assert ev_low.triggered is False
    assert ev_low.force_replan is False
    assert ev_low.memory_entry is None
    assert len(rm.get_memories(0)) == 0

    # Boundary > 0.30: |inter|=1, |union|=3 -> epsilon_ToM = 2/3 -> triggers Event B
    ev_high = rm.evaluate_event_b(
        robot_id=0,
        teammate_id=1,
        predicted_cleared_cids={1, 2, 3},
        real_cleared_cids={1},
        disconnected_steps=12,
        step=30,
    )
    assert ev_high.tom_error == pytest.approx(2.0 / 3.0)
    assert ev_high.triggered is True
    assert ev_high.force_replan is True
    assert ev_high.memory_entry is not None and len(ev_high.memory_entry) <= 30
    assert rm.get_memories(0)[-1] == ev_high.memory_entry

    # Spatial alignment path via snapshot_pre_merge + prev/merged beliefs + post_merge_communities
    prev_b = np.full((100, 100), 127, dtype=np.uint8)
    merged_b = np.full((100, 100), 255, dtype=np.uint8)
    pre_comms = {
        0: {"cid": 0, "centroid": (20.0, 20.0), "member_coords": [(20, 20)], "frontier_count": 3},
        1: {"cid": 1, "centroid": (80.0, 80.0), "member_coords": [(80, 80)], "frontier_count": 5},
    }
    post_comms = {
        10: {"cid": 10, "centroid": (20.0, 20.0), "member_coords": [(20, 20)], "frontier_count": 0},
        11: {"cid": 11, "centroid": (80.0, 80.0), "member_coords": [(80, 80)], "frontier_count": 4},
    }
    rm.snapshot_pre_merge(robot_id=0, teammate_id=2, predicted_cleared_cids={0, 1}, communities=pre_comms, step=35)
    ev_spatial = rm.evaluate_event_b(
        robot_id=0,
        teammate_id=2,
        prev_belief=prev_b,
        merged_belief=merged_b,
        post_merge_communities=post_comms,
        disconnected_steps=10,
        step=40,
    )
    assert ev_spatial.tom_error == pytest.approx(0.5)
    assert ev_spatial.triggered is True
    assert ev_spatial.force_replan is True
    assert ev_spatial.memory_entry is not None and len(ev_spatial.memory_entry) <= 30


def test_reflection_manager_v2_event_a_hazards_closure_and_event_b_missed_rdv():
    rm = ReflectionManager(
        robot_id=0,
        memory_maxlen=5,
        window_size=10,
        tom_error_threshold=0.30,
        max_memory_chars=30,
    )
    rm.notify_plan_adopted(step=0, target_cid=3, robot_id=0)

    ev_blk = rm.update_step(
        step=2,
        delta_free=10.0,
        target_community_id=3,
        target_frontier_count=5,
        geo_dist_to_target=120.0,
        robot_id=0,
        blockage_discovered=True,
    )
    assert ev_blk.triggered is True
    assert ev_blk.force_replan is True
    assert ev_blk.reason == "blockage_discovered"
    assert ev_blk.memory_entry is not None and len(ev_blk.memory_entry) <= 30

    ev_rf = rm.update_step(
        step=3,
        delta_free=10.0,
        target_community_id=3,
        target_frontier_count=5,
        geo_dist_to_target=115.0,
        robot_id=0,
        rf_blackout_entry=True,
    )
    assert ev_rf.triggered is True
    assert ev_rf.force_replan is True
    assert ev_rf.reason == "rf_blackout_entry"
    assert ev_rf.memory_entry is not None and len(ev_rf.memory_entry) <= 30

    ev_cls = rm.update_step(
        step=4,
        delta_free=0.0,
        target_community_id=3,
        target_frontier_count=0,
        geo_dist_to_target=20.0,
        robot_id=0,
        local_frontiers_cleared=True,
        has_unsynced_peers=True,
    )
    assert ev_cls.triggered is True
    assert ev_cls.force_replan is True
    assert ev_cls.reason == "local_frontiers_cleared"
    assert ev_cls.memory_entry is not None and len(ev_cls.memory_entry) <= 30

    bias_map = {1: 1.0, 2: 1.0}
    ev_miss = rm.evaluate_event_b(
        robot_id=0,
        teammate_id=2,
        disconnected_steps=20,
        step=25,
        missed_rdv_peer=2,
        teammate_speed_bias_out=bias_map,
    )
    assert ev_miss.triggered is True
    assert ev_miss.force_replan is True
    assert ev_miss.diagnosis_tag == "missed_rdv_timeout"
    assert ev_miss.memory_entry is not None and len(ev_miss.memory_entry) <= 30
    assert 0.5 <= bias_map[2] < 1.0

    # Teammate cleared MORE regions than predicted -> faster than expected (> 1.0)
    ev_fast = rm.evaluate_event_b(
        robot_id=0,
        teammate_id=1,
        predicted_cleared_cids={1},
        real_cleared_cids={1, 2, 3, 4},
        disconnected_steps=15,
        step=40,
        teammate_speed_bias_out=bias_map,
    )
    assert ev_fast.triggered is True
    assert ev_fast.diagnosis_tag == "teammate_faster_than_expected"
    assert 1.0 < bias_map[1] <= 1.5


# ---------------------------------------------------------------------------
# 3. Complex Maze End-to-End Stepwise Trace -> results/r3_stepwise_trace.log
# ---------------------------------------------------------------------------

def test_complex_maze_stepwise_trace_with_live_vllm_and_dual_events():
    map_path = os.path.join(PROJECT_ROOT, "DungeonMaps", "generated", "complex_gen", "003.png")
    if not os.path.exists(map_path):
        map_path = os.path.join(PROJECT_ROOT, "DungeonMaps", "test", "complex", "101.png")
    assert os.path.exists(map_path)

    v2_best = os.path.join(PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth")
    v2_last = os.path.join(PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint.pth")
    legacy_ckpt = os.path.join(PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth")
    ckpt_path = v2_best if os.path.isfile(v2_best) else (v2_last if os.path.isfile(v2_last) else legacy_ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    net = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    )
    policy_sd = ckpt["policy_model"]
    first_w = policy_sd.get("node_embedding.weight")
    if first_w is not None and int(first_w.shape[1]) != int(NODE_INPUT_DIM):
        from train_and_eval.train_fast_rl import warm_start_from_ir2_checkpoint

        warm_start_from_ir2_checkpoint(net, ckpt_path)
    else:
        net.load_state_dict(policy_sd)
    net.eval()

    llm = LLMSlowPlanner(
        base_url=VLLM_BASE_URL,
        model_name=VLLM_MODEL_NAME,
        timeout_sec=30.0,
        use_guided_json=True,
    )
    rm_ad = ReflectionManagerEnvAdapter(enable_event_a=True, enable_event_b=True)
    llm_ad = LLMSlowPlannerEnvAdapter(planner=llm, reflection_adapter=rm_ad, allow_rendezvous=True)

    trace_path = os.path.join(PROJECT_ROOT, "results", "r3_stepwise_trace.log")
    os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    trace_lines = []

    try:
        env = FastSlowEnv(
            n_agent=5,
            map_path=map_path,
            regime="range_8m_blackout30",
            fs_config=FSConfig(),
            max_steps=85,
            seed=4234,
            slow_planner=llm_ad,
            reflection_manager=rm_ad,
            enable_reward_shaping=False,
            enable_tom_packet=True,
            enable_slow_rdv=True,
            enable_reconnect_refl=True,
            enable_lipschitz_portal=True,
            record_history=True,
        )
        llm_ad.bind_env(env)

        trace_lines.append(
            f"# R3 Complex Maze Stepwise Trace | map={os.path.basename(map_path)} | regime=range_8m_blackout30 | n_agent={env.n_agent}"
        )

        obs_list = env.prepare_step_observations(policy_net=net, device="cpu")
        disconnected_distinct_packet_steps = 0
        seen_events_idx = 0

        def _record_step_line(step_idx: int) -> None:
            nonlocal disconnected_distinct_packet_steps, seen_events_idx
            ls = env.last_comm_result.link_states if env.last_comm_result else []
            n_hbw = sum(1 for i in range(env.n_agent) for j in range(i + 1, env.n_agent) if ls and ls[i][j] == "HIGH_BW")
            n_nb = sum(1 for i in range(env.n_agent) for j in range(i + 1, env.n_agent) if ls and ls[i][j] == "NARROWBAND")
            n_off = sum(1 for i in range(env.n_agent) for j in range(i + 1, env.n_agent) if ls and ls[i][j] == "OFFLINE")
            in_blk = bool(env.last_comm_result.step_bits.get("in_blackout")) if env.last_comm_result else False

            plans_summary = []
            t0s = []
            for i in range(env.n_agent):
                p = env.current_plans[i]
                seq = p.target_sequence if p else []
                m_str = p.mode if p else "NONE"
                if seq:
                    t0s.append(seq[0])
                plans_summary.append(f"R{i}:{m_str}{seq}")

            rx_pkts = sum(len(env.teammate_intent_beliefs[i]) for i in range(env.n_agent))
            if (n_nb > 0 or n_off > 0) and rx_pkts > 0 and len(t0s) == env.n_agent and len(set(t0s)) >= 3:
                disconnected_distinct_packet_steps += 1

            new_evs = env.events_log[seen_events_idx:]
            seen_events_idx = len(env.events_log)
            ev_txt = f" | events={new_evs}" if new_evs else ""
            mems_cnt = [len(rm_ad.get_memories(i)) for i in range(env.n_agent)]

            trace_lines.append(
                f"step={step_idx:03d} exp={env.explored_rate:.4f} links(H/N/O)={n_hbw}/{n_nb}/{n_off} "
                f"blk={int(in_blk)} rx_beliefs={rx_pkts} evA={rm_ad.event_a_triggers} evB={rm_ad.event_b_triggers} "
                f"llm_ok={llm_ad.llm_success_calls} llm_fb={llm_ad.llm_fallback_calls} mem_cnt={mems_cnt} "
                f"targets=[{', '.join(plans_summary)}]{ev_txt}"
            )

        _record_step_line(0)

        while not env.done:
            actions = []
            for i in range(env.n_agent):
                ob = obs_list[i]
                enh, sf = ob["cached_encoded"]
                with torch.no_grad():
                    logp = net.decode_with_coop(
                        enhanced_node_feature=enh,
                        current_state_feature=sf,
                        edge_inputs=torch.from_numpy(ob["edge_inputs"]).unsqueeze(0),
                        edge_padding_mask=torch.from_numpy(ob["edge_padding_mask"]).unsqueeze(0),
                        f_co_neighbors=torch.from_numpy(ob["f_co_neighbors"]).unsqueeze(0),
                        coop_padding_mask=torch.from_numpy(ob["coop_padding_mask"]).unsqueeze(0),
                        current_index=torch.from_numpy(ob["current_index"]).unsqueeze(0),
                    )
                actions.append(int(torch.argmax(logp, dim=-1).item()))

            env.step(actions)
            obs_list = env.prepare_step_observations(policy_net=net, device="cpu")
            _record_step_line(env.step_count)

            if (
                env.step_count >= 50
                and disconnected_distinct_packet_steps >= 3
                and rm_ad.event_a_triggers >= 1
                and rm_ad.event_b_triggers >= 1
                and llm_ad.llm_success_calls >= 3
            ):
                break

        trace_lines.append("# Final Reflection Memories (FIFO maxlen=5, <=30 chars):")
        all_mems = []
        for i in range(env.n_agent):
            m_i = rm_ad.get_memories(i)
            all_mems.extend(m_i)
            trace_lines.append(f"  robot_{i}: {m_i}")

        trace_lines.append(
            f"# Summary: steps={env.step_count} explored={env.explored_rate:.4f} "
            f"disc_distinct_pkt_steps={disconnected_distinct_packet_steps} "
            f"evA={rm_ad.event_a_triggers} evB={rm_ad.event_b_triggers} "
            f"llm_ok={llm_ad.llm_success_calls} llm_fb={llm_ad.llm_fallback_calls} "
            f"blocking_wait_sec={env.blocking_wait_sec:.4f} "
            f"prompt_tokens={llm_ad.prompt_tokens_list}"
        )

        with open(trace_path, "w") as f:
            f.write("\n".join(trace_lines) + "\n")

        assert disconnected_distinct_packet_steps >= 1, "No disconnected packet-guided distinct targets observed"
        assert rm_ad.event_a_triggers >= 1, "No Event A trigger observed"
        assert rm_ad.event_b_triggers >= 1, "No Event B trigger observed"
        assert any("ToM" in m for m in all_mems), f"No Event B ToM calibration memory recorded: {all_mems}"
        assert all(len(m) <= 30 for m in all_mems), f"Memory exceeded 30 chars: {all_mems}"
        assert env.blocking_wait_sec == 0.0
        assert llm_ad.llm_fallback_calls == 0
        assert llm_ad.llm_success_calls >= 1
        assert all(700 <= tok <= 1200 for tok in llm_ad.prompt_tokens_list)
    finally:
        llm.close()


def test_llm_slow_planner_valid_fr_stale_lag_budget_and_autonomous_closure_on_noisy_frontiers():
    assert "valid_fr==0" in _SYSTEM_PROMPT
    assert "local_fr==0" not in _SYSTEM_PROMPT
    assert "valid_fr==0" in _ABLATED_SYSTEM_PROMPT
    assert "local_fr==0" not in _ABLATED_SYSTEM_PROMPT

    planner = LLMSlowPlanner(
        base_url=VLLM_BASE_URL,
        model_name=VLLM_MODEL_NAME,
        timeout_sec=30.0,
        use_guided_json=True,
    )
    try:
        # 1) Token budget [700, 1200] & STATE_JSON fields on small AND dense 25-node/5-peer scenarios
        cg_small = _make_synthetic_community_graph(8, semantic=True)
        for cid in cg_small.nodes:
            cg_small.nodes[cid].frontier_count = 2 if cid in (1, 3) else 0
            cg_small.nodes[cid].total_utility = float(cg_small.nodes[cid].frontier_count)
        msgs_small = planner.build_messages(
            self_state={
                "robot_id": 0,
                "curr_cid": 0,
                "own_pos": (80.0, 80.0),
                "role": "HEAVY",
                "clearance": "heavy",
                "mode": "EXPLORE",
                "known_free_m2": 120.0,
                "local_frontier_cnt": 4,
                "valid_fr": 0,
                "unsynced_gain": 2800,
                "steps_since_last_high_bw_sync": 34,
                "stale_peers_count": 2,
                "stale_lag": 34,
                "step": 62,
            },
            community_graph=cg_small,
            teammate_beliefs=[
                {"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 5, "unsynced_gain_lvl": 6, "known_free_lvl": 11, "eta_or_stall": 2, "anomaly_flag": 5, "age_steps": 14},
                {"rid": 2, "role": "RELAY", "mode": "CLOSURE_RDV", "matched_cid": 4, "unsynced_gain_lvl": 7, "known_free_lvl": 12, "eta_or_stall": 2, "anomaly_flag": 5, "age_steps": 8},
            ],
            reflection_memories=["0 fr, peers unsynced; CLOSURE"],
        )
        est_small = planner.estimate_prompt_tokens(msgs_small)
        assert 700 <= est_small <= 1200, f"small prompt est_toks={est_small} out of [700, 1200]"
        st_small = json.loads(msgs_small[1]["content"].split("STATE_JSON:", 1)[1].split("\n", 1)[0])
        assert st_small["self_state"]["valid_fr"] == 0
        assert st_small["self_state"]["stale_lag"] == 34

        cg_dense = _make_synthetic_community_graph(25, semantic=True)
        mates_5 = [
            {"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 12, "unsynced_gain_lvl": 9, "known_free_lvl": 14, "eta_or_stall": 4, "anomaly_flag": 0, "speed_bias": 0.85, "age_steps": 15},
            {"rid": 2, "role": "HEAVY", "mode": "EXPLORE", "matched_cid": 20, "unsynced_gain_lvl": 6, "known_free_lvl": 11, "eta_or_stall": 6, "anomaly_flag": 3, "speed_bias": 0.72, "age_steps": 20},
            {"rid": 3, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 15, "unsynced_gain_lvl": 5, "known_free_lvl": 12, "eta_or_stall": 3, "anomaly_flag": 1, "speed_bias": 1.05, "age_steps": 10},
            {"rid": 4, "role": "RELAY", "mode": "RENDEZVOUS", "matched_cid": 10, "unsynced_gain_lvl": 11, "known_free_lvl": 16, "eta_or_stall": 2, "anomaly_flag": 0, "speed_bias": 1.00, "age_steps": 4},
            {"rid": 5, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 22, "unsynced_gain_lvl": 4, "known_free_lvl": 9, "eta_or_stall": 5, "anomaly_flag": 2, "speed_bias": 1.15, "age_steps": 18},
        ]
        div_log_5 = [
            "ToM R1 mismatch C12 unclr vs C11 clr; slow bias=0.85",
            "MissRDV R2 t=20 at C10 hub; rerouting around RF shield",
            "Blk C13 heavy debris stalled R3 scout; fallback to C15",
            "RF blackout C18 shield=0.72 dropped R2 narrowband link",
            "Overlap risk C20/C22 between R2 and R5; split outer wing",
        ]
        mems_5 = [
            "Stall C3 MI=0.22",
            "ToM 0.67:C7 unclr",
            "C11 cleared; replan",
            "ToM 0.50:C14 clr",
            "Stall C18 MI=0.18",
        ]
        dense_self = {
            "robot_id": 0,
            "curr_cid": 0,
            "own_pos": (80.0, 80.0),
            "role": "HEAVY",
            "clearance": "heavy",
            "mission_directive": "Assign scouts to outer rooms and heavy units to obstructed corridors.",
            "mode": "EXPLORE",
            "unsynced_gain": 3200,
            "last_sync_step": 20,
            "steps_since_last_high_bw_sync": 55,
            "stale_peers_count": 5,
            "stale_lag": 55,
            "local_frontier_cnt": 48,
            "valid_fr": 18,
            "rssi_summary": {"R1": 1, "R2": 0, "R3": 1, "R4": 2, "R5": 1},
            "divergence_log": div_log_5,
            "step": 75,
        }
        msgs_dense = planner.build_messages(
            self_state=dense_self,
            community_graph=cg_dense,
            teammate_beliefs=mates_5,
            reflection_memories=mems_5,
        )
        est_dense = planner.estimate_prompt_tokens(msgs_dense)
        assert 700 <= est_dense <= 1200, f"dense prompt est_toks={est_dense} out of [700, 1200]"
        st_dense = json.loads(msgs_dense[1]["content"].split("STATE_JSON:", 1)[1].split("\n", 1)[0])
        assert st_dense["self_state"]["valid_fr"] == 18
        assert st_dense["self_state"]["stale_lag"] == 55
        assert len(st_dense["semantic_communities"]) >= 16

        res_dense = planner.plan_sync(
            self_state=dense_self,
            community_graph=cg_dense,
            teammate_beliefs=mates_5,
            reflection_memories=mems_5,
        )
        assert res_dense.used_fallback is False, f"dense fallback: {res_dense.error_message}"
        assert 700 <= res_dense.prompt_tokens <= 1200, f"dense prompt_tokens={res_dense.prompt_tokens}"

        # 2) Live vLLM autonomous CLOSURE_RDV when valid_fr == 0 and stale_p > 0 despite noisy local_fr > 0
        cg_slivers = _make_synthetic_community_graph(8, semantic=True)
        for cid in cg_slivers.nodes:
            cg_slivers.nodes[cid].frontier_count = 3 if cid in (1, 4, 6) else 0
            cg_slivers.nodes[cid].total_utility = float(cg_slivers.nodes[cid].frontier_count)
        res_cls = planner.plan_sync(
            self_state={
                "robot_id": 0,
                "curr_cid": 1,
                "own_pos": (170.0, 80.0),
                "role": "HEAVY",
                "clearance": "heavy",
                "mission_directive": "Merge full map via CLOSURE_RDV once valid_fr==0 and stale_p>0.",
                "mode": "EXPLORE",
                "known_free_m2": 142.0,
                "local_frontier_cnt": 18,
                "valid_fr": 0,
                "unsynced_gain": 3800,
                "steps_since_last_high_bw_sync": 40,
                "stale_peers_count": 2,
                "stale_lag": 40,
                "rssi_summary": {"R1": 0, "R2": 1},
                "step": 84,
            },
            community_graph=cg_slivers,
            teammate_beliefs=[
                {"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 5, "unsynced_gain_lvl": 8, "known_free_lvl": 14, "eta_or_stall": 3, "anomaly_flag": 5, "age_steps": 18},
                {"rid": 2, "role": "RELAY", "mode": "CLOSURE_RDV", "matched_cid": 3, "unsynced_gain_lvl": 7, "known_free_lvl": 12, "eta_or_stall": 2, "anomaly_flag": 5, "age_steps": 6},
            ],
            reflection_memories=["0 valid fr, peers unsynced"],
        )
        assert res_cls.used_fallback is False, f"closure fallback: {res_cls.error_message}"
        assert 700 <= res_cls.prompt_tokens <= 1200
        assert res_cls.plan.mode == "CLOSURE_RDV", f"Expected CLOSURE_RDV on valid_fr==0, got {res_cls.plan}"
        assert res_cls.i_rdv == 1.0
        assert res_cls.plan.rendezvous_hub in cg_slivers.nodes

        # 3) Backward compatibility when valid_fr / stale_lag omitted
        msgs_omitted = planner.build_messages(
            self_state={
                "robot_id": 0,
                "curr_cid": 0,
                "own_pos": (80.0, 80.0),
                "local_frontier_cnt": 12,
                "stale_peers_count": 1,
                "steps_since_last_high_bw_sync": 10,
                "step": 20,
            },
            community_graph=cg_slivers,
            teammate_beliefs=[{"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 2, "unsynced_gain_lvl": 3, "age_steps": 10}],
        )
        st_omit = json.loads(msgs_omitted[1]["content"].split("STATE_JSON:", 1)[1].split("\n", 1)[0])
        assert st_omit["self_state"]["valid_fr"] == 12
        assert st_omit["self_state"]["stale_lag"] >= 10

        # 4) FastSlowEnv._build_direct_llm_inputs forwards valid_fr and max unsynced stale_lag
        gt_box = np.full((240, 240), 1, dtype=np.uint8)
        gt_box[20:220, 20:220] = 255
        env = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt_box,
            start_position=(120, 120),
            regime="range_25m",
            max_steps=40,
            seed=9,
            enable_lipschitz_portal=False,
        )
        env.prepare_step_observations()
        env.step_count = 30
        env.last_highbw_sync_step[0] = 25
        env.last_highbw_sync_matrix[0, 1] = 25
        env.last_highbw_sync_matrix[0, 2] = 8
        env.pair_unsynced[0, 1] = True
        env.pair_unsynced[0, 2] = True
        s_env, _ = env._build_direct_llm_inputs(
            0, env.topo_managers[0].community_graph, (120.0, 120.0)
        )
        assert s_env["valid_fr"] == int(len(env.valid_frontiers[0]))
        assert s_env["stale_lag"] == 22
    finally:
        planner.close()


def test_llm_slow_planner_valid_fr_selection_repair_and_fallback_guards():
    """Verify _effective_comm_frontiers threading in _select_top_communities, repair, and _fallback_heuristic_plan guards."""
    from planner.llm_slow_planner import _effective_comm_frontiers

    planner = LLMSlowPlanner(use_guided_json=False, allow_rendezvous=True, allow_closure_rdv=True)
    try:
        # 1. _select_top_communities: sliver-only communities (valid_frontier_count==0) never displace valid communities on 30-node graphs
        comms_30 = {}
        for cid in range(30):
            is_valid = cid >= 26
            comms_30[cid] = {
                "cid": cid,
                "centroid": (float(cid) * 10.0, 50.0),
                "frontier_count": 0 if cid == 0 else (4 if is_valid else 12),
                "valid_frontier_count": 4 if is_valid else 0,
            }
        selected = planner._select_top_communities(
            comms=comms_30,
            curr_cid=0,
            own_pos=(0.0, 50.0),
            teammate_cids=set(),
            max_count=10,
        )
        sel_ids = {c["cid"] for c in selected}
        assert {0, 26, 27, 28, 29}.issubset(sel_ids), f"Valid frontier cids displaced by slivers: {sorted(sel_ids)}"

        # Backward compat: valid_frontier_count omitted (None) still uses frontier_count
        comms_none = {
            cid: {
                "cid": cid,
                "centroid": (float(cid) * 10.0, 50.0),
                "frontier_count": 4 if cid >= 26 else 0,
                "valid_frontier_count": None,
            }
            for cid in range(30)
        }
        sel_none = planner._select_top_communities(comms_none, 0, (0.0, 50.0), set(), 10)
        assert {0, 26, 27, 28, 29}.issubset({c["cid"] for c in sel_none})
        assert _effective_comm_frontiers({"frontier_count": 7, "valid_frontier_count": 0}, True) == 0
        assert _effective_comm_frontiers({"frontier_count": 7, "valid_frontier_count": None}, True) == 7
        assert _effective_comm_frontiers({"frontier_count": 7, "valid_frontier_count": 0}, False) == 7

        # 2. validate_and_repair_plan: filters/avoids sliver-only communities when valid communities exist; zero mode overrides
        cg_mix = {
            "nodes": {
                0: {"cid": 0, "centroid": (50.0, 50.0), "frontier_count": 0, "valid_frontier_count": 0, "has_heavy_only": False},
                1: {"cid": 1, "centroid": (100.0, 50.0), "frontier_count": 15, "valid_frontier_count": 0, "has_heavy_only": False},
                2: {"cid": 2, "centroid": (200.0, 50.0), "frontier_count": 5, "valid_frontier_count": 5, "has_heavy_only": False},
                3: {"cid": 3, "centroid": (120.0, 100.0), "frontier_count": 8, "valid_frontier_count": 8, "has_heavy_only": True},
            },
            "edges": {0: {1: 50.0, 2: 150.0, 3: 70.0}, 1: {0: 50.0}, 2: {0: 150.0}, 3: {0: 70.0}},
        }
        raw_blk = SlowPlanSchema(
            mode="EXPLORE",
            target_sequence=[3],
            rendezvous_hub=None,
            reason_summary="blocked heavy target",
        )
        rep_blk, was_rep_blk = planner.validate_and_repair_plan(
            raw_blk, curr_cid=0, own_pos=(50.0, 50.0), community_graph=cg_mix, robot_clearance="light"
        )
        assert was_rep_blk is True
        assert rep_blk.mode == "EXPLORE"
        assert rep_blk.target_sequence == [2]

        raw_mix = SlowPlanSchema(
            mode="EXPLORE",
            target_sequence=[1, 2],
            rendezvous_hub=None,
            reason_summary="drop sliver keep valid",
        )
        rep_mix, _ = planner.validate_and_repair_plan(
            raw_mix, curr_cid=0, own_pos=(50.0, 50.0), community_graph=cg_mix, robot_clearance="heavy"
        )
        assert rep_mix.mode == "EXPLORE"
        assert rep_mix.target_sequence == [2]

        # Zero mode override on cleared graph
        raw_stay_exp = SlowPlanSchema(mode="EXPLORE", target_sequence=[0], rendezvous_hub=None, reason_summary="keep mode")
        rep_stay, _ = planner.validate_and_repair_plan(
            raw_stay_exp,
            curr_cid=0,
            own_pos=(50.0, 50.0),
            community_graph=_make_synthetic_community_graph(4, semantic=True, all_cleared=True),
            teammate_beliefs=[{"rid": 1, "matched_cid": 2, "unsynced_gain_lvl": 8, "age_steps": 15}],
        )
        assert rep_stay.mode == "EXPLORE"

        # 3. _fallback_heuristic_plan guards: allow_closure_rdv=False, clr="light", stale_peers_count=0, and valid_frontier_count ranking
        cg_cleared = _make_synthetic_community_graph(4, semantic=True, all_cleared=True)
        mates = [{"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 2, "unsynced_gain_lvl": 5, "age_steps": 15}]
        base_state = {
            "robot_id": 0,
            "curr_cid": 0,
            "own_pos": (80.0, 80.0),
            "role": "HEAVY",
            "clearance": "heavy",
            "valid_fr": 0,
            "stale_peers_count": 1,
            "stale_lag": 20,
            "is_ideal_comm": False,
        }
        # Positive case: heavy + allow_closure_rdv=True + stale > 0 -> CLOSURE_RDV
        p_ok = planner._fallback_heuristic_plan(dict(base_state), cg_cleared, mates)
        assert p_ok.mode == "CLOSURE_RDV"

        # Guard a) allow_closure_rdv=False via self_state & planner flag -> EXPLORE
        p_no_cls = planner._fallback_heuristic_plan({**base_state, "allow_closure_rdv": False}, cg_cleared, mates)
        assert p_no_cls.mode == "EXPLORE"
        p_no_cls_arg = planner._fallback_heuristic_plan(dict(base_state), cg_cleared, mates, allow_closure_rdv=False)
        assert p_no_cls_arg.mode == "EXPLORE"

        # Guard b) clr="light" / SCOUT -> EXPLORE (never CLOSURE_RDV)
        p_scout = planner._fallback_heuristic_plan({**base_state, "role": "SCOUT", "clearance": "light"}, cg_cleared, mates)
        assert p_scout.mode == "EXPLORE"

        # Guard c) stale_peers_count=0 (and stale_lag=0 or omitted) -> EXPLORE
        p_synced = planner._fallback_heuristic_plan({**base_state, "stale_peers_count": 0, "stale_lag": 0}, cg_cleared, mates)
        assert p_synced.mode == "EXPLORE"
        st_no_lag = {k: v for k, v in base_state.items() if k != "stale_lag"}
        p_synced2 = planner._fallback_heuristic_plan({**st_no_lag, "stale_peers_count": 0}, cg_cleared, mates)
        assert p_synced2.mode == "EXPLORE"

        # Backward compat: standalone caller omitting both stale keys with teammates -> CLOSURE_RDV
        st_standalone = {k: v for k, v in base_state.items() if k not in ("stale_peers_count", "stale_lag")}
        p_standalone = planner._fallback_heuristic_plan(st_standalone, cg_cleared, mates)
        assert p_standalone.mode == "CLOSURE_RDV"

        # Fallback EXPLORE ranks by _effective_comm_frontiers when mixed valid/sliver nodes exist
        p_fb_mix = planner._fallback_heuristic_plan(
            {"robot_id": 0, "curr_cid": 0, "own_pos": (50.0, 50.0), "clearance": "heavy"},
            cg_mix,
            [],
        )
        assert p_fb_mix.mode == "EXPLORE"
        assert 1 not in p_fb_mix.target_sequence
        assert p_fb_mix.target_sequence == [3, 2]
        p_fb_mix_light = planner._fallback_heuristic_plan(
            {"robot_id": 0, "curr_cid": 0, "own_pos": (50.0, 50.0), "clearance": "light"},
            cg_mix,
            [],
        )
        assert p_fb_mix_light.mode == "EXPLORE"
        assert p_fb_mix_light.target_sequence == [2]
    finally:
        planner.close()

