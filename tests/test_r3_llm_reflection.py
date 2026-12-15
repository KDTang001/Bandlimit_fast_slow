"""Black-box acceptance tests for Milestone 3 (R3 Live vLLM + Dual-Event Reflection):
1. Live vLLM endpoint health & LLMSlowPlanner contract:
   - /v1/models healthy with Qwen/Qwen2.5-7B-Instruct
   - Graph-to-Text prompt token budget [600, 1000] across initial/mid/large graphs
   - 100% SlowPlanSchema validity, reachable target_sequence (1..3), fallback_used==False
   - Non-blocking async submit (< 5 ms) & poll while fast-loop dummy ticks advance
2. ReflectionManager unit & boundary checks:
   - Event A (W=10 MI proxy <= 0.35 or target cleared, cooldown, FIFO maxlen <= 5)
   - Event B (epsilon_ToM > 0.3 triggers <=30-char calibration memory + force_replan; <=0.3 does not)
3. End-to-end complex maze stepwise multi-robot trace -> results/r3_stepwise_trace.log
"""

import json
import os
import sys
import time
import urllib.request

import numpy as np
import pytest
import torch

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
    _bfs_reachable,
    _extract_graph_structures,
)
from planner.reflection_manager import ReflectionManager
from train_and_eval.eval_comm_stress import (
    LLMSlowPlannerEnvAdapter,
    ReflectionManagerEnvAdapter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_community_graph(n_comm: int) -> CommunityGraph:
    """Build a connected synthetic CommunityGraph with n_comm nodes."""
    nodes = {}
    adj = {i: {} for i in range(n_comm)}
    cols = max(2, int(np.ceil(np.sqrt(n_comm))))
    for i in range(n_comm):
        r, c = i // cols, i % cols
        cx, cy = 80.0 + c * 90.0, 80.0 + r * 90.0
        f_cnt = 0 if (i == 0 and n_comm > 4) else (5 + (i % 7) * 3)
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
                _make_synthetic_community_graph(3),
                {"robot_id": 0, "curr_cid": 0, "own_pos": (80.0, 80.0), "mode": "EXPLORE", "unsynced_gain": 0, "last_sync_step": 0, "step": 0},
                [],
                [],
            ),
            (
                "mid",
                _make_synthetic_community_graph(14),
                {"robot_id": 0, "curr_cid": 0, "own_pos": (80.0, 80.0), "mode": "EXPLORE", "unsynced_gain": 900, "last_sync_step": 10, "step": 28},
                [
                    {"rid": 1, "mode": "EXPLORE", "matched_cid": 5, "unsynced_gain_lvl": 4, "eta_bucket": 5, "age_steps": 6},
                    {"rid": 2, "mode": "EXPLORE", "matched_cid": 9, "unsynced_gain_lvl": 3, "eta_bucket": 7, "age_steps": 12},
                    {"rid": 3, "mode": "RENDEZVOUS", "matched_cid": 6, "unsynced_gain_lvl": 8, "eta_bucket": 4, "age_steps": 2},
                ],
                ["C2 cleared; replan", "ToM 0.67:C4 unclr"],
            ),
            (
                "large",
                _make_synthetic_community_graph(25),
                {"robot_id": 0, "curr_cid": 0, "own_pos": (80.0, 80.0), "mode": "EXPLORE", "unsynced_gain": 3200, "last_sync_step": 20, "step": 75},
                [
                    {"rid": 1, "mode": "EXPLORE", "matched_cid": 12, "unsynced_gain_lvl": 9, "eta_bucket": 6, "age_steps": 15},
                    {"rid": 2, "mode": "EXPLORE", "matched_cid": 20, "unsynced_gain_lvl": 6, "eta_bucket": 8, "age_steps": 20},
                    {"rid": 3, "mode": "EXPLORE", "matched_cid": 15, "unsynced_gain_lvl": 5, "eta_bucket": 5, "age_steps": 10},
                    {"rid": 4, "mode": "RENDEZVOUS", "matched_cid": 10, "unsynced_gain_lvl": 11, "eta_bucket": 3, "age_steps": 4},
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

        for label, cg, self_state, mates, mems in cases:
            msgs = planner.build_messages(
                self_state=self_state,
                community_graph=cg,
                teammate_beliefs=mates,
                reflection_memories=mems,
            )
            est_toks = planner.estimate_prompt_tokens(msgs)
            assert 600 <= est_toks <= 1000, f"[{label}] estimate_prompt_tokens={est_toks} out of [600, 1000]"

            res = planner.plan_sync(
                self_state=self_state,
                community_graph=cg,
                teammate_beliefs=mates,
                reflection_memories=mems,
            )
            print(
                f" [vLLM {label}] est_toks={est_toks} prompt_toks={res.prompt_tokens} "
                f"comp_toks={res.completion_tokens} latency_s={res.async_llm_latency_sec:.3f} "
                f"mode={res.plan.mode} targets={res.plan.target_sequence}"
            )
            assert res.used_fallback is False, f"[{label}] fallback used: {res.error_message}"
            assert 600 <= res.prompt_tokens <= 1000, f"[{label}] live vLLM prompt_tokens={res.prompt_tokens} out of [600, 1000]"

            # Pydantic schema + semantic invariants
            assert isinstance(res.plan, SlowPlanSchema)
            assert res.plan.mode in {"EXPLORE", "RENDEZVOUS"}
            assert res.plan.mode.lower() in {"explore", "rendezvous"}
            assert 1 <= len(res.plan.target_sequence) <= 3
            assert isinstance(res.plan.switch_to_rdv_after_first_comm, bool)

            comms, adj = _extract_graph_structures(cg)
            reachable = _bfs_reachable(self_state["curr_cid"], comms, adj)
            for cid in res.plan.target_sequence:
                assert cid in reachable, f"[{label}] target cid {cid} not reachable in G_g"
            assert len(res.macro_path) >= 1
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


# ---------------------------------------------------------------------------
# 3. Complex Maze End-to-End Stepwise Trace -> results/r3_stepwise_trace.log
# ---------------------------------------------------------------------------

def test_complex_maze_stepwise_trace_with_live_vllm_and_dual_events():
    map_path = os.path.join(PROJECT_ROOT, "DungeonMaps", "generated", "complex_gen", "003.png")
    if not os.path.exists(map_path):
        map_path = os.path.join(PROJECT_ROOT, "DungeonMaps", "test", "complex", "101.png")
    assert os.path.exists(map_path)

    ckpt_path = os.path.join(PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    net = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    )
    net.load_state_dict(ckpt["policy_model"])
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
        assert all(600 <= tok <= 1000 for tok in llm_ad.prompt_tokens_list)
    finally:
        llm.close()
