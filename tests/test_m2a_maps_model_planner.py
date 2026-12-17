"""Black-box acceptance tests for Milestone 2A:
- maps/dungeon_generator.py
- model/attention_net.py & backward compat with model/stage2/checkpoint.pth
- planner/mock_slow_planner.py
"""

import ast
import math
import os
import sys
import time

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.fs_config import NODE_INPUT_DIM
from maps.dungeon_generator import (
    FREE_VAL,
    START_VAL,
    WALL_VAL,
    generate_dungeon_map,
    verify_map_bfs,
)
from model.attention_net import AttentionPolicyNet, AttentionQNet
from planner.mock_slow_planner import HeuristicSlowPlanner, MockSlowPlanner


# ---------------------------------------------------------------------------
# 1. maps/dungeon_generator.py Black-Box Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "style,h,w,seed",
    [("hybrid_gen", 500, 500, 101), ("complex_gen", 800, 800, 202)],
)
def test_dungeon_generator_and_verify_map_bfs(style, h, w, seed):
    arr, stats = generate_dungeon_map(height=h, width=w, style=style, seed=seed, n_candidates=2)
    assert arr.shape == (h, w)
    assert arr.dtype == np.uint8

    uniq = set(np.unique(arr).tolist())
    assert uniq == {WALL_VAL, FREE_VAL, START_VAL}
    assert int(np.sum(arr == START_VAL)) == 25 * 25

    ok, vstats = verify_map_bfs(arr)
    assert ok is True, f"Generated map failed verify_map_bfs: {vstats}"
    assert vstats["unreachable_free_count"] == 0
    assert vstats["start_patch_valid"] is True
    assert vstats["geodesic_diameter"] >= 0.60 * max(h, w)
    assert vstats["num_branches"] >= 3
    assert vstats["bottleneck_count"] >= 2


def test_verify_map_bfs_rejects_invalid_and_disconnected_maps():
    arr, _ = generate_dungeon_map(height=500, width=500, style="hybrid_gen", seed=77, n_candidates=1)

    disc = arr.copy()
    disc[10:25, 10:25] = WALL_VAL
    disc[12:22, 12:22] = FREE_VAL
    ok_disc, stats_disc = verify_map_bfs(disc)
    assert ok_disc is False
    assert stats_disc["unreachable_free_count"] > 0

    bad_val = arr.copy()
    bad_val[0, 0] = 255
    ok_val, _ = verify_map_bfs(bad_val)
    assert ok_val is False

    no_start = arr.copy()
    no_start[no_start == START_VAL] = FREE_VAL
    ok_start, _ = verify_map_bfs(no_start)
    assert ok_start is False

    ok_3d, _ = verify_map_bfs(arr[:, :, None])
    assert ok_3d is False


# ---------------------------------------------------------------------------
# 2. model/attention_net.py Black-Box Tests
# ---------------------------------------------------------------------------

def _make_dummy_graph_tensors(
    bsz: int = 2,
    n_nodes: int = 16,
    k_size: int = 30,
    n_tm: int = 5,
    node_input_dim: int = NODE_INPUT_DIM,
):
    torch.manual_seed(0)
    node_inputs = torch.randn(bsz, n_nodes, node_input_dim)
    edge_inputs = torch.zeros(bsz, 1, k_size, dtype=torch.long)
    edge_padding_mask = torch.ones(bsz, 1, k_size, dtype=torch.long)
    for b in range(bsz):
        nbrs = torch.arange(1, 6, dtype=torch.long)
        edge_inputs[b, 0, :5] = nbrs
        edge_padding_mask[b, 0, :5] = 0
    current_index = torch.zeros(bsz, 1, 1, dtype=torch.long)
    edge_mask = torch.zeros(bsz, n_nodes, n_nodes)
    f_co = torch.rand(bsz, n_tm, 32) * 2.0 - 1.0
    coop_mask = torch.zeros(bsz, 1, n_tm, dtype=torch.float32)
    coop_mask[:, 0, 3:] = 1.0
    return node_inputs, edge_inputs, current_index, edge_padding_mask, edge_mask, f_co, coop_mask


def test_attention_policy_and_q_net_forward_split_and_fco_bounds():
    policy = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM, embedding_dim=128, co_feature_dim=32, k_size=30, max_teammates=5
    )
    qnet = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM, embedding_dim=128, co_feature_dim=32, k_size=30, max_teammates=5
    )
    policy.eval()
    qnet.eval()

    node_inputs, edge_inputs, current_index, edge_padding_mask, edge_mask, f_co, coop_mask = _make_dummy_graph_tensors()

    with torch.no_grad():
        logp, state = policy(
            node_inputs,
            edge_inputs,
            current_index,
            edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask,
            f_co_neighbors=f_co,
            coop_padding_mask=coop_mask,
            return_state=True,
        )
        assert logp.shape == (2, 30)
        assert torch.isfinite(logp).all()
        assert torch.allclose(logp.exp().sum(dim=-1), torch.ones(2), atol=1e-5)

        enh, st2 = policy.encode_graph_and_state(node_inputs, current_index, edge_mask=edge_mask)
        logp_split = policy.decode_with_coop(
            enh,
            st2,
            edge_inputs,
            edge_padding_mask=edge_padding_mask,
            f_co_neighbors=f_co,
            coop_padding_mask=coop_mask,
            current_index=current_index,
        )
        assert torch.allclose(logp, logp_split, atol=1e-5)

        fco_normal = policy.encode_coop_feature(state)
        fco_extreme = policy.encode_coop_feature(state * 1000.0)
        assert fco_normal.shape == (2, 32)
        assert (fco_normal >= -1.0).all() and (fco_normal <= 1.0).all()
        assert (fco_extreme >= -1.0).all() and (fco_extreme <= 1.0).all()

        qvals, attn = qnet(
            node_inputs,
            edge_inputs,
            current_index,
            edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask,
            f_co_neighbors=f_co,
            coop_padding_mask=coop_mask,
            return_attention=True,
        )
        assert qvals.shape == (2, 30, 1)
        assert torch.isfinite(qvals).all()
        assert torch.isfinite(attn).all()


def test_attention_nets_permutation_invariance_over_teammates():
    policy = AttentionPolicyNet().eval()
    qnet = AttentionQNet().eval()
    node_inputs, edge_inputs, current_index, edge_padding_mask, edge_mask, f_co, coop_mask = _make_dummy_graph_tensors()

    perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    f_co_perm = f_co[:, perm, :]
    coop_mask_perm = coop_mask[:, :, perm]

    with torch.no_grad():
        logp1 = policy(
            node_inputs, edge_inputs, current_index,
            edge_padding_mask=edge_padding_mask, edge_mask=edge_mask,
            f_co_neighbors=f_co, coop_padding_mask=coop_mask,
        )
        logp2 = policy(
            node_inputs, edge_inputs, current_index,
            edge_padding_mask=edge_padding_mask, edge_mask=edge_mask,
            f_co_neighbors=f_co_perm, coop_padding_mask=coop_mask_perm,
        )
        assert torch.allclose(logp1, logp2, atol=1e-5)

        q1 = qnet(
            node_inputs, edge_inputs, current_index,
            edge_padding_mask=edge_padding_mask, edge_mask=edge_mask,
            f_co_neighbors=f_co, coop_padding_mask=coop_mask,
        )
        q2 = qnet(
            node_inputs, edge_inputs, current_index,
            edge_padding_mask=edge_padding_mask, edge_mask=edge_mask,
            f_co_neighbors=f_co_perm, coop_padding_mask=coop_mask_perm,
        )
        assert torch.allclose(q1, q2, atol=1e-5)


def test_attention_nets_all_masked_finite_fallback():
    policy = AttentionPolicyNet()
    qnet = AttentionQNet()
    node_inputs, edge_inputs, current_index, _, edge_mask, f_co, _ = _make_dummy_graph_tensors()

    all_coop_masked = torch.ones(2, 1, 5, dtype=torch.float32)
    all_edges_masked = torch.ones(2, 1, 30, dtype=torch.long)

    logp = policy(
        node_inputs,
        edge_inputs,
        current_index,
        edge_padding_mask=all_edges_masked,
        edge_mask=edge_mask,
        f_co_neighbors=f_co,
        coop_padding_mask=all_coop_masked,
    )
    assert torch.isfinite(logp).all()
    logp.sum().backward()
    for p in policy.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    qvals = qnet(
        node_inputs,
        edge_inputs,
        current_index,
        edge_padding_mask=all_edges_masked,
        edge_mask=edge_mask,
        f_co_neighbors=None,
        coop_padding_mask=None,
    )
    assert torch.isfinite(qvals).all()
    qvals.sum().backward()
    for p in qnet.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_native_ir2_checkpoint_backward_compatibility():
    from model import PolicyNet

    ckpt_path = os.path.join(PROJECT_ROOT, "model", "stage2", "checkpoint.pth")
    assert os.path.exists(ckpt_path), f"Missing checkpoint: {ckpt_path}"

    net = PolicyNet(6, 128)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(ckpt["policy_model"])
    net.eval()

    node_inputs = torch.randn(1, 10, 6)
    edge_inputs = torch.zeros(1, 1, 30, dtype=torch.long)
    edge_inputs[0, 0, :3] = torch.tensor([1, 2, 3])
    edge_padding_mask = torch.ones(1, 1, 30, dtype=torch.long)
    edge_padding_mask[0, 0, :3] = 0
    current_index = torch.zeros(1, 1, 1, dtype=torch.long)
    edge_mask = torch.zeros(1, 10, 10)

    with torch.no_grad():
        logp = net(node_inputs, edge_inputs, current_index, None, edge_padding_mask, edge_mask)
    assert logp.shape == (1, 30)
    assert torch.isfinite(logp).all()
    assert torch.allclose(logp.exp().sum(dim=-1), torch.ones(1), atol=1e-5)


# ---------------------------------------------------------------------------
# 3. planner/mock_slow_planner.py Black-Box Tests
# ---------------------------------------------------------------------------

def _make_sample_community_graph(n_comm: int = 16):
    nodes = {}
    adj = {i: {} for i in range(n_comm)}
    for i in range(n_comm):
        r, c = i // 4, i % 4
        f_cnt = 10 if (i % 3 != 0) else 0
        nodes[i] = {
            "cid": i,
            "centroid": (50.0 + c * 80.0, 50.0 + r * 80.0),
            "frontier_count": f_cnt,
            "total_utility": float(f_cnt * 2),
        }
    for i in range(n_comm):
        r, c = i // 4, i % 4
        for dr, dc in ((1, 0), (0, 1)):
            nr, nc = r + dr, c + dc
            if nr < 4 and nc < 4:
                j = nr * 4 + nc
                adj[i][j] = 80.0
                adj[j][i] = 80.0
    return {"nodes": nodes, "edges": adj}


def test_mock_slow_planner_ortools_tsp_under_5ms():
    cg = _make_sample_community_graph(16)
    planner = MockSlowPlanner(rng_seed=42)
    teammates = {1: {"robot_id": 1, "matched_cid": 14, "unsynced_gain_lvl": 8, "pos": (290.0, 290.0)}}
    sub_clusters = {1: [(120.0, 45.0), (140.0, 60.0), (110.0, 70.0)]}

    planner.plan(0, cg, (50.0, 50.0), step=0, teammate_beliefs=teammates, frontier_sub_clusters=sub_clusters)

    times_ms = []
    for s in range(1, 25):
        t0 = time.perf_counter()
        plan = planner.plan(
            0, cg, (50.0, 50.0), step=s, teammate_beliefs=teammates, frontier_sub_clusters=sub_clusters
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(plan.macro_path) >= 1
        assert len(plan.target_sequence) >= 1

    median_ms = float(np.median(times_ms))
    mean_ms = float(np.mean(times_ms))
    assert median_ms < 5.0, f"Median OR-Tools plan time {median_ms:.2f} ms >= 5 ms"
    assert mean_ms < 5.0, f"Mean OR-Tools plan time {mean_ms:.2f} ms >= 5 ms"


def test_mock_slow_planner_60_20_20_distribution():
    cg = _make_sample_community_graph(16)
    planner = MockSlowPlanner(rng_seed=2026)
    teammates = {1: {"robot_id": 1, "matched_cid": 14, "unsynced_gain_lvl": 7, "pos": (290.0, 290.0)}}

    n_draws = 600
    counts = {"heuristic": 0, "random": 0, "rdv": 0}
    for s in range(n_draws):
        plan = planner.plan(0, cg, (50.0, 50.0), step=s, teammate_beliefs=teammates)
        if plan.mode == "RENDEZVOUS":
            counts["rdv"] += 1
        elif plan.reason_summary.startswith("random_frontier"):
            counts["random"] += 1
        elif plan.reason_summary.startswith("heuristic_explore"):
            counts["heuristic"] += 1
        else:
            pytest.fail(f"Unexpected plan reason: {plan.reason_summary}")

    p_heur = counts["heuristic"] / n_draws
    p_rand = counts["random"] / n_draws
    p_rdv = counts["rdv"] / n_draws
    assert 0.52 <= p_heur <= 0.68, f"Heuristic proportion out of bounds: {p_heur:.3f}"
    assert 0.14 <= p_rand <= 0.26, f"Random proportion out of bounds: {p_rand:.3f}"
    assert 0.14 <= p_rdv <= 0.26, f"RDV proportion out of bounds: {p_rdv:.3f}"


def test_mock_slow_planner_replan_interval_and_zero_frontier_trigger():
    cg = _make_sample_community_graph(16)
    planner = MockSlowPlanner(rng_seed=1, replan_interval_range=(15, 25))
    intervals = []
    for trial in range(12):
        planner.reset(rng_seed=100 + trial)
        p0 = planner.update(0, cg, (50.0, 50.0), step=0)
        assert p0.created_step == 0
        if p0.mode == "EXPLORE":
            for s in range(1, 15):
                assert planner.should_replan(0, cg, step=s) is False
                cached = planner.update(0, cg, (50.0, 50.0), step=s)
                assert cached.created_step == 0
            replan_step = None
            for s in range(15, 27):
                if planner.should_replan(0, cg, step=s):
                    replan_step = s
                    break
            assert replan_step is not None and 15 <= replan_step <= 25
            intervals.append(replan_step)
    assert len(intervals) >= 4

    for seed in range(20):
        planner.reset(rng_seed=seed)
        p0 = planner.update(0, cg, (50.0, 50.0), step=0)
        if p0.mode == "EXPLORE" and p0.target_sequence:
            break
    assert p0.mode == "EXPLORE"
    target_cid = p0.target_sequence[0]
    assert planner.should_replan(0, cg, step=1) is False

    cg["nodes"][target_cid]["frontier_count"] = 0
    assert planner.should_replan(0, cg, step=1) is True
    p1 = planner.update(0, cg, (50.0, 50.0), step=1)
    assert p1.created_step == 1
    assert p1.target_sequence[0] != target_cid


def test_mock_slow_planner_zero_llm_imports():
    path = os.path.join(PROJECT_ROOT, "planner", "mock_slow_planner.py")
    with open(path, "r") as f:
        tree = ast.parse(f.read(), filename=path)

    forbidden = {"openai", "vllm", "anthropic", "transformers", "requests", "httpx", "urllib", "aiohttp"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported.isdisjoint(forbidden), f"Forbidden LLM/HTTP imports found: {imported & forbidden}"


def test_heuristic_slow_planner_32bit_packets_clearance_rdv_closure_and_under_5ms():
    cg = _make_sample_community_graph(16)
    # Mark community 1 as heavy_only with huge frontiers (trap for SCOUT)
    cg["nodes"][1]["has_heavy_only"] = True
    cg["nodes"][1]["frontier_count"] = 50
    cg["nodes"][1]["total_utility"] = 100.0
    cg["nodes"][1]["dominant_room_type"] = "UTILITY_STORAGE"
    cg["nodes"][5]["dominant_room_type"] = "CORRIDOR"
    cg["nodes"][5]["exit_degree"] = 4

    h_planner = HeuristicSlowPlanner(rng_seed=7, replan_interval=15)

    # 1) 32-bit teammate packet avoidance + light clearance safety + <5ms
    teammates_32bit = {
        1: {
            "robot_id": 1,
            "mode": 0,
            "matched_cid": 2,
            "wx": 210.0,
            "wy": 50.0,
            "unsynced_gain_lvl": 2,
            "known_free_lvl": 6,
            "eta_or_stall": 2,
            "anomaly_flag": 0,
            "age_steps": 2,
        }
    }
    times_ms = []
    for s in range(1, 25):
        t0 = time.perf_counter()
        p = h_planner.plan(
            robot_id=0,
            community_graph=cg,
            own_pos=(50.0, 50.0),
            step=s,
            teammate_beliefs=teammates_32bit,
            robot_clearance="light",
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert p.mode == "EXPLORE"
        assert p.fast_behavior == "BALANCED_SWEEP"
        assert 1 not in p.target_sequence, "light clearance HeuristicSlowPlanner must avoid has_heavy_only cid=1"
        assert p.target_sequence[0] != 2, "HeuristicSlowPlanner must use 32-bit teammate packet to avoid cid=2"
        assert len(p.macro_path) >= 1

    assert float(np.median(times_ms)) < 5.0
    assert float(np.mean(times_ms)) < 5.0

    # 2) Geometric bilateral RENDEZVOUS when local unsynced_gain_lvl >= 6
    p_rdv = h_planner.plan(
        robot_id=0,
        community_graph=cg,
        own_pos=(50.0, 50.0),
        step=30,
        teammate_beliefs={
            1: {
                "robot_id": 1,
                "mode": 1,
                "matched_cid": 10,
                "wx": 210.0,
                "wy": 210.0,
                "unsynced_gain_lvl": 7,
                "known_free_lvl": 12,
                "age_steps": 3,
            }
        },
        robot_clearance="light",
        local_unsynced_gain_lvl=7,
        steps_since_sync=20,
    )
    assert p_rdv.mode == "RENDEZVOUS"
    assert p_rdv.rendezvous_hub is not None and p_rdv.rendezvous_hub != 1
    assert len(p_rdv.macro_path) >= 1

    # 3) Geometric CLOSURE_RDV when local_frontier_cnt == 0 and un-synced teammates exist
    cg_cleared = _make_sample_community_graph(16)
    for nid in cg_cleared["nodes"]:
        cg_cleared["nodes"][nid]["frontier_count"] = 0
        cg_cleared["nodes"][nid]["total_utility"] = 0.0
    p_cls = h_planner.plan(
        robot_id=0,
        community_graph=cg_cleared,
        own_pos=(50.0, 50.0),
        step=80,
        teammate_beliefs={
            1: {
                "robot_id": 1,
                "mode": 2,
                "matched_cid": 14,
                "wx": 210.0,
                "wy": 290.0,
                "unsynced_gain_lvl": 5,
                "known_free_lvl": 18,
                "anomaly_flag": 5,
                "age_steps": 6,
            }
        },
        robot_clearance="light",
        local_frontier_cnt=0,
        steps_since_sync=35,
    )
    assert p_cls.mode == "CLOSURE_RDV"
    assert p_cls.rendezvous_hub is not None
    assert len(p_cls.target_sequence) >= 1
    assert len(p_cls.macro_path) >= 1


def test_mock_slow_planner_procthor_curriculum_behaviors_and_closure():
    cg = _make_sample_community_graph(16)
    cg["nodes"][1]["has_heavy_only"] = True
    cg["nodes"][1]["frontier_count"] = 40
    cg["nodes"][1]["total_utility"] = 80.0
    cg["nodes"][5]["dominant_room_type"] = "CORRIDOR"
    cg["nodes"][5]["exit_degree"] = 4

    planner = MockSlowPlanner(rng_seed=99)
    seen_behaviors = set()
    teammates = {1: {"robot_id": 1, "matched_cid": 14, "unsynced_gain_lvl": 8, "pos": (290.0, 290.0)}}
    for s in range(40):
        t0 = time.perf_counter()
        p = planner.plan(0, cg, (50.0, 50.0), step=s, teammate_beliefs=teammates, robot_clearance="light")
        assert (time.perf_counter() - t0) * 1000.0 < 10.0
        assert p.fast_behavior in {"BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"}
        assert 0.2 <= p.guidance_confidence <= 1.0
        assert 1 not in p.target_sequence
        seen_behaviors.add(p.fast_behavior)

    assert len(seen_behaviors) >= 2, f"Expected curriculum behavioral diversity, got {seen_behaviors}"

    # When all frontiers are cleared and un-synced peers exist, MockSlowPlanner emits CLOSURE_RDV
    cg_zero = _make_sample_community_graph(16)
    for nid in cg_zero["nodes"]:
        cg_zero["nodes"][nid]["frontier_count"] = 0
        cg_zero["nodes"][nid]["total_utility"] = 0.0
    p_cls = planner.plan(
        0,
        cg_zero,
        (50.0, 50.0),
        step=60,
        teammate_beliefs={1: {"robot_id": 1, "matched_cid": 14, "unsynced_gain_lvl": 6, "age_steps": 5}},
        robot_clearance="heavy",
        local_frontier_cnt=0,
    )
    assert p_cls.mode == "CLOSURE_RDV"
    assert p_cls.fast_behavior == "THOROUGH_CLOSURE"
    assert p_cls.rendezvous_hub is not None


def test_scout_light_clearance_never_crosses_heavy_only_bridge():
    # Linear bridge topology: C0 (safe) -- C1 (heavy_only) -- C2 (safe)
    cg_bridge = {
        "nodes": {
            0: {
                "cid": 0,
                "centroid": (50.0, 50.0),
                "frontier_count": 0,
                "total_utility": 0.0,
                "dominant_room_type": "CORRIDOR",
                "exit_degree": 1,
                "has_heavy_only": False,
            },
            1: {
                "cid": 1,
                "centroid": (150.0, 50.0),
                "frontier_count": 20,
                "total_utility": 40.0,
                "dominant_room_type": "UTILITY_STORAGE",
                "exit_degree": 2,
                "has_heavy_only": True,
            },
            2: {
                "cid": 2,
                "centroid": (250.0, 50.0),
                "frontier_count": 30,
                "total_utility": 60.0,
                "dominant_room_type": "BEDROOM",
                "exit_degree": 1,
                "has_heavy_only": False,
            },
        },
        "edges": {0: {1: 100.0}, 1: {0: 100.0, 2: 100.0}, 2: {1: 100.0}},
    }
    teammates_beyond = {
        1: {
            "robot_id": 1,
            "mode": 1,
            "matched_cid": 2,
            "wx": 250.0,
            "wy": 50.0,
            "unsynced_gain_lvl": 8,
            "known_free_lvl": 12,
            "age_steps": 2,
        }
    }

    h_planner = HeuristicSlowPlanner(rng_seed=11)
    # EXPLORE with local frontier on C0, RENDEZVOUS, and CLOSURE_RDV must all hold safely on C0
    for local_fr, gain_lvl in ((5, 1), (0, 8), (0, 1)):
        p_h = h_planner.plan(
            robot_id=0,
            community_graph=cg_bridge,
            own_pos=(50.0, 50.0),
            step=10,
            teammate_beliefs=teammates_beyond,
            robot_clearance="light",
            local_unsynced_gain_lvl=gain_lvl,
            steps_since_sync=30,
            local_frontier_cnt=local_fr,
        )
        assert 1 not in p_h.target_sequence and 2 not in p_h.target_sequence
        assert p_h.target_sequence == [0]
        if p_h.rendezvous_hub is not None:
            assert p_h.rendezvous_hub == 0
        assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in p_h.macro_path)
        assert all(math.hypot(pt[0] - 250.0, pt[1] - 50.0) > 1.0 for pt in p_h.macro_path)

    m_planner = MockSlowPlanner(rng_seed=17)
    for s in range(30):
        p_m = m_planner.plan(
            robot_id=0,
            community_graph=cg_bridge,
            own_pos=(50.0, 50.0),
            step=s,
            teammate_beliefs=teammates_beyond,
            robot_clearance="light",
        )
        assert 1 not in p_m.target_sequence and 2 not in p_m.target_sequence
        assert p_m.target_sequence == [0]
        if p_m.rendezvous_hub is not None:
            assert p_m.rendezvous_hub == 0
        assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in p_m.macro_path)
        assert all(math.hypot(pt[0] - 250.0, pt[1] - 50.0) > 1.0 for pt in p_m.macro_path)

    # Diamond bypass topology: C0 -- C1(heavy_only) -- C2 (shorter) vs C0 -- C3(safe) -- C2 (safe detour)
    cg_diamond = {
        "nodes": {
            0: {"cid": 0, "centroid": (50.0, 50.0), "frontier_count": 0, "total_utility": 0.0, "has_heavy_only": False},
            1: {"cid": 1, "centroid": (150.0, 50.0), "frontier_count": 0, "total_utility": 0.0, "has_heavy_only": True},
            2: {"cid": 2, "centroid": (250.0, 50.0), "frontier_count": 20, "total_utility": 40.0, "has_heavy_only": False},
            3: {"cid": 3, "centroid": (150.0, 200.0), "frontier_count": 4, "total_utility": 8.0, "has_heavy_only": False},
        },
        "edges": {
            0: {1: 100.0, 3: 180.0},
            1: {0: 100.0, 2: 100.0},
            2: {1: 100.0, 3: 180.0},
            3: {0: 180.0, 2: 180.0},
        },
    }
    p_hd = h_planner.plan(0, cg_diamond, (50.0, 50.0), step=5, robot_clearance="light")
    assert 1 not in p_hd.target_sequence and 2 in p_hd.target_sequence
    assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in p_hd.macro_path)

    p_md = m_planner.plan(0, cg_diamond, (50.0, 50.0), step=5, robot_clearance="light")
    assert 1 not in p_md.target_sequence
    assert all(math.hypot(pt[0] - 150.0, pt[1] - 50.0) > 1.0 for pt in p_md.macro_path)


def test_heuristic_slow_planner_valid_fr_zero_and_stale_lag_triggers_closure_rdv():
    from env.fs_env import FastSlowEnv

    cg_noisy = _make_sample_community_graph(16)
    for nid in cg_noisy["nodes"]:
        cg_noisy["nodes"][nid]["frontier_count"] = 2 if nid in (1, 5, 10) else 0
        cg_noisy["nodes"][nid]["total_utility"] = float(cg_noisy["nodes"][nid]["frontier_count"])

    h_planner = HeuristicSlowPlanner(rng_seed=19, replan_interval=15)
    quiet_mate = {
        1: {
            "robot_id": 1,
            "mode": 0,
            "matched_cid": 14,
            "wx": 210.0,
            "wy": 290.0,
            "unsynced_gain_lvl": 0,
            "known_free_lvl": 10,
            "age_steps": 0,
        }
    }

    # 1) valid_fr == 0 with stale_lag > 0 triggers CLOSURE_RDV even when noisy local_frontier_cnt > 0
    p_cls = h_planner.plan(
        robot_id=0,
        community_graph=cg_noisy,
        own_pos=(50.0, 50.0),
        step=30,
        teammate_beliefs=quiet_mate,
        robot_clearance="heavy",
        local_frontier_cnt=6,
        valid_fr=0,
        stale_lag=28,
        steps_since_sync=2,
    )
    assert p_cls.mode == "CLOSURE_RDV"
    assert p_cls.rendezvous_hub is not None

    # 2) valid_fr == 0 with stale_lag == 0 (all peers synced) at step > 0 must NOT trigger CLOSURE_RDV
    p_synced = h_planner.update(
        robot_id=0,
        community_graph=cg_noisy,
        own_pos=(50.0, 50.0),
        step=31,
        teammate_beliefs=quiet_mate,
        force_replan=True,
        robot_clearance="heavy",
        local_frontier_cnt=6,
        valid_fr=0,
        stale_lag=0,
        steps_since_sync=0,
    )
    assert p_synced.mode == "EXPLORE"

    # 3) Non-zero valid_fr with high stale_lag >= 28 triggers RENDEZVOUS even when steps_since_sync is low
    p_lag = h_planner.plan(
        robot_id=0,
        community_graph=cg_noisy,
        own_pos=(50.0, 50.0),
        step=40,
        teammate_beliefs={
            1: {
                "robot_id": 1,
                "mode": 0,
                "matched_cid": 14,
                "wx": 210.0,
                "wy": 290.0,
                "unsynced_gain_lvl": 4,
                "known_free_lvl": 12,
                "age_steps": 1,
            }
        },
        robot_clearance="heavy",
        local_frontier_cnt=6,
        valid_fr=6,
        stale_lag=32,
        steps_since_sync=2,
    )
    assert p_lag.mode == "RENDEZVOUS"
    assert p_lag.rendezvous_hub is not None

    # 4) FastSlowEnv integration: closed room with corner ray-aliasing sliver (frontiers > 0, valid_fr == 0)
    gt_sliver = np.full((240, 240), 1, dtype=np.uint8)
    gt_sliver[20:220, 20:220] = 255
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt_sliver,
        start_position=(120, 120),
        team_roles=("SCOUT", "HEAVY"),
        regime="range_25m",
        max_steps=50,
        seed=5,
        slow_planner=HeuristicSlowPlanner(rng_seed=5, replan_interval=10),
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    # Robot 0 belief has all interior free except a tiny 2-block (8x4) wall-corner sliver -> raw frontiers > 0, valid_fr == 0
    env.robot_beliefs[0][:] = 1
    env.robot_beliefs[0][20:220, 20:220] = 255
    env.robot_beliefs[0][20:24, 20:28] = 127
    env.self_only_beliefs[0] = env.robot_beliefs[0].copy()
    from env.topo_community import _extract_frontiers

    env.frontiers[0] = _extract_frontiers(env.robot_beliefs[0])
    env._sync_valid_frontiers(0, force=True)
    assert len(env.frontiers[0]) > 0
    assert len(env.valid_frontiers[0]) == 0

    env.step_count = 25
    env.last_highbw_sync_step[0] = 24
    env.last_highbw_sync_matrix[0, 1] = 2
    env.pair_unsynced[0, 1] = True
    env.teammate_intent_beliefs[0][1] = {
        "robot_id": 1,
        "mode": "EXPLORE",
        "wx": 180.0,
        "wy": 180.0,
        "matched_cid": None,
        "unsynced_gain_lvl": 0,
        "known_free_lvl": 5,
        "last_comm_step": 25,
    }
    env._update_communities_and_slow_plans()
    assert env.current_plans[0] is not None
    assert env.current_plans[0].mode == "CLOSURE_RDV"


def test_mock_slow_planner_valid_fr_stale_lag_and_thorough_closure_residual_sweeps():
    from env.fs_env import FastSlowEnv

    cg_noisy = _make_sample_community_graph(16)
    for nid in cg_noisy["nodes"]:
        cg_noisy["nodes"][nid]["frontier_count"] = 2 if nid in (2, 5, 9) else 0
        cg_noisy["nodes"][nid]["total_utility"] = float(cg_noisy["nodes"][nid]["frontier_count"])

    planner = MockSlowPlanner(rng_seed=31)
    quiet_mate = {
        1: {
            "robot_id": 1,
            "mode": 0,
            "matched_cid": 14,
            "wx": 210.0,
            "wy": 290.0,
            "unsynced_gain_lvl": 0,
            "age_steps": 0,
        }
    }

    # 1) valid_fr == 0 + stale_lag > 0 triggers CLOSURE_RDV + THOROUGH_CLOSURE despite noisy local_frontier_cnt > 0
    p_cls = planner.update(
        robot_id=0,
        community_graph=cg_noisy,
        own_pos=(50.0, 50.0),
        step=25,
        teammate_beliefs=quiet_mate,
        force_replan=True,
        robot_clearance="heavy",
        local_frontier_cnt=6,
        valid_fr=0,
        stale_lag=22,
    )
    assert p_cls.mode == "CLOSURE_RDV"
    assert p_cls.fast_behavior == "THOROUGH_CLOSURE"
    assert p_cls.rendezvous_hub is not None

    # 2) Residual pocket sweep (0 < valid_fr <= 16) emits THOROUGH_CLOSURE in EXPLORE
    cg_res = _make_sample_community_graph(16)
    for nid in cg_res["nodes"]:
        cg_res["nodes"][nid]["frontier_count"] = 4 if nid in (5, 6) else 0
        cg_res["nodes"][nid]["total_utility"] = float(cg_res["nodes"][nid]["frontier_count"])
        cg_res["nodes"][nid]["dominant_room_type"] = "CORRIDOR"
        cg_res["nodes"][nid]["exit_degree"] = 4
    sweeps = [
        planner.plan(
            robot_id=0,
            community_graph=cg_res,
            own_pos=(50.0, 50.0),
            step=30 + k,
            teammate_beliefs=quiet_mate,
            robot_clearance="heavy",
            allow_rendezvous=False,
            local_frontier_cnt=8,
            valid_fr=8,
            stale_lag=4,
        )
        for k in range(5)
    ]
    assert all(p.mode == "EXPLORE" and p.fast_behavior == "THOROUGH_CLOSURE" for p in sweeps)

    # 3) FastSlowEnv._build_slow_planner_inputs threads valid_fr and max unsynced stale_lag accurately
    gt = np.full((240, 240), 1, dtype=np.uint8)
    gt[20:220, 20:220] = 255
    env = FastSlowEnv(
        n_agent=3,
        ground_truth_array=gt,
        start_position=(120, 120),
        regime="range_25m",
        max_steps=50,
        seed=7,
        slow_planner=planner,
        enable_lipschitz_portal=False,
    )
    env.prepare_step_observations()
    env.step_count = 32
    env.last_highbw_sync_step[0] = 20
    env.last_highbw_sync_matrix[0, 1] = 20
    env.last_highbw_sync_matrix[0, 2] = 5
    env.pair_unsynced[0, 1] = True
    env.pair_unsynced[0, 2] = True
    sp_inputs = env._build_slow_planner_inputs(0, env.topo_managers[0].community_graph, (120.0, 120.0))
    assert sp_inputs["valid_fr"] == int(len(env.valid_frontiers[0]))
    assert sp_inputs["stale_lag"] == 27


def test_solve_open_tsp_exact_deterministic_for_small_m_and_sliver_scoring():
    import itertools
    import math
    from planner.mock_slow_planner import _solve_open_tsp_ortools

    # 1. Exact global open-path TSP optimum for m <= 6 (beats greedy NN and is 100% deterministic)
    start = (0.0, 0.0)
    # Greedy NN picks (10, 0) -> (20, 0) -> (20, 100) -> (-5, 0) -> (-5, 50) -> (200, 0) (suboptimal jump!)
    # Whereas visiting (-5, 0) -> (-5, 50) or (10, 0) -> ... has a strict unique optimum.
    waypoints = [
        (10.0, 0.0),
        (20.0, 0.0),
        (-8.0, 0.0),
        (-8.0, 12.0),
        (20.0, 60.0),
        (100.0, 0.0),
    ]
    pts = [start] + list(waypoints)
    best_bf_cost = float("inf")
    best_bf_order = None
    for perm in itertools.permutations(range(len(waypoints))):
        cost = math.hypot(pts[0][0] - pts[perm[0] + 1][0], pts[0][1] - pts[perm[0] + 1][1])
        for a, b in zip(perm, perm[1:]):
            cost += math.hypot(pts[a + 1][0] - pts[b + 1][0], pts[a + 1][1] - pts[b + 1][1])
        if cost < best_bf_cost - 1e-12:
            best_bf_cost = cost
            best_bf_order = list(perm)

    got_orders = [_solve_open_tsp_ortools(start, waypoints) for _ in range(30)]
    assert all(o == best_bf_order for o in got_orders), f"Expected exact {best_bf_order}, got {got_orders[0]}"

    # Custom pairwise_dist_fn + deterministic tie-break
    tie_wps = [(10.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
    order_tie = _solve_open_tsp_ortools((0.0, 0.0), tie_wps)
    assert len(order_tie) == 3 and set(order_tie) == {0, 1, 2}

    # m = 7 (> 6) OR-Tools fallback returns valid permutation deterministically
    wps_7 = [(10.0 * k, (k % 2) * 15.0) for k in range(1, 8)]
    order_7 = _solve_open_tsp_ortools((0.0, 0.0), wps_7)
    assert len(order_7) == 7 and set(order_7) == set(range(7))

    # 2. MockSlowPlanner skips sliver-only (valid_frontier_count==0) communities in _score_cid & RDV second-hop
    cg_mixed = _make_sample_community_graph(16)
    for nid in cg_mixed["nodes"]:
        cg_mixed["nodes"][nid]["frontier_count"] = 0
        cg_mixed["nodes"][nid]["valid_frontier_count"] = 0
        cg_mixed["nodes"][nid]["total_utility"] = 0.0
    # Node 1: close sliver-only with high inflated raw utility
    cg_mixed["nodes"][1]["frontier_count"] = 20
    cg_mixed["nodes"][1]["valid_frontier_count"] = 0
    cg_mixed["nodes"][1]["total_utility"] = 40.0
    # Node 14: genuine valid frontiers
    cg_mixed["nodes"][14]["frontier_count"] = 5
    cg_mixed["nodes"][14]["valid_frontier_count"] = 5
    cg_mixed["nodes"][14]["total_utility"] = 5.0

    pl = MockSlowPlanner(rng_seed=0)
    # Draw heuristic explore plans and verify sliver node 1 is never prioritized over valid node 14
    exp_targets = []
    for s in range(10):
        p = pl.plan(0, cg_mixed, (50.0, 50.0), step=s, teammate_beliefs=None, valid_fr=5)
        if p.mode == "EXPLORE":
            exp_targets.append(p.target_sequence)
    assert exp_targets and all(t == [14] for t in exp_targets)

    # Active RDV second-hop check (line 872): skips sliver-only tm_cid
    cg_rdv = _make_sample_community_graph(16)
    for nid in cg_rdv["nodes"]:
        cg_rdv["nodes"][nid]["frontier_count"] = 5
        cg_rdv["nodes"][nid]["valid_frontier_count"] = 5
    cg_rdv["nodes"][15]["frontier_count"] = 10
    cg_rdv["nodes"][15]["valid_frontier_count"] = 0
    pl_rdv = MockSlowPlanner(rng_seed=1)
    # Force u_draw >= 0.80 to trigger RENDEZVOUS toward tm_cid=15
    mates_rdv = {1: {"robot_id": 1, "matched_cid": 15, "unsynced_gain_lvl": 8, "age_steps": 1}}
    saw_rdv = False
    for s in range(30):
        p_r = pl_rdv.plan(0, cg_rdv, (50.0, 50.0), step=s, teammate_beliefs=mates_rdv, valid_fr=20)
        if p_r.mode == "RENDEZVOUS":
            saw_rdv = True
            assert 15 not in p_r.target_sequence
    assert saw_rdv


