"""Gate 2 challenger boundary, anti-leakage, differential, and regression probes.

CPU-only, zero :8000 vLLM port contention.
"""

import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pytest
import torch
from pydantic import ValidationError

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.fs_config import FSConfig
from env.comm_channel import (
    decode_packet,
    dequantize_ddcl,
    dequantize_xy,
    encode_packet,
    quantize_ddcl,
    quantize_eta,
    quantize_gain_lvl,
    quantize_xy,
)
from env.fs_env import FastSlowEnv
from env.topo_community import CommunityGraph, CommunityNode, TopoCommunityManager
from model.attention_net import AttentionPolicyNet
from planner.llm_slow_planner import LLMSlowPlanner, SlowPlanSchema
from planner.reflection_manager import ReflectionManager
from train_and_eval.reward_shaper import RewardShaper, greedy_nn_2opt


# ---------------------------------------------------------------------------
# Probe 1: Strict Decentralization / Zero God's-Eye Probe
# ---------------------------------------------------------------------------


def test_probe1_zero_gods_eye_bit_identical_during_blackout():
    """Mutating unobserved ground_truth & teammate beliefs must not affect robot 0."""
    hybrid_maps = sorted(glob.glob(os.path.join(PROJECT_ROOT, "DungeonMaps", "test", "hybrid", "*.png")))
    assert hybrid_maps, "Expected hybrid test maps in DungeonMaps/test/hybrid"
    map_path = hybrid_maps[0]

    cfg = FSConfig.for_regime("range_8m_blackout30")
    env_a = FastSlowEnv(
        map_path=map_path,
        n_agent=3,
        regime="range_8m_blackout30",
        fs_config=cfg,
        seed=123,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env_b = FastSlowEnv(
        map_path=map_path,
        n_agent=3,
        regime="range_8m_blackout30",
        fs_config=cfg,
        seed=123,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )

    # Place teammates far out of HIGH_BW range (>32 px) during blackout (step 0: 0 % 45 < 30)
    for e in (env_a, env_b):
        for k in (1, 2):
            e.robot_positions[k] = np.array(
                [
                    min(e.map_w - 20.0, e.robot_positions[0][0] + 250.0),
                    min(e.map_h - 20.0, e.robot_positions[0][1] + 250.0),
                ],
                dtype=np.float64,
            )
            e.teammate_known_positions[0][k] = None
        e.teammate_intent_beliefs[0].clear()

    # Mutate far unobserved quadrant of ground_truth & teammate beliefs ONLY in env_b
    r0x, r0y = env_b.robot_positions[0]
    yy, xx = np.ogrid[: env_b.map_h, : env_b.map_w]
    far_mask = ((xx - r0x) ** 2 + (yy - r0y) ** 2) > (180.0 ** 2)
    unobs_mask = far_mask & (env_b.robot_beliefs[0] == 127)
    assert np.count_nonzero(unobs_mask) > 1000

    env_b.ground_truth[unobs_mask] = np.where(env_b.ground_truth[unobs_mask] == 255, 1, 255)
    env_b.robot_beliefs[1][unobs_mask] = 255
    env_b.robot_beliefs[2][unobs_mask] = 1
    if hasattr(env_b, "team_union_belief"):
        env_b.team_union_belief[unobs_mask] = 255
    if len(env_b.graph_generators[1].node_utility) > 0:
        env_b.graph_generators[1].node_utility[:] = 999.0

    obs_a0 = env_a.prepare_step_observations()
    obs_b0 = env_b.prepare_step_observations()

    # Bit-identical TopoCommunityManager for robot 0
    tm_a, tm_b = env_a.topo_managers[0], env_b.topo_managers[0]
    assert sorted(tm_a.communities.keys()) == sorted(tm_b.communities.keys())
    for cid, ca in tm_a.communities.items():
        cb = tm_b.communities[cid]
        assert np.array_equal(ca.centroid, cb.centroid)
        assert ca.frontier_count == cb.frontier_count
        assert ca.total_utility == cb.total_utility
        assert ca.member_coords == cb.member_coords
    assert tm_a.community_graph.adj == tm_b.community_graph.adj

    # Bit-identical FSGraphGenerator node features & tensors for robot 0
    assert np.array_equal(obs_a0[0]["node_features_raw"], obs_b0[0]["node_features_raw"])
    assert np.array_equal(obs_a0[0]["node_inputs"], obs_b0[0]["node_inputs"])
    assert np.array_equal(obs_a0[0]["edge_mask"], obs_b0[0]["edge_mask"])

    # Bit-identical LLMSlowPlanner.build_messages for robot 0
    planner = LLMSlowPlanner()
    try:
        st_a = {
            "robot_id": 0,
            "curr_cid": None,
            "own_pos": tuple(env_a.robot_positions[0]),
            "mode": "EXPLORE",
            "unsynced_gain": env_a.unsynced_cells[0],
            "last_sync_step": 0,
            "step": env_a.step_count,
        }
        st_b = {
            "robot_id": 0,
            "curr_cid": None,
            "own_pos": tuple(env_b.robot_positions[0]),
            "mode": "EXPLORE",
            "unsynced_gain": env_b.unsynced_cells[0],
            "last_sync_step": 0,
            "step": env_b.step_count,
        }
        assert planner.build_messages(st_a, tm_a.community_graph, [], []) == planner.build_messages(
            st_b, tm_b.community_graph, [], []
        )
    finally:
        planner.close()

    # Step both envs and confirm robot 0 remains bit-identical after stepping
    acts = [int(np.flatnonzero(obs_a0[i]["edge_padding_mask"].reshape(-1) == 0)[0]) for i in range(3)]
    env_a.step(acts)
    env_b.step(acts)
    obs_a1 = env_a.prepare_step_observations()
    obs_b1 = env_b.prepare_step_observations()
    assert np.array_equal(env_a.robot_beliefs[0], env_b.robot_beliefs[0])
    assert np.array_equal(obs_a1[0]["node_features_raw"], obs_b1[0]["node_features_raw"])


# ---------------------------------------------------------------------------
# Probe 2: 24-bit Packet & DDCL Quantization Edge Probes
# ---------------------------------------------------------------------------


def test_probe2_packet_24bit_boundaries_and_ddcl_variance():
    """Verify 24-bit bounds/clamping and DDCL stochastic dither mean/variance."""
    assert quantize_xy(-50.0, -0.01, 500.0, 500.0) == (0, 0)
    assert quantize_xy(500.0, 9999.0, 500.0, 500.0) == (63, 63)
    for bad_w, bad_h in [(0, 500), (-10, 500), (500, 0)]:
        with pytest.raises(ValueError):
            quantize_xy(10.0, 10.0, bad_w, bad_h)

    xw0, yw0 = dequantize_xy(0, 0, 500.0, 500.0)
    xw1, yw1 = dequantize_xy(63, 63, 500.0, 500.0)
    assert 0.0 < xw0 < xw1 < 500.0 and 0.0 < yw0 < yw1 < 500.0

    for rid in (0, 5, 7):
        for mode in (0, 1):
            for qx, qy in ((0, 0), (21, 42), (63, 63)):
                for gain in (0, 10, 15):
                    for eta in (0, 5, 15):
                        pkt = encode_packet(rid, mode, qx, qy, gain, eta)
                        assert isinstance(pkt, bytes) and len(pkt) == 3
                        assert 0 <= int.from_bytes(pkt, "big") <= 0xFFFFFF
                        assert decode_packet(pkt) == {
                            "robot_id": rid,
                            "mode": mode,
                            "qx": qx,
                            "qy": qy,
                            "unsynced_gain_lvl": gain,
                            "eta_bucket": eta,
                        }

    bad_inputs = [
        dict(robot_id=-1, mode=0, qx=0, qy=0, unsynced_gain_lvl=0, eta_bucket=0),
        dict(robot_id=8, mode=0, qx=0, qy=0, unsynced_gain_lvl=0, eta_bucket=0),
        dict(robot_id=True, mode=0, qx=0, qy=0, unsynced_gain_lvl=0, eta_bucket=0),
        dict(robot_id=0, mode=2, qx=0, qy=0, unsynced_gain_lvl=0, eta_bucket=0),
        dict(robot_id=0, mode=0, qx=64, qy=0, unsynced_gain_lvl=0, eta_bucket=0),
        dict(robot_id=0, mode=0, qx=0, qy=-1, unsynced_gain_lvl=0, eta_bucket=0),
        dict(robot_id=0, mode=0, qx=0, qy=0, unsynced_gain_lvl=16, eta_bucket=0),
        dict(robot_id=0, mode=0, qx=0, qy=0, unsynced_gain_lvl=0, eta_bucket=16),
    ]
    for kwargs in bad_inputs:
        with pytest.raises(ValueError):
            encode_packet(**kwargs)

    for bad_pkt in (b"ab", b"abcd", "abc"):
        with pytest.raises(ValueError):
            decode_packet(bad_pkt)  # type: ignore[arg-type]

    assert quantize_gain_lvl(-100.0, 1000.0) == 0
    assert quantize_gain_lvl(100.0, 0.0) == 0
    assert quantize_gain_lvl(500.0, 1000.0) == 15
    assert quantize_eta(-5.0) == 0
    assert quantize_eta(0.0) == 0
    assert quantize_eta(150.0) == 15
    assert quantize_eta(999.0) == 15

    # DDCL stochastic dither unbiasedness & exact theoretical variance
    rng = np.random.default_rng(777)
    test_z = np.array([-1.0, -0.5, -0.333333, 0.0, 0.27, 0.95, 1.0], dtype=np.float32)
    for bits in (2, 4):
        levels = (1 << bits) - 1
        delta = 2.0 / levels
        n_trials = 15000
        samples = np.empty((n_trials, len(test_z)), dtype=np.float64)
        for k in range(n_trials):
            q = quantize_ddcl(test_z, bits=bits, rng=rng)
            assert q.min() >= 0 and q.max() <= levels
            samples[k] = dequantize_ddcl(q, bits=bits)
        emp_mean = samples.mean(axis=0)
        emp_var = samples.var(axis=0)
        frac = ((test_z.astype(np.float64) + 1.0) / delta) % 1.0
        theo_var = frac * (1.0 - frac) * (delta ** 2)
        assert np.max(np.abs(emp_mean - test_z)) < 0.02
        assert np.max(np.abs(emp_var - theo_var)) < 0.01

    q_oor = quantize_ddcl(np.array([-5.0, 5.0], dtype=np.float32), bits=2, rng=rng)
    assert np.allclose(dequantize_ddcl(q_oor, bits=2), [-1.0, 1.0])


# ---------------------------------------------------------------------------
# Probe 3: Evaluation Anti-Hardcoding & Differential Recompute Probe
# ---------------------------------------------------------------------------


def test_probe3_eval_artifacts_differential_recompute_and_fig4_distinctness():
    """Independently recompute all 24 summary cells & verify fig4 distinctness."""
    res_dir = os.path.join(PROJECT_ROOT, "results")
    ep_path = os.path.join(res_dir, "eval_episodes.csv")
    sum_csv_path = os.path.join(res_dir, "eval_summary.csv")
    sum_json_path = os.path.join(res_dir, "eval_summary.json")
    rl_log_path = os.path.join(res_dir, "rl_training_log.csv")
    npz_path = os.path.join(res_dir, "fig4_trajectory_maps.npz")
    sc_path = os.path.join(res_dir, "fig4_trajectory_showcase.json")

    with open(ep_path, "r", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    assert len(ep_rows) == 144

    with open(sum_csv_path, "r", encoding="utf-8") as f:
        sum_csv = list(csv.DictReader(f))
    assert len(sum_csv) == 24

    with open(sum_json_path, "r", encoding="utf-8") as f:
        sum_json = json.load(f)
    assert sum_json["total_episodes"] == 144

    grouped = defaultdict(list)
    for r in ep_rows:
        grouped[(r["config"], r["regime"])].append(r)
    assert len(grouped) == 24
    assert all(len(v) == 6 for v in grouped.values())

    num_cols = [
        "max_travel_dist",
        "mean_travel_dist",
        "steps_to_95_coverage",
        "overlap_ratio",
        "bits_per_step",
        "llm_calls",
        "blocking_wait_ratio",
        "async_llm_compute_ratio",
        "explored_rate",
    ]
    for r in ep_rows:
        for c in num_cols:
            assert math.isfinite(float(r[c]))

    ideal_means = {}
    ideal_by_seed = {}
    for cfg in sum_json["configs"]:
        rows_id = grouped[(cfg, "ideal")]
        ideal_means[cfg] = {
            "max_travel_dist": float(np.mean([float(x["max_travel_dist"]) for x in rows_id])),
            "steps_to_95_coverage": float(np.mean([float(x["steps_to_95_coverage"]) for x in rows_id])),
        }
        for x in rows_id:
            ideal_by_seed[(cfg, int(x["seed_idx"]))] = (
                float(x["max_travel_dist"]),
                float(x["steps_to_95_coverage"]),
            )

    csv_lookup = {(r["config"], r["regime"]): r for r in sum_csv}
    for cfg in sum_json["configs"]:
        for reg in sum_json["regimes"]:
            rows = grouped[(cfg, reg)]
            jcell = sum_json["cells"][cfg][reg]
            ccell = csv_lookup[(cfg, reg)]

            sr = float(np.mean([1.0 if str(x["success"]).lower() == "true" else 0.0 for x in rows]))
            assert abs(sr - jcell["success_rate"]) < 1e-9
            assert abs(round(sr, 4) - float(ccell["success_rate"])) < 1e-6

            for k in num_cols:
                if k not in jcell:
                    continue
                vals = np.array([float(x[k]) for x in rows], dtype=np.float64)
                m_val = float(np.mean(vals))
                s_val = float(np.std(vals, ddof=1))
                assert abs(m_val - jcell[k]["mean"]) < 1e-9
                assert abs(s_val - jcell[k]["std"]) < 1e-9
                assert abs(round(m_val, 4) - float(ccell[f"{k}_mean"])) < 1e-6
                assert abs(round(s_val, 4) - float(ccell[f"{k}_std"])) < 1e-6

            deg_dist = (
                (float(np.mean([float(x["max_travel_dist"]) for x in rows])) - ideal_means[cfg]["max_travel_dist"])
                / ideal_means[cfg]["max_travel_dist"]
                * 100.0
            )
            deg_steps = (
                (float(np.mean([float(x["steps_to_95_coverage"]) for x in rows])) - ideal_means[cfg]["steps_to_95_coverage"])
                / ideal_means[cfg]["steps_to_95_coverage"]
                * 100.0
            )
            assert abs(deg_dist - jcell["degradation_rate_max_dist_pct"]["mean"]) < 1e-9
            assert abs(deg_steps - jcell["degradation_rate_steps95_pct"]["mean"]) < 1e-9

            pd = []
            ps = []
            for x in rows:
                id_d, id_s = ideal_by_seed[(cfg, int(x["seed_idx"]))]
                pd.append((float(x["max_travel_dist"]) - id_d) / id_d * 100.0)
                ps.append((float(x["steps_to_95_coverage"]) - id_s) / id_s * 100.0)
            assert abs(float(np.std(pd, ddof=1)) - jcell["degradation_rate_max_dist_pct"]["std"]) < 1e-9
            assert abs(float(np.std(ps, ddof=1)) - jcell["degradation_rate_steps95_pct"]["std"]) < 1e-9

    # RL training log sanity
    with open(rl_log_path, "r", encoding="utf-8") as f:
        rl_rows = list(csv.DictReader(f))
    assert len(rl_rows) >= 500
    stage_a = [r for r in rl_rows if r["stage"] == "stage_a"]
    stage_b = [r for r in rl_rows if r["stage"] == "stage_b"]
    assert len(stage_a) > 0 and len(stage_b) > 0
    wall_a = [float(r["elapsed_wall_s"]) for r in stage_a]
    assert all(wall_a[i] <= wall_a[i + 1] for i in range(len(wall_a) - 1))

    # Fig4 IR2 vs Ours distinctness
    npz_data = np.load(npz_path)
    assert np.array_equal(npz_data["ir2_ground_truth"], npz_data["ours_ground_truth"])
    assert not np.array_equal(npz_data["ir2_explored_union"], npz_data["ours_explored_union"])
    with open(sc_path, "r", encoding="utf-8") as f:
        sc = json.load(f)
    assert sc["configs"]["IR2"]["trajectories"] != sc["configs"]["Ours"]["trajectories"]


# ---------------------------------------------------------------------------
# Probe 4: RewardShaper / Lipschitz, Degenerate Graphs & SlowPlanner Probes
# ---------------------------------------------------------------------------


def test_probe4_lipschitz_rho_threshold_and_degenerate_graphs():
    """Verify Lipschitz rho<=1.8 vs >1.8 boundary, degenerate graphs, and model safety."""
    shaper = RewardShaper()

    def make_wall_map(gap_y: int) -> np.ndarray:
        b = np.full((200, 200), 255, dtype=np.uint8)
        b[0:2, :] = 1
        b[-2:, :] = 1
        b[:, 0:2] = 1
        b[:, -2:] = 1
        b[:, 88:93] = 1
        b[max(4, gap_y - 8) : min(196, gap_y + 8), 88:93] = 255
        return b

    trig_below, rho_below, portal_below, pg_below = shaper.check_and_insert_lipschitz_portal(
        (40.0, 100.0), [(140.0, 100.0)], make_wall_map(26)
    )
    assert not trig_below and 1.70 <= rho_below <= 1.80 and portal_below is None and len(pg_below) == 1

    trig_above, rho_above, portal_above, pg_above = shaper.check_and_insert_lipschitz_portal(
        (40.0, 100.0), [(140.0, 100.0)], make_wall_map(24)
    )
    assert trig_above and rho_above > 1.8 and portal_above is not None and len(pg_above) == 2

    # Distance < 10 px guard & deviation penalty formula
    trig_near, _, _, _ = shaper.check_and_insert_lipschitz_portal(
        (40.0, 100.0), [(45.0, 100.0)], make_wall_map(18)
    )
    assert not trig_near
    r0, d0 = shaper.compute_deviation_penalty((10.0, 10.0), (10.0, 10.0), d_n=80.0)
    assert abs(r0) < 1e-12 and abs(d0) < 1e-12
    rfar, _ = shaper.compute_deviation_penalty((900.0, 10.0), (10.0, 10.0), d_n=80.0)
    assert abs(rfar - (-(math.exp(2.0) - 1.0) / (math.e - 1.0))) < 1e-9
    assert greedy_nn_2opt((0.0, 0.0), []) == []
    assert greedy_nn_2opt((0.0, 0.0), [(10.0, 10.0)]) == [(10.0, 10.0)]

    # Degenerate TopoCommunityManager graphs
    tm = TopoCommunityManager(robot_id=0)
    belief_open = np.full((200, 200), 255, dtype=np.uint8)
    assert len(tm.update({}, np.zeros((0, 2)), np.zeros((0,)), belief_open, (50, 50), 0).nodes) == 0
    assert len(tm.update({(50, 50): {}}, np.array([[50, 50]]), np.array([3.0]), belief_open, (50, 50), 1).nodes) == 1
    disc_g = {(10 + i * 5, 10 + (i % 5) * 10): {} for i in range(30)}
    cg30 = tm.update(disc_g, np.array(list(disc_g.keys())), np.ones(30), belief_open, (10, 10), 2)
    assert 10 <= len(cg30.nodes) <= 25

    # LLMSlowPlanner degenerate / unreachable handling & token budget at 1 vs 25 comms
    pl = LLMSlowPlanner()
    try:
        one_node_cg = CommunityGraph(
            nodes={0: CommunityNode(0, np.array([50.0, 50.0]), [(50, 50)], 100.0, 3, 3.0, 0.1, False, 0)},
            adj={0: {}},
            node_to_cid={(50, 50): 0},
        )
        tok1 = pl.estimate_prompt_tokens(pl.build_messages({"robot_id": 0, "curr_cid": 0, "own_pos": (50.0, 50.0)}, one_node_cg))
        assert 600 <= tok1 <= 1000

        disc_cg = CommunityGraph(
            nodes={
                0: CommunityNode(0, np.array([10.0, 10.0]), [(10, 10)], 10.0, 0, 0.0, 1.0, True, 0),
                1: CommunityNode(1, np.array([40.0, 10.0]), [(40, 10)], 10.0, 0, 0.0, 1.0, True, 0),
                2: CommunityNode(2, np.array([200.0, 200.0]), [(200, 200)], 10.0, 5, 5.0, 0.0, False, 0),
            },
            adj={0: {1: 30.0}, 1: {0: 30.0}, 2: {}},
            node_to_cid={(10, 10): 0, (40, 10): 1, (200, 200): 2},
        )
        with pytest.raises(ValidationError):
            SlowPlanSchema(
                predicted_teammate_cleared=[],
                mode="EXPLORE",
                target_sequence=[],
                rendezvous_hub=None,
                switch_to_rdv_after_first_comm=False,
                reason_summary="empty",
            )

        bad_exp = SlowPlanSchema(
            predicted_teammate_cleared=[999],
            mode="EXPLORE",
            target_sequence=[2, 999],
            rendezvous_hub=2,
            switch_to_rdv_after_first_comm=True,
            reason_summary="unreachable",
        )
        rep_exp, was_rep_exp = pl.validate_and_repair_plan(bad_exp, curr_cid=0, own_pos=(10.0, 10.0), community_graph=disc_cg)
        assert was_rep_exp and len(rep_exp.target_sequence) >= 1 and all(c in (0, 1) for c in rep_exp.target_sequence)

        bad_rdv = SlowPlanSchema(
            predicted_teammate_cleared=[],
            mode="RENDEZVOUS",
            target_sequence=[2],
            rendezvous_hub=2,
            switch_to_rdv_after_first_comm=False,
            reason_summary="unreachable rdv",
        )
        rep_rdv, was_rep_rdv = pl.validate_and_repair_plan(bad_rdv, curr_cid=0, own_pos=(10.0, 10.0), community_graph=disc_cg)
        assert was_rep_rdv and rep_rdv.rendezvous_hub in (0, 1) and len(rep_rdv.target_sequence) >= 1
        assert pl.solve_tsp_macro_path((10.0, 10.0), [], disc_cg, curr_cid=0) == ([], [(10.0, 10.0)])
        assert pl.solve_tsp_macro_path((10.0, 10.0), [999], disc_cg, curr_cid=0) == ([], [(10.0, 10.0)])
    finally:
        pl.close()

    # AttentionPolicyNet permutation invariance & all-masked NaN safety
    net = AttentionPolicyNet()
    net.eval()
    n_nodes, k_size = 12, 30
    node_in = torch.randn(1, n_nodes, 8)
    edge_in = torch.zeros(1, k_size, 1, dtype=torch.long)
    edge_in[0, :n_nodes, 0] = torch.arange(n_nodes)
    cur_idx = torch.tensor([[[0]]], dtype=torch.long)
    node_pad = torch.zeros(1, 1, n_nodes, dtype=torch.long)
    edge_pad = torch.ones(1, 1, k_size, dtype=torch.long)
    edge_pad[0, 0, :n_nodes] = 0
    edge_m = torch.zeros(1, n_nodes, n_nodes)
    f_co_base = torch.randn(1, 5, 32)
    mask_base = torch.tensor([[[0, 0, 0, 1, 1]]], dtype=torch.long)
    perm = [2, 0, 4, 1, 3]
    with torch.no_grad():
        lp1 = net(
            node_inputs=node_in,
            edge_inputs=edge_in,
            current_index=cur_idx,
            node_padding_mask=node_pad,
            edge_padding_mask=edge_pad,
            edge_mask=edge_m,
            f_co_neighbors=f_co_base,
            coop_padding_mask=mask_base,
        )
        lp2 = net(
            node_inputs=node_in,
            edge_inputs=edge_in,
            current_index=cur_idx,
            node_padding_mask=node_pad,
            edge_padding_mask=edge_pad,
            edge_mask=edge_m,
            f_co_neighbors=f_co_base[:, perm, :],
            coop_padding_mask=mask_base[:, :, perm],
        )
        lp_zero = net(
            node_inputs=node_in,
            edge_inputs=edge_in,
            current_index=cur_idx,
            node_padding_mask=node_pad,
            edge_padding_mask=edge_pad,
            edge_mask=edge_m,
            f_co_neighbors=f_co_base,
            coop_padding_mask=torch.ones(1, 1, 5, dtype=torch.long),
        )
    assert torch.allclose(lp1, lp2, atol=1e-5)
    assert torch.isfinite(lp_zero).all()


# ---------------------------------------------------------------------------
# Regression Probes for Reproducible Edge Bugs Found in Gate 2
# ---------------------------------------------------------------------------


def test_probe4_regression_empty_community_graph_fallback():
    """Regression: _fallback_heuristic_plan must not raise KeyError on empty CommunityGraph."""
    pl = LLMSlowPlanner()
    try:
        empty_cg = CommunityGraph(nodes={}, adj={}, node_to_cid={})
        plan = pl._fallback_heuristic_plan({"own_pos": (10.0, 10.0), "curr_cid": None}, empty_cg, [])
        assert isinstance(plan, SlowPlanSchema)
        assert len(plan.target_sequence) >= 1
    finally:
        pl.close()


def test_probe4_regression_event_b_exact_0_30_boundary():
    """Regression: exact eps_ToM = 1 - 7/10 = 0.30 must NOT trigger strict > 0.3."""
    rm = ReflectionManager(tom_error_threshold=0.3, max_memory_chars=30)

    res_29 = rm.evaluate_event_b(0, 1, predicted_cleared_cids=range(100), real_cleared_cids=range(71), disconnected_steps=5)
    assert not res_29.triggered and abs(res_29.tom_error - 0.29) < 1e-9

    res_30 = rm.evaluate_event_b(0, 1, predicted_cleared_cids=range(10), real_cleared_cids=range(7), disconnected_steps=5)
    assert not res_30.triggered, f"Exact eps_ToM=0.30 should not trigger >0.3, got tom_error={res_30.tom_error!r}"

    res_31 = rm.evaluate_event_b(0, 1, predicted_cleared_cids=range(100), real_cleared_cids=range(69), disconnected_steps=5)
    assert res_31.triggered and res_31.force_replan
    assert res_31.memory_entry is not None and len(res_31.memory_entry) <= 30
