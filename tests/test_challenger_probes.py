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

from config.fs_config import NODE_INPUT_DIM, FSConfig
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


def test_probe1_procthor_unscanned_room_hazard_shield_invariance():
    """Strengthened Probe 1: ProcTHOR unscanned room_type/hazard/rf_shield & GT mutations leave robot 0 bit-identical."""
    from maps.dungeon_generator import FREE_VAL, START_VAL, WALL_VAL
    from maps.procthor_adapter import (
        HAZARD_DEBRIS_SLOW,
        HAZARD_HEAVY_ONLY,
        ROOM_TYPE_IDS,
        ProcTHORBuilding,
    )

    h, w = 360, 360
    def _build_procthor_variant(mutate_unscanned: bool) -> ProcTHORBuilding:
        occ = np.full((h, w), WALL_VAL, dtype=np.uint8)
        occ[20:340, 20:340] = FREE_VAL
        occ[68:93, 68:93] = START_VAL
        # Scanned divider wall only on far east (unscanned from (80,80))
        room = np.full((h, w), ROOM_TYPE_IDS["CORRIDOR"], dtype=np.uint8)
        room[occ == WALL_VAL] = ROOM_TYPE_IDS["WALL"]
        rf = np.zeros((h, w), dtype=np.float32)
        hz = np.zeros((h, w), dtype=np.uint8)
        if mutate_unscanned:
            # Flip far unobserved quadrant (r > 180px from (80, 80))
            yy, xx = np.ogrid[:h, :w]
            far = ((xx - 80.0) ** 2 + (yy - 80.0) ** 2) > (175.0 ** 2)
            far_free = far & (occ == FREE_VAL)
            occ[far_free & ((xx % 20) < 6)] = WALL_VAL
            room[far_free] = ROOM_TYPE_IDS["UTILITY_STORAGE"]
            rf[far_free] = 7.5
            hz[far_free] = HAZARD_HEAVY_ONLY
            hz[far & ((yy % 30) == 0) & (occ == FREE_VAL)] = HAZARD_DEBRIS_SLOW
        return ProcTHORBuilding(
            house_id="probe1_syn",
            split="test",
            occupancy=occ,
            room_type_grid=room,
            rf_shield_grid=rf,
            hazard_grid=hz,
            start_position=(80, 80),
            num_rooms=4,
            map_h=h,
            map_w=w,
        )

    cfg = FSConfig.for_regime("range_8m_blackout30")
    env_a = FastSlowEnv(
        n_agent=4,
        building=_build_procthor_variant(False),
        team_roles=("RELAY", "SCOUT", "SCOUT", "HEAVY"),
        regime="range_8m_blackout30",
        fs_config=cfg,
        mission_directive="B",
        seed=321,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env_b = FastSlowEnv(
        n_agent=4,
        building=_build_procthor_variant(True),
        team_roles=("RELAY", "SCOUT", "SCOUT", "HEAVY"),
        regime="range_8m_blackout30",
        fs_config=cfg,
        mission_directive="B",
        seed=321,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )

    for e in (env_a, env_b):
        for k in (1, 2, 3):
            e.robot_positions[k] = np.array([300, 300], dtype=np.int64)
            e.teammate_known_positions[0][k] = None
        e.teammate_intent_beliefs[0].clear()

    obs_a0 = env_a.prepare_step_observations()
    obs_b0 = env_b.prepare_step_observations()

    assert np.array_equal(env_a.known_room_grids[0], env_b.known_room_grids[0])
    assert np.array_equal(env_a.known_shield_grids[0], env_b.known_shield_grids[0])
    assert np.array_equal(env_a.known_hazard_grids[0], env_b.known_hazard_grids[0])
    assert np.array_equal(obs_a0[0]["node_features_raw"], obs_b0[0]["node_features_raw"])
    assert np.array_equal(obs_a0[0]["node_inputs"], obs_b0[0]["node_inputs"])
    assert np.array_equal(obs_a0[0]["edge_inputs"], obs_b0[0]["edge_inputs"])
    assert np.array_equal(obs_a0[0]["edge_mask"], obs_b0[0]["edge_mask"])

    tm_a, tm_b = env_a.topo_managers[0], env_b.topo_managers[0]
    assert sorted(tm_a.communities.keys()) == sorted(tm_b.communities.keys())
    for cid, ca in tm_a.communities.items():
        cb = tm_b.communities[cid]
        assert ca.dominant_room_type == cb.dominant_room_type
        assert ca.has_heavy_only == cb.has_heavy_only
        assert ca.has_debris == cb.has_debris
        assert ca.mean_rf_shield == cb.mean_rf_shield

    planner = LLMSlowPlanner()
    try:
        st_a = {"robot_id": 0, "role": "RELAY", "curr_cid": None, "own_pos": tuple(env_a.robot_positions[0]), "mode": "EXPLORE", "step": 0}
        st_b = {"robot_id": 0, "role": "RELAY", "curr_cid": None, "own_pos": tuple(env_b.robot_positions[0]), "mode": "EXPLORE", "step": 0}
        assert planner.build_messages(st_a, tm_a.community_graph, [], []) == planner.build_messages(
            st_b, tm_b.community_graph, [], []
        )
    finally:
        planner.close()

    acts = [int(np.flatnonzero(obs_a0[i]["edge_padding_mask"].reshape(-1) == 0)[0]) for i in range(4)]
    env_a.step(acts)
    env_b.step(acts)
    obs_a1 = env_a.prepare_step_observations()
    obs_b1 = env_b.prepare_step_observations()
    assert np.array_equal(env_a.robot_beliefs[0], env_b.robot_beliefs[0])
    assert np.array_equal(env_a.known_room_grids[0], env_b.known_room_grids[0])
    assert np.array_equal(env_a.known_hazard_grids[0], env_b.known_hazard_grids[0])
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
    """Independently recompute all summary cells in results_v3 & verify fig4 & heldout parity."""
    from train_and_eval.eval_comm_stress import ALL_CONFIGS, ALL_REGIMES, _parse_metric_float

    res_dir = os.path.join(PROJECT_ROOT, "results_v3")
    ep_path = os.path.join(res_dir, "eval_episodes.csv")
    if not os.path.exists(ep_path):
        pytest.skip("results_v3/eval_episodes.csv not generated yet")
    sum_csv_path = os.path.join(res_dir, "eval_summary.csv")
    sum_json_path = os.path.join(res_dir, "eval_summary.json")
    rl_log_path = os.path.join(res_dir, "rl_training_log.csv")
    npz_path = os.path.join(res_dir, "fig4_trajectory_maps.npz")
    sc_path = os.path.join(res_dir, "fig4_trajectory_showcase.json")
    heldout_path = os.path.join(res_dir, "heldout_validation", "counterfactual_results.csv")

    with open(ep_path, "r", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    assert len(ep_rows) >= 120 and len(ep_rows) % 120 == 0

    with open(sum_csv_path, "r", encoding="utf-8") as f:
        sum_csv = list(csv.DictReader(f))

    with open(sum_json_path, "r", encoding="utf-8") as f:
        sum_json = json.load(f)
    present_cfgs = tuple(sum_json["configs"])
    assert "Ours" in present_cfgs
    assert all(c in ALL_CONFIGS for c in present_cfgs)
    assert tuple(sum_json["regimes"]) == ALL_REGIMES
    expected_cells = len(present_cfgs) * len(ALL_REGIMES)
    assert len(sum_csv) == expected_cells
    assert sum_json["total_episodes"] == len(ep_rows) == expected_cells * 30
    assert abs(float(sum_json.get("done_thresh", 0.0)) - 0.99) < 1e-6

    grouped = defaultdict(list)
    for r in ep_rows:
        grouped[(r["config"], r["regime"])].append(r)
    assert len(grouped) == expected_cells
    assert all(len(v) == 30 for v in grouped.values())

    num_cols = [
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
    ]
    for r in ep_rows:
        for c in num_cols:
            v = _parse_metric_float(r[c])
            if c == "target_overlap_rate_pct" and r["config"] in ("IR2", "IR2 (Native)"):
                assert v is None
            else:
                assert v is not None and math.isfinite(v), f"Invalid {c}={r[c]!r} on {r['config']}"
        if r["config"] == "IR2 (Native)":
            assert (_parse_metric_float(r["decentralized_done"]) or 0.0) < 0.5
            assert (_parse_metric_float(r["host_99_success"]) or 0.0) < 0.5
            assert (_parse_metric_float(r["premature_closure"]) or 0.0) < 0.5

    ideal_means = {}
    ideal_by_seed = {}
    for cfg in sum_json["configs"]:
        rows_id = grouped[(cfg, "ideal")]
        ideal_means[cfg] = {
            "max_travel_dist": float(np.mean([float(x["max_travel_dist"]) for x in rows_id])),
            "steps_to_95_coverage": float(np.mean([float(x["steps_to_95_coverage"]) for x in rows_id])),
            "steps_to_full_merge": float(np.mean([float(x["steps_to_full_merge"]) for x in rows_id])),
        }
        for x in rows_id:
            ideal_by_seed[(cfg, int(x["seed_idx"]))] = (
                float(x["max_travel_dist"]),
                float(x["steps_to_95_coverage"]),
                float(x["steps_to_full_merge"]),
            )

    csv_lookup = {(r["config"], r["regime"]): r for r in sum_csv}
    for cfg in sum_json["configs"]:
        for reg in sum_json["regimes"]:
            rows = grouped[(cfg, reg)]
            jcell = sum_json["cells"][cfg][reg]
            ccell = csv_lookup[(cfg, reg)]

            succ_cnt = sum(1 for x in rows if str(x["success"]).lower() == "true")
            h99_cnt = sum(1 for x in rows if (_parse_metric_float(x.get("host_99_success")) or 0.0) >= 0.5)
            prem_cnt = sum(1 for x in rows if (_parse_metric_float(x.get("premature_closure")) or 0.0) >= 0.5)
            sr = float(succ_cnt) / float(len(rows))
            assert jcell["full_merge_count"] == succ_cnt
            assert jcell["full_merge_fraction"] == f"{succ_cnt}/{len(rows)}"
            assert ccell["full_merge_fraction"] == f"{succ_cnt}/{len(rows)}"
            assert jcell["host_99_count"] == h99_cnt
            assert jcell["host_99_fraction"] == f"{h99_cnt}/{len(rows)}"
            assert ccell["host_99_fraction"] == f"{h99_cnt}/{len(rows)}"
            assert jcell["premature_closure_count"] == prem_cnt
            assert jcell["premature_closure_fraction"] == f"{prem_cnt}/{len(rows)}"
            assert ccell["premature_closure_fraction"] == f"{prem_cnt}/{len(rows)}"
            assert abs(sr - jcell["success_rate"]) < 1e-9
            assert abs(round(sr, 4) - float(ccell["success_rate"])) < 1e-6

            for k in num_cols:
                assert k in jcell, f"Missing summary key {k!r} in cell ({cfg}, {reg})"
                finite_vals = [v for v in (_parse_metric_float(x[k]) for x in rows) if v is not None]
                if not finite_vals:
                    assert jcell[k]["mean"] is None and jcell[k]["std"] is None
                    assert ccell[f"{k}_mean_std"] == "N/A"
                    continue
                vals = np.array(finite_vals, dtype=np.float64)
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
            deg_merge = (
                (float(np.mean([float(x["steps_to_full_merge"]) for x in rows])) - ideal_means[cfg]["steps_to_full_merge"])
                / ideal_means[cfg]["steps_to_full_merge"]
                * 100.0
            )
            assert abs(deg_dist - jcell["degradation_rate_max_dist_pct"]["mean"]) < 1e-9
            assert abs(deg_steps - jcell["degradation_rate_steps95_pct"]["mean"]) < 1e-9
            assert abs(deg_merge - jcell["degradation_rate_full_merge_pct"]["mean"]) < 1e-9
            assert abs(round(deg_merge, 2) - float(ccell["degradation_rate_full_merge_pct"])) < 1e-6

            pd = []
            ps = []
            pm = []
            for x in rows:
                id_d, id_s, id_m = ideal_by_seed[(cfg, int(x["seed_idx"]))]
                pd.append((float(x["max_travel_dist"]) - id_d) / id_d * 100.0)
                ps.append((float(x["steps_to_95_coverage"]) - id_s) / id_s * 100.0)
                pm.append((float(x["steps_to_full_merge"]) - id_m) / id_m * 100.0)
            assert abs(float(np.std(pd, ddof=1)) - jcell["degradation_rate_max_dist_pct"]["std"]) < 1e-9
            assert abs(float(np.std(ps, ddof=1)) - jcell["degradation_rate_steps95_pct"]["std"]) < 1e-9
            assert abs(float(np.std(pm, ddof=1)) - jcell["degradation_rate_full_merge_pct"]["std"]) < 1e-9
            assert abs(round(float(np.std(pm, ddof=1)), 2) - float(ccell["degradation_rate_full_merge_std"])) < 1e-6

    # RL training log sanity (1700 Stage A+B episodes)
    with open(rl_log_path, "r", encoding="utf-8") as f:
        rl_rows = list(csv.DictReader(f))
    assert len(rl_rows) >= 1700
    stage_a = [r for r in rl_rows if r["stage"] == "stage_a"]
    stage_b = [r for r in rl_rows if r["stage"] == "stage_b"]
    assert len(stage_a) > 0 and len(stage_b) > 0
    wall_a = [float(r["elapsed_wall_s"]) for r in stage_a]
    assert all(wall_a[i] <= wall_a[i + 1] for i in range(len(wall_a) - 1))

    # Fig4 showcase-vs-CSV parity (< 1e-6) and IR2 vs Ours distinctness when IR2 is present
    npz_data = np.load(npz_path)
    assert "ours_ground_truth" in npz_data and "ours_explored_union" in npz_data
    with open(sc_path, "r", encoding="utf-8") as f:
        sc = json.load(f)
    assert "Ours" in sc["configs"]
    if "IR2" in sc["configs"] and "ir2_ground_truth" in npz_data:
        assert np.array_equal(npz_data["ir2_ground_truth"], npz_data["ours_ground_truth"])
        assert not np.array_equal(npz_data["ir2_explored_union"], npz_data["ours_explored_union"])
        assert sc["configs"]["IR2"]["trajectories"] != sc["configs"]["Ours"]["trajectories"]

    with open(heldout_path, "r", encoding="utf-8") as f:
        ho_rows = list(csv.DictReader(f))
    assert len(ho_rows) == 32
    assert all(r["strategy"] == "H0_Original" and r["cohort_tag"] == "stage5_heldout_fresh" for r in ho_rows)

    ep_by_key = {(r["config"], r["regime"], int(r["seed_idx"])): r for r in ep_rows}
    sc_reg = str(sc["regime"])
    sc_seed_idx = int(sc["seed_idx"])
    showcase_num_keys = (
        "steps",
        "explored_rate",
        "team_union_explored_rate",
        "host_explored_rate",
        "mean_ind_explored_rate",
        "min_ind_explored_rate",
        "decentralized_done",
        "host_99_success",
        "premature_closure",
        "steps_to_host_closure",
        "recall_propagation_steps",
        "all_merged_success_rate",
        "mission_compliance_rate",
        "scout_heavy_only_violations",
        "max_travel_dist",
        "total_travel_dist",
        "mean_travel_dist",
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
        "reconnect_events",
        "rdv_switch_events",
        "closure_rdv_events",
        "event_a_triggers",
        "event_b_triggers",
    )
    for sc_cfg, sc_entry in sc["configs"].items():
        ep_row = ep_by_key[(sc_cfg, sc_reg, sc_seed_idx)]
        m_sc = sc_entry["metrics"]
        assert m_sc["map_name"] == ep_row["map_name"]
        assert m_sc["mission_directive"] == ep_row["mission_directive"]
        assert bool(m_sc["success"]) == (str(ep_row["success"]).lower() == "true")
        for mk in showcase_num_keys:
            v_sc = _parse_metric_float(m_sc.get(mk))
            v_ep = _parse_metric_float(ep_row.get(mk))
            if v_sc is None and v_ep is None:
                continue
            assert v_sc is not None and v_ep is not None
            assert abs(v_sc - v_ep) < 1e-6, (
                f"Showcase vs CSV mismatch for ({sc_cfg}, {sc_reg}, seed_idx={sc_seed_idx}) "
                f"metric {mk}: showcase={m_sc[mk]} vs csv={ep_row[mk]}"
            )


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
    node_in = torch.randn(1, n_nodes, NODE_INPUT_DIM)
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


# ---------------------------------------------------------------------------
# Gate 2 Post-Fix Regression Probes: Eval Invariants, RDV Gating, lambda_dev
# ---------------------------------------------------------------------------


def test_probe5_eval_episodes_llm_accounting_and_rdv_gating_invariants():
    """Verify results_v3/eval_episodes.csv LLM accounting, zero wait, and RDV gating invariants."""
    from train_and_eval.eval_comm_stress import ALL_CONFIGS, ALL_REGIMES, _parse_metric_float

    ep_path = os.path.join(PROJECT_ROOT, "results_v3", "eval_episodes.csv")
    if not os.path.exists(ep_path):
        pytest.skip("results_v3/eval_episodes.csv not generated yet")
    with open(ep_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 120 and len(rows) % 120 == 0

    by_cell = defaultdict(list)
    for r in rows:
        lc = int(r["llm_calls"])
        l_ok = int(r["llm_success_calls"])
        l_fb = int(r["llm_fallback_calls"])
        assert lc == l_ok + l_fb
        assert float(r["blocking_wait_ratio"]) == 0.0
        by_cell[(r["config"], r["regime"])].append(r)

    present_cfgs = tuple(c for c in ALL_CONFIGS if any(k[0] == c for k in by_cell))
    assert "Ours" in present_cfgs
    assert len(by_cell) == len(present_cfgs) * len(ALL_REGIMES)

    # Near-zero fallbacks in Ours (< 0.5% across full N=30 local vLLM run)
    ours_calls = sum(int(x["llm_calls"]) for reg in ALL_REGIMES for x in by_cell[("Ours", reg)])
    ours_fb = sum(int(x["llm_fallback_calls"]) for reg in ALL_REGIMES for x in by_cell[("Ours", reg)])
    assert ours_calls > 0 and (ours_fb / float(ours_calls)) < 0.005

    # Conditional ablation isolation invariants whenever ablation configs are present
    if "Fixed-30 LLM" in present_cfgs:
        for reg in ALL_REGIMES:
            assert sum(int(x["event_a_triggers"]) for x in by_cell[("Fixed-30 LLM", reg)]) == 0
            assert sum(int(x["event_b_triggers"]) for x in by_cell[("Fixed-30 LLM", reg)]) == 0
    if "w/o MI (Event A)" in present_cfgs:
        for reg in ALL_REGIMES:
            assert sum(int(x["event_a_triggers"]) for x in by_cell[("w/o MI (Event A)", reg)]) == 0
    if "w/o Reflection (m)" in present_cfgs:
        for reg in ALL_REGIMES:
            assert sum(int(x["event_b_triggers"]) for x in by_cell[("w/o Reflection (m)", reg)]) == 0

    for cfg in ("IR2 (Native)", "IR2", "Passive-Sync"):
        if cfg not in present_cfgs:
            continue
        for reg in ALL_REGIMES:
            assert sum(int(x["rdv_switch_events"]) for x in by_cell[(cfg, reg)]) == 0
            assert sum(int(x["closure_rdv_events"]) for x in by_cell[(cfg, reg)]) == 0
    if "IR2 (Native)" in present_cfgs:
        for reg in ALL_REGIMES:
            for r in by_cell[("IR2 (Native)", reg)]:
                assert (_parse_metric_float(r["decentralized_done"]) or 0.0) < 0.5
                assert (_parse_metric_float(r["host_99_success"]) or 0.0) < 0.5
                assert (_parse_metric_float(r["premature_closure"]) or 0.0) < 0.5
            assert sum(int(x["recall_propagation_steps"]) for x in by_cell[("IR2 (Native)", reg)]) == 0
    for cfg in present_cfgs:
        assert sum(int(x["rdv_switch_events"]) for x in by_cell[(cfg, "ideal")]) == 0
        assert sum(int(x["closure_rdv_events"]) for x in by_cell[(cfg, "ideal")]) == 0

    # Ours constrained regimes must exhibit real RDV/CLOSURE + Event A + Event B triggers
    for reg in ("range_25m", "range_12m_drop50", "range_8m_blackout30"):
        total_rdv = sum(int(x["rdv_switch_events"]) + int(x["closure_rdv_events"]) for x in by_cell[("Ours", reg)])
        assert total_rdv > 0
        assert sum(int(x["event_a_triggers"]) for x in by_cell[("Ours", reg)]) > 0
        assert sum(int(x["event_b_triggers"]) for x in by_cell[("Ours", reg)]) > 0


def test_probe6_fs_env_rdv_stability_ideal_exclusion_and_exits():
    """Verify zero mode overrides, ideal exclusion, RDV exits, and CLOSURE_RDV multi-peer continuity."""
    from planner.mock_slow_planner import SlowPlan

    hybrid_maps = sorted(glob.glob(os.path.join(PROJECT_ROOT, "DungeonMaps", "test", "hybrid", "*.png")))
    assert hybrid_maps
    map_path = hybrid_maps[0]

    # (a) Zero Python cooldown/surplus mode override + Hub frontier_count == 0 stability + max 15-step RDV exit
    cfg_25 = FSConfig.for_regime("range_25m")
    env = FastSlowEnv(
        map_path=map_path,
        n_agent=3,
        regime="range_25m",
        fs_config=cfg_25,
        seed=101,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    for k in (1, 2):
        env.robot_positions[k] = np.array(
            [
                min(env.map_w - 20.0, env.robot_positions[0][0] + 220.0),
                min(env.map_h - 20.0, env.robot_positions[0][1] + 220.0),
            ],
            dtype=np.float64,
        )
    env.prepare_step_observations()
    tm0 = env.topo_managers[0]
    hub_cid = sorted(tm0.communities.keys())[0]
    tm0.communities[hub_cid].frontier_count = 0
    # Zero unsynced_cells and recent last_rdv_step (< 50 steps) must NOT suppress planner's RENDEZVOUS mode
    env.unsynced_cells[0] = 0
    env.last_rdv_step[0] = -5
    env.teammate_intent_beliefs[0][1] = {
        "robot_id": 1,
        "matched_cid": hub_cid,
        "unsynced_gain_lvl": 0,
        "target_coord": tuple(tm0.communities[hub_cid].centroid),
    }

    env.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[hub_cid],
            rendezvous_hub=hub_cid,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="probe_rdv_no_override",
            macro_path=[tuple(tm0.communities[hub_cid].centroid)],
            created_step=0,
        ),
        step=0,
    )
    assert env.current_plans[0].mode == "RENDEZVOUS"
    assert env.i_rdv[0] == 1.0

    for st in range(1, 15):
        env.step_count = st
        tm0.communities[hub_cid].frontier_count = 0
        env._update_communities_and_slow_plans()
        assert env.current_plans[0].mode == "RENDEZVOUS"

    env.step_count = 15
    env._update_communities_and_slow_plans()
    assert env.current_plans[0].mode == "EXPLORE"
    assert env.i_rdv[0] == 0.0
    assert any(e.get("event") == "exit_rdv_to_explore" and e.get("reason") == "max_rdv_steps" for e in env.events_log)

    # (b) ideal regime exclusion
    cfg_id = FSConfig.for_regime("ideal")
    env_id = FastSlowEnv(
        map_path=map_path,
        n_agent=3,
        regime="ideal",
        fs_config=cfg_id,
        seed=101,
        enable_lipschitz_portal=False,
    )
    env_id.prepare_step_observations()
    hub_id = sorted(env_id.topo_managers[0].communities.keys())[0]
    env_id.unsynced_cells[0] = int(env_id.map_area * 0.05)
    env_id.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[hub_id],
            rendezvous_hub=hub_id,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=True,
            reason_summary="probe_ideal",
            macro_path=[(50.0, 50.0)],
        ),
        step=0,
    )
    assert env_id.current_plans[0].mode == "EXPLORE"
    assert env_id.current_plans[0].rendezvous_hub is None
    assert not env_id.awaiting_first_comm_switch[0]

    # (c) HIGH_BW sync completion exit from RENDEZVOUS -> EXPLORE
    env_sync = FastSlowEnv(
        map_path=map_path,
        n_agent=3,
        regime="range_25m",
        fs_config=cfg_25,
        seed=101,
        enable_lipschitz_portal=False,
    )
    for k in (1, 2):
        env_sync.robot_positions[k] = np.array(
            [
                min(env_sync.map_w - 20.0, env_sync.robot_positions[0][0] + 220.0),
                min(env_sync.map_h - 20.0, env_sync.robot_positions[0][1] + 220.0),
            ],
            dtype=np.float64,
        )
    env_sync.prepare_step_observations()
    hub_s = sorted(env_sync.topo_managers[0].communities.keys())[0]
    env_sync.unsynced_cells[0] = int(env_sync.map_area * 0.05)
    env_sync.teammate_intent_beliefs[0][1] = {
        "robot_id": 1,
        "matched_cid": hub_s,
        "unsynced_gain_lvl": 5,
        "target_coord": tuple(env_sync.topo_managers[0].communities[hub_s].centroid),
    }
    env_sync.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[hub_s],
            rendezvous_hub=hub_s,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="probe_sync",
            macro_path=[tuple(env_sync.topo_managers[0].communities[hub_s].centroid)],
        ),
        step=1,
    )
    assert env_sync.current_plans[0].mode == "RENDEZVOUS"
    env_sync.step_count = 2
    env_sync.robot_positions[1] = env_sync.robot_positions[0].copy() + np.array([10.0, 0.0])
    env_sync.prepare_step_observations()
    assert env_sync.current_plans[0].mode == "EXPLORE"
    assert any(
        e.get("event") == "exit_rdv_to_explore" and e.get("reason") == "highbw_sync_complete"
        for e in env_sync.events_log
    )

    # (d) CLOSURE_RDV multi-peer closure continuity + 20-step missed_rdv_timeout Event B + hub rotation
    gt_open = np.full((360, 360), 255, dtype=np.int32)
    gt_open[0:2, :] = 1
    gt_open[-2:, :] = 1
    gt_open[:, 0:2] = 1
    gt_open[:, -2:] = 1
    # 4 quadrants with wide 60px doorways so TopoCommunityManager yields distinct NW/NE/SE/SW hubs
    gt_open[178:182, :140] = 1
    gt_open[178:182, 220:] = 1
    gt_open[:140, 178:182] = 1
    gt_open[220:, 178:182] = 1
    rm_cls = ReflectionManager(memory_maxlen=5, window_size=10)
    env_cls = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt_open,
        start_position=(50, 50),
        regime="range_25m",
        fs_config=cfg_25,
        seed=77,
        reflection_manager=rm_cls,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    # Robot 0 already cleared all its belief (no frontiers) across all 4 quadrants except peers 1, 2, 3
    env_cls.robot_beliefs[0] = gt_open.astype(np.uint8)
    env_cls.self_only_beliefs[0] = gt_open.astype(np.uint8)
    env_cls.frontiers[0] = np.zeros((0, 2), dtype=np.int32)
    for vp in ((50, 50), (280, 50), (300, 300), (50, 310)):
        env_cls.graph_generators[0].update_decentralized_graph(
            own_pos=np.array(vp, dtype=np.int64),
            robot_belief=env_cls.robot_beliefs[0],
            frontiers=env_cls.frontiers[0],
            known_teammate_positions=[],
            step=0,
        )
    env_cls.robot_positions[0] = np.array([50, 50], dtype=np.int64)
    env_cls.robot_positions[1] = np.array([280, 50], dtype=np.int64)
    env_cls.robot_positions[2] = np.array([300, 300], dtype=np.int64)
    env_cls.robot_positions[3] = np.array([50, 310], dtype=np.int64)
    env_cls.prepare_step_observations()

    cids_cls = sorted(env_cls.topo_managers[0].communities.keys())
    assert len(cids_cls) >= 3
    cid_p1 = min(cids_cls, key=lambda c: math.hypot(env_cls.topo_managers[0].communities[c].centroid[0] - 280, env_cls.topo_managers[0].communities[c].centroid[1] - 50))
    cid_p2 = min(cids_cls, key=lambda c: math.hypot(env_cls.topo_managers[0].communities[c].centroid[0] - 300, env_cls.topo_managers[0].communities[c].centroid[1] - 300))
    cid_p3 = min(cids_cls, key=lambda c: math.hypot(env_cls.topo_managers[0].communities[c].centroid[0] - 50, env_cls.topo_managers[0].communities[c].centroid[1] - 310))
    assert len({cid_p1, cid_p2, cid_p3}) >= 2
    env_cls.teammate_intent_beliefs[0][1] = {"robot_id": 1, "matched_cid": cid_p1, "unsynced_gain_lvl": 6, "known_free_lvl": 15, "target_coord": (280.0, 50.0), "last_comm_step": 0}
    env_cls.teammate_intent_beliefs[0][2] = {"robot_id": 2, "matched_cid": cid_p2, "unsynced_gain_lvl": 7, "known_free_lvl": 18, "target_coord": (300.0, 300.0), "last_comm_step": 0}
    env_cls.teammate_intent_beliefs[0][3] = {"robot_id": 3, "matched_cid": cid_p3, "unsynced_gain_lvl": 8, "known_free_lvl": 19, "target_coord": (50.0, 310.0), "last_comm_step": 0}
    for k in (1, 2, 3):
        env_cls.pair_unsynced[0, k] = True

    env_cls.adopt_plan(
        0,
        SlowPlan(
            mode="CLOSURE_RDV",
            target_sequence=[cid_p1],
            rendezvous_hub=cid_p1,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="closure_multi_peer",
            macro_path=[tuple(env_cls.topo_managers[0].communities[cid_p1].centroid)],
            created_step=1,
            fast_behavior="THOROUGH_CLOSURE",
        ),
        step=1,
    )
    assert env_cls.current_plans[0].mode == "CLOSURE_RDV"
    assert env_cls.i_rdv[0] == 1.0

    # Meet ONLY teammate 1 in HIGH_BW while teammates 2 & 3 stay far away and un-synced:
    # Robot 0 MUST NOT exit CLOSURE_RDV to EXPLORE!
    env_cls.step_count = 2
    env_cls.robot_positions[1] = np.array([55, 50], dtype=np.int64)
    obs_after_1 = env_cls.prepare_step_observations()
    assert len(env_cls.frontiers[0]) == 0
    assert env_cls.current_plans[0].mode == "CLOSURE_RDV"
    assert env_cls.i_rdv[0] == 1.0
    assert env_cls.current_plans[0].rendezvous_hub != cid_p1
    assert float(obs_after_1[0]["node_features_raw"][:, 6].max()) > 0.0
    assert np.all(obs_after_1[0]["node_features_raw"][:, 7] == 1.0)

    # Move robot 1 away and advance 20 steps without any sync -> triggers missed_rdv_timeout Event B + hub rotation!
    hub_before_rot = env_cls.current_plans[0].rendezvous_hub
    env_cls.robot_positions[1] = np.array([280, 50], dtype=np.int64)
    for st in range(3, 24):
        env_cls.step_count = st
        env_cls.prepare_step_observations()
        assert env_cls.current_plans[0].mode == "CLOSURE_RDV"

    assert any(
        ev.get("event") == "closure_rdv_hub_rotated" for ev in env_cls.events_log
    ), "Expected CLOSURE_RDV hub rotation after 20-step no-sync timeout"
    assert any("MissRDV" in m for m in rm_cls.get_memories(0)), f"Expected missed_rdv_timeout memory, got {rm_cls.get_memories(0)}"
    assert env_cls.current_plans[0].rendezvous_hub != hub_before_rot

    # Once all peers sync together (within HIGH_BW <= 100 px) with 0 frontiers, CLOSURE_RDV completes!
    env_cls.step_count = 25
    env_cls.robot_positions[1] = np.array([55, 50], dtype=np.int64)
    env_cls.robot_positions[2] = np.array([50, 55], dtype=np.int64)
    env_cls.robot_positions[3] = np.array([55, 55], dtype=np.int64)
    for k in (0, 1, 2, 3):
        env_cls.unsynced_cells[k] = 0
    for k in (1, 2, 3):
        env_cls.robot_beliefs[k][2:358, 2:358] = 255
        env_cls.teammate_intent_beliefs[0][k]["unsynced_gain_lvl"] = 0
    env_cls.prepare_step_observations()
    assert env_cls.current_plans[0].mode == "EXPLORE"

    # (e) Staying with already-synced peer 1 (len(comp_0) > 1) MUST NOT suppress 20-step missed_rdv_timeout!
    rm_stay = ReflectionManager(memory_maxlen=5, window_size=10)
    env_stay = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt_open,
        start_position=(50, 50),
        regime="range_25m",
        fs_config=cfg_25,
        seed=78,
        reflection_manager=rm_stay,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env_stay.robot_beliefs[0] = gt_open.astype(np.uint8)
    env_stay.self_only_beliefs[0] = gt_open.astype(np.uint8)
    env_stay.frontiers[0] = np.zeros((0, 2), dtype=np.int32)
    for vp in ((50, 50), (280, 50), (300, 300), (50, 310)):
        env_stay.graph_generators[0].update_decentralized_graph(
            own_pos=np.array(vp, dtype=np.int64),
            robot_belief=env_stay.robot_beliefs[0],
            frontiers=env_stay.frontiers[0],
            known_teammate_positions=[],
            step=0,
        )
    env_stay.robot_positions[0] = np.array([50, 50], dtype=np.int64)
    env_stay.robot_positions[1] = np.array([280, 50], dtype=np.int64)
    env_stay.robot_positions[2] = np.array([300, 300], dtype=np.int64)
    env_stay.robot_positions[3] = np.array([50, 310], dtype=np.int64)
    env_stay.prepare_step_observations()

    cids_stay = sorted(env_stay.topo_managers[0].communities.keys())
    cid_s1 = min(cids_stay, key=lambda c: math.hypot(env_stay.topo_managers[0].communities[c].centroid[0] - 280, env_stay.topo_managers[0].communities[c].centroid[1] - 50))
    cid_s2 = min(cids_stay, key=lambda c: math.hypot(env_stay.topo_managers[0].communities[c].centroid[0] - 300, env_stay.topo_managers[0].communities[c].centroid[1] - 300))
    cid_s3 = min(cids_stay, key=lambda c: math.hypot(env_stay.topo_managers[0].communities[c].centroid[0] - 50, env_stay.topo_managers[0].communities[c].centroid[1] - 310))
    env_stay.teammate_intent_beliefs[0][1] = {"robot_id": 1, "matched_cid": cid_s1, "unsynced_gain_lvl": 6, "known_free_lvl": 15, "target_coord": (280.0, 50.0), "last_comm_step": 0}
    env_stay.teammate_intent_beliefs[0][2] = {"robot_id": 2, "matched_cid": cid_s2, "unsynced_gain_lvl": 7, "known_free_lvl": 18, "target_coord": (300.0, 300.0), "last_comm_step": 0}
    env_stay.teammate_intent_beliefs[0][3] = {"robot_id": 3, "matched_cid": cid_s3, "unsynced_gain_lvl": 8, "known_free_lvl": 19, "target_coord": (50.0, 310.0), "last_comm_step": 0}
    for k in (1, 2, 3):
        env_stay.pair_unsynced[0, k] = True
    env_stay.adopt_plan(
        0,
        SlowPlan(
            mode="CLOSURE_RDV",
            target_sequence=[cid_s1],
            rendezvous_hub=cid_s1,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="closure_stay_peer1",
            macro_path=[tuple(env_stay.topo_managers[0].communities[cid_s1].centroid)],
            created_step=1,
            fast_behavior="THOROUGH_CLOSURE",
        ),
        step=1,
    )
    # Peer 1 arrives and syncs with robot 0 at step 2, then STAYS within HIGH_BW (len(comp_0) > 1) for 20+ steps!
    env_stay.step_count = 2
    env_stay.robot_positions[1] = np.array([55, 50], dtype=np.int64)
    env_stay.prepare_step_observations()
    assert env_stay.current_plans[0].mode == "CLOSURE_RDV"
    hub_stay_before = env_stay.current_plans[0].rendezvous_hub
    for st in range(3, 24):
        env_stay.step_count = st
        # Keep peer 1 inside HIGH_BW with robot 0 while peers 2 and 3 remain far away
        env_stay.prepare_step_observations()
        assert env_stay.last_comm_result.link_states[0][1] == "HIGH_BW"
        assert env_stay.current_plans[0].mode == "CLOSURE_RDV"
    assert any(
        ev.get("event") == "closure_rdv_hub_rotated" for ev in env_stay.events_log
    ), "Expected CLOSURE_RDV hub rotation even while already-synced peer 1 remains in HIGH_BW"
    assert any("MissRDV" in m for m in rm_stay.get_memories(0)), (
        f"Expected missed_rdv_timeout memory while peer 1 stayed in HIGH_BW, got {rm_stay.get_memories(0)}"
    )
    assert env_stay.current_plans[0].rendezvous_hub != hub_stay_before

    # (f) Partial HIGH_BW merge during CLOSURE_RDV revealing unseen frontiers -> exit to EXPLORE with merge_revealed_frontiers
    env_rev = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt_open,
        start_position=(50, 50),
        regime="range_25m",
        fs_config=cfg_25,
        seed=79,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    # Robot 0 knows ONLY NW quadrant (all 255/1 within NW, 127 elsewhere -> 0 local frontiers)
    env_rev.robot_beliefs[0][:] = 127
    env_rev.robot_beliefs[0][0:178, 0:178] = gt_open[0:178, 0:178].astype(np.uint8)
    env_rev.robot_beliefs[0][178, :] = 1
    env_rev.robot_beliefs[0][:, 178] = 1
    env_rev.self_only_beliefs[0] = env_rev.robot_beliefs[0].copy()
    from env.topo_community import _extract_frontiers
    env_rev.frontiers[0] = _extract_frontiers(env_rev.robot_beliefs[0])
    assert len(env_rev.frontiers[0]) == 0
    # Robot 1 explored a slice in NE quadrant bordering unknown SE space -> merging introduces new frontiers!
    env_rev.robot_beliefs[1][:] = 127
    env_rev.robot_beliefs[1][2:140, 185:320] = 255
    env_rev.robot_positions[0] = np.array([50, 50], dtype=np.int64)
    env_rev.robot_positions[1] = np.array([280, 50], dtype=np.int64)
    env_rev.robot_positions[2] = np.array([300, 300], dtype=np.int64)
    env_rev.robot_positions[3] = np.array([50, 310], dtype=np.int64)
    env_rev.prepare_step_observations()
    cids_rev = sorted(env_rev.topo_managers[0].communities.keys())
    for k in (1, 2, 3):
        env_rev.pair_unsynced[0, k] = True
    env_rev.adopt_plan(
        0,
        SlowPlan(
            mode="CLOSURE_RDV",
            target_sequence=[cids_rev[0]],
            rendezvous_hub=cids_rev[0],
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="closure_merge_frontiers",
            macro_path=[tuple(env_rev.topo_managers[0].communities[cids_rev[0]].centroid)],
            created_step=1,
            fast_behavior="THOROUGH_CLOSURE",
        ),
        step=1,
    )
    assert env_rev.current_plans[0].mode == "CLOSURE_RDV"
    # Partial merge with ONLY peer 1 while peers 2 & 3 remain un-synced!
    env_rev.step_count = 2
    env_rev.robot_positions[1] = np.array([55, 50], dtype=np.int64)
    env_rev.prepare_step_observations()
    assert len(env_rev.frontiers[0]) > 0
    assert env_rev.current_plans[0].mode == "EXPLORE"
    assert env_rev.i_rdv[0] == 0.0
    assert any(
        e.get("event") == "exit_rdv_to_explore" and e.get("reason") == "merge_revealed_frontiers" and e.get("robot_id") == 0
        for e in env_rev.events_log
    )


def test_probe7_reward_shaper_lambda_dev_scaling():
    """Verify RewardShaper.compute_step_reward honors lambda_dev = 0.25 < 1.0."""
    from config.fs_config import RewardConfig
    from graph import Graph

    g = Graph()
    for u in ((10, 10), (30, 10), (10, 30)):
        g.add_node(u)
    g.add_edge((10, 10), (30, 10), 20.0)
    g.add_edge((30, 10), (10, 10), 20.0)
    g.add_edge((10, 10), (10, 30), 20.0)
    g.add_edge((10, 30), (10, 10), 20.0)
    coords = np.array([[10, 10], [30, 10], [10, 30]], dtype=np.float64)

    sh0 = RewardShaper(RewardConfig(lambda_dev=0.0))
    sh25 = RewardShaper(RewardConfig(lambda_dev=0.25))
    sh10 = RewardShaper(RewardConfig(lambda_dev=1.0))

    r0, _ = sh0.compute_step_reward((10, 10), (10, 30), 20.0, 100, 2, g, coords, mode="RENDEZVOUS", rendezvous_pos=(30, 10))
    r25, info25 = sh25.compute_step_reward((10, 10), (10, 30), 20.0, 100, 2, g, coords, mode="RENDEZVOUS", rendezvous_pos=(30, 10))
    r10, info10 = sh10.compute_step_reward((10, 10), (10, 30), 20.0, 100, 2, g, coords, mode="RENDEZVOUS", rendezvous_pos=(30, 10))

    assert info25["r_dev"] < -0.1
    assert abs((r25 - r0) - 0.25 * info25["r_dev"]) < 1e-9
    assert abs((r10 - r0) - 1.00 * info10["r_dev"]) < 1e-9


def test_probe8_collect_experience_terminal_rollout():
    """Verify terminal collect_experience=True rollout builds 19-slot replay buffer cleanly."""
    from config.fs_config import CO_FEATURE_DIM, MAX_TEAMMATES

    gt = np.full((180, 180), 255, dtype=np.int32)
    gt[0:2, :] = 1
    gt[-2:, :] = 1
    gt[:, 0:2] = 1
    gt[:, -2:] = 1

    cfg = FSConfig.for_regime("range_25m")
    env = FastSlowEnv(
        n_agent=3,
        ground_truth_array=gt,
        start_position=(90, 90),
        regime="range_25m",
        fs_config=cfg,
        max_steps=8,
        seed=42,
        done_explored_thresh=0.70,
        enable_lipschitz_portal=False,
    )
    net = AttentionPolicyNet()
    out = env.run_episode(policy_net=net, greedy=True, device="cpu", collect_experience=True)

    assert env.done is True
    assert env.step_count >= 1
    assert len(env.comm_channel.step_bits_log) == env.step_count

    buf = out["buffer"]
    assert isinstance(buf, list) and len(buf) == 19
    expected_n = env.step_count * env.n_agent
    assert all(len(slot) == expected_n for slot in buf)

    for idx in range(expected_n):
        assert buf[6][idx].shape == (MAX_TEAMMATES, CO_FEATURE_DIM)
        assert buf[6][idx].dtype == torch.float32
        assert buf[17][idx].shape == (MAX_TEAMMATES, CO_FEATURE_DIM)
        assert buf[17][idx].dtype == torch.float32
        assert buf[7][idx].shape == (1, MAX_TEAMMATES)
        assert buf[7][idx].dtype == torch.float32
        assert buf[18][idx].shape == (1, MAX_TEAMMATES)
        assert buf[18][idx].dtype == torch.float32


def test_probe9_procthor_benchmark_physics_and_ablation_wiring():
    """Verify 8-group ProcTHOR scenarios, dual-pass IR2 parity, decentralized recall, and ablation wiring."""
    import asyncio
    import inspect
    from config.fs_config import get_comm_config, get_default_team_roles
    from env.comm_channel import CommChannel
    from maps.dungeon_generator import FREE_VAL, START_VAL, WALL_VAL
    from maps.procthor_adapter import HAZARD_DEBRIS_SLOW, HAZARD_HEAVY_ONLY, ROOM_TYPE_IDS, ProcTHORBuilding
    from planner.llm_slow_planner import _SYSTEM_PROMPT
    from train_and_eval.eval_comm_stress import (
        ALL_CONFIGS,
        DEFAULT_OUTPUT_DIR,
        EPISODE_CSV_FIELDS,
        LLMSlowPlannerEnvAdapter,
        ReflectionManagerEnvAdapter,
        SUMMARY_METRIC_KEYS,
        _RangeLinkShim,
        build_eval_scenarios,
        run_ir2_episode,
    )

    assert ALL_CONFIGS == (
        "IR2 (Native)",
        "IR2",
        "Heuristic-FS",
        "Fixed-30 LLM",
        "Passive-Sync",
        "w/o MI (Event A)",
        "w/o Reflection (m)",
        "Ours",
    )
    for req_col in (
        "decentralized_done",
        "host_explored_rate",
        "host_99_success",
        "premature_closure",
        "steps_to_host_closure",
        "recall_propagation_steps",
    ):
        assert req_col in EPISODE_CSV_FIELDS, f"Missing {req_col} from EPISODE_CSV_FIELDS"
        assert req_col in SUMMARY_METRIC_KEYS, f"Missing {req_col} from SUMMARY_METRIC_KEYS"
    assert os.path.basename(os.path.normpath(DEFAULT_OUTPUT_DIR)) == "results_v3"
    ir2_sig = inspect.signature(run_ir2_episode)
    assert ir2_sig.parameters["ir2_stop_mode"].default == "recall"
    assert abs(float(ir2_sig.parameters["done_explored_thresh"].default) - 0.99) < 1e-9

    # 1. Held-out ProcTHOR scenario suite balance (N=6 & N=30 uniqueness)
    scenarios = build_eval_scenarios(n_seeds=6, base_seed=4200)
    assert len(scenarios) == 6
    assert {s["building"].split for s in scenarios} == {"val", "test"}
    assert sum(1 for s in scenarios if s["map_h"] <= 550) == 3
    assert sum(1 for s in scenarios if s["map_h"] > 550) == 3
    dir_counts = defaultdict(int)
    for sc in scenarios:
        b = sc["building"]
        assert b.num_rooms >= 6
        assert sc["max_steps"] == (260 if b.map_h <= 550 else 360)
        assert sc["n_agent"] in (4, 5)
        assert tuple(sc["team_roles"]) == get_default_team_roles(sc["n_agent"])
        dir_counts[sc["mission_directive"]] += 1
    assert dict(dir_counts) == {"A": 2, "B": 2, "C": 2}

    scenarios_30 = build_eval_scenarios(n_seeds=30, base_seed=4200)
    assert len(scenarios_30) == 30
    assert len({(s["building"].split, s["building"].house_id) for s in scenarios_30}) == 30
    assert sum(1 for s in scenarios_30 if s["map_h"] <= 550) == 15
    assert sum(1 for s in scenarios_30 if s["map_h"] > 550) == 15

    # 2. LLMSlowPlanner ablation & Passive-Sync mode gating without breaking Task 4 defaults
    pl_default = LLMSlowPlanner()
    assert pl_default.use_forecast_mode_mod is True
    assert pl_default.allow_closure_rdv is True

    pl_abl = LLMSlowPlanner(use_forecast_mode_mod=False)
    pl_pas = LLMSlowPlanner(allow_rendezvous=False, allow_closure_rdv=False)
    try:
        cg = CommunityGraph(
            nodes={
                0: CommunityNode(0, np.array([50.0, 50.0]), [(50, 50)], 100.0, 4, 4.0, 0.2, False, 0, "CORRIDOR", 2, 0.1, False, False, 2, 20.0),
                1: CommunityNode(1, np.array([150.0, 50.0]), [(150, 50)], 100.0, 6, 6.0, 0.0, False, 0, "BEDROOM", 1, 0.2, False, False, 0, 20.0),
            },
            adj={0: {1: 100.0}, 1: {0: 100.0}},
            node_to_cid={(50, 50): 0, (150, 50): 1},
        )
        msgs_abl = pl_abl.build_messages(
            {
                "robot_id": 0,
                "curr_cid": 0,
                "own_pos": (50.0, 50.0),
                "role": "HEAVY",
                "clearance": "heavy",
                "teammate_speed_bias": {1: 0.72},
                "divergence_log": ["ToM mismatch C1"],
                "step": 10,
            },
            cg,
            [{"rid": 1, "role": "SCOUT", "mode": "EXPLORE", "matched_cid": 1, "unsynced_gain_lvl": 3, "known_free_lvl": 5, "eta_or_stall": 2, "anomaly_flag": 0, "speed_bias": 0.72, "age_steps": 4}],
            ["Stall C0 MI=0.20"],
        )
        joined_abl = "\n".join(m["content"] for m in msgs_abl)
        assert "unseen_branch_forecast" not in joined_abl
        assert "divergence_diagnosis" not in joined_abl
        assert "fast_behavior" not in joined_abl
        assert "guidance_confidence" not in joined_abl
        assert "b0.72" not in joined_abl
        est_abl = pl_abl.estimate_prompt_tokens(msgs_abl)
        assert 700 <= est_abl <= 1200

        # Fake response with non-default forecast/behavior/conf gets stripped/locked when use_forecast_mode_mod=False
        class _FakeRespAbl:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False
            def raise_for_status(self):
                return None
            async def json(self):
                return {
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "unseen_branch_forecast": {"C1": "DEEP_WING"},
                                "predicted_teammate_cleared": [],
                                "divergence_diagnosis": "overlap_risk",
                                "mode": "CLOSURE_RDV",
                                "fast_behavior": "THOROUGH_CLOSURE",
                                "guidance_confidence": 0.35,
                                "target_sequence": [1],
                                "rendezvous_hub": 1,
                                "switch_to_rdv_after_first_comm": False,
                                "reason_summary": "closure",
                            })
                        }
                    }],
                    "usage": {"prompt_tokens": 780, "completion_tokens": 40},
                }

        class _FakeSessAbl:
            def post(self, *a, **kw):
                return _FakeRespAbl()

        async def _fake_get_session():
            return _FakeSessAbl()

        pl_abl._loop_thread._get_session = _fake_get_session  # type: ignore[method-assign]
        res_abl = pl_abl.plan_sync({"robot_id": 0, "curr_cid": 0, "own_pos": (50.0, 50.0), "step": 10}, cg)
        assert res_abl.used_fallback is False
        assert res_abl.plan.mode == "CLOSURE_RDV"
        assert res_abl.fast_behavior == "BALANCED_SWEEP"
        assert res_abl.guidance_confidence == 1.0
        assert res_abl.unseen_branch_forecast == {}
        assert res_abl.divergence_diagnosis == "none"
        assert getattr(res_abl, "zone_priority_cids", []) == []

        rep_pas, _ = pl_pas.validate_and_repair_plan(
            SlowPlanSchema(mode="CLOSURE_RDV", target_sequence=[1], rendezvous_hub=1, reason_summary="no rdv"),
            curr_cid=0,
            own_pos=(50.0, 50.0),
            community_graph=cg,
        )
        assert rep_pas.mode == "EXPLORE" and rep_pas.rendezvous_hub is None
    finally:
        pl_default.close()
        pl_abl.close()
        pl_pas.close()

    # 3. _RangeLinkShim wall/shield/role RF parity & _IR2StressEnv strict closure + hazard physics
    h, w = 240, 240
    occ = np.full((h, w), WALL_VAL, dtype=np.uint8)
    occ[16:224, 16:224] = FREE_VAL
    occ[16:224, 118:124] = WALL_VAL
    occ[105:135, 118:124] = FREE_VAL  # wide doorway connecting west & east halves
    occ[48:73, 48:73] = START_VAL
    room = np.full((h, w), ROOM_TYPE_IDS["LIVING_HALL"], dtype=np.uint8)
    room[occ == WALL_VAL] = ROOM_TYPE_IDS["WALL"]
    rf = np.zeros((h, w), dtype=np.float32)
    rf[occ == WALL_VAL] = 3.0
    hz = np.zeros((h, w), dtype=np.uint8)
    hz[20:100, 175:210] = HAZARD_HEAVY_ONLY
    hz[105:135, 118:124] = HAZARD_DEBRIS_SLOW

    syn_b = ProcTHORBuilding(
        house_id="probe9_syn",
        split="test",
        occupancy=occ,
        room_type_grid=room,
        rf_shield_grid=rf,
        hazard_grid=hz,
        start_position=(60, 60),
        num_rooms=6,
        map_h=h,
        map_w=w,
    )
    cc = CommChannel(regime="range_12m_drop50", n_agents=4, map_shape=(h, w), seed=7)
    shim = _RangeLinkShim(
        comm_channel=cc,
        rf_attenuation_grid=np.where(occ == WALL_VAL, np.maximum(rf, 1.0), rf).astype(np.float32),
        wall_mask=(occ == WALL_VAL),
    )
    # 40 px apart: open hallway is HIGH_BW (<= 48 px), across wall+shield is NOT HIGH_BW
    assert shim.is_within_signal_strength(occ, (60, 120), (100, 120)) is True
    assert shim.is_within_signal_strength(occ, (100, 40), (140, 40)) is False

    ir2_ckpt = os.path.join(PROJECT_ROOT, "model", "stage2", "checkpoint.pth")
    sc_probe9 = {
        "seed_idx": 0,
        "seed": 11,
        "map_pool": "procthor/test",
        "map_name": "probe9_syn",
        "map_path": "procthor://test/probe9_syn",
        "n_agent": 4,
        "max_steps": 8,
        "building": syn_b,
        "team_roles": list(get_default_team_roles(4)),
        "mission_directive": "B",
    }
    with pytest.raises(ValueError):
        run_ir2_episode(
            scenario=sc_probe9,
            regime="range_12m_drop50",
            ir2_checkpoint_path=ir2_ckpt,
            ir2_stop_mode="invalid_mode",
        )

    out_ir2_native = run_ir2_episode(
        scenario=sc_probe9,
        regime="range_12m_drop50",
        ir2_checkpoint_path=ir2_ckpt,
        greedy=True,
        record_history=False,
        done_explored_thresh=0.99,
        ir2_stop_mode="native",
    )
    m_ir2_nat = out_ir2_native["metrics"]
    for req_k in (
        "min_ind_explored_rate",
        "all_merged_success_rate",
        "team_union_explored_rate",
        "host_explored_rate",
        "decentralized_done",
        "host_99_success",
        "premature_closure",
        "steps_to_host_closure",
        "recall_propagation_steps",
        "steps_to_full_merge",
        "mission_compliance_rate",
        "explored_rate",
        "steps_to_95_coverage",
        "steps_to_99_coverage",
        "total_travel_dist",
        "total_comm_mb",
        "high_bw_sync_pair_steps",
        "target_overlap_rate_pct",
        "closure_rdv_events",
        "rdv_switch_events",
        "llm_calls",
    ):
        assert req_k in m_ir2_nat, f"Missing IR2 (Native) metric {req_k}"
    assert m_ir2_nat["mission_compliance_rate"] == 1.0
    assert m_ir2_nat["decentralized_done"] is False
    assert m_ir2_nat["host_99_success"] is False
    assert m_ir2_nat["premature_closure"] is False
    assert m_ir2_nat["recall_propagation_steps"] == 0
    assert m_ir2_nat["steps_to_host_closure"] == 8
    assert m_ir2_nat["success"] == (m_ir2_nat["min_ind_explored_rate"] >= 0.99)
    assert math.isnan(float(m_ir2_nat["target_overlap_rate_pct"]))
    assert m_ir2_nat["closure_rdv_events"] == 0
    assert m_ir2_nat["rdv_switch_events"] == 0
    assert m_ir2_nat["llm_calls"] == 0

    # Pre-closure parity (< 15 steps): recall mode MUST NOT emit narrowband bits or hints before closure
    out_ir2_pre = run_ir2_episode(
        scenario=sc_probe9,
        regime="range_12m_drop50",
        ir2_checkpoint_path=ir2_ckpt,
        greedy=True,
        record_history=False,
        done_explored_thresh=0.99,
        ir2_stop_mode="recall",
    )
    m_ir2_pre = out_ir2_pre["metrics"]
    assert m_ir2_pre["total_bits"] == m_ir2_nat["total_bits"]
    assert m_ir2_pre["narrowband_packet_bits"] == 0
    assert m_ir2_nat["narrowband_packet_bits"] == 0
    assert abs(m_ir2_pre["explored_rate"] - m_ir2_nat["explored_rate"]) < 1e-12
    assert abs(m_ir2_pre["max_travel_dist"] - m_ir2_nat["max_travel_dist"]) < 1e-12

    # 3a. IR2 Same-Recall decentralized closure (heavy host only, 32-bit RECALL(6)/ACK(7), stand-down)
    h_sm, w_sm = 160, 160
    occ_sm = np.full((h_sm, w_sm), WALL_VAL, dtype=np.uint8)
    occ_sm[12:148, 12:148] = FREE_VAL
    occ_sm[72:88, 72:88] = START_VAL
    room_sm = np.full((h_sm, w_sm), ROOM_TYPE_IDS["LIVING_HALL"], dtype=np.uint8)
    room_sm[occ_sm == WALL_VAL] = ROOM_TYPE_IDS["WALL"]
    b_small = ProcTHORBuilding(
        house_id="probe9_recall_sm",
        split="test",
        occupancy=occ_sm,
        room_type_grid=room_sm,
        rf_shield_grid=np.zeros((h_sm, w_sm), dtype=np.float32),
        hazard_grid=np.zeros((h_sm, w_sm), dtype=np.uint8),
        start_position=(80, 80),
        num_rooms=6,
        map_h=h_sm,
        map_w=w_sm,
    )
    sc_recall_sm = {
        "seed_idx": 1,
        "seed": 17,
        "map_pool": "procthor/test",
        "map_name": "probe9_recall_sm",
        "map_path": "procthor://test/probe9_recall_sm",
        "n_agent": 4,
        "max_steps": 32,
        "building": b_small,
        "team_roles": ["SCOUT", "HEAVY", "SCOUT", "RELAY"],  # robot 0 is SCOUT -> must NOT confirm closure!
        "mission_directive": "A",
    }
    out_ir2_recall = run_ir2_episode(
        scenario=sc_recall_sm,
        regime="range_12m_drop50",
        ir2_checkpoint_path=ir2_ckpt,
        greedy=True,
        record_history=True,
        done_explored_thresh=0.99,
        ir2_stop_mode="recall",
    )
    m_rec = out_ir2_recall["metrics"]
    assert m_rec["decentralized_done"] is True
    assert m_rec["host_explored_rate"] >= 0.99
    assert m_rec["host_99_success"] is True
    assert m_rec["premature_closure"] is False
    assert m_rec["success"] is True
    assert 16 <= m_rec["steps_to_host_closure"] < m_rec["steps"] < 32
    assert m_rec["recall_propagation_steps"] == (m_rec["steps"] - m_rec["steps_to_host_closure"]) >= 1
    assert m_rec["closure_rdv_events"] == 0
    assert m_rec["rdv_switch_events"] == 0
    assert m_rec["llm_calls"] == 0
    assert math.isnan(float(m_rec["target_overlap_rate_pct"]))

    # (a) All-SCOUT falsification: light-clearance team must NEVER confirm closure
    out_scout_only = run_ir2_episode(
        scenario={
            **sc_recall_sm,
            "seed_idx": 2,
            "team_roles": ["SCOUT", "SCOUT", "SCOUT", "SCOUT"],
            "max_steps": 22,
        },
        regime="range_12m_drop50",
        ir2_checkpoint_path=ir2_ckpt,
        greedy=True,
        record_history=False,
        done_explored_thresh=0.99,
        ir2_stop_mode="recall",
    )
    m_so = out_scout_only["metrics"]
    assert m_so["decentralized_done"] is False
    assert m_so["host_99_success"] is False
    assert m_so["premature_closure"] is False
    assert m_so["success"] is False
    assert m_so["recall_propagation_steps"] == 0
    assert m_so["steps_to_host_closure"] == 22
    assert m_so["explored_rate"] >= 0.90

    # (b) Multi-step recall propagation (>= 2 steps), peer stand_down (dist == 0), ACK(7), & NB bits
    h_sep, w_sep = 200, 200
    occ_sep = np.full((h_sep, w_sep), WALL_VAL, dtype=np.uint8)
    occ_sep[12:188, 12:188] = FREE_VAL
    occ_sep[12:188, 97:103] = WALL_VAL
    occ_sep[85:115, 97:103] = FREE_VAL
    occ_sep[88:112, 36:60] = START_VAL
    room_sep = np.full((h_sep, w_sep), ROOM_TYPE_IDS["LIVING_HALL"], dtype=np.uint8)
    room_sep[occ_sep == WALL_VAL] = ROOM_TYPE_IDS["WALL"]
    rf_sep = np.zeros((h_sep, w_sep), dtype=np.float32)
    rf_sep[occ_sep == WALL_VAL] = 4.0
    hz_sep = np.zeros((h_sep, w_sep), dtype=np.uint8)
    hz_sep[85:115, 97:103] = HAZARD_HEAVY_ONLY
    b_sep = ProcTHORBuilding(
        house_id="probe9_sep",
        split="test",
        occupancy=occ_sep,
        room_type_grid=room_sep,
        rf_shield_grid=rf_sep,
        hazard_grid=hz_sep,
        start_position=(48, 100),
        num_rooms=6,
        map_h=h_sep,
        map_w=w_sep,
    )
    out_multi = run_ir2_episode(
        scenario={
            "seed_idx": 3,
            "seed": 19,
            "map_pool": "procthor/test",
            "map_name": "probe9_sep",
            "map_path": "procthor://test/probe9_sep",
            "n_agent": 4,
            "max_steps": 32,
            "building": b_sep,
            "team_roles": ["HEAVY", "SCOUT", "SCOUT", "SCOUT"],
            "mission_directive": "B",
        },
        regime="range_12m_drop50",
        ir2_checkpoint_path=ir2_ckpt,
        greedy=True,
        record_history=True,
        done_explored_thresh=0.99,
        ir2_stop_mode="recall",
    )
    m_multi = out_multi["metrics"]
    assert m_multi["decentralized_done"] is True
    assert m_multi["host_explored_rate"] >= 0.99
    assert m_multi["host_99_success"] is True
    assert m_multi["premature_closure"] is False
    assert m_multi["success"] is True
    hc_multi = int(m_multi["steps_to_host_closure"])
    assert 16 <= hc_multi < m_multi["steps"] <= 32
    assert m_multi["recall_propagation_steps"] == (m_multi["steps"] - hc_multi) >= 2
    assert m_multi["narrowband_packet_bits"] >= 32
    assert m_multi["narrowband_packet_bits"] % 32 == 0
    assert m_multi["narrowband_bits"] == m_multi["narrowband_packet_bits"]
    host_rid = int(m_multi.get("recall_host_id", 0))
    stationary_peers = []
    for rid, tr in enumerate(out_multi["trajectories"]):
        if rid == host_rid:
            continue
        dists_after_hc = [
            math.hypot(tr[k + 1][0] - tr[k][0], tr[k + 1][1] - tr[k][1])
            for k in range(hc_multi, len(tr) - 1)
        ]
        first_zero = next((idx for idx, d in enumerate(dists_after_hc) if d == 0.0), None)
        if first_zero is not None:
            assert all(d == 0.0 for d in dists_after_hc[first_zero:]), (
                f"Recalled peer {rid} moved after stand-down: {dists_after_hc}"
            )
            stationary_peers.append(rid)
    assert len(stationary_peers) >= 1, "Expected >=1 non-host recalled peer to stay stationary (dist == 0.0) after stand-down"

    # 3b. IR2 High-BW hazard sync (no spurious violations near teammate-explored heavy_only) & 1.25x SCOUT bonus moves
    h_hz, w_hz = 320, 320
    occ_hz = np.full((h_hz, w_hz), WALL_VAL, dtype=np.uint8)
    occ_hz[16:304, 16:304] = FREE_VAL
    occ_hz[16:304, 156:164] = WALL_VAL
    occ_hz[140:180, 156:164] = FREE_VAL  # doorway to east room
    occ_hz[145:175, 45:75] = START_VAL
    room_hz = np.full((h_hz, w_hz), ROOM_TYPE_IDS["LIVING_HALL"], dtype=np.uint8)
    room_hz[occ_hz == WALL_VAL] = ROOM_TYPE_IDS["WALL"]
    rf_hz = np.zeros((h_hz, w_hz), dtype=np.float32)
    hz_near = np.zeros((h_hz, w_hz), dtype=np.uint8)
    # Placed ~85px east of start sealing doorway + east room (outside SCOUT's 80px initial scan; HEAVY crosses & syncs in ideal)
    hz_near[125:195, 145:178] = HAZARD_HEAVY_ONLY
    b_hz = ProcTHORBuilding(
        house_id="probe9_hz_sync",
        split="test",
        occupancy=occ_hz,
        room_type_grid=room_hz,
        rf_shield_grid=rf_hz,
        hazard_grid=hz_near,
        start_position=(60, 160),
        num_rooms=6,
        map_h=h_hz,
        map_w=w_hz,
    )
    out_ir2_hz = run_ir2_episode(
        scenario={
            "seed_idx": 4,
            "seed": 4268,
            "map_pool": "procthor/test",
            "map_name": "probe9_hz_sync",
            "map_path": "procthor://test/probe9_hz_sync",
            "n_agent": 4,
            "max_steps": 24,
            "building": b_hz,
            "team_roles": ["HEAVY", "SCOUT", "RELAY", "HEAVY"],
            "mission_directive": "C",
        },
        regime="ideal",
        ir2_checkpoint_path=ir2_ckpt,
        greedy=True,
        record_history=True,
    )
    assert out_ir2_hz["metrics"]["scout_heavy_only_violations"] == 0
    assert out_ir2_hz["metrics"]["mission_compliance_rate"] == 1.0
    assert out_ir2_hz["metrics"].get("scout_bonus_moves", 0) >= 1
    scout_traj = np.asarray(out_ir2_hz["trajectories"][1], dtype=np.float64)
    scout_step_norms = np.linalg.norm(np.diff(scout_traj, axis=0), axis=1)
    assert float(np.max(scout_step_norms)) > 45.0

    # 3c. FastSlowEnv._quantize_unsynced_gain_lvl & HeuristicSlowPlanner 1%-unsynced non-chatter parity
    from planner.mock_slow_planner import HeuristicSlowPlanner
    h_pl = HeuristicSlowPlanner(rng_seed=0, replan_interval=1)
    fs_gain = FastSlowEnv(
        n_agent=4,
        building=syn_b,
        team_roles=get_default_team_roles(4),
        mission_directive="B",
        regime="range_12m_drop50",
        fs_config=FSConfig.for_regime("range_12m_drop50", enable_narrowband=True, enable_ddcl=True, packet_bits=32),
        max_steps=8,
        seed=23,
        slow_planner=h_pl,
        enable_lipschitz_portal=False,
        packet_bits=32,
    )
    fs_gain.prepare_step_observations()
    fs_gain.unsynced_cells[0] = int(0.01 * fs_gain.map_area)
    assert fs_gain._quantize_unsynced_gain_lvl(0) == 4  # matches 4 * 0.04 * map_area = 0.16 * map_area scale
    fs_gain.teammate_intent_beliefs[0][1] = {
        "robot_id": 1,
        "mode": "EXPLORE",
        "matched_cid": sorted(fs_gain.topo_managers[0].communities.keys())[0],
        "unsynced_gain_lvl": 1,
        "known_free_lvl": 5,
        "eta_or_stall": 1,
        "anomaly_flag": 0,
        "age_steps": 1,
        "last_comm_step": 0,
    }
    fs_gain.step_count = 1
    fs_gain._update_communities_and_slow_plans()
    assert fs_gain.current_plans[0].mode == "EXPLORE"
    fs_gain.unsynced_cells[0] = int(0.02 * fs_gain.map_area)
    assert fs_gain._quantize_unsynced_gain_lvl(0) == 8
    fs_gain.step_count = 2
    fs_gain._update_communities_and_slow_plans()
    assert fs_gain.current_plans[0].mode == "RENDEZVOUS"

    # 4. Adapter v2 forwarding check
    pl_ad_tgt = LLMSlowPlanner()
    rm_ad = ReflectionManagerEnvAdapter(enable_event_a=True, enable_event_b=True)
    llm_ad = LLMSlowPlannerEnvAdapter(planner=pl_ad_tgt, reflection_adapter=rm_ad, allow_rendezvous=True)
    try:
        fs_env = FastSlowEnv(
            n_agent=4,
            building=syn_b,
            team_roles=get_default_team_roles(4),
            mission_directive="B",
            regime="range_12m_drop50",
            fs_config=FSConfig.for_regime("range_12m_drop50", enable_narrowband=True, enable_ddcl=True, packet_bits=32),
            max_steps=6,
            seed=19,
            slow_planner=llm_ad,
            reflection_manager=rm_ad,
            enable_lipschitz_portal=False,
            packet_bits=32,
        )
        llm_ad.bind_env(fs_env)
        rm_ad.bind_env(fs_env)
        captured = {}
        orig_submit = pl_ad_tgt.submit_plan_request
        def _cap_submit(**kw):
            captured.setdefault("self_state", kw.get("self_state"))
            captured.setdefault("mates", kw.get("teammate_beliefs"))
            return orig_submit(**kw)
        pl_ad_tgt.submit_plan_request = _cap_submit  # type: ignore[method-assign]
        llm_ad._dispatch_request(
            robot_id=0,
            community_graph=fs_env.topo_managers[0].community_graph,
            own_pos=tuple(fs_env.robot_positions[0]),
            step=1,
            teammate_beliefs={1: {"robot_id": 1, "mode": "EXPLORE", "matched_cid": 0, "unsynced_gain_lvl": 2, "known_free_lvl": 4, "eta_or_stall": 1, "anomaly_flag": 3, "role": "SCOUT", "clearance": "light", "last_comm_step": 1}},
            unsynced_cells=100,
            reflection_memories=[],
        )
        llm_ad.drain_inflight_outcomes()
        st_cap = captured["self_state"]
        for k_v2 in ("role", "clearance", "mission_directive", "known_free_m2", "local_frontier_cnt", "valid_fr", "stale_peers_count", "stale_lag", "rssi_summary"):
            assert k_v2 in st_cap, f"Adapter missing {k_v2}"
        assert captured["mates"] and "known_free_lvl" in captured["mates"][0]

        # Unbound LLMSlowPlannerEnvAdapter._build_inputs fallback also includes valid_fr & stale_lag
        llm_ad_unb = LLMSlowPlannerEnvAdapter(planner=pl_ad_tgt, reflection_adapter=rm_ad, allow_rendezvous=True)
        st_unb, _ = llm_ad_unb._build_inputs(
            robot_id=0,
            community_graph=fs_env.topo_managers[0].community_graph,
            own_pos=tuple(fs_env.robot_positions[0]),
            step=25,
            teammate_beliefs={1: {"robot_id": 1, "unsynced_gain_lvl": 2, "last_comm_step": 5}},
        )
        assert "valid_fr" in st_unb and "stale_lag" in st_unb
        assert st_unb["stale_lag"] == 20

        # ReflectionManagerEnvAdapter.check_event_a treats sliver-only (valid_frontier_count==0) as local_frontiers_cleared even with raw frontiers > 0
        from planner.mock_slow_planner import SlowPlan

        fs_env._update_topo_for_robot(0)
        cg_sliv = fs_env.topo_managers[0].community_graph
        assert len(cg_sliv.nodes) >= 1
        sliv_cid = sorted(cg_sliv.nodes.keys())[0]
        cg_sliv.nodes[sliv_cid].frontier_count = 6
        for cn in cg_sliv.nodes.values():
            cn.valid_frontier_count = 0
        fs_env.frontiers[0] = np.array([[50, 50], [54, 50]], dtype=np.int32)
        fs_env.valid_frontiers[0] = np.zeros((0, 2), dtype=np.int32)
        fs_env._last_vf_belief[0] = fs_env.robot_beliefs[0].copy()
        fs_env.pair_unsynced[0, 1] = True
        plan_sliv = SlowPlan(
            mode="EXPLORE",
            target_sequence=[int(sliv_cid)],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="sliver check",
        )
        ev_before = rm_ad.event_a_triggers
        trig_sliv = rm_ad.check_event_a(
            robot_id=0,
            step=10,
            community_graph=cg_sliv,
            current_plan=plan_sliv,
            own_pos=tuple(fs_env.robot_positions[0]),
            robot_belief=fs_env.robot_beliefs[0],
        )
        assert trig_sliv is True and rm_ad.event_a_triggers > ev_before
    finally:
        pl_ad_tgt.close()


def test_probe9_summary_worker_and_visualize_smoke(tmp_path):
    """Verify worker CSV forwarding, 8x4 aggregate_summary, and synthetic Fig1-4 rendering."""
    from config.fs_config import get_default_team_roles
    from maps.dungeon_generator import FREE_VAL, START_VAL, WALL_VAL
    from maps.procthor_adapter import ROOM_TYPE_IDS, ProcTHORBuilding
    from train_and_eval.eval_comm_stress import (
        ALL_CONFIGS,
        ALL_REGIMES,
        EPISODE_CSV_FIELDS,
        _run_fs_config_worker,
        _sanitize_json_obj,
        aggregate_summary,
    )
    from train_and_eval.visualize_results import (
        CONFIG_ORDER,
        CONFIG_STYLES,
        plot_fig1_rl_convergence,
        plot_fig2_comm_degradation,
        plot_fig3_ablation_metrics,
        plot_fig4_trajectories,
    )

    assert tuple(CONFIG_ORDER) == ALL_CONFIGS
    for cfg in ALL_CONFIGS:
        assert cfg in CONFIG_STYLES

    h_sm, w_sm = 160, 160
    occ_sm = np.full((h_sm, w_sm), WALL_VAL, dtype=np.uint8)
    occ_sm[12:148, 12:148] = FREE_VAL
    occ_sm[72:88, 72:88] = START_VAL
    room_sm = np.full((h_sm, w_sm), ROOM_TYPE_IDS["LIVING_HALL"], dtype=np.uint8)
    room_sm[occ_sm == WALL_VAL] = ROOM_TYPE_IDS["WALL"]
    b_sm = ProcTHORBuilding(
        house_id="probe9_worker_sm",
        split="test",
        occupancy=occ_sm,
        room_type_grid=room_sm,
        rf_shield_grid=np.zeros((h_sm, w_sm), dtype=np.float32),
        hazard_grid=np.zeros((h_sm, w_sm), dtype=np.uint8),
        start_position=(80, 80),
        num_rooms=6,
        map_h=h_sm,
        map_w=w_sm,
    )
    sc_w = {
        "seed_idx": 0,
        "seed": 31,
        "map_pool": "procthor/test",
        "map_name": "probe9_worker_sm",
        "map_path": "procthor://test/probe9_worker_sm",
        "n_agent": 4,
        "max_steps": 3,
        "building": b_sm,
        "team_roles": list(get_default_team_roles(4)),
        "mission_directive": "A",
    }
    fs_ckpt = os.path.join(PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth")
    if not os.path.isfile(fs_ckpt):
        fs_ckpt = os.path.join(PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint.pth")
    ir2_ckpt = os.path.join(PROJECT_ROOT, "model", "stage2", "checkpoint.pth")

    # 1. Verify _run_fs_config_worker forwards all EPISODE_CSV_FIELDS cleanly across IR2 (Native), IR2, Heuristic-FS
    worker_cfgs_to_check = ["IR2 (Native)", "IR2"]
    if os.path.isfile(fs_ckpt):
        worker_cfgs_to_check.append("Heuristic-FS")
    for cname in worker_cfgs_to_check:
        out_items = _run_fs_config_worker(
            [{"regime": "range_12m_drop50", "scenario": sc_w}],
            {
                "config_name": cname,
                "fs_checkpoint": fs_ckpt,
                "ir2_checkpoint": ir2_ckpt,
                "vllm_url": "http://127.0.0.1:8000/v1",
                "vllm_model": "unused",
                "greedy": True,
                "done_thresh": 0.99,
                "showcase_targets": {("range_12m_drop50", 0)},
            },
        )
        assert len(out_items) == 1
        row = out_items[0]["row"]
        for col in EPISODE_CSV_FIELDS:
            assert col in row, f"{cname} worker row missing {col}"
        if cname == "IR2":
            assert "showcase" in out_items[0]
        elif cname == "IR2 (Native)":
            assert "showcase" not in out_items[0]
            assert row["decentralized_done"] is False
            assert row["host_99_success"] is False
            assert row["premature_closure"] is False

    # 2. Verify aggregate_summary over all 8 configs x 4 regimes x 2 synthetic rows = 64 rows -> 32 cells
    mock_rows = []
    for c_idx, cfg in enumerate(ALL_CONFIGS):
        is_native = cfg == "IR2 (Native)"
        is_ir2 = cfg in ("IR2 (Native)", "IR2")
        for r_idx, reg in enumerate(ALL_REGIMES):
            for s_idx in (0, 1):
                h_rate = 0.995 if (not is_native or r_idx == 0) else 0.97
                dec_done = not is_native
                h99 = bool(dec_done and h_rate >= 0.99)
                prem = bool(dec_done and h_rate < 0.99)
                succ = bool((min_ind := (0.992 if (not is_native and r_idx == 0) else (0.991 if (is_native and r_idx == 0) else 0.94))) >= 0.99) if is_native else h99
                mock_rows.append(
                    {
                        "config": cfg,
                        "regime": reg,
                        "seed_idx": s_idx,
                        "seed": 4200 + s_idx * 17,
                        "map_pool": "procthor/test",
                        "map_name": f"syn_{s_idx}",
                        "map_path": f"procthor://test/syn_{s_idx}",
                        "n_agent": 4,
                        "max_steps": 260,
                        "steps": 140 + c_idx * 5 + r_idx * 10 + s_idx,
                        "mission_directive": "A",
                        "team_roles": "RELAY,SCOUT,SCOUT,HEAVY",
                        "explored_rate": 0.996,
                        "team_union_explored_rate": 0.996,
                        "host_explored_rate": h_rate,
                        "mean_ind_explored_rate": 0.97,
                        "min_ind_explored_rate": min_ind,
                        "decentralized_done": dec_done,
                        "host_99_success": h99,
                        "premature_closure": prem,
                        "all_merged_success_rate": 1.0 if min_ind >= 0.99 else 0.0,
                        "merged_95_success": True,
                        "merged_99_success": bool(min_ind >= 0.99),
                        "mission_compliance_rate": 1.0,
                        "scout_heavy_only_violations": 0,
                        "success": succ,
                        "max_travel_dist": 620.0 + c_idx * 20.0 + r_idx * 30.0 + s_idx,
                        "total_travel_dist": 2100.0 + c_idx * 50.0 + s_idx,
                        "mean_travel_dist": 525.0 + c_idx * 10.0 + s_idx,
                        "steps_to_host_closure": 260 if is_native else 135 + c_idx * 4 + s_idx,
                        "recall_propagation_steps": 0 if is_native else 3 + r_idx,
                        "steps_to_95_coverage": 95 + c_idx * 2 + s_idx,
                        "steps_to_99_coverage": 125 + c_idx * 3 + s_idx,
                        "steps_to_full_merge": 135 + c_idx * 5 + r_idx * 15 + s_idx,
                        "overlap_ratio": 0.35 + 0.02 * c_idx,
                        "target_overlap_rate_pct": float("nan") if is_ir2 else (12.0 + c_idx),
                        "bits_per_step": 1200.0 + c_idx * 50.0,
                        "total_bits": 180000,
                        "total_comm_mb": 0.25 + 0.03 * c_idx,
                        "high_bw_sync_pair_steps": 45.0 + c_idx * 3.0,
                        "llm_calls": 0 if cfg in ("IR2 (Native)", "IR2", "Heuristic-FS") else 18,
                        "llm_success_calls": 0 if cfg in ("IR2 (Native)", "IR2", "Heuristic-FS") else 18,
                        "llm_fallback_calls": 0,
                        "mean_prompt_tokens": 0.0 if cfg in ("IR2 (Native)", "IR2", "Heuristic-FS") else 840.0,
                        "blocking_wait_ratio": 0.0,
                        "async_llm_compute_ratio": 0.0 if cfg in ("IR2 (Native)", "IR2", "Heuristic-FS") else 0.08,
                        "blocking_wait_sec": 0.0,
                        "async_llm_latency_sec": 0.0,
                        "episode_wall_sec": 2.0,
                        "reconnect_events": 2,
                        "rdv_switch_events": 0 if cfg in ("IR2 (Native)", "IR2", "Passive-Sync") else 1,
                        "closure_rdv_events": 0 if cfg in ("IR2 (Native)", "IR2", "Passive-Sync") else 1,
                        "event_a_triggers": 0 if cfg in ("IR2 (Native)", "IR2", "Heuristic-FS", "Fixed-30 LLM", "w/o MI (Event A)") else 2,
                        "event_b_triggers": 0 if cfg in ("IR2 (Native)", "IR2", "Heuristic-FS", "Fixed-30 LLM", "w/o Reflection (m)") else 1,
                    }
                )
    sum_rows, sum_json = aggregate_summary(mock_rows, ALL_CONFIGS, ALL_REGIMES, done_thresh=0.99)
    assert len(sum_rows) == 32
    assert sum_json["total_episodes"] == 64
    for cfg in ("IR2 (Native)", "IR2"):
        assert sum_json["cells"][cfg]["ideal"]["target_overlap_rate_pct"]["mean"] is None
    ours_cell = sum_json["cells"]["Ours"]["range_12m_drop50"]
    assert ours_cell["host_99_count"] == 2 and ours_cell["host_99_fraction"] == "2/2"
    assert ours_cell["premature_closure_count"] == 0 and ours_cell["premature_closure_fraction"] == "0/2"

    # 3. Smoke-render Fig 1-4 cleanly inside tmp_path (never touches results_v3/)
    rl_csv = tmp_path / "rl_training_log.csv"
    with open(rl_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "episode", "stage", "reward", "explored_rate", "host_explored_rate",
                "min_ind_explored_rate", "max_travel_dist", "policy_loss", "q_loss", "entropy",
            ],
        )
        w.writeheader()
        for ep in range(1, 11):
            w.writerow(
                {
                    "episode": ep,
                    "stage": "stage_a" if ep <= 5 else "stage_b",
                    "reward": -5.0 + ep * 3.0,
                    "explored_rate": 0.90 + ep * 0.009,
                    "host_explored_rate": 0.88 + ep * 0.011,
                    "min_ind_explored_rate": 0.80 + ep * 0.015,
                    "max_travel_dist": 700.0 - ep * 12.0,
                    "policy_loss": 1.2 - ep * 0.05,
                    "q_loss": 0.8 - ep * 0.04,
                    "entropy": 1.1 - ep * 0.03,
                }
            )
    sum_json_p = tmp_path / "eval_summary.json"
    with open(sum_json_p, "w", encoding="utf-8") as f:
        json.dump(sum_json, f)
    sc_json_p = tmp_path / "fig4_trajectory_showcase.json"
    sc_npz_p = tmp_path / "fig4_trajectory_maps.npz"
    ir2_sc_metrics = dict(mock_rows[4])
    ir2_sc_metrics["decentralized_done"] = "1"
    ir2_sc_metrics["steps_to_host_closure"] = f"{ir2_sc_metrics['steps_to_host_closure']}.0"
    ir2_sc_metrics["recall_propagation_steps"] = f"{ir2_sc_metrics['recall_propagation_steps']}.0"
    ir2_sc_metrics["steps"] = f"{ir2_sc_metrics['steps']}.0"
    with open(sc_json_p, "w", encoding="utf-8") as f:
        json.dump(
            _sanitize_json_obj(
                {
                    "regime": "range_12m_drop50",
                    "seed_idx": 0,
                    "configs": {
                        "IR2": {
                            "map_name": "syn",
                            "map_pool": "procthor/test",
                            "mission_directive": "A",
                            "team_roles": ["RELAY", "SCOUT", "SCOUT", "HEAVY"],
                            "trajectories": [[[20.0, 20.0], [50.0, 50.0]], [[20.0, 20.0], [80.0, 40.0]]],
                            "metrics": ir2_sc_metrics,
                        },
                        "Ours": {
                            "map_name": "syn",
                            "map_pool": "procthor/test",
                            "mission_directive": "A",
                            "team_roles": ["RELAY", "SCOUT", "SCOUT", "HEAVY"],
                            "trajectories": [[[20.0, 20.0], [60.0, 80.0]], [[20.0, 20.0], [90.0, 30.0]]],
                            "community_hubs": [{"x": 50.0, "y": 50.0}],
                            "community_edges": [[[50.0, 50.0], [80.0, 50.0]]],
                            "rendezvous_events": [{"event": "enter_closure_rdv", "x": 50.0, "y": 50.0}],
                            "metrics": mock_rows[-1],
                        },
                    },
                }
            ),
            f,
            allow_nan=False,
        )
    np.savez_compressed(
        sc_npz_p,
        ir2_ground_truth=occ_sm,
        ir2_explored_union=occ_sm,
        ours_ground_truth=occ_sm,
        ours_explored_union=occ_sm,
    )

    f1 = tmp_path / "fig1.png"
    f2 = tmp_path / "fig2.png"
    f3 = tmp_path / "fig3.png"
    f4 = tmp_path / "fig4.png"
    assert plot_fig1_rl_convergence(str(rl_csv), str(f1), window=3)
    assert plot_fig2_comm_degradation(str(sum_json_p), str(f2))
    assert plot_fig3_ablation_metrics(str(sum_json_p), str(f3))
    assert plot_fig4_trajectories(str(sc_json_p), str(sc_npz_p), str(f4))
    for fig_p in (f1, f2, f3, f4):
        assert fig_p.is_file() and fig_p.stat().st_size > 1000

    # Explicit None values in Fig 4 showcase metrics must not crash rendering
    sc_none_p = tmp_path / "fig4_none_metrics.json"
    with open(sc_json_p, "r", encoding="utf-8") as f:
        sc_none_obj = json.load(f)
    sc_none_obj["configs"]["IR2"]["metrics"]["steps_to_host_closure"] = None
    sc_none_obj["configs"]["IR2"]["metrics"]["recall_propagation_steps"] = None
    sc_none_obj["configs"]["IR2"]["metrics"]["steps"] = None
    with open(sc_none_p, "w", encoding="utf-8") as f:
        json.dump(sc_none_obj, f)
    f4_none = tmp_path / "fig4_none.png"
    assert plot_fig4_trajectories(str(sc_none_p), str(sc_npz_p), str(f4_none))
    assert f4_none.is_file() and f4_none.stat().st_size > 1000
