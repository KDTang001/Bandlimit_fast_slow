"""Black-box acceptance tests for Milestone 2B (R2 Fast-RL, strictly offline / zero-LLM):
- FSGraphGenerator 8-dim node features [dx, dy, visited, u, b, e, s, I_RDV]
- RewardShaper: greedy NN + 2-opt, deviation penalty, Lipschitz portal + b_j reset
- FastSlowEnv decentralization & deterministic switch_to_rdv_after_first_comm
- Zero LLM calls in RL training loop & convergence log / checkpoint loading
- Directed long-range guidance verification on a corridor-with-decoy map
"""

import ast
import inspect
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.fs_config import (
    CO_FEATURE_DIM,
    DELTA_M_MIN_RATIO,
    EMBEDDING_DIM,
    K_SIZE,
    MAX_TEAMMATES,
    NODE_INPUT_DIM,
    RENDEZVOUS_OWN_POSE_NO_UTIL_RAD,
    SEMANTIC_NODE_INPUT_DIM,
    FSConfig,
)
from env.fs_env import FastSlowEnv, _find_frontiers_downsampled
from env.graph_generator import FSGraphGenerator
from model.attention_net import AttentionPolicyNet, warm_start_from_ir2_checkpoint
from planner.mock_slow_planner import MockSlowPlanner, SlowPlan
from train_and_eval.reward_shaper import RewardShaper, greedy_nn_2opt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_corridor_belief(h: int = 400, w: int = 400) -> np.ndarray:
    """Create a 400x400 belief with an open free interior surrounded by walls."""
    belief = np.full((h, w), 1, dtype=np.uint8)
    belief[20 : h - 20, 20 : w - 20] = 255
    # Leave a small unknown strip along far right edge so frontiers exist
    belief[20 : h - 20, w - 25 : w - 20] = 127
    return belief


def _build_corridor_decoy_map(size: int = 480) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, int]]:
    """Build a map with a long L-corridor to a distant corner and a nearby frontier decoy branch.

    Start: (60, 400)
    Decoy branch off x=160 going north to (160, 280) with unknown frontier cells at top of decoy.
    Main L-corridor: (60, 400) -> (400, 400) -> (400, 80) target corner room.
    Returns (gt_binary_1_255, robot_belief_u8, start_xy, target_xy).
    """
    gt = np.full((size, size), 1, dtype=np.int32)
    # Main horizontal corridor y in [386, 414], x in [40, 420]
    gt[386:414, 40:420] = 255
    # Start room
    gt[370:430, 40:100] = 255
    # Main vertical corridor x in [386, 414], y in [60, 414]
    gt[60:414, 386:414] = 255
    # Target corner room around (400, 80)
    gt[50:115, 365:435] = 255
    # Nearby decoy branch at x in [146, 174], y in [260, 390]
    gt[260:390, 146:174] = 255
    gt[245:275, 135:185] = 255

    belief = np.where(gt == 255, 255, 1).astype(np.uint8)
    # Make decoy end unknown so decoy branch has tempting local frontier utility u_j > 0
    belief[245:270, 135:185] = 127
    # Also small unknown edge inside target corner
    belief[50:60, 365:435] = 127

    return gt, belief, (60, 400), (400, 85)


# ---------------------------------------------------------------------------
# 1. FSGraphGenerator 8-dim Features
# ---------------------------------------------------------------------------

def test_fs_graph_generator_8dim_features_b_field_and_i_rdv():
    belief = _make_corridor_belief(400, 400)
    frontiers = _find_frontiers_downsampled(belief)
    gg = FSGraphGenerator(robot_id=0, map_size=(400, 400), node_padding_size=400)
    own_pos = (60, 200)
    gg.initialize_graph(own_pos, belief, frontiers)

    macro_path = [(60.0, 200.0), (140.0, 200.0), (220.0, 200.0), (300.0, 200.0)]
    feats_exp = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        mode="EXPLORE",
        reset_macro_cursor=True,
    )
    assert feats_exp.ndim == 2 and feats_exp.shape[1] == NODE_INPUT_DIM == 11
    assert feats_exp.dtype == np.float32
    assert np.isfinite(feats_exp).all()

    coords = gg.node_coords.astype(np.float64)
    cur_idx = gg.find_closest_index_from_coords(coords, np.asarray(own_pos, dtype=float))
    b_col = feats_exp[:, 4]
    i_rdv_col = feats_exp[:, 7]

    # b_j is 0 at current node and off-path nodes (> 60px from y=200)
    assert b_col[cur_idx] == pytest.approx(0.0)
    off_path = np.abs(coords[:, 1] - 200.0) > 55.0
    assert np.all(b_col[off_path] == 0.0)

    # b_j decays linearly 1.0 -> 0.3 along forward P_g
    near_start_fwd = (coords[:, 0] > 75.0) & (coords[:, 0] < 120.0) & (np.abs(coords[:, 1] - 200.0) <= 20.0)
    near_end_fwd = (coords[:, 0] > 275.0) & (coords[:, 0] <= 315.0) & (np.abs(coords[:, 1] - 200.0) <= 20.0)
    assert np.any(near_start_fwd) and np.any(near_end_fwd)
    assert float(b_col[near_start_fwd].max()) >= 0.80
    assert 0.20 <= float(b_col[near_end_fwd].max()) <= 0.55
    assert float(b_col[near_start_fwd].max()) > float(b_col[near_end_fwd].max())

    # I_RDV flag
    assert np.all(i_rdv_col == 0.0)

    # Advance robot along P_g -> passed nodes behind cursor drop to 0
    feats_adv = gg.build_node_features(
        own_pos=(200, 200),
        robot_belief=belief,
        macro_path=macro_path,
        mode="RENDEZVOUS",
        rendezvous_target=(300, 200),
    )
    behind = (coords[:, 0] < 160.0) & (np.abs(coords[:, 1] - 200.0) <= 25.0)
    assert np.all(feats_adv[behind, 4] == 0.0)
    assert np.all(feats_adv[:, 7] == 1.0)


def test_fs_graph_generator_surplus_s_and_occupancy_e():
    belief = _make_corridor_belief(400, 400)
    frontiers = _find_frontiers_downsampled(belief)
    gg = FSGraphGenerator(robot_id=0, map_size=(400, 400), node_padding_size=400)
    own_pos = (60, 200)
    gg.initialize_graph(own_pos, belief, frontiers)
    coords = gg.node_coords.astype(np.float64)

    teammate_pos = (300.0, 200.0)
    delta_m_min = 400 * 400 * DELTA_M_MIN_RATIO

    # Below threshold in EXPLORE -> s_j == 0 everywhere
    feats_low = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        known_teammate_positions=[teammate_pos],
        surplus_targets=[{"target_pos": teammate_pos, "delta_m": delta_m_min * 0.2, "unsynced_gain_lvl": 0}],
        mode="EXPLORE",
    )
    assert np.all(feats_low[:, 6] == 0.0)
    assert np.all(feats_low[:, 7] == 0.0)

    # Above Delta_M_min in EXPLORE -> MUST STILL BE STRICTLY ZERO (s_j == 0, I_RDV == 0)
    feats_exp_high = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        known_teammate_positions=[teammate_pos],
        surplus_targets=[{"target_pos": teammate_pos, "delta_m": delta_m_min * 1.5, "unsynced_gain_lvl": 3}],
        mode="EXPLORE",
        rendezvous_target=teammate_pos,
    )
    assert np.all(feats_exp_high[:, 6] == 0.0)
    assert np.all(feats_exp_high[:, 7] == 0.0)

    # Check e_j: -1 at self, +1 at teammate
    e_col = feats_low[:, 5]
    own_idx = gg.find_closest_index_from_coords(coords, np.asarray(own_pos, dtype=float))
    tm_idx = gg.find_closest_index_from_coords(coords, np.asarray(teammate_pos, dtype=float))
    assert e_col[own_idx] == pytest.approx(-1.0)
    assert e_col[tm_idx] == pytest.approx(1.0)

    # Above Delta_M_min in RENDEZVOUS and CLOSURE_RDV -> s_j > 0 along shortest path, 0 within RENDEZVOUS_OWN_POSE_NO_UTIL_RAD
    for rdv_mode in ("RENDEZVOUS", "CLOSURE_RDV"):
        feats_high = gg.build_node_features(
            own_pos=own_pos,
            robot_belief=belief,
            known_teammate_positions=[teammate_pos],
            surplus_targets=[{"target_pos": teammate_pos, "delta_m": delta_m_min * 1.5, "unsynced_gain_lvl": 3}],
            mode=rdv_mode,
            rendezvous_target=teammate_pos,
        )
        s_col = feats_high[:, 6]
        assert np.all(feats_high[:, 7] == 1.0)
        dists_own = np.linalg.norm(coords - np.asarray(own_pos, dtype=float), axis=1)
        assert np.all(s_col[dists_own <= RENDEZVOUS_OWN_POSE_NO_UTIL_RAD] == 0.0)

        mid_mask = (coords[:, 0] > 120.0) & (coords[:, 0] < 170.0) & (np.abs(coords[:, 1] - 200.0) <= 25.0)
        near_tm_mask = (coords[:, 0] > 270.0) & (coords[:, 0] <= 320.0) & (np.abs(coords[:, 1] - 200.0) <= 25.0)
        assert np.any(mid_mask) and np.any(near_tm_mask)
        assert float(s_col[near_tm_mask].max()) > float(s_col[mid_mask].max()) > 0.0
        assert float(s_col[near_tm_mask].max()) >= 0.80


def test_fs_graph_generator_11dim_behavior_confidence_and_hazard_mask():
    belief = _make_corridor_belief(320, 320)
    frontiers = _find_frontiers_downsampled(belief)
    gg = FSGraphGenerator(
        robot_id=0,
        map_size=(320, 320),
        node_padding_size=400,
        node_input_dim=SEMANTIC_NODE_INPUT_DIM,
    )
    own_pos = (80, 160)
    gg.initialize_graph(own_pos, belief, frontiers)

    macro_path = [(80.0, 160.0), (160.0, 160.0), (240.0, 160.0)]
    shield_grid = np.zeros((320, 320), dtype=np.float32)
    shield_grid[100:220, 140:175] = 3.5
    hazard_grid = np.zeros((320, 320), dtype=np.uint8)
    hazard_grid[130:190, 210:250] = 2  # heavy_only

    feats_full = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        mode="EXPLORE",
        guidance_confidence=1.0,
        fast_behavior="BACKBONE_FAST",
        local_shield_grid=shield_grid,
        local_hazard_grid=hazard_grid,
        robot_clearance="light",
        reset_macro_cursor=True,
    )
    assert feats_full.shape == (len(gg.node_coords), 11)
    assert np.all(feats_full[:, 6] == 0.0)
    assert np.all(feats_full[:, 7] == 0.0)
    assert np.allclose(feats_full[:, 9], 1.0)
    assert np.any(np.isclose(feats_full[:, 8], -1.0))
    assert float(feats_full[:, 10].max()) > 0.0 and float(feats_full[:, 10].max()) <= 1.0

    feats_low = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        mode="EXPLORE",
        guidance_confidence=0.25,
        fast_behavior="THOROUGH_CLOSURE",
        local_shield_grid=shield_grid,
        local_hazard_grid=hazard_grid,
        robot_clearance="light",
        reset_macro_cursor=True,
    )
    assert np.allclose(feats_low[:, 4], 0.25 * feats_full[:, 4], atol=1e-6)
    assert np.allclose(feats_low[:, 9], -1.0)

    ob = gg.build_graph_observation_tensors(
        own_pos=own_pos,
        node_features=feats_low,
        robot_clearance="light",
        local_hazard_grid=hazard_grid,
        robot_belief=belief,
    )
    assert ob["node_inputs"].shape == (400, 11)
    assert ob["n_valid_edges"] >= 1
    assert np.any(ob["edge_padding_mask"] == 0)


# ---------------------------------------------------------------------------
# 2. RewardShaper Tests
# ---------------------------------------------------------------------------

def test_reward_shaper_greedy_nn_2opt_and_expert_waypoint():
    # Crossing-path configuration where 2-opt strictly improves or equals greedy NN
    pts = [(100.0, 0.0), (100.0, 100.0), (0.0, 100.0), (20.0, 10.0), (200.0, 100.0)]
    tour = greedy_nn_2opt((0.0, 0.0), pts)
    assert len(tour) == len(pts)
    assert set(tour) == set(pts)

    def _tour_len(seq):
        cur = (0.0, 0.0)
        tot = 0.0
        for p in seq:
            tot += math.hypot(p[0] - cur[0], p[1] - cur[1])
            cur = p
        return tot

    # Verify 2-opt tour is no worse than pure greedy NN order
    assert _tour_len(tour) <= _tour_len(pts)

    # 1-hop expert waypoint w_t* on local graph
    belief = _make_corridor_belief(300, 300)
    frontiers = _find_frontiers_downsampled(belief)
    gg = FSGraphGenerator(robot_id=0, map_size=(300, 300), node_padding_size=300)
    gg.initialize_graph((60, 150), belief, frontiers)

    shaper = RewardShaper()
    w_star, g_head = shaper.compute_expert_waypoint(
        robot_pos=(60, 150),
        local_graph=gg.graph,
        node_coords=gg.node_coords,
        mode="EXPLORE",
        target_community={"centroid": (240.0, 150.0)},
        frontiers=frontiers,
    )
    cur_idx = gg.find_closest_index_from_coords(gg.node_coords.astype(float), np.array([60.0, 150.0]))
    cur_node = (int(gg.node_coords[cur_idx, 0]), int(gg.node_coords[cur_idx, 1]))
    w_node = (int(round(w_star[0])), int(round(w_star[1])))
    assert w_node in gg.graph.edges[cur_node], f"{w_node} is not a 1-hop neighbor of {cur_node}"
    assert math.isfinite(g_head[0]) and math.isfinite(g_head[1])


def test_reward_shaper_deviation_penalty_exact_formula():
    shaper = RewardShaper()
    d_n = 80.0

    r0, d0 = shaper.compute_deviation_penalty((100.0, 100.0), (100.0, 100.0), d_n=d_n)
    assert d0 == pytest.approx(0.0)
    assert r0 == pytest.approx(0.0)

    r1, d1 = shaper.compute_deviation_penalty((180.0, 100.0), (100.0, 100.0), d_n=d_n)
    assert d1 == pytest.approx(d_n)
    assert r1 == pytest.approx(-1.0)

    r_half, _ = shaper.compute_deviation_penalty((140.0, 100.0), (100.0, 100.0), d_n=d_n)
    expected_half = -(math.exp(0.5) - 1.0) / (math.e - 1.0)
    assert r_half == pytest.approx(expected_half, rel=1e-6)

    # Clipping at ratio == 2.0
    r_sat, _ = shaper.compute_deviation_penalty((400.0, 100.0), (100.0, 100.0), d_n=d_n)
    expected_sat = -(math.exp(2.0) - 1.0) / (math.e - 1.0)
    assert r_sat == pytest.approx(expected_sat, rel=1e-6)


def test_reward_shaper_behavior_and_hazard_terms():
    from graph import Graph

    g = Graph()
    for u in ((20, 20), (60, 20), (20, 60)):
        g.add_node(u)
    g.add_edge((20, 20), (60, 20), 40.0)
    g.add_edge((60, 20), (20, 20), 40.0)
    g.add_edge((20, 20), (20, 60), 40.0)
    g.add_edge((20, 60), (20, 20), 40.0)
    coords = np.array([[20, 20], [60, 20], [20, 60]], dtype=np.float64)

    shaper = RewardShaper()
    r_base, _ = shaper.compute_step_reward(
        (20, 20), (60, 20), 40.0, 80, 4, g, coords, mode="EXPLORE", rendezvous_pos=(60, 20)
    )
    r_backbone, info_bb = shaper.compute_step_reward(
        (20, 20),
        (60, 20),
        40.0,
        80,
        4,
        g,
        coords,
        mode="EXPLORE",
        fast_behavior="BACKBONE_FAST",
        zone_priority_gain=1.0,
        exit_degree_bonus=1.0,
    )
    assert info_bb["r_behavior"] > 0.0
    assert r_backbone > r_base

    r_thorough, info_th = shaper.compute_step_reward(
        (20, 20),
        (60, 20),
        40.0,
        80,
        10,
        g,
        coords,
        mode="CLOSURE_RDV",
        rendezvous_pos=(60, 20),
        delta_m_synced_cells=4000,
        fast_behavior="THOROUGH_CLOSURE",
        zone_priority_gain=0.5,
    )
    assert info_th["r_behavior"] > 0.0
    assert info_th["r_rdv"] > 0.0

    r_safe, info_safe = shaper.compute_step_reward(
        (20, 20), (60, 20), 40.0, 80, 4, g, coords, mode="EXPLORE", entered_heavy_hazard=False
    )
    r_haz, info_haz = shaper.compute_step_reward(
        (20, 20), (60, 20), 40.0, 80, 4, g, coords, mode="EXPLORE", entered_heavy_hazard=True
    )
    assert info_safe["r_hazard"] == 0.0
    assert info_haz["r_hazard"] < 0.0
    assert r_haz < r_safe


def test_reward_shaper_lipschitz_portal_and_b_reset():
    # U-shaped barrier between (80, 240) and (200, 240) forcing path around top gap y in [20, 80)
    belief = np.full((320, 320), 1, dtype=np.uint8)
    belief[20:300, 20:300] = 255
    belief[80:300, 130:155] = 1  # vertical wall blocking direct y=240 crossing and bottom edge

    shaper = RewardShaper()
    macro_path = [(200.0, 240.0)]
    triggered, rho, portal_pt, new_pg = shaper.check_and_insert_lipschitz_portal(
        robot_pos=(80.0, 240.0),
        macro_path=macro_path,
        robot_belief=belief,
    )
    assert triggered is True
    assert rho > 1.8
    assert portal_pt is not None
    assert new_pg[0] == portal_pt and len(new_pg) == 2

    # Verify b_j resets/re-anchors cleanly from inserted portal when anchor_from_first=True
    gg = FSGraphGenerator(robot_id=0, map_size=(320, 320), node_padding_size=400)
    gg.initialize_graph((80, 240), belief, _find_frontiers_downsampled(belief))
    # Simulate cursor previously advanced past old path
    gg._macro_cursor_idx = 5
    b_reset = gg.compute_macro_guidance_field(
        own_pos=(80.0, 240.0),
        macro_path=new_pg,
        robot_belief=belief,
        anchor_from_first=True,
    )
    coords = gg.node_coords.astype(np.float64)
    near_portal = np.linalg.norm(coords - np.asarray(portal_pt, dtype=float), axis=1) <= 35.0
    assert np.any(near_portal)
    assert float(b_reset[near_portal].max()) >= 0.70

    # Unobstructed LOS should not trigger
    open_belief = np.full((320, 320), 255, dtype=np.uint8)
    trig_open, rho_open, _, _ = shaper.check_and_insert_lipschitz_portal(
        robot_pos=(80.0, 240.0),
        macro_path=[(200.0, 240.0)],
        robot_belief=open_belief,
    )
    assert trig_open is False
    assert rho_open <= 1.8


# ---------------------------------------------------------------------------
# 3. FastSlowEnv Decentralization & switch_to_rdv_after_first_comm
# ---------------------------------------------------------------------------

def test_fs_env_decentralization_and_switch_to_rdv_after_first_comm():
    # Two-room ground_truth with wall divider
    gt = np.full((320, 320), 1, dtype=np.int32)
    gt[20:300, 20:145] = 255
    gt[20:300, 175:300] = 255
    gt[20:45, 140:180] = 255  # far top passage

    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(60, 250),
        regime="range_25m",
        enable_tom_packet=False,
        enable_slow_rdv=True,
        seed=42,
    )
    # Decentralization checks on components
    for tm, gg in zip(env.topo_managers, env.graph_generators):
        assert not hasattr(tm, "ground_truth")
        assert not hasattr(gg, "ground_truth")
    assert "ground_truth" not in inspect.signature(env.topo_managers[0].update).parameters

    # Force robots into opposite rooms > 100 px apart (no HIGH_BW, no narrowband)
    env.robot_positions[0] = np.array([60, 250], dtype=np.int64)
    env.robot_positions[1] = np.array([250, 250], dtype=np.int64)
    env.robot_beliefs[1][:] = 127
    env.robot_beliefs[1][200:290, 200:290] = 255
    obs = env.prepare_step_observations(policy_net=None)
    assert len(obs) == 2
    # Robot 0 must NOT observe robot 1's isolated room (250, 250)
    assert int(env.robot_beliefs[0][250, 250]) == 127

    # Ideal comm (continuous high-BW sync, zero unsynced gain) must NEVER enter RENDEZVOUS
    env_ideal = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(60, 250),
        regime="ideal",
        enable_tom_packet=True,
        enable_slow_rdv=True,
        seed=7,
    )
    env_ideal.prepare_step_observations(policy_net=None)
    cids_ideal = list(env_ideal.topo_managers[0].communities.keys())
    p_ideal = SlowPlan(
        mode="EXPLORE",
        target_sequence=[cids_ideal[0]],
        rendezvous_hub=cids_ideal[-1],
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=True,
        reason_summary="test_ideal_no_rdv",
        macro_path=[tuple(env_ideal.topo_managers[0].communities[cids_ideal[0]].centroid)],
        created_step=0,
    )
    env_ideal.adopt_plan(0, p_ideal, step=0)
    assert env_ideal.awaiting_first_comm_switch[0] is False
    env_ideal.step_count = 1
    obs_ideal = env_ideal.prepare_step_observations(policy_net=None)
    assert env_ideal.current_plans[0].mode == "EXPLORE"
    assert obs_ideal[0]["mode"] == "EXPLORE"
    assert not any(
        ev.get("event") == "switch_to_rdv_after_first_comm" for ev in env_ideal.events_log
    )

    # Condition (a): constrained range_25m narrowband packet with teammate unsynced_gain_lvl >= 4 -> RENDEZVOUS
    env_a = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(60, 250),
        regime="range_25m",
        enable_tom_packet=True,
        enable_slow_rdv=True,
        seed=7,
    )
    env_a.robot_positions[0] = np.array([60, 250], dtype=np.int64)
    env_a.robot_positions[1] = np.array([250, 250], dtype=np.int64)
    env_a.prepare_step_observations(policy_net=None)
    cids = list(env_a.topo_managers[0].communities.keys())
    hub = cids[-1]
    p_exp = SlowPlan(
        mode="EXPLORE",
        target_sequence=[cids[0]],
        rendezvous_hub=hub,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=True,
        reason_summary="test_switch_a",
        macro_path=[tuple(env_a.topo_managers[0].communities[cids[0]].centroid)],
        created_step=0,
    )
    env_a.adopt_plan(0, p_exp, step=0)
    assert env_a.awaiting_first_comm_switch[0] is True

    # Teammate 1 reports high unsynced gain (>= 4 bucket) over narrowband while out of high-BW range
    env_a.unsynced_cells[1] = int(env_a.map_area * 0.10)
    env_a.step_count = 1
    obs_after = env_a.prepare_step_observations(policy_net=None)
    assert env_a.current_plans[0].mode == "RENDEZVOUS"
    assert env_a.awaiting_first_comm_switch[0] is False
    assert any(
        ev.get("event") == "switch_to_rdv_after_first_comm" and ev.get("reason") == "first_comm_after_adoption"
        for ev in env_a.events_log
    )
    assert obs_after[0]["mode"] == "RENDEZVOUS"

    # Condition (b): target_cleared_with_surplus when comm_rx_this_step=False
    env_b = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(60, 250),
        regime="range_25m",
        enable_tom_packet=False,
        enable_slow_rdv=True,
        seed=9,
    )
    env_b.prepare_step_observations(policy_net=None)
    cids_b = list(env_b.topo_managers[0].communities.keys())
    t0 = cids_b[0]
    p_b = SlowPlan(
        mode="EXPLORE",
        target_sequence=[t0],
        rendezvous_hub=cids_b[-1],
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=True,
        reason_summary="test_switch_b",
        macro_path=[tuple(env_b.topo_managers[0].communities[t0].centroid)],
        created_step=0,
    )
    env_b.adopt_plan(0, p_b, step=0)
    env_b.topo_managers[0].community_graph.nodes[t0].frontier_count = 0
    env_b.unsynced_cells[0] = int(env_b.map_area * DELTA_M_MIN_RATIO * 2.0)
    switched = env_b._check_switch_to_rdv(0, comm_rx_this_step=False)
    assert switched is True
    assert env_b.current_plans[0].mode == "RENDEZVOUS"
    assert any(
        ev.get("event") == "switch_to_rdv_after_first_comm" and ev.get("reason") == "target_cleared_with_surplus"
        for ev in env_b.events_log
    )


# ---------------------------------------------------------------------------
# 4. Zero LLM Calls in RL Training Loop & Checkpoint / Convergence Log
# ---------------------------------------------------------------------------

def test_zero_llm_calls_in_rl_training_loop():
    forbidden_modules = {
        "openai",
        "vllm",
        "anthropic",
        "transformers",
        "requests",
        "httpx",
        "urllib",
        "aiohttp",
        "llm_slow_planner",
    }
    files_to_check = [
        os.path.join(PROJECT_ROOT, "train_and_eval", "train_fast_rl.py"),
        os.path.join(PROJECT_ROOT, "train_and_eval", "reward_shaper.py"),
        os.path.join(PROJECT_ROOT, "planner", "mock_slow_planner.py"),
    ]
    for path in files_to_check:
        with open(path, "r") as f:
            src = f.read()
        assert "127.0.0.1:8000" not in src, f"Unexpected vLLM URL in {path}"
        tree = ast.parse(src, filename=path)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                for part in node.module.split("."):
                    imported.add(part)
        assert imported.isdisjoint(forbidden_modules), (
            f"Forbidden LLM/HTTP imports in {path}: {imported & forbidden_modules}"
        )


def test_rl_training_log_and_checkpoint_loading():
    log_path = os.path.join(PROJECT_ROOT, "results", "rl_training_log.csv")
    assert os.path.exists(log_path), f"Missing training log: {log_path}"
    df = pd.read_csv(log_path)
    assert len(df) > 200, f"Expected > 200 training episodes, got {len(df)}"
    assert {"stage_a", "stage_b"}.issubset(set(df["stage"].unique()))
    assert np.isfinite(df["explored_rate"]).all()
    assert np.isfinite(df["reward"]).all()
    assert float(df.tail(25)["explored_rate"].mean()) > float(df.head(25)["explored_rate"].mean())

    for fname in ("checkpoint.pth", "checkpoint_best.pth"):
        ckpt_path = os.path.join(PROJECT_ROOT, "model", "fast_slow", fname)
        assert os.path.exists(ckpt_path), f"Missing checkpoint: {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "policy_model" in ckpt
        net = AttentionPolicyNet(
            node_input_dim=NODE_INPUT_DIM,
            embedding_dim=EMBEDDING_DIM,
            co_feature_dim=CO_FEATURE_DIM,
            k_size=K_SIZE,
            max_teammates=MAX_TEAMMATES,
        )
        src_dim = int(ckpt["policy_model"]["graph_encoder.initial_embedding.weight"].shape[1])
        if src_dim == NODE_INPUT_DIM:
            net.load_state_dict(ckpt["policy_model"])
        else:
            warm_start_from_ir2_checkpoint(net, ir2_checkpoint_path=ckpt_path, map_location="cpu")
        net.eval()


# ---------------------------------------------------------------------------
# 5. Directed Long-Range Guidance Verification
# ---------------------------------------------------------------------------

def test_directed_long_range_guidance_corridor_decoy():
    # Use the latest fine-tuned Fast-RL checkpoint (ep 570, mean_exp25=0.7456)
    ckpt_path = os.path.join(PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    )
    src_dim = int(ckpt["policy_model"]["graph_encoder.initial_embedding.weight"].shape[1])
    if src_dim == NODE_INPUT_DIM:
        net.load_state_dict(ckpt["policy_model"])
    else:
        warm_start_from_ir2_checkpoint(net, ir2_checkpoint_path=ckpt_path, map_location="cpu")
    net.eval()

    gt, _, start_xy, target_xy = _build_corridor_decoy_map(480)
    # Small decoy frontier (u > 0) at decoy tip vs long-range macro guidance b_j toward (400, 85)
    belief = np.where(gt == 255, 255, 1).astype(np.uint8)
    belief[245:252, 155:165] = 127
    belief[50:60, 365:435] = 127
    frontiers = _find_frontiers_downsampled(belief)
    gg = FSGraphGenerator(robot_id=0, map_size=(480, 480), node_padding_size=400)
    gg.initialize_graph(start_xy, belief, frontiers)

    macro_path = [
        (60.0, 400.0),
        (160.0, 400.0),
        (280.0, 400.0),
        (400.0, 400.0),
        (400.0, 240.0),
        (float(target_xy[0]), float(target_xy[1])),
    ]

    pos = np.array(start_xy, dtype=np.int64)
    min_dist_to_target = float(np.linalg.norm(pos - np.asarray(target_xy)))
    entered_decoy_deep = False
    f_co_zero = torch.zeros(1, MAX_TEAMMATES, CO_FEATURE_DIM, dtype=torch.float32)
    coop_all_masked = torch.ones(1, 1, MAX_TEAMMATES, dtype=torch.float32)

    for step in range(45):
        feats = gg.build_node_features(
            own_pos=pos,
            robot_belief=belief,
            macro_path=macro_path,
            mode="EXPLORE",
            reset_macro_cursor=(step == 0),
        )
        ob = gg.build_graph_observation_tensors(pos, feats)
        n_loc = int(ob["n_nodes"])

        with torch.no_grad():
            logp = net(
                node_inputs=torch.from_numpy(ob["node_inputs"][:n_loc]).unsqueeze(0),
                edge_inputs=torch.from_numpy(ob["edge_inputs"]).unsqueeze(0),
                current_index=torch.from_numpy(ob["current_index"]).unsqueeze(0),
                node_padding_mask=torch.from_numpy(ob["node_padding_mask"][:, :n_loc]).unsqueeze(0),
                edge_padding_mask=torch.from_numpy(ob["edge_padding_mask"]).unsqueeze(0),
                edge_mask=torch.from_numpy(ob["edge_mask"][:n_loc, :n_loc]).unsqueeze(0),
                f_co_neighbors=f_co_zero,
                coop_padding_mask=coop_all_masked,
            )
        act = int(torch.argmax(logp, dim=-1).item())
        next_idx = int(ob["edge_inputs"][0, act])
        pos = gg.node_coords[next_idx].astype(np.int64)

        d_target = float(np.linalg.norm(pos - np.asarray(target_xy)))
        min_dist_to_target = min(min_dist_to_target, d_target)
        # Decoy pocket is at x in [135, 185], y < 320
        if 130 <= int(pos[0]) <= 190 and int(pos[1]) < 320:
            entered_decoy_deep = True

        if d_target <= 55.0:
            break

        gg.update_decentralized_graph(
            own_pos=pos,
            robot_belief=belief,
            frontiers=frontiers,
            step=step + 1,
        )

    assert not entered_decoy_deep, f"Fast-RL policy got hijacked into decoy branch! Last pos={tuple(pos)}"
    assert min_dist_to_target <= 65.0, (
        f"Fast-RL policy failed to reach distant guided corner {target_xy}; "
        f"min_dist={min_dist_to_target:.1f}, final_pos={tuple(pos)}"
    )
