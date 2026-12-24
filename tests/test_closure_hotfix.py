"""TDD regression & unit tests for Direction B + on-demand Direction C + Direction F fixes.

Strictly verifies Zero-GT compliance, sliver filtering compatibility, visited-node
frontier recovery, on-demand belief-free viewpoint routing, and zero-bit ACK(7) recall closure.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from env.comm_channel import ANOMALY_MISSION_COMPLETE_RECALL, ANOMALY_RECALL_ACK  # noqa: E402
from env.fs_env import FastSlowEnv  # noqa: E402
from env.residual_frontier_router import (  # noqa: E402
    inject_belief_viewpoint_node,
    select_residual_frontier_target,
)
from env.topo_community import CommunityGraph, CommunityNode  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner, _effective_comm_frontiers  # noqa: E402
from planner.mock_slow_planner import _effective_node_frontiers  # noqa: E402


def _make_boxed_map(h: int = 160, w: int = 160, wall: int = 12) -> np.ndarray:
    """Create a simple collision-free 2D room with outer walls (1) and free interior (255)."""
    gt = np.full((h, w), 255, dtype=np.uint8)
    gt[:wall, :] = 1
    gt[-wall:, :] = 1
    gt[:, :wall] = 1
    gt[:, -wall:] = 1
    # Interior partition with a doorway gap y in [60, 100]
    gt[12:58, 92:98] = 1
    gt[102:148, 92:98] = 1
    return gt


class TestDirectionBEffectiveFrontiers(unittest.TestCase):
    def test_node_effective_frontiers_honors_valid_when_raw_zeroed_by_visited(self) -> None:
        gt = _make_boxed_map()
        env = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt,
            start_position=[40, 80],
            max_steps=80,
            seed=7,
            team_roles=("RELAY", "SCOUT", "HEAVY"),
        )
        # Robot 0 has genuine residual valid frontiers in the eastern pocket
        env.robot_beliefs[0][:, :115] = gt[:, :115]
        env._sync_valid_frontiers(0, force=True)
        self.assertGreater(len(env.valid_frontiers[0]), 0)

        # Community 1: all member nodes were visited -> frontier_count=0, YET valid_frontier_count=6
        c_visited_valid = CommunityNode(
            cid=1,
            centroid=np.array([110.0, 80.0]),
            member_coords=[(105, 80)],
            area=900.0,
            frontier_count=0,
            total_utility=0.0,
            visited_ratio=1.0,
            is_cleared=True,
            last_updated_step=10,
            valid_frontier_count=6,
        )
        # Community 2: sliver-only community -> frontier_count=7, valid_frontier_count=0
        c_sliver_only = CommunityNode(
            cid=2,
            centroid=np.array([50.0, 40.0]),
            member_coords=[(50, 40)],
            area=900.0,
            frontier_count=7,
            total_utility=14.0,
            visited_ratio=0.0,
            is_cleared=False,
            last_updated_step=10,
            valid_frontier_count=0,
        )
        # Community 0: robot current community, completely empty
        c_curr = CommunityNode(
            cid=0,
            centroid=np.array([40.0, 80.0]),
            member_coords=[(40, 80)],
            area=900.0,
            frontier_count=0,
            total_utility=0.0,
            visited_ratio=1.0,
            is_cleared=True,
            last_updated_step=10,
            valid_frontier_count=0,
        )
        cg = CommunityGraph(
            nodes={0: c_curr, 1: c_visited_valid, 2: c_sliver_only},
            adj={0: {1: 70.0, 2: 45.0}, 1: {0: 70.0}, 2: {0: 45.0}},
            node_to_cid={(40, 80): 0, (105, 80): 1, (50, 40): 2},
        )
        env.topo_managers[0].community_graph = cg
        env.topo_managers[0].communities = cg.nodes

        # Direction B: visited community with real valid frontiers must be > 0, sliver stays 0
        self.assertEqual(env._node_effective_frontiers(0, c_visited_valid, cg.nodes), 6)
        self.assertEqual(env._node_effective_frontiers(0, c_sliver_only, cg.nodes), 0)

        # Fallback target selection must route to community 1, not self-loop on curr=0
        seq, mp = env._pick_explore_fallback(0, cg, (40.0, 80.0))
        self.assertEqual(seq, [1])
        self.assertGreaterEqual(len(mp), 1)

    def test_planners_honor_valid_frontier_count_over_zeroed_raw_frontier_count(self) -> None:
        comms = {
            0: {"cid": 0, "centroid": (40.0, 80.0), "frontier_count": 0, "valid_frontier_count": 0, "visited_ratio": 1.0, "has_heavy_only": False},
            1: {"cid": 1, "centroid": (110.0, 80.0), "frontier_count": 0, "valid_frontier_count": 5, "visited_ratio": 1.0, "has_heavy_only": False},
            2: {"cid": 2, "centroid": (60.0, 40.0), "frontier_count": 9, "valid_frontier_count": 0, "visited_ratio": 0.2, "has_heavy_only": False},
        }
        self.assertEqual(_effective_node_frontiers(comms, 1, valid_fr=5), 5)
        self.assertEqual(_effective_node_frontiers(comms, 2, valid_fr=5), 0)
        self.assertEqual(_effective_comm_frontiers(comms[1], True), 5)
        self.assertEqual(_effective_comm_frontiers(comms[2], True), 0)

        # Verify LLM prompt text renders f5 for cid 1 (NOT f0 / omitted)
        planner = LLMSlowPlanner()
        cg = {
            "nodes": comms,
            "edges": {0: {1: 70.0, 2: 45.0}, 1: {0: 70.0}, 2: {0: 45.0}},
        }
        msgs = planner.build_messages(
            self_state={
                "robot_id": 0,
                "curr_cid": 0,
                "own_pos": (40.0, 80.0),
                "step": 50,
                "valid_fr": 5,
            },
            community_graph=cg,
            teammate_beliefs=[],
            reflection_memories=[],
        )
        user_msg = msgs[1]["content"]
        self.assertIn("1? d7 f5", user_msg)
        self.assertNotIn("2? d4 f9", user_msg)


class TestDirectionCDynamicViewpointAndZeroGT(unittest.TestCase):
    def test_on_demand_belief_viewpoint_fallback_and_zero_gt_invariance(self) -> None:
        gt_a = _make_boxed_map(h=180, w=200, wall=12)
        gt_b = gt_a.copy()
        # Mutate UNEXPLORED ground truth region x>=150 completely differently
        gt_b[20:160, 155:185] = 1

        env_a = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt_a,
            start_position=[40, 90],
            max_steps=80,
            seed=11,
            team_roles=("RELAY", "SCOUT", "HEAVY"),
        )
        env_b = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt_b,
            start_position=[40, 90],
            max_steps=80,
            seed=11,
            team_roles=("RELAY", "SCOUT", "HEAVY"),
        )
        for env in (env_a, env_b):
            env.robot_beliefs[0][:] = 127
            env.robot_beliefs[0][:, :130] = gt_a[:, :130]
            env.robot_positions[0] = np.array([50, 90], dtype=np.int64)
            env._sync_valid_frontiers(0, force=True)

        self.assertGreater(len(env_a.valid_frontiers[0]), 0)
        cand_h1_a = select_residual_frontier_target(env_a, 0, allow_belief_free_fallback=False)
        cand_h1_b = select_residual_frontier_target(env_b, 0, allow_belief_free_fallback=False)
        self.assertEqual(cand_h1_a.get("target_xy"), cand_h1_b.get("target_xy"))
        self.assertEqual(cand_h1_a.get("source"), cand_h1_b.get("source"))

        # Even if all graph candidates were already tried & failed -> on-demand H1b activates!
        gg = env_a.graph_generators[0]
        coords = np.asarray(gg.node_coords, dtype=np.int64).reshape(-1, 2)
        tried_all = {(int(p[0]), int(p[1])): 2 for p in coords}
        cand_h1b = select_residual_frontier_target(
            env_a,
            0,
            allow_belief_free_fallback=True,
            visited_vp_memory=tried_all,
            max_graph_retries=1,
        )
        self.assertTrue(cand_h1b["has_candidate"])
        self.assertEqual(cand_h1b["source"], "belief_free_viewpoint")
        tx, ty = cand_h1b["target_xy"]
        self.assertEqual(int(env_a.robot_beliefs[0][int(round(ty)), int(round(tx))]), 255)
        self.assertGreaterEqual(len(cand_h1b["path"]), 2)

        # Injection respects Robot_Belief==255 and grows graph nodes safely
        n_before = len(gg.global_graph_nodes)
        added = inject_belief_viewpoint_node(env_a, 0, (tx, ty))
        self.assertTrue(added)
        self.assertGreaterEqual(len(gg.global_graph_nodes), n_before)

    def test_residual_router_activates_on_stall_inside_fs_env(self) -> None:
        gt = _make_boxed_map(h=180, w=200, wall=12)
        env = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt,
            start_position=[40, 90],
            max_steps=80,
            seed=5,
            team_roles=("RELAY", "SCOUT", "HEAVY"),
            enable_residual_router=True,
        )
        env.robot_beliefs[0][:, :130] = gt[:, :130]
        env._sync_valid_frontiers(0, force=True)
        env.step_count = 30
        env._residual_zero_gain_streak[0] = 14
        env._update_communities_and_slow_plans(apply_host_portal=False)
        p0 = env.current_plans[0]
        self.assertIsNotNone(p0)
        self.assertEqual(p0.reason_summary, "residual_vf_router")
        self.assertTrue(env.anchor_b_from_first[0])
        self.assertGreaterEqual(len(p0.macro_path), 1)
        obs = env.prepare_step_observations()
        self.assertFalse(env.anchor_b_from_first[0])
        self.assertGreater(float(np.max(obs[0]["node_features_raw"][:, 4])), 0.0)


class TestDirectionFAck7RecallClosure(unittest.TestCase):
    def test_ack7_packet_propagates_closure_to_unconfirmed_peer(self) -> None:
        gt = _make_boxed_map()
        env = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt,
            start_position=[40, 80],
            max_steps=80,
            seed=3,
            team_roles=("RELAY", "SCOUT", "HEAVY"),
            enable_ack7_recall_closure=True,
        )
        env.host_confirmed = [True, False, False]
        env.recall_received = [False, True, False]
        env.stand_down = [False, True, False]
        env.step_count = 40

        self.assertFalse(env._check_decentralized_done())
        # Peer 1 emits ANOMALY_RECALL_ACK(7), Peer 2 receives it -> Peer 2 enters stand_down & closes!
        env._handle_received_recall_packet(2, 1, {"anomaly_flag": ANOMALY_RECALL_ACK}, 40.0, 80.0)
        self.assertTrue(env.peer_recall_confirmed[2][1])
        self.assertTrue(env.recall_received[2])
        self.assertTrue(env.stand_down[2])
        self.assertFalse(env.host_confirmed[2])
        self.assertIsNotNone(env.recall_source_anchor[2])
        self.assertTrue(env._check_decentralized_done())
        self.assertTrue(any(ev.get("event") == "recall_received_via_ack7" for ev in env.events_log))

    def test_ack7_ablation_flag_preserves_legacy_behavior_when_disabled(self) -> None:
        gt = _make_boxed_map()
        env = FastSlowEnv(
            n_agent=3,
            ground_truth_array=gt,
            start_position=[40, 80],
            max_steps=80,
            seed=3,
            team_roles=("RELAY", "SCOUT", "HEAVY"),
            enable_ack7_recall_closure=False,
        )
        env.host_confirmed = [True, False, False]
        env.recall_received = [False, True, False]
        env._handle_received_recall_packet(2, 1, {"anomaly_flag": ANOMALY_RECALL_ACK}, 40.0, 80.0)
        self.assertTrue(env.peer_recall_confirmed[2][1])
        self.assertFalse(env.recall_received[2])


if __name__ == "__main__":
    unittest.main()
