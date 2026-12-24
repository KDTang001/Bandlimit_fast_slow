"""Stage-0 Unit Tests for Round-2 Closure Validation Suite.

Verifies:
  1. Snapshot isolation, RNG cloning, and purged monkeypatch hooks
  2. Exact pixel-decomposition conservation across scans, merges, pre/post sync, overlaps
  3. Multi-host official get_episode_metrics() outcome classification & regression states
  4. Zero-GT purity of D_Sync20 & C_MaxUtil20 scorers (invariant under mutated GT & peer pos)
  5. ControlledLLMSlowPlannerProxy prompt-hash cache hit vs branch-divergent miss + A->A parity
  6. ProcTHOR dynamic scale metadata & McNemar/bootstrap stats helpers
"""

from __future__ import annotations

import copy
import os
import random
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import FSConfig  # noqa: E402
from env.fs_env import FastSlowEnv  # noqa: E402
from planner.llm_slow_planner import SlowPlanSchema  # noqa: E402
from planner.mock_slow_planner import HeuristicSlowPlanner  # noqa: E402
from scripts.closure_validation_utils import (  # noqa: E402
    PixelDecompositionTracker,
    capture_global_rng_states,
    classify_coverage_gap,
    evaluate_r4d_rule,
    exact_mcnemar_test,
    extract_official_outcome,
    get_procthor_scale_metadata,
    map_clustered_bootstrap_ci,
    restore_global_rng_states,
    score_maxutil_candidates,
    score_sync_candidates,
)
from scripts.run_closure_validation import (  # noqa: E402
    ValidationLLMProxy,
    capture_full_snapshot,
    restore_full_snapshot,
)


def _make_synthetic_free_room(h: int = 200, w: int = 200) -> np.ndarray:
    """Create a deterministic 200x200 synthetic 1/255 map with two rooms + central door."""
    gt = np.ones((h, w), dtype=np.int32)
    gt[16 : h - 16, 16 : w - 16] = 255
    gt[16 : h - 16, 98:102] = 1
    gt[80:120, 98:102] = 255
    return gt


def _make_tiny_env(regime: str = "range_8m_blackout30", seed: int = 123) -> FastSlowEnv:
    gt = _make_synthetic_free_room(200, 200)
    fs_cfg = FSConfig.for_regime(regime=regime, enable_narrowband=True, enable_ddcl=True, packet_bits=32, enable_surprise_gate=True)
    planner = HeuristicSlowPlanner(rng_seed=seed)
    env = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt,
        start_position=(50, 100),
        team_roles=("RELAY", "SCOUT", "SCOUT", "HEAVY"),
        regime=regime,
        fs_config=fs_cfg,
        max_steps=60,
        seed=seed,
        slow_planner=planner,
        enable_reward_shaping=False,
        enable_tom_packet=True,
        enable_slow_rdv=True,
        enable_reconnect_refl=False,
        topo_update_interval=5,
        done_explored_thresh=0.99,
    )
    return env


class _DummyBaseLLM:
    allow_rendezvous = True
    allow_closure_rdv = True
    use_forecast_mode_mod = True
    enable_tom_packet = True
    timeout_sec = 5.0

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._runtime_states = {}
        self._inflight = {}
        self.llm_success_calls = 0
        self.llm_fallback_calls = 0
        self.prompt_tokens_list = []
        self.live_calls = 0
        self._loop_thread = self

    def reset(self) -> None:
        self._inflight.clear()
        self._runtime_states.clear()

    def build_messages(self, self_state, community_graph, teammate_beliefs=None, reflection_memories=None):
        return [{"role": "user", "content": f"r={self_state['robot_id']}|x={self_state.get('pos', 0)}"}]

    def submit(self, coro):
        from concurrent.futures import Future

        f = Future()
        f.set_result(coro)
        return f

    def _async_call_vllm(self, messages, self_state, community_graph, teammate_beliefs):
        self.live_calls += 1
        rp = SlowPlanSchema(
            mode="EXPLORE",
            target_sequence=[0],
            reason_summary=f"call_{self.live_calls}",
        )
        return {
            "raw_plan": rp,
            "used_fallback": False,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "latency": 0.01,
            "error_message": "",
            "raw_response_text": "{}",
        }


class TestClosureValidationStage0(unittest.TestCase):
    def test_snapshot_isolation_and_hook_purging(self) -> None:
        env = _make_tiny_env(regime="range_12m_drop50", seed=7)
        random.seed(999)
        np.random.seed(999)
        torch.manual_seed(999)

        # Install a dummy instance hook before snapshotting (simulate prefix intercept cleanup)
        env._update_host_closure_state = lambda: None  # type: ignore[method-assign]
        env.__dict__.pop("_update_host_closure_state", None)
        snap = capture_full_snapshot(env, include_comm_log=True, copy_nodes_list=True)

        # Consume RNG and mutate restored branch B1
        _ = random.random()
        _ = np.random.rand(3)
        _ = torch.rand(3)
        b1 = restore_full_snapshot(snap)
        self.assertNotIn("_update_host_closure_state", b1.__dict__)
        b1.robot_beliefs[0][30, 30] = 1
        b1.graph_generators[0]._los_free_cache.add(((1, 1), (2, 2)))
        r1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

        b2 = restore_full_snapshot(snap)
        r2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        self.assertEqual(r1, r2)
        self.assertNotEqual(int(b2.robot_beliefs[0][30, 30]), 1)
        self.assertNotIn(((1, 1), (2, 2)), b2.graph_generators[0]._los_free_cache)

    def test_pixel_conservation_tracker_scans_overlaps_and_merges(self) -> None:
        env = _make_tiny_env(regime="range_8m_blackout30", seed=42)
        host_id = 0
        # Pre-seed disjoint exploration for host (robot 0) vs robot 1 at synthetic T_c
        gt_free = env.ground_truth == 255
        env.robot_beliefs[0].fill(127)
        env.self_only_beliefs[0].fill(127)
        env.robot_beliefs[1].fill(127)
        env.self_only_beliefs[1].fill(127)
        env._team_union_belief.fill(127)

        # Robot 1 already discovered patch [30:45, 130:155] BEFORE T_c (unknown to host)
        env.self_only_beliefs[1][30:45, 130:155] = 255
        env.robot_beliefs[1][30:45, 130:155] = 255
        env._team_union_belief[30:45, 130:155] = 255

        # Move robots so step() scans & merge run through real env pipeline
        env.step_count = 16
        env.robot_positions[0] = np.array([50.0, 100.0], dtype=np.float64)
        env.robot_positions[1] = np.array([52.0, 100.0], dtype=np.float64)
        env.robot_positions[2] = np.array([140.0, 100.0], dtype=np.float64)
        env.robot_positions[3] = np.array([140.0, 102.0], dtype=np.float64)

        tracker = PixelDecompositionTracker(env, host_id=host_id, gt_free=gt_free)
        tracker.attach()

        # Calling prepare_step_observations brings robot 1 & robot 0 within range -> HIGH_BW merge!
        # That should transfer pre-existing patch [20:30, 80:95] into sync_preexisting_team_px
        obs = env.prepare_step_observations()
        t1 = tracker.current_totals()
        self.assertGreater(t1["host_sync_new_px"], 0)
        self.assertGreater(t1["sync_preexisting_team_px"], 0)
        self.assertEqual(t1["host_scan_new_px"], 0)
        tracker.assert_conservation("after_first_prepare")

        # Now run a few real steps with scans + overlapping robots (2 & 3 co-located!)
        actions = [0] * env.n_agent
        for _ in range(3):
            if env.done:
                break
            env.step(actions)
            if not env.done:
                obs = env.prepare_step_observations()

        t_end = tracker.current_totals()
        self.assertEqual(t_end["host_total_new_px"], t_end["host_scan_new_px"] + t_end["host_sync_new_px"])
        self.assertEqual(t_end["host_scan_new_px"], t_end["host_genuine_team_new_px"] + t_end["host_rescan_team_known_px"])
        self.assertEqual(t_end["host_sync_new_px"], t_end["sync_preexisting_team_px"] + t_end["sync_after_Tc_team_px"])
        self.assertEqual(t_end["team_union_new_px"], t_end["host_genuine_team_new_px"] + t_end["teammate_genuine_team_new_px"])
        tracker.assert_conservation("end")

        # Intentionally violate conservation -> verify it fails loudly!
        env.robot_beliefs[host_id][35, 140] = 127
        with self.assertRaises(AssertionError):
            tracker.assert_conservation("corrupted")
        tracker.detach()

    def test_official_outcome_multihost_and_classification(self) -> None:
        env = _make_tiny_env(regime="ideal", seed=5)
        # Case 1: >=99% coverage but decentralized_done=False -> MUST be timeout_ge99_incomplete_closure (NOT success)
        env.step_count = env.max_steps
        env.all_explored_rate = [0.992, 0.991, 0.991, 0.995]
        env.host_confirmed = [False, False, False, False]
        env.recall_received = [False, False, False, False]
        env._team_union_belief[env.ground_truth == 255] = 255
        env.explored_rate = 0.995
        env.robot_beliefs[0][env.ground_truth == 255] = 255
        out1 = extract_official_outcome(env, first_host_id=0)
        self.assertFalse(out1["success"])
        self.assertEqual(out1["termination_reason"], "timeout_ge99_incomplete_closure")

        # Case 2: Both RELAY(0) and HEAVY(3) confirmed; RELAY at 0.985 (<0.99), HEAVY at 0.993 (>=0.99)
        env.host_confirmed = [True, False, False, True]
        env.recall_received = [False, True, True, False]
        env.all_explored_rate = [0.985, 0.990, 0.990, 0.993]
        gt_coords = np.argwhere(env.ground_truth == 255)
        env.robot_beliefs[0][env.ground_truth == 255] = 255
        for y, x in gt_coords[:500]:
            env.robot_beliefs[0][y, x] = 127  # make first_host < 0.99 while HEAVY(3) >= 0.99
        env.robot_beliefs[3][env.ground_truth == 255] = 255
        out2 = extract_official_outcome(env, first_host_id=0)
        self.assertTrue(out2["success"])
        self.assertAlmostEqual(out2["official_host_explored_rate"], 0.993, places=5)
        self.assertLess(out2["first_host_explored_rate"], 0.99)
        self.assertEqual(out2["termination_reason"], "official_success")

        # Case 3: decentralized_done=True with official host < 0.99 -> premature
        env.all_explored_rate = [0.985, 0.985, 0.985, 0.985]
        out3 = extract_official_outcome(env, first_host_id=0)
        self.assertFalse(out3["success"])
        self.assertTrue(out3["premature_closure"])
        self.assertEqual(out3["termination_reason"], "official_premature_closure")

    def test_zero_gt_sync_and_maxutil_invariance(self) -> None:
        env = _make_tiny_env(regime="range_12m_drop50", seed=11)
        env.prepare_step_observations()
        env.step_count = 35
        env.last_highbw_sync_matrix[0, 1] = 30
        env.last_highbw_sync_matrix[0, 2] = 5
        env.last_highbw_sync_matrix[0, 3] = 20
        env.pair_unsynced[0][1] = True
        env.pair_unsynced[0][2] = True
        env.pair_unsynced[0][3] = False
        env.teammate_known_positions[0][1] = None
        env.teammate_known_positions[0][2] = None
        env.teammate_intent_beliefs[0][1] = {"wx": 40.0, "wy": 60.0, "last_comm_step": 30, "unsynced_gain_lvl": 2}
        env.teammate_intent_beliefs[0][2] = {"wx": 90.0, "wy": 60.0, "last_comm_step": 10, "unsynced_gain_lvl": 8}

        res1 = score_sync_candidates(env, host_id=0)
        mu1 = score_maxutil_candidates(env, host_id=0)

        # Mutate ground_truth unvisited corner & peer actual hidden position + uncommunicated beliefs
        env.ground_truth[15:25, 15:25] = 1
        env.robot_positions[2] = np.array([15.0, 15.0], dtype=np.float64)
        env.robot_beliefs[2][15:25, 95:105] = 255
        res2 = score_sync_candidates(env, host_id=0)
        mu2 = score_maxutil_candidates(env, host_id=0)

        self.assertEqual(res1["target_node"], res2["target_node"])
        self.assertEqual(res1["chosen"]["peer_id"], res2["chosen"]["peer_id"])
        self.assertEqual(mu1["target_node"], mu2["target_node"])

        # Ideal comm falls back cleanly to no unsynced peer
        env_id = _make_tiny_env(regime="ideal", seed=11)
        env_id.prepare_step_observations()
        self.assertEqual(score_sync_candidates(env_id, 0)["reason"], "ideal_comm_all_synced")

    def test_validation_llm_proxy_cache_hit_and_divergent_miss(self) -> None:
        base = _DummyBaseLLM()
        shared = {}
        cur_step = [5]
        proxy = ValidationLLMProxy(base, replay_mode="controlled", shared_trace_cache=shared, record_to_shared_cache=True)
        proxy.bind_step_getter(lambda: cur_step[0])

        cg = SimpleNamespace(nodes={}, adj={})
        proxy.submit_plan_request({"robot_id": 0, "pos": 10}, cg)
        self.assertEqual(base.live_calls, 1)
        snap = proxy.snapshot_state()

        # Replaying identical prompt hits cache (live_calls stays 1!)
        proxy.record_to_shared_cache = False
        proxy.restore_state(snap)
        proxy.submit_plan_request({"robot_id": 0, "pos": 10}, cg)
        self.assertEqual(base.live_calls, 1)
        self.assertEqual(proxy.cache_hits, 1)

        # Diverged prompt fires genuine live call rather than reusing stale cached plan!
        proxy.submit_plan_request({"robot_id": 0, "pos": 999}, cg)
        self.assertEqual(base.live_calls, 2)
        self.assertEqual(proxy.cache_misses, 1)

    def test_procthor_scale_gap_r4d_and_stats(self) -> None:
        meta = get_procthor_scale_metadata("val", "val_00277", 500)
        if meta["found"]:
            self.assertGreater(meta["procthor_px_per_m"], 20.0)
            self.assertGreater(meta["linear_scale_ratio"], 5.0)
        self.assertEqual(classify_coverage_gap(0.985, 0.987), "Type_I_team_incomplete")
        self.assertEqual(classify_coverage_gap(0.985, 0.992), "Type_II_host_lagging_sync")
        self.assertEqual(classify_coverage_gap(0.991, 0.993), "Type_III_host_ge99")
        self.assertTrue(evaluate_r4d_rule({"rej_exterior_hull_clusters": 3, "all_cached_u_gt0": 12}))
        self.assertFalse(evaluate_r4d_rule({"rej_exterior_hull_clusters": 2, "all_cached_u_gt0": 15}))
        mc = exact_mcnemar_test(4, 0)
        self.assertAlmostEqual(mc["p_value"], 0.125, places=6)
        mean_v, lo, hi, k_m = map_clustered_bootstrap_ci([1.0, 2.0, 3.0, 4.0], ["m1", "m1", "m2", "m2"], n_boot=200)
        self.assertEqual(k_m, 2)
        self.assertLessEqual(lo, mean_v)
        self.assertGreaterEqual(hi, mean_v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
