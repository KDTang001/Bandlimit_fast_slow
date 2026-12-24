"""Unit & integration tests for Round-3 Incomplete Closure Audit & Counterfactuals."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from env.topo_community import extract_valid_frontiers  # noqa: E402
from scripts.timeout_audit_utils import (  # noqa: E402
    ALL_14_TIMEOUT_SPECS,
    CONTROL_NORMAL_SPECS,
    CONTROL_PREMATURE_SPECS,
    CONTROL_RECALL_TIMEOUT_SPECS,
    CONTROL_REGRESSION_SPECS,
    CounterfactualInterventionController,
    EpisodeAuditRecorder,
    EpisodeMilestoneTracker,
    FrontierClusterTracker,
    PRIORITY1_TIMEOUT_SPECS,
    PRIORITY2_TIMEOUT_SPECS,
    ResidualFrontierVerifier,
    audit_snapshot_full,
    capture_audit_snapshot,
    classify_episode_outcome,
    restore_audit_snapshot,
    select_residual_frontier_target_zero_gt,
)


def _has_igraph() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
        return True
    except ImportError:
        return False


def _make_synthetic_gt_room(size: int = 160) -> np.ndarray:
    """Create a 160x160 two-room map (1=wall, 255=free) separated by a wall with doorway."""
    gt = np.ones((size, size), dtype=np.int32)
    gt[12:size - 12, 12:size - 12] = 255
    # Partition wall down the middle at x=80 with doorway y in [70..94]
    gt[12:70, 78:84] = 1
    gt[94:size - 12, 78:84] = 1
    return gt


class TestTimeoutAuditCoreLogic(unittest.TestCase):
    def test_cohort_counts_and_specificity(self) -> None:
        self.assertEqual(len(PRIORITY1_TIMEOUT_SPECS), 4)
        self.assertEqual(len(PRIORITY2_TIMEOUT_SPECS), 10)
        self.assertEqual(len(ALL_14_TIMEOUT_SPECS), 14)
        self.assertGreaterEqual(len(CONTROL_NORMAL_SPECS), 8)
        self.assertEqual(len(CONTROL_PREMATURE_SPECS), 3)
        self.assertEqual(len(CONTROL_RECALL_TIMEOUT_SPECS), 2)
        self.assertEqual(len(CONTROL_REGRESSION_SPECS), 1)
        recall_sids = {s[2] for s in CONTROL_RECALL_TIMEOUT_SPECS}
        self.assertEqual(recall_sids, {24, 28})

    def test_cluster_tracker_spatial_lifecycle(self) -> None:
        tracker = FrontierClusterTracker(robot_id=0, map_h=120, map_w=120, resolution=4)
        # Cluster around (60, 60): 8 pixels -> 4x4 grid around (15, 15)
        pts_a = np.array([[58 + i * 4, 58] for i in range(4)], dtype=np.int32)
        m1 = tracker.update(step=10, valid_fr_xy=pts_a, community_nodes=None, self_scan_new_px=0, sync_new_px=0)
        self.assertEqual(len(m1), 1)
        tid1 = m1[0]

        # Self-scan revealed free pixels but cluster survived
        m2 = tracker.update(step=11, valid_fr_xy=pts_a + 2, community_nodes=None, self_scan_new_px=25, sync_new_px=0)
        self.assertEqual(m2[0], tid1)
        self.assertEqual(tracker.tracks[tid1]["survived_after_self_scan_count"], 1)

        # Disappears temporarily
        m3 = tracker.update(step=12, valid_fr_xy=np.zeros((0, 2), dtype=np.int32), community_nodes=None, self_scan_new_px=0, sync_new_px=0)
        self.assertEqual(len(m3), 0)
        self.assertTrue(tracker.tracks[tid1]["ever_disappeared"])

        # Reappears at nearby coordinates after teammate sync!
        m4 = tracker.update(step=15, valid_fr_xy=pts_a, community_nodes=None, self_scan_new_px=0, sync_new_px=40)
        self.assertEqual(m4[0], tid1)
        self.assertEqual(tracker.tracks[tid1]["reappeared_count"], 1)
        self.assertEqual(tracker.tracks[tid1]["reappeared_after_sync_count"], 1)

    def test_residual_verifier_fsm_transitions(self) -> None:
        belief = np.full((120, 120), 255, dtype=np.uint8)
        belief[:8, :] = 1
        belief[:, :8] = 1
        belief[8:44, 60:112] = 127
        vf, _, _ = extract_valid_frontiers(belief)
        self.assertGreater(len(vf), 0)

        fsm = ResidualFrontierVerifier(robot_id=0, visits_to_deactivate=2, revisit_dist_px=22.0)
        centroid = (float(np.mean(vf[:, 0])), float(np.mean(vf[:, 1])))
        ck = fsm.cluster_key(centroid)
        vp = (40.0, 26.0)

        # Step 1: active -> verifying, first visit with 0 new scan -> stay verifying
        s1 = fsm.update(step=20, belief=belief, valid_fr_xy=vf, own_pos=vp, target_xy=vp, sync_new_px=0, scan_new_px=0)
        self.assertEqual(fsm.states[ck]["state"], "VERIFYING")
        self.assertEqual(s1["inactive_clusters"], 0)

        # Leave and revisit once more with 0 gain -> transitions to TEMPORARILY_INACTIVE
        fsm.update(step=21, belief=belief, valid_fr_xy=vf, own_pos=(10.0, 80.0), target_xy=vp, sync_new_px=0, scan_new_px=0)
        s2 = fsm.update(step=25, belief=belief, valid_fr_xy=vf, own_pos=vp, target_xy=vp, sync_new_px=0, scan_new_px=0)
        self.assertEqual(fsm.states[ck]["state"], "TEMPORARILY_INACTIVE")
        self.assertEqual(s2["inactive_clusters"], 1)
        self.assertEqual(s2["executable_vf"], 0)

        # Sync arrives -> reactivates cleanly!
        s3 = fsm.update(step=28, belief=belief, valid_fr_xy=vf, own_pos=(10.0, 80.0), target_xy=None, sync_new_px=30, scan_new_px=0)
        self.assertEqual(fsm.states[ck]["state"], "REACTIVATED")
        self.assertEqual(s3["inactive_clusters"], 0)
        self.assertGreater(s3["executable_vf"], 0)


@unittest.skipUnless(_has_igraph(), "FastSlowEnv integration tests require igraph/leidenalg")
class TestFastSlowEnvIntegration(unittest.TestCase):
    def _make_env(self, max_steps: int = 80):
        from env.fs_env import FastSlowEnv
        gt = _make_synthetic_gt_room(160)
        env = FastSlowEnv(
            n_agent=2,
            ground_truth_array=gt,
            start_position=[40, 80],
            regime="ideal",
            max_steps=max_steps,
            seed=123,
            team_roles=["RELAY", "SCOUT"],
            done_explored_thresh=0.99,
            topo_update_interval=5,
            record_history=True,
        )
        return env

    def test_outcome_classification_ack_not_required_and_milestones_null(self) -> None:
        env = self._make_env(max_steps=50)
        env.prepare_step_observations(policy_net=None, device="cpu")
        ms = EpisodeMilestoneTracker(env, start_step=0)
        env.step_count = 50
        env.host_confirmed = [True, False]
        env.recall_received = [False, True]  # peer received RECALL, even WITHOUT ACK!
        env.peer_recall_confirmed = [[False, False], [True, False]]  # host 0 hasn't got ACK!
        env.all_explored_rate = [0.995, 0.995]
        env.explored_rate = 0.995
        ms.update(env)
        d_ms = ms.to_dict()
        # Milestones never crossed in real simulation except final step checks
        self.assertIsNone(d_ms["T_first_zero_valid_frontier"])

        res = classify_episode_outcome(env)
        # Formal _check_decentralized_done does NOT require ACK!
        self.assertEqual(res["outcome_class"], "official_success")
        self.assertTrue(res["decentralized_done"])

        # Case: no host confirmed at timeout -> no_host_confirmation_timeout
        env.host_confirmed = [False, False]
        env.recall_received = [False, False]
        res_to = classify_episode_outcome(env)
        self.assertEqual(res_to["outcome_class"], "no_host_confirmation_timeout")
        self.assertIsNone(res_to["steps_to_host_closure"])

        # Case: host confirmed, peer NOT recall_received at timeout -> post_confirmation_recall_timeout
        env.host_confirmed = [True, False]
        env.recall_received = [False, False]
        res_rec = classify_episode_outcome(env)
        self.assertEqual(res_rec["outcome_class"], "post_confirmation_recall_timeout")

    def test_f3_f8_and_f7_audit_plus_zero_gt_isolation(self) -> None:
        env = self._make_env(max_steps=120)
        env.prepare_step_observations(policy_net=None, device="cpu")

        # Create explicit visited-zeroed scenario on robot 0:
        # Mark left room explored in belief, leave right room unexplored beyond doorway,
        # and mark ALL graph nodes of robot 0 visited so cached utility == 0!
        b = env.robot_beliefs[0]
        b[12:148, 12:78] = 255
        b[12:70, 78:84] = 1
        b[94:148, 78:84] = 1
        b[68:96, 76:86] = 255  # doorway open
        b[12:148, 86:148] = 127  # right room still unexplored (GT has free 255!)
        env.frontiers[0] = env._sync_valid_frontiers(0, force=True)
        # Re-update graph cleanly then mark all nodes visited
        env.graph_generators[0].update_decentralized_graph(
            own_pos=env.robot_positions[0],
            robot_belief=b,
            frontiers=env.valid_frontiers[0],
            known_teammate_positions=[None, None],
            step=10,
        )
        gg0 = env.graph_generators[0]
        for ni, c in enumerate(gg0.node_coords):
            pt = (int(c[0]), int(c[1]))
            gg0.visited_nodes_set.add(pt)
            gg0.node_utility[ni] = 0.0
            if ni < len(gg0.nodes_list):
                gg0.nodes_list[ni].set_visited()
        env._update_topo_for_robot(0)

        # Offline audit must detect visited_masking_valid_fr_cnt > 0 and Level-1/3 viewpoint -> F3 + F8
        aud = audit_snapshot_full(env, case_id="synth", trial_id=1, step_tag="test")
        r0_sum = aud["robot_summaries"][0]
        self.assertGreater(r0_sum["valid_frontier_count"], 0)
        self.assertEqual(r0_sum["all_cached_u_gt0"], 0)
        self.assertGreater(r0_sum["visited_masking_valid_fr_cnt"], 0)

        r0_cls = [c for c in aud["cluster_rows"] if c["robot_id"] == 0]
        self.assertGreater(len(r0_cls), 0)
        self.assertIn(r0_cls[0]["primary_f_code"], ("F1", "F2", "F3"))
        self.assertGreater(r0_cls[0]["pocket_gt_free_px"], 100)

        # Zero-GT poisoning invariance test for select_residual_frontier_target_zero_gt
        cand_clean = select_residual_frontier_target_zero_gt(env, robot_id=0, allow_belief_free_fallback=True)
        self.assertTrue(cand_clean["has_candidate"])

        # Poison all GT & team fields -> online Zero-GT selector MUST produce identical output!
        snap = capture_audit_snapshot(env)
        env_poison = restore_audit_snapshot(snap)
        env_poison.ground_truth = np.ones_like(env_poison.ground_truth)
        env_poison._team_union_belief = np.ones_like(env_poison._team_union_belief)
        env_poison.all_explored_rate = [0.0, 0.0]
        env_poison.robot_beliefs[1][:] = 127
        cand_poison = select_residual_frontier_target_zero_gt(env_poison, robot_id=0, allow_belief_free_fallback=True)
        self.assertEqual(cand_clean["target_xy"], cand_poison["target_xy"])
        self.assertEqual(cand_clean["source"], cand_poison["source"])
        self.assertEqual(len(cand_clean["path"]), len(cand_poison["path"]))

        # Snapshot parity test: modifying clone A must not affect clone B
        env_b = restore_audit_snapshot(snap)
        env_poison.host_confirmed[0] = True
        self.assertFalse(env_b.host_confirmed[0])

    def test_f7_pseudo_frontier_classification(self) -> None:
        env = self._make_env(max_steps=80)
        env.prepare_step_observations(policy_net=None, device="cpu")
        # Reveal EVERY GT free pixel (including whole right room), leaving an unrevealed
        # unknown pocket STRICTLY inside solid outer wall zone (where ground_truth == 1)
        b = env.robot_beliefs[0]
        b[12:148, 12:148] = np.where(env.ground_truth[12:148, 12:148] == 255, 255, b[12:148, 12:148])
        # Carve an interior-looking 127 pocket inside a wall region adjacent to explored free?
        # Even simpler: keep upper-right corner [12:40, 120:148] unknown while poisoning ONLY our offline copy's GT there to all walls (1)
        env.ground_truth[12:44, 116:148] = 1
        b[12:44, 116:148] = 127
        env._sync_valid_frontiers(0, force=True)
        if len(env.valid_frontiers[0]) > 0:
            aud = audit_snapshot_full(env, case_id="synth_f7", trial_id=1, step_tag="test_f7")
            r0_cls = [c for c in aud["cluster_rows"] if c["robot_id"] == 0]
            self.assertGreater(len(r0_cls), 0)
            self.assertEqual(r0_cls[0]["pocket_gt_free_px"], 0)
            self.assertEqual(r0_cls[0]["primary_f_code"], "F7")

    def test_h1_vs_h1b_controller_isolation_and_viewpoint_injection(self) -> None:
        env = self._make_env(max_steps=120)
        env.step_count = 60
        env.prepare_step_observations(policy_net=None, device="cpu")
        b = env.robot_beliefs[0]
        # Place free corridor up to (82, 82) with partition wall blocking graph LOS to unexplored (125, 45)
        b[12:148, 12:78] = 255
        b[12:70, 78:84] = 1
        b[94:148, 78:84] = 1
        b[68:96, 76:110] = 255
        b[12:68, 92:148] = 127
        env._sync_valid_frontiers(0, force=True)
        # Keep existing uniform/global nodes strictly on left side x <= 68 so H1 cannot see right corner cleanly
        gg0 = env.graph_generators[0]
        gg0.uniform_points = gg0.uniform_points[gg0.uniform_points[:, 0] <= 66].copy()
        gg0.global_graph_nodes = [p for p in gg0.global_graph_nodes if int(p[0]) <= 66]
        gg0.update_decentralized_graph(
            own_pos=env.robot_positions[0],
            robot_belief=b,
            frontiers=env.frontiers[0],
            known_teammate_positions=[None, None],
            step=60,
        )
        orig_uni_shape = gg0.uniform_points.shape

        snap = capture_audit_snapshot(env)
        env_h1 = restore_audit_snapshot(snap)
        c_h1 = CounterfactualInterventionController(env_h1, strategy="H1_ResidualTarget", stall_step_min=50, stall_streak_thresh=5)
        c_h1.attach()
        env_h1._update_communities_and_slow_plans(apply_host_portal=True)
        c_h1.detach()

        env_h1b = restore_audit_snapshot(snap)
        c_h1b = CounterfactualInterventionController(env_h1b, strategy="H1b_BeliefViewpoint", stall_step_min=50, stall_streak_thresh=5)
        c_h1b.attach()
        env_h1b._update_communities_and_slow_plans(apply_host_portal=True)
        c_h1b.detach()

        # Baseline snapshot & H1 uniform_points must remain untouched!
        self.assertEqual(env.graph_generators[0].uniform_points.shape, orig_uni_shape)
        self.assertEqual(env_h1.graph_generators[0].uniform_points.shape, orig_uni_shape)
        self.assertGreater(c_h1b.telemetry["target_select_count"], 0)
        if c_h1b.telemetry["h1b_injected_nodes"] > 0:
            self.assertGreater(env_h1b.graph_generators[0].uniform_points.shape[0], orig_uni_shape[0])

    def test_cf_branch_handles_legacy_snap_meta_without_map_name(self) -> None:
        from unittest import mock
        from scripts.run_timeout_audit import _resolve_meta_map_name, _run_cf_branch_from_snap

        env = self._make_env(max_steps=5)
        env.step_count = 3
        env.prepare_step_observations(policy_net=None, device="cpu")
        snap = capture_audit_snapshot(env, include_comm_log=True, copy_nodes_list=True)
        # Intentionally omit "map_name" to mirror older portable snapshots
        legacy_meta = {
            "case_id": "Ours_range_25m_s16_test_00045",
            "cohort_tag": "test",
            "config": "Ours",
            "regime": "range_25m",
            "seed_idx": 16,
            "building_split": "test",
            "house_id": "test_00045",
            "n_agent": 2,
            "max_steps": 5,
            "trial_id": 1,
        }
        self.assertEqual(_resolve_meta_map_name(legacy_meta), "test_00045")
        with tempfile.TemporaryDirectory() as tmpd, mock.patch("scripts.run_timeout_audit.choose_actions", return_value=[0, 0]):
            row = _run_cf_branch_from_snap(
                snap=snap,
                snap_meta=legacy_meta,
                snap_key="legacy_test_snap",
                strategy="H0_Original",
                policy_net=None,
                proxy=None,
                replay_mode="controlled",
                save_spatial_dir=tmpd,
            )
            self.assertEqual(row["map_name"], "test_00045")
            self.assertTrue(os.path.isfile(os.path.join(tmpd, "legacy_test_snap__STRAT_H0_Original.npz")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
