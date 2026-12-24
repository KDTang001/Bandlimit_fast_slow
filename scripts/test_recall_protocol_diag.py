"""Unit tests for Section 8 RecallProtocolHook isolation and semantics."""

import os
import sys
import types
import unittest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.fs_config import ROLE_SPECS  # noqa: E402
from env.comm_channel import ANOMALY_RECALL_ACK  # noqa: E402
from scripts.run_recall_protocol_diag import RecallProtocolHook  # noqa: E402


class _FakeEnv:
    def __init__(self) -> None:
        self.n_agent = 3
        self.step_count = 250
        self.host_confirmed = [False, False, True]
        self.recall_received = [True, False, False]
        self.stand_down = [True, False, False]
        self.recall_source_anchor = [(0.0, 0.0), None, None]
        self.peer_recall_confirmed = [
            [False, False, True],
            [False, False, False],
            [True, False, False],
        ]
        self.role_specs = [
            ROLE_SPECS["RELAY"],
            ROLE_SPECS["SCOUT"],
            ROLE_SPECS["HEAVY"],
        ]
        self.topo_managers = [
            types.SimpleNamespace(community_graph="cg0"),
            types.SimpleNamespace(community_graph="cg1"),
            types.SimpleNamespace(community_graph="cg2"),
        ]
        self.robot_positions = [(10.0, 20.0), (50.0, 60.0), (100.0, 120.0)]
        self.events_log = []
        self.sweep_calls = []

    def _get_unacked_recall_peers(self, rid: int):
        return [k for k in range(self.n_agent) if k != rid and not self.peer_recall_confirmed[rid][k]]

    def _manage_host_recall_sweep(self, rid, cg, pos_xy, unacked):
        self.sweep_calls.append((rid, pos_xy, list(unacked)))
        return True

    def _handle_received_recall_packet(self, robot_id, sender_id, pkt_dict, wx, wy):
        if int(pkt_dict.get("anomaly_flag", 0)) == ANOMALY_RECALL_ACK:
            self.peer_recall_confirmed[robot_id][sender_id] = True

    def _update_communities_and_slow_plans(self, *args, **kwargs):
        return "updated"


class TestRecallProtocolHook(unittest.TestCase):
    def test_ack7_original_vs_closure(self) -> None:
        env0 = _FakeEnv()
        h0 = RecallProtocolHook(env0, "Recall_Original")
        h0.attach()
        env0._handle_received_recall_packet(1, 0, {"anomaly_flag": ANOMALY_RECALL_ACK}, 10.0, 20.0)
        self.assertFalse(env0.recall_received[1])
        self.assertEqual(h0.stats["ack7_triggered_recalls"], 0)
        h0.detach()

        env1 = _FakeEnv()
        h1 = RecallProtocolHook(env1, "Recall_Ack7_Closure")
        h1.attach()
        env1._handle_received_recall_packet(1, 0, {"anomaly_flag": ANOMALY_RECALL_ACK}, 10.0, 20.0)
        self.assertTrue(env1.recall_received[1])
        self.assertTrue(env1.stand_down[1])
        self.assertEqual(h1.stats["ack7_triggered_recalls"], 1)
        h1.detach()

    def test_active_relay_keeps_relay_mobile(self) -> None:
        env2 = _FakeEnv()
        h2 = RecallProtocolHook(env2, "Recall_Ack7_ActiveRelay")
        h2.attach()
        out = env2._update_communities_and_slow_plans()
        self.assertEqual(out, "updated")
        self.assertFalse(env2.stand_down[0])
        self.assertEqual(env2.sweep_calls, [(0, (10.0, 20.0), [1])])
        h2.detach()


if __name__ == "__main__":
    unittest.main()
