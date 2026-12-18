"""Core Task 1+ unit tests for ProcTHOR-10K Fast-Slow semantic upgrades.

Covers:
  (a) Role specs, ScenarioDirectives, constants, and 32-bit semantic micro-packets
  (b) Zero god's-eye quantize_known_free invariance
  (c) Bresenham through-wall / shield RF attenuation
  (d) Single-hop RELAY narrowband packet + F^co bridging & ping-pong prevention
  (e) Surprise-gated narrowband TX, immediate anomaly flush, and blackout recovery
"""

import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.fs_config import (  # noqa: E402
    DEFAULT_TEAM_ROLES_4,
    DEFAULT_TEAM_ROLES_5,
    NODE_INPUT_DIM,
    ROLE_SPECS,
    SCENARIO_DIRECTIVES,
    SEMANTIC_NODE_INPUT_DIM,
    SURPRISE_HEARTBEAT_STEPS,
    WALL_ATTEN_PX,
    CommConfig,
    RobotRoleSpec,
    ScenarioDirective,
    get_comm_config,
)
from env.comm_channel import (  # noqa: E402
    ANOMALY_BLOCKED_HEAVY,
    ANOMALY_DEEP_WING,
    ANOMALY_FRONTIERS_CLEARED,
    ANOMALY_HEAVY_RF_SHIELD,
    ANOMALY_MISSION_COMPLETE_RECALL,
    ANOMALY_NONE,
    ANOMALY_RECALL_ACK,
    ANOMALY_STALL_NEED_ASSIST,
    MODE_CLOSURE_RDV,
    MODE_EXPLORE,
    MODE_RENDEZVOUS,
    CommChannel,
    IntentPacket32Bit,
    decode_packet,
    decode_semantic_packet,
    encode_packet,
    encode_semantic_packet,
    quantize_known_free,
)


def test_role_specs_directives_and_ruling_constants():
    # Ruling #1 (Task 5 atomic promotion): NODE_INPUT_DIM == SEMANTIC_NODE_INPUT_DIM == 11
    assert NODE_INPUT_DIM == 11
    assert SEMANTIC_NODE_INPUT_DIM == 11
    assert WALL_ATTEN_PX == 14.0
    assert SURPRISE_HEARTBEAT_STEPS == 8

    assert set(ROLE_SPECS.keys()) == {"RELAY", "SCOUT", "HEAVY"}
    for name, spec in ROLE_SPECS.items():
        assert isinstance(spec, RobotRoleSpec)
        assert spec.name == name

    assert ROLE_SPECS["RELAY"].speed_mult == pytest.approx(0.85)
    assert ROLE_SPECS["RELAY"].rf_bonus_db == pytest.approx(12.0)
    assert ROLE_SPECS["RELAY"].clearance == "heavy"
    assert ROLE_SPECS["RELAY"].rf_bonus_px > 0.0

    assert ROLE_SPECS["SCOUT"].speed_mult == pytest.approx(1.25)
    assert ROLE_SPECS["SCOUT"].rf_bonus_db == pytest.approx(-6.0)
    assert ROLE_SPECS["SCOUT"].clearance == "light"
    assert ROLE_SPECS["SCOUT"].rf_bonus_px < 0.0

    assert ROLE_SPECS["HEAVY"].speed_mult == pytest.approx(1.0)
    assert ROLE_SPECS["HEAVY"].rf_bonus_db == pytest.approx(0.0)
    assert ROLE_SPECS["HEAVY"].clearance == "heavy"
    assert ROLE_SPECS["HEAVY"].rf_bonus_px == pytest.approx(0.0)

    assert len(DEFAULT_TEAM_ROLES_4) == 4
    assert {"RELAY", "SCOUT", "HEAVY"}.issubset(set(DEFAULT_TEAM_ROLES_4))
    assert len(DEFAULT_TEAM_ROLES_5) == 5
    assert {"RELAY", "SCOUT", "HEAVY"}.issubset(set(DEFAULT_TEAM_ROLES_5))

    assert set(SCENARIO_DIRECTIVES.keys()) == {"A", "B", "C"}
    for key, directive in SCENARIO_DIRECTIVES.items():
        assert isinstance(directive, ScenarioDirective)
        assert directive.directive_id == key
        assert len(directive.instruction) > 20

    # Ruling #3: CommConfig defaults remain backward-compatible (24 bits)
    assert CommConfig().packet_bits == 24
    assert get_comm_config("range_25m").packet_bits == 24
    assert get_comm_config("range_25m", packet_bits=32).packet_bits == 32


def test_semantic_packet_32bit_roundtrip_and_bounds():
    assert MODE_EXPLORE == 0
    assert MODE_RENDEZVOUS == 1
    assert MODE_CLOSURE_RDV == 2
    assert (
        ANOMALY_NONE,
        ANOMALY_BLOCKED_HEAVY,
        ANOMALY_DEEP_WING,
        ANOMALY_HEAVY_RF_SHIELD,
        ANOMALY_STALL_NEED_ASSIST,
        ANOMALY_FRONTIERS_CLEARED,
    ) == (0, 1, 2, 3, 4, 5)

    cases = [
        (0, MODE_EXPLORE, 0, 0, 0, 0, ANOMALY_NONE, 0),
        (7, MODE_CLOSURE_RDV, 63, 63, 15, 7, ANOMALY_FRONTIERS_CLEARED, 31),
        (3, MODE_RENDEZVOUS, 19, 44, 11, 5, ANOMALY_HEAVY_RF_SHIELD, 23),
        (5, MODE_CLOSURE_RDV, 42, 7, 8, 2, ANOMALY_BLOCKED_HEAVY, 14),
    ]
    for args in cases:
        raw = encode_semantic_packet(*args)
        assert isinstance(raw, bytes) and len(raw) == 4
        decoded = decode_semantic_packet(raw)
        pkt = IntentPacket32Bit(*args)
        assert pkt.to_bytes() == raw
        assert IntentPacket32Bit.from_bytes(raw) == pkt
        assert decoded == pkt.to_dict()
        assert decoded == {
            "robot_id": args[0],
            "mode": args[1],
            "qx": args[2],
            "qy": args[3],
            "unsynced_gain_lvl": args[4],
            "eta_or_stall": args[5],
            "anomaly_flag": args[6],
            "known_free_lvl": args[7],
        }

    # Out-of-range checks including reserved mode=3 (no HOLD_RELAY!)
    bad_cases = [
        (-1, 0, 0, 0, 0, 0, 0, 0),
        (8, 0, 0, 0, 0, 0, 0, 0),
        (True, 0, 0, 0, 0, 0, 0, 0),
        (0, -1, 0, 0, 0, 0, 0, 0),
        (0, 3, 0, 0, 0, 0, 0, 0),
        (0, 0, 64, 0, 0, 0, 0, 0),
        (0, 0, 0, -1, 0, 0, 0, 0),
        (0, 0, 0, 0, 16, 0, 0, 0),
        (0, 0, 0, 0, 0, 8, 0, 0),
        (0, 0, 0, 0, 0, 0, 8, 0),
        (0, 0, 0, 0, 0, 0, 0, 32),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            encode_semantic_packet(*bad)
        with pytest.raises(ValueError):
            IntentPacket32Bit(*bad)

    # Craft 4 bytes with reserved mode == 3 (bits 28..27 == 0b11)
    bad_mode_raw = (0b001 << 29) | (0b11 << 27)
    with pytest.raises(ValueError):
        decode_semantic_packet(bad_mode_raw.to_bytes(4, "big"))

    for bad_bytes in (b"\x00\x01\x02", b"\x00\x01\x02\x03\x04", "abcd"):
        with pytest.raises(ValueError):
            decode_semantic_packet(bad_bytes)  # type: ignore[arg-type]

    # Backward-compatible 24-bit packet still rejects mode=2
    pkt24 = encode_packet(1, MODE_RENDEZVOUS, 12, 34, 7, 9)
    assert len(pkt24) == 3 and decode_packet(pkt24)["mode"] == MODE_RENDEZVOUS
    with pytest.raises(ValueError):
        encode_packet(1, MODE_CLOSURE_RDV, 12, 34, 7, 9)


def test_quantize_known_free_zero_gt_invariance():
    assert quantize_known_free(0, 500 * 500) == 0
    assert quantize_known_free(-10, 500 * 500) == 0
    assert quantize_known_free(0, 0) == 0
    assert quantize_known_free(int(0.85 * 500 * 500), 500 * 500) == 31
    assert quantize_known_free(500 * 500, 500 * 500) == 31

    # Simulate two worlds with identical public canvas (500x500) & identical robot belief,
    # while hidden ground_truth outside robot belief differs drastically.
    belief_a = np.full((500, 500), 127, dtype=np.uint8)
    belief_a[20:140, 20:140] = 255
    belief_b = belief_a.copy()

    gt_a = np.full((500, 500), 255, dtype=np.uint8)
    gt_b = np.full((500, 500), 1, dtype=np.uint8)
    gt_b[20:140, 20:140] = 255  # Only scanned footprint matches

    # Packet computation strictly forbids reading gt_a/gt_b; depends only on public canvas area
    area = belief_a.shape[0] * belief_a.shape[1]
    lvl_a = quantize_known_free(int(np.count_nonzero(belief_a == 255)), area)
    lvl_b = quantize_known_free(int(np.count_nonzero(belief_b == 255)), area)
    assert lvl_a == lvl_b
    assert 0 < lvl_a < 31
    assert gt_a.sum() != gt_b.sum()

    pkt_a = encode_semantic_packet(0, MODE_EXPLORE, 10, 10, 4, 2, ANOMALY_NONE, lvl_a)
    pkt_b = encode_semantic_packet(0, MODE_EXPLORE, 10, 10, 4, 2, ANOMALY_NONE, lvl_b)
    assert pkt_a == pkt_b


def test_bresenham_through_wall_and_shield_attenuation():
    # range_12m_drop50 -> high_bw_range_px = 48.0 px
    ch = CommChannel(regime="range_12m_drop50", n_agents=4, map_shape=(120, 120), seed=17)

    # Vertical thick wall at x in [57, 63), y in [40, 110); top corridor y < 40 is open hallway.
    rf_grid = np.zeros((120, 120), dtype=np.float32)
    rf_grid[40:110, 57:63] = 2.0  # 1 wall crossing (14 px) + 6 * 2.0 shield (12 px) = +26 px

    # Pair (0, 1) in open hallway at exact Euclidean distance 40.0 px -> HIGH_BW
    # Pair (2, 3) across wall at exact Euclidean distance 40.0 px -> d_eff = 66.0 > 48.0 -> NOT HIGH_BW
    positions = [
        (40.0, 20.0),
        (80.0, 20.0),
        (40.0, 75.0),
        (80.0, 75.0),
    ]
    beliefs = []
    for idx in range(4):
        b = np.full((120, 120), 127, dtype=np.uint8)
        b[idx * 20 : idx * 20 + 10, 10:20] = 255
        beliefs.append(b)

    res = ch.step_communicate(
        step=0,
        positions=positions,
        beliefs=beliefs,
        rf_attenuation_grid=rf_grid,
        robot_roles=["HEAVY", "HEAVY", "HEAVY", "HEAVY"],
    )

    assert res.link_states[0][1] == "HIGH_BW"
    assert res.link_states[1][0] == "HIGH_BW"
    assert res.link_states[2][3] != "HIGH_BW"
    assert res.link_states[3][2] != "HIGH_BW"
    assert res.delta_m_matrix[0, 1] == 100
    assert res.delta_m_matrix[2, 3] == 0
    assert res.rssi_matrix[0][1] == 3
    assert res.rssi_matrix[2][3] < 3
    assert int(np.count_nonzero(res.merged_beliefs[0] != 127)) == 200
    assert int(np.count_nonzero(res.merged_beliefs[2] != 127)) == 100

    # Role RF bonus check: RELAY (+24 px) + HEAVY (0 px) -> -12 px effective relief,
    # overcoming a moderate 1-wall crossing (14 px) at d_euc = 44 px (44 + 14 - 12 = 46 <= 48),
    # whereas two SCOUTs (-12 px each -> +12 px penalty) fail at same Euclidean distance.
    wall_only = np.zeros((120, 120), dtype=bool)
    wall_only[40:110, 59:61] = True  # single thin wall -> +14 px
    ch_role = CommChannel(regime="range_12m_drop50", n_agents=2, map_shape=(120, 120), seed=5)
    b0 = np.full((120, 120), 127, dtype=np.uint8)
    b1 = np.full((120, 120), 127, dtype=np.uint8)
    res_rh = ch_role.step_communicate(
        step=0,
        positions=[(38.0, 75.0), (82.0, 75.0)],  # d_euc = 44.0
        beliefs=[b0, b1],
        rf_attenuation_grid=wall_only,
        robot_roles=["RELAY", "HEAVY"],
    )
    res_ss = ch_role.step_communicate(
        step=0,
        positions=[(38.0, 75.0), (82.0, 75.0)],
        beliefs=[b0, b1],
        rf_attenuation_grid=wall_only,
        robot_roles=["SCOUT", "SCOUT"],
    )
    assert res_rh.link_states[0][1] == "HIGH_BW"
    assert res_ss.link_states[0][1] != "HIGH_BW"

    # Explicit agent_clearance_rf_px override & ideal regime wall immunity
    res_ov = ch_role.step_communicate(
        step=0,
        positions=[(38.0, 75.0), (82.0, 75.0)],
        beliefs=[b0, b1],
        rf_attenuation_grid=wall_only,
        agent_clearance_rf_px=[24.0, 0.0],
    )
    assert res_ov.link_states[0][1] == "HIGH_BW"

    ch_ideal = CommChannel(regime="ideal", n_agents=2, map_shape=(120, 120), seed=5)
    res_ideal = ch_ideal.step_communicate(
        step=0,
        positions=[(38.0, 75.0), (82.0, 75.0)],
        beliefs=[b0, b1],
        rf_attenuation_grid=rf_grid,
        robot_roles=["SCOUT", "SCOUT"],
    )
    assert res_ideal.link_states[0][1] == "HIGH_BW"



def test_relay_one_hop_forwarding_and_no_double_relay_pingpong():
    # Chain topology with heavy bunker shielding separating non-adjacent agents:
    #   0 (SCOUT) --NB-- 1 (RELAY) --NB-- 2 (RELAY) --NB-- 3 (HEAVY)
    # Adjacent distances = 60 px in range_8m_blackout30 (step=35 -> non-blackout, high_bw=32 px).
    # Heavy shielding placed cleanly between non-adjacent pairs keeps direct (0,2), (0,3), (1,3) OFFLINE.
    ch = CommChannel(regime="range_8m_blackout30", n_agents=4, map_shape=(300, 300), seed=11)
    positions = [
        (40.0, 150.0),   # 0: SCOUT
        (100.0, 150.0),  # 1: RELAY (60 px from 0)
        (160.0, 150.0),  # 2: RELAY (60 px from 1, 120 px from 0)
        (220.0, 150.0),  # 3: HEAVY (60 px from 2, 120 px from 1, 180 px from 0)
    ]
    # Add mild walls between (0, 1)? No, keep (0,1), (1,2), (2,3) clean NARROWBAND,
    # and check: 120 px with SCOUT (-12) + RELAY (+24) -> d_eff=114 > 3.5*32=112 -> probabilistic/heavy shield!
    # Put thick concrete bunker strips ONLY on upper arc or wait: collinear points cross intermediate segments.
    # Instead place them in a shallow zigzag where non-adjacent chords pass through concrete shield blocks!
    positions = [
        (40.0, 60.0),    # 0: SCOUT
        (100.0, 60.0),   # 1: RELAY (d=60 to 0)
        (100.0, 130.0),  # 2: RELAY (d=70 to 1)
        (160.0, 130.0),  # 3: HEAVY (d=60 to 2)
    ]
    rf_grid = np.zeros((220, 220), dtype=np.float32)
    # Diagonal shield pillars blocking (0,2), (1,3), (0,3) while keeping (0,1), (1,2), (2,3) clear:
    rf_grid[80:115, 55:85] = 8.0   # cuts (0,2) and (0,3) heavily (> 5 * 32 = 160 px)
    rf_grid[80:115, 118:148] = 8.0  # cuts (1,3) heavily (> 5 * 32 = 160 px)

    beliefs = [np.full((220, 220), 127, dtype=np.uint8) for _ in range(4)]
    pkts = [
        encode_semantic_packet(i, MODE_EXPLORE, 10 + i * 5, 20 + i, 3 + i, 1, ANOMALY_NONE, 5 + i)
        for i in range(4)
    ]
    f_vecs = [np.full(32, -0.5 + 0.3 * i, dtype=np.float32) for i in range(4)]

    for st in range(32, 42):  # Outside blackout [0..29] of period 45
        res = ch.step_communicate(
            step=st,
            positions=positions,
            beliefs=beliefs,
            intent_packets=pkts,
            f_co_vectors=f_vecs,
            rf_attenuation_grid=rf_grid,
            robot_roles=["SCOUT", "RELAY", "RELAY", "HEAVY"],
        )
        # Direct links only along the 3 chain edges
        assert res.link_states[0][1] == "NARROWBAND"
        assert res.link_states[1][2] == "NARROWBAND"
        assert res.link_states[2][3] == "NARROWBAND"
        assert res.link_states[0][2] == "OFFLINE"
        assert res.link_states[0][3] == "OFFLINE"
        assert res.link_states[1][3] == "OFFLINE"

        # 1-hop relay bridges (0 <-> 2 via 1) and (1 <-> 3 via 2)
        assert res.effective_link_states[2][0] == "RELAY_1HOP"
        assert res.effective_link_states[0][2] == "RELAY_1HOP"
        assert res.effective_link_states[3][1] == "RELAY_1HOP"
        assert res.effective_link_states[1][3] == "RELAY_1HOP"

        assert 0 in res.relayed_packets[2] and 0 in res.received_packets[2]
        assert res.relayed_packets[2][0]["robot_id"] == 0
        assert res.relayed_packets[2][0]["relayed_via"] == 1
        assert res.relayed_packets[2][0]["hop_delay"] == 1
        assert 0 in res.relayed_f_co[2] and 0 in res.received_f_co[2]
        assert res.relayed_f_co[2][0].shape == (32,)

        # Strictly 1-hop: 2 MUST NOT re-forward 0's relayed packet to 3 (and 1 MUST NOT re-forward 3 to 0)
        assert 0 not in res.received_packets[3] and 0 not in res.relayed_packets[3]
        assert 3 not in res.received_packets[0] and 3 not in res.relayed_packets[0]
        assert res.effective_link_states[3][0] == "OFFLINE"

        # Two connected RELAY units never bounce packets back to sender or self
        for rx in range(4):
            assert rx not in res.received_packets[rx]
            assert rx not in res.relayed_packets[rx]
            for sender, pdict in res.relayed_packets[rx].items():
                assert pdict["robot_id"] == sender
                assert pdict["hop_delay"] == 1

        # Exact bounded forward count: 4 directed 1-hop pairs ((0->2, 2->0 via 1) and (1->3, 3->1 via 2))
        assert res.step_bits["num_relayed_forwards"] == 4


def test_surprise_gating_suppression_anomaly_flush_and_blackout_recovery():
    # (a) Steady suppression within 8 steps + heartbeat flush at step 8
    ch = CommChannel(regime="range_25m", n_agents=2, map_shape=(300, 300), enable_ddcl=False, seed=3)
    pos_nb = [(20.0, 20.0), (180.0, 20.0)]  # > 100 px -> NARROWBAND
    beliefs = [np.full((300, 300), 127, dtype=np.uint8) for _ in range(2)]

    pkt0_base = encode_semantic_packet(0, MODE_EXPLORE, 10, 12, 3, 2, ANOMALY_NONE, 4)
    pkt1_base = encode_semantic_packet(1, MODE_EXPLORE, 50, 50, 2, 1, ANOMALY_NONE, 6)

    res0 = ch.step_communicate(
        step=0, positions=pos_nb, beliefs=beliefs, intent_packets=[pkt0_base, pkt1_base], surprise_gate=True
    )
    assert res0.step_bits["narrowband_packet_bits"] == 64
    assert 0 in res0.received_packets[1] and 1 in res0.received_packets[0]

    # Steps 1..7: identical (and step 4 tests known_free_lvl +1 within <=1 tolerance) -> 0 packet bits
    for st in range(1, 8):
        kf0 = 5 if st >= 4 else 4
        p0 = encode_semantic_packet(0, MODE_EXPLORE, 10, 12, 3, 2, ANOMALY_NONE, kf0)
        res_s = ch.step_communicate(
            step=st, positions=pos_nb, beliefs=beliefs, intent_packets=[p0, pkt1_base], surprise_gate=True
        )
        assert res_s.step_bits["narrowband_packet_bits"] == 0
        assert res_s.step_bits["narrowband_bits"] == 0
        assert res_s.received_packets[0] == {} and res_s.received_packets[1] == {}

    # Step 8: 8-step heartbeat ceiling fires immediately
    p0_hb = encode_semantic_packet(0, MODE_EXPLORE, 10, 12, 3, 2, ANOMALY_NONE, 5)
    res8 = ch.step_communicate(
        step=8, positions=pos_nb, beliefs=beliefs, intent_packets=[p0_hb, pkt1_base], surprise_gate=True
    )
    assert res8.step_bits["narrowband_packet_bits"] == 64
    assert 0 in res8.received_packets[1]

    # (b) Immediate flush on anomaly_flag change (ANOMALY_FRONTIERS_CLEARED) at step 10 (< 8 steps)
    res9 = ch.step_communicate(
        step=9, positions=pos_nb, beliefs=beliefs, intent_packets=[p0_hb, pkt1_base], surprise_gate=True
    )
    assert res9.step_bits["narrowband_packet_bits"] == 0

    p0_anom = encode_semantic_packet(0, MODE_EXPLORE, 10, 12, 3, 2, ANOMALY_FRONTIERS_CLEARED, 5)
    res10 = ch.step_communicate(
        step=10, positions=pos_nb, beliefs=beliefs, intent_packets=[p0_anom, pkt1_base], surprise_gate=True
    )
    assert res10.step_bits["narrowband_packet_bits"] == 32  # Only robot 0 flushes; robot 1 suppressed
    assert res10.received_packets[1][0]["anomaly_flag"] == ANOMALY_FRONTIERS_CLEARED
    assert 1 not in res10.received_packets[0]

    # (c) Review Focus #5: anomaly change DURING short OFFLINE pocket (< 8 steps) MUST NOT be dropped
    ch_wall = CommChannel(regime="range_8m_blackout30", n_agents=2, map_shape=(200, 200), enable_ddcl=False, seed=7)
    pos_open = [(20.0, 20.0), (80.0, 20.0)]  # 60 px -> NARROWBAND outside blackout
    rf_block = np.zeros((200, 200), dtype=np.float32)
    rf_block[:, 45:55] = 15.0  # > 150 px extra loss -> OFFLINE across x in [45,55)
    b_small = [np.full((200, 200), 127, dtype=np.uint8) for _ in range(2)]

    # Step 30 (outside blackout [0..29]): open NARROWBAND initial TX
    p_init = encode_semantic_packet(0, MODE_EXPLORE, 5, 5, 1, 1, ANOMALY_NONE, 2)
    p1_init = encode_semantic_packet(1, MODE_EXPLORE, 15, 5, 1, 1, ANOMALY_NONE, 2)
    r30 = ch_wall.step_communicate(
        step=30, positions=pos_open, beliefs=b_small, intent_packets=[p_init, p1_init], surprise_gate=True
    )
    assert r30.link_states[1][0] == "NARROWBAND" and 0 in r30.received_packets[1]

    # Steps 31..33: OFFLINE behind concrete block while robot 0 hits ANOMALY_BLOCKED_HEAVY
    p_blk = encode_semantic_packet(0, MODE_EXPLORE, 5, 5, 1, 1, ANOMALY_BLOCKED_HEAVY, 2)
    for st in (31, 32, 33):
        r_off = ch_wall.step_communicate(
            step=st,
            positions=pos_open,
            beliefs=b_small,
            intent_packets=[p_blk, p1_init],
            rf_attenuation_grid=rf_block,
            surprise_gate=True,
        )
        assert r_off.link_states[1][0] == "OFFLINE"
        assert r_off.step_bits["narrowband_packet_bits"] == 0

    # Step 34 (only 4 steps since step 30, < 8): emerges back to NARROWBAND -> MUST flush anomaly immediately!
    r34 = ch_wall.step_communicate(
        step=34, positions=pos_open, beliefs=b_small, intent_packets=[p_blk, p1_init], surprise_gate=True
    )
    assert r34.link_states[1][0] == "NARROWBAND"
    assert 0 in r34.received_packets[1]
    assert r34.received_packets[1][0]["anomaly_flag"] == ANOMALY_BLOCKED_HEAVY

    # (d) Review Focus #5: prolonged blackout (>= 8 steps OFFLINE) flushes immediately upon NARROWBAND reconnect
    # Steps 35..43 unchanged while OFFLINE (step 43 - step 34 = 9 >= 8)
    for st in range(35, 44):
        r_blk = ch_wall.step_communicate(
            step=st,
            positions=pos_open,
            beliefs=b_small,
            intent_packets=[p_blk, p1_init],
            rf_attenuation_grid=rf_block,
            surprise_gate=True,
        )
        assert r_blk.link_states[1][0] == "OFFLINE"

    # Step 44 (blackout period=45, duration=30 -> 44 still open window): reconnects NARROWBAND
    r44 = ch_wall.step_communicate(
        step=44, positions=pos_open, beliefs=b_small, intent_packets=[p_blk, p1_init], surprise_gate=True
    )
    assert r44.link_states[1][0] == "NARROWBAND"
    assert 0 in r44.received_packets[1]
    assert r44.step_bits["narrowband_packet_bits"] == 64

    # (e) Partial prolonged OFFLINE in 3-agent setup: 0 talks NB to 1 while 2 is shielded OFFLINE for 10 steps;
    # when 2 reconnects NB at step 10, 2 receives 0's packet immediately without exceeding heartbeat ceiling.
    ch3 = CommChannel(regime="range_25m", n_agents=3, map_shape=(300, 300), enable_ddcl=False, seed=13)
    pos3 = [(20.0, 20.0), (150.0, 20.0), (20.0, 160.0)]  # All pairwise > 100 px -> NARROWBAND when unshielded
    rf_shield_2 = np.zeros((300, 300), dtype=np.float32)
    rf_shield_2[80:110, :] = 15.0  # Cuts (0,2) and (1,2) (> 350+ px), leaves (0,1) open NARROWBAND
    b3 = [np.full((300, 300), 127, dtype=np.uint8) for _ in range(3)]
    pkts3 = [
        encode_semantic_packet(0, MODE_EXPLORE, 5, 5, 2, 1, ANOMALY_NONE, 3),
        encode_semantic_packet(1, MODE_EXPLORE, 30, 5, 2, 1, ANOMALY_NONE, 3),
        encode_semantic_packet(2, MODE_EXPLORE, 5, 35, 2, 1, ANOMALY_NONE, 3),
    ]
    for st in range(10):
        r_p = ch3.step_communicate(
            step=st,
            positions=pos3,
            beliefs=b3,
            intent_packets=pkts3,
            rf_attenuation_grid=rf_shield_2,
            surprise_gate=True,
        )
        assert r_p.link_states[2][0] == "OFFLINE"
        assert r_p.link_states[1][0] == "NARROWBAND"

    r_reconn = ch3.step_communicate(
        step=10,
        positions=pos3,
        beliefs=b3,
        intent_packets=pkts3,
        rf_attenuation_grid=None,
        surprise_gate=True,
    )
    assert r_reconn.link_states[2][0] == "NARROWBAND"
    assert 0 in r_reconn.received_packets[2]
    assert 1 in r_reconn.received_packets[2]


def test_recall_32bit_codes_surprise_bypass_and_relay_forwarding():
    # (a) 32-bit (4-byte) roundtrip for ANOMALY_MISSION_COMPLETE_RECALL (6) and ANOMALY_RECALL_ACK (7)
    assert ANOMALY_MISSION_COMPLETE_RECALL == 6
    assert ANOMALY_RECALL_ACK == 7

    for code in (ANOMALY_MISSION_COMPLETE_RECALL, ANOMALY_RECALL_ACK):
        raw = encode_semantic_packet(0, MODE_CLOSURE_RDV, 21, 43, 5, 3, code, 29)
        assert isinstance(raw, bytes) and len(raw) == 4
        dec = decode_semantic_packet(raw)
        assert dec["anomaly_flag"] == code
        assert dec["mode"] == MODE_CLOSURE_RDV
        assert IntentPacket32Bit.from_bytes(raw).anomaly_flag == code

    # (b) Surprise-gate bypass for anomaly_flag >= 6 in range_12m_drop50 with heartbeat=8
    # Peer 1 receives step 0 TX (recording last_tx_state[0] at step=0); peer 2 is shielded
    # on steps 0..1 and comes online at step 2 (steps_since=2 < 8).
    pos_3 = [(40.0, 100.0), (110.0, 100.0), (40.0, 175.0)]  # all pairs > 48 px -> NARROWBAND/OFFLINE
    beliefs_3 = [np.full((300, 300), 127, dtype=np.uint8) for _ in range(3)]
    rf_shield_p2 = np.zeros((300, 300), dtype=np.float32)
    rf_shield_p2[130:155, :] = 15.0  # cuts (0,2) and (1,2) -> guaranteed OFFLINE on steps 0..1

    for recall_code in (ANOMALY_MISSION_COMPLETE_RECALL, ANOMALY_RECALL_ACK):
        # Deterministic seed where link_states[1][0] == "NARROWBAND" on step 0 and
        # link_states[2][0] == "NARROWBAND" on step 2 under range_12m_drop50 (drop_prob=0.5)
        ch = CommChannel(
            regime="range_12m_drop50",
            n_agents=3,
            map_shape=(300, 300),
            enable_ddcl=False,
            surprise_heartbeat_steps=8,
            seed=2,
        )
        p0 = encode_semantic_packet(0, MODE_CLOSURE_RDV, 12, 18, 4, 2, recall_code, 28)
        p1 = encode_semantic_packet(1, MODE_EXPLORE, 30, 18, 3, 1, ANOMALY_NONE, 10)
        p2 = encode_semantic_packet(2, MODE_EXPLORE, 12, 42, 3, 1, ANOMALY_NONE, 10)

        res0 = ch.step_communicate(
            step=0,
            positions=pos_3,
            beliefs=beliefs_3,
            intent_packets=[p0, p1, p2],
            rf_attenuation_grid=rf_shield_p2,
            surprise_gate=True,
        )
        assert res0.link_states[1][0] == "NARROWBAND"
        assert res0.link_states[2][0] == "OFFLINE"
        assert res0.received_packets[1][0]["anomaly_flag"] == recall_code

        ch.step_communicate(
            step=1,
            positions=pos_3,
            beliefs=beliefs_3,
            intent_packets=[p0, p1, p2],
            rf_attenuation_grid=rf_shield_p2,
            surprise_gate=True,
        )

        res2 = ch.step_communicate(
            step=2,
            positions=pos_3,
            beliefs=beliefs_3,
            intent_packets=[p0, p1, p2],
            rf_attenuation_grid=None,
            surprise_gate=True,
        )
        assert res2.link_states[2][0] == "NARROWBAND"
        assert 0 in res2.received_packets[2]
        assert res2.received_packets[2][0]["anomaly_flag"] == recall_code

    # Confirm anomaly_flag <= 5 still throttles within heartbeat window (unchanged behavior)
    ch_5 = CommChannel(
        regime="range_12m_drop50",
        n_agents=3,
        map_shape=(300, 300),
        enable_ddcl=False,
        surprise_heartbeat_steps=8,
        seed=2,
    )
    p0_5 = encode_semantic_packet(0, MODE_EXPLORE, 12, 18, 4, 2, ANOMALY_FRONTIERS_CLEARED, 28)
    p1_b = encode_semantic_packet(1, MODE_EXPLORE, 30, 18, 3, 1, ANOMALY_NONE, 10)
    p2_b = encode_semantic_packet(2, MODE_EXPLORE, 12, 42, 3, 1, ANOMALY_NONE, 10)
    ch_5.step_communicate(
        step=0, positions=pos_3, beliefs=beliefs_3, intent_packets=[p0_5, p1_b, p2_b],
        rf_attenuation_grid=rf_shield_p2, surprise_gate=True,
    )
    ch_5.step_communicate(
        step=1, positions=pos_3, beliefs=beliefs_3, intent_packets=[p0_5, p1_b, p2_b],
        rf_attenuation_grid=rf_shield_p2, surprise_gate=True,
    )
    res_5_2 = ch_5.step_communicate(
        step=2, positions=pos_3, beliefs=beliefs_3, intent_packets=[p0_5, p1_b, p2_b],
        rf_attenuation_grid=None, surprise_gate=True,
    )
    assert res_5_2.link_states[2][0] == "NARROWBAND"
    assert 0 not in res_5_2.received_packets[2]

    # (c) 1-hop RELAY forwarding of ANOMALY_MISSION_COMPLETE_RECALL (6) and ANOMALY_RECALL_ACK (7)
    # to an OFFLINE 2-hop peer with hop_delay == 1, even across repeated steps under surprise_gate=True.
    ch_rel = CommChannel(
        regime="range_8m_blackout30",
        n_agents=3,
        map_shape=(220, 220),
        enable_ddcl=False,
        surprise_heartbeat_steps=8,
        seed=11,
    )
    pos_rel = [(40.0, 60.0), (120.0, 60.0), (120.0, 140.0)]  # 0--80px--1--80px--2 (high_bw=32px)
    rf_diag_block = np.zeros((220, 220), dtype=np.float32)
    rf_diag_block[85:115, 65:95] = 8.0  # cuts (0,2) and (2,0) cleanly -> OFFLINE
    b_rel = [np.full((220, 220), 127, dtype=np.uint8) for _ in range(3)]
    pkt_recall = encode_semantic_packet(0, MODE_CLOSURE_RDV, 10, 15, 2, 1, ANOMALY_MISSION_COMPLETE_RECALL, 30)
    pkt_relay = encode_semantic_packet(1, MODE_EXPLORE, 30, 15, 1, 1, ANOMALY_NONE, 20)
    pkt_ack = encode_semantic_packet(2, MODE_CLOSURE_RDV, 30, 35, 2, 1, ANOMALY_RECALL_ACK, 30)

    for st in (35, 36):  # outside blackout [0..29], consecutive steps with surprise_gate=True
        res_r = ch_rel.step_communicate(
            step=st,
            positions=pos_rel,
            beliefs=b_rel,
            intent_packets=[pkt_recall, pkt_relay, pkt_ack],
            rf_attenuation_grid=rf_diag_block,
            robot_roles=["HEAVY", "RELAY", "HEAVY"],
            surprise_gate=True,
        )
        assert res_r.link_states[0][2] == "OFFLINE"
        assert res_r.link_states[2][0] == "OFFLINE"
        assert res_r.effective_link_states[2][0] == "RELAY_1HOP"
        assert res_r.effective_link_states[0][2] == "RELAY_1HOP"

        assert res_r.relayed_packets[2][0]["anomaly_flag"] == ANOMALY_MISSION_COMPLETE_RECALL
        assert res_r.relayed_packets[2][0]["relayed_via"] == 1
        assert res_r.relayed_packets[2][0]["hop_delay"] == 1
        assert res_r.received_packets[2][0]["anomaly_flag"] == ANOMALY_MISSION_COMPLETE_RECALL

        assert res_r.relayed_packets[0][2]["anomaly_flag"] == ANOMALY_RECALL_ACK
        assert res_r.relayed_packets[0][2]["relayed_via"] == 1
        assert res_r.relayed_packets[0][2]["hop_delay"] == 1
        assert res_r.received_packets[0][2]["anomaly_flag"] == ANOMALY_RECALL_ACK


def test_extract_valid_frontiers_preserves_doorways_filters_slivers_and_zero_gt():
    """Task 2: zero-GT valid frontier extraction filters slivers, keeps 20px doorways, populates valid_frontier_count."""
    import dataclasses
    import inspect
    import networkx as nx

    from env.topo_community import CommunityNode, TopoCommunityManager, extract_valid_frontiers

    # 1. Closed 400x400 room with a 3-block corner wall ray sliver -> empty valid frontiers
    closed_belief = np.full((400, 400), 127, dtype=np.uint8)
    closed_belief[96:304, 96:304] = 1      # 8px outer walls (blocks 24..75)
    closed_belief[104:296, 104:296] = 255  # explored interior (blocks 26..73)
    closed_belief[104:108, 104:116] = 127  # 3-block corner ray sliver (12x4 px)

    v_closed, n_closed, sizes_closed = extract_valid_frontiers(closed_belief)
    assert isinstance(v_closed, np.ndarray) and v_closed.shape == (0, 2)
    assert n_closed == 0
    assert sizes_closed == []

    # Also verify a 1-block wall pinhole into exterior 127 void is filtered out
    pinhole_belief = closed_belief.copy()
    pinhole_belief[200:204, 296:304] = 127
    v_pin, n_pin, sizes_pin = extract_valid_frontiers(pinhole_belief)
    assert v_pin.shape == (0, 2) and n_pin == 0 and sizes_pin == []

    # 2. Two-room 400x400 belief with 20px (5-block) doorway into unexplored 160x160 room
    door_belief = np.full((400, 400), 127, dtype=np.uint8)
    door_belief[100:300, 36:204] = 1
    door_belief[108:292, 44:196] = 255    # explored left room
    door_belief[112:288, 196:372] = 1     # unexplored right room walls
    door_belief[120:280, 204:364] = 127   # 160x160 unexplored right room interior
    door_belief[190:210, 196:204] = 127   # 20px doorway opening (even unaligned mod 4)

    v_door, n_door, sizes_door = extract_valid_frontiers(door_belief)
    assert v_door.ndim == 2 and v_door.shape[1] == 2
    assert len(v_door) >= 4
    assert n_door >= 1
    assert sum(sizes_door) == len(v_door)
    assert all(s > 0 for s in sizes_door)

    # Diagonal 20px doorway into unexplored wing is also preserved
    diag_belief = np.full((400, 400), 127, dtype=np.uint8)
    yy, xx = np.ogrid[:400, :400]
    in_bounds = (yy >= 40) & (yy < 360) & (xx >= 40) & (xx < 360)
    border = in_bounds & ((yy < 48) | (yy >= 352) | (xx < 48) | (xx >= 352))
    diag_wall = in_bounds & (np.abs((yy + xx) - 400) <= 5)
    diag_door = np.abs(yy - xx) < 15  # ~21px perpendicular opening along y=x
    diag_belief[in_bounds & (yy + xx < 400)] = 255
    diag_belief[border | (diag_wall & ~diag_door)] = 1
    v_diag, n_diag, sizes_diag = extract_valid_frontiers(diag_belief)
    assert len(v_diag) >= 4 and n_diag >= 1 and sum(sizes_diag) == len(v_diag)

    # 3. Zero-GT constraint & CommunityNode backward compatibility + population
    for fn in (extract_valid_frontiers, TopoCommunityManager.__init__, TopoCommunityManager.update):
        params = inspect.signature(fn).parameters
        assert "ground_truth" not in params
        assert "explored_rate" not in params
        assert "total_gt_free" not in params

    c_fields = [f.name for f in dataclasses.fields(CommunityNode)]
    assert c_fields[-1] == "valid_frontier_count"
    pos9 = CommunityNode(0, np.array([10.0, 10.0]), [(10, 10)], 1.0, 0, 0.0, 0.0, True, 0)
    assert pos9.valid_frontier_count == 0
    pos16 = CommunityNode(0, np.array([10.0, 10.0]), [(10, 10)], 1.0, 0, 0.0, 0.0, True, 0, "UNKNOWN", 0, 0.0, False, False, 0, 0.0)
    assert pos16.valid_frontier_count == 0

    def _build_grid_graph(bel):
        g = nx.Graph()
        pts = []
        for y in range(120, 285, 35):
            for x in range(60, 195, 35):
                if bel[y, x] == 255:
                    pts.append((x, y))
                    g.add_node((x, y))
        for i, u in enumerate(pts):
            for v in pts[i + 1 :]:
                d = float(np.hypot(u[0] - v[0], u[1] - v[1]))
                if d <= 55.0:
                    g.add_edge(u, v, dist=d, weight=1.0 / d)
        return g, np.asarray(pts, dtype=np.float64)

    g_closed, coords_closed = _build_grid_graph(closed_belief)
    tm_closed = TopoCommunityManager(robot_id=0, map_shape=(400, 400), min_communities=4, max_communities=10)
    cg_closed = tm_closed.update(
        global_graph=g_closed,
        node_coords=coords_closed,
        node_utility=None,
        robot_belief=closed_belief,
        own_pos=(180, 180),
        step=5,
    )
    assert sum(c.frontier_count for c in cg_closed.nodes.values()) > 0
    assert sum(c.valid_frontier_count for c in cg_closed.nodes.values()) == 0

    g_door, coords_door = _build_grid_graph(door_belief)
    tm_door = TopoCommunityManager(robot_id=0, map_shape=(400, 400), min_communities=4, max_communities=10)
    cg_door = tm_door.update(
        global_graph=g_door,
        node_coords=coords_door,
        node_utility=None,
        robot_belief=door_belief,
        own_pos=(165, 200),
        step=6,
    )
    assert sum(c.frontier_count for c in cg_door.nodes.values()) >= sum(
        c.valid_frontier_count for c in cg_door.nodes.values()
    )
    assert sum(c.valid_frontier_count for c in cg_door.nodes.values()) >= 4

    # 4. Non-divisible map dimensions (e.g., 41x41 with res=4): edge block centers stay in bounds
    odd_belief = np.full((41, 41), 127, dtype=np.uint8)
    odd_belief[4:36, 4:36] = 255
    odd_belief[36:41, :] = 127
    odd_belief[:, 36:41] = 127
    v_odd, n_odd, _ = extract_valid_frontiers(odd_belief)
    assert n_odd >= 1 and len(v_odd) >= 8
    assert int(np.min(v_odd[:, 0])) >= 0 and int(np.max(v_odd[:, 0])) < 41
    assert int(np.min(v_odd[:, 1])) >= 0 and int(np.max(v_odd[:, 1])) < 41


# ---------------------------------------------------------------------------
# Task 3: Decentralized Semantic Communities & 11-Dim Gated Local Graph
# ---------------------------------------------------------------------------


def _build_two_room_semantic_scene():
    """Create a 320x320 partially scanned 2-room scene with room, shield, and hazard layers."""
    import networkx as nx

    h, w = 320, 320
    # Scanned area: left CORRIDOR (x in [20, 140]), doorway/hall into right BEDROOM (x in [140, 220])
    # Unscanned area: x >= 220 (robot_belief == 127)
    belief = np.full((h, w), 127, dtype=np.uint8)
    # Outer walls around scanned box [16..225, 16..285]
    belief[16:285, 16:225] = 1
    belief[24:276, 24:220] = 255
    # Interior dividing wall at x in [136, 144], doorway open for y in [130, 170]
    belief[24:130, 136:144] = 1
    belief[170:276, 136:144] = 1
    # Unscanned right wing x >= 220 (frontiers along x=219)
    belief[:, 220:] = 127

    room_grid = np.zeros((h, w), dtype=np.uint8)
    room_grid[24:276, 24:136] = 1    # CORRIDOR
    room_grid[130:170, 136:144] = 1  # CORRIDOR doorway
    room_grid[24:276, 144:220] = 4   # BEDROOM
    room_grid[24:276, 220:300] = 7   # Unscanned UTILITY_STORAGE (must NOT leak)

    shield_grid = np.zeros((h, w), dtype=np.float32)
    shield_grid[24:130, 136:144] = 3.2  # Concrete partition wall (scanned)
    shield_grid[170:276, 136:144] = 3.2
    shield_grid[16:24, 20:140] = 2.0    # Scanned north corridor wall shield
    shield_grid[24:276, 220:300] = 9.0  # Unscanned heavy shield (must NOT leak)

    hazard_grid = np.zeros((h, w), dtype=np.uint8)
    # Debris in north corridor pocket around (60, 60)
    hazard_grid[50:70, 50:75] = 1  # HAZARD_DEBRIS_SLOW
    # Heavy-only doorway/zone in south-east bedroom pocket around (180, 220)
    hazard_grid[200:240, 165:205] = 2  # HAZARD_HEAVY_ONLY
    # Unscanned heavy-only (must NOT leak)
    hazard_grid[24:276, 220:300] = 2

    # Build connected global graph covering scanned rooms (spacing 35 px -> >= 10 nodes)
    xs = [40, 75, 110, 155, 190]
    ys = [45, 95, 150, 205, 255]
    g = nx.Graph()
    coords = []
    for y in ys:
        for x in xs:
            if belief[y, x] == 255:
                pt = (x, y)
                g.add_node(pt)
                coords.append(pt)
    for u in coords:
        for v in coords:
            if u < v:
                d = float(np.hypot(u[0] - v[0], u[1] - v[1]))
                if d <= 65.0:
                    # Do not jump across solid dividing wall at x in [136, 144]
                    if (u[0] < 136 and v[0] > 144) or (v[0] < 136 and u[0] > 144):
                        if not (130 <= u[1] <= 170 and 130 <= v[1] <= 170):
                            continue
                    g.add_edge(u, v, dist=d, weight=1.0 / max(d, 1.0))

    coords_np = np.asarray(coords, dtype=np.float64)
    return belief, room_grid, shield_grid, hazard_grid, g, coords_np


def test_task3_semantic_communities_and_11dim_feature_bounds():
    from env.graph_generator import FSGraphGenerator
    from env.topo_community import TopoCommunityManager

    belief, room_grid, shield_grid, hazard_grid, g, coords_np = _build_two_room_semantic_scene()
    # Add corridor frontier opening on north-west wall (x=24..55, y=24) so corridor_open_frontiers > 0
    belief[16:28, 35:65] = 127

    tm = TopoCommunityManager(robot_id=0, map_shape=(320, 320), min_communities=6, max_communities=12)
    cg = tm.update(
        global_graph=g,
        node_coords=coords_np,
        node_utility=None,
        robot_belief=belief,
        own_pos=(75, 150),
        step=1,
        local_room_grid=room_grid,
        local_shield_grid=shield_grid,
        local_hazard_grid=hazard_grid,
    )
    assert 6 <= len(cg.nodes) <= 12

    room_types = {cn.dominant_room_type for cn in cg.nodes.values()}
    assert "CORRIDOR" in room_types
    assert "BEDROOM" in room_types
    assert "UTILITY_STORAGE" not in room_types  # unscanned right wing must not appear

    assert any(cn.has_debris for cn in cg.nodes.values())
    assert any(cn.has_heavy_only for cn in cg.nodes.values())
    assert any(cn.mean_rf_shield > 0.0 for cn in cg.nodes.values())
    assert all(cn.known_free_m2 > 0.0 for cn in cg.nodes.values())
    for cid, cn in cg.nodes.items():
        assert cn.exit_degree == len(cg.adj.get(cid, {}))
        assert cn.corridor_open_frontiers >= 0

    corr_nodes = [cn for cn in cg.nodes.values() if cn.dominant_room_type == "CORRIDOR"]
    bed_nodes = [cn for cn in cg.nodes.values() if cn.dominant_room_type == "BEDROOM"]
    assert sum(cn.corridor_open_frontiers for cn in corr_nodes) > 0
    # Enclosed bedroom frontier touches BEDROOM (not CORRIDOR/LIVING_HALL)
    assert sum(cn.corridor_open_frontiers for cn in bed_nodes) == 0

    # 11-dim FSGraphGenerator features & bounds
    gg = FSGraphGenerator(robot_id=0, map_size=(320, 320), node_padding_size=400, node_input_dim=11)
    from env.topo_community import _extract_frontiers

    fr = _extract_frontiers(belief)
    gg.initialize_graph((75, 150), belief, fr)

    prio_cid = corr_nodes[0].cid
    for beh, expected_flag in [
        ("BACKBONE_FAST", 1.0),
        ("BALANCED_SWEEP", 0.0),
        ("THOROUGH_CLOSURE", -1.0),
    ]:
        feats_light = gg.build_node_features(
            own_pos=(75, 150),
            robot_belief=belief,
            macro_path=[(75.0, 150.0), (155.0, 150.0)],
            mode="EXPLORE",
            guidance_confidence=1.0,
            fast_behavior=beh,
            local_room_grid=room_grid,
            local_shield_grid=shield_grid,
            local_hazard_grid=hazard_grid,
            zone_priority_cids=[prio_cid],
            community_graph=cg,
            robot_clearance="light",
            reset_macro_cursor=True,
        )
        assert feats_light.shape == (len(gg.node_coords), 11)
        assert feats_light.dtype == np.float32
        assert np.isfinite(feats_light).all()
        assert np.all((feats_light[:, 8] >= -1.0) & (feats_light[:, 8] <= 1.0))
        assert np.allclose(feats_light[:, 9], expected_flag)
        assert np.all((feats_light[:, 10] >= 0.0) & (feats_light[:, 10] <= 1.0))
        assert np.any(np.isclose(feats_light[:, 8], 1.0))
        assert np.any(np.isclose(feats_light[:, 8], -1.0))
        assert float(feats_light[:, 10].max()) > 0.0

    # Under "heavy" clearance, heavy_only nodes are NOT penalized -1.0
    feats_heavy = gg.build_node_features(
        own_pos=(75, 150),
        robot_belief=belief,
        mode="EXPLORE",
        fast_behavior="BALANCED_SWEEP",
        local_room_grid=room_grid,
        local_shield_grid=shield_grid,
        local_hazard_grid=hazard_grid,
        zone_priority_cids=[prio_cid],
        community_graph=cg,
        robot_clearance="heavy",
    )
    assert not np.any(feats_heavy[:, 8] < 0.0)

    # Dynamic observation tensor width == 11
    ob = gg.build_graph_observation_tensors((75, 150), feats_heavy)
    assert ob["node_inputs"].shape == (400, 11)
    assert np.allclose(ob["node_inputs"][: ob["n_nodes"]], feats_heavy)


def test_task3_strict_sj_explore_gating_and_confidence_scaling():
    from env.graph_generator import FSGraphGenerator
    from env.topo_community import _extract_frontiers

    belief = np.full((320, 320), 1, dtype=np.uint8)
    belief[20:300, 20:300] = 255
    belief[20:300, 290:300] = 127
    fr = _extract_frontiers(belief)

    gg = FSGraphGenerator(robot_id=0, map_size=(320, 320), node_padding_size=400)
    own_pos = (60, 160)
    gg.initialize_graph(own_pos, belief, fr)

    teammate_pos = (240.0, 160.0)
    macro_path = [(60.0, 160.0), (140.0, 160.0), (220.0, 160.0)]
    big_surplus = [{"target_pos": teammate_pos, "delta_m": 100000.0, "unsynced_gain_lvl": 15}]

    # (b) Strict s_j == 0.0 in EXPLORE even with huge delta_m & unsynced_gain_lvl
    feats_exp = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        surplus_targets=big_surplus,
        mode="EXPLORE",
        rendezvous_target=teammate_pos,
        guidance_confidence=1.0,
        node_input_dim=11,
        reset_macro_cursor=True,
    )
    assert feats_exp.shape[1] == 11
    assert np.all(feats_exp[:, 6] == 0.0)
    assert np.all(feats_exp[:, 7] == 0.0)

    # Active in RENDEZVOUS and CLOSURE_RDV
    for rdv_mode in ("RENDEZVOUS", "CLOSURE_RDV"):
        feats_rdv = gg.build_node_features(
            own_pos=own_pos,
            robot_belief=belief,
            macro_path=macro_path,
            surplus_targets=big_surplus,
            mode=rdv_mode,
            rendezvous_target=teammate_pos,
            guidance_confidence=1.0,
            node_input_dim=11,
            reset_macro_cursor=True,
        )
        assert float(feats_rdv[:, 6].max()) >= 0.80
        assert np.all(feats_rdv[:, 7] == 1.0)

    # (c) guidance_confidence scaling on b_j (col 4) with [0.2, 1.0] clamp
    b_full = feats_exp[:, 4]
    assert float(b_full.max()) >= 0.80

    feats_half = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        mode="EXPLORE",
        guidance_confidence=0.5,
        node_input_dim=11,
        reset_macro_cursor=True,
    )
    assert np.allclose(feats_half[:, 4], 0.5 * b_full, atol=1e-6)

    feats_clamp_low = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        mode="EXPLORE",
        guidance_confidence=0.05,
        node_input_dim=11,
        reset_macro_cursor=True,
    )
    assert np.allclose(feats_clamp_low[:, 4], 0.2 * b_full, atol=1e-6)

    feats_clamp_high = gg.build_node_features(
        own_pos=own_pos,
        robot_belief=belief,
        macro_path=macro_path,
        mode="EXPLORE",
        guidance_confidence=2.5,
        node_input_dim=11,
        reset_macro_cursor=True,
    )
    assert np.allclose(feats_clamp_high[:, 4], b_full, atol=1e-6)


def test_task3_scout_heavy_only_edge_masking_without_deadlock():
    from env.graph_generator import FSGraphGenerator

    belief = np.full((240, 240), 1, dtype=np.uint8)
    belief[20:220, 20:220] = 255
    fr = np.zeros((0, 2), dtype=np.int32)

    gg = FSGraphGenerator(robot_id=0, map_size=(240, 240), node_padding_size=200)
    # 4 deterministic nodes: cur at (100, 100), backtrack visited at (70, 100), east (135, 100), south (100, 145)
    coords = np.array([[100, 100], [70, 100], [135, 100], [100, 145]], dtype=np.int64)
    gg.node_coords = coords
    gg.node_utility = np.zeros(len(coords), dtype=np.float32)
    gg.guidepost = np.array([[1.0], [1.0], [0.0], [0.0]], dtype=np.float32)
    gg.visited_nodes_set = {(100, 100), (70, 100)}
    gg._rebuild_graph_edges(coords, belief, gg.graph, max_edge_len=80.0)

    feats = gg.build_node_features(own_pos=(100, 100), robot_belief=belief, node_input_dim=11)

    # Case 1: Only east neighbor (135, 100) crosses heavy_only -> masked out for "light", kept for "heavy"
    hz_partial = np.zeros((240, 240), dtype=np.uint8)
    hz_partial[85:115, 114:124] = 2  # blocks (100,100) <-> (135,100)

    ob_heavy = gg.build_graph_observation_tensors(
        own_pos=(100, 100),
        node_features=feats,
        robot_clearance="heavy",
        local_hazard_grid=hz_partial,
        robot_belief=belief,
    )
    heavy_nbrs = set(ob_heavy["edge_inputs"][0, : ob_heavy["n_valid_edges"]].tolist())
    assert heavy_nbrs == {1, 2, 3}

    ob_light = gg.build_graph_observation_tensors(
        own_pos=(100, 100),
        node_features=feats,
        robot_clearance="light",
        local_hazard_grid=hz_partial,
        robot_belief=belief,
    )
    light_nbrs = set(ob_light["edge_inputs"][0, : ob_light["n_valid_edges"]].tolist())
    assert 2 not in light_nbrs  # blocked heavy_only neighbor removed
    assert light_nbrs == {1, 3}
    assert ob_light["n_valid_edges"] == 2
    assert np.any(ob_light["edge_padding_mask"] == 0)
    assert ob_light["edge_mask"][0, 2] == pytest.approx(1.0)

    # Case 2: ALL outgoing edges cross heavy_only -> NEVER all-1 mask; retains visited safest backtrack edge (idx 1)
    hz_all = np.zeros((240, 240), dtype=np.uint8)
    hz_all[85:115, 114:124] = 2  # thick heavy_only east
    hz_all[115:132, 85:115] = 2  # thick heavy_only south
    hz_all[95:105, 84:87] = 2    # thin heavy_only toward visited backtrack idx 1 (70, 100)

    ob_boxed = gg.build_graph_observation_tensors(
        own_pos=(100, 100),
        node_features=feats,
        robot_clearance="light",
        local_hazard_grid=hz_all,
        robot_belief=belief,
    )
    assert ob_boxed["n_valid_edges"] >= 1
    assert np.any(ob_boxed["edge_padding_mask"] == 0)
    retained = ob_boxed["edge_inputs"][0, : ob_boxed["n_valid_edges"]].tolist()
    assert retained == [1]  # safest lowest-heavy-count visited backtrack neighbor


def test_task3_zero_gods_eye_leakage_unscanned_mutation_invariance():
    from env.graph_generator import FSGraphGenerator
    from env.topo_community import TopoCommunityManager, _extract_frontiers

    belief, room_a, shield_a, hazard_a, g, coords_np = _build_two_room_semantic_scene()
    unscanned = belief == 127
    assert int(np.count_nonzero(unscanned)) > 10000

    # World B shares identical scanned cells (belief != 127) and flips ALL unscanned cells
    room_b = room_a.copy()
    shield_b = shield_a.copy()
    hazard_b = hazard_a.copy()
    room_b[unscanned] = 1    # fake CORRIDOR right across unknown frontier!
    shield_b[unscanned] = 99.0
    hazard_b[unscanned] = 2  # fake HEAVY_ONLY across unscanned cells

    # Also test a synthetic partial-unscanned segment in FSGraphGenerator
    fr = _extract_frontiers(belief)
    tm_a = TopoCommunityManager(robot_id=0, map_shape=(320, 320), min_communities=6, max_communities=12)
    tm_b = TopoCommunityManager(robot_id=0, map_shape=(320, 320), min_communities=6, max_communities=12)

    cg_a = tm_a.update(
        g, coords_np, None, belief, (75, 150), step=0,
        frontiers=fr,
        local_room_grid=room_a, local_shield_grid=shield_a, local_hazard_grid=hazard_a,
    )
    cg_b = tm_b.update(
        g, coords_np, None, belief, (75, 150), step=0,
        frontiers=fr,
        local_room_grid=room_b, local_shield_grid=shield_b, local_hazard_grid=hazard_b,
    )

    assert sorted(cg_a.nodes.keys()) == sorted(cg_b.nodes.keys())
    for cid in cg_a.nodes:
        na, nb = cg_a.nodes[cid], cg_b.nodes[cid]
        assert na.dominant_room_type == nb.dominant_room_type
        assert na.exit_degree == nb.exit_degree
        assert na.mean_rf_shield == nb.mean_rf_shield
        assert na.has_heavy_only == nb.has_heavy_only
        assert na.has_debris == nb.has_debris
        assert na.corridor_open_frontiers == nb.corridor_open_frontiers
        assert na.known_free_m2 == nb.known_free_m2

    gg_a = FSGraphGenerator(robot_id=0, map_size=(320, 320), node_padding_size=400, node_input_dim=11)
    gg_b = FSGraphGenerator(robot_id=0, map_size=(320, 320), node_padding_size=400, node_input_dim=11)
    gg_a.initialize_graph((75, 150), belief, fr)
    gg_b.initialize_graph((75, 150), belief, fr)

    prio_cid = next(iter(cg_a.nodes.keys()))
    feats_a = gg_a.build_node_features(
        own_pos=(75, 150), robot_belief=belief, macro_path=[(75.0, 150.0), (155.0, 150.0)],
        mode="EXPLORE", guidance_confidence=0.6, fast_behavior="BACKBONE_FAST",
        local_room_grid=room_a, local_shield_grid=shield_a, local_hazard_grid=hazard_a,
        zone_priority_cids=[prio_cid], community_graph=cg_a, robot_clearance="light",
        reset_macro_cursor=True,
    )
    feats_b = gg_b.build_node_features(
        own_pos=(75, 150), robot_belief=belief, macro_path=[(75.0, 150.0), (155.0, 150.0)],
        mode="EXPLORE", guidance_confidence=0.6, fast_behavior="BACKBONE_FAST",
        local_room_grid=room_b, local_shield_grid=shield_b, local_hazard_grid=hazard_b,
        zone_priority_cids=[prio_cid], community_graph=cg_b, robot_clearance="light",
        reset_macro_cursor=True,
    )
    assert np.array_equal(feats_a, feats_b)

    ob_a = gg_a.build_graph_observation_tensors(
        (75, 150), feats_a, robot_clearance="light", local_hazard_grid=hazard_a, robot_belief=belief
    )
    ob_b = gg_b.build_graph_observation_tensors(
        (75, 150), feats_b, robot_clearance="light", local_hazard_grid=hazard_b, robot_belief=belief
    )
    for key in ("node_inputs", "edge_inputs", "edge_padding_mask", "edge_mask"):
        assert np.array_equal(ob_a[key], ob_b[key])


# ---------------------------------------------------------------------------
# Task 5: 11-Dim Warm-Start, ProcTHOR Physics/Closure Env, & Strict Check-Done
# ---------------------------------------------------------------------------


def test_task5_warm_start_6dim_and_8dim_to_11dim_exact_logits():
    import torch
    from model import PolicyNet
    from model.attention_net import (
        AttentionPolicyNet,
        AttentionQNet,
        warm_start_from_ir2_checkpoint,
    )

    # (a) 6-dim IR2 checkpoint -> 11-dim AttentionPolicyNet & AttentionQNet
    ir2_ckpt_path = os.path.join(PROJECT_ROOT, "model", "stage2", "checkpoint.pth")
    assert os.path.exists(ir2_ckpt_path), f"Missing IR2 checkpoint: {ir2_ckpt_path}"
    ir2_ckpt = torch.load(ir2_ckpt_path, map_location="cpu", weights_only=False)

    ir2_net = PolicyNet(6, 128).eval()
    ir2_net.load_state_dict(ir2_ckpt["policy_model"])

    p11_from_ir2 = AttentionPolicyNet(node_input_dim=11).eval()
    q1_from_ir2 = AttentionQNet(node_input_dim=11).eval()
    q2_from_ir2 = AttentionQNet(node_input_dim=11).eval()
    st_ir2 = warm_start_from_ir2_checkpoint(
        p11_from_ir2, q_net1=q1_from_ir2, q_net2=q2_from_ir2, ir2_checkpoint_path=ir2_ckpt_path
    )
    assert st_ir2["src_input_dim"] == 6
    assert st_ir2["dst_input_dim"] == 11
    w_emb_ir2 = p11_from_ir2.graph_encoder.initial_embedding.weight.detach()
    assert torch.all(w_emb_ir2[:, 4] == 0.0)
    assert torch.all(w_emb_ir2[:, 6] == 0.0)
    assert torch.all(w_emb_ir2[:, 7:] == 0.0)

    torch.manual_seed(11)
    bsz, n_nodes, k_size = 2, 12, 30
    x6 = torch.rand(bsz, n_nodes, 6)
    x6[:, :, 3] = 0.0  # IR2 surplus col zero when map_surplus_col=False
    x11_from_6 = torch.zeros(bsz, n_nodes, 11)
    x11_from_6[:, :, 0] = x6[:, :, 0] - 0.5
    x11_from_6[:, :, 1] = x6[:, :, 1] - 0.5
    x11_from_6[:, :, 2] = x6[:, :, 4]  # guidepost -> visited
    x11_from_6[:, :, 3] = x6[:, :, 2]  # u
    x11_from_6[:, :, 5] = x6[:, :, 5]  # occupied -> e

    edge_inputs = torch.zeros(bsz, 1, k_size, dtype=torch.long)
    edge_inputs[:, 0, :5] = torch.arange(1, 6, dtype=torch.long)
    edge_padding_mask = torch.ones(bsz, 1, k_size, dtype=torch.long)
    edge_padding_mask[:, 0, :5] = 0
    current_index = torch.zeros(bsz, 1, 1, dtype=torch.long)
    edge_mask = torch.zeros(bsz, n_nodes, n_nodes)
    node_pad = torch.zeros(bsz, 1, n_nodes, dtype=torch.long)

    with torch.no_grad():
        lp_ir2 = ir2_net(x6, edge_inputs, current_index, node_pad, edge_padding_mask, edge_mask)
        lp_11_from_ir2 = p11_from_ir2(
            x11_from_6,
            edge_inputs,
            current_index,
            node_padding_mask=node_pad,
            edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask,
            f_co_neighbors=torch.randn(bsz, 5, 32),
            coop_padding_mask=torch.zeros(bsz, 1, 5),
        )
        assert torch.allclose(lp_11_from_ir2, lp_ir2, atol=1e-6)
        q_ir2_out = q1_from_ir2(
            x11_from_6,
            edge_inputs,
            current_index,
            node_padding_mask=node_pad,
            edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask,
        )
        assert q_ir2_out.shape == (bsz, k_size, 1) and torch.isfinite(q_ir2_out).all()

    # Also verify map_surplus_col=True exact step-0 logits when IR2 col 3 is non-zero
    p11_surp = AttentionPolicyNet(node_input_dim=11).eval()
    warm_start_from_ir2_checkpoint(p11_surp, ir2_checkpoint_path=ir2_ckpt_path, map_surplus_col=True)
    x6_full = torch.rand(bsz, n_nodes, 6)
    x11_full = torch.zeros(bsz, n_nodes, 11)
    x11_full[:, :, 0] = x6_full[:, :, 0] - 0.5
    x11_full[:, :, 1] = x6_full[:, :, 1] - 0.5
    x11_full[:, :, 2] = x6_full[:, :, 4]
    x11_full[:, :, 3] = x6_full[:, :, 2]
    x11_full[:, :, 5] = x6_full[:, :, 5]
    x11_full[:, :, 6] = x6_full[:, :, 3]
    with torch.no_grad():
        lp_ir2_full = ir2_net(x6_full, edge_inputs, current_index, node_pad, edge_padding_mask, edge_mask)
        lp_11_surp = p11_surp(
            x11_full,
            edge_inputs,
            current_index,
            node_padding_mask=node_pad,
            edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask,
            f_co_neighbors=torch.randn(bsz, 5, 32),
            coop_padding_mask=torch.zeros(bsz, 1, 5),
        )
        assert torch.allclose(lp_11_surp, lp_ir2_full, atol=1e-5)

    # (b) 8-dim FS v1 checkpoint -> 11-dim AttentionPolicyNet & AttentionQNet (with active coop)
    fs_ckpt_path = os.path.join(PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth")
    assert os.path.exists(fs_ckpt_path), f"Missing FS v1 checkpoint: {fs_ckpt_path}"
    fs_ckpt = torch.load(fs_ckpt_path, map_location="cpu", weights_only=False)

    p8 = AttentionPolicyNet(node_input_dim=8).eval()
    q1_8 = AttentionQNet(node_input_dim=8).eval()
    p8.load_state_dict(fs_ckpt["policy_model"])
    q1_8.load_state_dict(fs_ckpt["q_net1_model"])

    p11 = AttentionPolicyNet(node_input_dim=11).eval()
    q1_11 = AttentionQNet(node_input_dim=11).eval()
    q2_11 = AttentionQNet(node_input_dim=11).eval()
    st_fs = warm_start_from_ir2_checkpoint(
        p11, q_net1=q1_11, q_net2=q2_11, ir2_checkpoint_path=fs_ckpt_path
    )
    assert st_fs["src_input_dim"] == 8
    assert st_fs["dst_input_dim"] == 11
    assert torch.all(p11.graph_encoder.initial_embedding.weight.detach()[:, 8:] == 0.0)
    assert torch.all(q1_11.graph_encoder.initial_embedding.weight.detach()[:, 8:] == 0.0)
    assert torch.all(q2_11.graph_encoder.initial_embedding.weight.detach()[:, 8:] == 0.0)

    x8 = torch.randn(bsz, n_nodes, 8)
    x11_zero_new = torch.cat([x8, torch.zeros(bsz, n_nodes, 3)], dim=-1)
    f_co = torch.rand(bsz, 5, 32) * 2.0 - 1.0
    coop_mask = torch.tensor([[[0.0, 0.0, 1.0, 1.0, 1.0]]] * bsz, dtype=torch.float32)

    with torch.no_grad():
        lp8 = p8(
            x8, edge_inputs, current_index,
            node_padding_mask=node_pad, edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask, f_co_neighbors=f_co, coop_padding_mask=coop_mask,
        )
        lp11 = p11(
            x11_zero_new, edge_inputs, current_index,
            node_padding_mask=node_pad, edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask, f_co_neighbors=f_co, coop_padding_mask=coop_mask,
        )
        assert torch.allclose(lp11, lp8, atol=1e-6)

        q8_out = q1_8(
            x8, edge_inputs, current_index,
            node_padding_mask=node_pad, edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask, f_co_neighbors=f_co, coop_padding_mask=coop_mask,
        )
        q11_out = q1_11(
            x11_zero_new, edge_inputs, current_index,
            node_padding_mask=node_pad, edge_padding_mask=edge_padding_mask,
            edge_mask=edge_mask, f_co_neighbors=f_co, coop_padding_mask=coop_mask,
        )
        assert torch.allclose(q11_out, q8_out, atol=1e-6)


def _make_synthetic_procthor_building() -> "ProcTHORBuilding":
    from maps.dungeon_generator import FREE_VAL, START_VAL, WALL_VAL
    from maps.procthor_adapter import (
        HAZARD_DEBRIS_SLOW,
        HAZARD_HEAVY_ONLY,
        ROOM_TYPE_IDS,
        ProcTHORBuilding,
    )

    h, w = 320, 320
    occ = np.full((h, w), WALL_VAL, dtype=np.uint8)
    occ[20:300, 20:300] = FREE_VAL
    # Dividing wall at x in [170, 178] with a 36-px doorway at y in [142, 178]
    occ[20:142, 170:178] = WALL_VAL
    occ[178:300, 170:178] = WALL_VAL
    occ[78:103, 78:103] = START_VAL

    room = np.zeros((h, w), dtype=np.uint8)
    room[20:300, 20:170] = ROOM_TYPE_IDS["CORRIDOR"]
    room[142:178, 170:178] = ROOM_TYPE_IDS["CORRIDOR"]
    room[20:300, 178:300] = ROOM_TYPE_IDS["UTILITY_STORAGE"]

    rf = np.zeros((h, w), dtype=np.float32)
    rf[20:142, 170:178] = 4.0
    rf[178:300, 170:178] = 4.0

    hz = np.zeros((h, w), dtype=np.uint8)
    # Debris strip inside west corridor x in [120, 145], y in [20, 140]
    hz[20:140, 120:145] = HAZARD_DEBRIS_SLOW
    # Heavy-only doorway at x in [168, 180], y in [140, 180]
    hz[140:180, 168:180] = HAZARD_HEAVY_ONLY

    return ProcTHORBuilding(
        house_id="syn_t5",
        split="test",
        occupancy=occ,
        room_type_grid=room,
        rf_shield_grid=rf,
        hazard_grid=hz,
        start_position=(90, 90),
        num_rooms=2,
        map_h=h,
        map_w=w,
    )


def test_task5_procthor_env_physics_roles_32bit_and_stale_confidence():
    from env.comm_channel import MODE_CLOSURE_RDV
    from env.fs_env import FastSlowEnv
    from maps.procthor_adapter import HAZARD_DEBRIS_SLOW, HAZARD_HEAVY_ONLY
    from planner.mock_slow_planner import SlowPlan
    from planner.reflection_manager import ReflectionManager

    b = _make_synthetic_procthor_building()
    rm = ReflectionManager(memory_maxlen=5, window_size=10)
    env = FastSlowEnv(
        n_agent=4,
        building=b,
        regime="range_12m_drop50",
        mission_directive="B",
        seed=17,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    assert list(env.team_roles) == ["RELAY", "SCOUT", "SCOUT", "HEAVY"]
    assert env.packet_bits == 32
    assert env.enable_surprise_comm is True

    # Scanned overlays strictly zero on unscanned cells (robot_belief == 127)
    for i in range(4):
        unk = env.robot_beliefs[i] == 127
        assert np.all(env.known_room_grids[i][unk] == 0)
        assert np.all(env.known_shield_grids[i][unk] == 0.0)
        assert np.all(env.known_hazard_grids[i][unk] == 0)

    # Separate robot 3 (HEAVY) far into east room so packets & surplus exist, and check EXPLORE s_j == 0
    env.robot_positions[3] = np.array([240, 220], dtype=np.int64)
    env.unsynced_cells[0] = int(env.map_area * 0.15)
    env.unsynced_cells[3] = int(env.map_area * 0.15)
    obs0 = env.prepare_step_observations()
    assert obs0[0]["node_inputs"].shape[1] == 11
    assert obs0[0]["node_features_raw"].shape[1] == 11
    assert np.all(obs0[0]["node_features_raw"][:, 6] == 0.0)
    assert np.all(obs0[0]["node_features_raw"][:, 7] == 0.0)

    # Verify 32-bit packet metadata stored in teammate_intent_beliefs (for nearby connected peers 0..2)
    tb_01 = env.teammate_intent_beliefs[0].get(1)
    assert tb_01 is not None
    assert tb_01["role"] == "SCOUT"
    assert tb_01["clearance"] == "light"
    assert "known_free_lvl" in tb_01
    assert "anomaly_flag" in tb_01

    # Verify time-decayed guidance_confidence clamped [0.2, 1.0]
    cids0 = sorted(env.topo_managers[0].communities.keys())
    p_conf = SlowPlan(
        mode="EXPLORE",
        target_sequence=[cids0[0]],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="conf_decay_test",
        macro_path=[(90.0, 90.0), (150.0, 90.0)],
        created_step=0,
        fast_behavior="BACKBONE_FAST",
        guidance_confidence=0.9,
    )
    env.adopt_plan(0, p_conf, step=0)
    env.last_highbw_sync_step[0] = 0
    env.step_count = 0
    b_fresh = env._assemble_single_obs(0)["node_features_raw"][:, 4].copy()
    env.step_count = 40
    b_stale = env._assemble_single_obs(0)["node_features_raw"][:, 4].copy()
    assert float(b_fresh.max()) > 0.0
    assert float(b_stale.max()) < float(b_fresh.max())
    assert float(b_stale.max()) >= 0.2 * float(b_fresh.max()) - 1e-5

    # Verify SCOUT physical blockage against HAZARD_HEAVY_ONLY + ReflectionManager blockage_discovered
    env_blk = FastSlowEnv(
        n_agent=3,
        building=b,
        team_roles=("RELAY", "SCOUT", "HEAVY"),
        regime="range_25m",
        seed=5,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
    )
    rm.reset()
    # Place SCOUT (robot 1) just west of heavy_only doorway (158, 160), HEAVY (robot 2) too
    env_blk.robot_positions[1] = np.array([158, 160], dtype=np.int64)
    env_blk.robot_positions[2] = np.array([158, 160], dtype=np.int64)
    for rid in (1, 2):
        env_blk._scan_and_reveal_local_layers(rid, env_blk.robot_positions[rid])
        fr = np.zeros((0, 2), dtype=np.int32)
        env_blk.graph_generators[rid].node_coords = np.array([[158, 160], [184, 160], [140, 160]], dtype=np.int64)
        env_blk.graph_generators[rid].node_utility = np.zeros(3, dtype=np.float32)
        env_blk.graph_generators[rid].guidepost = np.zeros((3, 1), dtype=np.float32)
        env_blk.graph_generators[rid]._rebuild_graph_edges(
            env_blk.graph_generators[rid].node_coords,
            env_blk.robot_beliefs[rid],
            env_blk.graph_generators[rid].graph,
            max_edge_len=80.0,
        )
    obs_blk = env_blk.prepare_step_observations()
    # Re-apply deterministic synthetic edge across the heavy_only doorway after prepare_step_observations
    for rid in (1, 2):
        env_blk.graph_generators[rid].node_coords = np.array([[158, 160], [184, 160], [140, 160]], dtype=np.int64)
        env_blk.graph_generators[rid].node_utility = np.zeros(3, dtype=np.float32)
        env_blk.graph_generators[rid].guidepost = np.zeros((3, 1), dtype=np.float32)
        env_blk.graph_generators[rid]._rebuild_graph_edges(
            env_blk.graph_generators[rid].node_coords,
            env_blk.robot_beliefs[rid],
            env_blk.graph_generators[rid].graph,
            max_edge_len=80.0,
        )
    obs_blk[1]["edge_inputs"][0, 0] = 1
    obs_blk[2]["edge_inputs"][0, 0] = 1
    env_blk._last_prepared_obs = obs_blk
    env_blk.step([0, 0, 0])
    # SCOUT blocked (stayed at [158, 160]), HEAVY crossed cleanly to [184, 160]!
    assert tuple(env_blk.robot_positions[1]) == (158, 160)
    assert tuple(env_blk.robot_positions[2]) == (184, 160)
    assert env_blk.scout_heavy_only_violations >= 1
    # Next reflection check delivers blockage_discovered=True to ReflectionManager
    assert env_blk._pending_blockage_discovered[1] is True
    assert env_blk._check_event_a_trigger(1, env_blk.topo_managers[1].community_graph, (158.0, 160.0), in_flight=False) is True
    assert any("Blk" in m or "Blocked" in m for m in rm.get_memories(1))

    # Verify debris slowdown (0.5x for SCOUT/RELAY, 1.0x for HEAVY) & SCOUT 1.25x speed over 4 clear steps
    env_spd = FastSlowEnv(
        n_agent=3,
        building=b,
        team_roles=("RELAY", "SCOUT", "HEAVY"),
        regime="ideal",
        seed=9,
        enable_lipschitz_portal=False,
    )
    # Put all 3 in debris zone (x=126, y=60) and step along x=136 (inside HAZARD_DEBRIS_SLOW)
    for rid in range(3):
        env_spd.robot_positions[rid] = np.array([126, 60], dtype=np.int64)
        env_spd._move_budgets[rid] = 0.0
        env_spd.graph_generators[rid].node_coords = np.array([[126, 60], [136, 60]], dtype=np.int64)
        env_spd.graph_generators[rid].node_utility = np.zeros(2, dtype=np.float32)
        env_spd.graph_generators[rid].guidepost = np.zeros((2, 1), dtype=np.float32)
        env_spd.graph_generators[rid]._rebuild_graph_edges(
            env_spd.graph_generators[rid].node_coords, env_spd.robot_beliefs[rid], env_spd.graph_generators[rid].graph
        )
    env_spd._last_prepared_obs = [
        {"edge_inputs": np.array([[1] + [0] * 29], dtype=np.int64), "node_features_raw": np.zeros((2, 11), dtype=np.float32)}
        for _ in range(3)
    ]
    env_spd.step([0, 0, 0])
    # HEAVY (1.0x) moves immediately in 1 step across debris; SCOUT (0.625x) & RELAY (0.425x) pause!
    assert tuple(env_spd.robot_positions[2]) == (136, 60)
    assert tuple(env_spd.robot_positions[0]) == (126, 60)
    assert tuple(env_spd.robot_positions[1]) == (126, 60)

    # Clear-floor speed: over 4 steps, SCOUT gets 5 hops (1.25x) vs HEAVY 4 hops
    env_clr = FastSlowEnv(
        n_agent=2,
        building=b,
        team_roles=("SCOUT", "HEAVY"),
        regime="ideal",
        seed=12,
        enable_lipschitz_portal=False,
    )
    # Build 8-node clear corridor line y=240, x=40..145 (no debris, no heavy_only)
    line_coords = np.array([[40 + 15 * k, 240] for k in range(8)], dtype=np.int64)
    for rid in (0, 1):
        env_clr._scan_and_reveal_local_layers(rid, np.array([75, 240], dtype=np.int64))
        env_clr._scan_and_reveal_local_layers(rid, np.array([120, 240], dtype=np.int64))
        env_clr.robot_positions[rid] = np.array([40, 240], dtype=np.int64)
        env_clr._move_budgets[rid] = 0.0
        env_clr.graph_generators[rid].node_coords = line_coords.copy()
        env_clr.graph_generators[rid].node_utility = np.zeros(len(line_coords), dtype=np.float32)
        env_clr.graph_generators[rid].guidepost = np.zeros((len(line_coords), 1), dtype=np.float32)
        env_clr.graph_generators[rid]._rebuild_graph_edges(
            line_coords, env_clr.robot_beliefs[rid], env_clr.graph_generators[rid].graph, max_edge_len=20.0
        )
        env_clr.adopt_plan(
            rid,
            SlowPlan(
                mode="EXPLORE",
                target_sequence=[0],
                rendezvous_hub=None,
                predicted_teammate_cleared=[],
                switch_to_rdv_after_first_comm=False,
                reason_summary="spd",
                macro_path=[(40.0, 240.0), (145.0, 240.0)],
                created_step=0,
            ),
            step=0,
        )
    for st in range(4):
        obs_c = []
        for rid in (0, 1):
            env_clr.graph_generators[rid].node_coords = line_coords.copy()
            env_clr.graph_generators[rid].node_utility = np.zeros(len(line_coords), dtype=np.float32)
            env_clr.graph_generators[rid].guidepost = np.zeros((len(line_coords), 1), dtype=np.float32)
            env_clr.graph_generators[rid]._rebuild_graph_edges(
                line_coords, env_clr.robot_beliefs[rid], env_clr.graph_generators[rid].graph, max_edge_len=20.0
            )
            cur_i = env_clr.graph_generators[rid].find_closest_index_from_coords(
                line_coords.astype(float), env_clr.robot_positions[rid].astype(float)
            )
            nxt_i = min(len(line_coords) - 1, cur_i + 1)
            obs_c.append({"edge_inputs": np.array([[nxt_i] + [cur_i] * 29], dtype=np.int64), "node_features_raw": np.zeros((len(line_coords), 11), dtype=np.float32)})
        env_clr._last_prepared_obs = obs_c
        env_clr.step([0, 0])
    # After 4 steps on clear ground: SCOUT advanced 5 hops (40 + 5*15 = 115), HEAVY advanced 4 hops (40 + 4*15 = 100)
    assert int(env_clr.robot_positions[0][0]) == 115
    assert int(env_clr.robot_positions[1][0]) == 100


def test_task5_strict_per_robot_closure_check_done():
    from env.fs_env import FastSlowEnv
    from model.attention_net import AttentionPolicyNet

    gt = np.full((180, 180), 255, dtype=np.int32)
    gt[0:4, :] = 1
    gt[-4:, :] = 1
    gt[:, 0:4] = 1
    gt[:, -4:] = 1

    env = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt,
        start_position=(40, 40),
        team_roles=("HEAVY", "SCOUT", "SCOUT", "SCOUT"),
        regime="range_25m",
        max_steps=40,
        seed=42,
        done_explored_thresh=0.95,
        enable_lipschitz_portal=False,
    )
    # Robots 0, 1, 2 collectively cover >= 96% of gt free space (team_union >= 0.96),
    # while robot 3 sits disconnected with < 50% individual belief!
    for rid in (0, 1, 2):
        env.robot_beliefs[rid] = gt.astype(np.uint8)
        env.self_only_beliefs[rid] = gt.astype(np.uint8)
    env._team_union_belief = gt.astype(np.uint8)
    env.robot_beliefs[3][:] = 127
    env.robot_beliefs[3][4:80, 4:80] = 255
    env.self_only_beliefs[3][:] = 127
    env.self_only_beliefs[3][4:80, 4:80] = 255
    env.robot_positions[0] = np.array([40, 40], dtype=np.int64)
    env.robot_positions[1] = np.array([45, 40], dtype=np.int64)
    env.robot_positions[2] = np.array([40, 45], dtype=np.int64)
    env.robot_positions[3] = np.array([150, 150], dtype=np.int64)

    env.prepare_step_observations()
    _, done_partial, info_partial = env.step([0, 0, 0, 0])
    assert info_partial["explored_rate"] >= 0.96
    assert info_partial["min_ind_explored_rate"] < 0.95
    assert done_partial is False
    assert env.done is False
    assert env._check_decentralized_done() is False
    assert info_partial["decentralized_done"] is False
    assert info_partial["host_99_success"] is False
    assert info_partial["success"] is False
    assert info_partial["all_merged_success_rate"] == 0.0

    # Also verify run_episode term_done == 0 when team_union >= 0.96 but max_steps < 15
    env_re = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt,
        start_position=(40, 40),
        regime="range_8m_blackout30",
        max_steps=2,
        seed=42,
        done_explored_thresh=0.95,
        enable_lipschitz_portal=False,
    )
    for rid in (0, 1, 2):
        env_re.robot_beliefs[rid] = gt.astype(np.uint8)
        env_re.self_only_beliefs[rid] = gt.astype(np.uint8)
    env_re._team_union_belief = gt.astype(np.uint8)
    env_re.robot_beliefs[3][:] = 127
    env_re.robot_beliefs[3][100:176, 100:176] = 255
    env_re.self_only_beliefs[3][:] = 127
    env_re.self_only_beliefs[3][100:176, 100:176] = 255
    env_re.robot_positions[3] = np.array([150, 150], dtype=np.int64)
    env_re.graph_generators[3].initialize_graph(
        env_re.robot_positions[3],
        env_re.robot_beliefs[3],
        np.zeros((0, 2), dtype=np.int32),
    )
    out_re = env_re.run_episode(policy_net=AttentionPolicyNet(), greedy=True, collect_experience=True)
    assert out_re["metrics"]["decentralized_done"] is False
    assert out_re["metrics"]["host_99_success"] is False
    assert out_re["metrics"]["success"] is False
    assert out_re["metrics"]["explored_rate"] >= 0.96
    assert all(float(t.item()) == 0.0 for t in out_re["buffer"][10])

    # Bringing robot 3 within HIGH_BW at step < 15 merges beliefs (min_ind >= 0.95) WITHOUT triggering done
    env.robot_positions[3] = env.robot_positions[0].copy()
    env.prepare_step_observations()
    _, done_early_merge, info_early_merge = env.step([0, 0, 0, 0])
    assert info_early_merge["min_ind_explored_rate"] >= 0.95
    assert info_early_merge["all_merged_success_rate"] == 1.0
    assert done_early_merge is False
    assert env._check_decentralized_done() is False

    # At step >= 15, 2 consecutive valid_frontiers==0 steps on heavy host -> host_confirmed + RECALL -> done!
    env.step_count = 14
    env.prepare_step_observations()
    _, done_s15, _ = env.step([0, 0, 0, 0])  # step_count becomes 15 -> streak 1
    assert done_s15 is False
    assert env.host_confirmed[0] is False
    env.prepare_step_observations()
    _, done_s16, _ = env.step([0, 0, 0, 0])  # step_count becomes 16 -> streak 2 -> host_confirmed!
    assert env.host_confirmed[0] is True
    assert done_s16 is False  # peers still need to receive RECALL (6)
    env.prepare_step_observations()  # delivers RECALL (6) in range_25m to peers 1..3
    assert all(env.recall_received[k] for k in (1, 2, 3))
    assert env._check_decentralized_done() is True
    _, done_full, info_full = env.step([0, 0, 0, 0])
    assert done_full is True
    assert env.done is True
    assert info_full["decentralized_done"] is True
    assert info_full["host_explored_rate"] >= 0.99
    assert info_full["host_99_success"] is True
    assert info_full["premature_closure"] is False
    assert info_full["success"] is True
    assert info_full["steps_to_host_closure"] == 16
    assert info_full["recall_propagation_steps"] >= 1

    # Truth audit: if decentralized closure happens while host_explored_rate < 0.99, mark premature_closure=True
    gt_prem = gt.copy()
    gt_prem[92:96, 4:96] = 1
    gt_prem[4:96, 92:96] = 1
    env_prem = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt_prem,
        start_position=(40, 40),
        team_roles=("HEAVY", "SCOUT"),
        regime="range_25m",
        max_steps=40,
        seed=43,
        done_explored_thresh=0.99,
        enable_lipschitz_portal=False,
    )
    # Host belief covers only sealed NW room [4..92, 4..92] (~28% of total GT free) with 0 valid frontiers
    sub_box = np.full((180, 180), 127, dtype=np.uint8)
    sub_box[0:4, :96] = 1
    sub_box[:96, 0:4] = 1
    sub_box[92:96, :96] = 1
    sub_box[:96, 92:96] = 1
    sub_box[4:92, 4:92] = 255
    for rid in (0, 1):
        env_prem.robot_beliefs[rid] = sub_box.copy()
        env_prem.self_only_beliefs[rid] = sub_box.copy()
    env_prem._team_union_belief = sub_box.copy()
    env_prem.step_count = 14
    for _ in range(2):
        env_prem.prepare_step_observations()
        env_prem.step([0, 0])
    assert env_prem.host_confirmed[0] is True
    env_prem.prepare_step_observations()
    _, done_prem, info_prem = env_prem.step([0, 0])
    assert done_prem is True
    assert info_prem["decentralized_done"] is True
    assert info_prem["host_explored_rate"] < 0.99
    assert info_prem["host_99_success"] is False
    assert info_prem["premature_closure"] is True
    assert info_prem["success"] is False


def test_task5_event_b_single_call_ema_direct_llm_inputs_and_inflight_event_a():
    from types import SimpleNamespace
    from config.fs_config import PX_PER_M
    from env.fs_env import FastSlowEnv
    from planner.mock_slow_planner import SlowPlan
    from planner.reflection_manager import ReflectionManager

    b = _make_synthetic_procthor_building()
    rm = ReflectionManager(memory_maxlen=5, window_size=10, tom_error_threshold=0.30)
    env = FastSlowEnv(
        n_agent=2,
        building=b,
        team_roles=("RELAY", "SCOUT"),
        regime="range_25m",
        seed=23,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=5,
    )
    env.prepare_step_observations()
    tm0 = env.topo_managers[0]
    fr_cids = [cid for cid, cn in tm0.communities.items() if cn.frontier_count > 0]
    assert fr_cids, "Expected at least one frontier community"
    pred_cid = int(fr_cids[0])

    # Snapshot pre-merge prediction of pred_cid cleared by peer 1, while merged_belief leaves it uncleared
    rm.snapshot_pre_merge(
        robot_id=0,
        teammate_id=1,
        predicted_cleared_cids=[pred_cid],
        communities=tm0.communities,
        step=0,
    )
    env.prev_belief_before_merge[0] = env.robot_beliefs[0].copy()
    env.teammate_intent_beliefs[0][1] = {
        "robot_id": 1,
        "role": "SCOUT",
        "clearance": "light",
        "matched_cid": pred_cid,
        "unsynced_gain_lvl": 4,
        "known_free_lvl": 8,
        "eta_or_stall": 2,
        "anomaly_flag": 0,
        "last_comm_step": 1,
    }

    call_count = 0
    orig_eval_b = rm.evaluate_event_b

    def _spy_eval_b(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_eval_b(*args, **kwargs)

    rm.evaluate_event_b = _spy_eval_b  # type: ignore[method-assign]
    env.step_count = 6
    env.last_highbw_sync_matrix[0, 1] = 0
    force_re = env._check_event_b_trigger(0, [1])
    assert force_re is True
    assert call_count == 1, f"Expected single evaluate_event_b call, got {call_count}"
    # Exact 1-step EMA: 0.75 * 1.0 + 0.25 * 0.65 = 0.9125 (double-EMA would be 0.846875)
    assert rm.get_teammate_speed_bias(0, 1) == pytest.approx(0.9125, abs=1e-9)
    assert len(rm.get_memories(0)) >= 1

    # Verify _build_direct_llm_inputs forwards teammate_speed_bias, last_hbw_sync_ago, and exact known_free_m2
    self_state, mates_list = env._build_direct_llm_inputs(
        0, env.topo_managers[0].community_graph, (float(env.robot_positions[0][0]), float(env.robot_positions[0][1]))
    )
    assert "teammate_speed_bias" in self_state
    assert self_state["teammate_speed_bias"].get(1) == pytest.approx(0.9125, abs=1e-9)
    known_free_cells = int(np.count_nonzero(env.robot_beliefs[0] == 255))
    assert self_state["known_free_m2"] == pytest.approx(round(float(known_free_cells) / (PX_PER_M ** 2), 1))
    assert len(mates_list) == 1
    assert mates_list[0]["last_hbw_sync_ago"] == 6
    assert mates_list[0]["steps_since_high_bw"] == 6

    # Verify unseen_branch_forecast stays Dict[str, str] in adopt_plan and direct _poll_async_plan
    forecast_dict = {"C0": "CORRIDOR_SPINE", "C1": "SHALLOW_DEADEND"}
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[pred_cid],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="dict_forecast",
            macro_path=[(90.0, 90.0)],
            unseen_branch_forecast=forecast_dict,
        ),
        step=6,
    )
    assert isinstance(env.unseen_branch_forecasts[0], dict)
    assert env.unseen_branch_forecasts[0] == forecast_dict
    assert isinstance(env.current_plans[0].unseen_branch_forecast, dict)
    assert env.current_plans[0].unseen_branch_forecast == forecast_dict

    class _StubDirectPlanner:
        def __init__(self, plan_obj):
            self._plan = plan_obj
        def is_request_pending(self, robot_id: int) -> bool:
            return False
        def poll_completed_plan(self, **kwargs):
            return SimpleNamespace(
                plan=self._plan,
                ordered_target_cids=[pred_cid],
                macro_path=[(90.0, 90.0)],
                async_llm_latency_sec=0.01,
            )
        def submit_plan_request(self, **kwargs) -> int:
            return 1

    raw_plan = SimpleNamespace(
        mode="EXPLORE",
        target_sequence=[pred_cid],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="poll_dict_forecast",
        fast_behavior="BACKBONE_FAST",
        guidance_confidence=0.85,
        unseen_branch_forecast={"C2": "DEEP_WING"},
        divergence_diagnosis="none",
        zone_priority_cids=[pred_cid],
    )
    env_poll = FastSlowEnv(
        n_agent=2,
        building=b,
        slow_planner=_StubDirectPlanner(raw_plan),
        reflection_manager=rm,
        enable_lipschitz_portal=False,
    )
    env_poll._direct_submit_step[0] = 0
    env_poll._poll_async_plan(0, env.topo_managers[0].community_graph, (90.0, 90.0))
    assert isinstance(env_poll.unseen_branch_forecasts[0], dict)
    assert env_poll.unseen_branch_forecasts[0] == {"C2": "DEEP_WING"}
    assert isinstance(env_poll.current_plans[0].unseen_branch_forecast, dict)
    assert env_poll.current_plans[0].unseen_branch_forecast == {"C2": "DEEP_WING"}

    # Verify in-flight Event A flags are preserved while in_flight=True and consumed once False
    rm.reset()
    env.step_count = 7
    env._pending_blockage_discovered[0] = True
    env._pending_rf_blackout_entry[0] = True
    assert env._check_event_a_trigger(0, env.topo_managers[0].community_graph, (90.0, 90.0), in_flight=True) is False
    assert env._pending_blockage_discovered[0] is True
    assert env._pending_rf_blackout_entry[0] is True

    # Also verify RDV mode does not discard pending Event A flags
    env.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[pred_cid],
            rendezvous_hub=pred_cid,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="hold_flags",
            macro_path=[(90.0, 90.0)],
        ),
        step=7,
    )
    assert env._check_event_a_trigger(0, env.topo_managers[0].community_graph, (90.0, 90.0), in_flight=False) is False
    assert env._pending_blockage_discovered[0] is True
    assert env._pending_rf_blackout_entry[0] is True

    # Return to EXPLORE & deliver flags cleanly
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[pred_cid],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="deliver_flags",
            macro_path=[(90.0, 90.0)],
        ),
        step=8,
    )
    env.step_count = 8
    assert env._check_event_a_trigger(0, env.topo_managers[0].community_graph, (90.0, 90.0), in_flight=False) is True
    assert env._pending_blockage_discovered[0] is False
    assert env._pending_rf_blackout_entry[0] is False
    assert any("Blk" in m or "Blocked" in m for m in rm.get_memories(0))


def test_task5_pick_scout_bonus_step_local_hazards_and_budget():
    from env.fs_env import FastSlowEnv
    from maps.procthor_adapter import HAZARD_DEBRIS_SLOW, HAZARD_HEAVY_ONLY

    b = _make_synthetic_procthor_building()
    env = FastSlowEnv(
        n_agent=2,
        building=b,
        team_roles=("SCOUT", "HEAVY"),
        regime="ideal",
        seed=31,
        enable_lipschitz_portal=False,
    )
    line_coords = np.array([[40, 240], [55, 240], [70, 240]], dtype=np.int64)
    gg = env.graph_generators[0]
    env._scan_and_reveal_local_layers(0, np.array([55, 240], dtype=np.int64))
    env.robot_positions[0] = np.array([40, 240], dtype=np.int64)
    gg.node_coords = line_coords.copy()
    gg.node_utility = np.zeros(len(line_coords), dtype=np.float32)
    gg.guidepost = np.zeros((len(line_coords), 1), dtype=np.float32)
    gg._rebuild_graph_edges(line_coords, env.robot_beliefs[0], gg.graph, max_edge_len=20.0)

    # (a) Unscanned GT hazard MUST NOT leak into _pick_scout_bonus_step
    env._gt_hazard_grid[235:246, 60:66] = HAZARD_HEAVY_ONLY
    env.known_hazard_grids[0][235:246, 60:66] = 0
    bonus_no_leak = env._pick_scout_bonus_step(0, gg, np.array([40, 240]), np.array([55, 240]))
    assert bonus_no_leak is not None and tuple(bonus_no_leak) == (70, 240)

    # (b) When known_hazard_grids blocks all forward exits, return None and preserve _move_budgets[0]
    env._gt_hazard_grid[235:246, 60:66] = HAZARD_DEBRIS_SLOW
    env.known_hazard_grids[0][235:246, 60:66] = HAZARD_DEBRIS_SLOW
    assert env._pick_scout_bonus_step(0, gg, np.array([40, 240]), np.array([55, 240])) is None

    env._move_budgets[0] = 1.0  # +1.25 = 2.25 -> primary hop leaves 1.25 >= 1.0
    env._last_prepared_obs = [
        {"edge_inputs": np.array([[1] + [0] * 29], dtype=np.int64), "node_features_raw": np.zeros((3, 11), dtype=np.float32)},
        {"edge_inputs": np.array([[0] * 30], dtype=np.int64), "node_features_raw": np.zeros((len(env.graph_generators[1].node_coords), 11), dtype=np.float32)},
    ]
    env.step([0, 0])
    assert tuple(env.robot_positions[0]) == (55, 240)
    assert env._move_budgets[0] == pytest.approx(1.25)


def test_event_a_mi_stall_sets_recent_stall_and_encodes_anomaly():
    from env.fs_env import FastSlowEnv
    from planner.mock_slow_planner import SlowPlan
    from planner.reflection_manager import EventAResult, ReflectionManager

    b = _make_synthetic_procthor_building()
    rm = ReflectionManager(memory_maxlen=5, window_size=3, i_min=0.35, d_progress_min=8.0, i_ref=200.0)
    env = FastSlowEnv(
        n_agent=2,
        building=b,
        team_roles=("HEAVY", "SCOUT"),
        regime="range_25m",
        seed=41,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env.prepare_step_observations()
    tm0 = env.topo_managers[0]
    fr_cids = [cid for cid, cn in tm0.communities.items() if cn.frontier_count > 0]
    assert fr_cids
    tcid = int(fr_cids[0])
    env.adopt_plan(
        0,
        SlowPlan(
            mode="EXPLORE",
            target_sequence=[tcid],
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="stall_probe",
            macro_path=[tuple(tm0.communities[tcid].centroid)],
            created_step=0,
        ),
        step=0,
    )
    # Prevent DEEP_WING/RF_SHIELD/BLOCKAGE flags from masking ANOMALY_STALL_NEED_ASSIST
    env.last_highbw_sync_step[0] = 3
    env._recent_blockage_step[0] = -999
    env._pending_rf_blackout_entry[0] = False
    env.known_shield_grids[0][:] = 0.0

    # Prime window_size=3 steps with zero belief delta and zero progress -> triggers Event A reason='mi_stall'
    pos_xy = (float(env.robot_positions[0][0]), float(env.robot_positions[0][1]))
    triggered = False
    for st in range(1, 5):
        env.step_count = st
        env.last_highbw_sync_step[0] = st
        if env._check_event_a_trigger(0, tm0.community_graph, pos_xy, in_flight=False):
            triggered = True
            break
    assert triggered is True
    assert env._recent_stall_step[0] == env.step_count
    assert env._compute_local_anomaly_flag(0) == ANOMALY_STALL_NEED_ASSIST

    raw = encode_semantic_packet(
        robot_id=0,
        mode=MODE_EXPLORE,
        qx=10,
        qy=10,
        unsynced_gain_lvl=1,
        eta_or_stall=7,
        anomaly_flag=env._compute_local_anomaly_flag(0),
        known_free_lvl=4,
    )
    pkt = decode_semantic_packet(raw)
    assert pkt["anomaly_flag"] == ANOMALY_STALL_NEED_ASSIST

    # Also verify check_event_a adapter path returning EventAResult(reason='mi_stall')
    class _CheckAdapter:
        def check_event_a(self, **kwargs):
            return EventAResult(
                triggered=True,
                reason="mi_stall",
                mi_proxy=0.0,
                progress=0.0,
                memory_entry="Stall MI=0.00",
                force_replan=True,
                step=int(kwargs.get("step", 0)),
                target_cid=tcid,
            )

    env.reflection_manager = _CheckAdapter()
    env._recent_stall_step[0] = -999
    env.step_count = 10
    assert env._check_event_a_trigger(0, tm0.community_graph, pos_xy, in_flight=False) is True
    assert env._recent_stall_step[0] == 10


def test_divergence_log_populated_from_event_b_and_omitted_when_empty():
    import json
    from env.fs_env import FastSlowEnv
    from planner.llm_slow_planner import LLMSlowPlanner
    from planner.reflection_manager import ReflectionManager
    from train_and_eval.eval_comm_stress import (
        LLMSlowPlannerEnvAdapter,
        ReflectionManagerEnvAdapter,
    )

    b = _make_synthetic_procthor_building()
    rm = ReflectionManager(memory_maxlen=5, window_size=10, tom_error_threshold=0.30)
    env = FastSlowEnv(
        n_agent=2,
        building=b,
        team_roles=("HEAVY", "SCOUT"),
        regime="range_25m",
        seed=51,
        reflection_manager=rm,
        enable_lipschitz_portal=False,
    )
    env.prepare_step_observations()
    cg = env.topo_managers[0].community_graph
    pos_xy = (float(env.robot_positions[0][0]), float(env.robot_positions[0][1]))

    planner = LLMSlowPlanner(use_guided_json=False)
    rm_ad = ReflectionManagerEnvAdapter(enable_event_a=True, enable_event_b=True)
    llm_ad_bound = LLMSlowPlannerEnvAdapter(planner=planner, reflection_adapter=rm_ad)
    llm_ad_bound.bind_env(env)
    llm_ad_unbound = LLMSlowPlannerEnvAdapter(planner=planner, reflection_adapter=rm_ad)
    try:
        # 1) Empty divergence history -> omitted from self_state and STATE_JSON
        st_empty, mates_empty = env._build_direct_llm_inputs(0, cg, pos_xy)
        assert not st_empty.get("divergence_log")
        msgs_empty = planner.build_messages(
            self_state=st_empty,
            community_graph=cg,
            teammate_beliefs=mates_empty,
            reflection_memories=rm.get_memories(0),
        )
        state_empty = json.loads(msgs_empty[1]["content"].split("STATE_JSON:", 1)[1].split("\n", 1)[0])
        assert "divergence_log" not in state_empty

        st_unbound_empty, _ = llm_ad_unbound._build_inputs(0, cg, pos_xy, step=1)
        assert not st_unbound_empty.get("divergence_log")

        # 2) Trigger Event B ToM mismatch + missed-RDV timeout on direct RM & adapter RM
        for mgr in (rm, rm_ad.rm):
            mgr.evaluate_event_b(
                robot_id=0,
                teammate_id=1,
                predicted_cleared_cids=[0, 1, 2],
                real_cleared_cids=[0],
                disconnected_steps=8,
                step=10,
            )
            mgr.evaluate_event_b(
                robot_id=0,
                teammate_id=1,
                disconnected_steps=20,
                step=25,
                missed_rdv_peer=1,
                expected_rdv_steps=10,
                actual_rdv_steps=20,
            )
            mgr.evaluate_event_b(
                robot_id=0,
                teammate_id=1,
                predicted_cleared_cids=[1, 2],
                real_cleared_cids=[2],
                disconnected_steps=6,
                step=32,
            )

        st_pop, mates_pop = env._build_direct_llm_inputs(0, cg, pos_xy)
        div_pop = st_pop.get("divergence_log", [])
        assert 1 <= len(div_pop) <= 3
        assert any("[MissedRDV@" in d for d in div_pop)
        assert any("[Sync@" in d for d in div_pop)
        assert not (set(div_pop) & set(rm.get_memories(0)))

        st_bound, _ = llm_ad_bound._build_inputs(0, cg, pos_xy, step=32)
        assert st_bound.get("divergence_log") == div_pop

        st_unbound, _ = llm_ad_unbound._build_inputs(0, cg, pos_xy, step=32)
        div_unbound = st_unbound.get("divergence_log", [])
        assert 1 <= len(div_unbound) <= 3
        assert any("[MissedRDV@" in d for d in div_unbound)

        msgs_pop = planner.build_messages(
            self_state=st_pop,
            community_graph=cg,
            teammate_beliefs=mates_pop,
            reflection_memories=rm.get_memories(0),
        )
        state_pop = json.loads(msgs_pop[1]["content"].split("STATE_JSON:", 1)[1].split("\n", 1)[0])
        assert state_pop.get("divergence_log") == div_pop
        est_tok = planner.estimate_prompt_tokens(msgs_pop)
        assert 700 <= est_tok <= 1200
    finally:
        planner.close()


def test_run_episode_high_bw_merge_closure_propagates_terminal_bonus_and_done():
    import torch
    from config.fs_config import CO_FEATURE_DIM, RewardConfig
    from env.fs_env import FastSlowEnv
    from train_and_eval.reward_shaper import RewardShaper

    class _PickNodeZeroNet:
        def eval(self):
            return self

        def encode_graph_and_state(self, **kwargs):
            return torch.zeros((1, 2, 128)), torch.zeros((1, 128))

        def encode_coop_feature(self, state_feat):
            return torch.zeros((1, CO_FEATURE_DIM))

        def decode_with_coop(self, edge_inputs, **kwargs):
            # Pick edge_index 1 (which leads to (80, 90)) when available, else 0
            logits = torch.full((1, edge_inputs.shape[1]), -1e9)
            logits[0, min(1, edge_inputs.shape[1] - 1)] = 0.0
            return logits

    def _run_merge_completion_case(
        use_shaper: bool,
        bonus: float,
        fast_rl_mode: bool = False,
        premature: bool = False,
    ):
        gt = np.full((180, 180), 255, dtype=np.uint8)
        gt[0:4, :] = 1
        gt[-4:, :] = 1
        gt[:, 0:4] = 1
        gt[:, -4:] = 1
        if premature:
            gt[92:96, :96] = 1
            gt[:96, 92:96] = 1

        shaper = RewardShaper(RewardConfig(team_completion_bonus=bonus)) if use_shaper else None
        env = FastSlowEnv(
            n_agent=2,
            ground_truth_array=gt,
            start_position=(50, 90) if not premature else (50, 50),
            team_roles=("HEAVY", "SCOUT"),
            regime="range_25m",
            max_steps=25,
            seed=61,
            done_explored_thresh=0.95,
            reward_shaper=shaper,
            enable_reward_shaping=use_shaper,
            fast_rl_mode=fast_rl_mode,
            enable_lipschitz_portal=False,
        )
        # Robot 0 knows x in [45, 176) (~76% < 95%); Robot 1 knows x in [4, 60) (~33% < 95%).
        # Initially distance between (60, 90) and (170, 90) is 110 px > 100 px HIGH_BW range.
        env.robot_positions[0] = np.array([60, 90], dtype=np.int64)
        env.robot_positions[1] = np.array([170, 90], dtype=np.int64)
        if premature:
            # Sealed NW room so host belief has 0 valid frontiers at ~28% GT coverage
            sub_box = np.full((180, 180), 127, dtype=np.uint8)
            sub_box[0:4, :96] = 1
            sub_box[:96, 0:4] = 1
            sub_box[92:96, :96] = 1
            sub_box[:96, 92:96] = 1
            sub_box[4:92, 4:92] = 255
            env.robot_beliefs[0] = sub_box.copy()
            env.robot_beliefs[1] = sub_box.copy()
            env.robot_positions[0] = np.array([60, 50], dtype=np.int64)
            env.robot_positions[1] = np.array([85, 50], dtype=np.int64)
        else:
            env.robot_beliefs[0][:] = 127
            env.robot_beliefs[0][0:4, 45:] = 1
            env.robot_beliefs[0][-4:, 45:] = 1
            env.robot_beliefs[0][:, -4:] = 1
            env.robot_beliefs[0][4:176, 45:176] = 255
            env.robot_beliefs[1][:] = 127
            env.robot_beliefs[1][0:4, :60] = 1
            env.robot_beliefs[1][-4:, :60] = 1
            env.robot_beliefs[1][:, 0:4] = 1
            env.robot_beliefs[1][4:176, 4:60] = 255
        env.self_only_beliefs[0] = env.robot_beliefs[0].copy()
        env.self_only_beliefs[1] = env.robot_beliefs[1].copy()
        env._team_union_belief = env.robot_beliefs[0].copy()
        env._team_union_belief[env.robot_beliefs[1] == 255] = 255

        # Give Robot 0 a 2-node graph [(60, 90), (80, 90)] so edge 1 moves Robot 0 to (80, 90) (90 px <= 100 px HIGH_BW from Robot 1!)
        # and Robot 1 a 1-node graph so it stays put.
        p0_start = tuple(env.robot_positions[0].tolist())
        p1_start = tuple(env.robot_positions[1].tolist())
        coords0 = np.array([p0_start, (80, int(p0_start[1]))], dtype=np.int64)
        gg0 = env.graph_generators[0]
        gg0.node_coords = coords0
        gg0.node_utility = np.zeros(2, dtype=np.float32)
        gg0.guidepost = np.zeros((2, 1), dtype=np.float32)
        gg0._rebuild_graph_edges(coords0, env.robot_beliefs[0], gg0.graph, max_edge_len=30.0)

        coords1 = np.array([p1_start], dtype=np.int64)
        gg1 = env.graph_generators[1]
        gg1.node_coords = coords1
        gg1.node_utility = np.zeros(1, dtype=np.float32)
        gg1.guidepost = np.zeros((1, 1), dtype=np.float32)
        gg1._rebuild_graph_edges(coords1, env.robot_beliefs[1], gg1.graph, max_edge_len=30.0)

        # Start at step 14 so merge happens at step 15 -> 2-step closure streak completes at step 16 -> recall closes at step 17
        env.step_count = 14
        out = env.run_episode(policy_net=_PickNodeZeroNet(), greedy=True, collect_experience=True)
        return env, out

    # 1. RL mode (fast_rl_mode=True, use_shaper=False) -> +40.0 bonus + term_done=1.0 on last active tuples
    env_rl, out_rl = _run_merge_completion_case(use_shaper=False, bonus=40.0, fast_rl_mode=True)
    assert out_rl["metrics"]["decentralized_done"] is True
    assert out_rl["metrics"]["success"] is True
    assert env_rl.done is True
    buf_rl = out_rl["buffer"]
    # SCOUT peer 1 enters stand_down at step 17 (before step 18), so its stand_down wait tuple at step 18 MUST be masked!
    assert len(buf_rl[9]) == 7  # 4 active steps for host 0 (steps 15..18) + 3 active steps for peer 1 (steps 15..17)
    assert len(buf_rl[10]) == 7
    # Each robot's last active tuple must have term_done=1.0 and terminal +40 bonus; earlier tuples stay 0.0
    assert float(buf_rl[10][-1].item()) == 1.0  # host 0 last active tuple
    assert float(buf_rl[10][-2].item()) == 1.0  # peer 1 last active tuple (step 16, before stand_down skip!)
    assert sum(float(t.item()) for t in buf_rl[10]) == pytest.approx(2.0)
    assert float(buf_rl[9][-1].item()) >= 35.0
    assert float(buf_rl[9][-2].item()) >= 35.0

    # 2. Custom shaper bonus (42.5)
    env_sh, out_sh = _run_merge_completion_case(use_shaper=True, bonus=42.5, fast_rl_mode=True)
    assert out_sh["metrics"]["success"] is True
    buf_sh = out_sh["buffer"]
    assert sum(float(t.item()) for t in buf_sh[10]) == pytest.approx(2.0)
    assert float(buf_sh[9][-1].item()) >= 37.0
    assert float(buf_sh[9][-2].item()) >= 37.0

    # 3. Evaluation mode (fast_rl_mode=False, enable_reward_shaping=False) -> NO privileged +40 bonus!
    env_ev, out_ev = _run_merge_completion_case(use_shaper=False, bonus=40.0, fast_rl_mode=False)
    assert out_ev["metrics"]["decentralized_done"] is True
    assert all(float(r.item()) < 10.0 for r in out_ev["buffer"][9])

    # 4. Premature closure in RL mode -> -10.0 penalty (NO +40 bonus!)
    env_pm, out_pm = _run_merge_completion_case(use_shaper=False, bonus=40.0, fast_rl_mode=True, premature=True)
    assert out_pm["metrics"]["decentralized_done"] is True
    assert out_pm["metrics"]["premature_closure"] is True
    assert out_pm["metrics"]["success"] is False
    buf_pm = out_pm["buffer"]
    assert sum(float(t.item()) for t in buf_pm[10]) == pytest.approx(2.0)
    assert float(buf_pm[9][-1].item()) <= -5.0
    assert float(buf_pm[9][-2].item()) <= -5.0


def test_task3_host_closure_32bit_recall_termination_and_scout_safety():
    from env.fs_env import FastSlowEnv
    from maps.procthor_adapter import HAZARD_HEAVY_ONLY, ROOM_TYPE_IDS, ProcTHORBuilding
    from planner.mock_slow_planner import SlowPlan

    class _SpyAsyncPlanner:
        def __init__(self):
            self.submit_calls = []

        def is_request_pending(self, robot_id: int) -> bool:
            return False

        def submit_plan_request(self, **kwargs) -> int:
            rid = int(kwargs.get("self_state", {}).get("robot_id", kwargs.get("robot_id", -1)))
            self.submit_calls.append(rid)
            return len(self.submit_calls)

        def poll_completed_plan(self, **kwargs):
            return None

    # (a) Light SCOUT with empty valid_frontiers behind HAZARD_HEAVY_ONLY NEVER sets host_confirmed
    h, w = 320, 320
    occ = np.full((h, w), 1, dtype=np.uint8)
    occ[20:300, 20:300] = 255
    occ[20:300, 156:164] = 1
    occ[140:180, 156:164] = 255  # heavy-only doorway
    hz = np.zeros((h, w), dtype=np.uint8)
    hz[140:180, 156:164] = HAZARD_HEAVY_ONLY
    room = np.full((h, w), ROOM_TYPE_IDS["CORRIDOR"], dtype=np.uint8)
    room[occ == 1] = ROOM_TYPE_IDS["WALL"]
    b_scout = ProcTHORBuilding(
        house_id="t3_scout_trap",
        split="train",
        occupancy=occ,
        room_type_grid=room,
        rf_shield_grid=np.zeros((h, w), dtype=np.float32),
        hazard_grid=hz,
        start_position=(80, 160),
        num_rooms=2,
        map_h=h,
        map_w=w,
    )
    env_sc = FastSlowEnv(
        n_agent=2,
        building=b_scout,
        team_roles=("SCOUT", "HEAVY"),
        regime="range_8m_blackout30",
        max_steps=40,
        seed=11,
        enable_lipschitz_portal=False,
    )
    # SCOUT (robot 0) has scanned west wing completely (closed walls + heavy_only barrier -> 0 valid frontiers)
    env_sc.robot_beliefs[0][:] = 127
    env_sc.robot_beliefs[0][16:304, 16:164] = 1
    env_sc.robot_beliefs[0][20:300, 20:156] = 255
    env_sc.robot_positions[0] = np.array([80, 160], dtype=np.int64)
    env_sc.robot_positions[1] = np.array([250, 160], dtype=np.int64)
    env_sc.step_count = 15
    for _ in range(3):
        env_sc.prepare_step_observations()
        env_sc.step([0, 0])
    assert len(env_sc.valid_frontiers[0]) == 0
    assert env_sc.host_confirmed[0] is False
    assert env_sc.closure_confirm_streak[0] == 0
    assert env_sc._check_decentralized_done() is False
    assert env_sc.done is False

    # (b) Zero-GT invariance: mutating hidden GT / explored_rate / all_explored_rate CANNOT trigger closure
    gt_open = np.full((360, 420), 255, dtype=np.uint8)
    gt_open[0:8, :] = 1
    gt_open[-8:, :] = 1
    gt_open[:, 0:8] = 1
    gt_open[:, -8:] = 1
    env_gt_a = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt_open,
        start_position=(60, 180),
        team_roles=("HEAVY", "HEAVY"),
        regime="range_25m",
        max_steps=40,
        seed=13,
        done_explored_thresh=0.95,
        enable_lipschitz_portal=False,
    )
    env_gt_b = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt_open,
        start_position=(60, 180),
        team_roles=("HEAVY", "HEAVY"),
        regime="range_25m",
        max_steps=40,
        seed=13,
        done_explored_thresh=0.95,
        enable_lipschitz_portal=False,
    )
    for e in (env_gt_a, env_gt_b):
        # Leave genuine open frontier around x=300 so valid_frontiers is non-empty
        e.robot_beliefs[0][:] = 127
        e.robot_beliefs[0][0:8, :300] = 1
        e.robot_beliefs[0][-8:, :300] = 1
        e.robot_beliefs[0][:, 0:8] = 1
        e.robot_beliefs[0][8:352, 8:300] = 255
        e.step_count = 16
    env_gt_b.ground_truth[:, 310:] = 1
    env_gt_b.explored_rate = 1.0
    env_gt_b.all_explored_rate = [1.0, 1.0]
    assert env_gt_b._check_decentralized_done() is False
    env_gt_a.prepare_step_observations()
    env_gt_b.prepare_step_observations()
    assert env_gt_a.host_confirmed == env_gt_b.host_confirmed == [False, False]
    assert env_gt_a.closure_confirm_streak == env_gt_b.closure_confirm_streak == [0, 0]
    assert env_gt_b._check_decentralized_done() is False

    # (c) HEAVY 2-step closure -> LLM skip -> 32-bit RECALL(6) -> blackout guard -> active CLOSURE_RDV sweep -> peer ACK(7) -> stand_down -> done
    spy = _SpyAsyncPlanner()
    room_open = np.full((360, 420), ROOM_TYPE_IDS["CORRIDOR"], dtype=np.uint8)
    room_open[gt_open == 1] = ROOM_TYPE_IDS["WALL"]
    b_open = ProcTHORBuilding(
        house_id="t3_open_recall",
        split="train",
        occupancy=gt_open.copy(),
        room_type_grid=room_open,
        rf_shield_grid=np.zeros((360, 420), dtype=np.float32),
        hazard_grid=np.zeros((360, 420), dtype=np.uint8),
        start_position=(60, 180),
        num_rooms=2,
        map_h=360,
        map_w=420,
    )
    env = FastSlowEnv(
        n_agent=3,
        building=b_open,
        team_roles=("HEAVY", "SCOUT", "HEAVY"),
        regime="range_8m_blackout30",
        max_steps=60,
        seed=19,
        slow_planner=spy,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    # Full clean belief for host 0 (0 valid frontiers)
    env.robot_beliefs[0] = gt_open.copy()
    env.self_only_beliefs[0] = gt_open.copy()
    for vp in ((60, 180), (140, 180), (240, 180), (340, 180)):
        env.graph_generators[0].update_decentralized_graph(
            own_pos=np.array(vp, dtype=np.int64),
            robot_belief=env.robot_beliefs[0],
            frontiers=np.zeros((0, 2), dtype=np.int32),
            known_teammate_positions=[],
            step=0,
        )
    # Robot 1 within 5*32=160px (80px away), Robot 2 beyond 160px (280px away)
    env.robot_positions[0] = np.array([60, 180], dtype=np.int64)
    env.robot_positions[1] = np.array([140, 180], dtype=np.int64)
    env.robot_positions[2] = np.array([340, 180], dtype=np.int64)
    env.graph_generators[1].initialize_graph(
        env.robot_positions[1], env.robot_beliefs[1], np.zeros((0, 2), dtype=np.int32)
    )
    env.graph_generators[2].initialize_graph(
        env.robot_positions[2], env.robot_beliefs[2], np.zeros((0, 2), dtype=np.int32)
    )
    env.teammate_intent_beliefs[0][2] = {
        "robot_id": 2,
        "mode": "EXPLORE",
        "wx": 340.0,
        "wy": 180.0,
        "matched_cid": None,
        "target_coord": (340.0, 180.0),
        "unsynced_gain_lvl": 3,
        "last_comm_step": 10,
    }

    env.step_count = 14
    env.step([0, 0, 0])  # step_count = 15 -> streak 1
    assert env.closure_confirm_streak[0] == 1
    assert env.host_confirmed[0] is False

    env.step([0, 0, 0])  # step_count = 16 -> streak 2 -> host_confirmed[0] = True
    assert env.host_confirmed[0] is True
    assert env.steps_to_host_closure == 16
    assert env.recall_host_id == 0
    assert env._check_decentralized_done() is False

    # During blackout (step 16 % 45 < 30): LLM skipped, flag==6, active CLOSURE_RDV sweep, NO blackout teleport!
    calls_before = len(spy.submit_calls)
    env.prepare_step_observations()
    assert 0 not in spy.submit_calls[calls_before:]
    assert env._compute_local_anomaly_flag(0) == ANOMALY_MISSION_COMPLETE_RECALL
    assert env.stand_down[0] is False
    assert env.current_plans[0] is not None
    assert env.current_plans[0].mode == "CLOSURE_RDV"
    assert len(env.current_plans[0].macro_path) >= 1
    assert env.recall_received[1] is False and env.recall_received[2] is False

    # Clear RF window (step 30 % 45 >= 30): Peer 1 (80px <= 160px) receives 6, Peer 2 (280px > 160px) stays False
    env.step_count = 30
    env.prepare_step_observations()
    assert env.recall_received[1] is True
    assert env.stand_down[1] is True
    assert env.recall_source_anchor[1] is not None
    assert env.recall_received[2] is False
    assert env.stand_down[2] is False
    assert env._check_decentralized_done() is False

    # Peer 1 holds stationary (d_step == 0) & skips slow LLM & emits ACK (7)
    p1_pos = env.robot_positions[1].copy()
    env.graph_generators[1].node_coords = np.array([[140, 180], [160, 180]], dtype=np.int64)
    env.graph_generators[1].node_utility = np.zeros(2, dtype=np.float32)
    env.graph_generators[1].guidepost = np.zeros((2, 1), dtype=np.float32)
    env._last_prepared_obs[1]["edge_inputs"][0, 0] = 1
    # Stood-down peer 1 with a stale EXPLORE plan must NOT contribute to target_overlap evaluation
    env.current_plans[1] = SlowPlan(
        mode="EXPLORE",
        target_sequence=[],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="stale_peer1",
        macro_path=[(260.0, 180.0)],
        created_step=10,
    )
    env.current_plans[2] = SlowPlan(
        mode="EXPLORE",
        target_sequence=[],
        rendezvous_hub=None,
        predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False,
        reason_summary="active_peer2",
        macro_path=[(260.0, 180.0)],
        created_step=10,
    )
    eval_before_sd = env.target_eval_steps
    overlap_before_sd = env.target_overlap_steps
    calls_before_p1 = len(spy.submit_calls)
    env.step([0, 0, 0])  # step_count = 31
    assert env.target_eval_steps == eval_before_sd
    assert env.target_overlap_steps == overlap_before_sd
    assert np.array_equal(env.robot_positions[1], p1_pos)
    assert env._compute_local_anomaly_flag(1) == ANOMALY_RECALL_ACK

    env.prepare_step_observations()
    assert 1 not in spy.submit_calls[calls_before_p1:]
    assert env.peer_recall_confirmed[0][1] is True
    assert env.peer_recall_confirmed[0][2] is False
    assert env.stand_down[0] is False
    # Sweep target for host 0 points toward un-ACKed Peer 2 side (x > 200)
    assert float(env.current_plans[0].macro_path[-1][0]) >= 200.0

    # Bring host 0 within reliable narrowband range (60 px <= 3.5*32=112 px, still > 32 px HIGH_BW) of Peer 2 -> Peer 2 receives 6 -> ACK 7 -> host stands down -> episode terminates!
    p2_now = env.robot_positions[2]
    env.robot_positions[0] = np.array([max(20, int(p2_now[0]) - 60), int(p2_now[1])], dtype=np.int64)
    env.step_count = 32
    env.prepare_step_observations()
    assert env.recall_received[2] is True
    assert env.stand_down[2] is True
    assert env._check_decentralized_done() is True

    # Peer 2 emits 7 back on next comm cycle -> host 0 learns all peers confirmed -> host stands down!
    env.step_count = 33
    env.prepare_step_observations()
    assert env.peer_recall_confirmed[0][2] is True
    assert env.stand_down[0] is True

    p0_hold = env.robot_positions[0].copy()
    env.graph_generators[0].node_coords = np.array([[220, 180], [240, 180]], dtype=np.int64)
    env.graph_generators[0].node_utility = np.zeros(2, dtype=np.float32)
    env.graph_generators[0].guidepost = np.zeros((2, 1), dtype=np.float32)
    env._last_prepared_obs[0]["edge_inputs"][0, 0] = 1
    _, done_end, info_end = env.step([0, 0, 0])
    assert np.array_equal(env.robot_positions[0], p0_hold)
    assert done_end is True
    assert env.done is True
    assert info_end["decentralized_done"] is True
    assert info_end["steps_to_host_closure"] == 16
    assert info_end["recall_propagation_steps"] >= 1


def test_task3_host_recall_sweep_preserves_lipschitz_portal():
    import math
    from env.fs_env import FastSlowEnv
    from maps.procthor_adapter import ROOM_TYPE_IDS, ProcTHORBuilding

    # U-room geometry with central dividing wall forcing detour around y >= 206 (rho > 1.8)
    h, w = 280, 280
    gt = np.full((h, w), 255, dtype=np.uint8)
    gt[0:8, :] = 1
    gt[-8:, :] = 1
    gt[:, 0:8] = 1
    gt[:, -8:] = 1
    gt[8:206, 108:120] = 1
    room = np.full((h, w), ROOM_TYPE_IDS["CORRIDOR"], dtype=np.uint8)
    room[gt == 1] = ROOM_TYPE_IDS["WALL"]
    b_u = ProcTHORBuilding(
        house_id="t3_u_wall_portal",
        split="train",
        occupancy=gt.copy(),
        room_type_grid=room,
        rf_shield_grid=np.zeros((h, w), dtype=np.float32),
        hazard_grid=np.zeros((h, w), dtype=np.uint8),
        start_position=(75, 220),
        num_rooms=1,
        map_h=h,
        map_w=w,
    )
    env = FastSlowEnv(
        n_agent=2,
        building=b_u,
        team_roles=("HEAVY", "HEAVY"),
        regime="range_8m_blackout30",
        max_steps=40,
        seed=29,
        enable_lipschitz_portal=True,
        enable_reward_shaping=False,
        topo_update_interval=1,
    )
    env.robot_beliefs[0] = gt.copy()
    env.self_only_beliefs[0] = gt.copy()
    env.host_confirmed[0] = True
    env.stand_down[0] = False
    # Seed bottom-doorway cluster + right-wing nodes across the dividing wall so the
    # Euclidean-closest community centroid from (75, 60) sits across the wall at (145, 60),
    # forcing detour around y >= 206 and triggering Lipschitz portal insertion (rho > 1.8).
    env.graph_generators[0].update_decentralized_graph(
        own_pos=np.array([75, 220], dtype=np.int64),
        robot_belief=env.robot_beliefs[0],
        frontiers=np.zeros((0, 2), dtype=np.int32),
        known_teammate_positions=[],
        synced_route_nodes=[(145, 60)],
        step=0,
    )
    env.robot_positions[0] = np.array([75, 60], dtype=np.int64)
    env.robot_positions[1] = np.array([145, 60], dtype=np.int64)
    env.teammate_intent_beliefs[0][1] = {
        "robot_id": 1,
        "mode": "EXPLORE",
        "wx": 145.0,
        "wy": 60.0,
        "matched_cid": None,
        "target_coord": (145.0, 60.0),
        "unsynced_gain_lvl": 2,
        "last_comm_step": 3,
    }

    # Step 5 (blackout window -> no rx_any) AND step 30 (clear window -> Peer 1 EXPLORE rx)
    for st in (5, 30):
        env.step_count = st
        obs = env.prepare_step_observations()
        portal_evs = [
            e
            for e in env.events_log
            if e.get("event") == "lipschitz_portal" and e.get("robot_id") == 0 and e.get("step") == st
        ]
        assert len(portal_evs) == 1
        portal_pt = (float(portal_evs[0]["portal"][0]), float(portal_evs[0]["portal"][1]))
        assert env.current_plans[0] is not None
        assert env.current_plans[0].mode == "CLOSURE_RDV"
        assert env.current_plans[0].macro_path
        first_wp = env.current_plans[0].macro_path[0]
        assert math.hypot(float(first_wp[0]) - portal_pt[0], float(first_wp[1]) - portal_pt[1]) < 1e-3
        # Rebuilt observation must carry positive b_feat guidance anchored at the preserved portal
        n_loc = int(obs[0]["n_nodes"])
        coords = env.graph_generators[0].node_coords[:n_loc].astype(np.float64)
        p_idx = int(np.argmin(np.linalg.norm(coords - np.asarray(portal_pt, dtype=np.float64), axis=1)))
        assert float(obs[0]["node_features_raw"][p_idx, 4]) > 0.25


def test_task3_rendezvous_ignores_zero_delta_already_synced_peer():
    from env.fs_env import FastSlowEnv
    from planner.mock_slow_planner import SlowPlan

    b = _make_synthetic_procthor_building()
    env = FastSlowEnv(
        n_agent=3,
        building=b,
        team_roles=("HEAVY", "HEAVY", "HEAVY"),
        regime="range_25m",
        max_steps=40,
        seed=77,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    # Sync robot 0 and robot 1 at step 0 while robot 2 stays far out of HIGH_BW
    env.robot_positions[0] = np.array([70, 100], dtype=np.int64)
    env.robot_positions[1] = np.array([85, 100], dtype=np.int64)
    env.robot_positions[2] = np.array([340, 340], dtype=np.int64)
    env.prepare_step_observations()
    assert bool(env.pair_unsynced[0][1]) is False
    assert int(env.last_highbw_sync_matrix[0, 1]) == 0
    assert bool(env.pair_unsynced[0][2]) is True

    # Separate robot 1 beyond HIGH_BW (100px) so CommChannel marks was_disconnected=True, keeping 0&1 identical
    env.robot_beliefs[0] = env.robot_beliefs[1].copy()
    env.unsynced_cells[0] = 0
    env.unsynced_cells[1] = 0
    env.robot_positions[1] = np.array([210, 100], dtype=np.int64)
    env.step_count = 1
    env.prepare_step_observations()

    cids = sorted(env.topo_managers[0].communities.keys())
    hub = cids[-1]
    env.step_count = 5
    env.last_replan_step[0] = 5
    env.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[hub],
            rendezvous_hub=hub,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="wait_for_peer2",
            macro_path=[tuple(env.topo_managers[0].communities[hub].centroid)],
            created_step=5,
        ),
        step=5,
    )
    # Robot 1 crosses back within HIGH_BW (delta_sum==0, pair_unsynced[0][1]==False) while peer 2 is still unsynced
    env.robot_positions[1] = np.array([85, 100], dtype=np.int64)
    env.step_count = 6
    env.prepare_step_observations()
    assert env.last_delta_m_synced[0] == 0
    assert env.current_plans[0].mode == "RENDEZVOUS"
    assert env.i_rdv[0] == 1.0
    assert env.last_replan_step[0] == 5
    assert not any(
        e.get("event") == "exit_rdv_to_explore" and e.get("reason") == "highbw_sync_complete"
        for e in env.events_log
    )

    # Normal timeout exit also preserves interval cooldown (does NOT rewind last_replan_step)
    env.step_count = 20
    env.prepare_step_observations()
    assert env.current_plans[0].mode == "EXPLORE"
    assert env.last_replan_step[0] == 5

    # Actual sync with unsynced peer 2 DOES exit on highbw_sync_complete and allows immediate replan
    env.step_count = 25
    env.last_replan_step[0] = 25
    env.adopt_plan(
        0,
        SlowPlan(
            mode="RENDEZVOUS",
            target_sequence=[hub],
            rendezvous_hub=hub,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary="sync_peer2",
            macro_path=[tuple(env.topo_managers[0].communities[hub].centroid)],
            created_step=25,
        ),
        step=25,
    )
    env.robot_positions[2] = np.array([85, 100], dtype=np.int64)
    env.step_count = 26
    env.prepare_step_observations()
    assert env.current_plans[0].mode == "EXPLORE"
    assert env.last_replan_step[0] < 25
    assert any(
        e.get("event") == "exit_rdv_to_explore" and e.get("reason") == "highbw_sync_complete"
        for e in env.events_log
    )


def test_task8_extended_metrics_and_reflection_enable_memory_flag():
    """Verify ReflectionManager(enable_memory=False), FastSlowEnv extended stats, and aggregate_summary NaN safety."""
    import json
    import math
    from env.fs_env import FastSlowEnv
    from planner.reflection_manager import ReflectionManager
    from planner.mock_slow_planner import SlowPlan
    from train_and_eval.eval_comm_stress import aggregate_summary

    # 1. ReflectionManager with enable_memory=False: Event A replan still triggers, memory queue stays empty
    rm_nomem = ReflectionManager(
        window_size=3,
        i_min=0.35,
        d_progress_min=8.0,
        enabled_event_a=True,
        enabled_event_b=False,
        enable_memory=False,
    )
    rm_nomem.notify_plan_adopted(step=0, target_cid=1, robot_id=0)
    ev_a = None
    for st_i in range(1, 5):
        ev_a = rm_nomem.update_step(
            step=st_i,
            delta_free=0.0,
            target_community_id=1,
            target_frontier_count=5,
            geo_dist_to_target=100.0,
            robot_id=0,
        )
        if ev_a.triggered:
            break
    assert ev_a is not None and ev_a.triggered is True and ev_a.force_replan is True
    assert ev_a.memory_entry is None
    assert rm_nomem.event_a_triggers == 1
    assert rm_nomem.get_memories(0) == []
    assert rm_nomem.get_divergence_log(0) == []

    # 2. FastSlowEnv target_overlap_rate_pct, total_travel_dist, total_comm_mb, high_bw_sync_pair_steps
    gt = np.full((180, 180), 255, dtype=np.uint8)
    gt[0:4, :] = 1
    gt[-4:, :] = 1
    gt[:, 0:4] = 1
    gt[:, -4:] = 1
    env = FastSlowEnv(
        n_agent=2,
        ground_truth_array=gt,
        start_position=(45, 90),
        team_roles=("HEAVY", "HEAVY"),
        regime="range_25m",
        max_steps=6,
        seed=71,
        done_explored_thresh=0.99,
        enable_lipschitz_portal=False,
    )
    # Same region target (< overlap radius)
    env.current_plans[0] = SlowPlan(
        mode="EXPLORE", target_sequence=[], rendezvous_hub=None, predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False, reason_summary="p0", macro_path=[(60.0, 60.0)], created_step=0,
    )
    env.current_plans[1] = SlowPlan(
        mode="EXPLORE", target_sequence=[], rendezvous_hub=None, predicted_teammate_cleared=[],
        switch_to_rdv_after_first_comm=False, reason_summary="p1", macro_path=[(75.0, 60.0)], created_step=0,
    )
    env._record_step_target_overlap()
    # Far apart targets (> overlap radius = 80 px on 180x180)
    env.current_plans[1].macro_path = [(170.0, 170.0)]
    env._record_step_target_overlap()
    m_pre = env.get_episode_metrics()
    assert abs(m_pre["target_overlap_rate_pct"] - 50.0) < 1e-6
    env.prepare_step_observations()
    env.step([0, 0])
    m = env.get_episode_metrics()
    assert m["total_travel_dist"] >= m["max_travel_dist"] >= 0.0
    assert m["total_comm_mb"] >= 0.0
    assert m["high_bw_sync_pair_steps"] >= 1
    assert "steps_to_99_coverage" in m and "merged_95_success" in m and "merged_99_success" in m

    # 3. aggregate_summary NaN/N/A handling and JSON allow_nan=False compliance
    dummy_rows = [
        {
            "config": "IR2",
            "regime": "ideal",
            "seed_idx": 0,
            "success": True,
            "explored_rate": 0.995,
            "team_union_explored_rate": 0.995,
            "mean_ind_explored_rate": 0.995,
            "min_ind_explored_rate": 0.995,
            "all_merged_success_rate": 1.0,
            "merged_95_success": True,
            "merged_99_success": True,
            "mission_compliance_rate": 1.0,
            "max_travel_dist": 1200.0,
            "total_travel_dist": 4000.0,
            "mean_travel_dist": 1000.0,
            "steps": 40,
            "steps_to_95_coverage": 30,
            "steps_to_99_coverage": 40,
            "steps_to_full_merge": 40,
            "overlap_ratio": 1.5,
            "target_overlap_rate_pct": float("nan"),
            "bits_per_step": 100000.0,
            "total_comm_mb": 0.48,
            "high_bw_sync_pair_steps": 120,
            "llm_calls": 0,
            "blocking_wait_ratio": 0.0,
            "async_llm_compute_ratio": 0.0,
            "reconnect_events": 0,
            "rdv_switch_events": 0,
            "closure_rdv_events": 0,
            "event_a_triggers": 0,
            "event_b_triggers": 0,
        }
    ]
    s_rows, s_json = aggregate_summary(dummy_rows, configs=["IR2"], regimes=["ideal"], done_thresh=0.99)
    assert len(s_rows) == 1
    assert s_rows[0]["full_merge_fraction"] == "1/1"
    assert s_rows[0]["target_overlap_rate_pct_mean_std"] == "N/A"
    assert s_json["cells"]["IR2"]["ideal"]["target_overlap_rate_pct"]["mean"] is None
    assert math.isclose(s_json["done_thresh"], 0.99)
    json.dumps(s_json, allow_nan=False)

    # 4. LLMSlowPlanner retired-future accounting when a done-but-unpolled future is replaced
    from planner.llm_slow_planner import LLMSlowPlanner
    from env.topo_community import CommunityGraph, CommunityNode

    pl_ret = LLMSlowPlanner()
    try:
        cg_ret = CommunityGraph(
            nodes={
                0: CommunityNode(0, np.array([50.0, 50.0]), [(50, 50)], 100.0, 4, 4.0, 0.2, False, 0, "CORRIDOR", 2, 0.1, False, False, 2, 20.0),
                1: CommunityNode(1, np.array([150.0, 50.0]), [(150, 50)], 100.0, 6, 6.0, 0.0, False, 0, "BEDROOM", 1, 0.2, False, False, 0, 20.0),
            },
            adj={0: {1: 100.0}, 1: {0: 100.0}},
            node_to_cid={(50, 50): 0, (150, 50): 1},
        )
        call_idx = 0

        async def _fast_fake_call(**kwargs):
            nonlocal call_idx
            call_idx += 1
            return {
                "raw_plan": pl_ret._fallback_heuristic_plan(
                    kwargs["self_state"], kwargs["community_graph"], kwargs["teammate_beliefs"]
                ),
                "latency": 0.01,
                "prompt_tokens": 750,
                "completion_tokens": 20,
                "used_fallback": False,
                "error_message": "",
                "raw_response_text": "{}",
            }

        pl_ret._async_call_vllm = _fast_fake_call  # type: ignore[method-assign]
        st_ret = {"robot_id": 0, "curr_cid": 0, "own_pos": (50.0, 50.0), "step": 1}
        pl_ret.submit_plan_request(st_ret, cg_ret)
        # Wait until future finishes WITHOUT polling, then submit a 2nd request overwriting _inflight[0]
        import time as _time
        for _ in range(100):
            if not pl_ret.is_request_pending(0):
                break
            _time.sleep(0.01)
        pl_ret.submit_plan_request(st_ret, cg_ret)
        pl_ret.drain_inflight_outcomes()
        assert pl_ret.llm_success_calls == 2 and pl_ret.llm_fallback_calls == 0
    finally:
        pl_ret.close()


def test_manage_host_recall_sweep_target_stability_and_rotation():
    """Host recall sweep holds target_pid across distance swaps for 15 steps and rotates across sorted(unacked)."""
    import math
    from env.fs_env import FastSlowEnv

    h, w = 320, 320
    gt = np.full((h, w), 255, dtype=np.uint8)
    gt[0:8, :] = 1
    gt[-8:, :] = 1
    gt[:, 0:8] = 1
    gt[:, -8:] = 1

    env = FastSlowEnv(
        n_agent=4,
        ground_truth_array=gt,
        start_position=(160, 160),
        regime="range_12m_drop50",
        max_steps=60,
        seed=5,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env.robot_beliefs[0] = gt.copy()
    env.self_only_beliefs[0] = gt.copy()
    env.host_confirmed[0] = True
    env.stand_down[0] = False
    for pt in ((160, 160), (200, 160), (260, 160), (60, 160)):
        env.graph_generators[0].update_decentralized_graph(
            own_pos=np.array(pt, dtype=np.int64),
            robot_belief=env.robot_beliefs[0],
            frontiers=np.zeros((0, 2), dtype=np.int32),
            known_teammate_positions=[],
            step=0,
        )
    env._update_topo_for_robot(0)
    cg = env.topo_managers[0].community_graph
    pos_xy = (160.0, 160.0)

    def _set_peer_xy(pid: int, x: float, y: float, step: int) -> None:
        env.teammate_known_positions[0][pid] = np.array([x, y], dtype=np.float64)
        env.teammate_intent_beliefs[0][pid] = {
            "robot_id": pid,
            "mode": "EXPLORE",
            "wx": float(x),
            "wy": float(y),
            "matched_cid": None,
            "last_comm_step": step,
        }

    # Step 0: peer 1 is closest (d=30), peer 2 d=100, peer 3 d=100 -> selects peer 1
    _set_peer_xy(1, 190.0, 160.0, 0)
    _set_peer_xy(2, 260.0, 160.0, 0)
    _set_peer_xy(3, 60.0, 160.0, 0)
    env.step_count = 0
    env._manage_host_recall_sweep(0, cg, pos_xy, [1, 2, 3])
    assert env._recall_sweep_target_pid[0] == 1
    assert env._recall_sweep_last_rotate_step[0] == 0

    # Step 5: peer 1 moves far (d=140) while peer 2 becomes nearest (d=10) -> MUST still hold peer 1 and refresh coords!
    _set_peer_xy(1, 300.0, 160.0, 5)
    _set_peer_xy(2, 170.0, 160.0, 5)
    env.step_count = 5
    env._manage_host_recall_sweep(0, cg, pos_xy, [1, 2, 3])
    assert env._recall_sweep_target_pid[0] == 1
    assert math.hypot(env.current_plans[0].macro_path[-1][0] - 300.0, env.current_plans[0].macro_path[-1][1] - 160.0) <= 25.0

    # Step 15: rotates deterministically in sorted([1, 2, 3]) from 1 -> 2
    env.step_count = 15
    env._manage_host_recall_sweep(0, cg, pos_xy, [1, 2, 3])
    assert env._recall_sweep_target_pid[0] == 2
    assert env._recall_sweep_last_rotate_step[0] == 15

    # Step 22: swap distances again (peer 3 closer than peer 2) -> MUST hold peer 2
    _set_peer_xy(3, 165.0, 160.0, 22)
    _set_peer_xy(2, 280.0, 160.0, 22)
    env.step_count = 22
    env._manage_host_recall_sweep(0, cg, pos_xy, [1, 2, 3])
    assert env._recall_sweep_target_pid[0] == 2

    # Step 30: rotates deterministically 2 -> 3
    env.step_count = 30
    env._manage_host_recall_sweep(0, cg, pos_xy, [1, 2, 3])
    assert env._recall_sweep_target_pid[0] == 3

    # Step 45: rotates deterministically 3 -> 1 (wrap-around without skipping)
    env.step_count = 45
    env._manage_host_recall_sweep(0, cg, pos_xy, [1, 2, 3])
    assert env._recall_sweep_target_pid[0] == 1

    # Step 48: peer 1 ACKs -> unacked=[2, 3], immediately selects nearest of [2, 3] (peer 3 at d=5) and resets timer
    env.step_count = 48
    env._manage_host_recall_sweep(0, cg, pos_xy, [2, 3])
    assert env._recall_sweep_target_pid[0] == 3
    assert env._recall_sweep_last_rotate_step[0] == 48

    # Reset clears cached target & rotation step cleanly
    env.reset()
    assert env._recall_sweep_target_pid == [None, None, None, None]
    assert env._recall_sweep_last_rotate_step == [-1, -1, -1, -1]


def test_extract_valid_frontiers_2hop_doorway_and_exterior_crack():
    """3-hop doorway traversal preserves narrow walled & border-adjacent doorways while rejecting outer-wall cracks."""
    from env.topo_community import extract_valid_frontiers

    # 1. Two-room 320x320 house connected by an 8px (2-block) doorway whose frontier cells
    # all sit at wall_cheb == 1 (touching doorframe corners), opening 3 blocks deeper into a room.
    doorway_b = np.full((320, 320), 127, dtype=np.uint8)
    doorway_b[32:280, 32:280] = 1
    doorway_b[40:272, 40:152] = 255    # explored left room
    doorway_b[40:272, 160:272] = 127   # enclosed unexplored right room (>12 interior blocks)
    doorway_b[148:156, 152:160] = 127  # 8px (2-block) doorway opening through 8px divider wall

    v_dw, n_dw, sz_dw = extract_valid_frontiers(doorway_b)
    assert len(v_dw) >= 2 and n_dw >= 1 and sum(sz_dw) == len(v_dw)

    # 1b. Border-adjacent outer wall within <20px (5 blocks) of map border must NOT erode & collapse interior_hull.
    border_dw = np.full((320, 320), 127, dtype=np.uint8)
    border_dw[8:312, 8:312] = 1        # outer walls right at block 2..77 (< 5 blocks from border!)
    border_dw[16:304, 16:152] = 255
    border_dw[16:304, 160:304] = 127
    border_dw[148:156, 152:160] = 127
    v_bdw, n_bdw, _ = extract_valid_frontiers(border_dw)
    assert len(v_bdw) >= 2 and n_bdw >= 1

    # 1c. Unscanned outer-wing 20px (5-block, uw>=3) open doorway must be preserved before far walls are seen.
    wing_b = np.full((320, 320), 127, dtype=np.uint8)
    wing_b[32:200, 32:180] = 1
    wing_b[40:192, 40:176] = 255
    wing_b[100:120, 172:] = 127        # 5-block wide open corridor mouth into unscanned east wing (no far wall)
    wing_b[100:120, 40:176] = 255
    v_wg, n_wg, _ = extract_valid_frontiers(wing_b)
    assert len(v_wg) >= 5 and n_wg >= 1

    # 2. Explored 320x320 house with an 8px (2-block) crack in its SOUTH outer wall opening directly
    # into unbounded exterior void (NOT enclosed interior) -> must be filtered out as 0 valid frontiers.
    crack_b = np.full((320, 320), 127, dtype=np.uint8)
    crack_b[40:220, 40:280] = 1
    crack_b[48:212, 48:272] = 255
    crack_b[212:220, 152:160] = 127    # 8px (2-block) outer-wall breach into exterior border canvas

    v_cr, n_cr, sz_cr = extract_valid_frontiers(crack_b)
    assert v_cr.shape == (0, 2) and n_cr == 0 and sz_cr == []


def test_manage_host_recall_sweep_anchors_b_marks_stale_and_patrols_hubs():
    """Host recall sweep anchors P_g from pos_xy (nonzero neighbor b_j), excludes ACKed peers from s_j, and patrols hubs after stale arrival."""
    import math
    from env.fs_env import FastSlowEnv
    from env.topo_community import CommunityGraph, CommunityNode

    h, w = 400, 320
    gt = np.full((h, w), 255, dtype=np.uint8)
    gt[0:8, :] = 1
    gt[-8:, :] = 1
    gt[:, 0:8] = 1
    gt[:, -8:] = 1

    env = FastSlowEnv(
        n_agent=3,
        ground_truth_array=gt,
        start_position=(240, 160),
        regime="range_12m_drop50",
        max_steps=60,
        seed=11,
        enable_lipschitz_portal=False,
        topo_update_interval=1,
    )
    env.robot_beliefs[0] = gt.copy()
    env.self_only_beliefs[0] = gt.copy()
    for pt in ((240, 160), (220, 160), (160, 160), (100, 160), (40, 160)):
        env.graph_generators[0].update_decentralized_graph(
            own_pos=np.array(pt, dtype=np.int64),
            robot_belief=env.robot_beliefs[0],
            frontiers=np.zeros((0, 2), dtype=np.int32),
            known_teammate_positions=[],
            step=0,
        )

    # Synthetic community graph where host sits at (240,160) in curr_cid=0 whose centroid is 85px away (155,160)
    cg = CommunityGraph(
        nodes={
            0: CommunityNode(0, np.array([155.0, 160.0]), [(155, 160)], 100.0, 0, 0.0, 1.0, True, 0),
            1: CommunityNode(1, np.array([60.0, 160.0]), [(60, 160)], 100.0, 0, 0.0, 1.0, True, 0),
        },
        adj={0: {1: 95.0}, 1: {0: 95.0}},
        node_to_cid={(155, 160): 0, (60, 160): 1},
    )
    env.topo_managers[0].community_graph = cg
    env.host_confirmed[0] = True
    env.stand_down[0] = False
    # Peer 1 already ACKed (must NOT pollute s_j), Peer 2 still un-ACKed at stale coord (235, 160)
    env.peer_recall_confirmed[0][1] = True
    env.pair_unsynced[0][1] = True
    env.teammate_intent_beliefs[0][1] = {"robot_id": 1, "mode": "EXPLORE", "wx": 40.0, "wy": 160.0, "matched_cid": 1, "last_comm_step": 0}
    env.teammate_intent_beliefs[0][2] = {"robot_id": 2, "mode": "EXPLORE", "wx": 180.0, "wy": 160.0, "matched_cid": 0, "last_comm_step": 0}

    pos_xy = (240.0, 160.0)
    env.robot_positions[0] = np.array([240, 160], dtype=np.int64)
    env.step_count = 0
    env._manage_host_recall_sweep(0, cg, pos_xy, [2])
    assert env.current_plans[0] is not None
    assert math.hypot(env.current_plans[0].macro_path[0][0] - 240.0, env.current_plans[0].macro_path[0][1] - 160.0) < 1e-3

    # Build obs and confirm immediate neighbors have nonzero b_j AND ACKed peer 1 is excluded from surplus targets
    ob = env._assemble_single_obs(0)
    n_loc = int(ob["n_nodes"])
    assert float(np.max(ob["node_inputs"][:n_loc, 4])) > 0.3
    st_targets, _ = env._build_surplus_targets(0)
    assert all(int(entry["robot_id"]) != 1 for entry in st_targets)

    # After 4 steps still within <=65px of stale peer 2 without ACK, marks checked and patrols hub cid=1 (60,160)
    env.step_count = 4
    env._manage_host_recall_sweep(0, cg, pos_xy, [2])
    assert math.hypot(env.current_plans[0].macro_path[-1][0] - 60.0, env.current_plans[0].macro_path[-1][1] - 160.0) <= 25.0

    # After continuous stepping to step=15 (step_diff >= 15 while continuous_eval), arrival at <=65px
    # STILL marks stale peer 1 checked even when step_diff >= 15; unreachable patrol hub also rotates at +20 steps.
    env.reset()
    env.topo_managers[0].community_graph = CommunityGraph(
        nodes={
            0: CommunityNode(0, np.array([240.0, 160.0]), [(240, 160)], 100.0, 0, 0.0, 1.0, True, 0),
            1: CommunityNode(1, np.array([155.0, 160.0]), [(155, 160)], 100.0, 0, 0.0, 1.0, True, 0),
            2: CommunityNode(2, np.array([60.0, 160.0]), [(60, 160)], 100.0, 0, 0.0, 1.0, True, 0),
        },
        adj={0: {1: 85.0}, 1: {0: 85.0, 2: 95.0}, 2: {1: 95.0}},
        node_to_cid={(240, 160): 0, (155, 160): 1, (60, 160): 2},
    )
    env.host_confirmed[0] = True
    env.stand_down[0] = False
    env.teammate_intent_beliefs[0][1] = {"robot_id": 1, "mode": "EXPLORE", "wx": 200.0, "wy": 160.0, "matched_cid": 0, "last_comm_step": 0}
    env.robot_positions[0] = np.array([40, 160], dtype=np.int64)
    env.step_count = 0
    env._manage_host_recall_sweep(0, env.topo_managers[0].community_graph, (40.0, 160.0), [1])
    env.step_count = 14  # last_eval_step=14 while still >65px away
    env._manage_host_recall_sweep(0, env.topo_managers[0].community_graph, (40.0, 160.0), [1])
    env.step_count = 15  # continuous arrival at step_diff == 15 -> marks peer 1 checked & enters hub patrol!
    env._manage_host_recall_sweep(0, env.topo_managers[0].community_graph, (190.0, 160.0), [1])
    assert 1 in env._recall_checked_peer_coords[0]
    first_hub = env._recall_active_patrol_hub[0]
    assert first_hub is not None
    # Dwelling 20 steps without reaching off-center hub centroid forces rotation to next unvisited hub
    env.step_count = 36
    env._manage_host_recall_sweep(0, env.topo_managers[0].community_graph, (190.0, 160.0), [1])
    assert env._recall_active_patrol_hub[0] != first_hub


def test_ir2_recall_sweep_helper_patrols_hubs_after_stale_arrival():
    """IR2 symmetric recall sweep helper holds <=20px on target, marks stale sites >=3 steps, and patrols hubs."""
    from train_and_eval.eval_comm_stress import (
        _pick_ir2_recall_sweep_next_node,
        _select_ir2_recall_target_and_sweep_hub,
    )
    from config.fs_config import get_role_spec

    coords = np.array([[40, 40], [160, 40], [280, 40], [40, 200], [280, 200]], dtype=np.float64)
    graph = {}
    for u in coords:
        uk = tuple(u)
        graph[uk] = {}
        for v in coords:
            vk = tuple(v)
            if uk != vk:
                graph[uk][vk] = type("E", (), {"to_node": vk, "length": float(np.linalg.norm(u - v))})()

    # Holding within <=20px of target_xy returns None instead of wandering off to highest-degree node
    hold_pos = _pick_ir2_recall_sweep_next_node(
        cur_pos=np.array([40.0, 40.0]),
        target_xy=(45.0, 45.0),
        node_coords=coords,
        graph_dict=graph,
        role_spec=get_role_spec("HEAVY"),
        local_hazard=np.zeros((240, 320), dtype=np.uint8),
        local_belief=np.full((240, 320), 255, dtype=np.uint8),
    )
    assert hold_pos is None

    checked = {}
    visited_hubs = []
    # Step 0: selects peer 1 at stale (45, 45)
    tgt, tgt_xy, rot_step = _select_ir2_recall_target_and_sweep_hub(
        step_idx=0,
        cur_xy=(40.0, 40.0),
        unacked=[1],
        peer_xy_map={1: (45.0, 45.0)},
        peer_last_comm_step={1: 0},
        cur_tgt=None,
        last_rotate_step=-1,
        checked_peer_coords=checked,
        visited_hub_pts=visited_hubs,
        node_coords=coords,
        graph_dict=graph,
    )
    assert tgt == 1 and tgt_xy == (45.0, 45.0) and rot_step == 0

    # Step 4: host stayed within <=65px without ACK -> marks peer 1 checked & selects distant hub (>=90px away)
    tgt2, hub_xy, _ = _select_ir2_recall_target_and_sweep_hub(
        step_idx=4,
        cur_xy=(40.0, 40.0),
        unacked=[1],
        peer_xy_map={1: (45.0, 45.0)},
        peer_last_comm_step={1: 0},
        cur_tgt=tgt,
        last_rotate_step=rot_step,
        checked_peer_coords=checked,
        visited_hub_pts=visited_hubs,
        node_coords=coords,
        graph_dict=graph,
        last_eval_step=3,
    )
    assert tgt2 == 1 and 1 in checked
    assert hub_xy is not None and np.hypot(hub_xy[0] - 40.0, hub_xy[1] - 40.0) >= 90.0

    # Continuous stepping holds active patrol hub across intermediate steps (<20) and rotates after >=20 dwell steps
    patrol_state = {}
    _, hub_init, _ = _select_ir2_recall_target_and_sweep_hub(
        step_idx=5,
        cur_xy=(40.0, 40.0),
        unacked=[1],
        peer_xy_map={1: (45.0, 45.0)},
        peer_last_comm_step={1: 0},
        cur_tgt=tgt2,
        last_rotate_step=rot_step,
        checked_peer_coords=checked,
        visited_hub_pts=visited_hubs,
        node_coords=coords,
        graph_dict=graph,
        last_eval_step=4,
        patrol_hub_state=patrol_state,
    )
    assert patrol_state.get("set_step") == 5
    _, hub_mid, _ = _select_ir2_recall_target_and_sweep_hub(
        step_idx=15,
        cur_xy=(40.0, 40.0),
        unacked=[1],
        peer_xy_map={1: (45.0, 45.0)},
        peer_last_comm_step={1: 0},
        cur_tgt=tgt2,
        last_rotate_step=rot_step,
        checked_peer_coords=checked,
        visited_hub_pts=visited_hubs,
        node_coords=coords,
        graph_dict=graph,
        last_eval_step=14,
        patrol_hub_state=patrol_state,
    )
    assert hub_mid == hub_init and patrol_state.get("set_step") == 5
    _, hub_rot, _ = _select_ir2_recall_target_and_sweep_hub(
        step_idx=26,
        cur_xy=(40.0, 40.0),
        unacked=[1],
        peer_xy_map={1: (45.0, 45.0)},
        peer_last_comm_step={1: 0},
        cur_tgt=tgt2,
        last_rotate_step=rot_step,
        checked_peer_coords=checked,
        visited_hub_pts=visited_hubs,
        node_coords=coords,
        graph_dict=graph,
        last_eval_step=25,
        patrol_hub_state=patrol_state,
    )
    assert hub_rot != hub_init and patrol_state.get("set_step") == 26


