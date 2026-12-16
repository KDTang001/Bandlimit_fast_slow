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
    ANOMALY_NONE,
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
    # Ruling #1: NODE_INPUT_DIM stays 8 in Task 1 while SEMANTIC_NODE_INPUT_DIM is 11
    assert NODE_INPUT_DIM == 8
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

