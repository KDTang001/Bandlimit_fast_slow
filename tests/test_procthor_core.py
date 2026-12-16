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


