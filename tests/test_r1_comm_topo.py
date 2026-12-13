"""Black-box acceptance tests for Milestone 1:
- Unshimmed native IR2 smoke run (NUM_TEST=2, SAVE_GIFS=False)
- PEP 562 lazy imports & Ray cloudpickle serialization
- TopoCommunityManager decentralized community graph compression
- CommChannel & IntentPacket24Bit dual-layer communication & DDCL
"""

import inspect
import os
import subprocess
import sys

import networkx as nx
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from env.comm_channel import (
    MODE_EXPLORE,
    MODE_RENDEZVOUS,
    CommChannel,
    IntentPacket24Bit,
    decode_packet,
    dequantize_ddcl,
    dequantize_xy,
    encode_packet,
    quantize_ddcl,
    quantize_xy,
)
from env.topo_community import TopoCommunityManager


def _make_grid_graph(rows: int, cols: int, spacing: float = 40.0):
    """Build a connected 2D grid graph in world coordinates."""
    g = nx.Graph()
    coords = []
    for r in range(rows):
        for c in range(cols):
            pt = (int(50 + c * spacing), int(50 + r * spacing))
            g.add_node(pt)
            coords.append(pt)
    for r in range(rows):
        for c in range(cols):
            u = (int(50 + c * spacing), int(50 + r * spacing))
            for dr, dc in ((1, 0), (0, 1)):
                nr, nc = r + dr, c + dc
                if nr < rows and nc < cols:
                    v = (int(50 + nc * spacing), int(50 + nr * spacing))
                    g.add_edge(u, v, dist=spacing, weight=1.0 / spacing)
    return g, np.asarray(coords, dtype=np.float64)


def _make_belief(h: int = 400, w: int = 400, free_box=None, frontier_strip=False) -> np.ndarray:
    """Create synthetic belief grid (127=unknown, 255=free, 1=wall)."""
    belief = np.full((h, w), 127, dtype=np.uint8)
    if free_box is None:
        free_box = (20, 20, w - 20, h - 20)
    x0, y0, x1, y1 = free_box
    belief[y0:y1, x0:x1] = 255
    if frontier_strip:
        belief[:, (x0 + x1) // 2 :] = 127
    return belief


# ---------------------------------------------------------------------------
# 1. PEP 562 Lazy Imports, Ray cloudpickle, and Unshimmed Native IR2 Smoke Test
# ---------------------------------------------------------------------------

def test_pep562_lazy_imports_do_not_leak_training_or_eager_load():
    code = """
import sys
import env
import model
assert 'TRAINING' not in sys.modules, f"TRAINING leaked on package import: {sys.modules.get('TRAINING')}"
assert '_root_env' not in sys.modules, "_root_env eagerly loaded"
assert '_root_model' not in sys.modules, "_root_model eagerly loaded"
from env.comm_channel import CommChannel
from env.topo_community import TopoCommunityManager
from model.attention_net import AttentionPolicyNet
assert 'TRAINING' not in sys.modules, "TRAINING leaked on submodule import"
assert '_root_env' not in sys.modules
assert '_root_model' not in sys.modules
print('LAZY_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LAZY_OK" in proc.stdout


def test_ray_cloudpickle_roundtrip_env_and_policynet():
    import ray.cloudpickle as cp
    from env import Env
    from model import PolicyNet

    net = PolicyNet(6, 128)
    restored = cp.loads(cp.dumps(net))
    assert isinstance(restored, PolicyNet)
    assert restored.__class__.__module__ == "model"

    env_cls_restored = cp.loads(cp.dumps(Env))
    assert env_cls_restored is Env or env_cls_restored.__name__ == "Env"


def test_unshimmed_native_ir2_smoke_two_episodes():
    """Run native unshimmed test_driver.run_test() with NUM_TEST=2, SAVE_GIFS=False."""
    runner_script = """
import glob, os, sys, time, importlib.util
import pandas as pd
import ray

def _load_override_params():
    with open('test_parameter.py', 'r') as f:
        src = f.read()
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location('test_parameter', os.path.abspath('test_parameter.py'))
    )
    exec(compile(src, os.path.abspath('test_parameter.py'), 'exec'), mod.__dict__)
    mod.NUM_TEST = 2
    mod.SAVE_GIFS = False
    sys.modules['test_parameter'] = mod
    return mod

_load_override_params()

def _worker_hook():
    import os, sys, importlib.util
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    with open('test_parameter.py', 'r') as f:
        src = f.read()
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location('test_parameter', os.path.abspath('test_parameter.py'))
    )
    exec(compile(src, os.path.abspath('test_parameter.py'), 'exec'), mod.__dict__)
    mod.NUM_TEST = 2
    mod.SAVE_GIFS = False
    sys.modules['test_parameter'] = mod

ray.init(runtime_env={"worker_process_setup_hook": _worker_hook})
import test_driver
assert test_driver.NUM_TEST == 2
assert test_driver.SAVE_GIFS is False

t0 = time.perf_counter()
test_driver.run_test()
elapsed = time.perf_counter() - t0
print(f"SMOKE_WALL_S={elapsed:.2f}")

csvs = sorted(glob.glob(os.path.join(test_driver.log_path, "data_*.csv")))
assert csvs, "No CSV output generated"
df = pd.read_csv(csvs[-1])
assert len(df) == 2, f"Expected 2 episodes in CSV, got {len(df)}"
assert (df['explored'] > 0.90).all(), f"Unexpected low explored rate: {df['explored'].tolist()}"
ray.shutdown()
"""
    proc = subprocess.run(
        [sys.executable, "-c", runner_script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=450,
    )
    assert proc.returncode == 0, f"Native IR2 smoke failed!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "|#Total test: 2" in proc.stdout
    assert "|#Eps skipped: []" in proc.stdout


# ---------------------------------------------------------------------------
# 2. TopoCommunityManager Black-Box Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rows,cols", [(3, 4), (5, 7), (8, 10), (12, 12)])
def test_topo_community_bounds_across_scales(rows, cols):
    g, coords = _make_grid_graph(rows, cols, spacing=40.0)
    mgr = TopoCommunityManager(robot_id=0, map_shape=(600, 600))
    utils = np.zeros(len(coords), dtype=np.float64)
    utils[-3:] = 12.0
    belief = _make_belief(600, 600, free_box=(20, 20, 560, 560), frontier_strip=True)

    cg = mgr.update(
        global_graph=g,
        node_coords=coords,
        node_utility=utils,
        robot_belief=belief,
        own_pos=coords[0],
        step=0,
    )

    assert 10 <= len(cg.nodes) <= 25, f"Expected 10..25 communities for {len(coords)} nodes, got {len(cg.nodes)}"
    assert len(cg.node_to_cid) == len(coords)
    for cid, cnode in cg.nodes.items():
        assert cnode.area > 0.0
        assert cnode.frontier_count >= 0
        assert 0.0 <= cnode.visited_ratio <= 1.0
        assert cnode.is_cleared == (cnode.frontier_count == 0)
    for u, nbrs in cg.adj.items():
        for v, w in nbrs.items():
            assert w > 0.0
            assert pytest.approx(cg.adj[v][u]) == w


def test_topo_community_fiedler_splitting_on_dense_cluster():
    g = nx.complete_graph(20)
    mapping = {i: (60 + (i % 5) * 35, 60 + (i // 5) * 35) for i in range(20)}
    g = nx.relabel_nodes(g, mapping)
    for u, v in g.edges():
        d = float(np.hypot(u[0] - v[0], u[1] - v[1]))
        g[u][v]["dist"] = d
        g[u][v]["weight"] = 1.0 / max(d, 1.0)
    coords = np.asarray(list(g.nodes()), dtype=np.float64)
    utils = np.ones(len(coords), dtype=np.float64) * 2.0

    mgr = TopoCommunityManager(robot_id=1)
    cg = mgr.update(g, coords, utils, robot_belief=None, own_pos=coords[0], step=0)
    assert 10 <= len(cg.nodes) <= 25


def test_topo_community_incremental_cid_persistence():
    g, coords = _make_grid_graph(6, 6, spacing=40.0)
    mgr = TopoCommunityManager(robot_id=0)
    utils = np.ones(len(coords), dtype=np.float64) * 5.0

    cg0 = mgr.update(g, coords, utils, robot_belief=None, own_pos=coords[0], step=0)
    cids_0 = set(cg0.nodes.keys())

    new_pts = [(290, 50), (290, 90)]
    g.add_edge((250, 50), new_pts[0], dist=40.0, weight=1.0 / 40.0)
    g.add_edge(new_pts[0], new_pts[1], dist=40.0, weight=1.0 / 40.0)
    coords1 = np.vstack([coords, np.asarray(new_pts, dtype=np.float64)])
    utils1 = np.ones(len(coords1), dtype=np.float64) * 5.0

    cg1 = mgr.update(g, coords1, utils1, robot_belief=None, own_pos=coords1[0], step=1)
    cids_1 = set(cg1.nodes.keys())
    overlap_ratio = len(cids_0 & cids_1) / max(len(cids_0), 1)
    assert overlap_ratio >= 0.7, f"Expected persistent cids >= 70%, got {overlap_ratio:.2f}"


def test_topo_community_reverse_matching_known_and_unknown_space():
    g, coords = _make_grid_graph(4, 4, spacing=50.0)
    mgr = TopoCommunityManager(robot_id=0, map_shape=(300, 300))

    utils = np.zeros(len(coords), dtype=np.float64)
    utils[0] = 10.0  # (50, 50)
    belief = _make_belief(300, 300, free_box=(20, 20, 220, 220), frontier_strip=False)
    belief[220:, :] = 127

    cg = mgr.update(g, coords, utils, robot_belief=belief, own_pos=coords[-1], step=0)
    frontier_cids = {cid for cid, c in cg.nodes.items() if c.frontier_count > 0}
    assert len(frontier_cids) >= 1

    cid_k, _, in_unk_k = mgr.match_coord_to_community(200.0, 200.0, robot_belief=belief)
    assert in_unk_k is False
    assert cid_k in cg.nodes

    cid_u, target_u, in_unk_u = mgr.match_coord_to_community(200.0, 260.0, robot_belief=belief)
    assert in_unk_u is True
    assert cid_u in frontier_cids
    assert target_u.shape == (2,)


def test_topo_community_strict_decentralization_no_ground_truth():
    init_params = inspect.signature(TopoCommunityManager.__init__).parameters
    update_params = inspect.signature(TopoCommunityManager.update).parameters
    assert "ground_truth" not in init_params
    assert "ground_truth" not in update_params
    mgr = TopoCommunityManager(robot_id=0)
    assert not hasattr(mgr, "ground_truth")


# ---------------------------------------------------------------------------
# 3. CommChannel & IntentPacket24Bit Black-Box Tests
# ---------------------------------------------------------------------------

def test_intent_packet_24bit_roundtrip_and_bounds():
    for rid, mode, qx, qy, gain, eta in [
        (0, MODE_EXPLORE, 0, 0, 0, 0),
        (7, MODE_RENDEZVOUS, 63, 63, 15, 15),
        (3, MODE_EXPLORE, 17, 42, 9, 6),
    ]:
        pkt = IntentPacket24Bit(rid, mode, qx, qy, gain, eta)
        raw = pkt.to_bytes()
        assert isinstance(raw, bytes) and len(raw) == 3
        decoded = IntentPacket24Bit.from_bytes(raw)
        assert decoded == pkt
        assert decode_packet(encode_packet(rid, mode, qx, qy, gain, eta)) == pkt.to_dict()

    qx, qy = quantize_xy(250.0, 125.0, 500.0, 500.0)
    wx, wy = dequantize_xy(qx, qy, 500.0, 500.0)
    assert 0 <= qx <= 63 and 0 <= qy <= 63
    assert abs(wx - 250.0) < 10.0 and abs(wy - 125.0) < 10.0

    for bad_args in [
        (-1, 0, 0, 0, 0, 0),
        (8, 0, 0, 0, 0, 0),
        (0, 2, 0, 0, 0, 0),
        (0, 0, 64, 0, 0, 0),
        (0, 0, 0, -1, 0, 0),
        (0, 0, 0, 0, 16, 0),
        (0, 0, 0, 0, 0, 16),
        (True, 0, 0, 0, 0, 0),
    ]:
        with pytest.raises(ValueError):
            IntentPacket24Bit(*bad_args)

    with pytest.raises(ValueError):
        decode_packet(b"\x00\x01")
    with pytest.raises(ValueError):
        decode_packet(b"\x00\x01\x02\x03")


def test_ddcl_unbiased_quantization_and_bounds():
    rng = np.random.default_rng(123)
    vec = np.array([-1.5, -0.73, -0.1, 0.0, 0.37, 0.91, 2.0], dtype=np.float32)

    q = quantize_ddcl(vec, bits=2, rng=rng)
    assert q.dtype == np.uint8
    assert np.all((q >= 0) & (q <= 3))

    dq = dequantize_ddcl(q, bits=2)
    assert dq.dtype == np.float32
    assert np.all((dq >= -1.0) & (dq <= 1.0))

    true_val = np.full((4000, 3), 0.37, dtype=np.float32)
    true_val[:, 1] = -0.62
    true_val[:, 2] = 0.0
    samples = dequantize_ddcl(quantize_ddcl(true_val, bits=2, rng=rng), bits=2)
    sample_means = samples.mean(axis=0)
    assert np.allclose(sample_means, np.array([0.37, -0.62, 0.0]), atol=0.035)

    for bad_bits in (0, 9, True):
        with pytest.raises(ValueError):
            quantize_ddcl(vec, bits=bad_bits)
        with pytest.raises(ValueError):
            dequantize_ddcl(q, bits=bad_bits)


def test_comm_channel_four_regimes_behavior():
    ch_ideal = CommChannel(regime="ideal", n_agents=2)
    assert ch_ideal.check_link((0.0, 0.0), (1000.0, 1000.0), step=0) == "HIGH_BW"

    ch_25 = CommChannel(regime="range_25m", n_agents=2)
    assert ch_25.check_link((0.0, 0.0), (99.0, 0.0), step=0) == "HIGH_BW"
    assert ch_25.check_link((0.0, 0.0), (101.0, 0.0), step=0) == "NARROWBAND"

    ch_12 = CommChannel(regime="range_12m_drop50", n_agents=2, seed=7)
    assert ch_12.check_link((0.0, 0.0), (47.0, 0.0), step=0) == "HIGH_BW"
    states = [ch_12.check_link((0.0, 0.0), (80.0, 0.0), step=s) for s in range(600)]
    drop_rate = states.count("OFFLINE") / len(states)
    assert 0.40 <= drop_rate <= 0.60, f"Unexpected drop rate {drop_rate}"

    ch_8 = CommChannel(regime="range_8m_blackout30", n_agents=2)
    assert ch_8.check_link((0.0, 0.0), (30.0, 0.0), step=5) == "HIGH_BW"
    for s in range(90):
        expected_offline = (s % 45) < 30
        link = ch_8.check_link((0.0, 0.0), (60.0, 0.0), step=s)
        assert link == ("OFFLINE" if expected_offline else "NARROWBAND")


def test_comm_channel_high_bw_union_delta_bits_and_reconnection():
    ch = CommChannel(regime="range_25m", n_agents=2, map_shape=(100, 100), seed=42)
    b0 = np.full((100, 100), 127, dtype=np.uint8)
    b1 = np.full((100, 100), 127, dtype=np.uint8)
    b0[10:20, 10:20] = 255
    b1[50:60, 50:60] = 255
    b1[50:52, 50:52] = 1

    pkt0 = encode_packet(0, MODE_EXPLORE, 10, 10, 5, 3)
    pkt1 = encode_packet(1, MODE_EXPLORE, 50, 50, 6, 4)
    f0 = np.full(32, 0.5, dtype=np.float32)
    f1 = np.full(32, -0.25, dtype=np.float32)

    res0 = ch.step_communicate(
        step=0,
        positions=[(10.0, 10.0), (200.0, 200.0)],
        beliefs=[b0, b1],
        global_graph_nodes=[[(10, 10)], [(200, 200)]],
        intent_packets=[pkt0, pkt1],
        f_co_vectors=[f0, f1],
    )
    assert res0.link_states[0][1] == "NARROWBAND"
    assert res0.step_bits["high_bw_bits"] == 0
    assert res0.step_bits["narrowband_bits"] > 0
    assert res0.reconnected_pairs == []
    assert int(np.count_nonzero(res0.merged_beliefs[0] != 127)) == 100

    res1 = ch.step_communicate(
        step=1,
        positions=[(10.0, 10.0), (50.0, 10.0)],
        beliefs=[b0, b1],
        global_graph_nodes=[[(10, 10)], [(200, 200)]],
        intent_packets=[pkt0, pkt1],
        f_co_vectors=[f0, f1],
    )
    assert res1.link_states[0][1] == "HIGH_BW"
    assert set(res1.reconnected_pairs) == {(0, 1), (1, 0)}
    assert res1.delta_m_matrix[0, 1] == 100 and res1.delta_m_matrix[1, 0] == 100
    assert int(np.count_nonzero(res1.merged_beliefs[0] != 127)) == 200
    assert int(np.count_nonzero(res1.merged_beliefs[1] != 127)) == 200
    assert res1.step_bits["high_bw_bits"] == 2 * (100 * 24 + 1 * 48 + 32)

    res2 = ch.step_communicate(
        step=2,
        positions=[(10.0, 10.0), (50.0, 10.0)],
        beliefs=res1.merged_beliefs,
        global_graph_nodes=[[(10, 10)], [(200, 200)]],
        intent_packets=[pkt0, pkt1],
        f_co_vectors=[f0, f1],
    )
    assert res2.reconnected_pairs == []
    assert res2.delta_m_matrix.sum() == 0
    assert res2.step_bits["high_bw_bits"] == 2 * 32
