"""Dual-layer communication channel, 24-bit intent packet, and DDCL quantization (R1)."""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from config.fs_config import (
    CO_FEATURE_DIM,
    DDCL_BITS,
    PX_PER_M,
    CommConfig,
    get_comm_config,
)


MODE_EXPLORE: int = 0
MODE_RENDEZVOUS: int = 1


def _validate_int_range(name: str, value: int, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {type(value).__name__}")
    iv = int(value)
    if iv < low or iv > high:
        raise ValueError(f"{name}={iv} out of range [{low}, {high}]")
    return iv


def quantize_xy(x: float, y: float, map_w: float, map_h: float) -> Tuple[int, int]:
    """Quantize continuous world coordinates (x, y) to 6-bit [0, 63] grid indices."""
    if map_w <= 0 or map_h <= 0:
        raise ValueError(f"map_w and map_h must be positive, got ({map_w}, {map_h})")
    qx = int(np.clip(int(float(x) / float(map_w) * 64.0), 0, 63))
    qy = int(np.clip(int(float(y) / float(map_h) * 64.0), 0, 63))
    return qx, qy


def dequantize_xy(qx: int, qy: int, map_w: float, map_h: float) -> Tuple[float, float]:
    """Dequantize 6-bit [0, 63] grid indices back to world bin-center coordinates."""
    qx_i = _validate_int_range("qx", qx, 0, 63)
    qy_i = _validate_int_range("qy", qy, 0, 63)
    if map_w <= 0 or map_h <= 0:
        raise ValueError(f"map_w and map_h must be positive, got ({map_w}, {map_h})")
    x_world = (qx_i + 0.5) / 64.0 * float(map_w)
    y_world = (qy_i + 0.5) / 64.0 * float(map_h)
    return x_world, y_world


def quantize_gain_lvl(unsynced_cells: float, map_area: float) -> int:
    """Quantize unsynced map gain cells into 4-bit [0, 15] bucket."""
    if map_area <= 0:
        return 0
    ratio = max(0.0, float(unsynced_cells) / float(map_area))
    # Saturate at 25% of map area -> level 15
    lvl = int(np.clip(round(ratio / 0.25 * 15.0), 0, 15))
    return lvl


def quantize_eta(eta_steps: float, max_eta_steps: float = 150.0) -> int:
    """Quantize ETA in steps into 4-bit [0, 15] bucket."""
    if eta_steps <= 0:
        return 0
    bucket = int(np.clip(round(float(eta_steps) / max(float(max_eta_steps), 1.0) * 15.0), 0, 15))
    return bucket


def encode_packet(
    robot_id: int,
    mode: int,
    qx: int,
    qy: int,
    unsynced_gain_lvl: int,
    eta_bucket: int,
) -> bytes:
    """Pack strategic intent fields into exactly 24 bits (3 bytes, big-endian).

    Bit layout (MSB -> LSB):
        robot_id (3b) | mode (1b) | qx (6b) | qy (6b) | unsynced_gain_lvl (4b) | eta_bucket (4b)
    """
    rid = _validate_int_range("robot_id", robot_id, 0, 7)
    md = _validate_int_range("mode", mode, 0, 1)
    qx_i = _validate_int_range("qx", qx, 0, 63)
    qy_i = _validate_int_range("qy", qy, 0, 63)
    gain = _validate_int_range("unsynced_gain_lvl", unsynced_gain_lvl, 0, 15)
    eta = _validate_int_range("eta_bucket", eta_bucket, 0, 15)

    packed = (
        (rid << 21)
        | (md << 20)
        | (qx_i << 14)
        | (qy_i << 8)
        | (gain << 4)
        | eta
    ) & 0xFFFFFF
    return packed.to_bytes(3, byteorder="big")


def decode_packet(data: bytes) -> Dict[str, int]:
    """Unpack 3-byte (24-bit) strategic intent packet into validated fields."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"Packet data must be bytes/bytearray, got {type(data).__name__}")
    if len(data) != 3:
        raise ValueError(f"Packet data must be exactly 3 bytes (24 bits), got {len(data)} bytes")

    packed = int.from_bytes(data, byteorder="big")
    return {
        "robot_id": (packed >> 21) & 0x7,
        "mode": (packed >> 20) & 0x1,
        "qx": (packed >> 14) & 0x3F,
        "qy": (packed >> 8) & 0x3F,
        "unsynced_gain_lvl": (packed >> 4) & 0xF,
        "eta_bucket": packed & 0xF,
    }


@dataclass
class IntentPacket24Bit:
    """Strict 24-bit (3-byte) narrowband strategic intent micro-packet."""

    robot_id: int
    mode: int
    qx: int
    qy: int
    unsynced_gain_lvl: int
    eta_bucket: int

    def __post_init__(self) -> None:
        self.robot_id = _validate_int_range("robot_id", self.robot_id, 0, 7)
        self.mode = _validate_int_range("mode", self.mode, 0, 1)
        self.qx = _validate_int_range("qx", self.qx, 0, 63)
        self.qy = _validate_int_range("qy", self.qy, 0, 63)
        self.unsynced_gain_lvl = _validate_int_range(
            "unsynced_gain_lvl", self.unsynced_gain_lvl, 0, 15
        )
        self.eta_bucket = _validate_int_range("eta_bucket", self.eta_bucket, 0, 15)

    def to_bytes(self) -> bytes:
        return encode_packet(
            self.robot_id,
            self.mode,
            self.qx,
            self.qy,
            self.unsynced_gain_lvl,
            self.eta_bucket,
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "robot_id": self.robot_id,
            "mode": self.mode,
            "qx": self.qx,
            "qy": self.qy,
            "unsynced_gain_lvl": self.unsynced_gain_lvl,
            "eta_bucket": self.eta_bucket,
        }

    @classmethod
    def from_bytes(cls, data: bytes) -> "IntentPacket24Bit":
        return cls(**decode_packet(data))

    @staticmethod
    def encode_packet(
        robot_id: int,
        mode: int,
        qx: int,
        qy: int,
        unsynced_gain_lvl: int,
        eta_bucket: int,
    ) -> bytes:
        return encode_packet(robot_id, mode, qx, qy, unsynced_gain_lvl, eta_bucket)

    @staticmethod
    def decode_packet(data: bytes) -> Dict[str, int]:
        return decode_packet(data)

    @staticmethod
    def quantize_xy(x: float, y: float, map_w: float, map_h: float) -> Tuple[int, int]:
        return quantize_xy(x, y, map_w, map_h)

    @staticmethod
    def dequantize_xy(qx: int, qy: int, map_w: float, map_h: float) -> Tuple[float, float]:
        return dequantize_xy(qx, qy, map_w, map_h)


# ---------------------------------------------------------------------------
# DDCL Stochastic Uniform Dithered Quantization ([-1.0, 1.0] fixed range)
# ---------------------------------------------------------------------------


def quantize_ddcl(
    vec: np.ndarray,
    bits: int = DDCL_BITS,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Stochastic dithered uniform quantization over fixed [-1.0, 1.0] range."""
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or int(bits) < 1 or int(bits) > 8:
        raise ValueError(f"DDCL bits must be an integer in [1, 8], got {bits}")
    b = int(bits)
    arr = np.asarray(vec, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)

    levels = (1 << b) - 1
    delta = 2.0 / float(levels)
    if rng is None:
        u = np.random.uniform(0.0, 1.0, size=clipped.shape).astype(np.float32)
    else:
        u = rng.uniform(0.0, 1.0, size=clipped.shape).astype(np.float32)

    q = np.floor((clipped + 1.0) / delta + u)
    return np.clip(q, 0, levels).astype(np.uint8)


def dequantize_ddcl(q: np.ndarray, bits: int = DDCL_BITS) -> np.ndarray:
    """Dequantize DDCL integer codes back to [-1.0, 1.0] float32 vector."""
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or int(bits) < 1 or int(bits) > 8:
        raise ValueError(f"DDCL bits must be an integer in [1, 8], got {bits}")
    b = int(bits)
    levels = (1 << b) - 1
    delta = 2.0 / float(levels)
    q_arr = np.clip(np.asarray(q, dtype=np.float32), 0.0, float(levels))
    return (-1.0 + delta * q_arr).astype(np.float32)


# ---------------------------------------------------------------------------
# Dual-Layer Communication Channel
# ---------------------------------------------------------------------------


@dataclass
class CommStepResult:
    """Outputs of a single communication step across all robots."""

    step: int
    link_states: List[List[str]]
    merged_beliefs: List[np.ndarray]
    delta_m_matrix: np.ndarray
    reconnected_pairs: List[Tuple[int, int]]
    received_packets: Dict[int, Dict[int, Dict[str, int]]]
    received_f_co: Dict[int, Dict[int, np.ndarray]]
    step_bits: Dict[str, Any]


class CommChannel:
    """Dual-layer communication channel (High-BW merge + Narrowband 24b & DDCL).

    Supports 4 regimes using clean Euclidean range thresholds (px_per_m = 4.0):
      - ideal: inf range, 0 drop, no blackout
      - range_25m: 100.0 px high-BW, persistent narrowband outside
      - range_12m_drop50: 48.0 px high-BW, 50% narrowband packet drop
      - range_8m_blackout30: 32.0 px high-BW, periodic 30-step blackout (period 45)
    """

    def __init__(
        self,
        regime: str = "ideal",
        n_agents: int = 4,
        map_shape: Tuple[int, int] = (500, 500),
        config: Optional[CommConfig] = None,
        seed: Optional[int] = None,
        enable_narrowband: Optional[bool] = None,
        enable_ddcl: Optional[bool] = None,
    ) -> None:
        self.config: CommConfig = config if config is not None else get_comm_config(regime)
        self.regime = self.config.regime
        self.n_agents = int(n_agents)
        self.map_shape = (int(map_shape[0]), int(map_shape[1]))  # (H, W)
        self.px_per_m = float(self.config.px_per_m)
        self.high_bw_range_px = float(self.config.high_bw_range_px)
        self.drop_prob = float(self.config.drop_prob)
        self.blackout_period = int(self.config.blackout_period)
        self.blackout_duration = int(self.config.blackout_duration)
        self.co_feature_dim = int(self.config.co_feature_dim)
        self.ddcl_bits = int(self.config.ddcl_bits)
        self.enable_narrowband = (
            bool(enable_narrowband)
            if enable_narrowband is not None
            else bool(self.config.enable_narrowband)
        )
        self.enable_ddcl = (
            bool(enable_ddcl)
            if enable_ddcl is not None
            else bool(self.config.enable_ddcl)
        )

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Per-pair state tracking
        self.was_disconnected = np.zeros((self.n_agents, self.n_agents), dtype=bool)
        self.synced_graph_nodes: List[List[Set[Tuple[int, int]]]] = [
            [set() for _ in range(self.n_agents)] for _ in range(self.n_agents)
        ]
        self.step_bits_log: List[Dict[str, Any]] = []

    def reset(self, n_agents: Optional[int] = None, seed: Optional[int] = None) -> None:
        """Reset channel history and pair connection tracking."""
        if n_agents is not None:
            self.n_agents = int(n_agents)
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        self.was_disconnected = np.zeros((self.n_agents, self.n_agents), dtype=bool)
        self.synced_graph_nodes = [
            [set() for _ in range(self.n_agents)] for _ in range(self.n_agents)
        ]
        self.step_bits_log.clear()

    def is_in_blackout(self, step: int) -> bool:
        """Return True if narrowband channel is in periodic blackout at step."""
        if self.blackout_period <= 0 or self.blackout_duration <= 0:
            return False
        return (int(step) % self.blackout_period) < self.blackout_duration

    def is_high_bw_connected(self, pos_i: Sequence[float], pos_j: Sequence[float]) -> bool:
        """Clean Euclidean distance check for High-BW connectivity."""
        if np.isinf(self.high_bw_range_px):
            return True
        pi = np.asarray(pos_i, dtype=np.float64)
        pj = np.asarray(pos_j, dtype=np.float64)
        return float(np.linalg.norm(pi - pj)) <= self.high_bw_range_px

    def check_link(
        self,
        pos_i: Sequence[float],
        pos_j: Sequence[float],
        step: int,
    ) -> str:
        """Evaluate directional link state ('HIGH_BW', 'NARROWBAND', or 'OFFLINE')."""
        if self.is_high_bw_connected(pos_i, pos_j):
            return "HIGH_BW"
        if not self.enable_narrowband and not self.enable_ddcl:
            return "OFFLINE"
        if self.is_in_blackout(step):
            return "OFFLINE"
        if self.drop_prob > 0.0 and float(self.rng.random()) < self.drop_prob:
            return "OFFLINE"
        return "NARROWBAND"

    @staticmethod
    def merge_beliefs(belief_a: np.ndarray, belief_b: np.ndarray) -> Tuple[np.ndarray, int]:
        """Union two belief grids (255 free & 1 obstacle overwrite 127 unknown).

        Returns (merged_belief, newly_revealed_cells_for_a).
        """
        newly_revealed = int(np.count_nonzero((belief_a == 127) & (belief_b != 127)))
        merged = belief_a.copy()
        merged[belief_b == 1] = 1
        merged[belief_b == 255] = 255
        return merged, newly_revealed

    @staticmethod
    def _connected_components_from_high_bw(link_states: List[List[str]]) -> List[List[int]]:
        """Extract connected components formed by HIGH_BW links."""
        n = len(link_states)
        visited = [False] * n
        comps: List[List[int]] = []
        for start in range(n):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in range(n):
                    if not visited[v] and link_states[u][v] == "HIGH_BW":
                        visited[v] = True
                        stack.append(v)
            comps.append(sorted(comp))
        return comps

    def step_communicate(
        self,
        step: int,
        positions: Sequence[Sequence[float]],
        beliefs: Sequence[np.ndarray],
        global_graph_nodes: Optional[Sequence[Iterable[Tuple[int, int]]]] = None,
        intent_packets: Optional[Sequence[Optional[bytes]]] = None,
        f_co_vectors: Optional[Sequence[Optional[np.ndarray]]] = None,
        multi_hop_merge: bool = True,
    ) -> CommStepResult:
        """Execute one step of dual-layer communication across all n_agents."""
        n = len(positions)
        if n != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} agents, got {n}")
        if len(beliefs) != n:
            raise ValueError(f"Expected {n} beliefs, got {len(beliefs)}")

        link_states: List[List[str]] = [["SELF" if i == j else "OFFLINE" for j in range(n)] for i in range(n)]
        num_high_bw_links = 0
        num_narrowband_links = 0
        num_dropped_links = 0

        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                if self.is_high_bw_connected(positions[i], positions[k]):
                    link_states[i][k] = "HIGH_BW"
                    num_high_bw_links += 1
                else:
                    if not self.enable_narrowband and not self.enable_ddcl:
                        link_states[i][k] = "OFFLINE"
                    elif self.is_in_blackout(step):
                        link_states[i][k] = "OFFLINE"
                        num_dropped_links += 1
                    elif self.drop_prob > 0.0 and float(self.rng.random()) < self.drop_prob:
                        link_states[i][k] = "OFFLINE"
                        num_dropped_links += 1
                    else:
                        link_states[i][k] = "NARROWBAND"
                        num_narrowband_links += 1

        # Prepare graph node sets
        node_sets: List[Set[Tuple[int, int]]] = []
        if global_graph_nodes is not None:
            for gn in global_graph_nodes:
                node_sets.append(set((int(p[0]), int(p[1])) for p in gn))
        else:
            node_sets = [set() for _ in range(n)]

        # Compute delta-only high-BW bits and reconnection events BEFORE belief union
        high_bw_bits = 0
        delta_m_matrix = np.zeros((n, n), dtype=np.int64)
        reconnected_pairs: List[Tuple[int, int]] = []

        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                if link_states[i][k] == "HIGH_BW":
                    # k -> i delta payload
                    newly_shared_cells = int(
                        np.count_nonzero((beliefs[k] != 127) & (beliefs[i] == 127))
                    )
                    delta_m_matrix[i, k] = newly_shared_cells

                    newly_shared_nodes = len(node_sets[k] - self.synced_graph_nodes[i][k])
                    high_bw_bits += newly_shared_cells * 24 + newly_shared_nodes * 48 + 32
                    self.synced_graph_nodes[i][k].update(node_sets[k])

                    if self.was_disconnected[i, k]:
                        reconnected_pairs.append((i, k))
                    self.was_disconnected[i, k] = False
                else:
                    self.was_disconnected[i, k] = True

        # High-BW belief union (component-level multi-hop or direct pairwise)
        merged_beliefs = [b.copy() for b in beliefs]
        if multi_hop_merge:
            comps = self._connected_components_from_high_bw(link_states)
            for comp in comps:
                if len(comp) <= 1:
                    continue
                union_b = beliefs[comp[0]].copy()
                for idx in comp[1:]:
                    union_b[beliefs[idx] == 1] = 1
                    union_b[beliefs[idx] == 255] = 255
                for idx in comp:
                    # Also reflect component-level newly revealed cells in delta_m if > direct
                    comp_gain = int(np.count_nonzero((beliefs[idx] == 127) & (union_b != 127)))
                    for other in comp:
                        if other != idx and delta_m_matrix[idx, other] == 0 and comp_gain > 0:
                            delta_m_matrix[idx, other] = comp_gain
                    merged_beliefs[idx] = union_b.copy()
        else:
            for i in range(n):
                for k in range(n):
                    if i != k and link_states[i][k] == "HIGH_BW":
                        merged_beliefs[i], _ = self.merge_beliefs(merged_beliefs[i], beliefs[k])

        # Narrowband 24-bit packet + DDCL F^co transmission
        narrowband_bits = 0
        received_packets: Dict[int, Dict[int, Dict[str, int]]] = {i: {} for i in range(n)}
        received_f_co: Dict[int, Dict[int, np.ndarray]] = {i: {} for i in range(n)}

        # Quantize sender F^co once per sender (or per link with stochastic dithering)
        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                state = link_states[i][k]
                if state == "NARROWBAND":
                    link_bits = 0
                    if self.enable_narrowband and intent_packets is not None and intent_packets[k] is not None:
                        decoded = decode_packet(intent_packets[k])
                        received_packets[i][k] = decoded
                        link_bits += 24
                    elif self.enable_narrowband and intent_packets is None:
                        link_bits += 24

                    if self.enable_ddcl and f_co_vectors is not None and f_co_vectors[k] is not None:
                        q_vec = quantize_ddcl(f_co_vectors[k], bits=self.ddcl_bits, rng=self.rng)
                        received_f_co[i][k] = dequantize_ddcl(q_vec, bits=self.ddcl_bits)
                        link_bits += self.co_feature_dim * self.ddcl_bits
                    elif self.enable_ddcl and f_co_vectors is None:
                        link_bits += self.co_feature_dim * self.ddcl_bits

                    narrowband_bits += link_bits
                elif state == "HIGH_BW":
                    # On high-BW links, agents also have exact (unquantized or clean) intent/F^co
                    # strictly when the corresponding cooperative channel is enabled.
                    if self.enable_narrowband and intent_packets is not None and intent_packets[k] is not None:
                        received_packets[i][k] = decode_packet(intent_packets[k])
                    if self.enable_ddcl and f_co_vectors is not None and f_co_vectors[k] is not None:
                        received_f_co[i][k] = np.clip(
                            np.asarray(f_co_vectors[k], dtype=np.float32), -1.0, 1.0
                        )

        step_bits = {
            "step": int(step),
            "regime": self.regime,
            "high_bw_bits": int(high_bw_bits),
            "narrowband_bits": int(narrowband_bits),
            "total_bits": int(high_bw_bits + narrowband_bits),
            "num_high_bw_links": int(num_high_bw_links),
            "num_narrowband_links": int(num_narrowband_links),
            "num_dropped_links": int(num_dropped_links),
            "in_blackout": bool(self.is_in_blackout(step)),
        }
        self.step_bits_log.append(step_bits)

        return CommStepResult(
            step=int(step),
            link_states=link_states,
            merged_beliefs=merged_beliefs,
            delta_m_matrix=delta_m_matrix,
            reconnected_pairs=reconnected_pairs,
            received_packets=received_packets,
            received_f_co=received_f_co,
            step_bits=step_bits,
        )

    def get_total_bits(self) -> int:
        """Total cumulative communication bits logged across all steps."""
        return int(sum(entry["total_bits"] for entry in self.step_bits_log))

    def get_mean_bits_per_step(self) -> float:
        """Mean total communication bits per logged step."""
        if not self.step_bits_log:
            return 0.0
        return float(self.get_total_bits()) / float(len(self.step_bits_log))
