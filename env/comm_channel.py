"""Dual-layer communication channel, 24-bit/32-bit intent packets, through-wall RF, and DDCL quantization."""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from config.fs_config import (
    CO_FEATURE_DIM,
    DDCL_BITS,
    PX_PER_M,
    ROLE_SPECS,
    SURPRISE_HEARTBEAT_STEPS,
    WALL_ATTEN_PX,
    CommConfig,
    RobotRoleSpec,
    get_comm_config,
)


MODE_EXPLORE: int = 0
MODE_RENDEZVOUS: int = 1
MODE_CLOSURE_RDV: int = 2

ANOMALY_NONE: int = 0
ANOMALY_BLOCKED_HEAVY: int = 1
ANOMALY_DEEP_WING: int = 2
ANOMALY_HEAVY_RF_SHIELD: int = 3
ANOMALY_STALL_NEED_ASSIST: int = 4
ANOMALY_FRONTIERS_CLEARED: int = 5
ANOMALY_MISSION_COMPLETE_RECALL: int = 6
ANOMALY_RECALL_ACK: int = 7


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


def quantize_eta_or_stall(eta_steps: float, max_eta_steps: float = 150.0) -> int:
    """Quantize ETA or stall severity into 3-bit [0, 7] bucket."""
    if eta_steps <= 0:
        return 0
    bucket = int(np.clip(round(float(eta_steps) / max(float(max_eta_steps), 1.0) * 7.0), 0, 7))
    return bucket


def quantize_known_free(known_free_cells: float, map_area: float) -> int:
    """Quantize locally known free cells into 5-bit [0, 31] level using public canvas area.

    Strictly zero god's-eye leakage: normalizes solely by public map area (map_w * map_h).
    """
    denom_area = max(1.0, float(map_area))
    ratio = max(0.0, float(known_free_cells)) / (0.85 * denom_area)
    return int(np.clip(round(ratio * 31.0), 0, 31))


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


def encode_semantic_packet(
    robot_id: int,
    mode: int,
    qx: int,
    qy: int,
    unsynced_gain_lvl: int,
    eta_or_stall: int,
    anomaly_flag: int,
    known_free_lvl: int,
) -> bytes:
    """Pack semantic intent fields into exactly 32 bits (4 bytes, big-endian).

    Bit layout (MSB -> LSB):
        robot_id (3b) | mode (2b, 0..2) | qx (6b) | qy (6b)
        | unsynced_gain_lvl (4b) | eta_or_stall (3b) | anomaly_flag (3b) | known_free_lvl (5b)
    """
    rid = _validate_int_range("robot_id", robot_id, 0, 7)
    md = _validate_int_range("mode", mode, 0, 2)
    qx_i = _validate_int_range("qx", qx, 0, 63)
    qy_i = _validate_int_range("qy", qy, 0, 63)
    gain = _validate_int_range("unsynced_gain_lvl", unsynced_gain_lvl, 0, 15)
    eta = _validate_int_range("eta_or_stall", eta_or_stall, 0, 7)
    anom = _validate_int_range("anomaly_flag", anomaly_flag, 0, 7)
    kfree = _validate_int_range("known_free_lvl", known_free_lvl, 0, 31)

    packed = (
        (rid << 29)
        | (md << 27)
        | (qx_i << 21)
        | (qy_i << 15)
        | (gain << 11)
        | (eta << 8)
        | (anom << 5)
        | kfree
    ) & 0xFFFFFFFF
    return packed.to_bytes(4, byteorder="big")


def decode_semantic_packet(data: bytes) -> Dict[str, int]:
    """Unpack 4-byte (32-bit) semantic intent packet into validated fields."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"Packet data must be bytes/bytearray, got {type(data).__name__}")
    if len(data) != 4:
        raise ValueError(f"Semantic packet must be exactly 4 bytes (32 bits), got {len(data)} bytes")

    packed = int.from_bytes(data, byteorder="big")
    mode = (packed >> 27) & 0x3
    if mode > 2:
        raise ValueError(f"Decoded reserved mode={mode}; valid modes are 0, 1, 2")

    return {
        "robot_id": (packed >> 29) & 0x7,
        "mode": mode,
        "qx": (packed >> 21) & 0x3F,
        "qy": (packed >> 15) & 0x3F,
        "unsynced_gain_lvl": (packed >> 11) & 0xF,
        "eta_or_stall": (packed >> 8) & 0x7,
        "anomaly_flag": (packed >> 5) & 0x7,
        "known_free_lvl": packed & 0x1F,
    }


def _decode_any_packet(data: bytes) -> Tuple[Dict[str, int], int]:
    """Decode either a 3-byte (24-bit) or 4-byte (32-bit) intent packet."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"Packet data must be bytes/bytearray, got {type(data).__name__}")
    if len(data) == 4:
        return decode_semantic_packet(data), 32
    if len(data) == 3:
        return decode_packet(data), 24
    raise ValueError(f"Intent packet must be 3 or 4 bytes, got {len(data)} bytes")


@dataclass
class IntentPacket32Bit:
    """Strict 32-bit (4-byte) zero-GT semantic intent micro-packet."""

    robot_id: int
    mode: int
    qx: int
    qy: int
    unsynced_gain_lvl: int
    eta_or_stall: int
    anomaly_flag: int
    known_free_lvl: int

    def __post_init__(self) -> None:
        self.robot_id = _validate_int_range("robot_id", self.robot_id, 0, 7)
        self.mode = _validate_int_range("mode", self.mode, 0, 2)
        self.qx = _validate_int_range("qx", self.qx, 0, 63)
        self.qy = _validate_int_range("qy", self.qy, 0, 63)
        self.unsynced_gain_lvl = _validate_int_range(
            "unsynced_gain_lvl", self.unsynced_gain_lvl, 0, 15
        )
        self.eta_or_stall = _validate_int_range("eta_or_stall", self.eta_or_stall, 0, 7)
        self.anomaly_flag = _validate_int_range("anomaly_flag", self.anomaly_flag, 0, 7)
        self.known_free_lvl = _validate_int_range("known_free_lvl", self.known_free_lvl, 0, 31)

    def to_bytes(self) -> bytes:
        return encode_semantic_packet(
            self.robot_id,
            self.mode,
            self.qx,
            self.qy,
            self.unsynced_gain_lvl,
            self.eta_or_stall,
            self.anomaly_flag,
            self.known_free_lvl,
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "robot_id": self.robot_id,
            "mode": self.mode,
            "qx": self.qx,
            "qy": self.qy,
            "unsynced_gain_lvl": self.unsynced_gain_lvl,
            "eta_or_stall": self.eta_or_stall,
            "anomaly_flag": self.anomaly_flag,
            "known_free_lvl": self.known_free_lvl,
        }

    @classmethod
    def from_bytes(cls, data: bytes) -> "IntentPacket32Bit":
        return cls(**decode_semantic_packet(data))

    @staticmethod
    def quantize_xy(x: float, y: float, map_w: float, map_h: float) -> Tuple[int, int]:
        return quantize_xy(x, y, map_w, map_h)

    @staticmethod
    def dequantize_xy(qx: int, qy: int, map_w: float, map_h: float) -> Tuple[float, float]:
        return dequantize_xy(qx, qy, map_w, map_h)

    @staticmethod
    def quantize_known_free(known_free_cells: float, map_area: float) -> int:
        return quantize_known_free(known_free_cells, map_area)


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


def _bresenham_ray(x0: int, y0: int, x1: int, y1: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate integer pixel coordinates along the 8-connected Bresenham ray."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    xs: List[int] = []
    ys: List[int] = []
    x, y = x0, y0
    while True:
        xs.append(x)
        ys.append(y)
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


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
    relayed_packets: Dict[int, Dict[int, Dict[str, int]]] = field(default_factory=dict)
    relayed_f_co: Dict[int, Dict[int, np.ndarray]] = field(default_factory=dict)
    effective_link_states: List[List[str]] = field(default_factory=list)
    rssi_matrix: List[List[int]] = field(default_factory=list)


class CommChannel:
    """Dual-layer communication channel (High-BW merge, Narrowband 24b/32b & DDCL).

    Supports 4 regimes (px_per_m = 4.0) with optional through-wall/shield Bresenham
    path loss, heterogeneous role RF offsets, 1-hop RELAY bridging, and surprise gating.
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
        wall_atten_px: Optional[float] = None,
        surprise_heartbeat_steps: Optional[int] = None,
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
        self.wall_atten_px = (
            float(wall_atten_px)
            if wall_atten_px is not None
            else float(getattr(self.config, "wall_atten_px", WALL_ATTEN_PX))
        )
        self.surprise_heartbeat_steps = (
            int(surprise_heartbeat_steps)
            if surprise_heartbeat_steps is not None
            else int(getattr(self.config, "surprise_heartbeat_steps", SURPRISE_HEARTBEAT_STEPS))
        )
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

        # Per-pair & per-sender state tracking
        self.was_disconnected = np.zeros((self.n_agents, self.n_agents), dtype=bool)
        self.offline_streak = np.zeros((self.n_agents, self.n_agents), dtype=np.int64)
        self.synced_graph_nodes: List[List[Set[Tuple[int, int]]]] = [
            [set() for _ in range(self.n_agents)] for _ in range(self.n_agents)
        ]
        self.last_tx_state: List[Optional[Dict[str, int]]] = [None for _ in range(self.n_agents)]
        self.step_bits_log: List[Dict[str, Any]] = []

    def reset(self, n_agents: Optional[int] = None, seed: Optional[int] = None) -> None:
        """Reset channel history, pair connection tracking, and surprise filter state."""
        if n_agents is not None:
            self.n_agents = int(n_agents)
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        self.was_disconnected = np.zeros((self.n_agents, self.n_agents), dtype=bool)
        self.offline_streak = np.zeros((self.n_agents, self.n_agents), dtype=np.int64)
        self.synced_graph_nodes = [
            [set() for _ in range(self.n_agents)] for _ in range(self.n_agents)
        ]
        self.last_tx_state = [None for _ in range(self.n_agents)]
        self.step_bits_log.clear()

    def is_in_blackout(self, step: int) -> bool:
        """Return True if narrowband channel is in periodic blackout at step."""
        if self.blackout_period <= 0 or self.blackout_duration <= 0:
            return False
        return (int(step) % self.blackout_period) < self.blackout_duration

    @staticmethod
    def _ray_attenuation(
        pos_i: Sequence[float],
        pos_j: Sequence[float],
        rf_attenuation_grid: Optional[np.ndarray],
        wall_mask: Optional[np.ndarray],
    ) -> Tuple[int, float]:
        """Count contiguous wall clusters and integrate shielding loss along Bresenham ray."""
        if rf_attenuation_grid is None and wall_mask is None:
            return 0, 0.0

        ref_grid = wall_mask if wall_mask is not None else rf_attenuation_grid
        assert ref_grid is not None
        h, w = ref_grid.shape[:2]
        x0 = int(np.clip(round(float(pos_i[0])), 0, w - 1))
        y0 = int(np.clip(round(float(pos_i[1])), 0, h - 1))
        x1 = int(np.clip(round(float(pos_j[0])), 0, w - 1))
        y1 = int(np.clip(round(float(pos_j[1])), 0, h - 1))
        # Canonicalize endpoint order so ray loss is strictly symmetric.
        if (x1, y1) < (x0, y0):
            x0, y0, x1, y1 = x1, y1, x0, y0

        xs, ys = _bresenham_ray(x0, y0, x1, y1)

        if wall_mask is not None:
            w_arr = np.asarray(wall_mask)
            is_wall = w_arr[ys, xs] > 0
        else:
            rf_arr = np.asarray(rf_attenuation_grid)
            is_wall = rf_arr[ys, xs] if rf_arr.dtype == np.bool_ else (rf_arr[ys, xs] >= 1.0)

        walls_crossed = (
            int(is_wall[0]) + int(np.count_nonzero((~is_wall[:-1]) & is_wall[1:]))
            if is_wall.size > 0
            else 0
        )

        shield_sum = 0.0
        if rf_attenuation_grid is not None:
            rf_arr = np.asarray(rf_attenuation_grid)
            if rf_arr.dtype != np.bool_:
                shield_sum = float(np.sum(np.maximum(0.0, rf_arr[ys, xs].astype(np.float64))))
        return walls_crossed, shield_sum

    def _effective_distance(
        self,
        pos_i: Sequence[float],
        pos_j: Sequence[float],
        rf_bonus_i_px: float = 0.0,
        rf_bonus_j_px: float = 0.0,
        rf_attenuation_grid: Optional[np.ndarray] = None,
        wall_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Compute RF effective distance including wall crossings, shield integral, and role offsets."""
        pi = np.asarray(pos_i, dtype=np.float64)
        pj = np.asarray(pos_j, dtype=np.float64)
        d_euc = float(np.linalg.norm(pi - pj))
        if np.isinf(self.high_bw_range_px):
            return d_euc
        walls_crossed, shield_sum = self._ray_attenuation(pos_i, pos_j, rf_attenuation_grid, wall_mask)
        d_eff = (
            d_euc
            + float(walls_crossed) * self.wall_atten_px
            + shield_sum
            - 0.5 * (float(rf_bonus_i_px) + float(rf_bonus_j_px))
        )
        return max(0.0, d_eff)

    def _effective_narrowband_drop_prob(self, d_eff: float, has_rf_map: bool) -> float:
        """Combine regime packet drop rate with heavy-shielding extreme path-loss cutoff."""
        base = self.drop_prob
        if not has_rf_map or np.isinf(self.high_bw_range_px) or self.high_bw_range_px <= 0.0:
            return base
        cutoff = 3.5 * self.high_bw_range_px
        if d_eff <= cutoff:
            return base
        max_cutoff = 5.0 * self.high_bw_range_px
        if d_eff >= max_cutoff:
            return 1.0
        frac = (d_eff - cutoff) / (max_cutoff - cutoff)
        return float(min(1.0, max(base, 0.5 + 0.5 * frac)))

    def is_high_bw_connected(
        self,
        pos_i: Sequence[float],
        pos_j: Sequence[float],
        rf_bonus_i_px: float = 0.0,
        rf_bonus_j_px: float = 0.0,
        rf_attenuation_grid: Optional[np.ndarray] = None,
        wall_mask: Optional[np.ndarray] = None,
    ) -> bool:
        """Effective RF distance check for High-BW connectivity."""
        if np.isinf(self.high_bw_range_px):
            return True
        d_eff = self._effective_distance(
            pos_i,
            pos_j,
            rf_bonus_i_px=rf_bonus_i_px,
            rf_bonus_j_px=rf_bonus_j_px,
            rf_attenuation_grid=rf_attenuation_grid,
            wall_mask=wall_mask,
        )
        return d_eff <= self.high_bw_range_px

    def _eval_non_high_bw_link(
        self, d_eff: float, step: int, has_rf_map: bool
    ) -> Tuple[str, int]:
        """Evaluate narrowband link outcome ('NARROWBAND'/'OFFLINE') and RSSI (0..2)."""
        if not self.enable_narrowband and not self.enable_ddcl:
            return "OFFLINE", 0
        if self.is_in_blackout(step):
            return "OFFLINE", 0
        eff_drop = self._effective_narrowband_drop_prob(d_eff, has_rf_map=has_rf_map)
        if eff_drop > 0.0 and float(self.rng.random()) < eff_drop:
            return "OFFLINE", 0
        rssi = 2 if (np.isinf(self.high_bw_range_px) or d_eff <= 2.2 * self.high_bw_range_px) else 1
        return "NARROWBAND", rssi

    def check_link(
        self,
        pos_i: Sequence[float],
        pos_j: Sequence[float],
        step: int,
        rf_attenuation_grid: Optional[np.ndarray] = None,
        wall_mask: Optional[np.ndarray] = None,
        rf_bonus_i_px: float = 0.0,
        rf_bonus_j_px: float = 0.0,
    ) -> str:
        """Evaluate directional link state ('HIGH_BW', 'NARROWBAND', or 'OFFLINE')."""
        if np.isinf(self.high_bw_range_px):
            return "HIGH_BW"
        d_eff = self._effective_distance(
            pos_i,
            pos_j,
            rf_bonus_i_px=rf_bonus_i_px,
            rf_bonus_j_px=rf_bonus_j_px,
            rf_attenuation_grid=rf_attenuation_grid,
            wall_mask=wall_mask,
        )
        if d_eff <= self.high_bw_range_px:
            return "HIGH_BW"
        has_rf_map = (rf_attenuation_grid is not None) or (wall_mask is not None)
        state, _ = self._eval_non_high_bw_link(d_eff, step=step, has_rf_map=has_rf_map)
        return state

    @staticmethod
    def _resolve_roles_and_rf_bonus(
        n: int,
        robot_roles: Optional[Sequence[Any]],
        agent_clearance_rf_px: Optional[Sequence[float]],
    ) -> Tuple[List[str], List[float]]:
        """Normalize robot role names and per-robot RF reach offsets in pixels."""
        role_names: List[str] = []
        if robot_roles is not None:
            if len(robot_roles) != n:
                raise ValueError(f"Expected {n} robot_roles, got {len(robot_roles)}")
            for role in robot_roles:
                if isinstance(role, RobotRoleSpec):
                    rname = role.name.upper()
                else:
                    rname = str(role).strip().upper()
                if rname not in ROLE_SPECS:
                    raise ValueError(f"Unknown robot role '{role}'. Valid roles: {list(ROLE_SPECS.keys())}")
                role_names.append(rname)
        else:
            role_names = ["HEAVY"] * n

        if agent_clearance_rf_px is not None:
            if len(agent_clearance_rf_px) != n:
                raise ValueError(
                    f"Expected {n} agent_clearance_rf_px entries, got {len(agent_clearance_rf_px)}"
                )
            rf_bonus_px = [float(v) for v in agent_clearance_rf_px]
        elif robot_roles is not None:
            rf_bonus_px = [float(ROLE_SPECS[r].rf_bonus_px or 0.0) for r in role_names]
        else:
            rf_bonus_px = [0.0] * n
        return role_names, rf_bonus_px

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

    def _compute_pairwise_link_topology(
        self,
        step: int,
        positions: Sequence[Sequence[float]],
        rf_bonus_px: Sequence[float],
        rf_attenuation_grid: Optional[np.ndarray],
        wall_mask: Optional[np.ndarray],
    ) -> Tuple[List[List[str]], List[List[int]], int, int, int]:
        """Evaluate pairwise link states & quantized RSSI (0..3) across all agents."""
        n = len(positions)
        link_states: List[List[str]] = [
            ["SELF" if i == j else "OFFLINE" for j in range(n)] for i in range(n)
        ]
        rssi_matrix: List[List[int]] = [
            [3 if i == j else 0 for j in range(n)] for i in range(n)
        ]
        has_rf_map = (rf_attenuation_grid is not None) or (wall_mask is not None)

        d_eff_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for k in range(i + 1, n):
                d_eff = self._effective_distance(
                    positions[i],
                    positions[k],
                    rf_bonus_i_px=rf_bonus_px[i],
                    rf_bonus_j_px=rf_bonus_px[k],
                    rf_attenuation_grid=rf_attenuation_grid,
                    wall_mask=wall_mask,
                )
                d_eff_mat[i, k] = d_eff
                d_eff_mat[k, i] = d_eff

        num_high_bw_links = 0
        num_narrowband_links = 0
        num_dropped_links = 0
        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                d_eff = float(d_eff_mat[i, k])
                if np.isinf(self.high_bw_range_px) or d_eff <= self.high_bw_range_px:
                    link_states[i][k] = "HIGH_BW"
                    rssi_matrix[i][k] = 3
                    num_high_bw_links += 1
                else:
                    if not self.enable_narrowband and not self.enable_ddcl:
                        link_states[i][k] = "OFFLINE"
                        rssi_matrix[i][k] = 0
                    else:
                        state, rssi = self._eval_non_high_bw_link(
                            d_eff, step=step, has_rf_map=has_rf_map
                        )
                        link_states[i][k] = state
                        rssi_matrix[i][k] = rssi
                        if state == "NARROWBAND":
                            num_narrowband_links += 1
                        else:
                            num_dropped_links += 1

        return (
            link_states,
            rssi_matrix,
            num_high_bw_links,
            num_narrowband_links,
            num_dropped_links,
        )

    def _compute_high_bw_merges(
        self,
        beliefs: Sequence[np.ndarray],
        link_states: List[List[str]],
        global_graph_nodes: Optional[Sequence[Iterable[Tuple[int, int]]]],
        multi_hop_merge: bool,
    ) -> Tuple[int, np.ndarray, List[Tuple[int, int]], List[np.ndarray]]:
        """Compute delta High-BW bit accounting, reconnections, and merged beliefs."""
        n = len(beliefs)
        node_sets: List[Set[Tuple[int, int]]] = []
        if global_graph_nodes is not None:
            for gn in global_graph_nodes:
                node_sets.append(set((int(p[0]), int(p[1])) for p in gn))
        else:
            node_sets = [set() for _ in range(n)]

        high_bw_bits = 0
        delta_m_matrix = np.zeros((n, n), dtype=np.int64)
        reconnected_pairs: List[Tuple[int, int]] = []

        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                if link_states[i][k] == "HIGH_BW":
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

        return high_bw_bits, delta_m_matrix, reconnected_pairs, merged_beliefs

    def _decode_sender_packets(
        self,
        n: int,
        intent_packets: Optional[Sequence[Optional[bytes]]],
    ) -> Tuple[List[Optional[Dict[str, int]]], List[int]]:
        """Decode each sender's raw 24-bit or 32-bit intent packet once."""
        decoded: List[Optional[Dict[str, int]]] = [None] * n
        bit_lens: List[int] = [int(self.config.packet_bits)] * n
        if intent_packets is None:
            return decoded, bit_lens
        if len(intent_packets) != n:
            raise ValueError(f"Expected {n} intent_packets, got {len(intent_packets)}")
        for k, raw in enumerate(intent_packets):
            if raw is not None:
                pkt_dict, blen = _decode_any_packet(raw)
                decoded[k] = pkt_dict
                bit_lens[k] = blen
        return decoded, bit_lens

    def _compute_surprise_tx_flags(
        self,
        step: int,
        n: int,
        link_states: List[List[str]],
        decoded_packets: Sequence[Optional[Dict[str, int]]],
        surprise_gate: bool,
    ) -> List[bool]:
        """Decide per-sender whether a narrowband micro-packet must transmit this step."""
        if not surprise_gate or not self.enable_narrowband:
            return [True] * n

        flags = [True] * n
        for k in range(n):
            pkt = decoded_packets[k]
            if pkt is None:
                continue
            anom_now = int(pkt.get("anomaly_flag", 0))
            if anom_now >= ANOMALY_MISSION_COMPLETE_RECALL:
                flags[k] = True
                continue
            prev = self.last_tx_state[k]
            reconn_after_long_offline = any(
                link_states[i][k] == "NARROWBAND"
                and int(self.offline_streak[i, k]) >= self.surprise_heartbeat_steps
                for i in range(n)
                if i != k
            )
            if prev is None or reconn_after_long_offline:
                flags[k] = True
                continue

            steps_since = int(step) - int(prev["step"])
            kfree_now = int(pkt.get("known_free_lvl", pkt.get("unsynced_gain_lvl", 0)))
            flags[k] = bool(
                int(pkt["mode"]) != prev["mode"]
                or int(pkt["qx"]) != prev["qx"]
                or int(pkt["qy"]) != prev["qy"]
                or anom_now != prev["anomaly_flag"]
                or abs(kfree_now - prev["known_free_lvl"]) > 1
                or steps_since >= self.surprise_heartbeat_steps
            )
        return flags

    def _deliver_direct_and_relay(
        self,
        step: int,
        n: int,
        link_states: List[List[str]],
        role_names: Sequence[str],
        decoded_packets: Sequence[Optional[Dict[str, int]]],
        packet_bit_lens: Sequence[int],
        has_packet_seq: bool,
        f_co_vectors: Optional[Sequence[Optional[np.ndarray]]],
        should_tx_nb: Sequence[bool],
        surprise_gate: bool,
    ) -> Dict[str, Any]:
        """Deliver direct 0-hop packets/F^co, run 1-hop RELAY forwarding, and update TX state."""
        received_packets: Dict[int, Dict[int, Dict[str, int]]] = {i: {} for i in range(n)}
        received_f_co: Dict[int, Dict[int, np.ndarray]] = {i: {} for i in range(n)}
        direct_packets_rx: Dict[int, Dict[int, Dict[str, int]]] = {i: {} for i in range(n)}
        direct_f_co_rx: Dict[int, Dict[int, np.ndarray]] = {i: {} for i in range(n)}

        nb_packet_bits = 0
        nb_ddcl_bits = 0

        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                state = link_states[i][k]
                if state == "NARROWBAND":
                    if self.enable_narrowband:
                        if has_packet_seq and decoded_packets[k] is not None:
                            if should_tx_nb[k]:
                                pkt_copy = dict(decoded_packets[k])
                                direct_packets_rx[i][k] = pkt_copy
                                received_packets[i][k] = dict(pkt_copy)
                                nb_packet_bits += packet_bit_lens[k]
                        elif not has_packet_seq:
                            nb_packet_bits += packet_bit_lens[k]

                    if self.enable_ddcl:
                        if f_co_vectors is not None and f_co_vectors[k] is not None:
                            q_vec = quantize_ddcl(f_co_vectors[k], bits=self.ddcl_bits, rng=self.rng)
                            dq_vec = dequantize_ddcl(q_vec, bits=self.ddcl_bits)
                            direct_f_co_rx[i][k] = dq_vec
                            received_f_co[i][k] = dq_vec.copy()
                            nb_ddcl_bits += self.co_feature_dim * self.ddcl_bits
                        elif f_co_vectors is None:
                            nb_ddcl_bits += self.co_feature_dim * self.ddcl_bits
                elif state == "HIGH_BW":
                    if self.enable_narrowband and has_packet_seq and decoded_packets[k] is not None:
                        pkt_copy = dict(decoded_packets[k])
                        direct_packets_rx[i][k] = pkt_copy
                        received_packets[i][k] = dict(pkt_copy)
                    if self.enable_ddcl and f_co_vectors is not None and f_co_vectors[k] is not None:
                        clean_vec = np.clip(
                            np.asarray(f_co_vectors[k], dtype=np.float32), -1.0, 1.0
                        )
                        direct_f_co_rx[i][k] = clean_vec
                        received_f_co[i][k] = clean_vec.copy()

        # Single-hop non-cyclic RELAY forwarding strictly from 0-hop direct_rx buffers
        relayed_packets: Dict[int, Dict[int, Dict[str, int]]] = {i: {} for i in range(n)}
        relayed_f_co: Dict[int, Dict[int, np.ndarray]] = {i: {} for i in range(n)}
        effective_link_states = [list(row) for row in link_states]
        relay_ids = [r for r in range(n) if role_names[r] == "RELAY"]
        num_relayed_forwards = 0

        for i in range(n):
            for k in range(n):
                if i == k or link_states[i][k] != "OFFLINE":
                    continue
                for r in relay_ids:
                    if r == i or r == k:
                        continue
                    if link_states[r][k] not in ("HIGH_BW", "NARROWBAND"):
                        continue
                    if link_states[i][r] not in ("HIGH_BW", "NARROWBAND"):
                        continue

                    forwarded_any = False
                    can_fwd_pkt = (
                        self.enable_narrowband
                        and (k in direct_packets_rx[r])
                        and (
                            not surprise_gate
                            or should_tx_nb[k]
                            or link_states[i][r] == "HIGH_BW"
                        )
                    )
                    if can_fwd_pkt:
                        pkt_rel = dict(direct_packets_rx[r][k])
                        pkt_rel["relayed_via"] = int(r)
                        pkt_rel["hop_delay"] = 1
                        relayed_packets[i][k] = pkt_rel
                        received_packets[i][k] = dict(pkt_rel)
                        if link_states[i][r] == "NARROWBAND":
                            nb_packet_bits += packet_bit_lens[k]
                        forwarded_any = True

                    can_fwd_fco = self.enable_ddcl and (k in direct_f_co_rx[r])
                    if can_fwd_fco:
                        src_vec = direct_f_co_rx[r][k]
                        if link_states[i][r] == "NARROWBAND":
                            q_fwd = quantize_ddcl(src_vec, bits=self.ddcl_bits, rng=self.rng)
                            fwd_vec = dequantize_ddcl(q_fwd, bits=self.ddcl_bits)
                            nb_ddcl_bits += self.co_feature_dim * self.ddcl_bits
                        else:
                            fwd_vec = src_vec.copy()
                        relayed_f_co[i][k] = fwd_vec
                        received_f_co[i][k] = fwd_vec.copy()
                        forwarded_any = True

                    if effective_link_states[i][k] == "OFFLINE":
                        effective_link_states[i][k] = "RELAY_1HOP"
                    if forwarded_any:
                        num_relayed_forwards += 1
                    break

        # Update per-sender surprise filter ONLY when a narrowband delivery occurred
        for k in range(n):
            if surprise_gate and has_packet_seq and decoded_packets[k] is not None and should_tx_nb[k]:
                delivered_nb = any(
                    link_states[i][k] == "NARROWBAND" for i in range(n) if i != k
                ) or any(k in relayed_packets[i] for i in range(n) if i != k)
                if delivered_nb:
                    pkt = decoded_packets[k]
                    self.last_tx_state[k] = {
                        "step": int(step),
                        "mode": int(pkt["mode"]),
                        "qx": int(pkt["qx"]),
                        "qy": int(pkt["qy"]),
                        "anomaly_flag": int(pkt.get("anomaly_flag", 0)),
                        "known_free_lvl": int(pkt.get("known_free_lvl", pkt.get("unsynced_gain_lvl", 0))),
                    }

            for i in range(n):
                if i == k:
                    continue
                if link_states[i][k] == "OFFLINE" and (k not in relayed_packets[i]):
                    self.offline_streak[i, k] += 1
                else:
                    self.offline_streak[i, k] = 0

        return {
            "received_packets": received_packets,
            "received_f_co": received_f_co,
            "relayed_packets": relayed_packets,
            "relayed_f_co": relayed_f_co,
            "effective_link_states": effective_link_states,
            "narrowband_packet_bits": int(nb_packet_bits),
            "narrowband_ddcl_bits": int(nb_ddcl_bits),
            "narrowband_bits": int(nb_packet_bits + nb_ddcl_bits),
            "num_relayed_forwards": int(num_relayed_forwards),
        }

    def step_communicate(
        self,
        step: int,
        positions: Sequence[Sequence[float]],
        beliefs: Sequence[np.ndarray],
        global_graph_nodes: Optional[Sequence[Iterable[Tuple[int, int]]]] = None,
        intent_packets: Optional[Sequence[Optional[bytes]]] = None,
        f_co_vectors: Optional[Sequence[Optional[np.ndarray]]] = None,
        multi_hop_merge: bool = True,
        rf_attenuation_grid: Optional[np.ndarray] = None,
        robot_roles: Optional[Sequence[Any]] = None,
        agent_clearance_rf_px: Optional[Sequence[float]] = None,
        surprise_gate: bool = False,
        wall_mask: Optional[np.ndarray] = None,
    ) -> CommStepResult:
        """Execute one step of dual-layer communication across all n_agents."""
        n = len(positions)
        if n != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} agents, got {n}")
        if len(beliefs) != n:
            raise ValueError(f"Expected {n} beliefs, got {len(beliefs)}")

        role_names, rf_bonus_px = self._resolve_roles_and_rf_bonus(
            n, robot_roles=robot_roles, agent_clearance_rf_px=agent_clearance_rf_px
        )
        (
            link_states,
            rssi_matrix,
            num_high_bw_links,
            num_narrowband_links,
            num_dropped_links,
        ) = self._compute_pairwise_link_topology(
            step=step,
            positions=positions,
            rf_bonus_px=rf_bonus_px,
            rf_attenuation_grid=rf_attenuation_grid,
            wall_mask=wall_mask,
        )
        high_bw_bits, delta_m_matrix, reconnected_pairs, merged_beliefs = (
            self._compute_high_bw_merges(
                beliefs=beliefs,
                link_states=link_states,
                global_graph_nodes=global_graph_nodes,
                multi_hop_merge=multi_hop_merge,
            )
        )
        decoded_packets, packet_bit_lens = self._decode_sender_packets(n, intent_packets)
        should_tx_nb = self._compute_surprise_tx_flags(
            step=step,
            n=n,
            link_states=link_states,
            decoded_packets=decoded_packets,
            surprise_gate=surprise_gate,
        )
        tx_out = self._deliver_direct_and_relay(
            step=step,
            n=n,
            link_states=link_states,
            role_names=role_names,
            decoded_packets=decoded_packets,
            packet_bit_lens=packet_bit_lens,
            has_packet_seq=(intent_packets is not None),
            f_co_vectors=f_co_vectors,
            should_tx_nb=should_tx_nb,
            surprise_gate=surprise_gate,
        )

        narrowband_bits = tx_out["narrowband_bits"]
        step_bits = {
            "step": int(step),
            "regime": self.regime,
            "high_bw_bits": int(high_bw_bits),
            "narrowband_bits": int(narrowband_bits),
            "narrowband_packet_bits": tx_out["narrowband_packet_bits"],
            "narrowband_ddcl_bits": tx_out["narrowband_ddcl_bits"],
            "total_bits": int(high_bw_bits + narrowband_bits),
            "num_high_bw_links": int(num_high_bw_links),
            "num_narrowband_links": int(num_narrowband_links),
            "num_dropped_links": int(num_dropped_links),
            "num_relayed_forwards": tx_out["num_relayed_forwards"],
            "suppressed_packet_senders": [
                k for k in range(n) if surprise_gate and not should_tx_nb[k]
            ],
            "in_blackout": bool(self.is_in_blackout(step)),
        }
        self.step_bits_log.append(step_bits)

        return CommStepResult(
            step=int(step),
            link_states=link_states,
            merged_beliefs=merged_beliefs,
            delta_m_matrix=delta_m_matrix,
            reconnected_pairs=reconnected_pairs,
            received_packets=tx_out["received_packets"],
            received_f_co=tx_out["received_f_co"],
            step_bits=step_bits,
            relayed_packets=tx_out["relayed_packets"],
            relayed_f_co=tx_out["relayed_f_co"],
            effective_link_states=tx_out["effective_link_states"],
            rssi_matrix=rssi_matrix,
        )

    def get_total_bits(self) -> int:
        """Total cumulative communication bits logged across all steps."""
        return int(sum(entry["total_bits"] for entry in self.step_bits_log))

    def get_total_high_bw_pair_steps(self) -> int:
        """Total unordered HIGH_BW robot-pair steps logged across the episode."""
        return int(sum(int(entry.get("num_high_bw_links", 0)) // 2 for entry in self.step_bits_log))

    def get_mean_bits_per_step(self) -> float:
        """Mean total communication bits per logged step."""
        if not self.step_bits_log:
            return 0.0
        return float(self.get_total_bits()) / float(len(self.step_bits_log))
