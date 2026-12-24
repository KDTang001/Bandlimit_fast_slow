"""Unified configuration dataclasses and constants for Bandlimit_fast_slow."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Canonical Scalar Constants (shared across R1–R4 modules)
# ---------------------------------------------------------------------------
PX_PER_M: float = 4.0

NODE_INPUT_DIM: int = 11
SEMANTIC_NODE_INPUT_DIM: int = 11
EMBEDDING_DIM: int = 128
CO_FEATURE_DIM: int = 32
DDCL_BITS: int = 2
K_SIZE: int = 30
NUM_ROBOTS_MIN: int = 3
NUM_ROBOTS_MAX: int = 6
MAX_TEAMMATES: int = NUM_ROBOTS_MAX - 1  # 5

MIN_COMMUNITIES: int = 10
MAX_COMMUNITIES: int = 25
DELTA_M_MIN_RATIO: float = 0.01
LIPSCHITZ_RHO_THRESH: float = 1.8

# Through-wall RF & surprise-gating constants
WALL_ATTEN_PX: float = 14.0
RF_DB_TO_PX: float = 2.0
SURPRISE_HEARTBEAT_STEPS: int = 8

# Spatial / Graph parameters aligned with native IR2
SENSOR_RANGE: float = 80.0
UTILITY_CALC_RANGE: float = 70.0
CUR_AGENT_KNN_RAD: float = 80.0
OTHER_AGENT_KNN_RAD: float = 20.0
GLOBAL_GRAPH_KNN_RAD: float = 160.0
GLOBAL_GRAPH_UNIQUE_RAD: float = 30.0
RENDEZVOUS_OWN_POSE_NO_UTIL_RAD: float = 30.0

NODE_COORDS_SCALING_FACTOR: float = 1.0 / 1000.0
NODE_UTILITY_SCALING_FACTOR: float = 1.0 / 50.0


@dataclass(frozen=True)
class RobotRoleSpec:
    """Heterogeneous physical capability profile for a robot role."""

    name: str
    speed_mult: float
    rf_bonus_db: float
    clearance: str
    rf_bonus_px: Optional[float] = None

    def __post_init__(self) -> None:
        if self.clearance not in ("light", "heavy"):
            raise ValueError(f"clearance must be 'light' or 'heavy', got {self.clearance!r}")
        if self.rf_bonus_px is None:
            object.__setattr__(self, "rf_bonus_px", float(self.rf_bonus_db) * RF_DB_TO_PX)


ROLE_SPECS: Dict[str, RobotRoleSpec] = {
    "RELAY": RobotRoleSpec(
        name="RELAY",
        speed_mult=0.85,
        rf_bonus_db=12.0,
        clearance="heavy",
        rf_bonus_px=24.0,
    ),
    "SCOUT": RobotRoleSpec(
        name="SCOUT",
        speed_mult=1.25,
        rf_bonus_db=-6.0,
        clearance="light",
        rf_bonus_px=-12.0,
    ),
    "HEAVY": RobotRoleSpec(
        name="HEAVY",
        speed_mult=1.0,
        rf_bonus_db=0.0,
        clearance="heavy",
        rf_bonus_px=0.0,
    ),
}

DEFAULT_TEAM_ROLES_4: Tuple[str, ...] = ("RELAY", "SCOUT", "SCOUT", "HEAVY")
DEFAULT_TEAM_ROLES_5: Tuple[str, ...] = ("RELAY", "SCOUT", "SCOUT", "HEAVY", "HEAVY")


def get_role_spec(role: str) -> RobotRoleSpec:
    """Resolve a canonical RobotRoleSpec from role string."""
    key = str(role).strip().upper()
    if key not in ROLE_SPECS:
        valid = ", ".join(ROLE_SPECS.keys())
        raise ValueError(f"Unknown robot role '{role}'. Valid roles: {valid}")
    return ROLE_SPECS[key]


def get_default_team_roles(n_agents: int) -> Tuple[str, ...]:
    """Return a heterogeneous role roster of length n_agents."""
    n = int(n_agents)
    if n <= 0:
        raise ValueError(f"n_agents must be positive, got {n_agents}")
    if n == 4:
        return DEFAULT_TEAM_ROLES_4
    if n == 5:
        return DEFAULT_TEAM_ROLES_5
    base = ("RELAY", "SCOUT", "HEAVY")
    if n <= len(base):
        return base[:n]
    cycle = ("SCOUT", "HEAVY", "SCOUT", "RELAY")
    extra = tuple(cycle[i % len(cycle)] for i in range(n - len(base)))
    return base + extra


@dataclass(frozen=True)
class ScenarioDirective:
    """Natural-language exploration & map-merging mission directive."""

    directive_id: str
    title: str
    instruction: str
    priority_room_types: Tuple[str, ...] = ()
    avoid_hazard_for_light: bool = True
    prefer_relay_hub_sync: bool = False
    early_closure_rdv: bool = False


SCENARIO_DIRECTIVES: Dict[str, ScenarioDirective] = {
    "A": ScenarioDirective(
        directive_id="A",
        title="Backbone-First",
        instruction=(
            "Map multi-exit corridors and central living hubs first to open team transit "
            "before sweeping dead-end bedrooms/bathrooms; merge full building map across all units."
        ),
        priority_room_types=("CORRIDOR", "LIVING_HALL"),
        avoid_hazard_for_light=True,
        prefer_relay_hub_sync=False,
        early_closure_rdv=False,
    ),
    "B": ScenarioDirective(
        directive_id="B",
        title="Shielded-Wing Protection",
        instruction=(
            "Heavy shielding blocks radio in deep wings; keep light SCOUT units out of "
            "debris/heavy-only rooms and pair them with RELAY sync at hallway hubs until all maps merge >=95%."
        ),
        priority_room_types=("CORRIDOR", "UTILITY_STORAGE"),
        avoid_hazard_for_light=True,
        prefer_relay_hub_sync=True,
        early_closure_rdv=False,
    ),
    "C": ScenarioDirective(
        directive_id="C",
        title="Rapid Wing Partition & Closure",
        instruction=(
            "Assign scouts to outer rooms and heavy units to obstructed corridors; trigger active "
            "rendezvous convergence whenever local remaining frontiers drop low to verify full-team completion."
        ),
        priority_room_types=("BEDROOM", "OFFICE_STUDY", "CORRIDOR"),
        avoid_hazard_for_light=True,
        prefer_relay_hub_sync=True,
        early_closure_rdv=True,
    ),
}


@dataclass(frozen=True)
class CommConfig:
    """Communication regime & dual-layer channel parameters."""

    regime: str = "ideal"
    px_per_m: float = PX_PER_M
    high_bw_range_m: float = float("inf")
    high_bw_range_px: float = float("inf")
    drop_prob: float = 0.0
    blackout_period: int = 0
    blackout_duration: int = 0

    # Narrowband & DDCL settings
    packet_bits: int = 24
    co_feature_dim: int = CO_FEATURE_DIM
    ddcl_bits: int = DDCL_BITS
    ddcl_z_min: float = -1.0
    ddcl_z_max: float = 1.0
    delta_m_min_ratio: float = DELTA_M_MIN_RATIO
    enable_narrowband: bool = True
    enable_ddcl: bool = True

    # Through-wall RF & surprise gating settings
    wall_atten_px: float = WALL_ATTEN_PX
    surprise_heartbeat_steps: int = SURPRISE_HEARTBEAT_STEPS
    enable_surprise_gate: bool = False


# Canonical 4-regime definitions (including R4 evaluation aliases)
_REGIME_SPECS: Dict[str, Dict] = {
    "ideal": {
        "regime": "ideal",
        "high_bw_range_m": float("inf"),
        "high_bw_range_px": float("inf"),
        "drop_prob": 0.0,
        "blackout_period": 0,
        "blackout_duration": 0,
    },
    "range_25m": {
        "regime": "range_25m",
        "high_bw_range_m": 25.0,
        "high_bw_range_px": 25.0 * PX_PER_M,  # 100.0 px
        "drop_prob": 0.0,
        "blackout_period": 0,
        "blackout_duration": 0,
    },
    "range_12m_drop50": {
        "regime": "range_12m_drop50",
        "high_bw_range_m": 12.0,
        "high_bw_range_px": 12.0 * PX_PER_M,  # 48.0 px
        "drop_prob": 0.5,
        "blackout_period": 0,
        "blackout_duration": 0,
    },
    "range_8m_blackout30": {
        "regime": "range_8m_blackout30",
        "high_bw_range_m": 8.0,
        "high_bw_range_px": 8.0 * PX_PER_M,  # 32.0 px
        "drop_prob": 0.0,
        "blackout_period": 45,
        "blackout_duration": 30,
    },
}

_REGIME_ALIASES: Dict[str, str] = {
    "ideal": "ideal",
    "range_25m": "range_25m",
    "r25m_narrowband": "range_25m",
    "range_12m_drop50": "range_12m_drop50",
    "r12m_drop50": "range_12m_drop50",
    "range_8m_blackout30": "range_8m_blackout30",
    "r8m_blackout30": "range_8m_blackout30",
}

COMM_REGIMES: Dict[str, CommConfig] = {
    name: CommConfig(**spec) for name, spec in _REGIME_SPECS.items()
}


def resolve_regime_name(regime: str) -> str:
    """Resolve canonical regime name from exact or R4 alias string."""
    key = str(regime).strip().lower()
    if key not in _REGIME_ALIASES:
        valid = ", ".join(_REGIME_SPECS.keys())
        raise ValueError(f"Unknown communication regime '{regime}'. Valid regimes: {valid}")
    return _REGIME_ALIASES[key]


def get_comm_config(
    regime: str = "ideal",
    enable_narrowband: bool = True,
    enable_ddcl: bool = True,
    ddcl_bits: int = DDCL_BITS,
    co_feature_dim: int = CO_FEATURE_DIM,
    packet_bits: int = 24,
    wall_atten_px: float = WALL_ATTEN_PX,
    surprise_heartbeat_steps: int = SURPRISE_HEARTBEAT_STEPS,
    enable_surprise_gate: bool = False,
) -> CommConfig:
    """Construct a CommConfig for one of the 4 supported regimes."""
    canonical = resolve_regime_name(regime)
    spec = _REGIME_SPECS[canonical]
    return CommConfig(
        regime=spec["regime"],
        px_per_m=PX_PER_M,
        high_bw_range_m=spec["high_bw_range_m"],
        high_bw_range_px=spec["high_bw_range_px"],
        drop_prob=spec["drop_prob"],
        blackout_period=spec["blackout_period"],
        blackout_duration=spec["blackout_duration"],
        packet_bits=packet_bits,
        co_feature_dim=co_feature_dim,
        ddcl_bits=ddcl_bits,
        enable_narrowband=enable_narrowband,
        enable_ddcl=enable_ddcl,
        wall_atten_px=wall_atten_px,
        surprise_heartbeat_steps=surprise_heartbeat_steps,
        enable_surprise_gate=enable_surprise_gate,
    )


@dataclass
class TopoConfig:
    """Topological community graph compression parameters."""

    min_communities: int = MIN_COMMUNITIES
    max_communities: int = MAX_COMMUNITIES
    leiden_resolution: float = 1.0
    global_graph_knn_rad: float = GLOBAL_GRAPH_KNN_RAD
    utility_calc_range: float = UTILITY_CALC_RANGE
    sensor_range: float = SENSOR_RANGE
    downsample_resolution: int = 4
    leiden_seed: int = 42


@dataclass
class RewardConfig:
    """Reward shaping & Lipschitz geodesic portal parameters."""

    lipschitz_rho_thresh: float = LIPSCHITZ_RHO_THRESH
    dev_norm_radius: float = CUR_AGENT_KNN_RAD
    lambda_explore: float = 1.0
    lambda_dev: float = 0.5
    lambda_rdv: float = 1.0
    lambda_dist: float = 1.0 / 512.0
    team_completion_bonus: float = 40.0
    portal_min_sep_px: float = 10.0


@dataclass
class LLMConfig:
    """Slow-loop vLLM planner & dual-event reflection parameters."""

    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_model_len: int = 2048
    gpu_memory_utilization: float = 0.28
    temperature: float = 0.2
    max_tokens: int = 256
    request_timeout_s: float = 5.0
    prompt_token_min: int = 600
    prompt_token_max: int = 1000
    reflection_maxlen: int = 5
    reflection_char_limit: int = 30
    event_a_window: int = 10
    event_a_i_min: float = 0.35
    event_a_progress_min_px: float = 8.0
    event_b_tom_thresh: float = 0.3
    plan_interval_min: int = 15
    plan_interval_max: int = 30


@dataclass
class FSConfig:
    """Top-level configuration aggregating Fast-RL, Comm, Topo, Reward, and LLM."""

    # Model & RL dimensions
    node_input_dim: int = NODE_INPUT_DIM
    semantic_node_input_dim: int = SEMANTIC_NODE_INPUT_DIM
    embedding_dim: int = EMBEDDING_DIM
    co_feature_dim: int = CO_FEATURE_DIM
    ddcl_bits: int = DDCL_BITS
    k_size: int = K_SIZE
    num_robots_min: int = NUM_ROBOTS_MIN
    num_robots_max: int = NUM_ROBOTS_MAX
    max_teammates: int = MAX_TEAMMATES

    # Topology & threshold constants
    min_communities: int = MIN_COMMUNITIES
    max_communities: int = MAX_COMMUNITIES
    delta_m_min_ratio: float = DELTA_M_MIN_RATIO
    lipschitz_rho_thresh: float = LIPSCHITZ_RHO_THRESH

    # Spatial scaling & graph constants
    px_per_m: float = PX_PER_M
    sensor_range: float = SENSOR_RANGE
    utility_calc_range: float = UTILITY_CALC_RANGE
    cur_agent_knn_rad: float = CUR_AGENT_KNN_RAD
    other_agent_knn_rad: float = OTHER_AGENT_KNN_RAD
    global_graph_knn_rad: float = GLOBAL_GRAPH_KNN_RAD
    global_graph_unique_rad: float = GLOBAL_GRAPH_UNIQUE_RAD
    rendezvous_own_pose_no_util_rad: float = RENDEZVOUS_OWN_POSE_NO_UTIL_RAD
    node_coords_scaling_factor: float = NODE_COORDS_SCALING_FACTOR
    node_utility_scaling_factor: float = NODE_UTILITY_SCALING_FACTOR
    node_padding_size: int = 400

    # RL training hyperparameters
    batch_size: int = 128
    lr: float = 1e-5
    gamma: float = 0.995
    replay_size: int = 10000
    minimum_buffer_size: int = 2000
    max_eps_steps_easy: int = 196
    max_eps_steps_difficult: int = 280
    max_eps_steps_eval: int = 384

    # Sub-configs
    comm: CommConfig = field(default_factory=CommConfig)
    topo: TopoConfig = field(default_factory=TopoConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def for_regime(cls, regime: str = "ideal", **comm_kwargs) -> "FSConfig":
        """Create an FSConfig configured with a specific communication regime."""
        return cls(comm=get_comm_config(regime=regime, **comm_kwargs))
