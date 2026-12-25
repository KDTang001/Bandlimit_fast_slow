"""Decentralized Fast-Slow Multi-Robot Exploration Environment (R1/R2/R3/R4/ProcTHOR).

Strictly enforces decentralized observability:
- `ground_truth` (and ProcTHOR GT room/shield/hazard layers) are ONLY used for
  LiDAR physics (`_fast_sensor_scan`), physical radio propagation (`CommChannel`),
  evaluator metrics (`explored_rate`, `all_explored_rate`, `steps_to_full_merge`),
  and training-only `RewardShaper`.
- Robots, policies, community managers, graph generators, and slow planners
  operate strictly on robot i's own `robot_belief` + scanned `known_*_grids`,
  high-BW `CommChannel` merges, and narrowband 32-bit/24-bit packets / DDCL F^co.
"""

from __future__ import annotations

import inspect
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from skimage import io
from skimage.measure import block_reduce

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from sensor import sensor_work  # noqa: E402

from config.fs_config import (  # noqa: E402
    CO_FEATURE_DIM,
    DELTA_M_MIN_RATIO,
    FSConfig,
    K_SIZE,
    MAX_TEAMMATES,
    NODE_INPUT_DIM,
    PX_PER_M,
    SCENARIO_DIRECTIVES,
    SENSOR_RANGE,
    CommConfig,
    RobotRoleSpec,
    ScenarioDirective,
    get_comm_config,
    get_default_team_roles,
    get_role_spec,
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
    CommStepResult,
    dequantize_xy,
    encode_packet,
    encode_semantic_packet,
    quantize_eta,
    quantize_eta_or_stall,
    quantize_gain_lvl,
    quantize_known_free,
    quantize_xy,
)
from env.graph_generator import (  # noqa: E402
    FSGraphGenerator,
    _check_collision_belief,
    _segment_heavy_only_info,
)
from env.residual_frontier_router import (  # noqa: E402
    inject_belief_viewpoint_node,
    select_residual_frontier_target,
)
from env.topo_community import (  # noqa: E402
    TopoCommunityManager,
    _extract_frontiers,
    extract_valid_frontiers,
)
from maps.procthor_adapter import (  # noqa: E402
    HAZARD_DEBRIS_SLOW,
    HAZARD_HEAVY_ONLY,
    HAZARD_SAFE,
    ROOM_ID_TO_NAME,
    ProcTHORBuilding,
    canonicalize_room_type,
)
from planner.mock_slow_planner import MockSlowPlanner, SlowPlan, _astar_community_path  # noqa: E402


def _call_with_supported_kwargs(
    fn: Any,
    required_kwargs: Dict[str, Any],
    optional_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Invoke fn with required_kwargs plus any optional_kwargs accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = dict(required_kwargs)
    if optional_kwargs:
        for k, v in optional_kwargs.items():
            p = params.get(k)
            if accepts_kwargs or (
                p is not None
                and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            ):
                kwargs[k] = v
    return fn(**kwargs)


def _coerce_forecast_dict(raw_forecast: Any) -> Dict[str, str]:
    """Normalize SlowPlan.unseen_branch_forecast to Dict[str, str] without string coercion."""
    if isinstance(raw_forecast, dict):
        return {str(k): str(v) for k, v in raw_forecast.items()}
    return {}


_STALL_EVENT_A_REASONS = ("mi_stall", "STALL", "REPEATED_FAIL", "blockage_discovered")


def _extract_divergence_log(
    reflection_manager: Any,
    robot_id: int,
    limit: int = 3,
) -> List[str]:
    """Extract up to `limit` deduplicated Event B / missed-RDV divergence entries."""
    if reflection_manager is None:
        return []
    raw_entries: List[str] = []
    for target in (reflection_manager, getattr(reflection_manager, "rm", None)):
        if target is not None and hasattr(target, "get_divergence_log"):
            try:
                raw_entries = list(target.get_divergence_log(robot_id) or [])
            except TypeError:
                raw_entries = list(target.get_divergence_log() or [])
            break
    if not raw_entries:
        for target in (reflection_manager, getattr(reflection_manager, "rm", None)):
            if target is not None and hasattr(target, "get_memories"):
                try:
                    mems = list(target.get_memories(robot_id) or [])
                except TypeError:
                    mems = list(target.get_memories() or [])
                raw_entries = [
                    str(m)
                    for m in mems
                    if any(tok in str(m) for tok in ("Event B", "[MissedRDV]", "[Sync@", "MissRDV", "ToM"))
                ]
                break
    deduped_rev: List[str] = []
    seen: Set[str] = set()
    for item in reversed(raw_entries):
        s = str(item).strip()[:64]
        if s and s not in seen:
            seen.add(s)
            deduped_rev.append(s)
            if len(deduped_rev) >= limit:
                break
    deduped_rev.reverse()
    return deduped_rev


_RAY_ANGLES = np.arange(0.0, 2.0 * np.pi, 0.5 / 180.0 * np.pi, dtype=np.float64)[:, None]
_RAY_COS = np.cos(_RAY_ANGLES)
_RAY_SIN = np.sin(_RAY_ANGLES)


def _fast_sensor_scan(
    robot_position: Sequence[float],
    sensor_range: float,
    ground_truth: np.ndarray,
    *beliefs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 720-ray LiDAR scan matching native sensor.py physics (~80x faster)."""
    h, w = ground_truth.shape[:2]
    x0 = float(round(float(robot_position[0])))
    y0 = float(round(float(robot_position[1])))
    r = np.arange(0.0, float(sensor_range), 1.0, dtype=np.float64)[None, :]

    xs = np.rint(x0 + _RAY_COS * r).astype(np.int32)
    ys = np.rint(y0 + _RAY_SIN * r).astype(np.int32)

    in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    cum_oob = np.cumsum(~in_bounds, axis=1) > 0

    xs_c = np.clip(xs, 0, w - 1)
    ys_c = np.clip(ys, 0, h - 1)
    vals = ground_truth[ys_c, xs_c]

    is_wall = (vals == 1) & (~cum_oob)
    wall_cumsum = np.cumsum(is_wall, axis=1)
    stop_mask = cum_oob | (wall_cumsum >= 10) | ((wall_cumsum > 0) & (~is_wall))
    valid = np.cumsum(stop_mask, axis=1) == 0

    ys_v = ys_c[valid]
    xs_v = xs_c[valid]
    vals_v = vals[valid].astype(np.uint8)
    for b in beliefs:
        b[ys_v, xs_v] = vals_v
    return ys_v, xs_v


def _segment_has_debris(
    start: Sequence[float],
    end: Sequence[float],
    hazard_grid: np.ndarray,
) -> bool:
    """Return True if any pixel along Bresenham segment carries HAZARD_DEBRIS_SLOW."""
    h, w = hazard_grid.shape[:2]
    x0 = int(round(float(start[0])))
    y0 = int(round(float(start[1])))
    x1 = int(round(float(end[0])))
    y1 = int(round(float(end[1])))
    if not (0 <= x0 < w and 0 <= y0 < h and 0 <= x1 < w and 0 <= y1 < h):
        return False

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    while 0 <= x < w and 0 <= y < h:
        if int(hazard_grid[y, x]) == HAZARD_DEBRIS_SLOW:
            return True
        if x == x1 and y == y1:
            break
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return False


def _find_frontiers_downsampled(robot_belief: np.ndarray, resolution: int = 4) -> np.ndarray:
    """Fast downsampled frontier extraction matching native IR2 Env.find_frontier."""
    down = block_reduce(robot_belief, block_size=(resolution, resolution), func=np.min)
    fr = _extract_frontiers(down)
    if len(fr) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    return (fr * resolution).astype(np.int32)


def _load_ir2_map(map_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load IR2 grayscale PNG (127=wall, 195=free, 208=start patch) -> (gt, start_xy)."""
    raw = io.imread(map_path, as_gray=True)
    if raw.dtype.kind == "f" or float(np.max(raw)) <= 1.0:
        raw_int = np.rint(raw * 255.0).astype(np.int32)
    else:
        raw_int = raw.astype(np.int32)

    ys, xs = np.nonzero(raw_int == 208)
    if len(xs) > 0:
        idx = 127 if len(xs) > 127 else len(xs) // 2
        start_xy = np.array([int(xs[idx]), int(ys[idx])], dtype=np.int64)
    else:
        free_ys, free_xs = np.nonzero(raw_int > 150)
        if len(free_xs) == 0:
            raise ValueError(f"Map {map_path} has no free space (>150)")
        mid = len(free_xs) // 2
        start_xy = np.array([int(free_xs[mid]), int(free_ys[mid])], dtype=np.int64)

    ground_truth = ((raw_int > 150).astype(np.int32) * 254 + 1).astype(np.int32)
    return ground_truth, start_xy


def select_recall_peer_target(
    step_count: int,
    pos_xy: Tuple[float, float],
    ordered_peers: Sequence[int],
    peer_xy_map: Dict[int, Optional[Tuple[float, float]]],
    peer_comm_step: Dict[int, int],
    cur_tgt: Optional[int],
    last_rotate_step: int,
    last_eval_step: int,
    checked_coords: Dict[int, Tuple[float, float]],
    peer_dist_map: Optional[Dict[int, float]] = None,
) -> Tuple[Optional[int], int, bool]:
    """Select active recall peer target, mark visited stale coordinates, and rotate deterministically.

    Shared by FastSlowEnv._manage_host_recall_sweep and eval_comm_stress.run_ir2_episode.
    All inputs are strictly zero-GT communicated beliefs.
    """
    if not ordered_peers:
        return None, int(last_rotate_step), False

    peers = [int(p) for p in ordered_peers]
    for pid in peers:
        pxy = peer_xy_map.get(pid)
        if pid in checked_coords and pxy is not None:
            cx0, cy0 = checked_coords[pid]
            if math.hypot(pxy[0] - cx0, pxy[1] - cy0) > 65.0:
                checked_coords.pop(pid, None)

    def _dist_for(pid: int) -> float:
        if peer_dist_map is not None and pid in peer_dist_map:
            return float(peer_dist_map[pid])
        pxy = peer_xy_map.get(pid)
        if pxy is not None:
            return math.hypot(pxy[0] - pos_xy[0], pxy[1] - pos_xy[1])
        return 1e9

    step_diff = int(step_count) - int(last_rotate_step)
    continuous_eval = int(last_eval_step) >= 0 and (int(step_count) - int(last_eval_step)) <= 2
    if cur_tgt in peer_xy_map and step_diff >= 3 and (step_diff < 15 or continuous_eval):
        xy_c = peer_xy_map[int(cur_tgt)]
        comm_age = int(step_count) - int(peer_comm_step.get(int(cur_tgt), -1))
        if xy_c is not None and _dist_for(int(cur_tgt)) <= 65.0 and comm_age >= 3:
            checked_coords[int(cur_tgt)] = (float(xy_c[0]), float(xy_c[1]))

    unchecked = [pid for pid in peers if pid not in checked_coords]
    pool = unchecked if unchecked else peers

    if cur_tgt not in pool:
        cur_tgt = min(pool, key=lambda pid: (_dist_for(pid), pid))
        last_rotate_step = int(step_count)
    elif last_rotate_step < 0 or step_diff >= 15:
        if last_rotate_step >= 0:
            cur_tgt = pool[(pool.index(cur_tgt) + 1) % len(pool)]
        last_rotate_step = int(step_count)

    return int(cur_tgt), int(last_rotate_step), bool(unchecked)


class FastSlowEnv:
    """Decentralized Communication-Aware Fast-Slow Multi-Robot Environment."""

    def __init__(
        self,
        n_agent: int = 4,
        map_dir: Optional[str] = None,
        map_path: Optional[str] = None,
        map_index: int = 0,
        ground_truth_array: Optional[np.ndarray] = None,
        start_position: Optional[Sequence[int]] = None,
        regime: str = "ideal",
        comm_config: Optional[CommConfig] = None,
        fs_config: Optional[FSConfig] = None,
        max_steps: int = 256,
        seed: int = 0,
        slow_planner: Optional[Any] = None,
        reflection_manager: Optional[Any] = None,
        reward_shaper: Optional[Any] = None,
        enable_reward_shaping: bool = False,
        enable_tom_packet: bool = True,
        enable_slow_rdv: bool = True,
        enable_reconnect_refl: bool = True,
        enable_lipschitz_portal: bool = True,
        enable_ddcl: Optional[bool] = None,
        done_explored_thresh: float = 0.95,
        topo_update_interval: int = 4,
        record_history: bool = False,
        building: Optional[ProcTHORBuilding] = None,
        team_roles: Optional[Sequence[str]] = None,
        mission_directive: Optional[Union[str, ScenarioDirective]] = None,
        enable_surprise_comm: Optional[bool] = None,
        packet_bits: int = 32,
        fast_rl_mode: bool = False,
        enable_residual_router: Optional[bool] = None,
        enable_residual_belief_viewpoint: bool = True,
        enable_ack7_recall_closure: bool = True,
    ) -> None:
        self.n_agent = int(n_agent)
        self.fs_config = fs_config if fs_config is not None else FSConfig()
        self.max_steps = int(max_steps)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.regime = regime
        self.enable_tom_packet = bool(enable_tom_packet)
        self.enable_ddcl = self.enable_tom_packet if enable_ddcl is None else bool(enable_ddcl)
        self.enable_slow_rdv = bool(enable_slow_rdv)
        self.enable_reconnect_refl = bool(enable_reconnect_refl)
        self.enable_lipschitz_portal = bool(enable_lipschitz_portal)
        self.enable_reward_shaping = bool(enable_reward_shaping)
        self.fast_rl_mode = bool(fast_rl_mode)
        self.enable_residual_router = (
            (not self.fast_rl_mode)
            if enable_residual_router is None
            else bool(enable_residual_router)
        )
        self.enable_residual_belief_viewpoint = bool(enable_residual_belief_viewpoint)
        self.enable_ack7_recall_closure = bool(enable_ack7_recall_closure)
        self.done_explored_thresh = float(done_explored_thresh)
        self.topo_update_interval = max(1, int(topo_update_interval))
        self.record_history = bool(record_history)

        self.packet_bits = int(packet_bits)
        if self.packet_bits not in (24, 32):
            raise ValueError(f"packet_bits must be 24 or 32, got {packet_bits}")

        if enable_surprise_comm is not None:
            self.enable_surprise_comm = bool(enable_surprise_comm)
        elif comm_config is not None:
            self.enable_surprise_comm = bool(getattr(comm_config, "enable_surprise_gate", False))
        elif fs_config is not None and bool(getattr(fs_config.comm, "enable_surprise_gate", False)):
            self.enable_surprise_comm = True
        else:
            self.enable_surprise_comm = bool(building is not None)

        self._base_comm_config = (
            comm_config
            if comm_config is not None
            else get_comm_config(
                regime=regime,
                enable_narrowband=self.enable_tom_packet,
                enable_ddcl=self.enable_ddcl,
                packet_bits=self.packet_bits,
                enable_surprise_gate=self.enable_surprise_comm,
            )
        )

        # Resolve map source (ProcTHORBuilding takes precedence if provided)
        self.building: Optional[ProcTHORBuilding] = building
        self.map_dir = map_dir
        self.map_path = map_path
        self.map_index = int(map_index)
        self.map_name = "custom"
        self._apply_map_source(
            map_dir=map_dir,
            map_path=map_path,
            map_index=map_index,
            ground_truth_array=ground_truth_array,
            start_position=start_position,
            building=building,
        )

        # Heterogeneous team roles & mission directive
        self._custom_team_roles: bool = team_roles is not None
        self._explicit_mission_directive = mission_directive
        self._init_team_roles(team_roles)
        self._init_mission_directive(mission_directive)

        # Pluggable slow planner, reflection manager, reward shaper
        self.slow_planner = (
            slow_planner if slow_planner is not None else MockSlowPlanner(rng_seed=self.seed)
        )
        self.reflection_manager = reflection_manager
        if reward_shaper is not None:
            self.reward_shaper = reward_shaper
        elif self.enable_reward_shaping or self.enable_lipschitz_portal:
            from train_and_eval.reward_shaper import RewardShaper

            self.reward_shaper = RewardShaper(config=self.fs_config.reward)
        else:
            self.reward_shaper = None

        self.comm_channel = CommChannel(
            regime=self._base_comm_config.regime,
            n_agents=self.n_agent,
            map_shape=(self.map_h, self.map_w),
            config=self._base_comm_config,
            seed=self.seed,
            enable_narrowband=self.enable_tom_packet,
            enable_ddcl=self.enable_ddcl,
        )

        self._init_episode_state()

    def _init_team_roles(self, team_roles: Optional[Sequence[str]]) -> None:
        if team_roles is not None:
            if len(team_roles) != self.n_agent:
                raise ValueError(f"Expected {self.n_agent} team_roles, got {len(team_roles)}")
            resolved_specs = [get_role_spec(r) for r in team_roles]
        elif self.building is not None:
            resolved_specs = [get_role_spec(r) for r in get_default_team_roles(self.n_agent)]
        else:
            resolved_specs = [get_role_spec("HEAVY") for _ in range(self.n_agent)]

        self.role_specs: List[RobotRoleSpec] = resolved_specs
        self.team_roles: List[str] = [rs.name for rs in resolved_specs]
        self._robot_rf_bonus_px: List[float] = [float(rs.rf_bonus_px or 0.0) for rs in resolved_specs]

    def _init_mission_directive(
        self, mission_directive: Optional[Union[str, ScenarioDirective]]
    ) -> None:
        if isinstance(mission_directive, ScenarioDirective):
            d_obj: Optional[ScenarioDirective] = mission_directive
        elif isinstance(mission_directive, str) and mission_directive.strip():
            key = mission_directive.strip().upper()
            if key in SCENARIO_DIRECTIVES:
                d_obj = SCENARIO_DIRECTIVES[key]
            else:
                d_obj = ScenarioDirective(
                    directive_id="CUSTOM",
                    title="Custom",
                    instruction=mission_directive.strip(),
                )
        elif self.building is not None:
            keys = ("A", "B", "C")
            d_obj = SCENARIO_DIRECTIVES[keys[int(self.seed) % len(keys)]]
        else:
            d_obj = None

        self.mission_directive: Optional[ScenarioDirective] = d_obj
        self.mission_directive_text: str = (
            d_obj.instruction
            if d_obj is not None
            else "Explore reachable areas, respect role clearance, and merge full maps across the team."
        )
        self.priority_room_types: Tuple[str, ...] = (
            tuple(canonicalize_room_type(r) for r in d_obj.priority_room_types)
            if d_obj is not None and d_obj.priority_room_types
            else ()
        )

    def _apply_map_source(
        self,
        map_dir: Optional[str],
        map_path: Optional[str],
        map_index: int,
        ground_truth_array: Optional[np.ndarray],
        start_position: Optional[Sequence[int]],
        building: Optional[ProcTHORBuilding],
    ) -> None:
        if building is not None:
            self.building = building
            self.map_name = f"{building.split}_{building.house_id}"
            sp = start_position if start_position is not None else building.start_position
            self.ground_truth, self.start_position = self._init_ground_truth(
                map_dir=None,
                map_path=None,
                map_index=map_index,
                ground_truth_array=building.occupancy,
                start_position=sp,
            )
            self.map_h, self.map_w = int(self.ground_truth.shape[0]), int(self.ground_truth.shape[1])
            self.map_area = float(self.map_h * self.map_w)
            self.total_gt_free = max(1, int(np.count_nonzero(self.ground_truth == 255)))
            self._gt_room_type_grid = np.asarray(building.room_type_grid, dtype=np.uint8).copy()
            self._gt_rf_shield_grid = np.asarray(building.rf_shield_grid, dtype=np.float32).copy()
            self._gt_hazard_grid = np.asarray(building.hazard_grid, dtype=np.uint8).copy()
            self._rf_attenuation_grid: Optional[np.ndarray] = np.where(
                self.ground_truth == 1,
                np.maximum(self._gt_rf_shield_grid, 1.0),
                self._gt_rf_shield_grid,
            ).astype(np.float32)
            return

        self.ground_truth, self.start_position = self._init_ground_truth(
            map_dir=map_dir,
            map_path=map_path,
            map_index=map_index,
            ground_truth_array=ground_truth_array,
            start_position=start_position,
        )
        self.map_h, self.map_w = int(self.ground_truth.shape[0]), int(self.ground_truth.shape[1])
        self.map_area = float(self.map_h * self.map_w)
        self.total_gt_free = max(1, int(np.count_nonzero(self.ground_truth == 255)))
        self._gt_room_type_grid = np.zeros((self.map_h, self.map_w), dtype=np.uint8)
        self._gt_rf_shield_grid = np.zeros((self.map_h, self.map_w), dtype=np.float32)
        self._gt_hazard_grid = np.zeros((self.map_h, self.map_w), dtype=np.uint8)
        self._rf_attenuation_grid = None

    def _init_ground_truth(
        self,
        map_dir: Optional[str],
        map_path: Optional[str],
        map_index: int,
        ground_truth_array: Optional[np.ndarray],
        start_position: Optional[Sequence[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if ground_truth_array is not None:
            gt = np.asarray(ground_truth_array, dtype=np.int32).copy()
            # Accept raw (127, 195, 208) or binary (1, 255)
            uniq = set(np.unique(gt).tolist())
            if uniq.issubset({1, 255}):
                if start_position is None:
                    ys, xs = np.nonzero(gt == 255)
                    start_xy = np.array([int(xs[0]), int(ys[0])], dtype=np.int64)
                else:
                    start_xy = np.array([int(start_position[0]), int(start_position[1])], dtype=np.int64)
                return gt, start_xy
            ys, xs = np.nonzero(gt == 208)
            if start_position is not None:
                start_xy = np.array([int(start_position[0]), int(start_position[1])], dtype=np.int64)
            elif len(xs) > 0:
                idx = 127 if len(xs) > 127 else len(xs) // 2
                start_xy = np.array([int(xs[idx]), int(ys[idx])], dtype=np.int64)
            else:
                fys, fxs = np.nonzero(gt > 150)
                start_xy = np.array([int(fxs[len(fxs) // 2]), int(fys[len(fys) // 2])], dtype=np.int64)
            gt_bin = ((gt > 150).astype(np.int32) * 254 + 1).astype(np.int32)
            return gt_bin, start_xy

        if map_path is not None:
            self.map_name = os.path.basename(map_path)
            return _load_ir2_map(map_path)

        if map_dir is None:
            map_dir = os.path.join(_PROJECT_ROOT, "DungeonMaps", "train", "easy")
        files = sorted(
            f for f in os.listdir(map_dir) if f.lower().endswith((".png", ".jpg", ".bmp"))
        )
        if not files:
            raise FileNotFoundError(f"No map images found in {map_dir}")
        chosen = files[map_index % len(files)]
        self.map_name = chosen
        return _load_ir2_map(os.path.join(map_dir, chosen))

    @property
    def known_room_grid(self) -> List[np.ndarray]:
        """Per-robot discovered room-type overlays (revealed strictly on LiDAR scan)."""
        return self.known_room_grids

    @property
    def known_shield_grid(self) -> List[np.ndarray]:
        """Per-robot discovered RF-shield overlays (revealed strictly on LiDAR scan)."""
        return self.known_shield_grids

    @property
    def known_hazard_grid(self) -> List[np.ndarray]:
        """Per-robot discovered hazard overlays (revealed strictly on LiDAR scan)."""
        return self.known_hazard_grids

    def _reveal_local_layers(self, robot_id: int, ys_v: np.ndarray, xs_v: np.ndarray) -> None:
        """Reveal ProcTHOR semantic overlays ONLY at pixels scanned by own LiDAR."""
        if len(ys_v) == 0:
            return
        self.known_room_grids[robot_id][ys_v, xs_v] = self._gt_room_type_grid[ys_v, xs_v]
        self.known_shield_grids[robot_id][ys_v, xs_v] = self._gt_rf_shield_grid[ys_v, xs_v]
        self.known_hazard_grids[robot_id][ys_v, xs_v] = self._gt_hazard_grid[ys_v, xs_v]

    def _scan_and_reveal_local_layers(
        self,
        robot_id: int,
        pos: Sequence[float],
    ) -> Tuple[int, int]:
        """Run decentralized LiDAR scan and reveal local overlays only on scanned pixels."""
        prev_self_free = int(np.count_nonzero(self.self_only_beliefs[robot_id] == 255))
        prev_known_heavy = int(np.count_nonzero(self.known_hazard_grids[robot_id] == HAZARD_HEAVY_ONLY))
        ys_v, xs_v = _fast_sensor_scan(
            pos,
            self.fs_config.sensor_range,
            self.ground_truth,
            self.self_only_beliefs[robot_id],
            self.robot_beliefs[robot_id],
        )
        self._reveal_local_layers(robot_id, ys_v, xs_v)

        if self.role_specs[robot_id].clearance == "light":
            cur_known_heavy = int(np.count_nonzero(self.known_hazard_grids[robot_id] == HAZARD_HEAVY_ONLY))
            if cur_known_heavy > prev_known_heavy:
                self._pending_blockage_discovered[robot_id] = True
                self._recent_blockage_step[robot_id] = int(self.step_count)

        new_self_free = int(np.count_nonzero(self.self_only_beliefs[robot_id] == 255))
        new_self_delta = max(0, new_self_free - prev_self_free)

        prev_team_free = int(np.count_nonzero(self._team_union_belief == 255))
        self._team_union_belief[self.self_only_beliefs[robot_id] == 1] = 1
        self._team_union_belief[self.self_only_beliefs[robot_id] == 255] = 255
        new_team_free = int(np.count_nonzero(self._team_union_belief == 255))
        new_team_delta = max(0, new_team_free - prev_team_free)
        return new_self_delta, new_team_delta

    def _ensure_safe_start_pos(self, pos: np.ndarray, role_spec: RobotRoleSpec) -> np.ndarray:
        """Ensure initial pose for light-clearance robots never sits inside HAZARD_HEAVY_ONLY."""
        x0 = int(np.clip(int(pos[0]), 0, self.map_w - 1))
        y0 = int(np.clip(int(pos[1]), 0, self.map_h - 1))
        if role_spec.clearance != "light" or int(self._gt_hazard_grid[y0, x0]) != HAZARD_HEAVY_ONLY:
            return pos.astype(np.int64)
        sx = int(np.clip(int(self.start_position[0]), 0, self.map_w - 1))
        sy = int(np.clip(int(self.start_position[1]), 0, self.map_h - 1))
        if int(self.ground_truth[sy, sx]) == 255 and int(self._gt_hazard_grid[sy, sx]) != HAZARD_HEAVY_ONLY:
            return np.array([sx, sy], dtype=np.int64)
        safe_ys, safe_xs = np.nonzero((self.ground_truth == 255) & (self._gt_hazard_grid != HAZARD_HEAVY_ONLY))
        if len(safe_xs) == 0:
            return pos.astype(np.int64)
        d2 = (safe_xs - x0) ** 2 + (safe_ys - y0) ** 2
        best = int(np.argmin(d2))
        return np.array([int(safe_xs[best]), int(safe_ys[best])], dtype=np.int64)

    def _init_episode_state(self) -> None:
        self.step_count: int = 0
        self.done: bool = False
        self.steps_to_95_coverage: Optional[int] = None
        self.steps_to_99_coverage: Optional[int] = None
        self.steps_to_full_merge: Optional[int] = None

        # Per-robot decentralized beliefs & strictly scanned semantic layers
        self.robot_beliefs: List[np.ndarray] = [
            np.full((self.map_h, self.map_w), 127, dtype=np.uint8) for _ in range(self.n_agent)
        ]
        self.self_only_beliefs: List[np.ndarray] = [
            np.full((self.map_h, self.map_w), 127, dtype=np.uint8) for _ in range(self.n_agent)
        ]
        self.last_global_sync_beliefs: List[np.ndarray] = [
            np.full((self.map_h, self.map_w), 127, dtype=np.uint8) for _ in range(self.n_agent)
        ]
        self.prev_belief_before_merge: List[np.ndarray] = [
            np.full((self.map_h, self.map_w), 127, dtype=np.uint8) for _ in range(self.n_agent)
        ]
        self.known_room_grids: List[np.ndarray] = [
            np.zeros((self.map_h, self.map_w), dtype=np.uint8) for _ in range(self.n_agent)
        ]
        self.known_shield_grids: List[np.ndarray] = [
            np.zeros((self.map_h, self.map_w), dtype=np.float32) for _ in range(self.n_agent)
        ]
        self.known_hazard_grids: List[np.ndarray] = [
            np.zeros((self.map_h, self.map_w), dtype=np.uint8) for _ in range(self.n_agent)
        ]
        self.unsynced_cells: List[int] = [0 for _ in range(self.n_agent)]

        # Physical team union (for metrics & privileged training RewardShaper ONLY)
        self._team_union_belief: np.ndarray = np.full((self.map_h, self.map_w), 127, dtype=np.uint8)

        self.graph_generators: List[FSGraphGenerator] = [
            FSGraphGenerator(
                robot_id=i,
                map_size=(self.map_h, self.map_w),
                k_size=self.fs_config.k_size,
                sensor_range=self.fs_config.sensor_range,
                file_path=self.map_name,
                node_padding_size=self.fs_config.node_padding_size,
                node_input_dim=self.fs_config.node_input_dim,
            )
            for i in range(self.n_agent)
        ]
        self.topo_managers: List[TopoCommunityManager] = [
            TopoCommunityManager(
                robot_id=i,
                map_shape=(self.map_h, self.map_w),
                min_communities=self.fs_config.topo.min_communities,
                max_communities=self.fs_config.topo.max_communities,
                leiden_resolution=self.fs_config.topo.leiden_resolution,
                global_graph_knn_rad=self.fs_config.topo.global_graph_knn_rad,
                utility_calc_range=self.fs_config.topo.utility_calc_range,
                leiden_seed=self.fs_config.topo.leiden_seed + i,
            )
            for i in range(self.n_agent)
        ]

        # Initialize robot positions around start_position
        init_belief = np.full((self.map_h, self.map_w), 127, dtype=np.uint8)
        _fast_sensor_scan(
            self.start_position,
            self.fs_config.sensor_range,
            self.ground_truth,
            init_belief,
        )
        init_frontiers = _find_frontiers_downsampled(init_belief)
        tmp_gen = FSGraphGenerator(
            robot_id=0,
            map_size=(self.map_h, self.map_w),
            k_size=self.fs_config.k_size,
            sensor_range=self.fs_config.sensor_range,
            node_padding_size=self.fs_config.node_padding_size,
            node_input_dim=self.fs_config.node_input_dim,
        )
        init_coords, _, _, _ = tmp_gen.initialize_graph(self.start_position, init_belief, init_frontiers)

        self.last_highbw_sync_matrix: np.ndarray = np.full(
            (self.n_agent, self.n_agent), -1, dtype=np.int32
        )
        for i in range(self.n_agent):
            self.last_highbw_sync_matrix[i, i] = 0
        self.pair_unsynced: np.ndarray = np.ones((self.n_agent, self.n_agent), dtype=bool)
        np.fill_diagonal(self.pair_unsynced, False)
        self._pending_blockage_discovered: List[bool] = [False for _ in range(self.n_agent)]
        self._pending_rf_blackout_entry: List[bool] = [False for _ in range(self.n_agent)]
        self._recent_blockage_step: List[int] = [-999 for _ in range(self.n_agent)]
        self._recent_stall_step: List[int] = [-999 for _ in range(self.n_agent)]
        self._pending_event_a_replan: List[bool] = [False for _ in range(self.n_agent)]
        self._last_event_a_reason: List[str] = ["" for _ in range(self.n_agent)]
        self._last_rf_refl_step: List[int] = [-999 for _ in range(self.n_agent)]
        self._last_event_b_pair_step: Dict[Tuple[int, int], int] = {}
        self._rf_connected_streak: List[int] = [0 for _ in range(self.n_agent)]
        self._rf_offline_streak: List[int] = [0 for _ in range(self.n_agent)]

        self.robot_positions: List[np.ndarray] = []
        for i in range(self.n_agent):
            idx = min(i, len(init_coords) - 1)
            pos = self._ensure_safe_start_pos(init_coords[idx].astype(np.int64), self.role_specs[i])
            self.robot_positions.append(pos)

            # Sense at robot i's own starting pose & reveal scanned local semantic layers
            self._scan_and_reveal_local_layers(i, pos)
            self.prev_belief_before_merge[i] = self.robot_beliefs[i].copy()

            fr_i = _find_frontiers_downsampled(self.robot_beliefs[i])
            self.graph_generators[i].initialize_graph(pos, self.robot_beliefs[i], fr_i)
        self.frontiers: List[np.ndarray] = [
            _find_frontiers_downsampled(self.robot_beliefs[i]) for i in range(self.n_agent)
        ]
        self.valid_frontiers: List[np.ndarray] = [
            extract_valid_frontiers(self.robot_beliefs[i])[0] for i in range(self.n_agent)
        ]
        self._last_vf_belief: List[np.ndarray] = [
            self.robot_beliefs[i].copy() for i in range(self.n_agent)
        ]
        self.host_confirmed: List[bool] = [False for _ in range(self.n_agent)]
        self.recall_received: List[bool] = [False for _ in range(self.n_agent)]
        self.stand_down: List[bool] = [False for _ in range(self.n_agent)]
        self.peer_recall_confirmed: List[List[bool]] = [
            [(i == k) for k in range(self.n_agent)] for i in range(self.n_agent)
        ]
        self.closure_confirm_streak: List[int] = [0 for _ in range(self.n_agent)]
        self.recall_source_anchor: List[Optional[Tuple[float, float]]] = [
            None for _ in range(self.n_agent)
        ]
        self.recall_host_id: Optional[int] = None
        self.steps_to_host_closure: Optional[int] = None
        self.recall_propagation_steps: int = 0
        self._recall_sweep_last_rotate_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._recall_sweep_target_pid: List[Optional[int]] = [None for _ in range(self.n_agent)]
        self._recall_checked_peer_coords: List[Dict[int, Tuple[float, float]]] = [
            {} for _ in range(self.n_agent)
        ]
        self._recall_visited_hubs: List[Set[int]] = [set() for _ in range(self.n_agent)]
        self._recall_active_patrol_hub: List[Optional[int]] = [None for _ in range(self.n_agent)]
        self._recall_last_sweep_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._recall_patrol_hub_set_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._terminal_bonus_applied: bool = False

        self.travel_dists: List[float] = [0.0 for _ in range(self.n_agent)]
        self.current_plans: List[Optional[SlowPlan]] = [None for _ in range(self.n_agent)]
        self.awaiting_first_comm_switch: List[bool] = [False for _ in range(self.n_agent)]
        self.plan_adopted_step: List[int] = [0 for _ in range(self.n_agent)]
        self.last_comm_rx_step: List[int] = [-1 for _ in range(self.n_agent)]
        self.last_replan_step: List[int] = [-999 for _ in range(self.n_agent)]
        self.last_reconnected_step: List[int] = [-1 for _ in range(self.n_agent)]
        self.last_highbw_sync_step: List[int] = [0 for _ in range(self.n_agent)]
        self.last_conflict_replan_step: List[int] = [-100 for _ in range(self.n_agent)]
        self.last_event_b_force_step: List[int] = [-100 for _ in range(self.n_agent)]
        self.last_rdv_step: List[int] = [-100 for _ in range(self.n_agent)]
        self.rdv_entered_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._last_fast_closure_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._local_cleared_ea_fired: List[bool] = [False for _ in range(self.n_agent)]

        self.i_rdv: List[float] = [0.0 for _ in range(self.n_agent)]
        self.fast_behaviors: List[str] = ["BALANCED_SWEEP" for _ in range(self.n_agent)]
        self.guidance_confidences: List[float] = [1.0 for _ in range(self.n_agent)]
        self.unseen_branch_forecasts: List[Dict[str, str]] = [{} for _ in range(self.n_agent)]
        self.divergence_diagnoses: List[str] = ["" for _ in range(self.n_agent)]
        self.zone_priority_cids: List[List[int]] = [[] for _ in range(self.n_agent)]

        self._move_budgets: List[float] = [
            max(0.0, 1.0 - float(rs.speed_mult)) if float(rs.speed_mult) < 1.0 else 0.0
            for rs in self.role_specs
        ]
        self._closure_last_sync_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._closure_hub_rotation_idx: List[int] = [0 for _ in range(self.n_agent)]
        self._prev_any_comm_link: List[bool] = [False for _ in range(self.n_agent)]
        self.scout_heavy_only_violations: int = 0
        self.mission_compliance_rate: float = 1.0

        self.teammate_intent_beliefs: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(self.n_agent)]
        self.teammate_known_positions: List[List[Optional[np.ndarray]]] = [
            [None for _ in range(self.n_agent)] for _ in range(self.n_agent)
        ]
        self.synced_route_nodes: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_agent)]
        self.last_comm_result: Optional[CommStepResult] = None
        self.last_delta_m_synced: List[int] = [0 for _ in range(self.n_agent)]
        self.anchor_b_from_first: List[bool] = [False for _ in range(self.n_agent)]

        # Metrics & logging
        self.explored_rate: float = self.compute_team_explored_rate()
        self.all_explored_rate: List[float] = [
            float(np.count_nonzero(self.robot_beliefs[i] == 255)) / float(self.total_gt_free)
            for i in range(self.n_agent)
        ]
        self.overlap_ratio: float = self.compute_overlap_ratio()
        self.target_overlap_steps: int = 0
        self.target_eval_steps: int = 0
        self.llm_calls: int = 0
        self.blocking_wait_sec: float = 0.0
        self.async_llm_latency_sec: float = 0.0
        self.events_log: List[Dict[str, Any]] = []
        self.trajectories: List[List[Tuple[float, float]]] = [
            [(float(p[0]), float(p[1]))] for p in self.robot_positions
        ]
        self.community_snapshots: List[Dict[str, Any]] = []
        self._last_prepared_obs: Optional[List[Dict[str, Any]]] = None
        self._direct_submit_step: Dict[int, int] = {}
        self._pending_direct_force: Dict[int, Dict[str, Any]] = {}
        self._rm_prev_free_counts: Dict[int, int] = {
            i: int(np.count_nonzero(self.robot_beliefs[i] == 255))
            for i in range(self.n_agent)
        }
        self._rm_last_sync_step: Dict[Tuple[int, int], int] = {}
        self._residual_self_belief_px: List[int] = [
            int(np.count_nonzero(self.robot_beliefs[i] == 255)) for i in range(self.n_agent)
        ]
        self._residual_zero_gain_streak: List[int] = [0 for _ in range(self.n_agent)]
        self._residual_active_target_xy: List[Optional[Tuple[float, float]]] = [
            None for _ in range(self.n_agent)
        ]
        self._residual_active_path: List[List[Tuple[float, float]]] = [
            [] for _ in range(self.n_agent)
        ]
        self._residual_target_set_step: List[int] = [-1 for _ in range(self.n_agent)]
        self._residual_visited_vp_memory: List[Dict[Tuple[int, int], int]] = [
            {} for _ in range(self.n_agent)
        ]
        self._residual_uniform_copied: List[bool] = [False for _ in range(self.n_agent)]

        if hasattr(self.slow_planner, "reset"):
            try:
                self.slow_planner.reset()
            except Exception:
                pass
        if self.reflection_manager is not None and hasattr(self.reflection_manager, "reset"):
            try:
                self.reflection_manager.reset()
            except Exception:
                pass

    def reset(
        self,
        map_index: Optional[int] = None,
        n_agent: Optional[int] = None,
        seed: Optional[int] = None,
        building: Optional[ProcTHORBuilding] = None,
        team_roles: Optional[Sequence[str]] = None,
        mission_directive: Optional[Union[str, ScenarioDirective]] = None,
    ) -> None:
        """Reset environment for a new episode."""
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        if n_agent is not None:
            self.n_agent = int(n_agent)
        if building is not None:
            self.building = building
            self._apply_map_source(
                map_dir=None,
                map_path=None,
                map_index=self.map_index,
                ground_truth_array=None,
                start_position=None,
                building=building,
            )
        elif map_index is not None:
            self.map_index = int(map_index)
            self.building = None
            self._apply_map_source(
                map_dir=self.map_dir,
                map_path=self.map_path,
                map_index=self.map_index,
                ground_truth_array=None,
                start_position=None,
                building=None,
            )

        if team_roles is not None:
            self._custom_team_roles = True
            self._init_team_roles(team_roles)
        elif n_agent is not None or building is not None:
            preserved = self.team_roles if (self._custom_team_roles and len(self.team_roles) == self.n_agent) else None
            self._init_team_roles(preserved)

        if mission_directive is not None:
            self._explicit_mission_directive = mission_directive
            self._init_mission_directive(mission_directive)
        elif self._explicit_mission_directive is None and (seed is not None or building is not None):
            self._init_mission_directive(None)

        self.comm_channel.map_shape = (self.map_h, self.map_w)
        self.comm_channel.reset(n_agents=self.n_agent, seed=self.seed)
        self._init_episode_state()

    # ------------------------------------------------------------------
    # Metrics (Ground-truth metrics computed strictly for logging/reward)
    # ------------------------------------------------------------------

    def compute_team_explored_rate(self) -> float:
        return float(np.count_nonzero(self._team_union_belief == 255)) / float(self.total_gt_free)

    def compute_overlap_ratio(self) -> float:
        sum_self = sum(int(np.count_nonzero(b == 255)) for b in self.self_only_beliefs)
        union_mask = np.zeros((self.map_h, self.map_w), dtype=bool)
        for b in self.self_only_beliefs:
            union_mask |= (b == 255)
        union_cnt = int(np.count_nonzero(union_mask))
        if union_cnt == 0:
            return 0.0
        return float(max(0, sum_self - union_cnt)) / float(union_cnt)

    # ------------------------------------------------------------------
    # Slow-Loop Adoption, CLOSURE_RDV Continuity, & Role Safety
    # ------------------------------------------------------------------

    def _is_ideal_comm(self) -> bool:
        return bool(
            self.regime == "ideal"
            or self.comm_channel.regime == "ideal"
            or math.isinf(self.comm_channel.high_bw_range_px)
        )

    def _rdv_cooldown_ok(self, robot_id: int) -> bool:
        return (self.step_count - self.last_rdv_step[robot_id]) >= 60

    def _allow_mid_rdv(self, robot_id: int) -> bool:
        """Gate mid-episode RENDEZVOUS by cooldown, post-sync disconnection, and >=2% surplus."""
        if (
            not self.enable_slow_rdv
            or self._is_ideal_comm()
            or not self._rdv_cooldown_ok(robot_id)
        ):
            return False
        last_sync = int(self.last_highbw_sync_step[robot_id])
        if last_sync > 0 and (int(self.step_count) - last_sync) < 25:
            return False
        return bool(
            self.unsynced_cells[robot_id] >= (self.map_area * DELTA_M_MIN_RATIO * 2.0)
            or any(
                int(d.get("unsynced_gain_lvl", 0)) >= 6
                for d in self.teammate_intent_beliefs[robot_id].values()
            )
        )

    def _has_rdv_surplus(self, robot_id: int) -> bool:
        delta_m_min = self.map_area * DELTA_M_MIN_RATIO
        if self.unsynced_cells[robot_id] >= delta_m_min:
            return True
        return any(
            int(d.get("unsynced_gain_lvl", 0)) >= 4
            for d in self.teammate_intent_beliefs[robot_id].values()
        )

    def _get_unsynced_peers(self, robot_id: int) -> List[int]:
        """Return peer robot IDs with which robot_id has not yet merged latest state."""
        return [
            k
            for k in range(self.n_agent)
            if k != robot_id
            and (
                self.pair_unsynced[robot_id][k]
                or int(self.last_highbw_sync_matrix[robot_id, k]) < 0
            )
        ]

    def _sync_valid_frontiers(self, robot_id: int, force: bool = False) -> np.ndarray:
        """Recompute valid_frontiers[robot_id] whenever robot_beliefs[robot_id] changed."""
        if force or not np.array_equal(self.robot_beliefs[robot_id], self._last_vf_belief[robot_id]):
            self.valid_frontiers[robot_id], _, _ = extract_valid_frontiers(self.robot_beliefs[robot_id])
            self._last_vf_belief[robot_id] = self.robot_beliefs[robot_id].copy()
        return self.valid_frontiers[robot_id]

    def _compute_stale_lag(
        self,
        robot_id: int,
        unsynced_peers: Optional[Sequence[int]] = None,
    ) -> int:
        """Return max high-BW sync lag (steps) across unsynced peers."""
        peers = self._get_unsynced_peers(robot_id) if unsynced_peers is None else unsynced_peers
        if not peers:
            return 0
        max_lag = 0
        for peer in peers:
            p_idx = int(peer)
            last_hbw = (
                int(self.last_highbw_sync_matrix[robot_id, p_idx])
                if 0 <= p_idx < self.n_agent
                else -1
            )
            lag = max(0, int(self.step_count) - last_hbw) if last_hbw >= 0 else int(self.step_count)
            if lag > max_lag:
                max_lag = lag
        return int(max_lag)

    def _node_effective_frontiers(
        self,
        robot_id: int,
        cn: Any,
        cg_nodes: Optional[Dict[int, Any]] = None,
    ) -> int:
        """Return community frontier count honoring calibrated valid_frontier_count when populated."""
        self._sync_valid_frontiers(robot_id)
        if len(self.valid_frontiers[robot_id]) == 0:
            return 0
        raw_fr = int(getattr(cn, "frontier_count", 0))
        if raw_fr <= 0 and float(getattr(cn, "total_utility", 0.0)) > 1e-6:
            return 0
        nodes = (
            cg_nodes
            if cg_nodes is not None
            else getattr(self.topo_managers[robot_id].community_graph, "nodes", {})
        )
        vfr_raw = getattr(cn, "valid_frontier_count", None)
        has_vfr = bool(
            nodes and any(int(getattr(n, "valid_frontier_count", 0) or 0) > 0 for n in nodes.values())
        )
        if has_vfr and vfr_raw is not None:
            return int(vfr_raw)
        return raw_fr

    def _update_topo_for_robot(self, robot_id: int) -> None:
        """Update robot_id's TopoCommunityManager with raw and calibrated valid frontiers."""
        self._sync_valid_frontiers(robot_id)
        gg_i = self.graph_generators[robot_id]
        self.topo_managers[robot_id].update(
            global_graph=gg_i.global_graph,
            node_coords=gg_i.node_coords,
            node_utility=gg_i.node_utility,
            robot_belief=self.robot_beliefs[robot_id],
            own_pos=self.robot_positions[robot_id],
            step=self.step_count,
            guidepost=gg_i.guidepost,
            frontiers=self.frontiers[robot_id],
            visited_coords=gg_i.visited_nodes_set,
            local_room_grid=self.known_room_grids[robot_id],
            local_shield_grid=self.known_shield_grids[robot_id],
            local_hazard_grid=self.known_hazard_grids[robot_id],
            valid_frontiers=self.valid_frontiers[robot_id],
        )

    def _check_decentralized_done(self) -> bool:
        """Strictly zero-GT termination: >=1 heavy host confirmed and all peers confirmed/recalled."""
        return bool(
            any(self.host_confirmed)
            and all(self.host_confirmed[k] or self.recall_received[k] for k in range(self.n_agent))
        )

    def _compute_host_explored_rate(self) -> float:
        """Truth-audited explored rate of confirming host (or max heavy robot if unconfirmed)."""
        if not self.all_explored_rate:
            return 0.0
        confirmed_rates = [
            float(self.all_explored_rate[i])
            for i in range(self.n_agent)
            if self.host_confirmed[i]
        ]
        if confirmed_rates:
            return max(confirmed_rates)
        heavy_rates = [
            float(self.all_explored_rate[i])
            for i in range(self.n_agent)
            if self.role_specs[i].clearance == "heavy"
        ]
        if heavy_rates:
            return max(heavy_rates)
        return max(float(r) for r in self.all_explored_rate)

    def _compute_rl_terminal_reward(self, decentralized_done: bool) -> float:
        """Privileged terminal bonus/penalty strictly in RL training mode."""
        if not (self.fast_rl_mode or self.enable_reward_shaping):
            return 0.0
        if not decentralized_done or self._terminal_bonus_applied:
            return 0.0
        self._terminal_bonus_applied = True
        host_rate = self._compute_host_explored_rate()
        bonus = 40.0
        if self.enable_reward_shaping and self.reward_shaper is not None:
            cfg = getattr(self.reward_shaper, "config", None)
            bonus = float(
                getattr(cfg, "team_completion_bonus", getattr(cfg, "completion_bonus", 40.0))
            )
        if self.reward_shaper is not None and hasattr(self.reward_shaper, "compute_terminal_closure_bonus"):
            return float(
                self.reward_shaper.compute_terminal_closure_bonus(
                    decentralized_done=decentralized_done,
                    host_explored_rate=host_rate,
                    done_explored_thresh=self.done_explored_thresh,
                    team_completion_bonus=bonus,
                )
            )
        from train_and_eval.reward_shaper import RewardShaper

        return float(
            RewardShaper.compute_terminal_closure_bonus(
                decentralized_done=decentralized_done,
                host_explored_rate=host_rate,
                done_explored_thresh=self.done_explored_thresh,
                team_completion_bonus=bonus,
            )
        )

    def _update_host_closure_state(self) -> None:
        """Update zero-GT host closure streak and host_confirmed flags (heavy-only)."""
        for i in range(self.n_agent):
            self._sync_valid_frontiers(i)
            if self.host_confirmed[i]:
                continue
            if self.recall_received[i] or self.role_specs[i].clearance != "heavy":
                self.closure_confirm_streak[i] = 0
                continue
            if self.step_count >= 15 and len(self.valid_frontiers[i]) == 0:
                self.closure_confirm_streak[i] += 1
                if self.closure_confirm_streak[i] >= 2:
                    self.host_confirmed[i] = True
                    if self.steps_to_host_closure is None:
                        self.steps_to_host_closure = int(self.step_count)
                    if self.recall_host_id is None:
                        self.recall_host_id = int(i)
                    self.events_log.append(
                        {
                            "step": int(self.step_count),
                            "event": "host_closure_confirmed",
                            "robot_id": int(i),
                        }
                    )
            else:
                self.closure_confirm_streak[i] = 0

    def _get_unacked_recall_peers(self, robot_id: int) -> List[int]:
        """Return peer IDs from which robot_id has not yet received RECALL(6) or ACK(7)."""
        return [
            k
            for k in range(self.n_agent)
            if k != robot_id and not self.peer_recall_confirmed[robot_id][k]
        ]

    def _resolve_peer_comm_xy_and_cid(
        self,
        robot_id: int,
        peer_id: int,
        nodes: Dict[int, Any],
    ) -> Tuple[Optional[Tuple[float, float]], Optional[int]]:
        """Resolve peer's last communicated coordinates & closest community ID (zero GT)."""
        known_pos = self.teammate_known_positions[robot_id][int(peer_id)]
        tm_beliefs = self.teammate_intent_beliefs[robot_id]
        peer_xy: Optional[Tuple[float, float]] = None
        cid_p: Optional[int] = None

        if known_pos is not None:
            peer_xy = (float(known_pos[0]), float(known_pos[1]))
        elif int(peer_id) in tm_beliefs:
            tb = tm_beliefs[int(peer_id)]
            mc = tb.get("matched_cid")
            if mc is not None and int(mc) in nodes:
                cid_p = int(mc)
            if tb.get("wx") is not None and tb.get("wy") is not None:
                peer_xy = (float(tb["wx"]), float(tb["wy"]))
            elif tb.get("target_coord") is not None:
                tc = tb["target_coord"]
                peer_xy = (float(tc[0]), float(tc[1]))

        if cid_p is None and peer_xy is not None and nodes:
            cid_p = int(
                min(
                    nodes.keys(),
                    key=lambda c: math.hypot(
                        float(nodes[c].centroid[0]) - peer_xy[0],
                        float(nodes[c].centroid[1]) - peer_xy[1],
                    ),
                )
            )
        return peer_xy, cid_p

    def _manage_host_recall_sweep(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
        unacked_peers: Sequence[int],
    ) -> bool:
        """Steer confirming host deterministically toward un-ACKed peers or unvisited hubs while broadcasting RECALL(6)."""
        if not unacked_peers:
            self.stand_down[robot_id] = True
            self._recall_sweep_target_pid[robot_id] = None
            self._recall_active_patrol_hub[robot_id] = None
            self._recall_last_sweep_step[robot_id] = -1
            self._recall_patrol_hub_set_step[robot_id] = -1
            return False

        self.stand_down[robot_id] = False
        nodes = getattr(cg, "nodes", None) or {}
        adj = getattr(cg, "adj", None) or {}
        checked_coords = self._recall_checked_peer_coords[robot_id]

        peer_map: Dict[int, Tuple[float, Optional[Tuple[float, float]], Optional[int]]] = {}
        peer_xy_only: Dict[int, Optional[Tuple[float, float]]] = {}
        peer_dist_only: Dict[int, float] = {}
        peer_comm_step: Dict[int, int] = {}
        tm_beliefs = self.teammate_intent_beliefs[robot_id]
        for peer in unacked_peers:
            pid = int(peer)
            p_xy, p_cid = self._resolve_peer_comm_xy_and_cid(robot_id, pid, nodes)
            dist_p = (
                math.hypot(p_xy[0] - pos_xy[0], p_xy[1] - pos_xy[1])
                if p_xy is not None
                else (
                    math.hypot(
                        float(nodes[p_cid].centroid[0]) - pos_xy[0],
                        float(nodes[p_cid].centroid[1]) - pos_xy[1],
                    )
                    if (p_cid is not None and p_cid in nodes)
                    else 1e9
                )
            )
            peer_map[pid] = (dist_p, p_xy, p_cid)
            peer_xy_only[pid] = p_xy
            peer_dist_only[pid] = dist_p
            if self.teammate_known_positions[robot_id][pid] is not None:
                peer_comm_step[pid] = int(self.step_count)
            else:
                peer_comm_step[pid] = int((tm_beliefs.get(pid) or {}).get("last_comm_step", -1))

        ordered_unacked = sorted(peer_map.keys())
        cur_tgt, rot_step_new, has_unchecked = select_recall_peer_target(
            step_count=int(self.step_count),
            pos_xy=pos_xy,
            ordered_peers=ordered_unacked,
            peer_xy_map=peer_xy_only,
            peer_comm_step=peer_comm_step,
            cur_tgt=self._recall_sweep_target_pid[robot_id],
            last_rotate_step=self._recall_sweep_last_rotate_step[robot_id],
            last_eval_step=self._recall_last_sweep_step[robot_id],
            checked_coords=checked_coords,
            peer_dist_map=peer_dist_only,
        )
        self._recall_sweep_target_pid[robot_id] = cur_tgt
        self._recall_sweep_last_rotate_step[robot_id] = rot_step_new
        self._recall_last_sweep_step[robot_id] = int(self.step_count)

        _, target_xy, target_cid = peer_map[int(cur_tgt)]
        curr_cid: Optional[int] = (
            min(
                nodes.keys(),
                key=lambda c: math.hypot(
                    float(nodes[c].centroid[0]) - pos_xy[0],
                    float(nodes[c].centroid[1]) - pos_xy[1],
                ),
            )
            if nodes
            else None
        )

        # When all un-ACKed peers' stale locations have been checked (or unknown) without ACK,
        # patrol unvisited community hubs deterministically across the discovered topology.
        sweeping_hubs = bool(nodes and (not has_unchecked or target_xy is None))
        if sweeping_hubs and nodes:
            visited_set = self._recall_visited_hubs[robot_id]
            if curr_cid is not None:
                c_xy = nodes[curr_cid].centroid
                if math.hypot(float(c_xy[0]) - pos_xy[0], float(c_xy[1]) - pos_xy[1]) <= 65.0:
                    visited_set.add(int(curr_cid))
            prev_ph = self._recall_active_patrol_hub[robot_id]
            ph = prev_ph
            if ph is not None and ph in nodes:
                pc = nodes[ph].centroid
                ph_age = (
                    int(self.step_count) - int(self._recall_patrol_hub_set_step[robot_id])
                    if self._recall_patrol_hub_set_step[robot_id] >= 0
                    else 0
                )
                if math.hypot(float(pc[0]) - pos_xy[0], float(pc[1]) - pos_xy[1]) <= 65.0 or ph_age >= 20:
                    visited_set.add(int(ph))
                    ph = None
            else:
                ph = None
            ph_reset = ph is None
            if ph is None or ph in visited_set:
                rem_hubs = [int(c) for c in nodes.keys() if int(c) not in visited_set and int(c) != curr_cid]
                if not rem_hubs:
                    visited_set.clear()
                    if curr_cid is not None:
                        visited_set.add(int(curr_cid))
                    rem_hubs = [int(c) for c in nodes.keys() if int(c) != curr_cid] or [int(c) for c in nodes.keys()]
                ph = min(
                    rem_hubs,
                    key=lambda c: (
                        math.hypot(float(nodes[c].centroid[0]) - pos_xy[0], float(nodes[c].centroid[1]) - pos_xy[1]),
                        c,
                    ),
                )
            if ph != prev_ph or ph_reset or self._recall_patrol_hub_set_step[robot_id] < 0:
                self._recall_patrol_hub_set_step[robot_id] = int(self.step_count)
            self._recall_active_patrol_hub[robot_id] = int(ph)
            hub_cid: Optional[int] = int(ph)
            target_xy = (float(nodes[hub_cid].centroid[0]), float(nodes[hub_cid].centroid[1]))
        else:
            self._recall_active_patrol_hub[robot_id] = None
            self._recall_patrol_hub_set_step[robot_id] = -1
            hub_cid = target_cid if (target_cid is not None and target_cid in nodes) else None

        macro_path: List[Tuple[float, float]] = []
        if nodes and curr_cid is not None and hub_cid is not None and hub_cid in nodes:
            comm_dict = {
                cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
                for cid, cn in nodes.items()
            }
            cid_seq = _astar_community_path(curr_cid, hub_cid, comm_dict, adj)
            skip_curr_los = bool(
                len(cid_seq) >= 2
                and curr_cid in comm_dict
                and not _check_collision_belief(
                    pos_xy,
                    comm_dict[curr_cid]["centroid"],
                    self.robot_beliefs[robot_id],
                )
            )
            seq_after = cid_seq[1:] if skip_curr_los else cid_seq
            macro_path = [
                comm_dict[c]["centroid"]
                for c in seq_after
                if c in comm_dict
            ]

        if target_xy is not None:
            if not macro_path or math.hypot(target_xy[0] - macro_path[-1][0], target_xy[1] - macro_path[-1][1]) > 20.0:
                macro_path.append(target_xy)
        # Anchor macro_path from robot's current position pos_xy so b_j illuminates immediate neighbors.
        tail_pts = [pt for pt in macro_path if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) > 15.0]
        macro_path = [pos_xy] + tail_pts
        if len(macro_path) == 1 and target_xy is not None:
            macro_path = [pos_xy, target_xy]

        plan = self.current_plans[robot_id]
        prev_mode = str(plan.mode).upper() if plan is not None else "EXPLORE"
        target_mode = "EXPLORE" if self._is_ideal_comm() else "CLOSURE_RDV"
        prev_hub = plan.rendezvous_hub if plan is not None else None
        prev_path = list(plan.macro_path) if (plan is not None and plan.macro_path) else []

        if plan is None:
            plan = SlowPlan(
                mode=target_mode,
                target_sequence=[int(hub_cid)] if hub_cid is not None else [],
                rendezvous_hub=hub_cid,
                predicted_teammate_cleared=[],
                switch_to_rdv_after_first_comm=False,
                reason_summary="host_closure_recall_sweep",
                macro_path=macro_path,
                created_step=int(self.step_count),
                fast_behavior="THOROUGH_CLOSURE",
            )
            self.current_plans[robot_id] = plan
        else:
            plan.mode = target_mode
            plan.rendezvous_hub = hub_cid
            plan.target_sequence = [int(hub_cid)] if hub_cid is not None else []
            plan.macro_path = macro_path
            plan.switch_to_rdv_after_first_comm = False
            plan.reason_summary = "host_closure_recall_sweep"
            if hasattr(plan, "fast_behavior"):
                plan.fast_behavior = "THOROUGH_CLOSURE"

        self.fast_behaviors[robot_id] = "THOROUGH_CLOSURE"
        self.i_rdv[robot_id] = 1.0 if (target_mode == "CLOSURE_RDV" and self.enable_slow_rdv) else 0.0
        self.awaiting_first_comm_switch[robot_id] = False
        self.anchor_b_from_first[robot_id] = True

        if target_mode == "CLOSURE_RDV" and prev_mode != "CLOSURE_RDV":
            ev_name = "enter_closure_rdv" if self.enable_slow_rdv else "host_recall_sweep"
            self.events_log.append(
                {
                    "step": int(self.step_count),
                    "event": ev_name,
                    "robot_id": int(robot_id),
                    "hub_cid": hub_cid,
                    "reason": "host_closure_recall_sweep",
                }
            )

        anchor_moved = (
            not prev_path
            or math.hypot(prev_path[0][0] - pos_xy[0], prev_path[0][1] - pos_xy[1]) > 20.0
            or prev_path[-1] != macro_path[-1]
        )
        return bool(prev_mode != target_mode or prev_hub != hub_cid or anchor_moved)

    def _handle_received_recall_packet(
        self,
        robot_id: int,
        sender_id: int,
        pkt_dict: Dict[str, Any],
        wx: float,
        wy: float,
    ) -> None:
        """Process 32-bit RECALL(6) and ACK(7) codes strictly from CommChannel packet delivery."""
        anom_k = int(pkt_dict.get("anomaly_flag", 0))
        if anom_k == ANOMALY_MISSION_COMPLETE_RECALL:
            self.peer_recall_confirmed[robot_id][sender_id] = True
            if not self.host_confirmed[robot_id]:
                first_recall = not self.recall_received[robot_id]
                self.recall_received[robot_id] = True
                self.stand_down[robot_id] = True
                if self.recall_source_anchor[robot_id] is None:
                    self.recall_source_anchor[robot_id] = (float(wx), float(wy))
                if first_recall:
                    self.events_log.append(
                        {
                            "step": int(self.step_count),
                            "event": "recall_received",
                            "robot_id": int(robot_id),
                            "from_host": int(sender_id),
                        }
                    )
        elif anom_k == ANOMALY_RECALL_ACK:
            self.peer_recall_confirmed[robot_id][sender_id] = True
            if (
                self.enable_ack7_recall_closure
                and (not self.host_confirmed[robot_id])
                and (not self.recall_received[robot_id])
            ):
                self.recall_received[robot_id] = True
                self.stand_down[robot_id] = True
                if self.recall_source_anchor[robot_id] is None:
                    self.recall_source_anchor[robot_id] = (float(wx), float(wy))
                self.events_log.append(
                    {
                        "step": int(self.step_count),
                        "event": "recall_received_via_ack7",
                        "robot_id": int(robot_id),
                        "from_peer": int(sender_id),
                    }
                )

    def _retask_closure_hub(
        self,
        robot_id: int,
        unsynced_peers: Sequence[int],
        rotate: bool = False,
    ) -> bool:
        """Update CLOSURE_RDV hub and macro_path toward remaining un-synced peer(s)."""
        plan = self.current_plans[robot_id]
        if plan is None or not unsynced_peers:
            return False
        cg = self.topo_managers[robot_id].community_graph
        nodes = getattr(cg, "nodes", None)
        if not nodes:
            return False

        pos_xy = (float(self.robot_positions[robot_id][0]), float(self.robot_positions[robot_id][1]))
        curr_cid = min(
            nodes.keys(),
            key=lambda c: math.hypot(float(nodes[c].centroid[0]) - pos_xy[0], float(nodes[c].centroid[1]) - pos_xy[1]),
        )
        comm_dict = {
            cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
            for cid, cn in nodes.items()
        }

        peer_cids: List[int] = []
        for peer in unsynced_peers:
            _, cid_p = self._resolve_peer_comm_xy_and_cid(robot_id, int(peer), nodes)
            if cid_p is not None and cid_p in nodes:
                peer_cids.append(int(cid_p))

        # Build candidate hub list (peer midpoints, peer cids, central/other nodes)
        cand_hubs: List[int] = []
        for pc in peer_cids:
            path_to_p = _astar_community_path(curr_cid, pc, comm_dict, cg.adj)
            mid_c = int(path_to_p[len(path_to_p) // 2]) if len(path_to_p) >= 2 else int(pc)
            if mid_c not in cand_hubs:
                cand_hubs.append(mid_c)
            if pc not in cand_hubs:
                cand_hubs.append(pc)
        if not cand_hubs:
            # No teammate packet/position known yet: sort hubs by degree/centrality
            by_deg = sorted(
                nodes.keys(),
                key=lambda c: (
                    len(cg.adj.get(c, [])),
                    -math.hypot(float(nodes[c].centroid[0]) - pos_xy[0], float(nodes[c].centroid[1]) - pos_xy[1]),
                ),
                reverse=True,
            )
            cand_hubs = [int(c) for c in by_deg]

        prev_hub = plan.rendezvous_hub
        other_hubs = [c for c in cand_hubs if c != prev_hub]
        if rotate:
            pool = other_hubs if other_hubs else [int(c) for c in nodes.keys() if c != prev_hub]
            if pool:
                idx = int(self._closure_hub_rotation_idx[robot_id]) % len(pool)
                new_hub = int(pool[idx])
            else:
                new_hub = int(cand_hubs[0])
        else:
            new_hub = int(other_hubs[0]) if other_hubs else int(cand_hubs[0])

        cid_seq = _astar_community_path(curr_cid, new_hub, comm_dict, cg.adj)
        macro_path = [comm_dict[c]["centroid"] for c in cid_seq if c in comm_dict]
        if not macro_path:
            cxy = nodes[new_hub].centroid
            macro_path = [(float(cxy[0]), float(cxy[1]))]

        plan.rendezvous_hub = int(new_hub)
        plan.target_sequence = [int(new_hub)]
        plan.macro_path = macro_path
        self.anchor_b_from_first[robot_id] = True
        return bool(new_hub != prev_hub or rotate)

    def _notify_missed_rdv_event_b(
        self,
        robot_id: int,
        peer_id: Optional[int],
        expected_steps: int,
        actual_steps: int,
    ) -> None:
        """Record a timed-out rendezvous / missed peer closure event cleanly into ReflectionManager."""
        if (
            self.reflection_manager is None
            or not self.enable_reconnect_refl
            or not self._is_direct_reflection_manager()
            or not hasattr(self.reflection_manager, "evaluate_event_b")
        ):
            return
        tid = int(peer_id) if peer_id is not None else ((robot_id + 1) % max(1, self.n_agent))
        if tid == robot_id and self.n_agent > 1:
            tid = (robot_id + 1) % self.n_agent
        tm = self.topo_managers[robot_id]
        bias_out: Dict[int, float] = {}
        _call_with_supported_kwargs(
            self.reflection_manager.evaluate_event_b,
            required_kwargs={
                "robot_id": robot_id,
                "teammate_id": tid,
                "prev_belief": self.robot_beliefs[robot_id],
                "merged_belief": self.robot_beliefs[robot_id],
                "post_merge_communities": tm.communities,
                "disconnected_steps": max(1, int(actual_steps)),
                "topo_manager": tm,
                "step": self.step_count,
            },
            optional_kwargs={
                "missed_rdv_peer": tid,
                "expected_rdv_steps": int(expected_steps),
                "actual_rdv_steps": int(actual_steps),
                "teammate_speed_bias_out": bias_out,
            },
        )

    def _pick_explore_fallback(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
    ) -> Tuple[List[int], List[Tuple[float, float]]]:
        """Select a valid frontier-bearing, clearance-safe EXPLORE target sequence & macro path."""
        if not getattr(cg, "nodes", None):
            return [], [pos_xy]
        curr_cid = min(
            cg.nodes.keys(),
            key=lambda c: math.hypot(cg.nodes[c].centroid[0] - pos_xy[0], cg.nodes[c].centroid[1] - pos_xy[1]),
        )
        lower_id_cids = {
            int(tb["matched_cid"])
            for tid, tb in self.teammate_intent_beliefs[robot_id].items()
            if self.enable_tom_packet
            and int(tid) < robot_id
            and tb.get("matched_cid") is not None
            and (self.step_count - int(tb.get("last_comm_step", -999))) <= 20
        }
        teammate_cids = {
            int(tb["matched_cid"])
            for tb in self.teammate_intent_beliefs[robot_id].values()
            if self.enable_tom_packet
            and tb.get("matched_cid") is not None
            and (self.step_count - int(tb.get("last_comm_step", -999))) <= 20
        }
        is_light = self.role_specs[robot_id].clearance == "light"
        fr_cids = [
            cid for cid, cn in cg.nodes.items()
            if self._node_effective_frontiers(robot_id, cn, cg.nodes) > 0
        ]
        if not fr_cids and len(self.valid_frontiers[robot_id]) > 0:
            fr_cids = [
                cid for cid, cn in cg.nodes.items()
                if int(getattr(cn, "valid_frontier_count", 0) or 0) > 0 or cn.frontier_count > 0
            ]
        if is_light:
            safe_fr = [cid for cid in fr_cids if not bool(getattr(cg.nodes[cid], "has_heavy_only", False))]
            if safe_fr:
                fr_cids = safe_fr
        prio_cids = set(self.zone_priority_cids[robot_id])
        if fr_cids:
            best_cid = max(
                fr_cids,
                key=lambda c: (0.15 if c in lower_id_cids else (0.35 if c in teammate_cids else 1.0))
                * (1.35 if c in prio_cids else 1.0)
                * (float(self._node_effective_frontiers(robot_id, cg.nodes[c], cg.nodes) or cg.nodes[c].frontier_count) + 1.0)
                / (math.hypot(cg.nodes[c].centroid[0] - pos_xy[0], cg.nodes[c].centroid[1] - pos_xy[1]) + 80.0),
            )
        else:
            best_cid = curr_cid
        comm_dict = {
            cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
            for cid, cn in cg.nodes.items()
        }
        cid_seq = _astar_community_path(curr_cid, best_cid, comm_dict, cg.adj)
        macro_path = [comm_dict[c]["centroid"] for c in cid_seq if c in comm_dict]
        if not macro_path:
            cxy = cg.nodes[best_cid].centroid
            macro_path = [(float(cxy[0]), float(cxy[1]))]
        return [int(best_cid)], macro_path

    def adopt_plan(self, robot_id: int, plan: SlowPlan, step: Optional[int] = None) -> None:
        """Adopt a SlowPlan cleanly without overriding planner mode except hard capabilities."""
        cur_step = self.step_count if step is None else int(step)
        prev_plan = self.current_plans[robot_id]
        prev_mode = str(prev_plan.mode).upper() if prev_plan is not None else "EXPLORE"
        is_ideal = self._is_ideal_comm()

        raw_mode = str(getattr(plan, "mode", "EXPLORE") or "EXPLORE").upper()
        if raw_mode not in ("EXPLORE", "RENDEZVOUS", "CLOSURE_RDV"):
            raw_mode = "EXPLORE"
        if not self.enable_slow_rdv or is_ideal:
            mode = "EXPLORE"
            rdv_hub = None
            switch_rdv = False
        else:
            mode = raw_mode
            rdv_hub = getattr(plan, "rendezvous_hub", None)
            switch_rdv = bool(getattr(plan, "switch_to_rdv_after_first_comm", False)) and mode == "EXPLORE"

        # Protect an active residual_vf_router tail sweep from delayed EXPLORE/BACKBONE_FAST overwrites
        if (
            self._residual_active_target_xy[robot_id] is not None
            and prev_plan is not None
            and str(getattr(prev_plan, "reason_summary", "")) == "residual_vf_router"
            and mode == "EXPLORE"
            and "residual_vf_router" not in str(getattr(plan, "reason_summary", ""))
            and len(self.valid_frontiers[robot_id]) > 0
        ):
            self._pending_event_a_replan[robot_id] = False
            return

        fast_behavior = str(getattr(plan, "fast_behavior", "BALANCED_SWEEP") or "BALANCED_SWEEP").upper()
        if fast_behavior not in ("BACKBONE_FAST", "BALANCED_SWEEP", "THOROUGH_CLOSURE"):
            fast_behavior = "BALANCED_SWEEP"
        guidance_conf = float(np.clip(float(getattr(plan, "guidance_confidence", 1.0)), 0.2, 1.0))
        forecast = _coerce_forecast_dict(getattr(plan, "unseen_branch_forecast", None))
        diag = str(getattr(plan, "divergence_diagnosis", "") or "")
        zone_cids = [int(c) for c in (getattr(plan, "zone_priority_cids", []) or [])]
        issued_step = int(getattr(plan, "guidance_issued_step", cur_step))
        if issued_step < 0:
            issued_step = cur_step

        sp_kwargs: Dict[str, Any] = {
            "mode": mode,
            "target_sequence": list(getattr(plan, "target_sequence", []) or []),
            "rendezvous_hub": rdv_hub,
            "predicted_teammate_cleared": list(getattr(plan, "predicted_teammate_cleared", []) or []),
            "switch_to_rdv_after_first_comm": switch_rdv,
            "reason_summary": str(getattr(plan, "reason_summary", "") or ""),
            "macro_path": list(getattr(plan, "macro_path", []) or []),
            "created_step": cur_step,
        }
        sp_fields = getattr(SlowPlan, "__dataclass_fields__", {})
        extra_v2 = {
            "fast_behavior": fast_behavior,
            "guidance_confidence": guidance_conf,
            "unseen_branch_forecast": forecast,
            "divergence_diagnosis": diag,
            "zone_priority_cids": zone_cids,
            "guidance_issued_step": issued_step,
        }
        for k_v2, val_v2 in extra_v2.items():
            if k_v2 in sp_fields:
                sp_kwargs[k_v2] = val_v2
        adopted = SlowPlan(**sp_kwargs)
        for k_v2, val_v2 in extra_v2.items():
            if not hasattr(adopted, k_v2):
                setattr(adopted, k_v2, val_v2)

        cg = self.topo_managers[robot_id].community_graph
        pos_xy = (float(self.robot_positions[robot_id][0]), float(self.robot_positions[robot_id][1]))
        # Hard safety check: prevent light clearance robots from targeting discovered heavy-only nodes
        if adopted.mode == "EXPLORE" and self.role_specs[robot_id].clearance == "light" and getattr(cg, "nodes", None):
            if adopted.target_sequence:
                head_cid = int(adopted.target_sequence[0])
                cn = cg.nodes.get(head_cid)
                if cn is not None and bool(getattr(cn, "has_heavy_only", False)):
                    safe_rem = [
                        int(c)
                        for c in adopted.target_sequence[1:]
                        if int(c) in cg.nodes and not bool(getattr(cg.nodes[int(c)], "has_heavy_only", False))
                    ]
                    if safe_rem:
                        adopted.target_sequence = safe_rem
                    else:
                        adopted.target_sequence, adopted.macro_path = self._pick_explore_fallback(robot_id, cg, pos_xy)

        # Repair stale or downgraded EXPLORE plans before fast execution without wiping valid plans when no open vfr comms exist
        adopted_anchor_fb = False
        is_delayed_or_downgraded = (raw_mode != "EXPLORE") or (
            int(getattr(plan, "created_step", cur_step)) < cur_step
        )
        if (
            adopted.mode == "EXPLORE"
            and is_delayed_or_downgraded
            and "bootstrap" not in str(adopted.reason_summary)
            and str(adopted.reason_summary) != "residual_vf_router"
            and getattr(cg, "nodes", None)
        ):
            self._sync_valid_frontiers(robot_id)
            has_open_vfr_ad = any(
                int(getattr(cn, "valid_frontier_count", 0) or 0) > 0
                for cn in cg.nodes.values()
            )
            if len(self.valid_frontiers[robot_id]) > 0 and (has_open_vfr_ad or raw_mode != "EXPLORE" or not adopted.target_sequence):
                open_stops = [
                    int(cid)
                    for cid in adopted.target_sequence
                    if (
                        int(cid) in cg.nodes
                        and self._node_effective_frontiers(robot_id, cg.nodes[int(cid)], cg.nodes) > 0
                    )
                ]
                if not open_stops:
                    if has_open_vfr_ad or raw_mode != "EXPLORE" or not adopted.target_sequence:
                        fb_seq, fb_mp = self._pick_explore_fallback(robot_id, cg, pos_xy)
                        if fb_seq and (list(fb_seq) != list(adopted.target_sequence) or not adopted.macro_path):
                            adopted.target_sequence = fb_seq
                            fwd_mp = [pt for pt in fb_mp if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) > 15.0]
                            adopted.macro_path = fwd_mp if fwd_mp else fb_mp
                            adopted_anchor_fb = bool(fwd_mp)
                elif not adopted.target_sequence or int(adopted.target_sequence[0]) != int(open_stops[0]):
                    adopted.target_sequence = open_stops
                    c_now_ad = min(
                        cg.nodes.keys(),
                        key=lambda c: math.hypot(
                            float(cg.nodes[c].centroid[0]) - pos_xy[0],
                            float(cg.nodes[c].centroid[1]) - pos_xy[1],
                        ),
                    )
                    comm_dad = {
                        cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
                        for cid, cn in cg.nodes.items()
                    }
                    new_mp_ad: List[Tuple[float, float]] = []
                    prev_cad = c_now_ad
                    for dst_cad in open_stops:
                        for hcad in _astar_community_path(prev_cad, dst_cad, comm_dad, cg.adj):
                            ptad = comm_dad[hcad]["centroid"]
                            if not new_mp_ad or math.hypot(ptad[0] - new_mp_ad[-1][0], ptad[1] - new_mp_ad[-1][1]) > 1e-3:
                                new_mp_ad.append(ptad)
                        prev_cad = dst_cad
                    fwd_mp_ad = [pt for pt in new_mp_ad if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) > 15.0]
                    if fwd_mp_ad:
                        adopted.macro_path = fwd_mp_ad
                        adopted_anchor_fb = True
                    elif new_mp_ad:
                        adopted.macro_path = new_mp_ad
                else:
                    adopted.target_sequence = open_stops

        in_rdv = adopted.mode in ("RENDEZVOUS", "CLOSURE_RDV")
        prev_in_rdv = prev_mode in ("RENDEZVOUS", "CLOSURE_RDV")
        self.i_rdv[robot_id] = 1.0 if in_rdv else 0.0
        if in_rdv:
            if not prev_in_rdv or self.rdv_entered_step[robot_id] < 0:
                self.rdv_entered_step[robot_id] = cur_step
            if prev_mode != "CLOSURE_RDV" or self._closure_last_sync_step[robot_id] < 0:
                self._closure_last_sync_step[robot_id] = self.rdv_entered_step[robot_id]
            if adopted.mode == "CLOSURE_RDV" and prev_mode != "CLOSURE_RDV":
                self.events_log.append(
                    {
                        "step": int(cur_step),
                        "event": "enter_closure_rdv",
                        "robot_id": int(robot_id),
                        "hub_cid": adopted.rendezvous_hub,
                        "reason": str(adopted.reason_summary),
                    }
                )
            elif adopted.mode == "RENDEZVOUS" and prev_mode != "RENDEZVOUS":
                self.events_log.append(
                    {
                        "step": int(cur_step),
                        "event": "enter_rdv",
                        "robot_id": int(robot_id),
                        "hub_cid": adopted.rendezvous_hub,
                        "reason": str(adopted.reason_summary),
                    }
                )
        else:
            if prev_in_rdv:
                self.last_rdv_step[robot_id] = cur_step
            self.rdv_entered_step[robot_id] = -1
            self._closure_last_sync_step[robot_id] = -1

        self.fast_behaviors[robot_id] = fast_behavior
        self.guidance_confidences[robot_id] = guidance_conf
        self.unseen_branch_forecasts[robot_id] = forecast
        self.divergence_diagnoses[robot_id] = diag
        self.zone_priority_cids[robot_id] = zone_cids

        self.current_plans[robot_id] = adopted
        if in_rdv and (not adopted.macro_path or adopted.rendezvous_hub is None or adopted.rendezvous_hub not in getattr(cg, "nodes", {})):
            unsynced_peers = self._get_unsynced_peers(robot_id)
            if unsynced_peers:
                self._retask_closure_hub(robot_id, unsynced_peers, rotate=False)
        if hasattr(self.slow_planner, "_robot_state") and isinstance(self.slow_planner._robot_state, dict):
            prev_st = self.slow_planner._robot_state.get(robot_id, {})
            default_next = cur_step + 20
            raw_next = int(prev_st.get("next_replan_step", default_next))
            if raw_next <= cur_step:
                raw_next = default_next
            self.slow_planner._robot_state[robot_id] = {
                "plan": adopted,
                "next_replan_step": max(raw_next, cur_step + 1),
            }
        self.plan_adopted_step[robot_id] = cur_step
        if "bootstrap" not in str(adopted.reason_summary):
            self._pending_event_a_replan[robot_id] = False
        if not hasattr(self.slow_planner, "submit_plan_request"):
            self.last_replan_step[robot_id] = cur_step
        self.awaiting_first_comm_switch[robot_id] = bool(
            self.enable_slow_rdv
            and (not is_ideal)
            and adopted.mode == "EXPLORE"
            and adopted.switch_to_rdv_after_first_comm
        )
        self.anchor_b_from_first[robot_id] = bool(adopted_anchor_fb)
        if self.reflection_manager is not None and self._is_direct_reflection_manager():
            target_cid = (
                int(adopted.target_sequence[0])
                if (adopted.mode == "EXPLORE" and adopted.target_sequence)
                else None
            )
            if hasattr(self.reflection_manager, "notify_plan_adopted"):
                self.reflection_manager.notify_plan_adopted(
                    step=cur_step,
                    target_cid=target_cid,
                    robot_id=robot_id,
                )
            nodes = getattr(self.topo_managers[robot_id].community_graph, "nodes", {})
            if nodes and hasattr(self.reflection_manager, "snapshot_pre_merge"):
                pred_cids = [int(c) for c in adopted.predicted_teammate_cleared]
                for tid in range(self.n_agent):
                    if tid != robot_id:
                        self.reflection_manager.snapshot_pre_merge(
                            robot_id=robot_id,
                            teammate_id=tid,
                            predicted_cleared_cids=pred_cids,
                            communities=nodes,
                            step=cur_step,
                        )

    def _trigger_switch_to_rdv(self, robot_id: int, reason: str) -> None:
        """Deterministically transition robot_id from EXPLORE to RENDEZVOUS."""
        plan = self.current_plans[robot_id]
        if plan is None or not self.enable_slow_rdv:
            return
        cg = self.topo_managers[robot_id].community_graph
        pos_xy = (float(self.robot_positions[robot_id][0]), float(self.robot_positions[robot_id][1]))
        curr_cid = -1
        if cg.nodes:
            curr_cid = min(
                cg.nodes.keys(),
                key=lambda c: math.hypot(cg.nodes[c].centroid[0] - pos_xy[0], cg.nodes[c].centroid[1] - pos_xy[1]),
            )

        hub_cid = plan.rendezvous_hub
        tm_beliefs = self.teammate_intent_beliefs[robot_id]
        comm_dict = {
            cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
            for cid, cn in cg.nodes.items()
        }
        if hub_cid is None or hub_cid not in cg.nodes:
            # Opportunistic midpoint hub toward best nearby high-gain teammate
            if tm_beliefs and cg.nodes:
                def _tm_rdv_score(d: Dict[str, Any]) -> float:
                    mc = d.get("matched_cid")
                    if mc is not None and int(mc) in cg.nodes:
                        cxy = cg.nodes[int(mc)].centroid
                        dist_m = math.hypot(float(cxy[0]) - pos_xy[0], float(cxy[1]) - pos_xy[1])
                    elif d.get("target_coord") is not None:
                        tc = d["target_coord"]
                        dist_m = math.hypot(float(tc[0]) - pos_xy[0], float(tc[1]) - pos_xy[1])
                    else:
                        dist_m = 500.0
                    gain = float(d.get("unsynced_gain_lvl", 0))
                    rdv_bonus = 2.0 if str(d.get("mode", "EXPLORE")) in ("RENDEZVOUS", "CLOSURE_RDV") else 1.0
                    return rdv_bonus * (gain + 1.0) / (dist_m + 120.0)

                best_tm = max(tm_beliefs.values(), key=_tm_rdv_score)
                tm_cid: Optional[int] = None
                mc = best_tm.get("matched_cid")
                if mc is not None and int(mc) in cg.nodes:
                    tm_cid = int(mc)
                elif best_tm.get("target_coord") is not None:
                    tc = best_tm["target_coord"]
                    tm_cid = min(
                        cg.nodes.keys(),
                        key=lambda c: math.hypot(cg.nodes[c].centroid[0] - tc[0], cg.nodes[c].centroid[1] - tc[1]),
                    )
                if tm_cid is not None and curr_cid in cg.nodes:
                    path_to_tm = _astar_community_path(curr_cid, tm_cid, comm_dict, cg.adj)
                    hub_cid = int(path_to_tm[len(path_to_tm) // 2]) if len(path_to_tm) >= 2 else tm_cid
                elif tm_cid is not None:
                    hub_cid = tm_cid
        if hub_cid is None and cg.nodes:
            hub_cid = curr_cid

        # Recompute macro_path P_g via community A* toward hub_cid
        macro_path: List[Tuple[float, float]] = []
        if hub_cid is not None and hub_cid in cg.nodes and curr_cid in cg.nodes:
            cid_seq = _astar_community_path(curr_cid, hub_cid, comm_dict, cg.adj)
            macro_path = [comm_dict[c]["centroid"] for c in cid_seq if c in comm_dict]
        if not macro_path:
            macro_path = [pos_xy]

        plan.mode = "RENDEZVOUS"
        plan.rendezvous_hub = hub_cid
        if hub_cid is not None:
            plan.target_sequence = [int(hub_cid)]
        plan.macro_path = macro_path
        self.i_rdv[robot_id] = 1.0
        self.rdv_entered_step[robot_id] = int(self.step_count)
        self.awaiting_first_comm_switch[robot_id] = False
        self.anchor_b_from_first[robot_id] = True
        self.events_log.append(
            {
                "step": int(self.step_count),
                "event": "switch_to_rdv_after_first_comm",
                "robot_id": int(robot_id),
                "hub_cid": hub_cid,
                "reason": reason,
            }
        )

    def _exit_rdv_to_explore(
        self,
        robot_id: int,
        reason: str,
        immediate_replan: Optional[bool] = None,
    ) -> bool:
        """Exit RENDEZVOUS or CLOSURE_RDV back to EXPLORE upon sync completion or max duration."""
        plan = self.current_plans[robot_id]
        if plan is None or str(plan.mode).upper() not in ("RENDEZVOUS", "CLOSURE_RDV"):
            return False
        cg = self.topo_managers[robot_id].community_graph
        pos_xy = (float(self.robot_positions[robot_id][0]), float(self.robot_positions[robot_id][1]))
        t_seq, macro_path = self._pick_explore_fallback(robot_id, cg, pos_xy)

        plan.mode = "EXPLORE"
        plan.rendezvous_hub = None
        plan.switch_to_rdv_after_first_comm = False
        if t_seq:
            plan.target_sequence = t_seq
        plan.macro_path = macro_path
        plan.reason_summary = f"exit_rdv:{reason}"

        self.i_rdv[robot_id] = 0.0
        self.last_rdv_step[robot_id] = int(self.step_count)
        self.rdv_entered_step[robot_id] = -1
        self._closure_last_sync_step[robot_id] = -1
        self.awaiting_first_comm_switch[robot_id] = False
        self.anchor_b_from_first[robot_id] = False
        periodic_only_rm = bool(
            self.reflection_manager is not None
            and getattr(self.reflection_manager, "is_periodic_only", False)
        )
        allow_immediate = (
            reason in ("highbw_sync_complete", "merge_revealed_frontiers", "closure_all_peers_synced")
            if immediate_replan is None
            else bool(immediate_replan)
        )
        if allow_immediate and (not periodic_only_rm):
            self.last_replan_step[robot_id] = int(self.step_count) - int(self.fs_config.llm.plan_interval_max)
        if hasattr(self.slow_planner, "_robot_state") and isinstance(self.slow_planner._robot_state, dict):
            prev_st = self.slow_planner._robot_state.get(robot_id, {})
            prev_next = int(prev_st.get("next_replan_step", int(self.step_count) + 1))
            interval = int(self.fs_config.llm.plan_interval_max)
            cooldown_next = (
                int(self.last_replan_step[robot_id]) + interval
                if self.last_replan_step[robot_id] >= 0
                else int(self.step_count) + interval
            )
            next_step = (
                int(self.step_count)
                if allow_immediate
                else max(prev_next, cooldown_next, int(self.step_count) + 1)
            )
            self.slow_planner._robot_state[robot_id] = {
                "plan": plan,
                "next_replan_step": next_step,
            }
        self.events_log.append(
            {
                "step": int(self.step_count),
                "event": "exit_rdv_to_explore",
                "robot_id": int(robot_id),
                "reason": reason,
            }
        )
        return True

    def _check_switch_to_rdv(
        self,
        robot_id: int,
        comm_rx_this_step: bool,
        just_highbw_synced: bool = False,
    ) -> bool:
        """Check deterministic switch_to_rdv_after_first_comm conditions (a) and (b)."""
        if (
            not self.enable_slow_rdv
            or self._is_ideal_comm()
            or just_highbw_synced
            or not self.awaiting_first_comm_switch[robot_id]
            or not self._rdv_cooldown_ok(robot_id)
        ):
            return False
        plan = self.current_plans[robot_id]
        if plan is None or plan.mode != "EXPLORE":
            self.awaiting_first_comm_switch[robot_id] = False
            return False
        if not self._has_rdv_surplus(robot_id):
            return False

        # Condition (a): first valid narrowband packet or sync after plan adoption (with surplus)
        if comm_rx_this_step and self.step_count > self.plan_adopted_step[robot_id]:
            self._trigger_switch_to_rdv(robot_id, reason="first_comm_after_adoption")
            return True

        # Condition (b): target_sequence[0] cleared while surplus >= delta_M_min (or peer gain_lvl >= 4)
        if plan.target_sequence:
            t0 = plan.target_sequence[0]
            cg = self.topo_managers[robot_id].community_graph
            target_cleared = (
                t0 in cg.nodes
                and self._node_effective_frontiers(robot_id, cg.nodes[t0], cg.nodes) == 0
            )
            if target_cleared:
                self._trigger_switch_to_rdv(robot_id, reason="target_cleared_with_surplus")
                return True
        return False

    def _is_direct_llm_planner(self) -> bool:
        return hasattr(self.slow_planner, "is_request_pending") and not hasattr(
            self.slow_planner, "is_in_flight"
        )

    def _is_direct_reflection_manager(self) -> bool:
        return (
            self.reflection_manager is not None
            and hasattr(self.reflection_manager, "update_step")
            and not hasattr(self.reflection_manager, "on_reconnect")
        )

    def _get_reflection_memories(self, robot_id: int) -> List[str]:
        if (
            self.reflection_manager is None
            or not self.enable_reconnect_refl
            or not hasattr(self.reflection_manager, "get_memories")
        ):
            return []
        return list(self.reflection_manager.get_memories(robot_id))

    def _get_divergence_log(self, robot_id: int) -> List[str]:
        if self.reflection_manager is None or not self.enable_reconnect_refl:
            return []
        return _extract_divergence_log(self.reflection_manager, robot_id, limit=3)

    def _planner_is_in_flight(self, robot_id: int) -> bool:
        if self._is_direct_llm_planner():
            return bool(self.slow_planner.is_request_pending(robot_id=int(robot_id)))
        return bool(getattr(self.slow_planner, "is_in_flight", lambda rid: False)(int(robot_id)))

    def _build_direct_llm_inputs(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        nodes = getattr(cg, "nodes", {})
        curr_cid: Optional[int] = None
        if nodes:
            curr_cid = int(
                min(
                    nodes.keys(),
                    key=lambda c: math.hypot(
                        float(nodes[c].centroid[0]) - float(pos_xy[0]),
                        float(nodes[c].centroid[1]) - float(pos_xy[1]),
                    ),
                )
            )
        cur_p = self.current_plans[robot_id]
        curr_mode = str(cur_p.mode) if (cur_p is not None and self.enable_slow_rdv) else "EXPLORE"
        delta_m_min = max(1, int(round(float(self.map_area) * float(self.fs_config.comm.delta_m_min_ratio))))
        known_free_cells = int(np.count_nonzero(self.robot_beliefs[robot_id] == 255))
        self._sync_valid_frontiers(robot_id)
        unsynced_peers = self._get_unsynced_peers(robot_id)
        stale_lag = self._compute_stale_lag(robot_id, unsynced_peers)

        rssi_summary = "none"
        if self.last_comm_result is not None:
            links = (
                self.last_comm_result.effective_link_states[robot_id]
                if hasattr(self.last_comm_result, "effective_link_states")
                else self.last_comm_result.link_states[robot_id]
            )
            hbw = sum(1 for k, st in enumerate(links) if k != robot_id and st == "HIGH_BW")
            nbw = sum(1 for k, st in enumerate(links) if k != robot_id and st in ("NARROWBAND", "RELAY_1HOP"))
            disc = sum(1 for k, st in enumerate(links) if k != robot_id and st in ("OFFLINE", "DISCONNECTED"))
            rssi_summary = f"HIGH_BW={hbw},NARROWBAND={nbw},OFFLINE={disc}"

        speed_biases: Dict[int, float] = {}
        if self.reflection_manager is not None:
            if hasattr(self.reflection_manager, "get_teammate_speed_biases"):
                speed_biases = {
                    int(k): float(v)
                    for k, v in self.reflection_manager.get_teammate_speed_biases(robot_id).items()
                }
            elif hasattr(self.reflection_manager, "rm") and hasattr(
                self.reflection_manager.rm, "get_teammate_speed_biases"
            ):
                speed_biases = {
                    int(k): float(v)
                    for k, v in self.reflection_manager.rm.get_teammate_speed_biases(robot_id).items()
                }

        rs = self.role_specs[robot_id]
        mid_rdv_cd_rem = max(0, 60 - (int(self.step_count) - int(self.last_rdv_step[robot_id])))
        allow_mid_rdv = self._allow_mid_rdv(robot_id)
        self_state = {
            "robot_id": int(robot_id),
            "curr_cid": curr_cid,
            "own_pos": (float(pos_xy[0]), float(pos_xy[1])),
            "mode": curr_mode,
            "unsynced_gain": int(self.unsynced_cells[robot_id]),
            "delta_m_min": delta_m_min,
            "last_sync_step": int(max(0, self.last_highbw_sync_step[robot_id])),
            "is_ideal_comm": bool(self._is_ideal_comm()),
            "step": int(self.step_count),
            "role": rs.name,
            "clearance": rs.clearance,
            "speed_mult": float(rs.speed_mult),
            "mission_directive": self.mission_directive_text,
            "mission_directive_id": (
                self.mission_directive.directive_id if self.mission_directive is not None else "NONE"
            ),
            "priority_room_types": list(self.priority_room_types),
            "known_free_cells": known_free_cells,
            "known_free_m2": round(float(known_free_cells) / (float(PX_PER_M) ** 2), 1),
            "local_frontier_cnt": int(len(self.frontiers[robot_id])),
            "valid_fr": int(len(self.valid_frontiers[robot_id])),
            "steps_since_last_high_bw_sync": int(max(0, self.step_count - self.last_highbw_sync_step[robot_id])),
            "unsynced_peers": unsynced_peers,
            "stale_peers_count": int(len(unsynced_peers)),
            "stale_lag": int(stale_lag),
            "rssi_summary": rssi_summary,
            "fast_behavior": self.fast_behaviors[robot_id],
            "teammate_speed_bias": speed_biases,
            "allow_closure_rdv": bool(
                self.enable_slow_rdv
                and (not self._is_ideal_comm())
                and getattr(self.slow_planner, "allow_closure_rdv", True)
            ),
            "allow_mid_rdv": allow_mid_rdv,
            "rdv_cooldown_rem": mid_rdv_cd_rem,
        }
        divergence_log = self._get_divergence_log(robot_id)
        if divergence_log:
            self_state["divergence_log"] = divergence_log
        mates_list: List[Dict[str, Any]] = []
        for tid, tb in sorted(self.teammate_intent_beliefs[robot_id].items()):
            last_c = int(tb.get("last_comm_step", self.step_count))
            tid_i = int(tid)
            last_hbw_t = int(self.last_highbw_sync_matrix[robot_id, tid_i]) if tid_i < self.n_agent else -1
            steps_since_hbw_t = (
                max(0, int(self.step_count) - last_hbw_t) if last_hbw_t >= 0 else int(self.step_count)
            )
            mates_list.append(
                {
                    "rid": int(tb.get("robot_id", tid)),
                    "mode": str(tb.get("mode", "EXPLORE")),
                    "matched_cid": tb.get("matched_cid"),
                    "wx": tb.get("wx"),
                    "wy": tb.get("wy"),
                    "unsynced_gain_lvl": int(tb.get("unsynced_gain_lvl", 0)),
                    "eta_bucket": int(tb.get("eta_or_stall", tb.get("eta_bucket", 0))),
                    "eta_or_stall": int(tb.get("eta_or_stall", tb.get("eta_bucket", 0))),
                    "anomaly_flag": int(tb.get("anomaly_flag", 0)),
                    "known_free_lvl": int(tb.get("known_free_lvl", 0)),
                    "role": str(tb.get("role", "UNKNOWN")),
                    "clearance": str(tb.get("clearance", "unknown")),
                    "relayed_via": tb.get("relayed_via"),
                    "hop_delay": int(tb.get("hop_delay", 0)),
                    "last_hbw_sync_ago": steps_since_hbw_t,
                    "steps_since_high_bw": steps_since_hbw_t,
                    "age_steps": max(0, int(self.step_count) - last_c),
                }
            )
        return self_state, mates_list

    def _build_slow_planner_inputs(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
        unsynced_peers: Optional[Sequence[int]] = None,
        closure_needed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Build standardized kwargs for synchronous SlowPlanner.update/plan calls."""
        self._sync_valid_frontiers(robot_id)
        peers = self._get_unsynced_peers(robot_id) if unsynced_peers is None else list(unsynced_peers)
        valid_fr = int(len(self.valid_frontiers[robot_id]))
        if closure_needed is None:
            closure_needed = bool(
                valid_fr == 0
                and len(peers) > 0
                and not self._is_ideal_comm()
                and self.enable_slow_rdv
            )
        cur_plan = self.current_plans[robot_id]
        return {
            "robot_id": int(robot_id),
            "community_graph": cg,
            "own_pos": (float(pos_xy[0]), float(pos_xy[1])),
            "step": int(self.step_count),
            "teammate_beliefs": self.teammate_intent_beliefs[robot_id],
            "known_teammate_positions": self.teammate_known_positions[robot_id],
            "robot_clearance": self.role_specs[robot_id].clearance,
            "allow_rendezvous": self.enable_slow_rdv,
            "allow_mid_rdv": self._allow_mid_rdv(robot_id),
            "is_ideal_comm": self._is_ideal_comm(),
            "local_frontier_cnt": int(len(self.frontiers[robot_id])),
            "valid_fr": valid_fr,
            "local_unsynced_area_ratio": float(self.unsynced_cells[robot_id]) / max(1.0, self.map_area),
            "local_unsynced_gain_lvl": int(self._quantize_unsynced_gain_lvl(robot_id)),
            "steps_since_sync": int(max(0, self.step_count - self.last_highbw_sync_step[robot_id])),
            "stale_lag": self._compute_stale_lag(robot_id, peers),
            "force_replan": bool(
                closure_needed and (cur_plan is None or cur_plan.mode == "EXPLORE")
            ),
        }

    def _build_bootstrap_plan(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
    ) -> SlowPlan:
        """Deterministic decentralized step-0 bootstrap plan while async LLM is in flight."""
        nodes = getattr(cg, "nodes", {})
        adj = getattr(cg, "adj", {})
        if not nodes:
            return SlowPlan(
                mode="EXPLORE",
                target_sequence=[],
                rendezvous_hub=None,
                predicted_teammate_cleared=[],
                switch_to_rdv_after_first_comm=False,
                reason_summary="bootstrap_empty_graph",
                macro_path=[pos_xy],
                created_step=int(self.step_count),
            )
        curr_cid = min(
            nodes.keys(),
            key=lambda c: math.hypot(float(nodes[c].centroid[0]) - pos_xy[0], float(nodes[c].centroid[1]) - pos_xy[1]),
        )
        fr_cids = [
            int(cid) for cid, cn in nodes.items()
            if self._node_effective_frontiers(robot_id, cn, nodes) > 0
        ]
        if not fr_cids and len(self.valid_frontiers[robot_id]) > 0:
            fr_cids = [
                int(cid) for cid, cn in nodes.items()
                if int(getattr(cn, "valid_frontier_count", 0) or 0) > 0 or cn.frontier_count > 0
            ]
        if not fr_cids:
            fr_cids = [int(curr_cid)]
        ranked = sorted(
            fr_cids,
            key=lambda c: (float(self._node_effective_frontiers(robot_id, nodes[c], nodes) or nodes[c].frontier_count) + 1.0)
            / (math.hypot(float(nodes[c].centroid[0]) - pos_xy[0], float(nodes[c].centroid[1]) - pos_xy[1]) + 80.0),
            reverse=True,
        )
        # Disperse initial branches deterministically by robot_id when team coordination is enabled
        if self.enable_tom_packet and len(ranked) >= 2:
            k_spread = min(len(ranked), max(2, self.n_agent))
            shift = int(robot_id) % k_spread
            top_k = ranked[:k_spread]
            ranked = top_k[shift:] + top_k[:shift] + ranked[k_spread:]

        lead = ranked[0]
        seq = [lead]
        if len(ranked) >= 2:
            lead_xy = nodes[lead].centroid
            second = min(
                [c for c in ranked[1:] if c != lead],
                key=lambda c: math.hypot(
                    float(nodes[c].centroid[0]) - float(lead_xy[0]),
                    float(nodes[c].centroid[1]) - float(lead_xy[1]),
                ),
            )
            seq.append(second)

        comm_dict = {
            cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
            for cid, cn in nodes.items()
        }
        macro_path: List[Tuple[float, float]] = []
        prev_c = curr_cid
        for tcid in seq:
            for hc in _astar_community_path(prev_c, tcid, comm_dict, adj):
                pt = comm_dict[hc]["centroid"]
                if not macro_path or math.hypot(pt[0] - macro_path[-1][0], pt[1] - macro_path[-1][1]) > 1e-3:
                    macro_path.append(pt)
            prev_c = tcid
        if not macro_path:
            macro_path = [comm_dict[lead]["centroid"]]
        return SlowPlan(
            mode="EXPLORE",
            target_sequence=seq,
            rendezvous_hub=None,
            predicted_teammate_cleared=[],
            switch_to_rdv_after_first_comm=False,
            reason_summary=f"bootstrap_explore:{seq}",
            macro_path=macro_path,
            created_step=int(self.step_count),
        )

    def _submit_async_plan_request(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
        memories: Sequence[str],
        force: bool = False,
    ) -> int:
        rid = int(robot_id)
        if self._is_direct_llm_planner():
            if self.slow_planner.is_request_pending(robot_id=rid):
                if force:
                    self._pending_direct_force[rid] = {"step": int(self.step_count)}
                return -1
            self_state, mates_list = self._build_direct_llm_inputs(rid, cg, pos_xy)
            self._direct_submit_step[rid] = int(self.step_count)
            req_id = self.slow_planner.submit_plan_request(
                self_state=self_state,
                community_graph=cg,
                teammate_beliefs=mates_list,
                reflection_memories=list(memories or []),
                global_graph=self.graph_generators[rid].global_graph,
            )
        else:
            req_id = self.slow_planner.submit_plan_request(
                robot_id=rid,
                community_graph=cg,
                own_pos=pos_xy,
                step=self.step_count,
                teammate_beliefs=self.teammate_intent_beliefs[rid],
                unsynced_cells=self.unsynced_cells[rid],
                reflection_memories=memories,
                force=force,
            )
        if req_id is not None and int(req_id) >= 0:
            self.llm_calls += 1
            self.last_replan_step[rid] = self.step_count
            self._pending_event_a_replan[rid] = False
            return int(req_id)
        return -1

    def _poll_async_plan(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
    ) -> None:
        rid = int(robot_id)
        if self._is_direct_llm_planner():
            _, mates_now = self._build_direct_llm_inputs(rid, cg, pos_xy)
            res = self.slow_planner.poll_completed_plan(
                robot_id=rid,
                current_community_graph=cg,
                current_global_graph=self.graph_generators[rid].global_graph,
                current_own_pos=pos_xy,
                current_teammate_beliefs=mates_now,
            )
            if res is not None:
                raw = res.plan
                mode = str(raw.mode).upper() if self.enable_slow_rdv else "EXPLORE"
                rdv_hub = raw.rendezvous_hub if self.enable_slow_rdv else None
                switch_rdv = bool(raw.switch_to_rdv_after_first_comm) if self.enable_slow_rdv else False
                sp_fields = getattr(SlowPlan, "__dataclass_fields__", {})
                sp_kwargs: Dict[str, Any] = {
                    "mode": mode,
                    "target_sequence": list(res.ordered_target_cids or raw.target_sequence),
                    "rendezvous_hub": rdv_hub,
                    "predicted_teammate_cleared": list(raw.predicted_teammate_cleared),
                    "switch_to_rdv_after_first_comm": switch_rdv,
                    "reason_summary": str(raw.reason_summary),
                    "macro_path": list(res.macro_path),
                    "created_step": int(self._direct_submit_step.get(rid, self.step_count)),
                }
                _res_zone = getattr(res, "zone_priority_cids", None)
                extra_raw = {
                    "fast_behavior": str(
                        getattr(res, "fast_behavior", None)
                        or getattr(raw, "fast_behavior", "BALANCED_SWEEP")
                        or "BALANCED_SWEEP"
                    ),
                    "guidance_confidence": float(
                        np.clip(
                            float(
                                getattr(res, "guidance_confidence", getattr(raw, "guidance_confidence", 1.0))
                            ),
                            0.2,
                            1.0,
                        )
                    ),
                    "unseen_branch_forecast": _coerce_forecast_dict(
                        getattr(res, "unseen_branch_forecast", None)
                        if getattr(res, "unseen_branch_forecast", None) is not None
                        else getattr(raw, "unseen_branch_forecast", None)
                    ),
                    "divergence_diagnosis": str(
                        getattr(res, "divergence_diagnosis", None)
                        or getattr(raw, "divergence_diagnosis", "")
                        or ""
                    ),
                    "zone_priority_cids": list(
                        _res_zone if _res_zone is not None else (getattr(raw, "zone_priority_cids", []) or [])
                    ),
                    "guidance_issued_step": int(self._direct_submit_step.get(rid, self.step_count)),
                }
                for ek, ev in extra_raw.items():
                    if ek in sp_fields:
                        sp_kwargs[ek] = ev
                sp = SlowPlan(**sp_kwargs)
                for ek, ev in extra_raw.items():
                    if not hasattr(sp, ek):
                        setattr(sp, ek, ev)
                self.async_llm_latency_sec += float(getattr(res, "async_llm_latency_sec", 0.0))
                self.adopt_plan(rid, sp, step=self.step_count)
            if (
                rid in self._pending_direct_force
                and not self.slow_planner.is_request_pending(robot_id=rid)
            ):
                self._pending_direct_force.pop(rid, None)
                self._submit_async_plan_request(
                    robot_id=rid,
                    cg=cg,
                    pos_xy=pos_xy,
                    memories=self._get_reflection_memories(rid),
                    force=False,
                )
            return

        done_res = self.slow_planner.poll_completed_plan(rid)
        if done_res is not None:
            new_plan, lat_s = done_res if isinstance(done_res, tuple) else (done_res, 0.0)
            if new_plan is not None:
                self.async_llm_latency_sec += float(lat_s)
                self.adopt_plan(rid, new_plan, step=self.step_count)
        if hasattr(self.slow_planner, "pop_deferred_submit_count"):
            deferred_cnt = int(self.slow_planner.pop_deferred_submit_count(rid))
            if deferred_cnt > 0:
                self.llm_calls += deferred_cnt
                self.last_replan_step[rid] = self.step_count
                self._pending_event_a_replan[rid] = False

    def _record_event_a_stall(self, robot_id: int, res: Any, default_triggered: bool = False) -> bool:
        force_re = bool(getattr(res, "force_replan", getattr(res, "triggered", default_triggered)))
        reason = str(getattr(res, "reason", getattr(res, "trigger_reason", "")))
        self._last_event_a_reason[int(robot_id)] = reason if force_re else ""
        if force_re and reason in _STALL_EVENT_A_REASONS:
            self._recent_stall_step[int(robot_id)] = int(self.step_count)
        return force_re

    def _check_event_a_trigger(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
        in_flight: bool = False,
    ) -> bool:
        if self.reflection_manager is None:
            return False
        rid = int(robot_id)
        plan = self.current_plans[rid]
        if self._is_direct_reflection_manager():
            free_now = int(np.count_nonzero(self.robot_beliefs[rid] == 255))
            prev_free = self._rm_prev_free_counts.get(rid, free_now)
            delta_free = max(0.0, float(free_now - prev_free))
            self._rm_prev_free_counts[rid] = free_now

            nodes = getattr(cg, "nodes", {})
            adj = getattr(cg, "adj", {})
            target_cid: Optional[int] = None
            target_frontiers: Optional[int] = None
            geo_dist: Optional[float] = None
            pred_cleared: List[int] = []
            plan_mode = str(plan.mode) if plan is not None else "EXPLORE"
            if plan is not None:
                pred_cleared = [int(c) for c in plan.predicted_teammate_cleared]
                if plan.target_sequence and int(plan.target_sequence[0]) in nodes:
                    tcid = int(plan.target_sequence[0])
                    target_cid = tcid
                    cn = nodes[tcid]
                    # Only treat effective valid frontiers==0 as cleared_trigger during EXPLORE (never RENDEZVOUS)
                    if plan_mode == "EXPLORE":
                        target_frontiers = self._node_effective_frontiers(rid, cn, nodes)
                    geo_dist = float(
                        math.hypot(float(cn.centroid[0]) - pos_xy[0], float(cn.centroid[1]) - pos_xy[1])
                    )
                    if nodes:
                        curr_cid = min(
                            nodes.keys(),
                            key=lambda c: math.hypot(
                                float(nodes[c].centroid[0]) - pos_xy[0],
                                float(nodes[c].centroid[1]) - pos_xy[1],
                            ),
                        )
                        if curr_cid != tcid:
                            comm_dict = {
                                cid: {"centroid": (float(cnode.centroid[0]), float(cnode.centroid[1]))}
                                for cid, cnode in nodes.items()
                            }
                            cid_path = _astar_community_path(curr_cid, tcid, comm_dict, adj)
                            if len(cid_path) >= 2:
                                # Measure forward geodesic distance from own_pos directly to next hop
                                # (avoid backward detour to cid_path[0] centroid which makes progress < 0!)
                                d_sum = math.hypot(
                                    comm_dict[cid_path[1]]["centroid"][0] - pos_xy[0],
                                    comm_dict[cid_path[1]]["centroid"][1] - pos_xy[1],
                                )
                                for a, b in zip(cid_path[1:-1], cid_path[2:]):
                                    d_sum += math.hypot(
                                        comm_dict[b]["centroid"][0] - comm_dict[a]["centroid"][0],
                                        comm_dict[b]["centroid"][1] - comm_dict[a]["centroid"][1],
                                    )
                                geo_dist = float(d_sum)

            if nodes and hasattr(self.reflection_manager, "snapshot_pre_merge"):
                rm_snaps = (
                    getattr(self.reflection_manager._get_state(rid), "snapshots", {})
                    if hasattr(self.reflection_manager, "_get_state")
                    else {}
                )
                for tid in range(self.n_agent):
                    if tid != rid and int(tid) not in rm_snaps:
                        self.reflection_manager.snapshot_pre_merge(
                            robot_id=rid,
                            teammate_id=tid,
                            predicted_cleared_cids=pred_cleared,
                            communities=nodes,
                            step=self.step_count,
                        )
            if (
                in_flight
                or self.host_confirmed[rid]
                or self.recall_received[rid]
                or self.stand_down[rid]
                or plan_mode in ("RENDEZVOUS", "CLOSURE_RDV")
                or (plan is not None and str(getattr(plan, "reason_summary", "")) == "residual_vf_router")
            ):
                return False
            has_active_plan_or_sync = bool(
                self.last_replan_step[rid] >= 0
                or not hasattr(self.slow_planner, "submit_plan_request")
                or (
                    self.plan_adopted_step[rid] > 0
                    and plan is not None
                    and "bootstrap" not in str(getattr(plan, "reason_summary", ""))
                )
            )
            if not has_active_plan_or_sync:
                self._pending_blockage_discovered[rid] = False
                self._pending_rf_blackout_entry[rid] = False
                return False
            blockage_disc = bool(self._pending_blockage_discovered[rid])
            raw_rf_blackout = bool(self._pending_rf_blackout_entry[rid])
            rf_blackout = bool(
                raw_rf_blackout and (int(self.step_count) - self._last_rf_refl_step[rid]) >= 30
            )
            if rf_blackout:
                self._last_rf_refl_step[rid] = int(self.step_count)
            self._pending_blockage_discovered[rid] = False
            self._pending_rf_blackout_entry[rid] = False
            self._sync_valid_frontiers(rid)
            vf_cnt = int(len(self.valid_frontiers[rid]))
            local_frontiers_cleared = bool(vf_cnt == 0)
            if not local_frontiers_cleared:
                self._local_cleared_ea_fired[rid] = False
            elif self._local_cleared_ea_fired[rid]:
                return False
            has_unsynced_peers = bool(len(self._get_unsynced_peers(rid)) > 0)
            # In low-frontier sliver tail (0 < valid_frontiers <= 15), suppress 700px/10step
            # mi_stall interrupts for all robots (heavy uses residual_vf_router; light uses heartbeat).
            in_low_vf_tail = bool(0 < vf_cnt <= 15)
            rm_delta_free = (
                max(
                    delta_free,
                    float(getattr(self.reflection_manager, "window_size", 10))
                    * float(getattr(self.reflection_manager, "i_ref", 200.0)),
                )
                if in_low_vf_tail
                else delta_free
            )
            target_comm_obj = nodes.get(target_cid) if (target_cid is not None and isinstance(nodes, dict)) else None
            res = _call_with_supported_kwargs(
                self.reflection_manager.update_step,
                required_kwargs={
                    "step": self.step_count,
                    "delta_free": rm_delta_free,
                    "target_community_id": target_cid,
                    "target_frontier_count": target_frontiers,
                    "geo_dist_to_target": geo_dist,
                    "robot_id": rid,
                },
                optional_kwargs={
                    "target_community": target_comm_obj,
                    "blockage_discovered": blockage_disc,
                    "rf_blackout_entry": rf_blackout,
                    "local_frontiers_cleared": local_frontiers_cleared,
                    "has_unsynced_peers": has_unsynced_peers,
                },
            )
            triggered_ea = self._record_event_a_stall(rid, res, default_triggered=False)
            if local_frontiers_cleared and triggered_ea:
                self._local_cleared_ea_fired[rid] = True
            return triggered_ea

        if hasattr(self.reflection_manager, "check_event_a"):
            res = _call_with_supported_kwargs(
                self.reflection_manager.check_event_a,
                required_kwargs={
                    "robot_id": rid,
                    "step": self.step_count,
                    "community_graph": cg,
                    "current_plan": plan,
                    "own_pos": pos_xy,
                    "robot_belief": self.robot_beliefs[rid],
                },
                optional_kwargs={"in_flight": in_flight},
            )
            return self._record_event_a_stall(rid, res, default_triggered=bool(res))
        return False

    def _track_rf_blackout_state(self, robot_id: int, has_any_link_now: bool) -> bool:
        """Detect sustained RF blackout entry (>=3 offline steps after >=2 connected steps)."""
        rid = int(robot_id)
        if has_any_link_now:
            self._rf_connected_streak[rid] += 1
            self._rf_offline_streak[rid] = 0
            self._prev_any_comm_link[rid] = True
            return False
        self._rf_offline_streak[rid] += 1
        if (
            self._prev_any_comm_link[rid]
            and self._rf_connected_streak[rid] >= 2
            and self._rf_offline_streak[rid] == 3
        ):
            self._pending_rf_blackout_entry[rid] = True
            self._prev_any_comm_link[rid] = False
            self._rf_connected_streak[rid] = 0
            return True
        return False

    def _can_fire_event_b_stage3(self, robot_id: int) -> bool:
        """Allow Stage-3 Event-B processing/replan only after initial LLM submission."""
        rid = int(robot_id)
        return bool(
            self.last_replan_step[rid] >= 0
            or not hasattr(self.slow_planner, "submit_plan_request")
        )

    def _filter_meaningful_event_b_peers(
        self,
        robot_id: int,
        reconnected_peers: Sequence[int],
        pre_merge_last_hbw: Optional[np.ndarray],
        delta_m_row: Optional[np.ndarray],
    ) -> List[int]:
        """Exclude transient short packet-drop reconnects and respect per-pair Event B cooldown."""
        rid = int(robot_id)
        dm_thresh = max(250, int(0.0015 * float(self.map_area)))
        meaningful: List[int] = []
        for peer in reconnected_peers:
            pid = int(peer)
            if (int(self.step_count) - self._last_event_b_pair_step.get((rid, pid), -999)) < 20:
                continue
            dm = (
                int(delta_m_row[pid])
                if (delta_m_row is not None and 0 <= pid < len(delta_m_row))
                else 0
            )
            if dm >= dm_thresh:
                meaningful.append(pid)
                continue
            prev_hbw = (
                int(pre_merge_last_hbw[pid])
                if (pre_merge_last_hbw is not None and 0 <= pid < len(pre_merge_last_hbw))
                else -1
            )
            disc = int(self.step_count) - max(0, prev_hbw) if prev_hbw >= 0 else int(self.step_count)
            if prev_hbw < 0 or disc >= 5:
                meaningful.append(pid)
        return meaningful

    def _check_event_b_trigger(
        self,
        robot_id: int,
        reconnected_peers: Sequence[int],
    ) -> bool:
        if self.reflection_manager is None or not self.enable_reconnect_refl:
            return False
        rid = int(robot_id)
        if self._is_direct_reflection_manager():
            any_force = False
            tm = self.topo_managers[rid]
            for peer in reconnected_peers:
                tid = int(peer)
                last_hbw = int(self.last_highbw_sync_matrix[rid, tid]) if tid < self.n_agent else -1
                last_s = self._rm_last_sync_step.get((rid, tid), max(0, last_hbw))
                disc_steps = max(1, int(self.step_count) - last_s)
                self._rm_last_sync_step[(rid, tid)] = int(self.step_count)
                bias_out: Dict[int, float] = {}
                ev_b = _call_with_supported_kwargs(
                    self.reflection_manager.evaluate_event_b,
                    required_kwargs={
                        "robot_id": rid,
                        "teammate_id": tid,
                        "prev_belief": self.prev_belief_before_merge[rid],
                        "merged_belief": self.robot_beliefs[rid],
                        "post_merge_communities": tm.communities,
                        "disconnected_steps": disc_steps,
                        "topo_manager": tm,
                        "step": self.step_count,
                    },
                    optional_kwargs={"teammate_speed_bias_out": bias_out},
                )
                if bool(getattr(ev_b, "triggered", False)):
                    self._last_event_b_pair_step[(rid, tid)] = int(self.step_count)
                if bool(getattr(ev_b, "force_replan", getattr(ev_b, "triggered", False))):
                    any_force = True
            return any_force

        if hasattr(self.reflection_manager, "on_reconnect"):
            res = self.reflection_manager.on_reconnect(
                robot_id=rid,
                reconnected_peers=reconnected_peers,
                prev_belief=self.prev_belief_before_merge[rid],
                merged_belief=self.robot_beliefs[rid],
                topo_manager=self.topo_managers[rid],
                teammate_beliefs=self.teammate_intent_beliefs[rid],
                step=self.step_count,
            )
            return bool(getattr(res, "force_replan", getattr(res, "triggered", bool(res))))
        return False

    def _maybe_insert_lipschitz_portal(self, robot_id: int, pos_xy: Tuple[float, float]) -> bool:
        """Insert a belief-only Lipschitz bottleneck portal along macro_path if rho > 1.8."""
        plan = self.current_plans[robot_id]
        if (
            not self.enable_lipschitz_portal
            or self.reward_shaper is None
            or plan is None
            or not plan.macro_path
        ):
            return False
        gg = self.graph_generators[robot_id]
        triggered, rho, portal_pt, new_pg = self.reward_shaper.check_and_insert_lipschitz_portal(
            robot_pos=pos_xy,
            macro_path=plan.macro_path,
            robot_belief=self.robot_beliefs[robot_id],
            local_graph=gg.graph,
            node_coords=gg.node_coords,
            ground_truth=None,  # strictly decentralized belief-only portal check!
        )
        if triggered and portal_pt is not None:
            plan.macro_path = new_pg
            self.anchor_b_from_first[robot_id] = True
            self.events_log.append(
                {
                    "step": int(self.step_count),
                    "event": "lipschitz_portal",
                    "robot_id": int(robot_id),
                    "rho": round(float(rho), 3),
                    "portal": portal_pt,
                }
            )
            return True
        return False

    def _update_communities_and_slow_plans(self, apply_host_portal: bool = True) -> None:
        """Update per-robot TopoCommunityManager & poll/invoke slow planners."""
        slow_sig = inspect.signature(self.slow_planner.update) if hasattr(self.slow_planner, "update") else None
        slow_params = set(slow_sig.parameters.keys()) if slow_sig is not None else set()
        slow_accepts_kwargs = (
            any(p.kind == inspect.Parameter.VAR_KEYWORD for p in slow_sig.parameters.values())
            if slow_sig is not None
            else False
        )

        for i in range(self.n_agent):
            self._sync_valid_frontiers(i)
            gg = self.graph_generators[i]
            tm = self.topo_managers[i]
            pos_xy = (float(self.robot_positions[i][0]), float(self.robot_positions[i][1]))

            if self.recall_received[i]:
                self.stand_down[i] = True
                continue

            if self.host_confirmed[i]:
                need_topo_host = (
                    self.step_count == 0
                    or (self.step_count % self.topo_update_interval == 0)
                    or len(tm.communities) == 0
                    or self.last_reconnected_step[i] == self.step_count - 1
                )
                if need_topo_host:
                    self._update_topo_for_robot(i)
                unacked_peers = self._get_unacked_recall_peers(i)
                self._manage_host_recall_sweep(i, tm.community_graph, pos_xy, unacked_peers)
                if apply_host_portal and (not self.stand_down[i]):
                    self._maybe_insert_lipschitz_portal(i, pos_xy)
                continue

            plan = self.current_plans[i]
            target_cleared = False
            if (
                plan is not None
                and plan.mode == "EXPLORE"
                and plan.target_sequence
                and plan.target_sequence[0] in tm.communities
                and self._node_effective_frontiers(i, tm.communities[plan.target_sequence[0]], tm.communities) == 0
            ):
                is_async_planner = hasattr(self.slow_planner, "submit_plan_request")
                remaining_stops = [
                    cid for cid in plan.target_sequence[1:]
                    if cid in tm.communities and self._node_effective_frontiers(i, tm.communities[cid], tm.communities) > 0
                ]
                should_replan = True
                if is_async_planner and remaining_stops:
                    pos_cur = (float(self.robot_positions[i][0]), float(self.robot_positions[i][1]))
                    next_c = int(remaining_stops[0])
                    claimed_lower = {
                        int(tb["matched_cid"])
                        for tid, tb in self.teammate_intent_beliefs[i].items()
                        if self.enable_tom_packet
                        and int(tid) < i
                        and tb.get("matched_cid") is not None
                        and (self.step_count - int(tb.get("last_comm_step", -999))) <= 15
                    }
                    next_claimed = next_c in claimed_lower
                    c_next_xy = tm.communities[next_c].centroid
                    d_next = math.hypot(float(c_next_xy[0]) - pos_cur[0], float(c_next_xy[1]) - pos_cur[1])
                    unclaimed_dists = [
                        math.hypot(float(cn.centroid[0]) - pos_cur[0], float(cn.centroid[1]) - pos_cur[1])
                        for cid, cn in tm.communities.items()
                        if self._node_effective_frontiers(i, cn, tm.communities) > 0 and int(cid) not in claimed_lower
                    ]
                    d_min_unclaimed = min(unclaimed_dists) if unclaimed_dists else d_next
                    if (not next_claimed) and d_next <= max(200.0, 1.5 * d_min_unclaimed):
                        should_replan = False

                    plan.target_sequence = remaining_stops
                    cg_cur = tm.community_graph
                    if getattr(cg_cur, "nodes", None):
                        c_now = min(
                            cg_cur.nodes.keys(),
                            key=lambda c: math.hypot(
                                cg_cur.nodes[c].centroid[0] - pos_cur[0],
                                cg_cur.nodes[c].centroid[1] - pos_cur[1],
                            ),
                        )
                        comm_d = {
                            cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
                            for cid, cn in cg_cur.nodes.items()
                        }
                        new_mp: List[Tuple[float, float]] = []
                        prev_c = c_now
                        for dst_c in remaining_stops:
                            if dst_c in comm_d:
                                for hc in _astar_community_path(prev_c, dst_c, comm_d, cg_cur.adj):
                                    pt = comm_d[hc]["centroid"]
                                    if not new_mp or math.hypot(pt[0] - new_mp[-1][0], pt[1] - new_mp[-1][1]) > 1e-3:
                                        new_mp.append(pt)
                                prev_c = dst_c
                        if new_mp:
                            plan.macro_path = new_mp
                if should_replan:
                    target_cleared = True

            need_topo = (
                self.step_count == 0
                or (self.step_count % self.topo_update_interval == 0)
                or len(tm.communities) == 0
                or self.last_reconnected_step[i] == self.step_count - 1
                or target_cleared
                or self._pending_blockage_discovered[i]
                or (
                    len(self.valid_frontiers[i]) == 0
                    and any(
                        int(getattr(cn, "valid_frontier_count", 0) or 0) > 0
                        for cn in tm.communities.values()
                    )
                )
            )
            if need_topo:
                self._update_topo_for_robot(i)
                if self.reflection_manager is None:
                    self._pending_blockage_discovered[i] = False

            cg = tm.community_graph

            # Enforce ideal-comm RDV exit or max 15-step normal RENDEZVOUS duration (CLOSURE_RDV continues across peers)
            if plan is not None and plan.mode in ("RENDEZVOUS", "CLOSURE_RDV"):
                entered = self.rdv_entered_step[i] if self.rdv_entered_step[i] >= 0 else plan.created_step
                if self._is_ideal_comm():
                    self._exit_rdv_to_explore(i, reason="ideal_comm", immediate_replan=False)
                    plan = self.current_plans[i]
                elif plan.mode == "RENDEZVOUS" and (self.step_count - entered) >= 15:
                    unsynced_peers = self._get_unsynced_peers(i)
                    self._notify_missed_rdv_event_b(
                        i,
                        peer_id=unsynced_peers[0] if unsynced_peers else None,
                        expected_steps=15,
                        actual_steps=int(self.step_count - entered),
                    )
                    self._exit_rdv_to_explore(i, reason="max_rdv_steps", immediate_replan=False)
                    plan = self.current_plans[i]

            unsynced_peers = self._get_unsynced_peers(i)
            closure_needed = bool(
                len(self.valid_frontiers[i]) == 0
                and len(unsynced_peers) > 0
                and not self._is_ideal_comm()
                and self.enable_slow_rdv
            )
            if (not closure_needed) or (plan is not None and plan.mode == "CLOSURE_RDV"):
                self._last_fast_closure_step[i] = -1

            # Async LLM slow planner path (R3/R4) vs synchronous MockSlowPlanner/HeuristicSlowPlanner
            if hasattr(self.slow_planner, "poll_completed_plan") and hasattr(
                self.slow_planner, "submit_plan_request"
            ):
                self._poll_async_plan(i, cg, pos_xy)
                in_flight_i = self._planner_is_in_flight(i)
                periodic_only = bool(
                    self.reflection_manager is not None
                    and getattr(self.reflection_manager, "is_periodic_only", False)
                )

                # Repair cleared/exhausted EXPLORE head targets with open local fallback BEFORE Event-A runs
                # (only when an open valid-frontier community exists and target actually changes; keep periodic_only clean).
                cg_nodes_pre = getattr(cg, "nodes", {}) or {}
                has_open_vfr_pre = bool(
                    cg_nodes_pre
                    and any(int(getattr(cn, "valid_frontier_count", 0) or 0) > 0 for cn in cg_nodes_pre.values())
                )
                pre_plan_i = self.current_plans[i]
                pre_exhausted_explore = bool(
                    (not periodic_only)
                    and has_open_vfr_pre
                    and pre_plan_i is not None
                    and pre_plan_i.mode == "EXPLORE"
                    and str(getattr(pre_plan_i, "reason_summary", "")) != "residual_vf_router"
                    and cg_nodes_pre
                    and len(self.valid_frontiers[i]) > 0
                    and (
                        not pre_plan_i.target_sequence
                        or int(pre_plan_i.target_sequence[0]) not in cg_nodes_pre
                        or self._node_effective_frontiers(i, cg_nodes_pre[int(pre_plan_i.target_sequence[0])], cg_nodes_pre) == 0
                    )
                )
                if pre_exhausted_explore and pre_plan_i is not None:
                    old_seq_pre = [int(c) for c in (pre_plan_i.target_sequence or [])]
                    open_rem_pre = [
                        int(c) for c in pre_plan_i.target_sequence
                        if int(c) in cg_nodes_pre and self._node_effective_frontiers(i, cg_nodes_pre[int(c)], cg_nodes_pre) > 0
                    ]
                    if open_rem_pre and not target_cleared:
                        fb_seq_pre = open_rem_pre
                        c_now_pre = min(
                            cg_nodes_pre.keys(),
                            key=lambda c: math.hypot(
                                float(cg_nodes_pre[c].centroid[0]) - pos_xy[0],
                                float(cg_nodes_pre[c].centroid[1]) - pos_xy[1],
                            ),
                        )
                        comm_dpre = {
                            cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
                            for cid, cn in cg_nodes_pre.items()
                        }
                        fb_mp_pre: List[Tuple[float, float]] = []
                        prev_cpre = c_now_pre
                        for dst_cpre in open_rem_pre:
                            for hcpre in _astar_community_path(prev_cpre, dst_cpre, comm_dpre, cg.adj):
                                ptpre = comm_dpre[hcpre]["centroid"]
                                if not fb_mp_pre or math.hypot(ptpre[0] - fb_mp_pre[-1][0], ptpre[1] - fb_mp_pre[-1][1]) > 1e-3:
                                    fb_mp_pre.append(ptpre)
                            prev_cpre = dst_cpre
                    else:
                        fb_seq_pre, fb_mp_pre = self._pick_explore_fallback(i, cg, pos_xy)
                    if fb_seq_pre and any(
                        int(c) in cg_nodes_pre
                        and self._node_effective_frontiers(i, cg_nodes_pre[int(c)], cg_nodes_pre) > 0
                        for c in fb_seq_pre
                    ):
                        head_diff_pre = (not old_seq_pre) or (int(fb_seq_pre[0]) != int(old_seq_pre[0]))
                        pre_plan_i.target_sequence = fb_seq_pre
                        if head_diff_pre and fb_mp_pre:
                            fwd_mp_pre = [pt for pt in fb_mp_pre if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) > 15.0]
                            pre_plan_i.macro_path = fwd_mp_pre if fwd_mp_pre else fb_mp_pre
                            self.anchor_b_from_first[i] = bool(fwd_mp_pre)
                        target_cleared = False

                event_a_trigger = (
                    False
                    if periodic_only
                    else self._check_event_a_trigger(i, cg, pos_xy, in_flight=in_flight_i)
                )

                init_phase = 5 + 2 * i
                has_submitted_llm = self.last_replan_step[i] >= 0

                need_bootstrap = (
                    self.current_plans[i] is None
                    or (
                        not has_submitted_llm
                        and not self._planner_is_in_flight(i)
                        and (
                            target_cleared
                            or (
                                self.step_count == 5
                                and getattr(cg, "nodes", None)
                                and len(cg.nodes) >= 2
                            )
                        )
                    )
                )
                if need_bootstrap:
                    b_plan = self._build_bootstrap_plan(i, cg, pos_xy)
                    self.adopt_plan(i, b_plan, step=self.step_count)

                event_a_enabled = bool(
                    self.reflection_manager is None
                    or getattr(self.reflection_manager, "enabled_event_a", True)
                )
                plan_exhausted = bool(
                    len(self.valid_frontiers[i]) > 0
                    and (
                        self.current_plans[i] is None
                        or not self.current_plans[i].target_sequence
                        or (
                            self.current_plans[i].mode == "EXPLORE"
                            and all(
                                (int(c) not in getattr(cg, "nodes", {}))
                                or self._node_effective_frontiers(i, cg.nodes[int(c)], cg.nodes) == 0
                                for c in self.current_plans[i].target_sequence
                            )
                        )
                    )
                )
                if periodic_only:
                    if not has_submitted_llm:
                        should_submit = self.step_count >= init_phase
                    else:
                        periodic_due = (
                            self.current_plans[i] is None
                            or (self.step_count - self.last_replan_step[i]) >= int(self.fs_config.llm.plan_interval_max)
                        )
                        should_submit = periodic_due
                else:
                    if not has_submitted_llm:
                        should_submit = self.step_count >= init_phase
                    else:
                        interval_max = max(1, int(self.fs_config.llm.plan_interval_max))
                        interval_min = max(1, min(int(self.fs_config.llm.plan_interval_min), interval_max))
                        adopt_grace = max(8, interval_min // 2)
                        min_gap_ok = (
                            (self.step_count - self.last_replan_step[i]) >= interval_min
                            and (
                                self.plan_adopted_step[i] <= 0
                                or (self.step_count - self.plan_adopted_step[i]) >= adopt_grace
                            )
                        )
                        if event_a_trigger and event_a_enabled:
                            ev_reason = self._last_event_a_reason[i]
                            if ev_reason != "rf_blackout_entry" or (plan_exhausted and not is_residual_plan):
                                self._pending_event_a_replan[i] = True
                        periodic_due = (
                            self.current_plans[i] is None
                            or (self.step_count - self.last_replan_step[i]) >= (interval_max + (i % 3) * 2)
                        )
                        fast_closure_due = bool(
                            closure_needed
                            and self._last_fast_closure_step[i] < 0
                            and (self.current_plans[i] is None or self.current_plans[i].mode == "EXPLORE")
                            and (self.step_count - self.last_replan_step[i]) >= 4
                        )
                        is_residual_plan = bool(
                            self.current_plans[i] is not None
                            and str(getattr(self.current_plans[i], "reason_summary", "")) == "residual_vf_router"
                        )
                        if event_a_enabled:
                            should_submit = (
                                periodic_due
                                or fast_closure_due
                                or (plan_exhausted and (not is_residual_plan) and min_gap_ok)
                                or (min_gap_ok and self._pending_event_a_replan[i])
                            )
                        else:
                            should_submit = periodic_due or fast_closure_due
                # Keep EXPLORE configs locally guided without snapping backward or clobbering existing plans when all valid_frontier_count==0
                cg_nodes_fb = getattr(cg, "nodes", {}) or {}
                has_open_vfr_fb = bool(
                    cg_nodes_fb
                    and any(int(getattr(cn, "valid_frontier_count", 0) or 0) > 0 for cn in cg_nodes_fb.values())
                )
                if (
                    (not should_submit)
                    and (not in_flight_i)
                    and plan_exhausted
                    and self.current_plans[i] is not None
                    and self.current_plans[i].mode == "EXPLORE"
                    and str(getattr(self.current_plans[i], "reason_summary", "")) != "residual_vf_router"
                    and cg_nodes_fb
                    and len(self.valid_frontiers[i]) > 0
                    and (has_open_vfr_fb or not self.current_plans[i].target_sequence)
                ):
                    old_seq_fb = [int(c) for c in (self.current_plans[i].target_sequence or [])]
                    fb_seq, fb_mp = self._pick_explore_fallback(i, cg, pos_xy)
                    if fb_seq and ((not old_seq_fb) or int(fb_seq[0]) != int(old_seq_fb[0])):
                        self.current_plans[i].target_sequence = fb_seq
                        fwd_mp_fb = [pt for pt in fb_mp if math.hypot(pt[0] - pos_xy[0], pt[1] - pos_xy[1]) > 15.0]
                        self.current_plans[i].macro_path = fwd_mp_fb if fwd_mp_fb else fb_mp
                        self.anchor_b_from_first[i] = bool(fwd_mp_fb)
                if should_submit and not self._planner_is_in_flight(i):
                    memories = self._get_reflection_memories(i)
                    req_id_sub = self._submit_async_plan_request(
                        robot_id=i,
                        cg=cg,
                        pos_xy=pos_xy,
                        memories=memories,
                        force=False,
                    )
                    if req_id_sub >= 0 and (not periodic_only) and closure_needed and self._last_fast_closure_step[i] < 0:
                        self._last_fast_closure_step[i] = int(self.step_count)
            else:
                raw_inputs = self._build_slow_planner_inputs(
                    i, cg, pos_xy, unsynced_peers=unsynced_peers, closure_needed=closure_needed
                )
                required_keys = {"robot_id", "community_graph", "own_pos", "step", "teammate_beliefs"}
                call_kwargs = {
                    ek: ev
                    for ek, ev in raw_inputs.items()
                    if ek in required_keys or slow_accepts_kwargs or ek in slow_params
                }
                if not (
                    plan is not None
                    and plan.mode == "CLOSURE_RDV"
                    and len(self.valid_frontiers[i]) == 0
                    and len(unsynced_peers) > 0
                ):
                    new_plan = self.slow_planner.update(**call_kwargs)
                    if self.current_plans[i] is None or (
                        new_plan.created_step == self.step_count
                        and new_plan is not self.current_plans[i]
                    ):
                        self.adopt_plan(i, new_plan, step=self.step_count)

            # Route stalled heavy explorers explicitly toward remaining valid frontiers (Direction B + on-demand C)
            if self.enable_residual_router:
                self._update_residual_frontier_router(i, cg, pos_xy)
                cg = tm.community_graph

            # Lipschitz Geodesic Portal Check (rho > 1.8)
            self._maybe_insert_lipschitz_portal(i, pos_xy)

    def _update_residual_frontier_router(
        self,
        robot_id: int,
        cg: Any,
        pos_xy: Tuple[float, float],
    ) -> Any:
        """Route stalled heavy explorers to Zero-GT valid frontier viewpoints before closure."""
        r = int(robot_id)
        if self.role_specs[r].clearance != "heavy":
            return cg
        if self.host_confirmed[r] or self.recall_received[r] or self.stand_down[r]:
            self._residual_active_target_xy[r] = None
            return cg

        self._sync_valid_frontiers(r)
        vf = self.valid_frontiers[r]
        if vf is None or len(vf) == 0:
            self._residual_active_target_xy[r] = None
            return cg

        plan = self.current_plans[r]
        if plan is not None and str(plan.mode).upper() in ("RENDEZVOUS", "CLOSURE_RDV"):
            self._residual_active_target_xy[r] = None
            return cg

        s = int(self.step_count)
        if self._residual_active_target_xy[r] is not None:
            tx, ty = self._residual_active_target_xy[r]
            arrived = math.hypot(pos_xy[0] - tx, pos_xy[1] - ty) <= 22.0
            expired = (s - self._residual_target_set_step[r]) >= 24
            if arrived or expired:
                vp_k = (int(round(tx / 4.0)), int(round(ty / 4.0)))
                self._residual_visited_vp_memory[r][vp_k] = (
                    self._residual_visited_vp_memory[r].get(vp_k, 0) + 1
                )
                self._residual_active_target_xy[r] = None

        cg_nodes = getattr(cg, "nodes", None) or {}
        all_comm_eff0 = bool(
            cg_nodes and all(self._node_effective_frontiers(r, cn, cg_nodes) == 0 for cn in cg_nodes.values())
        )
        stalled = bool((s >= 18 and self._residual_zero_gain_streak[r] >= 12) or all_comm_eff0)
        if self._residual_active_target_xy[r] is None and stalled:
            cand = select_residual_frontier_target(
                env=self,
                robot_id=r,
                allow_belief_free_fallback=self.enable_residual_belief_viewpoint,
                visited_vp_memory=self._residual_visited_vp_memory[r],
                max_graph_retries=1,
            )
            if cand.get("has_candidate") and cand.get("path"):
                self._residual_active_target_xy[r] = tuple(cand["target_xy"])
                self._residual_active_path[r] = [tuple(p) for p in cand["path"]]
                self._residual_target_set_step[r] = s
                if (
                    cand.get("source") == "belief_free_viewpoint"
                    and self.enable_residual_belief_viewpoint
                ):
                    if inject_belief_viewpoint_node(self, r, cand["target_xy"]):
                        self._update_topo_for_robot(r)
                        cg = self.topo_managers[r].community_graph
                        cg_nodes = getattr(cg, "nodes", None) or {}

        if self._residual_active_target_xy[r] is not None and self._residual_active_path[r]:
            tx, ty = self._residual_active_target_xy[r]
            raw_path = self._residual_active_path[r]
            first_fwd = len(raw_path) - 1
            for idx_p, pt_p in enumerate(raw_path):
                if math.hypot(pt_p[0] - pos_xy[0], pt_p[1] - pos_xy[1]) > 14.0:
                    first_fwd = idx_p
                    break
            mp = list(raw_path[first_fwd:])
            if not mp or math.hypot(mp[-1][0] - tx, mp[-1][1] - ty) > 4.0:
                mp.append((tx, ty))
            tcid = (
                int(
                    min(
                        cg_nodes.keys(),
                        key=lambda c: math.hypot(
                            float(cg_nodes[c].centroid[0]) - tx,
                            float(cg_nodes[c].centroid[1]) - ty,
                        ),
                    )
                )
                if cg_nodes
                else 0
            )
            self.current_plans[r] = SlowPlan(
                mode="EXPLORE",
                target_sequence=[tcid] if cg_nodes else [],
                rendezvous_hub=None,
                predicted_teammate_cleared=[],
                switch_to_rdv_after_first_comm=False,
                reason_summary="residual_vf_router",
                macro_path=mp,
                created_step=s,
                fast_behavior="THOROUGH_CLOSURE",
            )
            self.fast_behaviors[r] = "THOROUGH_CLOSURE"
            self.i_rdv[r] = 0.0
            self.anchor_b_from_first[r] = True
        return cg

    # ------------------------------------------------------------------
    # Observation Building & Two-Stage CommChannel Interaction
    # ------------------------------------------------------------------

    def _build_surplus_targets(self, robot_id: int) -> Tuple[List[Dict[str, Any]], Optional[Tuple[float, float]]]:
        """Build decentralized surplus utility targets & rendezvous target for robot_id."""
        surplus_targets: List[Dict[str, Any]] = []
        plan = self.current_plans[robot_id]
        tm_comm = self.topo_managers[robot_id].communities
        in_rdv = plan is not None and str(plan.mode).upper() in ("RENDEZVOUS", "CLOSURE_RDV")

        rdv_pos: Optional[Tuple[float, float]] = None
        if in_rdv and plan.rendezvous_hub is not None:
            if plan.rendezvous_hub in tm_comm:
                c = tm_comm[plan.rendezvous_hub].centroid
                rdv_pos = (float(c[0]), float(c[1]))

        delta_m_min = self.map_area * DELTA_M_MIN_RATIO
        if (
            self.host_confirmed[robot_id]
            and plan is not None
            and str(plan.mode).upper() == "CLOSURE_RDV"
            and plan.macro_path
        ):
            goal_xy = (float(plan.macro_path[-1][0]), float(plan.macro_path[-1][1]))
            act_pid = self._recall_sweep_target_pid[robot_id]
            if act_pid is not None and not self.peer_recall_confirmed[robot_id][int(act_pid)]:
                rep_pid = int(act_pid)
            else:
                unacked = self._get_unacked_recall_peers(robot_id)
                rep_pid = int(unacked[0]) if unacked else -1
            if rep_pid >= 0:
                return [
                    {
                        "robot_id": rep_pid,
                        "target_pos": goal_xy,
                        "delta_m": float(max(float(self.unsynced_cells[robot_id]), float(delta_m_min))),
                        "unsynced_gain_lvl": 1,
                    }
                ], goal_xy
            return [], rdv_pos

        for k in range(self.n_agent):
            if k == robot_id:
                continue
            if self.host_confirmed[robot_id] and self.peer_recall_confirmed[robot_id][k]:
                continue
            known_pos = self.teammate_known_positions[robot_id][k]
            tb = self.teammate_intent_beliefs[robot_id].get(k, {})
            t_pos = None
            if known_pos is not None:
                t_pos = (float(known_pos[0]), float(known_pos[1]))
            elif tb.get("target_coord") is not None:
                tc = tb["target_coord"]
                t_pos = (float(tc[0]), float(tc[1]))
            elif tb.get("wx") is not None and tb.get("wy") is not None:
                t_pos = (float(tb["wx"]), float(tb["wy"]))

            gain_lvl = int(tb.get("unsynced_gain_lvl", 0))
            dm = float(self.unsynced_cells[robot_id]) if self.unsynced_cells[robot_id] >= delta_m_min else 0.0
            peer_needs_closure = bool(
                plan is not None
                and plan.mode == "CLOSURE_RDV"
                and (
                    self.pair_unsynced[robot_id][k]
                    or (self.host_confirmed[robot_id] and not self.peer_recall_confirmed[robot_id][k])
                )
            )
            if t_pos is not None and (dm >= delta_m_min or gain_lvl >= 1 or peer_needs_closure):
                dm_eff = max(dm, float(delta_m_min)) if peer_needs_closure else dm
                surplus_targets.append(
                    {"robot_id": k, "target_pos": t_pos, "delta_m": dm_eff, "unsynced_gain_lvl": max(gain_lvl, 1 if peer_needs_closure else 0)}
                )
                if rdv_pos is None and in_rdv:
                    rdv_pos = t_pos

        return surplus_targets, rdv_pos

    def _assemble_single_obs(self, robot_id: int) -> Dict[str, Any]:
        """Build local 11-dim graph features & observation tensors for robot_id."""
        gg = self.graph_generators[robot_id]
        plan = self.current_plans[robot_id]
        mode = str(plan.mode).upper() if (plan is not None and self.enable_slow_rdv) else "EXPLORE"
        macro_path = plan.macro_path if plan is not None else None

        issued_step = (
            int(getattr(plan, "guidance_issued_step", self.plan_adopted_step[robot_id]))
            if plan is not None
            else self.plan_adopted_step[robot_id]
        )
        if issued_step < 0:
            issued_step = self.plan_adopted_step[robot_id]
        stale_steps = max(0, int(self.step_count) - int(issued_step))
        raw_conf = float(self.guidance_confidences[robot_id])
        eff_conf = float(np.clip(raw_conf * math.exp(-0.015 * float(stale_steps)), 0.2, 1.0))

        narrowband_anchors = [
            tb["target_coord"]
            for tb in self.teammate_intent_beliefs[robot_id].values()
            if tb.get("target_coord") is not None
        ]
        surplus_targets, rdv_pos = self._build_surplus_targets(robot_id)

        node_feats = gg.build_node_features(
            own_pos=self.robot_positions[robot_id],
            robot_belief=self.robot_beliefs[robot_id],
            macro_path=macro_path,
            known_teammate_positions=self.teammate_known_positions[robot_id],
            narrowband_anchors=narrowband_anchors,
            surplus_targets=surplus_targets,
            mode=mode,
            rendezvous_target=rdv_pos,
            anchor_b_from_first=self.anchor_b_from_first[robot_id],
            guidance_confidence=eff_conf,
            fast_behavior=self.fast_behaviors[robot_id],
            local_room_grid=self.known_room_grids[robot_id],
            local_shield_grid=self.known_shield_grids[robot_id],
            local_hazard_grid=self.known_hazard_grids[robot_id],
            zone_priority_cids=self.zone_priority_cids[robot_id],
            robot_clearance=self.role_specs[robot_id].clearance,
            community_graph=self.topo_managers[robot_id].community_graph,
            topo_manager=self.topo_managers[robot_id],
            priority_room_types=self.priority_room_types,
            node_input_dim=self.fs_config.node_input_dim,
        )
        self.anchor_b_from_first[robot_id] = False
        obs = gg.build_graph_observation_tensors(
            self.robot_positions[robot_id],
            node_feats,
            robot_clearance=self.role_specs[robot_id].clearance,
            local_hazard_grid=self.known_hazard_grids[robot_id],
            robot_belief=self.robot_beliefs[robot_id],
        )
        obs["node_features_raw"] = node_feats
        obs["mode"] = mode
        obs["i_rdv"] = float(self.i_rdv[robot_id])
        obs["guidance_confidence_decayed"] = float(eff_conf)
        obs["f_co_neighbors"] = np.zeros((MAX_TEAMMATES, CO_FEATURE_DIM), dtype=np.float32)
        obs["coop_padding_mask"] = np.ones((1, MAX_TEAMMATES), dtype=np.float32)
        return obs

    def _quantize_unsynced_gain_lvl(self, robot_id: int) -> int:
        """Quantize unsynced cells using the 32-bit intent packet scale."""
        max_unsynced_gain = max(4.0 * self.map_area * DELTA_M_MIN_RATIO, 0.02 * self.map_area)
        return quantize_gain_lvl(self.unsynced_cells[robot_id], 4.0 * max_unsynced_gain)

    def _compute_local_anomaly_flag(self, robot_id: int) -> int:
        """Infer compact 3-bit semantic anomaly flag strictly from robot_id's local state."""
        if self.host_confirmed[robot_id]:
            return ANOMALY_MISSION_COMPLETE_RECALL
        if self.recall_received[robot_id]:
            return ANOMALY_RECALL_ACK
        if (self.step_count - self._recent_blockage_step[robot_id]) <= 3:
            return ANOMALY_BLOCKED_HEAVY
        self._sync_valid_frontiers(robot_id)
        if len(self.valid_frontiers[robot_id]) == 0 and len(self._get_unsynced_peers(robot_id)) > 0:
            return ANOMALY_FRONTIERS_CLEARED
        if len(self.frontiers[robot_id]) >= 12 and self.last_highbw_sync_step[robot_id] < max(0, self.step_count - 30):
            return ANOMALY_DEEP_WING
        px = int(np.clip(int(self.robot_positions[robot_id][0]), 0, self.map_w - 1))
        py = int(np.clip(int(self.robot_positions[robot_id][1]), 0, self.map_h - 1))
        if self._pending_rf_blackout_entry[robot_id] or float(self.known_shield_grids[robot_id][py, px]) >= 0.4:
            return ANOMALY_HEAVY_RF_SHIELD
        if (self.step_count - self._recent_stall_step[robot_id]) <= 3:
            return ANOMALY_STALL_NEED_ASSIST
        return ANOMALY_NONE

    @staticmethod
    def _encode_policy_obs(
        policy_net: Any,
        ob: Dict[str, Any],
        device: Union[str, torch.device],
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], np.ndarray]:
        """Run AttentionPolicyNet graph/coop encoders once for a single observation."""
        n_loc = int(ob["n_nodes"])
        node_in = torch.from_numpy(ob["node_inputs"][:n_loc]).unsqueeze(0).to(device)
        cur_idx = torch.from_numpy(ob["current_index"]).unsqueeze(0).to(device)
        node_pad = torch.from_numpy(ob["node_padding_mask"][:, :n_loc]).unsqueeze(0).to(device)
        e_mask = torch.from_numpy(ob["edge_mask"][:n_loc, :n_loc]).unsqueeze(0).to(device)
        with torch.no_grad():
            enh, state_feat = policy_net.encode_graph_and_state(
                node_inputs=node_in,
                current_index=cur_idx,
                node_padding_mask=node_pad,
                edge_mask=e_mask,
            )
            f_co = policy_net.encode_coop_feature(state_feat).squeeze(0).cpu().numpy()
        return (enh, state_feat), f_co.astype(np.float32)

    def prepare_step_observations(
        self,
        policy_net: Optional[Any] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> List[Dict[str, Any]]:
        """Execute slow-loop updates, graph encoding, CommChannel sync, & RDV transitions."""
        # Defer host Lipschitz portal insertion until after Stage 3 sweep refresh so
        # Stage 3 packet updates cannot overwrite an earlier portal in the same step.
        self._update_communities_and_slow_plans(apply_host_portal=False)

        base_obs = [self._assemble_single_obs(i) for i in range(self.n_agent)]

        # Stage 1: Encode F^co_i for each robot independently (sliced to n_nodes for fast CPU inference)
        f_co_vectors: List[np.ndarray] = []
        cached_enc: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []

        for i in range(self.n_agent):
            if policy_net is not None:
                enc_i, f_co = self._encode_policy_obs(policy_net, base_obs[i], device)
                f_co_vectors.append(f_co)
                cached_enc.append(enc_i)
            else:
                f_co_vectors.append(np.zeros(CO_FEATURE_DIM, dtype=np.float32))
                cached_enc.append(None)

        # Stage 2: Build 32-bit/24-bit zero-GT strategic intent packets & run CommChannel
        pkts: List[bytes] = []
        gg_nodes_list: List[List[Tuple[int, int]]] = []
        for i in range(self.n_agent):
            plan = self.current_plans[i]
            tm = self.topo_managers[i]
            tx, ty = float(self.robot_positions[i][0]), float(self.robot_positions[i][1])
            if self.host_confirmed[i] or self.recall_received[i]:
                tx, ty = float(self.robot_positions[i][0]), float(self.robot_positions[i][1])
            elif plan is not None and plan.mode in ("RENDEZVOUS", "CLOSURE_RDV") and plan.rendezvous_hub in tm.communities:
                cxy = tm.communities[plan.rendezvous_hub].centroid
                tx, ty = float(cxy[0]), float(cxy[1])
            elif plan is not None and plan.target_sequence:
                tcid = plan.target_sequence[0]
                if tcid in tm.communities:
                    cxy = tm.communities[tcid].centroid
                    tx, ty = float(cxy[0]), float(cxy[1])
            elif plan is not None and plan.macro_path:
                tx, ty = float(plan.macro_path[0][0]), float(plan.macro_path[0][1])

            qx, qy = quantize_xy(tx, ty, self.map_w, self.map_h)
            gain_lvl = self._quantize_unsynced_gain_lvl(i)
            path_len = (
                sum(
                    math.hypot(plan.macro_path[m + 1][0] - plan.macro_path[m][0], plan.macro_path[m + 1][1] - plan.macro_path[m][1])
                    for m in range(len(plan.macro_path) - 1)
                )
                if (plan is not None and len(plan.macro_path) >= 2)
                else math.hypot(tx - self.robot_positions[i][0], ty - self.robot_positions[i][1])
            )
            plan_mode_u = str(plan.mode).upper() if plan is not None else "EXPLORE"
            if plan_mode_u == "CLOSURE_RDV":
                mode_bit = MODE_CLOSURE_RDV
            elif plan_mode_u == "RENDEZVOUS":
                mode_bit = MODE_RENDEZVOUS
            else:
                mode_bit = MODE_EXPLORE

            if self.packet_bits == 24:
                eta_b = quantize_eta(path_len / 16.0)
                pkts.append(encode_packet(i, mode_bit, qx, qy, gain_lvl, eta_b))
            else:
                eta_3b = quantize_eta_or_stall(path_len / 16.0)
                known_free_cnt = int(np.count_nonzero(self.robot_beliefs[i] == 255))
                known_free_lvl = quantize_known_free(known_free_cnt, self.map_area)
                anomaly_flag = self._compute_local_anomaly_flag(i)
                pkts.append(
                    encode_semantic_packet(
                        robot_id=i,
                        mode=mode_bit,
                        qx=qx,
                        qy=qy,
                        unsynced_gain_lvl=gain_lvl,
                        eta_or_stall=eta_3b,
                        anomaly_flag=anomaly_flag,
                        known_free_lvl=known_free_lvl,
                    )
                )
            gg_nodes_list.append(
                [(int(p[0]), int(p[1])) for p in self.graph_generators[i].global_graph_nodes]
            )

        comm_res = self.comm_channel.step_communicate(
            step=self.step_count,
            positions=self.robot_positions,
            beliefs=self.robot_beliefs,
            global_graph_nodes=gg_nodes_list,
            intent_packets=pkts,
            f_co_vectors=f_co_vectors,
            multi_hop_merge=True,
            rf_attenuation_grid=self._rf_attenuation_grid,
            robot_roles=self.team_roles,
            agent_clearance_rf_px=self._robot_rf_bonus_px,
            surprise_gate=self.enable_surprise_comm,
            wall_mask=(self.ground_truth == 1) if self.building is not None else None,
        )
        self.last_comm_result = comm_res

        # Stage 3: Process merges, semantic layer union, Event B, packet decode, & RDV continuity
        hbw_comps = CommChannel._connected_components_from_high_bw(comm_res.link_states)
        comp_by_robot: Dict[int, List[int]] = {}
        for comp in hbw_comps:
            for r_idx in comp:
                comp_by_robot[r_idx] = comp

        pre_stage3_gg_nodes: List[List[Tuple[int, int]]] = [
            [(int(p[0]), int(p[1])) for p in self.graph_generators[r].global_graph_nodes]
            for r in range(self.n_agent)
        ]
        pre_room_grids = [g.copy() for g in self.known_room_grids]
        pre_shield_grids = [g.copy() for g in self.known_shield_grids]
        pre_hazard_grids = [g.copy() for g in self.known_hazard_grids]

        for i in range(self.n_agent):
            self.prev_belief_before_merge[i] = self.robot_beliefs[i].copy()
            merged_b = comm_res.merged_beliefs[i]
            delta_sum = int(comm_res.delta_m_matrix[i].sum())
            self.last_delta_m_synced[i] = delta_sum

            comp_i = comp_by_robot.get(i, [i])
            if delta_sum > 0:
                for k_out in range(self.n_agent):
                    if k_out != i and k_out not in comp_i:
                        self.pair_unsynced[i][k_out] = True

            synced_new_peer = any(
                k_in != i
                and (self.pair_unsynced[i][k_in] or int(self.last_highbw_sync_matrix[i, k_in]) < 0)
                for k_in in comp_i
            )
            pre_merge_last_hbw_row = self.last_highbw_sync_matrix[i].copy()
            any_semantic_merged = False
            if len(comp_i) > 1:
                self.last_highbw_sync_step[i] = int(self.step_count)
                for k_in in comp_i:
                    if k_in != i:
                        self.last_highbw_sync_matrix[i, k_in] = int(self.step_count)
                        self.pair_unsynced[i][k_in] = False
                        self.known_room_grids[i] = np.where(
                            self.known_room_grids[i] == 0, pre_room_grids[k_in], self.known_room_grids[i]
                        )
                        self.known_shield_grids[i] = np.maximum(
                            self.known_shield_grids[i], pre_shield_grids[k_in]
                        )
                        self.known_hazard_grids[i] = np.maximum(
                            self.known_hazard_grids[i], pre_hazard_grids[k_in]
                        )
                any_semantic_merged = bool(
                    not np.array_equal(self.known_room_grids[i], pre_room_grids[i])
                    or not np.array_equal(self.known_shield_grids[i], pre_shield_grids[i])
                    or not np.array_equal(self.known_hazard_grids[i], pre_hazard_grids[i])
                )

            for k in range(self.n_agent):
                if k == i:
                    continue
                if comm_res.link_states[i][k] == "HIGH_BW":
                    self.teammate_known_positions[i][k] = self.robot_positions[k].copy()
                else:
                    self.teammate_known_positions[i][k] = None
                if k in comp_i:
                    for gn in pre_stage3_gg_nodes[k]:
                        self.synced_route_nodes[i].append(gn)

            has_any_link_now = any(
                comm_res.link_states[i][k] in ("HIGH_BW", "NARROWBAND")
                for k in range(self.n_agent)
                if k != i
            )
            self._track_rf_blackout_state(i, has_any_link_now)

            if delta_sum > 0:
                self.robot_beliefs[i] = merged_b.copy()
                self.frontiers[i] = _find_frontiers_downsampled(self.robot_beliefs[i])
                self._sync_valid_frontiers(i, force=True)
                self.last_global_sync_beliefs[i] = merged_b.copy()
                self.unsynced_cells[i] = 0

            # Decode received 32-bit/24-bit packets
            comm_rx_any = False
            for k, pkt_dict in comm_res.received_packets[i].items():
                comm_rx_any = True
                self.last_comm_rx_step[i] = self.step_count
                wx, wy = dequantize_xy(pkt_dict["qx"], pkt_dict["qy"], self.map_w, self.map_h)
                matched_cid, target_coord, in_unk = self.topo_managers[i].match_coord_to_community(
                    wx, wy, self.robot_beliefs[i]
                )
                m_val = int(pkt_dict.get("mode", MODE_EXPLORE))
                if m_val == MODE_CLOSURE_RDV:
                    pkt_mode_str = "CLOSURE_RDV"
                elif m_val == MODE_RENDEZVOUS:
                    pkt_mode_str = "RENDEZVOUS"
                else:
                    pkt_mode_str = "EXPLORE"
                eta_val = int(pkt_dict.get("eta_or_stall", pkt_dict.get("eta_bucket", 0)))
                k_int = int(k)
                role_k = str(
                    pkt_dict.get("role")
                    or (self.team_roles[k_int] if 0 <= k_int < len(self.team_roles) else "UNKNOWN")
                )
                clearance_k = str(
                    pkt_dict.get("clearance")
                    or (
                        self.role_specs[k_int].clearance
                        if 0 <= k_int < len(self.role_specs)
                        else "unknown"
                    )
                )
                self.teammate_intent_beliefs[i][k] = {
                    "robot_id": k_int,
                    "mode": pkt_mode_str,
                    "wx": float(wx),
                    "wy": float(wy),
                    "matched_cid": int(matched_cid),
                    "target_coord": target_coord,
                    "in_unknown": bool(in_unk),
                    "unsynced_gain_lvl": int(pkt_dict.get("unsynced_gain_lvl", 0)),
                    "eta_bucket": eta_val,
                    "eta_or_stall": eta_val,
                    "anomaly_flag": int(pkt_dict.get("anomaly_flag", 0)),
                    "known_free_lvl": int(pkt_dict.get("known_free_lvl", 0)),
                    "role": role_k,
                    "clearance": clearance_k,
                    "relayed_via": pkt_dict.get("relayed_via"),
                    "hop_delay": int(pkt_dict.get("hop_delay", 0)),
                    "packet_bits": int(pkt_dict.get("packet_bits", self.packet_bits)),
                    "last_comm_step": int(self.step_count),
                }
                if k_int in self._recall_checked_peer_coords[i]:
                    cx0, cy0 = self._recall_checked_peer_coords[i][k_int]
                    if math.hypot(float(wx) - cx0, float(wy) - cy0) > 65.0:
                        self._recall_checked_peer_coords[i].pop(k_int, None)
                self._handle_received_recall_packet(i, k_int, pkt_dict, float(wx), float(wy))

            # Update graph & post-merge communities before Event B evaluates/submits forced replan
            reconnected_with = [k for (ri, k) in comm_res.reconnected_pairs if ri == i]
            graph_updated_stage3 = False
            topo_updated_stage3 = False
            if reconnected_with or delta_sum > 0 or any_semantic_merged:
                if delta_sum > 0 or self.synced_route_nodes[i]:
                    self.graph_generators[i].update_decentralized_graph(
                        own_pos=self.robot_positions[i],
                        robot_belief=self.robot_beliefs[i],
                        frontiers=self.frontiers[i],
                        known_teammate_positions=self.teammate_known_positions[i],
                        synced_route_nodes=self.synced_route_nodes[i],
                        step=self.step_count,
                    )
                    self.synced_route_nodes[i].clear()
                    graph_updated_stage3 = True
                self._update_topo_for_robot(i)
                topo_updated_stage3 = True

            sweep_updated = False
            portal_inserted = False
            exited_rdv = False
            hub_rotated = False
            switched = False
            if self.recall_received[i]:
                self.stand_down[i] = True
            elif self.host_confirmed[i]:
                unacked_after = self._get_unacked_recall_peers(i)
                if not unacked_after:
                    self.stand_down[i] = True
                else:
                    self.stand_down[i] = False
                    pos_xy_i = (float(self.robot_positions[i][0]), float(self.robot_positions[i][1]))
                    sweep_updated = self._manage_host_recall_sweep(
                        i, self.topo_managers[i].community_graph, pos_xy_i, unacked_after
                    )
                    portal_inserted = self._maybe_insert_lipschitz_portal(i, pos_xy_i)
            else:
                # Reconnection & Event B reflection check
                if reconnected_with:
                    comm_rx_any = True
                    self.last_reconnected_step[i] = self.step_count
                    self.last_highbw_sync_step[i] = self.step_count
                    self.last_global_sync_beliefs[i] = merged_b.copy()
                    self.unsynced_cells[i] = 0
                    self.events_log.append(
                        {
                            "step": int(self.step_count),
                            "event": "reconnect",
                            "robot_id": int(i),
                            "peers": reconnected_with,
                            "delta_m": delta_sum,
                        }
                    )
                    if (
                        self.reflection_manager is not None
                        and self.enable_reconnect_refl
                        and self._can_fire_event_b_stage3(i)
                    ):
                        meaningful_reconn = self._filter_meaningful_event_b_peers(
                            robot_id=i,
                            reconnected_peers=reconnected_with,
                            pre_merge_last_hbw=pre_merge_last_hbw_row,
                            delta_m_row=comm_res.delta_m_matrix[i],
                        )
                        for peer_m in meaningful_reconn:
                            pm_i = int(peer_m)
                            if 0 <= pm_i < len(pre_merge_last_hbw_row):
                                self._rm_last_sync_step.setdefault(
                                    (i, pm_i), max(0, int(pre_merge_last_hbw_row[pm_i]))
                                )
                        force_replan = (
                            self._check_event_b_trigger(i, meaningful_reconn)
                            if meaningful_reconn
                            else False
                        )
                        cg_post = self.topo_managers[i].community_graph
                        cur_p_b = self.current_plans[i]
                        target_invalidated = (
                            cur_p_b is None
                            or cur_p_b.mode in ("RENDEZVOUS", "CLOSURE_RDV")
                            or not cur_p_b.target_sequence
                            or int(cur_p_b.target_sequence[0]) not in cg_post.nodes
                            or self._node_effective_frontiers(i, cg_post.nodes[int(cur_p_b.target_sequence[0])], cg_post.nodes) == 0
                        )
                        if (
                            cur_p_b is not None
                            and cur_p_b.mode == "EXPLORE"
                            and target_invalidated
                            and getattr(cg_post, "nodes", None)
                        ):
                            pos_xy_b = (float(self.robot_positions[i][0]), float(self.robot_positions[i][1]))
                            valid_rem = [
                                int(c) for c in cur_p_b.target_sequence
                                if int(c) in cg_post.nodes and self._node_effective_frontiers(i, cg_post.nodes[int(c)], cg_post.nodes) > 0
                            ]
                            if valid_rem:
                                c_now_b = min(
                                    cg_post.nodes.keys(),
                                    key=lambda c: math.hypot(
                                        float(cg_post.nodes[c].centroid[0]) - pos_xy_b[0],
                                        float(cg_post.nodes[c].centroid[1]) - pos_xy_b[1],
                                    ),
                                )
                                comm_db = {
                                    cid: {"centroid": (float(cn.centroid[0]), float(cn.centroid[1]))}
                                    for cid, cn in cg_post.nodes.items()
                                }
                                new_mp_b: List[Tuple[float, float]] = []
                                prev_cb = c_now_b
                                for dst_cb in valid_rem:
                                    for hcb in _astar_community_path(prev_cb, dst_cb, comm_db, cg_post.adj):
                                        ptb = comm_db[hcb]["centroid"]
                                        if not new_mp_b or math.hypot(ptb[0] - new_mp_b[-1][0], ptb[1] - new_mp_b[-1][1]) > 1e-3:
                                            new_mp_b.append(ptb)
                                    prev_cb = dst_cb
                                cur_p_b.target_sequence = valid_rem
                                if new_mp_b:
                                    cur_p_b.macro_path = new_mp_b
                            else:
                                fb_seq, fb_mp = self._pick_explore_fallback(i, cg_post, pos_xy_b)
                                if fb_seq:
                                    cur_p_b.target_sequence = fb_seq
                                    cur_p_b.macro_path = fb_mp
                        interval_max_b = max(1, int(self.fs_config.llm.plan_interval_max))
                        interval_min_b = max(1, min(int(self.fs_config.llm.plan_interval_min), interval_max_b))
                        adopt_grace_b = max(8, interval_min_b // 2)
                        if (
                            force_replan
                            and hasattr(self.slow_planner, "submit_plan_request")
                            and self._can_fire_event_b_stage3(i)
                            and (target_invalidated or delta_sum >= 16000)
                            and (self.step_count - self.last_event_b_force_step[i]) >= 22
                            and (self.step_count - self.last_replan_step[i]) >= interval_min_b
                            and (
                                self.plan_adopted_step[i] <= 0
                                or (self.step_count - self.plan_adopted_step[i]) >= adopt_grace_b
                            )
                        ):
                            self.last_event_b_force_step[i] = int(self.step_count)
                            memories = self._get_reflection_memories(i)
                            pos_xy = (float(self.robot_positions[i][0]), float(self.robot_positions[i][1]))
                            self._poll_async_plan(i, cg_post, pos_xy)
                            self._submit_async_plan_request(
                                robot_id=i,
                                cg=cg_post,
                                pos_xy=pos_xy,
                                memories=memories,
                                force=False,
                            )

                # CLOSURE_RDV multi-peer closure continuity vs normal RENDEZVOUS completion/timeout
                cur_plan_i = self.current_plans[i]
                if cur_plan_i is not None and cur_plan_i.mode == "CLOSURE_RDV":
                    entered = (
                        self.rdv_entered_step[i]
                        if self.rdv_entered_step[i] >= 0
                        else cur_plan_i.created_step
                    )
                    if self._closure_last_sync_step[i] < 0:
                        self._closure_last_sync_step[i] = entered
                    if reconnected_with or delta_sum > 0 or synced_new_peer:
                        self._closure_last_sync_step[i] = int(self.step_count)
                    unsynced_peers = self._get_unsynced_peers(i)
                    if self._is_ideal_comm():
                        exited_rdv = self._exit_rdv_to_explore(i, reason="ideal_comm", immediate_replan=False)
                    elif (reconnected_with or delta_sum > 0) and len(self.valid_frontiers[i]) > 0:
                        exited_rdv = self._exit_rdv_to_explore(
                            i, reason="merge_revealed_frontiers", immediate_replan=True
                        )
                    elif not unsynced_peers:
                        exited_rdv = self._exit_rdv_to_explore(
                            i, reason="closure_all_peers_synced", immediate_replan=True
                        )
                    else:
                        if reconnected_with or delta_sum > 0 or synced_new_peer:
                            if self._retask_closure_hub(i, unsynced_peers, rotate=False):
                                hub_rotated = True
                            self.events_log.append(
                                {
                                    "step": int(self.step_count),
                                    "event": "closure_rdv_continue_partial_sync",
                                    "robot_id": int(i),
                                    "synced_peers": list(comp_i),
                                    "remaining_unsynced_peers": list(unsynced_peers),
                                    "new_hub_cid": self.current_plans[i].rendezvous_hub if self.current_plans[i] else None,
                                }
                            )
                        elif (self.step_count - self._closure_last_sync_step[i]) >= 20:
                            primary_peer = int(
                                unsynced_peers[self._closure_hub_rotation_idx[i] % len(unsynced_peers)]
                            )
                            self._notify_missed_rdv_event_b(
                                i,
                                peer_id=primary_peer,
                                expected_steps=20,
                                actual_steps=int(self.step_count - self._closure_last_sync_step[i]),
                            )
                            self._closure_hub_rotation_idx[i] += 1
                            self._closure_last_sync_step[i] = int(self.step_count)
                            if self._retask_closure_hub(i, unsynced_peers, rotate=True):
                                hub_rotated = True
                            self.events_log.append(
                                {
                                    "step": int(self.step_count),
                                    "event": "closure_rdv_hub_rotated",
                                    "robot_id": int(i),
                                    "missed_peer": primary_peer,
                                    "remaining_unsynced_peers": list(unsynced_peers),
                                    "rotated_hub_cid": self.current_plans[i].rendezvous_hub if self.current_plans[i] else None,
                                }
                            )
                elif cur_plan_i is not None and cur_plan_i.mode == "RENDEZVOUS":
                    entered = (
                        self.rdv_entered_step[i]
                        if self.rdv_entered_step[i] >= 0
                        else cur_plan_i.created_step
                    )
                    any_highbw = any(
                        comm_res.link_states[i][k] == "HIGH_BW"
                        for k in range(self.n_agent)
                        if k != i
                    )
                    highbw_synced = bool(
                        synced_new_peer
                        or (delta_sum > 0 and self.unsynced_cells[i] == 0)
                        or (any_highbw and not self._get_unsynced_peers(i) and self.step_count > entered)
                    )
                    timed_out = (self.step_count - entered) >= 15
                    if highbw_synced or timed_out:
                        if timed_out and not highbw_synced:
                            unsynced_peers = self._get_unsynced_peers(i)
                            self._notify_missed_rdv_event_b(
                                i,
                                peer_id=unsynced_peers[0] if unsynced_peers else None,
                                expected_steps=15,
                                actual_steps=int(self.step_count - entered),
                            )
                        meaningful_sync = bool(highbw_synced and (delta_sum > 0 or synced_new_peer))
                        exited_rdv = self._exit_rdv_to_explore(
                            i,
                            reason="highbw_sync_complete" if highbw_synced else "max_rdv_steps",
                            immediate_replan=meaningful_sync,
                        )

                # Check deterministic switch_to_rdv_after_first_comm (skip if just high-BW synced)
                just_highbw_synced = bool(synced_new_peer or (delta_sum > 0 and self.unsynced_cells[i] == 0))
                switched = self._check_switch_to_rdv(
                    i,
                    comm_rx_this_step=comm_rx_any,
                    just_highbw_synced=just_highbw_synced,
                )

            # Update graph & observation tensors if belief merged, semantic layers merged, RDV exited/switched, hub rotated, sweep updated, or portal inserted
            if (
                delta_sum > 0
                or any_semantic_merged
                or switched
                or exited_rdv
                or hub_rotated
                or sweep_updated
                or portal_inserted
            ):
                if (delta_sum > 0 or self.synced_route_nodes[i]) and not graph_updated_stage3:
                    self.graph_generators[i].update_decentralized_graph(
                        own_pos=self.robot_positions[i],
                        robot_belief=self.robot_beliefs[i],
                        frontiers=self.frontiers[i],
                        known_teammate_positions=self.teammate_known_positions[i],
                        synced_route_nodes=self.synced_route_nodes[i],
                        step=self.step_count,
                    )
                    self.synced_route_nodes[i].clear()
                if (delta_sum > 0 or any_semantic_merged) and not topo_updated_stage3:
                    self._update_topo_for_robot(i)
                base_obs[i] = self._assemble_single_obs(i)
                if policy_net is not None:
                    enc_i, _ = self._encode_policy_obs(policy_net, base_obs[i], device)
                    cached_enc[i] = enc_i

            # Assemble fixed MAX_TEAMMATES padded F^co_neighbors & coop_padding_mask
            f_co_nbrs = np.zeros((MAX_TEAMMATES, CO_FEATURE_DIM), dtype=np.float32)
            coop_mask = np.ones((1, MAX_TEAMMATES), dtype=np.float32)
            teammates = [k for k in range(self.n_agent) if k != i]
            for slot, k in enumerate(teammates[:MAX_TEAMMATES]):
                if k in comm_res.received_f_co[i]:
                    f_co_nbrs[slot, :] = comm_res.received_f_co[i][k]
                    coop_mask[0, slot] = 0.0

            base_obs[i]["f_co_neighbors"] = f_co_nbrs
            base_obs[i]["coop_padding_mask"] = coop_mask
            base_obs[i]["cached_encoded"] = cached_enc[i]
            self.all_explored_rate[i] = float(np.count_nonzero(self.robot_beliefs[i] == 255)) / float(
                self.total_gt_free
            )

        self.explored_rate = self.compute_team_explored_rate()
        min_ind_rate = float(min(self.all_explored_rate)) if self.all_explored_rate else 0.0
        if self.steps_to_full_merge is None and min_ind_rate >= self.done_explored_thresh:
            self.steps_to_full_merge = int(self.step_count)

        self._last_prepared_obs = base_obs
        return base_obs

    def _pick_scout_bonus_step(
        self,
        robot_id: int,
        gg: FSGraphGenerator,
        prev_pos: np.ndarray,
        cur_pos: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Pick one safe forward non-debris neighbor hop for fast SCOUT micro-step."""
        if gg.graph is None or gg.node_coords is None or len(gg.node_coords) <= 1:
            return None
        cur_idx = gg.find_closest_index_from_coords(gg.node_coords.astype(float), cur_pos.astype(float))
        edges = getattr(gg.graph, "edges", {})
        cur_pt = gg.node_coords[cur_idx]
        cur_key = (int(cur_pt[0]), int(cur_pt[1]))
        nbr_map = edges.get(cur_key, {})
        if not nbr_map:
            nbr_map = edges.get(int(cur_idx), {})
        if not nbr_map:
            return None
        heading = cur_pos.astype(float) - prev_pos.astype(float)
        h_norm = float(np.linalg.norm(heading))
        if h_norm < 1e-6:
            return None
        heading = heading / h_norm

        best_pos: Optional[np.ndarray] = None
        best_score = -1e9
        for nb_key in nbr_map.keys():
            if isinstance(nb_key, tuple) and len(nb_key) >= 2:
                if nb_key == cur_key:
                    continue
                cand = np.array([int(nb_key[0]), int(nb_key[1])], dtype=np.int64)
                nb_idx = gg.find_closest_index_from_coords(gg.node_coords.astype(float), cand.astype(float))
            else:
                nb_idx = int(nb_key)
                if nb_idx == int(cur_idx) or nb_idx >= len(gg.node_coords):
                    continue
                cand = gg.node_coords[nb_idx].astype(np.int64)
            step_vec = cand.astype(float) - cur_pos.astype(float)
            dist = float(np.linalg.norm(step_vec))
            if dist < 1.0:
                continue
            local_hazard = self.known_hazard_grids[robot_id]
            has_heavy, _, _ = _segment_heavy_only_info(cur_pos, cand, local_hazard)
            if has_heavy or _segment_has_debris(cur_pos, cand, local_hazard):
                continue
            cos_sim = float(np.dot(step_vec / dist, heading))
            util = float(gg.node_utility[int(nb_idx)]) if gg.node_utility is not None else 0.0
            score = cos_sim + 0.02 * util
            if cos_sim > 0.0 and score > best_score:
                best_score = score
                best_pos = cand
        return best_pos

    def _record_step_target_overlap(self) -> None:
        """Record pairwise active-phase target collision rate (explored < 0.85, <= 36-48 px)."""
        if float(self.explored_rate) >= 0.85:
            return
        explore_pts: List[Tuple[float, float]] = []
        for i in range(self.n_agent):
            if self.stand_down[i]:
                continue
            plan = self.current_plans[i]
            if plan is None or str(getattr(plan, "mode", "EXPLORE")).upper() != "EXPLORE":
                continue
            pt: Optional[Tuple[float, float]] = None
            seq = getattr(plan, "target_sequence", None) or []
            if seq:
                tm_nodes = self.topo_managers[i].communities
                cnode = tm_nodes.get(int(seq[0]))
                if cnode is not None:
                    pt = (float(cnode.centroid[0]), float(cnode.centroid[1]))
            if pt is None:
                mpath = getattr(plan, "macro_path", None) or []
                if mpath:
                    pt = (float(mpath[-1][0]), float(mpath[-1][1]))
            if pt is not None:
                explore_pts.append(pt)
        n_active = len(explore_pts)
        if n_active < 2:
            return
        n_pairs = (n_active * (n_active - 1)) // 2
        overlap_radius = max(36.0, min(48.0, 0.08 * float(max(self.map_h, self.map_w))))
        overlap_pairs = 0
        for idx_a in range(n_active):
            ax, ay = explore_pts[idx_a]
            for idx_b in range(idx_a + 1, n_active):
                bx, by = explore_pts[idx_b]
                if math.hypot(ax - bx, ay - by) <= overlap_radius:
                    overlap_pairs += 1
        self.target_eval_steps += n_pairs
        self.target_overlap_steps += overlap_pairs

    def step(
        self,
        action_indices: Sequence[int],
    ) -> Tuple[List[float], bool, Dict[str, Any]]:
        """Advance environment by 1 synchronous step using chosen neighbor edge indices."""
        if len(action_indices) != self.n_agent:
            raise ValueError(f"Expected {self.n_agent} actions, got {len(action_indices)}")

        self._record_step_target_overlap()
        prev_positions = [p.copy() for p in self.robot_positions]
        step_dists: List[float] = []
        newly_revealed_team_per_robot: List[int] = []
        newly_observed_frontiers_per_robot: List[int] = []
        next_node_utils: List[float] = []
        entered_heavy_per_robot: List[bool] = []
        zone_prio_gains: List[float] = []
        exit_deg_bonuses: List[float] = []

        prev_valid_fr_per_robot: List[int] = []
        for i in range(self.n_agent):
            self._sync_valid_frontiers(i)
            prev_valid_fr_per_robot.append(int(len(self.valid_frontiers[i])))

        stand_down_before = list(self.stand_down)
        for i in range(self.n_agent):
            gg = self.graph_generators[i]
            rs = self.role_specs[i]
            if stand_down_before[i]:
                next_pos = prev_positions[i].copy()
                d_step = 0.0
                entered_heavy_per_robot.append(False)
                step_dists.append(0.0)
                self.robot_positions[i] = next_pos
                if self.record_history:
                    self.trajectories[i].append((float(next_pos[0]), float(next_pos[1])))
                next_node_utils.append(0.0)
                zone_prio_gains.append(0.0)
                exit_deg_bonuses.append(0.0)
                newly_revealed_team_per_robot.append(0)
                newly_observed_frontiers_per_robot.append(0)
                continue

            obs_i = self._last_prepared_obs[i] if self._last_prepared_obs is not None else None
            if obs_i is not None:
                a_idx = int(np.clip(int(action_indices[i]), 0, self.fs_config.k_size - 1))
                target_node_idx = int(obs_i["edge_inputs"][0, a_idx])
                target_node_idx = int(np.clip(target_node_idx, 0, len(gg.node_coords) - 1))
                cand_pos = gg.node_coords[target_node_idx].astype(np.int64)
            else:
                cur_idx = gg.find_closest_index_from_coords(gg.node_coords.astype(float), prev_positions[i].astype(float))
                cand_pos = gg.node_coords[cur_idx].astype(np.int64)
                target_node_idx = cur_idx

            # Check hard light-clearance block on HAZARD_HEAVY_ONLY
            has_heavy, _, _ = _segment_heavy_only_info(prev_positions[i], cand_pos, self._gt_hazard_grid)
            blocked_heavy = bool(rs.clearance == "light" and has_heavy)
            entered_heavy_per_robot.append(blocked_heavy)
            new_self_delta = 0
            new_team_delta = 0

            if blocked_heavy:
                self.scout_heavy_only_violations += 1
                self._pending_blockage_discovered[i] = True
                self._recent_blockage_step[i] = int(self.step_count)
                next_pos = prev_positions[i].copy()
                d_step = 0.0
                ns, nt = self._scan_and_reveal_local_layers(i, next_pos)
                new_self_delta += ns
                new_team_delta += nt
            else:
                hits_debris = _segment_has_debris(prev_positions[i], cand_pos, self._gt_hazard_grid)
                debris_mult = 0.5 if (hits_debris and rs.name != "HEAVY") else 1.0
                eff_speed = float(rs.speed_mult) * debris_mult
                self._move_budgets[i] += eff_speed

                if self._move_budgets[i] >= 1.0:
                    next_pos = cand_pos
                    self._move_budgets[i] -= 1.0
                    d_step = float(np.linalg.norm(next_pos.astype(float) - prev_positions[i].astype(float)))
                    ns, nt = self._scan_and_reveal_local_layers(i, next_pos)
                    new_self_delta += ns
                    new_team_delta += nt

                    # Extra micro-step when fast robot (e.g., SCOUT 1.25x) accumulates >= 1.0 extra budget
                    if self._move_budgets[i] >= 1.0 and d_step > 1.0:
                        bonus_pos = self._pick_scout_bonus_step(i, gg, prev_positions[i], next_pos)
                        if bonus_pos is not None:
                            d_step += float(np.linalg.norm(bonus_pos.astype(float) - next_pos.astype(float)))
                            next_pos = bonus_pos
                            ns2, nt2 = self._scan_and_reveal_local_layers(i, next_pos)
                            new_self_delta += ns2
                            new_team_delta += nt2
                            self._move_budgets[i] -= 1.0
                else:
                    next_pos = prev_positions[i].copy()
                    d_step = 0.0
                    ns, nt = self._scan_and_reveal_local_layers(i, next_pos)
                    new_self_delta += ns
                    new_team_delta += nt

                if np.array_equal(cand_pos, prev_positions[i]):
                    self._move_budgets[i] = min(self._move_budgets[i], 1.5)

            if new_self_delta > 0:
                for k_peer in range(self.n_agent):
                    if k_peer != i:
                        self.pair_unsynced[i][k_peer] = True

            step_dists.append(d_step)
            self.travel_dists[i] += d_step
            self.robot_positions[i] = next_pos
            if self.record_history:
                self.trajectories[i].append((float(next_pos[0]), float(next_pos[1])))

            next_u = float(gg.node_utility[target_node_idx]) if gg.node_utility is not None else 0.0
            next_node_utils.append(next_u)

            # Privileged behavior shaping telemetry (zone_priority_gain & exit_degree_bonus)
            prio_gain_i = 0.0
            nx = int(np.clip(int(next_pos[0]), 0, self.map_w - 1))
            ny = int(np.clip(int(next_pos[1]), 0, self.map_h - 1))
            r_name = canonicalize_room_type(ROOM_ID_TO_NAME.get(int(self.known_room_grids[i][ny, nx]), "unknown"))
            in_prio_room = bool(self.priority_room_types and r_name in self.priority_room_types)
            tm_comm = self.topo_managers[i].communities
            in_prio_cid = False
            if self.zone_priority_cids[i] and tm_comm:
                nearest_c = min(
                    tm_comm.keys(),
                    key=lambda c: math.hypot(
                        float(tm_comm[c].centroid[0]) - float(next_pos[0]),
                        float(tm_comm[c].centroid[1]) - float(next_pos[1]),
                    ),
                )
                in_prio_cid = int(nearest_c) in self.zone_priority_cids[i]
            if new_self_delta > 0 and (in_prio_room or in_prio_cid):
                prio_gain_i = min(1.0, float(new_self_delta) / 200.0)
            zone_prio_gains.append(prio_gain_i)

            exit_bonus_i = 0.0
            if gg.graph is not None and hasattr(gg.graph, "edges"):
                cand_pt = gg.node_coords[int(target_node_idx)]
                cand_key = (int(cand_pt[0]), int(cand_pt[1]))
                deg = len(gg.graph.edges.get(cand_key, gg.graph.edges.get(int(target_node_idx), {})))
                if deg >= 3:
                    exit_bonus_i = min(1.0, float(deg - 2) / 6.0)
            exit_deg_bonuses.append(exit_bonus_i)

            # Update unsynced cells relative to last global sync
            self.unsynced_cells[i] = int(
                np.count_nonzero((self.robot_beliefs[i] != 127) & (self.last_global_sync_beliefs[i] == 127))
            )
            newly_revealed_team_per_robot.append(new_team_delta)

            # Update decentralized frontiers
            old_fr = self.frontiers[i]
            new_fr = _find_frontiers_downsampled(self.robot_beliefs[i])
            self.frontiers[i] = new_fr
            self._sync_valid_frontiers(i, force=True)
            if len(old_fr) > 0 and len(new_fr) > 0:
                old_c = old_fr[:, 0] + old_fr[:, 1] * 1j
                new_c = new_fr[:, 0] + new_fr[:, 1] * 1j
                obs_fr_cnt = int(len(old_fr) - np.count_nonzero(np.isin(old_c, new_c)))
            else:
                obs_fr_cnt = len(old_fr)
            newly_observed_frontiers_per_robot.append(max(0, obs_fr_cnt))

            cur_free_i = int(np.count_nonzero(self.robot_beliefs[i] == 255))
            if (cur_free_i - self._residual_self_belief_px[i]) > 4:
                self._residual_zero_gain_streak[i] = 0
            else:
                self._residual_zero_gain_streak[i] += 1
            self._residual_self_belief_px[i] = cur_free_i

        self.step_count += 1
        self.explored_rate = self.compute_team_explored_rate()
        self.all_explored_rate = [
            float(np.count_nonzero(self.robot_beliefs[i] == 255)) / float(self.total_gt_free)
            for i in range(self.n_agent)
        ]
        min_ind_rate = float(min(self.all_explored_rate)) if self.all_explored_rate else 0.0
        self.overlap_ratio = self.compute_overlap_ratio()
        self.mission_compliance_rate = float(
            max(0.0, 1.0 - float(self.scout_heavy_only_violations) / float(max(1, self.step_count)))
        )

        if self.steps_to_95_coverage is None and self.explored_rate >= 0.95:
            self.steps_to_95_coverage = int(self.step_count)
        if self.steps_to_99_coverage is None and self.explored_rate >= 0.99:
            self.steps_to_99_coverage = int(self.step_count)
        if self.steps_to_full_merge is None and min_ind_rate >= self.done_explored_thresh:
            self.steps_to_full_merge = int(self.step_count)

        self._update_host_closure_state()
        decentralized_done = self._check_decentralized_done()
        if self.steps_to_host_closure is not None:
            self.recall_propagation_steps = max(
                0, int(self.step_count) - int(self.steps_to_host_closure)
            )
        self.done = bool(decentralized_done or self.step_count >= self.max_steps)
        term_r = self._compute_rl_terminal_reward(decentralized_done)
        self._last_step_terminal_reward = float(term_r)

        # Compute step rewards (before updating graphs so local_graph reflects prev_pos!)
        rewards: List[float] = []
        for i in range(self.n_agent):
            if stand_down_before[i]:
                rewards.append(float(term_r))
            elif self.enable_reward_shaping and self.reward_shaper is not None:
                plan = self.current_plans[i]
                mode = str(plan.mode).upper() if plan is not None else "EXPLORE"
                tm_nodes = self.topo_managers[i].communities
                t_comm = None
                rdv_pos = None
                if plan is not None and plan.target_sequence and plan.target_sequence[0] in tm_nodes:
                    t_comm = tm_nodes[plan.target_sequence[0]]
                if mode in ("RENDEZVOUS", "CLOSURE_RDV") and plan is not None and plan.rendezvous_hub in tm_nodes:
                    cxy = tm_nodes[plan.rendezvous_hub].centroid
                    rdv_pos = (float(cxy[0]), float(cxy[1]))

                r_i, _ = self.reward_shaper.compute_step_reward(
                    robot_pos_prev=prev_positions[i],
                    robot_pos_next=self.robot_positions[i],
                    step_dist=step_dists[i],
                    newly_revealed_team_cells=newly_revealed_team_per_robot[i],
                    newly_observed_frontiers=newly_observed_frontiers_per_robot[i],
                    local_graph=self.graph_generators[i].graph,
                    node_coords=self.graph_generators[i].node_coords,
                    mode=mode,
                    target_community=t_comm,
                    rendezvous_pos=rdv_pos,
                    frontiers=self.frontiers[i],
                    ground_truth=self.ground_truth,
                    delta_m_synced_cells=self.last_delta_m_synced[i],
                    map_area=self.map_area,
                    done=False,
                    next_node_explore_util=next_node_utils[i],
                    fast_behavior=self.fast_behaviors[i],
                    entered_heavy_hazard=entered_heavy_per_robot[i],
                    zone_priority_gain=zone_prio_gains[i],
                    exit_degree_bonus=exit_deg_bonuses[i],
                    prev_valid_fr=prev_valid_fr_per_robot[i],
                    next_valid_fr=int(len(self.valid_frontiers[i])),
                )
                rewards.append(float(r_i) + term_r)
            else:
                r_i = (
                    float(newly_revealed_team_per_robot[i]) / 500.0
                    + float(newly_observed_frontiers_per_robot[i]) / 25.0
                    - float(step_dists[i]) / 512.0
                    + term_r
                )
                rewards.append(float(r_i))

        # Now update decentralized graphs for all robots at their new positions
        for i in range(self.n_agent):
            if stand_down_before[i]:
                continue
            self.graph_generators[i].update_decentralized_graph(
                own_pos=self.robot_positions[i],
                robot_belief=self.robot_beliefs[i],
                frontiers=self.frontiers[i],
                known_teammate_positions=self.teammate_known_positions[i],
                step=self.step_count,
            )

        if self.record_history and (self.step_count % 20 == 0 or self.done):
            self.community_snapshots.append(
                {
                    "step": int(self.step_count),
                    "positions": [(float(p[0]), float(p[1])) for p in self.robot_positions],
                    "explored_rate": float(self.explored_rate),
                    "min_ind_explored_rate": float(min_ind_rate),
                    "overlap_ratio": float(self.overlap_ratio),
                }
            )

        info = self.get_episode_metrics()
        return rewards, self.done, info

    def get_episode_metrics(self) -> Dict[str, Any]:
        """Return full episode metrics dictionary."""
        min_ind_rate = float(min(self.all_explored_rate)) if self.all_explored_rate else 0.0
        all_merged_ok = bool(min_ind_rate >= self.done_explored_thresh)
        decentralized_done = bool(self._check_decentralized_done())
        host_explored_rate = float(self._compute_host_explored_rate())
        host_99_success = bool(decentralized_done and host_explored_rate >= 0.99)
        premature_closure = bool(decentralized_done and host_explored_rate < 0.99)
        closure_rdv_events = int(
            sum(
                1
                for e in self.events_log
                if e.get("event") in ("enter_closure_rdv", "closure_rdv_hub_rotated")
            )
        )
        total_bits = int(self.comm_channel.get_total_bits())
        total_comm_mb = float(total_bits) / (8.0 * 1024.0 * 1024.0)
        high_bw_pair_steps = int(self.comm_channel.get_total_high_bw_pair_steps())
        target_overlap_pct = (
            100.0 * float(self.target_overlap_steps) / float(self.target_eval_steps)
            if self.target_eval_steps > 0
            else 0.0
        )
        return {
            "steps": int(self.step_count),
            "n_agent": int(self.n_agent),
            "map_name": self.map_name,
            "regime": self.regime,
            "explored_rate": float(self.explored_rate),
            "team_union_explored_rate": float(self.explored_rate),
            "host_explored_rate": float(host_explored_rate),
            "decentralized_done": decentralized_done,
            "host_99_success": host_99_success,
            "premature_closure": premature_closure,
            "steps_to_host_closure": (
                int(self.steps_to_host_closure)
                if self.steps_to_host_closure is not None
                else int(self.max_steps)
            ),
            "recall_propagation_steps": int(self.recall_propagation_steps),
            "closure_rdv_events": closure_rdv_events,
            "mean_ind_explored_rate": float(np.mean(self.all_explored_rate)),
            "min_ind_explored_rate": float(min_ind_rate),
            "all_merged_success_rate": 1.0 if all_merged_ok else 0.0,
            "merged_95_success": bool(min_ind_rate >= 0.95),
            "merged_99_success": bool(min_ind_rate >= 0.99),
            "max_travel_dist": float(max(self.travel_dists)) if self.travel_dists else 0.0,
            "total_travel_dist": float(sum(self.travel_dists)) if self.travel_dists else 0.0,
            "mean_travel_dist": float(np.mean(self.travel_dists)) if self.travel_dists else 0.0,
            "overlap_ratio": float(self.overlap_ratio),
            "target_overlap_rate_pct": float(target_overlap_pct),
            "steps_to_95_coverage": (
                int(self.steps_to_95_coverage)
                if self.steps_to_95_coverage is not None
                else int(self.max_steps)
            ),
            "steps_to_99_coverage": (
                int(self.steps_to_99_coverage)
                if self.steps_to_99_coverage is not None
                else int(self.max_steps)
            ),
            "steps_to_full_merge": (
                int(self.steps_to_full_merge)
                if self.steps_to_full_merge is not None
                else int(self.max_steps)
            ),
            "mission_compliance_rate": float(self.mission_compliance_rate),
            "scout_heavy_only_violations": int(self.scout_heavy_only_violations),
            "team_roles": list(self.team_roles),
            "bits_per_step": float(self.comm_channel.get_mean_bits_per_step()),
            "total_bits": total_bits,
            "total_comm_mb": float(total_comm_mb),
            "high_bw_sync_pair_steps": high_bw_pair_steps,
            "llm_calls": int(self.llm_calls),
            "blocking_wait_sec": float(self.blocking_wait_sec),
            "async_llm_latency_sec": float(self.async_llm_latency_sec),
            "success": bool(decentralized_done and host_explored_rate >= self.done_explored_thresh),
        }

    def run_episode(
        self,
        policy_net: Any,
        greedy: bool = False,
        device: str = "cpu",
        collect_experience: bool = False,
        explore_eps: float = 0.0,
    ) -> Dict[str, Any]:
        """Run a full decentralized episode and optionally collect SAC replay tuples."""
        t_start = time.perf_counter()
        policy_net.eval()

        # 19-slot replay buffer matching AttentionPolicyNet / AttentionQNet
        # [0..5]: s_graph, [6..7]: f_co_nbrs & coop_mask, [8]: action, [9]: reward, [10]: done,
        # [11..16]: s'_graph, [17..18]: next_f_co_nbrs & next_coop_mask
        buffer: Optional[List[List[torch.Tensor]]] = (
            [[] for _ in range(19)] if collect_experience else None
        )
        last_active_buf_idx: List[Optional[int]] = [None for _ in range(self.n_agent)]
        last_step_masked: List[bool] = [False for _ in range(self.n_agent)]

        total_reward = 0.0
        obs_list = self.prepare_step_observations(policy_net=policy_net, device=device)

        while not self.done:
            stand_down_before = list(self.stand_down)
            actions: List[int] = []
            for i in range(self.n_agent):
                if stand_down_before[i]:
                    actions.append(0)
                    continue
                ob = obs_list[i]
                enh, state_feat = ob["cached_encoded"]
                edge_in = torch.from_numpy(ob["edge_inputs"]).unsqueeze(0).to(device)
                edge_pad = torch.from_numpy(ob["edge_padding_mask"]).unsqueeze(0).to(device)
                cur_idx = torch.from_numpy(ob["current_index"]).unsqueeze(0).to(device)
                f_co_n = torch.from_numpy(ob["f_co_neighbors"]).unsqueeze(0).to(device)
                coop_m = torch.from_numpy(ob["coop_padding_mask"]).unsqueeze(0).to(device)

                with torch.no_grad():
                    logp = policy_net.decode_with_coop(
                        enhanced_node_feature=enh,
                        current_state_feature=state_feat,
                        edge_inputs=edge_in,
                        edge_padding_mask=edge_pad,
                        f_co_neighbors=f_co_n,
                        coop_padding_mask=coop_m,
                        current_index=cur_idx,
                    )
                if greedy:
                    act = int(torch.argmax(logp, dim=-1).item())
                elif explore_eps > 0.0 and float(self.rng.random()) < float(explore_eps):
                    valid_a = [
                        k for k in range(logp.size(-1))
                        if float(ob["edge_padding_mask"][0, k]) == 0.0
                        and not (k == 0 and int(ob["edge_inputs"][0, 0]) == int(ob["current_index"][0, 0]))
                    ]
                    if valid_a:
                        act = int(valid_a[int(self.rng.integers(0, len(valid_a)))])
                    else:
                        act = int(torch.argmax(logp, dim=-1).item())
                else:
                    probs = logp.exp().clamp(min=0.0)
                    if float(probs.sum().item()) <= 0.0 or not torch.isfinite(probs).all():
                        act = 0
                    else:
                        act = int(torch.multinomial(probs, 1).item())
                actions.append(act)

            rewards, done, _ = self.step(actions)
            last_step_masked = stand_down_before

            next_obs_list: Optional[List[Dict[str, Any]]] = None
            if not self.done:
                next_obs_list = self.prepare_step_observations(policy_net=policy_net, device=device)
            elif collect_experience and buffer is not None:
                next_obs_list = [self._assemble_single_obs(i) for i in range(self.n_agent)]

            total_reward += float(np.mean(rewards))

            if collect_experience and buffer is not None and next_obs_list is not None:
                for i in range(self.n_agent):
                    if stand_down_before[i]:
                        continue
                    ob = obs_list[i]
                    nob = next_obs_list[i]
                    buffer[0].append(torch.from_numpy(ob["node_inputs"].copy()))
                    buffer[1].append(torch.from_numpy(ob["edge_inputs"].copy()))
                    buffer[2].append(torch.from_numpy(ob["current_index"].copy()))
                    buffer[3].append(torch.from_numpy(ob["node_padding_mask"].copy()))
                    buffer[4].append(torch.from_numpy(ob["edge_padding_mask"].copy()))
                    buffer[5].append(torch.from_numpy(ob["edge_mask"].copy()))
                    buffer[6].append(torch.from_numpy(ob["f_co_neighbors"].copy()))
                    buffer[7].append(torch.from_numpy(ob["coop_padding_mask"].copy()))
                    buffer[8].append(torch.tensor([[actions[i]]], dtype=torch.long))
                    buffer[9].append(torch.tensor([[float(rewards[i])]], dtype=torch.float32))
                    buffer[10].append(torch.tensor([[0.0]], dtype=torch.float32))
                    buffer[11].append(torch.from_numpy(nob["node_inputs"].copy()))
                    buffer[12].append(torch.from_numpy(nob["edge_inputs"].copy()))
                    buffer[13].append(torch.from_numpy(nob["current_index"].copy()))
                    buffer[14].append(torch.from_numpy(nob["node_padding_mask"].copy()))
                    buffer[15].append(torch.from_numpy(nob["edge_padding_mask"].copy()))
                    buffer[16].append(torch.from_numpy(nob["edge_mask"].copy()))
                    buffer[17].append(torch.from_numpy(nob["f_co_neighbors"].copy()))
                    buffer[18].append(torch.from_numpy(nob["coop_padding_mask"].copy()))
                    last_active_buf_idx[i] = len(buffer[0]) - 1

            obs_list = next_obs_list

        if collect_experience and buffer is not None and self._check_decentralized_done():
            term_r_applied = float(getattr(self, "_last_step_terminal_reward", 0.0))
            for i in range(self.n_agent):
                idx = last_active_buf_idx[i]
                if idx is not None:
                    buffer[10][idx] = torch.tensor([[1.0]], dtype=torch.float32)
                    if last_step_masked[i] and term_r_applied != 0.0:
                        buffer[9][idx] = buffer[9][idx] + term_r_applied

        wall_s = time.perf_counter() - t_start
        metrics = self.get_episode_metrics()
        metrics["reward"] = float(total_reward)
        metrics["episode_wall_sec"] = float(wall_s)
        metrics["blocking_wait_ratio"] = float(self.blocking_wait_sec / max(wall_s, 1e-6))
        metrics["async_llm_compute_ratio"] = float(self.async_llm_latency_sec / max(wall_s, 1e-6))

        out: Dict[str, Any] = {"metrics": metrics}
        if collect_experience:
            out["buffer"] = buffer
        if self.record_history:
            out["trajectories"] = self.trajectories
            out["events_log"] = self.events_log
            out["community_snapshots"] = self.community_snapshots
        return out
