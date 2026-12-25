"""ReflectionManager: Dual-event cognitive reflection & FIFO calibration memory (R3).

Implements:
- Per-robot FIFO reflection queue `m` (`collections.deque(maxlen=5)`, configurable `3..5`).
- Event A: Sliding-window MI proxy / target-cleared trigger with cooldown and
  geodesic progress gating.
- Event B: Post-reconnect Theory-of-Mind (ToM) cognitive calibration with pre-merge
  spatial alignment, Jaccard ToM error `epsilon_ToM`, <=30-char calibration memory
  synthesis, and forced replanning when `epsilon_ToM > 0.3`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np


@dataclass
class EventAResult:
    triggered: bool
    reason: str
    mi_proxy: float
    progress: float
    memory_entry: Optional[str]
    force_replan: bool
    step: int
    target_cid: Optional[int]


@dataclass
class EventBResult:
    triggered: bool
    tom_error: float
    predicted_cleared: Set[int]
    real_cleared: Set[int]
    memory_entry: Optional[str]
    force_replan: bool
    teammate_id: int
    disconnected_steps: int
    diagnosis_tag: str = "none"
    teammate_speed_bias: float = 1.0


@dataclass
class PreMergeSnapshot:
    robot_id: int
    teammate_id: int
    predicted_cleared_cids: Set[int]
    community_regions: Dict[int, Dict[str, Any]]
    step: int


@dataclass
class _RobotReflectionState:
    memory: Deque[str]
    delta_history: Deque[Tuple[int, float]]
    dist_history: Deque[Tuple[int, Optional[float], Optional[int]]]
    last_plan_or_event_a_step: int = -1000
    last_event_a_step: int = -1000
    last_cleared_cid: Optional[int] = None
    current_target_cid: Optional[int] = None
    last_memory_step: Optional[int] = None
    step_memories: Set[str] = field(default_factory=set)
    disconnected_steps: Dict[int, int] = field(default_factory=dict)
    snapshots: Dict[int, PreMergeSnapshot] = field(default_factory=dict)
    teammate_speed_bias: Dict[int, float] = field(default_factory=dict)
    last_rf_blackout_step: int = -1000
    last_blockage_cid: Optional[int] = None
    last_blockage_step: int = -1000
    last_closure_trigger_step: int = -1000
    divergence_log: Deque[str] = field(default_factory=lambda: deque(maxlen=5))


def _extract_community_dict(communities: Any) -> Dict[int, Dict[str, Any]]:
    """Duck-typed extraction of community metadata from CommunityGraph, dict, or list."""
    if communities is None:
        return {}

    raw_items: Iterable[Any]
    if hasattr(communities, "communities") and isinstance(communities.communities, dict):
        raw_items = communities.communities.values()
    elif hasattr(communities, "nodes") and isinstance(communities.nodes, dict):
        raw_items = communities.nodes.values()
    elif isinstance(communities, dict):
        # Could be {cid: CommunityNode/dict}
        raw_items = communities.values()
    elif isinstance(communities, (list, tuple)):
        raw_items = communities
    else:
        return {}

    out: Dict[int, Dict[str, Any]] = {}
    for idx, item in enumerate(raw_items):
        if isinstance(item, dict):
            cid = int(item.get("cid", item.get("id", idx)))
            centroid = item.get("centroid", item.get("xy", (0.0, 0.0)))
            member_coords = item.get("member_coords", item.get("members", []))
            frontier_count = int(item.get("frontier_count", item.get("frontiers", 0)))
            is_cleared = bool(item.get("is_cleared", frontier_count == 0))
        else:
            cid = int(getattr(item, "cid", getattr(item, "id", idx)))
            centroid = getattr(item, "centroid", (0.0, 0.0))
            member_coords = getattr(item, "member_coords", [])
            frontier_count = int(getattr(item, "frontier_count", 0))
            is_cleared = bool(getattr(item, "is_cleared", frontier_count == 0))

        c_arr = np.asarray(centroid, dtype=np.float64).reshape(-1)
        cx = float(c_arr[0]) if c_arr.size >= 1 else 0.0
        cy = float(c_arr[1]) if c_arr.size >= 2 else 0.0
        members = [
            (int(round(p[0])), int(round(p[1])))
            for p in (member_coords or [])
            if len(p) >= 2
        ]
        out[cid] = {
            "cid": cid,
            "centroid": (cx, cy),
            "member_coords": members,
            "frontier_count": frontier_count,
            "is_cleared": is_cleared,
        }
    return out


class ReflectionManager:
    """Dual-event cognitive reflection manager for decentralized multi-robot planning."""

    def __init__(
        self,
        robot_id: int = 0,
        memory_maxlen: int = 5,
        maxlen: Optional[int] = None,
        window_size: int = 10,
        i_ref: float = 200.0,
        i_min: float = 0.35,
        d_progress_min: float = 8.0,
        tom_error_threshold: float = 0.30,
        max_memory_chars: int = 30,
        enabled_event_a: bool = True,
        enabled_event_b: bool = True,
        enable_memory: bool = True,
        config: Optional[Any] = None,
    ) -> None:
        if config is not None:
            memory_maxlen = int(getattr(config, "reflection_maxlen", memory_maxlen))
            window_size = int(getattr(config, "event_a_window", window_size))
            i_min = float(getattr(config, "event_a_i_min", i_min))
            d_progress_min = float(getattr(config, "event_a_progress_min_px", d_progress_min))
            tom_error_threshold = float(getattr(config, "event_b_tom_thresh", tom_error_threshold))
            max_memory_chars = int(getattr(config, "reflection_char_limit", max_memory_chars))
        effective_maxlen = int(maxlen if maxlen is not None else memory_maxlen)
        if not (3 <= effective_maxlen <= 5):
            raise ValueError(
                f"FIFO reflection queue maxlen must be in [3, 5], got {effective_maxlen}"
            )
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if max_memory_chars < 1:
            raise ValueError(f"max_memory_chars must be >= 1, got {max_memory_chars}")

        self.default_robot_id = int(robot_id)
        self.memory_maxlen = effective_maxlen
        self.window_size = int(window_size)
        self.i_ref = float(max(i_ref, 1e-6))
        self.i_min = float(i_min)
        self.d_progress_min = float(d_progress_min)
        self.tom_error_threshold = float(tom_error_threshold)
        self.max_memory_chars = int(max_memory_chars)
        self.enabled_event_a = bool(enabled_event_a)
        self.enabled_event_b = bool(enabled_event_b)
        self.enable_memory = bool(enable_memory)
        self.is_periodic_only: bool = (not self.enabled_event_a) and (not self.enabled_event_b)
        self.event_a_triggers: int = 0
        self.event_b_triggers: int = 0

        self._states: Dict[int, _RobotReflectionState] = {}
        self._get_state(self.default_robot_id)

    def _get_state(self, robot_id: Optional[int] = None) -> _RobotReflectionState:
        rid = self.default_robot_id if robot_id is None else int(robot_id)
        if rid not in self._states:
            self._states[rid] = _RobotReflectionState(
                memory=deque(maxlen=self.memory_maxlen),
                delta_history=deque(maxlen=self.window_size),
                dist_history=deque(maxlen=self.window_size + 1),
            )
        return self._states[rid]

    @property
    def memory(self) -> Deque[str]:
        return self._get_state(self.default_robot_id).memory

    @property
    def m(self) -> Deque[str]:
        return self.memory

    def _fit_memory(self, text: str) -> str:
        clean = " ".join(str(text).replace("\n", " ").split())
        if len(clean) <= self.max_memory_chars:
            return clean
        return clean[: self.max_memory_chars].rstrip()

    def push_memory(
        self,
        text: str,
        robot_id: Optional[int] = None,
        step: Optional[int] = None,
    ) -> str:
        if not self.enable_memory:
            return ""
        mem = self._fit_memory(text)
        st = self._get_state(robot_id)
        # Adjacent-duplicate guard
        if st.memory and st.memory[-1] == mem:
            return mem
        # Same-step duplicate guard (prevents rapid multi-peer reconnect floods)
        if step is not None:
            s_int = int(step)
            if st.last_memory_step != s_int:
                st.step_memories.clear()
                st.last_memory_step = s_int
            if mem in st.step_memories:
                return mem
            st.step_memories.add(mem)
        st.memory.append(mem)
        return mem

    def get_memories(self, robot_id: Optional[int] = None) -> List[str]:
        return list(self._get_state(robot_id).memory)

    def get_divergence_log(self, robot_id: Optional[int] = None) -> List[str]:
        return list(self._get_state(robot_id).divergence_log)

    def _push_divergence_entry(self, st: _RobotReflectionState, text: str) -> None:
        if not self.enable_memory:
            return
        clean = " ".join(str(text).replace("\n", " ").split())[:64].rstrip()
        if clean and (not st.divergence_log or st.divergence_log[-1] != clean):
            st.divergence_log.append(clean)

    def clear_memories(self, robot_id: Optional[int] = None) -> None:
        self._get_state(robot_id).memory.clear()

    def get_teammate_speed_bias(
        self,
        robot_id: Optional[int] = None,
        teammate_id: int = 0,
    ) -> float:
        return float(self._get_state(robot_id).teammate_speed_bias.get(int(teammate_id), 1.0))

    def get_teammate_speed_biases(
        self,
        robot_id: Optional[int] = None,
    ) -> Dict[int, float]:
        return dict(self._get_state(robot_id).teammate_speed_bias)

    def reset(self, robot_id: Optional[int] = None) -> None:
        if robot_id is None:
            self._states.clear()
            self.event_a_triggers = 0
            self.event_b_triggers = 0
            self._get_state(self.default_robot_id)
        else:
            self._states.pop(int(robot_id), None)
            self._get_state(int(robot_id))

    def notify_plan_adopted(
        self,
        step: int,
        target_cid: Optional[int] = None,
        robot_id: Optional[int] = None,
    ) -> None:
        st = self._get_state(robot_id)
        st.last_plan_or_event_a_step = int(step)
        st.last_cleared_cid = None
        if target_cid is not None and target_cid != st.current_target_cid:
            st.current_target_cid = int(target_cid)
            st.dist_history.clear()

    # ------------------------------------------------------------------
    # Event A: Sliding-Window MI Proxy & Target-Cleared Trigger
    # ------------------------------------------------------------------
    def update_step(
        self,
        step: int,
        delta_free: float,
        target_community_id: Optional[int] = None,
        target_frontier_count: Optional[int] = None,
        geo_dist_to_target: Optional[float] = None,
        target_community: Any = None,
        robot_id: Optional[int] = None,
        i_ref: Optional[float] = None,
        blockage_discovered: bool = False,
        rf_blackout_entry: bool = False,
        local_frontiers_cleared: bool = False,
        has_unsynced_peers: bool = False,
    ) -> EventAResult:
        st = self._get_state(robot_id)
        step = int(step)

        if target_community is not None:
            if isinstance(target_community, dict):
                if target_community_id is None:
                    target_community_id = target_community.get("cid")
                if target_frontier_count is None:
                    target_frontier_count = target_community.get("frontier_count")
            else:
                if target_community_id is None:
                    target_community_id = getattr(target_community, "cid", None)
                if target_frontier_count is None:
                    target_frontier_count = getattr(target_community, "frontier_count", None)

        if target_community_id is not None:
            target_community_id = int(target_community_id)
            if st.current_target_cid is not None and target_community_id != st.current_target_cid:
                st.dist_history.clear()
                st.last_cleared_cid = None
            st.current_target_cid = target_community_id

        st.delta_history.append((step, max(0.0, float(delta_free))))
        dist_val = None if geo_dist_to_target is None else float(geo_dist_to_target)
        st.dist_history.append((step, dist_val, target_community_id))

        ref = float(i_ref) if i_ref is not None else self.i_ref
        ref = max(ref, 1e-6)
        mi_sum = sum(d for _, d in st.delta_history)
        mi_proxy = float(np.clip(mi_sum / (self.window_size * ref), 0.0, 1.0))

        # Compute geodesic progress over window W (dist(t-W) - dist(t))
        progress = 0.0
        if dist_val is not None and len(st.dist_history) >= 2:
            # Prefer entry from step - window_size if present, else oldest in window
            anchor_dist: Optional[float] = None
            target_prev_step = step - self.window_size
            for s_prev, d_prev, cid_prev in st.dist_history:
                if d_prev is not None and cid_prev == target_community_id:
                    if s_prev <= target_prev_step:
                        anchor_dist = d_prev
                    elif anchor_dist is None:
                        anchor_dist = d_prev
            if anchor_dist is not None:
                progress = float(anchor_dist - dist_val)

        if not self.enabled_event_a:
            return EventAResult(
                triggered=False,
                reason="disabled",
                mi_proxy=mi_proxy,
                progress=progress,
                memory_entry=None,
                force_replan=False,
                step=step,
                target_cid=target_community_id,
            )

        closure_trigger = (
            bool(local_frontiers_cleared)
            and bool(has_unsynced_peers)
            and (step - st.last_closure_trigger_step) >= self.window_size
        )
        blockage_trigger = bool(blockage_discovered) and (
            target_community_id != st.last_blockage_cid
            or (step - st.last_blockage_step) >= max(8, self.window_size)
        )
        rf_trigger = bool(rf_blackout_entry) and (step - st.last_rf_blackout_step) >= max(15, self.window_size)

        cleared_trigger = (
            target_community_id is not None
            and target_frontier_count is not None
            and int(target_frontier_count) == 0
            and target_community_id != st.last_cleared_cid
        )

        cooldown_ok = (step - st.last_plan_or_event_a_step) >= self.window_size
        window_ready = len(st.delta_history) >= self.window_size
        # If dist is unavailable, progress defaults to 0.0 < d_progress_min
        stall_trigger = (
            cooldown_ok
            and window_ready
            and (mi_proxy <= self.i_min)
            and (progress < self.d_progress_min)
        )

        if closure_trigger or blockage_trigger or cleared_trigger or stall_trigger or rf_trigger:
            if closure_trigger:
                reason = "local_frontiers_cleared"
                raw_msg = "0 fr, peers unsynced; CLOSURE"
                st.last_closure_trigger_step = step
            elif blockage_trigger:
                reason = "blockage_discovered"
                if target_community_id is not None:
                    raw_msg = f"Blk C{target_community_id}: reroute"
                else:
                    raw_msg = "Blocked route: reroute"
                st.last_blockage_cid = target_community_id
                st.last_blockage_step = step
            elif cleared_trigger:
                reason = "target_cleared"
                raw_msg = f"C{target_community_id} cleared; replan"
                st.last_cleared_cid = target_community_id
            elif stall_trigger:
                reason = "mi_stall"
                if target_community_id is not None:
                    raw_msg = f"Stall C{target_community_id} MI={mi_proxy:.2f}"
                else:
                    raw_msg = f"Stall MI={mi_proxy:.2f}; replan"
            else:
                reason = "rf_blackout_entry"
                if target_community_id is not None:
                    raw_msg = f"RF blk C{target_community_id}: low sig"
                else:
                    raw_msg = "RF blackout: low signal"
                st.last_rf_blackout_step = step

            mem = self.push_memory(raw_msg, robot_id=robot_id, step=step)
            mem_out: Optional[str] = mem if mem else None
            if reason != "rf_blackout_entry":
                st.last_plan_or_event_a_step = step
            st.last_event_a_step = step
            self.event_a_triggers += 1
            return EventAResult(
                triggered=True,
                reason=reason,
                mi_proxy=mi_proxy,
                progress=progress,
                memory_entry=mem_out,
                force_replan=True,
                step=step,
                target_cid=target_community_id,
            )

        return EventAResult(
            triggered=False,
            reason="",
            mi_proxy=mi_proxy,
            progress=progress,
            memory_entry=None,
            force_replan=False,
            step=step,
            target_cid=target_community_id,
        )

    check_event_a = update_step

    # ------------------------------------------------------------------
    # Event B: Post-Reconnect Cognitive Calibration
    # ------------------------------------------------------------------
    def record_link_state(
        self,
        robot_id: int,
        teammate_id: int,
        is_high_bw_connected: bool,
    ) -> Tuple[bool, int]:
        """Track consecutive disconnected steps and detect reconnection edge."""
        st = self._get_state(robot_id)
        tid = int(teammate_id)
        prev = st.disconnected_steps.get(tid, 0)
        if not is_high_bw_connected:
            st.disconnected_steps[tid] = prev + 1
            return False, prev + 1
        st.disconnected_steps[tid] = 0
        return prev >= 1, prev

    def snapshot_pre_merge(
        self,
        robot_id: int,
        teammate_id: int,
        predicted_cleared_cids: Iterable[int],
        communities: Any,
        step: int = 0,
    ) -> PreMergeSnapshot:
        """Capture pre-merge predicted cleared set C_hat_k with spatial footprints."""
        st = self._get_state(robot_id)
        tid = int(teammate_id)
        regions = _extract_community_dict(communities)
        pred_set = {int(c) for c in (predicted_cleared_cids or [])}
        snap = PreMergeSnapshot(
            robot_id=int(robot_id),
            teammate_id=tid,
            predicted_cleared_cids=pred_set,
            community_regions=regions,
            step=int(step),
        )
        st.snapshots[tid] = snap
        return snap

    @staticmethod
    def _align_real_cleared_from_spatial(
        snap: Optional[PreMergeSnapshot],
        prev_belief: Optional[np.ndarray],
        merged_belief: Optional[np.ndarray],
        post_merge_communities: Any,
        free_val: int = 255,
        unknown_val: int = 127,
    ) -> Set[int]:
        """Align pre-merge community footprints against post-merge communities / belief."""
        if snap is None or not snap.community_regions:
            return set()

        post_dict = _extract_community_dict(post_merge_communities)
        real_cleared: Set[int] = set()

        # Precompute post-merge member sets for fast Jaccard overlap
        post_member_sets: Dict[int, Set[Tuple[int, int]]] = {
            pcid: set(pinfo["member_coords"]) for pcid, pinfo in post_dict.items()
        }

        for cid, info in snap.community_regions.items():
            members = info["member_coords"]
            cx, cy = info["centroid"]

            # Check whether this region actually received new belief info or was predicted
            touched_by_merge = cid in snap.predicted_cleared_cids
            if (
                not touched_by_merge
                and prev_belief is not None
                and merged_belief is not None
                and prev_belief.shape == merged_belief.shape
            ):
                h, w = merged_belief.shape[:2]
                probe_pts = members if members else [(int(round(cx)), int(round(cy)))]
                for px, py in probe_pts:
                    if 0 <= py < h and 0 <= px < w:
                        if prev_belief[py, px] == unknown_val and merged_belief[py, px] != unknown_val:
                            touched_by_merge = True
                            break
                    elif 0 <= px < h and 0 <= py < w:
                        if prev_belief[px, py] == unknown_val and merged_belief[px, py] != unknown_val:
                            touched_by_merge = True
                            break

            if not touched_by_merge:
                continue

            # 1) Match against post-merge communities if provided
            if post_dict:
                best_pcid: Optional[int] = None
                best_score = -1.0
                m_set = set(members)
                if m_set:
                    for pcid, pm_set in post_member_sets.items():
                        if not pm_set:
                            continue
                        union_sz = len(m_set | pm_set)
                        if union_sz == 0:
                            continue
                        jacc = len(m_set & pm_set) / union_sz
                        if jacc > best_score:
                            best_score = jacc
                            best_pcid = pcid
                if best_pcid is None or best_score <= 0.0:
                    # Fallback to nearest centroid within 120 px
                    best_dist = 120.0
                    for pcid, pinfo in post_dict.items():
                        px, py = pinfo["centroid"]
                        d = float(np.hypot(cx - px, cy - py))
                        if d < best_dist:
                            best_dist = d
                            best_pcid = pcid
                if best_pcid is not None:
                    if post_dict[best_pcid]["frontier_count"] == 0 or post_dict[best_pcid]["is_cleared"]:
                        real_cleared.add(cid)
                    continue

            # 2) Fallback: check merged_belief directly around centroid / members
            if merged_belief is not None:
                h, w = merged_belief.shape[:2]
                pts = members if members else [(int(round(cx)), int(round(cy)))]
                has_unknown_neighbor = False
                known_count = 0
                for px, py in pts:
                    for x0, y0 in ((px, py), (py, px)):
                        if 0 <= y0 < h and 0 <= x0 < w:
                            val = int(merged_belief[y0, x0])
                            if val != unknown_val:
                                known_count += 1
                                if val == free_val:
                                    y_lo, y_hi = max(0, y0 - 2), min(h, y0 + 3)
                                    x_lo, x_hi = max(0, x0 - 2), min(w, x0 + 3)
                                    if np.any(merged_belief[y_lo:y_hi, x_lo:x_hi] == unknown_val):
                                        has_unknown_neighbor = True
                            break
                if known_count > 0 and not has_unknown_neighbor:
                    real_cleared.add(cid)

        return real_cleared

    def evaluate_event_b(
        self,
        robot_id: int,
        teammate_id: int,
        prev_belief: Optional[np.ndarray] = None,
        merged_belief: Optional[np.ndarray] = None,
        post_merge_communities: Any = None,
        real_cleared_cids: Optional[Iterable[int]] = None,
        predicted_cleared_cids: Optional[Iterable[int]] = None,
        disconnected_steps: int = 1,
        topo_manager: Any = None,
        step: int = 0,
        missed_rdv_peer: Optional[int] = None,
        teammate_speed_bias_out: Optional[Dict[int, float]] = None,
        expected_rdv_steps: Optional[int] = None,
        actual_rdv_steps: Optional[int] = None,
    ) -> EventBResult:
        st = self._get_state(robot_id)
        tid = int(missed_rdv_peer) if missed_rdv_peer is not None else int(teammate_id)
        disc_steps = int(disconnected_steps)
        snap = st.snapshots.get(tid)

        if predicted_cleared_cids is not None:
            pred_set = {int(c) for c in predicted_cleared_cids}
        elif snap is not None:
            pred_set = set(snap.predicted_cleared_cids)
        else:
            pred_set = set()

        # Missed-rendezvous timeout Event B branch
        if missed_rdv_peer is not None:
            old_bias = float(st.teammate_speed_bias.get(tid, 1.0))
            if not self.enabled_event_b:
                return EventBResult(
                    triggered=False,
                    tom_error=0.0,
                    predicted_cleared=pred_set,
                    real_cleared=set(),
                    memory_entry=None,
                    force_replan=False,
                    teammate_id=tid,
                    disconnected_steps=max(disc_steps, 1),
                    diagnosis_tag="disabled",
                    teammate_speed_bias=old_bias,
                )
            if expected_rdv_steps is not None and actual_rdv_steps is not None:
                obs_ratio = float(
                    np.clip(float(expected_rdv_steps) / max(float(actual_rdv_steps), 1.0), 0.5, 1.0)
                )
            else:
                obs_ratio = 0.60
            new_bias = float(np.clip(0.75 * old_bias + 0.25 * obs_ratio, 0.5, 1.5))
            st.teammate_speed_bias[tid] = new_bias
            if teammate_speed_bias_out is not None:
                teammate_speed_bias_out[tid] = new_bias

            raw_msg = f"MissRDV R{tid}@{int(step)}:delay"
            if len(raw_msg) > self.max_memory_chars:
                raw_msg = f"MissRDV R{tid}:timeout"
            mem = self.push_memory(raw_msg, robot_id=robot_id, step=int(step))
            if expected_rdv_steps is not None and actual_rdv_steps is not None:
                div_msg = f"[MissedRDV@{int(step)}] R{tid} {int(actual_rdv_steps)}/{int(expected_rdv_steps)} b={new_bias:.2f}"
            else:
                div_msg = f"[MissedRDV@{int(step)}] R{tid} bias={new_bias:.2f}"
            self._push_divergence_entry(st, div_msg)
            self.event_b_triggers += 1
            return EventBResult(
                triggered=True,
                tom_error=1.0,
                predicted_cleared=pred_set,
                real_cleared=set(),
                memory_entry=mem,
                force_replan=True,
                teammate_id=tid,
                disconnected_steps=max(disc_steps, 1),
                diagnosis_tag="missed_rdv_timeout",
                teammate_speed_bias=new_bias,
            )

        if disc_steps < 1:
            old_bias = float(st.teammate_speed_bias.get(tid, 1.0))
            return EventBResult(
                triggered=False,
                tom_error=0.0,
                predicted_cleared=pred_set,
                real_cleared=set(),
                memory_entry=None,
                force_replan=False,
                teammate_id=tid,
                disconnected_steps=disc_steps,
                diagnosis_tag="none",
                teammate_speed_bias=old_bias,
            )

        if real_cleared_cids is not None:
            real_set = {int(c) for c in real_cleared_cids}
        elif (
            topo_manager is not None
            and hasattr(topo_manager, "get_cleared_communities_since")
            and prev_belief is not None
            and merged_belief is not None
        ):
            target_cids = set(pred_set)
            if snap is not None:
                target_cids |= set(snap.community_regions.keys())
            real_set = {
                int(c)
                for c in topo_manager.get_cleared_communities_since(
                    prev_belief, merged_belief, target_cids
                )
            }
        else:
            real_set = self._align_real_cleared_from_spatial(
                snap=snap,
                prev_belief=prev_belief,
                merged_belief=merged_belief,
                post_merge_communities=post_merge_communities,
            )

        union_set = pred_set | real_set
        inter_set = pred_set & real_set
        if len(union_set) == 0:
            tom_error = 0.0
        else:
            sym_diff_count = len(union_set) - len(inter_set)
            tom_error = float(sym_diff_count / float(len(union_set)))

        old_bias = float(st.teammate_speed_bias.get(tid, 1.0))
        if not self.enabled_event_b:
            return EventBResult(
                triggered=False,
                tom_error=tom_error,
                predicted_cleared=pred_set,
                real_cleared=real_set,
                memory_entry=None,
                force_replan=False,
                teammate_id=tid,
                disconnected_steps=disc_steps,
                diagnosis_tag="disabled",
                teammate_speed_bias=old_bias,
            )

        if len(pred_set) == 0 and (len(real_set) < 3 or disc_steps < 12):
            return EventBResult(
                triggered=False,
                tom_error=tom_error,
                predicted_cleared=pred_set,
                real_cleared=real_set,
                memory_entry=None,
                force_replan=False,
                teammate_id=tid,
                disconnected_steps=disc_steps,
                diagnosis_tag="none",
                teammate_speed_bias=old_bias,
            )

        if tom_error > float(self.tom_error_threshold) + 1e-12:
            fp = sorted(pred_set - real_set)
            fn = sorted(real_set - pred_set)
            if fp and not fn:
                diagnosis_tag = "teammate_stalled_or_blocked"
                obs_b = 0.65
                raw_msg = f"ToM err {tom_error:.2f}: C{fp[0]} uncleared"
                if len(raw_msg) > self.max_memory_chars:
                    raw_msg = f"ToM {tom_error:.2f}:C{fp[0]} unclr"
            elif fn and not fp:
                diagnosis_tag = "teammate_faster_than_expected"
                obs_b = 1.35
                raw_msg = f"ToM err {tom_error:.2f}: C{fn[0]} cleared"
                if len(raw_msg) > self.max_memory_chars:
                    raw_msg = f"ToM {tom_error:.2f}:C{fn[0]} clr"
            elif fp and fn:
                if len(fn) > len(fp):
                    diagnosis_tag = "teammate_faster_than_expected"
                    obs_b = 1.25
                    raw_msg = f"ToM {tom_error:.2f}:C{fn[0]} clr"
                else:
                    diagnosis_tag = "teammate_stalled_or_blocked"
                    obs_b = 0.75
                    raw_msg = f"ToM {tom_error:.2f}:C{fp[0]} unclr"
            else:
                diagnosis_tag = "overlap_risk"
                obs_b = 1.0
                raw_msg = f"ToM err {tom_error:.2f}: R{tid} recalib"

            new_bias = float(np.clip(0.75 * old_bias + 0.25 * obs_b, 0.5, 1.5))
            st.teammate_speed_bias[tid] = new_bias
            if teammate_speed_bias_out is not None:
                teammate_speed_bias_out[tid] = new_bias

            mem = self.push_memory(raw_msg, robot_id=robot_id, step=step)
            tag_short = {
                "teammate_stalled_or_blocked": "stalled",
                "teammate_faster_than_expected": "faster",
                "overlap_risk": "overlap",
            }.get(diagnosis_tag, diagnosis_tag)
            fp_tag = f" unclr=C{fp[0]}" if fp else ""
            fn_tag = f" clr=C{fn[0]}" if fn else ""
            self._push_divergence_entry(
                st,
                f"[Sync@{int(step)}] R{tid} err={tom_error:.2f} {tag_short}{fp_tag}{fn_tag} b={new_bias:.2f}",
            )
            self.event_b_triggers += 1
            return EventBResult(
                triggered=True,
                tom_error=tom_error,
                predicted_cleared=pred_set,
                real_cleared=real_set,
                memory_entry=mem,
                force_replan=True,
                teammate_id=tid,
                disconnected_steps=disc_steps,
                diagnosis_tag=diagnosis_tag,
                teammate_speed_bias=new_bias,
            )

        new_bias = float(np.clip(0.90 * old_bias + 0.10 * 1.0, 0.5, 1.5))
        st.teammate_speed_bias[tid] = new_bias
        if teammate_speed_bias_out is not None:
            teammate_speed_bias_out[tid] = new_bias

        return EventBResult(
            triggered=False,
            tom_error=tom_error,
            predicted_cleared=pred_set,
            real_cleared=real_set,
            memory_entry=None,
            force_replan=False,
            teammate_id=tid,
            disconnected_steps=disc_steps,
            diagnosis_tag="none",
            teammate_speed_bias=new_bias,
        )

    on_reconnect_merge = evaluate_event_b
