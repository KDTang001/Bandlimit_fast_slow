"""Procedural multi-branch / narrow-bottleneck DungeonMaps generator.

Produces grayscale PNG maps matching native IR2 encoding:
- 127: wall / obstacle
- 195: free space
- 208: 25x25 (625 px >= 256) start patch centered inside a free room

Inspired by dungeon-generator-examples (room carving + branching corridors +
narrow doorway bottlenecks + fitness scoring + filling unreachable pockets).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

WALL_VAL = 127
FREE_VAL = 195
START_VAL = 208
START_PATCH_SIZE = 25


@dataclass
class _Room:
    x0: int
    y0: int
    x1: int
    y1: int
    room_id: int
    parent_id: Optional[int] = None

    @property
    def cx(self) -> int:
        return (self.x0 + self.x1) // 2

    @property
    def cy(self) -> int:
        return (self.y0 + self.y1) // 2

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


def _carve_rect(grid: np.ndarray, x0: int, y0: int, x1: int, y1: int, val: int = FREE_VAL) -> None:
    h, w = grid.shape
    xa = max(1, min(w - 1, x0))
    xb = max(1, min(w - 1, x1))
    ya = max(1, min(h - 1, y0))
    yb = max(1, min(h - 1, y1))
    if xb > xa and yb > ya:
        grid[ya:yb, xa:xb] = val


def _carve_corridor_segment(
    grid: np.ndarray, x0: int, y0: int, x1: int, y1: int, width: int
) -> None:
    """Carve an axis-aligned or orthogonal L-shaped corridor of exact pixel width."""
    half_lo = width // 2
    half_hi = width - half_lo
    if x0 == x1 or y0 == y1:
        xa, xb = min(x0, x1) - half_lo, max(x0, x1) + half_hi
        ya, yb = min(y0, y1) - half_lo, max(y0, y1) + half_hi
        _carve_rect(grid, xa, ya, xb, yb, FREE_VAL)
    else:
        _carve_corridor_segment(grid, x0, y0, x1, y0, width)
        _carve_corridor_segment(grid, x1, y0, x1, y1, width)


def _carve_l_corridor(
    grid: np.ndarray,
    ax: int,
    ay: int,
    bx: int,
    by: int,
    width: int,
    rng: np.random.Generator,
    use_z_bend: bool = False,
) -> None:
    if use_z_bend and abs(bx - ax) > 30 and abs(by - ay) > 30:
        if rng.random() < 0.5:
            mx = int(rng.integers(min(ax, bx) + 12, max(ax, bx) - 11))
            _carve_corridor_segment(grid, ax, ay, mx, ay, width)
            _carve_corridor_segment(grid, mx, ay, mx, by, width)
            _carve_corridor_segment(grid, mx, by, bx, by, width)
        else:
            my = int(rng.integers(min(ay, by) + 12, max(ay, by) - 11))
            _carve_corridor_segment(grid, ax, ay, ax, my, width)
            _carve_corridor_segment(grid, ax, my, bx, my, width)
            _carve_corridor_segment(grid, bx, my, bx, by, width)
    else:
        if rng.random() < 0.5:
            _carve_corridor_segment(grid, ax, ay, bx, ay, width)
            _carve_corridor_segment(grid, bx, ay, bx, by, width)
        else:
            _carve_corridor_segment(grid, ax, ay, ax, by, width)
            _carve_corridor_segment(grid, ax, by, bx, by, width)


def fill_unreachable_pockets(img_array: np.ndarray) -> np.ndarray:
    """Run 4-connected BFS from the 208 start patch and fill unreachable free pockets with 127."""
    arr = img_array.copy()
    start_mask = arr == START_VAL
    if not np.any(start_mask):
        return arr
    free_mask = (arr == FREE_VAL) | start_mask
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labels, _ = ndimage.label(free_mask, structure=struct)
    start_labels = np.unique(labels[start_mask])
    start_labels = start_labels[start_labels > 0]
    if len(start_labels) == 0:
        return arr
    reachable = np.isin(labels, start_labels)
    unreachable_free = free_mask & (~reachable)
    arr[unreachable_free] = WALL_VAL
    return arr


def _compute_geodesic_diameter_wavefront(free_mask: np.ndarray, start_mask: np.ndarray) -> float:
    """Compute approximate geodesic diameter via 2-pass wavefront BFS on 4x downsampled grid."""
    h, w = free_mask.shape
    scale = 4 if max(h, w) >= 400 else 2
    hs, ws = h // scale, w // scale
    # Use any-free pooling on blocks so narrow 8-16px corridors remain traversable,
    # then intersect with eroded/core connectivity when possible.
    trimmed_free = free_mask[: hs * scale, : ws * scale].reshape(hs, scale, ws, scale)
    down_free = np.mean(trimmed_free, axis=(1, 3)) >= 0.45

    trimmed_start = start_mask[: hs * scale, : ws * scale].reshape(hs, scale, ws, scale)
    down_start = np.any(trimmed_start, axis=(1, 3))
    down_free = down_free | down_start

    # Ensure largest component connected to start
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    labels, _ = ndimage.label(down_free, structure=struct4)
    s_lbls = labels[down_start]
    s_lbls = s_lbls[s_lbls > 0]
    if len(s_lbls) == 0:
        return 0.0
    comp = labels == s_lbls[0]

    def _bfs_farthest(seed_mask: np.ndarray) -> Tuple[Tuple[int, int], int]:
        visited = seed_mask.copy()
        frontier = seed_mask.copy()
        dist = 0
        last_frontier = frontier
        while np.any(frontier):
            last_frontier = frontier
            nxt = ndimage.binary_dilation(frontier, structure=struct4) & comp & (~visited)
            if not np.any(nxt):
                break
            visited |= nxt
            frontier = nxt
            dist += 1
        ys, xs = np.nonzero(last_frontier)
        return (int(ys[0]), int(xs[0])), dist

    far_pt, _ = _bfs_farthest(down_start & comp)
    seed_b = np.zeros_like(comp)
    seed_b[far_pt[0], far_pt[1]] = True
    _, max_steps = _bfs_farthest(seed_b)
    return float(max_steps * scale)


def verify_map_bfs(img_array: np.ndarray) -> Tuple[bool, Dict[str, object]]:
    """Verify IR2 encoding, full BFS reachability from 208 patch, free ratio, and topology.

    Returns (is_valid, stats_dict).
    """
    if img_array.ndim != 2:
        return False, {"error": "Expected 2D grayscale array"}

    h, w = img_array.shape
    unique_vals = set(np.unique(img_array).tolist())
    allowed_vals = {WALL_VAL, FREE_VAL, START_VAL}
    if not unique_vals.issubset(allowed_vals):
        return False, {"error": f"Unexpected pixel values: {unique_vals - allowed_vals}"}

    start_mask = img_array == START_VAL
    start_pixels = int(np.sum(start_mask))
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    start_labels, n_start_comp = ndimage.label(start_mask, structure=struct4)
    start_patch_valid = (start_pixels >= 256) and (n_start_comp == 1)

    free_mask = (img_array == FREE_VAL) | start_mask
    free_pixels = int(np.sum(free_mask))
    free_ratio = float(free_pixels) / float(h * w)

    unreachable_free_count = free_pixels
    if start_pixels > 0:
        labels, _ = ndimage.label(free_mask, structure=struct4)
        start_lbl = int(labels[start_mask][0])
        reachable_mask = labels == start_lbl
        unreachable_free_count = int(np.sum(free_mask & (~reachable_mask)))
    else:
        reachable_mask = np.zeros_like(free_mask)

    edt = ndimage.distance_transform_edt(reachable_mask)
    # Wide rooms have interior half-width >= 18 px (width >= 36 px); fall back to >= 10 px
    # for legacy narrow-corridor maps so verify_map_bfs stays backward-compatible.
    wide_rooms = edt >= 18.0
    room_labels, n_rooms_raw = ndimage.label(wide_rooms, structure=struct4)
    room_areas = ndimage.sum(wide_rooms, room_labels, index=np.arange(1, n_rooms_raw + 1)) if n_rooms_raw > 0 else np.array([])
    valid_rooms = int(np.sum(np.asarray(room_areas) >= 120)) if n_rooms_raw > 0 else 0
    if valid_rooms < 4:
        room_core_thresh = 10.0
        wide_rooms = edt >= room_core_thresh
        room_labels, n_rooms_raw = ndimage.label(wide_rooms, structure=struct4)
        room_areas = ndimage.sum(wide_rooms, room_labels, index=np.arange(1, n_rooms_raw + 1)) if n_rooms_raw > 0 else np.array([])
        valid_rooms = int(np.sum(np.asarray(room_areas) >= 120)) if n_rooms_raw > 0 else 0
        max_hw_hi = 10.0
    else:
        # Wide-corridor dungeon maps: corridors 20..34 px wide (half-width ~10..17.5 px)
        # connecting rooms >= 52..132 px wide.
        room_core_thresh = 18.0
        max_hw_hi = 18.0

    # Isolate true corridors/doorways by subtracting reconstructed room footprints
    # (binary_dilation of room cores by room_core_thresh recovers each room out to its walls,
    # leaving only the distinct corridors/bottlenecks that connect rooms).
    if np.any(wide_rooms):
        room_footprints = ndimage.distance_transform_edt(~wide_rooms) <= room_core_thresh
        corridor_mask = reachable_mask & (~room_footprints) & (edt >= 2.0)
    else:
        corridor_mask = reachable_mask & (edt >= 2.0) & (edt <= max_hw_hi)
    corr_labels, n_corr_raw = ndimage.label(corridor_mask, structure=struct4)
    bottleneck_count = 0
    if n_corr_raw > 0:
        corr_areas = ndimage.sum(corridor_mask, corr_labels, index=np.arange(1, n_corr_raw + 1))
        for cid_idx, area in enumerate(corr_areas, start=1):
            if area >= 20:
                max_half_w = float(np.max(edt[corr_labels == cid_idx]))
                if 3.2 <= max_half_w <= max_hw_hi:
                    bottleneck_count += 1

    # Estimate branch count from distinct wide rooms & peripheral wings
    geodesic_diameter = _compute_geodesic_diameter_wavefront(reachable_mask, start_mask)

    # Count leaf / peripheral branches in room-level graph
    num_branches = max(0, valid_rooms // 2)
    if n_rooms_raw > 0:
        # Dilate rooms slightly to see how many distinct wide room regions connect via narrow zones
        dilated_rooms = ndimage.binary_dilation(wide_rooms, iterations=2)
        branch_labels, n_branch_regions = ndimage.label(
            reachable_mask & (~dilated_rooms), structure=struct4
        )
        # Better branch count: distinct valid rooms separated from start room across bottlenecks
        num_branches = max(valid_rooms - 1, n_branch_regions)

    is_valid = (
        start_patch_valid
        and unreachable_free_count == 0
        and free_ratio >= 0.25
        and free_ratio <= 0.85
        and geodesic_diameter >= 0.60 * float(max(h, w))
        and num_branches >= 3
        and bottleneck_count >= 2
    )

    stats = {
        "shape": (h, w),
        "free_ratio": round(free_ratio, 4),
        "unreachable_free_count": unreachable_free_count,
        "start_patch_pixels": start_pixels,
        "start_patch_valid": start_patch_valid,
        "geodesic_diameter": round(geodesic_diameter, 2),
        "valid_rooms": valid_rooms,
        "num_branches": int(num_branches),
        "bottleneck_count": int(bottleneck_count),
    }
    return bool(is_valid), stats


def _generate_candidate_map(
    height: int,
    width: int,
    style: str,
    rng: np.random.Generator,
) -> np.ndarray:
    grid = np.full((height, width), WALL_VAL, dtype=np.uint8)
    border = 16 if min(height, width) <= 550 else 22

    if style == "hybrid_gen":
        target_rooms = int(rng.integers(12, 18))
        min_room_sz, max_room_sz = 52, 96
        min_gap = 16
        corridor_w_range = (20, 30)
        extra_loops = int(rng.integers(1, 4))
    else:  # complex_gen
        target_rooms = int(rng.integers(20, 30))
        min_room_sz, max_room_sz = 64, 132
        min_gap = 18
        corridor_w_range = (22, 34)
        extra_loops = int(rng.integers(2, 5))

    # Start room placement (slightly varied around interior quadrants/center)
    sw = int(rng.integers(max(48, min_room_sz), max(68, min_room_sz + 24)))
    sh = int(rng.integers(max(48, min_room_sz), max(68, min_room_sz + 24)))
    sx0 = int(rng.integers(border + width // 6, width - border - width // 6 - sw))
    sy0 = int(rng.integers(border + height // 6, height - border - height // 6 - sh))
    start_room = _Room(sx0, sy0, sx0 + sw, sy0 + sh, room_id=0, parent_id=None)
    _carve_rect(grid, start_room.x0, start_room.y0, start_room.x1, start_room.y1, FREE_VAL)
    rooms: List[_Room] = [start_room]

    def _overlaps_existing(x0: int, y0: int, x1: int, y1: int) -> bool:
        for r in rooms:
            if not (
                x1 + min_gap <= r.x0
                or x0 - min_gap >= r.x1
                or y1 + min_gap <= r.y0
                or y0 - min_gap >= r.y1
            ):
                return True
        return False

    # Branching room-tree expansion
    attempts = 0
    max_attempts = target_rooms * 45
    while len(rooms) < target_rooms and attempts < max_attempts:
        attempts += 1
        # Bias parent selection to grow multi-branch arms outward
        if len(rooms) <= 5:
            parent = rooms[0]
        else:
            # Prefer rooms with fewer children to create deep branches
            parent = rooms[int(rng.integers(0, len(rooms)))]

        rw = int(rng.integers(min_room_sz, max_room_sz + 1))
        rh = int(rng.integers(min_room_sz, max_room_sz + 1))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        step_dist = float(rng.uniform(0.65, 1.35)) * (max(parent.w, parent.h) * 0.5 + max(rw, rh) * 0.5 + min_gap + 14)

        cx = int(round(parent.cx + np.cos(angle) * step_dist))
        cy = int(round(parent.cy + np.sin(angle) * step_dist))
        x0, y0 = cx - rw // 2, cy - rh // 2
        x1, y1 = x0 + rw, y0 + rh

        if x0 < border or y0 < border or x1 > width - border or y1 > height - border:
            continue
        if _overlaps_existing(x0, y0, x1, y1):
            continue

        new_room = _Room(x0, y0, x1, y1, room_id=len(rooms), parent_id=parent.room_id)
        _carve_rect(grid, x0, y0, x1, y1, FREE_VAL)
        corr_w = int(rng.integers(corridor_w_range[0], corridor_w_range[1] + 1))
        # Avoid carving corridors too close to room edges when corridors are wide
        inset = min(14, max(8, corr_w // 2))
        ax = int(rng.integers(parent.x0 + inset, max(parent.x0 + inset + 1, parent.x1 - inset)))
        ay = int(rng.integers(parent.y0 + inset, max(parent.y0 + inset + 1, parent.y1 - inset)))
        bx = int(rng.integers(new_room.x0 + inset, max(new_room.x0 + inset + 1, new_room.x1 - inset)))
        by = int(rng.integers(new_room.y0 + inset, max(new_room.y0 + inset + 1, new_room.y1 - inset)))
        _carve_l_corridor(grid, ax, ay, bx, by, corr_w, rng, use_z_bend=(rng.random() < 0.45))
        rooms.append(new_room)

    # Add controlled loop corridors between non-adjacent rooms
    if len(rooms) >= 5:
        for _ in range(extra_loops):
            r1_idx, r2_idx = rng.choice(len(rooms), size=2, replace=False)
            r1, r2 = rooms[int(r1_idx)], rooms[int(r2_idx)]
            if r1.parent_id == r2.room_id or r2.parent_id == r1.room_id:
                continue
            dist = np.hypot(r1.cx - r2.cx, r1.cy - r2.cy)
            if dist < max(width, height) * 0.55:
                corr_w = int(rng.integers(corridor_w_range[0], corridor_w_range[1]))
                _carve_l_corridor(grid, r1.cx, r1.cy, r2.cx, r2.cy, corr_w, rng, use_z_bend=True)

    # Add internal room pillars/obstacles in larger non-start rooms (leave wide clearance >= 22 px)
    for r in rooms[1:]:
        if r.w >= 76 and r.h >= 76 and rng.random() < 0.50:
            pw = int(rng.integers(10, min(22, r.w // 4)))
            ph = int(rng.integers(10, min(22, r.h // 4)))
            px0 = int(rng.integers(r.x0 + 22, max(r.x0 + 23, r.x1 - 22 - pw + 1)))
            py0 = int(rng.integers(r.y0 + 22, max(r.y0 + 23, r.y1 - 22 - ph + 1)))
            _carve_rect(grid, px0, py0, px0 + pw, py0 + ph, WALL_VAL)

    # Carve dead-end side alcoves from outer rooms for extra exploration branches
    n_alcoves = int(rng.integers(2, 5)) if style == "hybrid_gen" else int(rng.integers(4, 8))
    for _ in range(n_alcoves):
        r = rooms[int(rng.integers(1, len(rooms)))] if len(rooms) > 1 else rooms[0]
        corr_w = int(rng.integers(corridor_w_range[0], corridor_w_range[1] + 1))
        alc_len = int(rng.integers(32, 75))
        dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(0, 4))]
        ex = int(np.clip(r.cx + dx * (r.w // 2 + alc_len), border + 10, width - border - 10))
        ey = int(np.clip(r.cy + dy * (r.h // 2 + alc_len), border + 10, height - border - 10))
        _carve_corridor_segment(grid, r.cx, r.cy, ex, ey, corr_w)

    # Place exact 25x25 start patch (value 208) centered in start_room
    half_p = START_PATCH_SIZE // 2
    scx = int(np.clip(start_room.cx, start_room.x0 + half_p + 4, start_room.x1 - half_p - 5))
    scy = int(np.clip(start_room.cy, start_room.y0 + half_p + 4, start_room.y1 - half_p - 5))
    # Guarantee free ring around 208 patch
    _carve_rect(
        grid,
        scx - half_p - 4,
        scy - half_p - 4,
        scx + half_p + 5,
        scy + half_p + 5,
        FREE_VAL,
    )
    grid[scy - half_p : scy - half_p + START_PATCH_SIZE, scx - half_p : scx - half_p + START_PATCH_SIZE] = START_VAL

    # Fill any isolated unreachable free pockets with 127
    grid = fill_unreachable_pockets(grid)
    return grid


def generate_dungeon_map(
    height: int = 500,
    width: int = 500,
    style: str = "hybrid_gen",
    seed: Optional[int] = None,
    n_candidates: int = 6,
    max_retries: int = 24,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Generate and curate a BFS-verified procedural dungeon map."""
    rng = np.random.default_rng(seed)
    best_arr: Optional[np.ndarray] = None
    best_stats: Dict[str, object] = {}
    best_score = -1e9

    total_tries = max(n_candidates, 1) + max_retries
    valid_found = 0
    for idx in range(total_tries):
        cand = _generate_candidate_map(height=height, width=width, style=style, rng=rng)
        ok, stats = verify_map_bfs(cand)
        if not ok:
            continue
        valid_found += 1
        target_ratio = 0.48 if style == "hybrid_gen" else 0.46
        score = (
            float(stats["geodesic_diameter"])
            + 35.0 * float(stats["num_branches"])
            + 20.0 * float(stats["bottleneck_count"])
            - 220.0 * abs(float(stats["free_ratio"]) - target_ratio)
        )
        if score > best_score:
            best_score = score
            best_arr = cand
            best_stats = stats
        if valid_found >= n_candidates and idx >= n_candidates - 1:
            break

    if best_arr is None:
        raise RuntimeError(f"Failed to generate valid {style} map ({height}x{width}) after {total_tries} tries")
    best_stats["fitness_score"] = round(best_score, 2)
    return best_arr, best_stats


def generate_dataset(
    output_root: str = "DungeonMaps/generated",
    num_hybrid: int = 40,
    num_complex: int = 40,
    base_seed: int = 2026,
) -> Dict[str, object]:
    """Generate curated verified datasets under output_root/{hybrid_gen,complex_gen}."""
    hybrid_dir = os.path.join(output_root, "hybrid_gen")
    complex_dir = os.path.join(output_root, "complex_gen")
    os.makedirs(hybrid_dir, exist_ok=True)
    os.makedirs(complex_dir, exist_ok=True)

    summary = {"hybrid_gen": [], "complex_gen": []}

    for i in range(num_hybrid):
        arr, stats = generate_dungeon_map(
            height=500, width=500, style="hybrid_gen", seed=base_seed + i, n_candidates=4
        )
        out_path = os.path.join(hybrid_dir, f"{i:03d}.png")
        Image.fromarray(arr, mode="L").save(out_path)
        ok, verify_stats = verify_map_bfs(np.asarray(Image.open(out_path)))
        if not ok:
            raise AssertionError(f"Saved map {out_path} failed BFS re-verification: {verify_stats}")
        summary["hybrid_gen"].append({"path": out_path, **verify_stats})

    for i in range(num_complex):
        arr, stats = generate_dungeon_map(
            height=800, width=800, style="complex_gen", seed=base_seed + 10000 + i, n_candidates=4
        )
        out_path = os.path.join(complex_dir, f"{i:03d}.png")
        Image.fromarray(arr, mode="L").save(out_path)
        ok, verify_stats = verify_map_bfs(np.asarray(Image.open(out_path)))
        if not ok:
            raise AssertionError(f"Saved map {out_path} failed BFS re-verification: {verify_stats}")
        summary["complex_gen"].append({"path": out_path, **verify_stats})

    return {
        "hybrid_count": len(summary["hybrid_gen"]),
        "complex_count": len(summary["complex_gen"]),
        "hybrid_dir": hybrid_dir,
        "complex_dir": complex_dir,
        "all_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate curated BFS-verified DungeonMaps.")
    parser.add_argument("--output-root", type=str, default="DungeonMaps/generated")
    parser.add_argument("--num-hybrid", type=int, default=40)
    parser.add_argument("--num-complex", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    res = generate_dataset(
        output_root=args.output_root,
        num_hybrid=args.num_hybrid,
        num_complex=args.num_complex,
        base_seed=args.seed,
    )
    print(f"Generated {res['hybrid_count']} hybrid_gen + {res['complex_count']} complex_gen maps (all_verified={res['all_verified']})")


if __name__ == "__main__":
    main()
