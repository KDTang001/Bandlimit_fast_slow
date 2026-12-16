"""ProcTHOR-10K floorplan ingestion and multi-layer physical/semantic rasterizer.

Pure numpy + PIL + scipy.ndimage implementation (zero ``prior`` or ``shapely``
dependencies) producing 4 spatially aligned 2D maps per house:
1. ``occupancy``: uint8 IR2-compatible grid (127=wall, 195=free, 208=25x25 start)
2. ``room_type_grid``: uint8 semantic room category IDs (0..7)
3. ``rf_shield_grid``: float32 per-cell RF attenuation weights along walls/partitions
4. ``hazard_grid``: uint8 traversability hazards (0=safe, 1=debris_slow, 2=heavy_only)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from maps.dungeon_generator import (
    FREE_VAL,
    START_PATCH_SIZE,
    START_VAL,
    WALL_VAL,
    verify_map_bfs,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

ROOM_ID_TO_NAME: Dict[int, str] = {
    0: "WALL",
    1: "CORRIDOR",
    2: "LIVING_HALL",
    3: "KITCHEN",
    4: "BEDROOM",
    5: "BATHROOM",
    6: "OFFICE_STUDY",
    7: "UTILITY_STORAGE",
}
ROOM_TYPE_IDS: Dict[str, int] = {
    "WALL": 0,
    "CORRIDOR": 1,
    "LIVING_HALL": 2,
    "LIVING": 2,
    "KITCHEN": 3,
    "BEDROOM": 4,
    "BATHROOM": 5,
    "OFFICE_STUDY": 6,
    "STUDY_OFFICE": 6,
    "UTILITY_STORAGE": 7,
}


def canonicalize_room_type(name: str) -> str:
    """Normalize room type names and legacy aliases to canonical ROOM_ID_TO_NAME keys."""
    key = str(name or "").strip().upper()
    if key in ROOM_TYPE_IDS:
        return ROOM_ID_TO_NAME[ROOM_TYPE_IDS[key]]
    return key

HAZARD_SAFE: int = 0
HAZARD_DEBRIS_SLOW: int = 1
HAZARD_HEAVY_ONLY: int = 2

# Plausible floor obstacle footprints (width_m, depth_m)
_FURNITURE_FOOTPRINTS_M: Dict[str, Tuple[float, float]] = {
    "bed": (1.40, 1.75),
    "sofa": (1.55, 0.78),
    "diningtable": (1.25, 0.80),
    "countertop": (1.15, 0.62),
    "fridge": (0.72, 0.72),
    "desk": (1.05, 0.58),
    "dresser": (0.95, 0.45),
    "tvstand": (1.05, 0.42),
    "shelving": (0.85, 0.40),
    "shelf": (0.85, 0.40),
    "coffeetable": (0.80, 0.50),
    "sidetable": (0.50, 0.50),
    "ottoman": (0.60, 0.60),
    "armchair": (0.72, 0.72),
    "washingmachine": (0.68, 0.68),
    "clothesdryer": (0.68, 0.68),
    "toilet": (0.48, 0.60),
    "sink": (0.55, 0.48),
    "safe": (0.50, 0.50),
}

_STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
_STRUCT8 = np.ones((3, 3), dtype=np.int32)


@dataclass
class ProcTHORBuilding:
    """Normalized multi-layer 2D indoor floorplan derived from ProcTHOR-10K."""

    house_id: str
    split: str
    occupancy: np.ndarray
    room_type_grid: np.ndarray
    rf_shield_grid: np.ndarray
    hazard_grid: np.ndarray
    start_position: Tuple[int, int]
    num_rooms: int
    map_h: int
    map_w: int


def map_procthor_room_type(room_type: str) -> int:
    """Map a ProcTHOR or indoor roomType string into canonical ROOM_TYPE_IDS (0..7)."""
    norm = "".join(ch for ch in str(room_type or "").strip().lower() if ch.isalnum())
    if not norm or norm in {"wall", "unknown", "none", "exterior"}:
        return ROOM_TYPE_IDS["WALL"]
    if any(k in norm for k in ("corridor", "hallway", "hall", "foyer", "entryway", "vestibule", "lobby", "passage")):
        return ROOM_TYPE_IDS["CORRIDOR"]
    if any(k in norm for k in ("living", "dining", "family", "lounge")):
        return ROOM_TYPE_IDS["LIVING_HALL"]
    if any(k in norm for k in ("kitchen", "pantry")):
        return ROOM_TYPE_IDS["KITCHEN"]
    if any(k in norm for k in ("bedroom", "dorm", "guestroom")):
        return ROOM_TYPE_IDS["BEDROOM"]
    if any(k in norm for k in ("bath", "restroom", "toilet", "washroom", "powder")):
        return ROOM_TYPE_IDS["BATHROOM"]
    if any(k in norm for k in ("office", "study", "library", "den", "studio")):
        return ROOM_TYPE_IDS["OFFICE_STUDY"]
    if any(k in norm for k in ("utility", "storage", "garage", "laundry", "closet", "basement", "mudroom", "boiler", "mechanical")):
        return ROOM_TYPE_IDS["UTILITY_STORAGE"]
    return ROOM_TYPE_IDS["LIVING_HALL"]


def _stable_seed(seed: int, house_id: str, split: str) -> int:
    token = f"{seed}:{split}:{house_id}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:8], "little")


def _extract_wall_endpoints(wall: Dict[str, Any]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Extract ordered 2D floor endpoints (x0, z0), (x1, z1) from wall polygon."""
    poly = wall.get("polygon", [])
    if not isinstance(poly, list) or len(poly) < 2:
        return None
    ys = [float(pt.get("y", 0.0)) for pt in poly]
    min_y = min(ys)
    floor_pts = [pt for pt, yv in zip(poly, ys) if yv <= min_y + 0.05]
    candidates = floor_pts if len(floor_pts) >= 2 else poly

    unique_pts: List[Tuple[float, float]] = []
    seen = set()
    for pt in candidates:
        key = (round(float(pt["x"]), 4), round(float(pt["z"]), 4))
        if key not in seen:
            seen.add(key)
            unique_pts.append((float(pt["x"]), float(pt["z"])))
    if len(unique_pts) < 2:
        return None
    return unique_pts[0], unique_pts[1]


def _canonical_seg_key(
    p0: Tuple[float, float], p1: Tuple[float, float]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    a = (round(p0[0], 2), round(p0[1], 2))
    b = (round(p1[0], 2), round(p1[1], 2))
    return (a, b) if a <= b else (b, a)


def _match_furniture_size(obj: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    raw_id = str(obj.get("id", "")).split("|")[0]
    asset_id = str(obj.get("assetId", ""))
    for src in (raw_id, asset_id):
        norm = "".join(ch for ch in src.lower() if ch.isalnum())
        if not norm:
            continue
        for key, dims in _FURNITURE_FOOTPRINTS_M.items():
            if norm.startswith(key):
                return dims
    return None


def _draw_filled_poly(mask_shape: Tuple[int, int], pts: Sequence[Tuple[float, float]]) -> np.ndarray:
    img = Image.new("L", (mask_shape[1], mask_shape[0]), 0)
    draw = ImageDraw.Draw(img)
    draw.polygon([(float(x), float(y)) for x, y in pts], fill=1)
    return np.asarray(img, dtype=np.uint8) > 0


def _rasterize_rooms_and_bbox(
    house: Dict[str, Any], target_size: int
) -> Optional[Dict[str, Any]]:
    rooms = house.get("rooms", [])
    if not isinstance(rooms, list) or len(rooms) == 0:
        return None

    all_x: List[float] = []
    all_z: List[float] = []
    parsed_rooms: List[Dict[str, Any]] = []
    for idx, r in enumerate(rooms):
        poly = r.get("floorPolygon", [])
        if not isinstance(poly, list) or len(poly) < 3:
            continue
        pts = [(float(pt["x"]), float(pt["z"])) for pt in poly]
        for x, z in pts:
            all_x.append(x)
            all_z.append(z)
        rid = str(r.get("id", f"room|{idx}"))
        rtype_id = map_procthor_room_type(r.get("roomType", "LivingRoom"))
        if rtype_id == ROOM_TYPE_IDS["WALL"]:
            rtype_id = ROOM_TYPE_IDS["LIVING"]
        parsed_rooms.append({"idx": idx, "id": rid, "rtype": rtype_id, "pts": pts})

    if not parsed_rooms or not all_x:
        return None

    min_x, max_x = min(all_x), max(all_x)
    min_z, max_z = min(all_z), max(all_z)
    span_x = max_x - min_x
    span_z = max_z - min_z
    if span_x <= 0.5 or span_z <= 0.5:
        return None

    margin = 20 if target_size <= 550 else 28
    usable = float(target_size - 2 * margin)
    if usable <= 64.0:
        return None
    px_per_m = usable / max(span_x, span_z)
    cx_w = 0.5 * (min_x + max_x)
    cz_w = 0.5 * (min_z + max_z)
    c_px = 0.5 * float(target_size - 1)

    def world_to_px(wx: float, wz: float) -> Tuple[float, float]:
        return c_px + (wx - cx_w) * px_per_m, c_px + (wz - cz_w) * px_per_m

    room_union_img = Image.new("L", (target_size, target_size), 0)
    room_type_img = Image.new("L", (target_size, target_size), ROOM_TYPE_IDS["WALL"])
    room_idx_img = Image.new("I", (target_size, target_size), -1)

    draw_union = ImageDraw.Draw(room_union_img)
    draw_rtype = ImageDraw.Draw(room_type_img)
    draw_ridx = ImageDraw.Draw(room_idx_img)

    room_by_id: Dict[str, Dict[str, Any]] = {}
    for r in parsed_rooms:
        pts_px = [world_to_px(x, z) for x, z in r["pts"]]
        r["pts_px"] = pts_px
        draw_union.polygon(pts_px, fill=1)
        draw_rtype.polygon(pts_px, fill=int(r["rtype"]))
        draw_ridx.polygon(pts_px, fill=int(r["idx"]))
        room_by_id[r["id"]] = r

    room_union = np.asarray(room_union_img, dtype=np.uint8) > 0
    room_type_grid = np.asarray(room_type_img, dtype=np.uint8)
    room_idx_grid = np.asarray(room_idx_img, dtype=np.int32)

    return {
        "parsed_rooms": parsed_rooms,
        "room_by_id": room_by_id,
        "room_union": room_union,
        "room_type_grid": room_type_grid,
        "room_idx_grid": room_idx_grid,
        "px_per_m": px_per_m,
        "world_to_px": world_to_px,
    }


def _draw_walls_and_rf(
    house: Dict[str, Any],
    room_info: Dict[str, Any],
    target_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Dict[str, Any]], int]:
    walls_raw = house.get("walls", [])
    room_by_id = room_info["room_by_id"]
    px_per_m = room_info["px_per_m"]
    world_to_px = room_info["world_to_px"]

    wall_t = 7 if target_size <= 550 else 9
    wall_t = max(6, min(11, max(wall_t, int(round(0.22 * px_per_m)))))
    if wall_t % 2 == 0:
        wall_t += 1

    walls_by_id: Dict[str, Dict[str, Any]] = {}
    seg_groups: Dict[Tuple[Tuple[float, float], Tuple[float, float]], List[Dict[str, Any]]] = {}

    for w in walls_raw:
        wid = str(w.get("id", ""))
        endpoints = _extract_wall_endpoints(w)
        if endpoints is None:
            continue
        p0, p1 = endpoints
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-4:
            continue
        rec = {
            "wall": w,
            "p0": p0,
            "p1": p1,
            "empty": bool(w.get("empty", False)),
            "room_id": str(w.get("roomId", "")),
            "seg_key": _canonical_seg_key(p0, p1),
        }
        if wid:
            walls_by_id[wid] = rec
        seg_groups.setdefault(rec["seg_key"], []).append(rec)

    wall_img = Image.new("L", (target_size, target_size), 0)
    draw_wall = ImageDraw.Draw(wall_img)
    rf_grid = np.zeros((target_size, target_size), dtype=np.float32)

    # Track unique physical segments (don't draw segments marked empty by either side)
    joint_r = wall_t // 2
    for seg_key, group in seg_groups.items():
        if any(rec["empty"] for rec in group):
            continue
        rep = group[0]
        ax, ay = world_to_px(*rep["p0"])
        bx, by = world_to_px(*rep["p1"])
        draw_wall.line([(ax, ay), (bx, by)], fill=1, width=wall_t)
        for jx, jy in ((ax, ay), (bx, by)):
            draw_wall.ellipse(
                [jx - joint_r, jy - joint_r, jx + joint_r, jy + joint_r],
                fill=1,
            )

        # Determine wall RF attenuation weight from adjacent room types + deterministic concrete partitions
        adj_types = {
            room_by_id[rec["room_id"]]["rtype"]
            for rec in group
            if rec["room_id"] in room_by_id
        }
        if ROOM_TYPE_IDS["UTILITY_STORAGE"] in adj_types:
            w_weight = 4.0
        elif ROOM_TYPE_IDS["BATHROOM"] in adj_types or ROOM_TYPE_IDS["KITCHEN"] in adj_types:
            w_weight = 2.5
        elif len(group) >= 2 and rng.random() < 0.30:
            # Structural interior concrete partition in multi-room house
            w_weight = 3.2
        else:
            w_weight = 1.0

        seg_img = Image.new("L", (target_size, target_size), 0)
        seg_draw = ImageDraw.Draw(seg_img)
        seg_draw.line([(ax, ay), (bx, by)], fill=1, width=wall_t)
        seg_mask = np.asarray(seg_img, dtype=np.uint8) > 0
        rf_grid[seg_mask] = np.maximum(rf_grid[seg_mask], np.float32(w_weight))

    wall_mask = np.asarray(wall_img, dtype=np.uint8) > 0
    # Ensure every drawn wall pixel has >= 1.0 RF weight for CommChannel wall crossing detection
    rf_grid[wall_mask] = np.maximum(rf_grid[wall_mask], np.float32(1.0))

    # Boost RF shielding on wall pixels bordering utility/wet/kitchen rooms directly from room geometry
    base_rtype = room_info["room_type_grid"]
    border_iters = max(2, wall_t // 2 + 1)
    for rtype_name, weight in (
        ("UTILITY_STORAGE", 4.0),
        ("BATHROOM", 2.5),
        ("KITCHEN", 2.5),
    ):
        rmask = base_rtype == ROOM_TYPE_IDS[rtype_name]
        if np.any(rmask):
            adj_wall = ndimage.binary_dilation(rmask, structure=_STRUCT8, iterations=border_iters) & wall_mask
            rf_grid[adj_wall] = np.maximum(rf_grid[adj_wall], np.float32(weight))

    # Subtle halo adjacent to heavy masonry/utility walls (< 1.0 so not counted as extra wall crossing)
    heavy_walls = rf_grid >= 2.4
    if np.any(heavy_walls):
        halo = ndimage.binary_dilation(heavy_walls, structure=_STRUCT8, iterations=2) & (~wall_mask)
        rf_grid[halo] = np.maximum(rf_grid[halo], np.float32(0.25))

    return wall_mask, rf_grid, np.zeros_like(wall_mask, dtype=bool), walls_by_id, wall_t


def _carve_doorways(
    house: Dict[str, Any],
    occupancy: np.ndarray,
    room_type_grid: np.ndarray,
    rf_grid: np.ndarray,
    room_info: Dict[str, Any],
    walls_by_id: Dict[str, Dict[str, Any]],
    wall_t: int,
) -> List[Dict[str, Any]]:
    room_union = room_info["room_union"]
    room_by_id = room_info["room_by_id"]
    px_per_m = room_info["px_per_m"]
    world_to_px = room_info["world_to_px"]

    # Never punch through exterior walls into outer void
    filled_house = ndimage.binary_fill_holes(room_union)
    interior_safe = ndimage.binary_erosion(filled_house, structure=_STRUCT8, iterations=3)

    carved_doors: List[Dict[str, Any]] = []
    cut_depth = float(wall_t) * 0.5 + 4.5

    for door in house.get("doors", []):
        r0 = door.get("room0")
        r1 = door.get("room1")
        if r0 is not None and r1 is not None:
            if r0 == r1 or r0 not in room_by_id or r1 not in room_by_id:
                continue

        w_rec = walls_by_id.get(str(door.get("wall0", ""))) or walls_by_id.get(str(door.get("wall1", "")))
        if w_rec is None:
            continue

        p0, p1 = w_rec["p0"], w_rec["p1"]
        seg_len_m = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg_len_m < 0.3:
            continue
        ux = (p1[0] - p0[0]) / seg_len_m
        uz = (p1[1] - p0[1]) / seg_len_m

        hole = door.get("holePolygon", [])
        if isinstance(hole, list) and len(hole) >= 2:
            xs_h = [float(pt["x"]) for pt in hole]
            lo, hi = min(xs_h), max(xs_h)
            center_t = 0.5 * (lo + hi)
            raw_width_m = max(0.5, hi - lo)
        else:
            asset_pos = door.get("assetPosition", {})
            center_t = float(asset_pos.get("x", 0.5 * seg_len_m))
            raw_width_m = 1.0

        center_t = float(np.clip(center_t, 0.0, seg_len_m))
        cx_w = p0[0] + center_t * ux
        cz_w = p0[1] + center_t * uz
        cx_px, cy_px = world_to_px(cx_w, cz_w)

        ax_px, ay_px = world_to_px(*p0)
        bx_px, by_px = world_to_px(*p1)
        seg_len_px = math.hypot(bx_px - ax_px, by_px - ay_px)
        if seg_len_px < 4.0:
            continue
        ux_px = (bx_px - ax_px) / seg_len_px
        uz_px = (by_px - ay_px) / seg_len_px
        nx_px = -uz_px
        nz_px = ux_px

        raw_door_px = raw_width_m * px_per_m
        # Normalize every doorway to >= 24 px open throat (guaranteeing >= 20 px clear passability),
        # while capping at 32 px so doorways remain clean topological bottlenecks (< 36 px).
        target_door_px = max(24.0, min(32.0, raw_door_px))
        half_open = 0.5 * target_door_px

        # Keep center away from wall endpoints when wall is wide enough, without shrinking below 22 px
        if seg_len_px >= target_door_px + 4.0:
            proj = (cx_px - ax_px) * ux_px + (cy_px - ay_px) * uz_px
            proj_clamped = float(np.clip(proj, half_open + 2.0, seg_len_px - half_open - 2.0))
            cx_px = ax_px + proj_clamped * ux_px
            cy_px = ay_px + proj_clamped * uz_px

        # Carve doorway rectangle and verify >= 20 px clearance at throat center
        for extra in (0.0, 2.0, 4.0):
            h_cur = half_open + extra
            p_a = (cx_px - h_cur * ux_px, cy_px - h_cur * uz_px)
            p_b = (cx_px + h_cur * ux_px, cy_px + h_cur * uz_px)
            quad = [
                (p_a[0] - cut_depth * nx_px, p_a[1] - cut_depth * nz_px),
                (p_b[0] - cut_depth * nx_px, p_b[1] - cut_depth * nz_px),
                (p_b[0] + cut_depth * nx_px, p_b[1] + cut_depth * nz_px),
                (p_a[0] + cut_depth * nx_px, p_a[1] + cut_depth * nz_px),
            ]
            door_mask = _draw_filled_poly(occupancy.shape, quad) & interior_safe
            if not np.any(door_mask):
                break
            occupancy[door_mask] = FREE_VAL
            rf_grid[door_mask] = np.float32(0.0)
            room_type_grid[door_mask & (room_type_grid == ROOM_TYPE_IDS["WALL"])] = ROOM_TYPE_IDS["CORRIDOR"]

            # Check local EDT at doorway center
            ix = int(np.clip(round(cx_px), 0, occupancy.shape[1] - 1))
            iy = int(np.clip(round(cy_px), 0, occupancy.shape[0] - 1))
            y0_w, y1_w = max(0, iy - 28), min(occupancy.shape[0], iy + 29)
            x0_w, x1_w = max(0, ix - 28), min(occupancy.shape[1], ix + 29)
            local_edt = ndimage.distance_transform_edt(occupancy[y0_w:y1_w, x0_w:x1_w] != WALL_VAL)
            if float(local_edt[iy - y0_w, ix - x0_w]) >= 10.5:
                break

        carved_doors.append(
            {
                "id": str(door.get("id", f"door_{len(carved_doors)}")),
                "room0": str(r0) if r0 is not None else "",
                "room1": str(r1) if r1 is not None else "",
                "center_px": (float(cx_px), float(cy_px)),
                "mask": door_mask,
                "u_px": (float(ux_px), float(uz_px)),
                "n_px": (float(nx_px), float(nz_px)),
            }
        )

    return carved_doors


def _select_start_position(
    house: Dict[str, Any],
    occupancy: np.ndarray,
    room_type_grid: np.ndarray,
    room_info: Dict[str, Any],
) -> Optional[Tuple[int, int]]:
    h, w = occupancy.shape
    half_p = START_PATCH_SIZE // 2
    free_mask = occupancy == FREE_VAL
    if not np.any(free_mask):
        return None

    edt = ndimage.distance_transform_edt(free_mask)
    # Require >= 14.5 px to walls, and explicitly verify the 27x27 box around (sx, sy) is all FREE_VAL
    erode_box = ndimage.binary_erosion(free_mask, structure=np.ones((START_PATCH_SIZE + 2, START_PATCH_SIZE + 2), dtype=bool))
    valid_centers = erode_box & (edt >= 14.0)
    if not np.any(valid_centers):
        valid_centers = ndimage.binary_erosion(
            free_mask, structure=np.ones((START_PATCH_SIZE, START_PATCH_SIZE), dtype=bool)
        )
    if not np.any(valid_centers):
        return None

    # Keep inside largest connected walkable component
    lbls, _ = ndimage.label(free_mask, structure=_STRUCT4)
    counts = np.bincount(lbls.ravel())
    counts[0] = 0
    if len(counts) <= 1:
        return None
    main_lbl = int(np.argmax(counts))
    valid_centers = valid_centers & (lbls == main_lbl)
    if not np.any(valid_centers):
        return None

    # 1. Try house metadata agent position if it lies inside a valid open spot
    meta_pos = house.get("metadata", {}).get("agent", {}).get("position")
    if isinstance(meta_pos, dict) and "x" in meta_pos and "z" in meta_pos:
        ax_px, ay_px = room_info["world_to_px"](float(meta_pos["x"]), float(meta_pos["z"]))
        ys, xs = np.nonzero(valid_centers)
        d2 = (xs - ax_px) ** 2 + (ys - ay_px) ** 2
        best_idx = int(np.argmin(d2))
        if float(d2[best_idx]) <= (3.0 * room_info["px_per_m"]) ** 2:
            return int(xs[best_idx]), int(ys[best_idx])

    # 2. Prefer LIVING or CORRIDOR room center with largest clearance
    spine_centers = valid_centers & (
        (room_type_grid == ROOM_TYPE_IDS["LIVING"]) | (room_type_grid == ROOM_TYPE_IDS["CORRIDOR"])
    )
    target_mask = spine_centers if np.any(spine_centers) else valid_centers
    masked_edt = np.where(target_mask, edt, -1.0)
    sy, sx = np.unravel_index(int(np.argmax(masked_edt)), occupancy.shape)
    if sx - half_p < 0 or sx + half_p >= w or sy - half_p < 0 or sy + half_p >= h:
        return None
    return int(sx), int(sy)


def _place_furniture_obstacles(
    house: Dict[str, Any],
    occupancy: np.ndarray,
    room_type_grid: np.ndarray,
    rf_grid: np.ndarray,
    room_info: Dict[str, Any],
    carved_doors: List[Dict[str, Any]],
    start_xy: Tuple[int, int],
) -> None:
    h, w = occupancy.shape
    px_per_m = room_info["px_per_m"]
    world_to_px = room_info["world_to_px"]

    # Generous exclusion mask >= 26 px around every doorway center and start patch
    yy, xx = np.ogrid[:h, :w]
    exclusion = np.zeros((h, w), dtype=bool)
    sx, sy = start_xy
    exclusion |= ((xx - sx) ** 2 + (yy - sy) ** 2) <= (28.0 ** 2)
    for d in carved_doors:
        dx, dy = d["center_px"]
        exclusion |= ((xx - dx) ** 2 + (yy - dy) ** 2) <= (28.0 ** 2)
        exclusion |= ndimage.binary_dilation(d["mask"], structure=_STRUCT8, iterations=12)

    for obj in house.get("objects", []):
        dims_m = _match_furniture_size(obj)
        if dims_m is None:
            continue
        pos = obj.get("position", {})
        if "x" not in pos or "z" not in pos:
            continue
        cx, cy = world_to_px(float(pos["x"]), float(pos["z"]))
        rot_deg = float(obj.get("rotation", {}).get("y", 0.0))
        theta = math.radians(rot_deg)

        hw = max(4.0, min(28.0, 0.42 * dims_m[0] * px_per_m))
        hd = max(4.0, min(28.0, 0.42 * dims_m[1] * px_per_m))
        c_t, s_t = math.cos(theta), math.sin(theta)
        corners = []
        for lx, lz in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)):
            corners.append((cx + lx * c_t - lz * s_t, cy + lx * s_t + lz * c_t))

        xs_c = [p[0] for p in corners]
        ys_c = [p[1] for p in corners]
        x0 = max(1, int(math.floor(min(xs_c))) - 22)
        x1 = min(w - 1, int(math.ceil(max(xs_c))) + 23)
        y0 = max(1, int(math.floor(min(ys_c))) - 22)
        y1 = min(h - 1, int(math.ceil(max(ys_c))) + 23)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue

        local_corners = [(px - x0, py - y0) for px, py in corners]
        obs_local = _draw_filled_poly((y1 - y0, x1 - x0), local_corners)
        obs_local &= occupancy[y0:y1, x0:x1] == FREE_VAL
        if int(np.count_nonzero(obs_local)) < 12:
            continue
        if np.any(obs_local & exclusion[y0:y1, x0:x1]):
            continue

        # Local connectivity + clearance guard: never split room, trap pockets, or pinch passage < 14 px
        win_free_before = occupancy[y0:y1, x0:x1] != WALL_VAL
        win_free_after = win_free_before & (~obs_local)
        if not np.any(win_free_after):
            continue
        _, n_before = ndimage.label(win_free_before, structure=_STRUCT4)
        _, n_after = ndimage.label(win_free_after, structure=_STRUCT4)
        if n_after > n_before:
            continue

        wide_before = ndimage.distance_transform_edt(win_free_before) >= 7.0
        wide_after = ndimage.distance_transform_edt(win_free_after) >= 7.0
        _, nw_before = ndimage.label(wide_before, structure=_STRUCT4)
        _, nw_after = ndimage.label(wide_after, structure=_STRUCT4)
        if not np.any(wide_after) or nw_after > nw_before:
            continue

        occupancy[y0:y1, x0:x1][obs_local] = WALL_VAL
        room_type_grid[y0:y1, x0:x1][obs_local] = ROOM_TYPE_IDS["WALL"]
        rf_grid[y0:y1, x0:x1][obs_local] = np.maximum(rf_grid[y0:y1, x0:x1][obs_local], np.float32(0.5))


def _place_hazards(
    occupancy: np.ndarray,
    room_type_grid: np.ndarray,
    room_info: Dict[str, Any],
    carved_doors: List[Dict[str, Any]],
    start_xy: Tuple[int, int],
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    h, w = occupancy.shape
    hazard = np.zeros((h, w), dtype=np.uint8)
    walkable = occupancy != WALL_VAL
    total_walkable = int(np.count_nonzero(walkable))
    if total_walkable == 0:
        return None

    sx, sy = start_xy
    yy, xx = np.ogrid[:h, :w]
    start_safe_zone = ((xx - sx) ** 2 + (yy - sy) ** 2) <= (30.0 ** 2)

    corr_living = (room_type_grid == ROOM_TYPE_IDS["CORRIDOR"]) | (room_type_grid == ROOM_TYPE_IDS["LIVING"])
    corr_living_walkable = corr_living & walkable
    corr_living_count = int(np.count_nonzero(corr_living_walkable))
    room_by_id = room_info["room_by_id"]

    # Score candidate doors for heavy_only (prefer peripheral/utility/bath/bedroom leaves)
    door_candidates: List[Tuple[int, int, Dict[str, Any], np.ndarray]] = []
    for d_idx, d in enumerate(carved_doors):
        mask = d["mask"] & walkable & (~start_safe_zone)
        if int(np.count_nonzero(mask)) < 20:
            continue
        # Dilate 1 px along walkable to prevent diagonal corner bypass by 4/8-neighbor agents
        seal_mask = ndimage.binary_dilation(mask, structure=_STRUCT8, iterations=1) & walkable & (~start_safe_zone)
        r0 = room_by_id.get(d["room0"], {})
        r1 = room_by_id.get(d["room1"], {})
        types = {r0.get("rtype", 0), r1.get("rtype", 0)}
        prio = 0
        if ROOM_TYPE_IDS["UTILITY_STORAGE"] in types:
            prio += 40
        if ROOM_TYPE_IDS["BATHROOM"] in types:
            prio += 30
        if ROOM_TYPE_IDS["KITCHEN"] in types:
            prio += 15
        if ROOM_TYPE_IDS["BEDROOM"] in types:
            prio += 10
        if ROOM_TYPE_IDS["CORRIDOR"] in types and len(types) == 1:
            prio -= 30
        door_candidates.append((prio, d_idx, d, seal_mask))

    # Shuffle ties deterministically, then sort by priority descending
    rng.shuffle(door_candidates)
    door_candidates.sort(key=lambda item: item[0], reverse=True)

    used_door_indices: set = set()
    # 1. Place HAZARD_HEAVY_ONLY on 1 (or up to 2 on >=7 room houses) non-backbone leaf doorway(s)
    max_heavy_doors = 2 if len(room_by_id) >= 7 else 1
    placed_heavy_doors = 0
    for _, d_idx, _, seal_mask in door_candidates:
        if placed_heavy_doors >= max_heavy_doors:
            break
        trial = hazard.copy()
        trial[seal_mask] = HAZARD_HEAVY_ONLY
        scout_ok_mask = walkable & (trial != HAZARD_HEAVY_ONLY)
        lbls, _ = ndimage.label(scout_ok_mask, structure=_STRUCT4)
        s_lbl = int(lbls[sy, sx])
        if s_lbl <= 0:
            continue
        scout_comp = lbls == s_lbl
        scout_frac = float(np.count_nonzero(scout_comp)) / float(total_walkable)
        if scout_frac < 0.70:
            continue
        if corr_living_count > 0:
            corr_reach = float(np.count_nonzero(corr_living_walkable & scout_comp)) / float(corr_living_count)
            if corr_reach < 0.88:
                continue
        hazard = trial
        used_door_indices.add(d_idx)
        placed_heavy_doors += 1

    # Fallback if every doorway was a major backbone cut: place heavy_only in a peripheral room corner pocket
    if int(np.count_nonzero(hazard == HAZARD_HEAVY_ONLY)) == 0:
        edt = ndimage.distance_transform_edt(walkable)
        cand_mask = walkable & (~start_safe_zone) & (edt <= 14.0) & (~corr_living)
        if not np.any(cand_mask):
            cand_mask = walkable & (~start_safe_zone) & (edt <= 14.0)
        ys, xs = np.nonzero(cand_mask)
        if len(xs) > 0:
            # Pick point farthest from start_xy
            d2 = (xs - sx) ** 2 + (ys - sy) ** 2
            far_idx = int(np.argmax(d2))
            fx, fy = int(xs[far_idx]), int(ys[far_idx])
            pocket = walkable & (~start_safe_zone) & (((xx - fx) ** 2 + (yy - fy) ** 2) <= (12.0 ** 2))
            trial = hazard.copy()
            trial[pocket] = HAZARD_HEAVY_ONLY
            scout_ok_mask = walkable & (trial != HAZARD_HEAVY_ONLY)
            lbls, _ = ndimage.label(scout_ok_mask, structure=_STRUCT4)
            s_lbl = int(lbls[sy, sx])
            if s_lbl > 0 and float(np.count_nonzero(lbls == s_lbl)) / float(total_walkable) >= 0.70:
                hazard = trial

    # 2. Place HAZARD_DEBRIS_SLOW on 1-2 remaining interior doorways (passable by all roles at 0.5x speed)
    debris_placed = 0
    for d_idx, d in enumerate(carved_doors):
        if d_idx in used_door_indices:
            continue
        debris_mask = d["mask"] & walkable & (~start_safe_zone) & (hazard == HAZARD_SAFE)
        if int(np.count_nonzero(debris_mask)) < 16:
            continue
        hazard[debris_mask] = HAZARD_DEBRIS_SLOW
        debris_placed += 1
        if debris_placed >= (2 if len(room_by_id) >= 7 else 1):
            break

    # Fallback debris strip inside a non-start walkable region if all doorways were used
    if int(np.count_nonzero(hazard == HAZARD_DEBRIS_SLOW)) == 0:
        cand = walkable & (~start_safe_zone) & (hazard == HAZARD_SAFE)
        ys, xs = np.nonzero(cand)
        if len(xs) > 0:
            pick = int(rng.integers(0, len(xs)))
            px, py = int(xs[pick]), int(ys[pick])
            patch = cand & (((xx - px) ** 2 + (yy - py) ** 2) <= (10.0 ** 2))
            hazard[patch] = HAZARD_DEBRIS_SLOW

    # Strictly enforce zero hazards on walls or start patch
    hazard[~walkable] = HAZARD_SAFE
    hazard[occupancy == START_VAL] = HAZARD_SAFE
    hazard[start_safe_zone] = HAZARD_SAFE
    return hazard


def rasterize_procthor_house(
    house: Dict[str, Any],
    target_size: Optional[int] = 500,
    seed: int = 0,
    split: str = "custom",
    house_id: Optional[str] = None,
) -> Optional[ProcTHORBuilding]:
    """Rasterize and validate a single ProcTHOR-10K house JSON dict.

    Returns ``None`` if geometry, aspect ratio, doorway passability, start patch,
    or ``verify_map_bfs`` fails.
    """
    if not isinstance(house, dict):
        return None
    rooms = house.get("rooms", [])
    if not isinstance(rooms, list) or len(rooms) == 0:
        return None

    resolved_size = (500 if len(rooms) <= 6 else 800) if target_size is None else int(target_size)
    if resolved_size < 128:
        return None

    if house_id is None:
        raw_id = house.get("id")
        if raw_id:
            house_id = str(raw_id)
        else:
            spec_id = str(house.get("metadata", {}).get("roomSpecId", "house"))
            sig = hashlib.sha1(json.dumps(rooms, sort_keys=True).encode("utf-8")).hexdigest()[:8]
            house_id = f"{split}_{spec_id}_{sig}"

    rng = np.random.default_rng(_stable_seed(seed, house_id, split))

    room_info = _rasterize_rooms_and_bbox(house, resolved_size)
    if room_info is None:
        return None

    room_union = room_info["room_union"]
    room_type_grid = room_info["room_type_grid"].copy()

    occupancy = np.full((resolved_size, resolved_size), WALL_VAL, dtype=np.uint8)
    occupancy[room_union] = FREE_VAL
    room_type_grid[~room_union] = ROOM_TYPE_IDS["WALL"]

    wall_mask, rf_grid, _, walls_by_id, wall_t = _draw_walls_and_rf(
        house=house, room_info=room_info, target_size=resolved_size, rng=rng
    )
    occupancy[wall_mask] = WALL_VAL
    room_type_grid[wall_mask] = ROOM_TYPE_IDS["WALL"]

    carved_doors = _carve_doorways(
        house=house,
        occupancy=occupancy,
        room_type_grid=room_type_grid,
        rf_grid=rf_grid,
        room_info=room_info,
        walls_by_id=walls_by_id,
        wall_t=wall_t,
    )

    start_xy = _select_start_position(
        house=house,
        occupancy=occupancy,
        room_type_grid=room_type_grid,
        room_info=room_info,
    )
    if start_xy is None:
        return None

    _place_furniture_obstacles(
        house=house,
        occupancy=occupancy,
        room_type_grid=room_type_grid,
        rf_grid=rf_grid,
        room_info=room_info,
        carved_doors=carved_doors,
        start_xy=start_xy,
    )

    sx, sy = start_xy
    half_p = START_PATCH_SIZE // 2
    # Guarantee clean 25x25 START_VAL patch (625 px) inside free space
    if not np.all(occupancy[sy - half_p : sy + half_p + 1, sx - half_p : sx + half_p + 1] == FREE_VAL):
        return None
    occupancy[sy - half_p : sy + half_p + 1, sx - half_p : sx + half_p + 1] = START_VAL

    ok, _ = verify_map_bfs(occupancy)
    if not ok:
        return None

    # Also ensure every parsed room retains reachable walkable interior pixels (no vanished/sealed rooms)
    room_idx_grid = room_info["room_idx_grid"]
    walkable = occupancy != WALL_VAL
    for r in room_info["parsed_rooms"]:
        if int(np.count_nonzero(walkable & (room_idx_grid == r["idx"]))) < 25:
            return None

    hazard_grid = _place_hazards(
        occupancy=occupancy,
        room_type_grid=room_type_grid,
        room_info=room_info,
        carved_doors=carved_doors,
        start_xy=start_xy,
        rng=rng,
    )
    if hazard_grid is None:
        return None

    return ProcTHORBuilding(
        house_id=house_id,
        split=split,
        occupancy=occupancy.astype(np.uint8),
        room_type_grid=room_type_grid.astype(np.uint8),
        rf_shield_grid=rf_grid.astype(np.float32),
        hazard_grid=hazard_grid.astype(np.uint8),
        start_position=(int(sx), int(sy)),
        num_rooms=len(room_info["parsed_rooms"]),
        map_h=resolved_size,
        map_w=resolved_size,
    )


def _resolve_dir(path_str: str, fallback_to_project: bool = True) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists() or not fallback_to_project:
        return p
    cand = _PROJECT_ROOT / p
    if cand.exists():
        return cand
    return p


def _cache_filenames(split: str, seed: int, target_size: Optional[int]) -> Tuple[str, str]:
    suffix = ""
    if seed != 0:
        suffix += f"_seed{seed}"
    if target_size is not None:
        suffix += f"_sz{int(target_size)}"
    return f"{split}{suffix}.npz", f"{split}{suffix}_meta.json"


def _save_pool_cache(
    cache_dir: Path,
    split: str,
    seed: int,
    target_size: Optional[int],
    buildings: List[ProcTHORBuilding],
    scanned_lines: int,
    min_rooms_scanned: int,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_name, meta_name = _cache_filenames(split, seed, target_size)
    npz_path = cache_dir / npz_name
    meta_path = cache_dir / meta_name
    tmp_npz = cache_dir / f"{npz_name}.tmp.npz"
    tmp_meta = cache_dir / f"{meta_name}.tmp"

    arrays: Dict[str, np.ndarray] = {}
    records: List[Dict[str, Any]] = []
    for i, b in enumerate(buildings):
        prefix = f"h_{i:05d}"
        arrays[f"{prefix}_occ"] = b.occupancy.astype(np.uint8)
        arrays[f"{prefix}_room"] = b.room_type_grid.astype(np.uint8)
        arrays[f"{prefix}_rf"] = b.rf_shield_grid.astype(np.float32)
        arrays[f"{prefix}_haz"] = b.hazard_grid.astype(np.uint8)
        records.append(
            {
                "key": prefix,
                "house_id": b.house_id,
                "split": b.split,
                "start_position": [int(b.start_position[0]), int(b.start_position[1])],
                "num_rooms": int(b.num_rooms),
                "map_h": int(b.map_h),
                "map_w": int(b.map_w),
            }
        )

    np.savez_compressed(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    meta_payload = {
        "split": split,
        "seed": int(seed),
        "target_size": target_size,
        "scanned_lines": int(scanned_lines),
        "min_rooms_scanned": int(min_rooms_scanned),
        "records": records,
    }
    tmp_meta.write_text(json.dumps(meta_payload), encoding="utf-8")
    tmp_meta.replace(meta_path)


def _load_matching_from_cache(
    cache_dir: Path,
    split: str,
    seed: int,
    target_size: Optional[int],
    min_rooms: int,
    limit: Optional[int] = None,
) -> Tuple[List[ProcTHORBuilding], int, int, List[ProcTHORBuilding]]:
    """Return (matching_buildings, scanned_lines, min_rooms_scanned, all_cached_buildings)."""
    npz_name, meta_name = _cache_filenames(split, seed, target_size)
    npz_path = cache_dir / npz_name
    meta_path = cache_dir / meta_name
    if not npz_path.is_file() or not meta_path.is_file():
        return [], 0, min_rooms, []

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    records = meta.get("records", [])
    scanned_lines = int(meta.get("scanned_lines", 0))
    min_rooms_scanned = int(meta.get("min_rooms_scanned", min_rooms))

    matching_recs = [rec for rec in records if int(rec.get("num_rooms", 0)) >= min_rooms]
    fast_hit = limit is not None and len(matching_recs) >= limit

    def _decode_rec(data, rec) -> ProcTHORBuilding:
        key = rec["key"]
        return ProcTHORBuilding(
            house_id=str(rec["house_id"]),
            split=str(rec["split"]),
            occupancy=np.array(data[f"{key}_occ"], dtype=np.uint8),
            room_type_grid=np.array(data[f"{key}_room"], dtype=np.uint8),
            rf_shield_grid=np.array(data[f"{key}_rf"], dtype=np.float32),
            hazard_grid=np.array(data[f"{key}_haz"], dtype=np.uint8),
            start_position=(int(rec["start_position"][0]), int(rec["start_position"][1])),
            num_rooms=int(rec["num_rooms"]),
            map_h=int(rec["map_h"]),
            map_w=int(rec["map_w"]),
        )

    matching: List[ProcTHORBuilding] = []
    all_cached: List[ProcTHORBuilding] = []
    with np.load(npz_path) as data:
        if fast_hit:
            for rec in matching_recs[:limit]:
                matching.append(_decode_rec(data, rec))
            return matching, scanned_lines, min_rooms_scanned, []
        for rec in records:
            b = _decode_rec(data, rec)
            all_cached.append(b)
            if b.num_rooms >= min_rooms:
                matching.append(b)
    return matching, scanned_lines, min_rooms_scanned, all_cached


def load_procthor_pool(
    split: str = "train",
    min_rooms: int = 4,
    limit: int = 120,
    cache_dir: str = "data/procthor-10k/cache",
    data_dir: str = "data/procthor-10k",
    seed: int = 0,
    target_size: Optional[int] = None,
    force_rebuild: bool = False,
) -> List[ProcTHORBuilding]:
    """Load (or rasterize & cache) a verified pool of ProcTHORBuilding floorplans.

    Automatically selects ``500x500`` for ``4..6`` rooms and ``800x800`` for
    ``>= 7`` rooms when ``target_size is None``.
    """
    if limit <= 0:
        return []

    cache_path = _resolve_dir(cache_dir, fallback_to_project=(cache_dir == "data/procthor-10k/cache"))
    data_path = _resolve_dir(data_dir, fallback_to_project=True)

    matching: List[ProcTHORBuilding] = []
    scanned_lines = 0
    min_rooms_scanned = min_rooms
    all_cached: List[ProcTHORBuilding] = []

    if not force_rebuild:
        matching, scanned_lines, min_rooms_scanned, all_cached = _load_matching_from_cache(
            cache_dir=cache_path,
            split=split,
            seed=seed,
            target_size=target_size,
            min_rooms=min_rooms,
            limit=limit,
        )
        if len(matching) >= limit:
            return matching[:limit]

    jsonl_path = data_path / f"{split}.jsonl.gz"
    if not jsonl_path.is_file():
        if matching:
            return matching[:limit]
        raise FileNotFoundError(
            f"Missing ProcTHOR split archive {jsonl_path}; run scripts/download_procthor.py first."
        )

    existing_ids = {b.house_id for b in all_cached}
    combined = list(all_cached)
    new_added = False
    resume_from = scanned_lines if (not force_rebuild and min_rooms >= min_rooms_scanned) else 0

    with gzip.open(jsonl_path, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx < resume_from:
                continue
            scanned_lines = max(scanned_lines, line_idx + 1)
            s = line.strip()
            if not s:
                continue
            house = json.loads(s)
            rooms = house.get("rooms", [])
            if len(rooms) < min_rooms:
                continue

            hid = f"{split}_{line_idx:05d}"
            if hid in existing_ids:
                continue

            sz = (500 if len(rooms) <= 6 else 800) if target_size is None else int(target_size)
            b = rasterize_procthor_house(
                house=house,
                target_size=sz,
                seed=seed + line_idx,
                split=split,
                house_id=hid,
            )
            if b is None:
                continue

            combined.append(b)
            existing_ids.add(hid)
            new_added = True
            if b.num_rooms >= min_rooms:
                matching.append(b)
                if len(matching) >= limit:
                    break

    if new_added or force_rebuild:
        _save_pool_cache(
            cache_dir=cache_path,
            split=split,
            seed=seed,
            target_size=target_size,
            buildings=combined,
            scanned_lines=scanned_lines,
            min_rooms_scanned=min(min_rooms, min_rooms_scanned),
        )

    return matching[:limit]
