"""Tests for ProcTHOR-10K ingestion, normalization, and multi-layer rasterizer."""

from __future__ import annotations

import ast
import gzip
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.fs_config import SCENARIO_DIRECTIVES  # noqa: E402
from maps.dungeon_generator import (  # noqa: E402
    FREE_VAL,
    START_PATCH_SIZE,
    START_VAL,
    WALL_VAL,
    verify_map_bfs,
)
from maps.procthor_adapter import (  # noqa: E402
    HAZARD_DEBRIS_SLOW,
    HAZARD_HEAVY_ONLY,
    HAZARD_SAFE,
    ROOM_ID_TO_NAME,
    ROOM_TYPE_IDS,
    ProcTHORBuilding,
    canonicalize_room_type,
    load_procthor_pool,
    map_procthor_room_type,
    rasterize_procthor_house,
)


def _rect_poly(x0: float, z0: float, x1: float, z1: float) -> List[Dict[str, float]]:
    return [
        {"x": float(x0), "y": 0.0, "z": float(z0)},
        {"x": float(x0), "y": 0.0, "z": float(z1)},
        {"x": float(x1), "y": 0.0, "z": float(z1)},
        {"x": float(x1), "y": 0.0, "z": float(z0)},
    ]


def _wall_dict(
    wall_id: str,
    room_id: str,
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    empty: bool = False,
) -> Dict:
    return {
        "id": wall_id,
        "roomId": room_id,
        "empty": empty,
        "polygon": [
            {"x": float(x0), "y": 0.0, "z": float(z0)},
            {"x": float(x1), "y": 0.0, "z": float(z1)},
            {"x": float(x0), "y": 2.8, "z": float(z0)},
            {"x": float(x1), "y": 2.8, "z": float(z1)},
        ],
    }


def _make_synthetic_house(
    scale_m: float = 1.0,
    include_door_to_closet: bool = True,
    reverse_wall0_poly: bool = False,
    spawn_furniture_in_doorway: bool = False,
) -> Dict:
    """Create a 5-room ProcTHOR-schema synthetic house with hallways, office, utility, bedroom, living."""
    # Layout in [0..18*scale_m] x [0..18*scale_m]:
    #   LivingRoom (0..10, 0..10)
    #   Corridor/Hallway (10..18, 0..6)
    #   Kitchen (0..10, 10..18)
    #   Office (10..18, 6..12)
    #   Garage/Closet (10..18, 12..18)
    s = float(scale_m)
    rooms = [
        {"id": "room|1", "roomType": "LivingRoom", "floorPolygon": _rect_poly(0, 0, 10 * s, 10 * s)},
        {"id": "room|2", "roomType": "Hallway", "floorPolygon": _rect_poly(10 * s, 0, 18 * s, 6 * s)},
        {"id": "room|3", "roomType": "Kitchen", "floorPolygon": _rect_poly(0, 10 * s, 10 * s, 18 * s)},
        {"id": "room|4", "roomType": "Office", "floorPolygon": _rect_poly(10 * s, 6 * s, 18 * s, 12 * s)},
        {"id": "room|5", "roomType": "Garage", "floorPolygon": _rect_poly(10 * s, 12 * s, 18 * s, 18 * s)},
    ]

    # Boundary and shared interior walls
    walls = [
        # Outer perimeter
        _wall_dict("w_ext_n", "room|1", 0, 0, 18 * s, 0),
        _wall_dict("w_ext_w", "room|1", 0, 0, 0, 18 * s),
        _wall_dict("w_ext_s", "room|3", 0, 18 * s, 18 * s, 18 * s),
        _wall_dict("w_ext_e", "room|2", 18 * s, 0, 18 * s, 18 * s),
        # Shared interior walls
        _wall_dict("w_1_2", "room|1", 10 * s, 0, 10 * s, 6 * s),
        _wall_dict("w_1_4", "room|1", 10 * s, 6 * s, 10 * s, 10 * s),
        _wall_dict("w_1_3", "room|1", 0, 10 * s, 10 * s, 10 * s),
        _wall_dict("w_2_4", "room|2", 10 * s, 6 * s, 18 * s, 6 * s),
        # Shared wall between room|3 (Kitchen) & room|5 (Garage) OR room|4 & room|5:
        _wall_dict("w_3_5", "room|3", 10 * s, 12 * s, 10 * s, 18 * s),
    ]
    if reverse_wall0_poly:
        # Reverse polygon[0] <-> polygon[1] relative to sorted wall ID coordinates
        walls.append(_wall_dict("wall|4|10.00|12.00|18.00|12.00", "room|4", 18 * s, 12 * s, 10 * s, 12 * s))
    else:
        walls.append(_wall_dict("wall|4|10.00|12.00|18.00|12.00", "room|4", 10 * s, 12 * s, 18 * s, 12 * s))

    # Narrow 1.0 m physical doorways even when scale_m is large (pinched in raw px!)
    doors = [
        {
            "id": "door|1|2",
            "room0": "room|1",
            "room1": "room|2",
            "wall0": "w_1_2",
            "wall1": "w_1_2",
            "holePolygon": [{"x": 2.5 * s, "y": 0, "z": 0}, {"x": 2.5 * s + 1.0, "y": 2.1, "z": 0}],
            "assetPosition": {"x": 2.5 * s + 0.5, "y": 1.05, "z": 0},
        },
        {
            "id": "door|1|3",
            "room0": "room|1",
            "room1": "room|3",
            "wall0": "w_1_3",
            "wall1": "w_1_3",
            "holePolygon": [{"x": 4.5 * s, "y": 0, "z": 0}, {"x": 4.5 * s + 1.0, "y": 2.1, "z": 0}],
            "assetPosition": {"x": 4.5 * s + 0.5, "y": 1.05, "z": 0},
        },
        {
            "id": "door|2|4",
            "room0": "room|2",
            "room1": "room|4",
            "wall0": "w_2_4",
            "wall1": "w_2_4",
            "holePolygon": [{"x": 3.5 * s, "y": 0, "z": 0}, {"x": 3.5 * s + 1.0, "y": 2.1, "z": 0}],
            "assetPosition": {"x": 3.5 * s + 0.5, "y": 1.05, "z": 0},
        },
    ]
    if include_door_to_closet:
        # Place asymmetrically at offset 1.0*s from wall start (so reversed wall0 puts it at 18*s - 1.0*s!)
        doors.append(
            {
                "id": "door|4|5",
                "room0": "room|4",
                "room1": "room|5",
                "wall0": "wall|4|10.00|12.00|18.00|12.00",
                "wall1": "wall|4|10.00|12.00|18.00|12.00",
                "holePolygon": [{"x": 1.0 * s, "y": 0, "z": 0}, {"x": 1.0 * s + 1.0, "y": 2.1, "z": 0}],
                "assetPosition": {"x": 1.0 * s + 0.5, "y": 1.05, "z": 0},
            }
        )

    objects = [
        {
            "id": "DiningTable|3|0",
            "assetId": "Dining_Table_1",
            "position": {"x": 4.0 * s, "y": 0.4, "z": 14.5 * s},
            "rotation": {"y": 0.0},
        },
        {
            "id": "Sofa|1|0",
            "assetId": "Sofa_201_1",
            "position": {"x": 3.0 * s, "y": 0.4, "z": 3.0 * s},
            "rotation": {"y": 90.0},
        },
    ]
    if spawn_furniture_in_doorway:
        # Deliberately place heavy objects directly inside door|1|2 and door|1|3 centers
        objects.append(
            {
                "id": "Bed|1|bad_door",
                "assetId": "Bed_1",
                "position": {"x": 10.0 * s, "y": 0.4, "z": 2.5 * s + 0.5},
                "rotation": {"y": 0.0},
            }
        )
        objects.append(
            {
                "id": "Fridge|3|bad_door",
                "assetId": "Fridge_1",
                "position": {"x": 4.5 * s + 0.5, "y": 0.5, "z": 10.0 * s},
                "rotation": {"y": 0.0},
            }
        )

    return {
        "id": "synthetic_test_house",
        "rooms": rooms,
        "walls": walls,
        "doors": doors,
        "objects": objects,
        "metadata": {"agent": {"position": {"x": 6.0 * s, "y": 0.95, "z": 5.0 * s}}},
    }


def test_zero_external_deps_and_room_type_constants():
    adapter_path = PROJECT_ROOT / "maps" / "procthor_adapter.py"
    assert adapter_path.is_file()
    tree = ast.parse(adapter_path.read_text(encoding="utf-8"), filename=str(adapter_path))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "prior" not in imported
    assert "shapely" not in imported

    assert ROOM_ID_TO_NAME == {
        0: "WALL",
        1: "CORRIDOR",
        2: "LIVING_HALL",
        3: "KITCHEN",
        4: "BEDROOM",
        5: "BATHROOM",
        6: "OFFICE_STUDY",
        7: "UTILITY_STORAGE",
    }
    assert ROOM_TYPE_IDS == {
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
    assert canonicalize_room_type("LIVING") == "LIVING_HALL"
    assert canonicalize_room_type("STUDY_OFFICE") == "OFFICE_STUDY"
    for canonical in ROOM_ID_TO_NAME.values():
        assert canonicalize_room_type(canonical) == canonical
        assert ROOM_ID_TO_NAME[ROOM_TYPE_IDS[canonical]] == canonical

    for directive in SCENARIO_DIRECTIVES.values():
        assert len(directive.priority_room_types) > 0
        for name in directive.priority_room_types:
            assert name in ROOM_TYPE_IDS
            assert ROOM_ID_TO_NAME[ROOM_TYPE_IDS[name]] == name
            assert canonicalize_room_type(name) == name

    assert (HAZARD_SAFE, HAZARD_DEBRIS_SLOW, HAZARD_HEAVY_ONLY) == (0, 1, 2)

    assert map_procthor_room_type("Hallway") == ROOM_TYPE_IDS["CORRIDOR"]
    assert map_procthor_room_type("Corridor") == ROOM_TYPE_IDS["CORRIDOR"]
    assert map_procthor_room_type("LivingRoom") == ROOM_TYPE_IDS["LIVING_HALL"]
    assert map_procthor_room_type("DiningRoom") == ROOM_TYPE_IDS["LIVING_HALL"]
    assert map_procthor_room_type("LivingRoom") == ROOM_TYPE_IDS["LIVING"]
    assert map_procthor_room_type("Kitchen") == ROOM_TYPE_IDS["KITCHEN"]
    assert map_procthor_room_type("Bedroom") == ROOM_TYPE_IDS["BEDROOM"]
    assert map_procthor_room_type("Bathroom") == ROOM_TYPE_IDS["BATHROOM"]
    assert map_procthor_room_type("Office") == ROOM_TYPE_IDS["OFFICE_STUDY"]
    assert map_procthor_room_type("Study") == ROOM_TYPE_IDS["OFFICE_STUDY"]
    assert map_procthor_room_type("Office") == ROOM_TYPE_IDS["STUDY_OFFICE"]
    assert map_procthor_room_type("Garage") == ROOM_TYPE_IDS["UTILITY_STORAGE"]
    assert map_procthor_room_type("Laundry") == ROOM_TYPE_IDS["UTILITY_STORAGE"]
    assert map_procthor_room_type("Utility") == ROOM_TYPE_IDS["UTILITY_STORAGE"]


def test_doorway_pinch_normalization_and_furniture_exclusion():
    """Item (a): 1.0 m doorway on a 36 m house (~12.5 px raw) widens cleanly to >= 20 px clear opening."""
    house = _make_synthetic_house(
        scale_m=2.0,  # 36 m x 36 m -> raw 1 m door is only ~12.5 px before normalization
        include_door_to_closet=True,
        spawn_furniture_in_doorway=True,
    )
    b = rasterize_procthor_house(house, target_size=500, seed=7, split="synthetic")
    assert isinstance(b, ProcTHORBuilding)
    assert b.map_h == 500 and b.map_w == 500
    assert b.num_rooms == 5

    ok, stats = verify_map_bfs(b.occupancy)
    assert ok is True, f"Synthetic house failed verify_map_bfs: {stats}"

    # Verify morphological passability >= 20 px across all rooms (radius 9.5 px disk erosion stays 1 connected component!)
    walkable = b.occupancy != WALL_VAL
    eroded_19px = ndimage.binary_erosion(walkable, structure=np.ones((3, 3)), iterations=9)
    # Use Euclidean distance transform >= 10.0 px (diameter >= 20 px)
    edt = ndimage.distance_transform_edt(walkable)
    wide_passable = edt >= 10.0
    lbls, _ = ndimage.label(wide_passable, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    sx, sy = b.start_position
    start_lbl = int(lbls[sy, sx])
    assert start_lbl > 0
    # Sample interior centers of all 5 rooms and confirm all are connected at >= 20 px clearance (edt >= 10.0)
    margin = 20
    px_per_m = (500 - 2 * margin) / 36.0
    c_px = 0.5 * (500 - 1)
    for wx, wz in [(5.0 * 2, 5.0 * 2), (14.0 * 2, 3.0 * 2), (5.0 * 2, 14.0 * 2), (14.0 * 2, 9.0 * 2), (14.0 * 2, 15.0 * 2)]:
        px = int(round(c_px + (wx - 18.0) * px_per_m))
        py = int(round(c_px + (wz - 18.0) * px_per_m))
        assert int(lbls[py, px]) == start_lbl, f"Room ({wx},{wz}) disconnected at >= 20 px doorway clearance!"
    assert np.any(eroded_19px)

    # Confirm valid interior furniture (DiningTable at (4*2, 14.5*2) and Sofa at (3*2, 3*2)) was rasterized as WALL_VAL
    for fx, fz in [(8.0, 29.0), (6.0, 6.0)]:
        fpx = int(round(c_px + (fx - 18.0) * px_per_m))
        fpy = int(round(c_px + (fz - 18.0) * px_per_m))
        assert b.occupancy[fpy, fpx] == WALL_VAL

    # Confirm Garage/Kitchen walls carry stronger RF shielding than open interior floors
    assert float(np.max(b.rf_shield_grid)) >= 4.0
    assert float(b.rf_shield_grid[sy, sx]) == 0.0


def test_disconnected_closet_rejected_and_wall0_polygon_direction_honored():
    """Item (b): Disconnected room/closet fails verify_map_bfs (-> None); reversed wall0 polygon aligns door accurately."""
    disconnected = _make_synthetic_house(scale_m=1.0, include_door_to_closet=False)
    assert rasterize_procthor_house(disconnected, target_size=500, seed=0, split="synthetic") is None

    # Degenerate inputs also return None cleanly
    assert rasterize_procthor_house({"rooms": [], "walls": [], "doors": []}, target_size=500) is None

    # Reversed wall0 polygon: wall|4|10.00|12.00|18.00|12.00 goes (18, 12) -> (10, 12) in polygon[0..1],
    # so door hole at x in [1.0, 2.0] MUST open near x=16.5 (NOT near x=11.5)!
    rev_house = _make_synthetic_house(scale_m=1.0, include_door_to_closet=True, reverse_wall0_poly=True)
    b = rasterize_procthor_house(rev_house, target_size=500, seed=3, split="synthetic")
    assert b is not None
    ok, stats = verify_map_bfs(b.occupancy)
    assert ok is True, f"Reversed wall0 house failed verify_map_bfs: {stats}"

    margin = 20
    px_per_m = (500 - 2 * margin) / 18.0
    c_px = 0.5 * (500 - 1)
    y_wall = int(round(c_px + (12.0 - 9.0) * px_per_m))
    x_expected_open = int(round(c_px + (16.5 - 9.0) * px_per_m))
    x_wrong_end = int(round(c_px + (11.5 - 9.0) * px_per_m))
    assert b.occupancy[y_wall, x_expected_open] == FREE_VAL
    assert b.occupancy[y_wall, x_wrong_end] == WALL_VAL


def test_real_procthor_val_house_multilayer_invariants():
    """Item (c): Real ProcTHOR-10K val houses (>=6 rooms) produce 4 aligned grids with non-destructive hazards."""
    val_path = PROJECT_ROOT / "data" / "procthor-10k" / "val.jsonl.gz"
    assert val_path.is_file(), f"Missing dataset file: {val_path}"

    house_6 = None
    house_7 = None
    with gzip.open(val_path, "rt", encoding="utf-8") as f:
        for line in f:
            h = json.loads(line)
            nr = len(h.get("rooms", []))
            if nr == 6 and house_6 is None:
                cand = rasterize_procthor_house(h, target_size=500, seed=42, split="val")
                if cand is not None:
                    house_6 = (h, cand)
            elif nr >= 7 and house_7 is None:
                cand = rasterize_procthor_house(h, target_size=800, seed=42, split="val")
                if cand is not None:
                    house_7 = (h, cand)
            if house_6 is not None and house_7 is not None:
                break

    assert house_6 is not None, "Could not find a valid 6-room val house"
    assert house_7 is not None, "Could not find a valid >=7-room val house"

    for raw_h, b in (house_6, house_7):
        assert b.occupancy.shape == (b.map_h, b.map_w)
        assert b.room_type_grid.shape == (b.map_h, b.map_w)
        assert b.rf_shield_grid.shape == (b.map_h, b.map_w)
        assert b.hazard_grid.shape == (b.map_h, b.map_w)

        assert b.occupancy.dtype == np.uint8
        assert b.room_type_grid.dtype == np.uint8
        assert b.rf_shield_grid.dtype == np.float32
        assert b.hazard_grid.dtype == np.uint8

        assert set(np.unique(b.occupancy).tolist()).issubset({WALL_VAL, FREE_VAL, START_VAL})
        assert int(np.sum(b.occupancy == START_VAL)) == START_PATCH_SIZE * START_PATCH_SIZE
        sx, sy = b.start_position
        assert b.occupancy[sy, sx] == START_VAL

        ok, stats = verify_map_bfs(b.occupancy)
        assert ok is True, f"Real ProcTHOR house failed verify_map_bfs: {stats}"

        # Semantic & RF & Hazard invariants
        assert np.all(b.room_type_grid[b.occupancy == WALL_VAL] == ROOM_TYPE_IDS["WALL"])
        assert np.all(b.room_type_grid[b.occupancy != WALL_VAL] > 0)
        assert np.all(b.rf_shield_grid >= 0.0)
        assert float(np.max(b.rf_shield_grid)) >= 1.0
        assert np.all(b.hazard_grid[b.occupancy == WALL_VAL] == HAZARD_SAFE)
        assert np.all(b.hazard_grid[b.occupancy == START_VAL] == HAZARD_SAFE)
        assert int(np.count_nonzero(b.hazard_grid == HAZARD_DEBRIS_SLOW)) > 0
        assert int(np.count_nonzero(b.hazard_grid == HAZARD_HEAVY_ONLY)) > 0

        # SCOUT reachability: masking out HAZARD_HEAVY_ONLY keeps >=65% walkable interior & core corridors connected
        walkable = b.occupancy != WALL_VAL
        scout_walkable = walkable & (b.hazard_grid != HAZARD_HEAVY_ONLY)
        struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        lbls, _ = ndimage.label(scout_walkable, structure=struct4)
        s_lbl = int(lbls[sy, sx])
        assert s_lbl > 0
        scout_comp = lbls == s_lbl
        scout_frac = float(np.count_nonzero(scout_comp)) / float(np.count_nonzero(walkable))
        assert scout_frac >= 0.65, f"SCOUT reachable fraction too low: {scout_frac:.3f}"

        # Core corridors / living hubs stay reachable by SCOUT
        corr_living = (b.room_type_grid == ROOM_TYPE_IDS["CORRIDOR"]) | (b.room_type_grid == ROOM_TYPE_IDS["LIVING"])
        if np.any(corr_living & walkable):
            corr_reach = float(np.count_nonzero(corr_living & scout_comp)) / float(np.count_nonzero(corr_living & walkable))
            assert corr_reach >= 0.85, f"Core corridor/living disconnected for SCOUT: {corr_reach:.3f}"

        # Deterministic seed reproducibility
        b2 = rasterize_procthor_house(raw_h, target_size=b.map_h, seed=42, split="val")
        assert b2 is not None
        assert np.array_equal(b.occupancy, b2.occupancy)
        assert np.array_equal(b.hazard_grid, b2.hazard_grid)
        assert np.array_equal(b.rf_shield_grid, b2.rf_shield_grid)


def test_load_procthor_pool_counts_scales_and_cache_roundtrip(tmp_path):
    train_pool = load_procthor_pool(split="train", min_rooms=4, limit=100)
    val_pool = load_procthor_pool(split="val", min_rooms=6, limit=24)
    test_pool = load_procthor_pool(split="test", min_rooms=6, limit=24)

    assert len(train_pool) >= 100
    assert len(val_pool) >= 24
    assert len(test_pool) >= 24

    for b in train_pool + val_pool + test_pool:
        ok, stats = verify_map_bfs(b.occupancy)
        assert ok is True, f"{b.split}/{b.house_id} failed verify_map_bfs: {stats}"
        if b.num_rooms <= 6:
            assert (b.map_h, b.map_w) == (500, 500)
        else:
            assert (b.map_h, b.map_w) == (800, 800)

    assert any(b.map_h == 500 for b in train_pool)
    assert any(b.map_h == 800 for b in train_pool)
    assert all(b.num_rooms >= 6 for b in val_pool)
    assert all(b.num_rooms >= 6 for b in test_pool)

    # Verify fresh .npz cache build + reload into tmp_path
    tmp_cache = tmp_path / "procthor_cache"
    built = load_procthor_pool(split="val", min_rooms=6, limit=4, cache_dir=str(tmp_cache), seed=5)
    assert len(built) == 4
    npz_files = list(tmp_cache.glob("*.npz"))
    assert len(npz_files) >= 1
    reloaded = load_procthor_pool(split="val", min_rooms=6, limit=4, cache_dir=str(tmp_cache), seed=5)
    assert len(reloaded) == 4
    for a, b in zip(built, reloaded):
        assert a.house_id == b.house_id
        assert np.array_equal(a.occupancy, b.occupancy)
        assert np.array_equal(a.room_type_grid, b.room_type_grid)
        assert np.array_equal(a.rf_shield_grid, b.rf_shield_grid)
        assert np.array_equal(a.hazard_grid, b.hazard_grid)
        assert a.start_position == b.start_position
