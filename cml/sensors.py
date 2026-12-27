"""Local car-frame sensing: 5x5 patch, distance rays, speed, oil flag, goal vector."""

from __future__ import annotations

import math
from typing import List, Tuple

from cml.env import CarState
from cml.grid import Coord, GridMap, HEADING_DELTAS

# 5 rays in car's local frame: (forward_step, right_step)
LOCAL_RAY_DIRS: Tuple[Coord, ...] = (
    (1, 0),   # forward
    (1, -1),  # forward-left
    (1, 1),   # forward-right
    (0, -1),  # left
    (0, 1),   # right
)

NUM_FEATURES = 62  # 1 bias + 25 blocked + 25 oil + 5 rays + 2 speed + 1 oil_flag + 3 goal


def _local_to_world_delta(heading: int, fwd: int, right: int) -> Coord:
    """Convert (forward, right) offset in car's frame to world (dr, dc)."""
    fdr, fdc = HEADING_DELTAS[heading % 4]
    rdr, rdc = HEADING_DELTAS[(heading + 1) % 4]
    return fwd * fdr + right * rdr, fwd * fdc + right * rdc


def _world_to_local_delta(heading: int, dr: int, dc: int) -> Tuple[float, float]:
    """Project world (dr, dc) onto car's (forward, right) axes."""
    fdr, fdc = HEADING_DELTAS[heading % 4]
    rdr, rdc = HEADING_DELTAS[(heading + 1) % 4]
    fwd = dr * fdr + dc * fdc
    right = dr * rdr + dc * rdc
    return float(fwd), float(right)


def extract_features(grid_map: GridMap, state: CarState) -> List[float]:
    """Extract the car's local observation feature vector (no global map or BFS).

    Features (length 62):
      - [0]: bias = 1.0
      - [1..25]: 5x5 local patch blocked flags (row = fwd +2..-2, col = right -2..+2)
      - [26..50]: 5x5 local patch oil flags
      - [51..55]: 5 normalized distance rays (F, FL, FR, L, R), max range 6
      - [56..57]: speed / 2.0, is_stopped (1.0 if speed == 0 else 0.0)
      - [58]: on_oil flag (1.0 or 0.0)
      - [59..61]: goal unit direction (fwd, right) in car frame + normalized Euclidean dist
    """
    r0, c0 = state.pos
    h = state.heading

    features: List[float] = [1.0]

    # 5x5 patch in car's own frame: fwd from +2 (ahead) down to -2 (behind), right from -2 to +2
    blocked_patch: List[float] = []
    oil_patch: List[float] = []
    for fwd in (2, 1, 0, -1, -2):
        for right in (-2, -1, 0, 1, 2):
            dr, dc = _local_to_world_delta(h, fwd, right)
            nr, nc = r0 + dr, c0 + dc
            blocked_patch.append(1.0 if grid_map.is_blocked(nr, nc) else 0.0)
            oil_patch.append(1.0 if grid_map.is_oil(nr, nc) else 0.0)

    features.extend(blocked_patch)
    features.extend(oil_patch)

    # 5 distance rays (up to max_range = 6)
    max_ray = 6
    for rfwd, rright in LOCAL_RAY_DIRS:
        dr, dc = _local_to_world_delta(h, rfwd, rright)
        dist = 0
        for step in range(1, max_ray + 1):
            nr, nc = r0 + dr * step, c0 + dc * step
            if grid_map.is_blocked(nr, nc):
                break
            dist = step
        features.append(dist / float(max_ray))

    # Speed and oil flag
    features.append(state.speed / 2.0)
    features.append(1.0 if state.speed == 0 else 0.0)
    features.append(1.0 if state.on_oil else 0.0)

    # Straight-line direction and distance to finish in car's frame
    fr, fc = grid_map.finish
    g_dr, g_dc = fr - r0, fc - c0
    fwd_goal, right_goal = _world_to_local_delta(h, g_dr, g_dc)
    euclid = math.hypot(fwd_goal, right_goal)
    if euclid > 1e-9:
        features.append(fwd_goal / euclid)
        features.append(right_goal / euclid)
    else:
        features.append(0.0)
        features.append(0.0)

    max_diag = math.hypot(grid_map.size, grid_map.size)
    features.append(min(1.0, euclid / max_diag))

    assert len(features) == NUM_FEATURES
    return features

