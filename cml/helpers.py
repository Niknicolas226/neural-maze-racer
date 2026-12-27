"""Switchable navigation helpers using only car's own memory and local view (no BFS/A*)."""

from __future__ import annotations

from collections import Counter
from typing import Optional, Sequence, Tuple

from cml.env import Action, CarState
from cml.grid import Coord, GridMap, HEADING_DELTAS


def _turn_toward_heading(current_heading: int, target_heading: int) -> int:
    """Return Action (FORWARD, LEFT, or RIGHT) to face or advance toward target_heading."""
    diff = (target_heading - current_heading) % 4
    if diff == 0:
        return int(Action.FORWARD)
    if diff == 1:
        return int(Action.RIGHT)
    if diff == 3:
        return int(Action.LEFT)
    # 180-degree turn: turn right first
    return int(Action.RIGHT)


def _open_neighbor_headings(grid_map: GridMap, pos: Coord) -> list[Tuple[int, Coord]]:
    """Return [(heading, (nr, nc))] for immediately adjacent non-blocked cells (local view)."""
    r, c = pos
    out: list[Tuple[int, Coord]] = []
    for h, (dr, dc) in enumerate(HEADING_DELTAS):
        nr, nc = r + dr, c + dc
        if not grid_map.is_blocked(nr, nc):
            out.append((h, (nr, nc)))
    return out


def select_action_with_helpers(
    grid_map: GridMap,
    state: CarState,
    visit_counts: Counter[Coord],
    base_action: int,
    q_values: Sequence[float],
    use_loop_breaker: bool = False,
    use_tremaux: bool = False,
    no_learning: bool = False,
    loop_visit_threshold: int = 3,
) -> int:
    """Optionally override `base_action` using only local 4-neighbor view and episodic visit memory.

    Never reads BFS distances or A* paths.
    """
    open_nbrs = _open_neighbor_headings(grid_map, state.pos)
    if not open_nbrs:
        return base_action

    # Check if base_action would immediately crash into a blocked cell ahead
    fdr, fdc = HEADING_DELTAS[state.heading % 4]
    ahead_blocked = grid_map.is_blocked(state.pos[0] + fdr, state.pos[1] + fdc)
    cur_visits = visit_counts.get(state.pos, 0)

    # (4) Tremaux-style backtracking: prefer unvisited open neighbors (visits==0),
    # otherwise backtrack along least-visited open neighbor.
    if use_tremaux:
        # Trigger Tremaux whenever no_learning, or on loop/dead-end/ahead-blocked
        unvisited = [(h, p) for h, p in open_nbrs if visit_counts.get(p, 0) == 0]
        if no_learning or cur_visits >= loop_visit_threshold or (ahead_blocked and base_action == int(Action.FORWARD)):
            candidates = unvisited if unvisited else open_nbrs
            # Pick minimum-visit open neighbor (break ties by heading already faced, then Q-value)
            best_h, _ = min(
                candidates,
                key=lambda hp: (
                    visit_counts.get(hp[1], 0),
                    0 if hp[0] == state.heading else 1,
                    -q_values[_turn_toward_heading(state.heading, hp[0])],
                ),
            )
            return _turn_toward_heading(state.heading, best_h)

    # (3) Loop breaker after 3 visits (or repeated wall-crash at current cell)
    if use_loop_breaker and (
        cur_visits >= loop_visit_threshold
        or (ahead_blocked and base_action == int(Action.FORWARD) and cur_visits >= 2)
        or (no_learning and ahead_blocked and base_action == int(Action.FORWARD))
    ):
        best_h, _ = min(
            open_nbrs,
            key=lambda hp: (
                visit_counts.get(hp[1], 0),
                0 if hp[0] == state.heading else 1,
            ),
        )
        return _turn_toward_heading(state.heading, best_h)

    return base_action

