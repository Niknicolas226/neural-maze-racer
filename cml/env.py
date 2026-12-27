"""Car environment, actions, movement dynamics, and episode execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import random
from typing import Optional, Tuple

from cml.grid import Coord, GridMap, HEADING_DELTAS


class Action(IntEnum):
    """Discrete actions available to the car."""

    FORWARD = 0
    LEFT = 1
    RIGHT = 2
    BRAKE = 3


ACTION_NAMES: Tuple[str, ...] = ("forward", "left", "right", "brake")


@dataclass
class CarState:
    """Dynamic state of the car on the grid."""

    pos: Coord
    heading: int  # 0=N, 1=E, 2=S, 3=W
    speed: int  # 0, 1, 2
    on_oil: bool = False
    steps: int = 0
    crashes: int = 0
    cells_travelled: int = 0
    finished: bool = False


@dataclass
class StepInfo:
    """Transition diagnostics returned by CarEnv.step()."""

    crashed: bool
    slipped: bool
    entered_oil: bool
    moved: bool
    finished: bool
    prev_bfs: int
    next_bfs: int
    cells_moved: int = 0


class CarEnv:
    """2D grid car environment with heading, speed (0..2), oil slips, and crashes."""

    MAX_SPEED = 2

    def __init__(self, grid_map: GridMap, max_steps: Optional[int] = None, rng_seed: int = 0):
        self.grid_map = grid_map
        self.max_steps = max_steps or (grid_map.size * grid_map.size * 2)
        self.rng = random.Random(rng_seed)
        self.state = self.reset()

    def _initial_heading(self) -> int:
        """Pick an initial heading that faces an open cell if possible."""
        sr, sc = self.grid_map.start
        best_h = 1  # default East
        best_dist = 10**9
        for h, (dr, dc) in enumerate(HEADING_DELTAS):
            nr, nc = sr + dr, sc + dc
            if not self.grid_map.is_blocked(nr, nc):
                d = self.grid_map.bfs_distance(nr, nc)
                if d is not None and d < best_dist:
                    best_dist = d
                    best_h = h
        return best_h

    def reset(self, rng_seed: Optional[int] = None, initial_heading: Optional[int] = None) -> CarState:
        if rng_seed is not None:
            self.rng = random.Random(rng_seed)
        sr, sc = self.grid_map.start
        heading = self._initial_heading() if initial_heading is None else (initial_heading % 4)
        self.state = CarState(
            pos=(sr, sc),
            heading=heading,
            speed=0,
            on_oil=self.grid_map.is_oil(sr, sc),
            steps=0,
            crashes=0,
            cells_travelled=0,
            finished=False,
        )
        return self.state

    def step(self, action: int) -> Tuple[CarState, StepInfo]:
        """Execute one discrete step and return (new_state, StepInfo)."""
        s = self.state
        if s.finished:
            bfs_now = self.grid_map.bfs_distance(*s.pos) or 0
            return s, StepInfo(
                crashed=False,
                slipped=False,
                entered_oil=False,
                moved=False,
                finished=True,
                prev_bfs=bfs_now,
                next_bfs=bfs_now,
            )

        prev_pos = s.pos
        prev_bfs = self.grid_map.bfs_distance(*prev_pos)
        assert prev_bfs is not None

        act = Action(action)
        slipped = False
        new_heading = s.heading
        new_speed = s.speed

        # Oil can cause steering slip when turning or accelerating
        if s.on_oil and self.rng.random() < 0.35:
            slipped = True
            if act in (Action.LEFT, Action.RIGHT):
                # Understeer / oversteer: skip turn or turn opposite
                if self.rng.random() < 0.5:
                    new_heading = (s.heading + (1 if act == Action.LEFT else -1)) % 4
            elif act == Action.FORWARD:
                new_heading = (s.heading + self.rng.choice([-1, 0, 1])) % 4
        else:
            if act == Action.LEFT:
                new_heading = (s.heading - 1) % 4
                new_speed = max(1, s.speed) if s.speed > 0 else 1
            elif act == Action.RIGHT:
                new_heading = (s.heading + 1) % 4
                new_speed = max(1, s.speed) if s.speed > 0 else 1
            elif act == Action.FORWARD:
                new_speed = min(self.MAX_SPEED, s.speed + 1)
            elif act == Action.BRAKE:
                new_speed = max(0, s.speed - 1)

        # Move up to `new_speed` cells along new_heading, stopping on wall/barrier or finish
        r, c = prev_pos
        dr, dc = HEADING_DELTAS[new_heading]
        crashed = False
        entered_oil = False
        finished = False
        cells_moved = 0

        for _ in range(new_speed):
            nr, nc = r + dr, c + dc
            if self.grid_map.is_blocked(nr, nc):
                crashed = True
                new_speed = 0
                break
            r, c = nr, nc
            cells_moved += 1
            if self.grid_map.is_oil(r, c):
                entered_oil = True
            if (r, c) == self.grid_map.finish:
                finished = True
                break

        on_oil = self.grid_map.is_oil(r, c)
        moved = cells_moved > 0
        next_bfs = self.grid_map.bfs_distance(r, c)
        assert next_bfs is not None

        self.state = CarState(
            pos=(r, c),
            heading=new_heading,
            speed=new_speed,
            on_oil=on_oil,
            steps=s.steps + 1,
            crashes=s.crashes + (1 if crashed else 0),
            cells_travelled=s.cells_travelled + cells_moved,
            finished=finished,
        )

        info = StepInfo(
            crashed=crashed,
            slipped=slipped,
            entered_oil=entered_oil,
            moved=moved,
            finished=finished,
            prev_bfs=prev_bfs,
            next_bfs=next_bfs,
            cells_moved=cells_moved,
        )
        return self.state, info

