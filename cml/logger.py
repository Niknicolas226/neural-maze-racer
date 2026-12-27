"""Step logging and mistake classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from cml.env import CarState, StepInfo
from cml.grid import Coord, GridMap, HEADING_DELTAS

OUTCOMES: Tuple[str, ...] = (
    "good",
    "wrong turn",
    "crash",
    "dead end",
    "loop",
    "slow",
    "stuck",
)

MISTAKE_OUTCOMES = frozenset({"wrong turn", "crash", "dead end", "loop", "slow", "stuck"})


@dataclass
class StepRecord:
    """Single transition recorded during an episode."""

    state_features: List[float]
    action: int
    reward: float
    next_features: List[float]
    outcome: str
    done: bool = False
    race_id: Optional[str] = None
    round: Optional[int] = None
    car_id: Optional[str] = None
    map_seed: Optional[int] = None
    t: int = 0
    position: Optional[Coord] = None
    on_oil: bool = False
    finished: bool = False
    crash: bool = False
    wrong_step: bool = False
    loop: bool = False
    dead_end: bool = False
    stuck: bool = False
    cells_moved: int = 0


def is_dead_end_cell(grid_map: GridMap, pos: Coord) -> bool:
    """Return True if `pos` is not the finish and has >= 3 blocked cardinal neighbors."""
    if pos == grid_map.finish:
        return False
    r, c = pos
    blocked_neighbors = sum(
        1 for dr, dc in HEADING_DELTAS if grid_map.is_blocked(r + dr, c + dc)
    )
    return blocked_neighbors >= 3


class EpisodeTracker:
    """Tracks per-episode visit history and classifies step outcomes."""

    def __init__(self, grid_map: GridMap, start_pos: Coord):
        self.grid_map = grid_map
        self.visit_counts: Counter[Coord] = Counter({start_pos: 1})
        self.stationary_streak = 0
        self.outcome_counts: Counter[str] = Counter()
        self.dead_end_entries = 0
        self.loops = 0
        self.crashes = 0
        self.wrong_steps = 0
        self.records: List[StepRecord] = []

    def classify_step(self, state: CarState, info: StepInfo) -> Tuple[str, Dict[str, bool]]:
        """Return (primary_outcome, separate_boolean_flags)."""
        crash_flag = bool(info.crashed)
        if crash_flag:
            self.crashes += 1

        if not info.moved:
            self.stationary_streak += 1
        else:
            self.stationary_streak = 0

        stuck_flag = self.stationary_streak >= 3
        wrong_step_flag = bool(info.next_bfs > info.prev_bfs)
        if wrong_step_flag:
            self.wrong_steps += 1

        loop_flag = False
        dead_end_flag = False
        if info.moved and not info.finished:
            self.visit_counts[state.pos] += 1
            if self.visit_counts[state.pos] >= 2:
                loop_flag = True
                self.loops += 1
            if is_dead_end_cell(self.grid_map, state.pos):
                dead_end_flag = True
                self.dead_end_entries += 1

        # Primary outcome label (backward-compatible)
        if crash_flag:
            outcome = "crash"
        elif stuck_flag:
            outcome = "stuck"
        elif info.finished:
            outcome = "good"
        elif loop_flag:
            outcome = "loop"
        elif dead_end_flag:
            outcome = "dead end"
        elif wrong_step_flag:
            outcome = "wrong turn"
        elif not info.moved:
            outcome = "slow"
        else:
            outcome = "good"

        flags = {
            "crash": crash_flag,
            "wrong_step": wrong_step_flag,
            "loop": loop_flag,
            "dead_end": dead_end_flag,
            "stuck": stuck_flag,
        }
        return outcome, flags

    def classify_outcome(self, state: CarState, info: StepInfo) -> str:
        """Classify the step outcome into one of OUTCOMES."""
        outcome, _ = self.classify_step(state, info)
        return outcome

    def log_step(
        self,
        state_features: List[float],
        action: int,
        reward: float,
        next_features: List[float],
        state: CarState,
        info: StepInfo,
        done: bool,
    ) -> StepRecord:
        outcome, flags = self.classify_step(state, info)
        self.outcome_counts[outcome] += 1
        rec = StepRecord(
            state_features=state_features,
            action=action,
            reward=reward,
            next_features=next_features,
            outcome=outcome,
            done=done,
            map_seed=self.grid_map.seed,
            t=state.steps,
            position=state.pos,
            on_oil=state.on_oil,
            finished=info.finished,
            crash=flags["crash"],
            wrong_step=flags["wrong_step"],
            loop=flags["loop"],
            dead_end=flags["dead_end"],
            stuck=flags["stuck"],
            cells_moved=info.cells_moved,
        )
        self.records.append(rec)
        return rec

    def summary(self) -> Dict[str, int]:
        return {
            "steps": len(self.records),
            "crashes": self.crashes,
            "dead_end_entries": self.dead_end_entries,
            "loops": self.loops,
            **{k: self.outcome_counts.get(k, 0) for k in OUTCOMES},
        }

