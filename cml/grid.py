"""Grid representation, seeded maze generation, and BFS utilities."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import heapq
import random
from typing import Dict, List, Optional, Tuple


class Cell(IntEnum):
    """Cell types on the 2D grid."""

    EMPTY = 0
    WALL = 1
    BARRIER = 2
    OIL = 3
    START = 4
    FINISH = 5


Coord = Tuple[int, int]  # (row, col)

# Cardinal headings: 0=North(-1,0), 1=East(0,1), 2=South(1,0), 3=West(0,-1)
HEADING_DELTAS: Tuple[Coord, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
HEADING_NAMES: Tuple[str, ...] = ("N", "E", "S", "W")


@dataclass
class GridMap:
    """Immutable-like container for a generated maze grid and its BFS distance field."""

    size: int
    cells: List[List[int]]
    start: Coord
    finish: Coord
    seed: int
    bfs_distances: List[List[Optional[int]]]
    shortest_path_length: int

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def is_blocked(self, r: int, c: int) -> bool:
        if not self.in_bounds(r, c):
            return True
        cell = self.cells[r][c]
        return cell in (Cell.WALL, Cell.BARRIER)

    def is_oil(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and self.cells[r][c] == Cell.OIL

    def bfs_distance(self, r: int, c: int) -> Optional[int]:
        if not self.in_bounds(r, c):
            return None
        return self.bfs_distances[r][c]

    def to_ascii(self, car_pos: Optional[Coord] = None, car_heading: Optional[int] = None) -> str:
        symbols = {
            Cell.EMPTY: ".",
            Cell.WALL: "#",
            Cell.BARRIER: "X",
            Cell.OIL: "~",
            Cell.START: "S",
            Cell.FINISH: "F",
        }
        car_arrows = ("^", ">", "v", "<")
        lines: List[str] = []
        for r in range(self.size):
            row_chars: List[str] = []
            for c in range(self.size):
                if car_pos == (r, c) and car_heading is not None:
                    row_chars.append(car_arrows[car_heading % 4])
                else:
                    row_chars.append(symbols.get(Cell(self.cells[r][c]), "?"))
            lines.append("".join(row_chars))
        return "\n".join(lines)


def compute_bfs_distances(cells: List[List[int]], finish: Coord) -> List[List[Optional[int]]]:
    """Compute shortest-path step distance from every reachable cell to finish."""
    size = len(cells)
    dist: List[List[Optional[int]]] = [[None] * size for _ in range(size)]
    fr, fc = finish
    if cells[fr][fc] in (Cell.WALL, Cell.BARRIER):
        return dist

    dist[fr][fc] = 0
    q: deque[Coord] = deque([(fr, fc)])
    while q:
        r, c = q.popleft()
        d = dist[r][c]
        assert d is not None
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                if cells[nr][nc] not in (Cell.WALL, Cell.BARRIER) and dist[nr][nc] is None:
                    dist[nr][nc] = d + 1
                    q.append((nr, nc))
    return dist


def _carve_maze_with_features(
    rng: random.Random,
    size: int,
    loop_prob: float,
    oil_prob: float,
    barrier_prob: float,
) -> Tuple[List[List[int]], Coord, Coord]:
    """Carve a grid with dead ends, loops, fake shortcuts, oil, and barriers.

    Uses randomized DFS on odd coordinates to create dead ends, then adds
    controlled loops and fake shortcuts (corridors that almost reach the finish
    direction but terminate in a wall or barrier), plus oil patches and barriers.
    """
    cells: List[List[int]] = [[int(Cell.WALL)] * size for _ in range(size)]

    start: Coord = (1, 1)
    finish: Coord = (size - 2, size - 2)

    # Carve base spanning tree on odd cells
    stack: List[Coord] = [start]
    cells[start[0]][start[1]] = int(Cell.EMPTY)
    visited = {start}

    while stack:
        r, c = stack[-1]
        neighbors: List[Tuple[Coord, Coord]] = []
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + 2 * dr, c + 2 * dc
            if 1 <= nr < size - 1 and 1 <= nc < size - 1 and (nr, nc) not in visited:
                neighbors.append(((r + dr, c + dc), (nr, nc)))
        if neighbors:
            wall_cell, next_cell = rng.choice(neighbors)
            cells[wall_cell[0]][wall_cell[1]] = int(Cell.EMPTY)
            cells[next_cell[0]][next_cell[1]] = int(Cell.EMPTY)
            visited.add(next_cell)
            stack.append(next_cell)
        else:
            stack.pop()

    # Add loops by knocking down some internal walls between open cells
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if cells[r][c] != int(Cell.WALL):
                continue
            # Horizontal or vertical bridge between two open cells
            horiz = (
                cells[r][c - 1] == int(Cell.EMPTY)
                and cells[r][c + 1] == int(Cell.EMPTY)
                and cells[r - 1][c] == int(Cell.WALL)
                and cells[r + 1][c] == int(Cell.WALL)
            )
            vert = (
                cells[r - 1][c] == int(Cell.EMPTY)
                and cells[r + 1][c] == int(Cell.EMPTY)
                and cells[r][c - 1] == int(Cell.WALL)
                and cells[r][c + 1] == int(Cell.WALL)
            )
            if (horiz or vert) and rng.random() < loop_prob:
                cells[r][c] = int(Cell.EMPTY)

    # Add fake shortcuts: open a tempting corridor toward finish that ends in a barrier
    num_fake = max(1, size // 7)
    for _ in range(num_fake):
        rr = rng.randrange(2, size - 2)
        cc = rng.randrange(2, size - 2)
        if cells[rr][cc] == int(Cell.WALL):
            # Only open if adjacent to an empty cell
            adj_empty = any(
                cells[rr + dr][cc + dc] == int(Cell.EMPTY) for dr, dc in HEADING_DELTAS
            )
            if adj_empty and (rr, cc) not in (start, finish):
                cells[rr][cc] = int(Cell.BARRIER)

    # Place barriers and oil on some open cells (never on start/finish)
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if (r, c) in (start, finish):
                continue
            if cells[r][c] == int(Cell.EMPTY):
                roll = rng.random()
                if roll < barrier_prob:
                    cells[r][c] = int(Cell.BARRIER)
                elif roll < barrier_prob + oil_prob:
                    cells[r][c] = int(Cell.OIL)

    cells[start[0]][start[1]] = int(Cell.START)
    cells[finish[0]][finish[1]] = int(Cell.FINISH)
    return cells, start, finish


def generate_map(
    seed: int,
    size: int = 15,
    loop_prob: float = 0.14,
    oil_prob: float = 0.08,
    barrier_prob: float = 0.04,
    max_attempts: int = 100,
) -> GridMap:
    """Generate a valid seeded GridMap verified by BFS to have a path from start to finish."""
    if size < 7 or size % 2 == 0:
        raise ValueError(f"Map size must be an odd integer >= 7, got {size}")

    for attempt in range(max_attempts):
        rng = random.Random(seed * 1009 + attempt)
        cells, start, finish = _carve_maze_with_features(
            rng=rng,
            size=size,
            loop_prob=loop_prob,
            oil_prob=oil_prob,
            barrier_prob=barrier_prob,
        )
        bfs_dist = compute_bfs_distances(cells, finish)
        start_dist = bfs_dist[start[0]][start[1]]
        if start_dist is not None and start_dist > 0:
            return GridMap(
                size=size,
                cells=cells,
                start=start,
                finish=finish,
                seed=seed,
                bfs_distances=bfs_dist,
                shortest_path_length=start_dist,
            )

    raise RuntimeError(f"Failed to generate a solvable {size}x{size} map for seed {seed}")


def build_map_splits(
    size: int = 15,
    n_train: int = 12,
    n_val: int = 6,
    n_test_seeds: int = 10,
    n_test_maps_per_seed: int = 10,
) -> Dict[str, object]:
    """Build disjoint seeded training, validation, and unseen test map splits."""
    train_maps = [generate_map(seed=1000 + i, size=size) for i in range(n_train)]
    val_maps = [generate_map(seed=2000 + i, size=size) for i in range(n_val)]
    test_suites: List[List[GridMap]] = []
    for s in range(n_test_seeds):
        suite = [
            generate_map(seed=10000 + s * 100 + m, size=size)
            for m in range(n_test_maps_per_seed)
        ]
        test_suites.append(suite)
    return {
        "train": train_maps,
        "val": val_maps,
        "test_suites": test_suites,
    }


def astar_shortest_path(grid_map: GridMap) -> Optional[int]:
    """Compute shortest-path step count from start to finish using A* (Manhattan heuristic)."""
    start = grid_map.start
    finish = grid_map.finish
    if grid_map.is_blocked(*start) or grid_map.is_blocked(*finish):
        return None
    if start == finish:
        return 0

    def heuristic(pos: Coord) -> int:
        return abs(pos[0] - finish[0]) + abs(pos[1] - finish[1])

    open_heap: List[Tuple[int, int, Coord]] = [(heuristic(start), 0, start)]
    g_score: Dict[Coord, int] = {start: 0}

    while open_heap:
        _, g, current = heapq.heappop(open_heap)
        if current == finish:
            return g
        if g > g_score.get(current, 10**9):
            continue
        r, c = current
        for dr, dc in HEADING_DELTAS:
            nr, nc = r + dr, c + dc
            if grid_map.is_blocked(nr, nc):
                continue
            nxt = (nr, nc)
            tentative_g = g + 1
            if tentative_g < g_score.get(nxt, 10**9):
                g_score[nxt] = tentative_g
                heapq.heappush(open_heap, (tentative_g + heuristic(nxt), tentative_g, nxt))

    return None

