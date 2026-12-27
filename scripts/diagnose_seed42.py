"""Diagnostic script for 15x15 seed 42: LinearQ vs max_speed=1/no-oil vs Tabular Q(pos,heading,speed)."""

from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.agent import LinearQAgent, NUM_ACTIONS
from cml.env import CarEnv, CarState, StepInfo
from cml.grid import generate_map
from cml.logger import EpisodeTracker
from cml.trainer import RewardConfig, compute_step_reward, run_episode


class NoSlipSpeed1Env(CarEnv):
    """Diagnostic variant of CarEnv with max_speed=1 and no oil slip."""

    MAX_SPEED = 1

    def step(self, action: int) -> Tuple[CarState, StepInfo]:
        saved_on_oil = self.state.on_oil
        self.state.on_oil = False  # disable oil slip check without changing CarEnv
        new_state, info = super().step(action)
        # Restore true on_oil flag for observation/logging consistency
        new_state.on_oil = self.grid_map.is_oil(*new_state.pos)
        return new_state, info


class TabularQAgent:
    """Diagnostic-only tabular Q-learner keyed by (pos, heading, speed)."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.10,
        epsilon_decay: float = 0.985,
        rng_seed: int = 0,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(rng_seed)
        self.q: Dict[Tuple[Tuple[int, int], int, int], List[float]] = {}

    def _row(self, key: Tuple[Tuple[int, int], int, int]) -> List[float]:
        row = self.q.get(key)
        if row is None:
            row = [0.0] * NUM_ACTIONS
            self.q[key] = row
        return row

    def select_action(self, key: Tuple[Tuple[int, int], int, int], explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(NUM_ACTIONS)
        qs = self._row(key)
        mx = max(qs)
        best = [a for a, v in enumerate(qs) if v >= mx - 1e-12]
        return self.rng.choice(best)

    def update(
        self,
        key: Tuple[Tuple[int, int], int, int],
        action: int,
        reward: float,
        next_key: Tuple[Tuple[int, int], int, int],
        done: bool,
    ) -> None:
        qs = self._row(key)
        target = reward if done else reward + self.gamma * max(self._row(next_key))
        qs[action] += self.alpha * (target - qs[action])

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def run_linear_diag(label: str, env_cls, seed: int = 42, episodes: int = 500) -> None:
    gm = generate_map(seed=seed, size=15)
    env = env_cls(gm, rng_seed=0)
    agent = LinearQAgent(
        alpha=0.025,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_min=0.10,
        epsilon_decay=0.985,
        rng_seed=0,
    )
    cfg = RewardConfig()
    print(f"\n=== {label} (shortest_bfs={gm.shortest_path_length}, step_limit={env.max_steps}) ===")
    finishes_block = 0
    for ep in range(1, episodes + 1):
        res = run_episode(env, agent, cfg, train=True, episode_seed=ep)
        if res.finished:
            finishes_block += 1
        if ep % 50 == 0:
            print(
                f"  ep={ep:3d} | step_limit={env.max_steps} | epsilon={agent.epsilon:.3f} | "
                f"block_SR={finishes_block / 50:.2%}"
            )
            finishes_block = 0


def run_tabular_diag(seed: int = 42, episodes: int = 500) -> None:
    gm = generate_map(seed=seed, size=15)
    env = CarEnv(gm, rng_seed=0)
    agent = TabularQAgent(rng_seed=0)
    cfg = RewardConfig()
    print(f"\n=== Tabular Q(pos, heading, speed) on CarEnv (shortest_bfs={gm.shortest_path_length}, step_limit={env.max_steps}) ===")
    finishes_block = 0
    for ep in range(1, episodes + 1):
        s = env.reset(rng_seed=ep)
        tracker = EpisodeTracker(gm, s.pos)
        for _ in range(env.max_steps):
            key = (s.pos, s.heading, s.speed)
            act = agent.select_action(key, explore=True)
            ns, info = env.step(act)
            nkey = (ns.pos, ns.heading, ns.speed)
            done = info.finished or (ns.steps >= env.max_steps)
            outcome, _ = tracker.classify_step(ns, info)
            r = compute_step_reward(info.prev_bfs, info.next_bfs, outcome, info.entered_oil, info.slipped, info.finished, cfg)
            agent.update(key, act, r, nkey, done=info.finished)
            s = ns
            if done:
                break
        agent.decay_epsilon()
        if s.finished:
            finishes_block += 1
        if ep % 50 == 0:
            print(
                f"  ep={ep:3d} | step_limit={env.max_steps} | epsilon={agent.epsilon:.3f} | "
                f"block_SR={finishes_block / 50:.2%}"
            )
            finishes_block = 0


if __name__ == "__main__":
    run_linear_diag("1) Current LinearQAgent (max_speed=2, oil_slip=0.35)", CarEnv)
    run_linear_diag("2) LinearQAgent (max_speed=1, no oil slip)", NoSlipSpeed1Env)
    run_tabular_diag()

