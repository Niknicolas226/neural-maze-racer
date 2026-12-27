"""Rerun A1, A2, and C1 over 10 training seeds, testing every 25 eps up to 500 (20 test runs each)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.agent import LinearQAgent
from cml.env import Action, CarEnv
from cml.grid import Cell, generate_map
from cml.trainer import RewardConfig, run_episode


class MaxSpeed1NoOilEnv(CarEnv):
    """CarEnv with MAX_SPEED=1 and no oil cells."""

    MAX_SPEED = 1

    def __init__(self, grid_map, max_steps=None, rng_seed=0):
        cells_no_oil = [
            [int(Cell.EMPTY) if c == int(Cell.OIL) else c for c in row]
            for row in grid_map.cells
        ]
        super().__init__(replace(grid_map, cells=cells_no_oil), max_steps=max_steps, rng_seed=rng_seed)


def evaluate_20(env_cls, gm, agent: LinearQAgent, cfg: RewardConfig, max_steps: int, seed_base: int) -> tuple[float, float]:
    finishes = 0
    brake_cnt = 0
    total_act = 0
    for i in range(20):
        env = env_cls(gm, max_steps=max_steps, rng_seed=seed_base + i)
        res = run_episode(
            env,
            agent,
            cfg,
            train=False,
            episode_seed=seed_base + i,
            initial_heading=i % 4,
        )
        if res.finished:
            finishes += 1
        for r in res.records:
            total_act += 1
            if r.action == int(Action.BRAKE):
                brake_cnt += 1
    return finishes / 20.0, brake_cnt / max(1, total_act)


def run_condition(label: str, env_cls, gm, max_steps: int, n_seeds: int = 10) -> None:
    print(f"\n=== {label} (9x9 seed={gm.seed}, step_limit={max_steps}, {n_seeds} seeds x 20 eval runs) ===", flush=True)
    cfg = RewardConfig()
    checkpoints = list(range(0, 501, 25))
    sr_by_cp: dict[int, list[float]] = {cp: [] for cp in checkpoints}
    br_by_cp: dict[int, list[float]] = {cp: [] for cp in checkpoints}

    for s in range(n_seeds):
        agent = LinearQAgent(
            alpha=0.025,
            gamma=cfg.gamma,
            epsilon_start=1.0,
            epsilon_min=0.10,
            epsilon_decay=0.985,
            rng_seed=s,
        )
        sr0, br0 = evaluate_20(env_cls, gm, agent, cfg, max_steps, seed_base=10000 + s * 100)
        sr_by_cp[0].append(sr0)
        br_by_cp[0].append(br0)

        for ep in range(1, 501):
            env = env_cls(gm, max_steps=max_steps, rng_seed=s * 1000 + ep)
            run_episode(env, agent, cfg, train=True, episode_seed=s * 1000 + ep)
            if ep % 25 == 0:
                sr, br = evaluate_20(env_cls, gm, agent, cfg, max_steps, seed_base=10000 + s * 100)
                sr_by_cp[ep].append(sr)
                br_by_cp[ep].append(br)

    for cp in checkpoints:
        srs = sr_by_cp[cp]
        brs = br_by_cp[cp]
        mean_sr = statistics.mean(srs)
        std_sr = statistics.stdev(srs) if len(srs) > 1 else 0.0
        min_sr, max_sr = min(srs), max(srs)
        mean_br = statistics.mean(brs)
        print(
            f"  ep={cp:3d} | mean_SR={mean_sr:5.1%} | std={std_sr:5.1%} (min={min_sr:5.1%}, max={max_sr:5.1%}) | brake_share={mean_br:5.1%}",
            flush=True,
        )


def main() -> None:
    gm = generate_map(seed=8142, size=9)
    old_limit = gm.size * gm.size * 2      # 162
    scaled_limit = gm.size * gm.size * 3   # 243
    run_condition("A1. Standard CarEnv, OLD limit", CarEnv, gm, old_limit, n_seeds=10)
    run_condition("A2. Standard CarEnv, SCALED limit", CarEnv, gm, scaled_limit, n_seeds=10)
    run_condition("C1. MaxSpeed1+NoOil, SCALED limit", MaxSpeed1NoOilEnv, gm, scaled_limit, n_seeds=10)


if __name__ == "__main__":
    main()

