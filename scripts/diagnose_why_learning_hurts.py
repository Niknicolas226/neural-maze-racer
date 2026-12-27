"""Diagnostic: find out why learning hurts on one 9x9 map (items 1-5, no library code changes)."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.agent import LinearQAgent
from cml.env import ACTION_NAMES, Action, CarEnv
from cml.grid import Cell, generate_map
from cml.trainer import RewardConfig, run_episode


class MaxSpeed1NoOilEnv(CarEnv):
    """Diagnostic-only CarEnv with MAX_SPEED=1 and no oil cells."""

    MAX_SPEED = 1

    def __init__(self, grid_map, max_steps=None, rng_seed=0):
        # Copy map without oil cells
        cells_no_oil = [
            [int(Cell.EMPTY) if c == int(Cell.OIL) else c for c in row]
            for row in grid_map.cells
        ]
        from dataclasses import replace
        clean_map = replace(grid_map, cells=cells_no_oil)
        super().__init__(clean_map, max_steps=max_steps, rng_seed=rng_seed)


def weight_stats(agent: LinearQAgent) -> tuple[float, float]:
    flat = [w for row in agent.weights for w in row]
    l2 = math.sqrt(sum(w * w for w in flat))
    mx = max((abs(w) for w in flat), default=0.0)
    return l2, mx


def run_eval(env_cls, gm, agent, cfg, max_steps, use_lb, use_tr, n_eval=8):
    fin = 0
    act_counts = Counter()
    for i in range(n_eval):
        env = env_cls(gm, max_steps=max_steps, rng_seed=1000 + i)
        res = run_episode(
            env,
            agent,
            cfg,
            train=False,
            episode_seed=1000 + i,
            initial_heading=i % 4,
            use_loop_breaker=use_lb,
            use_tremaux=use_tr,
        )
        if res.finished:
            fin += 1
        for r in res.records:
            act_counts[ACTION_NAMES[r.action]] += 1
    l2, mx = weight_stats(agent)
    return fin / float(n_eval), l2, mx, dict(act_counts)


def run_suite(label: str, env_cls, gm, max_steps: int, use_lb: bool, use_tr: bool) -> None:
    print(f"\n=== {label} (map=9x9 seed={gm.seed}, step_limit={max_steps}, lb={use_lb}, tremaux={use_tr}) ===")
    cfg = RewardConfig()
    agent = LinearQAgent(alpha=0.025, gamma=cfg.gamma, epsilon_start=1.0, epsilon_min=0.10, epsilon_decay=0.985, rng_seed=42)
    checkpoints = {0, 25, 100, 500}
    reward_by_outcome = {}

    if 0 in checkpoints:
        sr, l2, mx, acts = run_eval(env_cls, gm, agent, cfg, max_steps, use_lb, use_tr)
        print(f"  ep=  0 | eval_SR={sr:5.1%} | W_L2={l2:6.2f} max|W|={mx:5.2f} | actions={acts}")

    for ep in range(1, 501):
        env = env_cls(gm, max_steps=max_steps, rng_seed=ep)
        res = run_episode(
            env,
            agent,
            cfg,
            train=True,
            episode_seed=ep,
            use_loop_breaker=use_lb,
            use_tremaux=use_tr,
        )
        for r in res.records:
            reward_by_outcome.setdefault(r.outcome, []).append(r.reward)
        if ep in checkpoints:
            sr, l2, mx, acts = run_eval(env_cls, gm, agent, cfg, max_steps, use_lb, use_tr)
            print(f"  ep={ep:3d} | eval_SR={sr:5.1%} | W_L2={l2:6.2f} max|W|={mx:5.2f} | actions={acts}")

    # Print reward sign summary
    print("  Reward signs by outcome:")
    for out, vals in sorted(reward_by_outcome.items()):
        print(f"    {out:10s}: n={len(vals):6d} min={min(vals):+6.2f} mean={sum(vals)/len(vals):+6.2f} max={max(vals):+6.2f}")


def main() -> None:
    gm = generate_map(seed=8142, size=9)
    old_limit = gm.size * gm.size * 2      # 162
    scaled_limit = gm.size * gm.size * 3   # 243
    print(f"9x9 Map seed={gm.seed}, shortest_bfs={gm.shortest_path_length}, old_limit={old_limit}, scaled_limit={scaled_limit}")

    # Item 1 & 4: No helpers vs With helpers, old vs scaled step limit
    run_suite("A1. Standard CarEnv, NO helpers, OLD limit", CarEnv, gm, old_limit, False, False)
    run_suite("A2. Standard CarEnv, NO helpers, SCALED limit", CarEnv, gm, scaled_limit, False, False)
    run_suite("B1. Standard CarEnv, WITH helpers, OLD limit", CarEnv, gm, old_limit, True, True)
    run_suite("B2. Standard CarEnv, WITH helpers, SCALED limit", CarEnv, gm, scaled_limit, True, True)

    # Item 5: Max speed 1 and no oil
    run_suite("C1. MaxSpeed1+NoOil, NO helpers, SCALED limit", MaxSpeed1NoOilEnv, gm, scaled_limit, False, False)
    run_suite("C2. MaxSpeed1+NoOil, WITH helpers, SCALED limit", MaxSpeed1NoOilEnv, gm, scaled_limit, True, True)


if __name__ == "__main__":
    main()

