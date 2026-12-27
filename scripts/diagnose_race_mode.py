"""Diagnostic: print unfinished runs in progressive race mode (size, seed, step limit, train eps, last 30 pos/actions)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.env import ACTION_NAMES, CarEnv
from cml.grid import generate_map
from cml.kb import KnowledgeBase
from cml.trainer import RewardConfig, run_episode


def main() -> None:
    seed = 42
    cfg = RewardConfig()
    kb = KnowledgeBase(max_buffer_size=1500)
    train_maps_9 = [generate_map(seed=6000 + i, size=9) for i in range(2)]
    train_maps_15 = [generate_map(seed=6100 + i, size=15) for i in range(2)]
    train_maps_21 = [generate_map(seed=6200 + i, size=21) for i in range(2)]
    train_by_size = {9: train_maps_9, 15: train_maps_15, 21: train_maps_21}

    cars = {}
    train_eps_count = {}
    for i in range(10):
        cid = f"Car-{i + 1}"
        cars[cid] = kb.build_agent(
            condition="solo",
            rng_seed=seed + i * 19,
            alpha=0.02 + 0.004 * (i % 3),
            gamma=cfg.gamma,
            epsilon_start=1.0,
            epsilon_min=0.10,
            epsilon_decay=0.92,
        )
        # Initial 15 episodes on 9x9
        for ep in range(15):
            gm = train_maps_9[ep % len(train_maps_9)]
            env = CarEnv(gm, rng_seed=seed + ep)
            run_episode(env, cars[cid], cfg, train=True, episode_seed=seed + ep)
        train_eps_count[cid] = 15

    active_ids = list(cars.keys())
    stages = [(1, 9, 6), (2, 15, 3), (3, 21, 1)]
    unfinished_printed = 0

    for round_num, map_size, keep_n in stages:
        race_seed = 8000 + round_num * 100 + seed
        race_map = generate_map(seed=race_seed, size=map_size)
        finishes = 0
        total_runs = 0
        car_scores = []

        for cid in active_ids:
            agent = cars[cid]
            fin_c = 0
            t_list = []
            for r_idx in range(5):
                env = CarEnv(race_map, rng_seed=seed + round_num * 1000 + r_idx)
                res = run_episode(
                    env,
                    agent,
                    cfg,
                    train=False,
                    episode_seed=seed + round_num * 1000 + r_idx,
                    initial_heading=r_idx % 4,
                )
                total_runs += 1
                if res.finished:
                    finishes += 1
                    fin_c += 1
                    t_list.append(res.steps + res.crashes + 2 * res.oil_steps)
                elif unfinished_printed < 6:
                    unfinished_printed += 1
                    last30 = [
                        (rec.position, ACTION_NAMES[rec.action], rec.outcome)
                        for rec in res.records[-30:]
                    ]
                    print(
                        f"[UNFINISHED] round={round_num} car={cid} run={r_idx} "
                        f"map_size={map_size}x{map_size} map_seed={race_seed} "
                        f"step_limit={env.max_steps} train_eps={train_eps_count[cid]}"
                    )
                    print(f"  last_30={last30}")

            avg_t = sum(t_list) / len(t_list) if t_list else 10**9
            car_scores.append((-(fin_c / 5.0), avg_t, cid))

        print(f"Round {round_num} ({map_size}x{map_size}, seed={race_seed}): finish_rate={finishes}/{total_runs} ({finishes/total_runs:.1%})")
        car_scores.sort()
        active_ids = [c[2] for c in car_scores[:keep_n]]

        if round_num < 3:
            t_maps = train_by_size[map_size]
            for cid in active_ids:
                for ep in range(10):
                    gm = t_maps[ep % len(t_maps)]
                    env = CarEnv(gm, rng_seed=seed + round_num * 300 + ep)
                    run_episode(env, cars[cid], cfg, train=True, episode_seed=seed + round_num * 300 + ep)
                train_eps_count[cid] += 10


if __name__ == "__main__":
    main()

