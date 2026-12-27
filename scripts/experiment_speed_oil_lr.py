"""Ablation on 9x9 seed 8142 (speed1+oil, speed2+no-oil) and 1000-ep constant vs decaying LR."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.agent import LinearQAgent
from cml.env import CarEnv
from cml.grid import Cell, generate_map
from cml.trainer import RewardConfig, run_episode


class Speed1WithOilEnv(CarEnv):
    MAX_SPEED = 1


class Speed2NoOilEnv(CarEnv):
    MAX_SPEED = 2

    def __init__(self, grid_map, max_steps=None, rng_seed=0):
        cells_no_oil = [
            [int(Cell.EMPTY) if c == int(Cell.OIL) else c for c in row]
            for row in grid_map.cells
        ]
        super().__init__(replace(grid_map, cells=cells_no_oil), max_steps=max_steps, rng_seed=rng_seed)


def evaluate_20(env_cls, gm, agent: LinearQAgent, cfg: RewardConfig, max_steps: int, seed_base: int) -> float:
    fin = 0
    for i in range(20):
        env = env_cls(gm, max_steps=max_steps, rng_seed=seed_base + i)
        res = run_episode(env, agent, cfg, train=False, episode_seed=seed_base + i, initial_heading=i % 4)
        if res.finished:
            fin += 1
    return fin / 20.0


def run_ablation(label: str, env_cls, gm, max_steps: int = 243, n_seeds: int = 10, episodes: int = 500) -> None:
    print(f"\n=== {label} (9x9 seed={gm.seed}, limit={max_steps}, {n_seeds} seeds, {episodes} eps) ===", flush=True)
    cfg = RewardConfig()
    cps = list(range(0, episodes + 1, 25))
    sr_by_cp: dict[int, list[float]] = {cp: [] for cp in cps}

    for s in range(n_seeds):
        agent = LinearQAgent(alpha=0.025, gamma=cfg.gamma, epsilon_start=1.0, epsilon_min=0.10, epsilon_decay=0.985, rng_seed=s)
        sr_by_cp[0].append(evaluate_20(env_cls, gm, agent, cfg, max_steps, 10000 + s * 100))
        for ep in range(1, episodes + 1):
            env = env_cls(gm, max_steps=max_steps, rng_seed=s * 1000 + ep)
            run_episode(env, agent, cfg, train=True, episode_seed=s * 1000 + ep)
            if ep % 25 == 0:
                sr_by_cp[ep].append(evaluate_20(env_cls, gm, agent, cfg, max_steps, 10000 + s * 100))

    for cp in (0, 25, 50, 100, 150, 200, 250, 300, 400, 500):
        if cp in sr_by_cp:
            vals = sr_by_cp[cp]
            print(f"  ep={cp:3d} | mean_SR={statistics.mean(vals):5.1%} | std={statistics.stdev(vals):5.1%} (min={min(vals):5.1%}, max={max(vals):5.1%})", flush=True)


def select_lr_decay_on_validation(val_maps, cfg: RewardConfig, max_steps: int = 243) -> tuple[float, float]:
    """Select (alpha_decay, alpha_min) using validation maps ONLY."""
    candidates = [(0.996, 0.002), (0.992, 0.002), (0.995, 0.005)]
    best = candidates[0]
    best_score = -1e9
    print("\n=== Validation LR Decay Selection (val_maps seeds 2000..2002) ===", flush=True)
    for decay, a_min in candidates:
        fin_rates = []
        drops = 0
        for m_idx, gm in enumerate(val_maps):
            agent = LinearQAgent(alpha=0.025, gamma=cfg.gamma, epsilon_start=1.0, epsilon_min=0.10, epsilon_decay=0.985, rng_seed=m_idx)
            prev_sr = None
            for ep in range(1, 301):
                env = CarEnv(gm, max_steps=max_steps, rng_seed=m_idx * 1000 + ep)
                run_episode(env, agent, cfg, train=True, episode_seed=m_idx * 1000 + ep)
                agent.alpha = max(a_min, agent.alpha * decay)
                if ep % 25 == 0:
                    sr = evaluate_20(CarEnv, gm, agent, cfg, max_steps, 20000 + m_idx * 100)
                    fin_rates.append(sr)
                    if prev_sr == 1.0 and sr < 0.5:
                        drops += 1
                    prev_sr = sr
        mean_sr = statistics.mean(fin_rates)
        score = mean_sr - 0.05 * drops
        print(f"  decay={decay}, alpha_min={a_min} -> val_mean_SR={mean_sr:5.1%}, drops_100_to_<50={drops}, score={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best = (decay, a_min)
    print(f"  Selected on validation: decay={best[0]}, alpha_min={best[1]}", flush=True)
    return best


def run_1000_lr_comparison(label: str, gm, cfg: RewardConfig, alpha_decay: float, alpha_min: float, max_steps: int = 243, n_seeds: int = 10) -> None:
    print(f"\n=== {label} (1000 eps, 10 seeds, eval every 25, limit={max_steps}) ===", flush=True)
    cps = list(range(0, 1001, 25))
    seed_histories: list[list[float]] = []
    drops_100_to_lt50 = 0

    for s in range(n_seeds):
        agent = LinearQAgent(alpha=0.025, gamma=cfg.gamma, epsilon_start=1.0, epsilon_min=0.10, epsilon_decay=0.985, rng_seed=s)
        hist = [evaluate_20(CarEnv, gm, agent, cfg, max_steps, 10000 + s * 100)]
        prev_sr = hist[0]
        for ep in range(1, 1001):
            env = CarEnv(gm, max_steps=max_steps, rng_seed=s * 1000 + ep)
            run_episode(env, agent, cfg, train=True, episode_seed=s * 1000 + ep)
            if alpha_decay < 1.0:
                agent.alpha = max(alpha_min, agent.alpha * alpha_decay)
            if ep % 25 == 0:
                sr = evaluate_20(CarEnv, gm, agent, cfg, max_steps, 10000 + s * 100)
                hist.append(sr)
                if prev_sr == 1.0 and sr < 0.50:
                    drops_100_to_lt50 += 1
                prev_sr = sr
        seed_histories.append(hist)

    seed_means = [statistics.mean(h[1:]) for h in seed_histories]
    final_srs = [h[-1] for h in seed_histories]
    worst_idx = min(range(n_seeds), key=lambda i: seed_means[i])

    print(f"  Overall mean SR (eps 25..1000): {statistics.mean(seed_means):5.1%} (std={statistics.stdev(seed_means):5.1%})", flush=True)
    print(f"  Final ep=1000 mean SR         : {statistics.mean(final_srs):5.1%} (min={min(final_srs):5.1%}, max={max(final_srs):5.1%})", flush=True)
    print(f"  Worst seed                    : seed={worst_idx} (mean_SR={seed_means[worst_idx]:5.1%}, final_SR={final_srs[worst_idx]:5.1%})", flush=True)
    print(f"  Drops from 100% to <50%       : {drops_100_to_lt50} across 10 seeds ({len(cps)-1} transitions/seed)", flush=True)
    for idx in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40):
        cp = cps[idx]
        vals = [h[idx] for h in seed_histories]
        print(f"    ep={cp:4d} | mean_SR={statistics.mean(vals):5.1%} | min={min(vals):5.1%}, max={max(vals):5.1%}", flush=True)


def main() -> None:
    gm = generate_map(seed=8142, size=9)
    cfg = RewardConfig()
    run_ablation("(a) Speed=1 WITH oil", Speed1WithOilEnv, gm, max_steps=243, n_seeds=10, episodes=500)
    run_ablation("(b) Speed=2 WITHOUT oil", Speed2NoOilEnv, gm, max_steps=243, n_seeds=10, episodes=500)

    val_maps = [generate_map(seed=2000 + i, size=9) for i in range(3)]
    best_decay, best_min = select_lr_decay_on_validation(val_maps, cfg, max_steps=243)

    run_1000_lr_comparison("Constant LR (alpha=0.025)", gm, cfg, alpha_decay=1.0, alpha_min=0.025)
    run_1000_lr_comparison(f"Decaying LR (decay={best_decay}, min={best_min})", gm, cfg, alpha_decay=best_decay, alpha_min=best_min)


if __name__ == "__main__":
    main()

