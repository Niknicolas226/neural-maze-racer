"""Fair experiment runner (10 seeds x 10 unseen maps), Wilcoxon signed-rank test, and 95% CIs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from cml.agent import LinearQAgent
from cml.env import CarEnv
from cml.grid import GridMap, build_map_splits
from cml.kb import KnowledgeBase
from cml.trainer import RewardConfig, run_episode, select_epsilon_on_validation


def build_training_kb(
    train_maps: Sequence[GridMap],
    reward_cfg: RewardConfig,
    episodes_per_round: int = 25,
    rounds: int = 2,
    max_buffer_size: int = 1500,
    seed: int = 0,
    kb_save_dir: Optional[str] = None,
) -> KnowledgeBase:
    """Build a KnowledgeBase exclusively from training maps, saving versions after each round."""
    kb = KnowledgeBase(max_buffer_size=max_buffer_size)
    agent = LinearQAgent(
        alpha=0.025,
        gamma=reward_cfg.gamma,
        epsilon_start=1.0,
        epsilon_min=0.10,
        epsilon_decay=0.94,
        rng_seed=seed,
    )

    for rnd in range(rounds):
        steps_this_round = 0
        eps_this_round = 0
        for m_idx, gm in enumerate(train_maps):
            env = CarEnv(gm, rng_seed=seed + rnd * 100 + m_idx)
            for ep in range(episodes_per_round):
                res = run_episode(
                    env,
                    agent,
                    reward_cfg,
                    train=True,
                    episode_seed=seed + rnd * 1000 + m_idx * 50 + ep,
                )
                kb.add_records(res.records, mistakes_only=True)
                steps_this_round += res.steps
                eps_this_round += 1

        kb.update_shared_weights(agent.clone_weights(), blend=1.0 if rnd == 0 else 0.7)
        kb.bump_version(episodes_added=eps_this_round, steps_added=steps_this_round)
        if kb_save_dir is not None:
            kb.save_version(kb_save_dir)

    return kb


def evaluate_zero_shot(
    maps: Sequence[GridMap],
    agent: LinearQAgent,
    reward_cfg: RewardConfig,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate an agent without extra practice (train=False) across a set of maps."""
    finishes = 0
    steps_list: List[int] = []
    crashes_total = 0
    dead_ends_total = 0
    loops_total = 0
    efficiencies: List[float] = []

    for idx, gm in enumerate(maps):
        env = CarEnv(gm, rng_seed=seed + idx)
        res = run_episode(env, agent, reward_cfg, train=False, episode_seed=seed + idx)
        crashes_total += res.crashes
        dead_ends_total += res.dead_end_entries
        loops_total += res.loops
        if res.finished:
            finishes += 1
            steps_list.append(res.steps)
            if res.path_efficiency is not None:
                efficiencies.append(res.path_efficiency)

    n = max(1, len(maps))
    return {
        "success_rate": finishes / n,
        "avg_finish_time": sum(steps_list) / len(steps_list) if steps_list else float("nan"),
        "avg_crashes": crashes_total / n,
        "avg_dead_ends": dead_ends_total / n,
        "avg_loops": loops_total / n,
        "avg_path_efficiency": sum(efficiencies) / len(efficiencies) if efficiencies else float("nan"),
    }


@dataclass
class MapEvalResult:
    """Results of running one condition on one unseen map up to `budget` episodes."""

    episodes_to_80: int
    reached_80: bool
    success_rate: float
    avg_finish_time: Optional[float]
    avg_crashes: float
    avg_path_efficiency: Optional[float]
    avg_dead_ends: float
    avg_loops: float


def evaluate_car_on_map(
    gm: GridMap,
    kb: KnowledgeBase,
    condition: str,
    reward_cfg: RewardConfig,
    budget: int = 60,
    window: int = 10,
    threshold: float = 0.80,
    seed: int = 0,
    epsilon_start: float = 1.0,
    eval_runs: int = 5,
    eval_every: Optional[int] = None,
) -> MapEvalResult:
    """Train a car under `condition` on an unseen map; measure 80% threshold with learning & exploration OFF."""
    step_eval = eval_every if eval_every is not None else (5 if budget >= 10 else 1)
    agent = kb.build_agent(
        condition=condition,
        rng_seed=seed,
        alpha=0.025,
        gamma=reward_cfg.gamma,
        epsilon_start=epsilon_start,
        epsilon_min=0.10,
        epsilon_decay=0.92,
    )
    env = CarEnv(gm, rng_seed=seed)

    episodes_to_80 = budget
    reached_80 = False

    finishes = 0
    finish_times: List[int] = []
    efficiencies: List[float] = []
    crashes_total = 0
    dead_ends_total = 0
    loops_total = 0

    for ep in range(1, budget + 1):
        res = run_episode(env, agent, reward_cfg, train=True, episode_seed=seed + ep)
        crashes_total += res.crashes
        dead_ends_total += res.dead_end_entries
        loops_total += res.loops
        if res.finished:
            finishes += 1
            finish_times.append(res.steps)
            if res.path_efficiency is not None:
                efficiencies.append(res.path_efficiency)

        if not reached_80 and (ep % step_eval == 0 or ep == budget):
            eval_fin = 0
            for e_idx in range(eval_runs):
                eres = run_episode(
                    env,
                    agent,
                    reward_cfg,
                    train=False,
                    episode_seed=seed + 10000 + e_idx,
                    initial_heading=e_idx % 4,
                )
                if eres.finished:
                    eval_fin += 1
            if eval_fin / float(eval_runs) >= threshold:
                episodes_to_80 = ep
                reached_80 = True

    return MapEvalResult(
        episodes_to_80=episodes_to_80,
        reached_80=reached_80,
        success_rate=finishes / float(budget),
        avg_finish_time=sum(finish_times) / len(finish_times) if finish_times else None,
        avg_crashes=crashes_total / float(budget),
        avg_path_efficiency=sum(efficiencies) / len(efficiencies) if efficiencies else None,
        avg_dead_ends=dead_ends_total / float(budget),
        avg_loops=loops_total / float(budget),
    )


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test (with zero-diff exclusion & tie correction)."""
    diffs = [xi - yi for xi, yi in zip(x, y) if abs(xi - yi) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"n": 0.0, "W": 0.0, "z": 0.0, "p_value": 1.0}

    abs_indexed = sorted((abs(d), idx, d) for idx, d in enumerate(diffs))
    ranks = [0.0] * n
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j < n and abs(abs_indexed[j][0] - abs_indexed[i][0]) < 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        count = j - i
        if count > 1:
            tie_correction += count * (count * count - 1)
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    w_pos = sum(ranks[k] for k in range(n) if abs_indexed[k][2] > 0)
    w_neg = sum(ranks[k] for k in range(n) if abs_indexed[k][2] < 0)
    w_stat = min(w_pos, w_neg)

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - tie_correction / 2.0) / 24.0
    if var_w <= 0:
        return {"n": float(n), "W": w_stat, "z": 0.0, "p_value": 1.0}

    # Continuity correction
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_value = math.erfc(z / math.sqrt(2.0))
    return {"n": float(n), "W": w_stat, "z": z, "p_value": p_value}


def bootstrap_ci_95(values: Sequence[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using percentile bootstrap 95% CI."""
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return (float("nan"), float("nan"), float("nan"))
    mean_val = sum(clean) / len(clean)
    if len(clean) == 1:
        return (mean_val, mean_val, mean_val)
    rng = random.Random(seed)
    n = len(clean)
    means: List[float] = []
    for _ in range(n_boot):
        sample = [clean[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return (mean_val, lo, hi)


def run_fair_experiment(
    size: int = 15,
    n_train: int = 10,
    n_val: int = 4,
    n_seeds: int = 10,
    n_maps_per_seed: int = 10,
    budget: int = 60,
    window: int = 10,
    reward_cfg: Optional[RewardConfig] = None,
    kb_save_dir: Optional[str] = None,
    epsilon_start: Optional[float] = None,
) -> Dict[str, object]:
    """Run the 10-seed x 10-unseen-map paired experiment across all 5 conditions."""
    splits = build_map_splits(
        size=size,
        n_train=n_train,
        n_val=n_val,
        n_test_seeds=n_seeds,
        n_test_maps_per_seed=n_maps_per_seed,
    )
    train_maps: List[GridMap] = splits["train"]  # type: ignore[assignment]
    val_maps: List[GridMap] = splits["val"]  # type: ignore[assignment]
    test_suites: List[List[GridMap]] = splits["test_suites"]  # type: ignore[assignment]
    cfg = reward_cfg or RewardConfig()

    if epsilon_start is None:
        chosen_eps, eps_rows = select_epsilon_on_validation(
            val_maps=val_maps,
            reward_cfg=cfg,
            candidates=(0.3, 1.0),
            episodes_per_map=min(25, budget),
            seed=0,
        )
    else:
        chosen_eps = float(epsilon_start)
        eps_rows = []

    kb = build_training_kb(
        train_maps=train_maps,
        reward_cfg=cfg,
        episodes_per_round=20,
        rounds=2,
        seed=0,
        kb_save_dir=kb_save_dir,
    )

    conditions = ("solo", "shared", "shuffled", "weights-only", "buffer-only")
    seed_means: Dict[str, List[float]] = {c: [] for c in conditions}
    censored_counts: Dict[str, int] = {c: 0 for c in conditions}
    other_metrics: Dict[str, Dict[str, List[float]]] = {
        c: {
            "success_rate": [],
            "finish_time": [],
            "crashes": [],
            "path_efficiency": [],
            "dead_ends": [],
            "loops": [],
        }
        for c in conditions
    }

    for s_idx, suite in enumerate(test_suites):
        for cond in conditions:
            ep80_vals: List[int] = []
            sr_vals: List[float] = []
            ft_vals: List[float] = []
            cr_vals: List[float] = []
            pe_vals: List[float] = []
            de_vals: List[float] = []
            lp_vals: List[float] = []

            for m_idx, gm in enumerate(suite):
                res = evaluate_car_on_map(
                    gm=gm,
                    kb=kb,
                    condition=cond,
                    reward_cfg=cfg,
                    budget=budget,
                    window=window,
                    threshold=0.80,
                    seed=s_idx * 100 + m_idx,
                    epsilon_start=chosen_eps,
                )
                ep80_vals.append(res.episodes_to_80)
                if not res.reached_80:
                    censored_counts[cond] += 1
                sr_vals.append(res.success_rate)
                if res.avg_finish_time is not None:
                    ft_vals.append(res.avg_finish_time)
                cr_vals.append(res.avg_crashes)
                if res.avg_path_efficiency is not None:
                    pe_vals.append(res.avg_path_efficiency)
                de_vals.append(res.avg_dead_ends)
                lp_vals.append(res.avg_loops)

            seed_means[cond].append(sum(ep80_vals) / len(ep80_vals))
            other_metrics[cond]["success_rate"].append(sum(sr_vals) / len(sr_vals))
            other_metrics[cond]["finish_time"].append(
                sum(ft_vals) / len(ft_vals) if ft_vals else float("nan")
            )
            other_metrics[cond]["crashes"].append(sum(cr_vals) / len(cr_vals))
            other_metrics[cond]["path_efficiency"].append(
                sum(pe_vals) / len(pe_vals) if pe_vals else float("nan")
            )
            other_metrics[cond]["dead_ends"].append(sum(de_vals) / len(de_vals))
            other_metrics[cond]["loops"].append(sum(lp_vals) / len(lp_vals))

    # Zero-shot generalization gap (training vs unseen without extra practice)
    unseen_flat = [gm for suite in test_suites for gm in suite[:2]]
    zero_shot: Dict[str, Dict[str, float]] = {}
    for cond in conditions:
        eval_agent = kb.build_agent(condition=cond, rng_seed=0, replay_samples=120)
        train_eval = evaluate_zero_shot(train_maps, eval_agent, cfg, seed=10)
        unseen_eval = evaluate_zero_shot(unseen_flat, eval_agent, cfg, seed=20)
        zero_shot[cond] = {
            "train_success": train_eval["success_rate"],
            "unseen_success": unseen_eval["success_rate"],
            "generalization_gap": train_eval["success_rate"] - unseen_eval["success_rate"],
        }

    # Paired Wilcoxon tests on seed-level means
    wilcoxon_shared_vs_solo = wilcoxon_signed_rank(seed_means["shared"], seed_means["solo"])
    wilcoxon_shared_vs_shuffled = wilcoxon_signed_rank(seed_means["shared"], seed_means["shuffled"])
    wilcoxon_shuffled_vs_solo = wilcoxon_signed_rank(seed_means["shuffled"], seed_means["solo"])
    wilcoxon_weights_vs_solo = wilcoxon_signed_rank(seed_means["weights-only"], seed_means["solo"])
    wilcoxon_buffer_vs_solo = wilcoxon_signed_rank(seed_means["buffer-only"], seed_means["solo"])

    ci_95 = {cond: bootstrap_ci_95(seed_means[cond], seed=42) for cond in conditions}

    return {
        "size": size,
        "n_seeds": n_seeds,
        "n_maps_per_seed": n_maps_per_seed,
        "budget": budget,
        "epsilon_start": chosen_eps,
        "epsilon_validation_rows": eps_rows,
        "kb_training_episodes": kb.training_episodes,
        "kb_training_steps": kb.training_steps,
        "kb_version": kb.version,
        "kb_buffer_size": len(kb.mistake_buffer),
        "seed_means_episodes_to_80": seed_means,
        "ci_95_episodes_to_80": ci_95,
        "censored_counts": censored_counts,
        "wilcoxon": {
            "shared_vs_solo": wilcoxon_shared_vs_solo,
            "shared_vs_shuffled": wilcoxon_shared_vs_shuffled,
            "shuffled_vs_solo": wilcoxon_shuffled_vs_solo,
            "weights_only_vs_solo": wilcoxon_weights_vs_solo,
            "buffer_only_vs_solo": wilcoxon_buffer_vs_solo,
        },
        "other_metrics_ci": {
            cond: {m: bootstrap_ci_95(vals, seed=42) for m, vals in mdict.items()}
            for cond, mdict in other_metrics.items()
        },
        "zero_shot_gap": zero_shot,
    }

