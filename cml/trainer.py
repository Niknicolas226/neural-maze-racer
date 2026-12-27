"""Training loop, potential-based reward shaping, and validation tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from cml.agent import LinearQAgent
from cml.env import CarEnv
from cml.grid import GridMap
from cml.helpers import select_action_with_helpers
from cml.logger import EpisodeTracker, StepRecord
from cml.sensors import extract_features


@dataclass
class RewardConfig:
    """Reward parameters for potential-based shaping and mistake penalties."""

    k_potential: float = 1.0
    gamma: float = 0.95
    step_cost: float = 0.05
    finish_reward: float = 10.0
    crash_penalty: float = 0.8
    loop_penalty: float = 0.4
    dead_end_penalty: float = 0.5
    oil_penalty: float = 0.2
    stuck_penalty: float = 0.6


@dataclass
class EpisodeResult:
    """Metrics and step records from a single episode."""

    finished: bool
    steps: int
    crashes: int
    dead_end_entries: int
    loops: int
    total_reward: float
    shortest_path_length: int
    records: List[StepRecord]
    cells_travelled: int = 0
    oil_steps: int = 0
    wrong_steps: int = 0

    @property
    def path_efficiency(self) -> Optional[float]:
        if not self.finished:
            return None
        denom = self.cells_travelled if self.cells_travelled > 0 else self.steps
        if denom <= 0:
            return None
        return min(1.0, self.shortest_path_length / float(denom))


def compute_step_reward(
    prev_bfs: int,
    next_bfs: int,
    outcome: str,
    entered_oil: bool,
    slipped: bool,
    finished: bool,
    cfg: RewardConfig,
) -> float:
    """Reward = k * (d_now - d_next) - step_cost - penalties + finish_reward."""
    shaping = cfg.k_potential * float(prev_bfs - next_bfs)

    penalties = 0.0
    if outcome == "crash":
        penalties += cfg.crash_penalty
    elif outcome == "loop":
        penalties += cfg.loop_penalty
    elif outcome == "dead end":
        penalties += cfg.dead_end_penalty
    elif outcome == "stuck":
        penalties += cfg.stuck_penalty

    if entered_oil or slipped:
        penalties += cfg.oil_penalty

    finish_bonus = cfg.finish_reward if finished else 0.0
    return shaping - cfg.step_cost - penalties + finish_bonus


def run_episode(
    env: CarEnv,
    agent: LinearQAgent,
    reward_cfg: RewardConfig,
    train: bool = True,
    episode_seed: Optional[int] = None,
    race_id: Optional[str] = None,
    round_num: Optional[int] = None,
    car_id: Optional[str] = None,
    initial_heading: Optional[int] = None,
    use_loop_breaker: bool = False,
    use_tremaux: bool = False,
    no_learning: bool = False,
) -> EpisodeResult:
    """Run one episode, optionally updating the agent online."""
    state = env.reset(rng_seed=episode_seed, initial_heading=initial_heading)
    tracker = EpisodeTracker(env.grid_map, state.pos)
    total_reward = 0.0
    oil_steps = 0
    effective_train = train and (not no_learning)

    for _ in range(env.max_steps):
        f_now = extract_features(env.grid_map, state)
        qs_now = agent.q_values(f_now)
        base_action = agent.select_action(f_now, explore=effective_train)
        action = select_action_with_helpers(
            grid_map=env.grid_map,
            state=state,
            visit_counts=tracker.visit_counts,
            base_action=base_action,
            q_values=qs_now,
            use_loop_breaker=use_loop_breaker,
            use_tremaux=use_tremaux,
            no_learning=no_learning,
        )
        next_state, info = env.step(action)
        f_next = extract_features(env.grid_map, next_state)
        done = info.finished or (next_state.steps >= env.max_steps)

        outcome, flags = tracker.classify_step(next_state, info)
        tracker.outcome_counts[outcome] += 1
        if next_state.on_oil:
            oil_steps += 1

        reward = compute_step_reward(
            prev_bfs=info.prev_bfs,
            next_bfs=info.next_bfs,
            outcome=outcome,
            entered_oil=info.entered_oil,
            slipped=info.slipped,
            finished=info.finished,
            cfg=reward_cfg,
        )
        total_reward += reward

        rec = StepRecord(
            state_features=f_now,
            action=action,
            reward=reward,
            next_features=f_next,
            outcome=outcome,
            done=done,
            race_id=race_id,
            round=round_num,
            car_id=car_id,
            map_seed=env.grid_map.seed,
            t=next_state.steps,
            position=next_state.pos,
            on_oil=next_state.on_oil,
            finished=info.finished,
            crash=flags["crash"],
            wrong_step=flags["wrong_step"],
            loop=flags["loop"],
            dead_end=flags["dead_end"],
            stuck=flags["stuck"],
            cells_moved=info.cells_moved,
        )
        tracker.records.append(rec)

        if effective_train:
            agent.update(f_now, action, reward, f_next, done=info.finished)

        state = next_state
        if done:
            break

    if effective_train:
        agent.decay_epsilon()
        if hasattr(agent, "decay_alpha"):
            agent.decay_alpha()

    return EpisodeResult(
        finished=state.finished,
        steps=state.steps,
        crashes=tracker.crashes,
        dead_end_entries=tracker.dead_end_entries,
        loops=tracker.loops,
        total_reward=total_reward,
        shortest_path_length=env.grid_map.shortest_path_length,
        records=tracker.records,
        cells_travelled=state.cells_travelled,
        oil_steps=oil_steps,
        wrong_steps=tracker.wrong_steps,
    )


def tune_penalties_on_validation(
    val_maps: Sequence[GridMap],
    candidates: Optional[List[RewardConfig]] = None,
    episodes_per_map: int = 35,
    seed: int = 0,
) -> Tuple[RewardConfig, List[Dict[str, float]]]:
    """Evaluate candidate penalty configs on validation maps and pick the best."""
    if candidates is None:
        candidates = [
            RewardConfig(crash_penalty=0.4, loop_penalty=0.2, dead_end_penalty=0.2, oil_penalty=0.1),
            RewardConfig(crash_penalty=0.8, loop_penalty=0.4, dead_end_penalty=0.5, oil_penalty=0.2),
            RewardConfig(crash_penalty=1.2, loop_penalty=0.6, dead_end_penalty=0.8, oil_penalty=0.4),
        ]

    best_cfg = candidates[0]
    best_score = -1e9
    report_rows: List[Dict[str, float]] = []

    for idx, cfg in enumerate(candidates):
        successes = 0
        total_eps = 0
        total_crashes = 0
        for m_idx, gm in enumerate(val_maps):
            agent = LinearQAgent(gamma=cfg.gamma, rng_seed=seed + m_idx)
            env = CarEnv(gm, rng_seed=seed + m_idx)
            for ep in range(episodes_per_map):
                res = run_episode(env, agent, cfg, train=True, episode_seed=seed + ep)
                total_eps += 1
                total_crashes += res.crashes
                if res.finished:
                    successes += 1

        sr = successes / max(1, total_eps)
        avg_crash = total_crashes / max(1, total_eps)
        score = sr - 0.02 * avg_crash
        report_rows.append(
            {
                "candidate": float(idx),
                "success_rate": sr,
                "avg_crashes": avg_crash,
                "score": score,
            }
        )
        if score > best_score:
            best_score = score
            best_cfg = cfg

    return best_cfg, report_rows


def select_epsilon_on_validation(
    val_maps: Sequence[GridMap],
    reward_cfg: RewardConfig,
    candidates: Sequence[float] = (0.3, 1.0),
    episodes_per_map: int = 30,
    seed: int = 0,
) -> Tuple[float, List[Dict[str, float]]]:
    """Select starting epsilon on validation maps (e.g. 0.3 vs 1.0), evaluated with learning/exploration off."""
    best_eps = float(candidates[0])
    best_score = -1e9
    rows: List[Dict[str, float]] = []

    for eps_start in candidates:
        eval_finishes = 0
        eval_total = 0
        eval_crashes = 0
        for m_idx, gm in enumerate(val_maps):
            agent = LinearQAgent(
                gamma=reward_cfg.gamma,
                epsilon_start=float(eps_start),
                epsilon_min=0.10,
                epsilon_decay=0.92,
                rng_seed=seed + m_idx,
            )
            env = CarEnv(gm, rng_seed=seed + m_idx)
            for ep in range(episodes_per_map):
                run_episode(env, agent, reward_cfg, train=True, episode_seed=seed + ep)

            # Evaluate with learning and exploration OFF
            for eval_idx in range(4):
                res = run_episode(
                    env,
                    agent,
                    reward_cfg,
                    train=False,
                    episode_seed=seed + 500 + eval_idx,
                    initial_heading=eval_idx % 4,
                )
                eval_total += 1
                eval_crashes += res.crashes
                if res.finished:
                    eval_finishes += 1

        sr = eval_finishes / max(1, eval_total)
        avg_cr = eval_crashes / max(1, eval_total)
        score = sr - 0.02 * avg_cr
        rows.append({"epsilon_start": float(eps_start), "eval_success_rate": sr, "avg_crashes": avg_cr, "score": score})
        if score > best_score:
            best_score = score
            best_eps = float(eps_start)

    return best_eps, rows

