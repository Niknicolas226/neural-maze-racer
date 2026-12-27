"""Elimination race demo (6 -> 3 -> 2 -> 1), separate from the main experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from cml.agent import LinearQAgent
from cml.env import CarEnv
from cml.grid import Coord, GridMap, generate_map
from cml.kb import KnowledgeBase
from cml.logger import EpisodeTracker, MISTAKE_OUTCOMES, StepRecord
from cml.report import generate_race_report
from cml.sensors import extract_features
from cml.trainer import RewardConfig, compute_step_reward, run_episode


@dataclass
class RacerStats:
    """Performance summary for one car in a race round."""

    car_id: str
    success_rate: float
    avg_finish_time: float
    avg_crashes: float
    runs: int


@dataclass
class RaceRoundResult:
    """Outcome of one elimination round."""

    round_num: int
    standings: List[RacerStats]
    advancing: List[str]
    eliminated: List[str]
    kb_version: int


def run_elimination_race(
    race_maps: Sequence[GridMap],
    kb: KnowledgeBase,
    reward_cfg: RewardConfig,
    runs_per_car: int = 6,
    winner_extra_episodes: int = 15,
    seed: int = 42,
    race_id: Optional[str] = None,
    reports_dir: Optional[str] = "reports",
) -> Dict[str, object]:
    """Run the 3-round elimination race: 6 -> 3 -> 2 -> 1.

    Each car runs at least 5 times per round. Ranked by:
      1. highest success_rate
      2. lowest avg_finish_time
      3. lowest avg_crashes
    Eliminated cars still contribute their mistakes to the KB.
    The winner keeps training after Round 3.
    """
    if runs_per_car < 5:
        raise ValueError("Each car must run at least 5 times per round.")
    if not race_maps:
        raise ValueError("race_maps must be non-empty.")

    # Initialize 6 diverse cars (with different seeds / learning rates)
    cars: Dict[str, LinearQAgent] = {}
    for i in range(6):
        car_id = f"Car-{i + 1}"
        cars[car_id] = kb.build_agent(
            condition="shared" if kb.version > 0 else "solo",
            rng_seed=seed + i * 17,
            alpha=0.02 + 0.005 * (i % 3),
            epsilon_start=0.5 if kb.version > 0 else 1.0,
            epsilon_min=0.10,
            epsilon_decay=0.90,
        )

    advance_counts = [(1, 3), (2, 2), (3, 1)]
    rounds_out: List[RaceRoundResult] = []
    active_ids = list(cars.keys())
    effective_race_id = race_id or f"elim_{seed}"
    all_step_logs: List = []
    kb_added_by_round: Dict[int, int] = {}
    maps_by_seed: Dict[int, GridMap] = {gm.seed: gm for gm in race_maps}

    for round_num, keep_n in advance_counts:
        standings: List[RacerStats] = []
        round_records: Dict[str, List] = {cid: [] for cid in active_ids}

        for cid in active_ids:
            agent = cars[cid]
            finishes = 0
            finish_times: List[int] = []
            crashes_total = 0

            for r_idx in range(runs_per_car):
                gm = race_maps[(round_num * runs_per_car + r_idx) % len(race_maps)]
                env = CarEnv(gm, rng_seed=seed + round_num * 100 + r_idx)
                res = run_episode(
                    env,
                    agent,
                    reward_cfg,
                    train=True,
                    episode_seed=seed + r_idx,
                    race_id=effective_race_id,
                    round_num=round_num,
                    car_id=cid,
                )
                round_records[cid].extend(res.records)
                if r_idx == runs_per_car - 1:
                    # Log the final representative run of each car in this round for the race report
                    all_step_logs.extend(res.records)
                crashes_total += res.crashes
                if res.finished:
                    finishes += 1
                    finish_times.append(res.steps)

            sr = finishes / float(runs_per_car)
            avg_ft = (
                sum(finish_times) / float(len(finish_times))
                if finish_times
                else float(race_maps[0].size * race_maps[0].size * 2)
            )
            standings.append(
                RacerStats(
                    car_id=cid,
                    success_rate=sr,
                    avg_finish_time=avg_ft,
                    avg_crashes=crashes_total / float(runs_per_car),
                    runs=runs_per_car,
                )
            )

        # Rank by success rate desc, finish time asc, crashes asc
        standings.sort(key=lambda s: (-s.success_rate, s.avg_finish_time, s.avg_crashes))
        advancing = [s.car_id for s in standings[:keep_n]]
        eliminated = [s.car_id for s in standings[keep_n:]]

        # Eliminated cars still contribute their mistakes to the KB
        steps_added = 0
        kb_added = 0
        for cid in eliminated:
            recs = round_records[cid]
            kb_added += kb.add_records(recs, mistakes_only=True)
            steps_added += len(recs)
        kb_added_by_round[round_num] = kb_added
        # Also blend the top car's weights into the KB and bump version
        kb.update_shared_weights(cars[advancing[0]].clone_weights(), blend=0.5)
        v = kb.bump_version(episodes_added=len(eliminated) * runs_per_car, steps_added=steps_added)

        rounds_out.append(
            RaceRoundResult(
                round_num=round_num,
                standings=standings,
                advancing=advancing,
                eliminated=eliminated,
                kb_version=v,
            )
        )
        active_ids = advancing

    winner_id = active_ids[0]
    winner_agent = cars[winner_id]

    # The winner keeps training
    winner_extra_finishes = 0
    for ep in range(winner_extra_episodes):
        gm = race_maps[ep % len(race_maps)]
        env = CarEnv(gm, rng_seed=seed + 5000 + ep)
        res = run_episode(env, winner_agent, reward_cfg, train=True, episode_seed=seed + 5000 + ep)
        kb.add_records(res.records, mistakes_only=True)
        if res.finished:
            winner_extra_finishes += 1

    kb.update_shared_weights(winner_agent.clone_weights(), blend=0.5)
    kb.bump_version(episodes_added=winner_extra_episodes, steps_added=0)

    race_report = None
    if reports_dir is not None:
        race_report = generate_race_report(
            step_logs=all_step_logs,
            grid_map=maps_by_seed,
            race_id=effective_race_id,
            kb_entries_added_by_round=kb_added_by_round,
            output_base_dir=reports_dir,
        )

    return {
        "race_id": effective_race_id,
        "winner": winner_id,
        "rounds": rounds_out,
        "winner_extra_episodes": winner_extra_episodes,
        "winner_extra_success_rate": winner_extra_finishes / max(1, winner_extra_episodes),
        "final_kb_version": kb.version,
        "report": race_report,
    }


CAR_PALETTE: Sequence[str] = (
    "#ef4444", "#3b82f6", "#22c55e", "#f59e0b", "#a855f7",
    "#ec4899", "#14b8a6", "#f97316", "#06b6d4", "#84cc16",
)


@dataclass
class ConcurrentCarSlot:
    """One car in a live concurrent multi-car race."""

    car_id: str
    num: int
    color: str
    condition: str  # "shared" or "solo"
    agent: LinearQAgent
    env: CarEnv
    tracker: EpisodeTracker
    trail: List[Coord]
    last_action: Optional[int] = None
    last_outcome: str = "ready"
    last_reward: float = 0.0


class ConcurrentRaceManager:
    """Runs 2..10 cars concurrently on the same maze with live KB sharing and auto-reporting."""

    def __init__(
        self,
        grid_map: GridMap,
        kb: Optional[KnowledgeBase] = None,
        reward_cfg: Optional[RewardConfig] = None,
        num_cars: int = 10,
        seed: int = 42,
        reports_dir: str = "reports",
        agent_type: str = "linear",
    ):
        self.grid_map = grid_map
        self.kb = kb or KnowledgeBase(max_buffer_size=1500)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.num_cars = max(2, min(10, num_cars))
        self.seed = seed
        self.reports_dir = reports_dir
        self.agent_type = agent_type.lower()
        self.tournament_mode = False
        self.eliminated_cars: List[str] = []
        self.last_loser: Optional[str] = None
        self.loser_mistakes_trained: int = 0
        self.champion: Optional[str] = None

        self.race_num = 1
        self.step_count = 0
        self.race_finished = False
        self.all_logs: List[StepRecord] = []
        self.kb_added_by_round: Dict[int, int] = {}
        self.last_report: Optional[Dict[str, Any]] = None
        self.slots: List[ConcurrentCarSlot] = []
        self._init_slots(preserve_agents=False)

    def _init_slots(self, preserve_agents: bool) -> None:
        old_slots = {s.car_id: s for s in self.slots} if preserve_agents else {}
        half = self.num_cars // 2
        new_slots: List[ConcurrentCarSlot] = []
        target_ids = (
            [s.car_id for s in self.slots]
            if preserve_agents and self.slots
            else [f"Car-{i + 1}" for i in range(self.num_cars)]
        )
        for idx, cid in enumerate(target_ids):
            num = int(cid.split("-")[1]) if "-" in cid else (idx + 1)
            cond = old_slots[cid].condition if cid in old_slots else ("shared" if num <= half else "solo")
            agent = old_slots[cid].agent if cid in old_slots else None
            if agent is None:
                agent = self.kb.build_agent(
                    condition=cond if self.kb.version > 0 else "solo",
                    rng_seed=self.seed + idx * 13,
                    alpha=0.025 if self.agent_type == "linear" else 0.006,
                    gamma=self.reward_cfg.gamma,
                    epsilon_start=0.35 if self.kb.version == 0 else 0.20,
                    epsilon_min=0.10,
                    epsilon_decay=0.85,
                    agent_type=self.agent_type,
                )
            env = CarEnv(self.grid_map, rng_seed=self.seed + self.race_num * 100 + idx)
            env.reset(rng_seed=self.seed + self.race_num * 100 + idx)
            tracker = EpisodeTracker(self.grid_map, env.state.pos)
            new_slots.append(
                ConcurrentCarSlot(
                    car_id=cid,
                    num=num,
                    color=CAR_PALETTE[(num - 1) % len(CAR_PALETTE)],
                    condition=cond,
                    agent=agent,
                    env=env,
                    tracker=tracker,
                    trail=[env.state.pos],
                )
            )
        self.slots = new_slots
        self.step_count = 0
        self.race_finished = False

    def reset_new_map(
        self,
        grid_map: GridMap,
        num_cars: Optional[int] = None,
        agent_type: Optional[str] = None,
        tournament_mode: Optional[bool] = None,
    ) -> None:
        self.grid_map = grid_map
        if num_cars is not None:
            self.num_cars = max(2, min(10, num_cars))
        if agent_type is not None:
            self.agent_type = agent_type.lower()
        if tournament_mode is not None:
            self.tournament_mode = tournament_mode
        self.kb = KnowledgeBase(max_buffer_size=1500)
        self.race_num = 1
        self.all_logs = []
        self.kb_added_by_round = {}
        self.last_report = None
        self.eliminated_cars = []
        self.last_loser = None
        self.loser_mistakes_trained = 0
        self.champion = None
        self.slots = []
        self._init_slots(preserve_agents=False)

    def start_next_race(self) -> None:
        self.race_num += 1
        self._init_slots(preserve_agents=True)

    def add_trained_player(
        self,
        agent: Any,
        condition: str = "shared",
        label: str = "NewPlayer",
        exact_name: Optional[str] = None,
    ) -> ConcurrentCarSlot:
        """Add an externally trained player into the concurrent race roster."""
        next_num = max((s.num for s in self.slots), default=0) + 1
        existing_ids = {s.car_id for s in self.slots}
        if exact_name and exact_name.strip():
            base = exact_name.strip()[:24]
            cid = base if base not in existing_ids else f"{base}-{next_num}"
        else:
            cid = f"{label}-{next_num}"
        env = CarEnv(self.grid_map, rng_seed=self.seed + self.race_num * 100 + next_num)
        env.reset(rng_seed=self.seed + self.race_num * 100 + next_num)
        tracker = EpisodeTracker(self.grid_map, env.state.pos)
        slot = ConcurrentCarSlot(
            car_id=cid,
            num=next_num,
            color="#22d3ee",
            condition=condition,
            agent=agent,
            env=env,
            tracker=tracker,
            trail=[env.state.pos],
        )
        self.slots.append(slot)
        self.champion = None
        return slot

    def step_all(self) -> bool:
        """Advance all unfinished cars by 1 step. Returns True when the race finishes."""
        if self.race_finished:
            return True

        max_steps = self.slots[0].env.max_steps
        if self.step_count >= max_steps or all(s.env.state.finished for s in self.slots):
            self._finalize_race()
            return True

        self.step_count += 1
        race_id = f"live_{self.grid_map.seed}"
        kb_added_step = 0

        for slot in self.slots:
            if slot.env.state.finished:
                continue
            state = slot.env.state
            f_now = extract_features(self.grid_map, state)
            action = slot.agent.select_action(f_now, explore=True)
            next_state, info = slot.env.step(action)
            f_next = extract_features(self.grid_map, next_state)
            done = info.finished or (next_state.steps >= slot.env.max_steps)

            outcome, flags = slot.tracker.classify_step(next_state, info)
            slot.tracker.outcome_counts[outcome] += 1
            reward = compute_step_reward(
                prev_bfs=info.prev_bfs,
                next_bfs=info.next_bfs,
                outcome=outcome,
                entered_oil=info.entered_oil,
                slipped=info.slipped,
                finished=info.finished,
                cfg=self.reward_cfg,
            )
            slot.agent.update(f_now, action, reward, f_next, done=info.finished)
            slot.trail.append(next_state.pos)
            slot.last_action = action
            slot.last_outcome = outcome
            slot.last_reward = reward

            rec = StepRecord(
                state_features=f_now,
                action=action,
                reward=reward,
                next_features=f_next,
                outcome=outcome,
                done=done,
                race_id=race_id,
                round=self.race_num,
                car_id=slot.car_id,
                map_seed=self.grid_map.seed,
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
            slot.tracker.records.append(rec)
            self.all_logs.append(rec)

            if slot.condition == "shared":
                kb_added_step += self.kb.add_records([rec], mistakes_only=True)

        self.kb_added_by_round[self.race_num] = self.kb_added_by_round.get(self.race_num, 0) + kb_added_step

        if self.step_count >= max_steps or all(s.env.state.finished for s in self.slots):
            self._finalize_race()
            return True
        return False

    def _finalize_race(self) -> None:
        self.race_finished = True
        for slot in self.slots:
            slot.agent.decay_epsilon()
        shared_finishers = [s for s in self.slots if s.condition == "shared" and s.env.state.finished]
        if self.agent_type == "linear" and shared_finishers:
            best_shared = min(shared_finishers, key=lambda s: s.env.state.steps)
            self.kb.update_shared_weights(best_shared.agent.clone_weights(), blend=0.5)
        self.kb.bump_version(episodes_added=len(self.slots), steps_added=self.step_count)

        race_id = f"live_{self.grid_map.seed}"
        self.last_report = generate_race_report(
            step_logs=self.all_logs,
            grid_map=self.grid_map,
            race_id=race_id,
            kb_entries_added_by_round=self.kb_added_by_round,
            output_base_dir=self.reports_dir,
        )

        # Tournament mode: eliminate the last-place loser & train survivors to avoid its mistakes
        if self.tournament_mode and len(self.slots) > 1:
            ranked = sorted(
                self.slots,
                key=lambda s: (
                    0 if s.env.state.finished else 1,
                    (s.env.state.steps + s.tracker.crashes + 2 * sum(1 for r in s.tracker.records if r.on_oil))
                    if s.env.state.finished
                    else 10**9,
                    s.tracker.crashes + s.tracker.wrong_steps + s.tracker.dead_end_entries + s.tracker.loops,
                    s.num,
                ),
            )
            loser = ranked[-1]
            survivors = ranked[:-1]
            loser_mistakes = [
                r for r in loser.tracker.records
                if r.outcome in MISTAKE_OUTCOMES or r.crash or r.wrong_step or r.loop or r.dead_end or r.stuck
            ]
            self.kb.add_records(loser_mistakes, mistakes_only=False)
            for surv in survivors:
                for _ in range(2):
                    for rec in loser_mistakes:
                        surv.agent.update(
                            rec.state_features,
                            rec.action,
                            rec.reward,
                            rec.next_features,
                            rec.done,
                        )
            self.last_loser = loser.car_id
            self.loser_mistakes_trained = len(loser_mistakes)
            self.eliminated_cars.append(loser.car_id)
            self.slots = survivors
            if len(self.slots) == 1:
                self.champion = self.slots[0].car_id

    def train_post_race_to_mastery(
        self,
        target_car_ids: Optional[Sequence[str]] = None,
        max_episodes: int = 30,
        target_sr: float = 0.80,
        fast_mode: bool = True,
    ) -> List[Dict[str, Any]]:
        """After a race completes, train participating players on other players' mistakes until mastery."""
        import random

        rng = random.Random(self.seed + self.race_num * 37)
        target_set = set(target_car_ids) if target_car_ids else None
        results: List[Dict[str, Any]] = []

        # Collect all mistake records from the race by car_id
        mistakes_by_car: Dict[str, List[StepRecord]] = {}
        for rec in self.all_logs:
            if rec.outcome in MISTAKE_OUTCOMES or rec.crash or rec.wrong_step or rec.loop or rec.dead_end or rec.stuck:
                mistakes_by_car.setdefault(str(rec.car_id or ""), []).append(rec)

        for slot in self.slots:
            if target_set is not None and slot.car_id not in target_set:
                continue

            # 1. Learn from OTHER players' mistakes
            other_mistakes = [
                rec
                for cid, recs in mistakes_by_car.items()
                if cid != slot.car_id
                for rec in recs
            ]
            if other_mistakes:
                sample = rng.sample(other_mistakes, min(80, len(other_mistakes)))
                for rec in sample:
                    slot.agent.update(
                        rec.state_features,
                        rec.action,
                        rec.reward,
                        rec.next_features,
                        rec.done,
                    )

            # 2. Fast practice episodes on this map until mastery (>= target_sr) or max_episodes
            eps_used = 0
            mastered = False
            last_sr = 0.0
            eval_steps_cap = self.grid_map.size * self.grid_map.size * 2

            for ep in range(1, max_episodes + 1):
                eps_used = ep
                env = CarEnv(self.grid_map, max_steps=eval_steps_cap, rng_seed=self.seed + ep)
                run_episode(
                    env,
                    slot.agent,
                    self.reward_cfg,
                    train=True,
                    episode_seed=self.seed + ep,
                    use_loop_breaker=fast_mode,
                )
                if ep % (3 if fast_mode else 5) == 0 or ep == max_episodes:
                    fin = 0
                    for e_idx in range(5):
                        eenv = CarEnv(self.grid_map, max_steps=eval_steps_cap, rng_seed=self.seed + 900 + e_idx)
                        eres = run_episode(
                            eenv,
                            slot.agent,
                            self.reward_cfg,
                            train=False,
                            episode_seed=self.seed + 900 + e_idx,
                            initial_heading=e_idx % 4,
                            use_loop_breaker=fast_mode,
                        )
                        if eres.finished:
                            fin += 1
                    last_sr = fin / 5.0
                    if last_sr >= target_sr:
                        mastered = True
                        break

            results.append({
                "car_id": slot.car_id,
                "episodes_used": eps_used,
                "mastered": mastered,
                "eval_sr": last_sr,
                "mistakes_learned": min(80, len(other_mistakes)),
            })

        return results


@dataclass
class ProgressiveRacerStats:
    """Stats for one car in a progressive race round (T = moves + crashes + 2*oil_steps)."""

    car_id: str
    finish_rate: float
    finished_runs: int
    unfinished_runs: int
    avg_t: Optional[float]
    time_gap: Optional[float]
    wrong_steps: int
    extra_wrong_steps: int
    runs: int


@dataclass
class ProgressiveRoundResult:
    """Outcome of one progressive race round (9x9 -> 15x15 -> 21x21)."""

    round_num: int
    map_size: int
    standings: List[ProgressiveRacerStats]
    advancing: List[str]
    eliminated: List[str]
    kb_version: int
    kb_path: Optional[str]
    report: Optional[Dict[str, Any]]
    pre_break_eval: Optional[Dict[str, float]] = None
    post_break_eval: Optional[Dict[str, float]] = None


def step_limit_for_size(size: int, multiplier: int = 3) -> int:
    """Step limit scaling with map area (e.g. 9x9->243, 15x15->675, 21x21->1323)."""
    return max(150, size * size * multiplier)


def _practice_car_until_80(
    agent: Any,
    train_maps: Sequence[GridMap],
    reward_cfg: RewardConfig,
    max_budget: int,
    max_steps: Optional[int],
    seed: int,
    use_loop_breaker: bool,
    use_tremaux: bool,
    no_learning: bool,
) -> int:
    """Train one car on same-size training maps until 80% test success (learning/explore off) or max_budget."""
    if no_learning or max_budget <= 0:
        return 0
    for ep in range(1, max_budget + 1):
        gm = train_maps[(ep - 1) % len(train_maps)]
        env = CarEnv(gm, max_steps=max_steps, rng_seed=seed + ep)
        run_episode(
            env,
            agent,
            reward_cfg,
            train=True,
            episode_seed=seed + ep,
            use_loop_breaker=use_loop_breaker,
            use_tremaux=use_tremaux,
            no_learning=False,
        )
        if ep % 5 == 0 or ep == max_budget:
            fin = 0
            eval_total = 5
            for e_idx in range(eval_total):
                egm = train_maps[e_idx % len(train_maps)]
                eenv = CarEnv(egm, max_steps=max_steps, rng_seed=seed + 500 + e_idx)
                eres = run_episode(
                    eenv,
                    agent,
                    reward_cfg,
                    train=False,
                    episode_seed=seed + 500 + e_idx,
                    initial_heading=e_idx % 4,
                    use_loop_breaker=use_loop_breaker,
                    use_tremaux=use_tremaux,
                    no_learning=False,
                )
                if eres.finished:
                    fin += 1
            if fin / float(eval_total) >= 0.80:
                return ep
    return max_budget


def _eval_cars_on_fixed_maps(
    cars: Dict[str, LinearQAgent],
    active_ids: Sequence[str],
    fixed_maps: Sequence[GridMap],
    reward_cfg: RewardConfig,
    seed: int,
    use_loop_breaker: bool = False,
    use_tremaux: bool = False,
    no_learning: bool = False,
) -> Dict[str, float]:
    """Evaluate active cars on fixed maps with learning & exploration OFF (never added to KB)."""
    if not fixed_maps or not active_ids:
        return {"finish_rate": 0.0, "avg_t": float("nan")}
    finishes = 0
    total = 0
    t_vals: List[float] = []
    for cid in active_ids:
        agent = cars[cid]
        for m_idx, gm in enumerate(fixed_maps):
            env = CarEnv(gm, rng_seed=seed + m_idx)
            res = run_episode(
                env,
                agent,
                reward_cfg,
                train=False,
                episode_seed=seed + m_idx,
                initial_heading=m_idx % 4,
                use_loop_breaker=use_loop_breaker,
                use_tremaux=use_tremaux,
                no_learning=no_learning,
            )
            total += 1
            if res.finished:
                finishes += 1
                t_vals.append(float(res.steps + res.crashes + 2 * res.oil_steps))
    return {
        "finish_rate": finishes / max(1, total),
        "avg_t": sum(t_vals) / len(t_vals) if t_vals else float("nan"),
    }


def run_progressive_race(
    kb: Optional[KnowledgeBase] = None,
    reward_cfg: Optional[RewardConfig] = None,
    runs_per_car: int = 5,
    survivor_train_episodes: int = 10,
    initial_train_episodes: int = 15,
    seed: int = 42,
    race_id: Optional[str] = None,
    reports_dir: Optional[str] = "reports",
    kb_save_dir: Optional[str] = None,
    train_maps_by_size: Optional[Dict[int, Sequence[GridMap]]] = None,
    fixed_eval_maps: Optional[Sequence[GridMap]] = None,
    agent_type: str = "linear",
    practice_until_80: bool = False,
    practice_budget: int = 50,
    scale_step_limit: bool = False,
    step_limit_multiplier: int = 3,
    use_loop_breaker: bool = False,
    use_tremaux: bool = False,
    no_learning: bool = False,
) -> Dict[str, Any]:
    """Run progressive race mode:
      Round 1:  9x9,  10 cars -> 6 advance
      Round 2: 15x15,  6 cars -> 3 advance
      Final:   21x21,  3 cars -> 1 winner
    Each car runs 5 times with varied starting headings, learning & exploration OFF.
    T = moves + crashes + 2 * oil_steps (finished runs only; unfinished stay unfinished).
    After each round, saves report & KB version with ALL cars' mistakes, and gives survivors
    equal training on training maps, with fixed-map evaluation before & after each training break.
    """
    cfg = reward_cfg or RewardConfig()
    active_kb = kb or KnowledgeBase(max_buffer_size=1500)
    effective_race_id = race_id or f"prog_{seed}"

    # Default disjoint train maps (seeds 6000+) and fixed eval maps (seeds 7000+)
    if train_maps_by_size is None:
        train_maps_by_size = {
            9: [generate_map(seed=6000 + i, size=9) for i in range(2)],
            15: [generate_map(seed=6100 + i, size=15) for i in range(2)],
            21: [generate_map(seed=6200 + i, size=21) for i in range(2)],
        }
    if fixed_eval_maps is None:
        fixed_eval_maps = [generate_map(seed=7000 + i, size=15) for i in range(3)]

    stage_specs = [(1, 9, 6), (2, 15, 3), (3, 21, 1)]
    cars: Dict[str, Any] = {}
    for i in range(10):
        cid = f"Car-{i + 1}"
        cars[cid] = active_kb.build_agent(
            condition="shared" if active_kb.version > 0 else "solo",
            rng_seed=seed + i * 19,
            alpha=0.02 + 0.004 * (i % 3),
            gamma=cfg.gamma,
            epsilon_start=0.5 if active_kb.version > 0 else 1.0,
            epsilon_min=0.10,
            epsilon_decay=0.92,
            agent_type=agent_type,
        )

    # Initial equal practice on 9x9 training maps (skipped if practice_until_80 or no_learning)
    if not practice_until_80 and not no_learning and initial_train_episodes > 0:
        init_maps = train_maps_by_size.get(9, train_maps_by_size[15])
        for cid, s_agent in cars.items():
            for ep in range(initial_train_episodes):
                gm = init_maps[ep % len(init_maps)]
                env = CarEnv(gm, rng_seed=seed + ep)
                run_episode(env, s_agent, cfg, train=True, episode_seed=seed + ep)

    active_ids = list(cars.keys())
    rounds_out: List[ProgressiveRoundResult] = []

    for round_num, map_size, keep_n in stage_specs:
        max_steps = step_limit_for_size(map_size, step_limit_multiplier) if scale_step_limit else None

        # (1) Equal practice on same-size training maps until 80% test success or max budget
        if practice_until_80 and not no_learning:
            same_size_maps = train_maps_by_size.get(map_size, train_maps_by_size[15])
            for idx, cid in enumerate(active_ids):
                _practice_car_until_80(
                    agent=cars[cid],
                    train_maps=same_size_maps,
                    reward_cfg=cfg,
                    max_budget=practice_budget,
                    max_steps=max_steps,
                    seed=seed + round_num * 700 + idx * 17,
                    use_loop_breaker=use_loop_breaker,
                    use_tremaux=use_tremaux,
                    no_learning=no_learning,
                )

        race_map = generate_map(seed=8000 + round_num * 100 + seed, size=map_size)
        raw_stats: List[ProgressiveRacerStats] = []
        round_logs: List[StepRecord] = []

        for cid in active_ids:
            agent = cars[cid]
            finished_t: List[int] = []
            unfinished_runs = 0
            wrong_total = 0

            for r_idx in range(runs_per_car):
                env = CarEnv(race_map, max_steps=max_steps, rng_seed=seed + round_num * 1000 + r_idx)
                res = run_episode(
                    env,
                    agent,
                    cfg,
                    train=False,
                    episode_seed=seed + round_num * 1000 + r_idx,
                    race_id=f"{effective_race_id}_r{round_num}",
                    round_num=round_num,
                    car_id=cid,
                    initial_heading=r_idx % 4,
                    use_loop_breaker=use_loop_breaker,
                    use_tremaux=use_tremaux,
                    no_learning=no_learning,
                )
                round_logs.extend(res.records)
                wrong_total += res.wrong_steps
                if res.finished:
                    t_val = res.steps + res.crashes + 2 * res.oil_steps
                    finished_t.append(t_val)
                else:
                    unfinished_runs += 1

            fin_count = len(finished_t)
            finish_rate = fin_count / float(runs_per_car)
            avg_t = (sum(finished_t) / float(fin_count)) if fin_count > 0 else None
            raw_stats.append(
                ProgressiveRacerStats(
                    car_id=cid,
                    finish_rate=finish_rate,
                    finished_runs=fin_count,
                    unfinished_runs=unfinished_runs,
                    avg_t=avg_t,
                    time_gap=None,
                    wrong_steps=wrong_total,
                    extra_wrong_steps=0,
                    runs=runs_per_car,
                )
            )

        # Rank by finish_rate desc, then avg_t asc (None / unfinished ranked last)
        raw_stats.sort(
            key=lambda s: (
                -s.finish_rate,
                s.avg_t if s.avg_t is not None else 10**12,
                s.wrong_steps,
                s.car_id,
            )
        )
        winner_stat = raw_stats[0]
        for s in raw_stats:
            if s.avg_t is not None and winner_stat.avg_t is not None:
                s.time_gap = s.avg_t - winner_stat.avg_t
            s.extra_wrong_steps = max(0, s.wrong_steps - winner_stat.wrong_steps)

        advancing = [s.car_id for s in raw_stats[:keep_n]]
        eliminated = [s.car_id for s in raw_stats[keep_n:]]

        # Save ALL cars' mistakes to KB and bump version
        kb_added = active_kb.add_records(round_logs, mistakes_only=True)
        if agent_type.lower() == "linear":
            active_kb.update_shared_weights(cars[advancing[0]].clone_weights(), blend=0.5)
        v = active_kb.bump_version(episodes_added=len(active_ids) * runs_per_car, steps_added=len(round_logs))
        kb_path = str(active_kb.save_version(kb_save_dir)) if kb_save_dir is not None else None

        rep = None
        if reports_dir is not None:
            rep = generate_race_report(
                step_logs=round_logs,
                grid_map=race_map,
                race_id=f"{effective_race_id}_r{round_num}",
                kb_entries_added_by_round={round_num: kb_added},
                output_base_dir=reports_dir,
            )

        # Pre-break fixed-map eval -> equal survivor training -> Post-break fixed-map eval
        pre_eval = None
        post_eval = None
        if round_num < 3 and survivor_train_episodes > 0 and not no_learning:
            pre_eval = _eval_cars_on_fixed_maps(
                cars, advancing, fixed_eval_maps, cfg, seed + round_num * 50,
                use_loop_breaker=use_loop_breaker, use_tremaux=use_tremaux, no_learning=no_learning,
            )
            t_maps = train_maps_by_size.get(map_size, train_maps_by_size[15])
            for cid in advancing:
                s_agent = cars[cid]
                for ep in range(survivor_train_episodes):
                    gm = t_maps[ep % len(t_maps)]
                    env = CarEnv(gm, max_steps=max_steps, rng_seed=seed + round_num * 300 + ep)
                    run_episode(
                        env, s_agent, cfg, train=True, episode_seed=seed + round_num * 300 + ep,
                        use_loop_breaker=use_loop_breaker, use_tremaux=use_tremaux,
                    )
            post_eval = _eval_cars_on_fixed_maps(
                cars, advancing, fixed_eval_maps, cfg, seed + round_num * 50,
                use_loop_breaker=use_loop_breaker, use_tremaux=use_tremaux, no_learning=no_learning,
            )

        rounds_out.append(
            ProgressiveRoundResult(
                round_num=round_num,
                map_size=map_size,
                standings=raw_stats,
                advancing=advancing,
                eliminated=eliminated,
                kb_version=v,
                kb_path=kb_path,
                report=rep,
                pre_break_eval=pre_eval,
                post_break_eval=post_eval,
            )
        )
        active_ids = advancing

    return {
        "race_id": effective_race_id,
        "winner": active_ids[0],
        "rounds": rounds_out,
        "final_kb_version": active_kb.version,
    }

