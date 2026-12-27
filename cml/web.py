"""Browser-based live frontend and HTTP JSON server for CML Studio (Concurrent Multi-Car)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from cml.env import ACTION_NAMES, CarEnv
from cml.experiment import run_fair_experiment
from cml.grid import GridMap, generate_map
from cml.kb import KnowledgeBase
from cml.logger import EpisodeTracker
from cml.race import ConcurrentRaceManager, run_elimination_race, run_progressive_race
from cml.report import write_experiment_report
from cml.sensors import extract_features
from cml.trainer import RewardConfig, compute_step_reward


class SimulationSession:
    """Thread-safe concurrent multi-car simulation state backing the web UI."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reward_cfg = RewardConfig()
        self.size = 15
        self.seed = 42
        self.num_cars = 10
        self.agent_type = "neural"
        self.logs: List[str] = []
        self.last_race_report_url: Optional[str] = None
        self.last_race_summary: str = ""
        self.np_active = False
        self.np_name = "Player-1"
        self.np_condition = "shared"
        self.np_episode = 1
        self.np_agent = None
        self.np_env: Optional[CarEnv] = None
        self.np_tracker: Optional[EpisodeTracker] = None
        self.np_trail: List[List[int]] = []
        self.np_last_action: Optional[int] = None
        self.np_last_outcome = "ready"
        self.np_last_reward = 0.0
        self.np_kb_replayed = 0
        self.np_history: List[Dict[str, Any]] = []
        self.trained_roster: List[Dict[str, Any]] = []

        self.grid_map: GridMap = generate_map(seed=self.seed, size=self.size)
        self.manager = ConcurrentRaceManager(
            grid_map=self.grid_map,
            reward_cfg=self.reward_cfg,
            num_cars=self.num_cars,
            seed=self.seed,
            reports_dir="reports",
            agent_type=self.agent_type,
        )
        self._log(f"[Init] Loaded {self.size}x{self.size} map seed={self.seed} with {self.num_cars} concurrent cars (half shared, half solo).")

    def _log(self, msg: str) -> None:
        self.logs.append(msg)
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]

    def load_map(self, size: int, seed: int, num_cars: int, agent_type: str = "neural", tournament_mode: bool = False) -> Dict[str, Any]:
        with self.lock:
            self.size = size
            self.seed = seed
            self.num_cars = max(2, min(10, num_cars))
            self.agent_type = agent_type.lower()
            self.grid_map = generate_map(seed=seed, size=size)
            self.manager.reset_new_map(
                self.grid_map,
                num_cars=self.num_cars,
                agent_type=self.agent_type,
                tournament_mode=tournament_mode,
            )
            self.last_race_report_url = None
            self.last_race_summary = ""
            self.np_active = False
            self.np_history = []
            self.trained_roster = []
            mode_str = "Tournament (until 1 left)" if tournament_mode else "Standard"
            self._log(
                f"[New Map] {size}x{size} seed={seed} (BFS={self.grid_map.shortest_path_length}), "
                f"{self.num_cars} cars, mode={mode_str}. Cleared all learned knowledge."
            )
            return self.get_state()

    def next_race(self) -> Dict[str, Any]:
        with self.lock:
            self.manager.start_next_race()
            self._log(f"[Race #{self.manager.race_num}] Started (cars retain learned knowledge).")
            return self.get_state()

    def step_once(self, steps: int = 1) -> Dict[str, Any]:
        with self.lock:
            n_steps = max(1, min(100, steps))
            for _ in range(n_steps):
                if self.manager.race_finished:
                    self.manager.start_next_race()
                finished_now = self.manager.step_all()
                if finished_now and self.manager.last_report is not None:
                    rep = self.manager.last_report
                    rid = rep["race_id"]
                    self.last_race_report_url = f"/reports/race_{rid}/report.html"
                    self.last_race_summary = str(rep.get("summary", ""))
                    self._log(f"[Race #{self.manager.race_num} Done] {self.last_race_summary}")
                    if self.manager.tournament_mode and self.manager.last_loser:
                        self._log(
                            f"[Tournament] Eliminated {self.manager.last_loser}; trained {len(self.manager.slots)} survivors "
                            f"on {self.manager.loser_mistakes_trained} loser mistakes."
                        )
                        if self.manager.champion:
                            self._log(f"[Tournament] CHAMPION: {self.manager.champion}!")
                    break
            return self.get_state()

    def post_race_mastery(self, max_episodes: int = 25, fast_mode: bool = True) -> Dict[str, Any]:
        with self.lock:
            summary_rows = self.manager.train_post_race_to_mastery(
                max_episodes=max_episodes,
                target_sr=0.80,
                fast_mode=fast_mode,
            )
            mastered_cnt = sum(1 for r in summary_rows if r["mastered"])
            self._log(
                f"[Post-Race Mastery] Trained {len(summary_rows)} players (fast={fast_mode}): "
                f"{mastered_cnt}/{len(summary_rows)} reached >=80% mastery."
            )
            for r in summary_rows[:5]:
                self._log(
                    f"  {r['car_id']}: SR={r['eval_sr']:.0%} in {r['episodes_used']} eps "
                    f"(learned {r['mistakes_learned']} other-player mistakes)"
                )
            return self.get_state()

    def run_race_demo(self) -> Dict[str, Any]:
        with self.lock:
            race_maps = [generate_map(seed=400 + i, size=self.size) for i in range(3)]
            race_res = run_elimination_race(
                race_maps=race_maps,
                kb=self.manager.kb,
                reward_cfg=self.reward_cfg,
                runs_per_car=5,
                winner_extra_episodes=10,
                seed=42,
            )
            for rnd in race_res["rounds"]:  # type: ignore[attr-defined]
                self._log(
                    f"[Elim R{rnd.round_num}] Advancing={rnd.advancing} | Eliminated={rnd.eliminated} (KB v{rnd.kb_version})"
                )
            self._log(
                f"[Elim] Winner: {race_res['winner']} | Extra Train SR: {race_res['winner_extra_success_rate']:.0%}"
            )
            rep = race_res.get("report")
            if isinstance(rep, dict):
                self.last_race_report_url = f"/reports/race_{race_res['race_id']}/report.html"
                self.last_race_summary = str(rep.get("summary", ""))
                self._log(f"[Race Report] {self.last_race_summary}")
            return self.get_state()

    def run_progressive_race_demo(self) -> Dict[str, Any]:
        with self.lock:
            res = run_progressive_race(
                kb=self.manager.kb,
                reward_cfg=self.reward_cfg,
                runs_per_car=5,
                survivor_train_episodes=8,
                seed=self.seed,
                race_id=f"prog_{self.seed}",
                reports_dir="reports",
                agent_type=self.agent_type,
            )
            for rnd in res["rounds"]:
                pre = f"pre={rnd.pre_break_eval['finish_rate']:.0%}" if rnd.pre_break_eval else ""
                post = f"post={rnd.post_break_eval['finish_rate']:.0%}" if rnd.post_break_eval else ""
                brk = f" ({pre} -> {post})" if pre and post else ""
                self._log(
                    f"[Prog R{rnd.round_num} {rnd.map_size}x{rnd.map_size}] Advancing={rnd.advancing} KB=v{rnd.kb_version}{brk}"
                )
            self._log(f"[Prog Winner] {res['winner']} (Final KB v{res['final_kb_version']})")
            last_rep = res["rounds"][-1].report if res["rounds"] else None
            if isinstance(last_rep, dict):
                self.last_race_report_url = f"/reports/race_{last_rep['race_id']}/report.html"
                self.last_race_summary = str(last_rep.get("summary", ""))
            return self.get_state()

    def run_experiment(self) -> Dict[str, Any]:
        with self.lock:
            res = run_fair_experiment(
                size=self.size,
                n_train=6,
                n_val=2,
                n_seeds=10,
                n_maps_per_seed=10,
                budget=45 if self.size == 15 else 55,
                window=10,
                reward_cfg=self.reward_cfg,
            )
            race_res = run_elimination_race(
                race_maps=[generate_map(seed=400 + i, size=self.size) for i in range(2)],
                kb=KnowledgeBase(),
                reward_cfg=self.reward_cfg,
                runs_per_car=5,
                winner_extra_episodes=5,
            )
            report_path = write_experiment_report({self.size: res}, race_res, "results")
            ci = res["ci_95_episodes_to_80"]  # type: ignore[index]
            wx = res["wilcoxon"]["shared_vs_solo"]  # type: ignore[index]
            self._log(
                f"[Exp {self.size}x{self.size} eps0={res.get('epsilon_start')}] "
                f"Solo={ci['solo'][0]:.1f} | Shared={ci['shared'][0]:.1f} | Shuffled={ci['shuffled'][0]:.1f} | "
                f"W-Only={ci['weights-only'][0]:.1f} | B-Only={ci['buffer-only'][0]:.1f} | "
                f"Wilcoxon p={wx['p_value']:.4f} | Saved {report_path}"
            )
            return self.get_state()

    def init_new_player(self, condition: str = "shared", name: str = "") -> Dict[str, Any]:
        with self.lock:
            self.np_active = True
            self.np_name = name.strip()[:24] if name.strip() else f"Player-{len(self.trained_roster) + 1}"
            self.np_condition = condition
            self.np_episode = 1
            self.np_history = []
            self.np_kb_replayed = min(120, len(self.manager.kb.mistake_buffer)) if condition != "solo" else 0
            self.np_agent = self.manager.kb.build_agent(
                condition=condition if self.manager.kb.version > 0 or condition == "solo" else "solo",
                rng_seed=self.seed + 999,
                alpha=0.025 if self.agent_type == "linear" else 0.006,
                gamma=self.reward_cfg.gamma,
                epsilon_start=0.35,
                epsilon_min=0.10,
                epsilon_decay=0.90,
                replay_samples=120,
                agent_type=self.agent_type,
            )
            self.np_env = CarEnv(self.grid_map, rng_seed=self.np_episode)
            self.np_env.reset(rng_seed=self.np_episode)
            self.np_tracker = EpisodeTracker(self.grid_map, self.np_env.state.pos)
            self.np_trail = [list(self.np_env.state.pos)]
            self.np_last_action = None
            self.np_last_outcome = "ready"
            self.np_last_reward = 0.0
            self._log(
                f"[New Player] Spawned '{self.np_name}' ({condition}, {self.agent_type}) with {self.np_kb_replayed} KB mistakes replayed."
            )
            return self.get_state()

    def step_new_player(self, steps: int = 1) -> Dict[str, Any]:
        with self.lock:
            if not self.np_active or self.np_agent is None or self.np_env is None or self.np_tracker is None:
                return self.init_new_player("shared")
            n_steps = max(1, min(100, steps))
            for _ in range(n_steps):
                state = self.np_env.state
                f_now = extract_features(self.grid_map, state)
                action = self.np_agent.select_action(f_now, explore=True)
                next_state, info = self.np_env.step(action)
                f_next = extract_features(self.grid_map, next_state)
                done = info.finished or (next_state.steps >= self.np_env.max_steps)

                outcome, _ = self.np_tracker.classify_step(next_state, info)
                self.np_tracker.outcome_counts[outcome] += 1
                reward = compute_step_reward(
                    prev_bfs=info.prev_bfs,
                    next_bfs=info.next_bfs,
                    outcome=outcome,
                    entered_oil=info.entered_oil,
                    slipped=info.slipped,
                    finished=info.finished,
                    cfg=self.reward_cfg,
                )
                self.np_agent.update(f_now, action, reward, f_next, done=info.finished)
                self.np_trail.append(list(next_state.pos))
                self.np_last_action = action
                self.np_last_outcome = outcome
                self.np_last_reward = reward

                if done:
                    self.np_agent.decay_epsilon()
                    self.np_history.append({
                        "ep": self.np_episode,
                        "finished": next_state.finished,
                        "steps": next_state.steps,
                        "crashes": self.np_tracker.crashes,
                    })
                    if len(self.np_history) > 30:
                        self.np_history = self.np_history[-30:]
                    self._log(
                        f"[New Player Ep {self.np_episode}] {'FINISH' if next_state.finished else 'TIMEOUT'} "
                        f"steps={next_state.steps} crashes={self.np_tracker.crashes} eps={self.np_agent.epsilon:.2f}"
                    )
                    self.np_episode += 1
                    self.np_env.reset(rng_seed=self.np_episode)
                    self.np_tracker = EpisodeTracker(self.grid_map, self.np_env.state.pos)
                    self.np_trail = [list(self.np_env.state.pos)]
            return self.get_state()

    def save_new_player_to_roster(self, name: str = "") -> Dict[str, Any]:
        with self.lock:
            if not self.np_active or self.np_agent is None:
                return self.get_state()
            final_name = name.strip()[:24] if name.strip() else self.np_name
            fin = sum(1 for h in self.np_history if h.get("finished"))
            self.trained_roster.append({
                "name": final_name,
                "condition": self.np_condition,
                "agent_type": self.agent_type,
                "agent": self.np_agent,
                "episodes": len(self.np_history),
                "finishes": fin,
            })
            self.np_active = False
            self._log(
                f"[Roster] Saved trained player '{final_name}' ({self.np_condition}, {len(self.np_history)} eps). "
                f"Roster size: {len(self.trained_roster)}."
            )
            return self.get_state()

    def add_new_player_to_race(self, name: str = "") -> Dict[str, Any]:
        with self.lock:
            added_names: List[str] = []
            for entry in self.trained_roster:
                slot = self.manager.add_trained_player(
                    agent=entry["agent"],
                    condition=entry["condition"],
                    exact_name=entry["name"],
                )
                added_names.append(slot.car_id)
            self.trained_roster = []

            if self.np_active and self.np_agent is not None:
                final_name = name.strip()[:24] if name.strip() else self.np_name
                slot = self.manager.add_trained_player(
                    agent=self.np_agent,
                    condition=self.np_condition,
                    exact_name=final_name,
                )
                added_names.append(slot.car_id)
                self.np_active = False

            if not added_names:
                return self.get_state()

            self.manager.start_next_race()
            self._log(
                f"[Trained -> Race] Added {', '.join(added_names)} to Race #{self.manager.race_num}! "
                f"Total competing cars: {len(self.manager.slots)}."
            )
            return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        slots_sorted = sorted(
            self.manager.slots,
            key=lambda s: (
                0 if s.env.state.finished else 1,
                s.env.state.steps if s.env.state.finished else 10**9,
                s.tracker.crashes + s.tracker.loops + s.tracker.dead_end_entries,
                s.num,
            ),
        )
        cars_out = []
        for idx, s in enumerate(slots_sorted, start=1):
            oil_steps = sum(1 for r in s.tracker.records if r.on_oil)
            t_val = (s.env.state.steps + s.tracker.crashes + 2 * oil_steps) if s.env.state.finished else None
            cars_out.append({
                "rank": idx,
                "car_id": s.car_id,
                "num": s.num,
                "color": s.color,
                "condition": s.condition,
                "pos": list(s.env.state.pos),
                "heading": s.env.state.heading,
                "steps": s.env.state.steps,
                "cells_travelled": s.env.state.cells_travelled,
                "t_score": t_val,
                "finished": s.env.state.finished,
                "crashes": s.tracker.crashes,
                "wrong_turns": s.tracker.wrong_steps,
                "dead_ends": s.tracker.dead_end_entries,
                "loops": s.tracker.loops,
                "trail": [list(p) for p in s.trail[-25:]],
            })

        return {
            "size": self.grid_map.size,
            "seed": self.grid_map.seed,
            "agent_type": self.agent_type,
            "shortest_bfs": self.grid_map.shortest_path_length,
            "cells": self.grid_map.cells,
            "race_num": self.manager.race_num,
            "step_count": self.manager.step_count,
            "max_steps": self.manager.slots[0].env.max_steps if self.manager.slots else 0,
            "race_finished": self.manager.race_finished,
            "cars": cars_out,
            "kb": {
                "version": self.manager.kb.version,
                "buffer": len(self.manager.kb.mistake_buffer),
                "train_eps": self.manager.kb.training_episodes,
            },
            "race_report_url": self.last_race_report_url,
            "race_report_summary": self.last_race_summary,
            "tournament_mode": self.manager.tournament_mode,
            "eliminated_cars": self.manager.eliminated_cars,
            "champion": self.manager.champion,
            "last_loser": self.manager.last_loser,
            "loser_mistakes_trained": self.manager.loser_mistakes_trained,
            "new_player": (
                {
                    "active": True,
                    "name": self.np_name,
                    "condition": self.np_condition,
                    "episode": self.np_episode,
                    "step": self.np_env.state.steps,
                    "max_steps": self.np_env.max_steps,
                    "pos": list(self.np_env.state.pos),
                    "trail": self.np_trail[-30:],
                    "epsilon": self.np_agent.epsilon,
                    "q_values": self.np_agent.q_values(extract_features(self.grid_map, self.np_env.state)),
                    "last_action": ACTION_NAMES[self.np_last_action] if self.np_last_action is not None else "-",
                    "last_outcome": self.np_last_outcome,
                    "last_reward": self.np_last_reward,
                    "kb_replayed": self.np_kb_replayed,
                    "history": self.np_history,
                }
                if self.np_active and self.np_agent is not None and self.np_env is not None
                else {"active": False}
            ),
            "trained_roster": [
                {"name": e["name"], "condition": e["condition"], "episodes": e["episodes"], "finishes": e["finishes"]}
                for e in self.trained_roster
            ],
            "logs": self.logs[-40:],
        }


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Neural Maze Racer — CML Studio</title>
<style>
  :root {
    --bg-deep: #050816;
    --bg-panel: rgba(13, 19, 43, 0.86);
    --bg-card: rgba(9, 14, 34, 0.92);
    --border-glow: rgba(99, 102, 241, 0.28);
    --border-subtle: rgba(148, 163, 184, 0.14);
    --text-main: #f1f5f9;
    --text-muted: #94a3b8;
    --blue-grad: linear-gradient(135deg, #2563eb, #1d4ed8);
    --purple-grad: linear-gradient(135deg, #7c3aed, #5b21b6);
    --green-grad: linear-gradient(135deg, #10b981, #059669);
    --red-grad: linear-gradient(135deg, #ef4444, #dc2626);
    --amber-grad: linear-gradient(135deg, #f59e0b, #d97706);
    --cyan-grad: linear-gradient(135deg, #06b6d4, #0284c7);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background:
      radial-gradient(circle at 18% 20%, rgba(59, 130, 246, 0.16), transparent 45%),
      radial-gradient(circle at 82% 15%, rgba(139, 92, 246, 0.18), transparent 45%),
      radial-gradient(circle at 50% 90%, rgba(14, 165, 233, 0.12), transparent 50%),
      var(--bg-deep);
    color: var(--text-main);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }

  /* Top App Bar */
  .app-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: rgba(10, 14, 34, 0.92);
    border-bottom: 1px solid var(--border-glow);
    backdrop-filter: blur(12px);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-logo {
    width: 32px; height: 32px; border-radius: 9px;
    background: var(--purple-grad);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 16px; color: #fff;
    box-shadow: 0 0 18px rgba(124, 58, 237, 0.55);
  }
  .brand-title { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; }
  .host-pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 5px 12px; border-radius: 999px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--border-glow);
    font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1;
  }
  .pulse-dot {
    width: 8px; height: 8px; border-radius: 50%; background: #22c55e;
    box-shadow: 0 0 8px #22c55e;
  }
  .header-right { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--text-muted); }

  /* Shell: Sidebar + Content */
  .shell { display: flex; flex: 1; min-height: 0; }
  .sidebar {
    width: 74px;
    background: rgba(10, 15, 36, 0.85);
    border-right: 1px solid var(--border-subtle);
    padding: 14px 8px;
    display: flex; flex-direction: column; align-items: center; gap: 14px;
  }
  .nav-item {
    width: 58px; padding: 9px 4px; border-radius: 10px;
    display: flex; flex-direction: column; align-items: center; gap: 4px;
    font-size: 10px; font-weight: 600; color: var(--text-muted);
    cursor: pointer; border: 1px solid transparent; transition: all 0.15s;
    text-decoration: none;
  }
  .nav-item:hover, .nav-item.active {
    color: #fff;
    background: rgba(99, 102, 241, 0.18);
    border-color: rgba(129, 140, 248, 0.45);
    box-shadow: 0 0 14px rgba(99, 102, 241, 0.22);
  }
  .nav-ico { font-size: 16px; }

  .workspace { flex: 1; padding: 14px 18px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }

  /* Control Strips */
  .toolbar-row {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    background: var(--bg-panel);
    border: 1px solid var(--border-glow);
    border-radius: 12px;
    padding: 9px 12px;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.55);
  }
  .ctrl-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(7, 11, 28, 0.85);
    border: 1px solid var(--border-subtle);
    border-radius: 8px; padding: 4px 9px;
    font-size: 12px; color: var(--text-muted); font-weight: 600;
  }
  select, input[type=number], input[type=text] {
    background: transparent; color: #f8fafc; border: none; outline: none;
    font-size: 12px; font-weight: 600;
  }
  select option { background: #0f172a; color: #f8fafc; }
  input[type=number] { width: 52px; }
  input[type=text] { width: 112px; }

  button, a.btn {
    border: none; border-radius: 8px; padding: 7px 13px;
    font-size: 12px; font-weight: 700; cursor: pointer; color: #fff;
    background: rgba(51, 65, 85, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.08);
    text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
    transition: transform 0.12s, filter 0.15s, box-shadow 0.15s;
  }
  button:hover, a.btn:hover { filter: brightness(1.14); transform: translateY(-1px); }
  .btn-primary { background: var(--blue-grad); box-shadow: 0 0 14px rgba(37, 99, 235, 0.35); }
  .btn-green { background: var(--green-grad); box-shadow: 0 0 14px rgba(16, 185, 129, 0.35); }
  .btn-red { background: var(--red-grad); box-shadow: 0 0 14px rgba(239, 68, 68, 0.35); }
  .btn-purple { background: var(--purple-grad); box-shadow: 0 0 14px rgba(124, 58, 237, 0.35); }
  .btn-amber { background: var(--amber-grad); box-shadow: 0 0 14px rgba(245, 158, 11, 0.35); }
  .btn-cyan { background: var(--cyan-grad); box-shadow: 0 0 14px rgba(6, 182, 212, 0.35); }

  /* Main 2-column grid */
  .main-grid {
    display: grid;
    grid-template-columns: minmax(320px, 560px) 1fr;
    gap: 14px;
    flex: 1;
    min-height: 0;
  }
  @media (max-width: 1020px) {
    .main-grid { grid-template-columns: 1fr; }
    .sidebar { display: none; }
  }
  .glass-card {
    background: var(--bg-panel);
    border: 1px solid var(--border-glow);
    border-radius: 14px;
    padding: 14px;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    display: flex; flex-direction: column;
  }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 10px; font-size: 14px; font-weight: 700;
  }
  .legend { display: flex; gap: 12px; font-size: 11px; color: var(--text-muted); font-weight: 600; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .live-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6ee7b7; font-size: 11px; font-weight: 700;
  }

  canvas {
    width: 100%; max-width: 530px; aspect-ratio: 1/1;
    display: block; margin: 0 auto;
    border-radius: 10px;
    border: 1px solid rgba(99, 102, 241, 0.3);
    background: #060b1d;
    box-shadow: inset 0 0 28px rgba(15, 23, 42, 0.9);
  }

  .right-stack { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
  .table-wrap {
    max-height: 295px; overflow: auto;
    border: 1px solid var(--border-subtle);
    border-radius: 10px; background: var(--bg-card);
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 9px; border-bottom: 1px solid rgba(30, 41, 59, 0.7); text-align: right; }
  th {
    background: rgba(15, 23, 52, 0.96); color: var(--text-muted);
    font-weight: 600; position: sticky; top: 0; z-index: 1;
  }
  td:nth-child(2), th:nth-child(2), td:nth-child(3), th:nth-child(3) { text-align: left; }
  tr:hover td { background: rgba(59, 130, 246, 0.08); }

  .badge {
    padding: 2px 8px; border-radius: 999px; font-size: 10px;
    font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px;
  }
  .b-shared { background: rgba(59, 130, 246, 0.18); color: #93c5fd; border: 1px solid rgba(59, 130, 246, 0.55); }
  .b-solo { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.55); }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }

  .mono-bar {
    background: var(--bg-card); border: 1px solid var(--border-subtle);
    border-radius: 8px; padding: 8px 11px; margin-top: 9px;
    font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; white-space: pre-line;
  }
  .logbox {
    height: 155px; overflow-y: auto;
    background: var(--bg-card); border: 1px solid var(--border-subtle);
    border-radius: 9px; padding: 9px 11px;
    font-family: ui-monospace, monospace; font-size: 11.5px; color: #cbd5e1;
  }
  .logbox div { padding: 2px 0; border-bottom: 1px solid rgba(30, 41, 59, 0.35); }

  .footer-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 7px 18px; font-size: 11px; color: var(--text-muted);
    background: rgba(8, 12, 28, 0.92);
    border-top: 1px solid var(--border-subtle);
  }
</style>
</head>
<body>
  <header class="app-header">
    <div class="brand">
      <div class="brand-logo">N</div>
      <div class="brand-title">Neural Maze Racer</div>
      <div class="host-pill"><span class="pulse-dot"></span> <span id="hostLabel">127.0.0.1 : 8791</span></div>
    </div>
    <div class="header-right">
      <span>CML: Car Mistake Learner</span>
      <span>•</span>
      <span id="statusLine" style="color:#93c5fd;">Ready</span>
    </div>
  </header>

  <div class="shell">
    <nav class="sidebar">
      <a class="nav-item active" href="#"><span class="nav-ico">⌂</span>Dashboard</a>
      <a class="nav-item" href="#trackCard"><span class="nav-ico">⚑</span>Races</a>
      <a class="nav-item" href="#logCard"><span class="nav-ico">▤</span>Reports</a>
      <a class="nav-item" href="#kbBox"><span class="nav-ico">⚙</span>KB</a>
    </nav>

    <div class="workspace">
      <div class="toolbar-row">
        <div class="ctrl-pill">Size <select id="sizeSel"><option value="9">9x9</option><option value="15" selected>15x15</option><option value="21">21x21</option></select></div>
        <div class="ctrl-pill">Seed <input id="seedInp" type="number" value="42"/></div>
        <div class="ctrl-pill">Cars <input id="carsInp" type="number" value="10" min="2" max="10"/></div>
        <div class="ctrl-pill">Agent <select id="agentSel"><option value="neural" selected>Neural Net (MLP)</option><option value="linear">Linear Q</option></select></div>
        <div class="ctrl-pill">Speed <select id="speedSel"><option value="1">1x</option><option value="5" selected>5x Fast</option><option value="20">20x Turbo</option><option value="50">50x Max</option></select></div>
        <button class="btn-primary" onclick="loadMap()">New Map</button>
        <button id="runBtn" class="btn-green" onclick="toggleRun()">▶ Start</button>
        <button onclick="stepOnce()">Step</button>
        <button onclick="nextRace()">Next Race</button>
        <button class="btn-purple" onclick="startTournament()">Tournament (Until 1 Left)</button>
      </div>

      <div class="toolbar-row">
        <div class="ctrl-pill">Player <input id="npNameInp" type="text" placeholder="e.g. Turbo"/></div>
        <button class="btn-cyan" onclick="startNewPlayer()">▶ Train New Player</button>
        <button id="btnSaveNp" class="btn-primary" onclick="saveNewPlayer()" style="display:none;">Save Player</button>
        <button id="btnAddNpRace" class="btn-green" onclick="addNewPlayerToRace()" style="display:none;">Race Trained Players</button>
        <button id="btnMasterAfterRace" class="btn-amber" onclick="masterAfterRace()" style="display:none;">Master After Race (Fast)</button>
        <button class="btn-purple" onclick="runElimRace()">Elimination Race</button>
        <button class="btn-purple" onclick="runProgRace()">Prog Race 9→15→21</button>
        <a id="raceReportLink" class="btn btn-cyan" href="#" target="_blank" style="display:none;">View Race Report</a>
        <button class="btn-amber" onclick="runExp()">Run Experiment</button>
      </div>

      <div class="main-grid">
        <section id="trackCard" class="glass-card">
          <div class="card-hdr">
            <span>Race Track</span>
            <div class="legend">
              <span><i class="dot" style="background:#22c55e;"></i>Car</span>
              <span><i class="dot" style="background:#f43f5e;"></i>Finish</span>
              <span><i class="dot" style="background:#f59e0b;"></i>Oil</span>
              <span><i class="dot" style="background:#3b82f6;"></i>Start</span>
            </div>
          </div>
          <canvas id="gridCanvas" width="530" height="530"></canvas>
        </section>

        <section class="right-stack">
          <div class="glass-card">
            <div class="card-hdr">
              <span>Concurrent Cars Live Leaderboard</span>
              <span class="live-pill"><span class="pulse-dot"></span>Live</span>
            </div>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr><th>#</th><th>Car</th><th>Type</th><th>Status</th><th>Steps</th><th>Cells</th><th>T</th><th>Crashes</th><th>Wrong</th><th>Dead</th></tr>
                </thead>
                <tbody id="leaderBody"></tbody>
              </table>
            </div>
            <div id="kbBox" class="mono-bar" style="color:#fde047;"></div>
            <div id="npBox" class="mono-bar" style="color:#67e8f9;display:none;"></div>
            <div id="rosterBox" class="mono-bar" style="color:#86efac;display:none;"></div>
            <div id="reportSummaryBox" class="mono-bar" style="color:#93c5fd;display:none;"></div>
          </div>

          <div id="logCard" class="glass-card" style="flex:1;">
            <div class="card-hdr">
              <span>Event &amp; Report Log</span>
              <span style="font-size:11px;color:var(--text-muted);">Live Stream</span>
            </div>
            <div id="logBox" class="logbox"></div>
          </div>
        </section>
      </div>
    </div>
  </div>

  <footer class="footer-bar">
    <span><span class="pulse-dot" style="display:inline-block;margin-right:6px;"></span>System Online</span>
    <span>Neural Maze Racer v2.0</span>
  </footer>

<script>
document.getElementById('hostLabel').textContent = window.location.host || '127.0.0.1 : 8791';
let running = false;
let npRunning = false;
let timer = null;
const CELL_COLORS = {
  0: '#0f1d45', // corridor
  1: '#050817', // wall
  2: '#7f1d1d', // barrier
  3: '#d97706', // oil
  4: '#2563eb', // start
  5: '#f43f5e'  // finish
};

async function api(path, payload) {
  const opts = payload !== undefined
    ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)}
    : {method:'GET'};
  const r = await fetch(path, opts);
  const data = await r.json();
  render(data);
  return data;
}

async function loadMap() {
  stopRun();
  await api('/api/load_map', {
    size: +document.getElementById('sizeSel').value,
    seed: +document.getElementById('seedInp').value,
    num_cars: +document.getElementById('carsInp').value,
    agent_type: document.getElementById('agentSel').value
  });
}

async function startTournament() {
  stopRun();
  await api('/api/load_map', {
    size: +document.getElementById('sizeSel').value,
    seed: +document.getElementById('seedInp').value,
    num_cars: +document.getElementById('carsInp').value,
    agent_type: document.getElementById('agentSel').value,
    tournament_mode: true
  });
  toggleRun();
}

async function startNewPlayer() {
  stopRun();
  npRunning = true;
  const name = document.getElementById('npNameInp').value;
  await api('/api/new_player/init', {condition: 'shared', name});
  const b = document.getElementById('runBtn');
  b.textContent = '⏸ Pause';
  b.className = 'btn-red';
  running = true;
  tick();
}

async function saveNewPlayer() {
  stopRun();
  npRunning = false;
  const name = document.getElementById('npNameInp').value;
  await api('/api/new_player/save', {name});
  document.getElementById('npNameInp').value = '';
}

async function addNewPlayerToRace() {
  stopRun();
  npRunning = false;
  const name = document.getElementById('npNameInp').value;
  await api('/api/new_player/add_to_race', {name});
  document.getElementById('npNameInp').value = '';
  toggleRun();
}

async function nextRace() {
  stopRun();
  npRunning = false;
  await api('/api/next_race', {});
}

async function stepOnce() {
  const steps = +document.getElementById('speedSel').value || 1;
  if (npRunning) {
    await api('/api/new_player/step', {steps});
    return;
  }
  const d = await api('/api/step', {steps});
  if (d.race_finished && running) {
    if (d.tournament_mode && !d.champion) {
      await api('/api/next_race', {});
    } else {
      stopRun();
    }
  }
}

async function masterAfterRace() {
  stopRun();
  document.getElementById('statusLine').textContent = 'Training players to mastery from other mistakes...';
  await api('/api/post_race_mastery', {max_episodes: 25, fast_mode: true});
}

function stopRun() {
  running = false;
  npRunning = false;
  if (timer) { clearTimeout(timer); timer = null; }
  const b = document.getElementById('runBtn');
  b.textContent = '▶ Start';
  b.className = 'btn-green';
}

function toggleRun() {
  if (running) { stopRun(); return; }
  running = true;
  const b = document.getElementById('runBtn');
  b.textContent = '⏸ Pause';
  b.className = 'btn-red';
  tick();
}

async function tick() {
  if (!running) return;
  await stepOnce();
  if (running) timer = setTimeout(tick, 30);
}

async function runElimRace() {
  stopRun();
  document.getElementById('statusLine').textContent = 'Running Elimination Race...';
  await api('/api/race', {});
}

async function runProgRace() {
  stopRun();
  document.getElementById('statusLine').textContent = 'Running Progressive Race (9x9 -> 15x15 -> 21x21)...';
  await api('/api/progressive_race', {});
}

async function runExp() {
  stopRun();
  document.getElementById('statusLine').textContent = 'Running 10x10 Unseen-Map Experiment...';
  await api('/api/experiment', {});
}

function render(d) {
  const cv = document.getElementById('gridCanvas');
  const ctx = cv.getContext('2d');
  const n = d.size;
  const px = cv.width / n;
  ctx.clearRect(0, 0, cv.width, cv.height);

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const cell = d.cells[r][c];
      ctx.fillStyle = CELL_COLORS[cell] || '#0f1d45';
      ctx.fillRect(c*px + 0.5, r*px + 0.5, px - 1, px - 1);
      if (cell === 4 || cell === 5) {
        ctx.strokeStyle = cell === 4 ? '#60a5fa' : '#fb7185';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(c*px + 1, r*px + 1, px - 2, px - 2);
      }
    }
  }

  d.cars.forEach(car => {
    if (car.trail.length > 1) {
      ctx.strokeStyle = car.color + '88';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      car.trail.forEach((p, idx) => {
        const x = (p[1]+0.5)*px, y = (p[0]+0.5)*px;
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    const [cr, cc] = car.pos;
    const ox = ((car.num % 3) - 1) * (px * 0.14);
    const oy = (Math.floor(car.num / 3) % 3 - 1) * (px * 0.14);
    const cx = (cc+0.5)*px + ox, cy = (cr+0.5)*px + oy;
    ctx.save();
    ctx.shadowColor = car.color;
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(cx, cy, px*0.28, 0, Math.PI*2);
    ctx.fillStyle = car.color;
    ctx.fill();
    ctx.restore();
    ctx.lineWidth = car.condition === 'shared' ? 2 : 1;
    ctx.strokeStyle = car.condition === 'shared' ? '#ffffff' : '#050817';
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = `bold ${Math.max(9, Math.floor(px*0.32))}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(car.num), cx, cy + 0.5);
  });

  if (d.new_player && d.new_player.active) {
    const np = d.new_player;
    if (np.trail.length > 1) {
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      np.trail.forEach((p, idx) => {
        const x = (p[1]+0.5)*px, y = (p[0]+0.5)*px;
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    const [nr, nc] = np.pos;
    const nx = (nc+0.5)*px, ny = (nr+0.5)*px;
    ctx.save();
    ctx.shadowColor = '#22d3ee';
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(nx, ny, px*0.34, 0, Math.PI*2);
    ctx.fillStyle = '#06b6d4';
    ctx.fill();
    ctx.restore();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = `bold ${Math.max(8, Math.floor(px*0.26))}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(np.name ? np.name.slice(0, 6) : 'NEW', nx, ny + 0.5);
  }

  document.getElementById('leaderBody').innerHTML = d.cars.map(c => `
    <tr>
      <td>${c.rank}</td>
      <td><span class="dot" style="background:${c.color}"></span>${c.car_id}</td>
      <td><span class="badge ${c.condition === 'shared' ? 'b-shared' : 'b-solo'}">${c.condition}</span></td>
      <td>${c.finished ? 'Finished' : 'Racing'}</td>
      <td>${c.steps}</td>
      <td>${c.cells_travelled}</td>
      <td>${c.t_score !== null ? c.t_score : '-'}</td>
      <td>${c.crashes}</td>
      <td>${c.wrong_turns}</td>
      <td>${c.dead_ends}</td>
    </tr>
  `).join('');

  const tourneyInfo = d.tournament_mode
    ? (d.champion ? ` | CHAMPION: ${d.champion}` : ` | Tournament: ${d.cars.length} left`)
    : '';
  document.getElementById('kbBox').textContent =
    `Agent: ${d.agent_type.toUpperCase()} | Race #${d.race_num} | Step ${d.step_count}/${d.max_steps} | KB: v${d.kb.version} (${d.kb.buffer} shared mistakes)${tourneyInfo}`;

  document.getElementById('statusLine').textContent =
    `${d.size}x${d.size} | Seed ${d.seed} | BFS=${d.shortest_bfs} | ${d.cars.length} Cars`;

  const npBox = document.getElementById('npBox');
  const saveBtn = document.getElementById('btnSaveNp');
  const addBtn = document.getElementById('btnAddNpRace');
  const rosterBox = document.getElementById('rosterBox');
  const roster = d.trained_roster || [];
  if (d.new_player && d.new_player.active) {
    const np = d.new_player;
    const fin = np.history.filter(h => h.finished).length;
    const sr = np.history.length ? ((fin / np.history.length) * 100).toFixed(0) + '%' : '-';
    const q = np.q_values.map(v => v.toFixed(2)).join(', ');
    npBox.style.display = 'block';
    saveBtn.style.display = 'inline-block';
    addBtn.style.display = 'inline-block';
    npBox.textContent =
      `TRAINING '${np.name}' (${np.condition.toUpperCase()} | KB replayed: ${np.kb_replayed} mistakes)\n` +
      `Ep #${np.episode} | Step ${np.step}/${np.max_steps} | eps=${np.epsilon.toFixed(2)} | SR=${sr} (${fin}/${np.history.length})\n` +
      `Action=${np.last_action} | Outcome=${np.last_outcome} (R=${np.last_reward.toFixed(2)}) | Q=[${q}]`;
  } else {
    npBox.style.display = 'none';
    saveBtn.style.display = 'none';
    addBtn.style.display = roster.length > 0 ? 'inline-block' : 'none';
  }
  if (roster.length > 0) {
    rosterBox.style.display = 'block';
    rosterBox.textContent = 'Trained Roster (' + roster.length + '): ' + roster.map(r => `${r.name} (${r.episodes} eps)`).join(', ');
  } else {
    rosterBox.style.display = 'none';
  }

  const rLink = document.getElementById('raceReportLink');
  const rSum = document.getElementById('reportSummaryBox');
  const masterBtn = document.getElementById('btnMasterAfterRace');
  masterBtn.style.display = d.race_finished ? 'inline-block' : 'none';
  if (d.race_report_url) {
    rLink.href = d.race_report_url;
    rLink.style.display = 'inline-flex';
    rSum.style.display = 'block';
    rSum.textContent = d.race_report_summary;
  } else {
    rLink.style.display = 'none';
    rSum.style.display = 'none';
  }

  const lb = document.getElementById('logBox');
  lb.innerHTML = d.logs.map(x => `<div>${x}</div>`).join('');
  lb.scrollTop = lb.scrollHeight;
}

api('/api/state');
</script>
</body>
</html>
"""


def serve_web(host: str = "127.0.0.1", port: int = 8765) -> None:
    session = SimulationSession()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, data: Dict[str, Any], code: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                self._send_json(session.get_state())
            elif path.startswith("/reports/"):
                rel = path[len("/reports/"):]
                base = Path("reports").resolve()
                target = (base / rel).resolve()
                if base not in target.parents or not target.is_file():
                    self.send_error(404)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                body = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            if path == "/api/load_map":
                self._send_json(
                    session.load_map(
                        size=int(payload.get("size", 15)),
                        seed=int(payload.get("seed", 42)),
                        num_cars=int(payload.get("num_cars", 10)),
                        agent_type=str(payload.get("agent_type", "neural")),
                        tournament_mode=bool(payload.get("tournament_mode", False)),
                    )
                )
            elif path == "/api/next_race":
                self._send_json(session.next_race())
            elif path == "/api/step":
                self._send_json(session.step_once(steps=int(payload.get("steps", 1))))
            elif path == "/api/post_race_mastery":
                self._send_json(session.post_race_mastery(
                    max_episodes=int(payload.get("max_episodes", 25)),
                    fast_mode=bool(payload.get("fast_mode", True)),
                ))
            elif path == "/api/race":
                self._send_json(session.run_race_demo())
            elif path == "/api/progressive_race":
                self._send_json(session.run_progressive_race_demo())
            elif path == "/api/new_player/init":
                self._send_json(session.init_new_player(
                    condition=str(payload.get("condition", "shared")),
                    name=str(payload.get("name", "")),
                ))
            elif path == "/api/new_player/step":
                self._send_json(session.step_new_player(steps=int(payload.get("steps", 1))))
            elif path == "/api/new_player/save":
                self._send_json(session.save_new_player_to_roster(name=str(payload.get("name", ""))))
            elif path == "/api/new_player/add_to_race":
                self._send_json(session.add_new_player_to_race(name=str(payload.get("name", ""))))
            elif path == "/api/experiment":
                self._send_json(session.run_experiment())
            else:
                self.send_error(404)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"CML Studio Web running at http://{host}:{port}", flush=True)
    server.serve_forever()
