"""Interactive Tkinter desktop frontend ("CML Studio") to visualize the full working."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext
from typing import Dict, List, Optional, Tuple
import webbrowser

from cml.agent import LinearQAgent
from cml.env import ACTION_NAMES, CarEnv
from cml.experiment import build_training_kb, run_fair_experiment
from cml.grid import Cell, GridMap, HEADING_DELTAS, build_map_splits, generate_map
from cml.kb import KnowledgeBase
from cml.logger import EpisodeTracker
from cml.race import ConcurrentRaceManager, run_elimination_race, run_progressive_race
from cml.report import write_experiment_report
from cml.sensors import LOCAL_RAY_DIRS, _local_to_world_delta, extract_features
from cml.trainer import RewardConfig, compute_step_reward


OUTCOME_COLORS: Dict[str, str] = {
    "good": "#16a34a",
    "wrong turn": "#d97706",
    "crash": "#dc2626",
    "dead end": "#9333ea",
    "loop": "#ea580c",
    "slow": "#64748b",
    "stuck": "#991b1b",
}


class CMLStudioApp:
    """Live interactive desktop UI for Car Mistake Learner."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CML Studio — Car Mistake Learner")
        self.root.geometry("1260x800")
        self.root.configure(bg="#0f172a")

        self.reward_cfg = RewardConfig()
        self.kb = KnowledgeBase(max_buffer_size=1500)
        self.size_var = tk.IntVar(value=15)
        self.seed_var = tk.IntVar(value=10000)
        self.cond_var = tk.StringVar(value="solo")
        self.agent_type_var = tk.StringVar(value="neural")
        self.speed_ms_var = tk.IntVar(value=70)

        self.running = False
        self.after_id: Optional[str] = None
        self.last_race_report_html: Optional[str] = None
        self.episode_num = 1
        self.recent_finishes: deque[int] = deque(maxlen=10)
        self.trail: List[Tuple[int, int]] = []

        self.grid_map: GridMap = generate_map(seed=self.seed_var.get(), size=self.size_var.get())
        self.env = CarEnv(self.grid_map, rng_seed=0)
        self.agent = self.kb.build_agent("solo", rng_seed=0)
        self.tracker = EpisodeTracker(self.grid_map, self.env.state.pos)

        self._build_ui()
        self._reset_episode(new_agent=True)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")

        # Top control bar
        top = tk.Frame(self.root, bg="#1e293b", padx=10, pady=8)
        top.pack(fill=tk.X)

        tk.Label(top, text="Size:", fg="#e2e8f0", bg="#1e293b", font=("Sans", 10, "bold")).pack(side=tk.LEFT)
        ttk.Combobox(top, textvariable=self.size_var, values=[9, 15, 21], width=4, state="readonly").pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(top, text="Seed:", fg="#e2e8f0", bg="#1e293b", font=("Sans", 10, "bold")).pack(side=tk.LEFT)
        tk.Spinbox(top, from_=0, to=99999, textvariable=self.seed_var, width=7).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(top, text="Condition:", fg="#e2e8f0", bg="#1e293b", font=("Sans", 10, "bold")).pack(side=tk.LEFT)
        ttk.Combobox(top, textvariable=self.cond_var, values=["solo", "shared", "shuffled", "weights-only", "buffer-only"], width=12, state="readonly").pack(side=tk.LEFT, padx=(4, 10))
        ttk.Combobox(top, textvariable=self.agent_type_var, values=["neural", "linear"], width=7, state="readonly").pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(top, text="Load Map", command=self._on_new_map, bg="#334155", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="Build KB (Train)", command=self._on_build_kb, bg="#2563eb", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)

        self.btn_run = tk.Button(top, text="▶ Start", command=self._toggle_run, bg="#16a34a", fg="white", relief=tk.FLAT, padx=10)
        self.btn_run.pack(side=tk.LEFT, padx=6)
        tk.Button(top, text="Step", command=self._step_once, bg="#475569", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)
        tk.Button(top, text="Reset Car", command=lambda: self._reset_episode(new_agent=True), bg="#475569", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)

        tk.Label(top, text="Delay(ms):", fg="#cbd5e1", bg="#1e293b").pack(side=tk.LEFT, padx=(10, 2))
        tk.Scale(top, from_=10, to=300, orient=tk.HORIZONTAL, variable=self.speed_ms_var, bg="#1e293b", fg="white", highlightthickness=0, length=90).pack(side=tk.LEFT)

        tk.Button(top, text="Race Demo", command=self._on_run_race, bg="#9333ea", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.RIGHT, padx=3)
        tk.Button(top, text="Add to Race", command=self._on_add_trained_to_race, bg="#0891b2", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.RIGHT, padx=3)
        tk.Button(top, text="Prog Race", command=self._on_run_prog_race, bg="#7c3aed", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.RIGHT, padx=3)
        self.btn_race_report = tk.Button(top, text="Open Report", command=self._on_open_race_report, bg="#0ea5e9", fg="white", relief=tk.FLAT, padx=8, state=tk.DISABLED)
        self.btn_race_report.pack(side=tk.RIGHT, padx=3)
        tk.Button(top, text="Run Experiment", command=self._on_run_experiment, bg="#d97706", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.RIGHT, padx=3)

        # Main split area
        main = tk.Frame(self.root, bg="#0f172a", padx=10, pady=10)
        main.pack(fill=tk.BOTH, expand=True)

        # Left: Maze Canvas
        left = tk.Frame(main, bg="#0f172a")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(left, width=630, height=630, bg="#111827", highlightthickness=1, highlightbackground="#334155")
        self.canvas.pack(pady=4)

        self.status_lbl = tk.Label(left, text="Ready", fg="#94a3b8", bg="#0f172a", font=("Monospace", 10))
        self.status_lbl.pack(anchor=tk.W, pady=(4, 0))

        # Right: Telemetry, 5x5 Local Frame, Q-values, and Logs
        right = tk.Frame(main, bg="#1e293b", width=520, padx=10, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right.pack_propagate(False)

        # Top right: 5x5 local frame + telemetry
        sens_frame = tk.Frame(right, bg="#1e293b")
        sens_frame.pack(fill=tk.X)

        patch_box = tk.Frame(sens_frame, bg="#1e293b")
        patch_box.pack(side=tk.LEFT)
        tk.Label(patch_box, text="Car 5x5 Local Frame", fg="#e2e8f0", bg="#1e293b", font=("Sans", 10, "bold")).pack()
        self.local_canvas = tk.Canvas(patch_box, width=150, height=150, bg="#0f172a", highlightthickness=1, highlightbackground="#475569")
        self.local_canvas.pack(pady=4)

        tele_box = tk.Frame(sens_frame, bg="#1e293b", padx=12)
        tele_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(tele_box, text="Live Telemetry", fg="#e2e8f0", bg="#1e293b", font=("Sans", 10, "bold")).pack(anchor=tk.W)
        self.tele_lbl = tk.Label(tele_box, text="", fg="#cbd5e1", bg="#1e293b", justify=tk.LEFT, font=("Monospace", 9))
        self.tele_lbl.pack(anchor=tk.W, pady=4)

        # Q-values & Outcome counts
        self.q_lbl = tk.Label(right, text="", fg="#93c5fd", bg="#0f172a", justify=tk.LEFT, font=("Monospace", 9), padx=8, pady=6)
        self.q_lbl.pack(fill=tk.X, pady=6)

        self.kb_lbl = tk.Label(right, text="KB: v0 | Buffer: 0 mistakes | Train Cost: 0 eps", fg="#fde047", bg="#0f172a", font=("Monospace", 9), padx=8, pady=4)
        self.kb_lbl.pack(fill=tk.X, pady=(0, 6))

        tk.Label(right, text="Step / Experiment / Race Log", fg="#e2e8f0", bg="#1e293b", font=("Sans", 10, "bold")).pack(anchor=tk.W)
        self.log_text = scrolledtext.ScrolledText(right, height=20, bg="#0f172a", fg="#e2e8f0", font=("Monospace", 9), state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        # Keep log bounded
        if int(self.log_text.index("end-1c").split(".")[0]) > 400:
            self.log_text.delete("1.0", "100.0")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _on_new_map(self) -> None:
        self.running = False
        self.btn_run.configure(text="▶ Start", bg="#16a34a")
        self.grid_map = generate_map(seed=int(self.seed_var.get()), size=int(self.size_var.get()))
        self._reset_episode(new_agent=True)
        self._append_log(f"[Map] Loaded {self.grid_map.size}x{self.grid_map.size} seed={self.grid_map.seed} (BFS={self.grid_map.shortest_path_length})")

    def _on_build_kb(self) -> None:
        self._append_log("[KB] Training on 8 training maps (2 rounds)...")
        self.root.update_idletasks()
        size = int(self.size_var.get())
        splits = build_map_splits(size=size, n_train=8, n_val=2, n_test_seeds=2, n_test_maps_per_seed=2)
        self.kb = build_training_kb(
            train_maps=splits["train"],  # type: ignore[arg-type]
            reward_cfg=self.reward_cfg,
            episodes_per_round=15,
            rounds=2,
            seed=0,
        )
        self.cond_var.set("shared")
        self._reset_episode(new_agent=True)
        self._append_log(
            f"[KB] Built v{self.kb.version}: {len(self.kb.mistake_buffer)} mistakes, "
            f"cost={self.kb.training_episodes} eps / {self.kb.training_steps} steps."
        )

    def _reset_episode(self, new_agent: bool = False) -> None:
        if new_agent:
            cond = self.cond_var.get()
            self.agent = self.kb.build_agent(
                condition=cond,
                rng_seed=int(self.seed_var.get()),
                alpha=0.025 if self.agent_type_var.get() == "linear" else 0.006,
                gamma=self.reward_cfg.gamma,
                epsilon_start=0.35 if self.agent_type_var.get() == "neural" else 1.0,
                epsilon_min=0.10,
                epsilon_decay=0.92,
                agent_type=self.agent_type_var.get(),
            )
            self.episode_num = 1
            self.recent_finishes.clear()
        self.env = CarEnv(self.grid_map, rng_seed=self.episode_num)
        self.env.reset(rng_seed=self.episode_num)
        self.tracker = EpisodeTracker(self.grid_map, self.env.state.pos)
        self.trail = [self.env.state.pos]
        self._render_all(last_action=None, last_outcome="ready", last_reward=0.0)

    def _toggle_run(self) -> None:
        self.running = not self.running
        if self.running:
            self.btn_run.configure(text="⏸ Pause", bg="#dc2626")
            self._loop_tick()
        else:
            self.btn_run.configure(text="▶ Start", bg="#16a34a")
            if self.after_id is not None:
                self.root.after_cancel(self.after_id)
                self.after_id = None

    def _loop_tick(self) -> None:
        if not self.running:
            return
        self._step_once()
        self.after_id = self.root.after(int(self.speed_ms_var.get()), self._loop_tick)

    def _step_once(self) -> None:
        state = self.env.state
        f_now = extract_features(self.grid_map, state)
        action = self.agent.select_action(f_now, explore=True)
        next_state, info = self.env.step(action)
        f_next = extract_features(self.grid_map, next_state)
        done = info.finished or (next_state.steps >= self.env.max_steps)

        outcome = self.tracker.classify_outcome(next_state, info)
        self.tracker.outcome_counts[outcome] += 1
        reward = compute_step_reward(
            prev_bfs=info.prev_bfs,
            next_bfs=info.next_bfs,
            outcome=outcome,
            entered_oil=info.entered_oil,
            slipped=info.slipped,
            finished=info.finished,
            cfg=self.reward_cfg,
        )
        self.agent.update(f_now, action, reward, f_next, done=info.finished)
        self.trail.append(next_state.pos)
        self._render_all(last_action=action, last_outcome=outcome, last_reward=reward)

        if done:
            self.agent.decay_epsilon()
            self.recent_finishes.append(1 if next_state.finished else 0)
            sr = sum(self.recent_finishes) / len(self.recent_finishes)
            self._append_log(
                f"Ep {self.episode_num:3d} [{self.cond_var.get()}] "
                f"{'FINISH' if next_state.finished else 'TIMEOUT'} "
                f"steps={next_state.steps} crashes={self.tracker.crashes} "
                f"loops={self.tracker.loops} recent_SR={sr:.0%}"
            )
            self.episode_num += 1
            self._reset_episode(new_agent=False)

    def _render_all(self, last_action: Optional[int], last_outcome: str, last_reward: float) -> None:
        self._render_grid()
        self._render_local_patch()

        s = self.env.state
        feats = extract_features(self.grid_map, s)
        qs = self.agent.q_values(feats)
        sr = sum(self.recent_finishes) / len(self.recent_finishes) if self.recent_finishes else 0.0

        self.tele_lbl.configure(
            text=(
                f"Episode   : {self.episode_num} (SR10: {sr:.0%})\n"
                f"Condition : {self.cond_var.get()}\n"
                f"Step      : {s.steps}/{self.env.max_steps} (Cells: {s.cells_travelled})\n"
                f"Pos / Hdg : {s.pos} / {('N','E','S','W')[s.heading]}\n"
                f"Speed     : {s.speed}  Oil: {s.on_oil}\n"
                f"Epsilon   : {self.agent.epsilon:.3f}\n"
                f"Action    : {ACTION_NAMES[last_action] if last_action is not None else '-'}\n"
                f"Outcome   : {last_outcome} (R={last_reward:+.2f})"
            )
        )
        self.q_lbl.configure(
            text=(
                f"Q-Values | fwd:{qs[0]:+.2f}  left:{qs[1]:+.2f}  right:{qs[2]:+.2f}  brake:{qs[3]:+.2f}\n"
                f"Mistakes | crash:{self.tracker.crashes} dead_end:{self.tracker.dead_end_entries} "
                f"loop:{self.tracker.loops} wrong:{self.tracker.outcome_counts['wrong turn']}"
            )
        )
        self.kb_lbl.configure(
            text=f"KB: v{self.kb.version} | Buffer: {len(self.kb.mistake_buffer)} mistakes | Train Cost: {self.kb.training_episodes} eps"
        )
        self.status_lbl.configure(
            text=f"Map {self.grid_map.size}x{self.grid_map.size} | Seed {self.grid_map.seed} | Shortest BFS={self.grid_map.shortest_path_length}"
        )

    def _render_grid(self) -> None:
        self.canvas.delete("all")
        n = self.grid_map.size
        cell_px = 630.0 / n
        cell_colors = {
            int(Cell.EMPTY): "#1e293b",
            int(Cell.WALL): "#020617",
            int(Cell.BARRIER): "#7f1d1d",
            int(Cell.OIL): "#854d0e",
            int(Cell.START): "#1d4ed8",
            int(Cell.FINISH): "#15803d",
        }

        for r in range(n):
            for c in range(n):
                x0, y0 = c * cell_px, r * cell_px
                fill = cell_colors.get(self.grid_map.cells[r][c], "#1e293b")
                self.canvas.create_rectangle(x0, y0, x0 + cell_px, y0 + cell_px, fill=fill, outline="#0f172a")

        # Trail
        if len(self.trail) > 1:
            pts = []
            for tr, tc in self.trail[-60:]:
                pts.extend([(tc + 0.5) * cell_px, (tr + 0.5) * cell_px])
            self.canvas.create_line(*pts, fill="#38bdf8", width=2)

        # Highlight 5x5 local sensing box
        cr, cc = self.env.state.pos
        h = self.env.state.heading
        for fwd in range(-2, 3):
            for right in range(-2, 3):
                dr, dc = _local_to_world_delta(h, fwd, right)
                rr, cc2 = cr + dr, cc + dc
                if 0 <= rr < n and 0 <= cc2 < n:
                    x0, y0 = cc2 * cell_px, rr * cell_px
                    self.canvas.create_rectangle(x0 + 1, y0 + 1, x0 + cell_px - 1, y0 + cell_px - 1, outline="#38bdf8", width=1)

        # Distance rays
        cx, cy = (cc + 0.5) * cell_px, (cr + 0.5) * cell_px
        for rfwd, rright in LOCAL_RAY_DIRS:
            dr, dc = _local_to_world_delta(h, rfwd, rright)
            dist = 0
            for step in range(1, 7):
                if self.grid_map.is_blocked(cr + dr * step, cc + dc * step):
                    break
                dist = step
            ex = (cc + dc * dist + 0.5) * cell_px
            ey = (cr + dr * dist + 0.5) * cell_px
            self.canvas.create_line(cx, cy, ex, ey, fill="#facc15", width=1, dash=(3, 2))

        # Car arrow
        fdr, fdc = HEADING_DELTAS[h]
        rdr, rdc = HEADING_DELTAS[(h + 1) % 4]
        rad = cell_px * 0.38
        tip = (cx + fdc * rad, cy + fdr * rad)
        left_pt = (cx - fdc * rad * 0.6 - rdc * rad * 0.7, cy - fdr * rad * 0.6 - rdr * rad * 0.7)
        right_pt = (cx - fdc * rad * 0.6 + rdc * rad * 0.7, cy - fdr * rad * 0.6 + rdr * rad * 0.7)
        self.canvas.create_polygon(*tip, *left_pt, *right_pt, fill="#f43f5e", outline="white", width=1.5)

    def _render_local_patch(self) -> None:
        self.local_canvas.delete("all")
        cr, cc = self.env.state.pos
        h = self.env.state.heading
        box = 30
        for row_i, fwd in enumerate((2, 1, 0, -1, -2)):
            for col_i, right in enumerate((-2, -1, 0, 1, 2)):
                dr, dc = _local_to_world_delta(h, fwd, right)
                rr, cc2 = cr + dr, cc + dc
                if self.grid_map.is_blocked(rr, cc2):
                    fill = "#020617"
                elif self.grid_map.is_oil(rr, cc2):
                    fill = "#854d0e"
                elif (rr, cc2) == self.grid_map.finish:
                    fill = "#15803d"
                else:
                    fill = "#334155"
                x0, y0 = col_i * box, row_i * box
                self.local_canvas.create_rectangle(x0, y0, x0 + box, y0 + box, fill=fill, outline="#0f172a")
        # Car always at center (2, 2) facing UP in its own frame
        self.local_canvas.create_polygon(75, 64, 67, 84, 83, 84, fill="#f43f5e", outline="white")

    def _on_run_race(self) -> None:
        self._append_log("[Race] Running 3-round Elimination Race (6 -> 3 -> 2 -> 1)...")
        def worker() -> None:
            race_maps = [generate_map(seed=400 + i, size=int(self.size_var.get())) for i in range(3)]
            race_res = run_elimination_race(
                race_maps=race_maps,
                kb=self.kb,
                reward_cfg=self.reward_cfg,
                runs_per_car=5,
                winner_extra_episodes=10,
                seed=42,
            )
            def finish_ui() -> None:
                for rnd in race_res["rounds"]:  # type: ignore[attr-defined]
                    self._append_log(
                        f"  Round {rnd.round_num}: Advancing={rnd.advancing} | Eliminated={rnd.eliminated} (KB v{rnd.kb_version})"
                    )
                self._append_log(
                    f"[Race] Winner: {race_res['winner']} | Extra train SR: {race_res['winner_extra_success_rate']:.0%}"
                )
                rep = race_res.get("report")
                if isinstance(rep, dict):
                    self.last_race_report_html = str(rep.get("html_path", ""))
                    self.btn_race_report.configure(state=tk.NORMAL)
                    self._append_log(f"[Race Report] {rep.get('summary', '')}")
                    self._append_log(f"[Race Report] Saved to {rep.get('html_path')}")
                self._render_all(None, "race done", 0.0)
            self.root.after(0, finish_ui)
        threading.Thread(target=worker, daemon=True).start()

    def _on_open_race_report(self) -> None:
        if self.last_race_report_html:
            webbrowser.open(Path(self.last_race_report_html).resolve().as_uri())

    def _on_add_trained_to_race(self) -> None:
        self._append_log("[Trained -> Race] Adding your trained car to a 10-car concurrent race...")
        def worker() -> None:
            mgr = ConcurrentRaceManager(
                grid_map=self.grid_map,
                kb=self.kb,
                reward_cfg=self.reward_cfg,
                num_cars=10,
                seed=int(self.seed_var.get()),
                reports_dir="reports",
                agent_type=self.agent_type_var.get(),
            )
            slot = mgr.add_trained_player(self.agent, condition=self.cond_var.get(), label="NewPlayer")
            while not mgr.step_all():
                pass
            rep = mgr.last_report
            def finish_ui() -> None:
                if isinstance(rep, dict):
                    rows = rep.get("rows", [])
                    me = next((r for r in rows if r.car_id == slot.car_id), None)
                    if me is not None:
                        self._append_log(
                            f"[Trained -> Race] {slot.car_id} finished Rank #{me.rank}/{len(rows)} "
                            f"(finished={me.finished}, steps={me.steps_taken}, T={me.t_score})"
                        )
                    self.last_race_report_html = str(rep.get("html_path", ""))
                    self.btn_race_report.configure(state=tk.NORMAL)
                    self._append_log(f"[Race Report] Saved to {rep.get('html_path')}")
                self._render_all(None, "trained car raced", 0.0)
            self.root.after(0, finish_ui)
        threading.Thread(target=worker, daemon=True).start()

    def _on_run_prog_race(self) -> None:
        self._append_log("[Prog Race] Running 9x9 (10->6) -> 15x15 (6->3) -> 21x21 (3->1)...")
        def worker() -> None:
            res = run_progressive_race(
                kb=self.kb,
                reward_cfg=self.reward_cfg,
                runs_per_car=5,
                survivor_train_episodes=8,
                seed=int(self.seed_var.get()),
                reports_dir="reports",
            )
            def finish_ui() -> None:
                for rnd in res["rounds"]:
                    self._append_log(
                        f"  Round {rnd.round_num} ({rnd.map_size}x{rnd.map_size}): Advancing={rnd.advancing} KB=v{rnd.kb_version}"
                    )
                self._append_log(f"[Prog Race] Winner: {res['winner']} (Final KB v{res['final_kb_version']})")
                last_rep = res["rounds"][-1].report if res["rounds"] else None
                if isinstance(last_rep, dict):
                    self.last_race_report_html = str(last_rep.get("html_path", ""))
                    self.btn_race_report.configure(state=tk.NORMAL)
                self._render_all(None, "prog race done", 0.0)
            self.root.after(0, finish_ui)
        threading.Thread(target=worker, daemon=True).start()

    def _on_run_experiment(self) -> None:
        size = int(self.size_var.get())
        self._append_log(f"[Experiment] Running {size}x{size} (10 seeds x 10 unseen maps) in background...")
        def worker() -> None:
            res = run_fair_experiment(
                size=size,
                n_train=8,
                n_val=2,
                n_seeds=10,
                n_maps_per_seed=10,
                budget=50 if size == 15 else 60,
                window=10,
                reward_cfg=self.reward_cfg,
            )
            race_res = run_elimination_race(
                race_maps=[generate_map(seed=400 + i, size=size) for i in range(2)],
                kb=KnowledgeBase(),
                reward_cfg=self.reward_cfg,
                runs_per_car=5,
                winner_extra_episodes=5,
            )
            out_dir = Path("results")
            report_path = write_experiment_report({size: res}, race_res, out_dir)
            def finish_ui() -> None:
                ci = res["ci_95_episodes_to_80"]  # type: ignore[index]
                wx = res["wilcoxon"]["shared_vs_solo"]  # type: ignore[index]
                self._append_log(
                    f"[Experiment {size}x{size}] Solo={ci['solo'][0]:.1f} | Shared={ci['shared'][0]:.1f} | "
                    f"Shuffled={ci['shuffled'][0]:.1f} | Wilcoxon Shared vs Solo p={wx['p_value']:.4f}"
                )
                self._append_log(f"[Experiment] Report & SVG saved to {report_path}")
            self.root.after(0, finish_ui)
        threading.Thread(target=worker, daemon=True).start()


def main() -> None:
    root = tk.Tk()
    CMLStudioApp(root)
    root.mainloop()

