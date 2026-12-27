"""Unit tests for all 11 upgrades (fixes, progressive race mode, and 5-condition experiment)."""

from pathlib import Path
import tempfile
import unittest

from cml.agent import LinearQAgent
from cml.env import Action, CarEnv
from cml.experiment import evaluate_car_on_map, run_fair_experiment
from cml.grid import generate_map
from cml.kb import KnowledgeBase
from cml.logger import StepRecord
from cml.race import run_progressive_race
from cml.report import analyze_race_logs
from cml.trainer import EpisodeResult, RewardConfig, run_episode, select_epsilon_on_validation


class TestUpgrades(unittest.TestCase):
    def test_validation_epsilon_selection(self):
        val_maps = [generate_map(seed=210 + i, size=9) for i in range(2)]
        best_eps, rows = select_epsilon_on_validation(
            val_maps=val_maps,
            reward_cfg=RewardConfig(),
            candidates=(0.3, 1.0),
            episodes_per_map=8,
            seed=0,
        )
        self.assertIn(best_eps, (0.3, 1.0))
        self.assertEqual(len(rows), 2)

    def test_efficiency_uses_cells_travelled(self):
        res = EpisodeResult(
            finished=True,
            steps=10,
            crashes=0,
            dead_end_entries=0,
            loops=0,
            total_reward=5.0,
            shortest_path_length=12,
            records=[],
            cells_travelled=16,
        )
        self.assertAlmostEqual(res.path_efficiency, 12.0 / 16.0)

    def test_boolean_mistake_flags_on_step_record(self):
        gm = generate_map(seed=55, size=9)
        env = CarEnv(gm, max_steps=30, rng_seed=0)
        agent = LinearQAgent(rng_seed=0)
        res = run_episode(env, agent, RewardConfig(), train=True, episode_seed=0)
        self.assertGreater(len(res.records), 0)
        rec = res.records[0]
        self.assertIsInstance(rec.crash, bool)
        self.assertIsInstance(rec.wrong_step, bool)
        self.assertIsInstance(rec.loop, bool)
        self.assertIsInstance(rec.dead_end, bool)
        self.assertIsInstance(rec.stuck, bool)

    def test_varied_starting_headings(self):
        gm = generate_map(seed=56, size=9)
        env = CarEnv(gm, rng_seed=0)
        for h in range(4):
            s = env.reset(initial_heading=h)
            self.assertEqual(s.heading, h)

    def test_weights_only_and_buffer_only_conditions(self):
        gm = generate_map(seed=57, size=9)
        env = CarEnv(gm, max_steps=40, rng_seed=0)
        trainer = LinearQAgent(alpha=0.05, rng_seed=0)
        kb = KnowledgeBase(max_buffer_size=100)
        for ep in range(8):
            res = run_episode(env, trainer, RewardConfig(), train=True, episode_seed=ep)
            kb.add_records(res.records, mistakes_only=True)
        kb.update_shared_weights(trainer.clone_weights())
        kb.bump_version(episodes_added=8, steps_added=100)

        solo = kb.build_agent("solo", rng_seed=1)
        w_only = kb.build_agent("weights-only", rng_seed=1, replay_samples=50)
        b_only = kb.build_agent("buffer-only", rng_seed=1, replay_samples=50)

        self.assertEqual(w_only.weights, kb.shared_weights)
        self.assertNotEqual(b_only.weights, solo.weights)
        self.assertNotEqual(b_only.weights, kb.shared_weights)

    def test_t_score_and_gap_in_report(self):
        gm = generate_map(seed=58, size=9)
        logs = [
            StepRecord([], Action.FORWARD, 1.0, [], "good", False, "r1", 1, "Car-A", gm.seed, 1, (1, 1), False, False, cells_moved=1),
            StepRecord([], Action.FORWARD, 1.0, [], "good", True, "r1", 1, "Car-A", gm.seed, 2, gm.finish, True, True, cells_moved=1),
            StepRecord([], Action.FORWARD, -1.0, [], "crash", False, "r1", 1, "Car-B", gm.seed, 1, (1, 1), False, False, crash=True, wrong_step=True, cells_moved=0),
            StepRecord([], Action.FORWARD, 1.0, [], "good", True, "r1", 1, "Car-B", gm.seed, 2, gm.finish, False, True, cells_moved=1),
        ]
        rows = analyze_race_logs(logs, gm, race_id="r1")
        # Car-A: 2 steps + 0 crashes + 2*1 oil = 4
        # Car-B: 2 steps + 1 crash + 2*0 oil = 3 -> Car-B wins T=3, Car-A T=4, gap=+1
        self.assertEqual(rows[0].car_id, "Car-B")
        self.assertEqual(rows[0].t_score, 3)
        self.assertEqual(rows[0].time_gap, 0)
        self.assertEqual(rows[1].car_id, "Car-A")
        self.assertEqual(rows[1].t_score, 4)
        self.assertEqual(rows[1].time_gap, 1)

    def test_progressive_race_9_15_21_and_kb_eval_isolation(self):
        fixed_eval = [generate_map(seed=7100 + i, size=9) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmpdir:
            kb = KnowledgeBase(max_buffer_size=500)
            out = run_progressive_race(
                kb=kb,
                reward_cfg=RewardConfig(),
                runs_per_car=5,
                survivor_train_episodes=3,
                seed=11,
                race_id="prog_test",
                reports_dir=tmpdir,
                kb_save_dir=tmpdir,
                fixed_eval_maps=fixed_eval,
            )
            rounds = out["rounds"]
            self.assertEqual([r.map_size for r in rounds], [9, 15, 21])
            self.assertEqual(len(rounds[0].standings), 10)
            self.assertEqual(len(rounds[0].advancing), 6)
            self.assertEqual(len(rounds[1].standings), 6)
            self.assertEqual(len(rounds[1].advancing), 3)
            self.assertEqual(len(rounds[2].standings), 3)
            self.assertEqual(len(rounds[2].advancing), 1)
            self.assertIsNotNone(rounds[0].pre_break_eval)
            self.assertIsNotNone(rounds[0].post_break_eval)
            self.assertTrue(Path(rounds[0].kb_path).exists())
            self.assertTrue(Path(rounds[0].report["html_path"]).exists())

    def test_5_condition_experiment_and_eval_mode_threshold(self):
        gm = generate_map(seed=59, size=9)
        res_map = evaluate_car_on_map(
            gm=gm,
            kb=KnowledgeBase(),
            condition="solo",
            reward_cfg=RewardConfig(),
            budget=5,
            seed=0,
            epsilon_start=0.3,
            eval_runs=5,
        )
        self.assertGreaterEqual(res_map.episodes_to_80, 1)

        exp = run_fair_experiment(
            size=9,
            n_train=2,
            n_val=2,
            n_seeds=2,
            n_maps_per_seed=2,
            budget=5,
            epsilon_start=0.3,
        )
        for cond in ("solo", "shared", "shuffled", "weights-only", "buffer-only"):
            self.assertIn(cond, exp["ci_95_episodes_to_80"])


if __name__ == "__main__":
    unittest.main()

