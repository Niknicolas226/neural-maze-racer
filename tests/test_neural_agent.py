"""Unit tests for NeuralQAgent (MLP Q-learning + replay) and KB/Race integration."""

import tempfile
import unittest

from cml.env import CarEnv
from cml.grid import generate_map
from cml.kb import KnowledgeBase
from cml.nn_agent import NeuralQAgent
from cml.race import ConcurrentRaceManager
from cml.sensors import NUM_FEATURES, extract_features
from cml.trainer import RewardConfig, run_episode


class TestNeuralAgent(unittest.TestCase):
    def test_neural_forward_and_update(self):
        agent = NeuralQAgent(num_features=NUM_FEATURES, hidden_size=16, rng_seed=0)
        feats = [0.1] * NUM_FEATURES
        qs_before = agent.q_values(feats)
        self.assertEqual(len(qs_before), 4)

        td = agent.update(feats, action=0, reward=5.0, next_features=feats, done=True)
        self.assertIsInstance(td, float)
        qs_after = agent.q_values(feats)
        self.assertGreater(qs_after[0], qs_before[0])

    def test_neural_learns_9x9_maze(self):
        gm = generate_map(seed=15, size=9)
        env = CarEnv(gm, max_steps=120, rng_seed=0)
        agent = NeuralQAgent(alpha=0.006, epsilon_start=0.4, epsilon_min=0.10, epsilon_decay=0.90, rng_seed=0)
        cfg = RewardConfig()
        finishes = 0
        for ep in range(30):
            res = run_episode(env, agent, cfg, train=True, episode_seed=ep)
            if res.finished:
                finishes += 1
        self.assertGreater(finishes, 0)

    def test_kb_and_concurrent_race_with_neural_agent(self):
        gm = generate_map(seed=42, size=9)
        kb = KnowledgeBase(max_buffer_size=200)
        a_solo = kb.build_agent("solo", rng_seed=1, agent_type="neural")
        self.assertIsInstance(a_solo, NeuralQAgent)

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ConcurrentRaceManager(
                grid_map=gm,
                kb=kb,
                num_cars=4,
                seed=42,
                reports_dir=tmpdir,
                agent_type="neural",
            )
            while not mgr.step_all():
                pass
            self.assertTrue(mgr.race_finished)
            self.assertIsNotNone(mgr.last_report)

    def test_concurrent_tournament_trains_on_loser_until_one_left(self):
        gm = generate_map(seed=42, size=9)
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ConcurrentRaceManager(
                grid_map=gm,
                num_cars=3,
                seed=42,
                reports_dir=tmpdir,
                agent_type="neural",
            )
            mgr.tournament_mode = True
            # Round 1: 3 -> 2
            while not mgr.step_all():
                pass
            self.assertEqual(len(mgr.slots), 2)
            self.assertEqual(len(mgr.eliminated_cars), 1)
            self.assertIsNone(mgr.champion)

            # Round 2: 2 -> 1 champion
            mgr.start_next_race()
            while not mgr.step_all():
                pass
            self.assertEqual(len(mgr.slots), 1)
            self.assertEqual(len(mgr.eliminated_cars), 2)
            self.assertEqual(mgr.champion, mgr.slots[0].car_id)

    def test_add_trained_new_player_to_race(self):
        gm = generate_map(seed=42, size=9)
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ConcurrentRaceManager(
                grid_map=gm,
                num_cars=3,
                seed=42,
                reports_dir=tmpdir,
                agent_type="neural",
            )
            np_agent = NeuralQAgent(rng_seed=99)
            slot = mgr.add_trained_player(np_agent, condition="shared", label="NewPlayer")
            self.assertEqual(slot.car_id, "NewPlayer-4")
            self.assertEqual(len(mgr.slots), 4)
            mgr.start_next_race()
            self.assertEqual(len(mgr.slots), 4)
            while not mgr.step_all():
                pass
            self.assertTrue(any(r.car_id == "NewPlayer-4" for r in mgr.last_report["rows"]))

    def test_multiple_named_trained_players_in_race(self):
        gm = generate_map(seed=42, size=9)
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ConcurrentRaceManager(
                grid_map=gm,
                num_cars=2,
                seed=42,
                reports_dir=tmpdir,
                agent_type="neural",
            )
            s1 = mgr.add_trained_player(NeuralQAgent(rng_seed=11), condition="shared", exact_name="Turbo")
            s2 = mgr.add_trained_player(NeuralQAgent(rng_seed=22), condition="shared", exact_name="Bolt")
            self.assertEqual(s1.car_id, "Turbo")
            self.assertEqual(s2.car_id, "Bolt")
            self.assertEqual(len(mgr.slots), 4)
            mgr.start_next_race()
            while not mgr.step_all():
                pass
            ids = {r.car_id for r in mgr.last_report["rows"]}
            self.assertIn("Turbo", ids)
            self.assertIn("Bolt", ids)

    def test_post_race_mastery_from_other_mistakes(self):
        gm = generate_map(seed=42, size=9)
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ConcurrentRaceManager(
                grid_map=gm,
                num_cars=3,
                seed=42,
                reports_dir=tmpdir,
                agent_type="neural",
            )
            mgr.add_trained_player(NeuralQAgent(rng_seed=7), condition="shared", exact_name="Ace")
            while not mgr.step_all():
                pass
            self.assertTrue(mgr.race_finished)
            summary = mgr.train_post_race_to_mastery(
                target_car_ids=["Ace"],
                max_episodes=15,
                target_sr=0.80,
                fast_mode=True,
            )
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["car_id"], "Ace")
            self.assertGreaterEqual(summary[0]["episodes_used"], 1)


if __name__ == "__main__":
    unittest.main()

