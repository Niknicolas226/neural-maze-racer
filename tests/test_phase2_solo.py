"""Phase 2 tests: Solo linear Q-learning baseline and validation tuning."""

import unittest

from cml.agent import LinearQAgent
from cml.env import CarEnv
from cml.grid import generate_map
from cml.trainer import RewardConfig, run_episode, tune_penalties_on_validation


class TestPhase2SoloLearner(unittest.TestCase):
    def test_solo_epsilon_decays_to_floor(self):
        gm = generate_map(seed=101, size=15)
        env = CarEnv(gm, max_steps=120, rng_seed=0)
        agent = LinearQAgent(epsilon_start=1.0, epsilon_min=0.10, epsilon_decay=0.85, rng_seed=0)
        cfg = RewardConfig()
        for ep in range(40):
            run_episode(env, agent, cfg, train=True, episode_seed=ep)
        self.assertAlmostEqual(agent.epsilon, 0.10, places=5)

    def test_solo_learns_15x15_map(self):
        gm = generate_map(seed=102, size=15)
        env = CarEnv(gm, max_steps=200, rng_seed=1)
        agent = LinearQAgent(alpha=0.03, gamma=0.95, epsilon_decay=0.92, rng_seed=1)
        cfg = RewardConfig()
        early_success = 0
        late_success = 0
        for ep in range(60):
            res = run_episode(env, agent, cfg, train=True, episode_seed=ep)
            if ep < 15 and res.finished:
                early_success += 1
            if ep >= 45 and res.finished:
                late_success += 1
        self.assertGreaterEqual(late_success, early_success)

    def test_validation_tuning_returns_config(self):
        val_maps = [generate_map(seed=200 + i, size=15) for i in range(2)]
        best_cfg, rows = tune_penalties_on_validation(val_maps, episodes_per_map=10, seed=0)
        self.assertIsInstance(best_cfg, RewardConfig)
        self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()

