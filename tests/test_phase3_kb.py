"""Phase 3 tests: versioned Knowledge Base and Solo/Shared/Shuffled conditions."""

import tempfile
import unittest

from cml.agent import LinearQAgent
from cml.env import CarEnv
from cml.grid import generate_map
from cml.kb import KnowledgeBase
from cml.trainer import RewardConfig, run_episode


class TestPhase3KnowledgeBase(unittest.TestCase):
    def test_kb_versioning_and_capped_buffer(self):
        gm = generate_map(seed=301, size=15)
        env = CarEnv(gm, max_steps=120, rng_seed=0)
        agent = LinearQAgent(rng_seed=0)
        cfg = RewardConfig()

        kb = KnowledgeBase(max_buffer_size=50)
        total_steps = 0
        for ep in range(8):
            res = run_episode(env, agent, cfg, train=True, episode_seed=ep)
            kb.add_records(res.records, mistakes_only=True)
            total_steps += res.steps

        kb.update_shared_weights(agent.clone_weights())
        v = kb.bump_version(episodes_added=8, steps_added=total_steps)
        self.assertEqual(v, 1)
        self.assertLessEqual(len(kb.mistake_buffer), 50)
        self.assertEqual(kb.training_episodes, 8)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = kb.save_version(tmpdir)
            self.assertTrue(saved_path.exists())
            loaded = KnowledgeBase.load_version(saved_path)
            self.assertEqual(loaded.version, 1)
            self.assertEqual(loaded.shared_weights, kb.shared_weights)
            self.assertEqual(len(loaded.mistake_buffer), len(kb.mistake_buffer))

    def test_solo_shared_shuffled_agents(self):
        gm = generate_map(seed=302, size=15)
        env = CarEnv(gm, max_steps=150, rng_seed=0)
        trainer_agent = LinearQAgent(alpha=0.03, epsilon_decay=0.90, rng_seed=0)
        cfg = RewardConfig()
        kb = KnowledgeBase(max_buffer_size=200)
        for ep in range(25):
            res = run_episode(env, trainer_agent, cfg, train=True, episode_seed=ep)
            kb.add_records(res.records, mistakes_only=True)
        kb.update_shared_weights(trainer_agent.clone_weights())
        kb.bump_version(episodes_added=25, steps_added=0)

        solo = kb.build_agent("solo", rng_seed=1)
        shared = kb.build_agent("shared", rng_seed=1)
        shuffled = kb.build_agent("shuffled", rng_seed=1)

        # Solo starts at zero weights
        self.assertTrue(all(w == 0.0 for row in solo.weights for w in row))
        # Shared and Shuffled have non-zero weights and differ in feature alignment
        self.assertNotEqual(shared.weights, solo.weights)
        self.assertNotEqual(shuffled.weights, shared.weights)


if __name__ == "__main__":
    unittest.main()

