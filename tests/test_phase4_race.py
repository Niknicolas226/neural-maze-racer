"""Phase 4 tests: elimination race (6 -> 3 -> 2 -> 1)."""

import unittest

from cml.grid import generate_map
from cml.kb import KnowledgeBase
from cml.race import run_elimination_race
from cml.trainer import RewardConfig


class TestPhase4Race(unittest.TestCase):
    def test_elimination_race_bracket_and_kb_updates(self):
        race_maps = [generate_map(seed=400 + i, size=15) for i in range(3)]
        kb = KnowledgeBase(max_buffer_size=300)
        cfg = RewardConfig()
        result = run_elimination_race(
            race_maps=race_maps,
            kb=kb,
            reward_cfg=cfg,
            runs_per_car=5,
            winner_extra_episodes=5,
            seed=7,
        )
        rounds = result["rounds"]
        self.assertEqual(len(rounds), 3)
        self.assertEqual(len(rounds[0].standings), 6)
        self.assertEqual(len(rounds[0].advancing), 3)
        self.assertEqual(len(rounds[1].standings), 3)
        self.assertEqual(len(rounds[1].advancing), 2)
        self.assertEqual(len(rounds[2].standings), 2)
        self.assertEqual(len(rounds[2].advancing), 1)
        self.assertEqual(result["winner"], rounds[2].advancing[0])
        self.assertGreater(len(kb.mistake_buffer), 0)
        self.assertEqual(result["final_kb_version"], 4)


if __name__ == "__main__":
    unittest.main()

