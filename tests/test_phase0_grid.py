"""Phase 0 tests: grid, actions, map generator, BFS check, and fixed seeds."""

import unittest

from cml.env import Action, CarEnv
from cml.grid import Cell, build_map_splits, generate_map


class TestPhase0GridAndEnv(unittest.TestCase):
    def test_seeded_map_determinism(self):
        m1 = generate_map(seed=42, size=15)
        m2 = generate_map(seed=42, size=15)
        self.assertEqual(m1.cells, m2.cells)
        self.assertEqual(m1.shortest_path_length, m2.shortest_path_length)

    def test_bfs_solvable_15_and_21(self):
        for size in (15, 21):
            for seed in range(5):
                gm = generate_map(seed=seed, size=size)
                self.assertEqual(gm.size, size)
                self.assertGreater(gm.shortest_path_length, 0)
                self.assertEqual(gm.bfs_distance(*gm.finish), 0)
                self.assertEqual(gm.cells[gm.start[0]][gm.start[1]], int(Cell.START))
                self.assertEqual(gm.cells[gm.finish[0]][gm.finish[1]], int(Cell.FINISH))

    def test_splits_are_disjoint(self):
        splits = build_map_splits(size=15, n_train=4, n_val=3, n_test_seeds=2, n_test_maps_per_seed=3)
        train_seeds = {m.seed for m in splits["train"]}
        val_seeds = {m.seed for m in splits["val"]}
        test_seeds = {m.seed for suite in splits["test_suites"] for m in suite}
        self.assertTrue(train_seeds.isdisjoint(val_seeds))
        self.assertTrue(train_seeds.isdisjoint(test_seeds))
        self.assertTrue(val_seeds.isdisjoint(test_seeds))

    def test_car_actions_and_crash(self):
        gm = generate_map(seed=7, size=15)
        env = CarEnv(gm, rng_seed=0)
        s0 = env.reset()
        self.assertEqual(s0.pos, gm.start)
        self.assertEqual(s0.speed, 0)

        # Turn left/right and brake work without error
        s1, _ = env.step(Action.LEFT)
        self.assertEqual(s1.heading, (s0.heading - 1) % 4)
        s2, _ = env.step(Action.BRAKE)
        self.assertEqual(s2.speed, 0)
        s3, _ = env.step(Action.FORWARD)
        self.assertGreaterEqual(s3.steps, 3)


if __name__ == "__main__":
    unittest.main()

