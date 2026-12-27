"""Unit tests for k * (d_now - d_next) - step_cost reward shaping across all map sizes."""

import unittest

from cml.grid import generate_map
from cml.trainer import RewardConfig, compute_step_reward


class TestRewardShaping(unittest.TestCase):
    def test_reward_ordering_across_all_map_sizes(self):
        cfg = RewardConfig()
        for size in (9, 15, 21):
            gm = generate_map(seed=100 + size, size=size)
            d_now = gm.shortest_path_length
            r_still = compute_step_reward(
                prev_bfs=d_now,
                next_bfs=d_now,
                outcome="slow",
                entered_oil=False,
                slipped=False,
                finished=False,
                cfg=cfg,
            )
            r_closer = compute_step_reward(
                prev_bfs=d_now,
                next_bfs=d_now - 1,
                outcome="good",
                entered_oil=False,
                slipped=False,
                finished=False,
                cfg=cfg,
            )
            r_away = compute_step_reward(
                prev_bfs=d_now,
                next_bfs=d_now + 1,
                outcome="wrong turn",
                entered_oil=False,
                slipped=False,
                finished=False,
                cfg=cfg,
            )

            self.assertLess(r_still, 0.0, f"Standing still must be negative on {size}x{size}")
            self.assertGreater(r_closer, r_still, f"Moving closer must beat standing still on {size}x{size}")
            self.assertLess(r_away, r_still, f"Moving away must score lower than standing still on {size}x{size}")


if __name__ == "__main__":
    unittest.main()

