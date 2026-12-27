"""Unit tests for switchable navigation helpers (loop breaker, Tremaux, scaled step limit)."""

from collections import Counter
import unittest

from cml.agent import LinearQAgent
from cml.env import Action, CarEnv
from cml.grid import generate_map
from cml.helpers import select_action_with_helpers
from cml.race import run_progressive_race, step_limit_for_size
from cml.trainer import RewardConfig, run_episode


class TestHelpers(unittest.TestCase):
    def test_step_limit_scales_with_size(self):
        self.assertEqual(step_limit_for_size(9, 3), 243)
        self.assertEqual(step_limit_for_size(15, 3), 675)
        self.assertEqual(step_limit_for_size(21, 3), 1323)

    def test_loop_breaker_triggers_after_3_visits(self):
        gm = generate_map(seed=42, size=9)
        env = CarEnv(gm, rng_seed=0)
        state = env.reset(initial_heading=0)
        visits = Counter({state.pos: 3})
        # Even if base_action is BRAKE (stuck in place), loop breaker picks an open turn/forward
        act = select_action_with_helpers(
            grid_map=gm,
            state=state,
            visit_counts=visits,
            base_action=int(Action.BRAKE),
            q_values=[0.0, 0.0, 0.0, 0.0],
            use_loop_breaker=True,
        )
        self.assertIn(act, (int(Action.FORWARD), int(Action.LEFT), int(Action.RIGHT)))

    def test_helpers_only_no_learning_finishes_9x9(self):
        gm = generate_map(seed=42, size=9)
        env = CarEnv(gm, max_steps=step_limit_for_size(9, 3), rng_seed=0)
        agent = LinearQAgent(rng_seed=0)  # all zero weights
        res = run_episode(
            env,
            agent,
            RewardConfig(),
            train=True,
            episode_seed=0,
            use_loop_breaker=True,
            use_tremaux=True,
            no_learning=True,
        )
        self.assertTrue(res.finished)
        # Weights remain untouched zero because no_learning=True
        self.assertTrue(all(w == 0.0 for row in agent.weights for w in row))

    def test_progressive_race_with_helpers_switch(self):
        out = run_progressive_race(
            runs_per_car=5,
            seed=42,
            reports_dir=None,
            scale_step_limit=True,
            use_loop_breaker=True,
            use_tremaux=True,
            no_learning=True,
        )
        r1 = out["rounds"][0]
        self.assertEqual(r1.map_size, 9)
        self.assertTrue(all(st.finish_rate == 1.0 for st in r1.standings))


if __name__ == "__main__":
    unittest.main()

