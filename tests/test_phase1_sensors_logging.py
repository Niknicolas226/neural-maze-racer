"""Phase 1 tests: local 5x5 sensing, frame rotation, and mistake logging."""

import unittest

from cml.env import Action, CarEnv
from cml.grid import generate_map
from cml.logger import EpisodeTracker, OUTCOMES
from cml.sensors import NUM_FEATURES, extract_features


class TestPhase1SensorsAndLogging(unittest.TestCase):
    def test_feature_vector_shape_and_bounds(self):
        gm = generate_map(seed=11, size=15)
        env = CarEnv(gm, rng_seed=0)
        state = env.reset()
        feats = extract_features(gm, state)
        self.assertEqual(len(feats), NUM_FEATURES)
        self.assertEqual(feats[0], 1.0)
        # Goal direction unit vector has norm ~1
        gx, gy = feats[59], feats[60]
        self.assertAlmostEqual(gx * gx + gy * gy, 1.0, places=5)

    def test_local_frame_rotates_with_heading(self):
        gm = generate_map(seed=12, size=15)
        env = CarEnv(gm, rng_seed=0)
        s0 = env.reset()
        f0 = extract_features(gm, s0)
        s1, _ = env.step(Action.RIGHT)
        f1 = extract_features(gm, s1)
        # Turning changes local goal direction projection
        self.assertNotEqual((f0[59], f0[60]), (f1[59], f1[60]))

    def test_mistake_logging_outcomes(self):
        gm = generate_map(seed=13, size=15)
        env = CarEnv(gm, rng_seed=0)
        state = env.reset()
        tracker = EpisodeTracker(gm, state.pos)
        for step_idx in range(10):
            f_now = extract_features(gm, state)
            act = Action.BRAKE if step_idx < 4 else Action.FORWARD
            next_state, info = env.step(act)
            f_next = extract_features(gm, next_state)
            rec = tracker.log_step(f_now, act, -0.1, f_next, next_state, info, done=info.finished)
            self.assertIn(rec.outcome, OUTCOMES)
            state = next_state
            if info.finished:
                break
        summary = tracker.summary()
        self.assertGreaterEqual(summary["stuck"], 1)


if __name__ == "__main__":
    unittest.main()

