"""Phase 5 tests: fair experiment pipeline, Wilcoxon test, and report generation."""

import tempfile
import unittest

from cml.experiment import bootstrap_ci_95, run_fair_experiment, wilcoxon_signed_rank
from cml.grid import generate_map
from cml.kb import KnowledgeBase
from cml.race import run_elimination_race
from cml.report import write_experiment_report
from cml.trainer import RewardConfig


class TestPhase5Experiment(unittest.TestCase):
    def test_wilcoxon_and_bootstrap(self):
        x = [10.0, 12.0, 11.0, 9.0, 13.0, 8.0, 10.0, 11.0, 12.0, 9.0]
        y = [20.0, 22.0, 21.0, 19.0, 23.0, 18.0, 20.0, 21.0, 22.0, 19.0]
        res = wilcoxon_signed_rank(x, y)
        self.assertLess(res["p_value"], 0.01)
        m, lo, hi = bootstrap_ci_95(x)
        self.assertLessEqual(lo, m)
        self.assertLessEqual(m, hi)

    def test_mini_experiment_and_report(self):
        res_15 = run_fair_experiment(
            size=15,
            n_train=2,
            n_val=2,
            n_seeds=2,
            n_maps_per_seed=2,
            budget=6,
            window=5,
            epsilon_start=0.3,
        )
        race_maps = [generate_map(seed=500 + i, size=15) for i in range(2)]
        race_res = run_elimination_race(
            race_maps=race_maps,
            kb=KnowledgeBase(),
            reward_cfg=RewardConfig(),
            runs_per_car=5,
            winner_extra_episodes=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = write_experiment_report({15: res_15}, race_res, tmpdir)
            self.assertTrue(report_path.exists())
            self.assertTrue((report_path.parent / "episodes_to_80_15x15.svg").exists())


if __name__ == "__main__":
    unittest.main()

