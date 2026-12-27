"""Unit tests for race ranking, A* efficiency, missing data, zero finishers, and auto-reporting."""

import csv
from pathlib import Path
import tempfile
import unittest

from cml.grid import astar_shortest_path, generate_map
from cml.kb import KnowledgeBase
from cml.race import ConcurrentRaceManager, run_elimination_race
from cml.trainer import RewardConfig
from report import analyze_race_logs, compute_efficiency, generate_race_report


class TestRaceReport(unittest.TestCase):
    def test_astar_matches_bfs_and_efficiency(self):
        gm = generate_map(seed=101, size=15)
        astar_len = astar_shortest_path(gm)
        self.assertEqual(astar_len, gm.shortest_path_length)

        # Finished car gets shortest / steps_taken; unfinished gets None
        self.assertAlmostEqual(compute_efficiency(20, 40, finished=True), 0.5)
        self.assertIsNone(compute_efficiency(20, 40, finished=False))
        self.assertIsNone(compute_efficiency(20, 0, finished=True))

    def test_ranking_finished_above_unfinished_and_deltas(self):
        gm = generate_map(seed=102, size=15)
        logs = [
            # Round 1: Car-A unfinished (5 steps), Car-B finished (4 steps)
            *[
                {"race_id": "r1", "round": 1, "car_id": "Car-A", "map_seed": gm.seed, "t": t, "position": (1, 1), "action": 0, "outcome": "crash" if t == 1 else "good", "on_oil": t == 2, "finished": False}
                for t in range(1, 6)
            ],
            *[
                {"race_id": "r1", "round": 1, "car_id": "Car-B", "map_seed": gm.seed, "t": t, "position": gm.finish if t == 4 else (1, 1), "action": 0, "outcome": "good", "on_oil": False, "finished": t == 4}
                for t in range(1, 5)
            ],
            # Round 2: Car-A finished (3 steps, 0 mistakes), Car-B finished (5 steps, 1 loop)
            *[
                {"race_id": "r1", "round": 2, "car_id": "Car-A", "map_seed": gm.seed, "t": t, "position": gm.finish if t == 3 else (1, 1), "action": 0, "outcome": "good", "on_oil": False, "finished": t == 3}
                for t in range(1, 4)
            ],
            *[
                {"race_id": "r1", "round": 2, "car_id": "Car-B", "map_seed": gm.seed, "t": t, "position": gm.finish if t == 5 else (1, 1), "action": 0, "outcome": "loop" if t == 2 else "good", "on_oil": False, "finished": t == 5}
                for t in range(1, 6)
            ],
        ]
        rows = analyze_race_logs(logs, gm, race_id="r1", kb_entries_added_by_round={1: 1, 2: 2})
        r1 = [r for r in rows if r.round == 1]
        self.assertEqual(r1[0].car_id, "Car-B")
        self.assertTrue(r1[0].winner)
        self.assertEqual(r1[1].car_id, "Car-A")
        self.assertFalse(r1[1].finished)
        self.assertIsNone(r1[1].efficiency)

        r2 = [r for r in rows if r.round == 2]
        self.assertEqual(r2[0].car_id, "Car-A")
        self.assertTrue(r2[0].winner)
        self.assertEqual(r2[0].delta_mistakes, -1)  # 0 - 1
        self.assertEqual(r2[1].car_id, "Car-B")
        self.assertEqual(r2[1].delta_time, 1)  # 5 - 4
        self.assertEqual(r2[1].delta_mistakes, 1)  # 1 - 0

    def test_zero_finishers_and_missing_data(self):
        gm = generate_map(seed=103, size=15)
        logs = [
            {"round": 1, "car_id": "Car-X", "t": 1, "outcome": "wrong turn"},
            {"round": 1, "car_id": "Car-X", "t": 2, "outcome": "dead end"},
            {"round": 1, "car_id": "Car-Y", "t": 1, "outcome": "crash"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            res = generate_race_report(logs, gm, race_id="zero_fin", output_base_dir=tmpdir)
            self.assertTrue(Path(res["csv_path"]).exists())
            self.assertTrue(Path(res["html_path"]).exists())
            self.assertIn("Zero cars finished", res["summary"])
            for row in res["rows"]:
                self.assertFalse(row.winner)
                self.assertIsNone(row.efficiency)

            with open(res["csv_path"], newline="", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)

    def test_empty_logs_handled(self):
        gm = generate_map(seed=104, size=15)
        with tempfile.TemporaryDirectory() as tmpdir:
            res = generate_race_report([], gm, race_id="empty", output_base_dir=tmpdir)
            self.assertTrue(Path(res["csv_path"]).exists())
            self.assertTrue(Path(res["html_path"]).exists())
            self.assertEqual(res["rows"], [])

    def test_elimination_race_auto_generates_report(self):
        race_maps = [generate_map(seed=450 + i, size=15) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_elimination_race(
                race_maps=race_maps,
                kb=KnowledgeBase(max_buffer_size=200),
                reward_cfg=RewardConfig(),
                runs_per_car=5,
                winner_extra_episodes=3,
                seed=9,
                race_id="auto_test",
                reports_dir=tmpdir,
            )
            self.assertIsNotNone(out["report"])
            self.assertTrue(Path(out["report"]["csv_path"]).exists())
            self.assertTrue(Path(out["report"]["html_path"]).exists())

    def test_concurrent_race_manager_10_cars_and_report(self):
        gm = generate_map(seed=42, size=15)
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ConcurrentRaceManager(grid_map=gm, num_cars=10, seed=42, reports_dir=tmpdir)
            self.assertEqual(len(mgr.slots), 10)
            self.assertEqual(sum(1 for s in mgr.slots if s.condition == "shared"), 5)
            self.assertEqual(sum(1 for s in mgr.slots if s.condition == "solo"), 5)
            while not mgr.step_all():
                pass
            self.assertTrue(mgr.race_finished)
            self.assertIsNotNone(mgr.last_report)
            self.assertTrue(Path(mgr.last_report["csv_path"]).exists())
            self.assertTrue(Path(mgr.last_report["html_path"]).exists())


if __name__ == "__main__":
    unittest.main()

