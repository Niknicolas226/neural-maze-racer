"""End-to-end runner: validation tuning, 15x15 & 21x21 fair experiments, race demo, and report."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is on sys.path when invoked directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.experiment import run_fair_experiment
from cml.grid import build_map_splits
from cml.kb import KnowledgeBase
from cml.race import run_elimination_race, run_progressive_race
from cml.report import write_experiment_report
from cml.trainer import tune_penalties_on_validation


def main() -> None:
    out_dir = ROOT / "results"
    kb_dir = out_dir / "kb_versions"

    print("1. Tuning penalty weights on 15x15 validation maps...")
    splits_15 = build_map_splits(size=15, n_train=10, n_val=4, n_test_seeds=10, n_test_maps_per_seed=10)
    best_cfg, tuning_rows = tune_penalties_on_validation(splits_15["val"], episodes_per_map=25, seed=0)  # type: ignore[arg-type]
    print(f"   Selected RewardConfig: {best_cfg}")
    for row in tuning_rows:
        print(f"   Candidate {int(row['candidate'])}: SR={row['success_rate']:.3f}, crashes={row['avg_crashes']:.2f}")

    print("2. Running 15x15 fair experiment (10 seeds x 10 unseen maps)...")
    res_15 = run_fair_experiment(
        size=15,
        n_train=10,
        n_val=4,
        n_seeds=10,
        n_maps_per_seed=10,
        budget=25,
        window=10,
        reward_cfg=best_cfg,
        kb_save_dir=str(kb_dir / "15x15"),
    )

    print("3. Running 21x21 hard-level fair experiment (10 seeds x 10 unseen maps)...")
    res_21 = run_fair_experiment(
        size=21,
        n_train=10,
        n_val=4,
        n_seeds=10,
        n_maps_per_seed=10,
        budget=30,
        window=10,
        reward_cfg=best_cfg,
        kb_save_dir=str(kb_dir / "21x21"),
    )

    print("4. Running Progressive Race (9x9 -> 15x15 -> 21x21) & Elimination Race demo...")
    prog_res = run_progressive_race(
        kb=KnowledgeBase(max_buffer_size=1500),
        reward_cfg=best_cfg,
        runs_per_car=5,
        survivor_train_episodes=8,
        seed=42,
        race_id="full_prog",
        reports_dir=str(out_dir / "race_reports"),
        kb_save_dir=str(kb_dir / "progressive"),
    )
    print(f"   Progressive race winner: {prog_res['winner']} (KB v{prog_res['final_kb_version']})")

    race_kb = KnowledgeBase(max_buffer_size=1000)
    race_res = run_elimination_race(
        race_maps=splits_15["train"][:3],  # type: ignore[index]
        kb=race_kb,
        reward_cfg=best_cfg,
        runs_per_car=5,
        winner_extra_episodes=15,
        seed=42,
        reports_dir=str(out_dir / "race_reports"),
    )
    print(f"   Elimination race winner: {race_res['winner']} (KB v{race_res['final_kb_version']})")

    print("5. Writing SVG charts and report...")
    report_path = write_experiment_report({15: res_15, 21: res_21}, race_res, out_dir)
    print(f"   Done! Report written to: {report_path}")


if __name__ == "__main__":
    main()

