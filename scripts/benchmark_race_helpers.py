"""Benchmark progressive race finish rates across seeds (42, 43, 44) adding each helper one at a time."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cml.kb import KnowledgeBase
from cml.race import run_progressive_race
from cml.trainer import RewardConfig


def eval_config(label: str, seeds: tuple[int, ...], **kwargs: object) -> None:
    r_fin = {1: 0, 2: 0, 3: 0}
    r_tot = {1: 0, 2: 0, 3: 0}
    for s in seeds:
        out = run_progressive_race(
            kb=KnowledgeBase(max_buffer_size=500),
            reward_cfg=RewardConfig(),
            runs_per_car=5,
            seed=s,
            reports_dir=None,
            **kwargs,  # type: ignore[arg-type]
        )
        for rnd in out["rounds"]:
            rn = rnd.round_num
            r_fin[rn] += sum(st.finished_runs for st in rnd.standings)
            r_tot[rn] += sum(st.runs for st in rnd.standings)
    tot_f = sum(r_fin.values())
    tot_r = sum(r_tot.values())
    print(
        f"{label:42s} | R1(9x9)={r_fin[1]:3d}/{r_tot[1]:3d} ({r_fin[1]/r_tot[1]:5.1%}) "
        f"| R2(15x15)={r_fin[2]:3d}/{r_tot[2]:3d} ({r_fin[2]/r_tot[2]:5.1%}) "
        f"| R3(21x21)={r_fin[3]:3d}/{r_tot[3]:3d} ({r_fin[3]/r_tot[3]:5.1%}) "
        f"| Overall={tot_f/tot_r:5.1%}",
        flush=True,
    )


def main() -> None:
    seeds = (42, 43)
    eval_config("0. Baseline", seeds)
    eval_config("1. + Same-size practice (80%/25)", seeds, practice_until_80=True, practice_budget=25)
    eval_config("2. + Scaled step limit (3*size^2)", seeds, practice_until_80=True, practice_budget=25, scale_step_limit=True)
    eval_config("3. + Loop breaker (3 visits)", seeds, practice_until_80=True, practice_budget=25, scale_step_limit=True, use_loop_breaker=True)
    eval_config("4. + Tremaux backtracking", seeds, practice_until_80=True, practice_budget=25, scale_step_limit=True, use_loop_breaker=True, use_tremaux=True)
    eval_config("5. Helpers only, no learning", seeds, practice_until_80=False, scale_step_limit=True, use_loop_breaker=True, use_tremaux=True, no_learning=True)


if __name__ == "__main__":
    main()

