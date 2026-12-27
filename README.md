# Neural Maze Racer (CML: Car Mistake Learner)

Experimental framework testing whether cars initialized with shared knowledge of earlier cars' mistakes learn unseen mazes faster than cars learning alone.

## Structure
- `cml/grid.py`: Seeded 15x15 and 21x21 maze generator with dead ends, loops, fake shortcuts, oil, barriers, BFS solvability verification, and disjoint train/val/test splits.
- `cml/env.py`: 2D car environment with `forward`, `left`, `right`, `brake` actions, speed `0..2`, and oil slip dynamics.
- `cml/sensors.py`: Car-frame local sensing (5x5 patch, 5 distance rays, speed, oil flag, goal direction & distance).
- `cml/logger.py`: Step logging and outcome classification (`good`, `wrong turn`, `crash`, `dead end`, `loop`, `slow`, `stuck`).
- `cml/agent.py`: Linear Q-learning agent with epsilon decay from `1.0` to `0.10`.
- `cml/kb.py`: Versioned knowledge base (`shared_weights`, capped `mistake_buffer`, and `shuffled` control).
- `cml/trainer.py`: Potential-based reward shaping (`Phi = -BFS_distance`) and validation penalty tuning.
- `cml/race.py`: 3-round elimination race demo (`6 -> 3 -> 2 -> 1`).
- `cml/experiment.py`: 10-seed x 10-unseen-map paired experiment with Wilcoxon signed-rank tests and 95% bootstrap CIs.
- `cml/report.py`: SVG chart and Markdown report generator.

## Run Tests
```bash
python3 -m unittest discover -s tests -v
```

## Run Full Experiment & Report
```bash
python3 scripts/run_full_experiment.py
```

