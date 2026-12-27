# CML: Car Mistake Learner — Experiment Report

## 1. Research Question & Hypothesis
Do cars that start with knowledge of other cars' mistakes learn unseen mazes faster than cars learning alone?

## 15x15 Unseen-Map Experiment (10 seeds x 10 maps, budget=25)
- **Prior KB Training Cost**: 400 episodes, 31642 steps (KB v2, 1500 mistakes buffered).
- **Chart**: `episodes_to_80_15x15.svg`

### Primary Measure: Episodes to 80% Success
| Condition | Mean Episodes | 95% CI | Never Reached 80% (out of 100) |
|---|---:|---:|---:|
| Solo | 17.75 | [16.55, 19.00] | 23 |
| Shared | 13.65 | [11.95, 15.35] | 10 |
| Shuffled | 16.60 | [15.55, 17.70] | 20 |
| Weights-Only | 13.50 | [12.75, 14.20] | 10 |
| Buffer-Only | 16.75 | [15.95, 17.60] | 28 |

### Paired Wilcoxon Signed-Rank Tests (Seed-Level Means)
- **Shared vs Solo**: W=0.0, z=2.754, p=0.0059
- **Shared vs Shuffled**: W=0.0, z=2.611, p=0.0090
- **Shuffled vs Solo**: W=9.0, z=1.544, p=0.1225

### Secondary Measures (Mean [95% CI])
| Condition | Success Rate | Finish Time | Crashes/Ep | Path Efficiency | Dead-End Entries | Loops/Ep |
|---|---:|---:|---:|---:|---:|---:|
| Solo | 0.987 [0.980, 0.992] | 77.5 | 30.01 | 0.653 | 1.16 | 18.22 |
| Shared | 0.981 [0.973, 0.988] | 69.7 | 25.40 | 0.665 | 1.23 | 18.65 |
| Shuffled | 0.950 [0.936, 0.962] | 77.4 | 35.89 | 0.659 | 1.34 | 22.17 |
| Weights-Only | 0.979 [0.971, 0.986] | 66.1 | 24.18 | 0.677 | 1.18 | 17.63 |
| Buffer-Only | 0.984 [0.980, 0.988] | 77.1 | 30.23 | 0.656 | 1.19 | 18.34 |

### Zero-Shot Generalization Gap (Training vs Unseen, No Extra Practice)
| Condition | Train Success | Unseen Success | Gap |
|---|---:|---:|---:|
| Solo | 0.100 | 0.150 | -0.050 |
| Shared | 0.000 | 0.100 | -0.100 |
| Shuffled | 0.000 | 0.000 | 0.000 |
| Weights-Only | 0.100 | 0.100 | 0.000 |
| Buffer-Only | 0.000 | 0.000 | 0.000 |

## 21x21 Unseen-Map Experiment (10 seeds x 10 maps, budget=30)
- **Prior KB Training Cost**: 400 episodes, 57062 steps (KB v2, 1500 mistakes buffered).
- **Chart**: `episodes_to_80_21x21.svg`

### Primary Measure: Episodes to 80% Success
| Condition | Mean Episodes | 95% CI | Never Reached 80% (out of 100) |
|---|---:|---:|---:|
| Solo | 22.60 | [21.40, 23.75] | 37 |
| Shared | 19.45 | [17.80, 21.05] | 19 |
| Shuffled | 21.65 | [20.45, 22.80] | 29 |
| Weights-Only | 17.80 | [16.20, 19.65] | 21 |
| Buffer-Only | 21.85 | [20.35, 23.25] | 36 |

### Paired Wilcoxon Signed-Rank Tests (Seed-Level Means)
- **Shared vs Solo**: W=8.0, z=1.943, p=0.0520
- **Shared vs Shuffled**: W=6.0, z=1.897, p=0.0578
- **Shuffled vs Solo**: W=8.5, z=1.262, p=0.2070

### Secondary Measures (Mean [95% CI])
| Condition | Success Rate | Finish Time | Crashes/Ep | Path Efficiency | Dead-End Entries | Loops/Ep |
|---|---:|---:|---:|---:|---:|---:|
| Solo | 0.998 [0.996, 0.999] | 132.1 | 47.42 | 0.582 | 2.31 | 33.46 |
| Shared | 0.991 [0.988, 0.994] | 119.0 | 41.30 | 0.591 | 2.24 | 33.65 |
| Shuffled | 0.967 [0.960, 0.974] | 145.9 | 63.38 | 0.570 | 2.66 | 45.52 |
| Weights-Only | 0.992 [0.987, 0.996] | 113.3 | 38.74 | 0.598 | 2.23 | 31.23 |
| Buffer-Only | 0.996 [0.995, 0.998] | 133.3 | 49.11 | 0.590 | 2.26 | 33.32 |

### Zero-Shot Generalization Gap (Training vs Unseen, No Extra Practice)
| Condition | Train Success | Unseen Success | Gap |
|---|---:|---:|---:|
| Solo | 0.000 | 0.100 | -0.100 |
| Shared | 0.000 | 0.000 | 0.000 |
| Shuffled | 0.000 | 0.000 | 0.000 |
| Weights-Only | 0.000 | 0.050 | -0.050 |
| Buffer-Only | 0.000 | 0.000 | 0.000 |

## Elimination Race Demo (6 -> 3 -> 2 -> 1)
- **Winner**: Car-2
- **Winner Extra Training Success Rate** (15 episodes): 1.000
- **Final KB Version**: v4
