# Final graze policy selection

- Generated: 2026-12-23 22:19:10
- Selection: 13 **training** families x seeds [200, 201, 202] (never the holdout). `best_surv`=0.769, eligible within 2.00 pp: ['rl2_best'].
- Chosen: **rl2_best** (train-select survival 76.9%, graze TP 158.7/ep). Holdout (spiral, scythe) is only reported, never used for selection.

| candidate | train-select survival | train-select mean frames | train-select graze TP/ep | train-select graze events/ep | holdout survival | holdout graze TP/ep | holdout graze events/ep |
|---|---|---|---|---|---|---|---|
| bc | 69.2% (27/39) | 454.9 | 151.5 | 18.3 | 70.0% (14/20) | 61.4 | 9.0 |
| dagger | 69.2% (27/39) | 465.9 | 154.3 | 19.1 | 75.0% (15/20) | 59.6 | 8.2 |
| rl1_best | 74.4% (29/39) | 468.1 | 153.4 | 19.5 | 75.0% (15/20) | 70.6 | 9.9 |
| rl1_last | 69.2% (27/39) | 450.7 | 153.7 | 19.0 | 75.0% (15/20) | 52.6 | 7.0 |
| rl2_best **(chosen)** | 76.9% (30/39) | 484.8 | 158.7 | 20.3 | 80.0% (16/20) | 69.4 | 9.5 |
| rl2_last | 69.2% (27/39) | 467.6 | 159.5 | 19.7 | 80.0% (16/20) | 73.4 | 10.3 |
| old_policy | 61.5% (24/39) | 424.3 | 154.6 | 18.3 | 80.0% (16/20) | 42.1 | 7.5 |

## Per training family (train-select, [200, 201, 202])

| pattern | bc | dagger | rl1_best | rl1_last | rl2_best | rl2_last | old_policy |
|---|---|---|---|---|---|---|---|
| horizontal_wall | 100% / tp 39.6 | 100% / tp 42.5 | 100% / tp 37.9 | 100% / tp 45.2 | 100% / tp 55.2 | 100% / tp 42.8 | 100% / tp 52.2 |
| corner_spread | 100% / tp 30.4 | 100% / tp 33.3 | 100% / tp 22.4 | 100% / tp 35.1 | 100% / tp 31.2 | 100% / tp 25.5 | 100% / tp 27.6 |
| ring_burst | 100% / tp 916.7 | 100% / tp 916.7 | 100% / tp 916.7 | 100% / tp 916.7 | 100% / tp 916.7 | 100% / tp 916.7 | 100% / tp 916.7 |
| checker_sweep | 100% / tp 701.6 | 100% / tp 704.4 | 100% / tp 690.6 | 100% / tp 705.2 | 100% / tp 676.2 | 100% / tp 692.3 | 100% / tp 706.5 |
| homing | 100% / tp 0.0 | 100% / tp 0.0 | 100% / tp 0.0 | 67% / tp 0.0 | 100% / tp 0.0 | 100% / tp 0.0 | 100% / tp 0.0 |
| vertical_columns | 100% / tp 44.8 | 100% / tp 48.6 | 100% / tp 47.7 | 100% / tp 39.2 | 100% / tp 69.0 | 100% / tp 72.5 | 100% / tp 58.5 |
| bouncers | 67% / tp 16.1 | 67% / tp 13.3 | 67% / tp 12.4 | 67% / tp 9.4 | 100% / tp 32.2 | 67% / tp 16.7 | 67% / tp 20.3 |
| mixed | 100% / tp 63.8 | 100% / tp 58.1 | 100% / tp 62.8 | 100% / tp 57.3 | 100% / tp 59.7 | 100% / tp 63.1 | 67% / tp 50.8 |
| rabbick | 0% / tp 10.8 | 0% / tp 26.4 | 0% / tp 25.9 | 0% / tp 25.0 | 0% / tp 33.2 | 0% / tp 49.2 | 0% / tp 22.0 |
| clubs | 0% / tp 3.5 | 0% / tp 3.4 | 0% / tp 3.5 | 0% / tp 3.5 | 0% / tp 4.0 | 0% / tp 3.5 | 0% / tp 6.6 |
| bloxer | 100% / tp 82.4 | 100% / tp 82.8 | 100% / tp 83.8 | 100% / tp 92.5 | 100% / tp 92.4 | 100% / tp 112.1 | 67% / tp 114.2 |
| susie | 0% / tp 23.9 | 0% / tp 21.8 | 0% / tp 13.4 | 0% / tp 10.6 | 0% / tp 15.5 | 0% / tp 23.9 | 0% / tp 17.3 |
| hathy | 33% / tp 36.7 | 33% / tp 54.0 | 100% / tp 77.8 | 67% / tp 58.1 | 100% / tp 78.1 | 33% / tp 54.8 | 0% / tp 16.6 |

