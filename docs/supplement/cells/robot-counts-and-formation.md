# All cells: robot counts and the tight formation (E.1, Tables E1, E2, E3, E3b)

### E. All cells

**E.1 Robot counts and the tight formation.** Table E1 gives, for every cell of the robot-count and formation study, the shares too close and touched under the baseline filter and the age-aware margin, the paired difference with its interval, the test result and the label, with the check cells at ten robots in the same table. "Absent" means no difference above the detection floor, not safety: with 100 pairs the power of the test depends on the discordant shares as in Table E2, and differences below about 0.14 would probably have been missed (80 percent power needs a paired difference of about 0.14, assuming that 2 percent of pairs go the other way; Table E2 gives 0.78 at 0.13 and 0.95 at 0.18). The baseline's own share of runs too close rises with robot count (drone 9, 15 and 33 percent for 5, 10 and 20 robots; warehouse 4, 6 and 14), so crowding alone raises the baseline, and the age-aware margin was compared with a baseline that was already crowded at twenty drones. Table E3 gives both thresholds and the progress completion for all four methods in every cell, and Table E3b the drone progress in more detail, with reach, settling and the runs without body contact.

**Table E1.** Closeness by cell, both thresholds.

<!-- BEGIN table E1 -->
| Cell (100 paired seeds) | Too close: baseline | age-aware | Difference [95% CI] | b / c | p (Holm for family cells, raw for checks) | Label | Touched: baseline | age-aware | Difference | Label |
|:---|---:|---:|---:|---:|---:|:---|---:|---:|---:|:---|
| warehouse, gathering, 5 robots | 4% | 2% | -0.02 [-0.07, +0.03] | 2 / 4 | 0.891 | absent | 4% | 2% | -0.02 | absent |
| warehouse, gathering, 10 robots (check) | 6% | 61% | +0.55 [+0.44, +0.66] | 58 / 3 | 1.6e-14 | reproduced | 6% | 61% | +0.55 | reproduced |
| warehouse, gathering, 20 robots | 14% | 97% | +0.83 [+0.76, +0.90] | 83 / 0 | 5.2e-25 | appears | 14% | 97% | +0.83 | appears |
| warehouse, tight formation, 10 robots | 2% | 42% | +0.40 [+0.30, +0.50] | 41 / 1 | 2.9e-11 | appears | 2% | 42% | +0.40 | appears |
| drone, gathering, 5 robots | 9% | 11% | +0.02 [-0.06, +0.10] | 10 / 8 | 0.815 | absent | 7% | 0% | -0.07 | absent |
| drone, gathering, 10 robots (check) | 15% | 98% | +0.83 [+0.76, +0.90] | 83 / 0 | 1.0e-25 | reproduced | 9% | 12% | +0.03 | not reproduced |
| drone, gathering, 20 robots | 33% | 100% | +0.67 [+0.58, +0.76] | 67 / 0 | 2.7e-20 | appears | 14% | 96% | +0.82 | appears |
| drone, tight formation, 10 robots | 7% | 100% | +0.93 [+0.88, +0.98] | 93 / 0 | 6.1e-28 | appears | 2% | 10% | +0.08 | weaker |

Baseline rates rise with robot count: warehouse 4%, 6%, 14%; drone 9%, 15%, 33% (5, 10, 20 robots). The number of robots changes both the share of time in which some robot is in an outage (1 - 0.98^N: 10%, 18%, 33%) and the crowding, so the two cannot be separated. For warehouse robots the two thresholds nearly coincide (0.83 of the safety distance is 1.079 m, the body contact distance is 1.08 m; the shares differ by at most two points, and by 0.2 points in the 1000-run simulations of Table E4). The second set of columns repeats the tests with body contact as the threshold (descriptive; Holm within its own set). The ten-robot rows are checks outside the six-test set. For every `absent` cell the detection floor in Table E2 applies: with 100 pairs a power of 0.8 needs a paired difference of about 0.14 (Table E2 gives 0.78 at 0.13).

<!-- src: experiments/paper_tables.py::table_e1_confirm; inputs: results/e9/judgement.json -->
<!-- END table E1 -->

**Table E2.** Power of the paired test with 100 pairs.

<!-- BEGIN table E2 -->
| Share of seeds on which only the age-aware margin is too close | Share on which only the baseline is too close | Difference | Power at the strictest Holm threshold (0.05 / 6) |
|---:|---:|---:|---:|
| 0.05 | 0.02 | 0.03 | 0.04 |
| 0.10 | 0.02 | 0.08 | 0.38 |
| 0.15 | 0.02 | 0.13 | 0.78 |
| 0.20 | 0.02 | 0.18 | 0.95 |
| 0.30 | 0.02 | 0.28 | 1.00 |

Exact multinomial power of the one-sided McNemar test with 100 pairs; the shares of discordant pairs are assumed, not data. The planning figures written before the study used 0.05/8 and are slightly lower.

<!-- src: experiments/paper_tables.py::table_e2_power; inputs: (no data; exact computation, scipy.stats) -->
<!-- END table E2 -->

**Table E3.** Remedies and progress by cell (shares of runs).

<!-- BEGIN table E3 -->
Each entry: share too close / share touched / share completed (P >= 0.5) / share completed among the runs without body contact (their number is in Table E3b); 100 runs per entry.

| Cell | Baseline | Age-aware | Margin-first | Stop |
|:---|:---|:---|:---|:---|
| warehouse, gathering, 5 robots | 4% / 4% / 97% / 100% | 2% / 2% / 100% / 100% | 0% / 0% / 100% / 100% | 0% / 0% / 100% / 100% |
| warehouse, gathering, 10 robots | 6% / 6% / 97% / 100% | 61% / 61% / 96% / 100% | 0% / 0% / 100% / 100% | 0% / 0% / 100% / 100% |
| warehouse, gathering, 20 robots | 14% / 14% / 90% / 100% | 97% / 97% / 95% / 100% | 0% / 0% / 100% / 100% | 0% / 0% / 100% / 100% |
| warehouse, tight formation, 10 robots | 2% / 2% / 99% / 100% | 42% / 42% / 100% / 100% | 0% / 0% / 100% / 100% | 0% / 0% / 100% / 100% |
| drone, gathering, 5 robots | 9% / 7% / 99% / 100% | 11% / 0% / 79% / 79% | 0% / 0% / 79% / 79% | 0% / 0% / 99% / 99% |
| drone, gathering, 10 robots | 15% / 9% / 95% / 100% | 98% / 12% / 62% / 69% | 2% / 1% / 69% / 70% | 0% / 0% / 100% / 100% |
| drone, gathering, 20 robots | 33% / 14% / 90% / 100% | 100% / 96% / 3% / 0% | 9% / 4% / 48% / 50% | 0% / 0% / 100% / 100% |
| drone, tight formation, 10 robots | 7% / 2% / 100% / 100% | 100% / 10% / 41% / 43% | 5% / 3% / 44% / 45% | 0% / 0% / 97% / 97% |

<!-- src: experiments/paper_tables.py::table_e3_cells; inputs: results/e9/judgement.json (cell_table), results/e9/l0_runs.csv (body_contact, P) -->
<!-- END table E3 -->

**Table E3b.** Drone progress in more detail (post hoc, descriptive).

<!-- BEGIN table E3b -->
| Cell (100 runs per arm) | Arm | Completed (P >= 0.5) | Completed among runs without body contact | Reached the gathering point | Ended farther apart than 4 safety distances | Robot-steps nearly still |
|:---|:---|---:|---:|---:|---:|---:|
| drone, gathering, 5 robots | baseline | 99% | 100% of 93 | 99% | 0% | 90% |
| drone, gathering, 5 robots | age-aware | 79% | 79% of 100 | 99% | 18% | 10% |
| drone, gathering, 5 robots | margin-first | 79% | 79% of 100 | 99% | 19% | 10% |
| drone, gathering, 5 robots | stop | 99% | 99% of 100 | 100% | 0% | 22% |
| drone, gathering, 10 robots | baseline | 95% | 100% of 91 | 94% | 0% | 89% |
| drone, gathering, 10 robots | age-aware | 62% | 69% of 88 | 94% | 85% | 7% |
| drone, gathering, 10 robots | margin-first | 69% | 70% of 99 | 95% | 87% | 7% |
| drone, gathering, 10 robots | stop | 100% | 100% of 100 | 95% | 59% | 45% |
| drone, gathering, 20 robots | baseline | 90% | 100% of 86 | 0% | 100% | 84% |
| drone, gathering, 20 robots | age-aware | 3% | 0% of 4 | 0% | 100% | 5% |
| drone, gathering, 20 robots | margin-first | 48% | 50% of 96 | 0% | 100% | 6% |
| drone, gathering, 20 robots | stop | 100% | 100% of 100 | 0% | 100% | 61% |
| drone, tight formation, 10 robots | baseline | 100% | 100% of 98 | - | - | 90% |
| drone, tight formation, 10 robots | age-aware | 41% | 43% of 90 | - | - | 7% |
| drone, tight formation, 10 robots | margin-first | 44% | 45% of 97 | - | - | 8% |
| drone, tight formation, 10 robots | stop | 97% | 97% of 100 | - | - | 42% |

Simulation, drones, 100 paired seeds per cell (post hoc, descriptive). Progress is counted up to the first body contact, so a run with contact is penalised; the fourth column leaves those runs out. "Reached the gathering point": at some time before the first body contact the largest distance between two robots was at most 4 safety distances. With twenty drones the measure is 0% for every arm, including the baseline (median final spread 4.9 safety distances), so it carries no information there; it is not shown for the formation. Stopped robots also end beyond 4 safety distances in 59% of the ten-drone runs, but they stay where they stop and complete in every run. "Nearly still": share of robot-steps in which a robot moved slower than 5% of its top speed.

<!-- src: experiments/paper_tables.py::table_e3b_drone_progress; inputs: results/e9/l0_runs.csv (columns P, body_contact, reach, max_dist_end_over_dsafe, stall_frac) -->
<!-- END table E3b -->
