# Variant results and controls (Tables B6, B7, B8)

> Caveat: the uniform-enlargement controls of Tables B6 and B7 have known flaws and carry no weight in the main argument. The matched uniform enlargement stalled six in ten gathering runs (a run that stalls cannot collide) and its calibration failed for drones; in the late-circle control, the robot whose circle was large from the start never entered the crowd (median 0 neighbours at t = 8 s against 3). The paper therefore says only that it could not separate the size of the added distance from its suddenness.

**Table B6.** Results of the variants for ten robots gathering in simulation (100 paired seeds). The last column is a one-sided exact McNemar test of "too close" against the baseline, unadjusted; it is descriptive.

<!-- BEGIN table B6 -->
Ten robots gathering, simulation, 100 paired seeds per arm.

| Size | Arm | Too close | Touched | Completed (P >= 0.5) | p vs baseline (one-sided McNemar, unadjusted) |
|:---|:---|---:|---:|---:|---:|
| warehouse | baseline | 6% | 6% | 97% | - |
| warehouse | age-aware | 61% | 61% | 96% | 1.6e-14 |
| warehouse | uniform +0.25 d_s | 3% | 3% | 96% | 1.000 |
| warehouse | uniform +0.5 d_s | 2% | 2% | 96% | 1.000 |
| warehouse | uniform +1 d_s | 0% | 0% | 17% | 1.000 |
| warehouse | one robot, whole run, +0.7 d_s | 6% | 6% | 96% | 0.750 |
| warehouse | one robot, whole run, +1 d_s | 4% | 4% | 96% | 0.938 |
| warehouse | one robot, whole run, +1.5 d_s | 5% | 5% | 94% | 0.812 |
| warehouse | one robot, whole run, +2.5 d_s | 3% | 3% | 80% | 0.938 |
| warehouse | one robot, late, +0.7 d_s | 19% | 20% | 97% | 1.2e-04 |
| warehouse | one robot, late, +1 d_s | 88% | 88% | 97% | 2.1e-25 |
| warehouse | one robot, late, +1.5 d_s | 91% | 93% | 97% | 2.6e-26 |
| warehouse | one robot, late, +2.5 d_s | 83% | 83% | 97% | 6.6e-24 |
| warehouse | age-aware, cap 0.69 d_s | 3% | 3% | 99% | 0.938 |
| warehouse | age-aware, cap 0.92 d_s | 16% | 16% | 99% | 0.011 |
| warehouse | margin-first | 0% | 0% | 100% | 1.000 |
| warehouse | stop | 0% | 0% | 100% | 1.000 |
| drone | baseline | 15% | 9% | 95% | - |
| drone | age-aware | 98% | 12% | 62% | 1.0e-25 |
| drone | uniform +0.25 d_s | 12% | 4% | 98% | 0.969 |
| drone | uniform +0.5 d_s | 7% | 3% | 92% | 0.999 |
| drone | uniform +1 d_s | 2% | 0% | 22% | 1.000 |
| drone | one robot, whole run, +0.7 d_s | 14% | 9% | 94% | 0.875 |
| drone | one robot, whole run, +1 d_s | 14% | 9% | 94% | 0.875 |
| drone | one robot, whole run, +1.5 d_s | 15% | 10% | 92% | 0.750 |
| drone | one robot, whole run, +2.5 d_s | 17% | 7% | 75% | 0.344 |
| drone | one robot, late, +0.7 d_s | 83% | 10% | 95% | 3.4e-21 |
| drone | one robot, late, +1 d_s | 94% | 16% | 95% | 1.7e-24 |
| drone | one robot, late, +1.5 d_s | 93% | 18% | 95% | 3.3e-24 |
| drone | one robot, late, +2.5 d_s | 96% | 26% | 94% | 4.1e-25 |
| drone | age-aware, cap 0.69 d_s | 5% | 2% | 99% | 1.000 |
| drone | age-aware, cap 0.92 d_s | 5% | 0% | 100% | 0.999 |
| drone | margin-first | 2% | 1% | 69% | 1.000 |
| drone | stop | 0% | 0% | 100% | 1.000 |

<!-- src: experiments/paper_tables.py::table_b5_variant_results; inputs: results/e9/l0_runs.csv (10-robot gathering, 100 paired seeds per arm) -->
<!-- END table B6 -->

**Table B7.** Matched uniform enlargement in the discovery study (all eight cells, 1500 runs per arm).

<!-- BEGIN table B7 -->
| Cell | Arm | Runs | Touched | Too close | Reached the gathering target | Completed (P >= 0.5) | Mean P |
|:---|:---|---:|---:|---:|---:|---:|---:|
| warehouse, gathering | baseline | 1500 | 4.4% | 4.3% | 95.5% | 97.1% | 0.709 |
| warehouse, gathering | age-aware | 1500 | 67.7% | 67.5% | 88.3% | 98.2% | 0.670 |
| warehouse, gathering | matched uniform enlargement | 1500 | 1.2% | 1.2% | 39.9% | 98.7% | 0.649 |
| warehouse, crossing | baseline | 1500 | 24.1% | 24.1% | 0.0% | 0.0% | 0.385 |
| warehouse, crossing | age-aware | 1500 | 0.0% | 0.0% | 0.0% | 0.0% | 0.402 |
| warehouse, crossing | matched uniform enlargement | 1500 | 8.9% | 8.7% | 0.0% | 0.0% | 0.398 |
| warehouse, swap | baseline | 1500 | 40.3% | 39.9% | 0.0% | 81.5% | 0.664 |
| warehouse, swap | age-aware | 1500 | 2.7% | 2.7% | 0.0% | 97.8% | 0.737 |
| warehouse, swap | matched uniform enlargement | 1500 | 13.6% | 13.6% | 0.0% | 93.7% | 0.716 |
| warehouse, corridors | baseline | 1500 | 20.1% | 20.0% | 0.0% | 0.0% | 0.370 |
| warehouse, corridors | age-aware | 1500 | 0.3% | 0.3% | 0.0% | 0.0% | 0.386 |
| warehouse, corridors | matched uniform enlargement | 1500 | 5.5% | 5.5% | 0.0% | 0.0% | 0.382 |
| drone, gathering | baseline | 1500 | 10.1% | 16.9% | 92.6% | 96.8% | 0.707 |
| drone, gathering | age-aware | 1500 | 6.6% | 98.5% | 90.9% | 58.6% | 0.323 |
| drone, gathering | matched uniform enlargement | 1500 | 5.3% | 10.1% | 0.1% | 92.0% | 0.578 |
| drone, crossing | baseline | 1500 | 20.2% | 42.0% | 0.0% | 89.1% | 0.684 |
| drone, crossing | age-aware | 1500 | 1.4% | 19.4% | 0.0% | 99.1% | 0.666 |
| drone, crossing | matched uniform enlargement | 1500 | 14.4% | 25.4% | 0.0% | 90.6% | 0.671 |
| drone, swap | baseline | 1500 | 13.4% | 26.3% | 0.0% | 91.5% | 0.899 |
| drone, swap | age-aware | 1500 | 1.3% | 19.7% | 0.0% | 98.9% | 0.925 |
| drone, swap | matched uniform enlargement | 1500 | 10.3% | 19.9% | 0.0% | 92.7% | 0.911 |
| drone, corridors | baseline | 1500 | 15.5% | 37.6% | 0.0% | 85.9% | 0.651 |
| drone, corridors | age-aware | 1500 | 1.0% | 14.9% | 0.0% | 98.9% | 0.644 |
| drone, corridors | matched uniform enlargement | 1500 | 11.7% | 17.9% | 0.0% | 89.6% | 0.651 |

Simulation, ten robots, seeds 80000-81499. "Reached the gathering target" means that at some time before the first body contact the largest distance between two robots was at most 4 safety distances; in the passing cells it means all robots within the goal tolerance, which no run meets in these short scenarios. "Completed" is the final-state criterion of Section 6.3 (at least half of the initial spread or goal distance removed, counted to the first body contact). The two differ: the age-aware drones reach the gathering target in 90.9% of runs but only 58.6% complete. The numbers of Section 6.3 come from a different study (Table E3b, 100 paired seeds per cell) with the same completion criterion. In the short crossing and corridors scenarios P rarely reaches 0.5, so that column says little there. In the passing cells the matched uniform enlargement touches more often than the age-aware margin for warehouse robots (crossing 8.9% vs 0.0%, swap 13.6% vs 2.7%, corridors 5.5% vs 0.3%).

<!-- src: experiments/paper_tables.py::table_b6_dm5; inputs: results/e5/s2_runs.csv (seeds 80000-81499) -->
<!-- END table B7 -->

**Table B8.** Choice of the formation spacing.

<!-- BEGIN table B8 -->
| Spacing kappa (x d_s) | Target spacing, warehouse / drone (m) | Baseline filter: share of runs crowded at the end (warehouse / drone) | Baseline filter: share too close | Runs per size |
|---:|---:|---:|---:|---:|
| 0.8 | 1.04 / 0.24 | 1.00 / 1.00 | 0.00 / 0.10 | 30 |

Selection rule, fixed before any other run and applied to the baseline filter only: take the first kappa in [0.8, 0.9, 1.0] for which, for both sizes, the share of runs crowded at the end (at least N/2 pairs within 1.2 d_s) is at least 0.8 and the share too close is at most 0.35. The first candidate qualified.

<!-- src: experiments/paper_tables.py::table_b8_formation; inputs: docs/e9-frozen.json -->
<!-- END table B8 -->
