# All cells: ROS 2 and agreement with simulation (E.3, Tables E6 to E9)

**E.3 ROS 2.** Table E6 gives the gathering batches on which Section 3.2 rests (outages on and off), Table E7 every cell of the single-outage experiment and the scenario check together with their simulation twins, Table E8 the progress of drones, and Table E9 the run-by-run agreement between ROS 2 and simulation. In Table E9 the 231 of 270 pairs include two passing rows that agree trivially; the gathering rows, which the text quotes, give 171 of 210 pairs, of which 119 have no contact on either side and 52 contact on both; among the 91 pairs with contact on at least one side, 52 agree (57 percent), and ROS 2 alone touched in 28. In the first ROS 2 batch alone, ROS 2 and simulation agreed on contact in 26 of the 30 age-aware runs (4 swapped). Drone body contact on ROS 2 is 4 of 30 runs under the age-aware margin against 1 of 30 under the baseline (Table E8), too few to judge.

**Table E6.** Warehouse gathering on ROS 2, outages on and off.

<!-- BEGIN table E6 -->
| Batch (warehouse gathering, ROS 2, 30 seeds) | Arm | Runs | Touched | Closest approach, minimum (m) | median (m) | Solves with no feasible command |
|:---|:---|---:|---:|---:|---:|---:|
| First ROS 2 batch, outages on | baseline | 30 | 0 | 1.257 | 1.300 | 0.0% |
| First ROS 2 batch, outages on | age-aware | 30 | 20 | 0.793 | 1.018 | 9.9% |
| First ROS 2 batch, outages on | margin-first | 30 | 0 | 1.306 | 1.344 | 9.5% |
| First ROS 2 batch, outages on | stop | 30 | 0 | 1.362 | 1.375 | 9.6% |
| Repeat, outages on | age-aware | 30 | 20 | 0.789 | 1.022 | 10.6% |
| Control, outages off | baseline | 30 | 0 | 1.280 | 1.300 | 0.0% |
| Control, outages off | age-aware | 30 | 0 | 1.362 | 1.371 | 10.9% |
| Control, outages off | margin-first | 30 | 0 | 1.365 | 1.373 | 11.3% |
| Control, outages off | stop | 30 | 0 | 1.365 | 1.374 | 12.6% |

The body contact distance is 1.08 m; the safety distance is 1.3 m. Wilson 95% upper bound for 0 of 30: 11.4%.

<!-- src: experiments/paper_tables.py::table_e9_ros2_outage; inputs: results/e7/l2_runs.csv, results/e7b/on/l2_runs.csv, results/e7b/off/l2_runs.csv -->
<!-- END table E6 -->

**Table E7.** Every ROS 2 cell with its simulation twin (30 runs on the same seeds).

<!-- BEGIN table E7 -->
Counts out of 30 runs on the same seeds. D is the length of the single outage; "-" marks the scenario check, which uses the random outage model.

| Scenario | Outage length D (s) | Arm | ROS 2: touched (too close) | Simulation: touched (too close) | Median closest approach / d_s, ROS 2 / sim. | Median P, ROS 2 / sim. |
|:---|:---|:---|:---|:---|:---|---:|
| warehouse, gathering | 0.5 | baseline | 0 (0) | 0 (0) | 1.000 / 1.000 | 0.728 / 0.728 |
| warehouse, gathering | 0.5 | age-aware | 4 (4) | 2 (2) | 0.855 / 0.866 | 0.711 / 0.712 |
| warehouse, gathering | 0.5 | age-aware, cap 0.9 m | 0 (0) | 0 (0) | 0.927 / 0.945 | 0.713 / 0.714 |
| warehouse, gathering | 0.5 | age-aware, cap 1.2 m | 0 (0) | 0 (0) | 0.881 / 0.900 | 0.712 / 0.713 |
| warehouse, gathering | 0.5 | margin-first | 0 (0) | 0 (0) | 1.037 / 1.039 | 0.713 / 0.713 |
| warehouse, gathering | 0.6 | baseline | 0 (0) | 0 (0) | 1.000 / 1.000 | 0.728 / 0.728 |
| warehouse, gathering | 0.6 | age-aware | 22 (21) | 19 (19) | 0.803 / 0.809 | 0.698 / 0.699 |
| warehouse, gathering | 0.6 | age-aware, cap 0.9 m | 0 (0) | 0 (0) | 0.912 / 0.933 | 0.713 / 0.714 |
| warehouse, gathering | 0.6 | age-aware, cap 1.2 m | 9 (9) | 3 (3) | 0.847 / 0.870 | 0.707 / 0.711 |
| warehouse, gathering | 0.6 | margin-first | 0 (0) | 0 (0) | 1.037 / 1.039 | 0.716 / 0.714 |
| warehouse, gathering | 0.8 | baseline | 0 (0) | 0 (0) | 1.000 / 1.000 | 0.728 / 0.728 |
| warehouse, gathering | 0.8 | age-aware | 23 (23) | 24 (24) | 0.761 / 0.767 | 0.696 / 0.681 |
| warehouse, gathering | 0.8 | age-aware, cap 0.9 m | 0 (0) | 0 (0) | 0.896 / 0.917 | 0.713 / 0.714 |
| warehouse, gathering | 0.8 | age-aware, cap 1.2 m | 18 (18) | 12 (12) | 0.809 / 0.838 | 0.704 / 0.704 |
| warehouse, gathering | 0.8 | margin-first | 0 (0) | 0 (0) | 1.036 / 1.039 | 0.716 / 0.712 |
| warehouse, swap | - | baseline | 11 (11) | 11 (11) | 0.908 / 0.904 | 0.738 / 0.740 |
| warehouse, swap | - | age-aware | 1 (1) | 1 (1) | 1.045 / 1.046 | 0.751 / 0.748 |
| warehouse, swap | - | margin-first | 0 (0) | 0 (0) | 1.045 / 1.047 | 0.751 / 0.748 |
| warehouse, swap | - | stop | 0 (0) | 0 (0) | 1.045 / 1.046 | 0.740 / 0.739 |
| warehouse, crossing | - | baseline | 4 (4) | 5 (5) | 0.972 / 0.953 | 0.409 / 0.410 |
| warehouse, crossing | - | age-aware | 0 (0) | 0 (0) | 1.036 / 1.036 | 0.405 / 0.406 |
| warehouse, crossing | - | margin-first | 0 (0) | 0 (0) | 1.035 / 1.036 | 0.406 / 0.406 |
| warehouse, crossing | - | stop | 0 (0) | 0 (0) | 1.035 / 1.036 | 0.406 / 0.406 |
| drone, gathering | - | baseline | 1 (3) | 1 (1) | 0.983 / 0.970 | 0.725 / 0.726 |
| drone, gathering | - | age-aware | 4 (29) | 3 (30) | 0.629 / 0.659 | -0.468 / 0.616 |
| drone, gathering | - | margin-first | 0 (0) | 0 (0) | 1.022 / 1.038 | -0.416 / 0.596 |
| drone, gathering | - | stop | 0 (0) | 0 (0) | 1.178 / 1.200 | 0.678 / 0.666 |

<!-- src: experiments/paper_tables.py::table_e5_ros2_cells; inputs: results/e8/judgement.json (cell_table) -->
<!-- END table E7 -->

**Table E8.** Drone progress on ROS 2 and in simulation.

<!-- BEGIN table E8 -->
Ten drones gathering, 30 runs per arm on the same seeds.

| Setting | Arm | Runs | Ended more spread out than they began (P < 0) | Median P | Touched | Too close |
|:---|:---|---:|---:|---:|---:|---:|
| ROS 2 | baseline | 30 | 0 | 0.725 | 1 | 3 |
| ROS 2 | age-aware | 30 | 25 | -0.468 | 4 | 29 |
| ROS 2 | margin-first | 30 | 22 | -0.416 | 0 | 0 |
| ROS 2 | stop | 30 | 0 | 0.678 | 0 | 0 |
| simulation | baseline | 30 | 0 | 0.726 | 1 | 1 |
| simulation | age-aware | 30 | 5 | 0.616 | 3 | 30 |
| simulation | margin-first | 30 | 8 | 0.596 | 0 | 0 |
| simulation | stop | 30 | 0 | 0.666 | 0 | 0 |

<!-- src: experiments/paper_tables.py::table_e7_drone_spread; inputs: results/e8/l2_runs.csv, results/e8/l0_runs.csv -->
<!-- END table E8 -->

**Table E9.** Agreement on touching, ROS 2 against simulation, run by run.

<!-- BEGIN table E9 -->
| Scenario | D (s) | Arm | Same outcome on touching | Touched on both sides | Touched on neither side | Only ROS 2 touched | Only simulation touched |
|:---|:---|:---|:---|---:|---:|---:|---:|
| warehouse, gathering | 0.5 | age-aware | 28 / 30 | 2 | 26 | 2 | 0 |
| warehouse, gathering | 0.5 | age-aware, cap 1.2 m | 30 / 30 | 0 | 30 | 0 | 0 |
| warehouse, gathering | 0.6 | age-aware | 21 / 30 | 16 | 5 | 6 | 3 |
| warehouse, gathering | 0.6 | age-aware, cap 1.2 m | 24 / 30 | 3 | 21 | 6 | 0 |
| warehouse, gathering | 0.8 | age-aware | 25 / 30 | 21 | 4 | 2 | 3 |
| warehouse, gathering | 0.8 | age-aware, cap 1.2 m | 20 / 30 | 10 | 10 | 8 | 2 |
| warehouse, crossing | - | age-aware | 30 / 30 | 0 | 30 | 0 | 0 |
| warehouse, swap | - | age-aware | 30 / 30 | 1 | 29 | 0 | 0 |
| drone, gathering | - | age-aware | 23 / 30 | 0 | 23 | 4 | 3 |
| **gathering rows only** |  |  | **171 / 210** | 52 | 119 | 28 | 11 |
| **all rows** |  |  | **231 / 270** |  |  | 28 | 11 |

The text quotes the gathering rows: 210 pairs, of which 119 have no contact on either side; among the 91 pairs with contact on at least one side, 52 agree (57%), ROS 2 alone touched in 28 and simulation alone in 11. The two passing rows agree on 60 of 60 pairs because almost nobody touches; they are shown for completeness. Only the age-aware margin and the cap at 1.2 m enter the count, because the other arms have no contact in either setting. Runs are paired on part, cell, arm, seed, D, cap and fallback.

<!-- src: experiments/paper_tables.py::table_e6_agreement; inputs: results/e8/l2_runs.csv, results/e8/l0_runs.csv, results/e8/judgement.json (l2_vs_l0_agreement, cross-checked) -->
<!-- END table E9 -->
