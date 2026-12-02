# How often margin-first relaxation fell back to equal relaxation (Table B2)

**Table B2.** How often margin-first relaxation fell back to equal relaxation.

<!-- BEGIN table B2 -->
| Data (margin-first arm) | Runs | Solves with no feasible command | Fell back to equal relaxation | Share of those solves | Runs with at least one fallback |
|:---|---:|---:|---:|---:|---:|
| Simulation, first simulation study (8 cells, 1000 seeds each) | 8000 | 2,934,522 | 21 | 7.2e-06 | 7 |
| Simulation, robot-count study (all cells) | 800 | 1,384,841 | 13 | 9.4e-06 | 4 |
| ROS 2, single-outage and scenario experiments (all cells) | 180 | 85,563 | 0 | 0 | 0 |

<!-- src: experiments/paper_tables.py::table_b7_fallback_counts; inputs: results/e6/main_runs.csv, results/e9/l0_runs.csv, results/e8/l2_runs.csv -->
<!-- END table B2 -->
