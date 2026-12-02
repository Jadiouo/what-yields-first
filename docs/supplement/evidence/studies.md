# The data sets (Table C3; with the seed ranges and plan-file commits)

**Table C3.** The data sets.

<!-- BEGIN table C3 -->
| Study | Runs | Seeds | Standing | Written plan (commit in the project's version history) | Used in |
|:---|:---|:---|:---|:---|:---|
| Age measurement | ROS 2, 13 cells x 5 runs | phase seeds 1 to 5 | descriptive | - | Appendix A |
| Discovery study (gathering and passing part) | 84,000 runs (8 cells x 7 arms x 1500 seeds) | 80000 to 81499 | carried a registered family of 8 (Table C2d) | 5514bf4 (2026-10-23): analysis parameters of the registered family, tag e5-analysis-frozen | Sec. 3.1 |
| First simulation study | 56,000 runs (8 cells x 7 arms x 1000 seeds) | 93000 to 93999 | confirmatory set 1 (Table C2a) | 3d6845e (2026-10-24): registration and harness, tag e6-frozen | Sec. 3.1, 4.3, 4.4 |
| First ROS 2 batch (outages on) | 120 runs (4 arms x 30) | 95000 to 95029 | criteria before data; descriptive | b092a7b (2026-10-25): plan file docs/e7-plan.md, first commit | Sec. 3.2, 4.3 |
| Outages-off control and repeat (ROS 2) | 120 + 30 runs | 95000 to 95029 | criteria before data; descriptive | 97a8936 (2026-11-04): plan file docs/e7b-plan.md, first commit | Sec. 3.2 |
| Single-outage and scenario experiments (ROS 2, with a simulation twin on the same seeds) | 810 runs in each setting (27 cells x 30) | 99000 to 99029 | confirmatory set 2 (Table C2b) for the single-outage part | c2facfe (2026-11-04): plan file docs/e8-plan.md, first commit | Sec. 3.2, 4.2, 4.3, 4.4 |
| Robot-count and formation study (simulation) | 5,800 runs (100 seeds x 58 arm-cell combinations) | 100000 to 100099 | confirmatory set 3 (Table C2c) | c87e445 (2026-11-19): plan, tag e9-frozen (docs/e9-plan.md) | Sec. 3.1, 4.2, 4.3, 4.4 |

For each confirmatory set the decision rules, thresholds, arms and seed ranges were written before the data of that set existed, and the seeds had not been used before. The commits are those of the plan documents in the project's version history; they let a reader check the plan files if the history is released, and they are not an independent time stamp. Every result row of the robot-count study records the hash of its plan file, and it equals the hash of docs/e9-plan.md at the tag e9-frozen (checked when this table is generated); the spacing of the tight formation was fixed afterwards in a pilot on the baseline alone (Table B8). Different studies use disjoint seed ranges, with two deliberate exceptions: the outages-off control reuses the seeds of the first ROS 2 batch, and each ROS 2 experiment is paired seed for seed with its simulation twin. The first simulation study and the single-outage experiment were designed after the failure had been seen in the discovery study; the robot-count study after both. The discovery study also contained a part on nominal message ages (13 cells, no outages) and a sensitivity part, neither used here.

<!-- src: experiments/paper_tables.py::table_c3_datasets; inputs: results/e5/s2_runs.csv, results/e6/main_runs.csv, results/e7/l2_runs.csv, results/e7b/*/l2_runs.csv, results/e8/l2_runs.csv, results/e9/l0_runs.csv, git tags e5-analysis-frozen, e6-frozen, e9-frozen; git log --diff-filter=A for docs/e7-plan.md, e7b-plan.md, e8-plan.md -->
<!-- END table C3 -->
