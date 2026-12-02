# An observation without outages: infeasible solves (Appendix F, Tables F1, F2)

### F. An observation without outages

With the injected outages switched off, the age-aware margin was still infeasible in about 11 percent of its solves (438 of 3999 per run on average), yet no run had contact; the baseline had no infeasible solve at all (Table F1). The count of infeasible solves therefore does not separate runs that end in contact from runs that do not: the repeat with outages on has a similar share (10.6 percent) and 20 of 30 runs with contact. Whether the infeasible solves without outages are mainly caused by the enlarged distances is unconfirmed (inference). The same holds across methods: in the single-outage experiment at 0.8 s, the uncapped age-aware margin, the margin capped at 0.9 m and margin-first relaxation had unsolvable shares of 9.4, 9.5 and 9.5 percent of solves, with contact in 23, 0 and 0 of 30 runs (Table F2; post hoc, descriptive). So infeasibility is the normal state of this crowd under the enlarged margins; what the methods change is how large a violation the enlarged constraint demands and which constraints give way (post hoc, Section 4.1).

**Table F1.** Infeasible solves and contact, age-aware margin and baseline, warehouse gathering on ROS 2.

<!-- BEGIN table F1 -->
| Batch | Runs | Solves with no feasible command, mean per run | Share | Runs with contact |
|:---|---:|---:|---:|---:|
| age-aware, outages on (repeat) | 30 | 423 of 3999 | 10.6% | 20 |
| age-aware, outages on (first batch) | 30 | 397 of 4000 | 9.9% | 20 |
| age-aware, outages off | 30 | 438 of 3999 | 10.9% | 0 |
| baseline, outages off | 30 | 0 of 3999 | 0.0% | 0 |

<!-- src: experiments/paper_tables.py::table_f1_infeasible; inputs: results/e7/l2_runs.csv, results/e7b/on/l2_runs.csv, results/e7b/off/l2_runs.csv -->
<!-- END table F1 -->

**Table F2.** Unsolvable solves and contact in the single-outage experiment, ROS 2 and simulation twin.

<!-- BEGIN table F2 -->
| Outage length D (s) | Arm | ROS 2: runs with contact | ROS 2: share of solves with no feasible command | Simulation: runs with contact | Simulation: share of solves with no feasible command |
|:---|:---|:---|---:|:---|---:|
| 0.5 | baseline | 0 of 30 | 0.0% | 0 of 30 | 0.0% |
| 0.5 | age-aware | 4 of 30 | 10.3% | 2 of 30 | 10.1% |
| 0.5 | age-aware, cap 0.9 m | 0 of 30 | 10.2% | 0 of 30 | 9.6% |
| 0.5 | age-aware, cap 1.2 m | 0 of 30 | 9.9% | 0 of 30 | 9.7% |
| 0.5 | margin-first | 0 of 30 | 10.1% | 0 of 30 | 9.8% |
| 0.6 | baseline | 0 of 30 | 0.0% | 0 of 30 | 0.0% |
| 0.6 | age-aware | 22 of 30 | 9.7% | 19 of 30 | 10.0% |
| 0.6 | age-aware, cap 0.9 m | 0 of 30 | 10.0% | 0 of 30 | 9.6% |
| 0.6 | age-aware, cap 1.2 m | 9 of 30 | 9.9% | 3 of 30 | 9.6% |
| 0.6 | margin-first | 0 of 30 | 9.8% | 0 of 30 | 9.7% |
| 0.8 | baseline | 0 of 30 | 0.0% | 0 of 30 | 0.0% |
| 0.8 | age-aware | 23 of 30 | 9.4% | 24 of 30 | 10.2% |
| 0.8 | age-aware, cap 0.9 m | 0 of 30 | 9.5% | 0 of 30 | 9.3% |
| 0.8 | age-aware, cap 1.2 m | 18 of 30 | 9.8% | 12 of 30 | 9.5% |
| 0.8 | margin-first | 0 of 30 | 9.5% | 0 of 30 | 9.9% |

Warehouse gathering, one robot cut off once from t = 8.0 s, 30 runs on the same seeds (post hoc, descriptive; no test). At D = 0.8 s the uncapped age-aware margin, the margin capped at 0.9 m and margin-first relaxation have almost the same share of unsolvable solves while their contact counts differ (23, 0, 0 on ROS 2).

<!-- src: experiments/paper_tables.py::table_f2_partd_infeasible; inputs: results/e8/l2_runs.csv, results/e8/l0_runs.csv -->
<!-- END table F2 -->
