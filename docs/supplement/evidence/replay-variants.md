# Closed-loop replay variants on the first ROS 2 batch (B.4, Table B9)

**B.4 Variants of the relaxation and of the margin, replayed on the first ROS 2 batch.** To see whether the failure belongs to the slack weight, the units of the constraints or the two-term rule rather than to the structure, we recomputed the controller in closed loop on the message schedule recorded in the age-aware arm of the first ROS 2 batch (warehouse gathering, ten robots, outages on, 30 starting conditions). The recomputation reproduces that arm (20 of 30 runs with contact). It keeps the recorded message arrivals fixed, so it is neither a new ROS 2 run nor the simulator's channel model. Table B9 gives the result; it is post hoc, seen once, and a printed summary of the replay with its per-run table is all that remains, because the ROS 2 logs behind it are lost. Making the slack cheaper or normalising the constraints to distance-rate units does not remove the contacts; giving the added part a hundredth of the weight of the original distance, or margin-first relaxation, removes them; one age term, or a second term without the repeated elapsed time, still leaves a third of the runs with contact; caps up to 0.9 m remove them and caps of 1.2 m and above do not.

**Table B9.** Closed-loop replay variants (30 runs each).

<!-- BEGIN table B9 -->
| Variant (warehouse gathering, ten robots, outages on, closed-loop replay) | Runs with contact | Closest approach, minimum / median (m) | Solves with no feasible command, mean per run |
|:---|---:|---:|---:|
| age-aware margin as run: equal relaxation, slack weight 10^4, two age terms | 20 of 30 | 0.793 / 1.018 | 397 |
| slack weight 1 instead of 10^4 (everything else as run) | 24 of 30 | 0.675 / 0.937 | 775 |
| constraints normalised to distance-rate units before the slack is added | 16 of 30 | 0.876 / 1.067 | 400 |
| the added part gets one hundredth of the slack weight of the original distance; no hard constraints | 0 of 30 | 1.301 / 1.335 | 394 |
| margin-first relaxation (original distance hard, slack on the added part only) | 0 of 30 | 1.305 / 1.344 | 376 |
| one age term only: the age of the message in use | 11 of 30 | 0.548 / 1.131 | 497 |
| second age term is only what the neighbour reported; the time since a stale message is not added again | 10 of 30 | 0.798 / 1.186 | 342 |
| both age terms equal to the age of the message in use; nothing reported is used | 19 of 30 | 0.823 / 1.050 | 585 |
| added distance capped at 0.3 m | 0 of 30 | 1.298 / 1.332 | 315 |
| added distance capped at 0.6 m | 0 of 30 | 1.179 / 1.265 | 329 |
| added distance capped at 0.9 m | 0 of 30 | 1.081 / 1.176 | 358 |
| added distance capped at 1.2 m | 14 of 30 | 0.891 / 1.093 | 374 |
| added distance capped at 1.5 m | 19 of 30 | 0.568 / 0.997 | 380 |

Post hoc and seen once: 30 runs per variant (the starting conditions of the first ROS 2 batch, seeds 95000 to 95029), no test. The controller was recomputed in closed loop on the message schedule recorded in the age-aware arm of that batch: tick times and which message each robot used are the recorded ones, while positions, reports and commands are recomputed, so a changed command cannot change when a message arrives. The first row reproduces the 20 of 30 contacts of the ROS 2 batch with a maximum command difference of 4.6e-15. This is neither a new ROS 2 run nor the simulator's channel model. The values are the printed summary of that replay (results/e7_mechanism/redteam/go.log) and its per-run table; the ROS 2 logs behind it are lost, so the replay cannot be rerun. Contact is body contact (1.08 m). The variants were chosen after the failure had been seen; the caps are controls, not recommendations.

<!-- src: experiments/paper_tables.py::table_b9_closed_loop; inputs: results/e7_mechanism/redteam/cl_runs.csv, results/e7_mechanism/redteam/go.log (printed summary), experiments/redteam_e7/rt_cl.py -->
<!-- END table B9 -->
