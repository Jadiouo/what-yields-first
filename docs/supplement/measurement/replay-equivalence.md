# Simulation replay of measured ROS 2 communication, outages off (A.2, Table A2)

**A.2 Simulation without outages.** With outages switched off, we checked whether the communication measured on ROS 2 reproduces ROS 2's safety outcome when replayed in simulation. Replaying each run's measured phases and per-link delay distributions (replay 1), or additionally the time order of each link's delays and losses (replay 2), gave a mean penetration of the safety distance equivalent to ROS 2 in all 13 cells under both pre-set equivalence bounds. Replaying only the measured age distribution (replay 0) was not enough: two cells fell outside the bound and several others were inconclusive (Table A2). This is a check of the replay method on ROS 2 data, with ten robots, the baseline filter and no injected outages; it is not a test of the simulator's own channel model, and with outages we have only the run-by-run agreement of Table E9.

**Table A2.** Replay of measured ROS 2 communication in simulation against ROS 2, penetration of the safety distance, 13 cells of 40 runs.

<!-- BEGIN table A2 -->
| Cell | Scenario | Mean penetration of the safety distance, ROS 2 (mm) | Replay 0: ratio (90% CI) verdict | Replay 1 | Replay 2 |
|:---|:---|---:|:---|:---|:---|
| 1 | corridors | 22.09 | 0.66 (0.62, 0.70) NOT/NOT | 1.03 (0.99, 1.07) equ/equ | 1.01 (0.96, 1.05) equ/equ |
| 2 | corridors | 11.49 | 0.61 (0.57, 0.66) NOT/NOT | 1.00 (0.95, 1.05) equ/equ | 0.98 (0.94, 1.03) equ/equ |
| 3 | corridors | 53.70 | 1.36 (0.92, 1.97) inc/inc | 1.00 (0.99, 1.01) equ/equ | 1.00 (1.00, 1.00) equ/equ |
| 4 | crossing | 9.31 | 0.93 (0.75, 1.11) inc/inc | 1.01 (1.00, 1.03) equ/equ | 1.00 (1.00, 1.01) equ/equ |
| 5 | crossing | 12.61 | 0.98 (0.85, 1.12) equ/equ | 1.00 (0.98, 1.02) equ/equ | 1.00 (1.00, 1.00) equ/equ |
| 6 | crossing | 11.17 | 0.95 (0.88, 1.04) equ/equ | 1.01 (0.98, 1.03) equ/equ | 1.02 (1.00, 1.04) equ/equ |
| 7 | gathering | 11.11 | 0.88 (0.82, 0.95) equ/inc | 1.01 (0.97, 1.05) equ/equ | 1.02 (1.01, 1.04) equ/equ |
| 8 | gathering | 5.75 | 0.75 (0.65, 0.86) inc/inc | 1.01 (0.97, 1.07) equ/equ | 1.04 (1.00, 1.10) equ/equ |
| 9 | gathering | 10.61 | 1.30 (1.19, 1.42) inc/inc | 1.01 (0.99, 1.03) equ/equ | 1.02 (1.00, 1.06) equ/equ |
| 10 | single through | 15.98 | 0.76 (0.71, 0.81) inc/NOT | 0.98 (0.95, 1.01) equ/equ | 0.98 (0.95, 1.01) equ/equ |
| 11 | swap | 11.05 | 0.87 (0.81, 0.94) equ/inc | 0.98 (0.93, 1.02) equ/equ | 1.00 (0.96, 1.04) equ/equ |
| 12 | swap | 13.00 | 0.97 (0.90, 1.06) equ/equ | 0.99 (0.97, 1.01) equ/equ | 1.00 (0.98, 1.01) equ/equ |
| 13 | swap | 11.48 | 0.87 (0.71, 1.04) inc/inc | 0.98 (0.96, 1.00) equ/equ | 1.00 (1.00, 1.00) equ/equ |

Ratio = mean penetration in ROS 2 divided by mean penetration in the replay, paired by seed (10 robots, baseline filter, no injected outages, 40 ROS 2 runs per cell, 520 in total). Replay 0 draws message ages independently from the run's measured age distribution; replay 1 adds the run's measured control phases and per-link delay distributions; replay 2 additionally replays each link's measured delays and losses in time order. Verdicts for the two equivalence bounds, [0.80, 1.25] and [0.83, 1.21]: equ = the whole interval lies inside the bound, NOT = entirely outside, inc = otherwise. Replay 1 and replay 2 are equivalent in all 13 cells under both bounds; replay 0 is not (cells 1 and 2 are outside the main bound and several others are inconclusive), so matching the age distribution alone is not enough. Five cells (3, 4, 5, 8, 13) have run-to-run variation in ROS 2 wider than the bound; their verdicts are descriptive. This is a replay of measured communication, not a comparison of the simulator's own channel model with ROS 2.

<!-- END table A2 -->
