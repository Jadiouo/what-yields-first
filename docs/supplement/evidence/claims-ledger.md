# S5. Claims ledger: every result with its evidence code

This file lists the results of the paper that carry an evidence code (Section 2.7 of the paper). The codes say how a
result was checked:

- **T** is a pre-specified test: its criterion was written before the data existed, on new random starts, with
  correction for multiple comparisons.
- **C** is a pre-specified criterion, descriptive, with no test.
- **R** is a replicated result: seen first without a criterion, then again in new runs.
- **O** is seen once.
- **H** is post hoc: formed or tuned after seeing related data.

When two kinds of evidence apply (for example a post hoc analysis of results seen once), both codes are given, as in
`H,O`. In the manuscript a code at the end of a sentence covers that sentence, and a code at the end of a paragraph
covers every result reported in that paragraph; the *Result* column therefore shows the sentence that carries the
code, and the other results of the same paragraph are covered by it. The code says how a result was checked, not
whether its answer was already known when the hypothesis was formed; that is recorded separately in Table 4 of the
paper. There is one row per code in the manuscript (40 rows).

The *Section* column gives the section number in the submitted manuscript; the *Result* column is the text of the
manuscript with the LaTeX markup removed and cross-references resolved to the numbers of the submitted version. The
*Source* column lists the files of this repository that hold the numbers behind the result, where the manuscript
names them; sources that are internal notes not distributed with this repository are not listed. The run-level data
are in `results/`; the studies are listed in `docs/supplement/evidence/studies.md` and the pre-specified tests in
`docs/supplement/evidence/prespecified-tests.md`.

| Section | Result | Code | Source |
|:---|:---|:---|:---|
| 3.1 | Under the age-aware margin almost none did for warehouse robots, and under a fifth for drones (Fig. 2). | R | `results/e6/main_runs.csv`, `results/e5/s2_runs.csv` |
| 3.2 | With ten robots, warehouse robots came into contact in about two of three runs under the age-aware margin, against about three in a hundred under the baseline filter. | R | `results/e6/main_runs.csv` |
| 3.2 | The same happened in new runs: in 100 paired runs the share too close rose from 6 to 61 percent for warehouse robots. | R | — |
| 3.2 | Contact was about as frequent as before (6.2 percent under the age-aware margin, 8.2 under the baseline filter), so for ten drones the failure shows only on the 83% threshold. | H | `results/e6/main_runs.csv` |
| 4.1 | The distance reserved around the silent robot exceeded the safety distance by a median of 2.1 m (range 1.0 to 3.5 m), and, seen from the pushed robot, the silent robot and the hit robot lay a median of 163 degrees apart (over 53 collision segments). | H,O | — |
| 4.2 | A robot pushed out of a very large circle toward the other side will show a large amplification, a wide angle and infeasibility whatever the cause, so we read these numbers as description. | H | — |
| 4.2 | Under both remedies the pushed robot was just as often infeasible at the same event (in a median of 64 and 68 percent of the ticks of the push episode, the stretch of ticks in which, under equal relaxation, the pushed robot's command cut into its original safety distance to the hit robot; against 65 percent under equal relaxation and none under the baseline filter), yet none of 100 runs came into contact. | H | — |
| 4.3 | It is an explanation that is consistent with the data: the tests whose criteria were written in advance confirmed it only in part (Sections 5 and 6), and Section 7.4 states a sharper form of it, formed later and untested. | H | — |
| 4.4 | We ran the same variants earlier by recomputing the controller on the message schedule recorded in the first ROS 2 experiment (30 runs each). | O | — |
| 4.4 | We therefore read the table as a statement about which variants fail, and not as repeated point estimates. | H | — |
| 5.2 | Under the age-aware margin, runs with contact grew from 4 of 30 at 0.5 s to 22 of 30 at 0.6 s and 23 of 30 at 0.8 s (Fig. 4). | T | — |
| 5.3 | With the added distance capped at 0.9 m and nothing else changed, no run had contact at 0.8 s. | T | `results/e8/l2_runs.csv`, `results/e7_mechanism/redteam/cl_runs.csv` |
| 5.3 | With the cap loosened to 1.2 m, 18 of 30 did. | C | `results/e8/l2_runs.csv`, `results/e7_mechanism/redteam/cl_runs.csv` |
| 5.4 | For warehouse robots gathering, margin-first relaxation and stop took contact from about two of three runs to none in 1000 simulated runs each. | T | `results/e6/main_runs.csv` |
| 5.4 | On ROS 2 margin-first relaxation produced no contact in any of its sets of 30 runs, in two experiments, and stop produced none in the one experiment that included it; 0 of 30 rules out only rates above about one in nine. | C | — |
| 5.4 | In the passing scenarios neither remedy did worse than the age-aware margin when the six settings are pooled (one percentage point tolerance). | T | — |
| 5.5 | In the formation the shares were 2 and 42 percent. | T | — |
| 5.5 | Both remedies brought these shares back to the level of the baseline filter. | C | — |
| 5.5 | That does not make five robots safe: with 100 pairs the test reaches 80 percent power only for a paired difference of about 0.14 (assuming that 2 percent of pairs go the other way; Supplementary Material S7), and the number of robots changes both outage exposure and crowding, so the two cannot be separated. | T | — |
| 5.6 | On ROS 2, warehouse robots gathering came into contact in 20 of 30 runs under the age-aware margin and in none under the baseline filter, and a repeat from the same starting conditions gave the same count. | C | — |
| 5.6 | With outages switched off, none of the four methods produced contact in 30 runs from the same starting conditions. | C | — |
| 5.7 | The test supports the implication in two of the five settings, supports it in part in two, and does not support it in one (Fig. 5; Supplementary Material S8). | T | — |
| 5.7 | A first step below ten points was not to be judged. | C | `results/e11b/analysis.md`, `results/e11b/runs.csv`, `results/e11/runs.csv` |
| 5.7 | Starting the curve at the split form, every setting still meets the monotonicity criterion written in advance; the largest rise as the relative weight falls is one percentage point (numbers in the Supplementary Material S8). | C | `results/e11b/analysis.md`, `results/e11b/runs.csv`, `results/e11/runs.csv` |
| 5.7 | This reading does not change the results under the rule written in advance ("both" for the formation, an effect of the relative weight for twenty robots gathering). | H | `results/e11b/analysis.md`, `results/e11b/runs.csv`, `results/e11/runs.csv` |
| 6 | Established. The failure itself: with an age-aware margin and equal relaxation, gathering warehouse robots come into contact far more often than with the baseline filter, in simulation and on ROS 2, and letting the added distance give way first removes it, and so did a tight cap in ten-robot warehouse gathering. | R,T | — |
| 6 | Partial. The explanation of the failure: the dose-response test, which varies only the second factor, supports it in two of five settings, both with warehouse robots (in the formation about half of the first step is an effect of the form of the QP), and in part in two drone settings, and the remedy that gives way first does not restore drones' task progress. | T,C | — |
| 6 | Open. Whether the share of the demanded violation that the original distance bears (Section 7.4) accounts for the relative-weight results; why ROS 2 drone teams spread out; and whether the failure appears with physical robots, on a real network or in crowded geometries other than gathering. | H | — |
| 6.2 | For ten drones contact was not more frequent (6.2 percent under the age-aware margin against 8.2 under the baseline filter), and the failure shows only on an 83% threshold that we fixed after seeing the data. | H | — |
| 6.2 | With twenty drones contact does rise, from 14 to 96 percent. | T | — |
| 6.2 | Pooling three simulated sets of ten drones (the first simulation study, the robot-count study and the mechanism check; 1200 runs per method), contact occurred in 7.8 percent of runs under the baseline filter and 7.0 percent under the age-aware margin. | H | `results/e6/main_runs.csv`, `results/e9/l0_runs.csv`, `results/e10/runs.csv` |
| 6.3 | Most of the loss relative to the baseline filter comes from the age-aware margin itself. | R | — |
| 6.3 | Margin-first relaxation does not add to the loss but repairs it only in part, and it failed the progress threshold we had set in advance, driven by drone gathering. | C | — |
| 6.3 | With ten drones, 95 percent reach the gathering point under margin-first relaxation but keep moving instead of settling: under both the age-aware margin and margin-first relaxation they are nearly still 7 percent of the time, against 89 percent under the baseline filter. | H | `results/e9/l0_runs.csv` |
| 6.4 | On ROS 2, drone teams under the age-aware margin or margin-first relaxation ended more spread out than they began in 22 to 25 of 30 runs, against 5 to 8 of 30 in simulation, and under stop in none. | O | `results/e8/l2_runs.csv` |
| 6.4 | Of the other 91, both settings agreed on 52 (57 percent); contact occurred only on ROS 2 in 28 pairs and only in simulation in 11. | O | `results/e8/l2_runs.csv` |
| 7.1 | Our results say that either measure can remove the failure here, that leaving both open does not, and that a bound has to be tight: a cap of 1.2 m on the added distance still left contact in 18 of 30 ROS 2 runs. | C | — |
| 7.3 | Both removed contact for warehouse robots in our tests, the cap in ten-robot gathering only. | T | — |
| 7.3 | Giving the added part a lower relative weight instead of a strict order is weaker: a relative weight of one hundredth matched margin-first relaxation for warehouse robots in our settings but not for drones. | T | — |
| 7.4 | The dose-response results suggest, after the fact, a sharper statement than a product of two separate factors. | H | `docs/supplement/weight-dose-response.md`, `results/e11/runs.csv`, `experiments/nested_share_check.py` |
