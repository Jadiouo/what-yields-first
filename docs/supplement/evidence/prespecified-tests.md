# Pre-specified tests and checks (Tables C2a to C2d)

**Table C2a.** Set 1: six pre-specified tests of the first simulation study.

<!-- BEGIN table C2a -->
| Test | Comparison (contact = body contact; 1000 runs per arm and cell) | Difference in contact rate (points) | Bootstrap SE | One-sided 95% upper bound | Raw p | Holm threshold | Outcome |
|:---|:---|---:|---:|---:|---:|---:|:---|
| 1a | margin-first relaxation vs age-aware margin, gathering (2 cells) | -36.45 | 0.84 | -35.07 | <1e-5 | 0.008 | no-difference hypothesis rejected |
| 1b | stop vs age-aware margin, gathering (2 cells) | -36.50 | 0.84 | -35.12 | <1e-5 | 0.010 | no-difference hypothesis rejected |
| 2a | margin-first relaxation not worse than age-aware margin, passing (6 cells, tolerance +1 point) | -0.60 | 0.10 | -0.44 | <1e-5 | 0.013 | non-inferiority shown |
| 2b | stop not worse than age-aware margin, passing (6 cells, tolerance +1 point) | -0.83 | 0.13 | -0.63 | <1e-5 | 0.017 | non-inferiority shown |
| 3a | margin-first relaxation vs baseline, all 8 cells | -18.46 | 0.42 | -17.78 | <1e-5 | 0.025 | no-difference hypothesis rejected (progress guard failed) |
| 3b | stop vs baseline, all 8 cells | -18.65 | 0.42 | -17.97 | <1e-5 | 0.050 | no-difference hypothesis rejected |

Studentised bootstrap with B = 100,000 resamples (fixed seed); "<1e-5" means no resample was more extreme. Holm step-down over the six tests, alpha = 0.05; the threshold in the table is the one each test faced in ascending order of p. Progress guard (outside the family; seeds on which neither arm touched, eight cells equally weighted, one-sided 95% lower bound, required to stay above -5 points): margin-first relaxation -6.46 (bound -6.76, fail); stop -3.11 (bound -3.17, pass).

<!-- src: experiments/paper_tables.py::table_c2a_set1; inputs: results/e6/e6_analysis.json -->
<!-- END table C2a -->

**Table C2b.** Set 2: four pre-specified tests of the single-outage ROS 2 experiment.

<!-- BEGIN table C2b -->
| Test | Comparison (30 runs on the same seeds) | Runs with contact (first / second) | b / c | Raw p (exact one-sided McNemar) | Holm-adjusted p | Outcome |
|:---|:---|---:|---:|---:|---:|:---|
| 1 | age-aware margin vs baseline at D = 0.8 s | 23 / 0 | 23 / 0 | 1.2e-07 | 4.8e-07 | rejected |
| 2 | age-aware margin vs margin capped at 0.9 m, D = 0.8 s | 23 / 0 | 23 / 0 | 1.2e-07 | 4.8e-07 | rejected |
| 3 | age-aware margin vs margin-first relaxation, D = 0.8 s | 23 / 0 | 23 / 0 | 1.2e-07 | 4.8e-07 | rejected |
| 4 | age-aware margin at D = 0.8 s vs D = 0.5 s | 23 / 4 | 19 / 0 | 1.9e-06 | 1.9e-06 | rejected |

b = seeds with contact only under the first condition, c = only under the second. Tests 1 to 3 rest on the same 23 contact seeds against three arms with no contact, so they are one contrast, not three pieces of evidence. Descriptive checks written beforehand: (a) contacts do not decrease with D (4, 22, 23 at D = 0.5, 0.6, 0.8 s) and the median closest approach does not increase: yes; (b) at D = 0.8 s, cap 0.9 <= cap 1.2 <= uncapped (0 <= 18 <= 23): yes; (c) baseline and margin-first at most 3 of 30 at every D: yes.

<!-- src: experiments/paper_tables.py::table_c2b_set2; inputs: results/e8/judgement.json -->
<!-- END table C2b -->

**Table C2c.** Set 3: six pre-specified tests of the robot-count and formation study, and two checks outside the set.

<!-- BEGIN table C2c -->
| Cell (100 paired seeds) | Baseline too close | Age-aware too close | Difference | b / c | Raw p | Holm-adjusted p (6 tests) | Label |
|:---|---:|---:|---:|---:|---:|---:|:---|
| warehouse, gathering, 5 robots | 4% | 2% | -0.02 | 2 / 4 | 0.891 | 0.891 | absent |
| warehouse, gathering, 20 robots | 14% | 97% | +0.83 | 83 / 0 | 1.0e-25 | 5.2e-25 | appears |
| drone, gathering, 5 robots | 9% | 11% | +0.02 | 10 / 8 | 0.407 | 0.815 | absent |
| drone, gathering, 20 robots | 33% | 100% | +0.67 | 67 / 0 | 6.8e-21 | 2.7e-20 | appears |
| warehouse, tight formation, 10 robots | 2% | 42% | +0.40 | 41 / 1 | 9.8e-12 | 2.9e-11 | appears |
| drone, tight formation, 10 robots | 7% | 100% | +0.93 | 93 / 0 | 1.0e-28 | 6.1e-28 | appears |
| warehouse, gathering, 10 robots (check, outside the set) | 6% | 61% | +0.55 | 58 / 3 | 1.6e-14 | - | reproduced |
| drone, gathering, 10 robots (check, outside the set) | 15% | 98% | +0.83 | 83 / 0 | 1.0e-25 | - | reproduced |

b = seeds on which only the age-aware margin was too close, c = only the baseline. Label rule fixed in advance: `appears` = Holm-rejected and difference at least 0.30; `weaker` = rejected but below 0.30; `absent` = not rejected; `reproduced` = ten-robot check with unadjusted one-sided p at most 0.05 and difference at least 0.30. A cell is informative if the baseline was crowded at the end in at least 80% of its runs and too close in at most 50%; 8 of 8 cells passed this guard.

<!-- src: experiments/paper_tables.py::table_c2c_set3; inputs: results/e9/judgement.json -->
<!-- END table C2c -->

**Table C2d.** The registered comparison of the discovery study that the text mentions.

<!-- BEGIN table C2d -->
| Registered item | Comparison | Difference | One-sided 95% upper bound | Post-hoc matching check, lower bound | Outcome |
|:---|:---|---:|---:|---:|:---|
| 6 | age-aware margin vs matched uniform enlargement: difference in contact rate, 8 cells | +0.01267 | +0.0178 | -0.0286 (tolerance -0.02) | undecided: matching check failed |

The discovery study, in which the failure was first seen, carried a registered family of eight comparisons (Holm step-down, alpha = 0.05): 6 passed, 1 was undecidable (item 6 above) and 1 did not pass. It is not counted among the three confirmatory sets of the paper, because the remedies were chosen after it. Only item 6 is mentioned in the text. Item 6 was undecidable because the matching check (is the uniform enlargement as conservative as the age-aware margin?) failed for drone gathering, where the calibration of the uniform enlargement itself failed (12 search steps, final difference -0.2483, enlargement 0.149 m). In that cell the mean progress loss relative to an ideal channel is 0.400 for the age-aware margin and 0.145 for the uniform enlargement (Table B7 for the other outcomes).

<!-- END table C2d -->
