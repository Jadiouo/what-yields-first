# Dose-response test on the relaxation weight of the added distance

Supplement to Section 5.7. Design, criteria and predictions were fixed before any run (plan: `docs/e11-plan.md`, tag `e11-frozen`). 100 new paired seeds per cell (102000–102099), seven methods per seed, 3500 runs. Analysis: `experiments/e11_analyze.py`; full output `results/e11/analysis.{md,json}`.

Weight w is the slack weight of the added (age-made) part of the distance relative to the original part. w = 1 is equal relaxation; margin-first relaxation makes the original part a hard constraint.

## Primary ruler (warehouse robots: body contact; drones: closest approach below 83% of the safety distance)

Proportion of 100 runs.

| Cell | Baseline filter | w = 1 | 0.3 | 0.1 | 0.03 | 0.01 | Margin-first | Trend p (exact, Holm over 5) | 0.01 at margin-first level | Shape | Label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Warehouse, 20 gathering | 0.08 | 0.99 | 0.73 | 0.27 | 0.04 | 0.00 | 0.00 | 5e-90 | yes | gradual (largest step 0.3→0.1, 46%) | supports |
| Warehouse, 10 formation | 0.03 | 0.53 | 0.11 | 0.01 | 0.00 | 0.00 | 0.00 | 1e-40 | yes | threshold (largest step 1→0.3, 79%)* | supports |
| Drone, 10 gathering | 0.15 | 1.00 | 0.96 | 0.86 | 0.69 | 0.37 | 0.00 | 3e-38 | no | threshold (largest step 0.03→0.01, 51%) | partial |
| Drone, 20 gathering | 0.31 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.16 | 0.20 | no | no effect (total drop 0.01) | does not support |
| Drone, 10 formation | 0.09 | 0.99 | 0.98 | 0.90 | 0.64 | 0.36 | 0.06 | 1e-43 | no | gradual (largest step 0.03→0.01, 44%) | partial |

\* The step from w = 1 to 0.3 also changes the QP form (one slack row per constraint becomes two), so a drop concentrated there cannot be read as an effect of the weight alone.

In no cell did the rate rise between adjacent weights (largest change 0.00). Overall label under the pre-specified rules: two cells support, two support in part, one does not support (the prediction made in advance was that all five would support). The pre-specified consequence: the statement that the relative weight of the added part governs the failure becomes an observation, restricted to the four cells with a monotone trend (all but drone, 20 gathering); only the two warehouse cells reached the margin-first level at w = 0.01; "less weight, less failure" is used only for the cells whose shape is gradual (warehouse, 20 gathering; drone, 10 formation). The 83% threshold for drones was fixed after seeing earlier data.

Progress note: no supporting cell paid for it in task progress; for drones progress stayed far below the baseline filter at every weight (table below).

## Start of the curve: split form at weight 1 (pre-specified, docs/e11b-plan.md, tag e11b-frozen)

The step from w = 1 to 0.3 changes both the weight and the QP form. A further arm writes the QP in the split form (original and added part as separate constraints, each with its own slack) with equal weights, on the same 100 paired seeds (500 runs; `results/e11b/analysis.md`). f = share of the first-step drop already produced by the form alone.

| Cell | w = 1, original form | w = 1, split form | w = 0.3 | First-step drop | f | Reading (pre-specified) |
|---|---|---|---|---|---|---|
| Warehouse, 20 gathering | 0.99 | 0.98 | 0.73 | 0.26 | 0.04 | weight effect |
| Warehouse, 10 formation | 0.53 | 0.31 | 0.11 | 0.42 | 0.52 | both |
| Drone, 10 gathering | 1.00 | 0.99 | 0.96 | 0.04 | – | not read (drop < 0.10) |
| Drone, 20 gathering | 1.00 | 1.00 | 1.00 | 0.00 | – | not read |
| Drone, 10 formation | 0.99 | 0.97 | 0.98 | 0.01 | – | not read |

Starting the curve at the split form, no cell rises by more than 0.01 (largest: drone 10 formation, 0.97 → 0.98); warehouse 20 gathering stays gradual and warehouse 10 formation stays threshold-shaped (0.31 → 0.11, 65% of the total drop), but that step now changes the weight only.

## Secondary ruler (descriptive, unadjusted)

| Cell | Ruler | Baseline | w = 1 | 0.3 | 0.1 | 0.03 | 0.01 | Margin-first | Label |
|---|---|---|---|---|---|---|---|---|---|
| Drone, 10 gathering | body contact | 0.05 | 0.10 | 0.04 | 0.02 | 0.01 | 0.01 | 0.00 | undecidable |
| Drone, 20 gathering | body contact | 0.18 | 0.94 | 0.87 | 0.70 | 0.30 | 0.12 | 0.05 | partial |
| Drone, 10 formation | body contact | 0.02 | 0.14 | 0.10 | 0.05 | 0.04 | 0.04 | 0.05 | undecidable |

For warehouse robots the 83% ruler gives the same proportions as body contact (within 0.01).

## Post hoc (not pre-specified): median closest approach, drones

Median over 100 runs of the closest approach divided by the safety distance.

| Cell | Baseline | w = 1 | 0.3 | 0.1 | 0.03 | 0.01 | Margin-first |
|---|---|---|---|---|---|---|---|
| Drone, 10 gathering | 0.95 | 0.66 | 0.68 | 0.75 | 0.79 | 0.87 | 1.03 |
| Drone, 20 gathering | 0.88 | 0.30 | 0.37 | 0.42 | 0.51 | 0.63 | 0.91 |
| Drone, 10 formation | 0.99 | 0.62 | 0.67 | 0.73 | 0.80 | 0.86 | 1.06 |

## Task progress (share of runs with P ≥ 0.5, descriptive)

| Cell | Baseline | w = 1 | 0.3 | 0.1 | 0.03 | 0.01 | Margin-first |
|---|---|---|---|---|---|---|---|
| Warehouse, 20 gathering | 0.94 | 0.89 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 |
| Warehouse, 10 formation | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| Drone, 10 gathering | 0.98 | 0.55 | 0.64 | 0.57 | 0.65 | 0.64 | 0.66 |
| Drone, 20 gathering | 0.92 | 0.03 | 0.05 | 0.09 | 0.17 | 0.28 | 0.41 |
| Drone, 10 formation | 1.00 | 0.28 | 0.29 | 0.31 | 0.37 | 0.34 | 0.37 |

Margin-first relaxation fell back to relaxing all rows (its own constraints jointly infeasible) in 0 to 6 percent of runs per cell.
