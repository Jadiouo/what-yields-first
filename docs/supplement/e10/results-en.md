# E10 results: redoing the step-by-step mechanism analysis in simulation, compared with the original ROS 2 log analysis (2026-12-01)

Plan: `docs/e10-plan.md` (criteria and bands in Section 5, what may not be said in Section 9, disclosure in Section 11).
Data: `results/e10/runs.csv`, `results/e10/trace/*.npz` (not under version control); verdict and numbers: `results/e10/analysis.md`, `results/e10/analysis.json` (`experiments/e10_analyze.py`); mechanism figure: `fig_e10_mechanism.png` (`experiments/e10_figure.py`). Seeds 101000–101099, 100 per arm.
Everything is simulation (L0). There is no real ROS 2 data; the numbers of the original ROS 2 logs are taken as they stand from the text of the original ROS 2 log analysis (not distributed) and the paper; the logs themselves are lost and cannot be recomputed.
The numbers in this document are all taken from `analysis.md` / `analysis.json`, rounded once and not recomputed. Exception: the L2 collision fractions (e.g. 20/30) are the counts from the original log analysis and Table B9 converted to decimals, only to place them next to E10.

## Conclusions first (plain language)

1. **Verdict: `consistent` (consistent with L2, regression check), validity `ok`, mechanism items informative.** On 100 new seeds, 67 M5 runs collide (0.670) and the two remedies (margin-first relaxation, stop) have 0 each; the step-by-step descriptive numbers (amplification of the silent robot's row, included angle, infeasibility of the pushed robot) all fall inside the bands written in advance; the categories of the 13 variants match expectation exactly, with no mismatched variant.
2. **What kind of check this is:** the same code, the same scenario, new seeds, observed directly in simulation and compared with the earlier analysis replaying the ROS 2 logs. **It is not an independent replication**, not a new test of predictions, and not a preregistered prediction confirmed (plan Section 9). C1 and 6 variants already have results from the same simulation in E6 and E9; there is no retained evidence that the bands of C2–C5 and C7 were set before the try-out data were seen.
3. **Only a few items are discriminating:** C1 (M5's failure appears, M5A and M5C have no collisions), C4b (in the same event, the remedies are just as often infeasible but do not collide), C6 (variant categories). C2, C3 and C4a are near-definitional (the pushed robot leaves the large circle and heads to the other side, so a large amplification, a large angle and infeasibility follow arithmetically), and passing them counts only as description.
4. **The largest difference from L2 is in the variants' collision rates, not in the mechanism description.** The categories all agree, but the L2 proportions for `norm` (L2 16/30, E10 0.380) and `cap12` (L2 14/30, E10 0.340) fall outside E10's 95% interval; `oneA` (L2 11/30, E10 0.460) is at the edge of the interval. Direction and category are unchanged, but the specific dose numbers cannot be treated as the same thing (Section 3).
5. Drones (descriptive, no criteria): M5 collides in 10/100, the remedies in 0/100; on the "below 0.83 times the safety distance" ruler, M5 is 1.000 and the remedies 0.000. The drones' included angle and infeasible fraction differ from the warehouse vehicles' and are not quoted side by side (Section 5).

## 1 Validity

- `validity: ok []` (line 3 of `analysis.md`), no problem listed; `verdict` is not `invalid`.
- Information guard: M5 has 67 collision runs with a push episode (`n_with_episode`, threshold 30), so the mechanism items (C2–C4, C7) are informative.
- Warehouse vehicle (amr-rendezvous) n = 100 per arm; 15 arms in all (M0, M5, M5A, M5C, cap03–cap15, nodbl, norm, oneA, rho1, sym, weighted). Drones have only the four arms M0, M5, M5A, M5C.

## 2 Criteria one by one (warehouse vehicle amr-rendezvous, body contact < 1.08 m)

Column "Nature": **discriminating** = has discriminating power, may be used as evidence; **near-definitional** = marked as description in both the plan and the analysis output, passing it is not mechanism evidence; **secondary** = does not change the label.

| ID | Quantity | Observed | Threshold (written in advance) | Pass | Nature |
|---|---|---|---|---|---|
| C1a | M5 collision rate (one-sided: the failure appears) | 0.670 (67/100, 95% interval 0.573–0.754) | ≥ 0.57 | yes | discriminating |
| C1c | M5A collision rate | 0.000 (0/100) | ≤ 0.02 | yes | discriminating |
| C1c | M5C collision rate | 0.000 (0/100) | ≤ 0.02 | yes | discriminating |
| S0 | M0 collision rate (baseline sanity, not part of the verdict) | 0.040 (4/100) | ≤ 0.10 | yes | reported only |
| C2a | Amplification of the silent robot's row, median over collision runs | 2.061 m | ∈ (1.6, 2.6) (original 2.1) | yes | near-definitional |
| C2b | Share of collision runs with amplification ≥ 1.0 m | 1.000 | ≥ 0.85 (original 20/20) | yes | near-definitional |
| C3a | Included angle (silent robot to hit robot, seen from the pushed robot), median over collision episodes | 162.236 degrees | ≥ 135 (original 163) | yes | near-definitional |
| C3b | Share of collision episodes with included angle > 90 degrees | 0.949 | ≥ 0.75 | yes | near-definitional |
| C4a | Share of collision runs in which the pushed robot is infeasible within 0.5 s before contact | 1.000 | ≥ 0.9 (original 20/20) | yes | near-definitional: a violation of the d_safe row can only occur at an infeasible tick |
| C4b | Same event, median infeasible fraction of the pushed robot: M5/M5A/M5C/M0 | 0.647/0.640/0.683/0.000 | M5, M5A, M5C each ≥ 0.4 and M5A, M5C within 0.2 of M5; M0 ≤ 0.1 | yes | discriminating (infeasible just the same under the remedies, yet no collision) |
| C5 | Share of collision episodes: largest source-row age ≥ 0.6 s / < 0.5 s | 0.125/0.005 | ≥ 0.10 and ≤ 0.03 (original 0.17/0.006) | yes | secondary (original cut points chosen post hoc) |
| C6a | Six structural items (weighted, M5A, rho1, norm, oneA, nodbl): categories agree with expectation | 6/6, mismatches: none | 6/6 | yes | discriminating |
| C6b | The other seven items: categories agree with expectation | 7/7, mismatches: none | ≥ 6/7 | yes | discriminating |
| C6c | Largest drop in collision rate as the cap is loosened | 0.010 | ≤ 0.05 | yes | discriminating (noise check) |
| C7 | The silent robot is still silent at contact or its outage ended within ≤ 0.1 s | 0.985 | ≥ 0.85 (original 52/53 episodes) | yes | secondary, near-definitional |
| C7 | The pushed robot itself is not in an outage | 1.000 | ≥ 0.85 (original 0/53 episodes in outage; E10 counts runs) | yes | secondary, near-definitional |
| C7 | Pushed robot's command toward the hit robot: share > 0; median | 1.000; 1.345 m/s | ≥ 0.9; ∈ (0.8, 1.6) (original 20/20, +1.22) | yes | secondary, near-definitional |
| C7 | Share of collision runs in which the contacting pair has a push episode | 1.000 | ≥ 0.9 | yes | secondary, near-definitional |

Points to note about this table:

- **C1a is a one-sided lower bound.** This form was changed from two-sided only after seeing the try-out 24/30 (plan Sections 5 and 11); E10's 0.670 happens to lie inside the original two-sided band (0.57–0.77), so the change has no effect on the result.
- **C2, C3, C4a can only describe.** In the try-out data, non-collision episodes have median angle 142 degrees and 97% > 90 degrees (collision episodes 161 degrees, 90%; the C3b row of plan 5.1, try-out seeds, not part of the verdict), so the angle cannot distinguish collision from non-collision.
- **The cut points of C5 were chosen post hoc in the original** (in the original log analysis), and E10 keeps the same cut points, so it counts as a secondary item only.
- **0/100 does not mean "will not collide".** The upper end of the 95% interval for 0/100 of M5A and M5C is 0.037.
- M0 collides in 4/100 on the same seeds, above E6's 3.1% but within S0; S0 is not part of the verdict.

## 3 L0 (E10) against L2, item by item

L2 = the original ROS 2 log-replay analysis (the original log analysis, 30 seeds 95000–95029, 20 collision runs) and the paper's Appendix Table B9 (closed-loop recomputation on the same ROS 2 message schedule, 30 seeds). The seeds differ, and so do the channel and timing (plan Section 4); proportions are converted from the L2 counts.

### 3.1 Mechanism description

| Item | L2 (source) | L0 (E10) | Note |
|---|---|---|---|
| M5 collision rate | 20/30, about 0.67 (original log analysis and Table B9) | 0.670 (67/100) | same level |
| M5 minimum distance, min/median (m) | 0.793/1.018 (Table B9) | 0.801/1.027 (`analysis.md` arm table) | close |
| Amplification of the silent robot's row, median over collision runs | 2.1 m, range 1.0–3.5 (original log analysis) | 2.061 m, range 1.608–3.848 (`src_excess_range` in `analysis.json`) | medians agree; L0's minimum is higher and maximum is higher; L2 has only 20 runs and L0 has 67 |
| Share of runs with amplification ≥ 1.0 m | 20/20 (no separate sentence in the original log analysis; quoted in plan 5.1) | 1.000 (67/67) | near-definitional |
| Median included angle (collision episodes) | 163 degrees, 53 episodes (original log analysis) | 162.236 degrees, 136 episodes | agree; E10 has more episodes |
| Share of included angle > 90 degrees | L2 has no number (the original text says only "almost opposite") | 0.949 | new item, no original value to compare with |
| Pushed robot infeasible within 0.5 s before contact | 20/20 (original log analysis) | 67/67 (1.000) | near-definitional |
| Same-event infeasible fraction of the pushed robot M5/M5A/M5C/M0 | 0.61/0.63/0.63/0 (original log analysis) | 0.647/0.640/0.683/0.000 | same direction; L0's M5C value is higher (0.683 against 0.63), still within the tolerance |
| Same-event median minimum distance of the partner M5/M0/M5A/M5C (m) | 1.019/1.300/1.349/1.375 (original log analysis) | 1.027/1.300/1.359/1.382 | close arm by arm |
| Pushed robot's command toward the hit robot (median) | +1.22 m/s, range +1.05–+1.48 (original log analysis, including its §4.1 table) | +1.345 m/s | inside the band, slightly higher |
| Share of collision episodes in high-dose episodes (largest source-row age ≥ 0.6 s); share for < 0.5 s | 0.17; 0.006 (plan 5.1, original post-hoc cut point) | 0.125; 0.005 | low-age end agrees; at the high-age end L0 is lower but still passes the threshold |
| Silent robot still silent at contact or just ended | 52/53 episodes | 0.985 | agree |
| Pushed robot itself in an outage | 0/53 episodes (original definition; the original log analysis notes that this number depends on the definition of source) | no collision run has the pushed robot in an outage (the proportion 1.000 means "not in an outage") | E10 counts runs, so the basis differs |
| Infeasible ticks per run (M5) | 397 (Table B9) | 484.350 | **L0 has more**; cause not investigated, cannot be explained |

### 3.2 Collision rates of the variants

The E10 column is the arm table of `analysis.md` (n = 100, parentheses give the 95% interval). The L2 column is Table B9 (30 runs per cell). The "category" in the table is the expectation of plan Section 5.2; E10 matches it throughout.

| Variant | Expected category | L2 (Table B9) | E10 | E10 classification | Note on the gap |
|---|---|---|---|---|---|
| M5 as is | failure | 20/30 (about 0.67) | 0.670 (0.573–0.754) | not_fixed | agree |
| M5A (margin-first, B9's layered) | E | 0/30 | 0.000 (0.000–0.037) | eliminated | agree |
| M5C (stop) | E | none (B9 has no such row; the original log analysis (§3) has only the same-event minimum distance) | 0.000 (0.000–0.037) | eliminated | L2 has no per-arm collision count, so it agrees only with the same simulation in E6 and E9 |
| weighted (added part with one hundredth of the weight) | E | 0/30 | 0.000 (0.000–0.037) | eliminated | agree |
| cap03 | E | 0/30 | 0.010 (0.002–0.054) | eliminated | differs by 1 run |
| cap06 | E | 0/30 | 0.000 (0.000–0.037) | eliminated | agree |
| cap09 | E | 0/30 | 0.010 (0.002–0.054) | eliminated | differs by 1 run |
| cap12 | N (closest to the line) | 14/30 (about 0.47) | 0.340 (0.255–0.437) | reduced | **the L2 proportion lies outside E10's interval (high)**; the category is still "not eliminated" in both |
| cap15 | N | 19/30 (about 0.63) | 0.570 (0.472–0.663) | not_fixed | close |
| rho1 (slack weight 1) | N | 24/30 (0.80) | 0.820 (0.733–0.883) | not_fixed | agree |
| norm (constraint normalization) | N | 16/30 (about 0.53) | 0.380 (0.291–0.478) | not_fixed | **the L2 proportion lies outside E10's interval (high)**; the gap is about 0.15 |
| oneA (keep only one age term) | N | 11/30 (about 0.37) | 0.460 (0.366–0.557) | not_fixed | **the L2 proportion is at the lower edge of E10's interval**, opposite direction (L0 is higher) |
| nodbl (second term no longer adds elapsed time) | N | 10/30 (about 0.33) | 0.300 (0.219–0.396) | reduced | close; the classification is "reduced", still within the expected "not eliminated" |
| sym (both terms use the message age) | N | 19/30 (about 0.63) | 0.610 (0.512–0.700) | not_fixed | agree |

How to read the comparison:

- **The binary split into "eliminated" and "not eliminated" is the same for all thirteen items**, with no mismatched variant (`mismatched_variants` is empty).
- **The degree of agreement varies:** M5, M5A, weighted, cap06, rho1, sym, cap15, nodbl are close; for `cap12` and `norm` the L2 proportion is higher than E10 and outside the interval; `oneA` is the other way round, with E10 higher. All three are within what noise and the "simulation versus ROS 2" difference (plan Section 4) can explain, but the L2 counts **must not** be treated as point estimates for L0.
- L2's Table B9 has 30 seeds and variants chosen with hindsight; plan Section 5 also states that `cap12` and `cap09` are the variants expected to be closest to the line; the category of `cap12` in E10 is "reduced" rather than "not fixed", which does not conflict with the category "N" (not eliminated).
- **When the "Table B9 per-cell counts" quoted in paper 4.2 and B.4 are placed next to E10, the number of seeds and the environment of each must be stated.** Do not write it as "E10 reproduced every cell of Table B9".

## 4 Mechanism figure (`fig_e10_mechanism.png`)

### 4.1 What the figure shows

Selection rule (plan Section 6, fixed before the run): among the warehouse-vehicle M5 arm, in increasing seed order, the first run that ends in body contact, namely seed 101001. Title: first contact at 9.34 s, the figure takes t = 9.31 s; robot 9 is pushed toward robot 0, and the angle between the silent robot (robot 3) and the hit robot, seen from the pushed robot, is 174 degrees.

- Left: a top-down view of the pushed robot's worst tick. The solid orange dot is the silent robot's true position, the hollow circle is where the pushed robot "believes" it is; the large pale circle is the radius the pushed robot demands for the silent robot (3.24 m, data age 0.64 s), and the dashed circle is the original d_safe. The blue arrow is the actual command and the gray arrow the nominal command; the hit robot has a d_safe circle (dashed) and a body-contact circle (dotted).
- Top right: the pushed robot's row radii over time. The silent robot's row grows linearly during the outage (pale orange band), and the hit robot's row stays at about 1.375 m.
- Middle right: true distance from the pushed robot to the hit robot and to the silent robot.
- Bottom right: violation of the original d_safe row toward the hit robot; the short blue marks are ticks at which "the pushed robot has no feasible command at this moment".
- Bottom: scatter of (amplification of the silent robot's row, included angle) for all 67 M5 collision runs in this batch, the star being the run drawn above; the dotted lines are the medians (amplification 2.06 m, angle 163 degrees). This panel was added after the AI review so that readers can see whether the selected run is representative.

### 4.2 Things that may mislead the reader

1. **Only one run is drawn, and it was chosen by rule; it was not picked for looks, and it is not "typical".** Its angle (174 degrees) is larger than the median (163 degrees), and its amplification (about 1.94 m, the star's position) is slightly smaller than the median (2.06 m). The scatter at the bottom is there to keep readers from taking this one run for the whole.
2. **The "median angle" of the bottom scatter has a different basis from criterion C3.**
   - The unit of the scatter is the **run**: one point per collision run (67 points in all), and the "median angle 163 deg" in the legend is the median of these 67 values.
   - The unit of C3a is the **collision episode**: 136 collision episodes (including episodes after first contact, plan Section 4 item 5), median 162.236 degrees.
   - They are shown as 163 and 162, which is only a result of rounding and basis; they are not the same quantity and should not replace each other. The original L2 163 degrees is the median of 53 episodes (original log analysis); it happens to be the same number as the 163 in the figure, but its basis is the episode, not the run.
3. **The axes of the scatter do not start at zero.** The angle axis runs from about 135 to 180 degrees and the amplification axis from about 1.5 to 3.9 m, so the points look "widely spread" but all lie in the range of large angle and large amplification; and these two quantities are exactly the near-definitional items, so a tidy-looking scatter does not mean the mechanism is confirmed.
4. **The angle cannot distinguish collision from non-collision.** In the try-out data the angle of non-collision episodes is also large (median 142 degrees), so "the angle is close to 180 degrees" in the figure must not be read as "therefore it collides".
5. **The causal arrow in this figure is description.** "The pushed robot, to leave the large circle, heads to the hit robot on the other side" is a sequence that can be seen in the figure and is not causal evidence; causality is supported only by the whole-trajectory variant experiments (C6), which are a separate table.
6. **The time series on the right continue after t > 0** (the simulation runs on as usual after contact), and changes in radius and violation after contact do not belong to the "mechanism before the collision".
7. **The baseline of the radius axis is not 1.30.** The hit robot's row at 1.375 m is a small addition from a fresh age, and the dashed 1.30 m is d_safe; the "radius asked 3.24 m" in the left panel is the total radius after amplification, and the amplification is defined as radius minus d_safe (3.24 − 1.30 is about 1.94 m). The two must not be mixed.
8. **The short blue marks at bottom right only mean that the tick is infeasible**; infeasibility itself is the norm in this crowded scenario (Appendix F; across the batch M5 averages about 484 infeasible ticks per run), and the share of infeasibility within 0.5 s before the collision for the pushed robot (C4a) is near-definitional. What is discriminating is that in the same event M5A and M5C are just as infeasible yet do not collide (C4b), which is not drawn in the figure.

## 5 Drones (descriptive, no criteria)

Source: the two drone tables of `analysis.md` and `drone_summary` in `analysis.json`. Plan Section 9: drones have no criteria and this is not a verdict; the push-episode threshold is scaled by d_safe·v_max, and the dose bins (0.5/0.6 s) are **not** converted to the drone's T_c, so they cannot be quoted side by side with the warehouse-vehicle numbers. Body contact is taken as 0.14 m.

| Arm | n | Body contact (collided) | Below 0.83 d_safe | Minimum distance min/median (m) | Mean infeasible ticks per run |
|---|---|---|---|---|---|
| M0 | 100 | 3 (0.030) | 0.100 | 0.061/0.286 | 1024.21 |
| M5 | 100 | 10 (0.100) | 1.000 | 0.040/0.193 | 2164.35 |
| M5A | 100 | 0 (0.000) | 0.000 | 0.262/0.312 | 2187.39 |
| M5C | 100 | 0 (0.000) | 0.000 | 0.347/0.360 | 3668.96 |

M5 has only 10 collision runs and 21 collision episodes, so the sample for the step-by-step numbers is small:

- Median amplification of the silent robot's row 1.111 m (range 0.668–3.041), share ≥ 1.0 m is 0.5.
- Median angle 139.681 degrees, 0.714 of them > 90 degrees.
- Pushed robot infeasible before the collision 1.000 (10/10); median infeasible fraction 0.840. Pushed robot's command toward the hit robot +2.934 m/s (units not converted).
- Silent robot still silent at contact 1.000; pushed robot itself not in an outage 1.000.

Points to make (all descriptive, not written as a verdict):

- **The body-contact ruler and the 0.83 ruler differ a lot:** M5's collision rate is 0.10, while below 0.83 d_safe it is 1.000. This agrees with the conclusion of E9 (the labels of the two drone rulers differ), and both rulers should be drawn together.
- **The remedies are 0/100 on both rulers, and the drones' same-event infeasible fraction for M5A and M5C is still high** (`infeasible_frac_median` of `same_event` is 0.456 and 0.732), 0.559 for M5, and 0.000 for M0.
- **The `below_contact` column of `same_event` is meaningless for drones:** it uses the warehouse vehicle's 1.08 m contact threshold (100 for M0, M5, M5C and 98 for M5A), and all drone distances are below 1.08 m. Do not quote this column.
- The 10 drone collision runs compared with the 3/100 M0 collisions (0.100 against 0.030) form a small sample, and no significance of the difference is claimed.

## 6 What this check can and cannot support

*Section and paragraph numbers in this section (3.2, 4.2, B.4, "paragraph 19") and table names such as B9 refer to an earlier draft of the paper; they do not match the submitted section numbering.*

Wording follows plan Section 9. The label is `consistent`, which corresponds to the first category of permitted phrasing.

### What the results support

- "In simulation (new seeds, same code), the descriptive numbers fall inside bands written in advance; the ROS 2 logs were not independently reproduced; code and seeds are public and anyone can rerun." Suggested label: **descriptive check, bands set after a 30-seed try-out**, not an unqualified "pre-specified criterion".
- "The ROS 2 version cannot be rerun; the simulation version can": may replace the first half of sentences in the paper such as "4.1 cannot be re-derived", but the ROS 2 numbers are still labeled "logs lost, recomputed from summary tables".
- On new seeds the M5 collision rate is 0.670 (67/100) and that of M5A and M5C is 0.000 (0/100, upper end of the 95% interval 0.037). This is a re-check of E6 and E9, not third-party verification.
- The descriptive step-by-step numbers (median amplification of the silent robot's row 2.061 m, median angle 162.236 degrees, pushed robot infeasible within 0.5 s before contact 100%) may be written as "description in simulation" and annotated as near-definitional.
- "In the same event, the pushed robot is just as often infeasible in the remedy arms (M5A 0.640, M5C 0.683, M5 0.647) and yet there is no collision": this is C4b, which is discriminating and may be written.
- All six structural items (weighted, M5A, rho1, norm, oneA, nodbl) match the expected categories, so the sentence in B.4 and 4.2, "not an artifact of the relaxation weight, the units, or the two-term rule; the relative weight decides the outcome", may be kept, but it must be written as "holds in simulation", with the added sentence "the counts of Table B9 (ROS 2 schedule replay) are not exactly the same as in simulation, e.g. `norm`, `cap12`".
- The variants hold only in this scenario and this outage model; the caps are comparisons, not recommended values.
- Mismatched variants: none this time, so B.4 needs no deletion of sentences.

### What the results do not support

- It may not be described as "independent replication", "reproducing the analysis of the ROS 2 logs", "a new test of predictions", "a preregistered prediction confirmed" or "preregistered test".
- E10 (L0) may not be taken as evidence for L2; the E7/E8 ROS 2 numbers stay as they are.
- C2, C3, C4a, C7 may not be taken as mechanism evidence.
- E10 may not be used to support "no collisions with outages off" in 3.2, nor to stand for the single-outage dose response and the one-step counterfactual of 4.2 paragraph 19; E10 has no such arms.
- The collision counts of the variants may not be lined up cell by cell with Table B9 and described as "reproducing every cell"; the gaps for `norm`, `cap12` and `oneA` must be reported as they are.
- "Causal" may not be claimed beyond what the whole-trajectory variant experiments support; the step-by-step description (source row, angle, infeasibility) is only description.
- The drone description may not be written as a verdict, and its dose bins, angle and amplification may not be placed side by side with the warehouse vehicles'.
- 0/100 may not be written as "will not collide" (upper bound 0.037).
- One run in the figure may not be described as a typical case, and the "median angle 163" of the bottom scatter may not be written as the same quantity as C3's 162.236 degrees.

## 7 Limitations and disclosure

- E10 is by nature a regression check with a prior, not a high-risk hypothesis test. The resampling estimate of the AI review (plan Section 11): if the new seeds behave as in the try-out, C2–C4 and C7 almost surely pass. They passed, so it should not be read as "unexpectedly confirmed".
- The designer saw all verdict data of E5–E9, the original log analysis, and the results on the try-out seeds 97000–97029 (M5 24/30, M0 1/30, M5A and M5C 0/30, all variant categories matching expectation); there is no retained evidence that the bands of C2–C5 and C7 were set before the try-out was seen. Any data from seeds 101000–101099 had not been seen before the plan and code were finalized.
- This time all criteria passed, and there is **no** failed item to explain; M0 is 0.040, within S0.
- L0 and L2 share the same outage-table generator, mean length and fraction; the outage times and message timing differ (plan Section 4 item 2), so the per-seed correspondence (L0 and L2 agree on 26/30) does not apply.
- E10's M5 averages 484.350 infeasible ticks per run, higher than L2's 397 (Table B9); the cause was not investigated and it did not affect the criteria; the two should not be placed side by side as the same quantity.
- The caps use M5's own `margin_cap` (`d + min(added amount, cap)`); the original used an external `Cap` (`min(radius, d + cap)`); the values are identical, checked by a test.
- The figure and the report are in `results/e10/` (not distributed with this repository; the analysis files and the figure are in `docs/supplement/e10/`).
