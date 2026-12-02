# E10: Redoing the step-by-step mechanism analysis in simulation (written before the run, 2026-12-01, first version; not yet frozen, no run with any E10 seed exists)

*This is the plan as it stood when it was written; the status in the title and the words "this machine" describe that time. Section references such as "paper 3.2" or "B.4" refer to an earlier draft of the paper. The items of the AI review in Section 11 are labelled M1 to M5 and R-S1 to R-S7 so that they are not confused with the Supplementary Material S1 to S13.*

Plain-language version:
- The paper's central sentence is "why they collide": one robot is disconnected for a long time, the data others hold about it grows staler, so in the others' eyes its safety circle swells to about 3 m; a robot trying to leave that large circle is pushed, by "equal relaxation", toward a neighbor on the other side whose data are fresh, and hits it. The evidence for this sentence originally came from the step-by-step logs of 270 real ROS 2 runs. Those logs are lost and nobody can rerun them, which an internal pre-submission AI review regarded as the biggest weakness.
- E10 redoes the same thing **in simulation**: the same scenario (ten warehouse vehicles gathering, random outages), new seeds, and for every robot at every control cycle a record of "which constraint rows it holds, how old each row's data are, how large each row's circle is, whether there is a solution, and which row the relaxation was spent on". The definitions used in the analysis match the original mechanism report (the original ROS 2 log analysis, not distributed; its numbers are quoted here), and the criteria were written **before the run** from the original numbers (Section 5).
- It also redoes, in simulation, the 12 variants of Appendix B.4 (Table B9 apart from the "as is" baseline row) plus "stop" (M5C, an arm in E6/E7 but not in B9), 13 predicted categories in all (relaxation weight, units, keeping only one age term, caps), with the whole trajectory closed-loop rather than "recomputed on a fixed message schedule".
- It also draws one mechanism figure **from data**: the silent robot, its inflated circle, the pushed robot, the hit robot, the trajectories. The rule for choosing which collision is in Section 6 and was fixed before the run.
- This is simulation, not ROS 2. Even if everything passes (label "consistent with L2"), it only means "in simulation, with new seeds and the same code, the descriptive numbers fall inside bands written in advance". It is **not an independent replication and not a new test of predictions**, and must not be described as "reproducing the ROS 2 logs".

**Status**: this file, `experiments/e10_run.py`, `experiments/e10_analyze.py`, `experiments/e10_figure.py` and `tests/test_e10.py` were all written before any E10 seed data existed. **Nothing has been run on seeds 101000–101099.** The core `src/mrdc` is unchanged (the recorder is an observer wrapped around the controller).

## 1 Questions to answer

| ID | Question | Objection it addresses |
|---|---|---|
| Q1 | In simulation, with new seeds and step-by-step recording, do the mechanism description of Section 4.1 (amplification of the silent robot's row, included angle, infeasibility of the pushed robot, dose relationship) agree with the numbers from the original log analysis? | 4.1 rests only on lost logs and cannot be re-verified |
| Q2 | With the whole trajectory closed-loop, does the direction of the collision rate for the Appendix B.4 variants (relaxation weight, units, age terms, caps) agree with Table B9? | B.4 was recomputed on a fixed message schedule, is not a new execution, and cannot be rerun |
| Q3 | Can there be a mechanism figure that comes from data? | Currently there is only a schematic |

## 2 Setup

### 2.1 Scenario, arms, seeds, number of runs
- **Simulation only (L0)**, on the main machine, no ROS 2, no GPU. The scenario and channel are exactly the L0 side of E6/E7: `amr-rendezvous`, N = 10, S2 random outages (about 0.3 s per robot on average, about 2% of the time, `e5_channels.make_s2_channel`), warehouse vehicles (d_safe 1.3 m, v_max 1.5 m/s, T_c 50 ms), 20 s duration. This is "the same scenario and the same outage-model parameters" as the E7 ROS 2 setup, and the outage-table generator is the same too (the ROS 2 node calls the same `make_outage_table` logic directly); because the seeds are new, outages occur at different times and message timing differs (Section 4).
- **Seeds**: **101000–101099**, 100 of them, the same 100 for every arm, paired by seed (same starting positions, same outage table, same draw of delays and losses). Checked: the highest point of every range used in the project is E9's 100099; `e10_run.check_seeds` and `tests/test_e10.py` enforce that "the E10 range is above all known ranges (registered in e6_seed_check, E7, E8, E9, the two try-out ranges), does not overlap them, and is contiguous without gaps"; smoke runs may use only the try-out seeds 97000–97029 and 98000–98011.
- **Warehouse-vehicle arms (15, the analysis cell)**:
  - Four basic arms: M0 (baseline filter), M5 (age-aware margin with equal relaxation), M5A (margin-first relaxation: relax the added part first; i.e. B.4's margin-first / layered), M5C (stop).
  - Three relaxation variants (all using M5's inflation rule): `rho1` (relaxation weight 1 instead of 1e4), `norm` (constraints first normalized to rate-of-distance-change units), `weighted` (the added part has only 1/100 of the weight of the original distance, a single soft QP with no hard rows).
  - Three inflation-rule variants: `oneA` (keep only one age term), `nodbl` (the second term uses only the age reported by the other robot, not adding the elapsed time twice), `sym` (both terms equal the age of the message used, no reported age).
  - Five caps: `cap03`, `cap06`, `cap09`, `cap12`, `cap15` (the added part capped at 0.3, 0.6, 0.9, 1.2, 1.5 m; M5's own `margin_cap`, a mechanism E8 used as well).
- **Drone arms (4, descriptive only)**: `drone-rendezvous`, M0, M5, M5A, M5C, the same 100 seeds; the same analysis program is used, all thresholds are scaled by d_safe and v_max, **no verdict is made and no criteria are set**, the numbers are only listed in the report.
- **Number of runs**: 100 seeds × (15 + 4) = **1900 runs** (as given by `e10_run.py sim --list`). M0, M5, M5A and M5C (both vehicle types) write a per-tick record.
- **Recording** (`TickRecorder`): one entry per robot per control tick (command, nominal command, whether the hard QP has a solution, whether it is in an outage, the true current positions of all robots), plus one row for every neighbor message it uses (data age A, the age a_rep reported by the other robot, requested radius rad = d_safe + added amount, believed and true distances, the relaxation amount slack that the chosen command spends on this row, the violation viol_base of the chosen command against "the original d_safe row", whether this neighbor is currently in an outage, the position at which it is believed to be). The recorder first lets the original controller decide as usual, then recomputes the constraint rows from the same inputs (`prepare`, `_constraints` have no side effects), and **does not change the controller output**; `tests/test_e10.py` verifies that trajectories with and without recording are bit-for-bit identical (one each for M5, norm, M5A).

### 2.2 Why 100 seeds
The M5 collision rate was 66.8% in E6 (L0, 1000 seeds) and 61% in E9 (L0, 100 seeds); 100 seeds are expected to give about 65 collision runs, more than three times the original 20, enough for per-run and per-episode statistics; the binomial standard error of the collision rate is about 0.047 (the criteria bands are set from it, 5.1). More seeds would only reduce the ±0.05 noise between variants and would not change the direction of any criterion.

## 3 Analysis definitions (consistent with the original ROS 2 log analysis [not distributed; its numbers are quoted here] and `experiments/e7_mechanism.py`)

| Name | Definition (code: `e10_analyze.py`) | Original code |
|---|---|---|
| fresh | A ≤ A_MAX = 2·T_c = 0.1 s | `A_MAX` |
| push episode | When robot x uses a "fresh" message from y, the violation viol_base of the chosen command against "the original d_safe row" is > PUSH_VIOL = 0.5 (warehouse vehicles; for drones, scaled by d_safe·v_max); adjacent ticks within 0.3 s belong to the same episode | `find_episodes`, `PUSH_VIOL`, `GAP` |
| pushed robot x, hit robot (partner) y | x and y of the push episode | same |
| source row, silent robot | At the worst tick of the episode (largest viol_base), the row in x's row set with the largest radius that is not y's; the robot it corresponds to is the silent robot | `src` in `find_episodes` |
| amplification of the silent robot's row | source-row radius − d_safe | `src_excess` |
| included angle | Seen from x, the angle between the direction toward the silent robot and the direction toward y (true positions at the worst tick) | `_angle` |
| collision episode | A push episode in which the true minimum distance between x and y is < body contact 2·r_body = 1.08 m | `collision` |
| infeasible | The hard QP at this tick has no solution (the fallback is used) | `infeasible` |
| "pushed robot" at first contact | Of the contacting pair (a, b), the one whose chosen command violates the d_safe row toward the other more, from 1 s before to 0.06 s after contact | `anatomy_of` |
| pushed robot infeasible within 0.5 s before collision | The pushed robot has at least one infeasible tick within 0.5 s before contact | `windows` (originally looked at the fraction offset by offset) |
| same-event comparison | Take the deepest push episode of each M5 run (x, y, window t0−0.5 to t1+0.3), apply it to the same seed's M0/M5A/M5C trajectories, and look at the infeasible fraction etc. of the same robot x | `cmd_arms` |
| dose | Push episodes binned by "largest age of the source row": < 0.5 s, ≥ 0.6 s, looking at the share of collision episodes in each bin | bins in `cmd_episodes` |

## 4 Differences from the original analysis (listed one by one; inconsistencies are not hidden)

1. **Data source**: the original replayed each quantity from the ROS 2 logs (verified by a reconstruction error of 1.8e-14); E10 **observes directly** in simulation, with no reconstruction step. The benefit is not depending on the assumption that "seq and tick correspond one to one"; the cost is that it is not the same system.
2. **Outages and timing**: L2 has real DDS, each node's own timers, unmeasured hello messages at startup, and outages made by nodes dropping messages; L0 is a channel model (log-normal delay + 1% loss + a pre-generated outage table, with a random control phase per robot). The outage-table generator is the same, with the same mean length and fraction; because the seeds are new, **outages occur at different times and message timing differs**.
3. **Seeds**: the original used 30 seeds 95000–95029; E10 uses 100 entirely new ones; the original per-seed correspondence (L0 and L2 agree on 26/30) does not apply.
4. **Numbers for the "20 collision runs"**: §2 of the original report, "amplification of the silent robot's row 1.0–3.5 m, median 2.1 m", does not say whether it was computed from `anatomy` (the row on which the relaxation was spent most) or `episodes` (the largest-radius row that is not the partner). E10 computes both: **the criteria use the `episodes` version** (the text of §2 defines "source" as the row with the largest margin in the pushed robot's row set that is not the partner), and the `anatomy` version (`dom_excess`) is only reported.
5. **Extent of collision episodes**: same as the original; collision episodes include episodes after first contact (33 of the original 53 episodes were after the first hit); the simulation continues as usual after contact.
6. **Drone thresholds**: the units of PUSH_VIOL and EXCESS_BIG are those of the warehouse vehicles; the drone version is scaled by d_safe·v_max and is descriptive only.
7. **Implementation of the caps**: the original used an external `Cap` (`min(radius, d + cap)`); E10 uses M5's own `margin_cap` (`d + min(added amount, cap)`); the two give identical values (a test checks M5's rule).
8. **Closed loop in B.4**: originally message arrival times were fixed, and a change of command could not in turn change when a message arrives; in E10 the message timing is determined by the channel model independently of commands (the channel depends only on the seed, the communication graph depends on positions, and in the warehouse-vehicle scenario the communication radius covers all robots), so the two do not differ in substance on this point; the difference is in the specific outage times (item 2).
9. **New quantities**: per-step slack values, per-row margins, whether infeasible (originally only totals for a whole run).

## 5 Expectations and criteria (written before the run; once written they cannot be changed)

**Basis of the expectations**: the numbers of the original L2 log analysis (the original ROS 2 log analysis, 30 seeds, 20 collision runs), the E6 L0 results (1000 seeds, amr-rendezvous: M0 3.1%, M5 66.8%, M5A/M5C 0%), and the E9 L0 results (amr N = 10 in `results/e9/l0_runs.csv`, 100 seeds: M0 6%, M5 61%, M5A/M5C 0%, cap 0.9 m 3%, cap 1.2 m 16%). The L2 numbers serve only as hypotheses, because the outages and timing in E10 differ (Section 4): the L2 replay and L0 give the same collision rate on the E7 seeds (20/30), but for "cap 1.2 m" the L2 replay gives 14/30 and E9's L0 gives 16/100, so the expectations for the variants are expressed as **categories** of "eliminated / not eliminated", not as specific counts.

**How the tolerance ranges were set**: band for collision rates = existing L0 estimate ± 2 standard errors (n = 100, SE = 0.047 at p≈0.67), rounded outward; band for per-run medians = original value ± about 2.5 original standard errors plus a margin for the L0/L2 difference; for quantities with a ceiling, such as included angle and infeasible fraction, only a one-sided lower bound is set, about 4 standard errors from the original value; the origin of each is written in its row. **Who set them and when (stated truthfully)**: the bands of C1 and C6 were written into the code before the smoke run, and the criteria strings printed in the smoke report (not distributed) can be compared; those two groups were not changed after the smoke run (but the form of C1a was changed after the smoke run from two-sided to one-sided, see Section 11 "Changes after the AI review"); for the bands of C2–C5 and C7 there is **no retained evidence** that they were written before the smoke run (during the smoke run the mechanism items were marked "uninformative" because there were fewer than 30 collision runs, and those criteria were not printed, and the analysis files are all untracked, so there is no history to check), and the designer had already seen summary numbers of the same analysis on the 30 try-out seeds before fixing them. Any data from seeds 101000–101099 had not been seen before the plan and code were finalized.

### 5.1 Criteria table

| ID | Quantity (analysis cell amr-rendezvous unless noted) | Original / existing numbers | Criterion (pass condition) | How set |
|---|---|---|---|---|
| C1a | M5 collision rate (body contact < 1.08 m): the failure appears | L0 E6 66.8% (n=1000); L2 20/30; E9 61/100; try-out 24/30 | **≥ 0.57 (one-sided)**; above 0.77 is only reported, not a failure | lower bound = 66.8% − 2 SE (n=100) rounded down; more collisions than expected is not "the failure did not appear". **This one-sided form was adopted only after seeing the smoke result 24/30** (originally [0.57, 0.77] two-sided), see Section 11 |
| S0 | M0 collision rate (baseline sanity, **not part of the verdict**) | E6 3.1%, E9 6% | ≤ 0.10 | reported as is; failing it does not change the label and does not amount to "may overturn the paper's direction" |
| C1c | M5A, M5C collision rate (each): the remedy works (discriminating) | E6 0/1000, E9 0/100 | each ≤ 0.02 (≤ 2/100) | 0/1100 over the two batches, allowing 2 for sampling |
| C2a | **[near-definitional, descriptive]** amplification of the silent robot's row, median over collision runs (each run uses the episode at contact) | 2.1 m (range 1.0–3.5) | ∈ [1.6, 2.6] m | original median ± 0.5 m (the median standard error over the original 20 runs is about 0.2 m, plus the L0/L2 difference). The amplification is mainly the arithmetic of "outage length (exponentially distributed) × v_max·2A"; in the smoke run the non-collision-episode median is 1.61 m and the collision-episode median 2.20 m |
| C2b | **[near-definitional, descriptive]** share of collision runs with amplification ≥ 1.0 m | 20/20 | ≥ 0.85 | the original minimum was exactly 1.0; with 100 seeds the minimum will move down, so relaxed to 85% |
| C3a | **[near-definitional, descriptive]** included angle (silent robot to hit robot, seen from the pushed robot), median over collision episodes | 163° (53 episodes) | ≥ 135° | the angle is capped at 180°, so only a lower bound is set; 28° from the original value, about 4 standard errors (within-episode standard deviation about 40°) |
| C3b | **[near-definitional, descriptive]** share of collision episodes with included angle > 90° | no number (the original text says only "almost opposite") | ≥ 0.75 | **new**, from geometry: most episodes have the two on opposite sides; weaker basis. Smoke comparison: non-collision episodes have median angle 142° and 97% > 90° (collision episodes 161°, 90%), so the angle cannot distinguish collision from non-collision |
| C4a | **[near-definitional, descriptive]** share of collision runs in which the pushed robot is infeasible within 0.5 s before contact | 20/20 | ≥ 0.90 | Clopper–Pearson lower bound 0.83; **this item is near-definitional and is not taken as mechanism evidence**: a violation of the d_safe row can only occur at an infeasible tick (checked directly by the recorder); listed only for comparison with the original report |
| C4b | Same-event comparison: median infeasible fraction of the pushed robot, M5/M5A/M5C/M0 | 0.61/0.63/0.63/0 | M5, M5A, M5C each ≥ 0.40 and M5A, M5C within 0.20 of M5; M0 ≤ 0.10 | **the discriminating item**: under the remedies the pushed robot is just as often infeasible, yet no collision occurs (for collisions see C1c) |
| C5 | Share of collision episodes among push episodes: largest source-row age ≥ 0.6 s / < 0.5 s | 0.17/0.006 | ≥ 0.10 and ≤ 0.03 | the original cut points were chosen post hoc, so this counts as a secondary item only (see verdict) |
| C6a | **Six structural items** (weighted, M5A, rho1, norm, oneA, nodbl): all categories agree with expectation | 0/0/24/16/11/10 (/30) | 6/6, no mismatch tolerated | the sentence in paper 4.2 paragraph 19c and in B.4, "not an artifact of the relaxation weight, the units, or the two-term rule; the relative weight decides the outcome", rests on these six (including oneA, nodbl) |
| C6b | The other seven items (M5C, cap03, cap06, cap09, cap12, cap15, sym): number whose category agrees with expectation | see 5.2 | ≥ 6/7 | allows 1 borderline variant (cap12, cap09 in 5.2); **mismatched variants must be named one by one** (analysis output `mismatched_variants`) |
| C6c | Largest drop in collision rate as the cap is loosened | monotone (0/0/0/14/19) | ≤ 0.05 | noise of the seed-paired comparison |
| C7 (secondary) | The silent robot is still silent at contact, or its outage ended within the last 0.1 s (judged by the end time of the most recent outage that started before the worst tick; no outage counts as not silent) | 52/53 (episodes) | ≥ 0.85 | secondary |
| C7 (secondary) | The pushed robot itself is not in an outage (collision runs) | 0/53 in outage (originally episodes, E10 counts runs) | ≥ 0.85 | secondary |
| C7 (secondary) | Component of the pushed robot's command toward the hit robot: share > 0; median | 20/20 > 0; +1.22 m/s (+1.05–+1.48) | ≥ 0.90; ∈ [0.8, 1.6] | secondary |
| C7 (secondary) | Share of collision runs in which the contacting pair has a push episode | 20/20 | ≥ 0.90 | secondary |
| Information guard | Number of M5 collision runs with a push episode | — | ≥ 30, otherwise the mechanism items (C2–C4) are marked "uninformative" | about 65 expected |

**Eliminated / reduced / not fixed** follow the rule of E9 plan 5.4: collision rate x ≤ M0 + 0.05 is "eliminated"; x ≤ M0 + 0.5(M5 − M0) is "reduced"; everything else is "not fixed" (M0 and M5 taken from the same seeds).

<!-- BANDS-BEGIN -->
```json
{
 "seeds": [
  101000,
  101099
 ],
 "BANDS": {
  "m5_rate_min": 0.57,
  "m0_rate_max": 0.1,
  "remedy_rate_max": 0.02,
  "src_excess_median": [
   1.6,
   2.6
  ],
  "src_excess_min_share": 0.85,
  "angle_median_min": 135.0,
  "angle_share_gt90_min": 0.75,
  "pusher_infeasible_min": 0.9,
  "same_event_inf_min": 0.4,
  "same_event_inf_diff_max": 0.2,
  "same_event_m0_max": 0.1,
  "dose_hi_min": 0.1,
  "dose_lo_max": 0.03,
  "silent_share_min": 0.85,
  "u_close_pos_min": 0.9,
  "u_close_median": [
   0.8,
   1.6
  ],
  "pusher_not_silent_min": 0.85,
  "push_episode_min": 0.9,
  "eliminate_margin": 0.05,
  "cap_inversion_max": 0.05,
  "min_collision_runs": 30
 },
 "PREDICT": {
  "weighted": "E",
  "M5A": "E",
  "M5C": "E",
  "cap03": "E",
  "cap06": "E",
  "cap09": "E",
  "rho1": "N",
  "norm": "N",
  "oneA": "N",
  "nodbl": "N",
  "sym": "N",
  "cap12": "N",
  "cap15": "N"
 },
 "STRUCTURAL": [
  "weighted",
  "M5A",
  "rho1",
  "norm",
  "oneA",
  "nodbl"
 ],
 "MIN_OTHER_MATCH": 6,
 "MIN_STRUCT_PARTLY": 4
}
```
<!-- BANDS-END -->

(The block above is a verbatim copy of `e10_analyze.BANDS` and `PREDICT` in the code; `tests/test_e10.py` checks that the two are identical, so changing one without the other makes the test fail.)

### 5.2 Expected category of each variant (E = eliminated, N = not eliminated)

| Variant | Expected | Basis |
|---|---|---|
| weighted, M5A (layered), M5C (stop) | E | B9: 0/30, 0/30; E6: M5A, M5C 0/1000; E9: 0/100 |
| cap03, cap06, cap09 | E | B9: 0/0/0 (/30); E9 L0 cap 0.9 m 3/100 (≤ M0 + 0.05 = about 0.11) |
| rho1 | N | B9: 24/30, even more than M5 (cheap relaxation is not the fix) |
| norm | N | B9: 16/30 (normalizing the units is not the fix) |
| oneA, nodbl | N | B9: 11/30, 10/30; L0 nodbl 9/30 (reduces but does not eliminate) |
| sym | N | B9: 19/30; L0 18/30 |
| cap12 | N (**closest to the line**) | B9: 14/30 (L2 replay); E9 L0 16/100, only a little above the elimination line (about 0.11); the L0 prior is weaker than the L2 one and sampling may land below the line, which is why C6b allows 1 mismatch |
| cap15 | N | B9: 19/30 |

"Six structural items": weighted (E), M5A (E), rho1 (N), norm (N), oneA (N), nodbl (N). These six carry the paper's sentence "not an artifact of the relaxation weight, the units, or the two-term rule; the relative weight decides the outcome" and must all be correct; the other seven are boundary and dose descriptions, and 1 mismatch is allowed. The priors of oneA and nodbl are far from the elimination line (B9: 11/30, 10/30; L0 nodbl 9/30), so adding them hardly raises the risk of failure and only gives the paper's sentence a check.

### 5.3 Labels (the word "replication" is not used: this is a regression check with the same code, the same scenario and new seeds)
- **Consistent with L2 (regression check)** (`consistent`): C1 (a, c), C2, C3, C4 (a, b), C6 (a, b, c) all pass, and the information guard passes.
- **Inconsistent** (`inconsistent`): any of C1 fails (M5's failure does not appear, or the remedies also collide), **or** only 3 or fewer of the six structural items are correct. S0 for M0 does not participate.
- **Partly consistent** (`partly_consistent`): everything else (C1 passes and at least 4 of the six structural items are correct, but one or more of C2, C3, C4, C6 fail, or the information guard fails).
- **Invalid** (`invalid`): any of the validity conditions of Section 7 fails: **no verdict is output**, the `verdict` in `analysis.json` is `invalid`, and the report does not print the verdict table.
- Secondary items (C5, C7) do not change the label; those that fail must be stated in the text. **Only C1 (M5, M5A, M5C), C4b and C6 are discriminating**; C2, C3, C4a are near-definitional and passing them is not mechanism evidence (the output table marks each row).
- Verdict code: `e10_analyze.evaluate` (label strings `consistent` / `partly_consistent` / `inconsistent` / `invalid`); `tests/test_e10.py` walks through the three outcomes and the secondary items with synthetic numbers.

## 6 Rule for choosing the mechanism figure (fixed before the run)
- **Selection rule**: among the warehouse-vehicle M5 arm, in increasing seed order, **the first run that ends in body contact** (`e10_figure.pick_run`). Not chosen by appearance; if none is found, no figure is drawn and the report says so.
- The contacting pair of that run, the pushed robot (see Section 3) and the silent robot (the source row at the worst tick) are all computed by rule; if the run has no push episode, the figure still draws this pair and notes it in the figure information, without switching to another run.
- Content of the figure: a small panel at the bottom draws a scatter of (amplification of the silent robot's row, included angle) for **all** M5 collision runs in the batch with the median, and marks the selected run (a representativeness check); top left, a top-down view of the pushed robot's worst tick: the silent robot (solid: true position; hollow: position the pushed robot believes), its inflated circle (filled) and the original d_safe (dashed), the pushed robot with its command (blue) and nominal command (gray), the hit robot with its d_safe circle and body-contact circle (dotted), other nearby robots, and the trajectories of the three; right, three time series (radius, distance, infeasible ticks and d_safe-row violation), with outage periods shaded.
- Code: `experiments/e10_figure.py`, output `results/e10/fig_mechanism.{png,pdf}` (not distributed with this repository; the figure is in `docs/supplement/e10/fig_e10_mechanism.png`).

## 7 Validity (if any item fails, the whole batch yields no verdict: `valid: false`, `verdict: invalid`, the report does not print the verdict table and only lists the problems)
1. Exactly 1900 rows; (cell, arm, seed) not duplicated and exactly those in the plan; seeds exactly 101000–101099.
2. In all rows `code_sha`, `plan_sha`, `analysis_sha`, `python`, `numpy`, `scipy`, `quadprog`, `qpsolvers`, `solver` each have a single value; the solver is quadprog; no row has `code_dirty`; the hashes of `docs/e10-plan.md` and `e10_analyze.py` recomputed at analysis time equal those recorded in the rows.
3. For every recorded run, the number of tick entries = `n_solves` and the number of infeasible ticks = `n_infeasible`.
4. `min_dist`, `n_solves`, `n_infeasible` contain no NaN or infinity.
5. Before the verdict, **do not look at the results and do not adjust any threshold, variant or number of seeds**; anything one wants to change can only go into a new plan with new seeds. The freeze (tag, hashes) only guards against inadvertent changes.

## 8 Time and resources
- Per run on a single worker: warehouse-vehicle M0 rules about 1.3–1.7 s, the M5 family about 1.1 times that, runs with recording about 1.2–1.3 times; drones about 4 s (E8's L0 measured anchors: warehouse vehicle 1.7 s, drone 4.3 s; local measurement below).
- Total 1.5 worker-hours (`e10_run.py sim --list`). **With 2 workers: about 0.75 hours (idle anchor), about 2.7 hours under load using E6's factor of 3.6**; on this machine at an average load of about 5, the try-out seeds measured about 35 worker-seconds per seed (19 runs), i.e. about 0.5 hours for 100 seeds (2 workers). Stop line 12 hours.
- Memory: several hundred MB per worker; command wrapper `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10`; before starting, `free -h` available ≥ 8 GB (`e10_run.py` reads `/proc/meminfo` and refuses to start if insufficient). Parallelism 2.
- Disk: the record files are about 9 MB per seed, about 0.9 GB in total, written in `results/e10/trace/` (not under version control).

## 9 What may not be said (and what each result may be written as)
- **It may not be described as "independent replication", "reproducing the analysis of the ROS 2 logs", "a new test of predictions", "a preregistered prediction confirmed" or "preregistered test"**: E10 is a regression check with the same code, the same scenario and new seeds; C1 and 6 variants already have results from the same simulation in E6 and E9; there is no retained evidence that the bands of C2–C5 and C7 were set before the smoke run (Section 5, Section 11); C2, C3, C4a are near-definitional. Suggested label for the paper: "descriptive check, bands set after a 30-seed try-out", not an unqualified pre-specified criterion.
- **L0 results may not be taken as evidence for L2**: the E7/E8 ROS 2 numbers are still labeled "logs lost, recomputed from summary tables".
- **C2, C3, C4a may not be taken as mechanism evidence**: a large angle, a large amplification and infeasibility of the pushed robot are all arithmetic consequences of "the pushed robot leaves the large circle and heads to the other side", whether or not a collision occurs, and a violation of the d_safe row can only happen at an infeasible tick. Only C1 (M5, M5A, M5C), C4b and C6 are discriminating.
- **E10 has no "outage off" arm, no single outage (E8 Part D), and no one-step counterfactual (§4.1 of the original log analysis)**: it may not be used to support "no collisions with outages off" in paper 3.2, nor to stand for the single-outage dose response or the one-step counterfactual of 4.2 paragraph 19; the causal part of E10 is only the whole-trajectory variants (C6).
- **Every variant that does not match its expected category must be written out one by one in B.4** (the analysis output `mismatched_variants`), and the corresponding sentence in the paper deleted or changed to "does not hold in simulation", whatever the label. If the mismatch is one of the six structural items, the sentence "not an artifact of the relaxation weight, the units, or the two-term rule; the relative weight decides the outcome" must be changed.
- The B.4 variants may not be written as design recommendations; the caps are comparisons, not recommended values. The variants hold only in this scenario and this outage model.
- "Causal" may not be claimed beyond what the variant experiments support: the step-by-step description (source row, angle, infeasibility) is description; causality is supported only by variant experiments in which "one component is changed, the whole trajectory is closed-loop, and the collision rate changes" (and only in simulation).
- The drone description may not be written as a verdict; drones have no criteria, and the dose bins (0.5/0.6 s) have not been converted to the drone's T_c, so they may not be quoted side by side with the warehouse-vehicle numbers.
- "No collisions" in 100 seeds may not be written as "will not collide": the 95% upper bound for 0/100 is about 3.6%.
- "Consistent with L2" does not mean "all numbers are the same": the criteria check only direction and band; quantities outside the band are reported as they are. When the M5 collision rate is above 0.77, report it as is (not a failure).
- Mapping from results to wording:
  - **Consistent with L2 (regression check)** → 4.1 and B.4 may be written as "in simulation (new seeds, same code), the descriptive numbers fall inside bands written in advance; the ROS 2 logs were not independently reproduced; code and seeds are public and anyone can rerun", and "cannot be rerun" may be changed to "the ROS 2 version cannot be rerun; the simulation version can".
  - **Partly consistent** → write only the items that passed; write the items that failed as "differs from the original analysis" and list the numbers; keep the sentence "the relative weight decides" only if all six structural items passed; name the mismatched variants one by one.
  - **Inconsistent** → the mechanism sentence of 4.1 is downgraded to "hypothesis, not consistent in simulation", the conclusion of B.4 keeps only what the simulation actually saw, and report to the author (**this applies only if C1 fails or only 3 or fewer of the six structural items are correct; a high M0 does not count**; stop and ask if the paper's direction may be overturned).
  - **Invalid** → write no verdict.

## 10 Execution and verdict

**Freeze (after the plan is final, before any real run, done only once)**: commit this file, the code and the tests; `git status --porcelain -- src experiments pyproject.toml docs/e10-plan.md tests/test_e10.py` is empty; `git tag e10-frozen`. `sim` refuses to start if it cannot find the tag, or if these paths differ between the tag and HEAD (`--allow-dirty` can override it, not recommended).

Before starting: `free -h` available ≥ 8 GB; `.venv/bin/python experiments/e10_run.py sim --list` shows 1900 runs, 0 done; `results/e10/` does not exist or is a resumption of this run.

```bash
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 \
    .venv/bin/python experiments/e10_run.py sim --workers 2
.venv/bin/python experiments/e10_analyze.py     # exit 0 = valid; writes results/e10/analysis.{md,json}
.venv/bin/python experiments/e10_figure.py      # draws the figure by the rule of Section 6
```
Resumable (rerun the original command); do not read the result columns of `results/e10/runs.csv` midway (and do not print results in the terminal). While it runs, do not modify or commit `src/` or `experiments/` (`code_sha` would change and the whole batch becomes invalid). Write the results report only after the verdict.

## 11 Disclosure: what the designer has seen and what the designer decided
- **Seen**: all verdict data of E5–E9, the original log analysis and the AI review scripts; the per-arm collision rates for amr N = 10 in E6 `main_runs.csv` and E9 `l0_runs.csv` (used for the priors in 5.1 and 5.2).
- **Smoke results (seen, may not be used for the verdict)**: to confirm that the code runs, warehouse-vehicle M0/M5/M5A/M5C were run on the try-out seeds 97000–97029 (30 seeds) and all 19 arms on 97000–97002. What was seen: M5 24/30 collisions (above the upper edge 0.77 of the band; the try-out seeds are not new seeds), M0 1/30, M5A and M5C 0/30; median amplification of the silent robot's row 2.04 m, median angle 161°, pushed robot infeasible before the collision 24/24, same-event infeasible fraction 0.61/0.60/0.67/0; median command component of the pushed robot toward the hit robot +1.28 m/s. All of these numbers fall inside the bands (except the M5 collision rate). **The bands of C1 and C6 were written before the smoke run and not changed afterward (the criteria strings of the smoke report can be compared); there is no retained evidence that the bands of C2–C5 and C7 were set before the smoke run, and the designer saw summary numbers of the same analysis on the 30 try-out seeds before fixing them**. The AI review used a resampling estimate (resampling 100 runs from the 30 try-out M5 runs, 2000 times): if the simulation behavior on the new seeds is the same as in the smoke run, C2–C4 and C7 almost surely pass, and the probability of an overall "replication" in the original sense is about 0.8–0.9. So E10 is a regression check with a prior, not a high-risk hypothesis test; new seeds and fixed definitions make it rerunnable, not more surprising.
- **Smoke results for the variants (run after the AI review, try-out seeds 97000–97029, 30 seeds, all 19 arms, also seen)**: the categories of all 13 variants agree with expectation (cap12 reduced 9/30, cap09 1/30, rho1 25/30, weighted 0/30, etc.); with the new verdict logic the result is `partly_consistent`, the only reason being that there are only 24 M5 collision runs, below the information guard (30), so the mechanism items are marked "uninformative". These also may not be used for the verdict.
- **Decided by the designer (may be overturned)**: 100 seeds; the widths of the bands (± 2 SE, ± 0.5 m, etc.); the thresholds of C3b and C4b are new; the caps use `margin_cap`; drones are descriptive only; how the verdict labels are split (5.3); `cap12` is the expected closest-to-the-line item, which is why C6b allows 1 mismatch.
- Indicators of E9 such as `crowded_end` for warehouse vehicles and drones are not in E10.

### Changes after the AI review (2026-12-01, before the freeze, all 5 must-fix items upheld and made, 2 suggestions adopted)
1. **(Must-fix M1) The origin of the bands is stated truthfully**: Section 5 "Who set them and when" and the paragraph above in this section separate C1, C6 (with retained evidence) from C2–C5, C7 (without); Section 9 adds "may not be described as a preregistered prediction confirmed / preregistered test" and suggests a label for the paper; the resampling estimate of the overall pass probability (0.8–0.9, for the version before the changes; after the changes C1a is relaxed and C6 tightened, so the probability changes only slightly and was not re-estimated) is added.
2. **(Must-fix M2) Label renaming**: "replication / partial replication / no replication" → "consistent with L2 (regression check) / partly consistent / inconsistent" (`consistent` / `partly_consistent` / `inconsistent`), the rewriting permissions of Section 9 are rewritten accordingly, with a prohibition added (may not be described as independent replication or a new test of predictions); also added "E10 has no outage-off arm, single outage or one-step counterfactual".
3. **(Must-fix M3) C1a changed to a one-sided lower bound (≥ 0.57)**: more collisions than expected is not a failure, and values above 0.77 are only reported; **this change was made after seeing the smoke result 24/30 (0.80, outside the original two-sided band 0.57–0.77)**, not written in advance. The M0 collision rate (originally C1b) becomes the baseline sanity check S0, reported only, not part of the verdict, and cannot lead to "may overturn the paper's direction".
4. **(Must-fix M4) C6**: oneA and nodbl are added to the structural set (six in all, must all be correct); the other seven allow 1 mismatch; the analysis output and report list every variant that does not match expectation; Section 9 requires writing them out one by one in B.4 and deleting or changing the corresponding sentences of the paper.
5. **(Must-fix M5) Invalid means no verdict**: when validation fails, `verdict` is always `invalid` and the report does not print the verdict table (`tests/test_e10.py::test_invalid_batch_gives_no_verdict`).
6. **(Suggestion R-S1)**: C2, C3, C4a are marked near-definitional and descriptive in the plan (the annotations of the 5.1 table), in the analysis output (`[near-definitional]`) and in Section 9; smoke comparison numbers for non-collision episodes were added to the table.
7. **(Suggestion R-S5) Mechanism figure**: one panel added: a scatter of (amplification of the silent robot's row, included angle) for all M5 collision runs in the batch with the median, marking the selected run, so that readers can see whether it is representative (a display rule, not affecting the criteria).
8. Other small items (R-S3, R-S4, R-S7): "13 variants" rewritten as "B9's 12 variants plus M5C"; the recorder test adds a with/without-recording comparison over whole runs (M0, M5C, drone M5A); a note that the outage generator is the same; C7 field annotated that the original was episodes and E10 counts runs; the drone summary annotated that units are not converted.
9. Not adopted / not done: R-S6 (one-step counterfactual) was not added and is listed under "E10 has no" in Section 9; the overall pass probability was not re-estimated.

## 12 Related files
- Plan: this file. Execution: `experiments/e10_run.py` (`sim`, `smoke`). Analysis: `experiments/e10_analyze.py`. Figure: `experiments/e10_figure.py`. Tests: `tests/test_e10.py`.
- Outputs (not under version control): `results/e10/runs.csv`, `results/e10/trace/*.npz`, `results/e10/analysis.{md,json}`, `episodes_M5.csv`, `anatomy_M5.csv`, `fig_mechanism.{png,pdf}`; smoke outputs are not distributed (try-out seeds only).
- The original analysis used for comparison: the original ROS 2 log analysis (not distributed), `experiments/e7_mechanism.py`, `experiments/redteam_e7/rt_cl.py`; paper Sections 4.1, 4.2 and Appendix B.4.
