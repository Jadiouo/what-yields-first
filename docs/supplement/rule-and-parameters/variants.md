# The variants used for diagnosis (B.3, Table B5)

**B.3 The variants used for diagnosis.** *Caps.* The cap $c$ is 0.9 and 1.2 m for warehouse robots (0.69 and 0.92 safety distances); in the robot-count study the same two multiples of the safety distance are applied to drones (0.208 and 0.277 m). The two sizes do not respond alike to the same multiple, because the added distance in a normal run is about 0.10 safety distances for warehouse robots and about 0.43 for drones (an estimate from the measured ages; inference) <!-- src: docs/e9-plan.md section 2.4 -->, so the caps cannot be compared across sizes. The caps are controls, not design advice. *Uniform enlargement.* Every neighbour gets the same extra distance. A quarter, a half and one safety distance showed no detectable increase in closeness for either size, but at one safety distance most runs made no progress (17 percent of warehouse and 22 percent of drone runs completed), so that absence is not safety (Table B6). The matched variant of the discovery study (Table B7) was sized to the age-aware margin's average progress loss; for drone gathering the calibration failed (Table B5). *Single-robot circles.* One robot (seed modulo ten) has all its constraints enlarged by 0.7, 1.0, 1.5 or 2.5 safety distances, either for the whole run or for 0.8 s from t = 8.0 s, when the group has bunched; data age plays no role. Table B6 gives the results. For warehouse robots the smallest late enlargement raised the share too close only to 19 percent, the three larger ones to 83 to 91 percent; for drones all four raised it to 83 percent or more. Counted by body contact the drone effect is weaker (10, 16, 18 and 26 percent against 9 percent). The circle from the start left the shares unchanged, but that robot had no neighbours at t = 8 s (median 0 against 3), so the two arms differ in where the robot is as well as when its circle grows. *Formation spacing.* The target spacing of 0.8 safety distances was picked by a fixed rule on the baseline filter alone (Table B8).

**Table B5.** The variants: extra distance for each size.

<!-- BEGIN table B5 -->
| Arm | Meaning | Multiple of d_s | Warehouse (m) | Drone (m) |
|:---|:---|---:|---:|---:|
| uniform +0.25 d_s | every neighbour gets the same extra distance; original rule otherwise | 0.250 | 0.325 | 0.075 |
| uniform +0.5 d_s | every neighbour gets the same extra distance; original rule otherwise | 0.500 | 0.650 | 0.150 |
| uniform +1 d_s | every neighbour gets the same extra distance; original rule otherwise | 1.000 | 1.300 | 0.300 |
| one robot, whole run, +0.7 d_s | one robot (seed mod 10): all constraints involving it enlarged for the whole run | 0.700 | 0.910 | 0.210 |
| one robot, whole run, +1 d_s | one robot (seed mod 10): all constraints involving it enlarged for the whole run | 1.000 | 1.300 | 0.300 |
| one robot, whole run, +1.5 d_s | one robot (seed mod 10): all constraints involving it enlarged for the whole run | 1.500 | 1.950 | 0.450 |
| one robot, whole run, +2.5 d_s | one robot (seed mod 10): all constraints involving it enlarged for the whole run | 2.500 | 3.250 | 0.750 |
| one robot, late, +0.7 d_s | same robot and amounts, but only for 8.0 <= t < 8.8 s | 0.700 | 0.910 | 0.210 |
| one robot, late, +1 d_s | same robot and amounts, but only for 8.0 <= t < 8.8 s | 1.000 | 1.300 | 0.300 |
| one robot, late, +1.5 d_s | same robot and amounts, but only for 8.0 <= t < 8.8 s | 1.500 | 1.950 | 0.450 |
| one robot, late, +2.5 d_s | same robot and amounts, but only for 8.0 <= t < 8.8 s | 2.500 | 3.250 | 0.750 |
| age-aware, cap 0.69 d_s | age-aware margin with the added distance capped | 0.692 | 0.900 | 0.208 |
| age-aware, cap 0.92 d_s | age-aware margin with the added distance capped | 0.923 | 1.200 | 0.277 |
| age-aware, cap 0.9 m / 1.2 m (ROS 2 and simulation twin) | same cap, warehouse robots only | 0.692 / 0.923 | 0.9 / 1.2 | - |
| matched uniform enlargement | every neighbour gets one fixed extra distance, sized to match the age-aware margin's average progress loss; warehouse 0.325 m in all cells, drone 0.075 m in passing and 0.149 m in gathering (calibration failed there) | 0.250 / 0.498 | 0.325 | 0.149 |

<!-- src: experiments/paper_tables.py::table_b4_variants; inputs: results/e9/l0_runs.csv (columns arm_kind, arm_mult, extra_m), results/e5/frozen.json (delta_DM5), experiments/e8_run.py:58 -->
<!-- END table B5 -->
