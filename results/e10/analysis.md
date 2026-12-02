# E10 analysis (real seeds)

validity: ok []

## Verdict: consistent  (mechanism informative: True)

This is a same-code, same-scenario, new-seed consistency check against the lost ROS 2 analysis, not an independent reproduction and not a new prediction test. Only C1 (M5, M5A, M5C), C4 (same event) and C6 discriminate; C2, C3 and the unsolvable share of C4 are near-definitional (descriptive).

| group | item | observed | expected | pass |
|---|---|---|---|---|
| C1 | M5 collision rate (one-sided: the failure appears) | 0.670 | >= 0.57 | True  |
| C1 | M5A collision rate | 0.000 | <= 0.02 | True  |
| C1 | M5C collision rate | 0.000 | <= 0.02 | True  |
| S0 (secondary) [near-definitional] | baseline sanity: M0 collision rate (never changes the verdict) | 0.040 | <= 0.1 | True  |
| C2 [near-definitional] | source amplification, median over collision runs [m] | 2.061 | in (1.6, 2.6) (orig 2.1) | True near-definitional: descriptive, not evidence for the mechanism |
| C2 [near-definitional] | share of collision runs with amplification >= 1.0 m | 1.000 | >= 0.85 (orig 20/20) | True near-definitional: descriptive, not evidence for the mechanism |
| C3 [near-definitional] | angle silent-partner at the pushed robot, median over collision segments [deg] | 162.236 | >= 135.0 (orig 163) | True near-definitional: descriptive, not evidence for the mechanism |
| C3 [near-definitional] | share of collision segments with angle > 90 deg | 0.949 | >= 0.75 | True near-definitional: descriptive, not evidence for the mechanism |
| C4 [near-definitional] | pushed robot unsolvable in the 0.5 s before contact (share of collision runs) | 1.000 | >= 0.9 (orig 20/20) | True near-definitional: a violated d_safe row can only happen at an unsolvable tick |
| C4 | same event, pushed robot unsolvable share: M5 / M5A / M5C / M0 | [0.647, 0.640, 0.683, 0.000] | M5, M5A, M5C >= 0.4 and within 0.2 of M5; M0 <= 0.1 (orig 0.61/0.63/0.63/0) | True the discriminating part: unsolvable but no collision under the remedies |
| C5 (secondary) | collision share of segments by source max age: >=0.6 s / <0.5 s | [0.125, 0.005] | >= 0.1 and <= 0.03 (orig 0.17 / 0.006) | True cut points were chosen post hoc in the original |
| C7 (secondary) [near-definitional] | silent robot still silent or ended <= 0.1 s before contact | 0.985 | >= 0.85 (orig 52/53 segments) | True  |
| C7 (secondary) [near-definitional] | pushed robot itself not silent | 1.000 | >= 0.85 (orig 0/53 segments silent; E10 counts runs) | True  |
| C7 (secondary) [near-definitional] | command toward the partner: share > 0 / median [m/s] | [1.000, 1.345] | >= 0.9 and median in (0.8, 1.6) (orig 20/20, +1.22) | True  |
| C7 (secondary) [near-definitional] | collision runs with a push episode on the colliding pair | 1.000 | >= 0.9 | True  |
| C6 | structural variants as predicted (weighted, M5A, rho1, norm, oneA, nodbl) | 6 | 6 of 6 | True mismatches: none |
| C6 | other variants as predicted | 7 | >= 6 of 7 | True mismatches: none |
| C6 | cap ordering: largest decrease when the cap is loosened | 0.010 | <= 0.05 | True  |

## collision rate by arm (amr-rendezvous, body contact)

| arm | n | collided | rate | ci_lo | ci_hi | below_083 | min_dist_min | min_dist_median | n_infeasible_mean | class | predicted | match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 100 | 4 | 0.040 | 0.016 | 0.098 | 0.040 | 0.433 | 1.298 | 8.360 | eliminated |  |  |
| M5 | 100 | 67 | 0.670 | 0.573 | 0.754 | 0.670 | 0.801 | 1.027 | 484.350 | not_fixed |  |  |
| M5A | 100 | 0 | 0.000 | 0.000 | 0.037 | 0.000 | 1.268 | 1.349 | 467.220 | eliminated | E | True |
| M5C | 100 | 0 | 0.000 | 0.000 | 0.037 | 0.000 | 1.358 | 1.375 | 586.170 | eliminated | E | True |
| cap03 | 100 | 1 | 0.010 | 0.002 | 0.054 | 0.010 | 0.877 | 1.342 | 402.540 | eliminated | E | True |
| cap06 | 100 | 0 | 0.000 | 0.000 | 0.037 | 0.000 | 1.141 | 1.276 | 395.520 | eliminated | E | True |
| cap09 | 100 | 1 | 0.010 | 0.002 | 0.054 | 0.010 | 0.997 | 1.207 | 405.590 | eliminated | E | True |
| cap12 | 100 | 34 | 0.340 | 0.255 | 0.437 | 0.330 | 0.824 | 1.118 | 425.530 | reduced | N | True |
| cap15 | 100 | 57 | 0.570 | 0.472 | 0.663 | 0.570 | 0.621 | 1.050 | 445.450 | not_fixed | N | True |
| nodbl | 100 | 30 | 0.300 | 0.219 | 0.396 | 0.300 | 0.652 | 1.170 | 403.150 | reduced | N | True |
| norm | 100 | 38 | 0.380 | 0.291 | 0.478 | 0.370 | 0.891 | 1.097 | 478.040 | not_fixed | N | True |
| oneA | 100 | 46 | 0.460 | 0.366 | 0.557 | 0.460 | 0.596 | 1.117 | 454.760 | not_fixed | N | True |
| rho1 | 100 | 82 | 0.820 | 0.733 | 0.883 | 0.800 | 0.784 | 0.982 | 822.530 | not_fixed | N | True |
| sym | 100 | 61 | 0.610 | 0.512 | 0.700 | 0.610 | 0.832 | 1.028 | 549.190 | not_fixed | N | True |
| weighted | 100 | 0 | 0.000 | 0.000 | 0.037 | 0.000 | 1.260 | 1.343 | 478.420 | eliminated | E | True |

## same pair, same window, other arms (worst push episode of each M5 run)

| arm | n | depth_median | depth_min | max_A_median | infeasible_frac_median | max_viol_base_median |
|---|---|---|---|---|---|---|
| M0 | 100.000 | 1.300 | 1.300 | 0.786 | 0.000 | 0.000 |
| M5 | 100.000 | 1.027 | 0.801 | 0.786 | 0.647 | 3.516 |
| M5A | 100.000 | 1.359 | 1.313 | 0.786 | 0.640 | 0.000 |
| M5C | 100.000 | 1.382 | 1.375 | 0.786 | 0.683 | 0.000 |

## last 2 s before first contact, pushed (p) and hit (q) robot, median over M5 collision runs

| offset | p_A | p_rad | p_infeasible | p_speed | p_viol_base | d_true | q_A | q_rad | q_infeasible | q_speed | q_viol_base |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -2.0 | 0.029 | 1.375 | 0.000 | 0.060 | 0.000 | 1.422 | 0.032 | 1.375 | 0.000 | 0.060 | 0.000 |
| -1.0 | 0.031 | 1.375 | 0.000 | 0.076 | 0.000 | 1.399 | 0.032 | 1.375 | 0.000 | 0.062 | 0.000 |
| -0.5 | 0.028 | 1.375 | 1.000 | 0.301 | 0.226 | 1.392 | 0.031 | 1.375 | 0.000 | 0.066 | 0.000 |
| -0.25 | 0.026 | 1.375 | 1.000 | 0.929 | 2.262 | 1.290 | 0.032 | 1.375 | 0.000 | 0.149 | 0.000 |
| -0.1 | 0.028 | 1.375 | 1.000 | 1.266 | 3.290 | 1.165 | 0.031 | 1.375 | 0.000 | 0.348 | 0.000 |
| 0.0 | 0.026 | 1.375 | 1.000 | 1.344 | 3.515 | 1.079 | 0.032 | 1.375 | 0.000 | 0.597 | 0.000 |

## collision rate by arm (drone-rendezvous; 'collided' = body contact 0.14 m)

| arm | n | collided | rate | ci_lo | ci_hi | below_083 | min_dist_min | min_dist_median | n_infeasible_mean |
|---|---|---|---|---|---|---|---|---|---|
| M0 | 100.000 | 3.000 | 0.030 | 0.010 | 0.085 | 0.100 | 0.061 | 0.286 | 1024.210 |
| M5 | 100.000 | 10.000 | 0.100 | 0.055 | 0.174 | 1.000 | 0.040 | 0.193 | 2164.350 |
| M5A | 100.000 | 0.000 | 0.000 | 0.000 | 0.037 | 0.000 | 0.262 | 0.312 | 2187.390 |
| M5C | 100.000 | 0.000 | 0.000 | 0.000 | 0.037 | 0.000 | 0.347 | 0.360 | 3668.960 |

## below 0.83 d_safe by arm (drone-rendezvous)

| arm | mean | size |
|---|---|---|
| M0 | 0.100 | 100.000 |
| M5 | 1.000 | 100.000 |
| M5A | 0.000 | 100.000 |
| M5C | 0.000 | 100.000 |

## summary numbers

```
{
 "n_m5_runs": 100,
 "n_collision_runs": 67,
 "push_episode_share": 1.0,
 "pusher_infeasible_share": 1.0,
 "pusher_infeasible_frac_median": 1.0,
 "n_with_episode": 67,
 "src_excess_median": 2.060535430908203,
 "src_excess_range": [
  1.6084790229797363,
  3.8477752208709717
 ],
 "src_excess_ge1_share": 1.0,
 "dom_excess_median": 2.049609661102295,
 "u_close_median": 1.3449368401720756,
 "u_close_pos_share": 1.0,
 "pushed_not_silent_share": 1.0,
 "silent_share": 0.9850746268656716,
 "silent_ongoing_share": 0.746268656716418,
 "push_viol_median": 3.6384994983673096,
 "n_segments": 2224,
 "n_collision_segments": 136,
 "angle_median": 162.23581127886928,
 "angle_share_gt90": 0.9485294117647058,
 "dose": {
  "n_hi": 1029,
  "n_lo": 919,
  "share_hi": 0.12536443148688048,
  "share_lo": 0.00544069640914037
 },
 "pushed_silent_collision_segments": 0,
 "same_event": {
  "M0": {
   "n": 100,
   "infeasible_frac_median": 0.0,
   "depth_median": 1.3000006079673767,
   "depth_min": 1.2999999523162842,
   "below_contact": 0,
   "max_A_median": 0.7857236862182617,
   "max_viol_base_median": 0.0
  },
  "M5": {
   "n": 100,
   "infeasible_frac_median": 0.6469049694856146,
   "depth_median": 1.0265445709228516,
   "depth_min": 0.800939679145813,
   "below_contact": 67,
   "max_A_median": 0.7857236862182617,
   "max_viol_base_median": 3.516257643699646
  },
  "M5A": {
   "n": 100,
   "infeasible_frac_median": 0.64,
   "depth_median": 1.359144926071167,
   "depth_min": 1.3130892515182495,
   "below_contact": 0,
   "max_A_median": 0.7857236862182617,
   "max_viol_base_median": 2.4424906541753444e-15
  },
  "M5C": {
   "n": 100,
   "infeasible_frac_median": 0.6829268292682927,
   "depth_median": 1.3823694586753845,
   "depth_min": 1.3750056028366089,
   "below_contact": 0,
   "max_A_median": 0.7857236862182617,
   "max_viol_base_median": 0.0
  }
 }
}
```
