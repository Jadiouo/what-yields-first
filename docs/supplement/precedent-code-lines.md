# Precedent: code lines and the size of the outages against published bounds

Supports Section 2.3 and Section 2.4 of the paper. Every entry names a repository commit, a file and line numbers; quotes are under 15 words. The slack in each package is expressed in the unit of the user's barrier function (the right-hand side of the constraint), not in a fixed unit: the squared-distance form used in the paper is our choice, not a default of these packages.

## 1 Open-source filters: one slack per constraint, same weight, no normalisation

### cbfpy (`danielpmorton/cbfpy`, commit `0ab24ecd431ca151a80cd7e4f2a5d3967e1c4b5a`)

| Question | Answer | File : lines and quote |
|---|---|---|
| One slack or one per constraint? | One per constraint; the penalty is the same for every CBF constraint (default 1e3; control-limit constraints use a separate 1e5) | `cbfpy/config/cbf_config.py` L258-275: `self.cbf_relaxation_penalty * np.ones(self.num_cbf)` (L266, L273); default at L98-100 |
| Normalised? | No. The QP is `Gx <= h` with `G = -Lg h` and `h = alpha(h) + Lf h`; no row-norm or unit scaling | `cbfpy/cbfs/cbf.py` L311 (`G = -self.Lgh(z, ...)`), L333 (`h = self.alpha(hz, ...) + lfh`) |
| How the penalty reaches the solver | `qpax.solve_qp_elastic_primal(..., penalty=jnp.asarray(self.constraint_relaxation_penalties), ...)` | `cbfpy/cbfs/cbf.py` L183-189 |
| Unit of the slack | That of the user's barrier; the point-robot example writes it as a distance (metres), so the slack is in m/s | `cbfpy/examples/point_robot_obstacle_demo.py` L63-82, L90-91 (`return 3 * h`) |
| Safety guaranteed under relaxation? | No, stated in the documentation | `cbf_config.py` L31-33: "safety is not guaranteed" |

The slack form itself (`t >= 0`, `Gx <= h + t`, cost `rho * 1^T t`) comes from the qpax documentation (the qpax documentation, qpax HEAD `a5721f8`, 2026-07-24), which may differ from the version cbfpy pins.

### CBFkit (`bardhh/cbfkit`, commit `29f887fd2d40ce3ca232e9b77428b7ab613588d8`)

| Question | Answer | File : lines and quote |
|---|---|---|
| One slack or one per constraint? | One per CBF constraint, same penalty | `src/cbfkit/controllers/cbf_clf/generate_constraints/_constraint_core.py` L118 (`-scale_cbf * jnp.eye(n_bfs)`); `cbf_clf_qp_generator.py` L243 (`weight_cbf * jnp.ones((n_bfs,))`) |
| Defaults | `relaxable_cbf = False`; `slack_penalty_cbf = 2e3`; slack upper bound 1e4 | `src/cbfkit/utils/user_types/callables.py` L189, L193; `cbf_clf_qp_generator.py` L85, L89, L201-204 |
| Normalised? | No. `scale_cbf` defaults to 1.0 and the code states that no variable transformation is applied | `_constraint_core.py` L86 (`scale_cbf = kwargs.get("scale_cbf", 1.0)`); `cbf_clf_qp_generator.py` L217-248 |
| Unit of the slack | That of the user's barrier; the examples differ (for instance `examples/single_integrator/risk_aware_comparison/barrier.py` L14-15 is dimensionless) | as above |
| When infeasible | The batched wrapper returns NaN by default and states that no fallback is automatically a safe control | `src/cbfkit/wrappers/batched.py` L30-33 |

### CoDe-CBF (`Vishal442005/CoDe-CBF`, commit `f3e2f5f`, unreviewed repository)

One slack shared by all neighbours: `P = diag([1, 1, 1, 2*rho_slack])`, and the same variable appears in every neighbour constraint (`src/code_cbf/cbf_qp_filter.py` L48, L82-98). This differs from the per-constraint slack of cbfpy and CBFkit and is not mixed with it in the paper.

## 2 Robotarium stops the whole team

| Platform | Commit | File : lines | Quote |
|---|---|---|---|
| Python | `2b1b6136a242c164e53081b794ebf10d904cbaae` | `rps/utilities/barrier_certificates.py` L111 (one joint QP for all robots; constraints L50-66), L113-115; the boundary variant L222-226 and the unicycle variants L260-264, L310-314 | "QP failed. Commanding zero velocities." followed by `return np.zeros((2, N))` for all N robots |
| MATLAB | `e574a3d9e8f3525997dca56ec180f895ed94f76c` | `utilities/barrier_certificates/create_si_barrier_certificate.m` L131 (joint `quadprog`), L133-140 | "we stop all robots rather than commanding an unsafe velocity"; `dx = zeros(2, N)` |

## 3 The outages against the bounds that published designs assume

| Source | Bound | Where |
|---|---|---|
| Capelli et al. 2021 (arXiv:2103.12614) | injected delay at most 0.05 s and 0.1 s | Table II, "Delay max [s]" |
| Usevitch and Panagou 2023 (arXiv:2102.05014) | two-update interval bound `Gamma + 2 delta_max`; 0.13 s in the example with `Gamma` = 0.07 s and `delta_max` = 0.03 s | Section V, Theorem 3 |
| Book and Bradley 2026 (arXiv:2610.22198) | heartbeat T = 5 s, justified by the longest time after which a link is taken as lost in deployment data | Table I (Section V); Eq. (20) and the text around it |
| Breeden et al. 2024 (arXiv:2403.03663) | maximum measurement interval of 360 s (impulsive case) to hours (continuous case); a satellite case study, so the time scale is not comparable and it is not used in the comparison | Fig. 3 caption, Section V |

Our outages: each robot has a two-state link with exponentially distributed outages, mean 0.3 s, about 2 percent of the time (`src/mrdc/e5_channels.py` L244 and L46-56); the forced single outages on ROS 2 last 0.5, 0.6 and 0.8 s. Ratio to the delay bounds: 0.5 s / 0.13 s is about 4 and 0.8 s / 0.05 s is 16, hence "four to sixteen times". Against the heartbeat: 0.8 s / 5 s is about 1/6. The age of the data when contact began was about one second in the simulated mechanism check (median of the source-constraint age over the 136 collision episodes, 0.96 s; `results/e10/episodes_M5.csv`), also well inside 5 s.

We do not infer that a bounded design fails: the reachable-set margin of Book and Bradley grows with the square of the age, not linearly as ours does, and the designs differ in other respects.

## 4 Where the figure and the mechanism-check details are recorded

The rule that picks the run drawn in Fig. 3 (the first warehouse run in seed order that ended in body contact) and the statement that the bands of the mechanism check were fixed after a 30-run try-out are recorded in `e10/results-en.md` (Section 4 on the figure and Section 7 on limitations and disclosure) and `e10/plan-en.md` (Section 9, what may not be said, that is, the limits on what the check can support). The full figure with all panels is `e10/fig_e10_mechanism.png`.
