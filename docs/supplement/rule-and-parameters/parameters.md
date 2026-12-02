# Parameters (B.2, Tables B3 and B4)

**B.2 Parameters.** Table B3 gives the platform parameters and the scenario geometry that follow from them, Table B4 the channel, outage, solver and ROS 2 settings. The robot sizes, the clearance margins, the wireless delay and loss, and the outage model are assumptions chosen to be plausible, not measurements of a particular robot or network. Hand-entered parameters carry the file and line they were read from in the comment under each table.

**Table B3.** Platform parameters and scenario geometry.

<!-- BEGIN table B3 -->
| Quantity | Warehouse robot | Drone |
|:---|---:|---:|
| Body radius r_body (m) | 0.54 | 0.07 |
| Clearance margin (m) | 0.22 | 0.16 |
| Safety distance d_s = 2 r_body + margin (m) | 1.30 | 0.30 |
| Body contact distance 2 r_body (m) | 1.08 | 0.14 |
| Body contact as share of d_s | 83% | 47% |
| Top speed v_max (m/s) | 1.5 | 3.0 |
| Control period T_c (ms) | 50 | 20 |
| Barrier gain gamma = 2.5 v_max / d_s (1/s) | 2.885 | 25.000 |
| A_max = 2 T_c (ms) | 100 | 40 |
| A_cap = 5 A_max (ms) | 500 | 200 |
| Communication radius (m) | 10.40 | 2.40 |
| Gathering start square, 10 robots (m) | 14.93 | 3.45 |
| Minimum start separation (m) | 1.95 | 0.45 |
| Gathering controller: consensus gain (1/s) | 0.192 | 0.833 |
| Go-to controller gain (1/s), passing scenarios and tight formation | 1.5 | 1.5 |

Run lengths (simulated seconds; the ROS 2 runs use the same lengths):

| Scenario | Run length, warehouse (s) | Run length, drone (s) |
|:---|---:|---:|
| gathering, 5 robots | 20.0 | 20.0 |
| gathering, 10 robots | 20.0 | 20.0 |
| gathering, 20 robots | 26.7 | 20.0 |
| tight formation, 10 robots | 20.0 | 20.0 |
| swap, 10 robots | 12.4 | 3.2 |
| crossing, 10 robots | 12.4 | 3.2 |
| corridors, 10 robots | 12.4 | 3.2 |

<!-- src: experiments/paper_tables.py::table_b1_platform; inputs: experiments/motivation_lib.py, src/mrdc/scenarios.py (make_scenario), experiments/e5_run.py, parameter sources, file:line: Body radius r_body (m) = motivation_lib.py:39,42 (assumed: circumscribed radius of a 0.9 x 0.6 m footprint; Crazyflie-class plus guard); Clearance margin (m) = motivation_lib.py:39,42 (assumed planner clearance); Safety distance d_s = 2 r_body + margin (m) = motivation_lib.py:45; Body contact distance 2 r_body (m) = derived; Body contact as share of d_s = derived; Top speed v_max (m/s) = motivation_lib.py:39,42; Control period T_c (ms) = motivation_lib.py:39,42; Barrier gain gamma = 2.5 v_max / d_s (1/s) = motivation_lib.py:47; A_max = 2 T_c (ms) = e5_run.py:74-76 (convention); A_cap = 5 A_max (ms) = e5_run.py:79-80 (convention); Communication radius (m) = scenarios.py:166 (8 d_s); Gathering start square, 10 robots (m) = scenarios.py:174-177; Minimum start separation (m) = scenarios.py:179 (1.5 d_s); Gathering controller: consensus gain (1/s) = scenarios.py:24,176-178 (0.5 x 0.5 / d_s); Go-to controller gain (1/s), passing scenarios and tight formation = scenarios.py:51 (not scaled with d_s); swirl 0.6 rad except crossing and corridors (0) -->
<!-- END table B3 -->

**Table B4.** Channel, outage, solver and ROS 2 settings.

<!-- BEGIN table B4 -->
| Item | Value |
|:---|:---|
| Simulation time step | 1 ms |
| Control phase of each robot | uniform random in [0, T_c), fixed by the seed |
| Message delay | sum of two log-normal delays: median 1 ms, sigma 0.5 (local transport) and median 3.5 ms, sigma 0.9 (assumed wireless link) |
| Random message loss | 1% Bernoulli per message (assumed) |
| Outage model | per robot, alternating good and bad states with exponential durations; mean bad 0.3 s, long-run bad share 2% (mean good 14.7 s); while a robot is bad it neither sends nor receives; assumed, not measured |
| Single outage (ROS 2 outage-length experiment) | robot (seed mod 10) is cut off from t = 8.0 s for D = 0.5, 0.6 or 0.8 s; no other outage |
| Ages before 0.5 s | ignored in age statistics (start-up) |
| Slack weight rho (both relaxations) | 1e4, one fixed value, not tuned (Table B9 replays rho = 1) |
| Barrier function | h = squared distance between the two robots minus d squared; linear class-K function alpha(h) = gamma h; each robot takes half of the pair budget (factor 1/2) |
| Command bound | each velocity component at most v_max / sqrt(2) in absolute value |
| QP solver | quadprog (qpsolvers 4.13.0, quadprog 0.1.13 in the recorded robot-count study runs; earlier result tables do not record package versions, and a spot check of 27 and 21 rows on two machines with different numpy and scipy versions was bit-for-bit identical) |
| ROS 2 | one process per robot, QoS RELIABLE, injected outages dropped at the nodes by the same outage table as the simulation; all processes on one computer; a start-up handshake delays the start until every process has heard every other (runs in which a link stayed dead were discarded and repeated) |

<!-- src: experiments/paper_tables.py::table_b2_constants; inputs: src/mrdc/e5_channels.py, src/mrdc/controllers/cbf.py, experiments/e5_run.py, experiments/e8_run.py, parameter sources, file:line: Simulation time step = e5_run.py:64 (DT_SIM); Control phase of each robot = e5_channels.py:262; Message delay = e5_channels.py:242; Random message loss = e5_channels.py:243; Outage model = e5_channels.py:244, 46-72; Single outage (ROS 2 outage-length experiment) = e8_run.py:56-57; e5_channels.py:75; Ages before 0.5 s = e5_run.py:68; Slack weight rho (both relaxations) = cbf.py:401; cbf_e6.py:125; Barrier function = cbf.py:403, 444-465; Command bound = cbf.py:509; QP solver = results/e9/l0_runs.csv; e5-results.md section 1; e6-results.md section 1; ROS 2 = common.py:46,136-150 -->
<!-- END table B4 -->
