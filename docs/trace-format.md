# Trace format (`mrdc-trace-1`)

A trace records what a network did, per directed link, so the simulator can replay it
(`mrdc.comm.ReplayChannel`, RQ2 in the project plan, not distributed). Code: `src/mrdc/trace.py` (`Trace.load/save`).
Producer for the Phase-0 pilot: `experiments/pilot_to_trace.py`.

A trace is one `.npz` file (`numpy.savez_compressed`, no pickles):

| key | shape / dtype | meaning |
|---|---|---|
| `format` | str | must be `mrdc-trace-1` |
| `delay_s` | `(T, N, N)` float | one-way delay in seconds, indexed `[t, src, dst]`. **NaN = sent but never received.** Diagonal unused (NaN). |
| `period_s` | float | nominal time between message indices (0.05 s for the 20 Hz pilot) |
| `send_t_s` | `(N, T)` float, optional | actual publish time of message `t` of sender `src`, seconds since trace start |
| `meta_json` | str (JSON) | free-form provenance: source file, QoS, CPU busy, load average, ... |

## Conventions

* **Index order is `[t, src, dst]` (sender first).** The simulator's channels use
  `[receiver, sender]`; `ReplayChannel` transposes once. A test replays an asymmetric
  trace to guard this.
* **Delay = application-to-application**: publish call to subscriber callback, one clock.
  A trace taken on several machines must have its clock offset removed before saving.
  Negative delays are rejected on load.
* **Message index `t`** is the t-th message the sender published inside the measurement
  window (warm-up and the last second removed). If the publisher's timer skipped periods,
  index `t` is no longer exactly `t * period_s` after the start; the true times are in
  `send_t_s` (the data an R3 replay needs).
* **Loss** is NaN, not a separate array, so delay and loss stay aligned per message.

## How a trace is replayed

R-levels of the project plan (not distributed), section 2:

* **R1, marginal** (`marginal_channel(trace, n)`): each directed link draws i.i.d. from its
  own empirical delays, and drops with its own loss fraction. Keeps each link's marginal, destroys
  time order.
* **R2, trace replay** (`ReplayChannel(trace)`): a message that robot `j` sends to `i` at the
  (continuous) simulation time `t` takes the trace delay
  `delay_s[round(t / period_s) + start, robots[j], robots[i]]`, **as the raw value in seconds**
  (2.3 ms stays 2.3 ms; it is added to the continuous send time and is not rounded to a step).
  The receiver sees the message at its first control instant at or after `t + delay`
  (see "Time model" below). Keeps the autocorrelation of each link and the correlation across
  links at the same instant. After the last index the trace loops (`end="loop"`), holds
  (`"hold"`) or raises (`"error"`). A simulation with more robots than the trace has cannot be
  replayed (raises): inventing links would be R1.
* `Trace.scaled(k)` multiplies every delay by `k` (loss unchanged): a what-if for a heavier-loaded
  system (shape, autocorrelation and cross-link correlation kept, scale moved). It is not a
  measurement of a loaded system and must be reported as a what-if.

## Time model

Simulation time is continuous (the project plan (not distributed), section 3): robots publish and control at their own
instants `phase_i + k * T_c`, a message arrives at `send_time + delay`, and a robot only uses what
has arrived by its control instant. Consequences for reading a replay:

* With **synchronous** control clocks (all phases 0) every delay in `(0, T_c]` gives the same
  information age `T_c`; with **unsynchronised** clocks (random phases, as for ROS 2 timers) the age
  is `delay + U(0, T_c)`, so sub-period delays matter. Use random phases when comparing with ROS 2.
* The trace itself has no notion of the simulator's control phase: its `send_t_s` (R3 data) is
  not used by R1/R2.
* **R3, callback-time replay** (`ReplayChannel(trace, mode="R3")`): **interface only, raises
  `NotImplementedError`.** It would additionally publish each robot at its recorded
  `send_t_s` (timer phase and skipped periods) and quantise receipt to recorded callback times. The format
  already stores `send_t_s`; receive callback times can be recomputed as `send_t_s + delay_s`.

## Known limitations

* The replay is open loop: the trace was produced while the real controllers ran (and loaded the
  machine); replaying it in a simulation with a different compute load does not reproduce that
  feedback (project plan RQ2, "known confound").
* If the control period `T_c` differs from `period_s`, the trace index is `round(t / period_s)` of
  the send time, so one trace sample may be used for several messages (`T_c < period_s`) or some
  skipped (`T_c > period_s`). With phases, senders at different phases may fall on different
  indices at "the same" moment (the index follows each sender's own send time).

# L2 run directory (`mrdc-l2-run-2`): raw logs of one ROS 2 run

Producer: `ros2_ws/src/mrdc_ros` (`mrdc_ros.run` launcher + `robot_node`; there is **no world
process**); consumer: `experiments/e0_analyze.py`. This is the raw 4-timestamp record behind
E0/E3-E5, not the `Trace` format above (a `Trace` for replay is derived from it later: B2).
Written to `results/ros2/<run_id>/`. (`-2`: replaces `-1`, which had a `world_node` and `world.npz`.)

Run it (needs ROS 2 sourced and the venv, because the nodes import `mrdc`):

```bash
source /opt/ros/jazzy/setup.bash; export PYTHONPATH=$PWD/ros2_ws/src/mrdc_ros:$PYTHONPATH
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  .venv/bin/python -m mrdc_ros.run --n 5 --t-c 0.05 --scenario swap --phase aligned --delta 0.01 --duration 60
.venv/bin/python experiments/e0_analyze.py results/ros2/<run_id> --overlay
```

Launcher flags: `--n --t-c --gamma --scenario {swap,rendezvous,crossing,single_through,corridors}
--d-safe --v-max --comm-radius --qos {RELIABLE,BEST_EFFORT} --depth --m --phase {random,aligned}
--delta --seed (scenario) --phase-seed (random phases) --duration --domain --cpus`. Scenario
lengths scale with `--d-safe` and durations with `1/--v-max` (`mrdc.scenarios.make_scenario`).
The stress matrix is `experiments/e0_stress.py`.

Files: `config.json` (all parameters, `t0_ns`, per-robot random phases), `meta.json` (wall clock,
load average, CPU time of the robot processes, return codes), `robots_p<g>.npz` (one per robot
process; M = 1 or N), `analysis.json` and `overlay.png` (written by the analysis).

**Clock**: every time column is `time.monotonic_ns()` (CLOCK_MONOTONIC, one clock for all
processes of one host; stored as float64, exact below 104 days of uptime). `t0_ns` in `config.json` is the
common start. Not valid across machines (L3 needs offset correction).

**Plant**: each robot integrates its own single-integrator state (`mrdc_ros/plant.py`, ZOH):
`x(now) = x(last) + u_held * (now - last)`, advanced only when the robot looks at it. At every
tick the new command is held from `tick_start` on. A robot's own state is therefore always fresh
(own age 0, as in L1); `NeighborMsg.stamp` = `tick_start` = the state sampling time.

Per robot `i`, arrays `<name>_<i>` in `robots_p*.npz` (columns in order):

| array | columns | one row per |
|---|---|---|
| `pub` | seq, planned, actual, stamp, send | NeighborMsg sent. `stamp` = `actual` = sampling time of the state, `send` = just before `publish()`. seq < 0: two start-up hello messages. random mode: planned = ideal periodic tick; aligned: the grid point `t0 + g*T_c` |
| `tick` | k, planned, actual, own_stamp, n_used, solve_ns, qp_end, ux, uy | controller call. `actual` = **tick_start**; `own_stamp` = `actual`; `qp_end` = when the QP was solved (monotonic ns); (ux, uy) = the command actually held (after the v_max clip). aligned: planned = grid + delta |
| `use` | k, j, seq, stamp, send, recv, tick_start, qp_end | neighbour message actually passed to `compute` at tick k: the 4 timestamps are stamp, send, recv (subscriber callback, first statement) and the use times tick_start / qp_end |
| `recv` | j, seq, stamp, send, recv | every received neighbour message (loss = gaps in seq) |
| `state` | t, x, y, ux, uy | the true state at each tick (before the new command) and the command held from `t` on; first row at `t0` with u = 0 |
| `solver_infeasible_<i>` | n_infeasible, n_solves | scalar pair |

**Ground truth from the logs**: between two `state` rows a robot moves at constant velocity, so
its path is piecewise linear with break points at its own tick times. `e0_analyze.reconstruct_positions`
evaluates all robots on the union of the break points (every robot linear between consecutive
times), which is what `mrdc.metrics.safety_report` assumes (closest approach inside each straight
segment). It holds the last command until `t0 + duration`.

Wire format (std_msgs/Float64MultiArray, no custom interface package): `/robot_i/nbr`
`[id, seq, stamp_ns, send_ns, x, y, ux, uy]`.

Definitions used by the analysis (實驗總表（未發佈） section 0): taken age `A = tick_start - stamp`
(also `A_qp = qp_end - stamp`); phase age `a0 = tick_start - stamp` of the newest message the sender
had *sent* by the tick (instantaneous-transport counterfactual); extra age `A - a0 >= 0`
("extra > 0" = taken message is not the newest one sent; threshold 1 us). Reported pooled, per
ordered pair (receiver, sender), and as `a0_ij + a0_ji` (random periodic timers: = T_c, F1;
aligned: about `2*delta`). Transport p50/p99 are taken over **all** received messages, not only
the used ones. The aligned-grid alignment error is `grid_publish_spread` (max - min over robots of
the publish lateness for the same grid point). In the analysis, A contains neighbour age only.

**Limitations** (reported, not hidden):
* **No execution delay.** Taking the plant out of a separate process removes the real command ->
  actuator path: the new command acts from `tick_start`, not from `qp_end` (or later). A real
  robot loses at least the QP time (`solve_ns`, logged, median about 1 ms for N=5) plus the
  actuator path. This real term is therefore **missing** from L2 and must be added by injection
  (E5b) or modelled; L2 here measures communication and scheduling only. It is consistent with L1.
* The plant is simulated: the robot has perfect odometry (no sensor noise, no own-state age).
* The neighbour set is all robots within `comm_radius`, judged on the stale message position.
* Hello messages at t0-0.6 s and t0-0.3 s replace the simulator's `prime_initial` handshake (drop
  the first `warmup` s in analysis).
