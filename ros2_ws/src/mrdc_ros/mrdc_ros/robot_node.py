"""robot_node: one robot = one ROS 2 node wrapping ONE mrdc Controller (nominal + CBF filter) and
the robot's OWN single-integrator plant (mrdc_ros/plant.py). No world process exists.

The node contains no control logic. Each tick (time ``tick_start``)
  1. advances its own true state to ``tick_start`` (ZOH of the held command): own age is 0,
     as in the simulator (L1),
  2. publishes a NeighborMsg (id, state, u_hold, stamp = tick_start) to everybody,
  3. builds ``NeighborMsg`` objects from the latest message of each neighbour,
  4. calls ``controller.compute(self_id, self_state, neighbor_msgs, t)``  <- the same call
     as in the simulator, then holds the new command from ``tick_start`` on (no execution
     delay: a limitation, see docs/trace-format.md; the QP time is logged as ``qp_end``).

Phase modes (cfg.phase_mode):
  random   one periodic timer per robot, first tick at t0 + phase_i (phase_i ~ U[0, T_c)).
           Order inside a tick: advance, publish, compute.
  aligned  "P": all robots publish at the common grid t0 + g*T_c and compute at grid + delta.
           Every event is a one-shot timer re-aimed at the next absolute grid time.

Start-up handshake (``--sync-dir``, used by run.py, the "dead link" failure described next):
  Fast DDS discovery on one WSL2 host sometimes leaves a participant permanently isolated (no
  endpoint of it is ever matched, in both directions, for the whole run). So the experiment clock
  does NOT start at construction. Every process first pings (seq = -3, not logged as data) until
  (a) every own publisher has N-1 matched subscribers, (b) every other robot's publisher is
  visible and (c) a ping from each other robot was actually received. It then writes
  ``ready_<tag>.json``; the launcher writes ``go.json`` (= the common t0) only when all processes
  are ready, otherwise it kills everything and restarts. The ready time is logged as ``disc_<i>``.

Logged per robot (rows are float64; time columns are monotonic ns):
  pub    seq, planned, actual, stamp, send             every NeighborMsg sent
  tick   k, planned, actual, own_stamp, n_used, solve_ns, qp_end, ux, uy
         actual = tick_start; own_stamp = actual (own state age 0); qp_end = when the QP was solved
  use    k, j, seq, stamp, send, recv, tick_start, qp_end   one row per neighbour message USED
  recv   j, seq, stamp, send, recv                     every neighbour message received
  state  t, x, y, ux, uy        true state at each tick (before the new command) and the command
                                held from t on (+ a first row at t0 with u = 0); ground truth for
                                the offline safety metrics (piecewise-linear trajectory)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from mrdc_ros.common import (NS, Config, Log, OneShots, build_controller, build_scenario, decode, encode,
                             is_bad, make_qos, now_ns, outage_table)
from mrdc_ros.plant import ZohPlant

def build_node_class():
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray as F64

    from mrdc_ros.common import steady_clock

    class Robot(Node):
        def __init__(self, rid: int, cfg: Config):
            super().__init__(f"robot_{rid}")
            self.rid, self.cfg = rid, cfg
            sc = build_scenario(cfg)
            self.radius = sc.comm_radius
            self.ctrl = build_controller(cfg, sc, rid)  # the same object the simulator's arm builds
            self.table = outage_table(cfg)  # node-side outage injection (None = off); same table as L0
            self.n_drop_tx = self.n_drop_rx = 0  # messages withheld / discarded because of an outage
            self.n_used = self.n_trep = self.n_arep = 0  # M5 reports among the messages the controller used
            self.sc = sc
            self.tc_ns = int(round(cfg.t_c * NS))
            self.delta_ns = int(round(cfg.delta * NS))
            self.phase_ns = int(round(cfg.phases[rid] * NS)) if cfg.phases else 0
            self.t0 = self.t_end = 0  # set by start()
            self.plant = None
            self.done = False
            self.stopping = False
            self.shots = OneShots(self)
            q = make_qos(cfg.qos, cfg.depth)
            self.pub_nbr = self.create_publisher(F64, f"/robot_{rid}/nbr", q)
            for j in range(cfg.n):
                if j != rid:
                    self.create_subscription(F64, f"/robot_{j}/nbr", self._on_nbr, q)
            cap = int(cfg.duration / cfg.t_c * 1.6) + 200
            self.l_pub, self.l_tick, self.l_state = Log(5, cap), Log(9, cap), Log(5, cap)
            self.l_use = Log(8, cap * (cfg.n - 1))
            self.l_recv = Log(5, cap * (cfg.n - 1))
            self.latest = {}  # j -> (seq, recv, raw wire list)
            self.seq = 0
            self.k = 0
            self.nbr_msg = F64()
            self.ping_from = set()  # start-up handshake: robots whose ping arrived
            self.t_created = now_ns()
            self.t_ready = None  # ns after creation when the handshake condition first held
            self.F64 = F64

        def start(self, t0_ns: int) -> None:
            """Begin the experiment at the common start ``t0_ns``: schedule everything with absolute
            times (no polling loop)."""
            cfg, rid = self.cfg, self.rid
            self.t0 = int(t0_ns)
            self.t_end = self.t0 + int(cfg.duration * NS)
            self.plant = ZohPlant(self.sc.x0[rid], self.t0, self.sc.v_max)
            self.l_state.add(self.t0, *self.sc.x0[rid], 0.0, 0.0)  # at rest until the first command
            self.shots.at(self.t0 - int(0.6 * NS), lambda: self._hello(-2))
            self.shots.at(self.t0 - int(0.3 * NS), lambda: self._hello(-1))
            self.shots.at(self.t_end + int(0.4 * NS), self._finish)
            if cfg.phase_mode == "aligned":
                self.shots.at(self.t0, lambda: self._grid_publish(0))
            else:
                # periodic timer created T_c early so that its first tick is at t0 + phase
                self.shots.at(self.t0 + self.phase_ns - self.tc_ns, self._start_periodic)

        # ------------------------------------------------------------- start-up handshake
        def ping(self) -> None:
            m = self.F64()
            d = [float(self.rid), -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            if self.cfg.mitigation == "M5":  # same length as a real M5 message
                d += [float("nan")] * (1 + self.cfg.n)
            m.data = d
            self.pub_nbr.publish(m)

        def handshake_state(self) -> dict:
            n, i = self.cfg.n, self.rid
            others = [j for j in range(n) if j != i]
            subs = self.pub_nbr.get_subscription_count()
            pubs = [self.count_publishers(f"/robot_{j}/nbr") for j in others]
            ok = subs == n - 1 and min(pubs, default=1) >= 1 and len(self.ping_from) == n - 1
            if ok and self.t_ready is None:
                self.t_ready = now_ns() - self.t_created
            return dict(rid=i, ok=ok, subs=subs, pubs=pubs, ping_from=sorted(self.ping_from),
                        t_ready_s=None if self.t_ready is None else self.t_ready / NS)

        # ------------------------------------------------------------- callbacks
        def _on_nbr(self, msg):
            r = now_ns()  # first statement: includes executor queueing, as in the pilot
            d = msg.data
            j, seq = int(d[0]), int(d[1])
            if seq == -3:  # start-up handshake ping: not data
                self.ping_from.add(j)
                return
            # outage injection: a robot in an outage receives nothing (the sender's side is dropped at
            # publish time). Hello messages (seq < 0, before t0) are never dropped.
            if seq >= 0 and self.plant is not None and is_bad(self.table, self.rid, (r - self.t0) / NS):
                self.n_drop_rx += 1
                return
            self.l_recv.add(j, seq, d[2], d[3], r)
            cur = self.latest.get(j)
            if cur is None or seq > cur[0]:
                self.latest[j] = (seq, r, list(d))

        # ------------------------------------------------------------- publishing
        def _publish_state(self, seq: int, planned: int, actual: int) -> None:
            """Publish the true state at ``actual`` (= the sampling time = stamp)."""
            x = self.plant.advance(actual)
            u = self.plant.u
            # M5: the report of the LAST compute call (this tick's compute comes after the publish)
            report = self.ctrl.report() if self.ctrl.reports_ages and seq >= 0 else None
            d = encode(self.rid, seq, actual, 0, x, u, self.cfg.n, self.t0, report)
            send = now_ns()
            d[3] = float(send)  # taken immediately before publish()
            self.l_pub.add(seq, planned, actual, actual, send)
            if seq >= 0 and is_bad(self.table, self.rid, (actual - self.t0) / NS):
                self.n_drop_tx += 1  # in an outage: nothing leaves the machine
                return
            self.nbr_msg.data = d
            self.pub_nbr.publish(self.nbr_msg)

        def _hello(self, seq: int) -> None:
            t = now_ns()
            self._publish_state(seq, self.t0, t)

        # ------------------------------------------------------------- compute
        def _compute(self, planned: int, actual: int) -> None:
            """One controller call at tick_start = ``actual``; the own state is advanced to it."""
            pos = self.plant.advance(actual)
            x, y = pos
            t = (actual - self.t0) / NS
            msgs, used = [], []
            for j, (seq, rcv, d) in sorted(self.latest.items()):
                if np.hypot(d[4] - x, d[5] - y) <= self.radius:  # comm range, judged on the stale position
                    m = decode(d, self.rid, self.t0)
                    msgs.append(m)
                    used.append((j, seq, int(d[2]), int(d[3]), rcv))
                    self.n_used += 1
                    self.n_trep += m.t_rep is not None
                    self.n_arep += m.a_ji_rep is not None
            c0 = time.perf_counter_ns()
            u = self.ctrl.compute(self.rid, pos, msgs, t)  # <- the same call as in the simulator
            solve = time.perf_counter_ns() - c0
            qp_end = now_ns()
            ua = self.plant.command(u)  # held from tick_start on (no execution delay)
            self.l_state.add(actual, x, y, ua[0], ua[1])
            self.l_tick.add(self.k, planned, actual, actual, len(msgs), solve, qp_end, ua[0], ua[1])
            for j, seq, st, snd, rcv in used:
                self.l_use.add(self.k, j, seq, st, snd, rcv, actual, qp_end)
            self.k += 1

        # ------------------------------------------------------------- random mode
        def _start_periodic(self):
            self.timer = self.create_timer(self.cfg.t_c, self._tick, clock=steady_clock())
            self.tick_k = 0

        def _tick(self):
            actual = now_ns()
            if self.stopping or actual >= self.t_end:
                if actual >= self.t_end:
                    self.timer.cancel()
                return
            planned = self.t0 + self.phase_ns + self.tick_k * self.tc_ns
            self.tick_k += 1
            self._publish_state(self.seq, planned, actual)
            self.seq += 1
            self._compute(planned, actual)

        # ------------------------------------------------------------- aligned mode (P)
        def _grid_publish(self, g: int):
            actual = now_ns()
            if actual >= self.t_end:
                return
            planned = self.t0 + g * self.tc_ns
            self._publish_state(self.seq, planned, actual)
            self.seq += 1
            self.shots.at(planned + self.delta_ns, lambda: self._grid_compute(g))

        def _grid_compute(self, g: int):
            actual = now_ns()
            planned = self.t0 + g * self.tc_ns + self.delta_ns
            self._compute(planned, actual)
            # re-aim at the first grid point strictly after now (skips a grid point if we are late)
            g2 = max(g + 1, (actual - self.t0) // self.tc_ns + 1)
            self.shots.at(self.t0 + g2 * self.tc_ns, lambda: self._grid_publish(g2))

        # ------------------------------------------------------------- end
        def _finish(self):
            self.stopping = self.done = True

        def result(self) -> dict:
            i = self.rid
            return {f"pub_{i}": self.l_pub.data(), f"tick_{i}": self.l_tick.data(),
                    f"use_{i}": self.l_use.data(), f"recv_{i}": self.l_recv.data(),
                    f"state_{i}": self.l_state.data(),
                    f"layer_slack_{i}": np.array([getattr(self.ctrl, "n_layer_slack", 0)]),
                    f"repstat_{i}": np.array([self.n_used, self.n_trep, self.n_arep]),
                    f"drops_{i}": np.array([self.n_drop_tx, self.n_drop_rx]),
                    f"disc_{i}": np.array([np.nan if self.t_ready is None else self.t_ready / NS])}

    return Robot

def handshake(nodes, ex, sync_dir: Path, tag: str, timeout: float) -> int:
    """Ping until every hosted robot is fully matched, report ready, wait for the launcher's go.
    Returns the common t0 (monotonic ns), or exits with code 3 after writing ``fail_<tag>.json``."""
    t_begin, last_ping, wrote = time.monotonic(), 0.0, False
    go = sync_dir / "go.json"
    while True:
        ex.spin_once(timeout_sec=0.02)
        t = time.monotonic()
        if t - last_ping >= 0.1:  # keep pinging also while waiting for go (late joiners need our ping)
            last_ping = t
            for nd in nodes:
                nd.ping()
        if not wrote:
            st = [nd.handshake_state() for nd in nodes]
            if all(s["ok"] for s in st):
                (sync_dir / f"ready_{tag}.json.tmp").write_text(json.dumps(st))
                os.replace(sync_dir / f"ready_{tag}.json.tmp", sync_dir / f"ready_{tag}.json")
                wrote = True
            elif t - t_begin > timeout:
                (sync_dir / f"fail_{tag}.json").write_text(json.dumps(st))
                sys.exit(3)
        if wrote and go.exists():
            try:
                return int(json.loads(go.read_text())["t0_ns"])
            except (ValueError, KeyError):  # half-written (should not happen: os.replace)
                continue
        if t - t_begin > timeout + 60:
            sys.exit(4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ids", required=True, help="comma separated robot ids hosted by this process")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default=None, help="start-up handshake directory (run.py); "
                    "without it the experiment starts at cfg.t0_ns")
    ap.add_argument("--disc-timeout", type=float, default=30.0, help="handshake gives up after this many s")
    a = ap.parse_args(argv)
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    cfg = Config.load(a.config)
    rclpy.init()
    Robot = build_node_class()
    ex = SingleThreadedExecutor()
    nodes = [Robot(int(i), cfg) for i in a.ids.split(",")]
    for nd in nodes:
        ex.add_node(nd)
    if a.sync_dir:
        t0 = handshake(nodes, ex, Path(a.sync_dir), Path(a.out).stem, a.disc_timeout)
    else:
        t0 = cfg.t0_ns
    for nd in nodes:
        nd.start(t0)
    while not all(nd.done for nd in nodes):
        ex.spin_once(timeout_sec=0.05)
    out = {}
    for nd in nodes:
        out.update(nd.result())
        out[f"solver_infeasible_{nd.rid}"] = np.array([nd.ctrl.stats.n_infeasible, nd.ctrl.stats.n_solves])
    np.savez(a.out, **out)
    ex.shutdown()
    rclpy.shutdown()  # (once seen hanging inside rclpy shutdown after the npz was written: the
    # launcher then SIGKILLs the process group and still has the data)

if __name__ == "__main__":
    main()
