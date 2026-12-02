"""Shared helpers for robot_node / world_node (the only ROS-aware code; no control logic).

Clock: every timestamp is ``time.monotonic_ns()`` = CLOCK_MONOTONIC, one clock for all
processes on one host, so differences between processes are valid without offset
correction. Timers use rclpy's STEADY_TIME clock, which is the same CLOCK_MONOTONIC.
The numbers travel inside ``std_msgs/Float64MultiArray`` (a float64 holds integers exactly
below 2^53 ns = 104 days of uptime), so no custom message package / interface build is needed.

Wire format (index -> field):
  /robot_<i>/nbr    [id, seq, stamp_ns, send_ns, x, y, ux, uy]   = NeighborMsg + bookkeeping
                    seq < 0 are the two start-up "hello" messages (initial state)
                    M5 senders append [t_rep_ns, rep_0 .. rep_{N-1}] (length 9 + N): t_rep_ns = the
                    sender's last computation instant (monotonic ns), rep_j = age [s] of robot j's data
                    that the sender used then (NaN = "no value"). Length 8 = a sender that reports nothing.
There is no world process: every robot integrates its own plant (mrdc_ros/plant.py).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from mrdc.scenarios import make_scenario

NS = 1_000_000_000


def now_ns() -> int:
    return time.monotonic_ns()


@dataclass
class Config:
    n: int = 5
    scenario: str = "swap"
    seed: int = 0
    t_c: float = 0.05  # control period T_c [s]
    gamma: float = 1.0  # CBF gain
    d_safe: float | None = None  # None = scenario default (0.5 m); lengths of the scenario scale with it
    v_max: float | None = None  # None = scenario default (1.0 m/s)
    comm_radius: float | None = None  # None = the scenario's own (8 d_safe when d_safe is scaled)
    qos: str = "RELIABLE"  # neighbour-message reliability
    depth: int = 10
    m: int = 5  # number of robot processes (1 or N)
    duration: float = 60.0
    phase_mode: str = "random"  # random | aligned
    delta: float = 0.01  # aligned: compute at grid + delta [s]
    t0_ns: int = 0  # common start (monotonic ns), set by the launcher
    phase_seed: int = 0  # seed of the random start offsets (phases)
    phases: list = field(default_factory=list)  # random mode: start offset per robot [s]
    outdir: str = "."
    warmup: float = 3.0
    mitigation: str = "M0"  # "M0" | "M5" (age-inflated margin + age report on the wire)
    fallback: str = "slack"  # QP-infeasible fallback: "slack" (E5 path) | "layered" | "stop" (E6 SafetyFilterE6)
    outage_mean_s: float = 0.3  # node-side outage injection (e5_channels S2 main model); inert while frac = 0
    outage_frac: float = 0.0  # long-run outage time fraction; 0 = no injection
    margin_cap: float | None = None  # E8: cap [m] on the M5 age-made extra margin; None = uncapped (E5-E7 behaviour)
    det_out_start: float = 8.0  # E8: deterministic single outage starts at this time [s since t0] ...
    det_out_dur: float = 0.0  # ... and lasts this long; 0 = off. The robot is seed % n (single_outage_robot)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @staticmethod
    def load(path) -> "Config":
        raw = json.loads(Path(path).read_text())
        known = set(Config.__dataclass_fields__)
        return Config(**{k: v for k, v in raw.items() if k in known})


def build_scenario(cfg: Config):
    """The scenario of a run (same factory as the simulator); ``comm_radius`` may be overridden."""
    sc = make_scenario(cfg.scenario, cfg.n, cfg.seed, d_safe=cfg.d_safe, v_max=cfg.v_max)
    if cfg.comm_radius is not None:
        sc.comm_radius = float(cfg.comm_radius)
    return sc


def build_controller(cfg: Config, sc, rid: int):
    """The controller of robot ``rid``, built exactly like the simulator's arm of the same name
    (experiments/e5_run.py make_mitigation + e6_run.py build_arm), without importing the experiments:
      M0 / M5 + fallback "slack"   ->  ``sc.controller(rid, gamma, mitigation)`` (E5 path, untouched SafetyFilter)
      any mitigation + "layered" / "stop" -> ``SafetyFilterE6.from_filter`` of that filter
    M5 constants as in e5_run.Cell: A_max = 2 T_c, A_cap = 5 A_max. tests/test_ros_wire.py pins the equality."""
    from mrdc.controllers.cbf import M0, M5

    if cfg.mitigation not in ("M0", "M5"):
        raise ValueError(f"mitigation {cfg.mitigation!r}")
    if cfg.fallback not in ("slack", "layered", "stop"):
        raise ValueError(f"fallback {cfg.fallback!r}")
    a_max = 2.0 * cfg.t_c
    mit = M5(sc.v_max, a_max, 5.0 * a_max, margin_cap=cfg.margin_cap) if cfg.mitigation == "M5" else M0()
    if cfg.margin_cap is not None and cfg.mitigation != "M5":
        raise ValueError("margin_cap only applies to M5")
    ctrl = sc.controller(rid, cfg.gamma, mit)
    if cfg.fallback != "slack":
        from mrdc.controllers.cbf_e6 import SafetyFilterE6

        ctrl = SafetyFilterE6.from_filter(ctrl, fallback=cfg.fallback)
    return ctrl


# ----------------------------------------------------------------------------- wire format (pure)
def encode(rid: int, seq: int, stamp_ns: int, send_ns: int, pos, u, n: int, t0_ns: int = 0, report=None) -> list:
    """Message -> list of floats. ``report`` = ``ctrl.report()`` = ``(t_rep, {j: age})`` or None.
    No report object -> the plain 8-field message (what an M0 robot sends). A report -> 9 + n fields:
    t_rep as monotonic ns (t0_ns + t_rep * 1e9, the same time axis as ``stamp``), then rep[j] (NaN = j not heard)."""
    out = [float(rid), float(seq), float(stamp_ns), float(send_ns), float(pos[0]), float(pos[1]),
           float(u[0]), float(u[1])]
    if report is None:
        return out
    t_rep, ages = report
    out.append(float(t0_ns + int(round(t_rep * NS))))
    out.extend(float("nan") if ages.get(j) is None else float(ages[j]) for j in range(n))
    return out


def decode(d, receiver: int, t0_ns: int):
    """List -> ``NeighborMsg`` as seen by ``receiver``; times are seconds since t0 (stamp and t_rep on one axis).
    Length 8: no report (t_rep None). Longer: t_rep from the tail; a_ji_rep = rep[receiver], NaN -> None
    ("the sender never heard me"); a NaN t_rep -> no report at all."""
    from mrdc.messages import NeighborMsg

    kw = {}
    if len(d) > 8 and not np.isnan(d[8]):
        a = d[9 + receiver]
        kw = dict(t_rep=(d[8] - t0_ns) / NS, a_ji_rep=None if np.isnan(a) else float(a))
    return NeighborMsg(int(d[0]), np.array([d[4], d[5]]), np.array([d[6], d[7]]), (d[2] - t0_ns) / NS, **kw)


# ------------------------------------------------------------------------------ outage injection
def outage_table(cfg: Config):
    """Outage table of the run (None when injection is off): the SAME call as the simulator's S2 channel
    (``make_s2_channel`` -> ``make_outage_table(S2Streams(seed, n), mean, frac, horizon)``). The table only
    extends with the horizon (prefix property), so any horizon >= the run gives the same events."""
    if cfg.det_out_dur > 0:  # E8: one deterministic outage of one robot, nothing random
        if cfg.outage_frac > 0:
            raise ValueError("det_out_dur and outage_frac are two different outage models: use one")
        from mrdc.e5_channels import single_outage_robot, single_outage_table

        return single_outage_table(cfg.n, single_outage_robot(cfg.seed, cfg.n), cfg.det_out_start, cfg.det_out_dur)
    if cfg.outage_frac <= 0:
        return None
    from mrdc.e5_channels import S2Streams, make_outage_table

    return make_outage_table(S2Streams(cfg.seed, cfg.n), cfg.outage_mean_s, cfg.outage_frac, cfg.duration + 10.0)


def is_bad(table, rid: int, t: float) -> bool:
    """Robot ``rid`` is in an outage at time ``t`` [s since t0]: same test as ``OutageLink.bad_at``."""
    if table is None or t < 0:
        return False
    st, en = table[rid]
    k = int(np.searchsorted(st, t, side="right")) - 1
    return k >= 0 and t < en[k]


class Log:
    """Preallocated float64 table; ``add`` is allocation-free (keeps the hot path cheap)."""

    def __init__(self, ncols: int, cap: int):
        self.a = np.zeros((cap, ncols))
        self.k = 0

    def add(self, *row) -> None:
        if self.k < len(self.a):
            self.a[self.k] = row
            self.k += 1

    def data(self) -> np.ndarray:
        return self.a[: self.k]


def make_qos(kind: str, depth: int):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE if kind == "RELIABLE" else ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST, depth=depth, durability=DurabilityPolicy.VOLATILE)


def steady_clock():
    from rclpy.clock import Clock, ClockType

    return Clock(clock_type=ClockType.STEADY_TIME)


class OneShots:
    """One-shot timers on the steady clock: ``at(target_ns, cb)`` fires ``cb`` once.

    rclpy only has periodic timers, so a one-shot is a timer whose callback cancels itself
    first; finished timers are destroyed at the next call (not inside their own callback).
    Why one-shots matter: aligned mode re-aims at an absolute grid time every cycle, so the
    timer's own period error cannot accumulate (a periodic timer would carry it along).
    """

    def __init__(self, node):
        self.node, self.clock, self.dead = node, steady_clock(), []

    def at(self, target_ns: int, cb) -> None:
        for t in self.dead[:-1]:
            self.node.destroy_timer(t)
        self.dead = self.dead[-1:]
        holder = {}

        def fire():
            holder["t"].cancel()
            self.dead.append(holder["t"])
            cb()

        delay = max(2e-4, (target_ns - now_ns()) / NS)
        holder["t"] = self.node.create_timer(delay, fire, clock=self.clock)
