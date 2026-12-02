"""Multi-rate simulator for N robots: the L0 / L1 world.

Two clocks, kept apart on purpose (the project plan section 3, "time model"):

  dt_sim          physical integration grid (default 1 ms). Trajectories are recorded on it
                  and the safety metric is evaluated on it.
  control_period  T_c (default 50 ms): how often a robot computes a new control. The control
                  is held (zero-order hold) until the robot's next control instant.

Robot i computes at t_k = phase_i + k * T_c. Phases are continuous (they need not sit on the
dt_sim grid); the simulator integrates exactly up to every event, so a control instant is
never rounded to the grid. Messages are time-stamped with the continuous send time and
arrive at send_time + tau (tau continuous, see comm.py); a robot only sees what has arrived
by its own control instant.

What happens at one event instant t (the order is the contract, keep it explicit):

  1. the graph is built from the TRUE positions at t
  2. robots that publish at t hand their state (and the control they were applying until
     now) to the channel          -> channel.send
  3. robots that control at t ask the channel what has arrived  -> channel.receive
  4. each of them computes u from ONLY its own state + those messages
  5. saturate |u| <= v_max (the world's actuator limit, not the controller's job)
  6. the new u replaces the held one; every robot keeps integrating its own held u

Publishing is before controlling at the same instant, so a robot's message carries the
control it was applying up to now (``u_prev``), exactly as in the old single-dt loop.
By default a robot publishes at its control instants; a channel (AsyncChannel) can bring
its own publication schedule.

L0 is the special case phase = 0 for everybody, tau = 0, T_c = dt_sim * integer; with
``dt=...`` (legacy argument, dt_sim = T_c = dt) it reproduces the old single-step simulator
bit for bit (tests/test_multirate.py checks that against recorded old output).

The ROS 2 world_node performs the same integration with a measured dt; the robot_nodes
perform steps 3-4 with messages that arrive over DDS.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from mrdc.comm import CommChannel, IdealChannel
from mrdc.controllers.base import Controller

DT_SIM_DEFAULT = 0.001  # s
CONTROL_PERIOD_DEFAULT = 0.05  # s (20 Hz, the pilot's and the plan's T_c)
_TOL = 1e-9  # s: two times closer than this are the same instant


# --------------------------------------------------------------------------- dynamics
class Dynamics(ABC):
    """Maps (state, action) -> next state. Keeps the simulator dynamics-agnostic."""

    state_dim: int
    action_dim: int

    @abstractmethod
    def step(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """Integrate all robots: x is (N, state_dim), u is (N, action_dim)."""

    def flow(self, x: np.ndarray, u: np.ndarray, taus: np.ndarray) -> np.ndarray:
        """States after each elapsed time in ``taus`` (ascending, > 0) with ``u`` held.

        Returns (len(taus), N, state_dim). The default chains ``step``; dynamics with a
        closed form (single integrator) override it so a whole stretch between two
        events is one vectorised expression instead of a Python loop over dt_sim.
        """
        out, prev = [], 0.0
        for tau in taus:
            x = self.step(x, u, float(tau - prev))
            prev = tau
            out.append(x)
        return np.stack(out)

    @abstractmethod
    def position(self, x: np.ndarray) -> np.ndarray:
        """(N, 2) planar positions, used to build the communication graph."""


class SingleIntegrator(Dynamics):
    """x' = u, state = (px, py), action = velocity. The default dynamics.

    Under zero-order hold the motion is a straight line, so x(t + tau) = x(t) + tau * u
    is EXACT for any tau: no integration error, and dt_sim only sets how finely the
    trajectory is sampled for plots and for the safety metric.
    """

    state_dim = 2
    action_dim = 2

    def step(self, x, u, dt):
        return x + dt * u

    def flow(self, x, u, taus):
        return x[None] + np.asarray(taus, float)[:, None, None] * u[None]

    def position(self, x):
        return x


class DoubleIntegrator(Dynamics):
    """Stretch goal: state = (px, py, vx, vy), action = acceleration."""

    state_dim = 4
    action_dim = 2

    def step(self, x, u, dt):
        raise NotImplementedError("double integrator: planned stretch goal")

    def position(self, x):
        return x[:, :2]


class Unicycle(Dynamics):
    """Stretch goal (Gazebo / Robotarium): state = (px, py, theta), action = (v, omega)."""

    state_dim = 3
    action_dim = 2

    def step(self, x, u, dt):
        raise NotImplementedError("unicycle: planned stretch goal")

    def position(self, x):
        return x[:, :2]


# ------------------------------------------------------------------------- scheduling
class PeriodicSchedule:
    """Robot i fires at ``phase_i + k * period_i`` (k = 0, 1, ...).

    Times are computed by multiplication, never by accumulating, so they do not drift and
    two robots with the same phase and period get bit-identical times.
    """

    def __init__(self, period, phase):
        self.period = np.asarray(period, float)
        self.phase = np.asarray(phase, float)
        self.k = np.zeros(len(self.phase), dtype=np.int64)

    def next_times(self) -> np.ndarray:
        return self.phase + self.k * self.period

    def pop_due(self, t: float) -> np.ndarray:
        """Indices of the robots whose next firing time is <= t (and advance them)."""
        due = np.flatnonzero(self.next_times() <= t + _TOL)
        self.k[due] += 1
        return due


# ------------------------------------------------------------------------ trajectory
class _AdjView:
    """``traj.adjacency`` as a (S, N, N) array without materialising it unless sliced."""

    def __init__(self, log, idx):
        self._log, self._idx = log, idx

    def __len__(self):
        return len(self._idx)

    def __getitem__(self, k):
        return self._log[self._idx[k]]

    def __array__(self, dtype=None, copy=None):
        a = self._log[self._idx]
        return a if dtype is None else a.astype(dtype)


@dataclass
class Trajectory:
    """Everything a run produced, on the dt_sim grid. S = number of dt_sim steps.

    states:         (S+1, N, state_dim)  states[0] is the initial condition
    actions:        (S,   N, action_dim) the saturated control IN FORCE at the start of each
                    dt_sim interval (a control that changes mid-interval, with off-grid
                    phases, shows up from the next interval on)
    adj_log:        (E, N, N) bool       the distinct graphs, in order of appearance
    adj_index:      (S,) int             which adj_log entry was current in each interval
    dt:             dt_sim
    control_period: T_c (None if unknown)
    phase:          (N,) control phases
    """

    states: np.ndarray
    actions: np.ndarray
    adj_log: np.ndarray
    adj_index: np.ndarray
    dt: float
    control_period: float | None = None
    phase: np.ndarray | None = None

    @property
    def adjacency(self) -> _AdjView:
        """(S, N, N): graph used in each interval (index like an array)."""
        return _AdjView(self.adj_log, self.adj_index)

    @property
    def times(self) -> np.ndarray:
        return np.arange(len(self.states)) * self.dt

    @property
    def control_stride(self) -> int:
        """dt_sim steps per control period (T_c is a whole number of dt_sim)."""
        return int(round((self.control_period or self.dt) / self.dt))

    def control_states(self) -> np.ndarray:
        """States sampled once per control period (k * T_c): for per-control-step metrics
        such as the consensus decay rate (a rate per CONTROL step, comparable with the
        Fiedler-value prediction ``1 - eps * lambda_2``)."""
        return self.states[:: self.control_stride]


# ---------------------------------------------------------------------- simulation
GraphFn = Callable[[np.ndarray], np.ndarray]
ControllerFactory = Callable[[int], Controller]


class Simulation:
    """N robots, a graph rule, a channel, a controller. Deterministic given ``seed``.

    Args:
        initial_states: (N, state_dim).
        controllers:    how to get one Controller *instance per robot*: either a
                        factory ``i -> Controller`` (called once per robot id) or a
                        sequence of N ready-made instances. A single shared instance
                        is rejected on purpose: in ROS 2 every node owns its own
                        controller object, so a controller that (accidentally) kept
                        state in ``self`` must behave the same here as there.
        graph_fn:       positions (N,2) -> bool adjacency (N,N); e.g.
                        ``lambda p: disk_graph(p, 3.0)``.
        dynamics:       default SingleIntegrator.
        channel:        default IdealChannel.
        dt:             LEGACY single step: dt_sim = control_period = dt, all phases 0.
                        This is the old simulator (and L0). Too large a dt makes discrete
                        consensus oscillate/diverge (stability needs dt * lambda_max(L) < 2,
                        with dt now meaning the control period). Do not combine with
                        ``dt_sim`` / ``control_period``.
        dt_sim:         physical integration / recording step (default 1 ms).
        control_period: T_c (default 50 ms); must be a whole number of dt_sim.
        phase:          control phase of each robot: None / 0 (all synchronous), a scalar,
                        an (N,) array of seconds, or "random" (uniform in [0, T_c), drawn
                        from the seeded generator AFTER the channel's streams, so adding
                        phases never changes what a channel draws).
        v_max:          speed limit on ||u|| (None = unlimited).
        seed:           seeds ``self.rng`` which is handed to the channel; a given
                        (seed, inputs) pair reproduces the run bit for bit.
    """

    def __init__(
        self,
        initial_states: np.ndarray,
        controllers: ControllerFactory | Sequence[Controller],
        graph_fn: GraphFn,
        dynamics: Dynamics | None = None,
        channel: CommChannel | None = None,
        dt: float | None = None,
        v_max: float | None = None,
        seed: int = 0,
        *,
        dt_sim: float | None = None,
        control_period: float | None = None,
        phase=None,
    ):
        self.dynamics = dynamics or SingleIntegrator()
        self.states = np.array(initial_states, dtype=float)
        if self.states.ndim != 2 or self.states.shape[1] != self.dynamics.state_dim:
            raise ValueError(
                f"initial_states must be (N, {self.dynamics.state_dim}), got {self.states.shape}"
            )
        self.n = len(self.states)
        if isinstance(controllers, Controller):
            raise TypeError(
                "pass a factory (lambda i: MyController(...)) or a list of N controllers; "
                "sharing one instance across robots is not allowed"
            )
        if callable(controllers):
            self.controllers: list[Controller] = [controllers(i) for i in range(self.n)]
        else:
            self.controllers = list(controllers)
        if len(self.controllers) != self.n:
            raise ValueError("need one controller per robot")
        if len({id(c) for c in self.controllers}) != self.n:
            raise ValueError("controller instances must be distinct (one per robot)")
        self.graph_fn = graph_fn
        self.channel = channel or IdealChannel()

        if dt is not None:
            if dt_sim is not None or control_period is not None:
                raise ValueError("dt (legacy single step) excludes dt_sim / control_period")
            dt_sim = control_period = dt
        self.dt_sim = float(DT_SIM_DEFAULT if dt_sim is None else dt_sim)
        self.control_period = float(CONTROL_PERIOD_DEFAULT if control_period is None else control_period)
        ratio = self.control_period / self.dt_sim
        if ratio < 1 - 1e-9 or abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"control_period ({self.control_period}) must be a whole number of dt_sim ({self.dt_sim})"
            )
        self._m = int(round(ratio))  # dt_sim steps per control period
        self.v_max = v_max
        self.t = 0.0
        self._g: int | None = 0  # grid index of self.t (None when t is off the grid)
        self.rng = np.random.default_rng(seed)

        # u_hold starts at zero: before its first control instant a robot applies nothing.
        self.u_hold = np.zeros((self.n, self.dynamics.action_dim))
        self.channel.reset(self.n, self.rng)
        self.phase = self._resolve_phase(phase)  # after the channel: see ``phase`` above
        self.channel.set_control_phase(self.phase)  # (start-up handshake needs to know it)
        for c in self.controllers:
            c.reset()

        self._ctl = PeriodicSchedule(np.full(self.n, self.control_period), self.phase)
        sched = self.channel.publish_schedule
        self._pub = None if sched is None else PeriodicSchedule(*sched)
        self._started = False
        self._last_adj = np.zeros((self.n, self.n), dtype=bool)
        # M5 age reports: only wired up if some controller asks (every other run is untouched)
        self._reporting = any(getattr(c, "reports_ages", False) for c in self.controllers)
        self._rep = np.full((self.n, self.n), np.nan)  # [j, i]: age of i's data j used (NaN = never heard i)
        self._trep = np.full(self.n, np.nan)  # j's last computation instant (NaN = not computed yet)

    # -- helpers --------------------------------------------------------------------
    @property
    def u_prev(self) -> np.ndarray:
        """Control currently held by each robot (name kept from the single-dt simulator)."""
        return self.u_hold

    def _resolve_phase(self, phase) -> np.ndarray:
        if phase is None:
            return np.zeros(self.n)
        if isinstance(phase, str):
            if phase != "random":
                raise ValueError("phase must be None, a number, an (N,) array or 'random'")
            return self.rng.uniform(0.0, self.control_period, size=self.n)
        ph = np.broadcast_to(np.asarray(phase, float), (self.n,)).copy()
        if (ph < 0).any():
            raise ValueError("phase must be >= 0")
        return ph

    def _saturate(self, u: np.ndarray) -> np.ndarray:
        """Clip each robot's ||u|| to v_max, preserving direction."""
        if self.v_max is None:
            return u
        norm = np.linalg.norm(u, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.v_max / np.maximum(norm, 1e-12))
        return u * scale

    def _snap(self, t: float) -> tuple[float, int | None]:
        """Snap a time to the dt_sim grid if it is within _TOL of a grid point."""
        g = int(round(t / self.dt_sim))
        if abs(t - g * self.dt_sim) <= _TOL:
            return g * self.dt_sim, g
        return t, None

    def _next_event_time(self) -> float:
        t = self._ctl.next_times().min()
        if self._pub is not None:
            t = min(t, self._pub.next_times().min())
        return float(t)

    # -- one event instant ----------------------------------------------------------
    def _instant(self, te: float) -> None:
        ctl = self._ctl.pop_due(te)
        pub = ctl if self._pub is None else self._pub.pop_due(te)
        adjacency = self.graph_fn(self.dynamics.position(self.states))  # 1.
        self._last_adj = adjacency
        if len(pub):
            if self._reporting:
                self.channel.send(te, pub, self.states, self.u_hold, adjacency, reports=(self._rep, self._trep))
            else:
                self.channel.send(te, pub, self.states, self.u_hold, adjacency)  # 2.
        if len(ctl):
            inbox = self.channel.receive(te, ctl, adjacency, self.states, self.u_hold)  # 3.
            new = np.zeros((len(ctl), self.u_hold.shape[1]))
            for r, i in enumerate(ctl):  # 4. each robot decides locally
                new[r] = self.controllers[i].compute(int(i), self.states[i].copy(), inbox[r], te)
                if self._reporting:
                    rp = self.controllers[i].report()
                    if rp is not None:
                        self._trep[i] = rp[0]
                        self._rep[i] = np.nan
                        for j, a in rp[1].items():
                            self._rep[i, j] = a
            self.u_hold[ctl] = self._saturate(new)  # 5. + 6.

    # -- integration between events -------------------------------------------------
    def _advance(self, ta, ga, tb, gb, g0, X, U, adj_idx, cur) -> None:
        """Integrate from ta to tb (u held), record the grid points in (ta, tb]."""
        dts = self.dt_sim
        first = ga + 1 if ga is not None else int(np.floor(ta / dts)) + 1
        last = gb if gb is not None else int(np.floor(tb / dts))
        if last >= first:
            gs = np.arange(first, last + 1)
            # integer-exact elapsed times when ta is on the grid (bit-for-bit legacy)
            taus = (gs - ga) * dts if ga is not None else gs * dts - ta
        else:
            taus = np.empty(0)
        if gb is None:  # tb itself is off the grid: one more state, not recorded
            taus = np.append(taus, tb - ta)
        if len(taus) == 0:  # zero-length stretch (run(0)): nothing to integrate or record
            return
        S = self.dynamics.flow(self.states, self.u_hold, taus)
        if last >= first:
            X[first - g0 : last - g0 + 1] = S[: last - first + 1]
        self.states = S[-1].copy()
        lo = ga if ga is not None else first
        hi = gb if gb is not None else last + 1
        if hi > lo:
            U[lo - g0 : hi - g0] = self.u_hold
            adj_idx[lo - g0 : hi - g0] = cur

    def _simulate(self, n_grid: int) -> Trajectory:
        if self._g is None:
            raise RuntimeError("simulation time is off the dt_sim grid")
        g0 = self._g
        g_end = g0 + n_grid
        t_end = g_end * self.dt_sim
        if not self._started:
            self._started = True
            adj0 = self.graph_fn(self.dynamics.position(self.states))
            self._last_adj = adj0
            self.channel.start(self.t, self.states, self.u_hold, adj0)
        X = np.empty((n_grid + 1,) + self.states.shape)
        X[0] = self.states
        U = np.zeros((n_grid,) + self.u_hold.shape)
        adj_idx = np.zeros(n_grid, dtype=np.int64)
        adj_log = [self._last_adj.copy()]
        t, ga = self.t, g0
        while True:
            te = self._next_event_time()
            if te >= t_end - _TOL:
                break
            te, ge = self._snap(te)
            if te > t:
                self._advance(t, ga, te, ge, g0, X, U, adj_idx, len(adj_log) - 1)
            t, ga = te, ge
            self._instant(te)
            if not np.array_equal(self._last_adj, adj_log[-1]):  # log only graph CHANGES
                adj_log.append(self._last_adj.copy())
        self._advance(t, ga, t_end, g_end, g0, X, U, adj_idx, len(adj_log) - 1)
        self.t, self._g = t_end, g_end
        return Trajectory(
            states=X, actions=U, adj_log=np.stack(adj_log), adj_index=adj_idx,
            dt=self.dt_sim, control_period=self.control_period, phase=self.phase.copy(),
        )

    # -- public ---------------------------------------------------------------------
    def step(self) -> tuple[np.ndarray, np.ndarray]:
        """Advance one control period T_c. Returns (held actions, last graph evaluated)."""
        self._simulate(self._m)
        return self.u_hold.copy(), self._last_adj

    def run(self, steps: int | None = None, *, duration: float | None = None) -> Trajectory:
        """Run ``steps`` control periods (or ``duration`` seconds) and return the record.

        ``steps`` counts CONTROL periods T_c (with the legacy ``dt=`` that is the old
        step); the trajectory itself has ``steps * T_c / dt_sim`` samples.
        """
        if (steps is None) == (duration is None):
            raise ValueError("give exactly one of steps / duration")
        n_grid = steps * self._m if steps is not None else int(round(duration / self.dt_sim))
        return self._simulate(n_grid)


def channel_probe(channel: CommChannel, n: int, duration: float, control_period: float,
                  phase=None, adjacency=None, seed: int = 0, state_fn=None):
    """Drive a channel WITHOUT robots and return what each receiver sees at each control instant.

    Same event order as ``Simulation`` (publish, then receive at the same instant), with
    prescribed states ``state_fn(t) -> (n, d)`` (default: zeros) and a graph that is either
    fixed or ``adjacency(t) -> (n, n)`` (default: complete). Used for tests and to measure the information age of a channel
    (the tau_hat of mitigation M1). Returns a list of ``(t, receiver, inbox)``.
    """
    rng = np.random.default_rng(seed)
    ph = np.zeros(n) if phase is None else np.broadcast_to(np.asarray(phase, float), (n,)).copy()
    channel.reset(n, rng)
    channel.set_control_phase(ph)
    if adjacency is None:
        adjacency = ~np.eye(n, dtype=bool)
    adj_at = adjacency if callable(adjacency) else (lambda t: np.asarray(adjacency, bool))
    state_fn = state_fn or (lambda t: np.zeros((n, 2)))
    ctl = PeriodicSchedule(np.full(n, control_period), ph)
    sched = channel.publish_schedule
    pub = None if sched is None else PeriodicSchedule(*sched)
    u0 = np.zeros((n, 2))
    channel.start(0.0, state_fn(0.0), u0, adj_at(0.0))
    out = []
    while True:
        te = ctl.next_times().min()
        if pub is not None:
            te = min(te, pub.next_times().min())
        if te >= duration - _TOL:
            break
        c = ctl.pop_due(te)
        p = c if pub is None else pub.pop_due(te)
        st, adj = state_fn(te), adj_at(te)
        if len(p):
            channel.send(te, p, st, u0, adj)
        if len(c):
            for r, box in zip(c, channel.receive(te, c, adj, st, u0)):
                out.append((float(te), int(r), box))
    return out


def random_positions(n: int, size: float, seed: int) -> np.ndarray:
    """N uniform random points in [0, size]^2 from an explicit seed (for experiments)."""
    return np.random.default_rng(seed).uniform(0.0, size, size=(n, 2))
