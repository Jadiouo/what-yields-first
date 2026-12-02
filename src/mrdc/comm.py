"""Communication channels: how a robot's state becomes its neighbours' NeighborMsg.

The channel sits between the world (true states) and the controllers (which only see
messages). Layers of the study map onto channels:

  L0   IdealChannel        an oracle: every neighbour's CURRENT state, no publication step
  L1   Delay/Loss/Async    one impairment at a time (the project plan R1-R3 factor analysis)
  L1-replay  ReplayChannel plays back delay/loss traces measured on ROS 2

Time model (read this before changing anything; sim.py has the event order)
---------------------------------------------------------------------------
Time is continuous. A robot PUBLISHES at its publication instants (by default its own
control instants phase_i + k*T_c; AsyncChannel brings its own schedule) and a message
sent at time ``t_s`` ARRIVES at ``t_s + tau``, tau a real number of seconds (a measured
2.3 ms stays 2.3 ms). A receiver looks at its mailbox only at ITS control instants and
sees exactly the messages with ``arrival <= now``. Nothing is rounded to a step: the only
"quantisation" left is the physical one -- a robot that acts every T_c cannot use a
message earlier than its next control instant, so with synchronous clocks (all phases
equal) every tau in (0, T_c] yields the same information age T_c, while with unsynchronised
clocks (random phases, as in ROS 2) the age is tau + U(0, T_c) and tau matters.

* A message carries the sender's state, its previous control, and a SEND STAMP (the
  continuous time of the snapshot). ``NeighborMsg.age(t) = t - stamp`` is what the
  receiver can know; it is NOT the network delay (a lost message makes the age grow
  while no delay is ever "experienced").
* Each receiver keeps ONE slot per sender (a mailbox, like a ROS 2 subscriber with
  depth 1): the controller sees the latest message that has arrived, never a queue.
* Stale: a message that arrived late is simply old (stamp < t).  Out of order: if two
  messages overtake each other on a link, the default policy ``reorder="newest"``
  keeps the one with the larger stamp, i.e. a late arrival of an OLDER message is
  discarded. ``reorder="arrival"`` instead lets the last arrival win, so the
  receiver's information can go backwards in time (what a naive "latest callback"
  subscriber does). Both are testable; "newest" is the default because it is the
  least-surprising receiver and so the fairer baseline.
* Never received: if nothing has ever arrived from neighbour j (not yet, or because
  the link was cut and re-formed), j is NOT in the receiver's message list, exactly as
  if j were outside the communication radius. This is a safety-relevant choice: a
  CBF only constrains the neighbours it hears about, so an unheard robot is invisible
  to the filter however close it is. The results therefore measure the real hazard of
  "the first message has not arrived yet / the link just came up". ``prime_initial=True``
  models a start-up handshake instead (everyone in range at t=0 is known at t=0, with
  the t=0 state, whatever the impairments).
* A message is sent only over links that exist at SEND time (adjacency) and is
  discarded if the link does not exist when the receiver looks (its control instant, the
  first moment it could use the message); a mailbox is emptied the moment its link is out
  of range. Without the last rule a robot could "remember" a neighbour that left and come
  back, and act on a position from minutes ago.

Reproducibility / "one factor at a time": each impairment draws from its own random
stream, derived from the simulation seed and a fixed per-kind salt. Every publication
event draws a fixed-size (N receivers x m publishing senders) block regardless of the
graph. So (a) the same seed gives bit-identical runs, (b) the delays of DelayChannel are
identical whether or not a LossChannel is composed with it, and (c) changing the
communication radius does not shuffle the delays of the links that remain. (With
synchronous clocks all N senders publish together and the block is the old (N, N) one, so
the draws are the ones the single-dt simulator made.)

Design for the future impairments: a channel is *stateful* and sees the sender side
(``send``: states of everyone at time ``t``) before it produces the receiver side
(``receive``). A delay channel can therefore keep a buffer of past states and hand out
old ones; a loss channel can re-send the last message it delivered; an async channel
brings its own publication schedule. Controllers and the simulator never change when a
new channel is added.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from mrdc.messages import NeighborMsg
from mrdc.trace import Trace


class CommChannel(ABC):
    """Interface: robots publish with ``send``; each receiver looks with ``receive``.

    Both take the TRUE state of everybody at the call time: a channel that is a real
    network only reads the rows of the publishing senders; the IdealChannel oracle reads
    the current state of every neighbour. ``adjacency[i, j]`` = j is in i's communication
    neighbourhood at that time (graph.py).
    """

    def reset(self, n: int, rng: np.random.Generator) -> None:
        """Called once before a run. ``rng`` is the simulation's seeded generator, so
        any randomness (loss, jitter) is reproducible from the single sim seed."""

    def set_control_phase(self, phase: np.ndarray) -> None:
        """Control phases of the robots (publication follows them unless the channel has
        its own schedule). Called once, after ``reset``."""

    @property
    def publish_schedule(self):
        """``(period (N,), phase (N,))`` if this channel decides when robots publish,
        else None (= each robot publishes at its own control instants)."""
        return None

    def start(self, t: float, states: np.ndarray, u_prev: np.ndarray, adjacency: np.ndarray) -> None:
        """Called once at the start time, before any event (start-up handshake hook)."""

    @abstractmethod
    def send(self, t: float, senders: np.ndarray, states: np.ndarray, u_prev: np.ndarray,
             adjacency: np.ndarray, reports=None) -> None:
        """Robots ``senders`` (index array) publish at time ``t``.

        Args:
            states:    (N, state_dim) true states of all robots at ``t``.
            u_prev:    (N, action_dim) control each robot has been applying until ``t``.
            adjacency: (N, N) bool graph at ``t`` (used for who is in range at SEND time).
            reports:   None, or ``(rep, t_rep)`` for mitigation M5: ``rep[j, i]`` = age of robot i's
                       data that j used at its last computation (NaN = j never heard i), ``t_rep[j]`` =
                       that computation instant (NaN = j has not computed yet). Only passed when some
                       controller reports; the message of sender j to receiver i carries rep[j, i], t_rep[j].
        """

    @abstractmethod
    def receive(self, t: float, receivers: np.ndarray, adjacency: np.ndarray,
                states: np.ndarray, u_prev: np.ndarray) -> list[list[NeighborMsg]]:
        """What each of ``receivers`` (index array) can use at time ``t``: ``out[r]`` is
        the message list of robot ``receivers[r]`` (neighbours in ascending id order).
        A channel may return fewer messages than neighbours (loss) or messages with
        ``stamp < t`` (delay)."""

    def deliver(self, t, states, u_prev, adjacency):
        """Synchronous convenience: every robot publishes and then looks, all at ``t``
        (the old single-dt step). Only for channels without their own schedule."""
        if self.publish_schedule is not None:
            raise RuntimeError("this channel has its own publication schedule; "
                               "use mrdc.sim.channel_probe or a Simulation")
        everyone = np.arange(len(states))
        self.send(t, everyone, states, u_prev, adjacency)
        return self.receive(t, everyone, adjacency, states, u_prev)


class IdealChannel(CommChannel):
    """Zero delay, zero loss: the L0 theoretical baseline. An ORACLE: the receiver gets
    the sender's true current state with stamp == now, whatever the clocks (no publication
    step exists, so phases cannot make it stale)."""

    def send(self, t, senders, states, u_prev, adjacency, reports=None):
        pass

    def receive(self, t, receivers, adjacency, states, u_prev):
        out: list[list[NeighborMsg]] = []
        for i in receivers:
            # np.flatnonzero gives neighbours in ascending id order -> deterministic.
            # State is copied so a controller mutating its input cannot corrupt the world.
            out.append(
                [
                    NeighborMsg(id=int(j), state=states[j].copy(), u_prev=u_prev[j].copy(), stamp=t)
                    for j in np.flatnonzero(adjacency[i])
                    if j != i
                ]
            )
        return out


# =============================================================================== L1
# Delay distributions. ``sample(rng, shape, cols)`` returns seconds; NaN means "lost".
# ``shape`` is (receivers N, publishing senders m); ``cols`` are those senders' ids.
class DelayDist(ABC):
    @abstractmethod
    def sample(self, rng: np.random.Generator, shape: tuple[int, ...], cols=None) -> np.ndarray: ...


class Constant(DelayDist):
    """Every message takes exactly ``value`` seconds (the textbook fixed-delay model)."""

    def __init__(self, value: float):
        if value < 0:
            raise ValueError("delay must be >= 0")
        self.value = float(value)

    def sample(self, rng, shape, cols=None):
        return np.full(shape, self.value)


class ShiftedExponential(DelayDist):
    """shift + Exp(mean_excess): a hard minimum (propagation + processing) plus a
    memoryless queueing excess. The simplest model with a light-but-real tail."""

    def __init__(self, shift: float, mean_excess: float):
        self.shift, self.mean_excess = float(shift), float(mean_excess)

    def sample(self, rng, shape, cols=None):
        return self.shift + rng.exponential(self.mean_excess, size=shape)


class LogNormal(DelayDist):
    """shift + LogNormal(median, sigma). Heavy right tail like the pilot's p99.9/p99
    ratios (1.5-10x); ``median`` is exp(mu), ``sigma`` the log-std."""

    def __init__(self, median: float, sigma: float, shift: float = 0.0):
        self.mu, self.sigma, self.shift = float(np.log(median)), float(sigma), float(shift)

    def sample(self, rng, shape, cols=None):
        return self.shift + rng.lognormal(self.mu, self.sigma, size=shape)


class Empirical(DelayDist):
    """Bootstrap from a pooled sample (all links together). NaNs in ``samples`` are
    kept, so the loss rate of the pool is reproduced too."""

    def __init__(self, samples):
        self.samples = np.asarray(samples, float).ravel()

    def sample(self, rng, shape, cols=None):
        return self.samples[rng.integers(0, len(self.samples), size=shape)]


class PerLinkEmpirical(DelayDist):
    """R1 of the study: every directed link draws i.i.d. from ITS OWN measured marginal.

    Why per link and not pooled: in the pilot, some links (e.g. senders sharing a busy
    core) are systematically slower. Drawing each link from its own empirical delays
    keeps that spatial structure and destroys only the time ordering, so R1 vs R2 differ
    in exactly one thing: the temporal correlation. Only finite delays are drawn, and the
    values are the trace's own continuous delays (nothing is binned); the link's loss
    fraction is exposed separately as ``loss_prob`` so a LossChannel can reproduce it
    (compose them, see ``marginal_channel``).
    """

    def __init__(self, trace: Trace, robots: np.ndarray | None = None):
        r = np.arange(trace.n) if robots is None else np.asarray(robots)
        d = trace.delay_s[:, r][:, :, r]  # (T, n, n) [t, src, dst]
        # sort so finite values come first (NaN sorts last), then pick a random finite one
        srt = np.sort(d, axis=0)  # (T, n, n)
        self._vals = np.moveaxis(srt, 0, -1).transpose(1, 0, 2)  # -> [dst, src, T]
        self._count = np.isfinite(self._vals).sum(axis=-1)  # (n, n) [dst, src]
        lf = np.isnan(d).mean(axis=0).T  # loss fraction [dst, src]
        np.fill_diagonal(lf, 0.0)
        self.loss_prob = lf

    def sample(self, rng, shape, cols=None):
        n = self._count.shape[0]
        cols = np.arange(n) if cols is None else np.asarray(cols)
        if tuple(shape) != (n, len(cols)):
            raise ValueError(f"PerLinkEmpirical is for ({n}, {len(cols)}) link blocks, got {shape}")
        cnt = self._count[:, cols]
        idx = np.minimum((rng.random(shape) * cnt).astype(int), np.maximum(cnt - 1, 0))
        out = self._vals[np.arange(n)[:, None], cols[None, :], idx]
        out[cnt == 0] = np.nan
        return out


# ------------------------------------------------------------------------- pipeline
_TOL = 1e-9  # float slack when comparing arrival times with the receiver's clock


class LinkChannel(CommChannel):
    """Common machinery of every L1 channel: send -> (lose | delay) -> pending -> mailbox -> inbox.

    A concrete channel only says WHAT happens to messages through hooks; this class does
    the bookkeeping, so the semantics in the module docstring are implemented exactly
    once. Hook matrices are indexed ``[receiver, sender]`` like ``adjacency``, with
    ``senders`` the ids of the robots publishing now (None = all N, columns 0..N-1):

      hook_lost(k, t, senders)   -> (N, m) bool   is the message on link (i <- j) dropped?
      hook_delay(k, t, senders)  -> (N, m) float  seconds in flight; NaN = lost
      schedule()                 -> (period (N,), phase (N,)) | None  publication schedule

    ``k`` counts publication events (so equals the step index with synchronous clocks).
    A hook returns None for "I do not touch this". Composition (``compose``) just asks
    several parts: lost = OR, delay = SUM (NaN stays NaN), at most one part may bring a
    publication schedule.

    Args:
        reorder:        "newest" (default) or "arrival"; see module docstring.
        prime_initial:  start-up handshake: every link in range delivers the t=0 message
                        instantly, whatever the impairments. Default False.
    """

    SALT = 0  # per-kind offset of the random stream; see module docstring

    def __init__(self, reorder: str = "newest", prime_initial: bool = False):
        if reorder not in ("newest", "arrival"):
            raise ValueError("reorder must be 'newest' or 'arrival'")
        self.reorder, self.prime_initial = reorder, prime_initial
        self._parts: tuple[LinkChannel, ...] = (self,)

    # ------------------------------------------------------------- hooks (override)
    def _init_part(self, n: int, rng: np.random.Generator) -> None:
        """Per-run initialisation of one impairment; ``rng`` is its private stream."""

    def schedule(self):
        return None

    def hook_lost(self, k: int, t: float, senders=None):
        return None

    def hook_delay(self, k: int, t: float, senders=None):
        return None

    # ----------------------------------------------------------------------- run
    def reset(self, n, rng):
        base = int(rng.integers(0, 2**32))
        self._n, self._k = n, 0
        used: dict[int, int] = {}
        for part in self._parts:
            salt = part.SALT + 100 * used.get(part.SALT, 0)  # two parts of one kind differ
            used[part.SALT] = used.get(part.SALT, 0) + 1
            part._n = n
            part.rng = np.random.default_rng([base, salt])
            part._init_part(n, part.rng)
        scheds = [sc for sc in (p.schedule() for p in self._parts) if sc is not None]
        if len(scheds) > 1:
            raise ValueError("only one part of a composed channel may set the publication schedule")
        self._sched = scheds[0] if scheds else None
        self._ctl_phase = np.zeros(n)
        self._nsent = np.zeros(n, dtype=np.int64)  # messages each sender has published
        self._p_arr = None  # pending messages, struct of arrays (see _append)
        self._np = 0
        self._n_live = 0
        self._mb_stamp = np.full((n, n), -np.inf)  # -inf = nothing received yet
        self._mb_arr = np.full((n, n), -np.inf)
        self._mb_state = None  # allocated on first use (state_dim unknown here)
        self._mb_u = None
        self._mb_rep = np.full((n, n), np.nan)  # M5 age report riding on the message in the mailbox
        self._mb_trep = np.full((n, n), np.nan)
        self.stats = dict(sent=0, lost=0, delivered=0, discarded_old=0, dropped_out_of_range=0)

    def set_control_phase(self, phase):
        self._ctl_phase = np.asarray(phase, float).copy()

    @property
    def publish_schedule(self):
        return self._sched

    def _ensure(self, states, u_prev):
        if self._mb_state is None:
            n = self._n
            self._mb_state = np.zeros((n, n) + states.shape[1:])
            self._mb_u = np.zeros((n, n) + u_prev.shape[1:])
            self._p_state_shape, self._p_u_shape = states.shape[1:], u_prev.shape[1:]

    _PENDING = ("_p_arr", "_p_stamp", "_p_recv", "_p_send", "_p_state", "_p_u", "_p_rep", "_p_trep")

    def _append(self, arr, stamp, recv, send, state, u, rep, trep):
        m = len(arr)
        if self._p_arr is None:
            cap = max(1024, 2 * m)
            self._cap = cap
            self._p_arr = np.empty(cap)
            self._p_stamp = np.empty(cap)
            self._p_recv = np.empty(cap, dtype=np.int64)
            self._p_send = np.empty(cap, dtype=np.int64)
            self._p_state = np.empty((cap,) + self._p_state_shape)
            self._p_u = np.empty((cap,) + self._p_u_shape)
            self._p_rep = np.empty(cap)
            self._p_trep = np.empty(cap)
        if self._np + m > self._cap:
            self._compact()
            if self._np + m > self._cap:
                cap = max(2 * self._cap, self._np + m)
                for name in self._PENDING:
                    old = getattr(self, name)
                    new = np.empty((cap,) + old.shape[1:], dtype=old.dtype)
                    new[: self._np] = old[: self._np]
                    setattr(self, name, new)
                self._cap = cap
        s = slice(self._np, self._np + m)
        self._p_arr[s], self._p_stamp[s], self._p_recv[s], self._p_send[s] = arr, stamp, recv, send
        self._p_state[s], self._p_u[s] = state, u
        self._p_rep[s], self._p_trep[s] = rep, trep
        self._np += m
        self._n_live += m

    def _compact(self):
        keep = np.flatnonzero(np.isfinite(self._p_arr[: self._np]))
        k = len(keep)
        for name in self._PENDING:
            a = getattr(self, name)
            a[:k] = a[keep]
        self._np = self._n_live = k

    # ------------------------------------------------------------------- handshake
    def start(self, t, states, u_prev, adjacency):
        """prime_initial: robots that do not publish at t=0 (phase > 0) still hand over
        their t=0 state to every neighbour at once. (Robots that publish at t=0 are
        forced instant and lossless inside ``send``, as in the single-dt simulator.)"""
        if not self.prime_initial:
            return
        self._ensure(states, u_prev)
        first = self._sched[1] if self._sched is not None else self._ctl_phase
        S = np.flatnonzero(first > _TOL)
        if len(S) == 0:
            return
        in_range = adjacency[:, S].copy()
        in_range[S, np.arange(len(S))] = False
        rr, cc = np.nonzero(in_range)
        ss = S[cc]
        self._mb_state[rr, ss] = states[ss]
        self._mb_u[rr, ss] = u_prev[ss]
        self._mb_stamp[rr, ss] = t
        self._mb_arr[rr, ss] = t
        self._mb_rep[rr, ss] = np.nan  # nobody has computed yet: no report
        self._mb_trep[rr, ss] = np.nan
        self.stats["sent"] += len(rr)
        self.stats["delivered"] += len(rr)

    # ------------------------------------------------------------------------ send
    def send(self, t, senders, states, u_prev, adjacency, reports=None):
        S = np.asarray(senders, dtype=np.int64)
        n, m = self._n, len(S)
        self._ensure(states, u_prev)
        k, self._k = self._k, self._k + 1

        # what happens to messages sent now -- always call the hooks (keeps every random
        # stream advancing independent of the graph)
        lost = np.zeros((n, m), bool)
        delay = np.zeros((n, m))
        for part in self._parts:
            lo = part.hook_lost(k, t, S)
            if lo is not None:
                lost |= lo
            d = part.hook_delay(k, t, S)
            if d is not None:
                delay = delay + d
        lost |= np.isnan(delay)
        delay = np.nan_to_num(delay, nan=0.0)
        if self.prime_initial and t <= _TOL:  # the t=0 message of everybody is instant
            first = self._nsent[S] == 0
            lost[:, first] = False
            delay[:, first] = 0.0
        self._nsent[S] += 1

        in_range = adjacency[:, S].copy()
        in_range[S, np.arange(m)] = False
        sent = in_range & ~lost
        self.stats["sent"] += int(in_range.sum())
        self.stats["lost"] += int((in_range & lost).sum())
        rr, cc = np.nonzero(sent)
        if len(rr):
            ss = S[cc]
            if reports is None:
                rep = trep = np.full(len(rr), np.nan)
            else:
                rep, trep = reports[0][ss, rr], reports[1][ss]
            self._append(t + delay[rr, cc], t, rr, ss, states[ss], u_prev[ss], rep, trep)

    # --------------------------------------------------------------------- receive
    def receive(self, t, receivers, adjacency, states, u_prev):
        R = np.asarray(receivers, dtype=np.int64)
        n = self._n
        self._ensure(states, u_prev)
        if self._np:
            is_r = np.zeros(n, bool)
            is_r[R] = True
            npd = self._np
            sel = np.flatnonzero((self._p_arr[:npd] <= t + _TOL) & is_r[self._p_recv[:npd]])
            if len(sel):
                rcv, snd = self._p_recv[sel], self._p_send[sel]
                arr, stamp = self._p_arr[sel].copy(), self._p_stamp[sel]
                self._p_arr[sel] = np.inf  # consumed, delivered or not
                self._n_live -= len(sel)
                in_rng = adjacency[rcv, snd] & (rcv != snd)
                self.stats["dropped_out_of_range"] += int((~in_rng).sum())
                self._deliver(sel[in_rng], rcv[in_rng], snd[in_rng], arr[in_rng], stamp[in_rng])
                if self._np > 2 * self._n_live + 256:
                    self._compact()

        # a link that is out of range forgets its last message
        out = ~adjacency[R]
        out[np.arange(len(R)), R] = True
        sub = self._mb_stamp[R]
        sub[out] = -np.inf
        self._mb_stamp[R] = sub
        sub = self._mb_arr[R]
        sub[out] = -np.inf
        self._mb_arr[R] = sub

        have = np.isfinite(self._mb_stamp[R])
        return [
            [
                NeighborMsg(id=int(j), state=self._mb_state[i, j].copy(),
                            u_prev=self._mb_u[i, j].copy(), stamp=float(self._mb_stamp[i, j]),
                            **self._report_fields(i, j))
                for j in np.flatnonzero(have[r])
            ]
            for r, i in enumerate(R)
        ]

    def _report_fields(self, i, j) -> dict:
        """M5 fields of the message from j sitting in i's mailbox ({} = no report, the old message)."""
        trep = self._mb_trep[i, j]
        if np.isnan(trep):
            return {}
        rep = self._mb_rep[i, j]
        return dict(t_rep=float(trep), a_ji_rep=None if np.isnan(rep) else float(rep))

    def _deliver(self, idx, r, s, arr, stamp):
        """Put arrived messages into the mailboxes according to the reorder policy."""
        if len(idx) == 0:
            return
        n = self._n
        key = r * n + s
        if self.reorder == "newest":
            order = np.lexsort((stamp, key))  # per link: ascending stamp
            better = stamp > self._mb_stamp[r, s]
            self.stats["delivered"] += int(better.sum())
            self.stats["discarded_old"] += int((~better).sum())
        else:
            order = np.lexsort((stamp, arr, key))  # per link: ascending arrival, then stamp
            better = arr >= self._mb_arr[r, s]
            self.stats["delivered"] += int(better.sum())
        ko = key[order]
        win = order[np.r_[ko[1:] != ko[:-1], True]]  # last (newest / latest-arriving) per link
        win = win[better[win]]
        if len(win) == 0:
            return
        rr, ss, src = r[win], s[win], idx[win]
        self._mb_state[rr, ss] = self._p_state[src]
        self._mb_u[rr, ss] = self._p_u[src]
        self._mb_rep[rr, ss] = self._p_rep[src]
        self._mb_trep[rr, ss] = self._p_trep[src]
        self._mb_stamp[rr, ss] = stamp[win]
        self._mb_arr[rr, ss] = arr[win]


def _cols(senders, n):
    return np.arange(n) if senders is None else np.asarray(senders)


class DelayChannel(LinkChannel):
    """Every message spends ``delay`` seconds in flight (R1 in the project plan when ``delay`` is
    a measured marginal). Each directed link draws its own, independent delay for every
    message (no correlation in time or across links: that is what ReplayChannel adds).
    The delay is a real number of seconds and is added to the continuous send time.

    Args:
        delay: seconds (float -> constant) or a DelayDist (ShiftedExponential, LogNormal,
               Empirical, PerLinkEmpirical...).
    Messages overtake each other when the delay varies by more than the send interval;
    see ``reorder``.
    """

    SALT = 1

    def __init__(self, delay: float | DelayDist = 0.0, **kw):
        super().__init__(**kw)
        self.dist = Constant(delay) if isinstance(delay, (int, float)) else delay

    def hook_delay(self, k, t, senders=None):
        cols = _cols(senders, self._n)
        return self.dist.sample(self.rng, (self._n, len(cols)), cols=cols)


@dataclass
class GilbertElliott:
    """Two-state Markov loss: GOOD (loses with ``loss_good``) and BAD (``loss_bad``).

    Real links drop in bursts (fading, a busy executor), not independently; a burst
    makes the receiver's information age grow in one long stretch, which hurts a safety
    filter much more than the same average loss spread out.
    p_gb = P(good -> bad), p_bg = P(bad -> good) per MESSAGE (the chain of a link advances
    once each time its sender publishes); mean burst length is 1/p_bg messages.
    """

    p_gb: float
    p_bg: float
    loss_good: float = 0.0
    loss_bad: float = 1.0

    @property
    def stationary_bad(self) -> float:
        return self.p_gb / (self.p_gb + self.p_bg)

    @property
    def mean_loss(self) -> float:
        pb = self.stationary_bad
        return pb * self.loss_bad + (1 - pb) * self.loss_good

    @classmethod
    def from_mean(cls, mean_loss: float, mean_burst: float) -> "GilbertElliott":
        """Pure on/off (good never loses, bad always loses) with a given long-run loss
        rate and mean burst length (in messages): the Bernoulli-matched comparison."""
        if not 0 <= mean_loss < 1 or mean_burst < 1:
            raise ValueError("need 0 <= mean_loss < 1 and mean_burst >= 1")
        p_bg = 1.0 / mean_burst
        p_gb = p_bg * mean_loss / (1.0 - mean_loss)
        return cls(p_gb=min(p_gb, 1.0), p_bg=p_bg)


class LossChannel(LinkChannel):
    """Messages vanish. Bernoulli(p) per message and link, or a Gilbert-Elliott burst model.

    Loss never changes the content of what IS received; the receiver keeps its last
    message, so loss shows up as growing information age. No delay is added (a message
    that gets through arrives at once).

    Args:
        p:     drop probability; scalar or an (N, N) ``[receiver, sender]`` matrix.
        burst: a GilbertElliott instead of ``p`` (each directed link has its own chain,
               started in its stationary distribution so there is no warm-up transient).
    """

    SALT = 2

    def __init__(self, p: float | np.ndarray = 0.0, burst: GilbertElliott | None = None, **kw):
        super().__init__(**kw)
        self.p, self.burst = p, burst
        if burst is None and np.any((np.asarray(p) < 0) | (np.asarray(p) > 1)):
            raise ValueError("p must be in [0, 1]")

    @classmethod
    def bursty(cls, mean_loss: float, mean_burst: float, **kw) -> "LossChannel":
        return cls(burst=GilbertElliott.from_mean(mean_loss, mean_burst), **kw)

    def _init_part(self, n, rng):
        if self.burst is not None:
            self._bad = rng.random((n, n)) < self.burst.stationary_bad

    def hook_lost(self, k, t, senders=None):
        n = self._n
        cols = _cols(senders, n)
        shape = (n, len(cols))
        if self.burst is None:
            p = np.asarray(self.p)
            return self.rng.random(shape) < (p if p.ndim == 0 else p[:, cols])
        b = self.burst
        u_state, u_loss = self.rng.random(shape), self.rng.random(shape)
        # transition first, then draw this message's loss from the new state
        bad = np.where(self._bad[:, cols], u_state >= b.p_bg, u_state < b.p_gb)
        self._bad[:, cols] = bad
        return u_loss < np.where(bad, b.loss_bad, b.loss_good)


class AsyncChannel(LinkChannel):
    """Each robot publishes at its own rate and phase; receivers see the LAST PUBLISHED state.

    Robot j publishes at the continuous times phase_j + m * period_j (m = 0, 1, ...), with
    stamp equal to that time and its exact state then. Between two publications the
    receiver keeps using the old snapshot, so the information age sawtooths between 0 and
    one period (plus the wait for the receiver's next control instant). Nothing is lost and
    nothing is delayed. A robot with a phase > 0 has published nothing before its first
    tick -> it is unknown to its neighbours until then (see module docstring), unless
    prime_initial=True. The control clock is separate: this changes WHEN robots publish,
    not when they compute.

    Args:
        period: seconds; scalar or (N,).
        phase:  seconds; scalar, (N,) or None = uniform in [0, period_j), drawn per run.
        spread: with a scalar ``period``, per-robot period = period * U(1 - spread, 1 + spread)
                (heterogeneous rates).
    """

    SALT = 3

    def __init__(self, period, phase=None, spread: float = 0.0, **kw):
        super().__init__(**kw)
        self.period_arg, self.phase_arg, self.spread = period, phase, spread
        if np.any(np.asarray(period, float) <= 0):
            raise ValueError("period must be > 0")

    def _init_part(self, n, rng):
        per = np.broadcast_to(np.asarray(self.period_arg, float), (n,)).copy()
        if self.spread > 0:
            per = per * rng.uniform(1 - self.spread, 1 + self.spread, size=n)
        ph = rng.uniform(0, per) if self.phase_arg is None else np.broadcast_to(
            np.asarray(self.phase_arg, float), (n,)).copy()
        self.period, self.phase = per, ph

    def schedule(self):
        return self.period, self.phase


class ReplayChannel(LinkChannel):
    """R2: play a measured Trace back link by link, in order (keeps autocorrelation).

    A message sent at (continuous) time ``t`` on directed link (j -> i) takes the delay of
    trace message index ``round(t / trace.period_s) + start`` on the trace link
    (robots[j] -> robots[i]); NaN means that message was lost. The delay is the trace's own
    value in seconds, used as is: 2.3 ms stays 2.3 ms (nothing is binned to the control
    period). Because the trace is indexed by time, not drawn from anything, the same
    sequence of delays hits the same link at the same instant in every run: replay is
    deterministic and the seed is irrelevant. What it keeps, and R1 destroys: the slow
    variation of each link's delay (lag-1 autocorrelation) and the correlation between
    links at the same instant (a busy machine slows everyone).

    Args:
        trace:  Trace (see trace.py, docs/trace-format.md).
        mode:   "R2". "R3" (also replay each node's actual callback times, i.e. phase and
                queueing) is NOT implemented: the data it needs is already in
                ``Trace.send_t_s`` and the format is fixed, but the channel is a stub.
        robots: which trace robots stand in for sim robots 0..N-1 (default: 0..N-1).
                A sim with more robots than the trace cannot be replayed (a missing
                link has no data; inventing it would be R1, not R2), so it raises.
        start:  first trace index (e.g. to use different segments for different runs).
        end:    what to do after the last trace sample: "loop" (default; wraps, creating
                one discontinuity per lap), "hold" (repeat the last sample) or "error".
    """

    SALT = 4

    def __init__(self, trace: Trace, mode: str = "R2", robots=None, start: int = 0,
                 end: str = "loop", **kw):
        super().__init__(**kw)
        if mode == "R3":
            raise NotImplementedError(
                "R3 (callback-time replay) is defined in docs/trace-format.md but not implemented")
        if mode != "R2":
            raise ValueError("mode must be 'R2' (or the unimplemented 'R3')")
        if end not in ("loop", "hold", "error"):
            raise ValueError("end must be 'loop', 'hold' or 'error'")
        self.trace, self.robots, self.start_index, self.end = trace, robots, start, end

    def _init_part(self, n, rng):
        r = np.arange(n) if self.robots is None else np.asarray(self.robots)
        if len(r) != n:
            raise ValueError(f"robots must list {n} trace indices")
        if r.max() >= self.trace.n or len(set(r.tolist())) != n:
            raise ValueError(f"trace has {self.trace.n} robots; cannot replay {n} distinct robots")
        self._r = r

    def hook_delay(self, k, t, senders=None):
        # floor(x + 0.5) = round half up; the 1e-9 keeps an exact multiple from falling short
        idx = int(np.floor(t / self.trace.period_s + 0.5 + 1e-9)) + self.start_index
        T = self.trace.length
        if idx >= T:
            if self.end == "error":
                raise IndexError(f"trace exhausted at t={t}")
            idx = idx % T if self.end == "loop" else T - 1
        d = self.trace.delay_s[idx]  # [src, dst]
        cols = _cols(senders, self._n)
        return d[np.ix_(self._r[cols], self._r)].T  # -> [receiver, sender]


def marginal_channel(trace: Trace, n: int, robots=None, **kw) -> LinkChannel:
    """R1: same per-link marginal delay and loss rate as ``trace``, drawn i.i.d. in time."""
    dist = PerLinkEmpirical(trace, robots=np.arange(n) if robots is None else robots)
    return compose(DelayChannel(dist), LossChannel(p=dist.loss_prob), **kw)


class ComposedChannel(LinkChannel):
    def send(self, t, senders, states, u_prev, adjacency, reports=None):
        for part in self._parts:  # optional: a part that needs to see positions / publication counts
            obs = getattr(part, "observe_send", None)
            if obs is not None:
                obs(t, senders, states)
        super().send(t, senders, states, u_prev, adjacency, reports)


def compose(*channels: CommChannel, reorder: str | None = None,
            prime_initial: bool | None = None) -> LinkChannel:
    """Combine impairments into one channel (e.g. delay AND loss AND async).

    Rules: loss masks OR together, delays ADD, at most one part may set the publication
    schedule (AsyncChannel). IdealChannel parts are ignored. ``reorder`` / ``prime_initial``
    come from the first part unless given here (the options of the other parts are
    ignored). Every part keeps its own random stream, so composing does not change what a
    part would have drawn alone. Parts are used as given and are not copied: do not share
    one instance between two composed channels that run at the same time.
    """
    parts = [c for c in channels if not isinstance(c, IdealChannel)]
    for c in parts:
        if not isinstance(c, LinkChannel) or isinstance(c, ComposedChannel):
            raise TypeError("compose() takes Delay/Loss/Async/Replay channels (not nested compositions)")
    first = parts[0] if parts else None
    out = ComposedChannel(
        reorder=reorder or (first.reorder if first else "newest"),
        prime_initial=prime_initial if prime_initial is not None else (first.prime_initial if first else False),
    )
    out._parts = tuple(parts)
    return out
