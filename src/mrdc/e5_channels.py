"""E5 channels: the S2 random channel (outages + Wi-Fi delay + loss) and the P (phase-aligned) channel.

Pure numpy, no ROS. Spec: docs/e5-additions-draft.md s5 (S2) and the experiment plan E5 ("P").

S2 randomness (the point of this module)
----------------------------------------
Every random number the channel uses comes from ``numpy.random.SeedSequence(seed)``, split into one
independent sub-stream per (purpose, robot): ``spawn()`` once per purpose (outage, delay, loss, phase),
then ``spawn(n)`` once per robot. Consequences, each pinned by a test:
  * the outage table (who is silent when) is generated BEFORE the simulation, from the outage streams
    only, so every arm replays the same table whatever its controller does;
  * delay and loss draw a fixed-size block (N receivers) from the SENDER's stream at every publication of
    that sender, whatever the graph, so the draws of a link do not depend on positions, i.e. on the
    controller;
  * adding a purpose or a robot never shuffles the other streams (spawn keys are positional).
The one deliberate exception is the position-dependent sensitivity variant (``OutagePositional``): the
uniforms are still pre-drawn per robot, but a robot's position decides which uniforms count as an outage
entry, so that variant is paired with the controller only at the level of the random numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrdc.comm import AsyncChannel, DelayChannel, LinkChannel, LogNormal, LossChannel, compose

PURPOSES = ("outage", "delay", "loss", "phase")


class S2Streams:
    """Independent numpy Generators per (purpose, robot) from one seed."""

    def __init__(self, seed: int, n: int):
        self.seed, self.n = int(seed), int(n)
        kids = np.random.SeedSequence(self.seed).spawn(len(PURPOSES))
        self._ss = {p: kids[i].spawn(self.n) for i, p in enumerate(PURPOSES)}

    def generator(self, purpose: str, robot: int) -> np.random.Generator:
        """A FRESH generator at the start of that stream (calling twice gives the same numbers)."""
        return np.random.Generator(np.random.PCG64(self._ss[purpose][robot]))


# ------------------------------------------------------------------------ outage table
def make_outage_table(streams: S2Streams, mean_bad_s: float, frac: float, horizon: float):
    """Pre-generated outage events: ``[(starts, ends)]`` per robot, alternating renewal process.

    Two states: good (exponential, mean mean_bad*(1-frac)/frac) and bad (exponential, mean ``mean_bad_s``),
    i.e. a continuous-time two-state chain whose long-run bad fraction is ``frac``; the first state is
    drawn from the stationary law. Durations are drawn one after the other from the robot's own outage
    stream, so a longer ``horizon`` only EXTENDS the table (prefix property, tested).
    """
    if not 0 < frac < 1 or mean_bad_s <= 0:
        raise ValueError("need 0 < frac < 1 and mean_bad_s > 0")
    mean_good = mean_bad_s * (1.0 - frac) / frac
    out = []
    for r in range(streams.n):
        g = streams.generator("outage", r)
        bad = bool(g.random() < frac)
        t, starts, ends = 0.0, [], []
        while t < horizon:
            if bad:
                d = float(g.exponential(mean_bad_s))
                starts.append(t)
                ends.append(t + d)
            else:
                d = float(g.exponential(mean_good))
            t += d
            bad = not bad
        out.append((np.array(starts), np.array(ends)))
    return out


def single_outage_robot(seed: int, n: int) -> int:
    """E8: which robot is cut off in the deterministic single outage of ``seed``: ``seed % n``.
    A fixed rule of the seed (no random stream) so L0 and L2 pick the same robot and it is easy to audit."""
    return int(seed) % int(n)


def single_outage_table(n: int, robot: int, start_s: float, dur_s: float):
    """E8: outage table (same format as ``make_outage_table``) with ONE outage [start_s, start_s + dur_s) of
    ``robot`` and none for anyone else. dur_s <= 0 gives no outage at all (an all-empty table)."""
    table = [(np.array([]), np.array([])) for _ in range(n)]
    if dur_s > 0:
        table[robot] = (np.array([float(start_s)]), np.array([float(start_s) + float(dur_s)]))
    return table


class OutageLink(LinkChannel):
    """Whole-machine outage from a pre-generated table: while robot r is in an outage it neither sends
    nor receives (every message on a link touching r is lost). Loss is decided at SEND time for both
    ends (the receiver's outage at arrival is approximated by its state at send time; delays are ms,
    outages hundreds of ms).

    ``record=True`` keeps ``bad_log`` = [(t, bool (n,))] per publication event, for the paired-stream test.
    """

    SALT = 7

    def __init__(self, table, record: bool = False, **kw):
        super().__init__(**kw)
        self.table, self.record = table, record
        self.bad_log: list[tuple[float, np.ndarray]] = []

    def bad_at(self, t: float) -> np.ndarray:
        bad = np.zeros(len(self.table), dtype=bool)
        for r, (st, en) in enumerate(self.table):
            k = int(np.searchsorted(st, t, side="right")) - 1
            bad[r] = k >= 0 and t < en[k]
        return bad

    def hook_lost(self, k, t, senders=None):
        S = np.arange(self._n) if senders is None else np.asarray(senders)
        bad = self.bad_at(t)
        if self.record:
            self.bad_log.append((float(t), bad.copy()))
        return bad[:, None] | bad[S][None, :]

    def outage_fraction(self, t_end: float) -> float:
        tot = 0.0
        for st, en in self.table:
            tot += float(np.clip(np.minimum(en, t_end) - np.minimum(st, t_end), 0, None).sum())
        return tot / (len(self.table) * t_end)


def base_enter_prob(frac: float, mean_bad_s: float, t_c: float) -> float:
    """Per-publication probability of ENTERING an outage that gives long-run outage time fraction ``frac``
    when a robot publishes every ``t_c`` s and an outage lasts ``mean_bad_s`` on average:
    cycle = t_c/p (good, geometric) + mean_bad  =>  frac = mean_bad / (t_c/p + mean_bad)."""
    return frac * t_c / ((1.0 - frac) * mean_bad_s)


class OutagePositional(LinkChannel):
    """Position-dependent outages (sensitivity variant): inside the disc Z (centre ``centre``, radius
    ``radius``) a robot's per-publication entry probability is ``mult`` x the base value, outside it is
    the base value. The uniforms (entry draw and duration) are PRE-DRAWN per robot per publication index
    from its outage stream; position only decides the threshold the entry uniform is compared to.
    Entry at publication k of robot j lasts ``dur[j][k]`` (exponential, mean ``mean_bad_s``).
    """

    SALT = 8

    def __init__(self, streams: S2Streams, p_base: float, mean_bad_s: float, centre, radius: float,
                 mult: float = 10.0, max_pubs: int = 4096, record: bool = False, **kw):
        super().__init__(**kw)
        self.p_base, self.mult, self.radius = float(p_base), float(mult), float(radius)
        self.centre = np.asarray(centre, float)
        self.record = record
        self.u_enter, self.dur = [], []
        for r in range(streams.n):
            uv = streams.generator("outage", r).random((max_pubs, 2))  # row-major: longer = same prefix
            self.u_enter.append(uv[:, 0])
            self.dur.append(-mean_bad_s * np.log1p(-uv[:, 1]))  # Exp(mean_bad_s) by inversion
        self.bad_log: list[tuple[float, np.ndarray]] = []

    def _init_part(self, n, rng):
        self._until = np.full(n, -np.inf)  # outage end time of each robot
        self._count = np.zeros(n, dtype=np.int64)  # publications made so far by each robot
        self._idx = self._count.copy()
        self._pos = None
        self.bad_time = np.zeros(n)  # total scheduled outage time (for the realised fraction)

    def observe_send(self, t, senders, states):
        """Called by the composed channel just before the hooks: positions now, publication index of each sender."""
        self._pos = np.asarray(states)[:, :2]
        self._idx = self._count.copy()
        self._count[np.asarray(senders)] += 1

    def hook_lost(self, k, t, senders=None):
        S = np.arange(self._n) if senders is None else np.asarray(senders)
        for j in S:  # a robot decides whether to ENTER an outage when it publishes
            if self._until[j] > t:
                continue
            m = int(self._idx[j])
            inside = np.linalg.norm(self._pos[j] - self.centre) <= self.radius
            p = min(1.0, self.p_base * (self.mult if inside else 1.0))
            if self.u_enter[j][m] < p:
                self._until[j] = t + self.dur[j][m]
                self.bad_time[j] += self.dur[j][m]
        bad = self._until > t
        if self.record:
            self.bad_log.append((float(t), bad.copy()))
        return bad[:, None] | bad[S][None, :]

    def outage_fraction(self, t_end: float) -> float:
        return float(self.bad_time.sum() / (self._n * t_end))


class SeededDelay(LinkChannel):
    """Per-message, per-link delay = sum of ``dists``; the (N,) block of a publishing sender j comes from
    j's own delay stream (fixed size, graph independent)."""

    SALT = 5

    def __init__(self, dists, streams: S2Streams, record: bool = False, **kw):
        super().__init__(**kw)
        self.dists, self.streams, self.record = list(dists), streams, record
        self.log: list[np.ndarray] = []

    def _init_part(self, n, rng):
        self._gens = [self.streams.generator("delay", r) for r in range(n)]

    def hook_delay(self, k, t, senders=None):
        cols = np.arange(self._n) if senders is None else np.asarray(senders)
        out = np.empty((self._n, len(cols)))
        for c, j in enumerate(cols):
            g = self._gens[j]
            out[:, c] = sum(d.sample(g, (self._n, 1), cols=np.array([j]))[:, 0] for d in self.dists)
        if self.record:
            self.log.append(out.copy())
        return out


class SeededLoss(LinkChannel):
    """Bernoulli(p) loss per message and link; the sender's block comes from the sender's loss stream."""

    SALT = 6

    def __init__(self, p: float, streams: S2Streams, record: bool = False, **kw):
        super().__init__(**kw)
        self.p, self.streams, self.record = float(p), streams, record
        self.log: list[np.ndarray] = []

    def _init_part(self, n, rng):
        self._gens = [self.streams.generator("loss", r) for r in range(n)]

    def hook_lost(self, k, t, senders=None):
        cols = np.arange(self._n) if senders is None else np.asarray(senders)
        out = np.empty((self._n, len(cols)), dtype=bool)
        for c, j in enumerate(cols):
            out[:, c] = self._gens[j].random(self._n) < self.p
        if self.record:
            self.log.append(out.copy())
        return out


# --------------------------------------------------------------------- the S2 channel
# E3 single-host transport (median 1 ms, sigma .5) + Wi-Fi one-way delay (median 3.5 ms, sigma .9, an
# ASSUMPTION anchored on the 63 ms p99.9 of the Aalborg thesis) + 1 % Bernoulli loss (ASSUMPTION):
# the same numbers as the motivation experiment (experiments/motivation_lib.py).
S2_DELAY = (dict(median=0.001, sigma=0.5), dict(median=0.0035, sigma=0.9))
S2_LOSS = 0.01
S2_OUTAGE_MEAN_S, S2_OUTAGE_FRAC = 0.3, 0.02  # main model (ASSUMPTION): mean 300 ms, 2 % of the time


@dataclass
class S2Setup:
    channel: LinkChannel
    phase: np.ndarray  # (n,) control phases, drawn from the per-robot phase streams
    streams: S2Streams
    outage: LinkChannel  # OutageLink or OutagePositional (for logs / realised fraction)


def make_s2_channel(seed: int, n: int, t_c: float, *, outage_mean_s: float = S2_OUTAGE_MEAN_S,
                    outage_frac: float = S2_OUTAGE_FRAC, horizon: float = 600.0,
                    positional: dict | None = None, record: bool = False) -> S2Setup:
    """The S2 channel for one run. ``positional`` = dict(centre=..., radius=..., mult=10.0) selects the
    position-dependent sensitivity variant (otherwise the pre-generated table of the main model).
    ``horizon`` must exceed the run's simulated time (an outage table past it would be empty = no outage)."""
    streams = S2Streams(seed, n)
    phase = np.array([streams.generator("phase", r).uniform(0.0, t_c) for r in range(n)])
    delay = SeededDelay([LogNormal(**kw) for kw in S2_DELAY], streams, record=record, prime_initial=True)
    loss = SeededLoss(S2_LOSS, streams, record=record)
    if positional is None:
        out = OutageLink(make_outage_table(streams, outage_mean_s, outage_frac, horizon), record=record)
    else:
        out = OutagePositional(streams, base_enter_prob(outage_frac, outage_mean_s, t_c), outage_mean_s,
                               positional["centre"], positional["radius"], positional.get("mult", 10.0),
                               max_pubs=int(horizon / t_c) + 16, record=record)
    ch = compose(delay, loss, out)
    return S2Setup(ch, phase, streams, out)


# ------------------------------------------------------------------ P: phase alignment
def aligned_channel(parts, t_c: float, delta: float, prime_initial: bool = True):
    """P (L1 version): every robot PUBLISHES on the common grid k*t_c and COMPUTES ``delta`` later.

    Returns (channel, phase) for ``Simulation(channel=..., phase=...)``. ``parts`` are the transport
    impairments (e.g. ``[DelayChannel(...)]``); the publication schedule is an AsyncChannel with the same
    period and phase 0 for everybody. With delta >= the transport delay every message has arrived by the
    computation instant and the information age is exactly ``delta`` (not random in [0, t_c)); with
    delta = 0 and any positive transport delay the freshest message is the previous one: age t_c, worse
    than random phases (the experiment plan E5, "P"). Control phases are all ``delta`` (scalar).
    """
    if not 0.0 <= delta < t_c:
        raise ValueError("need 0 <= delta < t_c")
    ch = compose(*parts, AsyncChannel(t_c, phase=0.0), prime_initial=prime_initial)
    return ch, float(delta)


__all__ = ["S2Streams", "make_outage_table", "OutageLink", "OutagePositional", "SeededDelay", "SeededLoss",
           "make_s2_channel", "aligned_channel", "S2Setup", "base_enter_prob", "DelayChannel", "LossChannel"]
