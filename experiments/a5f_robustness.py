"""A5f: four robustness checks of the a5e result ("gamma and information age set the CBF degradation").

    python experiments/a5f_robustness.py b          # (b) threshold sensitivity + CCDF, from a5e_runs.csv (no re-run)
    python experiments/a5f_robustness.py c [seeds]  # (c) age-equivalence test (paired, default 50 seeds)
    python experiments/a5f_robustness.py d1         # (d1) cubic alpha (Robotarium form)
    python experiments/a5f_robustness.py d2         # (d2) crossing task (goals far apart)
    python experiments/a5f_robustness.py time       # time a few runs of each part

Everything reuses the a5(d)/a5e framework (scenarios, penetration metric, Wilson interval, random control
phases) without modifying it. Results go to results/a5f/.

(c) in one paragraph. We want to know whether the DISTRIBUTION of the information age that the controller
actually uses is a sufficient statistic for safety. Three ways to get age ~ U(0, T_c = 50 ms):
  A  random control phases, tau = 0           the age is the phase difference of the link (constant in
                                              time, a_ij + a_ji = T_c, hold windows of i and j misaligned)
  B  synchronous clocks, a fixed age per link a_ij ~ U(0,T) drawn once (independent in both directions)
  C  synchronous clocks, a fresh age ~ U(0,T) at every use
B and C need a channel that hands out a snapshot of AGE a. A real pipeline cannot do it: with synchronous
clocks and publication every T_c the age at use is a multiple of T_c, whatever the delay (a message sent at
kT with delay d <= T is always there at (k+1)T and never at kT). The literal versions (DelayChannel with a
per-link fixed / per-message iid U(0,50 ms) delay) are therefore run too (B_msg, C_msg) and the age they
really give is measured. B and C use ``AgeChannel`` below (an oracle: it keeps the true trajectory and
returns the neighbour's TRUE position a seconds ago, which is exactly what a message of age a carries). An
extra group B2 (synchronous, fixed per link, a_ji = T - a_ij) has A's age correlation but B's aligned clocks:
it separates "age correlation" from "clock misalignment".
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_cbf as a5  # noqa: E402
from mrdc.comm import CommChannel, Constant, DelayChannel, DelayDist  # noqa: E402
from mrdc.controllers.cbf import M0, SafetyFilter  # noqa: E402
from mrdc.controllers.consensus import ConsensusController  # noqa: E402
from mrdc.graph import disk_graph  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402
from mrdc.metrics import safety_report, wilson  # noqa: E402
from mrdc.sim import Simulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "a5f"
A5E = ROOT / "results" / "a5e" / "a5e_runs.csv"
T_C = a5.T_C
DURATION = 20.0
WARMUP = 1.0
AGE_BINS = np.arange(0, 0.2001, 0.001)  # 1 ms bins, 0..200 ms


# ------------------------------------------------------------------ shared building blocks
class AgeLogFilter(SafetyFilter):
    """SafetyFilter that records the age (t - stamp) of every message it is handed (after warm-up)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hist = np.zeros(len(AGE_BINS) - 1, dtype=np.int64)

    def compute(self, self_id, self_state, neighbor_msgs, t):
        if t > WARMUP and neighbor_msgs:
            ages = np.array([t - m.stamp for m in neighbor_msgs])
            self.hist += np.histogram(ages, AGE_BINS)[0]
        return super().compute(self_id, self_state, neighbor_msgs, t)


class AgeChannel(CommChannel):
    """Oracle channel: hands robot i a snapshot of neighbour j taken exactly ``a_ij`` seconds ago.

    Requires synchronous clocks (every robot publishes and controls at the same instants k*T_c), so the
    true trajectory is piecewise linear with kinks only at the recorded instants and linear interpolation
    reproduces it exactly (single integrator, zero-order hold).

    mode "link"        a_ij drawn once per directed link from U(0, T), independent of a_ji   (group B)
         "reciprocal"  a_ij ~ U(0,T) for i<j, a_ji = T - a_ij (the correlation phases would give)  (B2)
         "iid"         a fresh a_ij ~ U(0, T) at every use                                   (group C)
    u_prev is not reconstructed (zeros): M0 does not read it.
    """

    def __init__(self, mode: str, period: float = T_C):
        assert mode in ("link", "reciprocal", "iid")
        self.mode, self.T = mode, period

    def reset(self, n, rng):
        self.n = n
        self.rng = np.random.default_rng(int(rng.integers(0, 2**32)))
        A = self.rng.uniform(0, self.T, (n, n))
        if self.mode == "reciprocal":
            up = np.triu(np.ones((n, n), bool), 1)
            A = np.where(up, A, 0.0)
            A = A + np.where(up.T, self.T - A.T, 0.0)
        self.A = A
        self.ht: list[float] = []
        self.hx: list[np.ndarray] = []

    def _record(self, t, states):
        if not self.ht or t > self.ht[-1] + 1e-9:
            self.ht.append(float(t))
            self.hx.append(np.array(states, float))

    def start(self, t, states, u_prev, adjacency):
        self._record(t, states)

    def send(self, t, senders, states, u_prev, adjacency):
        self._record(t, states)

    def _pos(self, tq):
        ht = self.ht
        k = int(np.searchsorted(ht, tq, side="right")) - 1
        if k < 0:
            return self.hx[0]
        if k >= len(ht) - 1:
            return self.hx[-1]
        w = (tq - ht[k]) / (ht[k + 1] - ht[k])
        return (1 - w) * self.hx[k] + w * self.hx[k + 1]

    def receive(self, t, receivers, adjacency, states, u_prev):
        self._record(t, states)
        out = []
        for i in receivers:
            if self.mode == "iid":
                ages = self.rng.uniform(0, self.T, self.n)
            else:
                ages = self.A[i]
            box = []
            for j in np.flatnonzero(adjacency[i]):
                if j == i:
                    continue
                a = min(float(ages[j]), t)
                box.append(NeighborMsg(id=int(j), state=self._pos(t - a)[j].copy(), u_prev=np.zeros(2), stamp=t - a))
            out.append(box)
        return out


class PerLinkFixed(DelayDist):
    """Literal group B: one delay per directed link, drawn on first use, then constant (needs sync clocks)."""

    def __init__(self, hi):
        self.hi, self.D = hi, None

    def sample(self, rng, shape, cols=None):
        if self.D is None:
            self.D = rng.uniform(0, self.hi, (shape[0], shape[0]))
        return self.D[:, cols]


class UniformIID(DelayDist):
    """Literal group C: every message draws its own U(0, hi) delay."""

    def __init__(self, hi):
        self.hi = hi

    def sample(self, rng, shape, cols=None):
        return rng.uniform(0, self.hi, shape)


def cross_task(seed, n_side=5, sep=1.5, xin=(4.0, 6.0), yhalf=4.0):
    """Two groups swap sides through the middle. Starts AND goals are >= ``sep`` (= 3 d_safe) apart,
    so the only collision risk is the encounter on the way (a CBF has nothing to do at the end)."""
    rng = np.random.default_rng(10_000 + seed)

    def draw(xlo, xhi, pts):
        while True:
            c = np.array([rng.uniform(xlo, xhi), rng.uniform(-yhalf, yhalf)])
            if all(np.linalg.norm(c - q) >= sep for q in pts):
                return c

    starts, goals = [], []
    for side, (xs, xg) in enumerate(((-1.0, 1.0), (1.0, -1.0))):  # left group goes right, right group goes left
        for _ in range(n_side):
            starts.append(draw(*sorted((xs * xin[0], xs * xin[1])), starts))
    for side, xg in enumerate((1.0, -1.0)):
        for _ in range(n_side):
            goals.append(draw(*sorted((xg * xin[0], xg * xin[1])), goals))
    return np.array(starts), np.array(goals)


def encounters(X, thr=2 * a5.D_SAFE):
    """Number of robot pairs that ever came closer than ``thr`` (sampled every 10 ms)."""
    Y = X[::10]
    d = np.linalg.norm(Y[:, :, None] - Y[:, None], axis=-1)
    iu = np.triu_indices(Y.shape[1], 1)
    return int((d[:, iu[0], iu[1]].min(0) < thr).sum())


def run_one(task):
    """task = dict(scen, gamma, alpha, group, tau_ms, seed). Returns one row."""
    scen, gamma, alpha, group = task["scen"], task["gamma"], task.get("alpha", "linear"), task["group"]
    seed, tau_ms = task["seed"], task.get("tau_ms", 0)
    phase, ch = None, None
    if group == "A":  # random phases, tau = 0
        phase, ch = "random", DelayChannel(0.0, prime_initial=True)
    elif group == "delay":  # a5e style: random phases + fixed tau
        phase, ch = "random", DelayChannel(tau_ms / 1000, prime_initial=True)
    elif group == "sync0":  # ideal reference: synchronous clocks, tau = 0 (age 0)
        ch = DelayChannel(0.0, prime_initial=True)
    elif group == "B":
        ch = AgeChannel("link")
    elif group == "B2":
        ch = AgeChannel("reciprocal")
    elif group == "C":
        ch = AgeChannel("iid")
    elif group == "B_msg":
        ch = DelayChannel(PerLinkFixed(T_C), prime_initial=True)
    elif group == "C_msg":
        ch = DelayChannel(UniformIID(T_C), prime_initial=True)
    else:
        raise ValueError(group)

    def build(x0, nominal):
        ctrl = lambda i: AgeLogFilter(nominal(i), a5.D_SAFE, a5.V_MAX, gamma=gamma, mitigation=M0(), alpha=alpha)
        return Simulation(x0, ctrl, lambda p: disk_graph(p, a5.RADIUS), channel=ch, dt_sim=a5.DT_SIM,
                          control_period=T_C, phase=phase, v_max=a5.V_MAX, seed=seed)

    if scen.startswith("rendezvous"):
        x0 = a5.separated_start(10, 1.5 * np.sqrt(10) + 1.0, seed, 1.5 * a5.D_SAFE)
        sim = build(x0, lambda i: ConsensusController(a5.RV_GAIN))
    elif scen.startswith("circle"):
        x0, goals = a5.swap_circle(8, jitter=0.3, seed=seed)
        sim = build(x0, lambda i: a5.GoTo(goals, swirl=0.6))
    else:  # crossing
        x0, goals = cross_task(seed)
        sim = build(x0, lambda i: a5.GoTo(goals, swirl=0.0))
    traj = sim.run(int(round(DURATION / T_C)))
    X = traj.states
    rep = safety_report(X, a5.D_SAFE)
    s, f, _ = a5.filter_stats(sim)
    hist = sum(c.hist for c in sim.controllers)
    row = dict(scenario=scen, gamma=gamma, alpha=alpha, group=group, tau_ms=tau_ms, seed=seed,
               pen_max=rep["penetration_max"], min_dist=rep["min_distance"], infeasible=f / max(s, 1),
               n_pairs_pen=len(rep["penetration_pairs"]), reach=np.nan, rv_dist=np.nan, enc=np.nan)
    if scen.startswith("rendezvous"):
        row["rv_dist"] = float(np.linalg.norm(X[-1] - X[-1].mean(0), axis=1).mean())
    else:
        goals_ = goals
        row["reach"] = float((np.linalg.norm(X[-1] - goals_, axis=1) < 0.1).mean())
    row["enc"] = encounters(X)
    row["_hist"] = hist
    return row


def pool_map(tasks):
    with Pool(4) as p:
        return p.map(run_one, tasks, chunksize=2)


def save_rows(rows, name):
    import pandas as pd

    h = np.array([r.pop("_hist") for r in rows])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}_runs.csv", index=False)
    np.save(OUT / f"{name}_agehist.npy", h)
    return df, h


def cellstr(g, thr=0.01):
    k, n = int((g.pen_max > thr).sum()), len(g)
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {p:.2f} [{lo:.2f}, {hi:.2f}]"


def pen_stats(g):
    pm = g.pen_max.values * 1e3
    return f"{np.median(pm):.2f} / {np.percentile(pm, 90):.2f} / {pm.max():.1f}"


# ================================================================================ (b)
def part_b():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy import stats

    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(A5E)
    d = d[(d.t_c_ms == 50) & (d.phases == "random") & (d.method == "M0")].drop_duplicates(
        ["scenario", "gamma", "tau_ms", "seed"])
    scens = list(d.scenario.unique())
    thrs = (0.001, 0.002, 0.005, 0.010)
    gam, taus = sorted(d.gamma.unique()), sorted(d.tau_ms.unique())
    md = ["# (b) threshold sensitivity (a5e_runs.csv, M0, T_c = 50 ms, random phases, 20 seeds/cell)\n",
          "Cell = fraction of runs whose deepest penetration exceeds the threshold.\n"]
    fig, axs = plt.subplots(len(scens), len(thrs), figsize=(4.3 * len(thrs), 3.6 * len(scens)), squeeze=False)
    for r, sc in enumerate(scens):
        for c, th in enumerate(thrs):
            Z = np.array([[(d[(d.scenario == sc) & (d.gamma == g) & (d.tau_ms == t)].pen_max > th).mean()
                           for t in taus] for g in gam])
            ax = axs[r, c]
            im = ax.imshow(Z, origin="lower", vmin=0, vmax=1, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(len(taus)), taus, fontsize=7)
            ax.set_yticks(range(len(gam)), gam)
            for i in range(len(gam)):
                for j in range(len(taus)):
                    ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="w" if Z[i, j] < 0.5 else "k")
            ax.set_title(f"{sc}\npen > {th * 1e3:g} mm", fontsize=9)
            ax.set_xlabel("tau [ms]")
            ax.set_ylabel("gamma")
    fig.tight_layout()
    fig.savefig(OUT / "b_threshold_heatmaps.png", dpi=130)
    plt.close(fig)

    for sc in scens:
        md.append(f"\n## {sc}\n")
        for th in thrs:
            md.append(f"\n**threshold {th * 1e3:g} mm**\n\n| gamma \\ tau [ms] | " + " | ".join(map(str, taus)) + " |\n|" + "---|" * (len(taus) + 1))
            for g in gam:
                cells = [f"{(d[(d.scenario == sc) & (d.gamma == g) & (d.tau_ms == t)].pen_max > th).mean():.2f}" for t in taus]
                md.append(f"| {g} | " + " | ".join(cells) + " |")
    # does the ordering flip? (1) gamma ordering at tau=50, (2) tau trend inside each gamma, per threshold
    md.append("\n## Does the conclusion flip? (per threshold)\n")
    md.append("Claim 1: at fixed tau = 50 ms, P(violation) is non-decreasing in gamma. Claim 2: for each gamma, P(violation) "
              "rises with tau (Spearman rho between tau and the 0/1 outcome over the 140 runs of that gamma; "
              "gamma=1 can be all zeros -> n/a).\n")
    md.append("| scenario | threshold | P(viol) at tau=50 for gamma=" + "/".join(map(str, gam)) + " | monotone in gamma | " +
              " | ".join(f"rho(tau) gamma={g}" for g in gam) + " |\n|" + "---|" * (4 + len(gam)))
    flips = []
    for sc in scens:
        for th in thrs:
            ps = [(d[(d.scenario == sc) & (d.gamma == g) & (d.tau_ms == 50)].pen_max > th).mean() for g in gam]
            mono = all(a <= b + 1e-12 for a, b in zip(ps, ps[1:]))
            rhos = []
            for g in gam:
                s = d[(d.scenario == sc) & (d.gamma == g)]
                y = (s.pen_max > th).astype(float)
                rhos.append("n/a" if y.nunique() < 2 else f"{stats.spearmanr(s.tau_ms, y)[0]:+.2f}")
            flips.append(mono)
            md.append(f"| {sc} | {th * 1e3:g} mm | " + " / ".join(f"{p:.2f}" for p in ps) + f" | {'yes' if mono else 'NO'} | " + " | ".join(rhos) + " |")
    md.append(f"\nClaim 1 holds in {sum(flips)}/{len(flips)} (scenario, threshold) combinations.\n")
    # threshold-free: median pen_max by gamma at tau=50 and Kruskal-Wallis
    md.append("\n## Threshold-free: deepest penetration per run at tau = 50 ms\n")
    md.append("| scenario | gamma | median / p90 / max pen_max [mm] |\n|---|---|---|")
    for sc in scens:
        for g in gam:
            s = d[(d.scenario == sc) & (d.gamma == g) & (d.tau_ms == 50)]
            md.append(f"| {sc} | {g} | {pen_stats(s)} |")
        rr = [stats.spearmanr(d[(d.scenario == sc) & (d.gamma == g)].tau_ms, d[(d.scenario == sc) & (d.gamma == g)].pen_max)[0]
              for g in gam]
        md.append(f"| {sc} | Spearman rho(tau, pen_max) over all tau, per gamma={'/'.join(map(str, gam))} | " +
                  " / ".join(f"{x:+.2f}" for x in rr) + " |")
        groups = [d[(d.scenario == sc) & (d.gamma == g) & (d.tau_ms == 50)].pen_max for g in gam]
        h, p = stats.kruskal(*groups)
        md.append(f"| {sc} | Kruskal-Wallis across gamma | H = {h:.1f}, p = {p:.1e} |")
    (OUT / "b_threshold.md").write_text("\n".join(md) + "\n")

    # CCDF of the per-run deepest penetration, colour = gamma, tau = 50 ms (and tau = 0 as a second row)
    cols = dict(zip(gam, ["tab:blue", "tab:green", "tab:orange", "tab:red"]))
    fig, axs = plt.subplots(2, len(scens), figsize=(6 * len(scens), 7.5), squeeze=False)
    for row, tau in enumerate((50, 0)):
        for c, sc in enumerate(scens):
            ax = axs[row, c]
            for g in gam:
                v = np.sort(d[(d.scenario == sc) & (d.gamma == g) & (d.tau_ms == tau)].pen_max.values * 1e3)
                n = len(v)
                xs = np.concatenate([[1e-3], np.maximum(v, 1e-3)])
                ys = np.concatenate([[1.0], 1 - np.arange(1, n + 1) / n])
                ax.step(xs, ys, where="post", color=cols[g], label=f"gamma={g}")
            for th in (1, 2, 5, 10):
                ax.axvline(th, color="grey", ls=":", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel("deepest penetration of the run [mm] (values < 1e-3 plotted at 1e-3)")
            ax.set_ylabel("P(penetration > x)")
            ax.set_title(f"{sc}, tau = {tau} ms, M0 (20 runs per curve)")
            ax.grid(alpha=0.3)
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "b_ccdf.png", dpi=130)
    plt.close(fig)
    print("\n".join(md[-40:]))


# ================================================================================ (c)
GROUPS_C = ("A", "B", "B2", "C", "B_msg", "C_msg")
GAMMAS_C = (1, 5, 20)
SCENS_C = ("rendezvous N=10", "circle swap N=8")


def mcnemar_exact(x, y):
    from scipy import stats

    b = int((x & ~y).sum())
    c = int((~x & y).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(b, b + c, 0.5).pvalue)


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def part_c(nseed=50):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy import stats

    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [dict(scen=sc, gamma=g, group=gr, seed=sd) for sc in SCENS_C for g in GAMMAS_C for gr in GROUPS_C
             for sd in range(nseed)]
    df, H = save_rows(pool_map(tasks), "c")
    df = df.reset_index(drop=True)
    centers = 0.5 * (AGE_BINS[1:] + AGE_BINS[:-1]) * 1e3

    # ---- 1. measured taken-age distribution per group (pooled over scenario, gamma, seeds)
    md = ["# (c) age-equivalence test\n", f"seeds 0..{nseed - 1}; groups {GROUPS_C}; gamma {GAMMAS_C}; M0; tau = 0 (age comes only from the group).\n",
          "## 1. Taken-age distribution actually measured (age = control time - message stamp, after 1 s)\n",
          "| group | what it is | mean [ms] | sd [ms] | p5 / p50 / p95 [ms] | KS distance to U(0,50) |\n|---|---|---|---|---|---|"]
    desc = dict(A="random phases, tau=0", B="sync, fixed age per link (oracle)", B2="sync, fixed per link, a_ji = T - a_ij (oracle)",
                C="sync, fresh age per use (oracle)", B_msg="sync, DelayChannel per-link fixed U(0,50) delay (literal)",
                C_msg="sync, DelayChannel per-message iid U(0,50) delay (literal)")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    cdf_u = np.clip(AGE_BINS[1:] / T_C, 0, 1)
    for gr in GROUPS_C:
        h = H[(df.group == gr).values].sum(0).astype(float)
        p = h / h.sum()
        cdf = np.cumsum(p)
        mean = (p * centers).sum()
        sd = np.sqrt((p * (centers - mean) ** 2).sum())
        q = [centers[np.searchsorted(cdf, x)] for x in (0.05, 0.5, 0.95)]
        ks = np.abs(cdf - cdf_u).max()
        md.append(f"| {gr} | {desc[gr]} | {mean:.1f} | {sd:.1f} | {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} | {ks:.3f} |")
        axs[0].plot(centers, p * 1000 / 1, label=gr, lw=1.5)
        axs[1].plot(AGE_BINS[1:] * 1e3, cdf, label=gr, lw=1.5)
    axs[1].plot(AGE_BINS[1:] * 1e3, cdf_u, "k--", label="U(0,50)")
    axs[0].set_xlim(0, 110)
    axs[1].set_xlim(0, 110)
    axs[0].set_xlabel("taken age [ms]")
    axs[0].set_ylabel("probability per 1 ms bin [1e-3]")
    axs[1].set_xlabel("taken age [ms]")
    axs[1].set_ylabel("CDF")
    axs[0].legend()
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "c_age_distributions.png", dpi=130)
    plt.close(fig)

    # ---- 2. violation rates per cell and group
    md.append("\n## 2. Substantive violation rate (pen > 1 cm) and deepest penetration, per group\n")
    md.append("| scenario | gamma | group | viol. (pen>1 cm), Wilson 95% | pen_max median / p90 / max [mm] | mean pen_max [mm] | infeasible rate |\n|---|---|---|---|---|---|---|")
    for sc in SCENS_C:
        for g in GAMMAS_C:
            for gr in GROUPS_C:
                s = df[(df.scenario == sc) & (df.gamma == g) & (df.group == gr)]
                md.append(f"| {sc} | {g} | {gr} | {cellstr(s)} | {pen_stats(s)} | {s.pen_max.mean() * 1e3:.2f} | {s.infeasible.mean():.2e} |")

    # ---- 3. paired tests
    md.append("\n## 3. Paired comparisons (same seed = same initial condition)\n")
    md.append("McNemar exact on the 1 cm violation flag (b = only first group violates, c = only second); Wilcoxon signed-rank on pen_max; "
              "mean paired difference of pen_max [mm] with bootstrap 95% CI (10000 resamples). Holm adjustment is over the primary "
              "family (A-B, A-C, B-C in every scenario x gamma cell).\n")
    pairs = [("A", "B"), ("A", "C"), ("B", "C"), ("A", "B2"), ("B2", "B"), ("B_msg", "C_msg")]
    rows = []
    rng = np.random.default_rng(0)
    for sc in SCENS_C:
        for g in GAMMAS_C:
            for (x, y) in pairs:
                sx = df[(df.scenario == sc) & (df.gamma == g) & (df.group == x)].set_index("seed").sort_index()
                sy = df[(df.scenario == sc) & (df.gamma == g) & (df.group == y)].set_index("seed").sort_index()
                fx, fy = (sx.pen_max > 0.01).values, (sy.pen_max > 0.01).values
                b, c, pm = mcnemar_exact(fx, fy)
                dd = (sx.pen_max.values - sy.pen_max.values) * 1e3
                if np.all(dd == 0):
                    pw = 1.0
                else:
                    pw = float(stats.wilcoxon(dd, zero_method="wilcox").pvalue)
                bs = rng.choice(dd, (10000, len(dd))).mean(1)
                rows.append(dict(scenario=sc, gamma=g, pair=f"{x} vs {y}", rate_x=fx.mean(), rate_y=fy.mean(), b=b, c=c,
                                 p_mcnemar=pm, p_wilcoxon=pw, diff=dd.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
    R = pd.DataFrame(rows)
    prim = R.pair.isin(["A vs B", "A vs C", "B vs C"])
    for col in ("p_mcnemar", "p_wilcoxon"):
        R.loc[prim, col + "_holm"] = holm(R.loc[prim, col].values)
    R.to_csv(OUT / "c_paired_tests.csv", index=False)
    md.append("| scenario | gamma | pair | rate x / y | b / c | McNemar p (Holm) | Wilcoxon p (Holm) | mean diff pen_max x-y [mm] [95% CI] |\n|---|---|---|---|---|---|---|---|")
    for _, r in R.iterrows():
        ph = lambda a, b: f"{a:.3f} ({b:.3f})" if pd.notna(b) else f"{a:.3f} (-)"
        md.append(f"| {r.scenario} | {r.gamma} | {r.pair} | {r.rate_x:.2f} / {r.rate_y:.2f} | {r.b} / {r.c} | "
                  f"{ph(r.p_mcnemar, r.p_mcnemar_holm)} | {ph(r.p_wilcoxon, r.p_wilcoxon_holm)} | {r['diff']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] |")

    # ---- 4. figure: violation rate and mean pen by group
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    xs = np.arange(len(GROUPS_C))
    for k, (sc, ax) in enumerate(zip(SCENS_C, axs)):
        for gi, g in enumerate(GAMMAS_C):
            vals = [df[(df.scenario == sc) & (df.gamma == g) & (df.group == gr)].pen_max.mean() * 1e3 for gr in GROUPS_C]
            ax.bar(xs + (gi - 1) * 0.27, vals, 0.27, label=f"gamma={g}")
        ax.set_xticks(xs, GROUPS_C)
        ax.set_ylabel("mean deepest penetration [mm]")
        ax.set_title(sc)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "c_penetration_by_group.png", dpi=130)
    plt.close(fig)
    (OUT / "c_equivalence.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ============================================================================ (d1), (d2)
def part_d(which):
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    taus = (0, 20, 50)
    if which == "d1":
        gam, alpha, scens = (1, 10, 100), "cubic", ("rendezvous N=10", "circle swap N=8")
    else:
        gam, alpha, scens = (1, 5, 20), "linear", ("crossing N=10",)
    tasks = [dict(scen=sc, gamma=g, alpha=alpha, group="delay", tau_ms=t, seed=sd)
             for sc in scens for g in gam for t in taus for sd in range(20)]
    df, _ = save_rows(pool_map(tasks), which)
    md = [f"# ({which}) {alpha} alpha, M0, random phases, 20 seeds/cell\n",
          "| scenario | gamma | tau [ms] | viol. (pen>1 cm), Wilson 95% | pen_max median / p90 / max [mm] | min dist [m] (min over runs) | pairs closer than 2 d_safe (mean) | mission |\n|---|---|---|---|---|---|---|---|"]
    for (sc, g, t), s in df.groupby(["scenario", "gamma", "tau_ms"], sort=False):
        mis = f"final dist to centre {s.rv_dist.mean():.3f} m" if sc.startswith("rend") else f"reached {s.reach.mean():.2f}"
        md.append(f"| {sc} | {g} | {t} | {cellstr(s)} | {pen_stats(s)} | {s.min_dist.min():.3f} | {s.enc.mean():.1f} | {mis} |")
    if which == "d1":  # side by side with linear (same seeds, same starts) from a5e
        e = pd.read_csv(A5E)
        e = e[(e.t_c_ms == 50) & (e.phases == "random") & (e.method == "M0") & e.gamma.isin([1, 5, 20, 100])
              & e.tau_ms.isin(taus) & (e.seed < 20)].drop_duplicates(["scenario", "gamma", "tau_ms", "seed"])
        md.append("\n## Reference: linear alpha, same seeds (a5e_runs.csv)\n\n| scenario | gamma | tau [ms] | viol. (pen>1 cm) | pen_max median / p90 / max [mm] |\n|---|---|---|---|---|")
        for (sc, g, t), s in e.groupby(["scenario", "gamma", "tau_ms"], sort=False):
            md.append(f"| {sc} | {g} | {t} | {cellstr(s)} | {pen_stats(s)} |")
    (OUT / f"{which}_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def part_d2_sync():
    """Reference for (d2): synchronous clocks, tau = 0 -> the guarantee should hold (gamma*T_c <= 1)."""
    gam = (1, 5, 20)
    df, _ = save_rows(pool_map([dict(scen="crossing N=10", gamma=g, group="sync0", seed=sd) for g in gam for sd in range(20)]), "d2s")
    md = ["# (d2 reference) crossing, synchronous clocks, tau = 0\n", "| gamma | gamma*T_c | viol. (pen>1 cm) | pen_max median / p90 / max [mm] | min dist [m] | reached |\n|---|---|---|---|---|---|"]
    for g, s in df.groupby("gamma"):
        md.append(f"| {g} | {g * T_C:g}{'†' if g * T_C > 1 else ''} | {cellstr(s)} | {pen_stats(s)} | {s.min_dist.min():.3f} | {s.reach.mean():.2f} |")
    (OUT / "d2s_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def part_time():
    for t in (dict(scen="rendezvous N=10", gamma=5, group="A", seed=0), dict(scen="rendezvous N=10", gamma=5, group="B", seed=0),
              dict(scen="circle swap N=8", gamma=5, group="C", seed=0), dict(scen="rendezvous N=10", gamma=5, group="B_msg", seed=0),
              dict(scen="crossing N=10", gamma=5, group="delay", tau_ms=50, seed=0),
              dict(scen="circle swap N=8", gamma=100, alpha="cubic", group="delay", tau_ms=50, seed=0)):
        t0 = time.time()
        r = run_one(t)
        print({k: t[k] for k in ("scen", "group")}, f"{time.time() - t0:.1f}s pen_max={r['pen_max']:.4f} reach={r['reach']} enc={r['enc']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "b":
        part_b()
    elif cmd == "c":
        part_c(int(sys.argv[2]) if len(sys.argv) > 2 else 50)
    elif cmd in ("d1", "d2"):
        part_d(cmd)
    elif cmd == "d2s":
        part_d2_sync()
    elif cmd == "time":
        part_time()
