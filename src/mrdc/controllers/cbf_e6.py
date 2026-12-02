"""E6 exploratory prototypes around the CBF "infeasible -> slack" fallback (opt-in, never used by E5).

Nothing here changes ``cbf.py``. Everything is a NEW class; with its defaults the new filter reproduces
``SafetyFilter`` bit for bit (tested: tests/test_cbf_e6.py). Purpose: E5 found that, in amr-rendezvous
with long outages, M5 (age-inflated margin) collides far more than M0 and that infeasible-QP runs
collide a lot. Hypothesis (to be tested, experiments/e6_explore.py): the all-rows slack fallback gives
the inflated (age-made) rows the same weight as the true d_safe rows, so a robot that is already
"inside" an inflated margin is pushed wherever it satisfies the inflated rows best.

Prototypes (all opt-in):
  A  ``fallback="layered"``  rows at the ORIGINAL d_safe stay hard; only the age-made extra margin may be
                             relaxed (slack). If even the d_safe rows are infeasible: the usual all-rows slack.
  B  ``CapMargin(inner)``     a Mitigation wrapper: radius_k <= max(d_safe, believed distance_k - eps), so the
                             inflation itself can never make h < 0.
  C  ``fallback="stop"``     already in SafetyFilter (control arm).
  D  ``fallback="weighted"`` one soft QP: d_safe rows with weight rho, inflated rows with weight
                             rho * ``infl_weight`` (< 1), no hard pair rows.
``log`` (a list) records every infeasible event WITHOUT changing the output (diagnostic hook).
"""

from __future__ import annotations

import time

import numpy as np
from qpsolvers import solve_qp

from mrdc.controllers.cbf import Mitigation, Prepared, SafetyFilter

NEW_FALLBACKS = ("layered", "weighted")


class CapMargin(Mitigation):
    """Prototype B: never ask for more separation than the robot currently believes it has (minus eps).

    Why: if the believed distance is already below the inflated radius, the inflated row has h < 0 and
    the QP can become infeasible purely because of the inflation. Capping keeps h >= ~2 d eps > 0 for
    every row whose believed distance is >= d_safe; rows already inside the ORIGINAL d_safe keep it.
    M6 ghost rows are left alone unless ``cap_ghost`` (their radius is a worst-case reachability bound).
    """

    def __init__(self, inner: Mitigation, eps: float = 0.01, cap_ghost: bool = False):
        self.inner, self.eps, self.cap_ghost = inner, float(eps), bool(cap_ghost)
        self.name = inner.name + "+cap"
        self.needs_report = inner.needs_report

    def prepare(self, self_state, msgs, t, d_safe):
        prep = self.inner.prepare(self_state, msgs, t, d_safe)
        if not len(msgs):
            return prep
        dist = np.linalg.norm(np.asarray(self_state[:2], float)[None, :] - prep.positions, axis=1)
        cap = np.maximum(d_safe, dist - self.eps)
        rad = np.minimum(prep.d_safe, cap)
        if prep.one_sided is not None and not self.cap_ghost:
            rad = np.where(prep.one_sided, prep.d_safe, rad)
        return Prepared(prep.positions, rad, prep.one_sided, prep.n_rep_missing, prep.n_never_heard)


class SafetyFilterE6(SafetyFilter):
    """SafetyFilter + prototypes A / D fallbacks + diagnostic log. Defaults == SafetyFilter exactly."""

    def __init__(self, *args, fallback: str = "slack", infl_weight: float = 0.01, log: list | None = None, **kw):
        self.fallback_e6 = fallback if fallback in NEW_FALLBACKS else None
        super().__init__(*args, fallback="slack" if self.fallback_e6 else fallback, **kw)
        self.infl_weight = float(infl_weight)
        self.log = log
        self.n_layer_slack = 0  # round-2 record: layered fell back to all-rows slack (d_safe rows infeasible too)

    @classmethod
    def from_filter(cls, f: SafetyFilter, **kw) -> "SafetyFilterE6":
        """Same nominal / mitigation / params as an existing filter (used to swap into a built sim)."""
        return cls(f.nominal, f.d_safe, f.v_max, gamma=f.gamma, mitigation=f.mitigation, slack_penalty=f.rho,
                   solver=f.solver, alpha=f.alpha, obstacles=f.obstacles, obstacle_clearance=f.obstacle_clearance, **kw)

    # soft QP with some hard rows: min ||u-u_nom||^2 + sum_k 2*rho_k/2 s_k^2 ... (same scaling as _slack: 2*rho_k)
    def _soft(self, u_nom, G_h, b_h, G_s, b_s, rho_s, box):
        ms = len(b_s)
        P = np.diag(np.concatenate([[2.0, 2.0], 2.0 * np.asarray(rho_s, float)]))
        q = np.concatenate([-2.0 * u_nom, np.zeros(ms)])
        A = np.vstack([np.hstack([G_h, np.zeros((len(b_h), ms))]), np.hstack([G_s, -np.eye(ms)])])
        b = np.concatenate([b_h, b_s])
        lb = np.concatenate([np.full(2, -box), np.zeros(ms)])
        ub = np.concatenate([np.full(2, box), np.full(ms, np.inf)])
        sol = solve_qp(P, q, A, b, lb=lb, ub=ub, solver=self.solver)
        return None if sol is None else sol[:2]

    def _layers(self, p_i, prep):
        """-> (G_base, b_base, G, b, infl mask over pair rows). base = rows at the original d_safe (+ obstacles)."""
        m = len(prep.positions)
        base = Prepared(prep.positions, np.full(m, self.d_safe))
        Gb, bb = self._constraints(p_i, base)
        G, b = self._constraints(p_i, prep)
        infl = prep.d_safe > self.d_safe + 1e-12
        if prep.one_sided is not None:
            infl = infl | prep.one_sided
        return Gb, bb, G, b, infl

    def compute(self, self_id, self_state, neighbor_msgs, t):
        if self.fallback_e6 is None and self.log is None:
            return super().compute(self_id, self_state, neighbor_msgs, t)
        u_nom = np.asarray(self.nominal.compute(self_id, self_state, neighbor_msgs, t), dtype=float)
        p_i = np.asarray(self_state[:2], dtype=float)
        prep = self.mitigation.prepare(self_state, neighbor_msgs, t, self.d_safe)
        if self.mitigation.needs_report:
            self._report = (float(t), {m.id: m.age(t) for m in neighbor_msgs})
        if prep.one_sided is not None or prep.n_rep_missing or prep.n_never_heard:
            self.stats.n_ghost += 0 if prep.one_sided is None else int(prep.one_sided.sum())
            self.stats.n_rep_missing += prep.n_rep_missing
            self.stats.n_never_heard += prep.n_never_heard
        self.stats.n_rows += len(neighbor_msgs)
        G, b = self._constraints(p_i, prep)
        box = self.v_max / np.sqrt(2.0)
        t0 = time.perf_counter()
        u = self._hard(u_nom, G, b, box)
        mode = "feasible"
        if u is None:
            self.stats.n_infeasible += 1
            m = len(prep.positions)
            if self.fallback == "stop":
                u, mode = np.zeros(2), "stop"
            elif self.fallback_e6 == "layered":
                Gb, bb, G, b, infl = self._layers(p_i, prep)
                sel = np.zeros(len(b), bool)
                sel[:m] = infl
                u = self._soft(u_nom, Gb, bb, G[sel], b[sel], np.full(int(sel.sum()), self.rho), box) if sel.any() else None
                mode = "layered"
                if u is None:  # d_safe rows infeasible too (or nothing to relax): the usual all-rows slack
                    u, mode = self._slack(u_nom, G, b, box), "layered->slack"
                    self.n_layer_slack += 1
            elif self.fallback_e6 == "weighted":
                Gb, bb, G, b, infl = self._layers(p_i, prep)
                sel = np.zeros(len(b), bool)
                sel[:m] = infl
                G_s = np.vstack([Gb, G[sel]])
                b_s = np.concatenate([bb, b[sel]])
                rho = np.concatenate([np.full(len(bb), self.rho), np.full(int(sel.sum()), self.rho * self.infl_weight)])
                u, mode = self._soft(u_nom, np.zeros((0, 2)), np.zeros(0), G_s, b_s, rho, box), "weighted"
            else:
                u, mode = self._slack(u_nom, G, b, box), "slack"
            if u is None:
                u, mode = np.zeros(2), mode + "->zero"
            if self.log is not None:
                self._record(t, self_id, p_i, neighbor_msgs, prep, G, b, u_nom, u, box, mode)
        self.stats.solve_times.append(time.perf_counter() - t0)
        self.stats.n_solves += 1
        if np.linalg.norm(u - u_nom) > 1e-9:
            self.stats.n_modified += 1
        return np.asarray(u, dtype=float)

    def _record(self, t, i, p_i, msgs, prep, G, b, u_nom, u, box, mode):
        m = len(prep.positions)
        diff = p_i[None, :] - prep.positions
        dist = np.linalg.norm(diff, axis=1)
        base = Prepared(prep.positions, np.full(m, self.d_safe))
        Gb, bb = self._constraints(p_i, base)
        base_hard = self._hard(u_nom, Gb, bb, box) is not None  # would the d_safe rows alone be satisfiable?
        s = np.maximum(G @ u - b, 0.0)
        self.log.append(dict(
            t=float(t), i=int(i), ids=np.array([mm.id for mm in msgs]), p_i=p_i.copy(), pos=prep.positions.copy(),
            ages=np.array([mm.age(t) for mm in msgs]), rad=prep.d_safe.copy(), dist_bel=dist,
            h_infl=dist**2 - prep.d_safe**2, h_base=dist**2 - self.d_safe**2, s=s[:m], u_nom=u_nom.copy(), u=u.copy(),
            base_feasible=bool(base_hard), mode=mode, ghost=None if prep.one_sided is None else prep.one_sided.copy()))
