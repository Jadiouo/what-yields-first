"""Appendix tables of the paper (supplementary material), generated from result files, not typed.

Run:   .venv/bin/python experiments/paper_tables.py            # writes tables/*.md (folder is created if missing)

Every table function returns markdown that ends with an HTML comment naming the function and its input files.
Hand-typed numbers exist only for parameters (platform constants, rule constants); each is marked with the file and
line it was read from. Everything else is computed from the CSV / JSON files in results/ or parsed from the
summary notes (used where the raw per-run files are gone: E3 age summary, E4 replay table,
E5 Holm table, literature search log). Those notes are not distributed with this repository: the four tables that need them
(A1, A2, C2d, D1) are skipped with a message when the notes are missing. Table C3 needs the git tags of the private
development repository and is skipped in the same way.

Light job: pandas/scipy only, no simulation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "tables"

R = ROOT / "results"
DOCS = ROOT / "docs" / "research"  # optional summary notes; not distributed (see the docstring)

# --------------------------------------------------------------------------- small helpers
_cache: dict = {}


def csv(path: str) -> pd.DataFrame:
    if path not in _cache:
        _cache[path] = pd.read_csv(ROOT / path)
    return _cache[path]


def jsn(path: str):
    return json.loads((ROOT / path).read_text())


def md(header: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(header) - 1))
    sep = ["---:" if a == "r" else ":---" for a in align]
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def src(func: str, *files: str) -> str:
    return f"\n\n<!-- src: experiments/paper_tables.py::{func}; inputs: {', '.join(files)} -->\n"


def pct(x, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def fp(p: float) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    if p == 0:
        return "<1e-5"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


ARM = {
    "M0": "baseline", "M5": "age-aware", "M5A": "margin-first", "M5C": "stop",
    "M5cap09": "age-aware, cap 0.9 m", "M5cap12": "age-aware, cap 1.2 m", "DM5": "matched uniform enlargement",
    "CAP69": "age-aware, cap 0.69 d_s", "CAP92": "age-aware, cap 0.92 d_s",
    "U25": "uniform +0.25 d_s", "U50": "uniform +0.5 d_s", "U100": "uniform +1 d_s",
    "S70": "one robot, whole run, +0.7 d_s", "S100": "one robot, whole run, +1 d_s", "S150": "one robot, whole run, +1.5 d_s", "S250": "one robot, whole run, +2.5 d_s",
    "L70": "one robot, late, +0.7 d_s", "L100": "one robot, late, +1 d_s", "L150": "one robot, late, +1.5 d_s", "L250": "one robot, late, +2.5 d_s",
}
PLAT_NAME = {"amr": "warehouse", "drone": "drone"}


def an(a: str) -> str:
    return ARM.get(a, a)


def cn(cell: str) -> str:
    """Cell name in words: 'amr-rendezvous-N20' -> 'warehouse, gathering, 20 robots'."""
    m = re.match(r"(amr|drone)-(rendezvous|lattice|crossing|swap|corridors)(?:-N(\d+))?$", cell)
    p, sc, n = m.groups()
    sc = {"rendezvous": "gathering", "lattice": "tight formation"}.get(sc, sc)
    return f"{PLAT_NAME[p]}, {sc}" + (f", {n} robots" if n else "")


def plat(cell: str) -> str:
    return "amr" if cell.startswith("amr") else "drone"


def load_platforms() -> dict:
    from motivation_lib import PLATFORMS  # experiments/motivation_lib.py, lines 39-47

    return PLATFORMS


def d_safe_of(cell: str) -> float:
    return load_platforms()[plat(cell)]["d_safe"]


def with_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Add min_dist / d_safe and the two threshold flags (E5/E6 CSVs carry min_dist in metres)."""
    df = df.copy()
    ds = df["cell"].map(lambda c: d_safe_of(c))
    df["ratio"] = df["min_dist"] / ds
    df["below83"] = df["ratio"] < 0.83
    return df


def mcnemar_one_sided(a_event: np.ndarray, b_event: np.ndarray) -> tuple[int, int, float]:
    """b = a only, c = b only; exact one-sided p that `a` is more often an event than `b`."""
    b = int((a_event & ~b_event).sum())
    c = int((~a_event & b_event).sum())
    p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
    return b, c, float(p)


# ============================================================================ S1: code names
def table_s1_codes() -> str:
    rows = [
        ["M0", "baseline filter", "arm name in all result files"],
        ["M5", "age-aware margin (no upper limit)", "arm name"],
        ["slack fallback (`fallback=\"slack\"`, default)", "equal relaxation", "default of `SafetyFilter`; used by every `M0` and `M5` row"],
        ["A (`fallback=\"layered\"`), arm `M5A`", "margin-first relaxation", "arm name"],
        ["C (`fallback=\"stop\"`), arm `M5C`", "stop", "arm name"],
        ["`M5cap09`, `M5cap12`", "age-aware margin, added distance capped at 0.9 m / 1.2 m (warehouse robots)", "arm name"],
        ["`CAP69`, `CAP92`", "the same two caps as 0.69 and 0.92 safety distances, used for both sizes", "arm name"],
        ["`DM5`", "matched uniform enlargement (one fixed extra distance for every neighbour, sized to the average progress loss of `M5`)", "arm name"],
        ["`U25`, `U50`, `U100`", "uniform enlargement by 0.25, 0.5, 1 safety distance", "arm name"],
        ["`S70`, `S100`, `S150`, `S250`", "one robot with its circle enlarged for the whole run by 0.7, 1.0, 1.5, 2.5 safety distances", "arm name"],
        ["`L70`, `L100`, `L150`, `L250`", "same enlargements, applied to that robot only from t = 8.0 s for 0.8 s (\"late\")", "arm name"],
        ["`rendezvous`", "gathering", "`scenario`, `cell` columns"],
        ["`swap`, `crossing`, `corridors`", "passing scenarios", "same"],
        ["`lattice`", "tight formation (targets 0.8 safety distances apart)", "same"],
        ["`amr`", "warehouse robot", "`platform`, `cell` columns"],
        ["L0, L2", "simulation, ROS 2", "files `l0_runs.csv`, `l2_runs.csv`"],
        ["`below_083`", "too close (closest approach below 83% of the safety distance)", "column"],
        ["`collided`, `body_contact`", "touched (closest approach below the body contact distance)", "columns"],
        ["P", "progress: fraction of the initial task error removed by the end of the run, or at the first body contact if one occurs earlier (1 = done, below 0 = more spread out than at the start); \"completed\" means P >= 0.5", "column"],
        ["`reach`", "reached the gathering point: at some time before the first body contact the largest distance between two robots was at most 4 safety distances (gathering scenarios only)", "column"],
        ["`stall_frac`", "share of robot-steps (up to the first body contact or the end) in which a robot moved slower than 5% of its top speed (\"nearly still\")", "column"],
        ["`rho1`, `norm`, `weighted`, `layered`, `oneA`, `nodbl`, `sym`, `cap0.3` ... `cap1.5`", "closed-loop replay variants of Table B9 (`layered` = margin-first relaxation)", "column `variant` of `results/e7_mechanism/redteam/cl_runs.csv`"],
        ["E3", "age measurement", "Appendix A"],
        ["E4", "replay check (measured communication replayed in simulation, compared with ROS 2, outages off)", "Appendix A"],
        ["E5", "discovery study (simulation; where the failure was first seen)", "Appendix B, C"],
        ["E6", "first simulation study (remedies and passing scenarios)", "Appendix C, E"],
        ["E7", "first ROS 2 batch (gathering, outages on)", "Appendix C, E"],
        ["E7b", "outages-off control and repeat (ROS 2)", "Appendix C, E, F"],
        ["E8, Part D / Part S", "single-outage ROS 2 experiment / ROS 2 scenario check (each with a simulation twin on the same seeds)", "Appendix C, E"],
        ["E9, Parts N, G, F", "robot-count and formation study; Part F = single-robot controls, uniform enlargement and caps", "Appendix B, C, E"],
        ["Other arms (`M1p99`, `M2`, `P`, `M6`, `M5M6`, `M0C`, `M6A`, `M5M6A`, `D`)", "earlier remedies and controls; not discussed in the paper", "E5, E6 files"],
    ]
    return md(["Internal code", "Name in the text and in the tables", "Where the code appears"], rows, "lll") + src(
        "table_s1_codes", "hand-typed names", "experiments/e5_run.py", "experiments/e6_run.py",
        "experiments/e9_run.py")


# ============================================================================ A: age and fidelity
def _overload_cells() -> set[str]:
    txt = (DOCS / "e3-results.md").read_text()
    out = set()
    for line in txt.splitlines():
        m = re.match(r"\| (n\d+_tc\d+_\S+) \*\*\[OVERLOAD\]\*\* \|", line)
        if m:
            out.add(m.group(1))
    return out


def table_a1_age() -> str:
    c = csv("results/e3/e3_cells.csv")
    over = _overload_cells()
    rows = []
    for _, r in c.iterrows():
        m = re.match(r"n(\d+)_tc(\d+)_m(N|1)_(RE|BE)_(idle|load)", r.cell)
        n, tc, mm, qos, load = m.groups()
        notes = []
        if mm == "1":
            notes.append("one process")
        if qos == "BE":
            notes.append("best-effort")
        if load == "load":
            notes.append("CPU load")
        if r.cell in over:
            notes.append("overloaded")
        rows.append([n, tc, ", ".join(notes) or "baseline setting" if (n, tc) == ("10", "20") and not notes else (", ".join(notes) or "-"),
                     int(r.runs), f"{r.A_mean_ms:.2f}", f"{r.A_p50_ms:.2f}", f"{r.A_p99_ms:.2f}", f"{r.a0_mean_ms:.2f}",
                     f"{r.extra_mean_ms:.2f}", pct(r.frac_nonlatest, 1)])
    t = md(["Robots", "T_c (ms)", "Setting", "Runs", "Age mean (ms)", "p50", "p99", "Phase part (ms)", "Extra part (ms)",
            "Not newest"], rows, "rrlrrrrrrr")
    return t + src("table_a1_age", "results/e3/e3_cells.csv", "E3 summary note (overload tags; not distributed)")


def table_a2_replay() -> str:
    txt = (DOCS / "e4-results.md").read_text()
    rows = []
    for line in txt.splitlines():
        m = re.match(r"\| (\d+) \| (\w+) \| ([\d.]+) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \|$", line)
        if m and int(m.group(1)) <= 12:
            cell, scen, mm, r0, r1, r2, lvl = m.groups()
            rows.append([int(cell) + 1, scen.replace("rendezvous", "gathering").replace("single_through", "single through"), mm, r0, r1, r2])
    assert len(rows) == 13, len(rows)
    # the sentences in the note below are checked against the parsed rows
    assert all(r[4].endswith("equ/equ") and r[5].endswith("equ/equ") for r in rows)
    assert [r[3].endswith("NOT/NOT") for r in rows].count(True) == 2 and all(r[3].endswith("NOT/NOT") for r in rows[:2])
    t = md(["Cell", "Scenario", "Mean penetration of the safety distance, ROS 2 (mm)", "Replay 0: ratio (90% CI) verdict", "Replay 1", "Replay 2"],
           rows, "llrlll")
    note = ("\n\nRatio = mean penetration in ROS 2 divided by mean penetration in the replay, paired by seed (10 robots, baseline filter, no injected outages, 40 ROS 2 runs per cell, 520 in total). "
            "Replay 0 draws message ages independently from the run's measured age distribution; replay 1 adds the run's measured control phases and per-link delay distributions; "
            "replay 2 additionally replays each link's measured delays and losses in time order. Verdicts for the two equivalence bounds, [0.80, 1.25] and [0.83, 1.21]: "
            "equ = the whole interval lies inside the bound, NOT = entirely outside, inc = otherwise. Replay 1 and replay 2 are equivalent in all 13 cells under both bounds; "
            "replay 0 is not (cells 1 and 2 are outside the main bound and several others are inconclusive), so matching the age distribution alone is not enough. Five cells (3, 4, 5, 8, 13) have run-to-run variation in ROS 2 wider than the bound; their verdicts are descriptive. "
            "This is a replay of measured communication, not a comparison of the simulator's own channel model with ROS 2.")
    return t + note + src("table_a2_replay", "E4 summary note (13-cell replay table; per-run ROS 2 logs behind it are lost; not distributed)")


# ============================================================================ B: parameters and rule
def table_b1_platform() -> str:
    from mrdc.scenarios import make_scenario

    P = load_platforms()
    rows = []

    def both(label, f, src_note=""):
        rows.append([label, f("amr"), f("drone"), src_note])

    both("Body radius r_body (m)", lambda k: P[k]["r_body"], "motivation_lib.py:39,42 (assumed: circumscribed radius of a 0.9 x 0.6 m footprint; Crazyflie-class plus guard)")
    both("Clearance margin (m)", lambda k: P[k]["margin"], "motivation_lib.py:39,42 (assumed planner clearance)")
    both("Safety distance d_s = 2 r_body + margin (m)", lambda k: f"{P[k]['d_safe']:.2f}", "motivation_lib.py:45")
    both("Body contact distance 2 r_body (m)", lambda k: f"{2 * P[k]['r_body']:.2f}", "derived")
    both("Body contact as share of d_s", lambda k: pct(2 * P[k]["r_body"] / P[k]["d_safe"]), "derived")
    both("Top speed v_max (m/s)", lambda k: P[k]["v_max"], "motivation_lib.py:39,42")
    both("Control period T_c (ms)", lambda k: P[k]["t_c_ms"], "motivation_lib.py:39,42")
    both("Barrier gain gamma = 2.5 v_max / d_s (1/s)", lambda k: f"{P[k]['gamma']:.3f}", "motivation_lib.py:47")
    both("A_max = 2 T_c (ms)", lambda k: f"{2 * P[k]['t_c_ms']:.0f}", "e5_run.py:74-76 (convention)")
    both("A_cap = 5 A_max (ms)", lambda k: f"{10 * P[k]['t_c_ms']:.0f}", "e5_run.py:79-80 (convention)")
    sc = {k: make_scenario("rendezvous", 10, 0, d_safe=P[k]["d_safe"], v_max=P[k]["v_max"]) for k in P}
    both("Communication radius (m)", lambda k: f"{sc[k].comm_radius:.2f}", "scenarios.py:166 (8 d_s)")
    both("Gathering start square, 10 robots (m)", lambda k: f"{(1.5 * math.sqrt(10) + 1) * P[k]['d_safe'] / 0.5:.2f}", "scenarios.py:174-177")
    both("Minimum start separation (m)", lambda k: f"{1.5 * P[k]['d_safe']:.2f}", "scenarios.py:179 (1.5 d_s)")
    both("Gathering controller: consensus gain (1/s)", lambda k: f"{0.5 * 0.5 / P[k]['d_safe']:.3f}", "scenarios.py:24,176-178 (0.5 x 0.5 / d_s)")
    both("Go-to controller gain (1/s), passing scenarios and tight formation", lambda k: "1.5", "scenarios.py:51 (not scaled with d_s); swirl 0.6 rad except crossing and corridors (0)")
    t1 = md(["Quantity", "Warehouse robot", "Drone"], [r[:3] for r in rows], "lrr")
    srows = []
    for name, n in (("rendezvous", 5), ("rendezvous", 10), ("rendezvous", 20), ("lattice", 10), ("swap", 10), ("crossing", 10), ("corridors", 10)):
        d = {k: make_scenario(name, n, 0, d_safe=P[k]["d_safe"], v_max=P[k]["v_max"]) for k in P}
        label = {"rendezvous": "gathering", "lattice": "tight formation"}.get(name, name)
        srows.append([f"{label}, {n} robots", f"{d['amr'].duration:.1f}", f"{d['drone'].duration:.1f}"])
    t2 = md(["Scenario", "Run length, warehouse (s)", "Run length, drone (s)"], srows, "lrr")
    srcs = "; ".join(f"{r[0]} = {r[3]}" for r in rows)
    return (t1 + "\n\nRun lengths (simulated seconds; the ROS 2 runs use the same lengths):\n\n" + t2 +
            src("table_b1_platform", "experiments/motivation_lib.py", "src/mrdc/scenarios.py (make_scenario)", "experiments/e5_run.py",
                "parameter sources, file:line: " + srcs))


def table_b2_constants() -> str:
    rows = [
        ["Simulation time step", "1 ms", "e5_run.py:64 (DT_SIM)"],
        ["Control phase of each robot", "uniform random in [0, T_c), fixed by the seed", "e5_channels.py:262"],
        ["Message delay", "sum of two log-normal delays: median 1 ms, sigma 0.5 (local transport) and median 3.5 ms, sigma 0.9 (assumed wireless link)", "e5_channels.py:242"],
        ["Random message loss", "1% Bernoulli per message (assumed)", "e5_channels.py:243"],
        ["Outage model", "per robot, alternating good and bad states with exponential durations; mean bad 0.3 s, long-run bad share 2% (mean good 14.7 s); while a robot is bad it neither sends nor receives; assumed, not measured", "e5_channels.py:244, 46-72"],
        ["Single outage (ROS 2 outage-length experiment)", "robot (seed mod 10) is cut off from t = 8.0 s for D = 0.5, 0.6 or 0.8 s; no other outage", "e8_run.py:56-57; e5_channels.py:75"],
        ["Ages before 0.5 s", "ignored in age statistics (start-up)", "e5_run.py:68"],
        ["Slack weight rho (both relaxations)", "1e4, one fixed value, not tuned (Table B9 replays rho = 1)", "cbf.py:401; cbf_e6.py:125"],
        ["Barrier function", "h = squared distance between the two robots minus d squared; linear class-K function alpha(h) = gamma h; each robot takes half of the pair budget (factor 1/2)", "cbf.py:403, 444-465"],
        ["Command bound", "each velocity component at most v_max / sqrt(2) in absolute value", "cbf.py:509"],
        ["QP solver", "quadprog (qpsolvers 4.13.0, quadprog 0.1.13 in the recorded robot-count study runs; earlier result tables do not record package versions, and a spot check of 27 and 21 rows on two machines with different numpy and scipy versions was bit-for-bit identical)", "results/e9/l0_runs.csv; e5-results.md section 1; e6-results.md section 1"],
        ["ROS 2", "one process per robot, QoS RELIABLE, injected outages dropped at the nodes by the same outage table as the simulation; all processes on one computer; a start-up handshake delays the start until every process has heard every other (runs in which a link stayed dead were discarded and repeated)", "common.py:46,136-150"],
    ]
    t = md(["Item", "Value"], [r[:2] for r in rows], "ll")
    return t + src("table_b2_constants", "src/mrdc/e5_channels.py", "src/mrdc/controllers/cbf.py", "experiments/e5_run.py", "experiments/e8_run.py",
                   "parameter sources, file:line: " + "; ".join(f"{r[0]} = {r[2]}" for r in rows))


def table_b3_rule_cases() -> str:
    rows = [
        ["1", "A_ij <= A_max and j's report is present", "a_ji (the age j reported)"],
        ["2", "A_ij > A_max (the message itself is stale)", "a_ji + A_ij"],
        ["3", "j's report is missing from the message", "A_ij"],
        ["4", "j's last computation used no message from i", "a_ji replaced by A_cap, then rule 1 or 2"],
    ]
    return md(["Rule", "Condition", "Second age term in the added distance"], rows, "llr") + src(
        "table_b3_rule_cases", "src/mrdc/controllers/cbf.py lines 232-294 (class M5), hand-typed from the docstring and code")


def table_b4_variants() -> str:
    d = csv("results/e9/l0_runs.csv")
    base = d[d.arm_kind.isin(["U", "S", "L", "C"]) & (d.n == 10) & (d.scenario == "rendezvous")]
    rows = []
    desc = {"U": "every neighbour gets the same extra distance; original rule otherwise",
            "S": "one robot (seed mod 10): all constraints involving it enlarged for the whole run",
            "L": "same robot and amounts, but only for 8.0 <= t < 8.8 s",
            "C": "age-aware margin with the added distance capped"}
    for (kind, arm), g in base.groupby(["arm_kind", "arm"], sort=False):
        ex = g.groupby("platform").extra_m.first()
        rows.append([an(arm), desc[kind], f"{g.arm_mult.iloc[0]:.3f}", f"{ex['amr']:.3f}", f"{ex['drone']:.3f}"])
    fro = jsn("results/e5/frozen.json")["delta_DM5"]
    rows.append(["age-aware, cap 0.9 m / 1.2 m (ROS 2 and simulation twin)", "same cap, warehouse robots only", "0.692 / 0.923", "0.9 / 1.2", "-"])
    rows.append([an("DM5"), "every neighbour gets one fixed extra distance, sized to match the age-aware margin's average progress loss; warehouse 0.325 m in all cells, drone 0.075 m in passing and 0.149 m in gathering (calibration failed there)",
                 f"{fro['amr-rendezvous'] / 1.3:.3f} / {fro['drone-rendezvous'] / 0.3:.3f}", f"{fro['amr-rendezvous']}", f"{fro['drone-rendezvous']:.3f}"])
    return md(["Arm", "Meaning", "Multiple of d_s", "Warehouse (m)", "Drone (m)"], rows, "llrrr") + src(
        "table_b4_variants", "results/e9/l0_runs.csv (columns arm_kind, arm_mult, extra_m)", "results/e5/frozen.json (delta_DM5)",
        "experiments/e8_run.py:58")


def table_b5_variant_results() -> str:
    d = csv("results/e9/l0_runs.csv")
    rows = []
    for cell in ("amr-rendezvous-N10", "drone-rendezvous-N10"):
        m0 = d[(d.cell == cell) & (d.arm == "M0")].set_index("seed").sort_index()
        for arm in ["M0", "M5", "U25", "U50", "U100", "S70", "S100", "S150", "S250", "L70", "L100", "L150", "L250", "CAP69", "CAP92", "M5A", "M5C"]:
            a = d[(d.cell == cell) & (d.arm == arm)].set_index("seed").sort_index()
            assert len(a) == 100 and (a.index == m0.index).all()
            b, c, p = mcnemar_one_sided(a.below_083.to_numpy(bool), m0.below_083.to_numpy(bool))
            pcell = "-" if arm == "M0" else fp(p)
            rows.append([PLAT_NAME[plat(cell)], an(arm), pct(a.below_083.mean()), pct(a.body_contact.mean()),
                         pct((a.P >= 0.5).mean()), pcell])
    t = md(["Size", "Arm", "Too close", "Touched", "Completed (P >= 0.5)", "p vs baseline (one-sided McNemar, unadjusted)"], rows, "llrrrr")
    return "Ten robots gathering, simulation, 100 paired seeds per arm.\n\n" + t + src(
        "table_b5_variant_results", "results/e9/l0_runs.csv (10-robot gathering, 100 paired seeds per arm)")


def table_b6_dm5() -> str:
    d = with_ratio(csv("results/e5/s2_runs.csv"))
    rows = []
    for cell in ("amr-rendezvous", "amr-crossing", "amr-swap", "amr-corridors", "drone-rendezvous", "drone-crossing", "drone-swap", "drone-corridors"):
        for arm in ("M0", "M5", "DM5"):
            g = d[(d.cell == cell) & (d.arm == arm)]
            rows.append([cn(cell), an(arm), len(g), pct(g.collided.mean(), 1), pct(g.below83.mean(), 1), pct(g.reach.mean(), 1), pct((g.P >= 0.5).mean(), 1), f"{g.P.mean():.3f}"])
    t = md(["Cell", "Arm", "Runs", "Touched", "Too close", "Reached the gathering target", "Completed (P >= 0.5)", "Mean P"], rows, "llrrrrrr")
    dr = d[(d.cell == "drone-rendezvous") & (d.arm == "M5")]
    pc = lambda cell, arm: pct(d[(d.cell == cell) & (d.arm == arm)].collided.mean(), 1)
    note = ("\n\nSimulation, ten robots, seeds 80000-81499. \"Reached the gathering target\" means that at some time before the first body contact the largest distance between two robots was at most 4 safety distances; "
            "in the passing cells it means all robots within the goal tolerance, which no run meets in these short scenarios. "
            "\"Completed\" is the final-state criterion of Section 4.4 (at least half of the initial spread or goal distance removed, counted to the first body contact). The two differ: "
            f"the age-aware drones reach the gathering target in {pct(dr.reach.mean(), 1)} of runs but only {pct((dr.P >= 0.5).mean(), 1)} complete. The numbers of Section 4.4 come from a different study (Table E3b, 100 paired seeds per cell) with the same completion criterion. In the short crossing and corridors scenarios P rarely reaches 0.5, so that column says little there. "
            f"In the passing cells the matched uniform enlargement touches more often than the age-aware margin for warehouse robots (crossing {pc('amr-crossing', 'DM5')} vs {pc('amr-crossing', 'M5')}, swap {pc('amr-swap', 'DM5')} vs {pc('amr-swap', 'M5')}, corridors {pc('amr-corridors', 'DM5')} vs {pc('amr-corridors', 'M5')}).")
    return t + note + src(
        "table_b6_dm5", "results/e5/s2_runs.csv (seeds 80000-81499)")


def table_b7_fallback_counts() -> str:
    rows = []
    for label, path, sel in (("Simulation, first simulation study (8 cells, 1000 seeds each)", "results/e6/main_runs.csv", "M5A"),
                             ("Simulation, robot-count study (all cells)", "results/e9/l0_runs.csv", "M5A"),
                             ("ROS 2, single-outage and scenario experiments (all cells)", "results/e8/l2_runs.csv", "M5A")):
        d = csv(path)
        g = d[d.arm == sel]
        inf = int(g.n_infeasible.sum())
        ls = int(g.n_layer_slack.sum())
        runs = int((g.n_layer_slack > 0).sum())
        rows.append([label, len(g), f"{inf:,}", ls, f"{(ls / inf if inf else 0):.1e}" if ls else "0", runs])
    return md(["Data (margin-first arm)", "Runs", "Solves with no feasible command", "Fell back to equal relaxation", "Share of those solves", "Runs with at least one fallback"], rows, "lrrrrr") + src(
        "table_b7_fallback_counts", "results/e6/main_runs.csv", "results/e9/l0_runs.csv", "results/e8/l2_runs.csv")


def table_b8_formation() -> str:
    j = jsn("docs/e9-frozen.json")
    p = j["pilot"][str(j["kappa"])]
    rows = [[f"{j['kappa']}", f"{j['kappa'] * 1.3:.2f} / {j['kappa'] * 0.3:.2f}",
             f"{p['amr']['crowded_end']:.2f} / {p['drone']['crowded_end']:.2f}",
             f"{p['amr']['below_083']:.2f} / {p['drone']['below_083']:.2f}", p["amr"]["n"]]]
    t = md(["Spacing kappa (x d_s)", "Target spacing, warehouse / drone (m)", "Baseline filter: share of runs crowded at the end (warehouse / drone)",
            "Baseline filter: share too close", "Runs per size"], rows, "rrrrr")
    rule = j["rule"]
    note = (f"\n\nSelection rule, fixed before any other run and applied to the baseline filter only: take the first kappa in {j['kappa_order']} for which, for both sizes, "
            f"the share of runs crowded at the end (at least N/2 pairs within 1.2 d_s) is at least {rule['crowded_min']} and the share too close is at most {rule['below_max']}. "
            f"The first candidate qualified.")
    return t + note + src("table_b8_formation", "docs/e9-frozen.json")


_CL_VARIANTS = [  # (variant in cl_runs.csv, what changes)
    ("M5", "age-aware margin as run: equal relaxation, slack weight 10^4, two age terms"),
    ("rho1", "slack weight 1 instead of 10^4 (everything else as run)"),
    ("norm", "constraints normalised to distance-rate units before the slack is added"),
    ("weighted", "the added part gets one hundredth of the slack weight of the original distance; no hard constraints"),
    ("layered", "margin-first relaxation (original distance hard, slack on the added part only)"),
    ("oneA", "one age term only: the age of the message in use"),
    ("nodbl", "second age term is only what the neighbour reported; the time since a stale message is not added again"),
    ("sym", "both age terms equal to the age of the message in use; nothing reported is used"),
    ("cap0.3", "added distance capped at 0.3 m"), ("cap0.6", "added distance capped at 0.6 m"), ("cap0.9", "added distance capped at 0.9 m"),
    ("cap1.2", "added distance capped at 1.2 m"), ("cap1.5", "added distance capped at 1.5 m"),
]


def cl_counts() -> pd.DataFrame:
    d = csv("results/e7_mechanism/redteam/cl_runs.csv")
    return d.groupby("variant", sort=False).agg(runs=("seed", "size"), contact=("collided", "sum"), mn=("min_dist", "min"), med=("min_dist", "median"),
                                                inf=("n_inf", "mean"), err=("err", "max"))


def table_b9_closed_loop() -> str:
    g = cl_counts()
    rows = []
    for v, what in _CL_VARIANTS:
        r = g.loc[v]
        assert int(r.runs) == 30
        rows.append([what, f"{int(r.contact)} of 30", f"{r.mn:.3f} / {r.med:.3f}", f"{r.inf:.0f}"])
    t = md(["Variant (warehouse gathering, ten robots, outages on, closed-loop replay)", "Runs with contact", "Closest approach, minimum / median (m)", "Solves with no feasible command, mean per run"], rows, "lrrr")
    note = ("\n\nPost hoc and seen once: 30 runs per variant (the starting conditions of the first ROS 2 batch, seeds 95000 to 95029), no test. The controller was recomputed in closed loop on the message schedule recorded in the "
            "age-aware arm of that batch: tick times and which message each robot used are the recorded ones, while positions, reports and commands are recomputed, so a changed command cannot change when a message arrives. "
            f"The first row reproduces the 20 of 30 contacts of the ROS 2 batch with a maximum command difference of {g.loc['M5'].err:.1e}. This is neither a new ROS 2 run nor the simulator's channel model. "
            "The values are the printed summary of that replay (results/e7_mechanism/redteam/go.log) and its per-run table; the ROS 2 logs behind it are lost, so the replay cannot be rerun. "
            "Contact is body contact (1.08 m). The variants were chosen after the failure had been seen; the caps are controls, not recommendations.")
    return t + note + src("table_b9_closed_loop", "results/e7_mechanism/redteam/cl_runs.csv", "results/e7_mechanism/redteam/go.log (printed summary), experiments/redteam_e7/rt_cl.py")


# ============================================================================ C: labels and tests
def _V() -> dict:
    """The numbers quoted in Table C1, all computed here."""
    if "V" in _cache:
        return _cache["V"]
    v: dict = {}
    e6 = with_ratio(csv("results/e6/main_runs.csv"))
    g = e6.groupby(["cell", "arm"])
    v["e6_col"] = g.collided.mean()
    v["e6_b83"] = g.below83.mean()
    v["e6_med"] = g.ratio.median()
    e5 = with_ratio(csv("results/e5/s2_runs.csv"))
    v["e5_col"] = e5.groupby(["cell", "arm"]).collided.mean()
    v["e5_reach"] = e5.groupby(["cell", "arm"]).reach.mean()
    v["e5_n"] = int(((e5.cell == "amr-rendezvous") & (e5.arm == "DM5")).sum())
    v["e8"] = csv("results/e8/l2_runs.csv")
    v["e7"] = csv("results/e7/l2_runs.csv")
    v["e7b_on"] = csv("results/e7b/on/l2_runs.csv")
    v["e7b_off"] = csv("results/e7b/off/l2_runs.csv")
    v["e9"] = jsn("results/e9/judgement.json")
    v["e8j"] = jsn("results/e8/judgement.json")
    v["e6j"] = jsn("results/e6/e6_analysis.json")
    _cache["V"] = v
    return v


def _e8n(v, cell, arm, D=0.0, col="collided"):
    d = v["e8"]
    g = d[(d.cell == cell) & (d.arm == arm) & (np.isclose(d.D, D))]
    return int(g[col].sum()), len(g)


def table_c1_labels() -> str:
    v = _V()
    e6c, e6b = v["e6_col"], v["e6_b83"]
    j9 = v["e9"]
    prim = {r["cell"]: r for r in j9["confirmatory"]["primary_below_083"]}
    chk = {r["cell"]: r for r in j9["replication_N10"]["primary_below_083"]}
    sec = {r["cell"]: r for r in j9["confirmatory"]["secondary_body_contact_descriptive"] + j9["replication_N10"]["secondary_body_contact_descriptive"]}
    ct = {(c["cell"], c["arm"]): c for c in j9["cell_table"]}
    pm0 = lambda cs, a: [e6b[(c, a)] for c in cs]
    amr_p = ("amr-crossing", "amr-swap", "amr-corridors")
    dr_p = ("drone-crossing", "drone-swap", "drone-corridors")
    rng = lambda xs: f"{pct(min(xs))} to {pct(max(xs))}"

    def l2(cell, arm, D=0.0, col="collided"):
        k, n = _e8n(v, cell, arm, D, col)
        return f"{k}/{n}"

    e7 = v["e7"]
    e7c = {a: int(e7[e7.arm == a].collided.sum()) for a in ("M0", "M5", "M5A", "M5C")}
    off = v["e7b_off"]
    offc = {a: int(off[off.arm == a].collided.sum()) for a in ("M0", "M5", "M5A", "M5C")}
    on = v["e7b_on"]
    P, PC = "pre-specified test", "pre-specified criterion, descriptive"
    RP, SO, PH = "replicated", "seen once", "post hoc"
    hp = {h["name"]: h for h in v["e8j"]["part_d"]["hypotheses"]}
    ag = v["e8j"]["l2_vs_l0_agreement"]
    gather = [r for r in ag["by_cell_arm"] if r["cell"] in ("amr-rendezvous", "drone-rendezvous")]
    agree_g, n_g = sum(r["agree"] for r in gather), sum(r["n"] for r in gather)
    only2, only0 = sum(r["l2_only"] for r in gather), sum(r["l0_only"] for r in gather)
    dr = v["e8"][v["e8"].cell == "drone-rendezvous"]
    neg = {a: int((dr[dr.arm == a].P < 0).sum()) for a in ("M0", "M5", "M5A", "M5C")}
    e3 = csv("results/e3/e3_cells.csv").set_index("cell")
    a20, a50 = e3.loc["n10_tc20_mN_RE_idle"], e3.loc["n10_tc50_mN_RE_idle"]
    e6j = v["e6j"]["items"]
    gA, gC = v["e6j"]["guards"]["M5A"], v["e6j"]["guards"]["M5C"]
    nl = lambda c: cn(c).replace("warehouse, ", "warehouse ").replace("drone, ", "drone ")
    cl = cl_counts()
    e5c = v["e5_col"]
    dd = v["e8"][(v["e8"].part == "D") & np.isclose(v["e8"].D, 0.8)]
    shr = lambda a: pct(dd[dd.arm == a].n_infeasible.sum() / dd[dd.arm == a].n_solves.sum(), 1)
    m8 = _e8_merged()
    gm = m8[m8.cell.str.endswith("rendezvous") & m8.arm.isin(["M5", "M5cap12"])]
    ac = agreement_counts(gm)
    dro = v["e8"][(v["e8"].part == "S") & (v["e8"].cell == "drone-rendezvous") & (v["e8"].arm == "M5")]
    n24 = int((dro.below_083.astype(bool) & (dro.P < 0)).sum())
    e9d = _e9_drone_base()
    e9d = e9d[(e9d.platform == "drone") & (e9d.cell == "drone-rendezvous-N10")]
    rA, r0 = e9d[e9d.arm == "M5A"], e9d[e9d.arm == "M0"]

    rows = [
        ["1", "ROS 2 message age: mean a little over half a control period; share of messages not the newest sent", SO,
         f"Measurement, 5 runs per cell, one machine (Table A1): control period 20 ms, mean age {a20.A_mean_ms:.2f} ms, not newest {pct(a20.frac_nonlatest, 1)}; 50 ms, {a50.A_mean_ms:.2f} ms, {pct(a50.frac_nonlatest, 1)}."],
        ["3.1", "Passing scenarios: the age-aware margin keeps robots farther apart", RP,
         f"No criterion at first; seen in the discovery study (8 cells), then 1000 runs per cell in the first simulation study (Table E4). Warehouse robots too close {rng(pm0(amr_p, 'M0'))} (baseline) vs {rng(pm0(amr_p, 'M5'))}; drones {rng(pm0(dr_p, 'M0'))} vs {rng(pm0(dr_p, 'M5'))}."],
        ["3.1", "Gathering, ten warehouse robots: touched in about two of three runs vs about three in a hundred", RP,
         f"First noticed post hoc (discovery study: {pct(v['e5_col'][('amr-rendezvous', 'M5')], 1)} vs {pct(v['e5_col'][('amr-rendezvous', 'M0')], 1)}, 1500 runs); then the first simulation study ({pct(e6c[('amr-rendezvous', 'M5')], 1)} vs {pct(e6c[('amr-rendezvous', 'M0')], 1)}, 1000 runs) and the ten-robot check of the robot-count study ({pct(chk['amr-rendezvous-N10']['m5_rate'])} vs {pct(chk['amr-rendezvous-N10']['m0_rate'])}, 100 pairs, p = {fp(chk['amr-rendezvous-N10']['p_raw'])}; the check is outside the confirmatory set)."],
        ["3.1", "Gathering, ten drones: deep intrusion into the safety distance (median closest approach 95% to 65%); body contact not more frequent", PH,
         f"The 83% threshold was fixed after the data. First simulation study: median closest approach {pct(v['e6_med'][('drone-rendezvous', 'M0')])} vs {pct(v['e6_med'][('drone-rendezvous', 'M5')])}; too close {pct(e6b[('drone-rendezvous', 'M0')], 1)} vs {pct(e6b[('drone-rendezvous', 'M5')], 1)}; touched {pct(e6c[('drone-rendezvous', 'M0')], 1)} vs {pct(e6c[('drone-rendezvous', 'M5')], 1)}. Reproduced on new seeds in the robot-count study ({pct(chk['drone-rendezvous-N10']['m0_rate'])} vs {pct(chk['drone-rendezvous-N10']['m5_rate'])}), which also uses the 83% threshold."],
        ["3.1", "Twenty robots and tight formation: the failure appears; five robots: no detectable difference", P,
         "Robot-count study, 100 paired seeds per cell, exact one-sided McNemar, Holm over six cells (Tables C2c, E1). Too close, baseline to age-aware: " + "; ".join(
             f"{nl(c)}: {pct(prim[c]['m0_rate'])} to {pct(prim[c]['m5_rate'])}"
             for c in ("amr-rendezvous-N20", "drone-rendezvous-N20", "amr-lattice-N10", "drone-lattice-N10", "amr-rendezvous-N5", "drone-rendezvous-N5")) + "."],
        ["3.1", "Drones: counted by body contact, a clear effect only with twenty robots", PC,
         "Same tests repeated with body contact as the threshold (descriptive, Holm within its own six cells). Baseline to age-aware: " + "; ".join(
             f"{nl(c)}: {pct(sec[c]['m0_rate'])} to {pct(sec[c]['m5_rate'])}" for c in
             ("drone-rendezvous-N5", "drone-rendezvous-N10", "drone-rendezvous-N20", "drone-lattice-N10")) + " (the ten-robot cell is the check; Table E1)."],
        ["3.1", "Uniform enlargement matched to the age-aware margin's progress loss: about 1% touched, six in ten never reach the gathering point", SO,
         f"Discovery study, {v['e5_n']} runs: touched {pct(v['e5_col'][('amr-rendezvous', 'DM5')], 1)}, reached the target {pct(v['e5_reach'][('amr-rendezvous', 'DM5')], 1)} (age-aware margin: {pct(v['e5_reach'][('amr-rendezvous', 'M5')], 1)}). Warehouse gathering only, simulation only (Table B7)."],
        ["3.1", "Passing scenarios: the matched uniform enlargement is worse than the age-aware margin for warehouse robots (5% to 14% touched vs 0% to 3%)", SO,
         f"Discovery study, 1500 runs per cell: touched {pct(e5c[('amr-crossing', 'DM5')], 1)} / {pct(e5c[('amr-swap', 'DM5')], 1)} / {pct(e5c[('amr-corridors', 'DM5')], 1)} (crossing / swap / corridors) vs {pct(e5c[('amr-crossing', 'M5')], 1)} / {pct(e5c[('amr-swap', 'M5')], 1)} / {pct(e5c[('amr-corridors', 'M5')], 1)} for the age-aware margin and {pct(e5c[('amr-crossing', 'M0')], 1)} / {pct(e5c[('amr-swap', 'M0')], 1)} / {pct(e5c[('amr-corridors', 'M0')], 1)} for the baseline (Table B7)."],
        ["3.1", "Fixed enlargements of a quarter and a half of the safety distance do not reproduce the failure (agreement on new seeds)", PC,
         "Robot-count study, ten robots gathering, 100 paired seeds: too close 3% and 2% (warehouse), 12% and 7% (drone) against 6% and 15% for the baseline (Table B6). The prediction (no detectable difference from the baseline) was written beforehand; these are different arms from the matched enlargement of the discovery study, reported descriptively."],
        ["3.1", "The registered comparison of the age-aware margin with matched uniform enlargement could not be decided", P + " (no conclusion)",
         "Discovery study, registered item 6: matching of the two margins failed for drones, so the comparison was judged undecidable (Table C2d)."],
        ["3.2", "ROS 2 gathering, warehouse robots: touched in 20 of 30 vs 0 of 30; a repeat on the same seeds gave the same count", PC,
         f"First ROS 2 batch (outages on): age-aware {e7c['M5']}/30, baseline {e7c['M0']}/30, margin-first {e7c['M5A']}/30, stop {e7c['M5C']}/30; repeat of the age-aware arm {int(on.collided.sum())}/30 on the same seeds (Table E6). Criteria written before the data; no test."],
        ["3.2", "ROS 2 gathering, drones: 29 of 30 too close vs 3 of 30", SO,
         f"ROS 2 scenario check: too close, age-aware {l2('drone-rendezvous', 'M5', 0, 'below_083')} vs baseline {l2('drone-rendezvous', 'M0', 0, 'below_083')}; touched {l2('drone-rendezvous', 'M5')} vs {l2('drone-rendezvous', 'M0')}. The 83% threshold was set after the data. In {n24} of the {l2('drone-rendezvous', 'M5', 0, 'below_083').split('/')[0]} too-close runs the team also ended more spread out than it began (P < 0), against 5 of 30 in simulation; we do not count this as an independent reproduction."],
        ["3.2", "ROS 2 passing: swap 11 to 1, crossing 4 to 0 (below the pre-set gap of five)", PC,
         f"ROS 2 scenario check: swap, baseline {l2('amr-swap', 'M0')} vs age-aware {l2('amr-swap', 'M5')}; crossing {l2('amr-crossing', 'M0')} vs {l2('amr-crossing', 'M5')}. The criterion (gap of at least five) held for swap and failed for crossing."],
        ["3.2", "Outages off: no contact in 30 runs for any of the four methods; outages on: the baseline also 0 of 30", PC,
         f"Outages-off control: baseline {offc['M0']}, age-aware {offc['M5']}, margin-first {offc['M5A']}, stop {offc['M5C']} of 30 each; first ROS 2 batch baseline {e7c['M0']}/30 (Table E6). Criteria written before the data. 0 of 30 excludes only true rates above {pct(wilson(0, 30)[1], 1)} (Wilson upper bound)."],
        ["4.1", "The margin around a silent robot swells, and equal relaxation pushes robots into their other neighbours (warehouse robots only; routine infeasibility in this crowd, about one solve in ten without outages)", PH,
         f"Tick-by-tick replay of 270 warehouse-size ROS 2 runs; recomputed commands matched the logged ones (maximum difference 1.8e-14). No log-level account for drones. The logs are lost; only summary tables remain. Statistics that could not distinguish the cases were not used. Infeasible solves with outages off: age-aware 10.9%, baseline 0 (Table F1). Single outage of 0.8 s, share of solves with no feasible command: uncapped {shr('M5')}, cap 0.9 m {shr('M5cap09')}, margin-first {shr('M5A')}, with contact in 23, 0, 0 of 30 runs (Table F2)."],
        ["4.2", "Outage length 0.5 to 0.8 s raises contacts from 4 to 23 of 30", P,
         f"Single-outage experiment, test 4: {hp['H4']['table']['a_only'] + hp['H4']['table']['both']}/30 vs {hp['H4']['table']['b_only'] + hp['H4']['table']['both']}/30, b/c = {hp['H4']['b']}/{hp['H4']['c']}, Holm-adjusted p = {fp(hp['H4']['p_holm'])} (Table C2b)."],
        ["4.2", "Capping the added distance at 0.9 m: no contact at 0.8 s", P,
         f"Single-outage experiment, test 2: uncapped {l2('amr-rendezvous', 'M5', 0.8)} vs capped {l2('amr-rendezvous', 'M5cap09', 0.8)}, b/c = {hp['H2']['b']}/{hp['H2']['c']}, Holm-adjusted p = {fp(hp['H2']['p_holm'])}."],
        ["4.2", "Cap loosened to 1.2 m: 18 of 30", PC,
         f"Descriptive check written beforehand: cap 0.9 m ({l2('amr-rendezvous', 'M5cap09', 0.8)}) <= cap 1.2 m ({l2('amr-rendezvous', 'M5cap12', 0.8)}) <= uncapped ({l2('amr-rendezvous', 'M5', 0.8)}). The cap values were chosen after seeing simulations and a replay of the first ROS 2 batch (cap 0.9 m: {int(cl.loc['cap0.9'].contact)} of 30 with contact; Table B9); they are controls, not recommendations."],
        ["4.2", "Closed-loop replay on the recorded ROS 2 schedule: slack weight 1 or normalised units still collide (24 and 16 of 30), weighting the added part by one hundredth does not (0 of 30), one age term still collides (11 of 30)", PH,
         f"Table B9, 30 runs per variant: as run {int(cl.loc['M5'].contact)}, slack weight 1 {int(cl.loc['rho1'].contact)}, normalised {int(cl.loc['norm'].contact)}, weighted {int(cl.loc['weighted'].contact)}, margin-first {int(cl.loc['layered'].contact)}, one age term {int(cl.loc['oneA'].contact)}, second term without elapsed time {int(cl.loc['nodbl'].contact)}, message age twice {int(cl.loc['sym'].contact)}; caps 0.3 to 1.5 m: " + ", ".join(str(int(cl.loc[f'cap{c}'].contact)) for c in ("0.3", "0.6", "0.9", "1.2", "1.5")) + ". Seen once; the ROS 2 logs behind the replay are lost, so it cannot be rerun."],
        ["4.2", "Enlarging one robot's circle after the group has bunched is enough; the same circle from the start is not", PC,
         "Robot-count study, single-robot controls, 100 paired seeds per level, ten robots, one moment, one robot (Table B6). The robot with the circle from the start had no neighbours at t = 8 s (median 0, against 3), so the two arms also differ in that."],
        ["4.3", "Warehouse gathering: both remedies take contact from about two in three runs to none in 1000", P,
         f"First simulation study, tests 1a and 1b: age-aware {pct(e6c[('amr-rendezvous', 'M5')], 1)}, margin-first {pct(e6c[('amr-rendezvous', 'M5A')], 1)}, stop {pct(e6c[('amr-rendezvous', 'M5C')], 1)} (Table C2a)."],
        ["4.3", "ROS 2: neither remedy produced contact", PC,
         f"First ROS 2 batch (margin-first {e7c['M5A']}/30, stop {e7c['M5C']}/30) and the single-outage experiment (margin-first {l2('amr-rendezvous', 'M5A', 0.5)}, {l2('amr-rendezvous', 'M5A', 0.6)}, {l2('amr-rendezvous', 'M5A', 0.8)} at D = 0.5, 0.6, 0.8 s; descriptive check c). Two experiments with different outage models, each with a set of 30 runs; 0 of 30 excludes only rates above 11.4%."],
        ["4.3", "Drone gathering: the remedies take too-close from almost every run to about 1% or fewer", PH,
         f"First simulation study: too close, age-aware {pct(e6b[('drone-rendezvous', 'M5')], 1)}, margin-first {pct(e6b[('drone-rendezvous', 'M5A')], 1)}, stop {pct(e6b[('drone-rendezvous', 'M5C')], 1)}; ROS 2: {l2('drone-rendezvous', 'M5', 0, 'below_083')}, {l2('drone-rendezvous', 'M5A', 0, 'below_083')}, {l2('drone-rendezvous', 'M5C', 0, 'below_083')}. Rests on the 83% threshold; counted by body contact the change is a few points (Table E4)."],
        ["4.3", "Twenty robots and tight formation: the remedies bring too-close back to the baseline level", PC,
         "Every cell that appears or is reproduced has both remedies within baseline + 0.05 (Table E3); descriptive by the plan; 100 paired seeds per cell."],
        ["4.3", "Passing scenarios no worse under either remedy (tolerance one point, six settings pooled)", P,
         f"First simulation study, tests 2a and 2b: difference {100 * e6j['H2a']['theta']:.2f} and {100 * e6j['H2b']['theta']:.2f} points, upper bounds {100 * e6j['H2a']['upper95']:.2f} and {100 * e6j['H2b']['upper95']:.2f}; contact counted by body contact (Table C2a)."],
        ["4.4", "Margin-first relaxation fails the progress threshold; stopping passes", PC,
         f"First simulation study, progress guard (outside the six-item set): lower bound {100 * gA['lower95']:.2f} points for margin-first (fail; threshold -5) and {100 * gC['lower95']:.2f} for stop (pass)."],
        ["4.4", "Drone progress under margin-first relaxation: completed in 44 to 69% of runs (10 and 20 robots, formation)", RP,
         f"Progress guard, drone gathering: {100 * gA['per_cell']['drone-rendezvous']['theta']:.1f} points relative to the baseline; robot-count study, share completed: {pct(ct[('drone-rendezvous-N10', 'M5A')]['progress_share'])}, {pct(ct[('drone-rendezvous-N20', 'M5A')]['progress_share'])}, {pct(ct[('drone-lattice-N10', 'M5A')]['progress_share'])} (Table E3). Independent seed sets."],
        ["4.4", "Ten drones under margin-first relaxation reach the gathering point (95%, baseline 94%) but keep moving instead of settling (nearly still 7% of the time, baseline 89%)", PH,
         f"Robot-count study, ten drones gathering, 100 runs per arm: reach {pct(rA.reach.mean())} vs {pct(r0.reach.mean())}; ended beyond 4 safety distances {pct((rA.max_dist_end_over_dsafe > 4).mean())} vs {pct((r0.max_dist_end_over_dsafe > 4).mean())}; nearly still {pct(rA.stall_frac.mean())} vs {pct(r0.stall_frac.mean())} (Table E3b). Progress is counted to the first body contact; leaving out runs with contact gives {pct((rA[~rA.body_contact.astype(bool)].P >= 0.5).mean())} completed against {pct((rA.P >= 0.5).mean())}. For twenty drones and the formation the reach measure is 0 for every arm."],
        ["4.4", "ROS 2 drones end more spread out than they began: 22 to 25 of 30 runs vs 5 to 8 of 30 in simulation; with stopping, none", SO,
         f"ROS 2 scenario check, runs with P < 0: age-aware {neg['M5']}, margin-first {neg['M5A']}, stop {neg['M5C']}, baseline {neg['M0']} of 30 (Table E8). Cause not found; the raw logs are lost."],
        ["4.4", f"Simulation and ROS 2, gathering rows ({ac['n']} pairs): {ac['neither']} with no contact on either side; of the {ac['both'] + ac['only2'] + ac['only0']} with contact on at least one side, both touched in {ac['both']}, only ROS 2 in {ac['only2']}, only simulation in {ac['only0']}", SO,
         f"Gathering rows of the single-outage and scenario experiments, runs paired on part, cell, arm, seed, D, cap and fallback (Table E9). One known start-up difference, effect unmeasured and not rerun (Appendix A)."],
        ["7", "A cap of 0.9 m removes the collisions, a cap a third higher only reduces them", P + " (0.9 m) / " + PC + " (1.2 m)", "As the three rows for Sec. 4.2 above."],
    ]
    t = md(["Sec.", "Result in the text", "Label", "Basis"], rows, "llll")
    return t + src("table_c1_labels", "results/e3/e3_cells.csv", "results/e5/s2_runs.csv", "results/e6/main_runs.csv", "results/e6/e6_analysis.json",
                   "results/e7/l2_runs.csv", "results/e7b/{on,off}/l2_runs.csv", "results/e8/l2_runs.csv", "results/e8/judgement.json",
                   "results/e9/judgement.json")


def table_c2a_set1() -> str:
    j = _V()["e6j"]["items"]
    rows = []
    what = {"H1a": ("1a", "margin-first relaxation vs age-aware margin, gathering (2 cells)"), "H1b": ("1b", "stop vs age-aware margin, gathering (2 cells)"),
            "H2a": ("2a", "margin-first relaxation not worse than age-aware margin, passing (6 cells, tolerance +1 point)"),
            "H2b": ("2b", "stop not worse than age-aware margin, passing (6 cells, tolerance +1 point)"),
            "H3a": ("3a", "margin-first relaxation vs baseline, all 8 cells"), "H3b": ("3b", "stop vs baseline, all 8 cells")}
    for k in ("H1a", "H1b", "H2a", "H2b", "H3a", "H3b"):
        it = j[k]
        lab, txt = what[k]
        res = "non-inferiority shown" if k.startswith("H2") else "no-difference hypothesis rejected"
        rows.append([lab, txt, f"{100 * it['theta']:.2f}", f"{100 * it['se']:.2f}", f"{100 * it['upper95']:.2f}", fp(it["p_raw"]), fp(it["holm_threshold"]),
                     res + (" (progress guard failed)" if k == "H3a" else "")])
    g = _V()["e6j"]["guards"]
    v = _V()["e6j"]
    t = md(["Test", "Comparison (contact = body contact; 1000 runs per arm and cell)", "Difference in contact rate (points)", "Bootstrap SE", "One-sided 95% upper bound", "Raw p", "Holm threshold", "Outcome"], rows, "llrrrrrl")
    t += (f"\n\nStudentised bootstrap with B = {v['B']:,} resamples (fixed seed); \"<1e-5\" means no resample was more extreme. Holm step-down over the six tests, alpha = 0.05; the threshold in the table is the one each test faced in ascending order of p. "
          f"Progress guard (outside the family; seeds on which neither arm touched, eight cells equally weighted, one-sided 95% lower bound, required to stay above -5 points): "
          f"margin-first relaxation {100 * g['M5A']['theta']:.2f} (bound {100 * g['M5A']['lower95']:.2f}, fail); stop {100 * g['M5C']['theta']:.2f} (bound {100 * g['M5C']['lower95']:.2f}, pass).")
    return t + src("table_c2a_set1", "results/e6/e6_analysis.json")


def table_c2b_set2() -> str:
    hs = _V()["e8j"]["part_d"]["hypotheses"]
    what = {"H1": ("1", "age-aware margin vs baseline at D = 0.8 s"), "H2": ("2", "age-aware margin vs margin capped at 0.9 m, D = 0.8 s"),
            "H3": ("3", "age-aware margin vs margin-first relaxation, D = 0.8 s"), "H4": ("4", "age-aware margin at D = 0.8 s vs D = 0.5 s")}
    rows = []
    for h in hs:
        t = h["table"]
        lab, txt = what[h["name"]]
        rows.append([lab, txt, f"{t['a_only'] + t['both']} / {t['b_only'] + t['both']}", f"{h['b']} / {h['c']}", fp(h["p_raw"]), fp(h["p_holm"]), "rejected" if h["pass"] else "not rejected"])
    t = md(["Test", "Comparison (30 runs on the same seeds)", "Runs with contact (first / second)", "b / c", "Raw p (exact one-sided McNemar)", "Holm-adjusted p", "Outcome"], rows, "llrrrrl")
    rules = _V()["e8j"]["part_d"]
    yn = lambda x: "yes" if x else "no"
    note = ("\n\nb = seeds with contact only under the first condition, c = only under the second. Tests 1 to 3 rest on the same 23 contact seeds against three arms with no contact, so they are one contrast, not three pieces of evidence. "
            f"Descriptive checks written beforehand: (a) contacts do not decrease with D ({', '.join(str(x) for x in rules['check_a']['m5_collisions_by_D'])} at D = 0.5, 0.6, 0.8 s) and the median closest approach does not increase: {yn(rules['check_a']['holds'])}; "
            f"(b) at D = 0.8 s, cap 0.9 <= cap 1.2 <= uncapped ({rules['check_b']['D08_cap09']} <= {rules['check_b']['D08_cap12']} <= {rules['check_b']['D08_M5']}): {yn(rules['check_b']['holds'])}; "
            f"(c) baseline and margin-first at most 3 of 30 at every D: {yn(rules['check_c']['holds'])}.")
    return t + note + src("table_c2b_set2", "results/e8/judgement.json")


def table_c2c_set3() -> str:
    j = _V()["e9"]
    rows = []
    for r in j["confirmatory"]["primary_below_083"]:
        rows.append([cn(r["cell"]), pct(r["m0_rate"]), pct(r["m5_rate"]), f"{r['delta']:+.2f}", f"{r['b']} / {r['c']}", fp(r["p_raw"]), fp(r["p_holm"]), r["label"]])
    for r in j["replication_N10"]["primary_below_083"]:
        rows.append([cn(r["cell"]) + " (check, outside the set)", pct(r["m0_rate"]), pct(r["m5_rate"]), f"{r['delta']:+.2f}", f"{r['b']} / {r['c']}", fp(r["p_raw"]), "-", r["label"]])
    t = md(["Cell (100 paired seeds)", "Baseline too close", "Age-aware too close", "Difference", "b / c", "Raw p", "Holm-adjusted p (6 tests)", "Label"], rows, "lrrrrrrl")
    allr = j["confirmatory"]["primary_below_083"] + j["replication_N10"]["primary_below_083"]
    ninf = sum(1 for r in allr if r["informative"])
    note = ("\n\nb = seeds on which only the age-aware margin was too close, c = only the baseline. Label rule fixed in advance: `appears` = Holm-rejected and difference at least 0.30; `weaker` = rejected but below 0.30; `absent` = not rejected; "
            "`reproduced` = ten-robot check with unadjusted one-sided p at most 0.05 and difference at least 0.30. A cell is informative if the baseline was crowded at the end in at least 80% of its runs and too close in at most 50%; "
            f"{ninf} of {len(allr)} cells passed this guard.")
    return t + note + src("table_c2c_set3", "results/e9/judgement.json")


def table_c2d_e5() -> str:
    txt = (DOCS / "e5-results.md").read_text()
    verdicts = []
    for line in txt.splitlines():
        m = re.match(r"\| ([1-8]) \| (.+?) \| (.+?) \| (.+?) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| (.+?) \|$", line)
        if m:
            verdicts.append((m.group(1), m.group(3), m.group(4), m.group(8)))
    assert len(verdicts) == 8
    npass = sum(1 for x in verdicts if x[3].startswith("通過"))
    nund = sum(1 for x in verdicts if x[3].startswith("無法判定"))
    nfail = sum(1 for x in verdicts if x[3].startswith("不通過"))
    six = [x for x in verdicts if x[0] == "6"][0]
    stat = re.search(r"([+-][\d.]+)", six[1]).group(1)
    bound = re.search(r"([+-][\d.]+)", six[2]).group(1)
    mm = re.search(r"E_DM5 − E_M5 下界 (−[\d.]+)", txt).group(1).replace("−", "-")
    cal = re.search(r"\u0394 \u641c\u5c0b (\d+) \u6b21\uff0c\u6700\u7d42\u5dee (\u2212[\d.]+)\uff0c\u0394 = ([\d.]+)", txt)
    n_search, fin_diff, dm5_m = cal.group(1), cal.group(2).replace("\u2212", "-"), cal.group(3)
    e5 = csv("results/e5/s2_runs.csv")
    eM5 = e5[(e5.cell == "drone-rendezvous") & (e5.arm == "M5")].E.mean()
    eDM = e5[(e5.cell == "drone-rendezvous") & (e5.arm == "DM5")].E.mean()
    rows = [["6", "age-aware margin vs matched uniform enlargement: difference in contact rate, 8 cells", stat, bound, f"{mm} (tolerance -0.02)", "undecided: matching check failed"]]
    t = md(["Registered item", "Comparison", "Difference", "One-sided 95% upper bound", "Post-hoc matching check, lower bound", "Outcome"], rows, "llrrrl")
    note = (f"\n\nThe discovery study, in which the failure was first seen, carried a registered family of eight comparisons (Holm step-down, alpha = 0.05): {npass} passed, {nund} was undecidable (item 6 above) and {nfail} did not pass. "
            "It is not counted among the three confirmatory sets of the paper, because the remedies were chosen after it. Only item 6 is mentioned in the text. "
            f"Item 6 was undecidable because the matching check (is the uniform enlargement as conservative as the age-aware margin?) failed for drone gathering, where the calibration of the uniform enlargement itself failed ({n_search} search steps, final difference {fin_diff}, enlargement {float(dm5_m):.3f} m). "
            f"In that cell the mean progress loss relative to an ideal channel is {eM5:.3f} for the age-aware margin and {eDM:.3f} for the uniform enlargement (Table B7 for the other outcomes).")
    return t + note + src("table_c2d_e5", "E5 summary note (Holm table; counts and item 6 parsed; not distributed)", "results/e5/s2_runs.csv")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def plan_commit(spec: str) -> str:
    """'tag:<name>' -> commit the tag points to; 'file:<path>' -> first commit that added the file. Returns 'hash (date)'."""
    kind, _, v = spec.partition(":")
    h = _git("rev-parse", "--short=7", v + "^{commit}") if kind == "tag" else _git("log", "--diff-filter=A", "--format=%h", "--", v).splitlines()[-1]
    return f"{h} ({_git('log', '-1', '--format=%ad', '--date=short', h)})"


_PLAN_COMMITS = {  # study -> (what the commit holds, spec)
    "Discovery study (gathering and passing part)": ("analysis parameters of the registered family, tag e5-analysis-frozen", "tag:e5-analysis-frozen"),
    "First simulation study": ("registration and harness, tag e6-frozen", "tag:e6-frozen"),
    "First ROS 2 batch (outages on)": ("plan file docs/e7-plan.md, first commit", "file:docs/e7-plan.md"),
    "Outages-off control and repeat (ROS 2)": ("plan file docs/e7b-plan.md, first commit", "file:docs/e7b-plan.md"),
    "Single-outage and scenario experiments (ROS 2, with a simulation twin on the same seeds)": ("plan file docs/e8-plan.md, first commit", "file:docs/e8-plan.md"),
    "Robot-count and formation study (simulation)": ("plan, tag e9-frozen (docs/e9-plan.md)", "tag:e9-frozen"),
}


def table_c3_datasets() -> str:
    def rng(df):
        return f"{int(df.seed.min())} to {int(df.seed.max())}"

    def pc(study):
        what, spec = _PLAN_COMMITS[study]
        return f"{plan_commit(spec)}: {what}"

    # the robot-count study records the hash of its plan file in every row; it must be the hash of the file at the tag
    e9 = csv("results/e9/l0_runs.csv")
    plan_sha = hashlib.sha256(subprocess.run(["git", "show", "e9-frozen:docs/e9-plan.md"], cwd=ROOT, capture_output=True, check=True).stdout).hexdigest()
    assert set(e9.plan_sha.unique()) == {plan_sha}, "plan_sha in the result rows does not match docs/e9-plan.md at tag e9-frozen"
    rows = [
        ["Age measurement", "ROS 2, 13 cells x 5 runs", "phase seeds 1 to 5", "descriptive", "-", "Appendix A"],
        ["Discovery study (gathering and passing part)", f"{len(csv('results/e5/s2_runs.csv')):,} runs (8 cells x 7 arms x 1500 seeds)", rng(csv("results/e5/s2_runs.csv")), "carried a registered family of 8 (Table C2d)", pc("Discovery study (gathering and passing part)"), "Sec. 3.1"],
        ["First simulation study", f"{len(csv('results/e6/main_runs.csv')):,} runs (8 cells x 7 arms x 1000 seeds)", rng(csv("results/e6/main_runs.csv")), "confirmatory set 1 (Table C2a)", pc("First simulation study"), "Sec. 3.1, 4.3, 4.4"],
        ["First ROS 2 batch (outages on)", f"{len(csv('results/e7/l2_runs.csv'))} runs (4 arms x 30)", rng(csv("results/e7/l2_runs.csv")), "criteria before data; descriptive", pc("First ROS 2 batch (outages on)"), "Sec. 3.2, 4.3"],
        ["Outages-off control and repeat (ROS 2)", f"{len(csv('results/e7b/off/l2_runs.csv'))} + {len(csv('results/e7b/on/l2_runs.csv'))} runs", rng(csv("results/e7b/off/l2_runs.csv")), "criteria before data; descriptive", pc("Outages-off control and repeat (ROS 2)"), "Sec. 3.2"],
        ["Single-outage and scenario experiments (ROS 2, with a simulation twin on the same seeds)", f"{len(csv('results/e8/l2_runs.csv'))} runs in each setting (27 cells x 30)", rng(csv("results/e8/l2_runs.csv")), "confirmatory set 2 (Table C2b) for the single-outage part", pc("Single-outage and scenario experiments (ROS 2, with a simulation twin on the same seeds)"), "Sec. 3.2, 4.2, 4.3, 4.4"],
        ["Robot-count and formation study (simulation)", f"{len(csv('results/e9/l0_runs.csv')):,} runs (100 seeds x 58 arm-cell combinations)", rng(csv("results/e9/l0_runs.csv")), "confirmatory set 3 (Table C2c)", pc("Robot-count and formation study (simulation)"), "Sec. 3.1, 4.2, 4.3, 4.4"],
    ]
    t = md(["Study", "Runs", "Seeds", "Standing", "Written plan (commit in the project's version history)", "Used in"], rows, "llllll")
    note = ("\n\nFor each confirmatory set the decision rules, thresholds, arms and seed ranges were written before the data of that set existed, and the seeds had not been used before. "
            "The commits are those of the plan documents in the project's version history; they let a reader check the plan files if the history is released, and they are not an independent time stamp. "
            "Every result row of the robot-count study records the hash of its plan file, and it equals the hash of docs/e9-plan.md at the tag e9-frozen (checked when this table is generated); the spacing of the tight formation was fixed afterwards in a pilot on the baseline alone (Table B8). "
            "Different studies use disjoint seed ranges, with two deliberate exceptions: the outages-off control reuses the seeds of the first ROS 2 batch, and each ROS 2 experiment is paired seed for seed with its simulation twin. "
            "The first simulation study and the single-outage experiment were designed after the failure had been seen in the discovery study; the robot-count study after both. "
            "The discovery study also contained a part on nominal message ages (13 cells, no outages) and a sensitivity part, neither used here.")
    return t + note + src("table_c3_datasets", "results/e5/s2_runs.csv", "results/e6/main_runs.csv", "results/e7/l2_runs.csv", "results/e7b/*/l2_runs.csv",
                          "results/e8/l2_runs.csv", "results/e9/l0_runs.csv", "git tags e5-analysis-frozen, e6-frozen, e9-frozen; git log --diff-filter=A for docs/e7-plan.md, e7b-plan.md, e8-plan.md")


# ============================================================================ D: search scope
_D_OUTCOME = {
    "1": "Ballotta (prediction, not a margin) only",
    "2": "no paper combining age or delay, infeasibility and a fallback",
    "3": "Lee; Autenrieb",
    "4": "Mannucci; Mayya; Agarwal; no outage experiment on hardware with control barrier functions",
    "5": "ROS 2 papers without delay measurements; middleware comparisons",
    "6": "no direct hit; soft-minimum papers (a different concept)",
    "7": "centralised formulations",
    "8": "Srinivasan and Coogan; Xie; a trust-based method (abstract only)",
    "9": "single-robot robust methods with growing bounds; no multi-robot stale-data work",
    "10": "Capelli; Ballotta; a hardware-prototyping framework (not a safety study)",
    "11": "only a re-hosted description with no authors or identifier; not used",
    "12": "Book and Bradley (closest paper); Mayya and Egerstedt",
    "13": "Ballotta; Book and Bradley",
    "14": "Sah; Autenrieb; Zhong; no comparison of stopping against slack",
    "15": "Mayya and Egerstedt (long version)",
    "16": "Molnar et al., input delay (abstract level)",
    "17": "bibliographic check of Usevitch and Panagou",
    "18": "Lee; a relaxation-adaptive method (search summary only, not read)",
    "19": "Mannucci; Pan et al. (search summary only, not read)",
    "20": "no multi-robot delay follow-up of Lee et al.",
    "a": "Ballotta; Capelli", "b": "Book and Bradley; Ballotta; one unrelated paper",
    "c": "Maithani; Xie; Zhang; McQuinn; Lee; Srinivasan and Coogan",
    "d": "Ballotta", "e": "Book and Bradley",
    "f": "a centralised simulator and a sampling-based toolkit; neither measures communication degradation",
}


def table_d1_search() -> str:
    txt = (DOCS / "paper-lit.md").read_text()
    sec21 = txt[txt.index("### 2.1"):txt.index("### 2.2")]
    sec22 = txt[txt.index("### 2.2"):txt.index("### 2.3")]
    rows = []
    for line in sec21.splitlines():
        m = re.match(r"\| (\d+) \| (.+?) \| .+? \| .+? \| .+? \|$", line)
        if m:
            rows.append(["web " + m.group(1), m.group(2), _D_OUTCOME[m.group(1)]])
    for line in sec22.splitlines():
        m = re.match(r"\| ([a-f]) \| (abs:.+?) \| (\d+) \| .+? \|$", line)
        if m:
            k = int(m.group(3))
            rows.append(["arXiv " + m.group(1), m.group(2).replace("|", "/"), f"{k} hit{'s' if k != 1 else ''}: {_D_OUTCOME[m.group(1)]}"])
    assert len(rows) == 26, len(rows)
    return md(["Search", "Query (abbreviated)", "What it returned"], rows, "lll") + src("table_d1_search", "literature search log, sections 2.1 and 2.2 (query text parsed; outcomes summarised by hand in _D_OUTCOME; not distributed)")


# ============================================================================ E: all cells
def table_e1_confirm() -> str:
    j = _V()["e9"]
    sec = {r["cell"]: r for r in j["confirmatory"]["secondary_body_contact_descriptive"] + j["replication_N10"]["secondary_body_contact_descriptive"]}
    allr = j["confirmatory"]["primary_below_083"] + j["replication_N10"]["primary_below_083"]
    by = {r["cell"]: r for r in allr}
    order = ["amr-rendezvous-N5", "amr-rendezvous-N10", "amr-rendezvous-N20", "amr-lattice-N10", "drone-rendezvous-N5", "drone-rendezvous-N10", "drone-rendezvous-N20", "drone-lattice-N10"]
    rows = []
    nice = lambda s: s.replace("_", " ")
    for c in order:
        r, s = by[c], sec[c]
        lo, hi = r["delta_interval95_paired_wald"]
        chk = " (check)" if c.endswith("rendezvous-N10") else ""
        rows.append([cn(c) + chk, pct(r["m0_rate"]), pct(r["m5_rate"]), f"{r['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]", f"{r['b']} / {r['c']}", fp(r.get("p_holm", r["p_raw"])), nice(r["label"]),
                     pct(s["m0_rate"]), pct(s["m5_rate"]), f"{s['delta']:+.2f}", nice(s["label"])])
    t = md(["Cell (100 paired seeds)", "Too close: baseline", "age-aware", "Difference [95% CI]", "b / c", "p (Holm for family cells, raw for checks)", "Label",
            "Touched: baseline", "age-aware", "Difference", "Label"], rows, "lrrrrrlrrrl")
    note = ("\n\nBaseline rates rise with robot count: warehouse " + ", ".join(pct(by[f"amr-rendezvous-N{n}"]["m0_rate"]) for n in (5, 10, 20)) +
            "; drone " + ", ".join(pct(by[f"drone-rendezvous-N{n}"]["m0_rate"]) for n in (5, 10, 20)) +
            " (5, 10, 20 robots). The number of robots changes both the share of time in which some robot is in an outage (1 - 0.98^N: 10%, 18%, 33%) and the crowding, so the two cannot be separated. "
            "For warehouse robots the two thresholds nearly coincide (0.83 of the safety distance is 1.079 m, the body contact distance is 1.08 m; the shares differ by at most two points, and by 0.2 points in the 1000-run simulations of Table E4). "
            "The second set of columns repeats the tests with body contact as the threshold (descriptive; Holm within its own set). "
            "The ten-robot rows are checks outside the six-test set. For every `absent` cell the detection floor in Table E2 applies: with 100 pairs a power of 0.8 needs a paired difference of about 0.14 (Table E2 gives 0.78 at 0.13).")
    return t + note + src("table_e1_confirm", "results/e9/judgement.json")


def power_table(n: int = 100, alpha: float = 0.05 / 6) -> str:
    from scipy.stats import multinomial

    rows = []
    for pa in (0.05, 0.10, 0.15, 0.20, 0.30):
        pb = 0.02
        pw = 0.0
        for b in range(n + 1):
            for c in range(n - b + 1):
                if b + c == 0:
                    continue
                if binom.sf(b - 1, b + c, 0.5) <= alpha:
                    pw += multinomial.pmf([b, c, n - b - c], n, [pa, pb, 1 - pa - pb])
        rows.append([f"{pa:.2f}", f"{pb:.2f}", f"{pa - pb:.2f}", f"{pw:.2f}"])
    return md(["Share of seeds on which only the age-aware margin is too close", "Share on which only the baseline is too close", "Difference", "Power at the strictest Holm threshold (0.05 / 6)"], rows, "rrrr")


def table_e2_power() -> str:
    return power_table() + "\n\nExact multinomial power of the one-sided McNemar test with 100 pairs; the shares of discordant pairs are assumed, not data. The planning figures written before the study used 0.05/8 and are slightly lower." + src(
        "table_e2_power", "(no data; exact computation, scipy.stats)")


def _e9_drone_base() -> pd.DataFrame:
    d = csv("results/e9/l0_runs.csv")
    return d[(d.arm_kind == "base")].copy()


def table_e3_cells() -> str:
    j = _V()["e9"]
    ct = {(c["cell"], c["arm"]): c for c in j["cell_table"]}
    d = _e9_drone_base()
    rows = []
    for cell in ["amr-rendezvous-N5", "amr-rendezvous-N10", "amr-rendezvous-N20", "amr-lattice-N10", "drone-rendezvous-N5", "drone-rendezvous-N10", "drone-rendezvous-N20", "drone-lattice-N10"]:
        row = [cn(cell)]
        for arm in ("M0", "M5", "M5A", "M5C"):
            c = ct[(cell, arm)]
            g = d[(d.cell == cell) & (d.arm == arm)]
            nc = g[~g.body_contact.astype(bool)]
            wc = f"{pct((nc.P >= 0.5).mean())}" if len(nc) else "n/a"
            row.append(f"{pct(c['below_083'])} / {pct(c['body_contact'])} / {pct(c['progress_share'])} / {wc}")
        rows.append(row)
    t = md(["Cell", "Baseline", "Age-aware", "Margin-first", "Stop"], rows, "lllll")
    return ("Each entry: share too close / share touched / share completed (P >= 0.5) / share completed among the runs without body contact (their number is in Table E3b); 100 runs per entry.\n\n" + t + src("table_e3_cells", "results/e9/judgement.json (cell_table)", "results/e9/l0_runs.csv (body_contact, P)"))


def table_e3b_drone_progress() -> str:
    d = _e9_drone_base()
    d = d[d.platform == "drone"]
    rows = []
    for cell in ["drone-rendezvous-N5", "drone-rendezvous-N10", "drone-rendezvous-N20", "drone-lattice-N10"]:
        for arm in ("M0", "M5", "M5A", "M5C"):
            g = d[(d.cell == cell) & (d.arm == arm)]
            nc = g[~g.body_contact.astype(bool)]
            gather = "rendezvous" in cell
            rows.append([cn(cell), an(arm), pct((g.P >= 0.5).mean()), f"{pct((nc.P >= 0.5).mean())} of {len(nc)}" if len(nc) else f"n/a of 0",
                         pct(g.reach.mean()) if gather else "-", pct((g.max_dist_end_over_dsafe > 4).mean()) if gather else "-", pct(g.stall_frac.mean())])
    m0_20 = d[(d.cell == "drone-rendezvous-N20") & (d.arm == "M0")]
    t = md(["Cell (100 runs per arm)", "Arm", "Completed (P >= 0.5)", "Completed among runs without body contact", "Reached the gathering point", "Ended farther apart than 4 safety distances", "Robot-steps nearly still"], rows, "llrrrrr")
    note = ("\n\nSimulation, drones, 100 paired seeds per cell (post hoc, descriptive). Progress is counted up to the first body contact, so a run with contact is penalised; the fourth column leaves those runs out. "
            "\"Reached the gathering point\": at some time before the first body contact the largest distance between two robots was at most 4 safety distances. "
            f"With twenty drones the measure is 0% for every arm, including the baseline (median final spread {m0_20.max_dist_end_over_dsafe.median():.1f} safety distances), so it carries no information there; it is not shown for the formation. "
            f"Stopped robots also end beyond 4 safety distances in {pct((d[(d.cell == 'drone-rendezvous-N10') & (d.arm == 'M5C')].max_dist_end_over_dsafe > 4).mean())} of the ten-drone runs, but they stay where they stop and complete in every run. "
            "\"Nearly still\": share of robot-steps in which a robot moved slower than 5% of its top speed.")
    return t + note + src("table_e3b_drone_progress", "results/e9/l0_runs.csv (columns P, body_contact, reach, max_dist_end_over_dsafe, stall_frac)")


def table_e4_threshold() -> str:
    d = with_ratio(csv("results/e6/main_runs.csv"))
    ths = [0.47, 0.6, 0.7, 0.83, 0.9, 0.95]
    rows = []
    for cell in ("amr-rendezvous", "drone-rendezvous"):
        for arm in ("M0", "M5", "M5A", "M5C"):
            g = d[(d.cell == cell) & (d.arm == arm)]
            rows.append([PLAT_NAME[plat(cell)], an(arm)] + [pct((g.ratio < th).mean(), 1) for th in ths])
    t = md(["Size", "Arm"] + [f"< {th:.2f}" for th in ths], rows, "ll" + "r" * len(ths))
    return ("Share of runs whose closest approach fell below a given fraction of the safety distance (ten robots gathering, simulation, 1000 runs per arm). 0.83 is the threshold of the text; 0.47 is the drone's body contact distance rounded (0.14 m / 0.30 m = 0.4667; by that exact value the shares are 6.2% and 8.2%, the figures for touching in the text).\n\n" + t +
            src("table_e4_threshold", "results/e6/main_runs.csv"))


def table_e5_ros2_cells() -> str:
    j = _V()["e8j"]["cell_table"]
    rows = []
    order = {"M0": 0, "M5": 1, "M5cap09": 2, "M5cap12": 3, "M5A": 4, "M5C": 5}
    cells = ["amr-rendezvous", "amr-swap", "amr-crossing", "drone-rendezvous"]
    for r in sorted(j, key=lambda r: (cells.index(r["cell"]), r["D"], order[r["arm"]])):
        rows.append([cn(r["cell"]), "-" if r["part"] == "S" else r["D"], an(r["arm"]), f"{r['l2_collided']} ({r['l2_below_083']})", f"{r['l0_collided']} ({r['l0_below_083']})",
                     f"{r['l2_min_dist_over_dsafe_median']:.3f} / {r['l0_min_dist_over_dsafe_median']:.3f}", f"{r['l2_P_median']:.3f} / {r['l0_P_median']:.3f}"])
    t = md(["Scenario", "Outage length D (s)", "Arm", "ROS 2: touched (too close)", "Simulation: touched (too close)", "Median closest approach / d_s, ROS 2 / sim.", "Median P, ROS 2 / sim."], rows, "llllllr")
    return "Counts out of 30 runs on the same seeds. D is the length of the single outage; \"-\" marks the scenario check, which uses the random outage model.\n\n" + t + src("table_e5_ros2_cells", "results/e8/judgement.json (cell_table)")


def _e8_merged() -> pd.DataFrame:
    """ROS 2 and simulation twin of the single-outage / scenario experiment, one row per run on the same seed.
    Merge key: part, cell, arm, seed, D, cap, fallback (NaN filled so that missing D / cap match)."""
    l2, l0 = csv("results/e8/l2_runs.csv").copy(), csv("results/e8/l0_runs.csv").copy()
    for d in (l2, l0):
        d["cap"] = d["cap"].fillna(-1.0)
        d["D"] = d["D"].fillna(-1.0)
    keys = ["part", "cell", "arm", "seed", "D", "cap", "fallback"]
    m = l2[keys + ["collided"]].merge(l0[keys + ["collided"]], on=keys, suffixes=("2", "0"), validate="1:1")
    assert len(m) == 810
    m["collided2"], m["collided0"] = m.collided2.astype(bool), m.collided0.astype(bool)
    return m


def agreement_counts(g: pd.DataFrame) -> dict:
    a, b = g.collided2, g.collided0
    return dict(n=len(g), agree=int((a == b).sum()), both=int((a & b).sum()), neither=int((~a & ~b).sum()), only2=int((a & ~b).sum()), only0=int((~a & b).sum()))


def table_e6_agreement() -> str:
    ag = _V()["e8j"]["l2_vs_l0_agreement"]
    m = _e8_merged()
    rows = []
    gsel = []
    for r in ag["by_cell_arm"]:
        g = m[(m.cell == r["cell"]) & (m.arm == r["arm"]) & (np.isclose(m.D, r["D"]))]
        c = agreement_counts(g)
        assert c["agree"] == r["agree"] and c["only2"] == r["l2_only"] and c["only0"] == r["l0_only"], (r, c)
        rows.append([cn(r["cell"]), "-" if r["part"] == "S" else r["D"], an(r["arm"]), f"{c['agree']} / {c['n']}", c["both"], c["neither"], c["only2"], c["only0"]])
        if r["cell"].endswith("rendezvous"):
            gsel.append(c)
    tot = {k: sum(c[k] for c in gsel) for k in gsel[0]}
    rows.append(["**gathering rows only**", "", "", f"**{tot['agree']} / {tot['n']}**", tot["both"], tot["neither"], tot["only2"], tot["only0"]])
    rows.append(["**all rows**", "", "", f"**{ag['agree']} / {ag['n']}**", "", "", ag["l2_only"], ag["l0_only"]])
    t = md(["Scenario", "D (s)", "Arm", "Same outcome on touching", "Touched on both sides", "Touched on neither side", "Only ROS 2 touched", "Only simulation touched"], rows, "llllrrrr")
    either = tot["both"] + tot["only2"] + tot["only0"]
    return t + (f"\n\nThe text quotes the gathering rows: {tot['n']} pairs, of which {tot['neither']} have no contact on either side; among the {either} pairs with contact on at least one side, "
                f"{tot['both']} agree ({100 * tot['both'] / either:.0f}%), ROS 2 alone touched in {tot['only2']} and simulation alone in {tot['only0']}. "
                "The two passing rows agree on 60 of 60 pairs because almost nobody touches; they are shown for completeness. Only the age-aware margin and the cap at 1.2 m enter the count, because the other arms have no contact in either setting. "
                "Runs are paired on part, cell, arm, seed, D, cap and fallback." +
                src("table_e6_agreement", "results/e8/l2_runs.csv", "results/e8/l0_runs.csv", "results/e8/judgement.json (l2_vs_l0_agreement, cross-checked)"))


def table_e7_drone_spread() -> str:
    rows = []
    for plat_name, fn in (("ROS 2", "results/e8/l2_runs.csv"), ("simulation", "results/e8/l0_runs.csv")):
        d = csv(fn)
        d = d[d.cell == "drone-rendezvous"]
        for arm in ("M0", "M5", "M5A", "M5C"):
            g = d[d.arm == arm]
            rows.append([plat_name, an(arm), len(g), int((g.P < 0).sum()), f"{g.P.median():.3f}", int(g.collided.sum()), int(g.below_083.sum())])
    return "Ten drones gathering, 30 runs per arm on the same seeds.\n\n" + md(["Setting", "Arm", "Runs", "Ended more spread out than they began (P < 0)", "Median P", "Touched", "Too close"], rows, "llrrrrr") + src(
        "table_e7_drone_spread", "results/e8/l2_runs.csv", "results/e8/l0_runs.csv")


def table_e8_e6cells() -> str:
    d = with_ratio(csv("results/e6/main_runs.csv"))
    rows = []
    for cell in ("amr-crossing", "amr-swap", "amr-corridors", "amr-rendezvous", "drone-crossing", "drone-swap", "drone-corridors", "drone-rendezvous"):
        row = [cn(cell)]
        for arm in ("M0", "M5", "M5A", "M5C"):
            g = d[(d.cell == cell) & (d.arm == arm)]
            row.append(f"{pct(g.below83.mean(), 1)} / {pct(g.collided.mean(), 1)}")
        rows.append(row)
    t = md(["Cell (1000 runs per arm)", "Baseline", "Age-aware", "Margin-first", "Stop"], rows, "lllll")
    return "Each entry: share too close (below 83%) / share touched; simulation, ten robots.\n\n" + t + src("table_e8_e6cells", "results/e6/main_runs.csv")


def table_e9_ros2_outage() -> str:
    rows = []
    for label, df in (("First ROS 2 batch, outages on", _V()["e7"]), ("Repeat, outages on", _V()["e7b_on"]), ("Control, outages off", _V()["e7b_off"])):
        for arm in ("M0", "M5", "M5A", "M5C"):
            g = df[df.arm == arm]
            if not len(g):
                continue
            rows.append([label, an(arm), len(g), int(g.collided.sum()), f"{g.min_dist.min():.3f}", f"{g.min_dist.median():.3f}", pct((g.n_infeasible / g.n_solves).mean(), 1)])
    return md(["Batch (warehouse gathering, ROS 2, 30 seeds)", "Arm", "Runs", "Touched", "Closest approach, minimum (m)", "median (m)", "Solves with no feasible command"], rows, "llrrrrr") + (
        "\n\nThe body contact distance is 1.08 m; the safety distance is 1.3 m. Wilson 95% upper bound for 0 of 30: " + pct(wilson(0, 30)[1], 1) + "." +
        src("table_e9_ros2_outage", "results/e7/l2_runs.csv", "results/e7b/on/l2_runs.csv", "results/e7b/off/l2_runs.csv"))


# ============================================================================ F
def table_f1_infeasible() -> str:
    on, off = _V()["e7b_on"], _V()["e7b_off"]
    e7 = _V()["e7"]
    rows = []
    for label, g in (("age-aware, outages on (repeat)", on[on.arm == "M5"]), ("age-aware, outages on (first batch)", e7[e7.arm == "M5"]), ("age-aware, outages off", off[off.arm == "M5"]), ("baseline, outages off", off[off.arm == "M0"])):
        rows.append([label, len(g), f"{g.n_infeasible.mean():.0f} of {g.n_solves.mean():.0f}", pct((g.n_infeasible / g.n_solves).mean(), 1), int(g.collided.sum())])
    return md(["Batch", "Runs", "Solves with no feasible command, mean per run", "Share", "Runs with contact"], rows, "lrrrr") + src(
        "table_f1_infeasible", "results/e7/l2_runs.csv", "results/e7b/on/l2_runs.csv", "results/e7b/off/l2_runs.csv")


def table_f2_partd_infeasible() -> str:
    rows = []
    order = {"M0": 0, "M5": 1, "M5cap09": 2, "M5cap12": 3, "M5A": 4}
    d2, d0 = csv("results/e8/l2_runs.csv"), csv("results/e8/l0_runs.csv")
    for D in (0.5, 0.6, 0.8):
        for arm in sorted(order, key=order.get):
            cells = []
            for d in (d2, d0):
                g = d[(d.part == "D") & (d.arm == arm) & np.isclose(d.D, D)]
                cells += [int(g.collided.sum()), pct(g.n_infeasible.sum() / g.n_solves.sum(), 1)]
            rows.append([D, an(arm), f"{cells[0]} of 30", cells[1], f"{cells[2]} of 30", cells[3]])
    t = md(["Outage length D (s)", "Arm", "ROS 2: runs with contact", "ROS 2: share of solves with no feasible command", "Simulation: runs with contact", "Simulation: share of solves with no feasible command"], rows, "lllrlr")
    return t + ("\n\nWarehouse gathering, one robot cut off once from t = 8.0 s, 30 runs on the same seeds (post hoc, descriptive; no test). At D = 0.8 s the uncapped age-aware margin, the margin capped at 0.9 m and margin-first relaxation have almost the same share of "
                "unsolvable solves while their contact counts differ (23, 0, 0 on ROS 2)." +
                src("table_f2_partd_infeasible", "results/e8/l2_runs.csv", "results/e8/l0_runs.csv"))


TABLES = {
    "S1": table_s1_codes, "A1": table_a1_age, "A2": table_a2_replay,
    "B3": table_b1_platform, "B4": table_b2_constants, "B1": table_b3_rule_cases, "B5": table_b4_variants, "B6": table_b5_variant_results,
    "B7": table_b6_dm5, "B2": table_b7_fallback_counts, "B8": table_b8_formation, "B9": table_b9_closed_loop,
    "C1": table_c1_labels, "C2a": table_c2a_set1, "C2b": table_c2b_set2, "C2c": table_c2c_set3, "C2d": table_c2d_e5, "C3": table_c3_datasets,
    "D1": table_d1_search,
    "E1": table_e1_confirm, "E2": table_e2_power, "E3": table_e3_cells, "E3b": table_e3b_drone_progress, "E4": table_e8_e6cells, "E5": table_e4_threshold,
    "E6": table_e9_ros2_outage, "E7": table_e5_ros2_cells, "E8": table_e7_drone_spread, "E9": table_e6_agreement,
    "F1": table_f1_infeasible, "F2": table_f2_partd_infeasible,
}


def checks() -> list[str]:
    """Anchors quoted in the body text; returns mismatches (empty = all consistent)."""
    v = _V()
    bad = []

    def chk(name, got, want, tol=0.0005):
        if abs(got - want) > tol:
            bad.append(f"{name}: got {got}, text says {want}")

    chk("E6 amr gathering M5 collided", v["e6_col"][("amr-rendezvous", "M5")], 0.668)
    chk("E6 amr gathering M0 collided", v["e6_col"][("amr-rendezvous", "M0")], 0.031)
    chk("E6 drone gathering M0 below83", v["e6_b83"][("drone-rendezvous", "M0")], 0.160)
    chk("E6 drone gathering M5 below83", v["e6_b83"][("drone-rendezvous", "M5")], 0.983)
    chk("E6 drone gathering median M0", v["e6_med"][("drone-rendezvous", "M0")], 0.945, 0.001)
    chk("E6 drone gathering median M5", v["e6_med"][("drone-rendezvous", "M5")], 0.651, 0.001)
    for c, w in (("amr-crossing", 0.247), ("amr-swap", 0.437), ("amr-corridors", 0.244), ("drone-crossing", 0.414), ("drone-swap", 0.247), ("drone-corridors", 0.381)):
        chk(f"E6 {c} M0 below83", v["e6_b83"][(c, "M0")], w, 0.0006)
    for c, w in (("amr-crossing", 0.0), ("amr-swap", 0.021), ("amr-corridors", 0.004), ("drone-crossing", 0.177), ("drone-swap", 0.185), ("drone-corridors", 0.141)):
        chk(f"E6 {c} M5 below83", v["e6_b83"][(c, "M5")], w, 0.0006)
    chk("E5 DM5 collided", v["e5_col"][("amr-rendezvous", "DM5")], 0.012, 0.0006)
    chk("E5 DM5 reach", v["e5_reach"][("amr-rendezvous", "DM5")], 0.399, 0.0006)
    chk("E5 M5 reach", v["e5_reach"][("amr-rendezvous", "M5")], 0.883, 0.0006)
    e8 = v["e8"]
    for (cell, arm, D, col), w in {("amr-rendezvous", "M5", 0.5, "collided"): 4, ("amr-rendezvous", "M5", 0.8, "collided"): 23,
                                   ("amr-rendezvous", "M5cap09", 0.8, "collided"): 0, ("amr-rendezvous", "M5cap12", 0.8, "collided"): 18,
                                   ("drone-rendezvous", "M5", 0.0, "below_083"): 29, ("drone-rendezvous", "M0", 0.0, "below_083"): 3,
                                   ("drone-rendezvous", "M5", 0.0, "collided"): 4, ("drone-rendezvous", "M0", 0.0, "collided"): 1,
                                   ("amr-swap", "M0", 0.0, "collided"): 11, ("amr-swap", "M5", 0.0, "collided"): 1,
                                   ("amr-crossing", "M0", 0.0, "collided"): 4}.items():
        k, _ = _e8n(v, cell, arm, D, col)
        chk(f"E8 {cell} {arm} D={D} {col}", k, w, 0)
    ag = v["e8j"]["l2_vs_l0_agreement"]["by_cell_arm"]
    g = [r for r in ag if r["cell"].endswith("rendezvous")]
    chk("agreement gathering", sum(r["agree"] for r in g), 171, 0)
    chk("agreement n", sum(r["n"] for r in g), 210, 0)
    chk("only L2", sum(r["l2_only"] for r in g), 28, 0)
    e3 = csv("results/e3/e3_cells.csv").set_index("cell")
    chk("age 20 ms", e3.loc["n10_tc20_mN_RE_idle"].A_mean_ms, 11.58, 0.005)
    chk("age 50 ms", e3.loc["n10_tc50_mN_RE_idle"].A_mean_ms, 26.57, 0.005)
    chk("not newest 20", e3.loc["n10_tc20_mN_RE_idle"].frac_nonlatest, 0.072, 0.0005)
    chk("not newest 50", e3.loc["n10_tc50_mN_RE_idle"].frac_nonlatest, 0.028, 0.0005)
    chk("0.3 s outage adds", 1.5 * (0.3 + 0.3), 0.9, 1e-9)
    a7 = csv("results/e7/l2_runs.csv")
    b7 = csv("results/e7/l0_runs.csv")
    m7 = a7[a7.arm == "M5"].merge(b7[b7.arm == "M5"], on="seed", suffixes=("2", "0"))
    chk("first ROS 2 batch agreement (appendix E.3)", int((m7.collided2 == m7.collided0).sum()), 26, 0)
    e3b = csv("results/e3/e3_cells.csv").set_index("cell").loc["n10_tc20_mN_RE_idle"]
    chk("age tail part", e3b.tail_ms, 1.19, 0.005)
    chk("age late part", e3b.late_ms, 0.24, 0.005)
    ct = {(c["cell"], c["arm"]): c for c in v["e9"]["cell_table"]}
    for cell, w in (("drone-rendezvous-N10", 0.69), ("drone-rendezvous-N20", 0.48), ("drone-lattice-N10", 0.44)):
        chk(f"progress share A {cell}", ct[(cell, "M5A")]["progress_share"], w, 0.0051)
    # ---- anchors added in the revision after the AI review
    m8 = _e8_merged()
    gm = m8[m8.cell.str.endswith("rendezvous") & m8.arm.isin(["M5", "M5cap12"])]
    ac = agreement_counts(gm)
    for name, got, want in (("agreement pairs", ac["n"], 210), ("agreement neither", ac["neither"], 119), ("agreement both", ac["both"], 52),
                            ("agreement only ROS 2", ac["only2"], 28), ("agreement only sim", ac["only0"], 11), ("agreement at least one side", ac["both"] + ac["only2"] + ac["only0"], 91)):
        chk(name, got, want, 0)
    dro = e8[(e8.part == "S") & (e8.cell == "drone-rendezvous") & (e8.arm == "M5")]
    chk("drone ROS 2 too close and P<0", int((dro.below_083.astype(bool) & (dro.P < 0)).sum()), 24, 0)
    cl = cl_counts()
    for var, w in (("M5", 20), ("rho1", 24), ("norm", 16), ("weighted", 0), ("layered", 0), ("oneA", 11), ("nodbl", 10), ("sym", 19),
                   ("cap0.3", 0), ("cap0.6", 0), ("cap0.9", 0), ("cap1.2", 14), ("cap1.5", 19)):
        chk(f"closed-loop {var} contact", int(cl.loc[var].contact), w, 0)
    chk("closed-loop reproduces ROS 2 (max command difference)", float(cl.loc["M5"].err), 0.0, 1e-12)
    dd = e8[(e8.part == "D") & np.isclose(e8.D, 0.8)]
    shr = lambda a: dd[dd.arm == a].n_infeasible.sum() / dd[dd.arm == a].n_solves.sum()
    chk("D=0.8 infeasible share uncapped", shr("M5"), 0.094, 0.0005)
    chk("D=0.8 infeasible share cap 0.9", shr("M5cap09"), 0.095, 0.0005)
    chk("D=0.8 infeasible share margin-first", shr("M5A"), 0.095, 0.0005)
    e9d = _e9_drone_base()
    e9d = e9d[(e9d.platform == "drone") & (e9d.cell == "drone-rendezvous-N10")]
    rA, r0 = e9d[e9d.arm == "M5A"], e9d[e9d.arm == "M0"]
    chk("N=10 drones reach margin-first", rA.reach.mean(), 0.95, 0.0051)
    chk("N=10 drones reach baseline", r0.reach.mean(), 0.94, 0.0051)
    chk("N=10 drones ended beyond 4 d_s margin-first", (rA.max_dist_end_over_dsafe > 4).mean(), 0.87, 0.0051)
    chk("N=10 drones ended beyond 4 d_s baseline", (r0.max_dist_end_over_dsafe > 4).mean(), 0.0, 0.0051)
    chk("N=10 drones nearly still margin-first", rA.stall_frac.mean(), 0.07, 0.005)
    chk("N=10 drones nearly still baseline", r0.stall_frac.mean(), 0.89, 0.005)
    chk("N=10 drones completed without contact margin-first (of 99)", int((rA[~rA.body_contact.astype(bool)].P >= 0.5).sum()), 69, 0)
    e5 = with_ratio(csv("results/e5/s2_runs.csv"))
    for c, w in (("amr-crossing", 0.089), ("amr-swap", 0.136), ("amr-corridors", 0.055)):
        chk(f"E5 {c} DM5 collided", e5[(e5.cell == c) & (e5.arm == "DM5")].collided.mean(), w, 0.0006)
    for c, w in (("amr-crossing", 0.0), ("amr-swap", 0.027), ("amr-corridors", 0.003)):
        chk(f"E5 {c} M5 collided", e5[(e5.cell == c) & (e5.arm == "M5")].collided.mean(), w, 0.0006)
    e3 = csv("results/e3/e3_cells.csv").set_index("cell").loc["n10_tc20_mN_RE_idle"]
    chk("share of the extra age that is whole-period lateness", e3.tail_ms / (e3.tail_ms + e3.late_ms), 0.83, 0.005)
    chk("0.83 x 1.3 m", 0.83 * 1.3, 1.079, 0.0005)
    chk("drone body contact / d_s", 0.14 / 0.30, 0.4667, 0.0001)
    return bad


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    needs_note = {"A1": "e3-results.md", "A2": "e4-results.md", "C2d": "e5-results.md", "D1": "paper-lit.md"}
    for key, fn in TABLES.items():
        note = needs_note.get(key)
        if note and not (DOCS / note).exists():
            print(f"skipped table {key}: needs the summary note {note}, which is not distributed with this repository")
            continue
        try:
            text = fn()
        except subprocess.CalledProcessError:
            print(f"skipped table {key}: needs git tags of the private development repository")
            continue
        (OUT / f"{key}.md").write_text(text.strip() + "\n")
        print("wrote", f"tables/{key}.md")
    bad = checks()
    print("body-text anchors:", "all consistent" if not bad else "MISMATCH")
    for b in bad:
        print("  ", b)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
