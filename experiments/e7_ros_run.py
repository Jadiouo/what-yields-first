"""E7 small batch: do the E6 repairs (M5, M5+A "layered", M5+C "stop") work on real ROS 2 (L2)?

One scenario, one channel, 4 arms, paired seeds:
  scenario  amr-rendezvous (S2 cell "amr-rendezvous": N = 10, d_safe 1.3 m, v_max 1.5 m/s, T_c 50 ms, gamma matched)
  channel   the S2 main outage model (mean 0.3 s, 2 % of the time) as e5_channels builds it for the same seed; on
            L2 it is injected inside the nodes (mrdc_ros.common.outage_table / is_bad), on L0 it is the sim channel
  arms      M0 | M5 | M5A (M5 + layered fallback) | M5C (M5 + stop fallback)   (names and definitions of e6_run.ARMS)
  seeds     95000-95029 (registered in E7_SEEDS below; checked against every range of e6_seed_check)

Subcommands (from the repo root; L2 needs `source /opt/ros/jazzy/setup.bash`, and the memory cap):
  .venv/bin/python experiments/e7_ros_run.py run [--out results/e7] [--n-seeds 30] [--arms M0,M5,M5A,M5C] [--list]
                                  [--outage-frac F]   (default S2_OUTAGE_FRAC; 0 = no outage injection in the nodes, E7b control;
                                                       recorded in the outage_frac column of l2_runs.csv; use a separate --out)
      one L2 run per (seed, arm), resumable (a (seed, arm) row already in <out>/l2_runs.csv is skipped), dead-link
      rule of e4_run.py (dead_links != 0 or rc != 0 -> directory renamed __bad<k>, redone, at most --max-redo)
      -> <out>/l2_runs.csv  (+ <out>/runs/s<seed>_<arm>/, <out>/redo.jsonl)
  .venv/bin/python experiments/e7_ros_run.py sim [--out results/e7] [--n-seeds 30] [--workers 1]
      the same seeds / cell / outage table / 4 arms in the simulator (L0, e6_run.run_task) -> <out>/l0_runs.csv
`collided` and `P` use the E6 definitions: collided = min centre distance < 2 r_body (r_body = 0.54 m); P =
e1_run.progress, frozen at the first collision step (e5_run.first_collision_step) on a 1 ms grid. On L2 the
1 ms grid is the piecewise-linear true trajectory rebuilt from the robots' state logs (ZOH between ticks).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0_analyze as e0  # noqa: E402
import e5_run as r5  # noqa: E402
import e6_run as r6  # noqa: E402
import e6_seed_check as sc6  # noqa: E402
from e1_run import progress  # noqa: E402
from mrdc.e5_channels import S2_OUTAGE_FRAC, S2_OUTAGE_MEAN_S  # noqa: E402
from mrdc.metrics import safety_report  # noqa: E402
from mrdc.scenarios import make_scenario  # noqa: E402

N = r5.N
CELL = {c.key: c for c in r5.s2_cells()}["amr-rendezvous"]
SEED0, N_SEEDS_FULL = 95000, 30
E7_SEEDS = ("E7 ROS batch", SEED0, SEED0 + N_SEEDS_FULL - 1)
# arm -> (mitigation, fallback); must equal e6_run.ARMS (checked in tests/test_ros_wire.py)
ARMS = {"M0": ("M0", "slack"), "M5": ("M5", "slack"), "M5A": ("M5", "layered"), "M5C": ("M5", "stop")}
# ranges stated as used before E7 (task brief); the registered ones of e6_seed_check are checked as well
STATED_USED = [(0, 29), (10000, 19999), (20000, 60019), (70000, 82199), (90000, 94199)]
OVERLOAD_BELOW = 0.99  # tick completion (E3 / E4 rule)
DT_SIM = r5.DT_SIM


def check_seeds(seeds) -> None:
    """Refuse seeds outside the E7 range or any overlap of the E7 range with an earlier one."""
    _, lo, hi = E7_SEEDS
    if min(seeds) < lo or max(seeds) > hi:
        raise RuntimeError(f"seeds {min(seeds)}..{max(seeds)} outside the E7 range {lo}..{hi}")
    sc6.check()
    prior = [(a, b) for _, a, b, _ in sc6.ALL] + STATED_USED
    bad = [(a, b) for a, b in prior if a <= hi and lo <= b]
    if bad:
        raise RuntimeError(f"E7 seed range {lo}..{hi} overlaps earlier ranges {bad}")


def run_name(seed: int, arm: str) -> str:
    return f"s{seed}_{arm}"


def git_describe() -> str:
    # the second machine gets a `git archive` copy with no .git: take the hash from MRDC_GIT, and never let a missing git
    # (or a .git found further up the tree) crash a run that has already finished or record the wrong version.
    if os.environ.get("MRDC_GIT"):
        return os.environ["MRDC_GIT"]
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(ROOT).resolve().parent))
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                             cwd=ROOT, env=env).stdout.strip()
    except OSError:
        out = ""
    return out or "nogit"


# ---------------------------------------------------------------------------------- L2 metrics
def fine_states(robots: dict, t0_ns: float, horizon: float) -> np.ndarray:
    """(S, N, 2) true positions on the simulator's 1 ms grid from the robots' state logs (ZOH, piecewise linear)."""
    ids = sorted(robots)
    times = t0_ns + np.arange(int(round(horizon / DT_SIM)) + 1) * (DT_SIM * 1e9)
    out = np.empty((len(times), len(ids), 2))
    for c, i in enumerate(ids):
        S = robots[i]["state"]
        k = np.clip(np.searchsorted(S[:, 0], times, side="right") - 1, 0, None)
        out[:, c, :] = S[k, 1:3] + S[k, 3:5] * ((times - S[k, 0]) / 1e9)[:, None]
    return out


def l2_metrics(run: dict, res: dict, seed: int, cell=CELL) -> dict:
    """collided / P / min_dist / pen_max with the E6 definitions, from one L2 run (see module docstring).
    ``cell`` defaults to E7's cell; E8 passes its own (the metric code is the same)."""
    CELL = cell  # noqa: N806  (local name kept so the body below is unchanged from E7)
    cfg, robots = run["cfg"], run["robots"]
    sc = make_scenario(CELL.scenario, N, seed, d_safe=CELL.d_safe, v_max=CELL.v_max)
    H = cfg["duration"]
    t0 = cfg["t0_ns"]
    _, bp = e0.reconstruct_positions({i: r["state"] for i, r in robots.items()}, t0, t0 + H * 1e9)
    rep = safety_report(bp, CELL.d_safe)  # exact closest approach inside every segment
    dmin, pen = rep["min_distance"], rep["penetration_max"]
    collided = bool(dmin < 2 * CELL.r_body - 1e-9)
    states = fine_states(robots, t0, H)
    k_col = r5.first_collision_step(states, CELL.r_body) if collided else None
    prog = progress(sc, states if k_col is None else states[: k_col + 1])
    stat = lambda key, col: int(sum(r[key][col] for r in robots.values()))  # noqa: E731
    n_used, n_trep, n_arep = (stat("repstat", c) for c in range(3))
    tick_c = res["timestamps"]["tick_completion"]
    return dict(collided=collided, P=prog, min_dist=dmin, pen_max=pen, x=pen / CELL.d_safe,
                n_infeasible=stat("solver_infeasible", 0), n_solves=stat("solver_infeasible", 1),
                n_layer_slack=sum(int(r["layer_slack"][0]) for r in robots.values()),
                dead_links=res["loss"]["dead_links"], loss_frac=res["loss"]["frac"],
                tick_completion=tick_c, overload=bool(tick_c < OVERLOAD_BELOW),
                drops_tx=stat("drops", 0), drops_rx=stat("drops", 1),
                n_msgs_used=n_used, rep_frac=n_arep / n_used if n_used else np.nan,
                trep_frac=n_trep / n_used if n_used else np.nan)


# ------------------------------------------------------------------------------------- L2 run
def build_cmd(seed: int, arm: str, duration: float, outage_frac: float, name: str, runs: Path,
              cell=CELL) -> list[str]:
    """Command line of one mrdc_ros.run; outage_frac 0 switches the node-side outage injection off.
    ``cell`` defaults to E7's cell; E8 passes its own."""
    CELL = cell  # noqa: N806
    mit, fb = ARMS[arm]
    return [sys.executable, "-m", "mrdc_ros.run", "--n", str(N), "--m", str(N), "--t-c", str(CELL.t_c),
            "--scenario", CELL.scenario, "--d-safe", str(CELL.d_safe), "--v-max", str(CELL.v_max),
            "--gamma", str(CELL.gamma), "--qos", "RELIABLE", "--phase", "random", "--duration", str(duration),
            "--warmup", "0.5", "--phase-seed", str(seed), "--seed", str(seed), "--mitigation", mit,
            "--fallback", fb, "--outage-mean", str(S2_OUTAGE_MEAN_S), "--outage-frac", str(outage_frac),
            "--run-id", name, "--out-root", str(runs)]


def append_row(f: Path, row: dict) -> None:
    """Append one row to a results CSV. A file written before a column existed keeps its header (rows are cut
    to it), unless that would drop a non-default outage_frac: then refuse rather than lose the setting."""
    df = pd.DataFrame([row])
    if f.exists():
        cols = list(pd.read_csv(f, nrows=0).columns)
        if "outage_frac" not in cols and row.get("outage_frac") != S2_OUTAGE_FRAC:
            raise RuntimeError(f"{f} has no outage_frac column; use a new --out for outage_frac={row['outage_frac']}")
        df = df.reindex(columns=cols)
    df.to_csv(f, mode="a", header=not f.exists(), index=False)


def execute(seed: int, arm: str, out: Path, env, max_redo: int, keep_raw: bool,
            outage_frac: float = S2_OUTAGE_FRAC) -> None:
    name = run_name(seed, arm)
    mit, fb = ARMS[arm]
    sc = make_scenario(CELL.scenario, N, seed, d_safe=CELL.d_safe, v_max=CELL.v_max)
    runs = out / "runs"
    for k in range(max_redo + 1):
        rd = runs / name
        if rd.exists():
            shutil.rmtree(rd)
        cmd = build_cmd(seed, arm, sc.duration, outage_frac, name, runs)
        t = time.time()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL)
        elapsed = time.time() - t
        why, res, row = None, None, None
        try:
            run = e0.load_run(rd)
            res = e0.analyze(run)
            (rd / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
            row = l2_metrics(run, res, seed)
            if row["dead_links"] != 0:
                why = f"dead_links={row['dead_links']}"
            elif proc.returncode != 0:
                why = f"rc={proc.returncode}"
        except Exception as ex:
            why = f"analyze error {ex!r}"
        meta = json.loads((rd / "meta.json").read_text()) if (rd / "meta.json").exists() else {}
        print(f"{name} try{k} elapsed={elapsed:.0f}s attempts={meta.get('attempts')} "
              f"{'OK collided=%s P=%.3f' % (row['collided'], row['P']) if why is None else 'REDO: ' + why}", flush=True)
        if why is None:
            row = dict(seed=seed, arm=arm, mitigation=mit, fallback=fb, **row, wall_s=meta.get("wall_clock_s"),
                       discovery_s=meta.get("discovery_s"), attempts=meta.get("attempts"), elapsed_s=elapsed,
                       redo=k, git=git_describe(), outage_frac=outage_frac)
            append_row(out / "l2_runs.csv", row)
            if not keep_raw:
                for p in rd.glob("robots_p*.npz"):
                    p.unlink()
            return
        with open(out / "redo.jsonl", "a") as fh:
            fh.write(json.dumps(dict(run=name, try_=k, why=why, rc=proc.returncode, elapsed_s=elapsed,
                                     attempts=meta.get("attempts"))) + "\n")
        if rd.exists():
            shutil.move(str(rd), str(runs / f"{name}__bad{k}"))
    print(f"{name}: gave up after {max_redo} redos", flush=True)


def done_set(f: Path) -> set:
    if not f.exists():
        return set()
    d = pd.read_csv(f)
    return set(zip(d.seed, d.arm))


def plan(n_seeds: int, arms: list[str]):
    """Seed-major; the arm order rotates with the seed so machine drift is spread over the arms."""
    seeds = list(range(SEED0, SEED0 + n_seeds))
    check_seeds(seeds)
    return [(s, arms[(i + k) % len(arms)]) for i, s in enumerate(seeds) for k in range(len(arms))]


def cmd_run(a) -> None:
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    arms = a.arms.split(",")
    tasks = plan(a.n_seeds, arms)
    done = done_set(out / "l2_runs.csv")
    todo = [t for t in tasks if t not in done]
    print(f"e7 L2: {len(tasks)} runs, {len(tasks) - len(todo)} done, {len(todo)} to do", flush=True)
    if a.list or not todo:
        return
    (out / "runs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "ros2_ws" / "src" / "mrdc_ros") + os.pathsep + env.get("PYTHONPATH", "")
    for s, arm in todo:
        execute(s, arm, out, env, a.max_redo, not a.drop_raw, a.outage_frac)


# ------------------------------------------------------------------------------------ L0 run
def cmd_sim(a) -> None:
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    arms = a.arms.split(",")
    seeds = list(range(SEED0, SEED0 + a.n_seeds))
    check_seeds(seeds)
    f = out / "l0_runs.csv"
    done = done_set(f)
    todo = [(CELL, s, "main", tuple(x for x in arms if (s, x) not in done)) for s in seeds]
    todo = [t for t in todo if t[3]]
    print(f"e7 L0: {len(seeds) * len(arms)} runs, {len(todo)} seeds to do", flush=True)
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    git = git_describe()
    from multiprocessing import Pool

    with Pool(min(a.workers, 2)) as pool:
        for res in pool.imap_unordered(r6.run_task, todo):  # e6_run.run_task = the E6 arm runs, unchanged
            df = pd.DataFrame(res)
            df["git"] = git
            df.to_csv(f, mode="a", header=not f.exists(), index=False)
            print("seed", int(df.seed[0]), {r.arm: (bool(r.collided), round(r.P, 3)) for r in df.itertuples()}, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "sim"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="results/e7")
        p.add_argument("--n-seeds", type=int, default=N_SEEDS_FULL)
        p.add_argument("--arms", default=",".join(ARMS))
    p = sub.choices["run"]
    p.add_argument("--max-redo", type=int, default=5)
    p.add_argument("--drop-raw", action="store_true", help="delete robots_p*.npz after the metrics are extracted")
    p.add_argument("--list", action="store_true")
    p.add_argument("--outage-frac", type=float, default=S2_OUTAGE_FRAC,
                   help="node-side outage fraction (default = S2 main model; 0 = injection off)")
    sub.choices["sim"].add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    {"run": cmd_run, "sim": cmd_sim}[a.cmd](a)


if __name__ == "__main__":
    main()
