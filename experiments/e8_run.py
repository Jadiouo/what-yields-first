"""E8: dose-response and scope of the M5 failure mechanism ("old data inflates the margin, the soft fallback then
sacrifices the FRESH neighbours"). Two parts, both with paired seeds, both on L2 (ROS 2) and L0 (simulator).

  Part D  (dose-response)  amr-rendezvous, N = 10, ONE deterministic outage: robot (seed % N) is cut off at
          t = D_START_S for D seconds (nobody else, nothing random; the channel's other impairments stay).
          D in D_VALUES_S, arms M5 | M5cap09 | M5cap12 | M5A.
  Part S  (scope)          amr-swap, amr-crossing, drone-rendezvous with the E7 random outage model (S2 main),
          arms M0 | M5 | M5A | M5C.
  arms    M5cap09 / M5cap12 = M5 with margin_cap 0.9 / 1.2 m (the age-made extra radius of one pair row is capped);
          the others are the E7 / E6 arms of the same name.
  seeds   99000-99029 (registered in E8_SEEDS; checked against every range of e6_seed_check, E7, and the two
          trial ranges 97000-97029 and 98000-98011 that earlier try-outs already used)

Subcommands (from the repo root; l2 needs `source /opt/ros/jazzy/setup.bash` and the memory cap):
  .venv/bin/python experiments/e8_run.py l2  --part D|S [--out results/e8] [--n-seeds 30] [--arms ..] [--cells ..]
                                             [--list] [--limit K] [--max-redo 5] [--drop-raw]
      one L2 run per (part, cell, D, arm, seed), resumable (a key already in <out>/l2_runs.csv is skipped), dead-link
      rule of e4_run.py / E7 (dead_links != 0 or rc != 0 -> directory renamed __bad<k>, redone, at most --max-redo)
  .venv/bin/python experiments/e8_run.py sim --part D|S [same options] [--workers 1]   -> <out>/l0_runs.csv
  --seed0 S --n-seeds K   SMOKE ONLY: first seed S (97000.. or 98000.. : seeds the try-outs already used). With
                          --seed0 the output goes to results/e8_smoke/ and nothing else is allowed there.
Extra columns on top of E7's: part, cell, D, cap, min_dist_over_dsafe (= min_dist / d_safe), below_083
(min_dist < 0.83 d_safe: the amr collision line, the drone's own is only 0.47 d_safe), out_robot (-1 = no
single outage), and on L2 the tx/rx drop counts of the cut robot vs. everybody else (audit that the outage
hit only that robot).
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0_analyze as e0  # noqa: E402
import e5_run as r5  # noqa: E402
import e6_run as r6  # noqa: E402
import e6_seed_check as sc6  # noqa: E402
import e7_ros_run as e7  # noqa: E402
from mrdc.controllers.cbf import M5  # noqa: E402
from mrdc.e5_channels import S2_OUTAGE_FRAC, single_outage_robot, single_outage_table  # noqa: E402

ROOT = e7.ROOT
N = r5.N
CELLS = {c.key: c for c in r5.s2_cells()}
E6_BUILD_ARM = r6.build_arm  # kept here: l0_task swaps r6.build_arm for a moment, build_arm_l0 must not call the swap

SEED0, N_SEEDS_FULL = 99000, 30
E8_SEEDS = ("E8", SEED0, SEED0 + N_SEEDS_FULL - 1)
TRIAL_USED = [(97000, 97029), (98000, 98011)]  # AI review try-outs; smoke runs may reuse them, the real run may not
D_START_S = 8.0  # Part D: when the outage starts [s]
D_VALUES_S = (0.5, 0.6, 0.8)  # Part D: how long it lasts [s]
CAP_09, CAP_12 = 0.9, 1.2  # margin caps [m]
PART_D_CELL = "amr-rendezvous"
PART_S_CELLS = ("amr-swap", "amr-crossing", "drone-rendezvous")
PART_D_ARMS = ("M5", "M5cap09", "M5cap12", "M5A")
PART_S_ARMS = ("M0", "M5", "M5A", "M5C")
# arm -> (E6/E7 arm giving margin rule + fallback, margin_cap). A cap arm is M5 (slack fallback) plus a cap.
ARMS = {"M0": ("M0", None), "M5": ("M5", None), "M5cap09": ("M5", CAP_09), "M5cap12": ("M5", CAP_12),
        "M5A": ("M5A", None), "M5C": ("M5C", None)}
BELOW_FRAC = 0.83  # amr collision line in units of d_safe (2 r_body / d_safe = 1.08 / 1.3)
KEY_COLS = ("part", "cell", "D", "arm", "seed")


# ---------------------------------------------------------------------------------------- seeds
def check_seeds(seeds, smoke: bool = False) -> None:
    """Real run: only E8_SEEDS, and the E8 range overlaps nothing earlier. Smoke: only seeds the try-outs already
    used (so no unseen seed is looked at before the real run)."""
    seeds = list(seeds)
    _, lo, hi = E8_SEEDS
    sc6.check()
    prior = [(a, b) for _, a, b, _ in sc6.ALL] + e7.STATED_USED + [(e7.SEED0, e7.SEED0 + 29)] + TRIAL_USED
    bad = [(a, b) for a, b in prior if a <= hi and lo <= b]
    if bad:
        raise RuntimeError(f"E8 seed range {lo}..{hi} overlaps earlier ranges {bad}")
    if smoke:
        out = [s for s in seeds if not any(a <= s <= b for a, b in TRIAL_USED)]
        if out:
            raise RuntimeError(f"smoke seeds must lie in {TRIAL_USED}, got {out}")
    elif min(seeds) < lo or max(seeds) > hi:
        raise RuntimeError(f"seeds {min(seeds)}..{max(seeds)} outside the E8 range {lo}..{hi}")


# ------------------------------------------------------------------------------------------ plan
def conditions(part: str, cells=None):
    """[(cell key, D)] of a part. D = 0 means 'no deterministic outage' (Part S: the random S2 outage instead)."""
    if part == "D":
        return [(PART_D_CELL, d) for d in D_VALUES_S]
    keys = [c for c in PART_S_CELLS if cells is None or c in cells]
    return [(c, 0.0) for c in keys]


def plan(part: str, seeds, arms=None, cells=None):
    """Seed-major list of (part, cell, D, arm, seed); the arm order rotates with the seed (machine drift is spread
    over the arms, as in E7)."""
    arms = list(arms or (PART_D_ARMS if part == "D" else PART_S_ARMS))
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise ValueError(f"unknown arms {bad}; known {list(ARMS)}")
    out = []
    for i, s in enumerate(seeds):
        for cell, d in conditions(part, cells):
            out += [(part, cell, d, arms[(i + k) % len(arms)], s) for k in range(len(arms))]
    return out


def key_of(t) -> tuple:
    part, cell, d, arm, seed = t
    return (part, cell, round(float(d), 3), arm, int(seed))


def done_set(f: Path) -> set:
    if not f.exists():
        return set()
    d = pd.read_csv(f)
    return {key_of(r) for r in zip(d.part, d.cell, d.D, d.arm, d.seed)}


def run_name(part, cell, d, arm, seed) -> str:
    return f"{part}_{cell}_D{d:g}_{arm}_s{seed}"


def extra_cols(cell, part: str, d: float, arm: str, seed: int, min_dist: float) -> dict:
    """The E8-only columns shared by the L2 and L0 rows."""
    cap = ARMS[arm][1]
    return dict(part=part, cell=cell.key, D=d, cap=np.nan if cap is None else cap,
                min_dist_over_dsafe=min_dist / cell.d_safe, below_083=bool(min_dist < BELOW_FRAC * cell.d_safe),
                out_robot=single_outage_robot(seed, N) if part == "D" else -1)


# ------------------------------------------------------------------------------------------- L0
def build_arm_l0(cell, arm: str, seed: int, d: float, horizon: float):
    """-> (sim, scenario, meters, s2setup) of E6's build_arm for the arm's margin rule and fallback, then
    (1) Part D (d > 0): the S2 random outage table is replaced by ONE outage of robot seed % N at D_START_S for d
        seconds (`single_outage_table`, the same function the L2 nodes use, so both layers share the schedule);
    (2) cap arms: every robot's M5 gets margin_cap (rebuilt with the same constants as E5's M5)."""
    e6_arm, cap = ARMS[arm]
    sim, sc, meters, s2 = E6_BUILD_ARM(cell, e6_arm, seed, "main", horizon)
    if d > 0:
        s2.outage.table = single_outage_table(N, single_outage_robot(seed, N), D_START_S, d)
    if cap is not None:
        for m in meters:
            assert isinstance(m.inner.mitigation, M5)
            m.inner.mitigation = M5(cell.v_max, cell.a_max, cell.a_cap, margin_cap=cap)
    return sim, sc, meters, s2


@functools.lru_cache(maxsize=None)
def p_ref_of(cell_key: str, seed: int) -> float:
    return r5.ref_progress(CELLS[cell_key], seed, r5.Frozen())


def l0_task(task) -> dict:
    """One L0 run: E6's run_arm bookkeeping (E5 columns + fallback...), on the E8 build. r6.run_arm builds its sim
    through the module-level name build_arm; for the duration of this call that name is build_arm_l0."""
    part, cell_key, d, arm, seed = task
    cell = CELLS[cell_key]
    orig = r6.build_arm
    r6.build_arm = lambda c, a, s, v, h: build_arm_l0(c, arm, s, d, h)
    try:
        row = r6.run_arm(cell, ARMS[arm][0], seed, p_ref_of(cell_key, seed))
    finally:
        r6.build_arm = orig
    row["arm"] = arm
    row.update(extra_cols(cell, part, d, arm, seed, row["min_dist"]))
    return row


def cmd_sim(a) -> None:
    out, seeds, smoke = paths_and_seeds(a)
    f = out / "l0_runs.csv"
    todo = [t for t in plan(a.part, seeds, arm_list(a), cell_list(a)) if key_of(t) not in done_set(f)]
    print(f"e8 L0 part {a.part}: {len(plan(a.part, seeds, arm_list(a), cell_list(a)))} runs, {len(todo)} to do",
          flush=True)
    if a.list or not todo:
        return
    todo = todo[: a.limit] if a.limit else todo
    out.mkdir(parents=True, exist_ok=True)
    git = e7.git_describe()
    from multiprocessing import Pool

    with Pool(min(a.workers, 2)) as pool:
        for row in pool.imap_unordered(l0_task, todo):
            row["git"] = git
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(f"{run_name(row['part'], row['cell'], row['D'], row['arm'], row['seed'])} collided={row['collided']} "
                  f"min_dist/d_safe={row['min_dist_over_dsafe']:.3f} wall={row['wall_s']:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------- L2
def build_cmd(task, duration: float, name: str, runs: Path) -> list[str]:
    """E7's command line for the cell and the arm's (mitigation, fallback), plus the E8 flags."""
    part, cell_key, d, arm, seed = task
    base, cap = ARMS[arm]  # an E7 arm name: e7.build_cmd turns it into --mitigation / --fallback
    frac = 0.0 if part == "D" else S2_OUTAGE_FRAC  # Part D: no random outage, the single one below instead
    cmd = e7.build_cmd(seed, base, duration, frac, name, runs, cell=CELLS[cell_key])
    if cap is not None:
        cmd += ["--margin-cap", str(cap)]
    if part == "D":
        cmd += ["--det-out-dur", str(d), "--det-out-start", str(D_START_S)]
    return cmd


def drop_audit(robots: dict, out_robot: int) -> dict:
    """tx / rx drop counts of the cut robot and of everybody else (robots' own counters, see robot_node)."""
    if out_robot < 0:
        return {}
    tx = {i: int(r["drops"][0]) for i, r in robots.items()}
    rx = {i: int(r["drops"][1]) for i, r in robots.items()}
    return dict(out_drops_tx=tx[out_robot], out_drops_rx=rx[out_robot],
                other_drops_tx=sum(v for i, v in tx.items() if i != out_robot),
                other_drops_rx=sum(v for i, v in rx.items() if i != out_robot))


def execute(task, out: Path, env, max_redo: int, keep_raw: bool) -> None:
    import json
    import shutil
    import subprocess

    part, cell_key, d, arm, seed = task
    cell = CELLS[cell_key]
    name = run_name(part, cell_key, d, arm, seed)
    mit, fb = e7.ARMS[ARMS[arm][0]]
    duration = r5.sc_duration(cell, seed)
    runs = out / "runs"
    for k in range(max_redo + 1):
        rd = runs / name
        if rd.exists():
            shutil.rmtree(rd)
        cmd = build_cmd(task, duration, name, runs)
        t = time.time()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL)
        elapsed = time.time() - t
        why, res, row = None, None, None
        try:
            run = e0.load_run(rd)
            res = e0.analyze(run)
            (rd / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
            row = e7.l2_metrics(run, res, seed, cell)
            if row["dead_links"] != 0:
                why = f"dead_links={row['dead_links']}"
            elif proc.returncode != 0:
                why = f"rc={proc.returncode}"
        except Exception as ex:
            why = f"analyze error {ex!r}"
        meta = json.loads((rd / "meta.json").read_text()) if (rd / "meta.json").exists() else {}
        print(f"{name} try{k} elapsed={elapsed:.0f}s attempts={meta.get('attempts')} "
              f"{'OK collided=%s md/dsafe=%.3f' % (row['collided'], row['min_dist'] / cell.d_safe) if why is None else 'REDO: ' + why}",
              flush=True)
        if why is None:
            ex = extra_cols(cell, part, d, arm, seed, row["min_dist"])
            row = dict(seed=seed, arm=arm, mitigation=mit, fallback=fb, **ex, **row, **drop_audit(run["robots"], ex["out_robot"]),
                       wall_s=meta.get("wall_clock_s"), discovery_s=meta.get("discovery_s"),
                       attempts=meta.get("attempts"), elapsed_s=elapsed, redo=k, git=e7.git_describe(),
                       outage_frac=0.0 if part == "D" else S2_OUTAGE_FRAC)
            e7.append_row(out / "l2_runs.csv", row)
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


def cmd_l2(a) -> None:
    out, seeds, smoke = paths_and_seeds(a)
    tasks = plan(a.part, seeds, arm_list(a), cell_list(a))
    done = done_set(out / "l2_runs.csv")
    todo = [t for t in tasks if key_of(t) not in done]
    print(f"e8 L2 part {a.part}: {len(tasks)} runs, {len(tasks) - len(todo)} done, {len(todo)} to do", flush=True)
    if a.list or not todo:
        return
    todo = todo[: a.limit] if a.limit else todo
    (out / "runs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "ros2_ws" / "src" / "mrdc_ros") + os.pathsep + env.get("PYTHONPATH", "")
    for t in todo:
        execute(t, out, env, a.max_redo, not a.drop_raw)


# ---------------------------------------------------------------------------------------- CLI
def arm_list(a):
    return a.arms.split(",") if a.arms else None


def cell_list(a):
    return a.cells.split(",") if a.cells else None


def paths_and_seeds(a):
    """-> (output dir, seeds, smoke). --seed0 (smoke) forces results/e8_smoke/; otherwise the real E8 range."""
    smoke = a.seed0 is not None
    seeds = list(range(a.seed0 if smoke else SEED0, (a.seed0 if smoke else SEED0) + a.n_seeds))
    check_seeds(seeds, smoke)
    out = Path(a.out) if a.out else ROOT / "results" / ("e8_smoke" if smoke else "e8")
    out = out if out.is_absolute() else ROOT / out
    if smoke and out.resolve() != (ROOT / "results" / "e8_smoke").resolve():
        raise RuntimeError("--seed0 (smoke) writes only to results/e8_smoke/")
    if not smoke and out.resolve() == (ROOT / "results" / "e8_smoke").resolve():
        raise RuntimeError("results/e8_smoke/ is for --seed0 smoke runs only")
    return out, seeds, smoke


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("l2", "sim"):
        p = sub.add_parser(name)
        p.add_argument("--part", required=True, choices=["D", "S"])
        p.add_argument("--out", default=None, help="default results/e8 (results/e8_smoke with --seed0)")
        p.add_argument("--n-seeds", type=int, default=N_SEEDS_FULL)
        p.add_argument("--seed0", type=int, default=None, help="SMOKE ONLY: first seed, must be a trial-used seed")
        p.add_argument("--arms", default=None, help="comma list; default the part's arms")
        p.add_argument("--cells", default=None, help="comma list (Part S cells); default all")
        p.add_argument("--list", action="store_true")
        p.add_argument("--limit", type=int, default=0, help="run only the first K runs still to do (smoke)")
    sub.choices["l2"].add_argument("--max-redo", type=int, default=5)
    sub.choices["l2"].add_argument("--drop-raw", action="store_true", help="delete robots_p*.npz after the metrics")
    sub.choices["sim"].add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    {"l2": cmd_l2, "sim": cmd_sim}[a.cmd](a)


if __name__ == "__main__":
    main()
