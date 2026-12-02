"""E3 batch: ROS 2 information-age decomposition, one-factor-at-a-time grid + small factorial.

Runs on the quiet second machine, resumable: a run that already has a valid ``analysis.json``
(dead_links == 0) is skipped.

  source /opt/ros/jazzy/setup.bash
  .venv/bin/python experiments/e3_run.py --out results/e3 [--reps 5] [--only substr] [--list]

Baseline (the experiment plan E3: "M=N process, RELIABLE, no load"; the N and T_c baseline are
not written there, the author chose N=10, T_c=20 ms):
  N=10, T_c=20 ms, M=N, RELIABLE, random phases, no CPU load, swap scenario, gamma=1, 60 s.
One factor at a time (cell label = ``base`` or the changed factor):
  N in {5,10,20}   T_c in {20,50,100} ms   QoS in {RE,BE}   M in {1,N} (M=1 only N=5,10)   load {no,yes}
Small factorial: N in {5,20} x load {no,yes} (2^2); the "network" factor is deferred to L3
(needs chrony = sudo on the user's side).
Cells that coincide with the baseline share its runs. Per cell ``--reps`` runs, phase seed 1..reps.

Rules fixed before looking at any data:
  * every run must have dead_links == 0 (e0_analyze) and rc == 0 for all robot processes;
    otherwise the run directory is renamed ``<run>__dl<k>`` (kept as evidence) and re-run, up to
    ``--max-redo`` times; each redo is logged to <out>/redo.jsonl.
  * CPU load = 8 busy-loop python processes (same as e0_stress.py; stress-ng is not installed on the second machine).
Runs are ordered rep-major (all cells for seed 1, then seed 2, ...) so an interrupted batch has all
cells at the same depth, and slow drifts of the machine are spread over the cells.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e0 = _load("e0_analyze")
e0s = _load("e0_stress")  # reuse start_burners / stop

BASE = dict(n=10, tc=20, m="N", qos="RELIABLE", load=False)


def cell_label(c) -> str:
    m = "N" if c["m"] == "N" else str(c["m"])
    return f"n{c['n']}_tc{c['tc']}_m{m}_{c['qos'][:2]}_{'load' if c['load'] else 'idle'}"


def cells():
    """Distinct cells, each tagged with the factor(s) it belongs to (a cell can belong to several)."""
    out = {}

    def add(tag, **kw):
        c = dict(BASE, **kw)
        lab = cell_label(c)
        out.setdefault(lab, dict(c, label=lab, tags=[]))["tags"].append(tag)

    add("base")
    for n in (5, 20):
        add("N", n=n)
    for tc in (50, 100):
        add("Tc", tc=tc)
    add("QoS", qos="BEST_EFFORT")
    for n in (5, 10):
        add("M", n=n, m=1)
    add("load", load=True)
    for n in (5, 20):  # 2^2: N x load (the idle corners are the N cells above)
        add("fact", n=n, load=True)
    add("fact", n=5)
    add("fact", n=20)
    # added after the first batch (N=20 at T_c=20 ms overloads the second machine): a non-overloaded N=20 point, E0 used T_c=50
    add("N20_Tc50", n=20, tc=50)
    add("N20_Tc50", n=20, tc=50, load=True)
    return list(out.values())


def run_id(c, seed):
    return f"{c['label']}_s{seed}"


def valid(rd: Path) -> bool:
    f = rd / "analysis.json"
    if not f.exists():
        return False
    try:
        r = json.loads(f.read_text())
        return r["loss"]["dead_links"] == 0
    except Exception:
        return False


def execute(c, seed, out: Path, duration, burners, env, redo_log, max_redo):
    rid = run_id(c, seed)
    m = c["n"] if c["m"] == "N" else c["m"]
    for k in range(max_redo + 1):
        rd = out / rid
        if rd.exists():  # partial or invalid leftovers
            shutil.rmtree(rd)
        bs = e0s.start_burners(burners) if c["load"] else []
        try:
            if bs:
                time.sleep(2)
            cmd = [sys.executable, "-m", "mrdc_ros.run", "--n", str(c["n"]), "--m", str(m), "--t-c", str(c["tc"] / 1000),
                   "--scenario", "swap", "--qos", c["qos"], "--phase", "random", "--duration", str(duration),
                   "--phase-seed", str(seed), "--seed", "0", "--run-id", rid, "--out-root", str(out)]
            t = time.time()
            r = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL)
            elapsed = time.time() - t
        finally:
            e0s.stop(bs)
        why = None
        try:
            res = e0.analyze(e0.load_run(rd))
            (rd / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
            if res["loss"]["dead_links"] != 0:
                why = f"dead_links={res['loss']['dead_links']}"
            elif r.returncode != 0:
                why = f"rc={r.returncode}"
        except Exception as ex:
            why = f"analyze error {ex!r}"
        meta = json.loads((rd / "meta.json").read_text()) if (rd / "meta.json").exists() else {}
        print(f"{rid} try{k} elapsed={elapsed:.0f}s attempts={meta.get('attempts')} "
              f"{'OK' if why is None else 'REDO: ' + why}", flush=True)
        if why is None:
            (rd / "e3_info.json").write_text(json.dumps(dict(cell=c["label"], seed=seed, redo=k, elapsed_s=elapsed)))
            return
        with open(redo_log, "a") as f:
            f.write(json.dumps(dict(run=rid, try_=k, why=why, rc=r.returncode, elapsed_s=elapsed,
                                    attempts=meta.get("attempts"))) + "\n")
        shutil.move(str(rd), str(out / f"{rid}__bad{k}"))
    print(f"{rid}: gave up after {max_redo} redos", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "e3"))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--burners", type=int, default=8)
    ap.add_argument("--only", default=None, help="only cells whose label contains this text")
    ap.add_argument("--max-redo", type=int, default=5)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cs = [c for c in cells() if a.only is None or a.only in c["label"]]
    plan = [(c, s) for s in range(1, a.reps + 1) for c in cs]
    if a.list:
        for c in cs:
            print(c["label"], c["tags"])
        print(len(cs), "cells,", len(plan), "runs,", sum(valid(out / run_id(c, s)) for c, s in plan), "done")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "ros2_ws" / "src" / "mrdc_ros") + os.pathsep + env.get("PYTHONPATH", "")
    for c, s in plan:
        if valid(out / run_id(c, s)):
            continue
        execute(c, s, out, a.duration, a.burners, env, out / "redo.jsonl", a.max_redo)


if __name__ == "__main__":
    main()
