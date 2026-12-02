"""E0 stress matrix on a quiet second machine: runs mrdc_ros.run for each cell, analyses it with
e0_analyze, appends one flat row per run to <out>/summary.jsonl.

  source /opt/ros/jazzy/setup.bash
  PYTHONPATH=ros2_ws/src/mrdc_ros .venv/bin/python experiments/e0_stress.py --out results/e0_stress [--only substr] [--list]

Cells (T_c = 50 ms, swap, 60 s each):
  grid    N in {5,20} x M in {1,N} x QoS {RELIABLE,BEST_EFFORT} x phase {random, aligned(delta=10 ms)}
  load    N=20, M=N, RELIABLE, random and aligned, while CPU burners occupy ``--burners`` cores
  sweep   N=20, M=N, RELIABLE, aligned with delta in {2,5,10,20,30,40} ms
Every process this script starts (runs and burners) is killed at the end, also on Ctrl-C.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e0_analyze", ROOT / "experiments" / "e0_analyze.py")
e0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e0)


def cells():
    out = []
    for n in (5, 20):
        for m in (1, n):
            for qos in ("RELIABLE", "BEST_EFFORT"):
                for ph in ("random", "aligned"):
                    out.append(dict(tag="grid", n=n, m=m, qos=qos, phase=ph, delta=0.01, load=False))
    for ph in ("random", "aligned"):
        out.append(dict(tag="load", n=20, m=20, qos="RELIABLE", phase=ph, delta=0.01, load=True))
    for d in (0.002, 0.005, 0.010, 0.020, 0.030, 0.040):
        out.append(dict(tag="sweep", n=20, m=20, qos="RELIABLE", phase="aligned", delta=d, load=False))
    return out


def start_burners(k: int):
    """CPU burners: stress-ng if installed, else k python busy loops; own process groups."""
    if shutil.which("stress-ng"):
        return [subprocess.Popen(["stress-ng", "--cpu", str(k), "--timeout", "3600s"], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    return [subprocess.Popen([sys.executable, "-c", "while True: pass"], start_new_session=True)
            for _ in range(k)]


def stop(procs):
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "e0_stress"))
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--burners", type=int, default=8)
    ap.add_argument("--only", default=None, help="run only cells whose label contains this text")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--phase-seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=0, help="repeat a cell whose run had dead links")
    a = ap.parse_args(argv)
    todo = []
    for c in cells():
        label = (f"{c['tag']}_n{c['n']}_m{c['m']}_{c['qos'][:2]}_{c['phase']}"
                 f"{'_d%g' % (c['delta'] * 1000) if c['phase'] == 'aligned' else ''}{'_load' if c['load'] else ''}")
        if a.only is None or a.only in label:
            todo.append((label, c))
    if a.list:
        print("\n".join(l for l, _ in todo))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "ros2_ws" / "src" / "mrdc_ros") + os.pathsep + env.get("PYTHONPATH", "")
    for label, c in todo:
        for attempt in range(1 + a.retries):
            run_id = label if attempt == 0 else f"{label}_retry{attempt}"
            burners = start_burners(a.burners) if c["load"] else []
            try:
                if burners:
                    time.sleep(2)
                cmd = [sys.executable, "-m", "mrdc_ros.run", "--n", str(c["n"]), "--m", str(c["m"]), "--t-c", "0.05",
                       "--scenario", "swap", "--qos", c["qos"], "--phase", c["phase"], "--delta", str(c["delta"]),
                       "--duration", str(a.duration), "--phase-seed", str(a.phase_seed), "--run-id", run_id,
                       "--out-root", str(out)]
                t = time.time()
                r = subprocess.run(cmd, env=env)
            finally:
                stop(burners)
            row = dict(label=run_id, cell=label, attempt=attempt, tag=c["tag"], load=c["load"],
                       rc=r.returncode, elapsed_s=time.time() - t)
            try:
                res = e0.analyze(e0.load_run(out / run_id))
                (out / run_id / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
                row.update(e0.flat_summary(res))
            except Exception as ex:  # keep going: one broken cell must not lose the others
                row["error"] = repr(ex)
            with open(out / "summary.jsonl", "a") as f:
                f.write(json.dumps(row, default=float) + "\n")
            print(run_id, "rc", r.returncode, "dead_links", row.get("dead_links"), flush=True)
            if row.get("dead_links", 1) == 0:  # a run with a dead link measured a broken network: repeat it
                break


if __name__ == "__main__":
    main()
