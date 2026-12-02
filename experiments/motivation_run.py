"""Motivation experiment runner -> results/motivation/runs.csv (appended, resumable; results/ is not in git).

Sets:
  main    platform x scenario x level(ideal, ros2, wifi, roam) x 200 seeds        (8000 runs)
  tau     constant extra delay sweep, random phases, both platforms, all scenarios (100 seeds)
  fine    denser tau grid around the transition (crossing, swap), 100 seeds
  speed   AMR crossing, v_max multiplier x level                                   (100 seeds)
  gamma   AMR crossing, gamma multiplier x level                                    (100 seeds)
Usage (heavy):
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice -n 10 \
      .venv/bin/python experiments/motivation_run.py [main|tau|fine|speed|gamma ...] [--plan]
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motivation_lib import LEVELS, PLATFORMS, SCENS, run_one  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "motivation"
SEED0 = 50000
TAUS = (0, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500)


def tasks(name):
    S = lambda n: range(SEED0, SEED0 + n)
    if name == "main":
        return [(p, sc, lv, s, 1.0, 1.0) for p in PLATFORMS for sc in SCENS for lv in LEVELS for s in S(200)]
    if name == "tau":
        return [(p, sc, f"tau{t}", s, 1.0, 1.0) for p in PLATFORMS for sc in SCENS for t in TAUS for s in S(100)]
    if name == "fine":  # denser tau grid around the transition (crossing and swap only)
        ft = {"amr": (110, 120, 130, 140, 160, 170, 180, 190), "drone": (15, 20, 30, 40, 45, 55, 65, 70)}
        return [(p, sc, f"tau{t}", s, 1.0, 1.0) for p in PLATFORMS for sc in ("crossing", "swap") for t in ft[p] for s in S(100)]
    if name == "speed":
        return [("amr", "crossing", lv, s, 1.0, vm) for vm in (0.5, 0.75, 1.5, 2.0, 3.0, 4.0)
                for lv in LEVELS + ("tau100", "tau200") for s in S(100)]
    if name == "gamma":
        return [("amr", "crossing", lv, s, gm, 1.0) for gm in (0.5, 2.0) for lv in LEVELS for s in S(100)]
    raise ValueError(name)


def key(t):
    return (t[0], t[1], t[2], int(t[3]), round(t[4], 6), round(t[5], 6))


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["main", "tau", "speed", "gamma"]
    allt = [t for n in names for t in tasks(n)]
    f = OUT / "runs.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if f.exists():
        old = pd.read_csv(f)
        done = {key((r.platform, r.scenario, r.level, r.seed, r.gamma_mult, r.v_mult)) for r in old.itertuples()}
    seen, todo = set(), []
    for t in allt:  # the same run can belong to two sets (e.g. v_mult 1): do it once
        if key(t) not in done and key(t) not in seen:
            seen.add(key(t)); todo.append(t)
    print(f"{len(allt)} planned, {len(done)} done, {len(todo)} to do", flush=True)
    if "--plan" in sys.argv:
        return
    np.random.default_rng(1).shuffle(todo)
    t0, chunk = time.time(), 600
    with Pool(3) as pool:
        for i in range(0, len(todo), chunk):
            res = list(pool.imap_unordered(run_one, todo[i:i + chunk], chunksize=4))
            pd.DataFrame(res).to_csv(f, mode="a", header=not f.exists(), index=False)
            el, n = time.time() - t0, i + len(res)
            print(f"{n}/{len(todo)} {el / 60:.1f} min, eta {el / n * (len(todo) - n) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
