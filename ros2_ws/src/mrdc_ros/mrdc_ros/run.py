"""Launcher for one L2 run: M robot processes (no world process), results under results/ros2/<run_id>/.

  source /opt/ros/jazzy/setup.bash
  PYTHONPATH=ros2_ws/src/mrdc_ros .venv/bin/python -m mrdc_ros.run --n 5 --t-c 0.05 \
      --scenario swap --phase aligned --delta 0.01 --duration 60
  (all flags: --mitigation --fallback --outage-mean --outage-frac --d-safe --v-max --comm-radius --gamma --scenario {swap,rendezvous,crossing,
   single_through,corridors} --qos --m --phase --delta --seed --phase-seed --duration)

(or ``colcon build`` the package and use ``ros2 run mrdc_ros run``). The launcher itself does not
import rclpy; it only spawns processes sharing one ``t0`` on CLOCK_MONOTONIC (one host) and
cleans them up on exit. Wrap in ``systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import platform
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from mrdc.scenarios import SCENARIOS
from mrdc_ros.common import NS, Config

ROOT = Path(__file__).resolve().parents[4]  # repo root (ros2_ws/src/mrdc_ros/mrdc_ros/run.py)


def cpu_stat():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return sum(v), v[3] + v[4]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--t-c", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--scenario", default="swap", choices=list(SCENARIOS))
    ap.add_argument("--d-safe", type=float, default=None, help="safety distance [m] (scenario lengths scale with it)")
    ap.add_argument("--v-max", type=float, default=None, help="speed limit [m/s]")
    ap.add_argument("--comm-radius", type=float, default=None, help="communication radius [m]")
    ap.add_argument("--qos", default="RELIABLE", choices=["RELIABLE", "BEST_EFFORT"])
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--m", type=int, default=None, help="robot processes: 1 or N (default N)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--warmup", type=float, default=3.0,
                    help="seconds the offline analysis (e0_analyze) skips at the start; E4 uses a short value "
                         "because its runs are as short as the scenario (5.6 s)")
    ap.add_argument("--phase", default="random", choices=["random", "aligned"])
    ap.add_argument("--delta", type=float, default=0.01, help="aligned: compute at grid + delta [s]")
    ap.add_argument("--seed", type=int, default=0, help="scenario seed (initial jitter)")
    ap.add_argument("--phase-seed", type=int, default=None, help="seed of the random phases (default: --seed)")
    ap.add_argument("--mitigation", default="M0", choices=["M0", "M5"],
                    help="M5 = age-inflated margin + age report on the wire (E5/E6 arm of the same name)")
    ap.add_argument("--fallback", default="slack", choices=["slack", "layered", "stop"],
                    help="QP-infeasible fallback: slack = E5 path; layered / stop = E6 SafetyFilterE6")
    ap.add_argument("--outage-mean", type=float, default=0.3, help="mean outage length [s] (needs --outage-frac)")
    ap.add_argument("--outage-frac", type=float, default=0.0,
                    help="long-run outage time fraction, e.g. 0.02 (e5_channels S2 table of --seed); 0 = off")
    ap.add_argument("--margin-cap", type=float, default=None,
                    help="E8: cap [m] on the M5 age-made extra margin (M5 only; default none = uncapped)")
    ap.add_argument("--det-out-dur", type=float, default=0.0,
                    help="E8: deterministic single outage of robot seed %% n lasting this many seconds (0 = off; "
                         "exclusive with --outage-frac)")
    ap.add_argument("--det-out-start", type=float, default=8.0, help="E8: start of that outage [s since t0]")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "ros2"))
    ap.add_argument("--domain", type=int, default=91)
    ap.add_argument("--max-attempts", type=int, default=20,
                    help="restart everything when the start-up handshake fails (DDS dead link), at most this often")
    ap.add_argument("--disc-timeout", type=float, default=None,
                    help="seconds a process waits for full DDS matching (default 10 + 0.5 N)")
    ap.add_argument("--cpus", default=None, help="taskset -c list for all child processes (optional)")
    a = ap.parse_args(argv)

    m = a.n if a.m is None else a.m
    if a.phase == "aligned" and not (0 <= a.delta < a.t_c):
        sys.exit("--delta must be in [0, T_c)")
    dtag = f"d{a.delta * 1000:g}" if a.phase == "aligned" else ""
    arm = a.mitigation + ("" if a.fallback == "slack" else "-" + a.fallback) + (f"-out{a.outage_frac:g}" if a.outage_frac > 0 else "")
    run_id = a.run_id or (f"{a.scenario}_n{a.n}_tc{int(round(a.t_c * 1000))}_{a.phase}{dtag}_m{m}_{a.qos[:2]}"
                          f"_{arm}_{time.strftime('%Y%m%d-%H%M%S')}")
    outdir = Path(a.out_root) / run_id
    outdir.mkdir(parents=True, exist_ok=True)
    disc_timeout = 20 + 0.5 * a.n if a.disc_timeout is None else a.disc_timeout
    pseed = a.seed if a.phase_seed is None else a.phase_seed
    rng = np.random.default_rng(pseed + 12345)
    cfg = Config(n=a.n, scenario=a.scenario, seed=a.seed, t_c=a.t_c, gamma=a.gamma, qos=a.qos,
                 d_safe=a.d_safe, v_max=a.v_max, comm_radius=a.comm_radius, phase_seed=pseed,
                 depth=a.depth, m=m, duration=a.duration, warmup=a.warmup, phase_mode=a.phase, delta=a.delta,
                 t0_ns=0,  # set after the handshake (config.json is rewritten with the real t0)
                 phases=(rng.uniform(0, a.t_c, a.n).tolist() if a.phase == "random" else [0.0] * a.n),
                 mitigation=a.mitigation, fallback=a.fallback, outage_mean_s=a.outage_mean,
                 outage_frac=a.outage_frac, margin_cap=a.margin_cap, det_out_start=a.det_out_start,
                 det_out_dur=a.det_out_dur, outdir=str(outdir))
    cfg_path = outdir / "config.json"
    cfg.save(cfg_path)

    # ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST: single host. Fast DDS on WSL2 sometimes leaves one
    # participant permanently isolated at start-up ("dead link"); it cannot be configured away (seen in
    # the E0 stress runs), so the start-up handshake below detects it and restarts.
    env = dict(os.environ, ROS_DOMAIN_ID=str(a.domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    pre = ["taskset", "-c", a.cpus] if a.cpus else []
    ids = list(range(a.n))
    sync = outdir / "sync"
    failed = []  # one entry per restarted attempt
    procs, t0, disc_s = [], None, None
    for attempt in range(1, a.max_attempts + 1):
        shutil.rmtree(sync, ignore_errors=True)
        sync.mkdir()
        procs = []
        ts = time.monotonic()
        for g in range(m):
            grp = ids[g::m]
            procs.append(subprocess.Popen(pre + [sys.executable, "-m", "mrdc_ros.robot_node", "--config", str(cfg_path),
                                                 "--ids", ",".join(map(str, grp)),
                                                 "--out", str(outdir / f"robots_p{g}.npz"),
                                                 "--sync-dir", str(sync), "--disc-timeout", str(disc_timeout)],
                                          env=env, start_new_session=True))
        reason = None
        while reason is None:
            time.sleep(0.1)
            n_ready = len(list(sync.glob("ready_*.json")))
            if n_ready == m:
                t0 = time.monotonic_ns() + int(1.5 * NS)  # leaves time for the two hello messages
                (sync / "go.tmp").write_text(json.dumps(dict(t0_ns=t0)))
                os.replace(sync / "go.tmp", sync / "go.json")
                disc_s = time.monotonic() - ts
                break
            if list(sync.glob("fail_*.json")) or any(p.poll() is not None for p in procs) \
                    or time.monotonic() - ts > disc_timeout + 30:
                reason = "fail file" if list(sync.glob("fail_*.json")) else "process exit/timeout"
        if reason is None:
            break
        failed.append(dict(attempt=attempt, reason=reason, ready=n_ready, after_s=time.monotonic() - ts,
                           detail=[json.loads(f.read_text()) for f in sorted(sync.glob("fail_*.json"))]))
        print(f"[run] attempt {attempt}: start-up handshake failed ({reason}, {n_ready}/{m} ready) -> restart",
              file=sys.stderr, flush=True)
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        time.sleep(1.0)
    if t0 is None:
        (outdir / "meta.json").write_text(json.dumps(dict(run_id=run_id, handshake_failed=failed, attempts=a.max_attempts)))
        sys.exit("start-up handshake failed in every attempt")
    cfg.t0_ns = t0
    cfg.save(cfg_path)
    wait = disc_s
    wall0 = time.time()
    c0, la0, ru0 = cpu_stat(), os.getloadavg(), resource.getrusage(resource.RUSAGE_CHILDREN)
    rc = None
    try:
        rc = [p.wait(timeout=1.5 + a.duration + 90) for p in procs]
    except subprocess.TimeoutExpired:  # a process hung (seen once in rclpy shutdown): keep what was written
        rc = [p.poll() if p.poll() is not None else -9 for p in procs]
    finally:
        for p in procs:  # kill leftovers (own process groups only)
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
    c1, la1, ru1 = cpu_stat(), os.getloadavg(), resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.time() - wall0
    cpu_s = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)  # all robot processes
    meta = dict(run_id=run_id, wall_clock_s=wall, wait_s=wait, discovery_s=disc_s, attempts=len(failed) + 1,
                handshake_failed=failed, returncodes=rc,
                robots_cpu_s=cpu_s, robots_cpu_cores_avg=cpu_s / max(wall, 1e-9),
                cpu_busy_frac=1 - (c1[1] - c0[1]) / max(1, c1[0] - c0[0]),
                load1_start=la0[0], load1_end=la1[0], nproc=os.cpu_count(),
                rmw=os.environ.get("RMW_IMPLEMENTATION", "default"), ros_distro=os.environ.get("ROS_DISTRO"),
                python=platform.python_version(), cpus=a.cpus, argv=sys.argv[1:])
    (outdir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    if any(rc):
        sys.exit(1)


if __name__ == "__main__":
    main()
