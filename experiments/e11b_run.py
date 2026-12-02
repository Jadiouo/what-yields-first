"""E11b: the clean start of E11's dose curve. One new arm, "split1": the same soft QP as E11's weight arms (original
rows and the age-made extra as separate rows, SafetyFilterE6 fallback="weighted"), with weight 1. Paired with E11 on the
same seeds 102000-102099 and the same five cells. Plan and criteria: docs/e11b-plan.md (tag e11b-frozen).

Usage (heavy; check free -h first):
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 .venv/bin/python experiments/e11b_run.py
Resumable: rows already in results/e11b/runs.csv are skipped.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_run as m  # noqa: E402

ARM = "split1"
OUT = m.ROOT / "results" / "e11b"
TAG = "e11b-frozen"

# register the arm inside e11_run so its build/l0_task treat it like the other weight arms (weight 1.0)
m.WEIGHTS[ARM] = 1.0
m.E6_BASE[ARM] = "M5"
m.ARMS = (ARM,)


def main() -> None:
    if subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{TAG}"], cwd=m.ROOT, capture_output=True).returncode:
        raise SystemExit(f"tag {TAG} missing: freeze docs/e11b-plan.md first")
    if subprocess.run(["git", "diff", "--quiet", TAG, "--", "experiments/e11b_run.py", "docs/e11b-plan.md", "src"],
                      cwd=m.ROOT).returncode:
        raise SystemExit("plan, runner or src differ from the frozen tag")
    avail = m.r9.mem_available_gib()
    if not avail >= m.r9.MIN_AVAILABLE_GIB:
        raise SystemExit(f"MemAvailable {avail:.1f} GiB too low")
    tasks = m.plan(m.real_seeds(), arms=(ARM,))
    done = m.done_set(OUT / "runs.csv")
    todo = [t for t in tasks if t not in done]
    print(f"e11b: {len(tasks)} runs, {len(todo)} to do", flush=True)
    if not todo:
        return
    prov = m.provenance()
    prov["e11b_tag"] = TAG
    kappa = m.lattice_kappa()
    m._run_tasks([(c, a, s, kappa) for c, a, s in todo], OUT, 2, prov, 2.0, 50)


if __name__ == "__main__":
    main()
