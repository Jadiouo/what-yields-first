"""E5 增補 v4：登記的所有 seeds 範圍兩兩不重疊檢查（含已用範圍）。用法：python experiments/e5_seed_check.py
範圍為閉區間 [lo, hi]。E1 校準與 E1 生產是開放式，這裡取登記的保守上界。"""
import sys
from itertools import combinations

# (名稱, lo, hi, 備註)。E2 重跑與 E4 共用 40000-40039 是既有事實，以同一列表示。
USED = [
    ("E1 production", 0, 9999, "實際只用 0-29"),
    ("E1 calibration", 10000, 19999, "開放式 CALIB_SEED0+k，保守取到 19999"),
    ("E2 batch 1", 20000, 20039, ""),
    ("E2 batch 2", 30000, 30039, ""),
    ("E2 rerun / E4", 40000, 40039, "兩者本來共用"),
    ("motivation", 50000, 50199, ""),
]
E5 = [
    ("S1 pilot", 60000, 60019, ""),
    ("S1 D calibration", 61000, 61039, ""),
    ("S1 p99 calibration", 62000, 62099, ""),
    ("S2 p99 calibration", 63000, 63199, ""),
    ("S2 D_M5 calibration", 64000, 64199, ""),
    ("S1 decision", 70000, 70199, "n = 200 固定"),
    ("S2 decision", 80000, 81499, "1500 seeds/cell"),
    ("S2 sensitivity", 82000, 82199, "200 seeds/cell"),
]


RANGES = {n: (lo, hi) for n, lo, hi, _ in USED + E5}


def overlaps():
    allr = USED + E5
    return [(a[0], b[0]) for a, b in combinations(allr, 2) if a[1] <= b[2] and b[1] <= a[2]]


def check():
    """For e5_run.py: raise if the registered ranges overlap or the registered lengths are wrong."""
    bad = overlaps()
    if bad:
        raise RuntimeError(f"E5 seed ranges overlap: {bad}")
    assert E5[6][2] - E5[6][1] + 1 == 1500 and E5[5][2] - E5[5][1] + 1 == 200


def in_range(name, seeds):
    """True if every seed lies in the registered range ``name`` (e5_run refuses anything else)."""
    lo, hi = RANGES[name]
    s = list(seeds)
    return bool(s) and min(s) >= lo and max(s) <= hi


def main():
    allr = USED + E5
    print(f"{'name':24s} {'lo':>6s} {'hi':>6s} {'n':>5s}")
    for n, lo, hi, _ in allr:
        print(f"{n:24s} {lo:6d} {hi:6d} {hi - lo + 1:5d}")
    bad = [(a[0], b[0]) for a, b in combinations(allr, 2) if a[1] <= b[2] and b[1] <= a[2]]
    # sanity: 長度符合登記
    assert E5[6][2] - E5[6][1] + 1 == 1500 and E5[5][2] - E5[5][1] + 1 == 200
    print("OVERLAPS:", bad if bad else "none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
