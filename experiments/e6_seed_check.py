"""E6 登記的 seeds 範圍檢查：與先前所有範圍（E1、E2、E4、動機、E5 全部、E6 探索）兩兩不重疊。
用法：python experiments/e6_seed_check.py。範圍為閉區間 [lo, hi]。e6_run.py 啟動時呼叫 check()，
並用 in_range() 拒絕範圍外的 seeds。"""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_seed_check as E5SC  # noqa: E402

# E5 以前（含 E5 校準、判定、敏感度）的範圍，直接沿用 e5_seed_check 的登記，不重抄數字。
PRIOR = list(E5SC.USED) + list(E5SC.E5)
# E6 探索（已看過資料，只用來設計 E6）。實際用過的 seeds：round 1 = 90000-90149（diag 90000-90049、proto 90050-90149），
# round 2 = 92000-92049。90150-90199 尚未使用，留給 E6 pilot（只驗證程式能跑完、估耗時，不用於任何判定）。
EXPLORE = [
    ("E6 exploration r1", 90000, 90149, "已用（探索期資料未發佈）"),
    ("E6 exploration r2", 92000, 92049, "已用（探索期資料未發佈）"),
]
E6 = [
    ("E6 pilot", 90150, 90199, "不用於判定；每格 <= 10 seeds"),
    ("E6 decision", 93000, 93999, "1000 seeds/cell，配對"),
    ("E6 sensitivity", 94000, 94199, "200 seeds/cell，dur1000 與 pos"),
]
ALL = PRIOR + EXPLORE + E6
RANGES = {n: (lo, hi) for n, lo, hi, _ in ALL}


def overlaps():
    return [(a[0], b[0]) for a, b in combinations(ALL, 2) if a[1] <= b[2] and b[1] <= a[2]]


def check():
    """Raise if any registered range overlaps another, or a registered length is wrong."""
    bad = overlaps()
    if bad:
        raise RuntimeError(f"E6 seed ranges overlap: {bad}")
    assert RANGES["E6 decision"][1] - RANGES["E6 decision"][0] + 1 == 1000
    assert RANGES["E6 sensitivity"][1] - RANGES["E6 sensitivity"][0] + 1 == 200


def in_range(name, seeds):
    """True if every seed lies inside the registered range ``name`` (e6_run refuses anything else)."""
    lo, hi = RANGES[name]
    s = list(seeds)
    return bool(s) and min(s) >= lo and max(s) <= hi


def main():
    print(f"{'name':24s} {'lo':>6s} {'hi':>6s} {'n':>5s}")
    for n, lo, hi, _ in ALL:
        print(f"{n:24s} {lo:6d} {hi:6d} {hi - lo + 1:5d}")
    bad = overlaps()
    check()
    print("OVERLAPS:", bad if bad else "none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
