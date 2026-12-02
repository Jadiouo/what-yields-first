"""E11b analysis, exactly as fixed in docs/e11b-plan.md (tag e11b-frozen).

Per cell: delta1 = rate(M5) - rate(w030) on E11's primary ruler; if delta1 >= 0.10, f = (M5 - split1) / delta1 and
  f <= 0.25 -> "first step is a weight effect", f >= 0.75 -> "first step is a form effect", else "both".
Paired exact McNemar (two-sided, unadjusted, descriptive) for split1 vs M5 and split1 vs w030.
Descriptive: monotonicity (largest adjacent rise <= 0.10) and shape along split1 -> 0.3 -> 0.1 -> 0.03 -> 0.01, with E11's
shape rule (total drop <= 0.10 -> no effect; largest single step >= 0.5 of the total -> threshold; else gradual).
Writes results/e11b/analysis.md and analysis.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
E11 = ROOT / "results" / "e11" / "runs.csv"
E11B = ROOT / "results" / "e11b" / "runs.csv"
CURVE = ["split1", "w030", "w010", "w003", "weighted"]


def ruler(cell: str) -> str:
    return "body_contact" if cell.startswith("amr") else "below_083"


def event(df: pd.DataFrame, cell: str) -> pd.Series:
    return (df.min_dist < 1.08) if ruler(cell) == "body_contact" else df.below_083.astype(bool)


def mcnemar(a: pd.Series, b: pd.Series) -> float:
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)


def shape(rates: list[float]) -> tuple[str, float]:
    steps = [rates[i] - rates[i + 1] for i in range(len(rates) - 1)]
    total = rates[0] - rates[-1]
    rise = max(-s for s in steps)
    if total <= 0.10:
        return "no effect", rise
    return ("threshold" if max(steps) / total >= 0.5 else "gradual"), rise


def main() -> None:
    a = pd.read_csv(E11)
    b = pd.read_csv(E11B)
    assert len(b) == 500 and set(b.arm) == {"split1"}, "E11b incomplete"
    d = pd.concat([a, b], ignore_index=True)
    out, lines = [], ["```", "E11b: split form, weight 1 (rates on E11's primary ruler; paired seeds 102000-102099)"]
    for cell, g in d.groupby("cell", sort=False):
        ev = {arm: event(x, cell).set_axis(x.seed.values) for arm, x in g.groupby("arm")}
        r = {arm: float(v.mean()) for arm, v in ev.items()}
        delta1 = r["M5"] - r["w030"]
        if delta1 >= 0.10:
            f = (r["M5"] - r["split1"]) / delta1
            verdict = "weight effect" if f <= 0.25 else "form effect" if f >= 0.75 else "both"
        else:
            f, verdict = float("nan"), "no first-step drop, not read"
        p5 = mcnemar(ev["split1"], ev["M5"])
        p3 = mcnemar(ev["split1"], ev["w030"])
        sh, rise = shape([r[k] for k in CURVE])
        row = dict(cell=cell, ruler=ruler(cell), M5=r["M5"], split1=r["split1"], w030=r["w030"], weighted=r["weighted"],
                   M5A=r["M5A"], delta1=delta1, f=f, verdict=verdict, p_split1_vs_M5=p5, p_split1_vs_w030=p3,
                   curve=[r[k] for k in CURVE], shape_from_split1=sh, largest_rise=rise, monotone=rise <= 0.10)
        out.append(row)
        lines.append(f"  {cell:22s} {row['ruler']:12s} M5 {r['M5']:.2f} split1 {r['split1']:.2f} w.3 {r['w030']:.2f} "
                     f"| delta1 {delta1:+.2f} f {f:.2f} -> {verdict} | McNemar split1-M5 p={p5:.2g}, split1-w.3 p={p3:.2g} "
                     f"| curve from split1 {' '.join(f'{x:.2f}' for x in row['curve'])} shape={sh} max rise {rise:+.2f}")
    lines.append("```")
    (E11B.parent / "analysis.md").write_text("\n".join(lines) + "\n")
    (E11B.parent / "analysis.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
