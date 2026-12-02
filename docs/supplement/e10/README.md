# S6 Mechanism check in simulation (Section 4.2 and Fig. 3 of the manuscript)

**Files:** [`plan-en.md`](plan-en.md) (design and criteria) and [`results-en.md`](results-en.md) (results).

Same controller code, ten warehouse robots gathering, 100 new paired starts (seeds 101000–101099), simulation only. A same-code consistency check against the earlier ROS 2 log analysis, not an independent reproduction.

| What | Where |
|---|---|
| Criteria and bands, written before the runs | `plan-en.md` §5 |
| Rule that selects the run drawn in Fig. 3, fixed before the runs (first warehouse run under equal relaxation, by seed, that ended in body contact: seed 101001) | `plan-en.md` §6; applied in `results-en.md` §4.1 |
| Full figure: the selected run with distances and constraint violation over time, and all 67 contact runs (amplification and angle) | `fig_e10_mechanism.png` / `.pdf` |
| Verdict table and arm rates | `analysis.md`, `analysis.json` |
| Notes, including what the numbers can and cannot show | `results-en.md` |

Code: `experiments/e10_run.py`, `experiments/e10_analyze.py`, `experiments/e10_figure.py`.

Terms and code names used in these files (ruler, warehouse vehicle = warehouse robot, L0 / L2, M0 / M5 / M5A / M5C): see [`../codebook.md`](../codebook.md).
