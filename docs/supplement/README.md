# Supplementary material for "What Yields First?"

Index of the supplementary material S1–S13 cited in the paper "What Yields First? Unbounded Age-Aware Margins and
Equal Relaxation Bring Gathering Robots Closer Together" (Hao-Ting Ho, submitted to Robotics and Autonomous Systems).
S numbers follow the order of first citation in the paper. All paths are relative to the repository root.

| S | First cited in | File | Content |
|---|---|---|---|
| S1 | Section 1 | `docs/supplement/measurement/message-age.md` | Message-age measurements on ROS 2 |
| S2 | Section 2.2 | `docs/supplement/rule-and-parameters/margin-rule.md` | The four cases that define the reported age; margin rule and parameters |
| S3 | Section 2.3 | `docs/supplement/rule-and-parameters/fallback-frequency.md` | How often margin-first relaxation falls back to equal relaxation |
| S4 | Section 2.3 | `docs/supplement/precedent-code-lines.md` | Code lines in Robotarium, cbfpy and CBFkit |
| S5 | Section 2.7 | `docs/supplement/evidence/claims-ledger.md` | Claims ledger: every result of the paper that carries an evidence code (T, C, R, O, H), with its section and the files that hold its numbers (40 rows) |
| S6 | Section 4.2 | `docs/supplement/e10/` (index `README.md`; `plan-en.md`, `results-en.md`) | Mechanism check in simulation: criteria, Fig. 3 selection rule, all 67 contact runs |
| S7 | Section 5.5 | `docs/supplement/cells/robot-counts-and-formation.md` | Five and twenty robots, tight formation; power analysis |
| S8 | Section 5.7 | `docs/supplement/weight-dose-response.md` | Dose-response test on the relative weight of the added part, split-form arm |
| S9 | Section 6.2 | `docs/supplement/cells/simulation-ten-robots.md` | Ten-robot cells; threshold sweep |
| S10 | Section 6.4 | `docs/supplement/measurement/startup-difference.md` | Start-up difference between simulation and ROS 2 |
| S11 | Section 8.1 | `docs/supplement/related-work-full.md` | Full related-work text |
| S12 | Section 9.1 | `docs/supplement/evidence/controls-and-variants.md` | Controls and variants (size versus suddenness of the added distance) |
| S13 | Section 9.2 | `docs/supplement/literature-search.md` | Literature search record |

## Other files in this folder

These files are referenced by the S files above or by the scripts in `experiments/`.

| File | Content |
|---|---|
| `codebook.md` | Code names used in the experiment plans and result files (its Table S1 is a code table, not Supplementary Material S1) |
| `cells/ros2.md` | All cells: ROS 2 and agreement with simulation (Tables E6 to E9) |
| `evidence/studies.md` | The data sets (seed ranges and plan-file commits; Table C3) |
| `evidence/prespecified-tests.md` | Pre-specified tests and checks (Tables C2a to C2d) |
| `evidence/replay-variants.md` | Closed-loop replay variants on the first ROS 2 batch (Table B9) |
| `evidence/infeasibility.md` | An observation without outages: infeasible solves (Tables F1, F2) |
| `measurement/replay-equivalence.md` | Simulation replay of measured ROS 2 communication, outages off (Table A2) |
| `rule-and-parameters/parameters.md` | Parameters (Tables B3, B4) |
| `rule-and-parameters/variants.md` | The variants used for diagnosis (Table B5) |
| `figures/` | Figure files (`fig4.*`: progress of drones; `fig_mechanism_full.*`: full mechanism figure, an alternative to `e10/fig_e10_mechanism.*`, which is the figure listed under S6) |

## Notes

- Some files mention section, table and figure numbers (for example "Table B9", "Appendix D") that belong to an
  earlier draft of the paper, in which the supplementary material was an appendix with parts A to F. Use the table
  above and the titles inside each file to find the matching part of the submitted version. The titles carry the old
  labels; they correspond to the S files as follows.

| Old label in the title | File | S |
|---|---|---|
| A.1, Table A1 | `measurement/message-age.md` | S1 |
| A.2, Table A2 | `measurement/replay-equivalence.md` | - |
| A.3 | `measurement/startup-difference.md` | S10 |
| B.1, Table B1 | `rule-and-parameters/margin-rule.md` | S2 |
| Table B2 | `rule-and-parameters/fallback-frequency.md` | S3 |
| B.2, Tables B3 and B4 | `rule-and-parameters/parameters.md` | - |
| B.3, Table B5 | `rule-and-parameters/variants.md` | - |
| B.4, Table B9 | `evidence/replay-variants.md` | - |
| Tables B6, B7, B8 | `evidence/controls-and-variants.md` | S12 |
| Table C2a to C2d | `evidence/prespecified-tests.md` | - |
| Table C3 | `evidence/studies.md` | - |
| Appendix D, Table D1 | `literature-search.md` | S13 |
| E.1, Tables E1, E2, E3, E3b | `cells/robot-counts-and-formation.md` | S7 |
| E.2, Tables E4, E5 | `cells/simulation-ten-robots.md` | S9 |
| E.3, Tables E6 to E9 | `cells/ros2.md` | - |
| Appendix F, Tables F1, F2 | `evidence/infeasibility.md` | - |

  The old Table C1 (a list of results with labels) is replaced by S5. `experiments/paper_tables.py` can still
  regenerate it, but only into `tables/C1.md`; that table follows the old numbering and is not S5.
- `e10/` contains only the English versions of the plan and the results of the mechanism check.
- Run-level data are in `results/`; the plans and frozen parameters that were written before the runs are in `docs/`
  (see the "Frozen plans" section of the top-level `README.md`).
