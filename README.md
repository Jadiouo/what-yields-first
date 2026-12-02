# What Yields First? Code, run-level results and supplementary material

This repository holds the code, the run-level result tables and the supplementary material for the paper
"What Yields First? Unbounded Age-Aware Margins and Equal Relaxation Bring Gathering Robots Closer Together"
(Hao-Ting Ho, submitted to *Robotics and Autonomous Systems*).

## Install

Python 3.11 or newer if you install with `constraints.txt` (the pinned numpy, scipy and pandas need 3.11); Python 3.10 works without the constraints file. The versions the reported results were produced with are in `constraints.txt` (Python 3.12).

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]" -c constraints.txt
```

The core package `src/mrdc` does not import ROS 2. The ROS 2 layer (`ros2_ws/src/mrdc_ros`) is a thin wrapper that
calls the same controller code; it needs a ROS 2 Jazzy installation and is not used by the tests.

## Run the tests

```bash
.venv/bin/pytest -q                        # all tests, quiet
.venv/bin/pytest -q tests/test_graph.py    # one file
```

The suite has 698 tests. On the machine that produced the results (Python 3.12, the versions in `constraints.txt`)
697 pass and one is skipped, because it needs pilot data that is not included.

Some tests compare simulation output bit for bit with stored reference arrays: `tests/test_multirate.py` (against
`tests/data/legacy_golden.npz`) and `tests/test_e5_m0_invariance.py` (against `tests/fixtures/m0_reference.npz`) hold
the comparisons of this kind. Pinning the package versions is not enough for them on another machine: on a
GitHub-hosted Ubuntu runner with the pinned versions, 27 of these bit-for-bit tests failed. The last bits of the
floating-point results differ there; this is a difference in rounding, not a logic error. A failure in such a test on
another machine therefore does not by itself point to a problem in the code. (We did not record which 27 tests failed
on that runner.)

## Directory layout

| Path | Content |
|---|---|
| `src/mrdc/` | Core library: controllers (consensus, formation, coverage, CBF safety filters), communication channels, simulator, metrics. No ROS dependency. |
| `ros2_ws/src/mrdc_ros/` | ROS 2 package: one node per robot, calling the same `Controller.compute(self_id, self_state, neighbor_msgs, t)` as the simulator. |
| `tests/` | Unit and regression tests. |
| `experiments/` | Run and analysis scripts, one group per experiment (E0 to E11; not every experiment has its own script, for example E2 has none and E4 has only a library), plus the scripts that make the paper's figures and tables. |
| `docs/` | Plans, registrations and frozen parameters written before the runs (mostly in Chinese; see *Language* below), and `docs/supplement/` (S1 to S13, in English). |
| `results/` | Run-level tables (CSV), judgement files (JSON, Markdown) and logs. Per-tick traces and other large raw outputs are not included. |

## Reproducing the numbers in the paper

The analysis scripts read the tables in `results/` and write their judgement next to them. Run them from the
repository root, preferably on a copy of `results/`, because they overwrite the judgement files.

| Result | Input | Script |
|---|---|---|
| Main simulation study, ten robots (E6) | `results/e6/main_runs.csv` | `experiments/e6_analyze.py` |
| ROS 2 experiments and their simulation twins, E8 | `results/e8/` | `experiments/e8_analyze.py` (reads E8 only) |
| First ROS 2 batch and its repeat (E7, E7b) | `results/e7*/l2_runs.csv` | the numbers are computed by `experiments/paper_tables.py` (Tables E6 and F1 of the earlier numbering) |
| Robot counts and tight formation (E9) | `results/e9/l0_runs.csv` | `experiments/e9_analyze.py --no-git-checks` (see below) |
| Mechanism check in simulation (E10) | `results/e10/runs.csv` and the per-tick traces | `experiments/e10_analyze.py` (needs the traces, which are not included; the output is shipped as `results/e10/analysis.*`) |
| Weight dose-response (E11) and split-form arm (E11b) | `results/e11/runs.csv`, `results/e11b/runs.csv` | `experiments/e11_analyze.py --no-git-checks`, `experiments/e11b_analyze.py` |
| Discovery study (E5) | `results/e5/s2_runs.csv` | `experiments/e5_analyze.py` |
| Message-age measurements (E3) | `results/e3/e3_cells.csv` | made by `experiments/e3_analyze.py` from raw ROS 2 run directories, which are not included; the table is shipped and read by `paper_tables.py` |
| Figures | `results/` | `experiments/paper_figures.py` (writes `figures/`): Fig. 1 = `fig1_v05`, Fig. 2 = `fig2_v05`, Fig. 4 = `fig3`, Fig. 5 = `fig5_v06` (run with `--fig5`). Fig. 3 comes from `experiments/e10_figure.py`, which needs the per-tick traces that `experiments/e10_run.py` writes (1,900 runs, about 1.5 worker-hours); the finished figure is `docs/supplement/e10/fig_e10_mechanism.*`. The other outputs of the script (`fig1`, `fig2`, `fig4`) are not figures of the paper. |
| Appendix tables | `results/` | `experiments/paper_tables.py` (writes `tables/`; four tables that need unreleased summary notes and one that needs git tags are skipped with a message) |
| Share of a demanded violation borne by the original distance (Section 7.4; the script header also names Section 2.3) | none | `experiments/nested_share_check.py` |

`e9_analyze.py` and `e11_analyze.py` refuse to judge unless the freeze tags of the development repository are present
and the plan files are byte-identical to the ones the runs recorded. In this repository neither holds (see *Frozen plans*
below), so pass `--no-git-checks`: the scripts then compare against the hashes recorded in the run tables instead of the
current files and write `judgement_recomputed.json` / `analysis_recomputed.*` next to the shipped files. On the shipped
tables the recomputed judgements are identical to the shipped ones apart from the `git_checks` flag and the current
commit.

The remaining scripts (`experiments/*_run.py`) regenerate the run tables from scratch; they are heavy (hours of
compute) and are listed in the header of each script with their memory and parallelism settings. They are not meant to
be run unchanged in this repository: `e9_run.py` and `e11b_run.py` refuse to start unless the freeze tag of the
development repository (`e9-frozen`, `e11b-frozen`) exists and the plan and code match it, so in a copy you have to
commit and create that tag yourself first; `e10_run.py` and `e11_run.py` accept `--allow-dirty` to skip these checks.
The ROS 2 runners (`e3_run.py`, `e7_ros_run.py run`, `e8_run.py l2`) need ROS 2 Jazzy.

Which scripts can be re-run here (checked on a copy of this repository): `e5_analyze.py`, `e6_analyze.py`,
`e8_analyze.py` (the only difference from the shipped file is the list of re-done runs, which comes from raw run
directories), `e9_analyze.py --no-git-checks`, `e11_analyze.py --no-git-checks`, `e11b_analyze.py`, `paper_figures.py`,
`paper_tables.py` and `nested_share_check.py`. The plans mention a few exploratory and calibration scripts from early
stages (for example `e1_calibrate.py`, `e2_select.py`, `e5_power.py`, `e6_explore.py`); they are not included. In general, files that a plan or a code comment mentions but that are not in this repository (early scripts, try-out outputs such as `results/e1_calib/` or `results/power/`, internal reports and notes) were not published.

## Supplementary material

S1 to S13 are listed in [`docs/supplement/README.md`](docs/supplement/README.md).

## Frozen plans

The plans, criteria and frozen parameters of the experiments were written before the runs and were frozen in the
private development repository with git tags (`e5-impl-frozen`, `e5-analysis-frozen`, `e6-frozen`, `e9-frozen`,
`e10-frozen`, `e11-frozen`, `e11b-frozen`). That repository is not public. The plan files in `docs/` are copies in
which the role names of the AI-assisted workflow (see below) and the names of machines were reworded or removed;
numbers, criteria, tables and program logic were not changed. The same wording changes were made in code comments,
tests and result files. Because the bytes differ, the sha256 of the files here is not the one recorded in the run tables
(`plan_sha`, `frozen_sha`, `code_sha`, `analysis_sha`) or in the manifests. The table lists the sha256 of each file as
it stood in the private repository, which is the value to compare with those columns.

| File | What | Original sha256 (private repository) | Where it is recorded | Changed here |
|---|---|---|---|---|
| `docs/e9-plan.md` | robot-count and formation study (E9) | `d317bbaa1211d8fb5cc9537599179ed730ea7d69bec990da2104bce4ca1ec560` | `plan_sha` in `results/e9/l0_runs.csv`; tag `e9-frozen` | yes |
| `docs/e9-frozen.json` | E9 frozen parameters | `a3b2dee03a45e46e4839bcec3f1666b27444d65ddff0f1777210630aae81e4c7` | `frozen_sha` in the E9 and E11 run tables | no |
| `docs/e9-manifest.json` | E9 run-table manifest | `5d4e236abea8744da6968b5fa6421195a49d5d65e718caf49b63929a45d18653` | - | no |
| `docs/e10-plan.md` | mechanism check in simulation (E10) | `91245d5f015b491db7e3895c28a58cbb0577bbc2a063940c2eccff3fb11e6a05` | `plan_sha` in `results/e10/runs.csv`; tag `e10-frozen` | yes |
| `docs/e11-plan.md` | weight dose-response (E11) | `69f5df124d6ce3b5b8b7aad917610a06795ff46b79767ee604c0587466d6c848` | `plan_sha` in `results/e11/runs.csv` and `results/e11b/runs.csv`; tag `e11-frozen` | yes |
| `docs/e11-manifest.json` | E11 run-table manifest | `bb646634d5376f1d523f1b17b628f502987a27753bec1983f4493e8feef8eaf1` | - | no |
| `docs/e11b-plan.md` | split-form arm (E11b) | `9dc1cd5610c3f0131efe33e8f736388632e27a7fcfe8433265a389c02da4dfc0` | tag `e11b-frozen` | yes |
| `docs/e11b-manifest.json` | E11b run-table manifest | `45758852ef48369d1c7dcafe153ca7f0d7a36844c335bd8d1663a88d5f539865` | - | no |
| `docs/e8-plan.md` | ROS 2 mechanism and scenario check (E8) | `720bce904356e844bbec1993fd77108b0089656936d2919afd161d95e63e6adb` | - | yes |
| `docs/e7-plan.md` | first ROS 2 batch (E7) | `a8536b86d69a8bfc4717f763c4cd3bb85a356e7a521c68fc8daa929c4d780a96` | - | yes |
| `docs/e7b-plan.md` | outages-off control and repeat (E7b) | `b88d4a8d5f5ab9249cd7365d00fb3d2b2907b8418f6bf99cccbeb3dc8f5df09f` | - | yes |
| `docs/e6-registration.md` | repair variants (E6) | `08edc44d47dabc71b8dfe241c27ebc54ab90ecfbed84985ba52967e9bef3e5c7` | tag `e6-frozen` | yes |
| `docs/e6-frozen-params.json` | E6 frozen parameters | `5b627f3c88db894e8049f328ce3c62fcd747c412f52f8afeb1e4cc564878ffa6` | tag `e6-frozen` | yes |
| `docs/e5-additions-draft.md` | E5 additions (v4) | `66aa9c628e1be59c15ac0aebb5d483b61fc44b6eb6b0f85ac8b7f5a49761c244` | tags `e5-impl-frozen`, `e5-analysis-frozen` | yes |
| `docs/e5-frozen-params.json` | E5 frozen parameters | `d6e69486f9a90e2d41d7c1d7593c0cb57e24ce0be14addd64bc07f9e539ba486` | tag `e5-analysis-frozen` | no |
| `docs/e1-frozen.md` | E1 frozen design | `25b7d3a607e23653f88b6b8063459974dc7499352bacc625a6853fa0ea9f2fa5` | - | yes |
| `docs/e1-stage2-registration.md` | E1 stage-2 registration | `3b57f6a16b6c33d2963d7ef4e92320a761d32cd0e68908bc805e80285bd770cf` | - | yes |
| `docs/e2-cells.md` | E2 cell selection | `94d627d578d8c129d0754d7ad75d667b6d891fd4811b3a8fd30da42cdd04ff8e` | - | yes |
| `docs/e2-cells.csv` | E2 cell list | `d1a6096663645c584c801a1004bb110418fdb324ebd603b509d975a8895b786f` | - | no |
| `docs/e2-rerun-registration.md` | E2 rerun registration | `ad431d0d5b4035b7e4be01a8d331690574db2781f54124103452c9498df2c62f` | - | yes |
| `docs/e2-rerun-cells.md` | E2 rerun cell selection | `05e8c992081e8faa88b7818202d07634de5e63f3b4c7bbb11f765610c4e61dbc` | - | no |
| `docs/e2-rerun-cells.csv` | E2 rerun cell list | `0be0130922ad48b8ae9f26901f3bbd79e95943ea210edfeefa989330eba067fb` | - | no |
| `docs/e2-rerun-cells-screen.csv` | E2 rerun screening list | `f603e95cd4786f306f1b79aaa3df0594c095d126ff516670c14b3035c74815a4` | - | no |
| `docs/trace-format.md` | trace file format | `d1cf3cc2551b467ff1cb9dfb6ee35e2de38256c674f86275e47f1f22cbbbad9c` | - | yes |

The plans were written in an AI-assisted workflow (see *Use of AI*). In them, "AI review" (Chinese: AI 審查) means an
adversarial review by a separate Claude instance; it is not an external human review. A plan that says only "review"
(審查) refers to the same kind of review, except where it says that the author reviews (作者審查). Decisions recorded
as the author's ("決定", "decided by the author") include decisions that were proposed within that workflow and then
approved by the author. The words "an internal pre-submission AI review" in `docs/supplement/e10/plan-en.md`,
`docs/e10-plan.md` and `docs/e11-plan.md` refer to such an AI review and not to journal reviewers; the directory name
`experiments/redteam_e7/` is the original name of the script written for the AI review of the first ROS 2 batch.
The status lines in the titles of some plans (for example "not yet frozen", "draft") are the state at the time of
writing, before the freeze; `docs/e5-additions-draft.md` keeps its file name because code and tests refer to it.

The `git` and `git_head` columns of the run tables, and commit hashes quoted in some plan and supplement files, refer
to commits of the private development repository and cannot be looked up here. The `git` column of `results/e9/l0_runs.csv` and `results/e10/runs.csv` is the output of `git describe` in that repository at the time of the run, which names the nearest tag that `git describe` considers and need not be the freeze tag of the experiment; the freeze tags are listed above and the plan hashes in the `plan_sha` columns identify the plan files. The `code_sha` and `analysis_sha`
columns hash the code as it was when the runs were made; the code in this repository differs from that in comments,
docstrings and error messages, and in the output paths of `paper_figures.py` and `paper_tables.py` (which also skip the
tables that need unreleased inputs) and the way `e9_analyze.py` and `e11_analyze.py` store the manifest path (relative
to the repository root instead of absolute) and accept `--no-git-checks`.

## Language

The plans, registrations and frozen parameters in `docs/` are mostly in Chinese. They are the original records, written
and frozen before the runs, and translating them would change the text that was hashed, so they are kept as they are;
the English plan and results of the mechanism check (E10) are in `docs/supplement/e10/`. Some result and judgement files
contain Chinese sentences: `results/e9/judgement.json`, `results/e11/analysis.*` and the reports that `e5_analyze.py`
and `e6_analyze.py` write (the sentences are templates written into the plans in advance; the numeric fields do not
depend on the language). `e5_analyze.py` and `e6_analyze.py` each take four to five minutes and write a Markdown
report that is not included here. The supplementary material S1 to S13 is entirely in English.

## License

MIT, see `LICENSE`. The installed dependencies have their own licenses: `quadprog` (the default quadratic-program
solver) is GPLv2+ and `qpsolvers` is LGPLv3. They are installed as dependencies, not distributed with this repository;
`osqp` can be used instead of `quadprog` (results differ at about the 1e-6 level, see `src/mrdc/controllers/cbf.py`).

## Use of AI

The code was written, and the experiments and analyses were run, with the assistance of Claude Opus 5.5 and Claude
Fable 5.2 (Anthropic); all reported numbers were checked against the analysis output. Section 2.5 of the paper
describes this. The text of the supplementary material and of the experiment plans was also drafted with AI
assistance and reviewed and approved by the author; the adversarial reviews recorded in the plans ("AI review") were
done by separate Claude instances, not by external human reviewers (see *Frozen plans*).
