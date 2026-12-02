# All cells: passing and gathering, ten robots in simulation (E.2, Tables E4, E5)

**E.2 Simulation of the passing and gathering scenarios, ten robots.** Table E4 gives the data behind Fig. 2: for every cell and method the share too close and the share touched in 1000 runs. Table E5 sweeps the threshold from the drone's body contact distance to the safety distance for the two gathering cells. For warehouse robots the age-aware margin is worse than the baseline at every threshold from 0.70 up and not worse below 0.60, and for drones it is worse at every threshold from 0.60 up and about equal at 0.47 (6.4 against 8.3 percent; the column is the rounded value of the drone's body contact distance, 0.14 m / 0.30 m = 0.4667, for which the shares are the 6.2 and 8.2 percent of the main text), so the direction of the effect at gathering does not depend on the choice of 83 percent; its size does for drones. <!-- src: Table E5, drone rows -->

**Table E4.** Share too close / share touched, simulation, ten robots, 1000 runs per entry.

<!-- BEGIN table E4 -->
Each entry: share too close (below 83%) / share touched; simulation, ten robots.

| Cell (1000 runs per arm) | Baseline | Age-aware | Margin-first | Stop |
|:---|:---|:---|:---|:---|
| warehouse, crossing | 24.7% / 24.8% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| warehouse, swap | 43.7% / 43.7% | 2.1% / 2.1% | 0.0% / 0.0% | 0.0% / 0.0% |
| warehouse, corridors | 24.4% / 24.4% | 0.4% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% |
| warehouse, gathering | 3.1% / 3.1% | 66.6% / 66.8% | 0.0% / 0.0% | 0.0% / 0.0% |
| drone, crossing | 41.4% / 18.6% | 17.7% / 1.2% | 1.3% / 0.8% | 0.6% / 0.2% |
| drone, swap | 24.7% / 11.7% | 18.5% / 0.5% | 0.8% / 0.3% | 0.2% / 0.1% |
| drone, corridors | 38.1% / 15.5% | 14.1% / 1.6% | 1.6% / 1.1% | 0.5% / 0.5% |
| drone, gathering | 16.0% / 8.2% | 98.3% / 6.2% | 1.1% / 0.1% | 0.0% / 0.0% |

<!-- src: experiments/paper_tables.py::table_e8_e6cells; inputs: results/e6/main_runs.csv -->
<!-- END table E4 -->

**Table E5.** Closest approach below a given fraction of the safety distance.

<!-- BEGIN table E5 -->
Share of runs whose closest approach fell below a given fraction of the safety distance (ten robots gathering, simulation, 1000 runs per arm). 0.83 is the threshold of the text; 0.47 is the drone's body contact distance rounded (0.14 m / 0.30 m = 0.4667; by that exact value the shares are 6.2% and 8.2%, the figures for touching in the text).

| Size | Arm | < 0.47 | < 0.60 | < 0.70 | < 0.83 | < 0.90 | < 0.95 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| warehouse | baseline | 0.4% | 0.6% | 1.1% | 3.1% | 6.0% | 9.6% |
| warehouse | age-aware | 0.0% | 0.2% | 14.2% | 66.6% | 85.3% | 92.7% |
| warehouse | margin-first | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.1% |
| warehouse | stop | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| drone | baseline | 8.3% | 10.3% | 12.5% | 16.0% | 27.7% | 53.5% |
| drone | age-aware | 6.4% | 25.1% | 75.1% | 98.3% | 99.6% | 99.8% |
| drone | margin-first | 0.1% | 0.4% | 0.5% | 1.1% | 5.4% | 19.1% |
| drone | stop | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

<!-- src: experiments/paper_tables.py::table_e4_threshold; inputs: results/e6/main_runs.csv -->
<!-- END table E5 -->
