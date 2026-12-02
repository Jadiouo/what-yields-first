# Message age on ROS 2 (A.1, Table A1)

### A. Message age, and how closely simulation matches ROS 2

**A.1 Age on ROS 2.** The age of a message is the time from the moment the sender sampled its state to the moment the receiver uses it. We measured it with N robots (ten in the baseline cell) as separate processes on one computer, 60 s per run, five runs per cell with random control phases. The mean splits into a phase part and an extra part. The phase part is where the receiver's tick falls inside the sender's period; with random phases it averages about half a period (10.15 ms at a 20 ms period). The extra part arises when the newest message has not arrived by the tick and the receiver uses the previous one, which then is almost exactly one period older: at 20 ms the extra part is 1.43 ms on average, of which 1.19 ms is such whole-period lateness and 0.24 ms shorter lateness, and no message was lost or left unused. <!-- src: results/e3/e3_cells.csv, cell n10_tc20_mN_RE_idle, columns late_ms 0.237, tail_ms 1.194, lost_ms 0, sched_ms 0 --> In the baseline cell (ten robots, 20 ms period) the mean age is 11.58 ms, the 99th percentile 21.50 ms, which exceeds one period, and 7.2 percent of the messages used are not the newest one sent, one in fourteen; at a 50 ms period the figures are 26.57 ms and 2.8 percent, one in thirty-six (Table A1). The share of non-newest messages falls roughly in proportion to the control period (7.2, 2.8, 1.5 percent at 20, 50, 100 ms), which fits a transport window of fixed length of a few milliseconds (inference). Cells marked as overloaded could not keep their schedule (95, 87 and 86 percent of ticks completed) and do not describe normal operation; CPU load raises the non-newest share at ten robots from 7.2 to 28.6 percent. The ROS 2 experiments of the paper ran ten robots at the periods of Table 1 and kept at least 99 percent of their ticks on schedule in every run (lowest value 0.9948). <!-- src: results/e8/judgement.json validity.tick_completion_min 0.99476; E7b batch 0.99925 and E7 batch 0.99975 (from the original result reports, not distributed) -->

**Table A1.** Message age on ROS 2 in 13 settings (5 runs each, 60 s). Phase part and extra part sum to the mean; "not newest" is the share of used messages that were not the newest message already sent.

<!-- BEGIN table A1 -->
| Robots | T_c (ms) | Setting | Runs | Age mean (ms) | p50 | p99 | Phase part (ms) | Extra part (ms) | Not newest |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | baseline setting | 5 | 11.58 | 11.39 | 21.50 | 10.15 | 1.43 | 7.2% |
| 5 | 20 | - | 5 | 11.25 | 10.98 | 20.66 | 10.58 | 0.67 | 3.3% |
| 20 | 20 | overloaded | 5 | 26.77 | 24.75 | 69.07 | 11.85 | 14.92 | 57.3% |
| 10 | 50 | - | 5 | 26.57 | 26.67 | 50.91 | 25.17 | 1.41 | 2.8% |
| 10 | 100 | - | 5 | 51.81 | 52.76 | 100.66 | 50.26 | 1.55 | 1.5% |
| 10 | 20 | best-effort | 5 | 11.48 | 11.39 | 20.99 | 10.28 | 1.20 | 6.0% |
| 5 | 20 | one process | 5 | 13.09 | 11.87 | 23.10 | 10.00 | 3.09 | 15.4% |
| 10 | 20 | one process, overloaded | 5 | 34.50 | 33.34 | 52.86 | 12.72 | 21.78 | 78.9% |
| 10 | 20 | CPU load | 5 | 16.25 | 15.50 | 38.32 | 10.43 | 5.82 | 28.6% |
| 5 | 20 | CPU load | 5 | 11.46 | 11.00 | 21.63 | 10.04 | 1.41 | 7.1% |
| 20 | 20 | CPU load, overloaded | 5 | 41.01 | 37.71 | 108.81 | 13.82 | 27.20 | 76.2% |
| 20 | 50 | - | 5 | 32.55 | 32.10 | 65.24 | 25.24 | 7.32 | 14.7% |
| 20 | 50 | CPU load | 5 | 38.47 | 37.60 | 81.95 | 25.66 | 12.82 | 25.6% |

<!-- END table A1 -->
