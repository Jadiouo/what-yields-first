# E2 選格清單與 seeds（判定資料之前凍結）

選格由 `experiments/e2_select.py` 產生（規則寫在該檔 docstring），輸出同時存 `docs/e2-cells.csv`。

## 規則

- 來源：`results/e1/cells.csv`，phase=random、τ=0 的格，E1 違規率 rate ∈ [0.2, 0.8]（共 117 個符合）。
- 每個情境最多 3 格：依 |rate − 0.5| 由小到大，同分依 (T_c, d_safe, v_max, γ)；第一輪要求同情境內 (d_safe, v_max, T_c) 格不重複、γ 彼此不同、T_c 不重複；不足 3 格時第二輪才允許 T_c 重複。
- 結果 15 格（≥ 8），涵蓋 5 個情境；T_c 涵蓋 20、50、100 ms，沒有 T_c = 10 ms（該 T_c 沒有 20–80% 的格）。
- 這 15 格**全部**進判定。E2 判定資料上 A 組的違規率只描述，不再據此剔格（20–80% 篩選已由 E1 的另一批 seeds 做完，規格要求校準與判定 seeds 不重疊）。
- 前 3 格（重估格間 SD 與格數用）：cell 0、6、12（corridors、rendezvous、swap 各一，避免前 3 格同一情境）。

## 與 E1 的 A 條件的差異

- E2 的 A 組 = E1 的 phase=random、τ=0：`Simulation(phase="random")` + `DelayChannel(0, prime_initial=True)`、同一個 `make_scenario`、N = 10、M0、linear α。**沒有相位抽法差異。**
- E1 的違規定義是 pen_max > 0.02·d_safe（n = 30 seeds 0..29）；E2 判定指標是穿透深度，違規率只報區間。選格的 rate 即此 2% 版本。
- E1 每格只有 30 seeds，所以 rate 本身有約 ±0.18 的抽樣誤差；E2 的 A 組實際違規率可能落在 20–80% 之外，照實報告。

## seeds

- E2 判定用 seeds = **20000..20039**（每格 40 個，配對：五組同 seed）。
- 不重疊檢查：E1 = 0..29，E1 校準 = 10000+（`e1_calibrate.py` 的 CALIB_SEED0，實際用到 10000 起的 10 個），a5f = 0..49；20000..20039 與三者皆不相交。

## 選格清單

| cell | scenario | d_safe | v_max | T_c (ms) | γ | E1 rate (k/n) |
|---|---|---|---|---|---|---|
| 0 | corridors | 1.0 | 0.2 | 100 | 44.0 | 0.533 (16/30) |
| 1 | corridors | 0.5 | 0.2 | 50 | 100.0 | 0.567 (17/30) |
| 2 | corridors | 0.5 | 1.0 | 20 | 60.0 | 0.333 (10/30) |
| 3 | crossing | 0.3 | 1.0 | 20 | 2.7 | 0.533 (16/30) |
| 4 | crossing | 0.5 | 0.2 | 50 | 61.0 | 0.433 (13/30) |
| 5 | crossing | 0.3 | 1.0 | 100 | 1.1 | 0.267 (8/30) |
| 6 | rendezvous | 0.5 | 1.0 | 20 | 85.0 | 0.500 (15/30) |
| 7 | rendezvous | 0.3 | 1.0 | 50 | 10.0 | 0.500 (15/30) |
| 8 | rendezvous | 0.3 | 0.5 | 100 | 4.4 | 0.467 (14/30) |
| 9 | single_through | 0.3 | 0.2 | 100 | 95.0 | 0.500 (15/30) |
| 10 | single_through | 1.0 | 0.5 | 100 | 85.0 | 0.500 (15/30) |
| 11 | single_through | 0.5 | 0.2 | 100 | 67.0 | 0.467 (14/30) |
| 12 | swap | 0.5 | 0.2 | 50 | 70.0 | 0.500 (15/30) |
| 13 | swap | 0.5 | 1.0 | 20 | 85.0 | 0.533 (16/30) |
| 14 | swap | 0.3 | 1.0 | 100 | 2.7 | 0.533 (16/30) |

## 組別定義（e2_run.py）

- A：phase=random、DelayChannel(0)。B：同步時鐘，每次取用從 U(0,T_c) 獨立重抽年齡（AgeChannel iid，a5f 的 C 組）。B2：同步、每條 link 固定、a_ji = T_c − a_ij（AgeChannel reciprocal）。B-link：同步、每條 link 固定、方向獨立（AgeChannel link，a5f 的 B 組，只當敏感度）。C（陽性對照）：同步＋每則訊息獨立 U(0,T_c) 延遲的字面版（DelayChannel + UniformIID，a5f 的 C_msg）。
- 判定界值沿用 實驗總表（未發佈） E2：深度比 [0.80, 1.25]（主）、[0.83, 1.21]（敏感度）；FRAC 1/3、1/5 敏感度由 `power_analysis.py` 的同一公式（界 = 2.44^(±FRAC) 與 2.05/3.13/2.27 的幾何平均；兩格版 1.21）推得，不依結果調整。
