# E6 事先登記（草稿，待作者審查後 commit 並打 tag `e6-frozen`）：修補 M5／M6 的「無解 → 全列 slack」失效

依據：E5 結果報告（E5 判定與 §6.5 機制；未發佈）、開發日誌「2026-10-24 E6 修補」（未發佈）、E6 文獻定位筆記（未發佈）、AI 審查意見、E5 格式與統計做法 `docs/e5-additions-draft.md`（v4＋v4.1）。凍結參數：`docs/e6-frozen-params.json`。程式：`experiments/e6_run.py`、`e6_analyze.py`、`e6_seed_check.py`、`src/mrdc/controllers/cbf_e6.py`；測試：`tests/test_e6_*.py`、`tests/test_cbf_e6.py`。標「推論」者未經資料驗證。

**狀態**：本檔與程式在 commit 前沒有任何判定資料（判定 seeds 93000–94199 一個都沒跑）。

## 0. 動機

E5 的判定結果發現：M5（依年齡放大餘裕）在 `rendezvous` 兩格的碰撞率比 M0 高很多（amr-rendezvous 0.677 對 0.044；drone-rendezvous M5 0.066 對 M0 0.101 則沒有），M6 單獨使用在 rendezvous 兩格幾乎全部碰撞。探索（seeds 90000–90149、92000–92049，只用來設計 E6）顯示的機制：

- M5 的 32 個碰撞 run，碰撞前 300 ms 內都有 QP 無解；其中 98% 的事件，只看原始 d_safe 的列時是可滿足的，也就是說**無解是 margin 膨脹造成的**。
- 原本的 slack 備援（cbf.py）對「全部列」做最小平方折衷，把年齡造成的額外 margin 與真正的 d_safe 同等看待，結果把機器人推向某個真實鄰居。
- 修補 A（`layered`）：QP 無解時，原始 d_safe 的列保持為硬約束，只有年齡多加的 margin 可以放鬆（slack）；若連 d_safe 列都無解，才退回全列 slack。修補 C（`stop`）：無解時輸出 u = 0。

**宣稱範圍（來自文獻定位）**：A 是已知的「優先順序／階層式約束放鬆」的特例（最接近：Lee, Kim, Ames 2023），E6 **不宣稱 A 的新穎性**。可以宣稱的只有兩點：(1) 失效模式本身（年齡膨脹 margin 的 CBF-QP 在長斷線下無解，原始 slack 備援反而撞向真實鄰居）；(2) 套用 A 之後在這組情境的實證結果。

E6 同時是對 E5 失效的**獨立重現**：新的 seeds，不與 E5 S2 的 seeds 配對。

## 1. 登記前看過的東西（如實列出）

1. **E5 的全部判定資料與報告**：S1（70000–70199）、S2（80000–81499）、S2 敏感度（82000–82199）及其所有逐格數字、§6.5 機制。E6 的格、參數、斷線模型與 E5 S2 相同，所以設計者知道這些格上 M0、M5、M6 的碰撞率與進度。
2. **探索 round 1**（seeds 90000–90149；diag 90000–90049、proto 90050–90149，n = 100／格，資料未發佈）：機制診斷與四個原型比較。看到的重點：amr-rendezvous M5 orig 碰撞率 0.61，A／B／C 皆 0；dur1000 orig 0.72，A／B／C 皆 0（D 0.06）；B 會讓 crossing 的 M5 變差（0 → 0.17）、drone-swap 變差（0.01 → 0.09），因此淘汰 B 與 D；A 套在 M0 上的摘要統計與 orig 相同；M6 與 M5+M6 套 A 或 C 後碰撞率為 0（n = 50）。
3. **探索 round 2**（seeds 92000–92049，n = 50；資料未發佈）：`round2_main` 為 **5 格**（amr-corridors、amr-swap、drone-corridors、drone-crossing、drone-rendezvous）× 8 種臂／原型（M0 orig／C；M5 orig／A／AB／C；M5+M6 A；M6 A），主通道設定；`round2_dur1000` **只有 amr-rendezvous 與 amr-corridors 兩格**，且只有 M0 與 M5 各含 orig／A／C 原型（沒有 M6 系列）。看到的重點：A 沒有讓這些格的碰撞率變差（0–0.02）；進度代價只出現在 drone-rendezvous（M5+A 的 P 0.45、M0 0.70、M5 orig 0.30，即 M5+A 對 M0 約 **−0.25**）；C 的碰撞率和 A 一樣低，但 drone 格比較容易停滯（drone-rendezvous stall 0.44，A 是 0.07）；M5+A 退回全列 slack 只在 1 個 run 發生 1 次。估計配對樣本量要 ≥ 600 seeds／格。amr-crossing、drone-swap 沒有 round 2 資料（round 1 的 proto 有 amr-crossing 與 drone-swap 的部分臂）。
4. **文獻定位**（`e6-lit.md`）與 **AI 審查**（刪 M0+A 臂、加 M0+C 臂、A vs C 改為描述、補 H1 對 M0 的比較、記錄 layered 退回次數）。
5. **Pilot**（seeds 90150–90159，每格 10 seeds × 7 臂，共 560 run，只驗證程式能跑完與估耗時，**不用於任何判定、不據此改任何規則**）。設計者看過其摘要：8 格平均碰撞率 M0 0.238、M0+C 0.238、M5 0.100、M5+A 0.000、M5+C 0.012、M6+A 0.000、M5+M6+A 0.038；M5+A 退回全列 slack 1 次、M6+A 26 次；pilot 的 8 格合併進度護欄點估計 M5+A −1.4 pp（下界 −4.8 pp，n = 10 沒有意義）。
6. **不變性檢查**（§9）的結果。

沒有看過：任何 seeds 93000–94199 的資料。

## 2. 臂（7）

margin 規則與 E5 完全相同（M5：`d_safe + v_max (A_ij + A_ji_eff)`；M6：A_ij > A_max 的鄰居改成單邊鬼影列；M5+M6：該鄰居只留 M6 列），A_max = 2T_c，A_cap = 5A_max（`e5_run.a_max_of`／`a_cap_of`）。臂只差在**無解時的備援**：

| 臂 | margin | 無解時 | 程式路徑 |
|---|---|---|---|
| M0 | M0 | 全列 slack（原本） | E5 原樣（未動的 `SafetyFilter`） |
| M0+C | M0 | stop（u = 0） | `SafetyFilterE6(fallback="stop")` |
| M5 | M5 | 全列 slack（原本） | E5 原樣 |
| M5+A | M5 | layered | `SafetyFilterE6(fallback="layered")` |
| M5+C | M5 | stop | `SafetyFilterE6(fallback="stop")` |
| M6+A | M6 | layered | 同上 |
| M5+M6+A | M5+M6 | layered | 同上 |

- 「M5 orig」就是 `cbf.py` 原本的 slack 路徑；M0 與 M5 兩臂**不經過任何 E6 新程式**，不變性檢查（§9）要證明它們的輸出與 E5 S2 的對應列逐欄一致。
- **layered 對 M6 的細節（照實寫，程式不改）**：`_layers` 的 base 層是**所有鄰居**的雙邊列、半徑為完整 d_safe；M6 鬼影（`one_sided`）列與 M5 的放大列一同被歸入「可放鬆層」。因此 M6+A 與 M5+M6+A 中，被 M6 當鬼影的鄰居除了單邊鬼影列（可放鬆）之外，還多一條 d_safe 雙邊硬列，比 M6 單獨使用時更嚴。
- 沒有 M0+A 臂：A 在 M0 上必然走原路徑（M0 沒有年齡膨脹），等於恆真（AI 審查採納）。
- **計數方式（所有臂一致）**：`n_infeasible` = 該次 `compute()` 的硬 QP 無解（或求解器失敗）的次數，每個機器人每個控制步最多算 1 次，**與備援種類無關**；備援本身再失敗不另計。`n_layer_slack` = layered 的備援自己也無解、退回全列 slack 的次數（非 layered 臂恆為 0）。測試 `test_every_fallback_counts_the_same_hard_qp_infeasibility`、`test_e6_logging_path_counts_and_trajectory_equal_the_original_path_in_a_real_run` 驗證。探索期曾懷疑計數不一致，經檢查為軌跡差異（不同備援改變之後的軌跡），不是計數問題。注意：不同備援會改變之後的軌跡，所以整個 run 的 `n_infeasible` 在臂之間本來就不同；一致的是**定義**。無解率 = Σ n_infeasible／Σ n_solves。

## 3. 格與通道

E5 S2 的 8 格（2 平台 × 4 情境：crossing、swap、corridors、rendezvous），n = 10 台，情境、平台參數（d_safe、v_max、T_c、γ、r_body、margin）、duration、斷線模型（`make_s2_channel` 主通道設定）**與 `e5_run.py` 完全相同**（E6 程式直接 import `e5_run`，不重寫）。**配對**：同 seed 的 7 個臂共用同一組通道實現（斷線表由 seed 的 SeedSequence 子流產生，與臂無關）。

## 4. Seeds

| 用途 | seeds | 每格 | 使用 |
|---|---|---|---|
| 主判定 | 93000–93999 | 1000（配對） | 判定 |
| 敏感度 | 94000–94199 | 200 | 只描述；變體 dur1000（平均斷線長度 1000 ms）與 pos（位置相關斷線） |
| pilot | 90150–90159（範圍 90150–90199） | ≤ 10 | 不用於判定 |

`experiments/e6_seed_check.py` 檢查並在 `e6_run.py` 啟動時強制：(a) 與所有先前範圍兩兩不重疊——E1 0–29（保守取 0–9999）、E1 校準 10000–19999、E2 20000–20039、30000–30039、E2 重跑／E4 40000–40039、動機 50000–50199、E5 pilot 60000–60019、E5 校準 61000–64199 各段、E5 S1 70000–70199、S2 80000–81499、敏感度 82000–82199、E6 探索 90000–90149 與 92000–92049；(b) 每個 set 拒絕範圍外的 seeds。實跑輸出 `OVERLAPS: none`。

**pos 變體的配對只是近似**：`OutagePositional` 的亂數仍是依 seed 預先抽好、與臂無關，但「機器人位置決定哪些亂數算斷線開始」，位置依賴軌跡，所以同 seed 的各臂在 pos 變體下**不共用同一組斷線事件**（`src/mrdc/e5_channels.py` 檔頭明載），只在亂數層級配對。pos 變體的配對差因此比 main／dur1000 吵，敏感度段只描述。

## 5. 指標

主要結果：**碰撞率**（`collided` = 最小中心距 < 2·r_body，與 E5 S2 完全相同的定義；每個 run 都有值，沒有排除）。進度 P（`e1_run.progress`，碰撞時凍結在碰撞瞬間，同 E5）。其他描述指標：stall（`stall_frac`：碰撞前或結束前，速度 < 5% v_max 的機器人-步比例；有限差分）、clean（`reach` 且未碰撞，同 E5）、無解率、n_layer_slack。

## 6. 統計與 Holm 家族

統計沿用 E5（直接 import `e5_analyze` 的 `boot`、`build_paired`、`holm`，該檔未動）：對每個比較取**配對碰撞率差**（同 seed 同時含兩臂），跨格**等權**合併；p 值為**配對 studentized bootstrap**（在每格內重抽 seeds，同 seed 的所有臂一起抽；B = 100 000，固定 numpy seed 20261024；p = t* 比 t_obs 更偏向 H1 的比例，不加 +1）。單尾 95% 界用同一個 bootstrap（上界 = θ − q05(t*)·SE，下界 = θ − q95(t*)·SE）。

**Holm 家族（α = 0.05，6 項；第 k 小的 p 對 0.05／(6 − k + 1)）**：

| 項 | 檢定 | 格（等權合併） | H0 → H1 |
|---|---|---|---|
| H1a | M5+A 碰撞率 < M5 | rendezvous 2 格 | 差 ≥ 0 → 差 < 0 |
| H1b | M5+C 碰撞率 < M5 | rendezvous 2 格 | 同上 |
| H2a | M5+A 對 M5 非劣 | 其餘 6 格 | 差 ≥ +1 pp → 差 < +1 pp |
| H2b | M5+C 對 M5 非劣 | 其餘 6 格 | 同上 |
| H3a | M5+A 碰撞率 < M0 | 全部 8 格 | 差 ≥ 0 → 差 < 0 |
| H3b | M5+C 碰撞率 < M0 | 全部 8 格 | 同上 |

- 非劣的 p 值：H0「差 ≥ 0.01」，p = t* ≤ (θ − 0.01)／SE 的比例；等價於「差的單尾 95% 上界 ≤ +1 pp」在 5% 水準。**+1 pp 是無資料依據的約定。**
- **SE = 0**（兩臂在所有 seeds 完全相同）：H1／H3 的 p = 1，不拒絕，判定「不確定」（差 > 0 則「較差」）；H2 的 p = 0（差 0 < +1 pp），通過。程式 `boot` 與 `p_noninferior` 照此處理，有測試。
- 通過 = Holm 逐步拒絕。沒通過的項仍留在家族裡（門檻不放寬）。

**判定措辭（事先寫死）**：
- H1／H3 通過 → 「在這組情境與斷線模型下，碰撞率顯著較低」；未通過但差的單尾 95% 下界 > 0 → 「較差（描述）」；其餘 → 「不確定」。
- H2 通過 → 「6 格等權合併平均的碰撞率差未超過 +1 pp」；未通過 → 「非劣未成立」（**不得**寫成「有退步」或「沒退步」）。**H2 只約束 6 格的平均**：單格最多可能退步約 6 pp 而合併平均仍在 +1 pp 以內通過（AI 審查模擬），所以報告必須並列 M5+A − M5、M5+C − M5 的逐格差與單尾 95% 上界（描述），不得把 H2 寫成「每一格都不退步」。
- **H3 通過但進度護欄（§7）沒過 → 措辭必須加「以進度換得」**（例：「M5+C 碰撞率低於 M0，但是以進度換得」）。
- 所有結論只能寫「在這些場景、這些斷線模型下」。H1 的 rendezvous 兩格效應大小差很多，合併後的差主要由 amr-rendezvous 貢獻，報告須並列逐格差。

## 7. 進度護欄（家族外的條件）

沿用 E5 的 −5 pp，但**改用不受碰撞凍結影響的版本**：M5+A 與 M5+C 各自對 M0，只取**該格兩臂都沒碰撞的 seeds**（配對）上的進度差 P(臂) − P(M0)，各格內平均後 **8 格等權合併**，**單尾 95% 下界 ≥ −5 pp** 才算「沒有以進度換得」。護欄只影響 H3 的措辭，不改任何 p 值。

- **樣本不足**：某格兩臂都沒碰撞的 seeds < 50 時，該格護欄標「樣本不足」，照實報告，不納入合併（合併只用有足夠樣本的格）。
- **逐格報告為必要項**：列出各格的 P 差、單尾 95% 下界與可用 seed 數，標出下界 < −5 pp 的格（描述，**不改規則**）。
- **描述用**：原本「全部 seed」的 8 格合併 P 差仍報告，但不用於規則。為什麼改：P 在碰撞時凍結，M0 碰撞率約 0.18，其 P 被自己的碰撞壓低，全部 seed 的差會偏向對不碰撞的臂有利；只取兩臂都沒碰撞的 seed 排除了這個偏向（代價：選擇性——挑掉的 seed 是較難的 seed，所以護欄衡量的是「在容易的 seed 上有沒有變慢」，見 §12）。
- **事先寫明**：探索中 drone-rendezvous 的 M5+A 對 M0 約 **−0.25** 的進度差，預期該格會被標記；**pooled 護欄可能因 drone-rendezvous 而不過**（若不過，H3 要寫「以進度換得」）。照實報告，不改規則、不排除該格；單格被標記不會單獨使 H3 變成「以進度換得」。

## 8. 只描述的項目（不進家族、不做假設檢定）

1. A vs C：M5+A 與 M5+C 的碰撞率、P、stall、clean（8 格合併差＋90% 區間＋逐格表）。
2. M6+A、M5+M6+A 相對 M5+A（同上四指標）。
3. M0+C vs M0（同上）：預期兩者幾乎相同（M0 的無解多是症狀，見探索）。
4. 敏感度兩變體（dur1000、pos）：各臂逐格碰撞率；M5+A − M5、M5+C − M5、M5+A − M0、M5+A − M5+C 的 8 格合併差。
5. layered → 全列 slack 的次數與比例（每臂總數、佔無解次數的比例、有發生的 run 數、逐格）。
6. 無解率（逐臂逐格）、各臂逐格碰撞率與進度。

7. **M5+A、M5+C、M0+C 對 M0 的完整描述表**：collided／P／clean／stall，8 格逐格（臂／M0 兩個值）＋合併差。
8. **「難 seed」表**：在 M0 碰撞的 seeds 上，各臂的 clean 率、碰撞率、stall、P（逐格與等權合併）。理由：進度護欄（只取兩臂都沒碰撞的 seeds）與 H3 都看不到「原本會碰撞的 seed 被變成停住」；這張表與第 7 項是看這件事的地方。
9. H2 逐格差與單尾 95% 上界（§6）。
10. M5 − M0（8 格合併與逐格：collided、P、clean、stall）。歸因於修補要看 H1／H2；H3 只說相對 M0 的整體水準。
11. **stall 的解讀**：stall 包含「抵達目標後靜止」，必須與 clean／reach 一起讀，不單獨解讀。

區間為 90% 雙側（= 兩個單尾 95% 界），B = 20 000。A vs C 的非劣／等價檢定留給補完探索後另案（不在本次登記）。

## 9. 不變性檢查（開跑前必做）

E6 程式的 M0 與 M5 臂，在 E5 S2 的 seeds（80000、80500、81499）× 8 格，以及 E5 S2 敏感度的 dur1000（seed 82000）與 pos（seed 82199）變體 × 8 格上重算，輸出必須與 `results/e5/s2_runs.csv`、`results/e5/s2sens_runs.csv` 對應列**逐欄一致**（`E5_COLUMNS` 全部欄位，排除 `wall_s`、`git`；浮點以 `float_precision="round_trip"` 讀入後**逐位元相等**，NaN 視為相等）。指令：`.venv/bin/python experiments/e6_run.py invariance --workers 2`，結果寫入 `results/e6/invariance.json`，不通過則 exit 1。

**實跑結果（草稿階段，工作樹含未 commit 的 E6 檔案，`git describe` = `e5-analysis-frozen-5-gc9935d9-dirty`）**：main 8 格 × 3 seeds × 2 臂 = 48 列，加 dur1000 與 pos 各 8 格 × 1 seed × 2 臂 = 32 列，共 **80 列，不一致 0**，通過。commit 並打 tag 後須在 tag 版本再跑一次（約 50 秒）並把結果補進開發日誌（未發佈）；跑 `main` 之前不通過就停下回報。另有單元測試 `test_M0_and_M5_rows_equal_E5_run_arm_columns_exactly`（同一 run 的 E6 列與 `e5_run.run_arm` 逐欄一致）。

## 10. 執行與停止規則

- 指令：`e6_run.py main`（8 000 task × 7 臂 = 56 000 run，每個 task 另算一次 M0／原始 d_safe／零年齡的參考進度 P_ref）、`e6_run.py sens`（3 200 task × 7 = 22 400 run）。續跑與 chunk 寫入同 E5；已寫入的 (格, 變體, 臂, seed) 不重算。**程序被殺或當機後繼續跑未完成的 task 不算「重跑」**（種子決定、結果相同），但必須在結果報告中記錄發生了幾次、哪些 task；已完成的列不重算、不丟棄。
- 完整性：分析程式在每格每臂不足 1000 個 seeds、seeds 不一致、有重複列、或 seeds 不在登記範圍時，輸出標明「不是判定」。
- **不依結果改格、seeds、界值（+1 pp、−5 pp）、臂、家族、B、bootstrap seed；不重跑；不追加 seeds。** 看到結果後想改的東西，只能另開新登記與新 seeds。
- 若不變性檢查失敗：停下，回報作者，不跑判定。
- 硬體：結果不依機器而變。主電腦 2 worker（`systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice -n 10`）與第二台電腦 10 worker（`ulimit -v`）的分工由作者決定；分機器跑之前，跨機器抽樣逐位元比對（至少各一個 task：amr-rendezvous 與 drone-rendezvous、含 M5+A 與 M6+A 兩臂；敏感度含 dur1000 與 pos 各一個），不一致就停。
- 凍結範圍：自 tag `e6-frozen` 起，`src/` 全部與 `experiments/e1_run.py`、`experiments/e5_*.py`、`experiments/e6_*.py`（**`e6_explore.py` 除外**，它只用於探索，不參與判定）不得有 diff；檢查：`git diff e6-frozen -- src experiments/e1_run.py experiments/e5_*.py $(ls experiments/e6_*.py | grep -v e6_explore)` 為空。另外 `src/mrdc/controllers/cbf.py`、`experiments/e5_*.py` 自 `e5-analysis-frozen` 起也必須無 diff。

## 11. 耗時（pilot 實測，主電腦 2 worker，閒置時段）

32 task（每格 4 seeds，224 run）用 2.2 分鐘 → 每 task 約 8.3 worker-秒（含 P_ref）。推估：main 8 000 task ≈ 18.3 worker-小時（主電腦 2 worker 約 9.2 小時；第二台電腦 10 worker 約 1.8 小時）；sens 3 200 task ≈ 7.3 worker-小時（2 worker 約 3.7 小時；10 worker 約 0.7 小時）。主電腦負載高時會更久。

## 12. 已知弱點與預期（事先寫下，不改規則）

1. **H1 幾乎必過**。探索中 amr-rendezvous 的 M5 0.61 對 M5+A 0，合併後差約 −30 pp、n = 1000 的 SE 約 1–2 pp。H1 主要是「獨立重現 E5 的失效與修補效果」，資訊量低。
2. **H3 幾乎必過**（M0 在 8 格的碰撞率約 0.18，M5+A、M5+C 探索中接近 0）；但「碰撞率低於 M0」不能單獨說明好壞——要看 §7 護欄與 stall。
3. **H2 可能過，但不確定**：探索 n = 50 的格上 M5 與 M5+A 都在 0–0.02，差接近 0；H2 的風險是某一格 A 引入少量碰撞，其餘 6 格合併的單尾 95% 上界剛好跨過 +1 pp。+1 pp 是無依據的約定。
4. **進度護欄有可能不過**：drone-rendezvous 單格約 −25 pp，除以 8 格約 −3 pp，再加上其他格的差與抽樣誤差，pooled 下界可能接近 −5 pp。若不過，H3a 要寫「以進度換得」。逐格表必然會標記 drone-rendezvous。
5. **護欄的偏向與新做法的代價**：全部 seed 的 P 差會因碰撞凍結偏向不碰撞的臂，所以護欄改為只取兩臂都沒碰撞的 seeds（§7）；代價是條件於「兩臂都沒碰撞」，是選擇性樣本（M0 會碰撞的較難 seed 被排除）。全部 seed 的版本留作描述。
6. **C 的風險**：stop 讓機器人停住，可能被別的機器人追撞（`collided` 仍計入）、或在 drone 格停滯（探索 drone-rendezvous stall 0.44）。M5+C 與 M5+A 在碰撞率上探索分不出來，區別在 P 與 stall——這是 A vs C 只做描述的原因。
7. **情境循環**：修補是在 E5 失效的同一組情境上設計並調整的（選 A／C、淘汰 B／D）；新 seeds 只防 seed 層級的過擬合，不防情境層級的過擬合。沒有新情境、沒有 L2／ROS 2 驗證（AI 審查建議之後加一小批 L2）。
7b. 外推到其他情境需要新情境與新登記；H1／H3 幾乎必過，資訊量主要在效應大小與護欄。
8. **A 的新穎性**：A 是已知方法的特例（見 §0），E6 不宣稱方法新穎。
9. **M0+C 預期無差別**：探索中 M0+C 與 M0 碰撞率相同；若真如此，表示 M0 的無解是症狀而非原因，與 E5 §6.5 的觀察一致（推論）。
10. **模型限制**：點質量、n = 10、兩個平台、斷線模型為 Gilbert-Elliott 型 per-robot 斷線，結論不外推到真實網路。
11. **低碰撞率下 studentized bootstrap 偏寬鬆**（AI 審查模擬）：兩臂碰撞率都是 0.002 時 H1 的型一錯誤約 13%，0.005 約 6.7%，0.02 約 3%；H2 邊界附近約 3–5%。H1 的實際情形是 amr-rendezvous 約 0.6 對 0，離這個區間很遠，不受影響；H2／H3 在兩臂都很低的格較可能受影響。沒有做虛無校準（決定不做），p 值視為近似。
11b. **bootstrap 近邊界（續）**：p = 0 表示 100 000 次重抽都沒有更極端，不是精確 0；碰撞率接近 0 的臂，studentized 的 SE 可能很小而不穩，E5 的 ×3 校正只用在 S1，E6 沒有做虛無校準（H2 的非劣 p 值沒有經過校準（決定不做虛無校準），type I 控制是「近似」）。
12b. **H1、H3 對任何讓機器人停住的臂都容易過**，資訊量在進度護欄與 §8 的新描述表（難 seed 的 stall／clean）。
12c. **M0+C 與 M0 的 pilot 對照（點 10，pilot seeds 90150–90159，80 個 run）**：碰撞結果 80／80 逐 run 相同；M0 在 12 個 run 出現過無解，其中 4 個 run（皆 drone-rendezvous）的 P 不同、10 個 run 的軌跡統計（min_dist 或 n_modified）不同，所以 stop 備援**有生效**，只是沒改變「有沒有碰撞」。這與「M0 的無解多發生在真實距離已小於 d_safe 之後（症狀）」一致（推論）：M0 沒有年齡膨脹，無解時機器人多半已在碰撞邊緣，換備援救不了。
13. **程式耗時**：layered 在無解時最多解 2 個 QP，計算成本沒有量測（只看控制結果）。

## 13. 交給作者的待辦（本稿不做）

審查 → commit（本檔、`e6-frozen-params.json`、`experiments/e6_*.py`、`tests/test_e6_*.py`）→ 打 tag `e6-frozen` → 在 tag 版本重跑不變性檢查 → 決定主電腦／第二台電腦分工並做跨機器抽樣比對 → 跑 `main` 與 `sens` → `e6_analyze.py` → 寫結果報告。
