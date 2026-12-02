```
valid: 3500 rows, code 458d537ff6ce
Primary ruler (amr: body contact; drone: below 0.83 d_safe); rates by weight w of the age-made extra; trend = exact Page-type permutation p, Holm over 5
  amr-rendezvous-N20     body_contact M0 0.08 | w=1 (M5) 0.99 w=.3 0.73 w=.1 0.27 w=.03 0.04 w=.01 0.00 | M5A 0.00 | trend p_holm=5.37e-90 monotone=True (reversal -0.04) same_as_M5A=True [exact] shape=gradual -> supports
  amr-lattice-N10        body_contact M0 0.03 | w=1 (M5) 0.53 w=.3 0.11 w=.1 0.01 w=.03 0.00 w=.01 0.00 | M5A 0.00 | trend p_holm=1.32e-40 monotone=True (reversal +0.00) same_as_M5A=True [exact] shape=threshold -> supports
  drone-rendezvous-N10   below_083    M0 0.15 | w=1 (M5) 1.00 w=.3 0.96 w=.1 0.86 w=.03 0.69 w=.01 0.37 | M5A 0.00 | trend p_holm=3.12e-38 monotone=True (reversal -0.04) same_as_M5A=False [exact] shape=threshold -> partial
  drone-rendezvous-N20   below_083    M0 0.31 | w=1 (M5) 1.00 w=.3 1.00 w=.1 1.00 w=.03 1.00 w=.01 0.99 | M5A 0.16 | trend p_holm=2.00e-01 monotone=True (reversal +0.00) same_as_M5A=False [exact] shape=no_effect -> does_not_support
  drone-lattice-N10      below_083    M0 0.09 | w=1 (M5) 0.99 w=.3 0.98 w=.1 0.90 w=.03 0.64 w=.01 0.36 | M5A 0.06 | trend p_holm=1.28e-43 monotone=True (reversal -0.01) same_as_M5A=False [exact] shape=gradual -> partial
Overall: W-N (2 supports, 2 partial, 1 does not support, 5 informative cells)
  至少一格的失效率不隨權重下降而不增（趨勢檢定沒通過，或有明顯反轉）：論文必須把「讓步的相對權重決定失效」限定在有單調趨勢的格，並列出沒有的格；「相對權重決定結果」那一句降為觀察。若反轉發生在 M5 到 w = 0.3 這一步，該步包含 QP 寫法的改變，不能讀成權重的反例。進度：沒有「支持」格的 weighted（1/100）伴隨進度崩。
Secondary ruler (descriptive, unadjusted)
  amr-rendezvous-N20     below_083    M0 0.08 M5 0.99 w=.3 0.73 w=.1 0.26 w=.03 0.04 w=.01 0.00 M5A 0.00 -> supports
  amr-lattice-N10        below_083    M0 0.03 M5 0.52 w=.3 0.11 w=.1 0.01 w=.03 0.00 w=.01 0.00 M5A 0.00 -> supports
  drone-rendezvous-N10   body_contact M0 0.05 M5 0.10 w=.3 0.04 w=.1 0.02 w=.03 0.01 w=.01 0.01 M5A 0.00 -> undecidable
  drone-rendezvous-N20   body_contact M0 0.18 M5 0.94 w=.3 0.87 w=.1 0.70 w=.03 0.30 w=.01 0.12 M5A 0.05 -> partial
  drone-lattice-N10      body_contact M0 0.02 M5 0.14 w=.3 0.10 w=.1 0.05 w=.03 0.04 w=.01 0.04 M5A 0.05 -> undecidable
Progress (share with P >= 0.5; description)
  amr-rendezvous-N20     M0 0.94 M5 0.89 w030 1.00 w010 1.00 w003 0.99 weighted 1.00 M5A 1.00 | weighted - M5A +0.00 -> similar_to_m5a
  amr-lattice-N10        M0 1.00 M5 1.00 w030 0.99 w010 0.99 w003 1.00 weighted 1.00 M5A 1.00 | weighted - M5A +0.00 -> similar_to_m5a
  drone-rendezvous-N10   M0 0.98 M5 0.55 w030 0.64 w010 0.57 w003 0.65 weighted 0.64 M5A 0.66 | weighted - M5A -0.02 -> similar_to_m5a
  drone-rendezvous-N20   M0 0.92 M5 0.03 w030 0.05 w010 0.09 w003 0.17 weighted 0.28 M5A 0.41 | weighted - M5A -0.13 -> weighted_loses_more
  drone-lattice-N10      M0 1.00 M5 0.28 w030 0.29 w010 0.31 w003 0.37 weighted 0.34 M5A 0.37 | weighted - M5A -0.03 -> similar_to_m5a
M5A fell back to the all-rows slack (n_layer_slack > 0), share of runs: amr-rendezvous-N20 0.01, amr-lattice-N10 0.00, drone-rendezvous-N10 0.00, drone-rendezvous-N20 0.04, drone-lattice-N10 0.06
```
