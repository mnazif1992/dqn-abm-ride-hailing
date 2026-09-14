# Expected (revised Chapter 4 text) vs computed

| Fig | Quantity | Expected (thesis text) | Computed | Status |
|---|---|---|---|---|
| 4-01 | requests | 104,770 | 104,770 | OK |
| 4-01 | morning peak-hour requests (~8,200) | 8,200 | 8,086 | OK |
| 4-01 | evening peak-hour requests (~9,500) | 9,500 | 8,915 | MISMATCH |
| 4-01 | 2-4 a.m. trough requests (280-290) | 280-290 | 269-346 | see note |
| 4-01 | peak/trough ratio | 33.10 | 33.14 | OK |
| 4-02 | top-3 zone share (%) | 28.80 | 28.78 | OK |
| 4-02 | bottom-6 zone share (%) | 19.30 | 34.01 | MISMATCH |
| 4-02 | max/min zone ratio | 8.2000 | 2.2583 | MISMATCH |
| 4-03 | Gamma scale of fitted cancel-time (~6.0) | 6.0000 | 1.9305 | MISMATCH |
| 4-03 | share cancelled within 2 min (%) | 72 | 64.89 | MISMATCH |
| 4-03 | share cancelled within 5 min (%) | 91 | 92.31 | MISMATCH |
| 4-03 | share cancelled after 5 min (%) | 9 | 7.6875 | MISMATCH |
| 4-04 | CR target | 61.54 | 61.54 | OK |
| 4-04 | CR ABM | 61.00 | 60.89 | OK |
| 4-04 | CR MAPE (%) | 1.0000 | 1.0444 | OK |
| 4-04 | cancel target | 25.99 | 25.99 | OK |
| 4-04 | cancel ABM | 26.78 | 26.78 | OK |
| 4-04 | cancel MAPE (%) | 3.0000 | 3.0238 | OK |
| 4-04 | no_driver target | 12.47 | 12.47 | OK |
| 4-04 | no_driver ABM | 11.98 | 11.98 | OK |
| 4-04 | no_driver MAPE (%) | 3.9000 | 3.9314 | OK |
| 4-04 | DU target | 63.64 | 63.64 | OK |
| 4-04 | DU ABM | 43.80 | 43.84 | OK |
| 4-04 | DU MAPE (%) | 31.10 | 31.11 | OK |
| 4-04 | WT target | 2.5100 | 2.5154 | OK |
| 4-04 | WT ABM | 3.6400 | 3.6350 | OK |
| 4-04 | WT MAPE (%) | 44.50 | 44.51 | OK |
| 4-05 | Hungarian-Batch mean | 0.4519 | 0.4519 | OK |
| 4-05 | Hungarian-Batch std | 0.0200 | 0.0123 | MISMATCH |
| 4-05 | Random mean | 0.6086 | 0.6151 | MISMATCH |
| 4-05 | Random std | 0.0152 | 0.0223 | MISMATCH |
| 4-05 | Greedy (ABM-direct) mean | 0.6251 | 0.6251 | OK |
| 4-05 | Greedy (ABM-direct) std | 0.0235 | 0.0235 | OK |
| 4-05 | Hungarian-Resolve mean (~0.624) | 0.6240 | 0.6284 | MISMATCH |
| 4-05 | Hungarian-Resolve std | 0.0250 | 0.0193 | MISMATCH |
| 4-06 | Q-net episode reward mean (~-2,550) | -2,550 | -2,565 | OK |
| 4-06 | loss start (~0.33) | 0.3300 | 0.3279 | OK |
| 4-06 | loss plateau (~0.35) | 0.3500 | 0.3608 | OK |
| 4-06 | Q start (~-1.0) | -1.0000 | -0.9771 | OK |
| 4-06 | Q local max (~10.6 near ep60) | 10.60 | 11.33 | MISMATCH |
| 4-06 | Q settles (~8-9) | 8-9 | 7.77 | see note |
| 4-06 | epsilon floor episode (~140) | 140 | 140 | OK |
| 4-06 | epsilon floor env step (~100,000) | 100,000 | 100,579 | OK |
| 4-06 | Q-net training time (h) | 8.6700 | 8.6754 | OK |
| 4-07 | CR-best episode | 140 | 140 | OK |
| 4-07 | CR-best val_CR | 0.6257 | 0.6257 | OK |
| 4-07 | post-ep140 val_CR range | 0.602-0.626 | 0.590-0.620 | see note |
| 4-07 | Greedy (gym env) line | 0.6161 | 0.6161 | OK |
| 4-08 | dqn_ep50 mean (30 seeds) | 0.6180 | 0.6158 | MISMATCH |
| 4-08 | dqn_ep100 mean (30 seeds) | 0.6220 | 0.6164 | MISMATCH |
| 4-08 | dqn_ep150 mean (30 seeds) | 0.6230 | 0.6162 | MISMATCH |
| 4-08 | dqn_ep200 mean (30 seeds) | 0.6220 | 0.6136 | MISMATCH |
| 4-08 | dqn_ep250 mean (30 seeds) | 0.6230 | 0.6107 | MISMATCH |
| 4-08 | dqn_ep300 mean (30 seeds) | 0.6250 | 0.6148 | MISMATCH |
| 4-08 | dqn_ep300 std | 0.0194 | 0.0212 | MISMATCH |
| 4-08 | dqn_ep300 mean, paired table (0.6148) | 0.6148 | 0.6148 | OK |
| 4-09 | V-net reward range | -2,300 to -2,700 | -2,668 to -2,120 | see note |
| 4-09 | TD error range (~0.04-0.06) | 0.04-0.06 | 0.041-0.092 | see note |
| 4-09 | V(s) start (~0) | 0.0000 | -0.1684 | OK |
| 4-09 | V(s) by ep100 (~-4.0 to -4.5) | -4.0 to -4.5 | -3.05 | see note |
| 4-09 | train_CR rises 0.62 -> 0.65 | 0.62 -> 0.65 | 0.608 -> 0.615 | see note |
| 4-09 | V-net training time (h, ~2) | 2.0000 | 2.0128 | OK |
| 4-10 | CR-best episode | 109 | 109 | OK |
| 4-10 | val_CR at ep0 (~0.60) | 0.6000 | 0.6028 | OK |
| 4-10 | val_CR at ep9 (~0.618) | 0.6180 | 0.6176 | OK |
| 4-10 | post-ep109 range | 0.608-0.622 | 0.601-0.620 | see note |
| 4-11 | V-net parameter share (~1/8 of Q-net) | 0.1250 | 0.1241 | OK |
| 4-12 | Hungarian-Batch mean | 0.4519 | 0.4519 | OK |
| 4-12 | Random mean | 0.6086 | 0.6151 | MISMATCH |
| 4-12 | Q-network mean | 0.6148 | 0.6148 | OK |
| 4-12 | Greedy mean | 0.6161 | 0.6161 | OK |
| 4-12 | V-network mean | 0.6236 | 0.6236 | OK |
| 4-12 | Hungarian-Resolve mean | 0.6240 | 0.6284 | MISMATCH |
| 4-12 | Q-network std (0.0194) | 0.0194 | 0.0212 | MISMATCH |
| 4-12 | Greedy (gym) std (0.0161 or 0.0235) | 0.0161 / 0.0235 | 0.0211 | see note |
| 4-12 | V-network std (0.0163) | 0.0163 | 0.0206 | MISMATCH |
| 4-12 | Hungarian-Batch CI95 | [0.445, 0.471] | [0.447, 0.456] | see note |
| 4-12 | Random CI95 | [0.599, 0.618] | [0.607, 0.623] | see note |
| 4-12 | Hungarian-Resolve CI95 | [0.609, 0.639] | [0.622, 0.635] | see note |
| 4-13 | Q vs Greedy p one-sided | 0.6800 | 0.6796 | OK |
| 4-13 | Q vs Greedy p two-sided | 0.6550 | 0.6554 | OK |
| 4-13 | Q vs Greedy d_z | -0.0600 | -0.0614 | OK |
| 4-13 | Q vs Greedy CI95 of difference | [-0.0083, +0.0060] | [-0.0080, +0.0063] (BCa); [-0.0083, +0.0060] (percentile) | see note |
| 4-13 | V vs Greedy p one-sided | 0.0370 | 0.0366 | OK |
| 4-13 | V vs Greedy p two-sided | 0.0730 | 0.0732 | OK |
| 4-13 | V vs Greedy d_z | 0.3000 | 0.3011 | OK |
| 4-13 | V vs Greedy CI95 includes 0 | 1 | 1 | OK |
| 4-13 | V vs Q p two-sided | 0.0550 | 0.0549 | OK |
| 4-13 | V vs Q W (two-sided) | 139 | 139 | OK |
| 4-13 | V minus Q mean difference | 0.0087 | 0.0087 | OK |
| 4-13 | V vs Q CI95 includes 0 | 1 | 1 | OK |
| 4-13 | seed 10000 Q / Greedy | 0.652 / 0.610 | 0.652 / 0.623 | see note |
| 4-13 | seed 10001 Q / Greedy | 0.588 / 0.592 | 0.588 / 0.592 | see note |
| 4-13 | TOST Q vs Greedy (±0.015) p | 0.0005 | 0.0005 | OK |
| 4-13 | TOST V vs Greedy (±0.015) p | 0.0540 | 0.0539 | OK |
| misc | policy agreement Q-network (%) | 65 | 20.03 | MISMATCH |
| misc | policy agreement V-network (%) | 78 | 89.92 | MISMATCH |
| misc | Q-net parameters | 109,313 | 109,313 | OK |
| misc | Data: CR (%) | 61.54 | 61.54 | OK |
| misc | Data: passenger cancel (%) | 25.99 | 25.99 | OK |
| misc | Data: no_driver (%) | 12.47 | 12.47 | OK |
| misc | Data: mean WT (min) | 2.5100 | 2.5154 | OK |
| misc | Data: DU (%) | 63.64 | 63.64 | OK |
