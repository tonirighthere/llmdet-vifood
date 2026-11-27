# Open-vocabulary trên test ViFood-54

- Novel (8, 175 box test): pyramid rice dumpling, pia pastry, cao lau noodles, broken rice, fermented pork, crab soup, sea snails, fried dough sticks
- Base: 46 lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.
- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| B0_EN | 0.084 | 0.093 | 0.031 | 0.037 | 0.556 |
| OV_S1P_EN | 0.376 | 0.376 | 0.377 | 0.473 | 0.822 |
| OV_W_EN | 0.335 | 0.378 | 0.089 | 0.107 | 0.735 |
| B3b_EN* | 0.387 | 0.372 | 0.475 | 0.598 | 0.825 |

## So ghép cặp với `OV_S1_EN` (bootstrap 300 mẫu theo ảnh test)

Δ = mô hình − mốc trên CÙNG mẫu ảnh. "Phân biệt được" khi CI 95% của Δ không chứa 0.

| Mô hình | AP_novel CI 95% | Δ AP_novel (CI 95%) | P(Δ>0) | Δ AP_base (CI 95%) |
|---|---|---|---|---|
| OV_S1_EN (mốc) | 0.065–0.153 | – | – | – |
| B0_EN | 0.017–0.064 | -0.067 (-0.103…-0.038) | 0.00 | -0.286 (-0.314…-0.258) |
| OV_S1P_EN | 0.324–0.477 | +0.297 (+0.232…+0.363) | 1.00 | +0.003 (-0.010…+0.015) |
| OV_W_EN | 0.058–0.147 | -0.004 (-0.021…+0.008) | 0.31 | +0.004 (-0.007…+0.014) |
| B3b_EN* | 0.405–0.570 | +0.388 (+0.314…+0.457) | 1.00 | -0.001 (-0.014…+0.013) |

## AP theo lớp novel (AP / AP50)

| lớp | OV_S1_EN | B0_EN | OV_S1P_EN | OV_W_EN | B3b_EN* |
|---|---|---|---|---|---|
| pyramid rice dumpling | 0.013 / 0.017 | 0.002 / 0.003 | 0.464 / 0.613 | 0.011 / 0.014 | 0.537 / 0.732 |
| pia pastry | 0.073 / 0.095 | 0.025 / 0.034 | 0.751 / 0.957 | 0.086 / 0.109 | 0.760 / 0.971 |
| cao lau noodles | 0.235 / 0.303 | 0.042 / 0.056 | 0.316 / 0.400 | 0.233 / 0.302 | 0.315 / 0.400 |
| broken rice | 0.009 / 0.011 | 0.002 / 0.004 | 0.091 / 0.112 | 0.011 / 0.013 | 0.502 / 0.588 |
| fermented pork | 0.003 / 0.004 | 0.000 / 0.000 | 0.211 / 0.313 | 0.000 / 0.000 | 0.418 / 0.599 |
| crab soup | 0.053 / 0.064 | 0.012 / 0.014 | 0.453 / 0.541 | 0.079 / 0.097 | 0.497 / 0.612 |
| sea snails | 0.079 / 0.094 | 0.010 / 0.012 | 0.321 / 0.387 | 0.071 / 0.087 | 0.327 / 0.388 |
| fried dough sticks | 0.251 / 0.277 | 0.156 / 0.170 | 0.408 / 0.460 | 0.218 / 0.238 | 0.440 / 0.497 |
