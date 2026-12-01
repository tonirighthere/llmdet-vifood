# Open-vocabulary trên test ViFood-54

- Novel (8, 175 box test): pyramid rice dumpling, pia pastry, cao lau noodles, broken rice, fermented pork, crab soup, sea snails, fried dough sticks
- Base: 46 lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.
- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| OV_S1P_EN | 0.376 | 0.376 | 0.377 | 0.473 | 0.822 |
| OV_S1P_s2_EN | 0.370 | 0.369 | 0.374 | 0.467 | 0.830 |
| OV_S1P_goc_EN | 0.366 | 0.363 | 0.385 | 0.484 | 0.823 |
| B3b_EN* | 0.387 | 0.372 | 0.475 | 0.598 | 0.825 |

## AP theo lớp novel (AP / AP50)

| lớp | OV_S1_EN | OV_S1P_EN | OV_S1P_s2_EN | OV_S1P_goc_EN | B3b_EN* |
|---|---|---|---|---|---|
| pyramid rice dumpling | 0.013 / 0.017 | 0.464 / 0.613 | 0.482 / 0.603 | 0.501 / 0.648 | 0.537 / 0.732 |
| pia pastry | 0.073 / 0.095 | 0.751 / 0.957 | 0.762 / 0.971 | 0.753 / 0.956 | 0.760 / 0.971 |
| cao lau noodles | 0.235 / 0.303 | 0.316 / 0.400 | 0.314 / 0.404 | 0.285 / 0.369 | 0.315 / 0.400 |
| broken rice | 0.009 / 0.011 | 0.091 / 0.112 | 0.069 / 0.080 | 0.057 / 0.070 | 0.502 / 0.588 |
| fermented pork | 0.003 / 0.004 | 0.211 / 0.313 | 0.246 / 0.358 | 0.332 / 0.462 | 0.418 / 0.599 |
| crab soup | 0.053 / 0.064 | 0.453 / 0.541 | 0.430 / 0.521 | 0.482 / 0.587 | 0.497 / 0.612 |
| sea snails | 0.079 / 0.094 | 0.321 / 0.387 | 0.280 / 0.337 | 0.274 / 0.330 | 0.327 / 0.388 |
| fried dough sticks | 0.251 / 0.277 | 0.408 / 0.460 | 0.411 / 0.465 | 0.400 / 0.453 | 0.440 / 0.497 |
