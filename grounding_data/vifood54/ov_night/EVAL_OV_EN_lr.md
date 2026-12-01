# Open-vocabulary trên test ViFood-54

- Novel (8, 175 box test): pyramid rice dumpling, pia pastry, cao lau noodles, broken rice, fermented pork, crab soup, sea snails, fried dough sticks
- Base: 46 lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.
- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| OV_S1P_EN | 0.376 | 0.376 | 0.377 | 0.473 | 0.822 |
| OV_S1P_s2_EN | 0.370 | 0.369 | 0.374 | 0.467 | 0.830 |
| OV_S1_EN_lr | 0.460 | 0.527 | 0.071 | 0.091 | 0.759 |
| OV_S1P_EN_lr | 0.525 | 0.520 | 0.556 | 0.691 | 0.835 |
| B3b_EN_lr* | 0.438 | 0.419 | 0.549 | 0.680 | 0.839 |

## AP theo lớp novel (AP / AP50)

| lớp | OV_S1_EN | OV_S1P_EN | OV_S1P_s2_EN | OV_S1_EN_lr | OV_S1P_EN_lr | B3b_EN_lr* |
|---|---|---|---|---|---|---|
| pyramid rice dumpling | 0.013 / 0.017 | 0.464 / 0.613 | 0.482 / 0.603 | 0.029 / 0.037 | 0.537 / 0.754 | 0.571 / 0.760 |
| pia pastry | 0.073 / 0.095 | 0.751 / 0.957 | 0.762 / 0.971 | 0.115 / 0.150 | 0.678 / 0.871 | 0.728 / 0.930 |
| cao lau noodles | 0.235 / 0.303 | 0.316 / 0.400 | 0.314 / 0.404 | 0.236 / 0.310 | 0.439 / 0.546 | 0.359 / 0.442 |
| broken rice | 0.009 / 0.011 | 0.091 / 0.112 | 0.069 / 0.080 | 0.015 / 0.018 | 0.497 / 0.589 | 0.742 / 0.887 |
| fermented pork | 0.003 / 0.004 | 0.211 / 0.313 | 0.246 / 0.358 | 0.007 / 0.010 | 0.385 / 0.545 | 0.383 / 0.537 |
| crab soup | 0.053 / 0.064 | 0.453 / 0.541 | 0.430 / 0.521 | 0.072 / 0.085 | 0.823 / 0.992 | 0.676 / 0.811 |
| sea snails | 0.079 / 0.094 | 0.321 / 0.387 | 0.280 / 0.337 | 0.062 / 0.077 | 0.446 / 0.508 | 0.417 / 0.487 |
| fried dough sticks | 0.251 / 0.277 | 0.408 / 0.460 | 0.411 / 0.465 | 0.035 / 0.041 | 0.643 / 0.727 | 0.513 / 0.589 |
