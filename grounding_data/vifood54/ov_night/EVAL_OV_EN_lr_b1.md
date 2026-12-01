# Open-vocabulary trên test ViFood-54

- Novel (8, 175 box test): pyramid rice dumpling, pia pastry, cao lau noodles, broken rice, fermented pork, crab soup, sea snails, fried dough sticks
- Base: 46 lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.
- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1_EN_lr | 0.460 | 0.527 | 0.071 | 0.091 | 0.759 |
| OV_S1P_EN_lr | 0.525 | 0.520 | 0.556 | 0.691 | 0.835 |
| B1_EN_lr* | 0.520 | 0.507 | 0.593 | 0.743 | 0.840 |
| B3b_EN_lr* | 0.438 | 0.419 | 0.549 | 0.680 | 0.839 |

## AP theo lớp novel (AP / AP50)

| lớp | OV_S1_EN_lr | OV_S1P_EN_lr | B1_EN_lr* | B3b_EN_lr* |
|---|---|---|---|---|
| pyramid rice dumpling | 0.029 / 0.037 | 0.537 / 0.754 | 0.478 / 0.666 | 0.571 / 0.760 |
| pia pastry | 0.115 / 0.150 | 0.678 / 0.871 | 0.734 / 0.944 | 0.728 / 0.930 |
| cao lau noodles | 0.236 / 0.310 | 0.439 / 0.546 | 0.552 / 0.728 | 0.359 / 0.442 |
| broken rice | 0.015 / 0.018 | 0.497 / 0.589 | 0.773 / 0.931 | 0.742 / 0.887 |
| fermented pork | 0.007 / 0.010 | 0.385 / 0.545 | 0.308 / 0.448 | 0.383 / 0.537 |
| crab soup | 0.072 / 0.085 | 0.823 / 0.992 | 0.823 / 0.962 | 0.676 / 0.811 |
| sea snails | 0.062 / 0.077 | 0.446 / 0.508 | 0.502 / 0.597 | 0.417 / 0.487 |
| fried dough sticks | 0.035 / 0.041 | 0.643 / 0.727 | 0.573 / 0.666 | 0.513 / 0.589 |
