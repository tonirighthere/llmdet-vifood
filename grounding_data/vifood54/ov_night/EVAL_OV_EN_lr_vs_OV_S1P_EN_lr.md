# Open-vocabulary trên test ViFood-54

- Novel (8, 175 box test): pyramid rice dumpling, pia pastry, cao lau noodles, broken rice, fermented pork, crab soup, sea snails, fried dough sticks
- Base: 46 lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.
- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1P_EN_lr | 0.525 | 0.520 | 0.556 | 0.691 | 0.835 |
| B1_EN_lr* | 0.520 | 0.507 | 0.593 | 0.743 | 0.840 |

## So ghép cặp với `OV_S1P_EN_lr` (bootstrap 300 mẫu theo ảnh test)

Δ = mô hình − mốc trên CÙNG mẫu ảnh. "Phân biệt được" khi CI 95% của Δ không chứa 0.

| Mô hình | AP_novel CI 95% | Δ AP_novel (CI 95%) | P(Δ>0) | Δ AP_base (CI 95%) |
|---|---|---|---|---|
| OV_S1P_EN_lr (mốc) | 0.503–0.647 | – | – | – |
| B1_EN_lr* | 0.548–0.680 | +0.033 (-0.005…+0.069) | 0.95 | -0.012 (-0.035…+0.005) |

## AP theo lớp novel (AP / AP50)

| lớp | OV_S1P_EN_lr | B1_EN_lr* |
|---|---|---|
| pyramid rice dumpling | 0.537 / 0.754 | 0.478 / 0.666 |
| pia pastry | 0.678 / 0.871 | 0.734 / 0.944 |
| cao lau noodles | 0.439 / 0.546 | 0.552 / 0.728 |
| broken rice | 0.497 / 0.589 | 0.773 / 0.931 |
| fermented pork | 0.385 / 0.545 | 0.308 / 0.448 |
| crab soup | 0.823 / 0.992 | 0.823 / 0.962 |
| sea snails | 0.446 / 0.508 | 0.502 / 0.597 |
| fried dough sticks | 0.643 / 0.727 | 0.573 / 0.666 |
