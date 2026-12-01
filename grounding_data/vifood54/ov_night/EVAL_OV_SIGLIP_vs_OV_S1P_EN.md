# Open-vocabulary trên test ViFood-54

- Novel (8, 175 box test): pyramid rice dumpling, pia pastry, cao lau noodles, broken rice, fermented pork, crab soup, sea snails, fried dough sticks
- Base: 46 lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.
- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| OV_S1_EN_SigLIP | 0.472 | 0.482 | 0.414 | 0.510 | 0.827 |
| OV_S1P_EN | 0.376 | 0.376 | 0.377 | 0.473 | 0.822 |
| OV_S1P_EN_SigLIP | 0.489 | 0.476 | 0.564 | 0.685 | 0.846 |

## So ghép cặp với `OV_S1P_EN` (bootstrap 300 mẫu theo ảnh test)

Δ = mô hình − mốc trên CÙNG mẫu ảnh. "Phân biệt được" khi CI 95% của Δ không chứa 0.

| Mô hình | AP_novel CI 95% | Δ AP_novel (CI 95%) | P(Δ>0) | Δ AP_base (CI 95%) |
|---|---|---|---|---|
| OV_S1_EN | 0.065–0.153 | -0.297 (-0.363…-0.232) | 0.00 | -0.003 (-0.015…+0.010) |
| OV_S1_EN_SigLIP | 0.367–0.535 | +0.049 (-0.030…+0.133) | 0.86 | +0.107 (+0.079…+0.138) |
| OV_S1P_EN (mốc) | 0.324–0.477 | – | – | – |
| OV_S1P_EN_SigLIP | 0.520–0.656 | +0.185 (+0.133…+0.242) | 1.00 | +0.101 (+0.074…+0.129) |

## AP theo lớp novel (AP / AP50)

| lớp | OV_S1_EN | OV_S1_EN_SigLIP | OV_S1P_EN | OV_S1P_EN_SigLIP |
|---|---|---|---|---|
| pyramid rice dumpling | 0.013 / 0.017 | 0.285 / 0.368 | 0.464 / 0.613 | 0.535 / 0.680 |
| pia pastry | 0.073 / 0.095 | 0.564 / 0.721 | 0.751 / 0.957 | 0.736 / 0.938 |
| cao lau noodles | 0.235 / 0.303 | 0.394 / 0.529 | 0.316 / 0.400 | 0.415 / 0.524 |
| broken rice | 0.009 / 0.011 | 0.381 / 0.429 | 0.091 / 0.112 | 0.443 / 0.495 |
| fermented pork | 0.003 / 0.004 | 0.168 / 0.235 | 0.211 / 0.313 | 0.292 / 0.411 |
| crab soup | 0.053 / 0.064 | 0.727 / 0.869 | 0.453 / 0.541 | 0.841 / 0.985 |
| sea snails | 0.079 / 0.094 | 0.306 / 0.370 | 0.321 / 0.387 | 0.680 / 0.805 |
| fried dough sticks | 0.251 / 0.277 | 0.488 / 0.558 | 0.408 / 0.460 | 0.571 / 0.646 |
