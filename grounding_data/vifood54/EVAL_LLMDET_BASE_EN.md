# Đánh giá trên `instances_test.json` (414 ảnh, 1898 box, 54 lớp)

## Tổng

| Mô hình | mAP | 95% CI (bootstrap ảnh) | AP50 | AP75 | AP_s | AP_m | AP_l | AR@100 |
|---|---|---|---|---|---|---|---|---|
| B1_EN | 0.384 | - | 0.475 | 0.433 | 0.584 | 0.368 | 0.396 | 0.827 |
| B0_MMGDINO_EN | 0.084 | - | 0.117 | 0.090 | 0.019 | 0.083 | 0.092 | 0.604 |
| B0_LLMDet_EN | 0.066 | - | 0.091 | 0.073 | 0.035 | 0.055 | 0.075 | 0.549 |
| B1_L_EN | 0.371 | - | 0.461 | 0.419 | 0.701 | 0.326 | 0.383 | 0.829 |
| B3b_EN | 0.387 | - | 0.484 | 0.432 | 0.225 | 0.338 | 0.398 | 0.824 |

## AP theo tần suất lớp (số ảnh train) — tương ứng APr / APc / APf của LVIS

| Nhóm | số lớp | B1_EN AP / AP50 | B0_MMGDINO_EN AP / AP50 | B0_LLMDet_EN AP / AP50 | B1_L_EN AP / AP50 | B3b_EN AP / AP50 |
|---|---|---|---|---|---|---|
| hiếm (≤60 ảnh train) | 13 | 0.295 / 0.371 | 0.041 / 0.080 | 0.047 / 0.076 | 0.264 / 0.335 | 0.300 / 0.379 |
| thường | 33 | 0.403 / 0.495 | 0.099 / 0.122 | 0.073 / 0.092 | 0.396 / 0.491 | 0.406 / 0.507 |
| phổ biến (≥151) | 8 | 0.449 / 0.559 | 0.092 / 0.155 | 0.071 / 0.112 | 0.441 / 0.542 | 0.450 / 0.557 |

## AP theo lớp (sắp theo AP của B3b_EN, tăng dần)

| lớp | #GT test | B1_EN AP / AP50 | B0_MMGDINO_EN AP / AP50 | B0_LLMDet_EN AP / AP50 | B1_L_EN AP / AP50 | B3b_EN AP / AP50 |
|---|---|---|---|---|---|---|
| dessert | 12 | 0.003 / 0.003 | 0.001 / 0.002 | 0.000 / 0.000 | 0.004 / 0.005 | 0.002 / 0.002 |
| sliced beef | 11 | 0.015 / 0.018 | 0.008 / 0.011 | 0.008 / 0.010 | 0.014 / 0.021 | 0.004 / 0.006 |
| grilled pork noodle bowl | 9 | 0.038 / 0.052 | 0.010 / 0.015 | 0.002 / 0.003 | 0.075 / 0.087 | 0.027 / 0.037 |
| squid | 22 | 0.034 / 0.048 | 0.003 / 0.004 | 0.001 / 0.001 | 0.033 / 0.056 | 0.029 / 0.042 |
| boiled chicken | 11 | 0.087 / 0.100 | 0.001 / 0.001 | 0.003 / 0.003 | 0.062 / 0.068 | 0.079 / 0.091 |
| boiled vegetables | 8 | 0.129 / 0.157 | 0.034 / 0.040 | 0.030 / 0.031 | 0.191 / 0.239 | 0.096 / 0.122 |
| vietnamese pork ham | 40 | 0.107 / 0.136 | 0.006 / 0.010 | 0.000 / 0.000 | 0.153 / 0.190 | 0.153 / 0.196 |
| clams and scallops | 17 | 0.248 / 0.299 | 0.020 / 0.027 | 0.054 / 0.068 | 0.293 / 0.346 | 0.186 / 0.222 |
| other dish | 65 | 0.220 / 0.280 | 0.016 / 0.037 | 0.011 / 0.025 | 0.216 / 0.279 | 0.196 / 0.246 |
| roast pork | 22 | 0.222 / 0.258 | 0.133 / 0.156 | 0.148 / 0.173 | 0.206 / 0.234 | 0.200 / 0.228 |
| shrimp | 34 | 0.211 / 0.270 | 0.038 / 0.051 | 0.073 / 0.104 | 0.249 / 0.307 | 0.206 / 0.243 |
| quang noodles | 24 | 0.210 / 0.292 | 0.019 / 0.026 | 0.017 / 0.022 | 0.193 / 0.246 | 0.216 / 0.291 |
| hotpot | 5 | 0.237 / 0.245 | 0.044 / 0.396 | 0.025 / 0.198 | 0.076 / 0.094 | 0.227 / 0.230 |
| thick noodle soup | 12 | 0.245 / 0.276 | 0.257 / 0.284 | 0.049 / 0.058 | 0.197 / 0.222 | 0.248 / 0.283 |
| fried spring rolls | 12 | 0.275 / 0.373 | 0.101 / 0.141 | 0.127 / 0.156 | 0.363 / 0.505 | 0.259 / 0.351 |
| clear vegetable soup | 14 | 0.213 / 0.254 | 0.180 / 0.237 | 0.132 / 0.163 | 0.370 / 0.467 | 0.270 / 0.305 |
| hu tieu noodles | 30 | 0.282 / 0.354 | 0.023 / 0.030 | 0.029 / 0.039 | 0.297 / 0.381 | 0.275 / 0.336 |
| square rice cake | 59 | 0.297 / 0.496 | 0.011 / 0.018 | 0.014 / 0.020 | 0.217 / 0.357 | 0.278 / 0.494 |
| rice vermicelli | 23 | 0.237 / 0.346 | 0.001 / 0.002 | 0.003 / 0.004 | 0.317 / 0.386 | 0.279 / 0.363 |
| cao lau noodles | 29 | 0.301 / 0.384 | 0.042 / 0.056 | 0.042 / 0.058 | 0.249 / 0.339 | 0.315 / 0.400 |
| oyster | 33 | 0.309 / 0.362 | 0.108 / 0.133 | 0.014 / 0.019 | 0.281 / 0.344 | 0.325 / 0.403 |
| sea snails | 20 | 0.319 / 0.386 | 0.010 / 0.012 | 0.002 / 0.002 | 0.296 / 0.347 | 0.327 / 0.388 |
| stir-fried vegetables | 11 | 0.348 / 0.388 | 0.375 / 0.421 | 0.054 / 0.061 | 0.423 / 0.466 | 0.333 / 0.371 |
| fried fish | 9 | 0.355 / 0.398 | 0.146 / 0.155 | 0.088 / 0.111 | 0.400 / 0.452 | 0.336 / 0.375 |
| steamed rice rolls | 20 | 0.319 / 0.359 | 0.005 / 0.008 | 0.006 / 0.008 | 0.301 / 0.348 | 0.357 / 0.396 |
| fermented fish noodle soup | 20 | 0.376 / 0.420 | 0.152 / 0.171 | 0.032 / 0.059 | 0.301 / 0.328 | 0.358 / 0.399 |
| shredded salad | 10 | 0.352 / 0.440 | 0.094 / 0.143 | 0.099 / 0.163 | 0.325 / 0.417 | 0.370 / 0.460 |
| roasted chicken | 22 | 0.382 / 0.486 | 0.136 / 0.193 | 0.111 / 0.174 | 0.360 / 0.483 | 0.373 / 0.481 |
| crab noodle soup | 21 | 0.388 / 0.445 | 0.085 / 0.102 | 0.214 / 0.238 | 0.421 / 0.480 | 0.376 / 0.423 |
| steamed rice cakes | 71 | 0.500 / 0.758 | 0.000 / 0.000 | 0.001 / 0.001 | 0.502 / 0.775 | 0.387 / 0.830 |
| mini savory pancakes | 42 | 0.405 / 0.461 | 0.045 / 0.056 | 0.047 / 0.055 | 0.426 / 0.502 | 0.401 / 0.459 |
| hue beef noodle soup | 23 | 0.420 / 0.535 | 0.099 / 0.138 | 0.099 / 0.137 | 0.403 / 0.539 | 0.412 / 0.541 |
| fermented pork | 42 | 0.370 / 0.525 | 0.000 / 0.000 | 0.000 / 0.000 | 0.354 / 0.517 | 0.418 / 0.599 |
| fresh spring rolls | 65 | 0.435 / 0.740 | 0.138 / 0.305 | 0.122 / 0.215 | 0.404 / 0.693 | 0.418 / 0.748 |
| steamed savory cake | 59 | 0.382 / 0.438 | 0.001 / 0.001 | 0.001 / 0.001 | 0.430 / 0.477 | 0.431 / 0.480 |
| fried dough sticks | 12 | 0.435 / 0.494 | 0.156 / 0.170 | 0.053 / 0.060 | 0.411 / 0.463 | 0.440 / 0.497 |
| sizzling crepe | 38 | 0.495 / 0.597 | 0.074 / 0.087 | 0.051 / 0.058 | 0.474 / 0.554 | 0.486 / 0.602 |
| crab soup | 11 | 0.492 / 0.601 | 0.012 / 0.014 | 0.028 / 0.034 | 0.273 / 0.337 | 0.497 / 0.612 |
| sticky rice | 25 | 0.461 / 0.540 | 0.049 / 0.059 | 0.055 / 0.068 | 0.405 / 0.478 | 0.501 / 0.589 |
| broken rice | 13 | 0.552 / 0.596 | 0.002 / 0.004 | 0.002 / 0.003 | 0.401 / 0.443 | 0.502 / 0.588 |
| pyramid rice dumpling | 15 | 0.522 / 0.704 | 0.002 / 0.003 | 0.004 / 0.005 | 0.458 / 0.652 | 0.537 / 0.732 |
| rice paper | 30 | 0.505 / 0.644 | 0.005 / 0.007 | 0.010 / 0.014 | 0.450 / 0.556 | 0.569 / 0.710 |
| tapioca dumplings | 66 | 0.579 / 0.820 | 0.009 / 0.012 | 0.004 / 0.007 | 0.471 / 0.683 | 0.595 / 0.852 |
| dipping sauce | 233 | 0.622 / 0.761 | 0.199 / 0.428 | 0.136 / 0.263 | 0.622 / 0.770 | 0.604 / 0.733 |
| baguette sandwich | 42 | 0.649 / 0.683 | 0.410 / 0.450 | 0.482 / 0.523 | 0.717 / 0.761 | 0.608 / 0.640 |
| whole crab | 11 | 0.492 / 0.614 | 0.215 / 0.309 | 0.212 / 0.306 | 0.460 / 0.600 | 0.611 / 0.747 |
| fresh herbs and greens | 154 | 0.655 / 0.830 | 0.344 / 0.550 | 0.221 / 0.351 | 0.661 / 0.842 | 0.645 / 0.815 |
| mini crispy pancakes | 134 | 0.670 / 0.796 | 0.043 / 0.053 | 0.047 / 0.060 | 0.660 / 0.779 | 0.680 / 0.817 |
| cylindrical rice cake | 68 | 0.669 / 0.838 | 0.026 / 0.034 | 0.074 / 0.098 | 0.655 / 0.841 | 0.690 / 0.860 |
| pho noodle soup | 18 | 0.701 / 0.783 | 0.053 / 0.058 | 0.055 / 0.066 | 0.604 / 0.667 | 0.726 / 0.811 |
| fried rice | 19 | 0.723 / 0.852 | 0.566 / 0.636 | 0.268 / 0.321 | 0.712 / 0.839 | 0.739 / 0.857 |
| tofu and noodle platter | 24 | 0.690 / 0.830 | 0.012 / 0.018 | 0.026 / 0.035 | 0.647 / 0.766 | 0.743 / 0.898 |
| pia pastry | 33 | 0.751 / 0.958 | 0.025 / 0.034 | 0.202 / 0.265 | 0.744 / 0.947 | 0.760 / 0.971 |
| pork offal congee | 25 | 0.794 / 0.923 | 0.002 / 0.004 | 0.001 / 0.001 | 0.802 / 0.924 | 0.802 / 0.936 |

## B1_EN: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 17 | 29% |
| fermented pork | fresh spring rolls | 9 | 21% |
| clams and scallops | sea snails | 9 | 53% |
| steamed savory cake | steamed rice rolls | 8 | 14% |
| rice vermicelli | steamed rice rolls | 8 | 35% |
| quang noodles | cao lau noodles | 8 | 33% |
| cylindrical rice cake | square rice cake | 7 | 10% |
| cao lau noodles | quang noodles | 7 | 24% |
| sizzling crepe | cylindrical rice cake | 6 | 16% |
| mini crispy pancakes | oyster | 6 | 4% |
| hue beef noodle soup | crab noodle soup | 6 | 26% |
| thick noodle soup | crab soup | 5 | 42% |
| sticky rice | fried rice | 5 | 20% |
| rice paper | sizzling crepe | 5 | 17% |
| mini savory pancakes | baguette sandwich | 5 | 12% |
| fermented pork | square rice cake | 5 | 12% |
| tapioca dumplings | mini crispy pancakes | 4 | 6% |
| other dish | boiled chicken | 4 | 6% |
| grilled pork noodle bowl | steamed rice rolls | 4 | 44% |
| fresh spring rolls | steamed rice rolls | 4 | 6% |

### B1_EN: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 36/40 | 6/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 3/134 | 23/42 | 29/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 18/71 | 20/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 4/10 | 6/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 3/12 | 10/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 3/12 | 8/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 2/5 | 6/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 23/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 1/12 | 6/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 4/11 | 0/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 24/34 | 5/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 3/9 | 2/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 14/22 | 8/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 2/5 | 24/34 |

## B0_MMGDINO_EN: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| dipping sauce | clear vegetable soup | 73 | 31% |
| steamed rice cakes | other dish | 38 | 54% |
| mini crispy pancakes | clams and scallops | 29 | 22% |
| fresh herbs and greens | shredded salad | 29 | 19% |
| dipping sauce | other dish | 27 | 12% |
| steamed savory cake | square rice cake | 20 | 34% |
| oyster | clams and scallops | 15 | 45% |
| mini crispy pancakes | steamed rice rolls | 15 | 11% |
| dipping sauce | thick noodle soup | 14 | 6% |
| hu tieu noodles | other dish | 12 | 40% |
| cao lau noodles | other dish | 12 | 41% |
| tapioca dumplings | steamed rice rolls | 11 | 17% |
| pork offal congee | clear vegetable soup | 11 | 44% |
| fresh herbs and greens | other dish | 10 | 6% |
| fermented pork | steamed rice cakes | 10 | 24% |
| cylindrical rice cake | dessert | 10 | 15% |
| mini savory pancakes | other dish | 9 | 21% |
| fermented pork | fresh spring rolls | 9 | 21% |
| crab noodle soup | grilled pork noodle bowl | 9 | 43% |
| pia pastry | cylindrical rice cake | 8 | 24% |

### B0_MMGDINO_EN: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 1/40 | 0/12 | 22/40 | 3/12 |
| bánh căn ↔ bánh khọt | giống hình | 6/42 | 0/134 | 18/42 | 64/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 22/71 | 49/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 3/10 | 28/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 13/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 11/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 2/5 | 11/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 18/42 | 5/12 |
| canh ↔ bánh canh | lồng chữ | 2/14 | 0/12 | 0/14 | 5/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 6/11 | 2/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 19/34 | 19/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 3/9 | 2/19 |
| mực ↔ ốc | gần trùng chữ | 0/22 | 0/20 | 17/22 | 10/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 2/5 | 19/34 |

## B0_LLMDet_EN: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| dipping sauce | clear vegetable soup | 122 | 52% |
| steamed rice cakes | other dish | 31 | 44% |
| mini crispy pancakes | shrimp | 23 | 17% |
| cylindrical rice cake | oyster | 21 | 31% |
| square rice cake | dessert | 20 | 34% |
| mini crispy pancakes | oyster | 20 | 15% |
| dipping sauce | other dish | 18 | 8% |
| pork offal congee | clear vegetable soup | 16 | 64% |
| fresh herbs and greens | shredded salad | 14 | 9% |
| pho noodle soup | clear vegetable soup | 13 | 72% |
| mini crispy pancakes | pia pastry | 12 | 9% |
| dipping sauce | broken rice | 12 | 5% |
| mini savory pancakes | other dish | 11 | 26% |
| tapioca dumplings | shrimp | 10 | 15% |
| roast pork | sliced beef | 9 | 41% |
| hu tieu noodles | other dish | 9 | 30% |
| fresh herbs and greens | hu tieu noodles | 9 | 6% |
| crab soup | clear vegetable soup | 9 | 82% |
| mini crispy pancakes | other dish | 8 | 6% |
| fermented pork | sliced beef | 8 | 19% |

### B0_LLMDet_EN: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 25/40 | 5/12 |
| bánh căn ↔ bánh khọt | giống hình | 2/42 | 0/134 | 20/42 | 65/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 32/71 | 55/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 2/10 | 43/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 1/22 | 1/12 | 15/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 1/12 | 10/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 1/29 | 1/5 | 17/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 20/42 | 7/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 4/12 | 0/14 | 7/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 8/11 | 1/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 15/34 | 17/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 3/9 | 3/19 |
| mực ↔ ốc | gần trùng chữ | 0/22 | 0/20 | 21/22 | 7/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 1/5 | 15/34 |

## B1_L_EN: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 19 | 32% |
| steamed savory cake | square rice cake | 13 | 22% |
| clams and scallops | sea snails | 10 | 59% |
| hue beef noodle soup | crab noodle soup | 8 | 35% |
| fermented pork | fresh spring rolls | 8 | 19% |
| cylindrical rice cake | square rice cake | 8 | 12% |
| tapioca dumplings | mini crispy pancakes | 7 | 11% |
| rice vermicelli | steamed rice rolls | 7 | 30% |
| cao lau noodles | quang noodles | 7 | 24% |
| rice paper | sizzling crepe | 6 | 20% |
| quang noodles | cao lau noodles | 6 | 25% |
| oyster | sea snails | 6 | 18% |
| mini crispy pancakes | oyster | 6 | 4% |
| fermented fish noodle soup | crab noodle soup | 6 | 30% |
| sticky rice | fried rice | 5 | 20% |
| mini savory pancakes | baguette sandwich | 5 | 12% |
| hu tieu noodles | fermented fish noodle soup | 5 | 17% |
| dipping sauce | clear vegetable soup | 5 | 2% |
| vietnamese pork ham | other dish | 4 | 10% |
| thick noodle soup | crab noodle soup | 4 | 33% |

### B1_L_EN: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 31/40 | 6/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 3/134 | 23/42 | 28/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 20/71 | 31/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 4/10 | 12/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 1/12 | 9/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 1/12 | 11/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 3/5 | 8/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 23/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 0/12 | 4/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 2/11 | 2/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 18/34 | 7/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 3/9 | 2/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 17/22 | 6/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 3/5 | 18/34 |

## B3b_EN: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 18 | 31% |
| fermented pork | fresh spring rolls | 10 | 24% |
| quang noodles | cao lau noodles | 9 | 38% |
| cylindrical rice cake | square rice cake | 9 | 13% |
| clams and scallops | sea snails | 9 | 53% |
| thick noodle soup | crab noodle soup | 7 | 58% |
| rice vermicelli | steamed rice rolls | 7 | 30% |
| hue beef noodle soup | crab noodle soup | 7 | 30% |
| sizzling crepe | cylindrical rice cake | 6 | 16% |
| mini crispy pancakes | oyster | 6 | 4% |
| clear vegetable soup | dipping sauce | 6 | 43% |
| cao lau noodles | quang noodles | 6 | 21% |
| cao lau noodles | other dish | 6 | 21% |
| sticky rice | fried rice | 5 | 20% |
| rice paper | sizzling crepe | 5 | 17% |
| fermented pork | square rice cake | 5 | 12% |
| vietnamese pork ham | square rice cake | 4 | 10% |
| oyster | square rice cake | 4 | 12% |
| oyster | sea snails | 4 | 12% |
| other dish | boiled chicken | 4 | 6% |

### B3b_EN: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 31/40 | 6/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 3/134 | 27/42 | 29/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 19/71 | 22/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 4/10 | 8/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 4/12 | 11/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 4/12 | 8/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 1/5 | 5/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 27/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 1/12 | 4/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 4/11 | 0/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 24/34 | 10/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 2/9 | 2/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 13/22 | 6/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 1/5 | 24/34 |
