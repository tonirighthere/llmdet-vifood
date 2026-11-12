# Đánh giá trên `instances_test.json` (414 ảnh, 1898 box, 54 lớp)

## Tổng

| Mô hình | mAP | 95% CI (bootstrap ảnh) | AP50 | AP75 | AP_s | AP_m | AP_l | AR@100 |
|---|---|---|---|---|---|---|---|---|
| B3b_EN | 0.387 | 0.374–0.434 | 0.484 | 0.432 | 0.225 | 0.338 | 0.398 | 0.824 |
| B1_EN | 0.384 | 0.372–0.431 | 0.475 | 0.433 | 0.584 | 0.368 | 0.396 | 0.827 |
| B5_EN_it4000 | 0.375 | 0.364–0.423 | 0.469 | 0.420 | 0.204 | 0.377 | 0.387 | 0.824 |
| B5_EN_it16000 | 0.377 | 0.364–0.423 | 0.471 | 0.421 | 0.208 | 0.366 | 0.388 | 0.823 |
| B5ft_EN_it5000 | 0.389 | 0.377–0.437 | 0.485 | 0.437 | 0.225 | 0.344 | 0.401 | 0.824 |

## So ghép cặp với B3b_EN (bootstrap 1000 lần, cùng mẫu ảnh)

| Mô hình | ΔmAP (điểm) | 95% CI của Δ | P(Δ > 0) | Kết luận |
|---|---|---|---|---|
| B1_EN | -0.003 | -0.012 … +0.006 | 0.30 | chưa phân biệt được |
| B5_EN_it4000 | -0.012 | -0.019 … -0.003 | 0.00 | thấp hơn |
| B5_EN_it16000 | -0.010 | -0.016 … -0.004 | 0.00 | thấp hơn |
| B5ft_EN_it5000 | +0.002 | -0.001 … +0.006 | 0.90 | chưa phân biệt được |

## AP theo tần suất lớp (số ảnh train) — tương ứng APr / APc / APf của LVIS

| Nhóm | số lớp | B3b_EN AP / AP50 | B1_EN AP / AP50 | B5_EN_it4000 AP / AP50 | B5_EN_it16000 AP / AP50 | B5ft_EN_it5000 AP / AP50 |
|---|---|---|---|---|---|---|
| hiếm (≤60 ảnh train) | 13 | 0.300 / 0.379 | 0.295 / 0.371 | 0.300 / 0.379 | 0.295 / 0.372 | 0.299 / 0.376 |
| thường | 33 | 0.406 / 0.507 | 0.403 / 0.495 | 0.389 / 0.485 | 0.395 / 0.494 | 0.410 / 0.509 |
| phổ biến (≥151) | 8 | 0.450 / 0.557 | 0.449 / 0.559 | 0.440 / 0.547 | 0.435 / 0.540 | 0.450 / 0.560 |

## AP theo lớp (sắp theo AP của B5ft_EN_it5000, tăng dần)

| lớp | #GT test | B3b_EN AP / AP50 | B1_EN AP / AP50 | B5_EN_it4000 AP / AP50 | B5_EN_it16000 AP / AP50 | B5ft_EN_it5000 AP / AP50 |
|---|---|---|---|---|---|---|
| dessert | 12 | 0.002 / 0.002 | 0.003 / 0.003 | 0.002 / 0.003 | 0.002 / 0.003 | 0.002 / 0.003 |
| sliced beef | 11 | 0.004 / 0.006 | 0.015 / 0.018 | 0.005 / 0.006 | 0.003 / 0.005 | 0.004 / 0.005 |
| grilled pork noodle bowl | 9 | 0.027 / 0.037 | 0.038 / 0.052 | 0.037 / 0.049 | 0.030 / 0.040 | 0.029 / 0.039 |
| squid | 22 | 0.029 / 0.042 | 0.034 / 0.048 | 0.032 / 0.051 | 0.029 / 0.043 | 0.030 / 0.046 |
| boiled chicken | 11 | 0.079 / 0.091 | 0.087 / 0.100 | 0.071 / 0.082 | 0.073 / 0.086 | 0.087 / 0.101 |
| boiled vegetables | 8 | 0.096 / 0.122 | 0.129 / 0.157 | 0.129 / 0.155 | 0.113 / 0.141 | 0.095 / 0.124 |
| vietnamese pork ham | 40 | 0.153 / 0.196 | 0.107 / 0.136 | 0.118 / 0.147 | 0.134 / 0.172 | 0.152 / 0.188 |
| other dish | 65 | 0.196 / 0.246 | 0.220 / 0.280 | 0.205 / 0.260 | 0.191 / 0.242 | 0.182 / 0.232 |
| clams and scallops | 17 | 0.186 / 0.222 | 0.248 / 0.299 | 0.227 / 0.273 | 0.197 / 0.236 | 0.189 / 0.227 |
| roast pork | 22 | 0.200 / 0.228 | 0.222 / 0.258 | 0.209 / 0.242 | 0.190 / 0.217 | 0.204 / 0.231 |
| quang noodles | 24 | 0.216 / 0.291 | 0.210 / 0.292 | 0.176 / 0.242 | 0.175 / 0.241 | 0.222 / 0.298 |
| hotpot | 5 | 0.227 / 0.230 | 0.237 / 0.245 | 0.233 / 0.238 | 0.226 / 0.230 | 0.227 / 0.230 |
| shrimp | 34 | 0.206 / 0.243 | 0.211 / 0.270 | 0.204 / 0.249 | 0.207 / 0.247 | 0.231 / 0.274 |
| thick noodle soup | 12 | 0.248 / 0.283 | 0.245 / 0.276 | 0.256 / 0.293 | 0.213 / 0.246 | 0.235 / 0.269 |
| clear vegetable soup | 14 | 0.270 / 0.305 | 0.213 / 0.254 | 0.207 / 0.232 | 0.230 / 0.259 | 0.249 / 0.283 |
| fried spring rolls | 12 | 0.259 / 0.351 | 0.275 / 0.373 | 0.226 / 0.303 | 0.216 / 0.294 | 0.261 / 0.355 |
| rice vermicelli | 23 | 0.279 / 0.363 | 0.237 / 0.346 | 0.226 / 0.341 | 0.243 / 0.348 | 0.281 / 0.360 |
| square rice cake | 59 | 0.278 / 0.494 | 0.297 / 0.496 | 0.297 / 0.513 | 0.271 / 0.476 | 0.282 / 0.485 |
| hu tieu noodles | 30 | 0.275 / 0.336 | 0.282 / 0.354 | 0.245 / 0.303 | 0.273 / 0.337 | 0.282 / 0.344 |
| cao lau noodles | 29 | 0.315 / 0.400 | 0.301 / 0.384 | 0.282 / 0.375 | 0.326 / 0.416 | 0.317 / 0.404 |
| stir-fried vegetables | 11 | 0.333 / 0.371 | 0.348 / 0.388 | 0.314 / 0.352 | 0.302 / 0.338 | 0.320 / 0.359 |
| oyster | 33 | 0.325 / 0.403 | 0.309 / 0.362 | 0.316 / 0.377 | 0.326 / 0.398 | 0.331 / 0.406 |
| fried fish | 9 | 0.336 / 0.375 | 0.355 / 0.398 | 0.356 / 0.407 | 0.368 / 0.422 | 0.338 / 0.384 |
| sea snails | 20 | 0.327 / 0.388 | 0.319 / 0.386 | 0.351 / 0.413 | 0.331 / 0.392 | 0.342 / 0.407 |
| roasted chicken | 22 | 0.373 / 0.481 | 0.382 / 0.486 | 0.388 / 0.484 | 0.367 / 0.466 | 0.342 / 0.444 |
| fermented fish noodle soup | 20 | 0.358 / 0.399 | 0.376 / 0.420 | 0.379 / 0.418 | 0.371 / 0.412 | 0.360 / 0.402 |
| shredded salad | 10 | 0.370 / 0.460 | 0.352 / 0.440 | 0.353 / 0.440 | 0.385 / 0.477 | 0.375 / 0.466 |
| steamed rice rolls | 20 | 0.357 / 0.396 | 0.319 / 0.359 | 0.257 / 0.287 | 0.320 / 0.353 | 0.380 / 0.422 |
| steamed rice cakes | 71 | 0.387 / 0.830 | 0.500 / 0.758 | 0.399 / 0.756 | 0.377 / 0.805 | 0.394 / 0.834 |
| mini savory pancakes | 42 | 0.401 / 0.459 | 0.405 / 0.461 | 0.406 / 0.460 | 0.381 / 0.437 | 0.396 / 0.456 |
| crab noodle soup | 21 | 0.376 / 0.423 | 0.388 / 0.445 | 0.381 / 0.442 | 0.388 / 0.442 | 0.402 / 0.457 |
| fermented pork | 42 | 0.418 / 0.599 | 0.370 / 0.525 | 0.402 / 0.579 | 0.413 / 0.592 | 0.414 / 0.599 |
| hue beef noodle soup | 23 | 0.412 / 0.541 | 0.420 / 0.535 | 0.425 / 0.554 | 0.456 / 0.603 | 0.414 / 0.537 |
| steamed savory cake | 59 | 0.431 / 0.480 | 0.382 / 0.438 | 0.394 / 0.440 | 0.412 / 0.457 | 0.423 / 0.469 |
| fresh spring rolls | 65 | 0.418 / 0.748 | 0.435 / 0.740 | 0.438 / 0.771 | 0.441 / 0.760 | 0.433 / 0.753 |
| fried dough sticks | 12 | 0.440 / 0.497 | 0.435 / 0.494 | 0.435 / 0.490 | 0.436 / 0.493 | 0.444 / 0.500 |
| sizzling crepe | 38 | 0.486 / 0.602 | 0.495 / 0.597 | 0.492 / 0.601 | 0.480 / 0.585 | 0.480 / 0.594 |
| sticky rice | 25 | 0.501 / 0.589 | 0.461 / 0.540 | 0.462 / 0.543 | 0.480 / 0.560 | 0.508 / 0.595 |
| crab soup | 11 | 0.497 / 0.612 | 0.492 / 0.601 | 0.485 / 0.598 | 0.502 / 0.618 | 0.522 / 0.641 |
| pyramid rice dumpling | 15 | 0.537 / 0.732 | 0.522 / 0.704 | 0.495 / 0.713 | 0.502 / 0.691 | 0.551 / 0.733 |
| broken rice | 13 | 0.502 / 0.588 | 0.552 / 0.596 | 0.435 / 0.472 | 0.436 / 0.487 | 0.554 / 0.634 |
| rice paper | 30 | 0.569 / 0.710 | 0.505 / 0.644 | 0.542 / 0.686 | 0.531 / 0.677 | 0.563 / 0.709 |
| tapioca dumplings | 66 | 0.595 / 0.852 | 0.579 / 0.820 | 0.568 / 0.815 | 0.556 / 0.801 | 0.570 / 0.804 |
| whole crab | 11 | 0.611 / 0.747 | 0.492 / 0.614 | 0.563 / 0.691 | 0.547 / 0.668 | 0.583 / 0.700 |
| dipping sauce | 233 | 0.604 / 0.733 | 0.622 / 0.761 | 0.594 / 0.726 | 0.597 / 0.719 | 0.606 / 0.743 |
| baguette sandwich | 42 | 0.608 / 0.640 | 0.649 / 0.683 | 0.647 / 0.679 | 0.638 / 0.671 | 0.607 / 0.639 |
| fresh herbs and greens | 154 | 0.645 / 0.815 | 0.655 / 0.830 | 0.636 / 0.812 | 0.635 / 0.810 | 0.645 / 0.816 |
| mini crispy pancakes | 134 | 0.680 / 0.817 | 0.670 / 0.796 | 0.671 / 0.803 | 0.667 / 0.801 | 0.675 / 0.811 |
| cylindrical rice cake | 68 | 0.690 / 0.860 | 0.669 / 0.838 | 0.681 / 0.854 | 0.694 / 0.868 | 0.695 / 0.866 |
| fried rice | 19 | 0.739 / 0.857 | 0.723 / 0.852 | 0.707 / 0.832 | 0.743 / 0.863 | 0.732 / 0.857 |
| pho noodle soup | 18 | 0.726 / 0.811 | 0.701 / 0.783 | 0.646 / 0.711 | 0.671 / 0.755 | 0.738 / 0.828 |
| tofu and noodle platter | 24 | 0.743 / 0.898 | 0.690 / 0.830 | 0.717 / 0.859 | 0.722 / 0.874 | 0.753 / 0.901 |
| pia pastry | 33 | 0.760 / 0.971 | 0.751 / 0.958 | 0.751 / 0.961 | 0.746 / 0.956 | 0.757 / 0.967 |
| pork offal congee | 25 | 0.802 / 0.936 | 0.794 / 0.923 | 0.799 / 0.929 | 0.795 / 0.930 | 0.804 / 0.933 |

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

## B5_EN_it4000: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 19 | 32% |
| clams and scallops | sea snails | 9 | 53% |
| fermented pork | fresh spring rolls | 8 | 19% |
| rice vermicelli | steamed rice rolls | 7 | 30% |
| quang noodles | cao lau noodles | 7 | 29% |
| hue beef noodle soup | crab noodle soup | 7 | 30% |
| sizzling crepe | cylindrical rice cake | 6 | 16% |
| mini crispy pancakes | oyster | 6 | 4% |
| thick noodle soup | crab noodle soup | 5 | 42% |
| rice paper | sizzling crepe | 5 | 17% |
| oyster | sea snails | 5 | 15% |
| fermented pork | square rice cake | 5 | 12% |
| cao lau noodles | quang noodles | 5 | 17% |
| mini crispy pancakes | mini savory pancakes | 4 | 3% |
| hu tieu noodles | fermented fish noodle soup | 4 | 13% |
| fresh spring rolls | steamed rice rolls | 4 | 6% |
| cylindrical rice cake | square rice cake | 4 | 6% |
| sticky rice | fried rice | 3 | 12% |
| steamed savory cake | cylindrical rice cake | 3 | 5% |
| squid | boiled chicken | 3 | 14% |

### B5_EN_it4000: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 36/40 | 9/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 4/134 | 29/42 | 32/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 19/71 | 33/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 4/10 | 8/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 14/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 12/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 2/5 | 10/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 29/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 1/12 | 12/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 5/11 | 4/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 24/34 | 9/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 4/9 | 4/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 15/22 | 8/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 2/5 | 24/34 |

## B5_EN_it16000: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 19 | 32% |
| quang noodles | cao lau noodles | 9 | 38% |
| cylindrical rice cake | square rice cake | 9 | 13% |
| clams and scallops | sea snails | 9 | 53% |
| fermented pork | fresh spring rolls | 8 | 19% |
| hue beef noodle soup | crab noodle soup | 7 | 30% |
| thick noodle soup | crab noodle soup | 6 | 50% |
| sizzling crepe | cylindrical rice cake | 6 | 16% |
| rice vermicelli | steamed rice rolls | 6 | 26% |
| mini crispy pancakes | oyster | 6 | 4% |
| cao lau noodles | quang noodles | 6 | 21% |
| sticky rice | fried rice | 5 | 20% |
| rice paper | sizzling crepe | 5 | 17% |
| pia pastry | mini savory pancakes | 5 | 15% |
| fermented pork | square rice cake | 5 | 12% |
| shrimp | whole crab | 4 | 12% |
| oyster | sea snails | 4 | 12% |
| other dish | boiled chicken | 4 | 6% |
| hu tieu noodles | pho noodle soup | 4 | 13% |
| hu tieu noodles | fermented fish noodle soup | 4 | 13% |

### B5_EN_it16000: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 33/40 | 9/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 3/134 | 28/42 | 31/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 19/71 | 33/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 4/10 | 14/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 13/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 10/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 1/5 | 8/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 28/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 1/12 | 9/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 5/11 | 2/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 23/34 | 13/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 2/9 | 3/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 15/22 | 7/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 1/5 | 23/34 |

## B5ft_EN_it5000: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 18 | 31% |
| quang noodles | cao lau noodles | 10 | 42% |
| clams and scallops | sea snails | 9 | 53% |
| cylindrical rice cake | square rice cake | 8 | 12% |
| thick noodle soup | crab noodle soup | 7 | 58% |
| hue beef noodle soup | crab noodle soup | 7 | 30% |
| fermented pork | fresh spring rolls | 7 | 17% |
| sizzling crepe | cylindrical rice cake | 6 | 16% |
| rice vermicelli | steamed rice rolls | 6 | 26% |
| mini crispy pancakes | oyster | 6 | 4% |
| clear vegetable soup | dipping sauce | 6 | 43% |
| cao lau noodles | quang noodles | 6 | 21% |
| sticky rice | fried rice | 5 | 20% |
| rice paper | sizzling crepe | 5 | 17% |
| fermented pork | square rice cake | 5 | 12% |
| cao lau noodles | other dish | 5 | 17% |
| pia pastry | mini savory pancakes | 4 | 12% |
| oyster | sea snails | 4 | 12% |
| other dish | boiled chicken | 4 | 6% |
| hu tieu noodles | pho noodle soup | 4 | 13% |

### B5ft_EN_it5000: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 35/40 | 7/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 3/134 | 26/42 | 31/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 19/71 | 28/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 4/10 | 11/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 13/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 5/12 | 8/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 1/5 | 6/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 26/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 1/12 | 4/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 4/11 | 0/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 23/34 | 9/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 4/9 | 2/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 14/22 | 6/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 1/5 | 23/34 |
