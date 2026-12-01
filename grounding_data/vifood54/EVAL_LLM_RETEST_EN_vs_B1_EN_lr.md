# Đánh giá trên `instances_test.json` (414 ảnh, 1898 box, 54 lớp)

## Tổng

| Mô hình | mAP | 95% CI (bootstrap ảnh) | AP50 | AP75 | AP_s | AP_m | AP_l | AR@100 |
|---|---|---|---|---|---|---|---|---|
| B1_EN | 0.384 | 0.372–0.431 | 0.475 | 0.433 | 0.584 | 0.368 | 0.396 | 0.827 |
| B1_EN_lr | 0.520 | 0.507–0.570 | 0.638 | 0.589 | 0.601 | 0.469 | 0.533 | 0.847 |
| B3b_EN_lr | 0.438 | 0.426–0.484 | 0.540 | 0.494 | 0.225 | 0.414 | 0.448 | 0.836 |

## So ghép cặp với B1_EN_lr (bootstrap 1000 lần, cùng mẫu ảnh)

| Mô hình | ΔmAP (điểm) | 95% CI của Δ | P(Δ > 0) | Kết luận |
|---|---|---|---|---|
| B1_EN | -0.136 | -0.162 … -0.113 | 0.00 | thấp hơn |
| B3b_EN_lr | -0.082 | -0.106 … -0.060 | 0.00 | thấp hơn |

## AP theo tần suất lớp (số ảnh train) — tương ứng APr / APc / APf của LVIS

| Nhóm | số lớp | B1_EN AP / AP50 | B1_EN_lr AP / AP50 | B3b_EN_lr AP / AP50 |
|---|---|---|---|---|
| hiếm (≤60 ảnh train) | 13 | 0.295 / 0.371 | 0.433 / 0.528 | 0.326 / 0.409 |
| thường | 33 | 0.403 / 0.495 | 0.538 / 0.662 | 0.465 / 0.571 |
| phổ biến (≥151) | 8 | 0.449 / 0.559 | 0.585 / 0.719 | 0.506 / 0.626 |

## AP theo lớp (sắp theo AP của B3b_EN_lr, tăng dần)

| lớp | #GT test | B1_EN AP / AP50 | B1_EN_lr AP / AP50 | B3b_EN_lr AP / AP50 |
|---|---|---|---|---|
| dessert | 12 | 0.003 / 0.003 | 0.117 / 0.143 | 0.009 / 0.011 |
| sliced beef | 11 | 0.015 / 0.018 | 0.133 / 0.159 | 0.015 / 0.019 |
| grilled pork noodle bowl | 9 | 0.038 / 0.052 | 0.267 / 0.291 | 0.036 / 0.048 |
| squid | 22 | 0.034 / 0.048 | 0.102 / 0.146 | 0.044 / 0.072 |
| boiled vegetables | 8 | 0.129 / 0.157 | 0.619 / 0.649 | 0.129 / 0.176 |
| boiled chicken | 11 | 0.087 / 0.100 | 0.596 / 0.687 | 0.173 / 0.195 |
| roast pork | 22 | 0.222 / 0.258 | 0.270 / 0.311 | 0.202 / 0.228 |
| shrimp | 34 | 0.211 / 0.270 | 0.301 / 0.386 | 0.223 / 0.272 |
| other dish | 65 | 0.220 / 0.280 | 0.327 / 0.444 | 0.231 / 0.291 |
| hotpot | 5 | 0.237 / 0.245 | 0.269 / 0.284 | 0.232 / 0.236 |
| fried spring rolls | 12 | 0.275 / 0.373 | 0.366 / 0.402 | 0.258 / 0.334 |
| clams and scallops | 17 | 0.248 / 0.299 | 0.306 / 0.380 | 0.287 / 0.349 |
| hu tieu noodles | 30 | 0.282 / 0.354 | 0.350 / 0.436 | 0.291 / 0.366 |
| clear vegetable soup | 14 | 0.213 / 0.254 | 0.369 / 0.410 | 0.308 / 0.362 |
| vietnamese pork ham | 40 | 0.107 / 0.136 | 0.309 / 0.372 | 0.332 / 0.394 |
| square rice cake | 59 | 0.297 / 0.496 | 0.466 / 0.765 | 0.334 / 0.555 |
| rice vermicelli | 23 | 0.237 / 0.346 | 0.532 / 0.698 | 0.340 / 0.448 |
| thick noodle soup | 12 | 0.245 / 0.276 | 0.504 / 0.600 | 0.359 / 0.411 |
| cao lau noodles | 29 | 0.301 / 0.384 | 0.552 / 0.728 | 0.359 / 0.442 |
| shredded salad | 10 | 0.352 / 0.440 | 0.544 / 0.665 | 0.362 / 0.435 |
| stir-fried vegetables | 11 | 0.348 / 0.388 | 0.407 / 0.456 | 0.367 / 0.415 |
| fermented fish noodle soup | 20 | 0.376 / 0.420 | 0.623 / 0.721 | 0.376 / 0.433 |
| fermented pork | 42 | 0.370 / 0.525 | 0.308 / 0.448 | 0.383 / 0.537 |
| oyster | 33 | 0.309 / 0.362 | 0.525 / 0.622 | 0.396 / 0.469 |
| roasted chicken | 22 | 0.382 / 0.486 | 0.420 / 0.571 | 0.414 / 0.519 |
| fresh spring rolls | 65 | 0.435 / 0.740 | 0.451 / 0.750 | 0.414 / 0.714 |
| sea snails | 20 | 0.319 / 0.386 | 0.502 / 0.597 | 0.417 / 0.487 |
| mini savory pancakes | 42 | 0.405 / 0.461 | 0.490 / 0.572 | 0.424 / 0.492 |
| quang noodles | 24 | 0.210 / 0.292 | 0.707 / 0.824 | 0.430 / 0.535 |
| crab noodle soup | 21 | 0.388 / 0.445 | 0.612 / 0.706 | 0.436 / 0.521 |
| hue beef noodle soup | 23 | 0.420 / 0.535 | 0.514 / 0.651 | 0.437 / 0.547 |
| steamed rice cakes | 71 | 0.500 / 0.758 | 0.464 / 0.787 | 0.466 / 0.842 |
| fried fish | 9 | 0.355 / 0.398 | 0.588 / 0.692 | 0.499 / 0.579 |
| whole crab | 11 | 0.492 / 0.614 | 0.407 / 0.481 | 0.502 / 0.616 |
| fried dough sticks | 12 | 0.435 / 0.494 | 0.573 / 0.666 | 0.513 / 0.589 |
| steamed savory cake | 59 | 0.382 / 0.438 | 0.556 / 0.632 | 0.536 / 0.598 |
| sticky rice | 25 | 0.461 / 0.540 | 0.619 / 0.709 | 0.555 / 0.650 |
| sizzling crepe | 38 | 0.495 / 0.597 | 0.601 / 0.733 | 0.565 / 0.684 |
| steamed rice rolls | 20 | 0.319 / 0.359 | 0.603 / 0.715 | 0.568 / 0.640 |
| pyramid rice dumpling | 15 | 0.522 / 0.704 | 0.478 / 0.666 | 0.571 / 0.760 |
| tapioca dumplings | 66 | 0.579 / 0.820 | 0.640 / 0.906 | 0.598 / 0.836 |
| dipping sauce | 233 | 0.622 / 0.761 | 0.671 / 0.825 | 0.612 / 0.755 |
| rice paper | 30 | 0.505 / 0.644 | 0.699 / 0.853 | 0.641 / 0.796 |
| baguette sandwich | 42 | 0.649 / 0.683 | 0.752 / 0.809 | 0.651 / 0.692 |
| fresh herbs and greens | 154 | 0.655 / 0.830 | 0.698 / 0.883 | 0.654 / 0.847 |
| crab soup | 11 | 0.492 / 0.601 | 0.823 / 0.962 | 0.676 / 0.811 |
| mini crispy pancakes | 134 | 0.670 / 0.796 | 0.673 / 0.806 | 0.693 / 0.829 |
| cylindrical rice cake | 68 | 0.669 / 0.838 | 0.737 / 0.911 | 0.711 / 0.878 |
| pia pastry | 33 | 0.751 / 0.958 | 0.734 / 0.944 | 0.728 / 0.930 |
| broken rice | 13 | 0.552 / 0.596 | 0.773 / 0.931 | 0.742 / 0.887 |
| fried rice | 19 | 0.723 / 0.852 | 0.719 / 0.811 | 0.743 / 0.848 |
| tofu and noodle platter | 24 | 0.690 / 0.830 | 0.833 / 0.998 | 0.797 / 0.955 |
| pho noodle soup | 18 | 0.701 / 0.783 | 0.743 / 0.874 | 0.801 / 0.892 |
| pork offal congee | 25 | 0.794 / 0.923 | 0.826 / 0.995 | 0.806 / 0.947 |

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

## B1_EN_lr: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 16 | 27% |
| fermented pork | fresh spring rolls | 10 | 24% |
| hue beef noodle soup | crab noodle soup | 9 | 39% |
| clams and scallops | sea snails | 8 | 47% |
| fermented fish noodle soup | other dish | 7 | 35% |
| cao lau noodles | quang noodles | 7 | 24% |
| mini crispy pancakes | oyster | 6 | 4% |
| hu tieu noodles | pho noodle soup | 6 | 20% |
| cao lau noodles | crab noodle soup | 6 | 21% |
| vietnamese pork ham | other dish | 5 | 12% |
| rice vermicelli | steamed rice rolls | 5 | 22% |
| clams and scallops | oyster | 5 | 29% |
| sticky rice | fried rice | 4 | 16% |
| squid | stir-fried vegetables | 4 | 18% |
| sizzling crepe | mini crispy pancakes | 4 | 11% |
| oyster | cylindrical rice cake | 4 | 12% |
| mini savory pancakes | baguette sandwich | 4 | 10% |
| hu tieu noodles | hue beef noodle soup | 4 | 13% |
| dessert | dipping sauce | 4 | 33% |
| stir-fried vegetables | other dish | 3 | 27% |

### B1_EN_lr: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 1/12 | 14/40 | 4/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 2/134 | 25/42 | 27/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 2/71 | 0/66 | 5/71 | 4/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 1/10 | 10/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 2/12 | 7/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 2/12 | 12/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 1/5 | 2/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 25/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 0/12 | 2/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 6/11 | 0/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 16/34 | 0/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 2/9 | 1/19 |
| mực ↔ ốc | gần trùng chữ | 0/22 | 0/20 | 14/22 | 4/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 1/5 | 16/34 |

## B3b_EN_lr: nhầm lẫn (score ≥ 0.3, IoU ≥ 0.5)

| GT | dự đoán thành | số box | % GT của lớp |
|---|---|---|---|
| square rice cake | cylindrical rice cake | 19 | 32% |
| fermented pork | fresh spring rolls | 8 | 19% |
| crab noodle soup | hue beef noodle soup | 8 | 38% |
| clams and scallops | sea snails | 8 | 47% |
| cao lau noodles | quang noodles | 8 | 28% |
| rice vermicelli | steamed rice rolls | 7 | 30% |
| quang noodles | cao lau noodles | 6 | 25% |
| mini crispy pancakes | oyster | 6 | 4% |
| sticky rice | fried rice | 5 | 20% |
| pia pastry | mini savory pancakes | 5 | 15% |
| other dish | oyster | 5 | 8% |
| fermented pork | square rice cake | 5 | 12% |
| clear vegetable soup | dipping sauce | 5 | 36% |
| vietnamese pork ham | other dish | 4 | 10% |
| squid | boiled chicken | 4 | 18% |
| hue beef noodle soup | crab noodle soup | 4 | 17% |
| fresh spring rolls | steamed rice rolls | 4 | 6% |
| thick noodle soup | crab noodle soup | 3 | 25% |
| rice paper | sizzling crepe | 3 | 10% |
| mini savory pancakes | baguette sandwich | 3 | 7% |

### B3b_EN_lr: cặp theo dõi

| cặp | lý do | a→b | b→a | bỏ sót a | bỏ sót b |
|---|---|---|---|---|---|
| chả giò ↔ nem rán | giống hình | 0/40 | 0/12 | 26/40 | 5/12 |
| bánh căn ↔ bánh khọt | giống hình | 0/42 | 1/134 | 26/42 | 28/134 |
| bánh bèo ↔ bánh bột lọc | giống hình | 0/71 | 0/66 | 12/71 | 18/66 |
| gỏi ↔ gỏi cuốn | giống hình + lồng chữ | 0/10 | 0/65 | 3/10 | 12/65 |
| quẩy ↔ gà quay | dính chữ (quay) | 0/12 | 0/22 | 3/12 | 10/22 |
| quẩy ↔ heo quay | dính chữ (quay) | 0/12 | 0/22 | 3/12 | 9/22 |
| lẩu ↔ cao lầu | dính chữ (lau) | 0/5 | 0/29 | 2/5 | 8/29 |
| bánh căn ↔ bánh canh | dính chữ (can) | 0/42 | 0/12 | 26/42 | 0/12 |
| canh ↔ bánh canh | lồng chữ | 0/14 | 0/12 | 6/14 | 0/12 |
| cua ↔ súp cua | lồng chữ | 0/11 | 0/11 | 6/11 | 0/11 |
| tôm ↔ bún đậu mắm tôm | lồng chữ | 0/34 | 0/24 | 19/34 | 2/24 |
| cá chiên ↔ cơm chiên | gần trùng chữ | 0/9 | 0/19 | 3/9 | 2/19 |
| mực ↔ ốc | gần trùng chữ | 1/22 | 0/20 | 14/22 | 6/20 |
| lẩu ↔ tôm | gần trùng chữ | 0/5 | 0/34 | 2/5 | 19/34 |
