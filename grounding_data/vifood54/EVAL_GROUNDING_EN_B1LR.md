# Grounding câu tự nhiên trên test ViFood-54 (inference)

- 414 ảnh test; prompt chỉ chứa lớp có mặt; 1 entity = 1 lớp trong câu. IoU ≥ 0.5.
- R@1: box điểm cao nhất của entity đúng; R@n: tỉ lệ box GT tìm được bằng n box điểm cao nhất (n = số box GT của lớp).
- Số entity: names 942, L1 1884, L2 3768, L2_taste 3768

| Mô hình | names R@1 | L1 R@1 | L2 R@1 | L2_taste R@1 | names R@n | L1 R@n | L2 R@n | L2_taste R@n |
|---|---|---|---|---|---|---|---|---|
| B1_EN_lr | 0.897 | 0.749 | 0.639 | 0.666 | 0.878 | 0.731 | 0.650 | 0.667 |

## R@1 theo lớp: L2 so với names (lớp ≥ 5 entity test)

| lớp | B1_EN_lr names / L2 / L2_taste |
|---|---|
| dipping sauce | 0.91 / 0.57 / 0.58 |
| fresh herbs and greens | 0.94 / 0.61 / 0.73 |
| other dish | 0.78 / 0.57 / 0.53 |
| mini crispy pancakes | 0.91 / 0.62 / 0.63 |
| quang noodles | 1.00 / 0.88 / 0.93 |
| shrimp | 0.67 / 0.67 / 0.62 |
| sizzling crepe | 1.00 / 0.99 / 0.97 |
| rice paper | 1.00 / 0.70 / 0.88 |
| cylindrical rice cake | 1.00 / 0.34 / 0.39 |
| vietnamese pork ham | 0.78 / 0.36 / 0.36 |
| pork offal congee | 1.00 / 0.72 / 0.69 |
| roast pork | 0.94 / 0.75 / 0.80 |
| fresh spring rolls | 1.00 / 0.67 / 0.70 |
| sticky rice | 0.94 / 0.80 / 0.78 |
| baguette sandwich | 0.93 / 0.62 / 0.68 |
| rice vermicelli | 1.00 / 0.35 / 0.38 |
| cao lau noodles | 0.93 / 0.77 / 0.75 |
| pho noodle soup | 1.00 / 0.93 / 0.93 |
| fried rice | 1.00 / 0.93 / 0.97 |
| crab noodle soup | 1.00 / 0.88 / 0.87 |
| hue beef noodle soup | 1.00 / 0.88 / 0.90 |
| clear vegetable soup | 0.92 / 0.54 / 0.54 |
| oyster | 0.92 / 0.75 / 0.73 |
| tapioca dumplings | 0.75 / 0.52 / 0.60 |
| tofu and noodle platter | 1.00 / 0.81 / 0.94 |
| roasted chicken | 0.83 / 0.71 / 0.73 |
| sea snails | 0.73 / 0.50 / 0.50 |
| mini savory pancakes | 0.82 / 0.59 / 0.68 |
| broken rice | 0.73 / 0.89 / 0.82 |
| hu tieu noodles | 1.00 / 0.89 / 0.86 |
| squid | 0.40 / 0.35 / 0.38 |
| stir-fried vegetables | 0.70 / 0.62 / 0.60 |
| fried dough sticks | 1.00 / 0.88 / 0.88 |
| steamed rice cakes | 0.80 / 0.23 / 0.23 |
| steamed rice rolls | 0.80 / 0.80 / 0.80 |
| shredded salad | 0.89 / 0.56 / 0.58 |
| fried fish | 1.00 / 0.78 / 0.83 |
| boiled chicken | 0.89 / 0.61 / 0.67 |
| pyramid rice dumpling | 0.89 / 0.78 / 0.81 |
| dessert | 0.50 / 0.19 / 0.22 |
| pia pastry | 1.00 / 0.41 / 0.50 |
| square rice cake | 0.88 / 0.50 / 0.56 |
| fried spring rolls | 1.00 / 0.41 / 0.25 |
| thick noodle soup | 0.88 / 0.75 / 0.75 |
| boiled vegetables | 0.88 / 0.50 / 0.47 |
| whole crab | 0.71 / 0.75 / 0.75 |
| clams and scallops | 0.86 / 0.71 / 0.61 |
| fermented pork | 0.57 / 0.50 / 0.54 |
| grilled pork noodle bowl | 0.71 / 0.50 / 0.57 |
| fermented fish noodle soup | 1.00 / 0.93 / 0.96 |
| steamed savory cake | 0.86 / 0.21 / 0.21 |
| crab soup | 1.00 / 0.93 / 0.89 |
| sliced beef | 0.86 / 0.71 / 0.61 |
| hotpot | 0.80 / 0.65 / 0.70 |
