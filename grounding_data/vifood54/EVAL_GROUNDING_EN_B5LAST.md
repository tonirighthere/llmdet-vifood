# Grounding câu tự nhiên trên test ViFood-54 (inference)

- 414 ảnh test; prompt chỉ chứa lớp có mặt; 1 entity = 1 lớp trong câu. IoU ≥ 0.5.
- R@1: box điểm cao nhất của entity đúng; R@n: tỉ lệ box GT tìm được bằng n box điểm cao nhất (n = số box GT của lớp).
- Số entity: names 942, L1 1884, L2 3768, L2_taste 3768

| Mô hình | names R@1 | L1 R@1 | L2 R@1 | L2_taste R@1 | names R@n | L1 R@n | L2 R@n | L2_taste R@n |
|---|---|---|---|---|---|---|---|---|
| B5_EN_last | 0.854 | 0.775 | 0.782 | 0.780 | 0.846 | 0.760 | 0.760 | 0.757 |

## R@1 theo lớp: L2 so với names (lớp ≥ 5 entity test)

| lớp | B5_EN_last names / L2 / L2_taste |
|---|---|
| dipping sauce | 0.91 / 0.82 / 0.82 |
| fresh herbs and greens | 0.92 / 0.88 / 0.88 |
| other dish | 0.65 / 0.54 / 0.55 |
| mini crispy pancakes | 0.91 / 0.80 / 0.79 |
| quang noodles | 0.95 / 0.95 / 0.95 |
| shrimp | 0.76 / 0.61 / 0.58 |
| sizzling crepe | 1.00 / 1.00 / 0.99 |
| rice paper | 1.00 / 0.99 / 0.99 |
| cylindrical rice cake | 1.00 / 0.72 / 0.78 |
| vietnamese pork ham | 0.67 / 0.50 / 0.50 |
| pork offal congee | 1.00 / 0.81 / 0.79 |
| roast pork | 0.88 / 0.94 / 0.97 |
| fresh spring rolls | 0.94 / 0.91 / 0.91 |
| sticky rice | 0.94 / 0.84 / 0.81 |
| baguette sandwich | 0.93 / 0.77 / 0.83 |
| rice vermicelli | 1.00 / 0.70 / 0.67 |
| cao lau noodles | 1.00 / 0.95 / 0.95 |
| pho noodle soup | 1.00 / 0.95 / 0.98 |
| fried rice | 1.00 / 1.00 / 1.00 |
| crab noodle soup | 1.00 / 1.00 / 1.00 |
| hue beef noodle soup | 0.92 / 1.00 / 1.00 |
| clear vegetable soup | 0.77 / 0.67 / 0.67 |
| oyster | 0.75 / 0.65 / 0.65 |
| tapioca dumplings | 0.58 / 0.75 / 0.79 |
| tofu and noodle platter | 1.00 / 0.85 / 0.90 |
| roasted chicken | 0.83 / 0.77 / 0.75 |
| sea snails | 0.64 / 0.59 / 0.57 |
| mini savory pancakes | 0.73 / 0.77 / 0.70 |
| broken rice | 0.27 / 0.61 / 0.48 |
| hu tieu noodles | 1.00 / 0.93 / 0.89 |
| squid | 0.30 / 0.35 / 0.33 |
| stir-fried vegetables | 0.60 / 0.53 / 0.62 |
| fried dough sticks | 1.00 / 1.00 / 1.00 |
| steamed rice cakes | 0.60 / 0.47 / 0.38 |
| steamed rice rolls | 0.70 / 0.78 / 0.78 |
| shredded salad | 0.67 / 0.67 / 0.58 |
| fried fish | 0.78 / 0.81 / 0.86 |
| boiled chicken | 0.67 / 0.42 / 0.50 |
| pyramid rice dumpling | 0.89 / 0.75 / 0.81 |
| dessert | 0.25 / 0.31 / 0.22 |
| pia pastry | 1.00 / 0.72 / 0.75 |
| square rice cake | 0.88 / 0.72 / 0.72 |
| fried spring rolls | 0.75 / 0.50 / 0.38 |
| thick noodle soup | 0.88 / 0.84 / 0.84 |
| boiled vegetables | 0.75 / 0.56 / 0.50 |
| whole crab | 1.00 / 0.82 / 0.89 |
| clams and scallops | 0.71 / 0.50 / 0.46 |
| fermented pork | 0.86 / 0.71 / 0.71 |
| grilled pork noodle bowl | 0.57 / 0.50 / 0.50 |
| fermented fish noodle soup | 1.00 / 1.00 / 0.96 |
| steamed savory cake | 0.71 / 0.43 / 0.39 |
| crab soup | 1.00 / 1.00 / 1.00 |
| sliced beef | 0.71 / 0.79 / 0.79 |
| hotpot | 0.60 / 0.60 / 0.60 |
