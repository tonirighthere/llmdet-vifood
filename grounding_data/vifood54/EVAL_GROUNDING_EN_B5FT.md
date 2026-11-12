# Grounding câu tự nhiên trên test ViFood-54 (inference)

- 414 ảnh test; prompt chỉ chứa lớp có mặt; 1 entity = 1 lớp trong câu. IoU ≥ 0.5.
- R@1: box điểm cao nhất của entity đúng; R@n: tỉ lệ box GT tìm được bằng n box điểm cao nhất (n = số box GT của lớp).
- Số entity: names 942, L1 1884, L2 3768, L2_taste 3768

| Mô hình | names R@1 | L1 R@1 | L2 R@1 | L2_taste R@1 | names R@n | L1 R@n | L2 R@n | L2_taste R@n |
|---|---|---|---|---|---|---|---|---|
| B5ft_EN_it5000 | 0.860 | 0.811 | 0.831 | 0.829 | 0.848 | 0.798 | 0.816 | 0.808 |

## R@1 theo lớp: L2 so với names (lớp ≥ 5 entity test)

| lớp | B5ft_EN_it5000 names / L2 / L2_taste |
|---|---|
| dipping sauce | 0.92 / 0.90 / 0.90 |
| fresh herbs and greens | 0.92 / 0.89 / 0.90 |
| other dish | 0.68 / 0.59 / 0.59 |
| mini crispy pancakes | 0.91 / 0.88 / 0.87 |
| quang noodles | 1.00 / 0.95 / 0.97 |
| shrimp | 0.76 / 0.61 / 0.62 |
| sizzling crepe | 1.00 / 0.99 / 0.99 |
| rice paper | 1.00 / 1.00 / 1.00 |
| cylindrical rice cake | 1.00 / 0.99 / 0.96 |
| vietnamese pork ham | 0.61 / 0.62 / 0.56 |
| pork offal congee | 1.00 / 1.00 / 0.97 |
| roast pork | 0.88 / 0.97 / 0.98 |
| fresh spring rolls | 0.94 / 0.91 / 0.88 |
| sticky rice | 0.88 / 0.86 / 0.86 |
| baguette sandwich | 0.93 / 0.83 / 0.90 |
| rice vermicelli | 1.00 / 0.80 / 0.80 |
| cao lau noodles | 1.00 / 0.98 / 0.97 |
| pho noodle soup | 1.00 / 1.00 / 1.00 |
| fried rice | 1.00 / 1.00 / 1.00 |
| crab noodle soup | 1.00 / 1.00 / 1.00 |
| hue beef noodle soup | 0.92 / 1.00 / 1.00 |
| clear vegetable soup | 0.77 / 0.73 / 0.73 |
| oyster | 0.75 / 0.75 / 0.69 |
| tapioca dumplings | 0.58 / 0.81 / 0.81 |
| tofu and noodle platter | 1.00 / 0.94 / 0.94 |
| roasted chicken | 0.83 / 0.75 / 0.79 |
| sea snails | 0.73 / 0.59 / 0.61 |
| mini savory pancakes | 0.73 / 0.66 / 0.68 |
| broken rice | 0.36 / 0.55 / 0.45 |
| hu tieu noodles | 1.00 / 0.91 / 0.93 |
| squid | 0.30 / 0.30 / 0.35 |
| stir-fried vegetables | 0.70 / 0.70 / 0.68 |
| fried dough sticks | 1.00 / 0.97 / 0.97 |
| steamed rice cakes | 0.60 / 0.80 / 0.75 |
| steamed rice rolls | 0.70 / 0.75 / 0.75 |
| shredded salad | 0.67 / 0.67 / 0.58 |
| fried fish | 0.78 / 0.86 / 0.86 |
| boiled chicken | 0.78 / 0.42 / 0.50 |
| pyramid rice dumpling | 0.89 / 0.81 / 0.89 |
| dessert | 0.25 / 0.34 / 0.28 |
| pia pastry | 1.00 / 0.97 / 0.97 |
| square rice cake | 0.88 / 0.84 / 0.84 |
| fried spring rolls | 0.75 / 0.59 / 0.47 |
| thick noodle soup | 0.88 / 0.88 / 0.88 |
| boiled vegetables | 0.75 / 0.66 / 0.62 |
| whole crab | 0.86 / 0.79 / 0.79 |
| clams and scallops | 0.71 / 0.39 / 0.32 |
| fermented pork | 0.86 / 0.79 / 0.79 |
| grilled pork noodle bowl | 0.57 / 0.54 / 0.50 |
| fermented fish noodle soup | 1.00 / 1.00 / 1.00 |
| steamed savory cake | 0.71 / 0.71 / 0.64 |
| crab soup | 1.00 / 1.00 / 1.00 |
| sliced beef | 0.86 / 0.86 / 0.86 |
| hotpot | 0.60 / 0.60 / 0.70 |
