# Grounding câu tự nhiên trên claude ViFood-54 (inference)

- 60 ảnh claude; prompt chỉ chứa lớp có mặt; 1 entity = 1 lớp trong câu. IoU ≥ 0.5.
- R@1: box điểm cao nhất của entity đúng; R@n: tỉ lệ box GT tìm được bằng n box điểm cao nhất (n = số box GT của lớp).
- Số entity: names 206, L1 412, L2 824, L2_taste 824, HUMAN 145

| Mô hình | names R@1 | L1 R@1 | L2 R@1 | L2_taste R@1 | HUMAN R@1 | names R@n | L1 R@n | L2 R@n | L2_taste R@n | HUMAN R@n |
|---|---|---|---|---|---|---|---|---|---|---|
| B1-EN-lr@10k | 0.883 | 0.672 | 0.598 | 0.593 | 0.634 | 0.864 | 0.663 | 0.572 | 0.577 | 0.629 |
| B1ft-EN-lr | 0.879 | 0.694 | 0.601 | 0.587 | 0.600 | 0.862 | 0.678 | 0.575 | 0.578 | 0.604 |
| B3b-từ-B1-EN-lr | 0.883 | 0.816 | 0.858 | 0.854 | 0.834 | 0.856 | 0.804 | 0.834 | 0.831 | 0.786 |
| B3b-EN-lr | 0.830 | 0.799 | 0.854 | 0.853 | 0.862 | 0.816 | 0.786 | 0.825 | 0.818 | 0.814 |

## R@1 theo lớp: L2 so với names (lớp ≥ 5 entity test)

| lớp | B1-EN-lr@10k names / L2 / L2_taste | B1ft-EN-lr names / L2 / L2_taste | B3b-từ-B1-EN-lr names / L2 / L2_taste | B3b-EN-lr names / L2 / L2_taste |
|---|---|---|---|---|
| dipping sauce | 0.97 / 0.64 / 0.57 | 0.97 / 0.58 / 0.57 | 0.94 / 0.96 / 0.97 | 0.97 / 0.97 / 0.97 |
| fresh herbs and greens | 0.96 / 0.62 / 0.69 | 0.96 / 0.63 / 0.65 | 0.93 / 0.89 / 0.88 | 0.93 / 0.87 / 0.87 |
| other dish | 0.75 / 0.65 / 0.58 | 0.75 / 0.71 / 0.54 | 0.75 / 0.73 / 0.75 | 0.75 / 0.62 / 0.65 |
| vietnamese pork ham | 0.75 / 0.25 / 0.28 | 0.62 / 0.25 / 0.31 | 0.88 / 0.84 / 0.84 | 0.50 / 0.75 / 0.75 |
| roast pork | 1.00 / 0.62 / 0.67 | 1.00 / 0.71 / 0.67 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| clear vegetable soup | 0.83 / 0.33 / 0.38 | 0.83 / 0.33 / 0.33 | 0.83 / 0.67 / 0.62 | 0.67 / 0.79 / 0.75 |
| shrimp | 1.00 / 0.75 / 0.79 | 1.00 / 0.83 / 0.79 | 1.00 / 0.75 / 0.71 | 0.67 / 0.75 / 0.71 |
| rice vermicelli | 1.00 / 0.35 / 0.40 | 1.00 / 0.40 / 0.50 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
