# Biến thể prompt do VLM chọn (T9, không gọi lại Gemini)

- 199/414 ảnh test có kết quả VLM (phần còn lại lỗi 503/504/429, bị bỏ — khác EVAL_VLM_PROMPT.md, nơi ảnh lỗi dùng 54 tên)
- Bootstrap ghép cặp theo ảnh: 500 mẫu, cùng mẫu cho mọi prompt; Δ so với full54
- Nhóm dễ nhầm (vlm+all): bánh chưng/bánh tét, ngao sò/ốc, mì Quảng/cao lầu

| Prompt | số lớp TB/ảnh | mAP | AP50 | ΔmAP | 95% CI |
|---|---|---|---|---|---|
| full54 | 54.0 | 0.372 | 0.478 | +0.000 | +0.000 … +0.000 |
| vlm | 2.5 | 0.438 | 0.559 | +0.066 | -0.002 … +0.114 |
| vlm+map | 2.5 | 0.441 | 0.562 | +0.069 | +0.002 … +0.117 |
| vlm+map+kh | 2.7 | 0.444 | 0.565 | +0.072 | +0.006 … +0.119 |
| vlm+all | 2.9 | 0.439 | 0.558 | +0.068 | +0.004 … +0.117 |
| oracle | 2.1 | 0.633 | 0.819 | +0.262 | +0.189 … +0.282 |

## So từng bước thêm (ΔmAP ghép cặp)

| so sánh | ΔmAP | 95% CI |
|---|---|---|
| vlm+map − vlm | +0.003 | -0.002 … +0.011 |
| vlm+map+kh − vlm+map | +0.003 | -0.002 … +0.007 |
| vlm+all − vlm+map+kh | -0.005 | -0.017 … +0.009 |
