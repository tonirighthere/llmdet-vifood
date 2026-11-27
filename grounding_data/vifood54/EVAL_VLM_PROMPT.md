# Đánh giá end-to-end: prompt do VLM chọn so với prompt đủ 54 tên (test ViFood-54)

> **Lưu ý (13/11):** chỉ 199/414 ảnh có kết quả VLM. Từ ~01:00 ngày 13/11 mọi model Gemini trả 429 (hết quota ngày), nên 215 ảnh còn lại dùng 54 tên và hàng `vlm` dưới đây là hỗn hợp (199 ảnh prompt VLM + 215 ảnh full54). Bảng A chỉ tính trên 199 ảnh có kết quả. So sánh sạch trên đúng 199 ảnh đó: `EVAL_VLM_PROMPT_VARIANTS.md`. Chạy lại `scripts/vifood54/run_t9_vlm_prompt.sh` sau khi quota reset để bổ sung (ảnh đã có kết quả không gọi lại).

- Detector: B3b-EN: OD + caption, prompt tiếng Anh (tốt nhất); 414 ảnh; VLM: gemini-3.5-flash-lite (kết quả lưu ở `grounding_data/vifood54/vlm_prompt_test.jsonl`)
- Ảnh VLM lỗi hoặc không nêu món nào (dùng 54 tên): 215

## A. VLM liệt kê món (theo cặp ảnh–lớp)

| Precision | Recall | F1 | đúng | thừa | sót |
|---|---|---|---|---|---|
| 0.690 | 0.837 | 0.756 | 343 | 154 | 67 |

## B. Detector với từng kiểu prompt

| Prompt | mAP | AP50 |
|---|---|---|
| full54 | 0.386 | 0.487 |
| vlm | 0.414 | 0.526 |
| oracle | 0.634 | 0.812 |

## Recall của VLM theo lớp (thấp nhất trước; lớp ≥ 3 ảnh test)

| lớp | ảnh có lớp | VLM nêu | recall |
|---|---|---|---|
| bún mắm | 5 | 1 | 0.20 |
| bún thịt nướng | 4 | 1 | 0.25 |
| bánh tráng | 6 | 2 | 0.33 |
| món ăn khác | 14 | 5 | 0.36 |
| bún bò Huế | 8 | 4 | 0.50 |
| bún tươi | 7 | 4 | 0.57 |
| cao lầu | 8 | 5 | 0.62 |
| tôm | 3 | 2 | 0.67 |
| bánh khọt | 18 | 13 | 0.72 |
| bún riêu | 11 | 8 | 0.73 |
| mực | 4 | 3 | 0.75 |
| mì Quảng | 8 | 6 | 0.75 |
| heo quay | 5 | 4 | 0.80 |
| bánh chưng | 5 | 4 | 0.80 |
| bánh tét | 11 | 9 | 0.82 |
| bánh xèo | 14 | 12 | 0.86 |
| bánh bột lọc | 9 | 8 | 0.89 |
| chả giò | 10 | 9 | 0.90 |
| rau sống | 58 | 53 | 0.91 |
| đồ chấm | 79 | 75 | 0.95 |
| hàu | 3 | 3 | 1.00 |
| ốc | 3 | 3 | 1.00 |
| cua | 3 | 3 | 1.00 |
| gỏi cuốn | 11 | 11 | 1.00 |
| bánh căn | 6 | 6 | 1.00 |
| bánh pía | 4 | 4 | 1.00 |
| bánh giò | 6 | 6 | 1.00 |
| bánh bèo | 7 | 7 | 1.00 |
| cháo lòng | 8 | 8 | 1.00 |
| cơm tấm | 4 | 4 | 1.00 |
| quẩy | 5 | 5 | 1.00 |
| bún đậu mắm tôm | 6 | 6 | 1.00 |
| bánh mì | 7 | 7 | 1.00 |
| cơm chiên | 12 | 12 | 1.00 |
| gà quay | 5 | 5 | 1.00 |
| bánh cuốn | 5 | 5 | 1.00 |
| bánh đúc | 5 | 5 | 1.00 |

## Món VLM xếp ngoài 54 lớp (20 món nhiều nhất)

dưa chuột (5), trà đá (3), đũa (3), hành phi (3), quất tươi (2), cà chua (2), nem lụi (2), bề bề chiên (1), cá hồi sống (1), sushi (1), mực nhồi (1), cá tươi nhúng lẩu (1), món xào (1), cà ri (1), bánh tráng (1), bánh giò nướng (1), sữa đậu nành (1), gai luoc (1), hộp đựng thức ăn mang đi (1), cây hoa thủy tiên (1)
