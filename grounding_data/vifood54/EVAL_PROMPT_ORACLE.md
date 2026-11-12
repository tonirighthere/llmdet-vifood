# Đánh giá end-to-end: prompt do VLM chọn so với prompt đủ 54 tên (test ViFood-54)

> **Lưu ý (12/11):** file này sinh bằng `scripts/vifood54/run_prompt_oracle.sh` với `--no-vlm-call`, tức CHƯA gọi VLM.
> Mục A toàn số 0 và hàng `vlm` trùng `full54` vì mọi ảnh đều dùng đủ 54 tên. Chỉ đọc hai hàng `full54` và `oracle` ở mục B:
> `oracle` (prompt chỉ gồm các lớp có trong GT của ảnh) là trần trên của mọi bộ chọn prompt, không phải kết quả đạt được với VLM thật.

- Detector: B3b-EN: OD + caption, prompt tiếng Anh (tốt nhất); 414 ảnh; VLM: gemini-3.5-flash-lite (kết quả lưu ở `grounding_data/vifood54/vlm_prompt_test.jsonl`)
- Ảnh VLM lỗi hoặc không nêu món nào (dùng 54 tên): 414

## A. VLM liệt kê món (theo cặp ảnh–lớp)

| Precision | Recall | F1 | đúng | thừa | sót |
|---|---|---|---|---|---|
| 0.000 | 0.000 | 0.000 | 0 | 0 | 0 |

## B. Detector với từng kiểu prompt

| Prompt | mAP | AP50 |
|---|---|---|
| full54 | 0.386 | 0.487 |
| vlm | 0.386 | 0.487 |
| oracle | 0.634 | 0.812 |

## Recall của VLM theo lớp (thấp nhất trước; lớp ≥ 3 ảnh test)

| lớp | ảnh có lớp | VLM nêu | recall |
|---|---|---|---|

## Món VLM xếp ngoài 54 lớp (20 món nhiều nhất)

—
