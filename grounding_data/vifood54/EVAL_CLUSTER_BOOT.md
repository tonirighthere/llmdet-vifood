# Bootstrap cụm theo nhóm ảnh gốc so với bootstrap theo ảnh

- Test: 414 ảnh, 337 nhóm ảnh gốc; mục VLM: 414 ảnh, 337 nhóm.
- 1000 mẫu mỗi cách, cùng mẫu cho mọi mô hình (ghép cặp). KTC 95% phân vị. Độ đo: mAP 54 lớp, AP_novel (8), AP_base (46).

| So sánh | Độ đo | Δ (A − B) | KTC theo ảnh | KTC theo cụm | Độ rộng cụm / ảnh | Kết luận đổi? |
|---|---|---|---|---|---|---|
| Ngôn ngữ prompt: B1-EN − B1 (VI) | map | +0,069 | +0,041 … +0,098 | +0,041 … +0,096 | 0,95 | không |
| Zero-shot: khởi tạo LLMDet: B0-LLMDet-EN − B0-MMGDINO-EN | map | -0,018 | -0,028 … -0,005 | -0,030 … -0,003 | 1,14 | không |
| Khởi tạo LLMDet khi huấn luyện: B1-L-EN − B1-EN | map | -0,013 | -0,030 … +0,004 | -0,029 … +0,003 | 0,97 | không |
| Caption (lr cũ): B3b-EN − B1-EN | map | +0,003 | -0,006 … +0,012 | -0,006 … +0,011 | 0,96 | không |
| Learning rate: B3b-EN-lr − B3b-EN | map | +0,051 | +0,039 … +0,065 | +0,037 … +0,065 | 1,09 | không |
| Nhánh LLM (lr đúng): B5b-fl-lr − B3b-EN-lr | map | -0,016 | -0,027 … -0,006 | -0,027 … -0,004 | 1,05 | không |
| Pseudo-box (lr cũ): OV-S1P-EN − OV-S1-EN | novel | +0,287 | +0,231 … +0,364 | +0,228 … +0,364 | 1,03 | không |
| Pseudo-box (lr cũ): OV-S1P-EN − OV-S1-EN | base | +0,004 | -0,011 … +0,015 | -0,012 … +0,015 | 1,06 | không |
| Tên novel qua caption: OV-W-EN − OV-S1-EN | novel | -0,001 | -0,021 … +0,012 | -0,020 … +0,013 | 1,02 | không |
| Lọc SigLIP (lr cũ): OV-S1P-gốc-EN − OV-S1P-EN | novel | +0,008 | -0,025 … +0,035 | -0,029 … +0,037 | 1,10 | không |
| Seed (lr cũ): OV-S1P-EN s2 − OV-S1P-EN | novel | -0,003 | -0,025 … +0,013 | -0,028 … +0,013 | 1,06 | không |
| Pseudo-box (lr đúng): OV-S1P-EN-lr − OV-S1-EN-lr | novel | +0,484 | +0,421 … +0,569 | +0,412 … +0,570 | 1,06 | không |
| Pseudo-box (lr đúng): OV-S1P-EN-lr − OV-S1-EN-lr | base | -0,007 | -0,026 … +0,013 | -0,026 … +0,013 | 1,01 | không |
| Chọn prompt bằng VLM (414 ảnh): VLM B3b-EN-lr vlm+map+kh − VLM B3b-EN-lr full54 | map | +0,087 | +0,049 … +0,118 | +0,050 … +0,123 | 1,06 | không |
| Chọn prompt bằng VLM (414 ảnh): VLM B3b-EN vlm+map+kh − VLM B3b-EN full54 | map | +0,111 | +0,074 … +0,141 | +0,073 … +0,148 | 1,11 | không |
| Chọn prompt bằng VLM (414 ảnh): VLM B1-EN-lr@10k vlm+map+kh − VLM B1-EN-lr@10k full54 | map | +0,023 | -0,015 … +0,050 | -0,017 … +0,048 | 1,00 | không |

## Đối chiếu fast_boot với COCOeval đầy đủ

Mỗi mô hình: mAP trên tập gốc theo COCOeval và fast_boot; rồi 25 mẫu theo ảnh + 25 mẫu theo cụm, mỗi mẫu dựng lại COCOeval từ đầu (ảnh lặp được đổi id) và so với fast_boot.

| Mô hình | mAP COCOeval | mAP fast_boot | số mẫu | sai khác lớn nhất | thời gian COCOeval (s) |
|---|---|---|---|---|---|
| B1-EN | 0.383851 | 0.383851 | 50 | 1.67e-16 | 288 |
| B3b-EN-lr | 0.437891 | 0.437891 | 50 | 1.67e-16 | 286 |
| OV-S1P-EN-lr | 0.525499 | 0.525499 | 50 | 1.11e-16 | 295 |
| VLM B3b-EN-lr vlm+map+kh | 0.522736 | 0.522736 | 50 | 2.22e-16 | 57 |
