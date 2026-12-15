# Bootstrap cụm theo nhóm ảnh gốc so với bootstrap theo ảnh

- Test: 414 ảnh, 337 nhóm ảnh gốc; mục VLM: 414 ảnh, 337 nhóm.
- 1000 mẫu mỗi cách, cùng mẫu cho mọi mô hình (ghép cặp). KTC 95% phân vị. Độ đo: mAP 54 lớp, AP_novel (8), AP_base (46).

| So sánh | Độ đo | Δ (A − B) | KTC theo ảnh | KTC theo cụm | Độ rộng cụm / ảnh | Kết luận đổi? |
|---|---|---|---|---|---|---|
| Caption, cùng khởi tạo và ngân sách: B3b2-EN-lr − B1ft-EN-lr | map | -0,022 | -0,033 … -0,007 | -0,033 … -0,008 | 0,97 | không |
| Caption, vòng cuối: B3b2-EN-lr (vòng cuối) − B1ft-EN-lr (vòng cuối) | map | -0,009 | -0,022 … +0,003 | -0,024 … +0,001 | 1,00 | không |
| Huấn luyện tiếp chỉ OD: B1ft-EN-lr − B1-EN-lr@10k | map | +0,019 | +0,006 … +0,033 | +0,006 … +0,034 | 1,02 | không |
| Caption so với điểm xuất phát: B3b2-EN-lr − B1-EN-lr@10k | map | -0,002 | -0,014 … +0,014 | -0,016 … +0,014 | 1,07 | không |
| Seed 2: pseudo-box lr đúng: OV-S1P-EN-lr s2 − OV-S1-EN-lr | novel | +0,470 | +0,405 … +0,559 | +0,393 … +0,560 | 1,09 | không |
| Seed 2: pseudo-box lr đúng: OV-S1P-EN-lr s2 − OV-S1-EN-lr | base | -0,010 | -0,029 … +0,010 | -0,030 … +0,010 | 1,02 | không |
| Seed 2: lọc SigLIP lr đúng: OV-S1P-EN-lr s2 − OV-S1P-gốc-EN-lr s2 | novel | +0,042 | +0,001 … +0,077 | +0,003 … +0,076 | 0,97 | không |
| Seed 2: lọc SigLIP lr đúng, bỏ cơm tấm: OV-S1P-EN-lr s2 − OV-S1P-gốc-EN-lr s2 | novel7 | +0,012 | -0,030 … +0,053 | -0,028 … +0,050 | 0,95 | không |
| Seed 2: lọc SigLIP lr đúng: OV-S1P-EN-lr s2 − OV-S1P-gốc-EN-lr s2 | base | -0,001 | -0,016 … +0,014 | -0,016 … +0,015 | 1,00 | không |
| Hai seed: OV-S1P-EN-lr: OV-S1P-EN-lr s2 − OV-S1P-EN-lr | novel | -0,014 | -0,054 … +0,020 | -0,057 … +0,017 | 0,99 | không |
| Lọc SigLIP lr cũ, bỏ cơm tấm: OV-S1P-gốc-EN − OV-S1P-EN | novel7 | +0,014 | -0,021 … +0,046 | -0,024 … +0,050 | 1,10 | không |
