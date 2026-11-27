# Kết quả OV pseudo-box (chạy đêm 26 → 27/11/2026, server 191)

Plan: `sessions/PLAN_OV_PSEUDO_BOX.md`. Log: `SUMMARY.md` cùng thư mục.
Test ViFood-54, prompt đủ 54 tên EN, 46 base / 8 novel (175 box novel trên test).

## Bảng chính

| Nhóm | Mô hình | Train dùng | AP_novel | AP_base | mAP54 |
|---|---|---|---|---|---|
| OV chuẩn | B0-EN (zero-shot MM-GDINO) | – | 0,031 | 0,093 | 0,084 |
| | OV-S1-EN | box base | 0,090 | 0,372 | 0,330 |
| | OV-W-EN | box base + loss LLM | 0,089 | 0,378 | 0,335 |
| | OV-S1-EN + SigLIP (chỉ tên) | như trên, SigLIP lúc suy luận | 0,369 | 0,460 | 0,446 |
| | OV-S1-EN + SigLIP (tên + mô tả) | như trên | 0,414 | 0,482 | 0,472 |
| | OV-W-EN + SigLIP (tên + mô tả) | như trên | 0,390 | 0,481 | 0,468 |
| OV giám sát yếu | **OV-S1P-EN** | box base + pseudo-box novel (nhãn mức ảnh) | **0,377** | 0,375 | 0,376 |
| | **OV-S1P-EN + SigLIP** (tên + mô tả) | như trên + SigLIP lúc suy luận | **0,564** | 0,476 | 0,489 |
| Trần (không OV) | B3b-EN* | box người vẽ cả 54 lớp | 0,475 | 0,372 | 0,387 |

SigLIP: biến thể v3 (trộn hình học điểm detector × SigLIP), **chốt trên val chỉ lớp base trước khi xem test**
(val AP_base: gốc 0,395, v1 0,397, v3 0,503). Bảng đủ biến thể: `EVAL_OV_SIGLIP_EN.md`.

## Bootstrap ghép cặp OV-S1P-EN − OV-S1-EN (300 mẫu theo ảnh test)

| | Δ trung bình | CI 95% | P(Δ ≤ 0) |
|---|---|---|---|
| AP_novel | **+0,295** | [+0,221; +0,364] | 0,000 |
| AP_base | +0,002 | [−0,010; +0,013] | 0,39 |

→ Theo bảng đọc kết quả của plan: **rõ** (Δ ≥ +0,10, CI không chứa 0), AP_base không giảm.

Bảng chính thức từ `eval_ov.py` (`EVAL_OV_EN.md`, mốc OV-S1-EN, 300 mẫu), khớp bản tính nhanh ở trên:

| Mô hình | AP_novel CI 95% | Δ AP_novel (CI 95%) | Δ AP_base (CI 95%) |
|---|---|---|---|
| OV-S1-EN (mốc) | 0,065–0,153 | – | – |
| B0-EN | 0,017–0,064 | −0,067 (−0,103…−0,038) | −0,286 (−0,314…−0,258) |
| OV-W-EN | 0,058–0,147 | −0,004 (−0,021…+0,008) | +0,004 (−0,007…+0,014) |
| **OV-S1P-EN** | 0,324–0,477 | **+0,297 (+0,232…+0,363)** | +0,003 (−0,010…+0,015) |
| B3b-EN* (trần) | 0,405–0,570 | +0,388 (+0,314…+0,457) | −0,001 (−0,014…+0,013) |

OV-W-EN không phân biệt được với OV-S1-EN (loss LLM caption không giúp lớp novel).

## Phân rã lỗi novel (`decompose_*.txt`)

AP_novel khi lần lượt sửa từng loại lỗi (trần lý thuyết, chỉ để chẩn đoán):

| Mô hình | Gốc | Chỉ giữ lớp có trong ảnh | Sửa tên box trúng GT |
|---|---|---|---|
| OV-S1-EN | 0,090 | 0,451 | 0,576 |
| OV-W-EN | 0,089 | 0,424 | 0,556 |
| OV-S1P-EN | 0,377 | 0,561 | 0,608 |

| Mô hình | Box định vị đúng (IoU≥0,5, bất kỳ điểm) | Tên top-1 đúng | Tên novel trong top-3 |
|---|---|---|---|
| OV-S1-EN | 1,00 | 0,05 | 0,13 |
| OV-W-EN | 1,00 | 0,03 | 0,13 |
| OV-S1P-EN | 1,00 | **0,55** | **0,78** |

→ Detector luôn khoanh được món novel; lỗi của OV-S1-EN gần như toàn bộ là **gọi sai tên** (top-1 đúng 5%).
Pseudo-box sửa phần gọi tên (5% → 55%). Lỗi còn lại của OV-S1P-EN: cao lầu bị gọi thành mì Quảng (10/29),
nem chua thành bánh tét/bánh chưng vuông (14/42), cơm tấm điểm thấp (chỉ 8% box đúng có điểm ≥ 0,3).

## AP theo lớp novel

| Lớp | OV-S1-EN | OV-S1P-EN | B3b-EN* (trần) | Precision / recall pseudo-box |
|---|---|---|---|---|
| pyramid rice dumpling (bánh giò) | 0,013 | 0,464 | 0,537 | 0,70 / 0,50 |
| pia pastry (bánh pía) | 0,073 | 0,751 | 0,760 | 0,83 / 0,49 |
| cao lau noodles (cao lầu) | 0,235 | 0,316 | 0,315 | 0,94 / 0,66 |
| broken rice (cơm tấm) | 0,009 | 0,091 | 0,502 | 0,46 / 0,30 |
| fermented pork (nem chua) | 0,003 | 0,211 | 0,418 | 0,73 / 0,33 |
| crab soup (súp cua) | 0,053 | 0,453 | 0,497 | 0,94 / 0,73 |
| sea snails (ốc) | 0,079 | 0,321 | 0,327 | 0,86 / 0,64 |
| fried dough sticks (quẩy) | 0,251 | 0,408 | 0,440 | 0,99 / 0,93 |

Hai lớp yếu nhất (cơm tấm, nem chua) cũng là hai lớp pseudo-box kém nhất → hướng cải thiện vòng 2.

## Chất lượng pseudo-box (đo trên box novel thật của train, chỉ để đo)

| | Bản gốc | Bản SigLIP (C1–C3, đã train) |
|---|---|---|
| Pseudo-box | 1453 | 976 |
| Precision@0,5 | 0,619 | 0,825 |
| Recall@0,5 | 0,606 | 0,543 |
| Ảnh novel bỏ khỏi train | 0 | 34 |

Chọn bản SigLIP theo quy tắc định trước (precision cao hơn, recall giảm < 10 điểm), ghi trước khi train.

## Lưu ý khi viết luận văn

- OV-S1P-EN dùng nhãn mức ảnh của train cho lớp novel → nhóm **OV giám sát yếu**, không đặt chung cột với OV chuẩn.
- "+ SigLIP" là hệ detector + bộ phân loại ảnh–chữ (~1 GB VRAM thêm, thời gian suy luận tăng); vượt B3b-EN* là của cả hệ,
  không phải detector đơn.
- Câu mô tả lớp (`visual.definition`) đóng góp +0,045 AP_novel trên OV-S1-EN (0,369 → 0,414); báo cáo cả hàng chỉ tên.
- OV-S1P-EN train 1 lần (1 seed), cùng config/lịch/LR (×0,125) với OV-S1-EN; best checkpoint iter 16000 (val base 0,389).
