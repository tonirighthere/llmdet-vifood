# Ghi chú đưa vào báo cáo chính (v2.6) — kết quả 10/12/2026

Nguồn số liệu: `MyDrive/vifood/results_gvhd/` (Colab, 2 × L4): `EVAL_CI_CLOSED_EN_all.md`, `EVAL_OV_EN_lr_CI.md`,
`EVAL_OV_SIGLIP_EN_lr.md`, `EVAL_GROUNDING_CI.md`, `logs/b1_val_curve.txt`, `logs/siglip_time.txt`. Tóm tắt kỹ thuật:
`sessions/KET_QUA_COLAB_1012.md`. Mọi khoảng tin cậy: bootstrap 1.000 mẫu theo ảnh test, Δ = hiệu trên toàn test, CI = phân vị.

**Kiểm tra tái lập (ghi 1 câu ở 5.1):** chạy lại 6 mô hình trên môi trường khác (Colab, torch 2.10) cho mAP trùng số đã
báo cáo tới 3 chữ số (0,520 / 0,438 / 0,460 / 0,525 / 0,384 / 0,387) → kết quả không phụ thuộc máy.

---

## 1. Mục 3 GVHD — B1-EN-lr huấn luyện đủ 16.000 vòng  ★ thay số ở nhiều chỗ

**Làm gì:** B1-EN-lr trước đây dừng ở vòng 10.000/16.000 (trước lần giảm learning rate đầu tiên). Đã train tiếp từ
checkpoint 10.000 (còn optimizer và lịch learning rate) tới 16.000, chọn checkpoint theo mAP val, chấm test một lần.

| Vòng | 10.000 | 12.000 | **14.000** | 16.000 |
|---|---|---|---|---|
| mAP val | 0,545 | 0,542 | **0,559** (chọn) | 0,558 |

| Test (414 ảnh) | mAP | AP50 | AR@100 | Hiếm (13 lớp) | Thường (33) | Phổ biến (8) |
|---|---|---|---|---|---|---|
| B1-EN-lr, vòng 10.000 (cũ) | 0,520 | 0,638 | — | — | — | — |
| **B1-EN-lr, vòng 14.000 (mới)** | **0,543** | 0,663 | 0,856 | **0,462** | 0,566 | 0,582 |
| B3b-EN-lr (để so) | 0,438 | 0,540 | 0,836 | 0,326 | 0,465 | 0,506 |

So ghép cặp: B1-EN-lr − B3b-EN-lr = **+0,105 [+0,086; +0,127]**; B1-EN-lr − B1-EN (lr cũ) = **+0,160 [+0,135; +0,186]**.

**Thông điệp:** (1) Con số 0,520 trước đây là cận dưới như đã ghi; train đủ lịch thêm +0,023. (2) Nhóm lớp hiếm hưởng lợi
nhiều nhất (0,462 so với 0,326 của B3b-EN-lr). (3) Learning rate đúng + đủ lịch là thay đổi có tác động lớn nhất của đồ án
về mAP (0,384 → 0,543).

**Sửa trong báo cáo:** tóm tắt, 1.4, 5.2 (bảng tổng), 5.5, 7.1, 7.2: "0,520" → "0,543 (vòng 14.000, chọn theo val)";
bỏ câu "B1-EN-lr dừng ở vòng 10.000… là cận dưới" ở 7.2 (đã giải quyết).

## 2. Trần từ vựng mở mới — kết luận "94% trần" phải đổi  ★ quan trọng nhất

B1-EN-lr (có hộp người vẽ của cả 54 lớp) là trần trên cho thí nghiệm từ vựng mở ở lr đúng. Trần mới:

| | Trần cũ (B1-EN-lr 10k) | **Trần mới (B1-EN-lr 14k)** |
|---|---|---|
| AP_novel trần | 0,593 | **0,618** |
| OV-S1P-EN-lr (0,556) / trần | 94% | **90%** |
| Δ OV-S1P-EN-lr − trần | −0,037, CI chứa 0 | **−0,062 [−0,097; −0,023], phân biệt được** |

**Câu viết lại (gợi ý):** "Ở learning rate đúng, pseudo-box từ nhãn mức ảnh (giám sát yếu) đưa AP_novel từ 0,071 lên
0,556 (+0,484 [+0,421; +0,569]), đạt khoảng 90% mô hình có đủ hộp người vẽ (0,618); khoảng cách 0,062 [0,023; 0,097] với
trần là có ý nghĩa thống kê." → tóm tắt, 4.4, 5.6.2, kết luận RQ6, 7.1, bảng RQ ở 7.1, app (OV_INTRO).

## 3. Mục 5 GVHD — SigLIP chấm lại tên ở lr đúng  ★ kết quả mới, tích cực

Giữ nguyên lựa chọn đã chốt trên val (biến thể v3, văn bản name_def); báo thêm hàng `name`.

| Mô hình (nhóm) | Không SigLIP | + SigLIP tên + mô tả | Δ AP_novel [CI 95%] | + SigLIP chỉ tên | Δ AP_base (name_def) |
|---|---|---|---|---|---|
| OV-S1-EN-lr (từ vựng mở chuẩn) | 0,071 | **0,348** | **+0,277 [+0,239; +0,402]** | 0,291 | +0,028 [+0,004; +0,048] |
| OV-S1P-EN-lr (giám sát yếu) | 0,556 | **0,608** | **+0,052 [+0,014; +0,092]** | 0,544 (−0,012, CI chứa 0) | +0,032 [+0,006; +0,053] |
| Trần B1-EN-lr* (đủ hộp) | 0,618 | — | — | — | — |

- OV-S1P-EN-lr + SigLIP so với trần: −0,010 [−0,051; +0,036] → **chưa phân biệt được (≈ 98% trần) ở mức hệ thống**.
- **Mô tả hình thái là then chốt:** với mô hình giám sát yếu, SigLIP chỉ dùng tên không giúp (−0,012), thêm mô tả thì +0,052.
- SigLIP còn nâng AP_base ~+0,03 (sửa nhầm lẫn giữa các món base giống nhau). mAP 54 lớp: 0,525 → 0,560.
- Theo lớp novel (S1P → S1P+SigLIP): ốc 0,446 → 0,698, cơm tấm 0,497 → 0,579; các lớp khác thay đổi nhỏ.
- **Chi phí:** ~1,3 giây/ảnh trên L4 cho 40 vùng/ảnh (550–575 s / 414 ảnh, gồm nạp mô hình). VRAM: đo ở đợt sau.
- So với lr cũ: lr cũ SigLIP +0,187 trên S1P (0,377 → 0,564); lr đúng chỉ +0,052 vì detector đã tốt hơn → SigLIP bù
  phần detector còn thiếu; detector càng mạnh, phần SigLIP thêm càng nhỏ.

## 4. Mục 7 GVHD — khoảng tin cậy chạy lại (1.000 mẫu, Δ thực tế)

**Tập đóng — kết luận cũ về LLM giữ nguyên:**

| So sánh | Δ mAP [CI 95%] | Kết luận |
|---|---|---|
| B5b-fl-lr − B3b-EN-lr (LLM, lr đúng) | −0,016 [−0,027; −0,006] | thấp hơn |
| B5b − B3b-EN (LLM, lr cũ) | +0,002 [−0,004; +0,006] | chưa phân biệt được |
| B5ft-EN − B3b-EN | +0,002 [−0,001; +0,006] | chưa phân biệt được |
| B1-L-EN − B1-EN (khởi tạo LLMDet) | −0,013 [−0,030; +0,004] | chưa phân biệt được |
| B3b-EN-lr − B1-EN | +0,054 [+0,041; +0,068] | cao hơn |

**Grounding câu tự nhiên — lần đầu có CI (bootstrap theo ảnh, 414 ảnh test):**

| Mô hình | R@1 tên | R@1 L1 | R@1 L2 | R@1 L2 + hương vị | R@n L2 |
|---|---|---|---|---|---|
| B1-EN-lr (14k) | **0,906** | 0,766 | 0,633 | 0,669 | 0,650 |
| B3b-EN-lr | 0,865 | 0,855 | **0,896** | 0,892 | 0,867 |
| B5b-fl-lr | 0,869 | 0,858 | 0,897 | 0,896 | 0,865 |
| B1-EN (lr cũ) | 0,860 | 0,716 | 0,612 | 0,641 | 0,616 |
| B3b-EN (lr cũ) | 0,859 | 0,808 | 0,830 | 0,827 | 0,813 |
| B1-L-EN | 0,839 | 0,601 | 0,581 | 0,572 | 0,531 |

- **Caption làm nên grounding câu dài:** B3b-EN-lr − B1-EN-lr ở L2 = **+0,264 [+0,237; +0,290]**, dù mAP thấp hơn 0,105.
  → Hai mô hình bổ sung cho nhau: B1-EN-lr tốt nhất khi prompt là tên món; B3b-EN-lr tốt nhất khi prompt là câu mô tả.
- **LLM không giúp grounding:** B5b-fl-lr ≈ B3b-EN-lr (0,897 so với 0,896).
- **Khởi tạo LLMDet làm grounding kém hơn:** B1-L-EN − B1-EN ở L1 = −0,115 (thấp hơn có ý nghĩa).
- **Cụm hương vị (thông tin không nhìn thấy):** tăng R@1 ~+0,03 có ý nghĩa ở mô hình chỉ học tên (B1*), ≈ 0 ở mô hình
  đã học caption — mô hình học caption bỏ qua được thông tin thừa.
- Train đủ 16k không đổi grounding câu dài (L2 +0,006, CI chứa 0); chỉ L1 +0,018 [+0,006; +0,030].

## 5. Các lỗi phát hiện trong quá trình (ghi ở phụ lục / phần tính tái lập)
- Bản 2.4 in Δ của so sánh từ vựng mở là trung bình bootstrap thay cho Δ thực tế (đã đính chính ở v2.5).
- Khi có 2 checkpoint best cùng thư mục, script cũ chọn theo thứ tự chữ → đã đổi sang iter lớn nhất.
- SigLIP lỗi với hộp suy biến (rộng/cao 1–3 px) → phóng vùng cắt tối thiểu 8 px.
- mmcv 2.2.0 trên Python 3.13: `get_version()` lỗi (PEP 667) → vá; Colab torch 2.14 → cài torch 2.10.0 như server.

## 6. Còn chờ (để điền khi có số)
- Mục 4: OV-S1P-gốc-EN-lr (+ SigLIP) — hàng "giám sát yếu sạch" ở lr đúng.
- Mục 6: R@1 L2 trên val của B1-EN-lr và B3b-EN-lr → chọn mô hình mặc định app; 5.7 chạy lại với mô hình đã chọn.
- CI bảng OV lr cũ (OV-S1P 2 seed, gốc cũ) để thay CI 300 mẫu ở 5.6.1, 5.6.3.
- VRAM SigLIP.

---
# BỔ SUNG 12/12 — kết quả đợt 2 (Colab 11/12)

## 7. Mục 4 — OV-S1P-gốc-EN-lr (pseudo-box không lọc SigLIP, lr đúng)  ★ kết luận mới
Train 16k, best theo val ở vòng 16.000. Test (AP_novel, CI 95%):

| Mô hình | AP_novel | Δ so OV-S1P-EN-lr | + SigLIP name_def | Δ SigLIP |
|---|---|---|---|---|
| OV-S1P-EN-lr (pseudo-box lọc SigLIP) | 0,556 | mốc | 0,608 | +0,052 [+0,014; +0,092] |
| **OV-S1P-gốc-EN-lr (không lọc)** | **0,495** | **−0,061 [−0,098; −0,029]** | **0,583** | **+0,089 [+0,053; +0,133]** |
| Trần B1-EN-lr* | 0,618 | +0,062 | — | — |

- **Ở lr đúng, lọc pseudo-box bằng SigLIP có ích rõ ràng (+0,061)**; ở lr cũ hai bản như nhau (gốc − lọc = +0,008 [−0,025; +0,035]).
  → lr cũ che mất tác dụng của bước lọc. Viết lại câu ở 5.6.3/7.1.
- Gần như toàn bộ khoảng cách đến từ **cơm tấm (broken rice): 0,111 (gốc) vs 0,497 (lọc)**; 7 lớp còn lại ±0,05.
  Giải thích: pseudo-box cơm tấm bản gốc hay khoanh nhầm thành phần (sườn, trứng) → lọc SigLIP loại các box này.
- Gốc-lr / trần = 80%; lọc-lr / trần = 90%.
- Sau SigLIP, hai bản không còn phân biệt được: gốc+SigLIP − lọc+SigLIP = −0,024 [−0,051; +0,005].
  SigLIP lúc suy luận bù phần lớn chênh lệch do không lọc.
- mAP 54 lớp: gốc-lr 0,523, AP_base 0,528 (≈ S1P-lr; không hại base).
- VRAM SigLIP: lần đo trả 0 MiB (bước siglip đã chạy trên máy cũ) → chưa có số, ghi "chưa đo" hoặc đo lại khi chạy app.

## 8. Mục 6 — chọn mô hình cho app theo VAL (quy tắc định trước: R@1 L2 val)
| Val (404 ảnh) | R@1 tên | R@1 L1 | R@1 L2 | R@1 L2+vị |
|---|---|---|---|---|
| B1-EN-lr16k | **0,910** | 0,761 | 0,649 | 0,672 |
| B3b-EN-lr | 0,884 | **0,855** | **0,896** | **0,894** |
Δ L2 (B1 − B3b) = −0,247 [−0,272; −0,219] → **mặc định app = B3b-EN-lr** (khớp kết quả test, nhưng chọn trên val).
B1-EN-lr16k giữ làm lựa chọn "chỉ tên món" (tên: +0,026 [+0,011; +0,041]).

## 9. Mục 6 — 5.7 chạy lại (prompt do Gemini chọn, cache, 199/414 ảnh có kết quả VLM)
| Prompt | B1-EN-lr16k mAP | Δ vs 54 tên | B3b-EN-lr mAP | Δ vs 54 tên |
|---|---|---|---|---|
| 54 tên | 0,540 | — | 0,419 | — |
| VLM (+ map + khó nhầm + all) | 0,487–0,495 | −0,045…−0,053 (CI chạm 0) | 0,471–0,474 | +0,052…+0,055 (CI chạm 0) |
| Oracle (đúng nhãn ảnh) | 0,694 | +0,154 | 0,658 | +0,239 |
Kết luận: prompt rút gọn do VLM giúp mô hình yếu (B3b) và hơi hại mô hình mạnh (B1); cả hai chưa có ý nghĩa thống kê.
Khoảng cách tới oracle (+0,15…+0,24) = giới hạn do VLM nhận sai món → hướng cải thiện.

## 10. Mục 7 — CI bảng OV lr cũ (1.000 mẫu, thay CI 300 mẫu ở 5.6.1/5.6.3)
Mốc OV-S1P (lr cũ, AP_novel 0,377): gốc +0,008 [−0,025; +0,035]; seed 2 −0,003 [−0,025; +0,013] (ổn định);
OV-W ≈ OV-S1 (−0,001); S1P+SigLIP +0,187 [+0,133; +0,247]; S1+SigLIP +0,325 so S1.

## 11. Bổ sung 12/12 — kiểm tra demo (bench_demo.py, Colab L4) → báo cáo v2.7
- Detector tập đóng B3b-EN-lr: 222 ms/ảnh (trung vị), VRAM đỉnh 1.146 MiB.
- OV-S1P-EN-lr: 224 ms/ảnh; + SigLIP: 1.335 ms/ảnh (SigLIP +1.111 ms), VRAM đỉnh 3.870 MiB; trọng số SigLIP fp16 1.692 MiB
  (câu "khoảng 1 GB" ở v2.6 là sai, đã thay ở 5.6.3, 6.4, 7.2).
- 6/6 ảnh ví dụ đúng bộ món khi khoanh theo caption đã lưu; thiếu khóa Gemini → lỗi sau 0,37 s, dùng prompt 54 lớp.
