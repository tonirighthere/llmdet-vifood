# Báo cáo đợt train 28/11 → 1/12/2026: thay đổi và kết quả

Mục đích: cung cấp số liệu và nội dung để cập nhật báo cáo gốc (luận văn ViFood-54). Mọi số là AP trên
`instances_test.json` (414 ảnh, 1898 box, 54 lớp, prompt tên tiếng Anh), 1 seed, trừ khi ghi khác.
Đã đủ số: CI tập đóng (mục 4.1b), seed 2 (mục 6), OV với learning rate đúng (mục 5.2), CI ghép cặp cho OV
(mục 5.3), SigLIP (mục 5.4), B1-EN-lr (mục 4, 5.2). Không còn mục chờ.

---

## 0. Bản chốt cho luận văn

Chỉ dùng hai nhóm kết quả. Mọi so sánh phương pháp đều lấy trong **cùng một nhóm** (cùng learning rate, cùng điểm
xuất phát).

| Nhóm | Gồm | Dùng để |
|---|---|---|
| **Bảng 1: thiết kế gốc** (learning rate thực tế ×0,125, mọi run như nhau) | B0, B1-EN, B3b-EN, B5b, OV-S1-EN, OV-S1P-EN (+ seed 2, bản A), + SigLIP | so sánh phương pháp (caption, OV, SigLIP) |
| **Bảng 2: kiểm tra lại với learning rate đúng** | B1-EN-lr, B3b-EN-lr, B5b-fl-lr, OV-S1-EN-lr, OV-S1P-EN-lr | cho thấy kết luận vẫn đứng khi train đúng, và mức tuyệt đối thật |

Bốn kết luận, mỗi kết luận dựa trên một cặp so sánh công bằng:

| # | Kết luận | Cặp so sánh | Số |
|---|---|---|---|
| 1 | Learning rate là yếu tố ảnh hưởng lớn nhất | B1-EN-lr so với B1-EN | mAP 0,384 → **0,520** (+0,136 [+0,113; +0,162]) |
| 2 | Caption VG không đổi mAP theo tên món, nhưng tăng mạnh grounding theo câu mô tả; learning rate đúng không thay được caption | B3b-EN so với B1-EN (cùng learning rate cũ); B1-EN-lr làm đối chứng | mAP +0,003 (CI chứa 0); L2 R@1 0,612 → **0,830**; B1-EN-lr chỉ 0,639 |
| 3 | LLM không giúp, còn giảm nhẹ | B5b-fl-lr so với B3b-EN-lr (cùng learning rate đúng) | −0,016 [−0,027; −0,006] |
| 4 | Pseudo-box giúp lớp novel, đạt ~94% trần; SigLIP cộng dồn thêm | OV-S1P-EN-lr so với OV-S1-EN-lr và B1-EN-lr\*; SigLIP: OV-S1P-EN + SigLIP so với OV-S1P-EN (learning rate cũ) | AP_novel 0,071 → **0,556**; trần 0,593, chênh +0,033 [−0,005; +0,069]; SigLIP +0,185 [+0,133; +0,242] |

Đọc đúng dòng B1-EN-lr (0,520) > B3b-EN-lr (0,438) > B5b-fl-lr (0,422): B3b và B5b khởi tạo từ B1-EN cũ (train với
learning rate ×0,125), còn B1-EN-lr train từ MM-GDINO với learning rate đúng. Đây **không** phải so sánh phương pháp.
Kết luận 2 và 3 lấy từ các cặp cùng điểm xuất phát ở trên.

---

## 1. Tóm tắt cho báo cáo

1. **Learning rate thực tế nhỏ hơn dự định 8 lần ở mọi run cũ.** Cấu hình kế thừa `auto_scale_lr` (base batch 16)
   trong khi train với batch 2, nên MMEngine tự nhân learning rate với 0,125. Tắt hệ số này:
   - B1-EN tăng từ **0,384 lên 0,520 mAP** (B1-EN-lr, dừng ở iter 10000/16000, lớp hiếm 0,295 → 0,433);
   - B3b-EN tăng từ **0,387 lên 0,438 (+0,051)**, grounding câu mô tả L2 R@1 từ 0,830 lên 0,896.
2. **LLM không giúp trên ViFood-54.** Sửa bước căn chỉnh cho đúng paper LLMDet (khóa LoRA) và dùng learning rate đúng,
   B5b mới đạt 0,422, **thấp hơn** B3b-EN cùng learning rate (0,438). Grounding gần như bằng nhau.
3. **Khởi tạo từ checkpoint LLMDet không tốt hơn MM-GDINO**, cả zero-shot (0,066 so với 0,084) lẫn sau fine-tune
   (0,371 so với 0,384).
4. **Bộ lọc SigLIP (C1–C3) không cần thiết cho pseudo-box.** Train OV-S1P-EN với pseudo-box gốc, không lọc, cho
   AP_novel 0,385, ngang bản có lọc (0,377). Hàng này hoàn toàn không dùng box thật để chọn bản, nên là hàng giám sát
   yếu "sạch".
5. **Kết quả OV lặp lại được giữa 2 seed.** OV-S1P-EN seed 2 đạt AP_novel 0,374 (seed 1: 0,377), AP_base 0,369
   (seed 1: 0,376). Trung bình 2 seed: AP_novel 0,376, AP_base 0,373. Hiệu seed 2 − seed 1: AP_novel −0,005
   [−0,022; +0,012], chưa phân biệt được.
6. **OV với learning rate đúng: pseudo-box còn giúp nhiều hơn.** OV-S1P-EN-lr đạt AP_novel **0,556**, AP_base 0,520,
   mAP 0,525. So với đối chứng cùng learning rate OV-S1-EN-lr (AP_novel 0,071): **+0,496 [+0,426; +0,569]**, trong khi
   AP_base không giảm (−0,006 [−0,025; +0,012]). Ở learning rate cũ mức tăng là +0,297.
7. **Learning rate đúng chỉ tăng lớp base, không tự tăng lớp novel.** AP_base của đối chứng tăng từ 0,372 lên 0,527,
   nhưng AP_novel giữ ở mức thấp (0,090 → 0,071). Lớp novel chỉ tăng khi có pseudo-box.
8. **Trần đúng cho OV-lr là B1-EN-lr\*** (cùng công thức với OV, có box novel): AP_novel 0,593. OV-S1P-EN-lr đạt
   0,556, tức **khoảng 94% trần** mà không thấy box novel thật nào; chênh lệch với trần +0,033 [−0,005; +0,069],
   chưa phân biệt được. B3b-EN-lr\* không dùng làm trần được, vì nó train
   thêm từ B1-EN vốn train với learning rate ×0,125.
9. **Caption VG có ích cho grounding, không cho mAP theo tên món.** Cùng learning rate cũ, cùng điểm xuất phát: B3b-EN
   so với B1-EN có mAP +0,003 (chưa phân biệt được), nhưng grounding câu mô tả L2 R@1 tăng từ 0,612 lên 0,830.
   B1-EN-lr dù mAP 0,520 vẫn chỉ đạt L2 0,639, nên phần tăng grounding là của caption, không phải của learning rate.
10. **SigLIP gọi lại tên món lúc suy luận tăng mạnh lớp novel.** Trên OV-S1-EN: AP_novel 0,090 → 0,414
    (+0,346 [+0,271; +0,424]). Trên OV-S1P-EN: 0,377 → 0,564 (+0,185 [+0,133; +0,242]). Ngược lại, dùng SigLIP để
    **lọc** pseudo-box (C1–C3) không cần thiết (kết luận 4).

---

## 2. Danh sách run

| Mã | Tên trong bảng | Thay đổi so với run tham chiếu | Run tham chiếu |
|---|---|---|---|
| R1 | B0-LLMDet-EN | zero-shot, checkpoint LLMDet (`llmdet_swin_t_det.pth`, đã bỏ phần LLM) | B0-MMGDINO-EN |
| R2 | B1-L-EN | như B1-EN, chỉ đổi khởi tạo sang LLMDet | B1-EN |
| A | OV-S1P-gốc-EN | pseudo-box novel **không** qua bộ lọc SigLIP C1–C3 | OV-S1P-EN |
| R3a | B3b-EN-lr | như B3b-EN, **tắt `auto_scale_lr`** (learning rate đúng) | B3b-EN |
| R3b | B5b-fl-lr | như B5b, **khóa LoRA ở bước căn chỉnh** + learning rate đúng | B5b (và R3a) |
| S2 | OV-S1P-EN seed 2 | như OV-S1P-EN, đổi `randomness.seed=2` | OV-S1P-EN |
| L1 | OV-S1P-EN-lr | như OV-S1P-EN (cùng dữ liệu vòng 1, 16000 iter), **tắt `auto_scale_lr`** | OV-S1P-EN, L2 |
| L2 | OV-S1-EN-lr | như OV-S1-EN (chỉ 46 lớp base), **tắt `auto_scale_lr`** | OV-S1-EN |
| L3 | B1-EN-lr | như B1-EN, **tắt `auto_scale_lr`**; dừng ở iter 10000/16000, checkpoint tốt nhất theo val là iter 10000 | B1-EN |

---

## 3. Các thay đổi kỹ thuật

### 3.1 Learning rate (R3a, R3b, L1–L3)

| Run | base_lr trong config | learning rate thực tế khi train |
|---|---|---|
| B1-EN, B1-L-EN, OV-S1-EN, OV-S1P-EN (cả 2 seed), OV-S1P-gốc-EN | 5,0e-5 | 6,25e-6 (×0,125) |
| B3b-EN, B5b (cũ) | 2,0e-5 | 2,5e-6 (×0,125) |
| **B3b-EN-lr, B5b-fl-lr** | 2,0e-5 | **2,0e-5** |
| **OV-S1-EN-lr, OV-S1P-EN-lr, B1-EN-lr** | 5,0e-5 | **5,0e-5** |

Mọi run đều giảm learning rate ×0,1 theo cùng lịch MultiStepLR. Với OV: 5e-5 → 5e-6 ở iter 12000, rồi 5e-7 ở cuối.
B1-EN-lr dừng ở iter 10000, **trước** lần giảm đầu tiên, nên chưa qua giai đoạn learning rate nhỏ. Val vẫn đang tăng
(0,515 ở iter 8000, 0,545 ở iter 10000), nên 0,520 trên test là **cận dưới** của B1-EN-lr train đủ.
Đã kiểm tra trong log: bản `-lr` có cột `lr` bằng `base_lr` và không có dòng "Scaling the original LR".

- Nguyên nhân: config gốc của MM-GDINO đặt `auto_scale_lr = dict(base_batch_size=16)`. Khi chạy `--auto-scale-lr`
  với batch 2, MMEngine in "Scaling the original LR by 0.125".
- Cách sửa: `--cfg-options auto_scale_lr.enable=False` (chế độ `ctl` và biến `LR_FIX=1` trong
  `scripts/vifood54/run_llm_retest_en.sh`, `run_b5_v2_en.sh`).
- Các so sánh cũ vẫn công bằng vì mọi run cùng dùng ×0,125, nhưng mức tuyệt đối thấp hơn khả năng thật.
- **Chỉ so sánh các run cùng mức learning rate.** So chéo (vd B3b-EN-lr với B1-EN, hoặc OV-S1P-EN-lr với B3b-EN-lr)
  lẫn tác dụng của learning rate với tác dụng của phương pháp.

### 3.2 Bước căn chỉnh của B5b đúng paper (R3b)

- B5b cũ học cả LoRA của LLM ở bước căn chỉnh. Paper LLMDet chỉ học projector ở bước này.
- Bản mới đặt `ALIGN_FREEZE_LORA=1`: khóa 70,4M tham số LoRA (log in `freeze_lora: khóa 70.4M tham số LoRA`).
- Cấu trúc 2 bước giữ nguyên:
  - bước căn chỉnh 2000 iter, khởi tạo từ B1-EN tốt nhất;
  - bước LMM 8000 iter, khởi tạo từ `iter_2000.pth` của bước căn chỉnh;
  - chọn checkpoint theo val (tốt nhất: iter 7000), sau đó bỏ phần LLM (`strip_lmm.py`) để test như detector thường.

### 3.3 Khởi tạo từ LLMDet (R1, R2)

- Checkpoint `llmdet_swin_t_det.pth` đã bỏ các key của LLM; detector nạp đủ, không có cảnh báo lệch key.
- R1 khác 0 xác nhận việc tách key đúng.

### 3.4 Pseudo-box gốc (A)

| Bản pseudo-box | Lọc SigLIP C1–C3 | Số box | precision@0,5 | recall@0,5 | IoU TB |
|---|---|---|---|---|---|
| Vòng 1 (OV-S1P-EN) | có | 976 | 0,825 | 0,543 | 0,899 |
| **Gốc (A)** | không | 1453 | 0,619 | 0,606 | 0,896 |

- Cả hai bản sinh từ preds của OV-S1-EN trên 588 ảnh novel, chỉ dùng nhãn cấp ảnh.
- Box thật chỉ dùng để **đo** precision/recall ở bảng trên, không dùng để chọn bản hay chọn ngưỡng.
- Nguồn: `ov_night/PSEUDO_REPORT_goc.md`, `ov_night/PSEUDO_REPORT_train.md`.

---

## 4. Kết quả tập đóng (54 lớp)

### 4.1 Detection

| Mô hình | mAP | AP50 | AP75 | AP_m | AP_l | AR@100 |
|---|---|---|---|---|---|---|
| B0-MMGDINO-EN (zero-shot) | 0,084 | 0,117 | 0,090 | 0,083 | 0,092 | 0,604 |
| **B0-LLMDet-EN (zero-shot, R1)** | 0,066 | 0,091 | 0,073 | 0,055 | 0,075 | 0,549 |
| B1-EN | 0,384 | 0,475 | 0,433 | 0,368 | 0,396 | 0,827 |
| **B1-L-EN (R2)** | 0,371 | 0,461 | 0,419 | 0,326 | 0,383 | 0,829 |
| B3b-EN | 0,387 | 0,484 | 0,432 | 0,338 | 0,398 | 0,824 |
| B5b (cũ) | 0,389 | 0,484 | 0,436 | 0,346 | 0,400 | 0,828 |
| **B1-EN-lr (L3, dừng ở iter 10000)** | **0,520** | **0,638** | **0,589** | **0,469** | **0,533** | **0,847** |
| **B3b-EN-lr (R3a)** | 0,438 | 0,540 | 0,494 | 0,414 | 0,448 | 0,836 |
| **B5b-fl-lr, chọn theo val (R3b)** | 0,422 | 0,521 | 0,475 | 0,393 | 0,432 | 0,837 |
| B5b-fl-lr, checkpoint cuối | 0,427 | 0,525 | 0,482 | 0,389 | 0,437 | 0,839 |

B5b cũ có CI 95% 0,376–0,435. So với B3b-EN: +0,002 [−0,004; +0,007], chưa phân biệt được (`EVAL_EN_B5V2B.md`).

### 4.1b So ghép cặp có CI (bootstrap 1000 lần theo ảnh test, cùng mẫu ảnh cho mọi mô hình)

| So sánh | ΔmAP | CI 95% của Δ | P(Δ > 0) | Kết luận |
|---|---|---|---|---|
| R2: B1-L-EN − B1-EN | −0,013 | −0,030 … +0,004 | 0,06 | chưa phân biệt được (nghiêng về thấp hơn) |
| B3b-EN − B1-EN | +0,003 | −0,006 … +0,012 | 0,69 | chưa phân biệt được |
| **R3a: B3b-EN-lr − B3b-EN** | **+0,051** | **+0,039 … +0,065** | 1,00 | **cao hơn rõ** |
| B3b-EN-lr − B1-EN | +0,054 | +0,041 … +0,068 | 1,00 | cao hơn (khác learning rate, không dùng để kết luận về caption) |
| **R3b: B5b-fl-lr (chọn theo val) − B3b-EN-lr** | **−0,016** | **−0,027 … −0,006** | 0,00 | **thấp hơn** |
| B5b-fl-lr (checkpoint cuối) − B3b-EN-lr | −0,011 | −0,020 … −0,002 | 0,01 | thấp hơn |
| B5b-fl-lr − B3b-EN (learning rate cũ) | +0,035 | +0,023 … +0,049 | 1,00 | cao hơn (do learning rate, không phải LLM) |
| **L3: B1-EN-lr − B1-EN** | **+0,136** | **+0,113 … +0,162** | 1,00 | **cao hơn rõ** (cùng công thức, chỉ khác learning rate) |
| B3b-EN-lr − B1-EN-lr | −0,082 | −0,106 … −0,060 | 0,00 | thấp hơn (khác điểm xuất phát, không dùng để kết luận về caption) |

Cách đọc cho báo cáo:
- Lỗi learning rate: mức tăng có CI cách xa 0 ở cả B1 (+0,136 [+0,113; +0,162]) lẫn B3b (+0,051), là kết quả chắc nhất của đợt này.
- LLM: khi cùng learning rate đúng, thêm bước LMM làm **giảm** mAP một chút và có ý nghĩa thống kê (CI không chứa 0), ở cả checkpoint chọn theo val lẫn checkpoint cuối. Kết luận "LLM không giúp cho detection tập đóng" có CI ủng hộ.
- Khởi tạo LLMDet: CI chứa 0 nên chỉ nói "không giúp", không nói "làm giảm".
- Tác dụng của caption VG lên mAP chỉ đo công bằng được ở learning rate cũ (B3b-EN − B1-EN, cùng điểm xuất phát):
  +0,003, chưa phân biệt được. Tác dụng của caption nằm ở grounding câu mô tả (mục 4.3), không ở mAP theo tên món.
- B1-EN-lr (0,520) cao hơn B3b-EN-lr (0,438) vì B3b-EN-lr khởi tạo từ B1-EN cũ (train với learning rate ×0,125) và chỉ
  train thêm 8000 iter với lr 2e-5. Dòng này **không** nói caption làm giảm mAP. Muốn đo caption ở learning rate đúng
  phải train B3b từ B1-EN-lr, kèm đối chứng chỉ train thêm OD cùng số iter (hướng phát triển, mục 7).
- CI riêng của từng mô hình (vd B3b-EN-lr 0,426–0,484) lệch về phía trên so với điểm ước lượng, vì bootstrap theo ảnh làm lặp ảnh. Nên báo cáo **CI của hiệu Δ** ở trên, không so chồng CI riêng.
- Nguồn: `grounding_data/vifood54/EVAL_LLM_RETEST_EN_vs_{B1_EN,B3b_EN,B3b_EN_lr}.md`.

### 4.2 Theo tần suất lớp (AP)

| Nhóm (ảnh train) | số lớp | B1-EN | B1-L-EN | B3b-EN | B5b cũ | B1-EN-lr | B3b-EN-lr | B5b-fl-lr |
|---|---|---|---|---|---|---|---|---|
| hiếm (≤ 60) | 13 | 0,295 | 0,264 | 0,300 | 0,298 | **0,433** | 0,326 | 0,314 |
| thường | 33 | 0,403 | 0,396 | 0,406 | 0,409 | **0,538** | 0,465 | 0,446 |
| phổ biến (≥ 151) | 8 | 0,449 | 0,441 | 0,450 | 0,454 | **0,585** | 0,506 | 0,497 |

- Learning rate đúng tăng ở cả ba nhóm. B1-EN-lr so với B1-EN: +0,138 / +0,135 / +0,136, lớp hiếm tăng không kém lớp
  phổ biến. B3b-EN-lr so với B3b-EN: +0,026 / +0,059 / +0,056.
- LLM (B5b-fl-lr so với B3b-EN-lr) thấp hơn ở cả ba nhóm.
- Khởi tạo LLMDet thua nhiều nhất ở lớp hiếm (−0,031).

### 4.3 Grounding câu tự nhiên (R@1, IoU ≥ 0,5)

| Mô hình | tên lớp | L1 | L2 | L2 + vị |
|---|---|---|---|---|
| B1-EN (chỉ OD) | 0,860 | 0,716 | 0,612 | 0,641 |
| B3b-EN (OD + caption VG) | 0,859 | 0,808 | 0,830 | 0,827 |
| B5b (cũ) | 0,861 | 0,801 | 0,830 | 0,826 |
| **B3b-EN-lr** | 0,865 | 0,855 | 0,896 | 0,892 |
| **B5b-fl-lr** | 0,869 | 0,858 | 0,897 | 0,896 |
| B1-EN-lr (chỉ OD, learning rate đúng) | **0,897** | 0,749 | **0,639** | 0,666 |

- **Caption VG tăng mạnh grounding theo câu mô tả** (cùng learning rate cũ, cùng điểm xuất phát): L1 +0,092,
  L2 +0,218, L2 + vị +0,186, trong khi R@1 theo tên lớp không đổi (0,860 / 0,859). Không có caption, detector nhận
  món chủ yếu qua tên. Ví dụ L2 theo lớp (val): cylindrical rice cake 0,28 → 0,87, rice paper 0,38 → 0,89.
- Learning rate đúng tăng thêm grounding câu mô tả (B3b-EN-lr so với B3b-EN: L2 +0,066).
- LLM chỉ thêm ≤ 0,004, trong mức nhiễu.
- **Learning rate đúng một mình không đem lại grounding câu mô tả.** B1-EN-lr có mAP cao nhất (0,520) và tìm theo tên
  tốt nhất (0,897), nhưng L2 chỉ 0,639, gần B1-EN (0,612) và thấp hơn nhiều so với mọi mô hình có caption (B3b-EN
  0,830; B3b-EN-lr 0,896). Khả năng định vị món theo câu mô tả đến từ caption VG, không đến từ việc train tốt hơn.
- Theo lớp (L2, test), B1-EN-lr vẫn yếu ở cylindrical rice cake (0,34), rice vermicelli (0,35), vietnamese pork ham
  (0,36). Với cylindrical rice cake, caption đưa L2 từ 0,28 lên 0,87 (B1-EN → B3b-EN, val).
- Nguồn: `EVAL_GROUNDING_EN.md` (B1-EN, B3b-EN), `EVAL_GROUNDING_EN_VAL.md` (theo lớp, val),
  `EVAL_GROUNDING_EN_B5V2BFLLR.md`, `EVAL_GROUNDING_EN_B1LR.md`.

### 4.4 Đường val mAP (chỉ để mô tả quá trình train, không dùng để kết luận)

| Run | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k |
|---|---|---|---|---|---|---|---|---|
| B3b-EN | 0,398 | 0,400 | 0,398 | 0,401 | 0,404 | 0,410 | 0,411 | 0,411 |
| B3b-EN-lr | 0,400 | 0,419 | 0,427 | 0,437 | 0,454 | 0,456 | 0,460 | 0,463 |
| B5b-fl-lr (bước LMM) | 0,398 | 0,418 | 0,430 | 0,435 | 0,457 | 0,460 | 0,462 | 0,462 |

- B3b-EN cũ bão hòa ở khoảng 0,41, còn bản learning rate đúng vẫn đang tăng ở iter 8000. Train dài hơn có thể còn lên.
- B1-L-EN theo sát B1-EN trên val (0,405 so với 0,406 ở cuối), nhưng thấp hơn trên test.
- B1-EN-lr (mốc 2k / 4k / 6k / 8k / 10k): 0,380 / 0,458 / 0,488 / 0,515 / 0,545, so với B1-EN cũ 0,197 / 0,289 /
  0,343 / 0,366 / 0,389 cùng mốc (cuối 0,406). B1-EN-lr vượt kết quả cuối của B1-EN ngay từ iter 4000.

---

## 5. Kết quả open-vocabulary (46 base / 8 novel, prompt đủ 54 tên)

### 5.1 Learning rate cũ (×0,125)

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV-S1-EN | 0,330 | 0,372 | 0,090 | 0,108 | 0,743 |
| OV-S1P-EN (vòng 1, có lọc SigLIP) | 0,376 | 0,376 | 0,377 | 0,473 | 0,822 |
| OV-S1P-EN seed 2 | 0,370 | 0,369 | 0,374 | 0,467 | 0,830 |
| *OV-S1P-EN, trung bình 2 seed* | *0,373* | *0,373* | *0,376* | *0,470* | *0,826* |
| **OV-S1P-gốc-EN (A, không lọc)** | 0,366 | 0,363 | **0,385** | 0,484 | 0,823 |
| B3b-EN\* (trần, đã thấy box novel) | 0,387 | 0,372 | 0,475 | 0,598 | 0,825 |

AP theo lớp novel:

| Lớp | OV-S1-EN | OV-S1P-EN | OV-S1P-EN seed 2 | OV-S1P-gốc-EN | B3b-EN\* |
|---|---|---|---|---|---|
| pyramid rice dumpling | 0,013 | 0,464 | 0,482 | 0,501 | 0,537 |
| pia pastry | 0,073 | 0,751 | 0,762 | 0,753 | 0,760 |
| cao lau noodles | 0,235 | 0,316 | 0,314 | 0,285 | 0,315 |
| broken rice | 0,009 | 0,091 | 0,069 | 0,057 | 0,502 |
| fermented pork | 0,003 | 0,211 | 0,246 | 0,332 | 0,418 |
| crab soup | 0,053 | 0,453 | 0,430 | 0,482 | 0,497 |
| sea snails | 0,079 | 0,321 | 0,280 | 0,274 | 0,327 |
| fried dough sticks | 0,251 | 0,408 | 0,411 | 0,400 | 0,440 |

**Diễn giải:**
- AP_novel của A và vòng 1 chênh +0,008, dưới ngưỡng 0,01 đã đặt cho so sánh 1 seed. Tập test chỉ có 175 box novel.
  Kết luận: **không khác nhau**. Hai seed của OV-S1P-EN đã chênh nhau 0,003 (AP_novel) và 0,007 (AP_base), nên mức
  chênh của A nằm cỡ dao động giữa các seed.
- Theo từng lớp novel, hai seed chênh tới 0,02–0,04 (sea snails 0,321 / 0,280; fermented pork 0,211 / 0,246;
  broken rice 0,091 / 0,069). Không nên diễn giải chênh lệch từng lớp giữa các biến thể 1 seed.
- Bản gốc có nhiều box hơn và recall cao hơn (0,606 so với 0,543) nhưng precision thấp hơn (0,619 so với 0,825).
  Detector vẫn học được tương đương, nên bộ lọc SigLIP không phải điều kiện cần.
- A giảm AP_base 0,013 (CI của hiệu: −0,012 [−0,023; −0,002], mục 5.3), có thể do box novel nhiễu chồng lên món base.
- Dòng chính vẫn là OV-S1P-EN vòng 1, đã đăng ký trước, không đổi theo kết quả test. A ghi là ablation và là hàng
  giám sát yếu không dùng box thật ở bất kỳ bước chọn nào.
- broken rice vẫn là lớp khó nhất (0,06–0,09 so với trần 0,50): pseudo-box của lớp này có precision 0,21, recall 0,29.

### 5.2 Learning rate đúng (L1, L2, L3)

Cùng dữ liệu, cùng 16000 iter, cùng cách chọn checkpoint theo val (val chỉ có lớp base) như bản cũ. Chỉ khác là tắt
`auto_scale_lr`. Đây là **kiểm tra lại**, không thay dòng chính đã đăng ký trước.

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel | checkpoint |
|---|---|---|---|---|---|---|
| OV-S1-EN (learning rate cũ) | 0,330 | 0,372 | 0,090 | 0,108 | 0,743 | |
| OV-S1P-EN (learning rate cũ) | 0,376 | 0,376 | 0,377 | 0,473 | 0,822 | |
| **OV-S1-EN-lr (L2)** | 0,460 | **0,527** | 0,071 | 0,091 | 0,759 | iter 16000 |
| **OV-S1P-EN-lr (L1)** | **0,525** | 0,520 | **0,556** | **0,691** | 0,835 | iter 14000 |
| **B1-EN-lr\* (trần: cùng công thức, có box novel thật)** | 0,520 | 0,507 | **0,593** | 0,743 | 0,840 | iter 10000 |
| B3b-EN-lr\* (đã thấy box novel; **không** phải trần, xem dưới) | 0,438 | 0,419 | 0,549 | 0,680 | 0,839 | |

AP theo lớp novel (AP / AP50):

| Lớp | OV-S1-EN-lr | OV-S1P-EN-lr | OV-S1P-EN (cũ) | B1-EN-lr\* (trần) |
|---|---|---|---|---|
| pyramid rice dumpling | 0,029 / 0,037 | 0,537 / 0,754 | 0,464 / 0,613 | 0,478 / 0,666 |
| pia pastry | 0,115 / 0,150 | 0,678 / 0,871 | 0,751 / 0,957 | 0,734 / 0,944 |
| cao lau noodles | 0,236 / 0,310 | 0,439 / 0,546 | 0,316 / 0,400 | 0,552 / 0,728 |
| broken rice | 0,015 / 0,018 | 0,497 / 0,589 | 0,091 / 0,112 | 0,773 / 0,931 |
| fermented pork | 0,007 / 0,010 | 0,385 / 0,545 | 0,211 / 0,313 | 0,308 / 0,448 |
| crab soup | 0,072 / 0,085 | 0,823 / 0,992 | 0,453 / 0,541 | 0,823 / 0,962 |
| sea snails | 0,062 / 0,077 | 0,446 / 0,508 | 0,321 / 0,387 | 0,502 / 0,597 |
| fried dough sticks | 0,035 / 0,041 | 0,643 / 0,727 | 0,408 / 0,460 | 0,573 / 0,666 |

Đường val mAP (val chỉ lớp base, chỉ để mô tả quá trình train): OV-S1P-EN-lr đạt 0,383 / 0,439 / 0,458 / 0,473 /
0,494 / 0,508 / **0,530** / 0,527 (iter 2000 → 16000), so với 0,202 → 0,389 ở bản cũ. OV-S1-EN-lr tốt nhất 0,541 ở
iter 16000.

**Diễn giải:**
- Learning rate đúng tăng mạnh lớp base (AP_base 0,372 → 0,527 ở đối chứng), nhưng không tự tăng lớp novel
  (0,090 → 0,071). Không có pseudo-box thì mô hình vẫn gần như không nhận ra món novel, dù tên món có trong prompt.
- Pseudo-box giúp nhiều hơn khi train đủ: +0,496 AP_novel so với +0,297 ở learning rate cũ, và không làm giảm AP_base.
- 7/8 lớp novel tăng so với bản cũ. broken rice tăng nhiều nhất (0,091 → 0,497) dù pseudo-box của lớp này vẫn là bản
  precision 0,21. Riêng pia pastry giảm (0,751 → 0,678). Mức chênh theo lớp là 1 seed, chỉ nên mô tả xu hướng.
- **OV-S1P-EN-lr đạt khoảng 94% AP_novel của trần** (0,556 / 0,593) mà không thấy box novel thật nào. Chênh lệch
  với trần +0,033 [−0,005; +0,069] chưa phân biệt được (mục 5.3). mAP 54 lớp ngang trần (0,525 so với 0,520). Ở learning rate cũ, tỉ lệ này là 79% (0,377 / 0,475 của B3b-EN\*).
- Trần là B1-EN-lr\*, vì OV-S1 dùng y hệt công thức B1 (khởi tạo MM-GDINO, lr 5e-5), chỉ bỏ box 8 lớp novel. Không
  dùng B3b-EN-lr\* làm trần: nó train thêm từ B1-EN vốn train với learning rate ×0,125.
- Trần dừng ở iter 10000 (chưa giảm learning rate), còn OV train đủ 16000 iter. Trần train đủ có thể cao hơn, nên ghi
  "khoảng 94%, trần là cận dưới".
- Theo lớp, OV-S1P-EN-lr vượt trần ở pyramid rice dumpling, fermented pork, fried dough sticks và thua nhiều ở
  broken rice (0,497 so với 0,773), lớp có pseudo-box kém nhất. Chênh theo lớp là 1 seed, chỉ mô tả xu hướng.

### 5.3 So ghép cặp có CI cho OV (bootstrap 300 lần theo ảnh test)

Mốc OV-S1-EN (cùng learning rate cũ):

| Mô hình | Δ AP_novel (CI 95%) | Δ AP_base (CI 95%) |
|---|---|---|
| OV-S1P-EN | +0,297 (+0,232 … +0,363) | +0,003 (−0,010 … +0,015) |
| OV-S1P-EN seed 2 | +0,293 (+0,229 … +0,359) | −0,002 (−0,015 … +0,009) |
| OV-S1P-gốc-EN (A) | +0,301 (+0,227 … +0,369) | −0,009 (−0,020 … +0,003) |
| OV-W-EN (box base + loss LLM, tên novel chỉ có trong caption ảnh) | −0,004 (−0,021 … +0,008) | +0,004 (−0,007 … +0,014) |

Mốc OV-S1P-EN (dòng chính):

| Mô hình | Δ AP_novel (CI 95%) | Δ AP_base (CI 95%) | Kết luận |
|---|---|---|---|
| OV-S1P-EN seed 2 | −0,005 (−0,022 … +0,012) | −0,005 (−0,014 … +0,003) | lặp lại được |
| OV-S1P-gốc-EN (A) | +0,003 (−0,021 … +0,032) | −0,012 (−0,023 … −0,002) | novel ngang nhau; base thấp hơn nhẹ |

Mốc OV-S1-EN-lr (cùng learning rate đúng):

| Mô hình | Δ AP_novel (CI 95%) | Δ AP_base (CI 95%) |
|---|---|---|
| **OV-S1P-EN-lr** | **+0,496 (+0,426 … +0,569)** | −0,006 (−0,025 … +0,012) |
| OV-S1-EN (learning rate cũ) | +0,022 (−0,012 … +0,060) | −0,155 (−0,181 … −0,131) |

Mốc OV-S1P-EN-lr (so với trần cùng learning rate):

| Mô hình | Δ AP_novel (CI 95%) | P(Δ > 0) | Δ AP_base (CI 95%) |
|---|---|---|---|
| B1-EN-lr\* (trần, có box novel thật) | +0,033 (−0,005 … +0,069) | 0,95 | −0,012 (−0,035 … +0,005) |

Trần cao hơn OV-S1P-EN-lr khoảng 0,03 AP_novel, nhưng CI của chênh lệch chứa 0 (sát biên): với 175 box novel test,
chưa phân biệt được pseudo-box với box người vẽ.

- Pseudo-box tăng AP_novel rõ ở cả hai mức learning rate, và không làm giảm AP_base ở mức có ý nghĩa.
- Seed 2 và bản gốc A đều không phân biệt được với dòng chính về AP_novel.
- Bootstrap 300 lần (OV) ít hơn tập đóng (1000 lần) vì `eval_ov.py` chạy đơn luồng. Các kết luận trên đều có CI cách 0
  xa hoặc chứa 0 rõ, nên số lần lấy mẫu không làm đổi kết luận.
- Nguồn: `ov_night/EVAL_OV_EN_vs_OV_S1_EN.md`, `ov_night/EVAL_OV_EN_vs_OV_S1P_EN.md`,
  `ov_night/EVAL_OV_EN_lr_vs_OV_S1_EN_lr.md`, `ov_night/EVAL_OV_EN_lr_vs_OV_S1P_EN_lr.md`.

### 5.4 SigLIP

SigLIP (`siglip-so400m-patch14-384`, dùng nguyên bản, không train thêm) là mô hình ảnh–chữ: cho một crop và 54 đoạn
văn bản, nó trả về xác suất `p_siglip(c)` crop khớp với từng lớp. Văn bản mỗi lớp có hai kiểu: `name` (chỉ tên tiếng
Anh) và `name_def` (tên kèm mô tả hình thái). Trong đồ án SigLIP được dùng ở **hai chỗ**, cho hai kết luận ngược nhau.

**a) Lọc pseudo-box khi train OV-S1P (C1–C3): không cần thiết.**

| | Cách làm |
|---|---|
| C1 | Crop box (đệm 10%); loại nếu nhãn ảnh không nằm trong top-3 của SigLIP. Điểm chọn = điểm detector × `p_siglip(nhãn ảnh)` |
| C2 | Thêm box nếu SigLIP xếp nhãn ảnh ở top-1 và điểm detector ≥ 0,25, tối đa 8 box/ảnh (món nhiều miếng) |
| C3 | Bỏ khỏi train ảnh novel không còn box nào (34 ảnh) |

Bộ lọc làm pseudo-box sạch hơn (precision 0,619 → 0,825, recall 0,606 → 0,543), nhưng detector học ra như nhau
(AP_novel 0,385 không lọc, 0,377 có lọc; CI của hiệu chứa 0, mục 5.1 và 5.3).

**b) Gọi lại tên món lúc suy luận (`ov_siglip_rescore.py`): tăng mạnh.**

- Lý do: phân rã lỗi của OV-S1-EN cho thấy gần như mọi món novel đều có box bao đúng vị trí, nhưng tên top-1 đúng chỉ
  5% (tên đúng trong top-3: 13%). Detector **tìm thấy món nhưng gọi sai tên**.
- Cách làm: mỗi ảnh lấy 40 box điểm cao nhất, crop (đệm 10%), tính `p_siglip(c)` với văn bản `name_def`, rồi trộn với
  điểm detector (biến thể v3): `score(c) = obj · sqrt(s_det(c)/obj · p_siglip(c))`, `obj` là điểm cao nhất của box,
  giữ top-5 lớp mỗi box.
- Biến thể v3 và văn bản `name_def` được **chốt trên val chỉ có lớp base, trước khi xem test** (AP_base val: v3 0,503,
  các biến thể khác 0,395–0,397; `name` 0,475).

| Mô hình (learning rate cũ) | AP_novel | AP_base | mAP |
|---|---|---|---|
| OV-S1-EN | 0,090 | 0,372 | 0,330 |
| OV-S1-EN + SigLIP (`name`) | 0,369 | 0,460 | 0,446 |
| OV-S1-EN + SigLIP (`name_def`) | 0,414 | 0,482 | 0,472 |
| OV-S1P-EN | 0,377 | 0,376 | 0,376 |
| **OV-S1P-EN + SigLIP (`name_def`)** | **0,564** | **0,476** | **0,489** |

CI ghép cặp (bootstrap 300 lần theo ảnh test):

| So sánh | Δ AP_novel (CI 95%) | Δ AP_base (CI 95%) | Kết luận |
|---|---|---|---|
| OV-S1-EN + SigLIP − OV-S1-EN | +0,346 (+0,271 … +0,424) | +0,110 (+0,082 … +0,140) | SigLIP một mình đã tăng rõ |
| OV-S1P-EN + SigLIP − OV-S1P-EN | +0,185 (+0,133 … +0,242) | +0,101 (+0,074 … +0,129) | cộng thêm được trên pseudo-box |
| OV-S1-EN + SigLIP − OV-S1P-EN | +0,049 (−0,030 … +0,133) | +0,107 (+0,079 … +0,138) | novel chưa phân biệt được |
| OV-S1P-EN + SigLIP − OV-S1-EN | +0,482 (+0,421 … +0,556) | +0,104 (+0,078 … +0,131) | |

- Chỉ riêng SigLIP (không cần pseudo-box) đã đưa AP_novel từ 0,090 lên 0,414, ngang pseudo-box. Hàng này vẫn là OV
  chuẩn, vì chỉ dùng tên và mô tả bằng chữ của lớp.
- SigLIP và pseudo-box cộng dồn được: dùng cả hai đạt 0,564, cao nhất ở learning rate cũ.
- SigLIP tăng cả AP_base khoảng +0,10, vì nó sửa cả nhầm lẫn giữa các món base giống nhau.
- Mô tả hình thái đóng góp +0,045 AP_novel so với chỉ dùng tên (0,369 → 0,414). Nên báo cáo cả hàng chỉ dùng tên.
- Cách ghi trong luận văn: hàng "+ SigLIP" là **hệ detector + bộ phân loại ảnh–chữ**, tốn thêm khoảng 1 GB VRAM và
  thời gian suy luận. OV-S1-EN + SigLIP xếp vào OV chuẩn; OV-S1P-EN + SigLIP xếp vào OV giám sát yếu.
- Hạn chế: `name_def` lúc đầu được chọn từ một phép đo trên crop test; kiểm lại trên val chỉ lớp base vẫn chọn
  `name_def`, nên các số giữ nguyên. SigLIP chưa áp lên các bản learning rate đúng (chỉ cần suy luận lại, không train).
- Nguồn: `EVAL_OV_SIGLIP_EN.md`, `ov_night/EVAL_OV_SIGLIP_vs_OV_S1_EN.md`, `ov_night/EVAL_OV_SIGLIP_vs_OV_S1P_EN.md`,
  `sessions/2026-11-28_ov_s1p_tong_quan.md` (mục 3.3, 5).

---

## 6. OV-S1P-EN seed 2

| | AP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| seed 1 (mặc định) | 0,376 | 0,376 | 0,377 | 0,473 | 0,822 |
| seed 2 | 0,370 | 0,369 | 0,374 | 0,467 | 0,830 |
| chênh (seed 2 − seed 1) | −0,006 | −0,007 | −0,003 | −0,006 | +0,008 |
| CI 95% của hiệu (bootstrap 300) | | −0,005 (−0,014 … +0,003) | −0,005 (−0,022 … +0,012) | | |

Hiệu do bootstrap tính (−0,005) hơi khác hiệu điểm (−0,003, −0,007) vì là trung bình trên các mẫu lặp. Cả hai CI đều
chứa 0.

- Kết luận OV-S1P (AP_novel từ 0,090 lên ~0,376) lặp lại được với seed khác. Báo cáo có thể ghi "0,377 / 0,374 (2 seed)".
- Checkpoint chọn theo val (chỉ lớp base): seed 2 là iter 12000, seed 1 là iter 16000.
- Nguồn: `grounding_data/vifood54/ov_night/EVAL_OV_EN_s2.md`.

---

## 7. Gợi ý cập nhật báo cáo gốc

| Phần trong báo cáo | Cập nhật |
|---|---|
| Thiết lập thực nghiệm | Ghi learning rate thực tế (6,25e-6 cho B1/OV, 2,5e-6 cho B3b/B5b cũ) và nguyên nhân `auto_scale_lr`. Thêm mục "kiểm tra lại với learning rate đúng" (Bảng 2, mục 0) |
| Bảng tập đóng chính | Giữ Bảng 1 (thiết kế gốc). Thêm Bảng 2: B1-EN-lr, B3b-EN-lr, B5b-fl-lr (mục 4.1). B0-LLMDet-EN, B1-L-EN đưa vào mục phụ |
| Bảng theo tần suất lớp, grounding | Thêm cột B1-EN-lr, B3b-EN-lr, B5b-fl-lr (mục 4.2, 4.3) |
| Chương caption | Kết luận: caption VG không đổi mAP theo tên món (+0,003) nhưng tăng mạnh grounding câu mô tả (L2 R@1 0,612 → 0,830). Train đúng learning rate mà không có caption (B1-EN-lr) chỉ đạt 0,639 (mục 4.3) |
| Chương LLM | Thay kết luận "B5b ngang B3b, chưa phân biệt được" bằng: khi sửa đúng paper và đúng learning rate, LLM vẫn không giúp (0,422 so với 0,438). Khởi tạo LLMDet cũng không giúp (R1, R2) |
| Chương OV | Thêm seed 2 (mục 6), A làm ablation bộ lọc SigLIP (mục 5.1), CI ghép cặp (mục 5.3), SigLIP gọi lại tên (mục 5.4). Thêm "kiểm tra lại với learning rate đúng" (mục 5.2): pseudo-box +0,496 AP_novel, đạt khoảng 94% trần B1-EN-lr\*; learning rate đúng một mình không giúp lớp novel |
| Thảo luận / phát hiện | Learning rate là yếu tố ảnh hưởng lớn nhất (B1 +0,136 mAP, AP_base OV +0,155), lớn hơn mọi thay đổi về mô hình. Ở OV, learning rate và pseudo-box bổ sung cho nhau: learning rate tăng lớp base, pseudo-box tăng lớp novel. Giải thích vì sao B1-EN-lr > B3b-EN-lr không phải so sánh phương pháp (mục 0) |
| Hạn chế | B1-EN-lr dừng ở iter 10000/16000, trước lần giảm learning rate, nên 0,520 và trần OV là cận dưới. Chưa đo được tác dụng của caption VG và LLM khi khởi tạo từ B1-EN-lr. Mỗi cấu hình 1 seed (trừ OV-S1P-EN có 2 seed). SigLIP chưa áp lên các bản learning rate đúng |
| Hướng phát triển | Train lại toàn chuỗi với learning rate đúng: từ B1-EN-lr, so B3b với đối chứng chỉ train thêm OD cùng số iter, rồi B5b. OV vòng 2 (proxy split) |

**Các mục còn chờ:** không còn. Các so sánh detection (tập đóng và OV) đều có CI ghép cặp; grounding (mục 4.3) chỉ có số điểm.

---

## 8. File nguồn

| Nội dung | File |
|---|---|
| R1, R2 | `grounding_data/vifood54/EVAL_LLMDET_BASE_EN.md` |
| R3a, R3b (detection, theo tần suất) | `grounding_data/vifood54/EVAL_EN_B5V2BFLLR.md` |
| Grounding R3 | `grounding_data/vifood54/EVAL_GROUNDING_EN_B5V2BFLLR.md` |
| A | `grounding_data/vifood54/ov_night/EVAL_OV_EN_goc.md`, `ov_night/PSEUDO_REPORT_goc.md` |
| B5b cũ | `grounding_data/vifood54/EVAL_EN_B5V2B.md`, `EVAL_GROUNDING_EN_B5V2B.md` |
| Seed 2 | `grounding_data/vifood54/ov_night/EVAL_OV_EN_s2.md` |
| OV learning rate đúng (L1, L2) | `grounding_data/vifood54/ov_night/EVAL_OV_EN_lr.md`, `EVAL_OV_EN_lr_vs_OV_S1_EN_lr.md` |
| B1-EN-lr (L3) | `grounding_data/vifood54/EVAL_EN_B1LR.md`, `ov_night/EVAL_OV_EN_lr_b1.md`; `EVAL_GROUNDING_EN_B1LR.md`; `EVAL_LLM_RETEST_EN_vs_B1_EN_lr.md`, `ov_night/EVAL_OV_EN_lr_vs_OV_S1P_EN_lr.md` |
| CI ghép cặp OV | `grounding_data/vifood54/ov_night/EVAL_OV_EN_vs_OV_S1_EN.md`, `EVAL_OV_EN_vs_OV_S1P_EN.md`, `EVAL_OV_SIGLIP_vs_OV_S1_EN.md`, `EVAL_OV_SIGLIP_vs_OV_S1P_EN.md` |
| Log train | `llmdet_vietnamese_food/work_dirs/{vifood54_b1_llmdet_en, vifood54_ov_s1p_goc_od_en, vifood54_b3b_ft_en_lrfix, vifood54_b5_align_en_frozenlora_lrfix, vifood54_b5_lmm_en_v2b_frozenlora_lrfix, vifood54_ov_s1p_od_en_s2, vifood54_ov_s1p_od_en_lr, vifood54_ov_s1_od_en_lr, vifood54_b1_od_en_lr}/` |
| Script learning rate đúng | `scripts/vifood54/run_ov_lr.sh`, `queue_3011b.sh`, `queue_0112.sh`, `queue_0112b.sh`, `eval_b1_lr.sh` |
| Script SigLIP | `scripts/vifood54/ov_siglip_rescore.py`, `siglip_util.py`, `boot_siglip_ci.sh` |
| Kế hoạch | `sessions/PLAN_CUOI_2026-11-28.md`, `sessions/PLAN_GAP_2026-11-30.md`, `sessions/PLAN_LLM_RETEST.md` |
