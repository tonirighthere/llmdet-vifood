# 28/11/2026 — Kế hoạch tiếp theo sau OV-S1P-EN

> **Đã được thay bằng `PLAN_CUOI_2026-11-28.md` (28/11, 23:30).** Chỉ dùng file này để tra chi tiết.

> Bản rút gọn kèm lệnh chạy: `PLAN_2026-11-28_co_ban_chay_tiep.md`. Thứ tự đã cập nhật như sau: đêm 28/11 chạy H8 (pseudo-box gốc, hàng sạch); ngày 29/11 làm H1, H2a và chuẩn bị H3; đêm 29/11 chạy H3 nếu qua cổng, nếu không thì chạy H7.

Kế hoạch được lập sau đợt chạy đêm 26 → 27/11 (`sessions/2026-11-28_ov_s1p_tong_quan.md`). Kế hoạch này thay phần
"việc còn lại" của:
- `PLAN_2026-11-26_review_va_cai_thien.md`
- `PLAN_2026-11-26_co_ban_server191.md`
- `PLAN_DEMO_BAO_VE.md`
- `PLAN_OV_PSEUDO_BOX.md` (Bước 6)

Mọi job chạy trên server 191, dùng 1 × RTX 3090 chung với người khác.

---

## 0. Hiện trạng (kiểm tra ngày 28/11)

### 0.1 Đã xong

| Hạng mục | Kết quả | File |
|---|---|---|
| OV-S1-EN, OV-W-EN đo lại | 0,090 / 0,089 AP_novel, khớp mốc | `EVAL_OV_EN.md` |
| SigLIP chấm lại tên (OV) | v3 được chốt trên val chỉ gồm lớp base; S1 tăng từ 0,090 lên 0,414 | `EVAL_OV_SIGLIP_EN.md` |
| Pseudo-box bản SigLIP (C1–C3) | precision 0,825, recall 0,543 | `PSEUDO_REPORT_siglip.md` |
| OV-S1P-EN | AP_novel 0,377, Δ +0,297 [+0,232; +0,363] | `EVAL_OV_EN.md` |
| OV-S1P-EN + SigLIP | AP_novel 0,564, mAP54 0,489 | `EVAL_OV_SIGLIP_EN.md` |
| Phân rã lỗi S1 / W / S1P | tỉ lệ gọi đúng tên top-1 tăng từ 5% lên 55% | `ov_night/decompose_*.txt` |
| Tab demo "Món chưa từng học" | chạy được với OV-S1P-EN và OV-S1-EN | `app_vifood54.py` |
| Báo cáo luận văn (Doc) | đã có số OV đêm 26–27/11 | Claude Doc |

### 0.2 Chưa xong

| Hạng mục | Trạng thái |
|---|---|
| CI bootstrap cho các hàng "+ SigLIP" | chưa có (`ov_siglip_rescore.py` chỉ in AP) |
| Phân rã lỗi cho S1P + SigLIP | chưa chạy |
| SigLIP cho **tập đóng** (B3b-EN + SigLIP) | chưa làm; chưa có preds val của B3b-EN |
| Vòng 2 pseudo-box | chưa làm |
| Sửa `auto_scale_lr` (LR thực chỉ bằng 1/8) | chưa sửa; không config `*vifood54*` nào ghi đè |
| Cache Gemini ra đĩa | chưa; `vifood54_vlm.py` vẫn dùng `_CACHE = {}` trong RAM |
| Bộ ảnh demo lưu sẵn, video | chưa; chưa có `share/demo_bao_ve/` |
| Phần mở đầu luận văn | đã soạn nhưng chưa chèn vào Doc |

### 0.3 Tài nguyên máy

- GPU: còn khoảng 17 GB trống (người khác dùng khoảng 7 GB).
- **Ổ `/` đầy 100%, chỉ còn 6,7 GB.** `work_dirs` nằm trên ổ CIFS, còn khoảng 1,1 TB.
- Lần train OV-S1P-EN thực tế mất **khoảng 8 giờ** (04:13 → 12:30, đã gồm test), không phải 3–4 giờ như plan cũ
  ước tính. Mỗi đêm vì vậy chỉ chạy được **1 lần train 16k iter**.

---

## 1. Nguyên tắc chọn việc

1. Ưu tiên việc **offline trên `preds.pkl`** và việc chỉ cần CPU. GPU ban đêm dành cho đúng 1 lần train.
2. Siêu tham số và biến thể chỉ được chọn trên **val** (với OV thì chỉ dùng lớp base của val). Test chạy **một lần**
   cho cấu hình đã chốt.
3. Mỗi thí nghiệm có **cổng quyết định ghi trước** (mục 3). Ghi lựa chọn vào file kết quả trước khi train.
4. Mỗi hàng trong bảng luận văn phải có: AP, Δ so ghép cặp kèm CI 95%, số seed, và ghi rõ có dùng SigLIP / nhãn mức
   ảnh hay không.

---

## 2. Các hướng, xếp theo lợi ích trên giờ GPU

| # | Hướng | Lợi ích kỳ vọng | GPU | Ưu tiên |
|---|---|---|---|---|
| H1 | Chốt số OV: CI cho hàng + SigLIP, phân rã S1P + SigLIP | đủ bằng chứng cho luận văn | ~0 (dùng cache) | **P0** |
| H2 | SigLIP cho tập đóng (B3b-EN + SigLIP, sau đó linear probe) | mAP54 tập đóng có thể tăng từ 0,387 lên ~0,47 (trên OV, AP_base tăng 0,372 → 0,482) | ~1–3 h | **P0** |
| H3 | Vòng 2 pseudo-box (tự huấn luyện) | nâng cơm tấm / nem chua; AP_novel có thể tăng thêm 0,02–0,06 | ~8,5 h (1 đêm) | P1 |
| H4 | Củng cố demo bảo vệ | demo chạy ổn khi mất mạng hoặc GPU bận | ~1 h | **P0** |
| H5 | Cập nhật luận văn và slide | – | 0 | **P0**, làm liên tục |
| H6 | Thêm seed cho OV-S1P-EN | thu hẹp CI; Δ hiện tại cách 0 rất xa nên khó đổi kết luận | 8 h / seed | P2 |
| H7 | Sửa LR, train lại B1/B3b | chưa chắc có lợi; cần nhiều đêm | 8–16 h | P2 → "hướng phát triển" |

Những việc **không làm tiếp**, vì đã có kết quả âm:
- loss LLM cho OV (OV-W 0,089 so với S1 0,090);
- đưa mô tả món vào prompt BERT (S1_desc 0,021);
- mở backbone ở nhánh OV.

---

## 3. Chi tiết từng hướng

### H1 — Chốt số OV (P0, ~0,5 ngày, CPU)

Mục tiêu: các hàng "+ SigLIP" có CI giống các hàng detector, và có bảng phân rã lỗi cho hệ tốt nhất.

1. **Lưu kết quả v3** cho 3 mô hình, đọc xác suất từ cache `.npy` nên không tốn GPU:

```bash
cd /mnt/atin_t2/tuan/SoPSoP
W=llmdet_vietnamese_food/work_dirs; GT=grounding_data/vifood54/annotations_en/instances_test.json
OV=grounding_data/vifood54/annotations_ov_en/ov_classes.json
for m in s1 w s1p; do
  python scripts/vifood54/ov_siglip_rescore.py --name OV_${m^^}_EN_SIG --pred $W/vifood54_ov_en_test_$m/preds.pkl \
    --gt $GT --ov $OV --text name_def --save v3:$W/vifood54_ov_en_test_$m/siglip_v3.json
done
```

2. **Code nhỏ**: thêm vào `eval_ov.py` khả năng đọc file `.json` (danh sách det kiểu COCO) bên cạnh `preds.pkl`. Cách
   đơn giản hơn là viết `json2pkl.py` để đổi định dạng. Kiểm tra bằng cách cho hàng v3 của S1 ra lại đúng
   0,414 / 0,482.
3. **Bootstrap ghép cặp**, 300 mẫu, cùng seed với `EVAL_OV_EN.md`:
   - mốc OV-S1-EN: so S1 + SigLIP, W + SigLIP, S1P, S1P + SigLIP;
   - mốc OV-S1P-EN: so S1P + SigLIP, để đo riêng phần SigLIP đóng góp trên S1P;
   - mốc B3b-EN*: so S1P + SigLIP, để biết việc "vượt trần" có phân biệt được hay không.

   Kết quả ghi ra `grounding_data/vifood54/EVAL_OV_SIGLIP_EN_CI.md`.
4. **Phân rã lỗi** cho S1 + SigLIP và S1P + SigLIP (`ov_decompose_novel.py` đọc file pkl, nên dùng `json2pkl.py`):
   - ghi tỉ lệ gọi đúng tên top-1 và top-3;
   - liệt kê các món bị gọi nhầm sang món khác (cao lầu → mì Quảng, nem chua → bánh tét).

   Kết quả ghi ra `ov_night/decompose_s1p_siglip.txt`.

Xong khi: bảng OV trong luận văn có cột CI cho cả 9 hàng.

### H2 — SigLIP cho tập đóng (P0, ~1 ngày, 1–3 giờ GPU)

Lý do: trên OV-S1-EN, SigLIP v3 nâng AP_base từ 0,372 lên 0,482 mà không cần train. Phân rã lỗi của B3b-EN cho thấy
khoảng 0,27 mAP bị mất ở bước gọi tên. Đây là đòn bẩy lớn nhất còn lại cho **kết quả chính** của luận văn, tức tập đóng
54 lớp.

**H2a — Zero-shot v3 trên B3b-EN** (khoảng 1 giờ GPU)

1. Sinh preds val của B3b-EN bằng `mmdet_test.py` với `--cfg-options` trỏ `test_dataloader` / `test_evaluator`
   sang `annotations_en/instances_val.json`. Mất khoảng 3 phút, ra `work_dirs/vifood54_en_val_b3b/preds.pkl`.
2. Thêm cờ `--closed` vào `ov_siglip_rescore.py`: tính AP trên đủ 54 lớp, không tách base/novel (không cần `--ov`).
3. Trên **val**, so các biến thể goc / v1 / v3 và `topb` ∈ {20, 40}; chọn 1 cấu hình.
4. Chạy **test một lần** với cấu hình đã chọn. Bootstrap ghép cặp so với B3b-EN, rồi chạy `decompose_errors.py`.
   Kết quả ghi ra `grounding_data/vifood54/EVAL_SIGLIP_CLOSED_EN.md`.

**H2b — Linear probe SigLIP trên crop train** (khoảng 2 giờ GPU). Chỉ làm nếu H2a cho Δ dương.

1. Trích đặc trưng ảnh SigLIP cho khoảng 18 nghìn crop GT của train (đệm 10%, kèm crop xê dịch ±10% để giống box
   detector), cache ra `.npy`.
2. Train logistic regression 54 lớp trên đặc trưng đã cache (CPU, vài phút). Khởi tạo bằng embedding văn bản `name_def`.
3. Chấm lại: `s' = obj · (s_det/obj)^(1−β) · p_probe^β`, với β chọn trên val trong {0,3; 0,5; 0,7}.
4. **Không dùng cho OV**: probe học từ box có nhãn, nên có box novel thì phạm giao thức OV. Với OV chỉ được train probe
   trên crop base, và khi đó lớp novel vẫn lấy từ văn bản. Nếu làm biến thể này thì ghi riêng.

**Cổng G-H2**

| Kết quả trên test (Δ mAP54 so với B3b-EN, CI 95%) | Quyết định |
|---|---|
| CI không chứa 0 và Δ ≥ +0,03 | bật SigLIP **mặc định** ở tab "Nhận diện 54 món"; thêm hàng vào bảng chính |
| CI không chứa 0 nhưng Δ < +0,03 | đưa vào bảng; trong demo để thành ô tùy chọn, mặc định tắt |
| CI chứa 0 | ghi kết quả âm; SigLIP chỉ dùng ở tab OV |

Ghi thêm thời gian suy luận và VRAM (detector so với detector + SigLIP) để trả lời câu hỏi về chi phí.

### H3 — Vòng 2 pseudo-box (P1, 1 ngày làm và 1 đêm train)

Lý do: hai lớp yếu nhất cũng là hai lớp có pseudo-box kém nhất:
- cơm tấm: AP 0,091, recall pseudo-box 0,30;
- nem chua: AP 0,211, recall pseudo-box 0,33.

OV-S1P-EN đã biết tên các món novel (gọi đúng top-1 55%, so với 5% của S1), nên box ứng viên do nó sinh ra nhiều khả
năng tốt hơn.

1. Cho OV-S1P-EN dự đoán trên 588 ảnh novel của train (`weak_novel.jsonl`), khoảng 10 phút GPU. Kết quả ghi ra
   `work_dirs/vifood54_ov_weak_preds_novel_r2/preds.pkl`.
2. Sinh pseudo-box vòng 2 với **cùng tham số** C1–C3. Không chỉnh ngưỡng; nếu chỉnh thì một lần thay đổi chỉ đổi
   một yếu tố.

```bash
cd llmdet_vietnamese_food
python ../scripts/vifood54/weak/make_pseudo_boxes.py --src novel \
  ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel.jsonl \
  ../grounding_data/vifood54/annotations_ov_en/weak/instances_weak_novel.json \
  work_dirs/vifood54_ov_weak_preds_novel_r2/preds.pkl \
  --oracle ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel_oracle.jsonl \
  --siglip --drop-unlabeled --report ../grounding_data/vifood54/PSEUDO_REPORT_r2.md
```

   Trước khi chạy cần kiểm tra:
   - `make_pseudo_boxes.py` có đọc được preds của mô hình **đã có tên novel trong label map** hay không. S1P trả về điểm
     cho cả lớp novel, trong khi S1 thì không; cần xác nhận cách gom cụm dùng điểm "không phân lớp".
   - Có cần đổi tên file train để không ghi đè bản vòng 1 hay không. Bắt buộc phải giữ `train_od_rfs_pseudo.jsonl` của
     vòng 1.

3. **Cổng G-H3a**, kiểm tra chất lượng pseudo-box trên box thật của train. Cổng này ghi trước khi xem số.

| So vòng 2 với vòng 1 (P 0,825 / R 0,543) | Quyết định |
|---|---|
| R tăng ≥ 0,05 và P giảm ≤ 0,03 | train vòng 2 |
| Recall cơm tấm + nem chua tăng ≥ 0,10 và P tổng giảm ≤ 0,03 | train vòng 2 |
| còn lại | dừng; ghi kết quả "tự huấn luyện không cải thiện nhãn" vào luận văn |

4. Train OV-S1P2-EN qua đêm với cùng config, lịch và LR như S1P, khởi tạo từ MM-GDINO chứ không từ S1P, để chỉ khác
   dữ liệu. Chạy trong tmux `-t =training`, mất khoảng 8,5 giờ.
5. Đánh giá:
   - bootstrap ghép cặp so với OV-S1P-EN và OV-S1-EN;
   - SigLIP v3 trên preds mới;
   - phân rã lỗi.

**Cổng G-H3b**

| Δ AP_novel của S1P2 so với S1P (CI 95%) | Quyết định |
|---|---|
| CI không chứa 0 và AP_base giảm ≤ 0,01 | S1P2 thay S1P trong demo và bảng chính; S1P làm hàng ablation |
| CI chứa 0 | giữ S1P; ghi S1P2 là ablation âm |

Rủi ro: tự huấn luyện có thể khuếch đại lỗi (cao lầu ↔ mì Quảng). Precision đo trên box thật của train chính là cách
kiểm soát rủi ro này. Trong luận văn phải ghi rõ đã nhìn số đo đó khi ra quyết định.

### H4 — Củng cố demo bảo vệ (P0, ~1,5 ngày)

| # | Việc | Chi tiết | Xong khi |
|---|---|---|---|
| 4.1 | Cache Gemini ra đĩa | `vifood54_vlm.py`: ghi `_CACHE` ra `work_dirs/vlm_cache.json` sau mỗi lần gọi, nạp lại khi khởi động; giao diện ghi rõ nguồn kết quả ("Gemini" / "Gemini (cache)" / "không có Gemini") | tắt mạng vẫn chạy lại được ảnh đã cache |
| 4.2 | Nạp đủ mô hình | đo VRAM khi nạp cùng lúc B3b-EN + OV-S1P-EN + OV-S1-EN + SigLIP; nếu vượt khoảng 8 GB thì chỉ nạp mô hình khi tab được dùng | `nvidia-smi` ghi lại |
| 4.3 | Bộ ảnh demo | 12–15 ảnh: 3–4 mâm nhiều món, 2 cặp dễ nhầm, 3–4 món novel (có ít nhất 1 ảnh cơm tấm hoặc nem chua sai một phần), 2 câu tự nhiên, 2–3 ảnh chụp thật mới. Chỉ lấy từ test hoặc ảnh mới, ghi nguồn từng ảnh | `share/demo_bao_ve/` có PNG + JSON |
| 4.4 | Dọn ổ `/` | còn 6,7 GB: dời log, cache HF hoặc pip sang CIFS; app không ghi vào `/` | ổ `/` còn ≥ 15 GB |
| 4.5 | Bảng trong app | cập nhật `RESULTS_MD` / `OV_INTRO` theo H1–H3 (CI, S1P2 nếu có, tập đóng + SigLIP) | số khớp file `EVAL_*` |
| 4.6 | Video dự phòng | quay toàn bộ kịch bản, 3–5 phút | file video trong `share/demo_bao_ve/` |
| 4.7 | Tổng duyệt | 2 lần, bấm giờ; chạy checklist ngày bảo vệ (`PLAN_DEMO_BAO_VE.md` mục 3) | – |

### H5 — Luận văn và slide (P0, làm liên tục)

1. Chèn phần mở đầu đã soạn: bìa, lời cam đoan, lời cảm ơn, mục lục, danh mục hình/bảng/từ viết tắt. Đổi tiêu đề H1
   và ngày ở dòng byline.
2. Chương 6, phần OV:
   - thêm cột CI cho các hàng + SigLIP (H1);
   - thêm bảng phân rã lỗi cho S1P + SigLIP;
   - nếu H3 đạt thì thêm mục "vòng 2".
3. Chương 5/6, phần tập đóng: thêm hàng B3b-EN + SigLIP (H2) kèm bảng phân rã lỗi trước/sau. Câu chuyện chung:
   "điểm mất ở bước gọi tên → thêm bước gọi tên → tăng X".
4. Chương 7: chuyển H6, H7 (LR, seed) và các hướng chưa làm vào "Hướng phát triển".
5. Slide, khoảng 15–20 trang. Kèm các câu trả lời soạn sẵn:
   - "LLM có giúp không?"
   - "SigLIP có phải gian lận OV không?"
   - "OV-S1P dùng nhãn gì?"
   - "Vì sao vượt trần?"

### H6, H7 — Chỉ làm nếu còn đêm GPU trống

- **H8 (thêm 28/11 sau khi kiểm tra rò rỉ)**: train OV-S1P-EN với bản pseudo-box **gốc**, không có C1–C3 và không dùng box
  thật để chọn bản. Việc này mất 1 đêm và cho một hàng giám sát yếu hoàn toàn sạch, đồng thời cho ablation về tác dụng
  của C1–C3 (`ov_night/kiem_tra_leakage/KET_LUAN.md`). Ưu tiên ngang H3.

- **H6**: thêm seed 2 và 3 cho OV-S1P-EN (mỗi seed 1 đêm), báo cáo trung bình ± độ lệch chuẩn.
- **H7**: tắt `auto_scale_lr` trong `..._vifood54_b1_od.py` (`auto_scale_lr = dict(base_batch_size=16, enable=False)`),
  train lại B1-EN với LR thực 2,5e-5 và backbone vẫn khóa (R1 trong plan review), mất 1 đêm.
  - Nếu mAP val tăng ≥ 0,02: ghi vào hướng phát triển kèm số đo; **không** chạy lại chuỗi B3b/B5 trước bảo vệ.
  - Không áp thay đổi này cho nhánh OV, để giữ so sánh S1 / S1P / S1P2.

---

## 4. Lịch đề xuất

Lịch này giả định bảo vệ sau khoảng 10 ngày. Nếu sớm hơn thì cắt từ dưới lên: H6/H7 → H3 → H2b.

| Ngày | Ban ngày (CPU / GPU ngắn) | Ban đêm (GPU, 1 lần train) |
|---|---|---|
| **T7 28/11** | H1.1–H1.3 (CI cho SigLIP); H2a.1 preds val B3b-EN; H3.1 preds vòng 2 trên 588 ảnh; H3.2–3 cổng G-H3a | nếu G-H3a đạt: **train S1P2**; nếu không: H7 (B1-EN với LR đã sửa) |
| CN 29/11 | H2a.2–4 (B3b-EN + SigLIP, test một lần); H1.4 phân rã lỗi; H4.4 dọn ổ | (tiếp tục đêm trước nếu chưa xong) |
| T2 30/11 | đánh giá S1P2 (H3.5, G-H3b); H2b nếu G-H2 dương | H6 seed 2 hoặc H7 |
| T3 1/12 | H4.1 cache Gemini, H4.2 VRAM, H4.5 bảng trong app | H6 seed 3 (tùy chọn) |
| T4 2/12 | H4.3 bộ ảnh demo + kết quả lưu sẵn | – |
| T5–T6 3–4/12 | H5: cập nhật luận văn (OV, tập đóng, mở đầu, hướng phát triển) | – |
| T7–CN 5–6/12 | slide; H4.6 video; H4.7 tổng duyệt lần 1 | – |
| T2 7/12 | sửa theo tổng duyệt; tổng duyệt lần 2; đóng băng code và số liệu | – |

**Đóng băng** từ 7/12: không train mới; chỉ sửa lỗi demo và lỗi chữ.

---

## 5. Bảng kết quả cuối mong muốn (để điền)

| Nhóm | Mô hình | AP_novel | AP_base | mAP54 | Δ (CI 95%) | Seed |
|---|---|---|---|---|---|---|
| Tập đóng | B3b-EN | – | – | 0,387 | mốc | 1 |
| | B3b-EN + SigLIP (H2a) | – | – | ? | ? | 1 |
| | B3b-EN + SigLIP probe (H2b) | – | – | ? | ? | 1 |
| OV chuẩn | OV-S1-EN | 0,090 | 0,372 | 0,330 | mốc | 1 |
| | OV-S1-EN + SigLIP | 0,414 | 0,482 | 0,472 | ? (H1) | 1 |
| OV giám sát yếu | OV-S1P-EN | 0,377 | 0,375 | 0,376 | +0,297 [+0,232; +0,363] | 1 (→3, H6) |
| | OV-S1P-EN + SigLIP | 0,564 | 0,476 | 0,489 | ? (H1) | 1 |
| | OV-S1P2-EN (H3) | ? | ? | ? | ? so với S1P | 1 |
| Trần | B3b-EN* | 0,475 | 0,372 | 0,387 | +0,388 | 1 |

---

## 6. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| GPU bị người khác chiếm ban đêm | `run_ov_pseudo_night.sh` có vòng chờ GPU trống; resume từ checkpoint 2000 iter gần nhất |
| Ổ `/` đầy làm job hỏng giữa chừng | H4.4 làm sớm (ngày 29/11); mọi output ghi vào CIFS |
| Vòng 2 không cải thiện | đã có cổng ghi trước; S1P vẫn là kết quả chính, đủ cho luận văn |
| SigLIP không giúp tập đóng | tab 54 món giữ nguyên B3b-EN; vẫn có câu chuyện phân rã lỗi |
| Hội đồng hỏi tính công bằng của "+ SigLIP" | luôn báo cả hàng detector đơn; ghi chi phí VRAM / thời gian; SigLIP không thấy box hay ảnh ViFood |
| Hết thời gian | thứ tự cắt: H7 → H6 → H3 → H2b. Không cắt H1, H2a, H4, H5 |

## 7. Chưa kiểm

- Chưa đọc kỹ `make_pseudo_boxes.py` để chắc nó xử lý đúng preds của mô hình đã biết tên novel (H3.2).
- Chưa biết chính xác checkpoint B3b-EN nào được dùng cho `vifood54_en_test_b3b/preds.pkl`; cần lấy cùng checkpoint
  đó khi sinh preds val (H2a.1).
- Lịch ở mục 4 giả định ngày bảo vệ khoảng 8–10/12; cần chỉnh lại theo ngày thật.
