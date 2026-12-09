# Kế hoạch xử lý 9 góp ý của giảng viên hướng dẫn (08/12/2026)

Nguyên tắc chung cho cả đợt: **không thêm thí nghiệm mới ngoài 9 mục**; mọi lựa chọn còn lại phải làm trên **val**; mỗi
mô hình chỉ chấm test **một lần** với checkpoint đã chốt; mọi bảng ghi rõ nhóm giám sát và mức learning rate.

Ký hiệu: [GPU] cần GPU · [CPU] chỉ CPU · [VIẾT] sửa báo cáo · [SERVER] cần lấy từ máy server 191.

---

## Mục 1 — Rà soát giao thức dùng tập test  [VIẾT, CPU]

**Ý giảng viên:** hội đồng cần thấy quyết định nào được chọn nhờ val, quyết định nào đã nhìn test. Quyết định nhìn test
không sai nếu được khai báo, nhưng con số đi kèm phải được đọc là "lạc quan".

**Bảng quyết định (bản nháp, cột "Cần xác minh" phải đối chiếu log/sessions trước khi đưa vào báo cáo):**

| # | Quyết định | Dữ liệu dùng để quyết | Đánh giá | Xử lý |
|---|---|---|---|---|
| D1 | Chọn checkpoint B1, B3b, B1-EN, B3b-EN, B1-EN-lr, B3b-EN-lr | mAP val | ✓ val | giữ |
| D2 | Chọn checkpoint B5ft, B5b, B5b-fl-lr | L2 R@1 val | ✓ val | giữ; ghi khác tiêu chí với đối chứng |
| D3 | Chọn checkpoint OV-S1/S1P (mọi bản) | mAP val chỉ 46 lớp base | ✓ val | giữ |
| D4 | Thêm nhãn âm (B0 → B1) | chẩn đoán + val (B1 val 0,347) | ✓ val (test chỉ báo cáo) | giữ |
| D5 | Dừng B3, dùng B3b (fine-tune sau OD) | mAP val tốt nhất: B3 0,250 < B1-v2 0,348 < B3b 0,364 (`sessions/2026-10-31_phase3_b3.md` mục 5, 7) | ✓ val (đã xác minh 09/12) | giữ; số test 0,220 / 0,323 chỉ báo cáo |
| D6 | Chuyển prompt sang tiếng Anh | lý do định trước: BERT cắt 46/54 tên Việt thành mảnh subword (`sessions/2026-11-09_english_pipeline.md`); kiểm lại bằng mAP val tốt nhất B1-EN 0,406 > B1-v2 0,348 (cùng ảnh, cùng box, cùng id lớp) | ✓ định trước + val (đã xác minh 09/12) | giữ; `EVAL_B1_EN_VS_VI.md` (test) chỉ báo cáo |
| D7 | Chọn mô hình triển khai app (B3b-EN) | CI trên **test** | ✗ test | chọn lại theo val (mục 6) |
| D8 | Chọn biến thể prompt VLM (full54 / vlm / vlm+map…) | 199 ảnh **test** | ✗ test | khai báo "khảo sát trên test"; hoặc chạy lại lựa chọn trên ~100 ảnh val nếu còn quota Gemini |
| D9 | SigLIP: biến thể v3 | AP_base val | ✓ val | giữ |
| D10 | SigLIP: văn bản name_def | lúc đầu: phép đo crop **test**; kiểm lại val vẫn chọn name_def | ⚠ test rồi xác nhận val | khai báo đúng trình tự; luôn báo cả hàng `name` |
| D11 | Chọn bản pseudo-box (lọc SigLIP hay gốc) | P/R đo bằng box novel thật của **train** | ⚠ nhãn bị cấm (không phải test) | mục 4: OV-S1P-gốc-EN-lr |
| D12 | Ngưỡng pseudo-box (abs_thr, rel_thr, top-k…) | đặt trước, không dò | ✓ | giữ |
| D13 | Danh sách 8 lớp novel | make_ov_split (seed cố định) trước khi có kết quả | ✓ | giữ |
| D14 | Quy tắc quyết định (AP_novel ≥ 0,20, CI không chứa 0) | ghi trước trong PLAN_OV_PSEUDO_BOX.md | ✓ | giữ |
| D15 | "Mô hình tốt nhất" = B1-EN-lr | so nhiều mô hình trên test | ⚠ | dẫn thêm số val (B1-EN-lr 0,545 > B3b-EN-lr 0,463) |
| D16 | Ngưỡng điểm 0,3 trong app / phân tích nhầm lẫn | đặt tay | trung tính | khai báo |
| D17 | Bỏ cụm hương vị khỏi caption | R@1 test ±0,01 | ⚠ test, kết quả trung tính | khai báo |

**Đầu ra báo cáo:** mục mới "5.1b Giao thức sử dụng tập test" gồm bảng trên + 3 câu quy tắc; mỗi bảng kết quả thêm cột
"chọn theo" (val / test / định trước).

---

## Mục 2 — Phân biệt từ vựng mở, giám sát yếu, giám sát đầy đủ  [VIẾT]

**Định nghĩa dùng thống nhất trong toàn báo cáo** (lớp novel = 8 lớp bị giấu):

| Nhóm | Thông tin về lớp novel khi train | Mô hình |
|---|---|---|
| Zero-shot hoàn toàn | không học ViFood | B0 (MM-GDINO), B0-LLMDet |
| **Từ vựng mở (OV chuẩn)** | không box, không nhãn; ảnh có món novel vẫn nằm trong train nhưng vùng món là nền | OV-S1-EN(-lr), OV-S1-EN + SigLIP |
| **Giám sát yếu (nhãn mức ảnh)** | biết ảnh có món nào (nhãn ảnh hoặc tên món trong caption), không có box | OV-W-EN (tên qua caption LLM — sửa 09/12, trước xếp nhầm vào OV chuẩn), OV-S1P-EN (2 seed), OV-S1P-gốc-EN, OV-S1P-EN-lr, OV-S1P-gốc-EN-lr, OV-S1P + SigLIP |
| **Giám sát đầy đủ (trần)** | có box người vẽ | B3b-EN\*, B1-EN-lr\* |

**Việc sửa:** tách bảng 5.6 thành 3 khối theo nhóm; bỏ mọi câu gợi ý pseudo-box là zero-shot ("món chưa từng học",
"chưa từng thấy" khi nói về S1P); đổi tên tab demo "Món chưa từng học" → "Món chỉ có nhãn ảnh (giám sát yếu)" nếu dùng
OV-S1P; câu "94% trần" luôn kèm "giám sát yếu". Ghi chú: OV-S1 giữ ảnh có món novel (chỉ bỏ box) nên novel là
"nền chưa gán nhãn" — giống giao thức OV-COCO/LVIS, phải nói rõ.

---

## Mục 3 — B1-EN-lr đủ 16.000 vòng  [GPU ~4,5 h trên 3090 / ~3 h A100]

**Vì sao cần:** OV-S1P-EN-lr train đủ 16k (qua 2 lần giảm lr), trần B1-EN-lr dừng ở 10k nên tỉ lệ "94%" là so với trần
chưa train xong.

**Cách làm:**
1. Kiểm tra `work_dirs/vifood54_b1_od_en_lr/iter_10000.pth` có khóa `optimizer` và `param_schedulers` không
   (`python -c "import torch;c=torch.load(P,'cpu',weights_only=False);print(c.keys())"`).
   - Có → chạy tiếp `--resume` từ iter 10000 tới 16000 (~2 h). Ghi rõ "train tiếp từ checkpoint".
   - Không → train lại từ đầu 16k, cùng seed và config (~4,5 h). Cách này sạch hơn, nên ưu tiên nếu có thời gian.
2. Chọn checkpoint theo mAP val (như mọi B1).
3. Chấm: test 54 lớp, grounding, OV (AP_base/AP_novel làm trần B1-EN-lr\*), CI so với B1-EN và với OV-S1P-EN-lr,
   OV-S1P-gốc-EN-lr.
4. Cập nhật mọi chỗ dùng 0,520 / 0,593 / "94%".

---

## Mục 4 — OV-S1P-gốc-EN-lr  [GPU ~4,5 h]

**Vì sao cần:** ở lr cũ, bản gốc (không dùng box novel thật cho lựa chọn nào) ngang bản lọc. Kết quả chính ở lr đúng
(0,556) lại là bản lọc → cần bản gốc ở lr đúng để có con số giám sát yếu sạch.

**Cách làm:** dữ liệu = `annotations_ov_en/pseudo_goc/` (1.453 box, P 0,619, R 0,606), config OV-S1P với
`auto_scale_lr.enable=False`, 16.000 vòng, MM-GDINO, chọn checkpoint theo val 46 lớp base. Kiểm tra trước khi train:
số box trong `train_od_rfs_pseudo.jsonl` dùng để train = 1.453 (tránh nhầm sang bản lọc 976).
Chấm: AP_base/AP_novel, CI so với OV-S1-EN-lr, OV-S1P-EN-lr, trần B1-EN-lr16k\*.

**Dự đoán:** AP_novel 0,52–0,57 (bản gốc ngang bản lọc như ở lr cũ), AP_base thấp hơn bản lọc ~0,01.

---

## Mục 5 — SigLIP trên checkpoint OV lr đúng  [GPU ~0,5 h/mô hình]

**Mô hình:** OV-S1-EN-lr (→ nhóm OV chuẩn), OV-S1P-EN-lr và OV-S1P-gốc-EN-lr (→ nhóm giám sát yếu).
**Giao thức:** **giữ nguyên** biến thể v3 và văn bản name_def đã chốt (không chọn lại trên test); báo thêm hàng `name`.
Chấm AP_novel/AP_base + CI ghép cặp (so với chính checkpoint đó không SigLIP). Đo độ trễ thêm (ms/ảnh, VRAM).

---

## Mục 6 — End-to-end với checkpoint tốt nhất, cập nhật demo, kiểm thử Gemini thật  [GPU nhẹ + API]

1. **Chọn checkpoint theo val** (sửa D7): ứng viên B1-EN-lr16k, B3b-EN-lr; tiêu chí ghi trước: mAP val cho prompt theo
   tên (bước 1 trả về tên món). Dự kiến B1-EN-lr16k.
2. Chạy lại mục 5.7 bằng kết quả Gemini đã lưu (`grounding_data/vifood54/vlm_prompt_test.jsonl`, 199 ảnh có kết quả):
   full54 / vlm / oracle, CI ghép cặp; giữ nguyên biến thể prompt đã dùng (không chọn lại).
3. Cập nhật `app_vifood54.py`: checkpoint mặc định, nhãn tab (mục 2), câu minh họa dinh dưỡng (mục 9).
4. **Kiểm thử Gemini thật:** 20–30 ảnh (gồm ảnh test và ảnh tự chụp), ghi log: thời gian Gemini, món VLM nêu, kết quả
   detector, lỗi 503/504 và cơ chế dự phòng. Lưu ảnh chụp màn hình làm phụ lục.

---

## Mục 7 — Phương pháp bootstrap  [CPU + GPU nhẹ]

**Phát hiện khi rà code:**
- `analyze_eval.py` (tập đóng): bảng ghi **Δ điểm** (tính trên toàn tập test) + CI percentile → đúng.
- `eval_ov.py` (OV, SigLIP): bảng ghi **trung bình Δ trên các mẫu bootstrap** (`dn.mean()`) thay cho Δ điểm → đây là
  chỗ giảng viên nhắc (vd seed 2: Δ điểm −0,003 nhưng bảng ghi −0,005). Bootstrap mỗi mẫu lặp ảnh nên AP trên mẫu
  lệch lên; trung bình bootstrap không phải ước lượng của Δ.
- OV dùng 300 mẫu, tập đóng 1.000 mẫu.
- `eval_grounding.py` không có bootstrap → grounding chưa có CI.

**Sửa:**
1. `eval_ov.py`: cột Δ = Δ điểm trên toàn test; CI = percentile 2,5–97,5 của Δ bootstrap; thêm cột "trung bình
   bootstrap" (tham khảo) hoặc bỏ; song song hóa như analyze_eval và nâng lên 1.000 mẫu.
2. `eval_grounding.py`: lưu kết quả từng cụm (ảnh, lớp, kiểu prompt, đúng/sai); bootstrap theo **ảnh** (giữ cụm của cùng
   ảnh đi cùng nhau) → CI cho R@1 và Δ R@1 ghép cặp. Cần chạy lại suy luận grounding một lần cho các mô hình trong bảng.
3. Chạy lại toàn bộ bảng CI OV/SigLIP bằng code mới (CPU), cập nhật báo cáo; thêm đoạn phương pháp: Δ điểm, CI
   percentile, số mẫu, seed, vì sao không so chồng CI riêng.

---

## Mục 8 — Hoàn thiện báo cáo  [VIẾT]

- **Lời cảm ơn có nội dung "gameplay / sản phẩm game":** đoạn này **không có** trong bản nháp v2.4 của Claude (bản v2.x
  không có lời cảm ơn và bảng phân công) → nằm ở bản theo mẫu của trường mà nhóm nộp. Cần file đó để sửa và để ghép.
- Tóm tắt: viết lại theo 3 nhóm giám sát (mục 2), dùng số sau mục 3–5.
- Bảng phân chia công việc: cần danh sách thành viên + đầu việc thực tế.
- Công thức: đánh số, định nghĩa ký hiệu, kiểm tra hiển thị (một số công thức từng bị pandoc in thô do lệnh TeX
  không hỗ trợ: \mathbb{1}, \mspace, \widehat…; viết lại bằng ký hiệu được hỗ trợ hoặc chèn bằng Equation của Word).
- Bảng biểu: đánh số "Bảng x.y", tiêu đề, nguồn file, thống nhất dấu thập phân.
- Tài liệu tham khảo: danh mục hiện "soạn từ trí nhớ, chưa đối chiếu" → kiểm từng mục (tác giả, năm, nơi công bố),
  bổ sung Qwen3-VL, Gemma, Gemini, VinaFood21, SigLIP, MM-Grounding-DINO, LLMDet; thống nhất một chuẩn trích dẫn.

---

## Mục 9 — Dinh dưỡng và dị ứng chỉ ở mức minh họa  [VIẾT + sửa app]

Rà mọi câu nói về năng lượng/khẩu phần/dị ứng trong báo cáo và giao diện: bỏ "chính xác", "đánh giá", "tin cậy";
thêm câu cố định "Số liệu dinh dưỡng và cảnh báo dị ứng mang tính minh họa, chưa được kiểm chứng với khối lượng thực
tế, không thay thế tư vấn chuyên môn" ở Tóm tắt, 4.5, 5.9, Chương 6 và trên giao diện app. Không đưa bất kỳ con số sai
số nào vì chưa có dữ liệu đo.

---

## Lịch đề xuất

| Bước | Việc | Ai / đâu | Thời gian |
|---|---|---|---|
| 0 | Thành viên push code chưa push + gửi dữ liệu/checkpoint (danh sách bên dưới) | server 191 | nửa ngày |
| 1 | Sửa `eval_ov.py`, `eval_grounding.py` (mục 7) | Claude viết, chạy CPU | 1 ngày |
| 2 | Đêm 1: B1-EN-lr 16k (mục 3) | GPU | ~4,5 h |
| 3 | Đêm 2: OV-S1P-gốc-EN-lr (mục 4) | GPU | ~4,5 h |
| 4 | SigLIP ×3 + grounding dump + e2e (mục 5, 6, 7) | GPU nhẹ | ~3 h |
| 5 | Chạy lại toàn bộ CI | CPU | vài giờ |
| 6 | Viết mục 1, 2, 8, 9; cập nhật số | nhóm + Claude | 1–2 ngày |

Tổng GPU ~12 h (2 đêm trên 3090, hoặc ~8 h A100 ≈ 45 compute unit Colab).

---

## Danh sách dữ liệu / checkpoint cần lấy từ server 191

Đường dẫn tương đối từ gốc repo trên server. **(có)** = máy cá nhân đã có, không cần lấy.

### A. Code (push lên GitHub, nhánh `vifood54-en-pipeline`)
- `scripts/vifood54/run_ov_lr.sh`, `queue_3011b.sh`, `queue_0112.sh`, `queue_0112b.sh`, `eval_b1_lr.sh`,
  `boot_siglip_ci.sh`, `gpu_polite.py`, `run_ov_s1p_seed.sh`
- `llmdet_vietnamese_food/mmdet_train.py` (bản có `AUTO_RESUME`), `app_vifood54.py` bản mới nhất
- `sessions/PLAN_CUOI_2026-11-28.md`, `sessions/PLAN_GAP_2026-11-30.md`, báo cáo `2026-11-30_bao_cao_train_moi.md`
- Mọi file `grounding_data/vifood54/EVAL_*.md`, `ov_night/*.md`

### B. Dữ liệu chung (cần nếu chạy GPU ngoài server, ví dụ Colab)
- `grounding_data/vifood54/images/` (toàn bộ ảnh; nén zip)
- `grounding_data/vifood54/annotations_en/` đầy đủ: `train_od_rfs.jsonl`, `train_vg_cap_rfs.jsonl`, `val_vg_cap.jsonl`,
  `test_vg_cap.jsonl` (+ các file instances/label_map **(có)**)
- `grounding_data/vifood54/annotations_ov_en/` đầy đủ, gồm `train_od_rfs.jsonl`, `instances_val_base.json`,
  `weak/`, **`pseudo_goc/`** (bản sao dữ liệu pseudo-box gốc — bắt buộc cho mục 4)
- `huggingface/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth`
- `huggingface/bert-base-uncased/`
- Thư mục trọng số SigLIP so400m mà `siglip_util.py` dùng (đường dẫn trong file đó)
- Wheel/môi trường: phiên bản torch, mmcv 2.2.0 (wheel đã build nếu có)

### C. Theo từng mục
| Mục | Cần lấy |
|---|---|
| 3 | `work_dirs/vifood54_b1_od_en_lr/iter_10000.pth` (bản đầy đủ, có optimizer) + log + `vis_data/config.py`; nếu train lại từ đầu thì chỉ cần config |
| 4 | `annotations_ov_en/pseudo_goc/*`, `PSEUDO_REPORT_goc.md`; config đã dùng cho `vifood54_ov_s1p_od_en_lr` (để sao y, chỉ đổi dữ liệu) |
| 5 | `preds.pkl` test của OV-S1-EN-lr, OV-S1P-EN-lr (thư mục test do `run_ov_lr.sh` tạo); cache `siglip_*_top40.npy` nếu có; checkpoint best của hai mô hình (nếu cần chạy lại suy luận) |
| 6 | checkpoint best (đã bỏ optimizer) của B1-EN-lr16k (sau mục 3) và B3b-EN-lr; `vlm_prompt_test.jsonl` **(có)**; khóa API Gemini (người dùng tự nhập, không gửi qua chat) |
| 7 | `preds.pkl` test của: B1-EN **(có)**, B3b-EN **(có)**, B1-L-EN, B3b-EN-lr (best + cuối), B5b-fl-lr (best + cuối), B1-EN-lr; OV: OV-S1-EN **(có)**, OV-W-EN **(có)**, OV-S1P-EN, OV-S1P-EN seed 2, OV-S1P-gốc-EN, OV-S1-EN-lr, OV-S1P-EN-lr; file dets JSON của các hàng SigLIP. Checkpoint detector (đã bỏ LLM) của B1-EN, B3b-EN, B5b, B3b-EN-lr, B5b-fl-lr, B1-EN-lr để chạy lại grounding |
| 8 | **File báo cáo theo mẫu của trường** (bản có lời cảm ơn, bảng phân công) |
