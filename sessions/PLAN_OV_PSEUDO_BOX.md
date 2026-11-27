# Kế hoạch cơ bản: pseudo-box cho 8 lớp novel (OV-S1P-EN)

Lập 26/11/2026. Chạy trên server 191. Khoảng **3 ngày, ~5 giờ GPU**. Checkpoint OV-S1-EN và OV-W-EN đã có ở `share/` (26/11).
Mô hình gốc: **OV-S1-EN** (bản tiếng Việt cũ đã bỏ). Mốc: AP_novel 0,090 / AP_base 0,372 (`EVAL_OV_EN.md`).
Trần có box người vẽ: B3b-EN* AP_novel 0,475.

## 1. Vì sao pseudo-box giúp (số đếm trên `annotations_en/train_od.jsonl`)

| Lớp novel | Ảnh train | Box | Box / ảnh |
|---|---|---|---|
| pyramid rice dumpling | 73 | 153 | 2,1 |
| pia pastry | 60 | 343 | 5,7 |
| cao lau noodles | 109 | 202 | 1,9 |
| broken rice | 77 | 102 | 1,3 |
| fermented pork | 52 | 257 | 4,9 |
| crab soup | 57 | 147 | 2,6 |
| sea snails | 85 | 196 | 2,3 |
| fried dough sticks | 77 | 83 | 1,1 |
| **Tổng** | **588 ảnh (19% train)** | **1483** | |

- `make_ov_split.py` bỏ box novel nhưng **giữ ảnh**. Vì vậy trong OV-S1, 1483 món novel nằm trong ảnh train mà không có
  box, tức là bị học như **nền**: detector bị dạy "chỗ này không phải món nào". Tên novel cũng không bao giờ là cặp dương.
- Pseudo-box sửa cả hai: món novel thành cặp dương với đúng tên của nó.
- Chỉ 2 / 588 ảnh có hơn 1 lớp novel, và 271 ảnh chỉ có món novel. Nhãn mức ảnh (ảnh có món gì) là đủ để biết tên;
  việc khó là **chọn đúng box**.

## 2. Bốn điểm cải thiện so với code hiện có

Code đã có: `weak/build_weak_set.py`, `weak/make_pseudo_boxes.py`, config `..._ov_s1p_od_en.py`, `run_ov_en.sh pseudo`.

| # | Cải thiện | Vì sao | Sửa ở đâu |
|---|---|---|---|
| C1 | **SigLIP xác nhận box**: mỗi cụm ứng viên tính `p_siglip(nhãn ảnh \| crop)` trên 54 tên; điểm chọn = điểm detector × `p_siglip`; loại cụm mà nhãn ảnh không nằm trong top-3 của SigLIP | hiện chọn cụm có điểm "không phân lớp" cao nhất, nên dễ lấy nhầm đĩa khác chưa được vẽ box, hoặc một phần của món | `select_pseudo()`, thêm cờ `--siglip` |
| C2 | **Nhiều miếng cùng món**: thêm cụm khi SigLIP top-1 đúng nhãn ảnh và điểm detector ≥ `abs_thr` (tối đa 8) | bánh pía 5,7 box/ảnh, nem chua 4,9: chỉ lấy 1 box thì các miếng còn lại vẫn bị học là nền | cùng chỗ |
| C3 | **Ảnh novel không chọn được pseudo-box → bỏ khỏi train** | hiện vẫn giữ nguyên (đoạn gộp ở `make_pseudo_boxes.py` ~dòng 300), nên món novel trong ảnh đó vẫn là nền | đoạn gộp dòng train, cờ `--drop-unlabeled` |
| C4 | **Lúc suy luận: OV-S1P + SigLIP chấm lại tên** | detector học tên novel từ pseudo-box; SigLIP sửa thêm phần còn nhầm | `ov_siglip_rescore.py` (đã có) |

C1–C3 làm sạch dữ liệu train; C4 không train. Đều cơ bản, không đổi kiến trúc, không đổi lịch train.

Tham số SigLIP **chốt trước khi xem bất kỳ số nào**: văn bản = tên EN + `visual.definition` (như lần đo trước), đệm
crop 10%, top-3 để giữ, top-1 để thêm miếng.

## 3. Quy tắc giữ đúng giao thức OV

- Box novel thật (`weak_novel_oracle.jsonl`) **chỉ để đo** chất lượng pseudo-box, không bao giờ vào train.
- Val chọn checkpoint chỉ gồm lớp base. Test chạy một lần cho mỗi mô hình.
- Chọn giữa bản pseudo gốc và bản C1–C3 bằng quy tắc định trước (Bước 2). Nếu precision < 0,7 thì được sửa ngưỡng
  **một lần** (theo runbook) và phải ghi rõ trong luận văn rằng đã nhìn số đo trên box thật của train.
- Trong luận văn gọi đây là **OV giám sát yếu**: dùng nhãn mức ảnh của train, không dùng box novel.

## 4. Các bước (cập nhật 26/11 16:30: đã có checkpoint, không cần train lại OV-S1-EN)

### Hiện trạng đã kiểm tra trên 191

| Mục | Kết quả |
|---|---|
| `share/ov_s1_best_iter14000.pth` | SHA256 khớp; detector thuần (908 key, không LLM/LoRA); train trên `annotations_ov_en/train_od_rfs.jsonl`, 16k iter, best ở iter 14000 |
| `share/ov_w_last_det.pth` | SHA256 khớp; detector thuần, iter 8000 (đã bỏ LLM bằng `strip_lmm.py`) |
| Cài đặt LR của OV-S1-EN | batch 2, 1 GPU, `auto_scale_lr` bật → LR thật 5e-5 × 0,125. **OV-S1P-EN giữ nguyên** (không áp bản sửa LR) để chỉ khác dữ liệu |
| `annotations_ov_en/` | **chưa có**, phải sinh |
| Môi trường | conda base, chạy từ `llmdet_vietnamese_food/` (mmdet 3.3.0, torch 2.10, CUDA ok) |
| GPU | RTX 3090 24 GB, người khác đang dùng ~7 GB → còn ~17 GB |
| Ổ | `/` còn 20 GB; `work_dirs` nằm trên ổ mạng (còn 1,1 TB) |
| tmux | chưa có phiên `training`, tạo mới; luôn gọi `-t =training` |

### Bước 0 — Đặt checkpoint, sinh split EN, kiểm tra lại điểm (~30 phút, ~10 phút GPU)

```bash
cd /mnt/atin_t2/tuan/SoPSoP
python scripts/vifood54/make_ov_split.py --en            # -> grounding_data/vifood54/annotations_ov_en/
python scripts/vifood54/weak/test_weak.py                 # phải ra 9 dòng ok

W=llmdet_vietnamese_food/work_dirs
mkdir -p $W/vifood54_ov_s1_od_en $W/vifood54_ov_s2_lmm_en
cp share/ov_s1_best_iter14000.pth $W/vifood54_ov_s1_od_en/best_coco_bbox_mAP_iter_14000.pth   # tên khớp hàm best()
cp share/ov_w_last_det.pth        $W/vifood54_ov_s2_lmm_en/last_det.pth
```

Kiểm tra lại điểm (không gọi `run_ov_en.sh w`, vì thiếu `iter_8000.pth` nó sẽ train lại):

```bash
cd llmdet_vietnamese_food
CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
python mmdet_test.py $CFG work_dirs/vifood54_ov_s1_od_en/best_coco_bbox_mAP_iter_14000.pth \
  --work-dir work_dirs/vifood54_ov_en_test_s1 --out work_dirs/vifood54_ov_en_test_s1/preds.pkl
python mmdet_test.py $CFG work_dirs/vifood54_ov_s2_lmm_en/last_det.pth \
  --work-dir work_dirs/vifood54_ov_en_test_w --out work_dirs/vifood54_ov_en_test_w/preds.pkl
cd .. && BOOT=0 bash scripts/vifood54/run_ov_en.sh eval   # gộp lại EVAL_OV_EN.md
```

**Đạt khi**: OV-S1-EN ra 0,090 / 0,372 và OV-W-EN ra 0,089 / 0,378 (lệch ≤ 0,005).
Nếu lệch nhiều hơn: so `annotations_ov_en/` vừa sinh với bản trên máy Trường (`md5sum`), vì split sinh lại có thể khác.
Kiểm tra thêm: trong config đã lưu của checkpoint có cả `annotations_ov/class_drop.json` (bản VI) lẫn
`annotations_ov_en/class_drop.json`; xác nhận bản EN là bản pipeline train thực sự dùng
(`python -c` in `cfg.train_dataloader.dataset.pipeline[-2]`).

### Bước 1 — SigLIP chấm lại tên trên checkpoint có sẵn (C4 trước, ~1 giờ, ~20 phút GPU)

Làm trước pseudo-box vì không cần train và cho ngay một hàng mới, dùng được cho demo.

1. Sửa `ov_siglip_rescore.py`: thêm argparse `--gt --pred --ov --out --text {name,name_def} --mode {v1,v2,v3} --cache`.
   GT = `annotations_en/instances_test.json`, ov = `annotations_ov_en/ov_classes.json`.
   Cache xác suất SigLIP theo (ảnh, box) ra `.npy` để đổi biến thể không phải chạy lại GPU.
2. Chọn biến thể V1/V2/V3 và số box/ảnh trên **val** (chỉ lớp base, `annotations_ov_en/instances_val_base.json`),
   cần preds val của OV-S1-EN (`mmdet_test.py` với `--cfg-options` trỏ `test_dataloader`/`test_evaluator` sang file val).
   Chốt một biến thể; trên test ghi cả ba làm ablation.
3. Chạy trên test cho OV-S1-EN và OV-W-EN, mỗi mô hình 2 kiểu văn bản (chỉ tên / tên + mô tả).
   Ra `grounding_data/vifood54/EVAL_OV_SIGLIP_EN.md`.

**Kỳ vọng**: trên bản VI cũ AP_novel 0,082 → 0,386. Trên EN, nếu ≥ 0,25 thì demo tab "Món chưa từng học"
dùng ngay OV-S1-EN + SigLIP, bất kể pseudo-box ra sao.

### Bước 2 — Pseudo-box bản gốc (~20 phút, ~10 phút GPU)

```bash
SMOKE=1 bash scripts/vifood54/run_ov_en.sh pseudo
mv grounding_data/vifood54/PSEUDO_REPORT.md grounding_data/vifood54/PSEUDO_REPORT_goc.md
```

Chạy: dựng tập 588 ảnh novel → OV-S1-EN dự đoán trên đó (preds lưu ở `vifood54_ov_weak_preds_novel/`, lần sau dùng lại)
→ `make_pseudo_boxes.py` → train thử 40 iter để chắc config đọc được dữ liệu pseudo.
Đọc trong báo cáo: precision, recall, IoU trung bình theo lớp, số ảnh novel không có pseudo-box.

### Bước 3 — Code C1–C3, so chất lượng (~0,5 ngày code, ~15 phút GPU)

1. `make_pseudo_boxes.py`: thêm `--siglip` (C1 + C2) và `--drop-unlabeled` (C3).
   Crop từ ảnh gốc theo box cụm, đệm 10%; xác suất SigLIP cache ở `annotations_ov_en/weak/siglip_probs.npy`.
2. `test_weak.py`: thêm ca kiểm thử bằng dữ liệu giả (không cần GPU).
3. `run_ov_en.sh`: thêm biến `PSEUDO_ARGS` truyền cho `make_pseudo_boxes.py`. Lý do: chế độ `pseudo` luôn sinh lại
   `train_od_rfs_pseudo.jsonl`, nên thiếu biến này thì lần train thật sẽ quay về bản gốc.
4. Sinh bản mới:

```bash
cd llmdet_vietnamese_food
python ../scripts/vifood54/weak/make_pseudo_boxes.py --src novel \
  ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel.jsonl \
  ../grounding_data/vifood54/annotations_ov_en/weak/instances_weak_novel.json \
  work_dirs/vifood54_ov_weak_preds_novel/preds.pkl \
  --oracle ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel_oracle.jsonl \
  --siglip --drop-unlabeled --report ../grounding_data/vifood54/PSEUDO_REPORT_siglip.md
```

Chọn bản để train theo bảng quy tắc ở dưới (đã chốt trước). Ghi lựa chọn và lý do vào `PSEUDO_REPORT_siglip.md`
**trước** khi train.

| So bản SigLIP với bản gốc | Train bản |
|---|---|
| precision cao hơn và recall không giảm quá 10 điểm | SigLIP |
| precision ngang (±0,03) | bản có recall cao hơn |
| còn lại | gốc |

### Bước 4 — Train OV-S1P-EN (1 đêm, ~3–3,5 giờ)

Trước khi chạy: `nvidia-smi` còn ≥ 12 GB trống; `ls ...vifood54_ov_s1p_od_en_smoke` đã xóa hoặc bỏ qua.

```bash
cd /mnt/atin_t2/tuan/SoPSoP
tmux new -d -s training -n s1p
tmux send-keys -t =training:s1p 'PSEUDO_ARGS="--siglip --drop-unlabeled" BOOT=300 bash scripts/vifood54/run_ov_en.sh pseudo 2>&1 | tee llmdet_vietnamese_food/work_dirs/vifood54_ov_s1p_en.log' Enter
```

(Bỏ `PSEUDO_ARGS` nếu Bước 3 chọn bản gốc.) Theo dõi: `grep "Scaling the original LR" log` phải ra 0,125
giống OV-S1-EN; `loss` giảm, val `bbox_mAP` (chỉ base) không thấp hơn S1 quá 0,01 ở cùng iter.
Nếu GPU bị chiếm giữa chừng: chạy lại với `--resume` từ checkpoint 2000 iter gần nhất.

### Bước 5 — Đánh giá (~40 phút GPU)

1. `run_ov_en.sh` tự test OV-S1P-EN và cập nhật `EVAL_OV_EN.md` (bootstrap ghép cặp 300 mẫu so với OV-S1-EN).
2. SigLIP chấm lại trên preds OV-S1P-EN (cùng biến thể đã chốt ở Bước 1).
3. `python scripts/vifood54/ov_decompose_novel.py <gt> <preds> <ov_classes.json>` cho S1, S1P, S1+SigLIP,
   S1P+SigLIP: tỉ lệ khoanh trúng / gọi đúng tên.

Bảng cuối:

| Nhóm | Mô hình | AP_novel | AP_base |
|---|---|---|---|
| OV chuẩn | B0-EN (zero-shot) | 0,031 | 0,093 |
| | OV-S1-EN | 0,090 | 0,372 |
| | OV-W-EN (+ loss LLM) | 0,089 | 0,378 |
| | OV-S1-EN + SigLIP (chỉ tên / tên + mô tả) | Bước 1 | Bước 1 |
| | OV-W-EN + SigLIP | Bước 1 | Bước 1 |
| OV giám sát yếu | **OV-S1P-EN** | Bước 5 | Bước 5 |
| | **OV-S1P-EN + SigLIP** | Bước 5 | Bước 5 |
| Trần | B3b-EN* (box người vẽ cả 54 lớp) | 0,475 | 0,372 |

Đọc kết quả (chỉ tính Δ có CI 95% không chứa 0):

| Δ AP_novel OV-S1P-EN so với OV-S1-EN | Kết luận |
|---|---|
| ≥ +0,10 | rõ; demo dùng OV-S1P-EN (+ SigLIP nếu cao hơn) |
| +0,03 … +0,10 | yếu; xem bảng theo lớp, demo chọn hàng cao nhất |
| CI chứa 0 | kết quả âm; demo dùng OV-S1-EN + SigLIP; luận văn ghi kèm chất lượng pseudo-box |

Kèm điều kiện: AP_base không giảm quá 0,01.

### Bước 6 — Tùy chọn: vòng 2 (1 đêm)

Dùng OV-S1P-EN sinh lại pseudo-box (cùng C1–C3), train lại 16k iter. Chỉ làm nếu Bước 5 dương và precision
vòng 2 cao hơn vòng 1.

## 5. Lịch

| Ngày | Việc | GPU |
|---|---|---|
| 26/11 (tối) | Bước 0, Bước 1 | ~30 phút |
| 27/11 | Bước 2, Bước 3 | ~30 phút |
| 27 → 28/11 (đêm) | Bước 4 | ~3,5 giờ |
| 28/11 | Bước 5, cập nhật `EVAL_OV_EN.md`, tab demo | ~40 phút |
| 29/11 (tùy chọn) | Bước 6 | ~3,5 giờ |

## 6. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| OV-S1-EN điểm novel thấp nên box ứng viên kém | box chọn theo điểm "không phân lớp", detector đã khoanh trúng 100% món novel trên test (đo trên bản cũ) |
| Pseudo-box lệch (lấy nửa đĩa, lấy cả mâm) | báo cáo có IoU trung bình; C1 dùng SigLIP trên crop nên crop cả mâm thường bị loại |
| Bỏ ảnh ở C3 làm mất nhiều ảnh base | báo cáo số ảnh bị bỏ; nếu > 10% train thì chỉ bỏ ảnh 1 nhãn chỉ có món novel |
| GPU bị chiếm giữa đêm | checkpoint mỗi 2000 iter, chạy lại với `--resume` |
| Pseudo-box không giúp | vẫn còn OV-S1-EN + SigLIP cho demo; kết quả âm ghi kèm số đo chất lượng pseudo-box |
