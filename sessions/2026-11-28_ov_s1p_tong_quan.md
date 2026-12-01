# Tổng quan cập nhật OV-S1P-EN: pseudo-box cho món chưa học + SigLIP gọi lại tên

Cập nhật 28/11/2026. Kết quả từ lần chạy đêm 26 → 27/11 trên server 191 (RTX 3090). Commit `4380d2c`.
Kế hoạch gốc: `sessions/PLAN_OV_PSEUDO_BOX.md`. Bảng kết quả gốc: `grounding_data/vifood54/ov_night/KET_QUA_OV.md`.

## 1. Tóm tắt nhanh

- **Bài toán**: ViFood-54 chia 46 lớp base và 8 lớp novel. Khi train, mô hình không thấy box nào của 8 lớp novel. Lúc test,
  prompt luôn chứa đủ 54 tên tiếng Anh, nên một món novel phải thắng cả 46 tên base.
  Tập test có 175 box novel.
- **Vấn đề của OV-S1-EN** (chỉ học box base): AP_novel chỉ đạt 0,090. Phân rã lỗi cho thấy detector **khoanh được
  100%** món novel, nhưng chỉ gọi đúng tên ở 5% số box. Lỗi nằm ở bước gọi tên, không nằm ở bước tìm vùng.
- **Hai cải tiến mới**:
  1. **OV-S1P-EN**: dùng nhãn mức ảnh ("ảnh này có món X", không cần box) để sinh pseudo-box cho lớp novel, rồi train lại
     như OV-S1-EN. SigLIP được dùng để lọc pseudo-box (C1–C3).
  2. **SigLIP gọi lại tên lúc suy luận**: không cần train. Điểm cuối trộn hình học giữa điểm của detector và xác suất
     SigLIP, với văn bản lớp là tên kèm mô tả hình thái.
- **Kết quả chính (test)**:

| | AP_novel | AP_base | mAP54 |
|---|---|---|---|
| OV-S1-EN (mốc) | 0,090 | 0,372 | 0,330 |
| **OV-S1P-EN** | **0,377** | 0,375 | 0,376 |
| **OV-S1P-EN + SigLIP** | **0,564** | 0,476 | 0,489 |
| B3b-EN* (trần: có box người vẽ cho cả 54 lớp) | 0,475 | 0,372 | 0,387 |

  - OV-S1P-EN hơn OV-S1-EN **+0,297 AP_novel**, CI 95% [+0,232; +0,363], và AP_base không giảm.
  - OV-S1P-EN + SigLIP vượt cả trần B3b-EN*. Tuy nhiên đây là kết quả của **cả hệ** (detector cộng bộ phân loại
    ảnh–chữ), không phải của riêng detector.

## 2. Vì sao pseudo-box giúp được

- `make_ov_split.py` bỏ box của lớp novel nhưng **vẫn giữ ảnh**. Trong train có 588 ảnh (19% tập train) chứa 1483 món
  novel không có box. Vì vậy khi train OV-S1, các món này bị học như **nền**, và tên novel không bao giờ xuất hiện trong
  một cặp dương.
- Trong 588 ảnh đó, chỉ 2 ảnh có hơn một lớp novel. Nhãn mức ảnh vì thế đủ để biết tên món; phần khó là **chọn đúng box**.

## 3. Phương pháp

### 3.1 Sinh pseudo-box (`scripts/vifood54/weak/make_pseudo_boxes.py`)

1. Dựng tập 588 ảnh novel (`weak/build_weak_set.py`). Chạy OV-S1-EN lên tập này để lấy box ứng viên, gom các box
   chồng nhau thành cụm (NMS IoU 0,5), và bỏ những cụm trùng box base đã biết (IoU ≥ 0,5).
2. Cụm nào có điểm cao nhất được gán tên theo nhãn mức ảnh. Đây là **bản gốc**.
3. **Bản SigLIP** thêm ba bước lọc, tham số chốt trước khi xem bất kỳ số nào:

| # | Cải tiến | Cách làm |
|---|---|---|
| C1 | SigLIP xác nhận box | Cắt crop có đệm 10%, tính `p_siglip` trên 54 tên + mô tả. Điểm chọn = điểm detector × `p_siglip(nhãn ảnh)`. Loại cụm nếu nhãn ảnh không nằm trong top-3 của SigLIP |
| C2 | Nhiều miếng cùng món | Thêm cụm nếu SigLIP xếp đúng nhãn ảnh ở top-1 và điểm detector ≥ 0,25, tối đa 8 box/ảnh. Bánh pía có 5,7 box/ảnh, nem chua 4,9 |
| C3 | Bỏ ảnh thiếu pseudo-box | Ảnh novel không chọn được box nào bị bỏ khỏi train (34 ảnh), để món trong ảnh đó không bị học thành nền |

- Box novel thật (`weak_novel_oracle.jsonl`) **chỉ dùng để đo** chất lượng pseudo-box, không bao giờ đưa vào train.
- Việc chọn bản để train theo quy tắc ghi sẵn trước khi train: chọn bản SigLIP nếu precision cao hơn và recall giảm dưới
  10 điểm.

| Chất lượng pseudo-box (so với box thật của train) | Bản gốc | Bản SigLIP (đã train) |
|---|---|---|
| Số pseudo-box | 1453 | 976 |
| Precision@0,5 | 0,619 | **0,825** |
| Recall@0,5 | 0,606 | 0,543 |
| IoU trung bình (cặp đúng) | 0,896 | 0,899 |
| Ảnh novel bị bỏ khỏi train | 0 | 34 |

Lớp được lợi nhiều nhất là cơm tấm: precision tăng từ 0,21 lên 0,46. Sau lọc, cơm tấm vẫn là lớp có pseudo-box kém nhất.

### 3.2 Train OV-S1P-EN

- Config: `llmdet_vietnamese_food/configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py`.
- Mọi thiết lập **giống OV-S1-EN**, chỉ khác dữ liệu: MM-GDINO Swin-T, 16k iter, batch 2, 1 GPU, `auto_scale_lr`
  (LR thật = 5e-5 × 0,125), RFS và class dropout tính lại. Dữ liệu train gồm 3104 dòng, sau RFS còn 4116.
- Checkpoint tốt nhất ở iter 16000 (val chỉ gồm lớp base: 0,389), lưu ở
  `work_dirs/vifood54_ov_s1p_od_en/best_coco_bbox_mAP_iter_16000.pth`. Train hết khoảng 3–4 giờ GPU, **chỉ 1 seed**.

### 3.3 SigLIP gọi lại tên lúc suy luận (`scripts/vifood54/ov_siglip_rescore.py`, `siglip_util.py`)

- Mô hình SigLIP so400m, dùng nguyên bản không train thêm. Văn bản mỗi lớp có hai kiểu: `name` (chỉ tên tiếng Anh) và
  `name_def` (tên kèm `visual.definition`, mô tả hình thái).
- Có ba biến thể, với `obj` là điểm cao nhất của box:
  - v1: SigLIP quyết định tên;
  - v2: lớp base giữ tên của detector, lớp novel do SigLIP quyết định;
  - **v3**: trộn hình học `score(c) = obj · sqrt(s_det(c)/obj · p_siglip(c))`, lấy top-5 lớp.
- **Biến thể v3 được chốt trên val chỉ gồm lớp base, trước khi xem test.** AP_base trên val: gốc 0,395, v1 0,397,
  v2 0,395, v3 0,503.

## 4. Kết quả đầy đủ (test ViFood-54)

| Nhóm | Mô hình | Dữ liệu train | AP_novel | AP_base | mAP54 |
|---|---|---|---|---|---|
| OV chuẩn | B0-EN (zero-shot MM-GDINO) | – | 0,031 | 0,093 | 0,084 |
| | OV-S1-EN | box base | 0,090 | 0,372 | 0,330 |
| | OV-W-EN | box base + loss LLM | 0,089 | 0,378 | 0,335 |
| | OV-S1-EN + SigLIP (`name`) | như trên | 0,369 | 0,460 | 0,446 |
| | OV-S1-EN + SigLIP (`name_def`) | như trên | 0,414 | 0,482 | 0,472 |
| | OV-W-EN + SigLIP (`name_def`) | như trên | 0,390 | 0,481 | 0,468 |
| OV giám sát yếu | **OV-S1P-EN** | box base + pseudo-box novel | **0,377** | 0,375 | 0,376 |
| | **OV-S1P-EN + SigLIP** (`name_def`) | như trên | **0,564** | 0,476 | 0,489 |
| Trần (không OV) | B3b-EN* | box người vẽ cả 54 lớp | 0,475 | 0,372 | 0,387 |

### Kiểm định ghép cặp với OV-S1-EN (bootstrap 300 mẫu theo ảnh test, `EVAL_OV_EN.md`)

| Mô hình | Δ AP_novel (CI 95%) | Δ AP_base (CI 95%) |
|---|---|---|
| OV-W-EN | −0,004 (−0,021…+0,008), không phân biệt được | +0,004 (−0,007…+0,014) |
| **OV-S1P-EN** | **+0,297 (+0,232…+0,363)** | +0,003 (−0,010…+0,015) |
| B3b-EN* (trần) | +0,388 (+0,314…+0,457) | −0,001 (−0,014…+0,013) |

Theo bảng đọc kết quả định sẵn trong plan, đây là kết quả **rõ**: Δ ≥ +0,10, CI không chứa 0, AP_base không giảm.

### SigLIP: các biến thể trên OV-S1P-EN (`EVAL_OV_SIGLIP_EN.md`)

| Biến thể | AP_novel | AP_base | mAP54 |
|---|---|---|---|
| gốc (chỉ detector) | 0,377 | 0,375 | 0,376 |
| v1 | 0,465 | 0,399 | 0,409 |
| v2 | 0,465 | 0,375 | 0,389 |
| **v3 (đã chốt)** | **0,564** | **0,476** | **0,489** |

Pseudo-box và SigLIP **cộng dồn** được: SigLIP thêm +0,324 trên OV-S1-EN và +0,187 trên OV-S1P-EN.

## 5. Phân rã lỗi novel (`ov_decompose_novel.py`, `ov_night/decompose_*.txt`)

| Mô hình | Box định vị đúng (IoU ≥ 0,5) | Tên top-1 đúng | Tên novel nằm trong top-3 |
|---|---|---|---|
| OV-S1-EN | 1,00 | 0,05 | 0,13 |
| OV-W-EN | 1,00 | 0,03 | 0,13 |
| **OV-S1P-EN** | 1,00 | **0,55** | **0,78** |

| AP_novel khi sửa từng loại lỗi (trần chẩn đoán) | Gốc | Chỉ giữ lớp có trong ảnh | Sửa tên box trúng GT |
|---|---|---|---|
| OV-S1-EN | 0,090 | 0,451 | 0,576 |
| OV-S1P-EN | 0,377 | 0,561 | 0,608 |

Lỗi còn lại của OV-S1P-EN:
- Cao lầu bị gọi thành mì Quảng (10/29 box).
- Nem chua bị gọi thành bánh tét/bánh chưng vuông (14/42 box).
- Cơm tấm có điểm rất thấp: chỉ 8% box đúng đạt điểm ≥ 0,3.

### AP theo lớp novel

| Lớp | OV-S1-EN | OV-S1P-EN | B3b-EN* (trần) | Precision / recall pseudo-box |
|---|---|---|---|---|
| pyramid rice dumpling (bánh giò) | 0,013 | 0,464 | 0,537 | 0,70 / 0,50 |
| pia pastry (bánh pía) | 0,073 | **0,751** | 0,760 | 0,83 / 0,49 |
| cao lau noodles (cao lầu) | 0,235 | 0,316 | 0,315 | 0,94 / 0,66 |
| broken rice (cơm tấm) | 0,009 | 0,091 | 0,502 | 0,46 / 0,30 |
| fermented pork (nem chua) | 0,003 | 0,211 | 0,418 | 0,73 / 0,33 |
| crab soup (súp cua) | 0,053 | 0,453 | 0,497 | 0,94 / 0,73 |
| sea snails (ốc) | 0,079 | 0,321 | 0,327 | 0,86 / 0,64 |
| fried dough sticks (quẩy) | 0,251 | 0,408 | 0,440 | 0,99 / 0,93 |

Sáu trên tám lớp đã gần trần. Hai lớp yếu nhất là cơm tấm và nem chua, cũng chính là hai lớp có pseudo-box kém nhất
(recall 0,30 và 0,33).

## 6. Demo: tab "🆕 Món chưa từng học" (`app_vifood54.py`, `vifood54_core.py`)

- Chọn mô hình OV-S1P-EN hoặc OV-S1-EN. Tab tự ẩn checkpoint không có trên máy (`OV_MODELS`).
- Cùng một lần chạy detector:
  - ảnh **trái** hiển thị tên do detector tự gọi;
  - ảnh **phải** hiển thị kết quả sau khi SigLIP gọi lại tên (v3, `name_def`).
- Bảng bên dưới cho từng box gồm: tên detector gọi, tên SigLIP thấy giống nhất, kết quả cuối. Ký hiệu ★ đánh dấu món
  mới, ✏️ đánh dấu box mà SigLIP đã đổi tên.
- App cần `annotations_ov_en/ov_classes.json` (đã có trong repo) và khoảng 1 GB VRAM thêm cho SigLIP.

## 7. Chạy lại

```bash
cd /mnt/atin_t2/tuan/SoPSoP
python scripts/vifood54/make_ov_split.py --en
python scripts/vifood54/weak/test_weak.py                      # kiểm thử không cần GPU
# toàn bộ đêm 26/11 (bước 0–5: kiểm tra mốc, SigLIP, pseudo-box gốc/SigLIP, train, đánh giá):
bash scripts/vifood54/run_ov_pseudo_night.sh
# hoặc chỉ train OV-S1P-EN với bản SigLIP:
PSEUDO_ARGS="--siglip --drop-unlabeled" BOOT=300 bash scripts/vifood54/run_ov_en.sh pseudo
```

Các job train chạy trong tmux phiên `training` (gọi bằng `-t =training`).

## 8. Lưu ý khi viết luận văn

- OV-S1P-EN dùng nhãn mức ảnh của tập train cho lớp novel, nên phải xếp vào nhóm **OV giám sát yếu**, tách riêng khỏi
  OV chuẩn.
- Hàng "+ SigLIP" là kết quả của hệ detector cộng bộ phân loại ảnh–chữ, tốn thêm khoảng 1 GB VRAM và thời gian suy luận.
  Việc vượt B3b-EN* là của cả hệ.
- Câu mô tả lớp đóng góp +0,045 AP_novel trên OV-S1-EN (0,369 → 0,414). Nên báo cáo cả hàng chỉ dùng tên.
- Khi chọn bản pseudo-box, đã nhìn số đo trên box thật của train, nhưng theo quy tắc ghi trước khi train.
- Kiểm tra rò rỉ (28/11, `grounding_data/vifood54/ov_night/kiem_tra_leakage/KET_LUAN.md`):
  - `name_def` ban đầu được chọn từ một phép đo trên crop **test** (`siglip_zeroshot_crops.py`). Khi kiểm lại trên val
    chỉ gồm lớp base, val vẫn chọn `name_def` (v3: 0,503 so với 0,475 của `name`), nên các con số chính giữ nguyên.
  - Box thật của train chỉ được dùng để chọn 1 trong 2 bản pseudo-box. Các ngưỡng không bị chỉnh theo box thật. Điểm này
    ghi vào mục hạn chế.

## 9. Hạn chế và việc tiếp theo

- **Chưa có**:
  - CI bootstrap cho các hàng "+ SigLIP";
  - phân rã lỗi cho S1P + SigLIP;
  - kết quả nhiều seed (OV-S1P-EN mới chạy 1 seed).
- **Vòng 2** (Bước 6 của plan, khoảng 1 đêm): dùng OV-S1P-EN sinh lại pseudo-box, vẫn qua C1–C3, rồi train lại 16k iter.
  Chỉ làm nếu precision vòng 2 cao hơn vòng 1. Mục tiêu chính là cơm tấm và nem chua.
- Có thể thử tăng recall pseudo-box cho các món nhiều miếng (nem chua, bánh pía) bằng cách nới `abs_thr` của C2.
  Thay đổi này phải chốt trên train oracle trước khi xem test.
