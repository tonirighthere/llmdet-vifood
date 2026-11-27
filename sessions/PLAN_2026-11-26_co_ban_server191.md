# 26/11/2026 — Kế hoạch cơ bản, chạy trực tiếp trên server 191

Bản rút gọn của `PLAN_2026-11-26_review_va_cai_thien.md` cho điều kiện thực tế. Chỉ giữ những việc có tỉ lệ
lợi ích / giờ GPU cao nhất. Tổng: khoảng **15–20 giờ GPU**, chia 4–5 ngày, phần train chạy ban đêm.

## CẬP NHẬT 2 (26/11): số đo cho nhánh OV — cải thiện nào chắc chắn tăng AP_novel

Đo trên dự đoán OV-S1 **bản tiếng Việt cũ** (`work_dirs/vifood54_ov_test_en_s1/preds.pkl`, mốc AP_novel 0,082), không train gì.
**Bản này đã bỏ (26/11):** số dưới đây chỉ để định hướng; số chính thức đo lại trên OV-S1-EN (xem `PLAN_DEMO_BAO_VE.md` Bước 0–1).

### Chẩn đoán (`scripts/vifood54/ov_decompose_novel.py`)

| Lớp novel | #GT test | Khoanh trúng (IoU ≥ 0,5) | Tên top-1 đúng | Bị gọi thành |
|---|---|---|---|---|
| pyramid rice dumpling | 15 | 100% | 0% | bánh bột lọc, bánh đúc, bánh chưng |
| pia pastry | 33 | 100% | 0% | bánh mì, bánh đúc |
| cao lau noodles | 29 | 100% | 41% | mì Quảng |
| broken rice | 13 | 100% | 0% | bún thịt nướng |
| fermented pork | 42 | 100% | 0% | bánh chưng, bánh bột lọc, gỏi cuốn |
| crab soup | 11 | 100% | 18% | bánh canh, bún riêu |
| sea snails | 20 | 100% | 5% | món ăn khác, hàu, ngao sò |
| fried dough sticks | 12 | 100% | 67% | – |
| **Tổng** | 175 | **100%** | **13%** | |

Trần: chỉ sửa tên cho box đã khoanh → AP_novel 0,510. Toàn bộ chỗ hổng nằm ở **gọi tên**, không phải khoanh.

### SigLIP zero-shot gọi tên crop novel (`scripts/vifood54/siglip_zeroshot_crops.py`)

SigLIP so400m (có sẵn ở `huggingface/`), không học gì trên ViFood, chọn 1 trong 54 tên trên crop GT test:

| Văn bản cho mỗi lớp | Top-1 novel | Top-3 novel | Top-1 base |
|---|---|---|---|
| "a photo of {tên EN}, a Vietnamese dish." | 0,61 | 0,73 | 0,58 |
| tên EN + tên Việt | 0,54 | 0,73 | 0,56 |
| **tên EN + định nghĩa hình thái** (taxonomy `visual.definition`) | **0,68** | **0,87** | 0,66 |

So với detector: 0,13.

### Chấm lại box OV-S1 bằng SigLIP (`scripts/vifood54/ov_siglip_rescore.py`)

40 box/ảnh, tham số cố định (không chỉnh theo test):

| Cách | AP_novel | AP50_novel | AP_base | mAP 54 |
|---|---|---|---|---|
| 0. OV-S1 gốc | 0,082 | 0,098 | 0,313 | 0,278 |
| 1. tên do SigLIP: `obj · p_siglip(c)` | 0,384 | 0,469 | 0,383 | 0,383 |
| 2. base giữ detector, novel = `obj · p_siglip(c)` | **0,386** | 0,470 | 0,313 | 0,323 |
| 3. trộn hình học detector × SigLIP mọi lớp | 0,381 | 0,476 | **0,485** | **0,470** |

- AP_novel tăng **+0,30** (gấp 4,7 lần), không train. Cách 3 còn tăng AP_base +0,17.
- Vẫn là OV đúng nghĩa: không box / ảnh novel nào của ViFood được dùng; SigLIP chỉ biết tên + định nghĩa văn bản
  (cùng họ ViLD-ensemble / F-VLM). Phải ghi rõ trong luận văn: SigLIP pretrain trên dữ liệu web.
- Cần làm lại cho đúng: preds này là S1 bản cũ (tên base tiếng Việt, mốc 0,082), không phải OV-S1-EN (0,090) ở
  `EVAL_OV_EN.md`. Chạy lại trên OV-S1-EN khi có checkpoint; chỉnh `TOPB`, đệm crop, trọng số trộn **trên val, chỉ
  bằng lớp base**; báo cáo bootstrap ghép cặp.

### Thứ tự mới cho nhánh OV

| # | Việc | GPU | Trạng thái |
|---|---|---|---|
| 1 | SigLIP chấm lại lúc suy luận (cách 2 hoặc 3) | ~20 phút / lần test | **đã đo: 0,082 → 0,386** |
| 2 | Sửa `make_pseudo_boxes.py`: chọn box cho nhãn novel theo `p_siglip(novel \| crop)` thay điểm tên của detector (đúng 13%) | ~30 phút trích crop train | chưa làm |
| 3 | Train OV-S1P với pseudo-box của bước 2 | ~3,5 h | chưa làm |
| 4 | OV-S1P + SigLIP chấm lại (bước 1 trên mô hình bước 3) | ~20 phút | chưa làm |
| – | Loss LLM (OV-W) | – | đã thử: 0,090 → 0,089, không xếp lịch thêm |
| – | Mô tả thay tên trong prompt BERT | – | đã thử: S1_desc 0,021, kém hơn |

---

## CẬP NHẬT (26/11, sau trao đổi): chạy nhánh OV novel trước

Mục tiêu trước mắt là thí nghiệm **pseudo-box cho 8 lớp novel**, không phải nâng điểm tập đóng. Vì vậy **không cần
chạy lại B1 / B3b / B5** lúc này; Bước 3–4 bên dưới lùi xuống sau nhánh OV.

Hiện trạng trên 191: không có checkpoint `work_dirs/vifood54_ov_s1_od_en/` (đang ở máy Trường), chưa có
`grounding_data/vifood54/annotations_ov_en/`. Config OV thừa kế `..._b1_od.py` nên cũng bị `auto_scale_lr` (LR thực 6,25e-6).

Về LR ở nhánh này: OV-S1 và OV-S1P đều train 16k iter từ MM-GDINO với **cùng** LR, nên phép so S1P − S1 vẫn hợp lệ dù LR
thấp. Lỗi LR làm hỏng chủ yếu các bước fine-tune tiếp (B3b, B5, OV-W) vì LR ở đó chỉ còn 6e-7 đến 2,5e-6.

| Đường | Điều kiện | Việc | GPU |
|---|---|---|---|
| **A** (1 đêm) | lấy được `best_coco_bbox_mAP_iter_14000.pth` (704 MB) và các `preds.pkl` OV từ máy Trường | giữ nguyên LR cũ để so thẳng với mốc 0,090 → sinh pseudo-box → train OV-S1P | ~4 h |
| **B** (2 đêm) | không lấy được | tắt `auto_scale_lr`, LR thực 2,5e-5, backbone vẫn khóa → train lại OV-S1 → sinh pseudo-box → train OV-S1P cùng LR | ~8 h |

Backbone để **khóa** ở nhánh OV: mở ra dễ làm đặc trưng lệch về 46 lớp base và hại lớp novel.

Các bước (theo `scripts/vifood54/RUNBOOK_OV_PSEUDO.md`):

```bash
cd /mnt/atin_t2/tuan/SoPSoP
python scripts/vifood54/make_ov_split.py --en            # CPU: tạo annotations_ov_en/
python scripts/vifood54/weak/test_weak.py                # CPU: 9 dòng ok
# đường B: bash scripts/vifood54/run_ov_en.sh s1         # đêm 1, ~3,5 h
SMOKE=1 bash scripts/vifood54/run_ov_en.sh pseudo        # ~10 phút: sinh pseudo-box + 40 iter
#   -> đọc grounding_data/vifood54/PSEUDO_REPORT.md: precision@0.5 nên >= 0,7; chốt ngưỡng MỘT lần ở đây
bash scripts/vifood54/run_ov_en.sh pseudo                # đêm (1 hoặc 2), ~3,5 h -> EVAL_OV_EN.md
```

Đọc kết quả (AP_novel của OV-S1P so với OV-S1, CI ghép cặp): ≥ 0,20 là rõ; 0,12–0,20 là yếu, xem lại precision của
pseudo-box rồi chạy lại một lần; < 0,12 hoặc CI chứa 0 thì ghi kết quả âm. `AP_base` không được giảm quá ~0,01.

Bước 1 (smoke) và Bước 2 (khâu gọi tên SigLIP) bên dưới vẫn chạy được ban ngày, song song, vì nhẹ và không tranh GPU ban đêm.

---

## Tài nguyên đo được trên 191 (26/11)

| Hạng mục | Hiện trạng | Hệ quả |
|---|---|---|
| GPU | 1 × RTX 3090 24 GB, người khác đang dùng ~13 GB (8 tiến trình) | còn ~11 GB; chỉ chạy **1 job** một lúc, train ban đêm |
| Ổ local `/` | còn 27 GB (đầy 98%) | checkpoint ghi lên CIFS, `max_keep_ckpts=1`; không tạo env mới |
| Ổ CIFS `/mnt/atin_t2` | còn 1,1 TB | chậm; cần `ulimit -n 65535` (script đã có) |
| RAM | còn ~24 GB | `num_workers=4` như cũ |
| Môi trường | conda **base** (Python 3.11.14, torch 2.10, mmcv 2.2.0) | không có env `vifood` trên máy này; chạy từ `llmdet_vietnamese_food/` |

Chi phí các run cũ (từ `scalars.json`):

| Run | VRAM | Thời gian |
|---|---|---|
| B1-EN, batch 2, 16k iter, backbone khóa | 5–6,7 GB | 3,2 h |
| B3b-EN, batch 2, 8k iter | 5–6,1 GB | 2,1 h |
| B5 (có LLM), batch 1, 8k / 16k iter | 6,7–7 GB | 2,6 h / 5,1 h |

Mọi run cũ đều vừa trong 11 GB. Mở backbone sẽ tốn thêm VRAM (chưa đo); nếu OOM thì dùng batch 1 × tích lũy 4.

## Quy ước chạy

```bash
cd /mnt/atin_t2/tuan/SoPSoP/llmdet_vietnamese_food
nvidia-smi --query-gpu=memory.used --format=csv        # cần còn >= 10 GB trước khi train
tmux new -d -s training                                 # nếu chưa có; mọi job train nằm trong phiên này
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

- Chọn cấu hình trên **val**. Test chỉ chạy cho cấu hình đã chốt.
- Chỉ có 1 seed mỗi run (không đủ GPU cho 3 seed). Vì vậy chỉ coi là khác nhau khi |ΔmAP| ≥ 0,01 **và** CI ghép cặp
  không chứa 0.

---

## Bước 1 — Sửa config, kiểm nhanh (ngày 1, ~20 phút GPU)

1. Thêm vào `configs/grounding_dino_swin_t_vifood54_b1_od.py` (mọi config 54 lớp thừa kế file này):
   `auto_scale_lr = dict(base_batch_size=16, enable=False)`.
2. Smoke 40 iter, hai lần: backbone khóa và backbone mở (`--cfg-options model.freeze_backbone=False`).
   Ghi VRAM và s/iter của bản mở backbone.
3. LLMDet zero-shot (~5 phút): `ONLY_B0=1 bash ../scripts/vifood54/run_llmdet_base_en.sh`.

Xong khi: log không còn dòng "Scaling the original LR", LR in ra đúng số đặt, biết VRAM khi mở backbone.

## Bước 2 — Khâu gọi tên bằng SigLIP (ngày 1–2, ~1–2 h GPU, ~4 GB, chạy ban ngày được)

Không train lại detector. Dùng `huggingface/siglip-so400m-patch14-384` (đã có), đóng băng, chỉ học lớp tuyến tính.

1. Trích đặc trưng: ~18 nghìn crop GT của train; các box dự đoán của B3b-EN trên val và test (mỗi ảnh lấy các box
   khác nhau có điểm ≥ 0,05); cả ảnh nguyên (train / val / test).
2. Học 2 bộ phân loại tuyến tính (CPU, vài phút): mức **crop** (54 lớp) và mức **ảnh** (đa nhãn).
3. Chấm lại `preds.pkl` có sẵn: `s' = s^(1−β) · p(lớp | crop)^β · p(lớp | ảnh)^α`; chọn α, β trên val.
4. Báo cáo test: gốc → +ảnh → +crop → +cả hai, kèm `decompose_errors.py`.

Cần viết: 1 script (~200 dòng). Trần đã đo: 0,581 (mức ảnh), 0,653 (mức box); mốc hiện tại 0,387.

Cổng: nếu test ≥ 0,43 → giữ khâu này trong pipeline và áp lại ở Bước 5. Nếu < 0,41 → thử fine-tune vài lớp cuối của
SigLIP (thêm ~1–2 h) rồi mới bỏ.

## Bước 3 — Train lại B1 với LR đúng (đêm 1, và đêm 2 nếu cần; 3,5–5 h mỗi run)

Một run trước, gộp cả hai sửa đổi:

```bash
python mmdet_train.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py \
  --work-dir work_dirs/vifood54_b1_od_en_r2 --amp \
  --cfg-options optim_wrapper.optimizer.lr=2.5e-5 model.freeze_backbone=False \
                default_hooks.checkpoint.max_keep_ckpts=1
```

LR 2,5e-5 là quy đổi tuyến tính của công thức chuẩn (1e-4 ở batch 16) về batch hiệu dụng 4; gấp 4 lần LR thực cũ.

| Kết quả val của R2 so với 0,406 | Làm gì |
|---|---|
| ≥ +0,02 | lấy làm mốc mới → Bước 4. Nếu còn đêm trống: chạy R1 (cùng LR, backbone khóa) để biết phần nào do LR |
| trong ±0,01 | chạy R1 (đêm 2); lấy bản tốt hơn. Nếu vẫn ngang → giữ B1-EN cũ, sang Bước 4 với checkpoint cũ |
| giảm / phân kỳ | chạy R1 với LR 1,25e-5; backbone để khóa |
| OOM | batch 1 × `accumulative_counts=4`, `max_iters=32000` (mốc lr và val nhân đôi), hoặc chạy R1 |

## Bước 4 — Đo lại loss LLM, một lần, cho sạch (đêm 3–4, ~6–9 h)

Từ mốc B1 của Bước 3, LR đã sửa, **detector cùng LR thực ở cả hai run**:

1. B3b′: như B3b-EN (8k iter, batch 2), LR thực 1e-5. ~2 h.
2. B5′: bước căn chỉnh 2000 iter với `freeze_detector=True` và `freeze_lora=True`, rồi train chung 8k iter;
   detector LR thực 1e-5, phần LLM LR thực 1e-4. Dùng caption v2 đã gắn sẵn (`*_lmm_v2.jsonl`). ~4–6 h.
3. So ghép cặp B5′ với B3b′: mAP, AP lớp hiếm, L2 R@1, độ chính xác tên.

Đây là lần đầu loss LLM được đo với detector thực sự học. Kết quả đọc theo quy ước ở trên:
- B5′ hơn rõ → có kết quả dương; ghi vào luận văn.
- Không khác → kết quả âm **có giá trị**: lần này đã loại được nguyên nhân LR, phần còn lại là quy mô và nội dung caption
  (mục 4 của bản review).

## Bước 5 — Chốt bảng (ngày 5, ~1 h GPU)

- Áp khâu gọi tên của Bước 2 lên mô hình tốt nhất của Bước 3–4 (trích lại đặc trưng crop cho box mới).
- Chạy test một lần cho: B1 mới, B3b′, B5′, và bản có khâu gọi tên.
- Cập nhật `EVAL_*.md`, ghi LR thực và trạng thái backbone ở mỗi hàng.

---

## Việc để sau (chỉ làm nếu còn đêm trống, theo thứ tự)

| Việc | GPU | Lý do xếp sau |
|---|---|---|
| R4: B1 khởi tạo từ LLMDet-T | ~4 h | có giá trị cho luận văn, nhưng không nâng điểm chắc chắn |
| Gộp lớp nhóm A (54 → 52) | train lại ~6 h | tăng ~0,02–0,04 mAP theo cách tính, nhưng phải sinh lại dữ liệu và train lại; nên làm cùng lúc với Bước 3 nếu nhóm chốt kịp |
| OV pseudo-box | ~8 h | checkpoint OV-S1-EN không có trên 191, phải train lại trước |
| Hoàn tất caption v3, VinaFood21 vào train chung | > 20 h | tốn GPU nhất, lợi ích chưa chắc |
| 3 seed, YOLO, Swin-B/L, VLM phân xử | – | cần thêm tài nguyên |

## Rủi ro

- GPU dùng chung: nếu người khác chiếm thêm VRAM giữa đêm, job sẽ OOM. Giữ checkpoint mỗi 2000 iter để `--resume`.
- 1 seed: sai khác nhỏ không kết luận được; đã đặt ngưỡng 0,01.
- Mức tăng của Bước 3 là giả thuyết. Bước 2 là phần chắc chắn nhất vì trần đã đo và không phụ thuộc việc train.
