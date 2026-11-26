# RUNBOOK — pseudo-box, LLMDet, mốc YOLO, end-to-end (25/11/2026)

Mục tiêu: lấp các phần còn thiếu so với paper LLMDet (mục E trong trang "Pipeline LLMDet và ViFood-54").
Mọi code đã viết và kiểm thử trên CPU (dữ liệu thật + dự đoán giả). Phần cần GPU ghi rõ ở từng bước.

## 0. Thay đổi trong repo

| File | Loại | Nội dung |
|---|---|---|
| `scripts/vifood54/weak/build_weak_set.py` | mới | Dựng tập ảnh chỉ có nhãn mức ảnh: `novel` (ảnh train có lớp novel, bỏ box novel) hoặc `folder` (ảnh crawl, mỗi thư mục 1 món, lọc trùng dHash với test/val/train) |
| `scripts/vifood54/weak/make_pseudo_boxes.py` | mới | Dự đoán của OV-S1 + nhãn mức ảnh → pseudo-box → `train_od_rfs_pseudo.jsonl`, `label_map_pseudo.json`, `class_drop_pseudo.json`; báo cáo `PSEUDO_REPORT.md` (precision / recall so với box thật, chỉ để đo) |
| `scripts/vifood54/weak/test_weak.py` | mới | 9 kiểm thử CPU |
| `llmdet_vietnamese_food/configs/..._ov_s1p_od_en.py` | mới | OV-S1P-EN = OV-S1-EN + pseudo-box (cùng lịch 16k iter, cùng khởi tạo MM-GDINO) |
| `scripts/vifood54/run_ov_en.sh` | sửa | Thêm chế độ `pseudo`, `s1l` (OV-S1 từ LLMDet), `b0l` (LLMDet zero-shot), `SMOKE=1`, `ALIGN_FREEZE_LORA=1`; bảng có bootstrap ghép cặp |
| `scripts/vifood54/eval_ov.py` | sửa | `--bootstrap N --baseline TÊN`: CI và Δ AP_novel / AP_base ghép cặp |
| `scripts/vifood54/run_llmdet_base_en.sh` | sửa | Bỏ phụ thuộc preds tiếng Việt cũ; thêm B0-MMGDINO-EN; `ONLY_B0=1`; bootstrap so với B1-EN |
| `llmdet_vietnamese_food/mmdet/models/detectors/grounding_dino.py` | sửa | Tham số `freeze_lora` (khóa LoRA ở bước căn chỉnh, đúng Step 1 của paper) |
| `scripts/vifood54/run_b5_v2_en.sh` | sửa | `ALIGN_FREEZE_LORA=1` → chạy B5 với LoRA khóa ở bước căn chỉnh, lưu thư mục / file EVAL riêng (`..._frozenlora`, `EVAL_EN_B5V2BFL.md`) |
| `scripts/vifood54/baselines/make_yolo_data.py` | mới | Xuất split ViFood-54 sang định dạng YOLO |
| `scripts/vifood54/baselines/yolo_predict_pkl.py` | mới | Dự đoán YOLO / RT-DETR → `preds.pkl` cùng định dạng mmdet (dùng chung `analyze_eval.py`) |
| `llmdet_vietnamese_food/vifood54_core.py` | sửa | Thêm mô hình B5b-EN vào demo / `eval_vlm_prompt.py` |

## 1. Chuẩn bị máy GPU (server nhóm hoặc Vast 4090)

1. `git pull` nhánh `truong/b5-en-v2`.
2. Dữ liệu như lần thuê trước (`setup_train.sh` bước 1-6), cần có `grounding_data/vifood54/annotations_en/train_od.jsonl` và ảnh.
3. **Checkpoint OV-S1-EN** (dùng để sinh pseudo-box và làm mốc): đang ở máy Trường
   `E:\LLMDet_v3\llmdet-vifood\llmdet_vietnamese_food\work_dirs\vifood54_ov_s1_od_en\best_coco_bbox_mAP_iter_14000.pth` (704 MB).
   Đưa lên server cùng đường dẫn (Drive + gdown, hoặc scp). Đưa kèm các `preds.pkl` đã có để bảng so sánh đủ dòng:
   `work_dirs/vifood54_ov_en_test_{b0,s1,w}/preds.pkl`, `work_dirs/vifood54_en_test_{b1,b3b}/preds.pkl`.
   Không có checkpoint thì chạy lại `bash scripts/vifood54/run_ov_en.sh s1` (~2,5-4 h).
4. Kiểm thử nhanh: `python scripts/vifood54/weak/test_weak.py` → 9 dòng `ok`.

## 2. Thứ tự chạy

| # | Lệnh | GPU | Thời gian (4090) | Kết quả |
|---|---|---|---|---|
| 1 | `ONLY_B0=1 bash scripts/vifood54/run_llmdet_base_en.sh` | có | ~5 phút | `EVAL_LLMDET_BASE_EN.md`: MM-GDINO vs LLMDet zero-shot |
| 2 | `bash scripts/vifood54/run_ov_en.sh b0l` | có | ~3 phút | thêm dòng B0_LLMDet_EN vào `EVAL_OV_EN.md` |
| 3 | `SMOKE=1 bash scripts/vifood54/run_ov_en.sh pseudo` | có | ~10 phút | sinh pseudo-box + 40 iter thử. **Đọc `grounding_data/vifood54/PSEUDO_REPORT.md` trước khi train thật** |
| 4 | `bash scripts/vifood54/run_ov_en.sh pseudo` | có | ~2,5-4 h | OV-S1P-EN → `EVAL_OV_EN.md` (AP_novel + Δ so với OV-S1-EN) |
| 5 | `bash scripts/vifood54/run_llmdet_base_en.sh` | có | ~2,5-4 h | B1-L-EN (tập đóng, khởi tạo LLMDet) |
| 6 | `bash scripts/vifood54/run_ov_en.sh s1l` | có | ~2,5-4 h | OV-S1-L-EN (OV, khởi tạo LLMDet). Chỉ chạy nếu bước 1-2 cho thấy LLMDet khác MM-GDINO rõ |
| 7 | YOLO (mục 4) | có (Colab T4 được) | ~1-1,5 h | `EVAL_YOLO.md` |
| 8 | End-to-end (mục 5) | có + API | ~30 phút | `EVAL_VLM_PROMPT.md` |

Bước 1, 2, 7, 8 chạy được trên server nhóm hoặc Colab miễn phí. Bước 4, 5, 6 mỗi bước ~16k iter; nếu thuê 4090 (~0,5 USD/h)
thì bước 4 ≈ 1,5-2 USD. Bước 6 và nhánh LLM khóa LoRA (`ALIGN_FREEZE_LORA=1 bash scripts/vifood54/run_b5_v2_en.sh b`) xếp sau cùng.

## 3. Pseudo-box: đọc kết quả

`PSEUDO_REPORT.md` (sau bước 3), cột quan trọng:
- **precision@0.5**: tỉ lệ pseudo-box trùng box thật. Nên ≥ 0,7. Thấp → tăng `--abs-thr` / `--min-top`.
- **recall@0.5**: tỉ lệ box thật được phủ. Bánh pía (~5,7 box/ảnh), nem chua (~4,9) sẽ thấp vì nhiều miếng nhỏ.
- Box thật chỉ dùng để ĐO, không vào train. Đặt ngưỡng một lần trước khi xem AP_novel; không chỉnh ngưỡng theo test.

`EVAL_OV_EN.md` (sau bước 4), so `OV_S1P_EN` với `OV_S1_EN` (0,090) và `B3b_EN*` (trần 0,475):

| Δ AP_novel (CI 95% không chứa 0) | Kết luận | Bước tiếp |
|---|---|---|
| AP_novel ≥ 0,20 | cải thiện rõ | thu món mới ngoài 54 lớp + vẽ box test 30-50 ảnh/món |
| 0,12-0,20 | có nhưng yếu | xem precision pseudo-box, chỉnh ngưỡng một lần, chạy lại |
| < 0,12 hoặc CI chứa 0 | không đáng kể | ghi kết quả âm, dừng hướng này |

Kiểm tra thêm `Δ AP_base`: không được giảm quá ~0,01.

## 4. Ảnh crawl (VinaFood21) — chỉ sau khi bước 4 có kết quả

1. Giải nén vào **trong repo**: `grounding_data/vifood54/images/weak/<tên_thư_mục_món>/*.jpg`.
2. Tạo `grounding_data/vifood54/weak_class_map.json`, ví dụ `{"cao_lau": "cao lau noodles", "com_tam": "broken rice"}`
   (tên lớp EN đúng như `annotations_en/label_map.json`).
3. `python scripts/vifood54/weak/build_weak_set.py folder --root grounding_data/vifood54/images/weak --class-map grounding_data/vifood54/weak_class_map.json`
   - Mặc định chỉ giữ lớp novel (`--keep novel`). Món ngoài 54 lớp bị bỏ qua và được liệt kê (cần thêm vào taxonomy + tập test có box).
   - Ảnh trùng test/val/train bị loại, danh sách ở `annotations_ov_en/weak/weak_folder_dups.json`.
     Nếu in cảnh báo "thiếu nhiều ảnh ViFood-54 trên đĩa" thì việc lọc trùng chưa đủ: giải nén đủ ảnh rồi chạy lại.
4. Xóa kết quả pseudo cũ để chạy lại: `rm llmdet_vietnamese_food/work_dirs/vifood54_ov_s1p_od_en -r` (đổi tên nếu muốn giữ),
   `rm llmdet_vietnamese_food/work_dirs/vifood54_ov_en_test_s1p -r`, rồi `WEAK_FOLDER=1 bash scripts/vifood54/run_ov_en.sh pseudo`.

## 5. Mốc YOLO

```bash
pip install ultralytics
python scripts/vifood54/baselines/make_yolo_data.py            # --copy trên Colab/Windows
yolo detect train data=yolo_vifood54/data.yaml model=yolo11m.pt imgsz=640 epochs=100 batch=16 project=yolo_runs name=y11m
python scripts/vifood54/baselines/yolo_predict_pkl.py --weights yolo_runs/y11m/weights/best.pt
python scripts/vifood54/analyze_eval.py --gt grounding_data/vifood54/annotations_en/instances_test.json \
  --pred B3b_EN=llmdet_vietnamese_food/work_dirs/vifood54_en_test_b3b/preds.pkl \
  --pred YOLO11m=llmdet_vietnamese_food/work_dirs/vifood54_en_test_yolo/preds.pkl \
  --baseline B3b_EN --bootstrap 300 --out grounding_data/vifood54/EVAL_YOLO.md
```
Đọc: YOLO ≫ 0,39 → soát pipeline/đánh giá Grounding DINO; YOLO ≈ 0,39 → trần do dữ liệu/nhãn.

## 6. End-to-end VLM → detector

```bash
cd llmdet_vietnamese_food
PYTHONPATH=. python ../scripts/vifood54/eval_vlm_prompt.py --limit 20                 # thử, cần API key Gemini
PYTHONPATH=. python ../scripts/vifood54/eval_vlm_prompt.py                            # 414 ảnh -> EVAL_VLM_PROMPT.md (B3b-EN)
PYTHONPATH=. python ../scripts/vifood54/eval_vlm_prompt.py --no-vlm-call \
  --model "B5b-EN: OD + caption + giám sát LLM (LLMDet), prompt tiếng Anh" --out ../grounding_data/vifood54/EVAL_VLM_PROMPT_B5B.md
```
Lần 2 dùng lại kết quả VLM đã lưu (`--no-vlm-call`), không tốn API.

## 7. Commit (Antigravity, từng dòng)

```
git add scripts/vifood54/weak scripts/vifood54/baselines scripts/vifood54/RUNBOOK_OV_PSEUDO.md
git add scripts/vifood54/run_ov_en.sh scripts/vifood54/eval_ov.py scripts/vifood54/run_llmdet_base_en.sh scripts/vifood54/run_b5_v2_en.sh
git add llmdet_vietnamese_food/configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py llmdet_vietnamese_food/mmdet/models/detectors/grounding_dino.py llmdet_vietnamese_food/vifood54_core.py
git status --short
git commit -m "feat(vifood54): pseudo-box cho lop novel, LLMDet init, moc YOLO, bootstrap OV, freeze_lora" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01WLXJpQzCcwcZ9QCv9GoCYS"
git push
```
Không add: `annotations_ov_en/weak/`, `*_pseudo.jsonl` (dữ liệu sinh ra), `yolo_vifood54/`, `yolo_runs/`, checkpoint.
