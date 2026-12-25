# ViFood-54: nhận diện và định vị món ăn Việt Nam trong ngữ cảnh từ vựng mở

Đồ án tốt nghiệp N3 — *Nghiên cứu mô hình thị giác–ngôn ngữ cho bài toán nhận diện và định vị món ăn Việt Nam trong ngữ cảnh từ vựng mở*.
Thành viên: Trịnh Đắc Trường (B22DCKH130), Trần Văn Tuân (B22DCKH110).

Hệ thống 3 bước:

1. **VLM (Gemini)** nhìn ảnh, liệt kê món (trong 54 lớp) và viết caption hình thái.
2. **Detector Grounding DINO Swin-T + BERT** (fine-tune trên ViFood-54, có thí nghiệm giám sát LLM kiểu LLMDet) khoanh box cho từng tên món.
3. **Dinh dưỡng**: tra bảng `nutrition_vifood54.json` (đối chiếu Bảng thành phần thực phẩm Việt Nam) và ước lượng khẩu phần theo số miếng hoặc diện tích box.

## Kết quả chính (test ViFood-54: 414 ảnh, 54 lớp)

| Thí nghiệm | Chỉ số | Kết quả |
|---|---|---|
| B0 zero-shot (MM-Grounding-DINO, chưa fine-tune) | mAP | 0,084 |
| B1-EN-lr (chỉ OD, tên lớp tiếng Anh, lr đúng) | mAP | **0,543** |
| B3b-EN-lr (OD + caption hình thái) | Grounding câu L2, R@1 | **0,896** |
| Từ vựng mở 46 base / 8 novel | AP_novel | 0,071 → 0,556 (pseudo-box) → 0,608 (+SigLIP), trần 0,618 |
| G4: E2a (không LLM, 2 seed) / E2b (có LLM) | AP_novel | 0,219 · 0,225 / 0,236 — Δ +0,017, KTC 95% [−0,035; +0,060] |

Bảng số đầy đủ: `grounding_data/vifood54/EVAL_*.md`.

## Cấu trúc thư mục

```
llmdet-vifood/
├── scripts/vifood54/              # MÃ CỦA NHÓM — toàn bộ pipeline ViFood-54
│   ├── build_vifood54.py          #   CVAT → annotations/ (taxonomy 54 lớp, split train/val/test)
│   ├── taxonomy.json              #   định nghĩa 54 lớp, thuộc tính, base/novel
│   ├── make_en_data.py            #   bộ annotation tên lớp tiếng Anh (BERT uncased bỏ dấu)
│   ├── make_ov_split.py           #   split từ vựng mở 46/8, loại novel khỏi mọi giám sát
│   ├── build_groundingcap.py      #   dữ liệu G4 dùng chung cho E2a/E2b (D1′ + D2)
│   ├── captions/                  #   caption hình thái L1/L2, lint token BERT, caption mức ảnh (Qwen3-VL), verify_phrases
│   ├── crawl/                     #   thu và duyệt ảnh web 8 món novel (nguồn mở có giấy phép)
│   ├── weak/                      #   pseudo-box (teacher MM-GDINO Swin-L)
│   ├── baselines/                 #   mốc YOLO / RT-DETR
│   ├── colab/                     #   script chạy trên Colab (setup_colab.sh, run_groundingcap.sh, …)
│   ├── analyze_eval.py, eval_grounding.py, eval_ov.py   # đánh giá
│   └── fast_boot.py, cluster_boot.py, grounding_ci.py   # khoảng tin cậy bootstrap
├── llmdet_vietnamese_food/        # fork LLMDet (MMDetection 3.x) + demo
│   ├── configs/grounding_dino_swin_t_vifood54_*.py      # mỗi thí nghiệm một config (B1, B3b, B5, OV-*, E2a/E2b)
│   ├── mmdet/                     #   thư viện; nhóm sửa text_transformers.py, odvg.py, grounding_dino.py
│   ├── mmdet_train.py, mmdet_test.py
│   ├── app_vifood54.py            #   demo Gradio 5: nhận diện, tìm món, món mới, 54 món
│   ├── ui/                        #   giao diện demo: style.css, app.js, phông, danh sách ảnh cắt 54 món
│   ├── vifood54_core.py           #   lõi suy luận: detect / ground / detect_ov / Nutrition
│   ├── vifood54_vlm.py            #   bước Gemini
│   └── nutrition_vifood54.json    #   bảng dinh dưỡng (portion_estimator.py chỉ dùng cho demo ViFood-51 cũ)
├── grounding_data/vifood54/       # annotation đã dựng + báo cáo EVAL_*.md
├── sessions/                      # nhật ký phiên, kế hoạch, bàn giao, hình báo cáo
└── legacy/                        # mã giai đoạn ViFood-51 (tháng 9–10/2026), không còn dùng
```

Không có trong git (xem `.gitignore`): checkpoint `work_dirs/`, ảnh gốc, trọng số `huggingface/`, khóa API.

## Cài đặt

Môi trường đã dùng: Python 3.11, PyTorch 2.10, mmcv 2.2.0, transformers 4.57.1. Trên Colab:

```bash
bash scripts/vifood54/colab/setup_colab.sh
python scripts/download_weights.py      # bert-base-uncased, LLaVA-OneVision-Qwen2-0.5B (LLMDet), checkpoint Grounding DINO Swin-T
```

## Chạy

```bash
# dựng dữ liệu
python scripts/vifood54/build_vifood54.py
python scripts/vifood54/make_en_data.py
python scripts/vifood54/make_ov_split.py

# train / test một thí nghiệm
cd llmdet_vietnamese_food
python mmdet_train.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py
python mmdet_test.py <config> <checkpoint> --out preds.pkl
python ../scripts/vifood54/analyze_eval.py ...

# demo (cần checkpoint trong work_dirs/ và biến môi trường GEMINI_API_KEY)
python app_vifood54.py                  # http://localhost:7862
```

Hướng dẫn chi tiết từng bước: `scripts/vifood54/RUNBOOK_OV_PSEUDO.md`, `sessions/README.md`, `README_CAPTION_TRAIN.md`.

## Ghi nhận

Mã nền: [LLMDet](https://github.com/iSEE-Laboratory/LLMDet) (CVPR 2025) và [MMDetection](https://github.com/open-mmlab/mmdetection). Trọng số khởi tạo: MM-Grounding-DINO.
