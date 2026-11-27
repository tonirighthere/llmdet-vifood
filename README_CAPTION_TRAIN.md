# 🍜 ViFood-54: Dataset Train Phục Vụ Sinh Caption (Caption v3)

Gói dữ liệu này được tinh giản **chỉ gồm tập train (3,138 ảnh)** và các file annotation, nhãn, script cần thiết nhất để chạy quy trình sinh caption (LLaVA-OV 7B + Gemma 12B).

---

## 📂 1. Cấu trúc tập tin sau khi giải nén

Giải nén trực tiếp tại **thư mục gốc của repository**:
```bash
unzip vifood54_train_for_caption.zip
```

Cấu trúc gồm có:
* **Ảnh train (3,138 ảnh):**
  * `vifood_2999_extracted/`: 1,860 ảnh món ăn
  * `grounding_data/vifood54/images/vifood/`: 1,278 ảnh món ăn
* **Annotations:**
  * `grounding_data/vifood54/annotations_en/train_od.jsonl`: 3,138 dòng, mỗi dòng chứa box và nhãn của từng món ăn trong ảnh train.
  * `grounding_data/vifood54/annotations_en/label_map.json`: Bảng id và nhãn 54 lớp tiếng Anh.
  * `grounding_data/vifood54/annotations_en/taxonomy.json`: Định nghĩa và mô tả chuẩn hóa 54 lớp.
  * `grounding_data/vifood54/annotations_en/translations_vi_en.json`: Bảng dịch song ngữ Việt - Anh.
  * Bản tiếng Việt tương ứng trong `grounding_data/vifood54/annotations/`.
* **Mã nguồn sinh caption:**
  * `scripts/vifood54/captions/caption_v2.py`: Lõi xử lý 4 bước sinh caption (describe, verify, compose, rewrite, translate).
  * `scripts/vifood54/run_caption_v2.sh`: Shell script chạy tự động toàn bộ pipeline.

---

## 🚀 2. Hướng dẫn chạy sinh Caption

Quy trình sử dụng 2 mô hình Vision-Language (VLM):
1. **Mô tả (M1):** LLaVA-OneVision 7B (`llava-hf/llava-onevision-qwen2-7b-ov-hf`)
2. **Kiểm chứng & Viết lại (M2):** Gemma 12B (`google/gemma-4-12B-it` hoặc `google/gemma-2-9b-it`)

### Cách 1: Chạy toàn bộ pipeline tự động
```bash
# Thiết lập đường dẫn model nếu đã tải về máy, hoặc để mặc định tải từ HuggingFace
export M1=/path/to/llava-onevision-qwen2-7b-ov-hf
export M2=/path/to/gemma-4-12B-it

bash scripts/vifood54/run_caption_v2.sh
```

### Cách 2: Chạy từng bước độc lập
```bash
# Bước 1: VLM mô tả chi tiết từng món và bối cảnh (thử nghiệm trước 50 ảnh)
python scripts/vifood54/captions/caption_v2.py describe --model $M1 --load-4bit --limit 50

# Bước 2: Model Gemma kiểm chứng lại từng cụm chi tiết
python scripts/vifood54/captions/caption_v2.py verify --model $M2 --load-4bit

# Bước 3: Ghép câu theo mẫu cấu trúc từ nhãn GT + chi tiết đã duyệt
python scripts/vifood54/captions/caption_v2.py compose

# Bước 4: Viết lại thành đoạn văn tự nhiên (rewrite)
python scripts/vifood54/captions/caption_v2.py rewrite --model $M2 --load-4bit

# Bước 5: Chép vào annotations_en/vlm_captions.jsonl
python scripts/vifood54/captions/caption_v2.py translate --skip
```

---

## 🔍 3. Kiểm tra tính toàn vẹn của dữ liệu
Sau khi giải nén, chạy lệnh sau từ root repo để kiểm tra:
```bash
python3 -c "import json,os;fs=[json.loads(l)['filename'] for l in open('grounding_data/vifood54/annotations_en/train_od.jsonl')];m=[f for f in fs if not os.path.exists(f)];print('Tổng train:', len(fs), '| Thiếu:', len(m))"
```
Kết quả mong đợi: `Tổng train: 3138 | Thiếu: 0`.
