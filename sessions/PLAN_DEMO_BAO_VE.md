# Kế hoạch cơ bản: output cuối cùng cho demo bảo vệ đồ án

Lập 26/11/2026. Chạy toàn bộ trên server 191 (1 × RTX 3090, ~11 GB VRAM trống, GPU dùng chung).
Khoảng **5 ngày làm việc, ~3–5 giờ GPU** (+3,5 h nếu phải train lại OV-S1-EN ở Bước 0). Không train lại B1 / B3b / B5; các việc đó chuyển vào "hướng phát triển".

## 1. Output cuối cùng

| # | Output | Dùng để |
|---|---|---|
| O1 | App demo `app_vifood54.py` chạy trên 191, **không bắt buộc internet** (Gemini là tùy chọn) | demo trực tiếp |
| O2 | Tab mới **"Món chưa từng học"**: cùng ảnh, trái = detector OV thuần, phải = + SigLIP gọi tên | điểm nhấn phần open-vocabulary |
| O3 | 12–15 ảnh demo đã chạy thử, kết quả lưu sẵn (cache Gemini + ảnh PNG kết quả) | khi lỗi mạng / GPU |
| O4 | Bảng số cuối cùng (tab "Kết quả thực nghiệm" + slide) | trả lời hội đồng |
| O5 | Video quay màn hình 3–5 phút | dự phòng cuối cùng |

**Cập nhật 26/11:** bỏ OV-S1 bản tiếng Việt cũ (`work_dirs/vifood54_ov_s1_od`). Mọi phần OV dùng **OV-S1-EN**.
Số 0,082 → 0,386 đo trên bản cũ, chỉ dùng để định hướng, **không** đưa vào slide; số chính thức đo lại ở Bước 1.

Kịch bản demo (thứ tự trình bày):
1. Mâm cơm nhiều món → nhận diện 54 món, khẩu phần, dinh dưỡng, cảnh báo dị ứng (đã có).
2. Câu tự nhiên "chén nước chấm bên trái" → khoanh đúng món (đã có, L2 R@1 0,83).
3. **Món chưa từng học** (bánh pía, nem chua, cơm tấm…): detector gọi sai thành bánh mì / bánh chưng / bún thịt nướng,
   bật SigLIP thì gọi đúng (mới).
4. Bảng kết quả: tập đóng, OV, vì sao loss LLM không giúp ở quy mô này.

## 2. Các bước

### Bước 0 — Có checkpoint OV-S1-EN trên 191 (trước ngày 1)

Hiện 191 không có `work_dirs/vifood54_ov_s1_od_en/` và chưa có `grounding_data/vifood54/annotations_ov_en/`.

| Đường | Việc | GPU |
|---|---|---|
| A (ưu tiên) | chép `best_coco_bbox_mAP_iter_14000.pth` (704 MB) từ máy Trường vào `llmdet_vietnamese_food/work_dirs/vifood54_ov_s1_od_en/`; chạy `python scripts/vifood54/make_ov_split.py --en` (CPU) | 0 |
| B | `python scripts/vifood54/make_ov_split.py --en` rồi `bash scripts/vifood54/run_ov_en.sh s1` trong tmux `training`, chạy qua đêm. **Giữ nguyên config** (không sửa LR) để hàng OV-S1-EN / OV-W-EN trong `EVAL_OV_EN.md` vẫn so được | ~3,5 h |

Xong khi: `bash scripts/vifood54/run_ov_en.sh eval` (hoặc `mmdet_test.py` với config OV test EN) cho lại AP_novel ≈ 0,090
của `EVAL_OV_EN.md` (đường A), hoặc cho mốc mới (đường B, thay số 0,090 trong bảng).

### Bước 1 — Chốt số đo SigLIP chấm lại tên (ngày 1, ~1 h GPU)

Script có sẵn: `scripts/vifood54/ov_siglip_rescore.py` (đường dẫn đang ghi cứng, cần thêm tham số dòng lệnh).

1. Thêm tham số: `--gt --pred --ov --topb --pad --mode {replace,novel,mix} --out`.
2. **Tập đóng**: chạy trên `work_dirs/vifood54_en_test_b3b/preds.pkl` và preds val tương ứng (cần sinh preds val của
   B3b-EN: `mmdet_test.py` với `instances_val.json`, ~3 phút).
3. **OV**: chạy trên preds test / val của **OV-S1-EN** (Bước 0). Bản tiếng Việt cũ cho 0,082 → 0,386; đây chỉ là định hướng.
4. Chọn `topb`, `pad`, trọng số trộn **trên val**, với OV chỉ dùng lớp base của val. Test chạy một lần.
5. Bootstrap ghép cặp (dùng lại hàm trong `analyze_eval.py` / `eval_ov.py`) → `grounding_data/vifood54/EVAL_SIGLIP_RESCORE.md`.

Cổng:
- B3b-EN + SigLIP hơn B3b-EN (CI của Δ không chứa 0) → bật SigLIP **mặc định** ở tab "Nhận diện 54 món".
- Không hơn → tab 54 món giữ B3b-EN như cũ; SigLIP chỉ dùng ở tab "Món chưa từng học".

### Bước 2 — Đưa SigLIP vào demo (ngày 2–3, chủ yếu viết code)

`vifood54_core.py`:
- `load_siglip()` nạp 1 lần, fp16 (~2 GB VRAM); văn bản 54 lớp = tên EN + `visual.definition` (như lúc đo).
- `rescore(img, items_or_raw_boxes, mode)`: cắt crop (đệm như Bước 1), trả lại tên + điểm mới; giữ cả tên cũ để
  hiển thị so sánh.
- `detect()` nhận cờ `siglip=True/False`.

`app_vifood54.py`:
- Tab 54 món: ô chọn "Gọi tên bằng SigLIP" (mặc định theo cổng Bước 1).
- Tab mới "Món chưa từng học": mô hình OV-S1-EN, prompt 54 tên tiếng Anh; 2 ảnh cạnh nhau + bảng "detector gọi là /
  SigLIP gọi là"; ghi rõ 8 lớp novel không có box nào lúc train.
- Đo VRAM khi nạp cùng lúc B3b-EN + OV-S1-EN + SigLIP (dự kiến < 6 GB). Nếu thiếu: chỉ nạp mô hình khi tab được dùng.

Xong khi: chạy được cả 4 tab trên 6 ảnh trong `demo_examples_vifood54.json` + 3 ảnh novel, không lỗi.

### Bước 3 — Bỏ phụ thuộc vào Gemini lúc bảo vệ (ngày 3)

Gemini đã từng hết quota (429) giữa chừng ngày 13/11.
- `vifood54_vlm.py`: cache hiện chỉ trong RAM (`_CACHE = {}`) → ghi ra đĩa (`work_dirs/vlm_cache.json`), nạp lại khi
  khởi động.
- Chạy trước Gemini cho toàn bộ ảnh demo → cache đầy đủ.
- Khi Gemini lỗi: hiện tại rơi về prompt 54 lớp; thêm SigLIP chấm lại tên trong nhánh này để kết quả không tụt.
- Ghi rõ trên giao diện nguồn của kết quả: "Gemini" / "Gemini (cache)" / "không có Gemini".

### Bước 4 — Bộ ảnh demo và kết quả lưu sẵn (ngày 4)

| Nhóm | Số ảnh | Nguồn | Mục đích |
|---|---|---|---|
| Mâm nhiều món | 3–4 | test (chưa train) | dinh dưỡng, nhiều box |
| Cặp dễ nhầm (chưng/tét, Quảng/cao lầu) | 2 | test | nói thật về giới hạn |
| Món novel | 3–4 | test, 8 lớp novel | tab "Món chưa từng học" |
| Câu tự nhiên | 2 | test | tìm món theo câu |
| Ảnh chụp thật (điện thoại, quán / nhà) | 2–3 | chụp mới | thuyết phục hội đồng: không phải ảnh trong bộ dữ liệu |

- Chỉ chọn ảnh từ **test** hoặc ảnh mới; ghi nguồn từng ảnh.
- Lưu ảnh kết quả PNG + JSON (box, tên, điểm) vào `share/demo_bao_ve/`.
- Không chọn riêng ảnh đẹp nhất: mỗi nhóm có ít nhất 1 ảnh mô hình sai một phần, để trả lời câu hỏi về giới hạn.

### Bước 5 — Số liệu, tổng duyệt, video (ngày 5)

- Tab "Kết quả thực nghiệm" (`RESULTS_MD`) cập nhật bảng cuối:

  | Nhóm | Hàng | Nguồn |
  |---|---|---|
  | Tập đóng | B0, B1-EN, B3b-EN, B5b, B3b-EN + SigLIP | `EVAL_EN*.md`, `EVAL_SIGLIP_RESCORE.md` |
  | Câu tự nhiên | B1-EN, B3b-EN, B5b (L2 R@1) | `EVAL_GROUNDING_EN*.md` |
  | OV | B0-EN, OV-S1-EN, OV-W-EN, OV-S1-EN + SigLIP, trần B3b-EN* | `EVAL_OV*.md`, `EVAL_SIGLIP_RESCORE.md` |
  | Hệ thống | prompt full54 / Gemini / oracle | `EVAL_VLM_PROMPT_VARIANTS.md` |

- Câu trả lời soạn sẵn cho câu hỏi khó (ghi vào slide phụ):
  - "LLM có giúp không?" → B5b ≈ B3b-EN (Δ +0,002, CI chứa 0); phân rã lỗi cho thấy điểm mất ở gọi tên; loss LLM không
    nhắm vào đó; paper dùng >1 triệu ảnh. Ghi thêm phát hiện `auto_scale_lr` làm LR thực thấp 8–16 lần (hướng phát triển).
  - "SigLIP có phải gian lận OV không?" → không dùng box / ảnh novel nào của ViFood; chỉ tên + định nghĩa văn bản;
    SigLIP pretrain trên web (cùng họ ViLD-ensemble / F-VLM).
- Tổng duyệt 2 lần trên 191, bấm giờ.
- Quay video màn hình toàn bộ kịch bản.

## 3. Ngày bảo vệ — checklist

```bash
cd /mnt/atin_t2/tuan/SoPSoP/llmdet_vietnamese_food
nvidia-smi --query-gpu=memory.used --format=csv     # cần còn >= 6 GB
tmux new -d -s demo 'python app_vifood54.py 2>&1 | tee work_dirs/app_demo.log'   # http://192.168.1.191:7862
```

- Mở trước app 15 phút, chạy 1 ảnh để nạp mô hình (lần đầu chậm).
- Thứ tự dự phòng: app trực tiếp → kết quả lưu sẵn trong `share/demo_bao_ve/` → video.
- Nếu trình bày ngoài mạng LAN của công ty: kiểm tra trước đường truy cập vào 191, hoặc chỉ dùng kết quả lưu sẵn + video.

## 4. Chỉ làm nếu còn thời gian (không cần cho demo)

| Việc | GPU | Lợi ích |
|---|---|---|
| Pseudo-box chọn bằng SigLIP + train OV-S1P → **đã lập plan riêng: `PLAN_OV_PSEUDO_BOX.md`** | ~4 h, 1 đêm | detector tự gọi đúng tên novel; thêm 1 hàng bảng OV |
| Tắt `auto_scale_lr`, train lại B1 (+B3b) | ~6 h, 1–2 đêm | có thể tăng tập đóng; chưa chắc |
| Linear probe SigLIP trên crop train (tập đóng) | ~1 h | có thể hơn zero-shot ở 46 lớp base |

## 5. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| GPU 191 bị người khác chiếm lúc bảo vệ | kiểm VRAM trước; kết quả lưu sẵn; video |
| Gemini hết quota / mất mạng | cache trên đĩa; nhánh không Gemini có SigLIP |
| SigLIP không tăng ở tập đóng | vẫn dùng cho tab OV |
| SigLIP trên OV-S1-EN tăng ít hơn bản cũ | tab OV vẫn chạy; báo đúng số đo lại; bản cũ không dùng làm số chính thức |
| Không lấy được checkpoint OV-S1-EN | đường B: train lại 1 đêm |
