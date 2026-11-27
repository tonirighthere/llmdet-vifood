# 2026-11-21 · VinaFood21 + caption tiếng Anh cho bước 0 (căn projector đúng miền)

## Mục tiêu

Tạo bộ cặp **ảnh món Việt + caption tiếng Anh mô tả đơn giản** để chạy **bước 0** trước B5: detector và Qwen2 đứng yên,
chỉ học projector. Vai trò giống LCS-558K trong LLaVA/LLMDet, nhưng đúng miền đồ ăn Việt. Sau đó mới tới bước 1
(`b5_align_en`, căn trên ViFood) và bước 2 (B5-EN v2).

## Nguồn dữ liệu

- VinaFood21 (UIT, RIVF 2021, arXiv 2108.02929): 21 món Việt. Paper ghi 13.950 ảnh, nhưng chia 10.044 train / 6.682 test
  (= 16.726 ảnh). Các repo môn DS201 cũng thấy 16.726.
- Repo chính thức `nguyenvd-uit/uit-together-dataset` đã 404. Bản dùng: file Google Drive `VinaFood21.zip` (2,5 GB),
  id `1UpZOf0XlwvB4rKpyZ35iwTA8oWHqDBbR`. Đây là bản phân phát cho môn DS201 của UIT, được nhiều repo bài tập dùng
  (vd. `Alice0602/DS201_Lab2/data.py`, `JH111334/DS201-Assignment`). Không phải nguồn chính thức.
- Giấy phép: chưa thấy ghi. Chỉ dùng cho nghiên cứu trong luận văn, ghi trích dẫn paper; không phát hành lại công khai.

## Cần bao nhiêu ảnh

- LCS-558K dùng để học projector **từ đầu**. Ở đây projector (~1M tham số) đã căn sẵn (`mm_projector2.bin`), chỉ cần
  **kéo về miền đồ ăn** và theo đặc trưng encoder đã fine-tune.
- Bước 1 trên ViFood dùng 4.000 mẫu. Mục tiêu bước 0: **≥ 10.000 cặp**, khoảng 3–4 lần tập train ViFood, đủ 1 epoch
  không lặp.
- Dùng **toàn bộ VinaFood21** (cả train và test, vì không đánh giá trên VinaFood21), sau khi loại:
  - ảnh hỏng hoặc quá nhỏ (cạnh ngắn < 200 px);
  - ảnh trùng hoặc gần trùng với **bất kỳ ảnh ViFood54 nào** (dHash, Hamming ≤ 6), để val/test ViFood sạch;
  - ảnh trùng nhau bên trong VinaFood21.
- Dự kiến còn khoảng 15–16K cặp.

## Caption

- Model: LLaVA-OneVision 7B, 4-bit (đã có ở `huggingface/`), greedy, `max_new_tokens=120`, batch theo VRAM trống,
  tự chia đôi khi OOM (như `caption_v2.py`).
- Prompt có **tên món đúng** (từ thư mục lớp) để không gọi sai tên. Yêu cầu 2–3 câu, 30–80 từ, câu đầu nêu tên món;
  chỉ tả thứ nhìn thấy (thành phần, màu, đồ đựng, cách bày); cấm vị, mùi, nhiệt độ, cảm xúc. Không có câu ví dụ trong
  prompt, để model không chép.
- Không kiểm chứng bằng Gemma (yêu cầu "describe đơn giản"). Chỉ kiểm tra bằng CPU, sai thì sinh lại tối đa 2 lần
  (lần sau có lấy mẫu):
  - có tên món;
  - độ dài nằm trong khoảng;
  - không có từ cấm;
  - không lặp câu.

  Vẫn sai thì đánh dấu `ok=false` (giữ lại, người dùng tự lọc).
- Cache theo ảnh, nên dừng hoặc chạy tiếp được.

## Đầu ra (`grounding_data/vinafood21_cap/`)

| file | nội dung |
|---|---|
| `images/<lớp>/<file>` | ảnh đã lọc (giữ cấu trúc thư mục lớp) |
| `captions_en.jsonl` | `{filename, dish_folder, dish_en, src_split, width, height, caption, ok, attempts}` |
| `classes.json` | thư mục lớp → tên tiếng Anh → lớp ViFood54 tương ứng (nếu có) |
| `filter_report.json` | số ảnh bị loại theo từng lý do, danh sách ảnh trùng ViFood |
| `README.md` | nguồn, trích dẫn, cách sinh, thống kê, cách dùng cho bước 0 |
| `make_vinafood21_captions.py` | script sinh (bản sao) |

Zip để bàn giao: `share/vinafood21_cap_en.zip`, kèm `SHA256SUMS`.

## Thời gian ước tính

Cần chạy thử 100 ảnh để đo. Dự kiến 2–4 s/ảnh, tức 9–18 giờ GPU cho khoảng 16K ảnh. GPU dùng chung; việc sinh caption v3
(ViFood) đang tạm dừng, nên hai job không chạy cùng lúc.

## Việc của người nhận (ngoài phạm vi lần này)

Viết dataset/config bước 0: chỉ loss caption ảnh, `freeze_detector=True`, đóng băng cả LoRA, prompt BERT là 54 tên lớp
ViFood (encoder Grounding DINO phụ thuộc chữ), không có box. So sánh B5 v2 có và không có bước 0.

## Cập nhật 21/11 tối: những gì đã chạy

- **Tải:** `external/vinafood21/raw/VinaFood21.zip` (2,7 GB, 21 lớp, 16.726 ảnh). README của bộ chỉ yêu cầu trích dẫn paper.
- **Loại 7 lớp trùng tên ViFood54** (yêu cầu của người dùng):
  - trùng hẳn: bánh căn, bánh tét;
  - tên chứa một lớp ViFood54 nhìn thấy được: bánh mì chảo, bánh tráng trộn, canh khoai mỡ, canh khổ qua, gỏi gà.
  - Còn **14 lớp**. Vài lớp gần về hình thức nhưng khác tên vẫn giữ (bánh ướt ~ bánh cuốn, bánh ú ~ bánh giò,
    gà nướng ~ gà quay, bánh hỏi ~ bún tươi, tàu hũ ~ món tráng miệng). Chi tiết trong `classes.json`.
- **Lọc** 11.767 ảnh của 14 lớp:

  | lý do | số ảnh |
  |---|---|
  | **ảnh đen trắng** (bộ có 1.956 bản `gray_*`, bản xám của ảnh gốc) | 1.956 |
  | cạnh < 200 px | 93 |
  | trùng / gần trùng ảnh ViFood54 (dHash ≤ 6) | 21 |
  | trùng nội bộ | 265 |

- **Số lượng:** ban đầu chọn 350 ảnh/lớp (4.831 ảnh). Theo yêu cầu, cắt còn **1.000 ảnh (71–72/lớp)**, lấy ngẫu nhiên.
  Danh sách 4.831 ảnh để ở `external/vinafood21/manifest_all4831.jsonl.bak`, dùng khi cần mở rộng.
- **Caption:** chạy thử 24 ảnh thì chỉ 33% đạt, vì LLaVA 7B chêm vị, đoán mò và đánh giá ("fresh and appetizing",
  "possibly soy sauce"), và viết dài nên bị cụt. Đổi sang **làm sạch** (`clean_caption`):
  - bỏ câu có từ cấm;
  - cắt các mệnh đề "possibly / adding…";
  - xóa tính từ cảm tính;
  - bỏ câu cụt.

  Chỉ sinh lại khi vẫn lỗi. Nếu chỉ thiếu câu nêu tên món thì thêm "A <tên> is shown." vào đầu. Lưu cả
  `caption_raw` để đối chiếu.
- **Chạy:** tmux `training:vf21`, script `scripts/vifood54/run_vinafood21_caption.sh`, log
  `llmdet_vietnamese_food/work_dirs/vinafood21_caption.log`. Xong thì tự chạy `stats` và `pack`
  (→ `share/vinafood21_cap_en.zip` + `.sha256`).
