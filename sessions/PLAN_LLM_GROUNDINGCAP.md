# Kế hoạch sửa nhánh LLM theo đúng thiết kế LLMDet: "ViFood-GroundingCap" (08/12/2026)

Làm **sau** khi xong 9 góp ý GVHD (`PLAN_TRIENKHAI_GVHD.md`). Đây là thí nghiệm mới, ghi trong báo cáo là
"kiểm tra nhánh LLM trong thiết lập giống bài báo", không thay kết quả đã có.

## 1. Vấn đề cần sửa (đối chiếu bài báo: Bảng 1, Hình 2, mục 3, Bảng 7–8)

| # | Bài báo | Đồ án hiện tại | Hệ quả |
|---|---|---|---|
| L1 | Caption dài sinh **chỉ từ ảnh** (Qwen2-VL-72B, prompt Hình 2) | Caption sinh **có box GT + nhãn** (Qwen3-VL-32B nhận box từng món; 76% caption có từ vị trí suy từ box) | LLM đoán caption dễ (loss ảnh 3,04 → 0,47) mà không cần đặc trưng ảnh |
| L2 | Có **nhánh LCS**: ảnh không box → tách cụm danh từ → MM-GDINO **Swin-L** khoanh pseudo-box → grounding text là các cụm | **Không có** nhánh này; mọi thí nghiệm có LLM chạy trên dữ liệu mà mọi khái niệm đã có box | LLM không có "khái niệm thiếu box" để giúp; bỏ LCS trong bài báo: AP −1,7, APr −4,9 |
| L3 | Caption vùng = cụm grounding (đa dạng, hàng nghìn khái niệm) | Caption vùng = 54 tên món, lặp lại | L_lm^region trùng hoàn toàn L_align |

Không phải lệch: đóng băng Swin-T + neck và đưa p5 + p4 vào LLM là theo config chính thức của LLMDet;
projector khởi tạo từ `mm_projector2.bin` (Step 1 của LLMDet).

## 2. Dữ liệu mới

### D1 — nhánh "có box người vẽ" (giống COCO/V3Det của bài báo)
- Ảnh: 3.138 ảnh train ViFood-54 (không đổi), box + 54 tên + nhãn âm (không đổi).
- **Caption mới**: sinh lại **chỉ từ ảnh** (mục 3).
- **Caption vùng mới**: với mỗi box GT, nếu một cụm mô tả của Qwen được teacher khoanh trùng box đó (IoU ≥ 0,5) thì
  dùng cụm mô tả làm caption vùng ("a tray of yellow folded crepes with herbs"), không thì dùng tên món.

### D2 — nhánh LCS cho món Việt
- **Ảnh crawl theo tên món**, mỗi thư mục = một món (= nhãn mức ảnh):
  - bắt buộc: 8 lớp novel, 150–300 ảnh/lớp (≈ 1.500–2.500 ảnh);
  - tùy chọn: 13 lớp hiếm, 100 ảnh/lớp.
- Nguồn: tìm ảnh theo tên Việt + tên Anh; bộ dữ liệu công khai có lớp trùng (VinaFood21 — kiểm tra license);
  ghi nguồn từng ảnh vào `crawl_manifest.csv`.
- Lọc: dHash trùng với **mọi** ảnh train/val/test ViFood-54 (bắt buộc), ảnh không phải món ăn, ảnh ghép/collage,
  ảnh nhiều chữ quảng cáo; soát tay nhanh 10% mỗi lớp.
- **100 ảnh crawl được gán box tay** (để đo precision/recall pseudo-box; không dùng để train, không dùng để chọn
  ngưỡng).
- Caption chỉ từ ảnh (+ gợi ý nhãn mức ảnh, xem biến thể B) → cụm → pseudo-box (mục 4).

### Giao thức OV cho thí nghiệm này (sạch hơn OV-S1P)
- 8 lớp novel: **bỏ hẳn 588 ảnh train có món novel** khỏi D1 (không chỉ giấu box). Món novel chỉ đến từ D2 (ảnh crawl).
- Test: 414 ảnh test như cũ (175 box novel) + tập test món mới (đề xuất 2) khi có.
- Lý do: ở lr đúng, OV-S1P-EN-lr đã đạt 0,556 so với trần 0,593 (còn 0,037), không đủ chỗ để thấy tác dụng của LLM.

## 3. Sinh caption

| Bước | Chi tiết |
|---|---|
| Prompt | Dựa trên Hình 2 của bài báo, chuyển sang món ăn. Output JSON: `dishes[]` (mỗi món: `phrase` mô tả ngắn, `container`, `colors`, `components`, `shape_arrangement`), `scene` (bề mặt, dụng cụ, nền), `caption` (đoạn văn ~100–120 từ). Cấm suy đoán, hương vị, nguồn gốc |
| Biến thể | **A**: chỉ ảnh (đúng bài báo). **B**: ảnh + "Ảnh này có: <tên món mức ảnh>" (hợp lệ trong giám sát yếu; giúp Qwen không gọi sai tên món Việt) |
| Pilot | 100 ảnh (50 D1 + 50 D2) × 2 biến thể; soát tay |
| Cổng pilot (ghi trước) | Tỉ lệ chi tiết bị Gemma bác ≤ 10%; gọi sai tên món ≤ 5% (B) ; ≥ 90% mục `dishes` có `phrase` dùng được. Chọn A nếu đạt, không thì B; cả hai trượt → dừng, giữ caption cũ |
| Hậu xử lý (theo bài báo) | Xóa câu có từ suy đoán (indicating, suggesting, possibly, likely…); loại caption lặp/rỗng; sinh lại nếu < 100 token; Gemma-4-12B kiểm chứng như cũ |
| Mô hình | Qwen3-VL-32B-Instruct qua vLLM (BF16 ~65 GB). Dự phòng: Qwen3-VL-8B (chất lượng thấp hơn, ghi rõ) |

## 4. Cụm → pseudo-box (chỉ D2) và caption vùng (D1)

1. Cụm: lấy `dishes[].phrase` + noun chunks (spaCy `en_core_web_sm`) từ `caption`; chuẩn hóa, bỏ cụm quá chung
   ("the image", "background").
2. Teacher: **MM-GDINO Swin-L** zero-shot với prompt = các cụm của ảnh; giữ box điểm ≥ ngưỡng đặt trước (0,3);
   **bỏ ảnh có < 3 box** (như bài báo).
3. Gán tên món: box món chính (cụm dish có điểm cao nhất, không trùng món khác) nhận tên từ nhãn mức ảnh
   (logic `make_pseudo_boxes.py` bản gốc, không lọc SigLIP).
4. Đo P/R trên 100 ảnh gán tay. **Cổng**: P ≥ 0,6 và R ≥ 0,5 cho box món (ngang bản gốc OV-S1P: 0,619 / 0,606).
5. D1: khớp box teacher của các `phrase` với box GT (IoU ≥ 0,5) để lấy caption vùng.

## 5. Ma trận thí nghiệm (learning rate đúng, 16.000 vòng, chọn checkpoint theo val, chấm test một lần)

| Mã | Dữ liệu | LLM | Khởi tạo | So với | Câu hỏi |
|---|---|---|---|---|---|
| E1a | D1 (tên + nhãn âm) | không | MM-GDINO | — | = **B1-EN-lr16k** (dùng lại, không chạy thêm) |
| E1b | D1 + caption mới + caption vùng mới | **có** (căn chỉnh 2k, khóa LoRA → 16k) | MM-GDINO | E1a | Caption chỉ từ ảnh + caption vùng giàu hơn có làm LLM giúp ở tập đóng? |
| E2a | D1 bỏ 588 ảnh novel + D2 (pseudo-box từ cụm) | không | MM-GDINO | OV-S1-EN-lr, OV-S1P-EN-lr | Nhánh LCS một mình đạt bao nhiêu khi món novel chỉ có ảnh crawl? |
| E2b | như E2a + caption + caption vùng | **có** | MM-GDINO | **E2a** | **Câu hỏi chính của bài báo: LCS + LLM có hơn LCS?** |

**Quy tắc chấp nhận (ghi trước):** E2b − E2a: Δ AP_novel ≥ +0,02 và CI 95% (bootstrap 1.000, Δ thực tế) không chứa 0;
hoặc Δ L2 R@1 ≥ +0,02 có CI không chứa 0. E1b − E1a: báo cáo như kiểm tra phụ.

**Dự đoán (ghi trước):** E1b − E1a: mAP ±0,01. E2a: AP_novel 0,25–0,45. E2b − E2a: 0 đến +0,04
(chỗ duy nhất bài báo dự báo LLM có lợi).

## 6. Hạ tầng và ngân sách

| Việc | Máy | Thời gian (ước) | Unit Colab (ước) |
|---|---|---|---|
| Crawl, lọc dHash, soát tay, gán box 100 ảnh | CPU (máy cá nhân) | 2–3 ngày công | 0 |
| Pilot caption 200 lượt | Colab **A100 80 GB** | ~1 h | ~8 |
| Caption đầy đủ (~3.100 + ~2.500 ảnh) | Colab **A100 80 GB** (dự phòng G4 96 GB nếu chạy thử ổn) | 4–8 h | 30–60 |
| Gemma kiểm chứng + tách cụm | Colab **L4** | 3–5 h | 5–9 |
| Teacher MM-GDINO Swin-L | Colab **L4** | ~1–2 h | ~3 |
| E2a (không LLM) | Colab **L4** / **A100** / **191** | 5 h L4 · 3 h A100 | 9–16 |
| E1b, E2b (có LLM, 2k + 16k) | **191** hoặc Colab **A100** (L4 có thể quá 24 h) | ~10–14 h A100 mỗi run | 55–75 mỗi run |
| Đánh giá + CI | CPU | vài giờ | 0 |
| **Tổng** | | ~1,5–2 tuần lịch | **~165–230** (dư trong 500) |

Cần thêm: checkpoint **MM-GDINO Swin-L** (model zoo OpenMMLab), Qwen3-VL-32B và Gemma-4-12B (Hugging Face), spaCy model.

## 7. Code cần viết

| File | Việc |
|---|---|
| `scripts/vifood54/crawl/clean_crawl.py` | dHash so với toàn bộ ViFood-54, lọc kích thước/ảnh ghép, `crawl_manifest.csv`, tạo nhãn mức ảnh |
| `scripts/vifood54/captions/gen_caption_imgonly.py` | vLLM batch, prompt A/B, JSON, hậu xử lý theo bài báo, cache theo ảnh |
| `scripts/vifood54/weak/phrase_pseudo_box.py` | tách cụm, teacher Swin-L, gán tên món, bỏ ảnh < 3 box, báo cáo P/R |
| `scripts/vifood54/build_groundingcap.py` | ghép D1 + D2 → ODVG (grounding text, box, `conversations`, caption vùng); tạo split OV bỏ 588 ảnh novel |
| config E1b, E2a, E2b + `run_groundingcap.sh` | lr đúng, `AUTO_RESUME`, `LR_WD` cho Colab |

## 8. Thứ tự và cổng dừng

| Bước | Việc | Cổng |
|---|---|---|
| G4.0 | Chốt danh sách món, nguồn ảnh, prompt, ngưỡng (ghi vào file này) | — |
| G4.1 | Crawl + lọc + gán box 100 ảnh | ≥ 120 ảnh sạch mỗi lớp novel |
| G4.2 | Pilot caption A/B | cổng pilot (mục 3) |
| G4.3 | Caption đầy đủ + kiểm chứng | tỉ lệ bị bác ≤ 10% |
| G4.4 | Cụm → pseudo-box + đo P/R | P ≥ 0,6, R ≥ 0,5 |
| G4.5 | E2a, rồi E2b (và E1b nếu còn GPU) | — |
| G4.6 | Đánh giá, CI, viết vào báo cáo (mục "Kiểm tra nhánh LLM trong thiết lập giống bài báo") | quy tắc chấp nhận |
