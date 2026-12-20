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

---

## 9. Quyết định G4.0 (14/12/2026, chốt trước khi có dữ liệu)

Các quyết định dưới đây thay phần tương ứng ở mục 2–6 khi mâu thuẫn. Ghi trước khi thu ảnh và trước mọi kết quả.

| # | Quyết định | Lý do / hệ quả |
|---|---|---|
| Q1 | **D2: nhóm tự thu ảnh web** cho đủ 8 lớp novel (không dùng VinaFood21: license chưa rõ, không phủ đủ 8 lớp) | Hướng dẫn thu: `sessions/HUONG_DAN_THU_ANH_G4.md`; lọc: `scripts/vifood54/crawl/clean_crawl.py` |
| Q2 | **D1 giữ caption VLM cũ** (`captions_v2/full_Qwen3_VL_32B`, sinh có box) — không sinh lại | Lệch L1 **vẫn còn ở D1**; báo cáo phải ghi rõ. Vì mục đích của E1b là đo caption mới chỉ từ ảnh, **E1b bỏ** |
| Q3 | **D2 bắt buộc có caption mới chỉ từ ảnh** (ảnh crawl chưa có caption nào): biến thể B (ảnh + "Ảnh này có: <tên món>"), **Qwen3-VL-8B-FP8 trên L4** (`caption_qwen.sh` với `ALLOW_8B=1`) | Nhánh LCS cần cụm danh từ từ caption; ở D2 lệch L1 tự nhiên được sửa (ảnh không có box để đưa vào prompt). Ghi rõ dùng 8B |
| Q4 | **Mọi bước GPU chạy trên Colab L4** (caption 8B, Gemma kiểm chứng, teacher Swin-L, E2a, E2b) | E2b trên L4 có thể > 20 h → chạy bằng ô code (không dùng terminal), checkpoint mỗi 2.000 vòng lên Drive, `AUTO_RESUME`; tách 2 phiên nếu cần |
| Q5 | Ma trận thí nghiệm còn **E2a (LCS, không LLM)** và **E2b (LCS + LLM)**; mốc: OV-S1-EN-lr, OV-S1P-EN-lr, OV-S1P-gốc-EN-lr; trần B1-EN-lr* (0,618) | Quy tắc chấp nhận E2b − E2a giữ nguyên (mục 5) |
| Q6 | Lý do giao thức "bỏ 588 ảnh novel" cập nhật theo số mới: OV-S1P-EN-lr 0,556 so với trần 0,618 (chênh 0,062, CI −0,097 … −0,023) | Còn chỗ cho LLM, nhưng bỏ 588 ảnh vẫn giữ để món novel chỉ đến từ D2 (sạch hơn) |
| Q7 | Ngưỡng lọc ảnh (không dò): cạnh ngắn ≥ 200 px; dHash Hamming ≤ 6 so với **mọi** ảnh ViFood-54 (train/val/test) và trong nội bộ D2; độ bão hòa TB ≥ 20 (bỏ ảnh đen trắng) | Như quy trình VinaFood21 đã dùng (`vinafood21_captions.py`) |
| Q8 | Cổng G4.1: ≥ 120 ảnh sạch mỗi lớp novel sau lọc; nếu một lớp < 120 → thu thêm, không hạ cổng | 8 lớp: bánh giò, bánh pía, cao lầu, cơm tấm, nem chua, súp cua, ốc, quẩy |
| Q9 | 100 ảnh crawl gán box tay (≈ 12–13 ảnh/lớp, chọn ngẫu nhiên seed 0 **sau** khi lọc) chỉ để đo P/R pseudo-box | Không dùng để train, không dùng để chọn ngưỡng |

**Ngân sách điều chỉnh (L4 ≈ 1,7–2 unit/h):** caption 8B cho ~2.000 ảnh ~2 h (~4 unit); Gemma + tách cụm ~3 h (~6);
teacher Swin-L ~1,5 h (~3); E2a ~5 h (~10); E2b ~16–22 h (~35–45). **Tổng ~60–70 unit.**

### 9.1. Sửa đổi 15/12/2026 (trước khi có bất kỳ caption hay kết quả mới nào)

Lý do: Colab cấp được A100 → làm đủ thiết kế gốc, sửa cả L1–L3 thay vì chỉ L2.

| # | Thay | Bằng |
|---|---|---|
| Q2' | Q2 (D1 giữ caption cũ, bỏ E1b) | **D1 sinh lại caption chỉ từ ảnh** bằng Qwen3-VL-32B BF16 (A100 80 GB) theo mục 3 gốc: pilot 100 ảnh × A/B → chọn biến thể theo cổng pilot → chạy đủ 3.138 ảnh. **E1b khôi phục** (chạy nếu còn GPU sau E2a/E2b) |
| Q3' | Q3 (D2 dùng Qwen3-VL-8B trên L4) | D2 dùng **cùng mô hình và cùng biến thể với D1** (32B nếu còn A100; nếu không, ghi rõ chênh lệch mô hình giữa D1 và D2 trong báo cáo) |
| L3 | caption vùng D1 = tên món | caption vùng = `dishes[].phrase` + thuộc tính khớp box GT (teacher, IoU ≥ 0,5); không khớp thì dùng mô tả từng box trong `captions_v2/.../describe.jsonl` (R1), cuối cùng mới là tên món |

A100 40 GB (không đủ 32B BF16): dùng Qwen3-VL-8B BF16 (`ALLOW_8B=1`) cho **cả** D1 và D2, ghi rõ.

### 9.2. Bổ sung 15/12/2026 — GPU được cấp là A100-SXM4-40GB (chưa chạy caption nào)

Thứ tự chọn mô hình caption (ghi trước, áp cho **cả D1 và D2**):
1. Nếu chọn được runtime ≥ 80 GB (G4 / A100 80 GB): Qwen3-VL-32B BF16 như mục 9.1.
2. Nếu không: **Qwen3-VL-8B-Instruct BF16** (`ALLOW_8B=1`) — chạy được trên A100 40 GB và trên L4 (cho D2 sau này),
   nên D1 và D2 dùng **cùng một mô hình, cùng độ chính xác** (trên L4 đặt `MODEL=Qwen/Qwen3-VL-8B-Instruct`, không dùng bản FP8).
3. Cổng pilot giữ nguyên. Nếu 8B trượt cả biến thể A lẫn B → chờ runtime ≥ 80 GB cho 32B; không dùng bản lượng tử hóa
   cộng đồng chưa kiểm chứng.

### 9.3. Kết quả pilot 15/12/2026 — chọn biến thể B (Qwen3-VL-8B-Instruct BF16, A100 40 GB)

| Biến thể | JSON hỏng | ≥ 75 từ | Từ TB | `dishes` dùng được | Đúng tên GT | Đúng tên novel (27) | Sai tên (tự động) |
|---|---|---|---|---|---|---|---|
| A | 0% | 72% | 84 | 100% | 18% | 15% | 17% |
| B | 0% | 67% | 82 | 99% | 96% | 96% | 11% |

1. **A loại**: 8B không biết tên món Việt (số lần gọi sai tên còn nhiều hơn gọi đúng). Caption A tả chung chung, nên D2 không dạy được tên món novel.
2. **B: soát tay 11 ca "sai tên"** (Trường, 15/12): 10/11 là món **có thật trong ảnh** nhưng GT gán thiếu. 1/11 nhầm thật: `vifood_2999_extracted/pho_multi_dish_00198.jpg`, cốc trà đá vàng bị tả thành "dipping sauce". → Tỉ lệ sai thật **1%** ≤ 5% → **B qua cổng**.
3. **Ghi chú báo cáo**: B dùng tên món mức ảnh (không có box hay vị trí), nên L1 vẫn được sửa. Với D2, đây là **giám sát yếu mức ảnh** (nhãn từ thư mục thu ảnh), không gọi là zero-shot.
4. Caption 8B ngắn hơn mục tiêu (TB 82 từ, ~1/3 dưới 75 từ sau 3 lần sinh). Vẫn giữ bản tốt nhất, không bỏ ảnh; ghi vào phần hạn chế.
5. Tiếp theo: `VARIANT=B ... caption_qwen.sh full` (3.138 ảnh); D2 sau này dùng cùng mô hình và cùng biến thể B.

### 9.4. Quyết định 15/12/2026 — duyệt R1–R6 và thu ảnh D2 bán tự động (ghi TRƯỚC khi có ảnh D2 nào)

**R1–R6 được duyệt (Trường, 15/12):**

- **R1.** Region caption của D1 lấy theo thứ tự: cụm khớp box GT → mô tả từng box trong `captions_v2/full_Qwen3_VL_32B/describe.jsonl` → tên lớp.
- **R2.** Region caption của D2 = tên món + cụm.
- **R3.** Grounding text giữ mọi cụm.
- **R4.** E2a chạy 2 seed.
- **R5.** Pseudo-box sinh một lần rồi khóa MD5.
- **R6.** Báo thêm kết quả có SigLIP.

**Thu ảnh D2 bán tự động** (thay quy trình thủ công ở HUONG_DAN_THU_ANH_G4.md; cổng Q8 giữ nguyên):

1. **Nguồn tự động: chỉ nguồn mở có giấy phép** — Openverse và Wikimedia Commons (`auto_collect.py`).
   - Không cào Google/Bing: Custom Search JSON API đã đóng với khách mới, Bing Search API đã ngừng 8/2025, và cào trang thì vi phạm điều khoản.
   - Người thu ảnh dán thêm URL (Google, foody, blog…) vào `urls.txt`, không cần lọc kỹ.
   - Giấy phép và tác giả được ghi vào `sources.csv`. Ảnh không phát hành lại (gitignore).
2. **Lọc tự động** (`clean_crawl.py`, không đổi): ảnh hỏng, nhỏ, xám; trùng gần với bất kỳ ảnh ViFood-54 nào; trùng nội bộ.
3. **VLM chỉ GỢI Ý, không quyết định** (`vlm_screen.py`, Qwen3-VL-8B BF16).
   - Câu hỏi trắc nghiệm **không nói món đích**. Lựa chọn gồm: món đích + món dễ nhầm (thứ tự xáo cố định theo tên file) + "món khác" + "không phải đồ ăn". Mỗi món kèm định nghĩa bằng chữ (`dish_specs.py`).
   - Gợi ý **reject**: không phải ảnh chụp thật, chữ/logo che món, VLM không chọn món đích, hoặc chất lượng kém.
   - Gợi ý **check**: có chữ nhỏ, chất lượng trung bình, hoặc món đích không phải chủ thể chính.
   - Còn lại là **keep**.
4. **Cấm** dùng ảnh novel của ViFood-54 hoặc mô hình đã học nhãn novel (SigLIP v3 fine-tune) để chọn ảnh D2. Làm vậy sẽ lộ nhãn novel và phá giao thức OV.
5. **Người duyệt quyết định cuối** (`make_review.py` → trang HTML; `apply_review.py`).
   - Cùng một người: lần xuất mới nhất thắng.
   - Nhiều người: ảnh bị bất kỳ ai loại thì loại.
   - Báo cáo độ khớp VLM–người theo lớp.
6. **Lọc "≥ 3 box" ở p4h** (theo bài báo) có thể làm giảm số ảnh D2 vì ảnh món ăn web thường chỉ có 1–2 món.
   - Ghi trước: đếm cổng Q8 **sau** lọc box.
   - Lớp nào xuống dưới 120 ảnh thì **nới thành ≥ 2 box cho riêng lớp đó** và ghi vào báo cáo.
   - Nếu vẫn thiếu thì thu thêm ảnh.
   - Vì vậy mục tiêu thu là **≥ 200 ảnh giữ/lớp** sau duyệt tay.
7. D2 caption bằng cùng mô hình và biến thể B (mục 9.3): `caption_qwen.sh d2`, đọc `crawl_d2/d2_final.jsonl` (trường `labels` = nhãn mức ảnh từ thư mục thu ảnh = giám sát yếu mức ảnh).
8. **Bổ sung 16/12** (sau vòng 1: nguồn mở chỉ cho 4–121 ảnh dùng được mỗi món): thêm `page_crawl.py`.
   - Lấy ảnh từ trang tìm kiếm của Điện máy XANH Vào bếp, Foody, Cookpad, và từ mọi trang người dán vào `pages*.txt`.
   - Đi tiếp 1 tầng sang bài cùng tên miền có tên món trong đường dẫn.
   - Tôn trọng robots.txt, ≥ 1 s/tên miền.
   - Ảnh rác (quảng cáo, nguyên liệu, dụng cụ) do clean + VLM + người lọc. Quy tắc 1–7 giữ nguyên.

### 9.5. Lộ trình sau khi thu ảnh D2 (16/12/2026, ghi trước khi có pseudo-box)

| # | Bước | Ai / máy | Đầu ra | Cổng / ghi chú |
|---|---|---|---|---|
| 1 | Duyệt tay trang `review_<món>.html` → `crawl_d2.sh apply` | Trường + thành viên / CPU | `d2_final.jsonl`, `GATE_G41_final.md` | ≥ 120 (mục tiêu 200) ảnh/món |
| 2 | `crawl_d2.sh annot-export` → thành viên gán box 100 ảnh → `annot-import` | thành viên / CVAT | `box_annot_100.jsonl` | Chỉ món đích; ảnh đã xoay theo EXIF |
| 3 | Caption D2: `caption_qwen.sh d2` (B, Qwen3-VL-8B BF16) | L4 | `d2_B.jsonl` | Song song với bước 2 |
| 4 | Gemma kiểm chứng + tách cụm cho D1 (`train_B.jsonl`) và D2 | A100 (Gemma 12B BF16 không vừa L4) | `phrases_*.jsonl` | Tỉ lệ bị bác ≤ 10% |
| 5 | Teacher MM-GDINO Swin-L: cụm → box; D2 bỏ ảnh < 3 box (nới ≥ 2 theo 9.4 điểm 6); D1 khớp box GT | L4 (runtime mmdet) | pseudo-box D2 (khóa MD5), region caption D1 | **P ≥ 0,6, R ≥ 0,5** trên 100 ảnh |
| 6 | `build_groundingcap.py`: D1′ (2.550) + D2, R1–R3, kiểm rò rỉ | CPU | annotations E2 (khóa MD5) | Không tên novel trong D1′ |
| 7 | E2a (2 seed) → E2b → (E1b) | L4 / A100 | checkpoint, preds | Quy tắc chấp nhận mục 9 |
| 8 | Đánh giá + CI + SigLIP (R6) + báo cáo | CPU | mục mới trong báo cáo | — |

- **P/R của pseudo-box**: tính cùng lớp, IoU ≥ 0,5, theo `match_stats` của `make_pseudo_boxes.py`; so với mốc OV-S1P gốc (0,619 / 0,606).
- Ảnh đưa vào teacher và vào đánh giá phải **đã xoay theo EXIF**, giống ảnh trong gói gán box.
- **Nhóm duyệt tay** (ghi 16/12, TRƯỚC khi có kết quả VLM vòng 2; vòng 2 thu được ~8.100 ảnh, quá nhiều để duyệt hết):
  - Chỉ ảnh VLM keep/check.
  - **≤ 3 ảnh mỗi trang nguồn**, vì ảnh cùng một bài công thức thường là cùng một mẻ món, gần trùng về nội dung.
  - Lấy vòng tròn qua các trang nguồn, keep trước check, thứ tự tất định.
  - **Tối đa 260 ảnh/món** (dự trù 200 sau duyệt, với độ chính xác VLM keep khoảng 80%).
  - Ảnh VLM reject và ảnh vượt giới hạn không được duyệt, cũng không được nhận vào D2. Ghi vào hạn chế: tỉ lệ VLM loại nhầm đo ở vòng 1 là 1–2 ca/món.
  - Món nào còn dưới 200 ảnh sau duyệt thì nâng `CAP` cho riêng món đó và duyệt thêm phần mới.
  - Bổ sung (16/12, sau khi có số đếm VLM vòng 2 nhưng TRƯỚC khi duyệt): nhóm duyệt thêm loại **"soft"** = ảnh VLM loại **chỉ** vì chọn một món dễ nhầm (ảnh thật, không chữ lớn, chất lượng được). Lý do: vòng 1 có ca bánh giò bóc lá bị VLM gọi là bánh chưng.
    - Thứ tự ưu tiên: keep → check → soft. Ảnh soft mặc định ở trạng thái Loại; người duyệt phải chủ động chọn Giữ.
    - Số ảnh soft được người giữ lại ghi ở cột "VLM loại → người giữ".
- **Gán box song song với duyệt (16/12, để thành viên làm sớm):**
  - Rút **15 ảnh/món = 120 ảnh**, seed 0, từ nhóm duyệt vòng 2, chỉ lấy ảnh VLM keep/check (`PER_CLASS=15 crawl_d2.sh annot-export`).
  - Sau `apply`, ảnh bị người duyệt loại sẽ bị bỏ khỏi phép đo P/R (trường `in_final`). Dự kiến còn khoảng 100 ảnh.
  - Hạn chế: ảnh thu ở vòng 3 (bổ sung bánh pía, bánh giò, cao lầu, quẩy) không được rút vào mẫu này. Ghi vào báo cáo.
- **Kết quả gán box (16/12).** Thành viên xóa 33/120 ảnh khỏi task vì ảnh **sai món**.
  - Các ảnh này được ghi thành quyết định **loại** (`annot-import --missing-as-reject` → `review_<món>__cvat_annot.json`). Theo quy tắc "có người loại thì loại", chúng không vào D2.
  - Lớp chỉ có quyết định của người gán box vẫn bị coi là **chưa duyệt**.
  - Đây cũng là số đo độ chính xác của VLM keep/check: khoảng 72,5% (87/120). Báo cáo theo từng món.
  - P/R pseudo-box đo trên các ảnh còn lại (≤ 87).
- **Toàn vẹn tập đo P/R (16/12):**
  - Không gán box món đích lên ảnh sai món để "đủ 120/120". P/R là tỉ lệ, nên thêm ảnh chỉ làm hẹp khoảng tin cậy.
  - Cách hợp lệ duy nhất để thêm ảnh đo: rút từ **D2 cuối**, seed 1, đủ khoảng 15 ảnh/món.
  - P/R báo cáo kèm CI bootstrap theo ảnh. Chi tiết và lập luận ở `sessions/G4_GHI_CHU_BAO_CAO_D2.md`.

### 9.6. p4g — tách cụm + Gemma kiểm chứng (16/12/2026, ghi TRƯỚC khi chạy)

1. **Tách cụm (CPU)** từ caption D1 (`train_B.jsonl`) và D2 (`d2_B.jsonl`):
   - Nguồn cụm theo thứ tự ưu tiên: `dishes[].phrase` (dish) → `dishes[].components` (component) → cụm danh từ spaCy trong câu caption (chunk).
   - Chuẩn hóa: chữ thường, bỏ mạo từ, tối đa 8 từ; bỏ cụm mơ hồ ("food", "background"…) và cụm có từ suy đoán hay cảm nhận.
   - Tối đa **10 cụm/ảnh**.
2. **Kiểm chứng**:
   - Mô hình: **Gemma-4-12B** (khác dòng Qwen đã sinh caption).
   - Đổi so với bản trước: **chạy trên L4 với lượng tử FP8 khi tải**, không chờ A100. Trên GPU ≥ 40 GB thì chạy BF16.
   - Hỏi từng cụm, xem cả ảnh: `Is this visible in the image (fully or partly): "<cụm>"? Answer yes or no.` Điểm = P(yes) từ logprob của token đầu.
   - **Ngưỡng 0,5, cố định, không dò.**
   - Cụm bị bác bị bỏ khỏi prompt teacher, grounding text và region caption. Câu caption chứa nguyên văn cụm bị bác cũng bị bỏ.
3. **Cổng** (mục 3): tỉ lệ cụm bị bác ≤ 10%, báo theo từng tập và từng loại cụm.
   - Nếu vượt cổng: soát tay 50 cụm bị bác để xem Gemma bác đúng hay sai, rồi ghi vào báo cáo.
   - Không đổi ngưỡng sau khi đã thấy kết quả.

### 9.7. Kết quả p4g và quy tắc soát cụm dish (16/12/2026, ghi TRƯỚC khi soát tay)

- **Caption D2** (`D2_REPORT_B.md`): 1.311 ảnh; JSON hỏng 0%; TB 74 từ (49% đạt ≥ 75 từ); `dishes` dùng được 100%; gọi đúng tên GT 100%; "gọi sai tên" tự động 14% (pilot cho thấy phần lớn là món khác có thật trong ảnh).
- **Gemma** (`VERIFY_REPORT.md`):

  | Tập | Ảnh | Cụm | Bị bác | dish | component | chunk | Câu caption bị bỏ | Ảnh còn ≥ 1 cụm dish |
  |---|---|---|---|---|---|---|---|---|
  | D1 | 3.137 | 31.365 | 10,0% | 14,6% | 7,8% | 9,5% | 2.336 | 91,7% |
  | D2 | 1.309 | 13.078 | 9,3% | 15,6% | 7,0% | 8,7% | 948 | 84,1% |

  - Cổng tổng (≤ 10%): D2 đạt. D1 đúng sát ngưỡng; giá trị chính xác xem ở ô soát.
- **Vấn đề:** cụm *dish* bị bác 15–16%, gần gấp đôi component/chunk.
  - Giả thuyết: Gemma không biết tên món Việt có trong cụm (ví dụ "banh pia pastry"), nên trả lời "no" dù món có trong ảnh. Đây là bác **nhầm** do thiếu kiến thức, không phải do cụm bịa.
  - Với D2, cụm dish là thứ duy nhất mang tên món đích. Mất cụm này thì ảnh không có pseudo-box gắn nhãn món, và bánh giò, quẩy (đang đúng 120 ảnh) có thể tụt dưới cổng.
- **Soát tay (ghi trước):**
  - Rút ngẫu nhiên, seed 0: **50 cụm dish bị bác của D2 + 50 cụm dish bị bác của D1**. Người soát chấm mỗi cụm "đúng với ảnh" hoặc "sai".
- **Quy tắc quyết định (ghi trước khi soát):**
  - Nếu **≥ 60% cụm dish bị bác thực ra đúng** (Gemma bác nhầm) ở một tập, thì **với cụm dish của tập đó, KHÔNG dùng quyết định của Gemma**:
    - D2: cụm dish được giữ, vì tên món đã được người xác nhận ở bước duyệt và teacher còn lọc tiếp bằng điểm box;
    - D1: cụm dish chỉ được giữ khi khớp box GT ở p4h (IoU ≥ 0,5). Việc khớp box GT đóng vai trò kiểm chứng.
  - Cụm component/chunk vẫn theo Gemma, ngưỡng 0,5 không đổi.
  - Nếu < 60%: giữ nguyên quyết định của Gemma cho mọi loại cụm.
  - Ghi tỉ lệ bác nhầm đo được vào báo cáo trong cả hai trường hợp.
- **Kết quả soát (16/12, Trường):**
  - 100 cụm dish bị Gemma bác (50 D1 + 50 D2) → **gần như toàn bộ là cụm ĐÚNG với ảnh**. Tỉ lệ bác nhầm ≫ 60% ở **cả hai tập**. Số chính xác: _điền khi có_.
  - Theo quy tắc đã ghi trước: **cụm dish của D1 và D2 không theo Gemma** (`verify_phrases.py finalize --trust-dish D1,D2`):
    - D2: giữ cụm dish;
    - D1: giữ nhưng đánh dấu `need_gt`, p4i chỉ nhận khi cụm khớp box GT.
  - Cụm component/chunk vẫn theo Gemma, ngưỡng 0,5.
  - **Diễn giải cho báo cáo:** Gemma-4-12B không nhận ra tên món Việt (cao lầu, bánh pía…), nên phần kiểm chứng "cụm có tên món" thực chất là kiểm tra kiến thức tên món của Gemma. Vì vậy kiểm chứng tên món phải dựa vào người (duyệt D2) hoặc box GT (D1). Gemma vẫn có ích với cụm mô tả chung (thành phần, đồ đựng).

### 9.8. p4h — quy tắc chọn pseudo-box (16/12/2026, ghi TRƯỚC khi có kết quả teacher)

1. **Teacher:** MM-GDINO Swin-L (O365 + GoldG, chưa fine-tune trên ViFood).
   - Mỗi ảnh một prompt: các cụm nối bằng " . ". Chạy trên **mọi cụm**; lọc áp sau trên CPU.
   - Ảnh xoay theo EXIF trước khi đưa vào. D1 không có ảnh nào cần xoay (đã kiểm 3.138 ảnh).
2. **Box được dùng:**
   - chỉ box của cụm còn lại sau p4g (Gemma + 9.7), điểm ≥ **0,3**;
   - NMS không phân lớp, IoU 0,5. Thứ tự ưu tiên giữ box: cụm dish có tên món đích → cụm dish khác → cụm còn lại, rồi theo điểm. Mục đích là để box món đích không bị box thành phần điểm cao hơn đè mất.
3. **Box món đích (D2):**
   - mọi box của cụm dish chứa tên món mức ảnh (biến thể B dùng đúng tên);
   - nếu không có cụm như vậy: box của cụm dish có điểm cao nhất;
   - không có cụm dish nào: ảnh bị bỏ.
   - Các box khác là box grounding theo cụm, không gắn nhãn lớp.
4. **Lọc theo số box:** ≥ 3 box/ảnh. Lớp nào còn < 120 ảnh thì dùng ≥ 2 box cho riêng lớp đó (9.4 điểm 6). Ghi MD5 của `pseudo_D2.jsonl`.
5. **P/R:**
   - Đo trên ảnh gán tay còn trong D2 cuối, **trước** bước lọc số box.
   - Box món đích so với box GT cùng lớp, IoU ≥ 0,5; ghép tham lam theo điểm.
   - CI bootstrap theo ảnh, 1.000 lần, seed 0. Cổng P ≥ 0,6 và R ≥ 0,5.
6. **D1 (R1):** box teacher của từng cụm khớp box GT có IoU lớn nhất (≥ 0,5) thì thành region caption của box GT đó. Cụm dish `need_gt` chỉ được nhận khi khớp.

### 9.9. Kết quả p4h lần 1 (9.8) và phương án v2 (17/12/2026, ghi TRƯỚC khi chạy v2)

**Kết quả lần 1** (`PSEUDO_D2_REPORT.md`, MD5 trong báo cáo):

- **P = 0,705** [0,543; 0,832] — đạt.
- **R = 0,237** [0,162; 0,319] — **TRƯỢT** cổng R ≥ 0,5.
- Cao lầu, cơm tấm, ốc có P = R = 0.
- Món đích nhận ra theo cụm có tên món: ốc 1/201, cơm tấm 25/235, cao lầu 64/197.
- Ảnh "không có đích": ốc 186, cơm tấm 137, cao lầu 125.
- Sau lọc ≥ 2–3 box chỉ còn 627 ảnh, **cả 8 món đều dưới 120**.
- D1: cụm dish khớp box GT 38,9% (3.247/8.349).

**Nguyên nhân (kiểm trong code mmdet):**
- Điểm của một thực thể trong Grounding DINO là **trung bình điểm các token** của cụm (`grounding_dino_head.py`, `.mean(-1)`). Cụm dish dài (6–8 token, ví dụ "plate of broken rice with grilled pork chop") có các token như "of", "with" kéo điểm trung bình xuống dưới 0,3.
- Thêm vào đó, tên món đích có khi không xuất hiện nguyên văn trong cụm (ví dụ "sea snails" so với "plate of snails").
- Hệ quả: box món đích bị lọc mất. Recall thấp là do **cách đặt prompt**, chưa chắc teacher kém.

**Phương án v2 (thay quy tắc 9.8 điểm 3, các điểm khác giữ nguyên):**
1. Prompt D2 có thêm thực thể đầu tiên là **tên lớp tiếng Anh, ngắn** (ví dụ "sea snails", "broken rice"), lấy từ nhãn mức ảnh đã được người duyệt. Theo sau là các cụm đã qua p4g. Chạy lại teacher cho D2 (khoảng 20 phút trên A100).
2. Box món đích = box của thực thể tên lớp, chọn **đúng như OV-S1P gốc** với tham số mặc định của `make_pseudo_boxes.py`, **không dò lại**:
   - điểm ≥ 0,05, rồi NMS 0,5;
   - cụm tốt nhất phải ≥ 0,10, nếu không thì ảnh không có đích;
   - cụm thêm phải ≥ max(0,25; 0,6 × điểm tốt nhất), tối đa 8 box (để bắt nhiều chiếc cùng món).
3. Box của các cụm khác: như 9.8 (≥ 0,3, NMS). Box nào trùng box món đích (IoU ≥ 0,5) thì bỏ.
4. Lọc ≥ 3 box (nới ≥ 2) và cổng P ≥ 0,6, R ≥ 0,5: không đổi.
5. **Minh bạch:** tập 82 ảnh gán tay đã được dùng để đánh giá v1. Báo cáo sẽ ghi **cả v1 và v2**.
   - v2 không có tham số nào được dò trên 82 ảnh này: tham số lấy nguyên từ OV-S1P gốc, và v2 được chốt từ phân tích cơ chế tính điểm, không từ việc thử nhiều lần.
   - Nếu v2 vẫn trượt: dừng lại, phân tích (soát ảnh), rồi mới chọn phương án dự phòng. Không thử tiếp nhiều biến thể trên cùng tập đo.
- **Kết quả v2 (17/12):**
  - Độ phủ cải thiện mạnh: giữ **1.260 ảnh**; 6/8 món ≥ 120; bánh giò 117, quẩy 119 (đã nới ≥ 2 box).
  - **P = 0,575** [0,451; 0,688], **R = 0,397** [0,293; 0,505] → **trượt cả hai cổng**.
  - Theo món: súp cua 1,00/1,00; bánh pía 0,92/0,62; nem chua 0,85/0,44; bánh giò 0,80/0,20; ốc 0,33/0,15; quẩy 0,33/0,38; cao lầu 0,12/0,27; **cơm tấm 0/0** (30 box đích, 18 box GT).
  - **Theo 9.9: dừng, soát ảnh trước khi chọn phương án dự phòng.**
  - Giả thuyết cần kiểm:
    - (H1) **lệch quy ước khung**: thực thể tên món chỉ khoanh phần món (khối cơm, sợi mì), còn box GT ViFood khoanh cả đĩa/tô, nên IoU < 0,5 dù khoanh đúng món;
    - (H2) **lệch độ chi tiết**: GT khoanh từng chiếc (bánh giò 40 box/9 ảnh), teacher khoanh cả cụm;
    - (H3) **khoanh nhầm vật khác**.
  - Đo bằng IoP (giao/box dự đoán) và IoG (giao/box GT) của từng box đích so với box GT gần nhất, kèm ảnh chồng box.

### 9.10. Soát v2 và phương án v3 (17/12/2026, ghi TRƯỚC khi chạy v3)

**Soát ảnh v2 (Trường), nhận xét theo món:**

| Món | Nhận xét | Giả thuyết |
|---|---|---|
| súp cua | khớp GT tốt | — |
| nem chua | tốt, khoanh từng chiếc | — |
| quẩy | tốt | — |
| bánh pía | vài ca chỉ khoanh một phần chiếc bánh; còn thiếu box | — |
| cơm tấm | teacher khoanh **các thành phần** (cơm, sườn…) thay vì **cả đĩa** | H1 |
| cao lầu | khoanh thành phần thay vì **cả tô** | H1 |
| ốc | có ca chỉ khoanh **1 con ốc** trong đĩa nhiều ốc, GT khoanh cả đĩa | H1 |
| bánh giò | có ca chỉ khoanh nhân, không khoanh cả chiếc | — |

→ **Lỗi chính là H1: lệch quy ước khung.** Theo quy ước gán nhãn của ViFood-54 (áp dụng cho cả tập test), **món phức hợp dọn trong đồ đựng thì khung là cả đĩa/tô**, còn **món từng chiếc thì khung là từng chiếc**.

**Phương án v3** (chỉ đổi khung món đích; mọi tham số khác giữ như v2):
1. Chạy teacher thêm một lần cho D2 với prompt `"<tên lớp> . plate . bowl"`, khoảng 6 phút trên A100.
2. **Món dọn trong đồ đựng** = {cơm tấm, cao lầu, ốc, súp cua}:
   - Mỗi box món đích (chọn như v2) đổi thành **box plate/bowl nhỏ nhất chứa nó**: ≥ 70% diện tích box món nằm trong box đồ đựng, điểm đồ đựng ≥ 0,3.
   - Không có đồ đựng như vậy thì giữ nguyên box.
   - Box trùng nhau sau khi đổi được gộp bằng NMS 0,5.
   - Danh sách món dọn trong đồ đựng lấy từ **quy ước gán nhãn của bộ dữ liệu**, không dò theo kết quả đo. Súp cua vốn đã đúng nên đây cũng là phép kiểm tra không làm hỏng món đang tốt.
3. **Món từng chiếc** = {bánh giò, bánh pía, nem chua, quẩy}: giữ nguyên v2. Lỗi "chỉ khoanh nhân/một phần" ghi vào phần hạn chế; không thêm luật dò riêng.
4. **Toàn vẹn phép đo (quan trọng):**
   - Tập 82 ảnh đã được nhìn khi phân tích v1/v2, nên từ nay là **tập phát triển (dev)**.
   - Cổng P/R chính thức đo trên **tập GIỮ RIÊNG**: 6 ảnh/món = 48 ảnh, rút ngẫu nhiên seed 1 từ D2 cuối, không trùng gói 120 ảnh.
   - Thành viên gán box như trước. Kết quả v3 trên tập giữ riêng chỉ được đo **một lần**, sau khi v3 đã chốt.
   - Báo cáo ghi đủ: v1, v2, v3 trên dev, và v3 trên tập giữ riêng.
5. **Nếu v3 vẫn trượt trên tập giữ riêng:** dùng pseudo-box v3 nhưng ghi rõ chất lượng đo được, rồi bàn lại trước khi train (không thử thêm biến thể).

**Kết quả v3 trên tập dev (82 ảnh, 17/12/2026):**
- Tổng: P = 0,803 [0,707; 0,876], R = 0,481 [0,375; 0,603] → **trên dev chưa đạt cổng** (R thiếu 0,019; CI có chứa 0,5).
- Giữ lại 1.256 ảnh, 2.341 box món đích. bánh giò 117 và quẩy 119 dưới ngưỡng cổng nên áp mức nới ≥ 2 box/ảnh.

| Lớp | P (v2 → v3) | R (v2 → v3) | Ghi chú |
|---|---|---|---|
| cao_lau | 0,12 → 0,71 | 0,27 → 0,91 | H1 được xác nhận |
| com_tam | 0 → 0,76 | 0 → 0,72 | H1 được xác nhận |
| oc | 0,33 → 0,64 | 0,15 → 0,27 | |
| sup_cua | 1,00 → 0,90 | 1,00 → 0,90 | giảm nhẹ |
| 4 món từng chiếc | không đổi | không đổi | đúng như thiết kế |

- R thấp còn lại nằm ở bánh giò (10 box đích so với 40 box GT) và ốc (11 so với 26): ảnh có nhiều chiếc/đĩa, teacher chỉ bắt được một phần. Ghi vào phần hạn chế; không mở biến thể mới.
- Theo mục 9.10, v3 là phiên bản **CHỐT**. Cổng chính thức xét trên tập giữ riêng, đo một lần duy nhất.
- Lần chạy nhầm `GT=holdout` trước khi có nhãn không đo gì (chưa có file GT), nên tập giữ riêng vẫn còn nguyên.

**Cổng chính thức, đo trên tập giữ riêng (17/12/2026, đo MỘT lần): ĐẠT.**

- Mẫu: 48 ảnh rút (6 ảnh/món, seed 1). Người gán đã xoá 4 ảnh sai món (bánh giò 1, bánh pía 2, 1 ảnh món khác), còn 44 ảnh và 116 box GT.
- **P = 0,800 [0,659; 0,922] · R = 0,552 [0,457; 0,667]** → đạt cổng P ≥ 0,6 và R ≥ 0,5 theo giá trị điểm.

| Lớp | P | R |
|---|---|---|
| cao_lau | 0,86 | 1,00 |
| com_tam | 1,00 | 1,00 |
| oc | 1,00 | 1,00 |
| sup_cua | 1,00 | 0,89 |
| banh_gio | 0,80 | 0,50 |
| nem_chua | 0,68 | 0,57 |
| quay | 0,65 | 0,38 |
| banh_pia | 1,00 | 0,30 |

**Ghi trung thực vào báo cáo:**
1. Cận dưới CI của R (0,457) nằm dưới 0,5. Cổng được xét theo giá trị điểm như đã ghi từ trước; kết luận là **"đạt, biên mỏng"**.
2. Người gán tập giữ riêng là Trường, người đã xem kết quả teacher trước đó; có làm theo quy ước gán nhãn của ViFood-54 và không mở ảnh box của teacher khi gán. Đây là một nguồn thiên lệch tiềm năng.
3. Ba món dọn trong đồ đựng (cơm tấm, cao lầu, ốc) đạt khoảng 1,0 trên tập giữ riêng, khớp với tập dev, nên kết quả v3 không phải do khớp quá mức trên dev.
4. R thấp nằm ở các món nhiều chiếc trong một ảnh (bánh pía, quẩy, nem chua): pseudo-box **thiếu box** chứ ít khi sai box. Điều này hợp với việc E2 học được, vì box thiếu chỉ làm mất bớt tín hiệu dương, không đưa vào nhãn sai.
5. 4/48 ảnh (8%) trong D2 cuối bị người gán xác nhận là sai món. Đây là ước lượng nhiễu nhãn ảnh của D2 (CI rộng). D2 **giữ nguyên**, không lọc lại theo tập đo.

→ **Chốt p4h = `pseudo_D2_v3.jsonl` (1.256 ảnh).** Sang p4i.

### 9.11. p4i–p4m — dữ liệu E2 và cách train (17/12/2026, ghi TRƯỚC khi build dữ liệu và trước mọi lần train E2)

**Dữ liệu** (`scripts/vifood54/build_groundingcap.py` → `annotations_e2/`; E2a và E2b dùng **đúng một bản**, khóa MD5 trên Drive — R5):

1. **D1′** = ảnh train trong `annotations_en/train_od.jsonl` không có box novel nào (bỏ 588 ảnh) → **dòng OD**.
   - Box người vẽ của 46 lớp base. Prompt gồm tên lớp và negative lấy từ label map 54 tên. Ảnh D1′ không có món novel, nên tên novel làm negative là đúng.
   - RFS (ngưỡng 0,05, seed 0) và class dropout (cap 400) tính lại trên D1′, như `make_ov_split.py`.
2. **D2** = `pseudo_D2_v3.jsonl` (1.256 ảnh) → **dòng VG**, mỗi ảnh một lần, không RFS.
   - Grounding text = `"<tên món>. <cụm 1>. <cụm 2>. ..."`: mọi cụm còn box sau p4h (R3). Box món đích gắn với tên món.
   - **Negative chỉ lấy trong `neg_pool` của từng ảnh** = 7 tên novel khác + lớp dễ nhầm của món đích (taxonomy). Lý do: ảnh web chỉ có nhãn món đích; lấy tên món base làm negative sẽ phạt nhầm món base có thật trong ảnh (nước chấm, rau).
   - Sửa code (tương thích ngược, dòng không có `neg_pool` giữ hành vi cũ): `odvg.py` đọc `neg_pool` và `region_caption` của từng region; `RandomSamplingNegPos2._append_vg_negatives` dùng pool.
   - Ảnh D2 có EXIF xoay được lưu bản đã xoay (`crawl_d2/exif_fixed/`), vì pseudo-box tính trên ảnh đã xoay.
3. **Caption ảnh cho LLM** (cả D1′ và D2) = caption chỉ từ ảnh đã qua Gemma (`phrases_final_*.jsonl`, trường `caption`).
   - D1′: bỏ câu có tên món novel hoặc biến thể tên (danh sách cố định trong script). Báo số câu bị bỏ.
   - Ảnh không có caption: dùng câu tối thiểu "The image shows <tên lớp>." và báo số lượng.
4. **Caption vùng:**
   - D1′ (R1), theo từng box GT, thứ tự ưu tiên:
     1. cụm khớp box GT (`d1_phrase_gt.jsonl`, IoU lớn nhất; cụm dish `need_gt` chỉ có mặt khi khớp);
     2. mô tả box trong `describe.jsonl`: "<đồ đựng> of <tên>, <màu 1>, <màu 2>";
     3. tên lớp.

     Dữ liệu OD khóa caption vùng theo id lớp, nên nhiều box cùng lớp thì gom thành danh sách và chọn ngẫu nhiên mỗi lần nạp (sửa nhỏ trong `_region_conversations`).
   - D2 (R2): box món đích → `"<tên>: <cụm dish có tên món>"` (cụm dish đầu tiên nếu không có cụm nào chứa tên món). Box cụm khác → chính cụm đó.
   - **Lệch so với R2 gốc:** không khớp IoU giữa cụm dish và box đích, vì box đích v3 đã nở ra thành cả đĩa/tô và cụm dish trùng box đích đã bị loại ở p4h. Ghi vào báo cáo.
5. **Trộn:** ConcatDataset [OD D1′ (RFS), VG D2], lấy mẫu theo kích thước; tỉ lệ D2 ghi trong `BUILD_E2_REPORT.md`.
6. **Kiểm rò rỉ (phải = 0, không thì dừng):**
   - box novel trong D1′;
   - tên novel trong caption và caption vùng của D1′;
   - ảnh D1′/D2 trùng tên ảnh val/test;
   - ảnh trùng giữa D1′ và D2.

   D2 đã lọc dHash với mọi ảnh ViFood-54 ở bước thu ảnh.

**Train** (`scripts/vifood54/colab/run_groundingcap.sh`, checkpoint ghi lên Drive, đứt phiên thì chạy lại là train tiếp):

7. **E2a** (`..._e2a.py`):
   - Công thức B1-EN-lr: khởi tạo MM-GDINO Swin-T; lr 5e-5 **đúng** (tắt auto_scale_lr); batch 2 × tích lũy 2; 16k iter; mốc 12k/15k.
   - Chọn checkpoint theo **mAP val 46 lớp base**; test 54 tên.
   - **R4: 2 seed (0, 1).**
8. **E2b** (`..._e2b_align.py` → `..._e2b.py`):
   - Căn chỉnh 2k iter: detector MM-GDINO đứng yên, **LoRA khóa**, chỉ connector học.
   - Rồi 16k iter chung với cùng lịch, cùng lr detector, cùng seed 0, cùng cách chọn checkpoint như E2a.
   - lr phần LLM = 1e-4 (như bài báo); 8 vùng/ảnh.
   - Hết VRAM: batch 1 × tích lũy 4, 32k iter, mốc ×2 (cùng số mẫu và số bước cập nhật), ghi rõ trong báo cáo.
   - Test sau khi bỏ nhánh LLM (`strip_lmm.py`).
9. **Kiểm thử nhanh trước khi train thật:** `smoke-a`, `smoke-b` (40 iter) để xem VRAM và loss LLM có giá trị.
10. **Đánh giá:**
    - `eval_ov.py`: AP_base / AP_novel trên 414 ảnh test, so ghép cặp E2b − E2a (bootstrap 1.000).
    - Quy tắc chấp nhận (mục 5) giữ nguyên.
    - Dao động giữa 2 seed E2a được báo cạnh Δ để đọc kết quả, **không** đổi ngưỡng chấp nhận.

**Kết quả build dữ liệu E2 (17/12/2026), `BUILD_E2_REPORT.md` — kiểm rò rỉ: 6/6 mục = 0:**

- **D1′** = 2.550 ảnh, sau RFS thành 3.137 dòng OD. Class dropout: {40: 0,643; 49: 0,712}.
- **Caption vùng D1′:**

  | Nguồn | Số box | Tỉ lệ |
  |---|---|---|
  | cụm khớp box GT | 6.362 | 54% |
  | describe.jsonl | 5.142 | 43% |
  | tên lớp | 302 | 3% |

  → L3 (caption vùng chỉ là tên món) được sửa cho 97% box.
- **Caption D1′:** bỏ 6 câu có tên novel; 1 ảnh không có caption.
- **D2** = 1.256 ảnh, chiếm 28,6% mẫu khi trộn.
  - 2.341 box món đích và 7.536 box cụm khác (trung bình ~6 cụm có box mỗi ảnh, R3).
  - 100% box món đích có caption vùng "tên + cụm dish".
  - 1 ảnh có EXIF xoay, đã lưu bản xoay.
- **MD5:**
  - `train_od.jsonl` 6d82f329a61bdfa5078c4f22ffa6c125
  - `train_od_rfs.jsonl` fe76ccc0bf0590b04380c1d39558b4d0
  - `train_vg_d2.jsonl` 478ba90d0cba20063e5d285ece35d5f2

### 9.12. Kết quả E2a / E2b (17/12/2026, `results_e2/EVAL_E2.md`, test 414 ảnh, prompt 54 tên)

| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| E2a seed 0 | 0,450 | 0,491 | 0,219 | 0,285 | 0,758 |
| E2a seed 1 | 0,460 | 0,500 | 0,225 | 0,293 | 0,781 |
| E2b seed 0 | 0,461 | 0,500 | 0,236 | 0,309 | 0,727 |

**So ghép cặp** (mốc E2a seed 0, bootstrap 1.000 mẫu):

| So sánh | Δ AP_novel [CI 95%] | P(Δ > 0) | Δ AP_base [CI 95%] |
|---|---|---|---|
| E2b − E2a s0 | **+0,017** [−0,035; +0,060] | 0,76 | +0,010 [−0,008; +0,022] |
| E2a s1 − E2a s0 (dao động seed) | +0,006 [−0,027; +0,046] | 0,70 | +0,010 [−0,009; +0,025] |

- So với trung bình 2 seed E2a (0,222): E2b cao hơn +0,014.
- **Quy tắc chấp nhận (mục 5): KHÔNG ĐẠT.**
  - Δ AP_novel < +0,02 và CI chứa 0.
  - Vế dự phòng (Δ R@1 L2 ≥ +0,02) chưa đo, cần chạy grounding E2a/E2b.
- **Đối chiếu dự đoán ghi trước:**
  - E2a 0,25–0,45: **thấp hơn dự đoán** (0,219–0,225).
  - E2b − E2a trong khoảng 0 đến +0,04: **nằm trong dự đoán** (+0,017).
- **Theo món:**

  | Món | E2a s0 / s1 | E2b |
  |---|---|---|
  | bánh pía | 0,449 / 0,590 | 0,608 |
  | cơm tấm | 0,296 / 0,331 | 0,324 |
  | cao lầu | 0,226 / 0,233 | 0,274 |
  | súp cua | 0,227 / 0,196 | 0,219 |
  | ốc | 0,204 / 0,165 | 0,210 |
  | nem chua | 0,135 / 0,120 | 0,103 |
  | bánh giò | 0,118 / 0,064 | 0,134 |
  | quẩy | 0,093 / 0,100 | **0,015** |

  Dao động giữa 2 seed E2a theo từng món (đến ±0,14 ở bánh pía) lớn hơn hiệu E2b − E2a. Vì vậy không đọc kết quả theo từng món.
- **Bối cảnh, KHÔNG phải so sánh có đối chứng:**
  - OV-S1-EN-lr (không có thông tin món novel) đạt AP_novel 0,071; OV-S1P-EN-lr (pseudo-box trên 588 ảnh ViFood) đạt 0,556.
  - Món novel học từ ảnh web (khác miền ảnh, không có ảnh ViFood nào của món novel) đạt khoảng 3 lần mức không có thông tin, nhưng chỉ khoảng 40% mức của pseudo-box trên ảnh cùng miền.
  - AP_base thấp hơn OV-S1P-EN-lr (0,49–0,50 so với 0,520) vì D1′ bỏ hẳn 588 ảnh, tức mất cả box base của các ảnh đó.
- **Còn đo (ghi trước, không đổi kết luận theo mục 5):**
  1. Grounding R@1 L2 cho E2a s0, E2a s1, E2b (vế dự phòng của quy tắc).
  2. R6: E2a và E2b cộng SigLIP (name_def, v3).

**Grounding câu trên test** (`results_e2/EVAL_GROUNDING_E2.md`; vế dự phòng của quy tắc chấp nhận):

| Mô hình | Tên R@1 | L1 R@1 | L2 R@1 | L2 + hương vị R@1 |
|---|---|---|---|---|
| E2a seed 0 | 0,883 | 0,696 | 0,599 | 0,634 |
| E2a seed 1 | 0,884 | 0,680 | 0,604 | 0,637 |
| E2b seed 0 | 0,889 | 0,683 | 0,598 | 0,622 |

- Δ L2 R@1 (E2b so với E2a) từ −0,001 đến −0,006 → **vế dự phòng cũng KHÔNG ĐẠT**.
- **Kết luận G4 theo quy tắc ghi trước: giám sát LLM không có lợi ích đo được**, ở cả AP_novel lẫn grounding câu.
- Mức L2 (khoảng 0,60) gần B1-EN-lr (0,633), đúng như kỳ vọng vì E2 không train trên caption hình thái theo mẫu. So với B3b-EN-lr (0,896) thì chỉ để tham khảo.

**R6 — cộng SigLIP chấm lại tên** (`results_e2/EVAL_E2_SIGLIP.md`; văn bản name_def; biến thể v3 là biến thể đã chốt từ trước theo D9; chưa có CI):

| Mô hình | AP_novel (detector → + SigLIP v3) | AP_base | mAP (54) |
|---|---|---|---|
| E2a seed 0 | 0,220 → **0,454** | 0,490 → 0,545 | 0,450 → 0,531 |
| E2a seed 1 | 0,225 → **0,477** | 0,500 → 0,551 | 0,460 → 0,540 |
| E2b seed 0 | 0,237 → **0,452** | 0,500 → 0,550 | 0,461 → 0,536 |

- SigLIP gần như **gấp đôi** AP_novel (+0,23 đến +0,25) và nâng AP_base thêm khoảng +0,05.
- Ở mức hệ thống, E2b + SigLIP không hơn E2a + SigLIP (−0,002 và −0,025 so với hai seed E2a): **phần nhích nhỏ của LLM bị SigLIP xóa hết**.
- Bối cảnh, không phải phép so có đối chứng: mốc + SigLIP của các thiết lập khác là OV-S1-EN-lr 0,348; E2 (ảnh web) 0,45–0,48; OV-S1P-EN-lr 0,608; trần không SigLIP 0,618.
- **Kết luận G4 (chốt 17/12):**
  1. LLM không có lợi ích đo được, ở cả mức detector lẫn mức hệ thống.
  2. Học món mới chỉ từ ảnh web cộng SigLIP đạt AP_novel 0,45–0,48, khoảng 75% trần.
  3. Phương pháp thực dụng cho món mới là pseudo-box cộng SigLIP.
