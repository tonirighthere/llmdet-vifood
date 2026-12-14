# Giai đoạn 4 — Phân tích chi tiết: sửa nhánh LLM theo đúng LLMDet (15/12/2026)

Tài liệu đi kèm: `sessions/PLAN_LLM_GROUNDINGCAP.md` (kế hoạch gốc + quyết định Q1–Q9, mục 9),
`sessions/HUONG_DAN_THU_ANH_G4.md` (quy tắc chọn ảnh). Tài liệu này giải thích **vì sao** có từng bước, **nó tác động
tới đâu**, và **làm cụ thể thế nào**.

---

## 0. Bức tranh tổng thể

### 0.1. Câu hỏi khoa học

> Trong thiết lập giống bài báo LLMDet — có những khái niệm (món) **không có box người vẽ**, chỉ có ảnh kèm tên — thì
> thêm giám sát bằng LLM có giúp detector nhận ra món mới tốt hơn so với cùng dữ liệu nhưng không có LLM không?

Đây là chỗ duy nhất bài báo dự đoán LLM có lợi: bỏ nhánh LCS trong bài báo làm AP −1,7, AP_rare −4,9
(Bảng 7–8), tức lợi ích đến chủ yếu từ **khái niệm thiếu box** + **ngôn ngữ phong phú mô tả chúng**.

### 0.2. Vì sao các thí nghiệm cũ chưa trả lời được câu hỏi này

| Lệch | Bài báo | Đồ án hiện tại | Vì sao làm LLM "vô nghĩa" |
|---|---|---|---|
| L1 | Caption dài sinh **chỉ từ ảnh** | Caption sinh khi Qwen **đã biết box và tên** từng món | LLM đoán caption dễ (loss 3,04 → 0,47) mà không cần nhìn kỹ đặc trưng ảnh → gradient về detector yếu |
| L2 | Có **nhánh LCS**: ảnh không box → cụm danh từ → teacher khoanh pseudo-box | Không có; mọi món đều đã có box thật | Không còn khái niệm nào "thiếu box" để LLM bù |
| L3 | Caption vùng = **cụm mô tả đa dạng** | Caption vùng = **tên món** (54 tên lặp lại) | Loss LLM vùng trùng hệ quả với loss L_align của BERT, không thêm thông tin |

Kết quả: B5b, B5b-fl-lr không giúp (−0,016 mAP), OV-W-EN (tên món mới qua caption) = OV-S1-EN (0,089 vs 0,090).
**Đây không phải bằng chứng LLM vô dụng, mà là thiết lập chưa cho LLM cơ hội.**

### 0.3. Thiết kế mới (một câu)

Giấu hẳn 8 món novel khỏi dữ liệu có box (**D1'**), đưa chúng trở lại **chỉ qua ảnh web không box** (**D2**) với
caption chỉ từ ảnh, cụm danh từ và pseudo-box do teacher sinh (nhánh LCS); huấn luyện **cùng dữ liệu** hai lần — không
LLM (**E2a**) và có LLM (**E2b**) — rồi so AP_novel.

```
ViFood-54 train (3.138 ảnh) ──bỏ 588 ảnh có món novel──► D1' (2.550 ảnh, box thật 46 món, caption cũ)
                                                              │
Ảnh web 8 món (G4.1) ──lọc dHash──► D2 ảnh sạch ──Qwen3-VL-8B (chỉ ảnh + tên món)──► caption (G4.2–4.3)
                                                    │                              └─► cụm danh từ
                                                    └── teacher MM-GDINO Swin-L khoanh các cụm (G4.4) ─► pseudo-box
                                                              │
                         D1' + D2 ──► build_groundingcap (G4.5) ──► E2a (không LLM)  ┐
                                                               └──► E2b (có LLM)     ┴─► so AP_novel, CI (G4.6)
```

---

## 1. Toàn bộ task giai đoạn 4

| Mã | Bước | Làm gì | Tác dụng (vì sao cần) | Ai | Máy | Cổng / tiêu chí |
|---|---|---|---|---|---|---|
| p4a | G4.0 | Chốt quyết định Q1–Q9 **trước** khi có dữ liệu | Tránh "chọn sau khi thấy kết quả"; hội đồng tin được kết luận | Trường + Claude | – | ✅ xong 14/12 |
| p4b | G4.1 | Thu 200–300 ảnh web/món, lọc trùng, soát tay | Nguồn duy nhất của món novel trong thiết kế mới (nhánh LCS) | **Trường + thành viên** | máy cá nhân | ≥ 120 ảnh sạch/món |
| p4c | G4.1 | Gán box tay 100 ảnh web | Thước đo chất lượng pseudo-box (không dùng train) | **Trường + thành viên** | máy cá nhân | đủ 100 ảnh |
| p4d | – | Viết code: lọc ảnh, caption, cụm → pseudo-box, ghép dữ liệu, config | Công cụ cho các bước sau | Claude | – | chạy thử được |
| p4e | G4.2 | Pilot caption 50 ảnh web | Kiểm chất lượng caption trước khi tốn GPU cho cả bộ | Trường | Colab L4 | bị bác ≤ 10%, sai tên ≤ 5%, ≥ 90% có cụm dùng được |
| p4f | G4.3 | Caption đủ ảnh web + hậu xử lý | Văn bản cho loss LLM và nguồn cụm danh từ | Trường | Colab L4 | bị bác ≤ 10% |
| p4g | G4.3 | Gemma kiểm chứng + tách cụm danh từ | Loại câu bịa; tạo danh sách cụm để khoanh | Trường | Colab L4 | – |
| p4h | G4.4 | Teacher Swin-L khoanh cụm → pseudo-box; đo P/R trên 100 ảnh | Biến "ảnh có món X" thành dữ liệu có box | Trường | Colab L4 | P ≥ 0,6, R ≥ 0,5 |
| p4i | G4.5 | Ghép D1' + D2, tạo split, caption vùng | Dữ liệu train cho E2a/E2b (giống hệt nhau trừ LLM) | Trường (chạy script) | CPU | kiểm rò rỉ = 0 |
| p4j | G4.5 | **E2a**: LCS không LLM | Mốc đối chứng cho LLM | Trường / thành viên | Colab L4 ~5 h | – |
| p4k | G4.5 | **E2b**: LCS + LLM | Câu hỏi chính | Trường / thành viên | Colab L4 ~16–22 h | – |
| p4l | – | E1b | **Bỏ** (Q2: D1 giữ caption cũ) | – | – | – |
| p4m | G4.6 | Đánh giá + CI + viết báo cáo | Kết luận có thống kê | Trường + Claude | CPU | Δ AP_novel ≥ +0,02, CI không chứa 0 |

---

## 2. Chi tiết từng bước

### G4.1a — Thu ảnh web (p4b) ★ việc của bạn

**Tác dụng.** Ở giao thức mới, 588 ảnh train có món novel bị **bỏ hẳn** khỏi D1'. Mô hình chỉ còn biết 8 món mới qua
ảnh web. Ảnh web càng đa dạng (góc chụp, quán, cách bày) và càng **đúng món**, pseudo-box càng tốt, cả E2a lẫn E2b càng
cao. Ảnh sai món là nhiễu trực tiếp vào nhãn mức ảnh → hỏng pseudo-box → hỏng kết quả. **Chất lượng quan trọng hơn số
lượng**: 150 ảnh đúng tốt hơn 300 ảnh lẫn 20% sai.

**Chuẩn bị (một lần):**
1. Trên Drive J tạo `MyDrive/vifood/crawl_raw/` và 8 thư mục con đúng tên:
   `banh_gio banh_pia cao_lau com_tam nem_chua sup_cua oc quay`.
2. Mỗi thư mục tạo file `urls.txt` (trống).
3. Mở `sessions/HUONG_DAN_THU_ANH_G4.md` mục 1–2 (đặc điểm nhận dạng, ảnh nhận / loại) để bên cạnh khi chọn.

**Quy trình cho một món (lặp lại 8 lần, ~1–1,5 giờ/món):**
1. Tìm ảnh ở 3 nhóm nguồn, theo thứ tự ưu tiên:
   - **Ảnh tự chụp** (quán gần nhà, ảnh cũ trong điện thoại): tốt nhất, không vướng bản quyền, đa dạng thật. Chép thẳng
     vào thư mục món, đặt tên `self_001.jpg`…, ghi tay vào `sources.csv` (`url=self`).
   - **Trang cho phép dùng lại**: Wikimedia Commons, Unsplash, Pexels, Pixabay (tìm cả tên Việt lẫn tên Anh).
   - **Tìm ảnh Google/Bing** với từ khóa Việt và Anh (bảng mục 1 của hướng dẫn) + biến thể: "cơm tấm sườn bì chả",
     "cơm tấm Sài Gòn", "broken rice pork chop"… Kéo xuống sâu để lấy ảnh đa dạng, không chỉ ảnh quảng cáo đầu trang.
2. Với mỗi ảnh đạt yêu cầu: mở ảnh gốc (kích thước lớn) → chuột phải → **"Sao chép địa chỉ hình ảnh"** → dán vào
   `urls.txt`, nên kèm link trang chứa ảnh cách một dấu cách:
   ```
   https://.../com-tam-suon.jpg https://trang-bai-viet.vn/com-tam-ngon
   ```
3. Đủ ~250 dòng thì tải hàng loạt (máy có Python + Pillow, hoặc Colab):
   ```bash
   python scripts/vifood54/crawl/fetch_urls.py --raw <đường dẫn crawl_raw> --cls com_tam
   ```
   Script tải, kiểm ảnh hợp lệ, đặt tên `0001.jpg…`, tự ghi `sources.csv`; chạy lại không tải trùng.
4. Mở thư mục, lướt nhanh: xóa ảnh sai món / collage / watermark lớn / có mặt người (xóa cả dòng trong `sources.csv`
   hoặc để nguyên — ảnh không còn file sẽ tự bị bỏ qua).

**Mẹo chọn ảnh nhanh và đúng:**
- Mỗi món cần **nhiều kiểu bày**: đĩa ở quán, hộp mang về, mâm gia đình, cận cảnh, chụp từ trên xuống, chụp nghiêng.
- Món dễ nhầm phải loại: bánh tét/bánh chưng ≠ bánh giò; mì Quảng ≠ cao lầu; chả lụa ≠ nem chua; ngao/sò ≠ ốc; cháo
  không quẩy ≠ quẩy; cơm trắng không sườn ≠ cơm tấm.
- Nên có ~20–30% ảnh **nhiều món** (món đích kèm món khác): giống ảnh test thật và giúp teacher có ≥ 3 cụm để khoanh.
- Tránh gom quá nhiều ảnh từ cùng một trang/quán (dưới ~15 ảnh/nguồn).

### G4.1b — Lọc và soát (p4b)

**Tác dụng.** Đảm bảo không ảnh web nào trùng ảnh val/test ViFood-54 (nếu trùng, mô hình "thấy trước" đề thi → AP_novel
bị thổi phồng), bỏ ảnh hỏng/nhỏ/trùng, và kiểm cổng số lượng.

```bash
python scripts/vifood54/crawl/clean_crawl.py --raw <crawl_raw> --out grounding_data/vifood54/crawl_d2
```
- Đọc `crawl_d2/GATE_G41.md`. Món "CHƯA ĐẠT" → thu thêm, chạy lại với `--out` mới (script không ghi đè).
- **Soát tay 10%** mỗi món trong `crawl_d2/images/<món>/`: đếm số ảnh sai món trên mẫu; nếu > 5% sai → soát lại cả món.
  Ghi kết quả vào `crawl_d2/SOAT_TAY.md` (món, số ảnh xem, số sai). Con số này đưa vào báo cáo.

### G4.1c — Gán box 100 ảnh (p4c) ★ việc của bạn

**Tác dụng.** Là **thước đo duy nhất** chất lượng pseudo-box (precision: box tự sinh có đúng không; recall: có sót món
không). Không dùng train, không dùng chọn ngưỡng → con số trung thực.

**Cách làm (CVAT hoặc Label Studio, như lúc gán ViFood-54, ~2–3 giờ):**
1. Mở `crawl_d2/box_annot_sample.txt` (100 đường dẫn, ~12–13 ảnh/món, chọn ngẫu nhiên seed 0).
2. Tạo task, nhãn là 8 tên món (tên Anh như bảng). Chỉ gán **món đích của thư mục** (và món novel khác nếu ảnh có).
3. Quy ước như ViFood-54: mỗi đĩa/tô/chiếc riêng một box; món nhiều chiếc nhỏ dính nhau (nem chua, bánh pía cắt lát)
   → mỗi chiếc rõ ràng một box, phần chồng lấp khó tách → một box chung.
4. Xuất **COCO JSON** → `crawl_d2/box_annot_100.json`.

### G4.2 — Pilot caption (p4e)

**Tác dụng.** Caption là "giáo trình" của LLM: nếu caption gọi sai tên món hoặc bịa chi tiết, LLM sẽ học sai và kéo
detector theo. Pilot 50 ảnh tốn ~10 phút GPU nhưng tránh lãng phí cả bộ.

**Thiết lập (Q3):** biến thể **B** = ảnh + "Ảnh này có: <tên món>" (nhãn mức ảnh là thông tin được phép trong giám sát
yếu; không đưa box). Qwen3-VL-8B-FP8 trên L4. Đầu ra JSON: `dishes[]` (cụm mô tả ngắn, đồ đựng, màu, thành phần, cách
bày), `scene`, `caption` 100–120 từ, cấm hương vị và suy đoán.

**Chấm cổng (ghi trước):** Gemma kiểm chứng tỉ lệ chi tiết bị bác ≤ 10%; soát tay 50 caption: gọi sai tên món ≤ 5%;
≥ 90% món có `phrase` dùng được. Trượt → chỉnh prompt một lần, chạy lại pilot; trượt lần hai → dừng nhánh LLM (ghi kết
quả âm có lý do).

### G4.3 — Caption đủ + kiểm chứng + tách cụm (p4f, p4g)

**Tác dụng.** Tạo (a) **caption ảnh** — đích của loss LLM mức ảnh; (b) **cụm danh từ** ("a plate of broken rice",
"grilled pork chop", "fried egg", "sliced cucumber") — vừa là đích khoanh của teacher, vừa là **từ vựng grounding đa
dạng** của nhánh LCS (đúng tinh thần bài báo: hàng nghìn khái niệm chứ không chỉ 8 tên).

Hậu xử lý như bài báo: xóa câu có từ suy đoán (possibly, likely, suggesting…), caption < 100 token sinh lại, Gemma bác
câu sai. Tách cụm: `dishes[].phrase` + noun chunk (spaCy), bỏ cụm quá chung ("the image", "background").

### G4.4 — Pseudo-box từ cụm (p4h)

**Tác dụng.** Biến ảnh không box thành dữ liệu có box — chính là nhánh LCS.

1. Teacher **MM-GDINO Swin-L** (mạnh hơn Swin-T đang train, zero-shot) nhận prompt = các cụm của ảnh, giữ box
   điểm ≥ 0,3, **bỏ ảnh < 3 box** (như bài báo: ảnh quá ít box thường là ảnh xấu/cụm sai).
2. Box món chính (cụm món điểm cao nhất) nhận **tên món từ nhãn thư mục** — vì teacher không biết tên món Việt.
3. Các box khác giữ **cụm của chúng** làm grounding text ("fried egg", "pickled vegetables"): mô hình học thêm khái niệm
   phụ quanh món mới.
4. Đo P/R trên 100 ảnh gán tay. **Cổng P ≥ 0,6, R ≥ 0,5** (ngang bản gốc OV-S1P 0,619/0,606). Trượt → không dò
   ngưỡng trên 100 ảnh này; dùng phương án dự phòng ghi trước: lọc SigLIP C1–C3 như OV-S1P (đã chứng minh có ích ở lr đúng).

### G4.5 — Ghép dữ liệu và huấn luyện (p4i, p4j, p4k)

**D1'** = 3.138 − 588 = **2.550 ảnh**, box thật 46 món base, nhãn âm, caption VLM cũ (Q2).
**D2** = ảnh web + pseudo-box + cụm + caption mới.

| | E2a | E2b |
|---|---|---|
| Dữ liệu box/grounding | D1' + D2 | **giống hệt** |
| Loss LLM (caption ảnh + caption vùng) | không | có: căn chỉnh 2.000 vòng (khóa LoRA, chỉ projector) → 16.000 vòng chung |
| lr, lịch, khởi tạo, chọn checkpoint | lr đúng, 16k, MM-GDINO, mAP val 46 lớp base | **giống hệt** |
| Thời gian L4 | ~5 h | ~16–22 h (2 phiên, AUTO_RESUME) |

**Tác dụng của "giống hệt":** hiệu E2b − E2a đo **đúng tác dụng của LLM**, không lẫn tác dụng của dữ liệu.

Chạy trên Colab: **luôn trong ô code** (không dùng terminal — bài học 11/12), checkpoint mỗi 2.000 vòng lên Drive,
mất kết nối thì chạy lại cùng lệnh để train tiếp.

### G4.6 — Đánh giá và quyết định (p4m)

Test: 414 ảnh test ViFood-54 (175 box novel), prompt đủ 54 tên. So ghép cặp bootstrap 1.000 lần:
- **E2b − E2a** (câu hỏi chính): chấp nhận "LLM có ích" nếu Δ AP_novel ≥ +0,02 **và** CI 95% không chứa 0
  (hoặc Δ R@1 L2 ≥ +0,02 có CI không chứa 0).
- E2a so với OV-S1-EN-lr (0,071), OV-S1P-EN-lr (0,556), trần 0,618: đặt kết quả vào bức tranh chung.
- Chạy thêm SigLIP chấm lại tên cho E2a/E2b (20 phút): xem LLM có còn giúp khi đã có SigLIP.

---

## 3. Đề xuất để LLM có nghĩa nhất và tốt nhất cho từ vựng mở (cần bạn duyệt)

| # | Đề xuất | Vì sao giúp | Chi phí |
|---|---|---|---|
| **R1** | **Sửa L3 cho D1' ngay bằng dữ liệu có sẵn**: caption vùng của mỗi box thật lấy từ `captions_v2/.../describe.jsonl` (Qwen đã mô tả **từng món theo box**: đồ đựng, màu, thành phần, cách bày) → "a tray of yellow folded crepes with green herbs, brown edges" thay vì "sizzling crepe" | Caption vùng mô tả là thứ LLMDet dùng; hiện dữ liệu B5 **không có** `region_captions` (đã kiểm tra) nên rơi về tên món. Sửa được L3 mà không cần GPU | ~0 (script CPU) |
| **R2** | Caption vùng của D2 = cụm mô tả khớp pseudo-box (IoU ≥ 0,5), kèm tên món cho box món chính: "broken rice: a plate of broken rice with grilled pork chop and fried egg" | Gắn **tên món mới ↔ hình dáng** trong không gian ngôn ngữ của LLM — kênh duy nhất LLM có thể làm khác L_align | trong G4.4 |
| **R3** | Grounding text của D2 giữ **mọi cụm** (không chỉ tên món) | Đúng bài báo: từ vựng grounding đa dạng là nơi LLMDet có lợi | 0 |
| **R4** | Chạy **E2a hai seed** (seed 2 thêm ~5 h, ~10 unit) | Ngưỡng chấp nhận +0,02; cần biết dao động giữa seed của chính thiết lập này để không kết luận nhầm | ~10 unit |
| **R5** | Pseudo-box và dữ liệu **sinh một lần, dùng chung** cho E2a/E2b; khóa bằng MD5 trong log | Loại khả năng chênh lệch do dữ liệu | 0 |
| **R6** | Báo cáo cả **mức hệ thống** (+ SigLIP) | Nếu LLM chỉ giúp detector mà SigLIP đã bù hết, kết luận thực tiễn khác kết luận mức detector | ~1 unit |

R1–R3, R5, R6 không đổi quyết định Q1–Q9 (chỉ làm đúng thiết kế LLMDet hơn). **R4 tốn thêm GPU** — bạn quyết.

---

## 4. Đọc kết quả thế nào (dự đoán ghi trước)

| Kết quả | Ý nghĩa | Viết trong báo cáo |
|---|---|---|
| E2b − E2a ≥ +0,02, CI không chứa 0 | LLM có ích đúng nơi bài báo dự đoán (khái niệm thiếu box) | Kết quả dương; giải thích qua caption vùng mô tả |
| 0 < Δ < 0,02 hoặc CI chứa 0 | Không đủ bằng chứng; có thể lợi ích nhỏ như bài báo (+0,9 AP trên quy mô lớn) | Kết quả âm có kiểm soát, nêu giới hạn quy mô |
| Δ < 0 có CI không chứa 0 | LLM gây hại ở quy mô nhỏ | Kết quả âm; nối với B5b-fl-lr (−0,016) |
| E2a cao gần OV-S1P-EN-lr (0,556) | Ảnh web thay được ảnh trong miền | Giá trị thực tiễn: thêm món mới chỉ cần ảnh web có tên |

Dự đoán ghi trước (mục 5 kế hoạch gốc): E2a 0,25–0,45; E2b − E2a từ 0 đến +0,04.

---

## 5. Rủi ro và phương án

| Rủi ro | Dấu hiệu | Phương án |
|---|---|---|
| Không đủ 120 ảnh/món | GATE_G41 CHƯA ĐẠT | thu thêm; ưu tiên ảnh tự chụp; không hạ cổng |
| Qwen-8B gọi sai tên món Việt | pilot > 5% sai tên | biến thể B đã đưa tên món; chỉnh prompt 1 lần |
| Pseudo-box kém | P < 0,6 hoặc R < 0,5 | dùng lọc SigLIP C1–C3 (ghi trước) |
| E2b quá 24 h trên L4 | log chậm | AUTO_RESUME qua 2 phiên; hoặc server 191 |
| Colab ngắt | runtime mới | luôn chạy trong ô code; checkpoint 2.000 vòng trên Drive |
| Rò rỉ ảnh test | ảnh web trùng ảnh test | clean_crawl.py loại mọi ảnh gần trùng ViFood-54 |
