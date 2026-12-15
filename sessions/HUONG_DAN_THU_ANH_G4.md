# Hướng dẫn thu ảnh món mới cho nhánh LCS (G4.1, giai đoạn 4) — 14/12/2026

Mục đích: tạo **D2** = ảnh 8 món novel **không có box**, mỗi thư mục là một món (= nhãn mức ảnh), để chạy
nhánh LCS + pseudo-box giống LLMDet (`sessions/PLAN_LLM_GROUNDINGCAP.md`, mục 2 và 9).
Ảnh chỉ dùng cho nghiên cứu trong đồ án: **ghi nguồn từng ảnh, không phát hành lại bộ ảnh**.

## 0. Quy trình BÁN TỰ ĐỘNG (15/12) — dùng quy trình này

Máy làm phần nặng: thu URL từ nguồn mở, tải ảnh, lọc trùng, và để VLM gợi ý giữ hay loại. Người chỉ làm hai việc: (a) dán thêm URL cho món còn thiếu, (b) duyệt ảnh trên trang lưới. Các mục 1–6 bên dưới vẫn đúng cho phần việc của người (tiêu chí nhận/loại, pháp lý, gán box).
Quyết định và lý do: `sessions/PLAN_LLM_GROUNDINGCAP.md`, mục 9.4.

| Bước | Ai | Lệnh (ô code Colab, runtime L4, **không** chạy setup_colab.sh) | Thời gian |
|---|---|---|---|
| 0. Mount Drive + vào repo | Trường | dùng lại ô 1 của notebook caption (mount, `git pull`, `%cd` repo) | 2 phút |
| 1. Thu URL nguồn mở | máy | `!bash scripts/vifood54/colab/crawl_d2.sh collect` | 10–40 phút (Openverse ẩn danh chậm) |
| 1b. Lấy ảnh từ trang món ăn | máy | `!bash scripts/vifood54/colab/crawl_d2.sh pages` — trang tìm kiếm Điện máy XANH/Foody/Cookpad cài sẵn + mọi link trang dán vào `crawl_raw/<lớp>/pages*.txt` (Pinterest/Tripadvisor dựng bằng JS thường ra 0 ảnh: dùng tiện ích chép URL ảnh → `urls*.txt`) | 20–60 phút |
| 2. Tải ảnh | máy | `!bash scripts/vifood54/colab/crawl_d2.sh fetch` | 10–20 phút |
| 3. Lọc tự động | máy | `!bash scripts/vifood54/colab/crawl_d2.sh clean` | 5–10 phút |
| 4. VLM sàng lọc + trang duyệt | máy (GPU) | `!bash scripts/vifood54/colab/crawl_d2.sh screen` | cài vLLM ~5 phút + ~1 s/ảnh |
| 5. Xem số lượng | ai cũng được | `!bash scripts/vifood54/colab/crawl_d2.sh status` | — |
| 6. Dán thêm URL cho món thiếu | Trường + thành viên | tải lên `MyDrive/vifood/crawl_raw/<lớp>/` các file `urls*.txt` (vd. `urls_truong.txt`; mỗi dòng: `URL_ảnh URL_trang`; được dán thừa ảnh rác — VLM + người lọc sau), rồi chạy lại bước 2 → 3 → 4 | tùy món |
| 7. Duyệt | Trường + thành viên | tải `MyDrive/vifood/crawl_d2/review/review_<lớp>.html` về máy, mở bằng Chrome/Edge (xem bên dưới) | ~1 giờ/2 người |
| 8. Chốt D2 | Trường | đưa các file `review_<lớp>__<tên>.json` vào `MyDrive/vifood/crawl_d2/review/decisions/`, rồi `!bash scripts/vifood54/colab/crawl_d2.sh apply` | 1 phút |
| 9. Caption D2 | máy (GPU) | `!ALLOW_8B=1 MODEL=Qwen/Qwen3-VL-8B-Instruct bash scripts/vifood54/colab/caption_qwen.sh d2` | ~0,5–1 s/ảnh |

**Cách duyệt (bước 7):**

- Mỗi món có một trang. Ảnh xếp theo gợi ý của VLM: `keep` trước, rồi `check`, `reject` sau cùng. Ảnh `reject` mặc định ở trạng thái loại (mờ, viền đỏ).
- Bấm vào ảnh để đổi Giữ ↔ Loại. Nút 🔍 để phóng to. Đầu trang có định nghĩa món và danh sách món dễ nhầm.
- Ưu tiên lướt nhanh nhóm `keep`. Xem kỹ nhóm `check`. Lướt nhóm `reject` để cứu ảnh đúng bị VLM loại nhầm.
- Nhập tên người duyệt, bấm **Xuất quyết định**, rồi đưa file .json lên Drive. Trạng thái tự lưu trên trình duyệt; xuất lại lần nữa thì file mới nhất thắng.
- Hai người có thể duyệt cùng một món. Ảnh bị bất kỳ ai loại sẽ bị loại.
- Nếu có ảnh mới (sau khi chạy lại bước 2–4): mở trang mới sinh **trên cùng trình duyệt**; các quyết định cũ vẫn còn. Ảnh chưa có trong lần xuất trước có nhãn **"MỚI"**, xem riêng bằng bộ lọc "Ảnh MỚI". Duyệt phần mới rồi xuất lại.
- **Mỗi món chỉ một người duyệt.** Ảnh bị bất kỳ ai loại sẽ bị loại, nên người thứ hai xuất file mà không xem kỹ có thể làm mất ảnh "soft" người kia đã cứu.

**Mục tiêu số lượng:** **≥ 200 ảnh giữ mỗi món** sau duyệt. Cổng chính thức vẫn là ≥ 120, nhưng bước pseudo-box (p4h) có thể bỏ bớt ảnh có ít box (mục 9.4, điểm 6).

**Token Openverse (không bắt buộc, giúp bước 1 nhanh hơn):** đăng ký miễn phí bằng email, xác minh email, rồi lưu `OPENVERSE_CLIENT_ID` / `OPENVERSE_CLIENT_SECRET` vào Colab Secrets. Trước bước 1, chạy:
`import os; from google.colab import userdata; os.environ.update({k: userdata.get(k) for k in ('OPENVERSE_CLIENT_ID','OPENVERSE_CLIENT_SECRET')})`

**Không làm:**

- Không cào Google/Bing bằng script.
- Không dùng SigLIP đã fine-tune hoặc ảnh novel của ViFood-54 để chọn ảnh (lộ nhãn novel).
- Không commit `crawl_raw/` hay `crawl_d2/`.

## 1. Mục tiêu số lượng

| Lớp (thư mục) | Món | Nhận biết bằng mắt (taxonomy) | Từ khóa tìm (Việt / Anh) |
|---|---|---|---|
| `banh_gio` | bánh giò | bánh hình chóp bọc lá chuối, vỏ bột trắng đục, nhân thịt sẫm | bánh giò, bánh giò nóng / "banh gio" pyramid rice dumpling |
| `banh_pia` | bánh pía (bánh bía) | bánh tròn dẹt vỏ nhiều lớp trắng ngà, dấu chữ đỏ, lát cắt nhân vàng | bánh pía Sóc Trăng, bánh pía sầu riêng / "banh pia" |
| `cao_lau` | cao lầu | tô sợi to dẹt vàng nâu ít nước, xá xíu viền đỏ, rau xanh | cao lầu Hội An / "cao lau" noodles |
| `com_tam` | cơm tấm (cơm sườn) | đĩa hạt cơm nhỏ, sườn nướng nâu sẫm, trứng hấp vàng, dưa chuột | cơm tấm sườn bì chả / "com tam" broken rice |
| `nem_chua` | nem chua | khối nhỏ hình chữ nhật bọc lá chuối, mặt cắt hồng đỏ, buộc lạt | nem chua Thanh Hóa / "nem chua" fermented pork |
| `sup_cua` | súp cua | chén súp sánh trắng đục, trứng cút, nấm đen, ngò | súp cua trứng cút / Vietnamese crab soup |
| `oc` | ốc | vỏ xoắn nâu có đốm, nhiều con trong đĩa | ốc len xào dừa, ốc hương, ốc luộc / Vietnamese sea snails |
| `quay` | quẩy (giò cháo quẩy) | thanh bột chiên vàng dài, phồng, hai thanh dính nhau | quẩy, giò cháo quẩy / "quay" fried dough sticks |

- Thu **200–300 ảnh mỗi lớp** (sau lọc thường mất 20–40%). **Cổng: ≥ 120 ảnh sạch mỗi lớp** sau `clean_crawl.py`.
- Chia việc gợi ý: mỗi người 4 lớp; xong lớp nào chạy lọc thử lớp đó (mục 5) để biết còn thiếu bao nhiêu.

## 2. Ảnh được nhận / bị loại

**Nhận:** ảnh chụp thật, món đích **nhìn rõ** (chiếm ≥ khoảng 10% ảnh), có thể kèm món khác, rau, nước chấm,
nhiều góc chụp, quán xá hay nhà làm; ảnh cận cảnh lát cắt (bánh pía, nem chua) được.
**Loại (không lưu):**
- ảnh ghép nhiều khung (collage), ảnh chụp màn hình, ảnh có chữ quảng cáo / logo / watermark lớn đè lên món;
- ảnh vẽ, ảnh 3D, ảnh do AI tạo, ảnh minh họa thực đơn;
- ảnh không thấy món (chỉ bao bì, hộp, biển hiệu), ảnh mờ nặng, ảnh nhỏ hơn 200 px cạnh ngắn;
- món dễ nhầm **không phải món đích**: bánh tét/bánh chưng (≠ bánh giò), mì Quảng (≠ cao lầu), cơm thường không sườn
  (≠ cơm tấm), chả lụa (≠ nem chua), cháo không có quẩy (≠ quẩy), ngao/sò/hến (≠ ốc), súp không có cua (≠ súp cua);
- ảnh có **người rõ mặt** (cắt bỏ hoặc không lấy).
Một ảnh có **hai món novel** (ví dụ cháo + quẩy + ốc): đặt vào thư mục món chiếm nhiều diện tích hơn, ghi `note=multi:<món kia>`.

## 3. Cấu trúc thư mục và đặt tên

```
crawl_raw/                      (đặt trên Drive chung: MyDrive/vifood/crawl_raw/)
  sources.csv
  banh_gio/0001.jpg 0002.jpg ...
  banh_pia/...
  ...  (đúng 8 tên thư mục ở bảng trên, không thêm thư mục khác)
```
- **Cách nhanh (khuyên dùng):** dán link ảnh vào `crawl_raw/<lớp>/urls.txt` (mỗi dòng `<URL ảnh> <URL trang>`), rồi chạy
  `python scripts/vifood54/crawl/fetch_urls.py --raw <crawl_raw>`: script tự tải, đặt tên `0001.jpg…`, ghi `sources.csv`.
- Ảnh tự chụp: chép vào thư mục lớp với tên `self_001.jpg…`, tự thêm dòng vào `sources.csv` (`url=self`).
- Tên file: số thứ tự 4 chữ số theo từng lớp (`0001.jpg`), đuôi `.jpg/.jpeg/.png/.webp`. Không đổi kích thước, không nén lại.
- `sources.csv` (UTF-8, một dòng mỗi ảnh — **ảnh thiếu dòng sẽ bị loại**):

  | filename | class | url | site | note |
  |---|---|---|---|---|
  | com_tam/0001.jpg | com_tam | https://… (link ảnh; `self` nếu tự chụp) | tên trang | page=<link trang> / multi:quay |

- Ảnh **tự chụp** được khuyến khích: `url` = `self`, `site` = tên người chụp.

## 4. Lưu ý pháp lý và đạo đức
- Chỉ dùng nội bộ cho nghiên cứu, trích nguồn trong báo cáo dạng "ảnh thu từ web, danh sách nguồn kèm theo".
- Ưu tiên ảnh từ trang cho phép tái sử dụng (Wikimedia Commons, Unsplash, Pexels…) và ảnh tự chụp; không lấy ảnh
  ở trang cấm sao chép rõ ràng.
- Không đưa bộ ảnh lên GitHub / nơi công khai (thư mục `crawl_raw/` và `grounding_data/vifood54/crawl_d2/` không commit).

## 5. Lọc và kiểm tra cổng (Trường hoặc thành viên chạy)

```bash
# máy có Python + Pillow + numpy và đủ ảnh ViFood-54 (máy Trường hoặc Colab sau setup_colab.sh)
python scripts/vifood54/crawl/clean_crawl.py --raw <đường dẫn crawl_raw> --out grounding_data/vifood54/crawl_d2
```
- Loại tự động: ảnh hỏng, cạnh ngắn < 200 px, ảnh đen trắng, **gần trùng bất kỳ ảnh ViFood-54 nào** (để val/test sạch),
  trùng nội bộ (ảnh trùng ở hai lớp khác nhau bị bỏ cả hai), ảnh thiếu nguồn.
- Đọc `crawl_d2/GATE_G41.md`: lớp nào "CHƯA ĐẠT" thì thu thêm vào `crawl_raw/<lớp>/` rồi chạy lại vào thư mục `--out` mới.
- Soát tay nhanh **10% mỗi lớp** trong `crawl_d2/images/<lớp>/` theo mục 2; ảnh sai đưa ra khỏi `crawl_raw` và chạy lại.

## 6. Gán box 100 ảnh (chỉ để đo chất lượng pseudo-box) — cập nhật 16/12

**Làm SAU khi đã duyệt xong và chạy `crawl_d2.sh apply`.** Lý do: 100 ảnh được chọn từ tập D2 cuối cùng.

1. **Trường (Colab):** `!bash scripts/vifood54/colab/crawl_d2.sh annot-export` sẽ tạo trong `MyDrive/vifood/crawl_d2/annot100/`:
   - `annot100_images.zip`: 100 ảnh, khoảng 12–13 ảnh/món, đã xoay đúng chiều theo EXIF, tên `<món>__<file>.jpg`;
   - `labels_cvat.json` và `labels_labelstudio.xml`: 8 nhãn.

   Chia sẻ thư mục này cho thành viên.
2. **Thành viên, nếu dùng CVAT** (app.cvat.ai, tài khoản miễn phí):
   - Projects → **+** → Create project, tên `vifood_d2_box100`.
   - Tab **Raw**: dán nội dung `labels_cvat.json` → Submit.
   - Trong project, **Create task** → kéo thả `annot100_images.zip` → Submit & Open.
   - Vẽ box bằng công cụ Rectangle.
   - Xong thì vào Menu → **Export task dataset** → chọn **COCO 1.0** → tải về file zip, trong đó có `annotations/instances_default.json`.
3. **Thành viên, nếu dùng Label Studio:**
   - Tạo project, dán `labels_labelstudio.xml` vào Labeling Setup → Code, rồi import các ảnh đã giải nén.
   - Xong thì Export → **COCO**.
4. **Quy tắc vẽ** (giống lúc gán ViFood-54; đã ghi trước ở plan mục 4):
   - **Chỉ vẽ box cho MÓN ĐÍCH** (món của thư mục, cũng là tiền tố tên file), dùng nhãn trùng tên thư mục. Không vẽ các món khác.
   - **Mỗi chiếc / đĩa / tô / phần là một box**, sát mép, **theo đúng quy ước khung đã dùng khi gán ViFood-54** (cùng cách xử lý đồ đựng như tô, đĩa, lá gói). Ví dụ 5 chiếc bánh pía rời nhau là 5 box; một đĩa ốc là 1 box.
   - Món bị che hơn 70% hoặc quá nhỏ (dưới khoảng 20 px) thì bỏ qua.
   - Ảnh nào thực ra không có món đích thì để trống, không vẽ gì, và ghi tên file lại để báo Trường.
5. **Trường (Colab):** đưa file COCO lên Drive rồi chạy
   `!COCO=/content/drive/MyDrive/vifood/crawl_d2/annot100/instances_default.json bash scripts/vifood54/colab/crawl_d2.sh annot-import`
   → tạo ra `crawl_d2/box_annot_100.jsonl` (script tự kiểm: đủ ảnh, đúng kích thước, đúng nhãn).
6. **Không dùng 100 ảnh này để chọn ngưỡng hay để train.** Chỉ dùng để đo precision/recall của pseudo-box (cổng G4.4: P ≥ 0,6 và R ≥ 0,5; tính cùng lớp, IoU ≥ 0,5, giống `make_pseudo_boxes.py`).
