# Hướng dẫn thu ảnh món mới cho nhánh LCS (G4.1, giai đoạn 4) — 14/12/2026

Mục đích: tạo **D2** = ảnh 8 món novel **không có box**, mỗi thư mục là một món (= nhãn mức ảnh), để chạy
nhánh LCS + pseudo-box giống LLMDet (`sessions/PLAN_LLM_GROUNDINGCAP.md`, mục 2 và 9).
Ảnh chỉ dùng cho nghiên cứu trong đồ án: **ghi nguồn từng ảnh, không phát hành lại bộ ảnh**.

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

## 6. Gán box 100 ảnh (chỉ để đo chất lượng pseudo-box)
- Danh sách: `crawl_d2/box_annot_sample.txt` (chọn ngẫu nhiên seed 0 sau lọc, ~12–13 ảnh/lớp).
- Gán box **chỉ cho món đích của thư mục** (mỗi chiếc/đĩa một box, quy ước giống ViFood-54), xuất COCO JSON
  `crawl_d2/box_annot_100.json`. Công cụ: CVAT hoặc Label Studio như lúc gán ViFood-54.
- Không dùng 100 ảnh này để chọn ngưỡng hay để train; chỉ đo precision/recall pseudo-box (cổng G4.4: P ≥ 0,6, R ≥ 0,5).
