# Kế hoạch OV pseudo-box vòng 2 (OV-S1P2-EN)

Ngày lập: 28/11/2026. Tiền đề: vòng 1 (OV-S1P-EN, 1 seed) đạt AP_novel 0,377 so với OV-S1-EN 0,090
(Δ +0,297, CI [+0,232; +0,363]), AP_base Δ +0,003. Trần tương ứng B1-EN (đủ box 54 lớp): AP_novel ≈ 0,468.
Pseudo-box vòng 1 (bản SigLIP, C1–C3): 976 box, precision 0,825, recall 0,543, 34 ảnh bị bỏ.

## 0. Mục tiêu và nguyên tắc

1. **Sạch giao thức:** mọi tham số pseudo-box chọn trên lớp *proxy base*, không nhìn box novel thật (train hay test).
   Box novel thật của train chỉ được đọc **một lần, sau khi đã chốt tham số**, để báo cáo precision/recall.
2. **Ghi trước** (pre-register) lưới tham số, tiêu chí chọn, quy tắc chấp nhận — commit file này trước khi chạy.
3. Tách được 3 nguồn biến thiên: tham số pseudo-box, proposer (S1 vs S1P), seed.

## 1. Thay đổi code cần làm (không cần GPU)

| File | Thay đổi |
|---|---|
| `scripts/vifood54/make_ov_split.py` | thêm `--novel-list a,b,c` (ghi đè danh sách novel mặc định) và `--exclude-novel` (bỏ hẳn 8 lớp novel thật khỏi cả train lẫn proxy). Mặc định giữ hành vi cũ. |
| `scripts/vifood54/weak/make_pseudo_boxes.py` | (a) thêm `--grid key=v1,v2,...` chạy lưới và xuất bảng P/R/số box/ảnh bỏ; (b) khi proposer đã biết lớp novel (S1P), thêm `--score-mode labeled` dùng điểm của đúng token nhãn ảnh thay cho điểm "không phân lớp" (obj). Mặc định giữ `obj`. |
| `run_ov_en.sh` | thêm chế độ `proxy` (train OV-S1-proxy) và `pseudo2` (sinh pseudo-box từ ckpt S1P). |

## 2. Các bước

### Bước 1 — Giả lập proxy để chọn tham số (≈ 3,5 giờ GPU)

- Lớp proxy (8 lớp base, cỡ dữ liệu và độ khó gần với 8 lớp novel): bánh bèo, bánh bột lọc, bánh căn, ngao sò,
  hủ tiếu, gà quay, bánh cuốn, rau xào. Ghi danh sách này cố định trước.
- Tạo split proxy: 38 lớp "base giả" có box; 8 lớp proxy chỉ giữ nhãn mức ảnh; 8 lớp novel thật **bị loại khỏi
  ảnh huấn luyện proxy** (bỏ box, không đưa tên vào prompt) để proxy không nhìn thấy chúng.
- Train OV-S1-proxy từ MM-GDINO, 16k iter, cùng config OV-S1.
- Sinh pseudo-box cho 8 lớp proxy với lưới (ghi trước):
  - `abs_thr ∈ {0.15, 0.20, 0.25}`, `rel_thr ∈ {0.5, 0.6}`, `sig_topk ∈ {3, 5}`, `max_per_image ∈ {8, 12}`
  - (24 cấu hình, chỉ inference + SigLIP đã cache → vài phút CPU/GPU)
- **Tiêu chí chọn (ghi trước):** recall lớn nhất với ràng buộc precision ≥ 0,80 và số ảnh bị bỏ ≤ 10% ảnh proxy.
  Hòa thì chọn cấu hình nhiều precision hơn.

### Bước 2 — Sinh pseudo-box vòng 2 (≈ 30 phút)

Áp cấu hình đã chốt, chạy song song 2 biến thể proposer:

| Mã | Proposer | Điểm chọn cụm |
|---|---|---|
| P2a | OV-S1-EN (như vòng 1) | obj |
| P2b | OV-S1P-EN | `labeled` (điểm token nhãn ảnh) + SigLIP |

Sau khi chốt, **đọc oracle box novel train một lần** để báo cáo P/R của P2a, P2b, vòng 1 (chỉ báo cáo, không chọn lại).
Quy tắc chọn biến thể đem train được ghi trước: **P2b nếu recall_proxy(P2b) > recall_proxy(P2a)** — đo trên proxy
(cần train thêm S1P-proxy) *hoặc* train cả hai (khuyến nghị nếu có GPU, tránh mọi bước chọn bằng oracle).

### Bước 3 — Train (≈ 3,5 giờ / run)

- OV-S1P2-EN: từ MM-GDINO, 16k iter, cùng config `grounding_dino_swin_t_vifood54_ov_s1p_od_en.py`, chọn ckpt theo val 46 lớp.
- **Seed 2 của OV-S1P-EN vòng 1** (bắt buộc): để biết biến thiên giữa seed. Không có run này thì không diễn giải được Δ vòng 2.
- (Tùy chọn) soát nhãn mức ảnh cơm tấm trong train trước khi sinh pseudo-box (nghi nhiễu nhãn ~35% gắn cờ).
  Nếu làm, ghi rõ là một thay đổi riêng, không gộp vào "hiệu ứng vòng 2".

### Bước 4 — Đánh giá

```
python scripts/vifood54/eval_ov.py --bootstrap 1000 --baseline <pkl OV-S1P-EN> <pkl OV-S1P2-EN>
python scripts/vifood54/ov_siglip_rescore.py ... --variant v2 --text name   # thêm SigLIP, văn bản chốt trên val
python scripts/vifood54/ov_decompose_novel.py ...                          # phân rã lỗi novel
```

Báo cáo: AP_novel, AP_base, AP theo 8 lớp novel, Δ ghép cặp so với S1P (seed 1 và seed 2), so với S1, % trần B1-EN.

### Quy tắc quyết định (ghi trước)

- **Chấp nhận vòng 2** nếu Δ AP_novel (S1P2 − S1P) ≥ +0,03, CI 95% không chứa 0, **và** lớn hơn |chênh lệch seed1 − seed2| của S1P,
  **và** AP_base giảm không quá 0,01.
- Ngược lại: giữ S1P vòng 1 làm kết quả chính; báo cáo vòng 2 như kết quả âm/trung tính kèm P/R pseudo-box.

## 3. Ngân sách GPU (RTX 3090/4090)

| Việc | Giờ |
|---|---|
| OV-S1-proxy | ~3,5 |
| Lưới pseudo-box proxy + sinh P2a/P2b | ~0,5 |
| OV-S1P2-EN | ~3,5 |
| OV-S1P-EN seed 2 | ~3,5 |
| (tùy chọn) S1P-proxy hoặc train cả P2a & P2b | +3,5 |
| Đánh giá + SigLIP | ~0,5 |
| **Tổng** | **~11,5 (15 nếu làm tùy chọn)** — 2 đêm |

## 4. Dự đoán kết quả (ghi trước để đối chiếu)

| Đại lượng | Vòng 1 | Dự đoán vòng 2 |
|---|---|---|
| Precision pseudo-box | 0,825 | 0,78–0,85 |
| Recall pseudo-box | 0,543 | 0,60–0,70 |
| AP_novel | 0,377 | 0,38–0,42 |
| AP_novel + SigLIP | 0,564 | 0,56–0,59 |
| AP_base | — | ±0,005 |

Lý do: 4/8 lớp novel (bánh pía, cao lầu, ốc, quẩy) đã ≈ trần B1-EN nên gần như không còn chỗ tăng; phần tăng
nếu có đến từ nem chua (.211 vs trần .370), bánh giò (.464 vs .522) và cơm tấm (.091 vs .552 — chủ yếu do
nhãn, pseudo-box tốt hơn không tự sửa được). CI hiện rộng ≈ ±0,065 nên xác suất Δ ≥ +0,03 với CI không
chứa 0 ước khoảng 25–35%. Rủi ro chính của P2b: confirmation bias (S1P đã học chính pseudo-box vòng 1 trên
cùng ảnh → tự khẳng định lỗi cũ, precision không tăng).

## 5. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Proxy không đại diện cho novel thật | báo cáo P/R trên cả proxy và oracle novel; nếu lệch > 0,1 thì ghi vào hạn chế |
| Loại 8 lớp novel làm giảm dữ liệu proxy | chỉ bỏ box/tên, ảnh vẫn giữ; ghi số ảnh |
| Seed 2 lệch nhiều (> 0,03) | kết luận vòng 1 cũng phải ghi kèm khoảng dao động seed |
| GPU bị chiếm | checkpoint mỗi 2000 iter, `--resume` |
