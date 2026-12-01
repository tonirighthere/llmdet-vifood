# Kiểm tra rò rỉ dữ liệu / giao thức của nhánh OV (28/11/2026)

Lý do kiểm tra: có nhận xét review rằng việc chọn văn bản SigLIP `name_def` (cho AP_novel 0,414) có thể đã dựa trên test.

## 1. Văn bản SigLIP `name` hay `name_def`: đã chọn trên test, nay kiểm lại trên val

**Nguồn gốc của lựa chọn (đã truy lại):**
- `name_def` được chọn từ `scripts/vifood54/siglip_zeroshot_crops.py` (ngày 26/11). Script này so 3 kiểu văn bản trên
  **crop GT của test** (`instances_test.json`), ra top-1 novel: `name` 0,61, tên EN + tên Việt 0,54, `name_def` 0,68.
- Sau đó `PLAN_OV_PSEUDO_BOX.md` ghi "chốt trước khi xem bất kỳ số nào… như lần đo trước". Điều này đúng với đợt chạy
  đêm, nhưng "lần đo trước" chính là phép đo trên test.
- Trong `run_ov_pseudo_night.sh`, dòng 59, val chỉ được chạy với `name_def`; `name` chỉ chạy trên test.

Như vậy reviewer đúng: **lựa chọn kiểu văn bản là rò rỉ test** (mức nhỏ, chỉ là một lựa chọn 1 trong 3).

**Kiểm lại trên val** (OV-S1-EN, chỉ 46 lớp base, `topb` 40, cùng code; file `VAL_TEXT_BASE.md`):

| Văn bản | goc | v1 | v2 | v3 |
|---|---|---|---|---|
| `name` | 0,395 | 0,357 | 0,395 | 0,475 |
| `name_def` | 0,395 | 0,397 | 0,395 | **0,503** |

- Khi chọn chỉ bằng val, kết quả là **`name_def` + v3**, đúng cấu hình đã dùng. Với v3, `name_def` hơn `name` 0,028
  AP_base; với v1, hơn 0,040.
- **Kết luận:** các con số chính giữ nguyên, gồm OV-S1-EN + SigLIP 0,414 và OV-S1P-EN + SigLIP 0,564. Khi viết luận
  văn cần ghi đủ ba ý:
  1. lựa chọn ban đầu được gợi ý bởi một phép đo trên crop test;
  2. lựa chọn đã được kiểm lại theo giao thức sạch (val, chỉ lớp base) và cho cùng cấu hình;
  3. hàng chỉ dùng tên (0,369) vẫn được báo cáo làm ablation.
- Giới hạn của bước kiểm này:
  - val chỉ có lớp base, nên không đo được câu mô tả của 8 lớp novel tốt hay xấu;
  - việc kiểm lại diễn ra sau khi đã xem test (post-hoc). Tuy vậy quy tắc chọn là tất định (lấy AP_base val cao hơn)
    và hai bên cách nhau rõ, nên khó coi đây là chọn theo test.

## 2. Box novel thật của train dùng để chọn bản pseudo-box: rò rỉ giao thức nhỏ, giữ nguyên, ghi vào phần hạn chế

| Kiểm | Kết quả |
|---|---|
| Thông tin dùng | precision và recall của pseudo-box so với box novel thật của **train**, chỉ để chọn 1 trong 2 bản (gốc hoặc SigLIP) |
| Quy tắc | ghi trước khi train ("precision cao hơn và recall giảm < 10 điểm thì chọn SigLIP"), `PSEUDO_REPORT_siglip.md` |
| Ngưỡng có bị chỉnh theo box thật không | **không**: tham số mặc định của `make_pseudo_boxes.py` (`min_top`, `abs_thr`, `rel_thr`, `max_per_image`…) giống hệt giữa commit 25/11 (`63d42db`, trước khi có số đo) và `4380d2c` |
| Box thật có vào train không | không |

Kết luận: phần thông tin bị dùng rất ít (một lựa chọn nhị phân) và đã có quy tắc định trước. Nói chặt thì OV-S1P-EN
**không hoàn toàn** là giám sát yếu.

Có hai cách xử lý:
- (a) Ghi vào mục hạn chế. Đây là cách tối thiểu.
- (b) Train thêm bản pseudo-box gốc, mất 1 đêm, khoảng 8 giờ GPU, rồi báo cáo cả hai bản. Cách này cho thêm ablation
  về tác dụng của C1–C3 và cho một hàng hoàn toàn không dùng box thật.

## 3. Các điểm khác đã rà

| Điểm | Đánh giá |
|---|---|
| Chọn biến thể v1/v2/v3 | chọn trên val chỉ gồm lớp base (v3 0,503, so với v1 0,397 và v2 0,395), sạch. Tập 3 biến thể được nghĩ ra sau phép đo trên test của OV-S1 bản tiếng Việt cũ (26/11): có một bậc tự do nhỏ, nhưng không quyết định |
| `topb` 40, đệm crop 10%, top-3 / top-1 trong C1–C2 | cố định từ đầu, chưa từng chỉnh |
| `visual.definition` | có trong `taxonomy.json` từ 03/11 (commit `14e49bb`), viết cho pipeline caption, trước mọi thí nghiệm OV / SigLIP |
| Chọn checkpoint OV-S1P-EN | theo val chỉ gồm lớp base (iter 16000, 0,389), sạch |
| Test | mỗi mô hình chạy 1 lần; không có siêu tham số nào được chỉnh theo AP trên test |
| Phân rã lỗi và AP theo lớp trên test | chỉ dùng để chẩn đoán. Nếu dùng để chọn lớp nhắm tới ở vòng 2 (H3) thì phải ghi đây là định hướng; cổng quyết định của H3 chỉ dùng box thật của train |
| SigLIP pretrain trên dữ liệu web | không kiểm được ảnh ViFood (nếu lấy từ web) có nằm trong dữ liệu pretrain của SigLIP hay không. Ghi là hạn chế, giống mọi phương pháp dùng VLM pretrain |

## 4. Việc cần làm trong luận văn

1. Chương OV: thêm bảng ở mục 1 (val, `name` so với `name_def`), kèm câu giải thích ở mục 1.
2. Mục hạn chế:
   - việc chọn bản pseudo-box có dùng box thật của train (mục 2);
   - lựa chọn văn bản ban đầu được gợi ý từ test, sau đó đã kiểm lại trên val;
   - SigLIP có thể đã thấy ảnh tương tự trong dữ liệu pretrain.
3. Nếu còn một đêm GPU: train bản pseudo-box gốc (mục 2b) để báo cáo cả hai bản.
