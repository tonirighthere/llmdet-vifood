# 26/11/2026 — Review toàn dự án và kế hoạch cải thiện

Phạm vi review: toàn bộ nhật ký `sessions/`, các file `EVAL_*.md`, config và log train của B1-EN / B3b-EN / B5*-EN,
phần cài đặt loss LLM trong `mmdet/models/detectors/grounding_dino.py`, dữ liệu caption cho LLM.
Không chạy job GPU nào. Số liệu mới trong file này lấy từ `preds.pkl` và `scalars.json` đã có trên máy.

---

## 1. Kết luận chính

1. **Hai lỗi cấu hình ảnh hưởng mọi run ViFood-54** (mục 2). Learning rate thực chỉ bằng 1/8–1/16 con số ghi trong
   config, và backbone + neck bị khóa hoàn toàn. Hệ quả: ở các run B5, detector gần như đứng yên, nên kết quả
   "B5 ≈ B3b" **chưa phải là bằng chứng LLM không giúp** — thí nghiệm chưa thực sự đo được điều đó.
2. **Điểm thấp là do gọi sai tên, không phải do khoanh sai** (mục 3). Bỏ qua tên lớp thì mAP là 0,610; mAP thật 0,387.
   Khoảng 0,27 mAP mất ở khâu gọi tên.
3. **Loss LLM, như đang cài, gần như không mang thông tin mới** (mục 4): đích của loss vùng là câu mẫu theo lớp, caption
   ảnh dựng từ nhãn, và LLM đã thuộc lòng caption (loss 0,13).
4. **Phép đo chưa đủ nhạy**: test 414 ảnh, mỗi mô hình 1 seed. Sai khác dưới ~0,01 mAP không phân biệt được.

Thứ tự ưu tiên vì vậy là: sửa nền (GĐ 0–1) → thêm khâu gọi tên (GĐ 2) → mới đo lại LLM (GĐ 3).

---

## 2. Hai lỗi cấu hình (đã kiểm trong code và log)

### 2.1 `auto_scale_lr` đang bật

`configs/grounding_dino_swin_t.py` dòng 374: `auto_scale_lr = dict(base_batch_size=16, enable=True)`.
Mọi config `*_vifood54_*` thừa kế dòng này (config ViFood-1K cũ `grounding_dino_swin_t_vifood.py` có tắt, bản 54 lớp thì không).
Log train ghi rõ: `LR is set based on batch size of 16 and the current batch size is 2. Scaling the original LR by 0.125.`

| Run | LR ghi trong config | Hệ số | **LR thực của detector** | LR thực phần LLM (×5) | Nguồn |
|---|---|---|---|---|---|
| B1-EN (batch 2) | 5e-5 | ×0,125 | **6,25e-6** | – | `scalars.json` |
| B3b-EN (batch 2) | 2e-5 | ×0,125 | **2,5e-6** | – | `scalars.json` |
| B5-EN lần 1 (batch 1) | 2e-5 | ×0,0625 | **1,25e-6** | 6,25e-6 | log 11/11 |
| B5ft-EN (batch 1) | 1e-5 | ×0,0625 | **6,25e-7** | – | `scalars.json` |
| B5a / B5b v2 (batch 2, train trên Vast) | 2e-5 | ×0,125 | 2,5e-6 | 1,25e-5 | suy từ config; log không có trên máy này |

BERT còn nhân thêm 0,1. Ghi chú "lr phần LLM 1e-4 như paper" trong config không đúng với thực tế: LLM học ở 6e-6 đến 1,25e-5.
Lưu ý thêm: `accumulative_counts=2` làm batch hiệu dụng là 4, nhưng auto-scale chỉ nhìn batch 2 của dataloader.

Ý nghĩa:
- B1-EN học chậm hơn dự định 8 lần. mAP val vẫn đang tăng khi lr giảm ở iter 12000 (0,404 → 0,406), `loss_cls` còn 0,74–1,0.
- B5ft-EN: detector học ở 6,25e-7, mAP val đi ngang 0,410 ± 0,001 suốt 8000 iter. Việc "hòa B3b-EN" là tất yếu, không nói
  gì về LLM.

### 2.2 `freeze_backbone=True`

`configs/grounding_dino_swin_t.py`: `freeze_backbone=True`. Trong `grounding_dino.py` (dòng 415–417, 949–951):
backbone và neck `requires_grad_(False)`, `extract_feat` chạy dưới `torch.no_grad()`.
Dòng `backbone: lr_mult=0.1` trong optimizer của B1 không có tác dụng.

Thiết lập này hợp với pretrain 1 triệu ảnh của paper. Với fine-tune miền hẹp, nơi cần phân biệt bánh chưng / bánh tét hay
mì Quảng / cao lầu, đặc trưng ảnh không được thích nghi. Gradient của loss LLM cũng chỉ tới được encoder / decoder.

Chưa biết mở backbone sẽ lợi bao nhiêu (3138 ảnh có thể overfit). Đây là giả thuyết cần chạy, không phải kết luận.

---

## 3. Điểm mất ở đâu — phân rã lỗi của B3b-EN trên test

Script mới: `scripts/vifood54/decompose_errors.py` (CPU, ~1 phút).

| Thiết lập | mAP | AP50 | Ý nghĩa |
|---|---|---|---|
| 0. Gốc (54 lớp) | 0,387 | 0,484 | – |
| 1. Bỏ qua lớp (chỉ định vị) | 0,610 | 0,806 | chất lượng khoanh |
| 2. Bỏ dự đoán của lớp không có trong ảnh | 0,581 | 0,724 | trần của bộ chọn lớp **mức ảnh** |
| 3. Sửa đúng nhãn cho box trùng GT | 0,653 | 0,819 | trần của bộ phân loại **mức box** |
| Prompt oracle (suy luận lại, `EVAL_PROMPT_ORACLE.md`) | 0,634 | 0,812 | – |
| Trung bình 49 lớp (bỏ 5 lớp thấp nhất) | 0,424 | – | 5 lớp AP ≈ 0 kéo 0,037 |

- Trong các box điểm ≥ 0,3 đã trùng GT, chỉ **75%** được gọi đúng tên (1020 đúng / 340 sai).
- AR@100 = 0,824: mô hình tìm thấy món.
- Prompt 54 tên dài 231 token (giới hạn 256): không bị cắt, không có `[UNK]`.

Kết luận: đòn bẩy lớn nhất là **khâu gọi tên** (tối đa +0,19 ở mức ảnh, +0,27 ở mức box). Loss LLM lúc train không nhắm
vào chỗ này; một bộ phân loại / VLM lúc suy luận thì có. Số đã đo: prompt do Gemini chọn cho 0,438 so với 0,372
(199 ảnh, `EVAL_VLM_PROMPT_VARIANTS.md`).

---

## 4. Vì sao loss LLM chưa giúp (ngoài lỗi LR)

| Nguyên nhân | Bằng chứng |
|---|---|
| Đích loss vùng là hàm của nhãn lớp | `region_captions` trong `*_lmm*.jsonl` là dict theo **id lớp** → một câu mẫu cho mỗi lớp. Thông tin trùng với loss phân loại |
| Caption ảnh dựng từ nhãn | tên, vị trí, số lượng lấy từ nhãn; phần riêng của ảnh ít và còn sai ("triangular rice cakes" cho bánh bèo) |
| LLM thuộc lòng caption | B5ft-EN: `loss_lmm_image` 0,60 → 0,13; `loss_lmm_region` 1,32 → 0,14. Caption v1 chỉ có 646 từ khác nhau, v2 có 1465 |
| Quy mô | paper dùng hơn 1 triệu ảnh có caption và đo zero-shot; ở đây 3138 ảnh, bài toán tập đóng có đủ box |
| Caption mô tả không phân biệt được cặp dễ nhầm | "noodles, broth, herbs" đúng cho cả bún bò Huế lẫn bún riêu |
| Phép đo | CI của Δ là ±0,005–0,01; 1 seed |

Hệ quả cho thiết kế: muốn LLM có ích lúc train thì phải cho nó **thông tin mà box không có**: ảnh mới chỉ có caption
(VinaFood21), tên novel qua pseudo-box, hoặc mô tả riêng từng món của caption v3 làm đích loss vùng.

---

## 5. Kế hoạch

Quy ước: mỗi run mới in LR thực ở log và ghi vào bảng kết quả. Chọn checkpoint / siêu tham số trên **val**; test chỉ chạy
một lần cho cấu hình đã chốt. So sánh then chốt chạy 3 seed.

### GĐ 0 — Sửa nền (0,5–1 ngày, hầu như không cần GPU)

| # | Việc | Chi tiết | Xong khi |
|---|---|---|---|
| 0.1 | Tắt auto-scale | thêm `auto_scale_lr = dict(base_batch_size=16, enable=False)` vào `..._vifood54_b1_od.py` (mọi config 54 lớp thừa kế từ đây; kiểm lại nhánh OV và `b5_align`) | log không còn dòng "Scaling the original LR" |
| 0.2 | Tham số hóa khóa backbone | `model=dict(freeze_backbone=False)` qua `--cfg-options`; đo VRAM batch 2 (Swin-T đã có `with_cp=True`) | smoke 40 iter chạy được |
| 0.3 | Chốt nhãn nhóm A | gộp `dessert` → `other dish`, bỏ `sliced beef`, đổi tên hiển thị chả giò → giò lụa (`PROPOSAL_merge_classes.md`). Làm **trước** khi train lại | 52 lớp, sinh lại dữ liệu |
| 0.4 | Soát nhãn nhóm C | squid, grilled pork noodle bowl, boiled chicken, clear vegetable soup ↔ dipping sauce, bánh căn | ghi số box sửa |
| 0.5 | Mốc YOLO11m | lệnh có sẵn ở `RUNBOOK_OV_PSEUDO.md` mục 5 (~1 h) | `EVAL_YOLO.md` |
| 0.6 | LLMDet zero-shot | `ONLY_B0=1 bash scripts/vifood54/run_llmdet_base_en.sh` (~5 phút; `huggingface/llmdet/llmdet_swin_t_det.pth` đã có) | `EVAL_LLMDET_BASE_EN.md` |
| 0.7 | Giao thức đo | 3 seed cho mốc chính; bảng so ghép cặp; kèm bảng phân rã lỗi (`decompose_errors.py`) cho mỗi mô hình | mẫu bảng trong `EVAL_*.md` |

Cách đọc 0.5: YOLO ≫ 0,39 → pipeline Grounding DINO còn lỗi; YOLO ≈ 0,39 → trần do nhãn / dữ liệu, ưu tiên 0.3–0.4.

### GĐ 1 — Train lại mốc B1 đúng cách (GPU ~16–20 h trên 3090, hoặc thuê 4090)

Cùng dữ liệu, cùng lịch 16k iter, chỉ đổi LR thực và việc khóa backbone:

| Run | LR thực | Backbone | Ghi chú |
|---|---|---|---|
| B1-EN (đã có) | 6,25e-6 | khóa | mốc cũ, val 0,406 / test 0,384 |
| R1 | 2,5e-5 | khóa | tách riêng tác dụng của LR |
| R2 | 2,5e-5 | mở, lr_mult 0,1 | tách riêng tác dụng của backbone |
| R3 | 5e-5 | mở, lr_mult 0,1 | LR mà nhóm định dùng ban đầu |
| R4 | LR tốt nhất | tốt nhất | khởi tạo từ **LLMDet-T** thay MM-GDINO-T (= B1-L) |

- Chọn theo mAP val. Cấu hình thắng chạy thêm 2 seed.
- R4 so với cấu hình thắng là phép đo sạch đầu tiên cho câu hỏi "giám sát LLM (ở quy mô pretrain) có giúp miền món Việt không".
- **Cổng G1**: nếu cấu hình tốt nhất hơn B1-EN ≥ 0,02 mAP val (ngoài dao động seed) → lấy làm mốc mới, train lại B3b trên nó.
  Nếu không hơn → giữ B1-EN cũ, ghi kết quả âm, đi thẳng GĐ 2.
- Tùy chọn (thuê GPU): Swin-B / Swin-L (trọng số MM-GDINO và LLMDet đều công khai) với cấu hình thắng.

### GĐ 2 — Khâu gọi tên lúc suy luận (đòn bẩy lớn nhất; phần lớn đánh giá offline trên `preds.pkl`)

| # | Việc | Cách làm | Trần |
|---|---|---|---|
| 2.1 | Bộ phân loại đa nhãn mức ảnh | SigLIP so400m (đã có ở `huggingface/`): linear probe rồi fine-tune trên 3138 ảnh train; thêm ảnh VinaFood21 cho 7 lớp trùng tên. Chấm lại: `s' = s · p(lớp \| ảnh)^α`, α chọn trên val | 0,581 |
| 2.2 | Bộ phân loại crop | SigLIP trên ~18 nghìn crop GT của train (có xê dịch box). Chấm lại: `s' = s^(1−β) · p(lớp \| crop)^β` | 0,653 |
| 2.3 | VLM phân xử cặp dễ nhầm | Gemma / Qwen-VL cục bộ, chỉ hỏi khi 2 lớp đứng đầu thuộc cặp đã biết (chưng/tét, Quảng/cao lầu, ngao sò/ốc, bánh canh/bún riêu) | – |
| 2.4 | Hoàn tất T9 | chạy nốt 215 ảnh thiếu; thử VLM cục bộ thay Gemini (hết quota) | 0,634 |

- 2.1 và 2.2 không phải train lại detector, mỗi cái vài giờ. Ngưỡng / α / β chỉ chỉnh trên val.
- Bảng báo cáo: full54 → +phân loại ảnh → +phân loại crop → +VLM → oracle.
- Đây cũng là nơi "LLM/VLM giúp" đo được rõ, và khớp với pipeline đồ án (VLM khám phá món → detector khoanh).
- **Cổng G2**: nếu 2.1 + 2.2 đưa mAP test ≥ 0,48 → đưa vào demo; nếu < 0,43 → xem lại chất lượng crop / nhãn trước khi làm 2.3.

### GĐ 3 — Đo lại loss LLM cho đúng (câu hỏi của luận văn)

Chỉ làm sau GĐ 1, trên mốc mới.

| # | Việc | Chi tiết |
|---|---|---|
| 3.1 | B3b′ và B5′ cùng LR thực | detector cùng LR ở cả hai; phần LLM 1e-4 **thực**; bước căn chỉnh với `freeze_lora` (code đã có). 3 seed mỗi bên |
| 3.2 | Đích loss vùng riêng từng món | lấy chi tiết đã kiểm chứng theo crop của caption v3 (`describe` / `verify`) thay câu mẫu theo lớp |
| 3.3 | Ảnh chỉ có caption | VinaFood21 (4831 ảnh đã lọc, có thể mở rộng) vào train chung: loss LLM trên ảnh không có box. Đây là chỗ đầu tiên LLM mang thông tin mới |
| 3.4 | OV: pseudo-box | chạy `run_ov_en.sh pseudo` (code xong, chưa chạy) với LR đã sửa; chạy lại OV-S1 / OV-W cùng LR để so |
| 3.5 | Hoàn tất caption v3 | describe dừng ở ~1296/1569 của nửa đầu; cần cho 3.2 |

Chỉ số đọc: ΔmAP ghép cặp, AP lớp hiếm, L2 R@1, độ chính xác tên trên các cặp dễ nhầm, AP_novel.

**Quy tắc dừng**: nếu sau 3.1–3.3, CI của Δ (gộp 3 seed) vẫn chứa 0 → ghi là kết quả âm kèm phân tích độ nhạy
(hiệu ứng nhỏ hơn X mAP với 3138 ảnh). Đóng góp của luận văn khi đó dựa trên: bộ dữ liệu + pipeline, khâu gọi tên (GĐ 2),
so sánh khởi tạo LLMDet / MM-GDINO (R4), và phân tích vì sao giám sát LLM cần quy mô.

### GĐ 4 — Dữ liệu và báo cáo

- Thêm ảnh cho lớp < 60 ảnh train (13 lớp) và lớp test < 12 box (AP rất nhiễu).
- Cân nhắc tăng tập test (hoặc báo cáo thêm trên val + test cho cấu hình đã chốt) để CI hẹp hơn.
- Bảng luận văn: mỗi hàng có mAP ± CI, Δ ghép cặp, LR thực, backbone khóa / mở, số seed.

---

## 6. Thứ tự và chi phí

| Thứ tự | Việc | GPU | Phụ thuộc |
|---|---|---|---|
| 1 | GĐ 0.1, 0.2, 0.6, 0.5 | ~1,5 h | – |
| 2 | GĐ 0.3, 0.4 (người soát nhãn) | – | – |
| 3 | GĐ 2.1, 2.2 trên B3b-EN hiện có | vài giờ | – (chạy song song với 2) |
| 4 | GĐ 1: R1–R3, rồi R4 và seed | ~16–28 h | 0.1–0.3 |
| 5 | GĐ 2 chấm lại trên mốc mới; 2.3, 2.4 | vài giờ | 4 |
| 6 | GĐ 3 | ~30–40 h | 4, caption v3 |

Việc 3 không phụ thuộc gì và có trần cao nhất, nên bắt đầu ngay cùng lúc với việc 1.

## 7. Những gì chưa kiểm

- Chưa chạy lại thí nghiệm nào; mức tăng từ sửa LR và mở backbone là giả thuyết.
- Log train B5a / B5b (Vast) không có trên máy này; LR thực của chúng suy từ config.
- Chưa mở ảnh để soát nhãn; nhận định về nhãn dựa trên `PROPOSAL_merge_classes.md` và AP theo lớp.
