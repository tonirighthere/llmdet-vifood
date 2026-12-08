# Kế hoạch kiểm tra lại nhánh LLM (LLMDet) trên ViFood-54 — RTX 3090

Ngày lập: 28/11/2026. Máy: server 191, 1 × RTX 3090 24 GB. Script: `scripts/vifood54/run_llm_retest_en.sh`.

> **Lịch chạy thực tế theo `sessions/PLAN_0712.md`** (G1 = R1, G2 = R2, F = B1-EN lr đúng, G4 = R4 `b5fl`). R3 (cặp lr đúng có/không LLM) không nằm trong lịch tới 7/12. Khi ổ đầy đặt `LEAN_CKPT=1`.

## 1. Vì sao phải chạy lại

Kết quả hiện có (B5b: Δ mAP +0,002, CI [−0,004; +0,007] so với B3b-EN; OV-W: AP_novel 0,089 so với 0,090) mới cho thấy
"LLM không giúp **trong cấu hình đã chạy**". Cấu hình đó lệch paper ở 3 điểm:

| # | Lệch | Hệ quả | Thí nghiệm sửa |
|---|---|---|---|
| 1 | Chưa dùng checkpoint LLMDet (detector đã được LLM giám sát trên ~1M ảnh) | Chưa thử con đường rẻ nhất để lấy lợi ích của LLM | R1, R2 |
| 2 | Bước căn chỉnh học cả LoRA (paper Step 1: LLM đứng yên, chỉ projector học) | LLM có thể bị lệch trước khi detector bắt đầu học | R3b (+ R4 tùy chọn) |
| 3 | `auto_scale_lr` (base_batch_size=16, batch thật 2) nhân lr với 0,125 | lr hiệu dụng thấp ~8 lần; nhánh LLM (lr 1e-4 → 1,25e-5) có thể học chưa đủ | R3a, R3b |

**Lỗi đã sửa trong lần cập nhật này:** ở `run_b5_v2_en.sh`, khi bật `ALIGN_FREEZE_LORA=1`, bước 2 vẫn nạp checkpoint căn chỉnh
*thường* (config ghi cứng `work_dirs/vifood54_b5_align_en/iter_2000.pth`), và file chọn checkpoint trên val bị trùng tên với
B5b → script sẽ lỗi hoặc so sai. Nay bước 2 nhận `load_from` đúng thư mục căn chỉnh của biến thể; mọi tên file kết quả có hậu tố
riêng (`fl`, `lr`, `s<seed>`).

## 2. Chuẩn bị (không cần GPU, ~15 phút)

```bash
cd ~/llmdet-vifood            # thư mục repo trên 191
git fetch origin
git checkout vifood54-en-pipeline
git pull
bash scripts/vifood54/run_llm_retest_en.sh check
```

Nếu `check` báo thiếu:

| File thiếu | Cách lấy |
|---|---|
| `annotations_en/train_od_rfs_lmm_v2.jsonl`, `train_vg_cap_rfs_lmm_v2.jsonl` | Giải nén `lmm_v2_annotations_en.zip` (2,9 MB, MD5 `028b1728f16b3c27b77845e111f4cc2a`, Trường gửi) tại gốc repo: `unzip lmm_v2_annotations_en.zip` |
| `annotations_en/train_od_rfs_lmm.jsonl`, `train_vg_cap_rfs_lmm.jsonl` (bước căn chỉnh dùng) | `python scripts/vifood54/captions/build_lmm_en.py` (đã chạy cho B5-EN lần 1) |
| `huggingface/llmdet/tiny.pth` | `huggingface-cli download fushh7/LLMDet tiny.pth --local-dir huggingface/llmdet` (script tự tách LLM ra `llmdet_swin_t_det.pth`) |
| checkpoint B1-EN, B3b-EN, preds B1/B3b | đã có trên 191 từ `run_en.sh`; nếu thiếu thì không chạy R2/R3 được — báo lại |

## 3. Các run

| Mã | Lệnh | Câu hỏi | Thời gian 3090 |
|---|---|---|---|
| R1 | `run_llm_retest_en.sh b0` | Zero-shot LLMDet so với MM-GDINO, cùng prompt 54 tên EN | ~30 phút |
| R2 | `run_llm_retest_en.sh b1l` | B1-L-EN (công thức B1-EN, khởi tạo LLMDet) so với B1-EN | ~3,5–4 giờ |
| — | `run_llm_retest_en.sh smoke` | 40 iter B5b_fl_lr: đủ VRAM, loss không NaN với lr cao | ~10 phút |
| R3a | `run_llm_retest_en.sh ctl` | Đối chứng: B3b-EN y hệt nhưng lr đúng, **không LLM** | ~3 giờ |
| R3b | `run_llm_retest_en.sh b5` | B5b: căn chỉnh khóa LoRA + lr đúng, so với R3a | ~5–6 giờ |
| R4 (tùy chọn) | `run_llm_retest_en.sh b5fl` | B5b khóa LoRA, lr cũ: tách tác dụng của riêng bước căn chỉnh | ~5–6 giờ |
| — | `run_llm_retest_en.sh eval` | Gộp bảng, bootstrap 1.000 lần | ~10 phút |

**Lịch đề xuất trên 191 (2 đêm):**

```bash
# ngày 1 (ban ngày, xen kẽ được): R1
bash scripts/vifood54/run_llm_retest_en.sh b0
# đêm 1: R2
tmux new -d -s retest 'bash scripts/vifood54/run_llm_retest_en.sh b1l 2>&1 | tee llmdet_vietnamese_food/work_dirs/llm_retest_b1l.log'
# ngày 2: smoke (xem mục 4), rồi đêm 2: R3a + R3b nối tiếp (~8–9 giờ)
bash scripts/vifood54/run_llm_retest_en.sh smoke
tmux new -d -s retest 'bash scripts/vifood54/run_llm_retest_en.sh ctl && bash scripts/vifood54/run_llm_retest_en.sh b5 && bash scripts/vifood54/run_llm_retest_en.sh eval 2>&1 | tee llmdet_vietnamese_food/work_dirs/llm_retest_r3.log'
```

Hoặc chạy hết một lèo (~13 giờ): `bash scripts/vifood54/run_llm_retest_en.sh all`.
Bị ngắt giữa chừng: chạy lại đúng lệnh, bước đã xong sẽ được bỏ qua (`iter_8000.pth` / `preds.pkl` đã có).

Seed thứ hai (chỉ khi R3b dương): `SEED=2 bash scripts/vifood54/run_llm_retest_en.sh ctl` rồi
`SEED=2 ALIGN_FREEZE_LORA=1 LR_FIX=1 bash scripts/vifood54/run_b5_v2_en.sh b` (bước căn chỉnh dùng chung).

## 4. Kiểm tra trong lúc chạy

1. **lr đã thật sự đổi chưa** (quan trọng nhất). So log cũ và mới:
   ```bash
   grep -i "scale" llmdet_vietnamese_food/work_dirs/vifood54_b3b_ft_en/*/*.log | head -3
   grep -i "scale" llmdet_vietnamese_food/work_dirs/vifood54_b3b_ft_en_lrfix/*/*.log | head -3
   grep -m3 " lr: " llmdet_vietnamese_food/work_dirs/vifood54_b3b_ft_en_lrfix/*/*.log
   ```
   Bản cũ phải có dòng mmengine báo đã tự scale LR; bản `_lrfix` không có, và cột `lr:` trong log phải ≈ 2e-5 (thay vì ≈ 2,5e-6).
2. **smoke:** dòng `freeze_lora: khóa ...M tham số LoRA` phải xuất hiện ở bước căn chỉnh; `loss`, `loss_lmm_image`,
   `d1.loss_lmm_region` không NaN/inf; `memory` < 23.000 MB. Nếu NaN → dừng, báo lại (không tự hạ lr).
3. **R1:** nếu mAP zero-shot của LLMDet ≈ 0 thì nghi checkpoint tách sai key (`strip_lmm.py`) → dừng R2, báo lại.

## 5. Kết quả cần gửi lại

- `grounding_data/vifood54/EVAL_LLMDET_BASE_EN.md` (R1, R2)
- `grounding_data/vifood54/EVAL_EN_B5V2BFLLR.md`, `EVAL_GROUNDING_EN_B5V2BFLLR.md`, `EVAL_GROUNDING_EN_VAL_B5V2BFLLR.md` (R3)
- `grounding_data/vifood54/EVAL_LLM_RETEST_EN_vs_*.md` (bảng gộp)
- log: `llm_retest_*.log` và 3 dòng `grep -i scale` ở mục 4

Không cần gửi checkpoint, trừ khi R2 hoặc R3b dương (khi đó gửi `best_det.pth` đã bỏ optimizer như lần trước).

## 6. Quy tắc quyết định (ghi trước khi chạy)

| So sánh | Kết luận "có tác dụng" khi | Nếu đạt | Nếu không đạt |
|---|---|---|---|
| R2: B1_L_EN vs B1_EN | Δ mAP > 0 và CI 95% không chứa 0 | Dùng LLMDet làm khởi tạo cho chuỗi chính (chạy B3b-L-EN sau) | Báo cáo: trọng số LLMDet không truyền sang món Việt ở quy mô này |
| R3: B5b_fl_lr_best vs B3b_EN_lr | Δ mAP ≥ +0,01, CI không chứa 0, **và** L2 R@1 không giảm quá 0,01 | Chạy seed 2 (cả R3a, R3b) trước khi kết luận | Kết luận cuối: loss LLM không giúp kể cả khi cài đúng paper |
| R3a vs B3b_EN (phụ) | — | Nếu lr đúng tốt hơn rõ: ghi vào báo cáo, cân nhắc chạy lại B1-EN với lr đúng | Giữ lr cũ, ghi nhận ở hạn chế |

Checkpoint so sánh: B5 chọn theo L2 R@1 trên val (như B5b cũ), đối chứng chọn theo mAP val (như B3b-EN). Bảng có cả bản
`_last` của hai bên để kiểm tra kết luận không phụ thuộc cách chọn checkpoint.

## 7. Dự đoán (ghi trước để đối chiếu)

| Run | Dự đoán | Lý do |
|---|---|---|
| R1 | mAP zero-shot LLMDet 0,08–0,13 (MM-GDINO 0,084) | Paper báo LLMDet hơn MM-GDINO vài điểm AP trên LVIS; tên món Việt hiếm trong dữ liệu của cả hai |
| R2 | Δ mAP 0 đến +0,02; xác suất CI không chứa 0 ~35% | Sau 16k iter fine-tune có box, khác biệt khởi tạo thường bị san bớt |
| R3a vs B3b_EN | Δ −0,01 đến +0,02 | lr cao hơn 8 lần có thể học nhanh hơn hoặc overfit 3k ảnh |
| R3b vs R3a | Δ −0,005 đến +0,01; xác suất đạt quy tắc ~20% | Paper chỉ +0,9 AP ở quy mô 1M ảnh; ở đây mỗi lớp đã có box |

Dù kết quả âm, sau R1–R3 nhóm viết được: *"Tái hiện đủ cơ chế LLM của LLMDet; trên 3k ảnh, loss LLM không cải thiện đo được
kể cả khi căn chỉnh đúng paper và lr đúng; lợi ích (nếu có) đến qua checkpoint LLMDet tiền huấn luyện ở quy mô lớn."*

## 8. Thứ tự với kế hoạch OV vòng 2

Cả hai dùng chung 191. Đề nghị: R1 → R2 → R3 (2 đêm) trước, rồi OV vòng 2 (`PLAN_OV_PSEUDO_ROUND2.md`, ~2 đêm). Lý do: nếu R2
dương thì OV vòng 2 nên khởi tạo từ LLMDet thay MM-GDINO. Muốn chạy song song thì thuê thêm 1 máy 24 GB cho một trong hai.
