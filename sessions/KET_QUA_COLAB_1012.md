# 10/12/2026 — Kết quả giai đoạn 2 GVHD chạy trên Colab (2 × L4)

File gốc: Drive email Pro+ `MyDrive/vifood/results_gvhd/` (EVAL_CI_CLOSED_EN_all.md, EVAL_OV_EN_lr_CI.md,
EVAL_OV_SIGLIP_EN_lr.md, EVAL_GROUNDING_CI.md, logs/). Bootstrap 1.000 mẫu, Δ thực tế, CI phân vị.
Sanity: 6 mô hình chạy lại trùng số đã báo cáo tới 3 chữ số (B1-EN-lr10k 0,520, B3b-EN-lr 0,438, OV-S1-EN-lr 0,460,
OV-S1P-EN-lr 0,525, B1-EN 0,384, B3b-EN 0,387).

## Mục 3 — B1-EN-lr đủ 16k (train tiếp từ iter 10000, AUTO_RESUME)
- mAP val: 10k 0,545 → 12k 0,542 → **14k 0,559 (best)** → 16k 0,558.
- Test (best 14k): **mAP 0,543** (10k: 0,520), AP50 0,663, AR@100 0,856; hiếm 0,462 / thường 0,566 / phổ biến 0,582.
- So với B3b-EN-lr: +0,105 [+0,086; +0,127]; với B1-EN (lr cũ): +0,160 [+0,135; +0,186].
- Lỗi đã sửa trong lúc chạy: có 2 file best (10k chép vào + 14k) và script lấy `head -1` -> test nhầm 10k;
  đã đổi sang iter lớn nhất (`sort -V | tail -1`) ở run_ov_lr.sh, run_gvhd_colab.sh, run_gvhd_191.sh, vifood54_core.py.

## Trần OV mới (B1-EN-lr16k*) — thay đổi kết luận "94% trần"
- AP_novel trần = **0,618** (bản 10k: 0,593).
- OV-S1P-EN-lr 0,556 = **90%** trần; Δ = −0,062 [−0,097; −0,023] → **phân biệt được** (trước: 94%, CI chứa 0).
- OV-S1P-EN-lr − OV-S1-EN-lr: +0,484 [+0,421; +0,569] (đã là Δ thực tế; v2.4 in +0,496).

## Mục 5 — SigLIP (v3, đã chốt trên val) ở lr đúng
| | AP_novel | Δ AP_novel so với không SigLIP | Δ AP_base |
|---|---|---|---|
| OV-S1-EN-lr + SigLIP name_def | 0,348 | +0,277 [+0,239; +0,402] | +0,028 [+0,004; +0,048] |
| OV-S1-EN-lr + SigLIP name | 0,291 | +0,219 [+0,185; +0,334] | +0,025 |
| OV-S1P-EN-lr + SigLIP name_def | **0,608** | +0,052 [+0,014; +0,092] | +0,032 [+0,006; +0,053] |
| OV-S1P-EN-lr + SigLIP name | 0,544 | −0,012 [−0,043; +0,027] | +0,029 |
- OV-S1P-EN-lr + SigLIP (0,608) so với trần 0,618: Δ −0,010 [−0,051; +0,036] → chưa phân biệt được (~98% trần, hệ thống).
- Mô tả hình thái (name_def) quan trọng: với S1P, chỉ tên thì SigLIP không giúp.
- Độ trễ: ~550–575 s / 414 ảnh trên L4 (top-40 box/ảnh, gồm nạp mô hình) ≈ 1,3 s/ảnh. VRAM chưa đo được (log ghi sau khi tiến trình thoát).

## Mục 7 — CI tập đóng (Δ thực tế) — khớp kết luận cũ
- B5b-fl-lr − B3b-EN-lr: −0,016 [−0,027; −0,006] (thấp hơn). B5b − B3b-EN: +0,002 [−0,004; +0,006].
- B1-L-EN − B1-EN: −0,013 [−0,030; +0,004]. B5ft-EN − B3b-EN: +0,002 [−0,001; +0,006].

## Mục 7 — Grounding có CI (414 ảnh test, theo ảnh)
| Mô hình | R@1 tên | L1 | L2 | L2 + hương vị |
|---|---|---|---|---|
| B1-EN-lr16k | 0,906 | 0,766 | 0,633 | 0,669 |
| B3b-EN-lr | 0,865 | 0,855 | **0,896** | 0,892 |
| B5b-fl-lr | 0,869 | 0,858 | 0,897 | 0,896 |
| B1-L-EN | 0,839 | 0,601 | 0,581 | 0,572 |
- B3b-EN-lr − B1-EN-lr16k (L2): +0,264 [+0,237; +0,290]. Caption là thứ làm nên grounding câu dài.
- Cụm hương vị: +0,03 có ý nghĩa ở các mô hình chỉ OD (B1*), ≈ 0 ở mô hình học caption.
- B1-EN-lr16k − 10k: chỉ L1 R@1 +0,018 [+0,006; +0,030] có ý nghĩa.

## Còn lại
- Mục 4 OV-S1P-gốc-EN-lr (+ SigLIP gốc-lr): cần pseudo_goc từ 191 (run_gvhd_191.sh queue).
- Mục 6: grounding val B1-EN-lr16k vs B3b-EN-lr để chọn mô hình app; chạy lại 5.7 bằng cache Gemini; Gemini thật 20–30 ảnh.
- CI OV lr cũ (OV-S1P 2 seed, gốc cũ) cho bảng 5.6.1: cần preds từ 191.
- Báo cáo v2.6: thay mọi "0,520 / 0,593 / 94%" bằng "0,543 / 0,618 / 90%"; thêm SigLIP lr đúng, grounding CI.
