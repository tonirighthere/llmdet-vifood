# Chạy đêm OV pseudo-box (PLAN_OV_PSEUDO_BOX.md)

```
[2026-11-26 22:35:27] Bước 0 bắt đầu
[2026-11-26 22:47:06] checkpoint S1, W đã đặt, SHA256 khớp
[2026-11-26 23:21:16] Bước 0 xong. EVAL_OV_EN.md (mốc cũ: OV_S1_EN 0.090/0.372, OV_W_EN 0.089/0.378):
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| OV_W_EN | 0.335 | 0.378 | 0.089 | 0.107 | 0.735 |
| lớp | OV_S1_EN | B0_EN | OV_W_EN | B3b_EN* |
[2026-11-26 23:21:16] Bước 1 bắt đầu
[2026-11-27 01:07:27] Bước 1 xong. Biến thể chốt trên val: v3
| OV_S1_EN_val | name_def | goc | – | 0.395 | – |
| OV_S1_EN_val | name_def | v1 | – | 0.397 | – |
| OV_S1_EN_val | name_def | v2 | – | 0.395 | – |
| OV_S1_EN_val | name_def | v3 | – | 0.503 | – |
| OV_S1_EN | name | goc | 0.090 (AP50 0.109) | 0.372 | 0.330 |
| OV_S1_EN | name | v1 | 0.304 (AP50 0.369) | 0.342 | 0.336 |
| OV_S1_EN | name | v2 | 0.307 (AP50 0.373) | 0.372 | 0.363 |
| OV_S1_EN | name | v3 | 0.369 (AP50 0.455) | 0.460 | 0.446 |
| OV_S1_EN | name_def | goc | 0.090 (AP50 0.109) | 0.372 | 0.330 |
| OV_S1_EN | name_def | v1 | 0.385 (AP50 0.473) | 0.387 | 0.387 |
| OV_S1_EN | name_def | v2 | 0.386 (AP50 0.474) | 0.372 | 0.374 |
| OV_S1_EN | name_def | v3 | 0.414 (AP50 0.510) | 0.482 | 0.472 |
| OV_W_EN | name_def | goc | 0.089 (AP50 0.108) | 0.378 | 0.335 |
| OV_W_EN | name_def | v1 | 0.392 (AP50 0.493) | 0.400 | 0.399 |
| OV_W_EN | name_def | v2 | 0.393 (AP50 0.495) | 0.378 | 0.380 |
| OV_W_EN | name_def | v3 | 0.390 (AP50 0.478) | 0.481 | 0.468 |
[2026-11-27 01:07:27] Bước 2 bắt đầu
[2026-11-27 01:22:03] !! DỪNG: pseudo smoke (xem grounding_data/vifood54/ov_night/pseudo_smoke.log)
[2026-11-27 03:25:39] GPU đủ trống -> chạy lại pipeline
[2026-11-27 03:25:39] Bước 0 bắt đầu
[2026-11-27 03:34:30] checkpoint S1, W đã đặt, SHA256 khớp
[2026-11-27 03:41:12] Bước 0 xong. EVAL_OV_EN.md (mốc cũ: OV_S1_EN 0.090/0.372, OV_W_EN 0.089/0.378):
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| OV_W_EN | 0.335 | 0.378 | 0.089 | 0.107 | 0.735 |
| lớp | OV_S1_EN | B0_EN | OV_W_EN | B3b_EN* |
[2026-11-27 03:41:12] Bước 1 bắt đầu
[2026-11-27 03:41:12] Bước 1 xong. Biến thể chốt trên val: v3
| OV_S1_EN_val | name_def | goc | – | 0.395 | – |
| OV_S1_EN_val | name_def | v1 | – | 0.397 | – |
| OV_S1_EN_val | name_def | v2 | – | 0.395 | – |
| OV_S1_EN_val | name_def | v3 | – | 0.503 | – |
| OV_S1_EN | name | v1 | 0.304 (AP50 0.369) | 0.342 | 0.336 |
| OV_S1_EN | name | v2 | 0.307 (AP50 0.373) | 0.372 | 0.363 |
| OV_S1_EN | name | v3 | 0.369 (AP50 0.455) | 0.460 | 0.446 |
| OV_S1_EN | name_def | goc | 0.090 (AP50 0.109) | 0.372 | 0.330 |
| OV_S1_EN | name_def | v1 | 0.385 (AP50 0.473) | 0.387 | 0.387 |
| OV_S1_EN | name_def | v2 | 0.386 (AP50 0.474) | 0.372 | 0.374 |
| OV_S1_EN | name_def | v3 | 0.414 (AP50 0.510) | 0.482 | 0.472 |
| OV_W_EN | name_def | goc | 0.089 (AP50 0.108) | 0.378 | 0.335 |
| OV_W_EN | name_def | v1 | 0.392 (AP50 0.493) | 0.400 | 0.399 |
| OV_W_EN | name_def | v2 | 0.393 (AP50 0.495) | 0.378 | 0.380 |
| OV_W_EN | name_def | v3 | 0.390 (AP50 0.478) | 0.481 | 0.468 |
Biến thể chốt trên val (chỉ lớp base): **v3**
[2026-11-27 03:41:12] Bước 2 bắt đầu
[2026-11-27 03:58:02] Bước 2 xong:
- Dòng train: 3138 (thêm 0 ảnh ngoài, bỏ 0 ảnh novel thiếu pseudo), sau RFS 4164
--
## Trạng thái ảnh
--
| **tổng** | | | 1453 | 1483 | 0.619 | 0.606 | 0.896 |
[2026-11-27 03:58:02] Bước 3 bắt đầu
[2026-11-27 04:13:04] Bước 3 xong. Train bản: siglip
[2026-11-27 04:13:04] Bước 4 bắt đầu (train ~3-4 giờ)
16554 MiB, 24576 MiB
[2026-11-27 12:30:28] Bước 4 xong. EVAL_OV_EN.md:
| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |
|---|---|---|---|---|---|
| OV_S1_EN | 0.330 | 0.372 | 0.090 | 0.108 | 0.743 |
| B0_EN | 0.084 | 0.093 | 0.031 | 0.037 | 0.556 |
| OV_S1P_EN | 0.376 | 0.376 | 0.377 | 0.473 | 0.822 |
| OV_W_EN | 0.335 | 0.378 | 0.089 | 0.107 | 0.735 |
| B3b_EN* | 0.387 | 0.372 | 0.475 | 0.598 | 0.825 |
| Mô hình | AP_novel CI 95% | Δ AP_novel (CI 95%) | P(Δ>0) | Δ AP_base (CI 95%) |
|---|---|---|---|---|
| OV_S1_EN (mốc) | 0.065–0.153 | – | – | – |
| B0_EN | 0.017–0.064 | -0.067 (-0.103…-0.038) | 0.00 | -0.286 (-0.314…-0.258) |
| OV_S1P_EN | 0.324–0.477 | +0.297 (+0.232…+0.363) | 1.00 | +0.003 (-0.010…+0.015) |
| OV_W_EN | 0.058–0.147 | -0.004 (-0.021…+0.008) | 0.31 | +0.004 (-0.007…+0.014) |
| B3b_EN* | 0.405–0.570 | +0.388 (+0.314…+0.457) | 1.00 | -0.001 (-0.014…+0.013) |
[2026-11-27 12:30:28] Bước 5 bắt đầu
[2026-11-27 12:39:56] Bước 5 xong. SigLIP:
| OV_W_EN | name_def | v2 | 0.393 (AP50 0.495) | 0.378 | 0.380 |
| OV_W_EN | name_def | v3 | 0.390 (AP50 0.478) | 0.481 | 0.468 |
Biến thể chốt trên val (chỉ lớp base): **v3**
Biến thể chốt trên val (chỉ lớp base): **v3**
| OV_S1P_EN | name_def | goc | 0.377 (AP50 0.473) | 0.375 | 0.376 |
| OV_S1P_EN | name_def | v1 | 0.465 (AP50 0.560) | 0.399 | 0.409 |
| OV_S1P_EN | name_def | v2 | 0.465 (AP50 0.561) | 0.375 | 0.389 |
| OV_S1P_EN | name_def | v3 | 0.564 (AP50 0.685) | 0.476 | 0.489 |
[2026-11-27 12:39:56] XONG TOÀN BỘ
```
