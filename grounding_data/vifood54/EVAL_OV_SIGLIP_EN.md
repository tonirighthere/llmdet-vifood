# SigLIP chấm lại tên lớp (OV chuẩn, không train)

goc = detector; v1 = tên do SigLIP; v2 = base giữ detector, novel do SigLIP; v3 = trộn hình học. Văn bản: name = chỉ tên, name_def = tên + mô tả hình thái.

| mô hình | văn bản | biến thể | AP_novel | AP_base | mAP54 |
|---|---|---|---|---|---|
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
Biến thể chốt trên val (chỉ lớp base): **v3**
Biến thể chốt trên val (chỉ lớp base): **v3**
| OV_S1P_EN | name_def | goc | 0.377 (AP50 0.473) | 0.375 | 0.376 |
| OV_S1P_EN | name_def | v1 | 0.465 (AP50 0.560) | 0.399 | 0.409 |
| OV_S1P_EN | name_def | v2 | 0.465 (AP50 0.561) | 0.375 | 0.389 |
| OV_S1P_EN | name_def | v3 | 0.564 (AP50 0.685) | 0.476 | 0.489 |

## Kiểm tra lựa chọn văn bản trên val, chỉ lớp base (28/11)

`name_def` ban đầu được chọn theo phép đo trên crop test (`siglip_zeroshot_crops.py`). Khi kiểm lại trên val, kết quả
vẫn chọn `name_def`:

| văn bản | goc | v1 | v2 | v3 |
|---|---|---|---|---|
| name | 0.395 | 0.357 | 0.395 | 0.475 |
| name_def | 0.395 | 0.397 | 0.395 | **0.503** |

Chi tiết ở `ov_night/kiem_tra_leakage/KET_LUAN.md`.
