# SigLIP chấm lại tên lớp (OV chuẩn, không train)

goc = detector; v1 = tên do SigLIP; v2 = base giữ detector, novel do SigLIP; v3 = trộn hình học. Văn bản: name = chỉ tên, name_def = tên + mô tả hình thái.

| mô hình | văn bản | biến thể | AP_novel | AP_base | mAP54 |
|---|---|---|---|---|---|
| OV_S1_EN_val | name | goc | – | 0.395 | – |
| OV_S1_EN_val | name | v1 | – | 0.357 | – |
| OV_S1_EN_val | name | v2 | – | 0.395 | – |
| OV_S1_EN_val | name | v3 | – | 0.475 | – |
| OV_S1_EN_val | name_def | goc | – | 0.395 | – |
| OV_S1_EN_val | name_def | v1 | – | 0.397 | – |
| OV_S1_EN_val | name_def | v2 | – | 0.395 | – |
| OV_S1_EN_val | name_def | v3 | – | 0.503 | – |
