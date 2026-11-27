# Pseudo-box cho lớp novel

Tham số: {'min_score': 0.05, 'nms_iou': 0.5, 'iou_known': 0.5, 'base_thr': 0.4, 'min_top': 0.1, 'abs_thr': 0.25, 'rel_thr': 0.6, 'max_per_image': 8, 'sig_topk': 3, 'contain_thr': 0.8}

- Chế độ: siglip=False, drop_unlabeled=False
- Dòng train: 3138 (thêm 0 ảnh ngoài, bỏ 0 ảnh novel thiếu pseudo), sau RFS 4164
- Lớp trong label_map_pseudo: 54 (base 46, novel có pseudo 8)

## Trạng thái ảnh

- novel: không còn vùng ứng viên: 1
- novel: ok: 587

## Theo lớp

| lớp | ảnh | ảnh có pseudo | pseudo-box | box thật | precision@0.5 | recall@0.5 | IoU TB (cặp đúng) |
|---|---|---|---|---|---|---|---|
| pyramid rice dumpling | 73 | 73 | 161 | 153 | 0.646 | 0.680 | 0.884 |
| pia pastry | 60 | 60 | 230 | 343 | 0.783 | 0.525 | 0.921 |
| cao lau noodles | 109 | 109 | 224 | 202 | 0.634 | 0.703 | 0.871 |
| broken rice | 77 | 77 | 141 | 102 | 0.213 | 0.294 | 0.825 |
| fermented pork | 52 | 52 | 210 | 257 | 0.581 | 0.475 | 0.862 |
| crab soup | 57 | 57 | 140 | 147 | 0.850 | 0.810 | 0.911 |
| sea snails | 85 | 84 | 243 | 196 | 0.531 | 0.658 | 0.913 |
| fried dough sticks | 77 | 77 | 104 | 83 | 0.702 | 0.880 | 0.931 |
| **tổng** | | | 1453 | 1483 | 0.619 | 0.606 | 0.896 |

precision = tỉ lệ pseudo-box trùng box thật cùng lớp (IoU >= 0.5); recall = tỉ lệ box thật được phủ. Box thật CHỈ dùng để đo ở đây, không đưa vào train.
