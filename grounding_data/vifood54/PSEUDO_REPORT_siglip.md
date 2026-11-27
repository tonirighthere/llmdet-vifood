# Pseudo-box cho lớp novel

Tham số: {'min_score': 0.05, 'nms_iou': 0.5, 'iou_known': 0.5, 'base_thr': 0.4, 'min_top': 0.1, 'abs_thr': 0.25, 'rel_thr': 0.6, 'max_per_image': 8, 'sig_topk': 3, 'contain_thr': 0.8}

- Chế độ: siglip=True, drop_unlabeled=True
- Dòng train: 3104 (thêm 0 ảnh ngoài, bỏ 34 ảnh novel thiếu pseudo), sau RFS 4116
- Lớp trong label_map_pseudo: 54 (base 46, novel có pseudo 8)

## Trạng thái ảnh

- novel: SigLIP loại mọi cụm: 20
- novel: cụm tốt nhất 0.05 < min_top: 1
- novel: cụm tốt nhất 0.06 < min_top: 4
- novel: cụm tốt nhất 0.07 < min_top: 5
- novel: cụm tốt nhất 0.08 < min_top: 1
- novel: cụm tốt nhất 0.09 < min_top: 2
- novel: không còn vùng ứng viên: 1
- novel: ok: 554

## Theo lớp

| lớp | ảnh | ảnh có pseudo | pseudo-box | box thật | precision@0.5 | recall@0.5 | IoU TB (cặp đúng) |
|---|---|---|---|---|---|---|---|
| pyramid rice dumpling | 73 | 69 | 109 | 153 | 0.697 | 0.497 | 0.873 |
| pia pastry | 60 | 60 | 203 | 343 | 0.833 | 0.493 | 0.922 |
| cao lau noodles | 109 | 100 | 142 | 202 | 0.944 | 0.663 | 0.870 |
| broken rice | 77 | 64 | 68 | 102 | 0.456 | 0.304 | 0.860 |
| fermented pork | 52 | 51 | 116 | 257 | 0.733 | 0.331 | 0.869 |
| crab soup | 57 | 53 | 114 | 147 | 0.939 | 0.728 | 0.913 |
| sea snails | 85 | 83 | 146 | 196 | 0.863 | 0.643 | 0.913 |
| fried dough sticks | 77 | 76 | 78 | 83 | 0.987 | 0.928 | 0.932 |
| **tổng** | | | 976 | 1483 | 0.825 | 0.543 | 0.899 |

precision = tỉ lệ pseudo-box trùng box thật cùng lớp (IoU >= 0.5); recall = tỉ lệ box thật được phủ. Box thật CHỈ dùng để đo ở đây, không đưa vào train.

## Lựa chọn (quy tắc định trước, ghi trước khi train)

Train bản **siglip**; PSEUDO_ARGS="--siglip --drop-unlabeled"
