_base_ = 'grounding_dino_swin_t_vifood54_ov_s1_od_en.py'

# ═══════════════════════════════════════════════════════════════════════
# OV-S1P-EN: OV-S1-EN + pseudo-box cho lớp novel (giám sát yếu, tương đương dữ liệu LCS của LLMDet)
# ═══════════════════════════════════════════════════════════════════════
# - Lớp novel KHÔNG có box người vẽ; chỉ có nhãn mức ảnh -> pseudo-box do OV-S1-EN khoanh
#   (scripts/vifood54/weak/build_weak_set.py -> mmdet_test.py -> make_pseudo_boxes.py).
# - Khác OV-S1-EN đúng 3 file dữ liệu; lịch train, khởi tạo (MM-GDINO), val (chỉ lớp base), test (54 tên) giữ nguyên
#   -> so sánh AP_novel trực tiếp với OV-S1-EN (mốc) và B3b-EN* (trần có box người vẽ).
# - label_map_pseudo.json = 46 lớp base + lớp novel có pseudo-box: tên novel giờ vào prompt OD (dương/âm) khi train.
# Chạy: bash scripts/vifood54/run_ov_en.sh pseudo

ov_dir = '../grounding_data/vifood54/annotations_ov_en_goc/'

train_dataset = _base_.train_dataset
train_dataset.update(ann_file=ov_dir + 'train_od_rfs_pseudo.jsonl', label_map_file=ov_dir + 'label_map_pseudo.json')
train_dataset['pipeline'][-2]['class_drop_file'] = ov_dir + 'class_drop_pseudo.json'
train_dataloader = dict(dataset=dict(_delete_=True, **train_dataset))
