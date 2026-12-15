_base_ = 'grounding_dino_swin_t_vifood54_b3b_ft_en.py'
# Nhánh không caption của cặp đối chứng: cùng khởi tạo B1-EN-lr vòng 10.000, cùng 8.000 vòng, lr 2e-5, lịch, batch;
# chỉ bỏ dữ liệu VG caption (toàn bộ batch là OD). Hiệu với ..._b3b_ft_en_fromb1lr.py = tác dụng của caption
# khi cùng điểm xuất phát và cùng ngân sách huấn luyện.
load_from = 'work_dirs/vifood54_b1_od_en_lr/best_coco_bbox_mAP_iter_10000.pth'
od_dataset = _base_.od_dataset
train_dataloader = dict(dataset=dict(_delete_=True, **od_dataset))
