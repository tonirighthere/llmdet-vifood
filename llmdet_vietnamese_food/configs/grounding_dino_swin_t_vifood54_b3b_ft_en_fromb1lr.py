_base_ = 'grounding_dino_swin_t_vifood54_b3b_ft_en.py'
# Đối chứng caption xuất phát từ B1-EN-lr (nhận xét GVHD đợt 2): công thức B3b-EN y hệt (OD + VG caption 1:1,
# 8.000 vòng, lr 2e-5, cùng lịch MultiStep), chỉ đổi điểm khởi tạo sang B1-EN-lr vòng 10.000 (checkpoint có trên máy 191).
# Chạy với --cfg-options auto_scale_lr.enable=False (lr đúng như B3b-EN-lr). Cặp đối chứng: ..._b1ft_od_en_fromb1lr.py
load_from = 'work_dirs/vifood54_b1_od_en_lr/best_coco_bbox_mAP_iter_10000.pth'
