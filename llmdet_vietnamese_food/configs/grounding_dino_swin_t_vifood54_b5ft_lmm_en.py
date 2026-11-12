_base_ = 'grounding_dino_swin_t_vifood54_b5_lmm_en.py'

# ═══════════════════════════════════════════════════════════════════════
# B5ft-EN: giám sát LLM như bước CUỐI, fine-tune tiếp từ B3b-EN (mô hình tốt nhất)
# ═══════════════════════════════════════════════════════════════════════
# Câu hỏi: khi detector đã fine-tune grounding câu (B3b-EN: test mAP 0.387, L2 R@1 0.830), loss LMM có bổ sung gì?
# Khác B5-EN (khởi tạo B1-EN, 16k iter, lr 2e-5, loss LMM ×1):
# - load_from = B3b-EN best (iter 7000); lr detector 1e-5; 8k iter = 2000 bước cập nhật (batch 1 × tích lũy 4).
# - loss LMM giảm: ảnh 0.2, vùng 0.5 (B5-EN: 1.0 / 1.0) để không lấn tín hiệu detection/grounding.
# - LoRA/cross-attn trong Qwen giữ lr tuyệt đối 1e-4 như paper (lr_mult 10), connector 5e-5 (lr_mult 5): hai
#   phần này khởi tạo mới (B3b-EN không có lmm) nên cần lr đủ lớn.
# - Dùng bản sửa RandomSamplingNegPos2 12/11 (mặc định): đích loss vùng = caption vùng của dữ liệu thay vì tên món;
#   caption ảnh LMM đổi left <-> right khi ảnh lật ngang.
# - Lưu checkpoint mỗi 1000 iter (giữ 8) để chọn theo L2 R@1 grounding trên VAL (run_b5ft_en.sh), không theo mAP.

load_from = 'work_dirs/vifood54_b3b_ft_en/best_coco_bbox_mAP_iter_7000.pth'

model = dict(lmm_image_loss_weight=0.2, lmm_region_loss_weight=0.5)

optim_wrapper = dict(
    optimizer=dict(lr=0.00001),
    paramwise_cfg=dict(custom_keys={
        'lmm': dict(lr_mult=10.0),
        'connector': dict(lr_mult=5.0),
    }))

max_iter = 8000
train_cfg = dict(max_iters=max_iter, val_interval=1000)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.01, by_epoch=False, begin=0, end=200),
    dict(type='MultiStepLR', begin=0, end=max_iter, by_epoch=False, milestones=[6000, 7500], gamma=0.1)
]
default_hooks = dict(checkpoint=dict(interval=1000, max_keep_ckpts=8))
