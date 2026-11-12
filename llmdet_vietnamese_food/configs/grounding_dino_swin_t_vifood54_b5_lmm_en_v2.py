_base_ = 'grounding_dino_swin_t_vifood54_b5_lmm_en.py'

# ═══════════════════════════════════════════════════════════════════════
# B5-EN v2 (bước 2): như B5-EN nhưng (a) bắt đầu từ checkpoint đã căn chỉnh connector/LoRA (bước 1),
# (b) ĐÚNG lịch của B3b-EN: batch 2 × tích lũy 2, 8000 iter, mốc lr 6000/7500, val mỗi 1000
# ═══════════════════════════════════════════════════════════════════════
# B5-EN lần 1 chạy batch 1 × 4, 16k iter và được đánh giá ở iter 4000 (4000 mẫu) trong khi B3b-EN ở iter 7000 × batch 2
# (14000 mẫu) -> không so được. Bản này chỉ khác B3b-EN ở 2 loss LLM. VRAM batch 1 đo được 6.5 GB (probe 10/11),
# batch 2 dự kiến ~11-13 GB; nếu OOM: thêm --cfg-options train_dataloader.batch_size=1 optim_wrapper.accumulative_counts=4
# train_cfg.max_iters=16000 (và nhân đôi các mốc).
# run_b5_v2_en.sh giữ đủ checkpoint mỗi 1000 iter, chọn theo L2 R@1 grounding trên VAL (không theo mAP val: ở lần 1 mAP val
# chọn iter 4000 có L2 R@1 test 0.685, trong khi iter cuối đạt 0.782) và đánh giá cả checkpoint cuối (iter 8000).
# Lưu ý: từ 12/11 RandomSamplingNegPos2 mặc định dùng caption vùng làm đích loss vùng và đổi left <-> right khi ảnh lật
# ngang, nên bản này còn khác B5-EN lần 1 (train trước bản sửa) ở hai điểm đó.

load_from = 'work_dirs/vifood54_b5_align_en/iter_2000.pth'  # detector = B1-EN, connector/LoRA đã căn

train_dataloader = dict(batch_size=2)
optim_wrapper = dict(accumulative_counts=2)

max_iter = 8000
train_cfg = dict(max_iters=max_iter, val_interval=1000)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.01, by_epoch=False, begin=0, end=200),
    dict(type='MultiStepLR', begin=0, end=max_iter, by_epoch=False, milestones=[6000, 7500], gamma=0.1)
]
default_hooks = dict(checkpoint=dict(interval=1000, max_keep_ckpts=8))
