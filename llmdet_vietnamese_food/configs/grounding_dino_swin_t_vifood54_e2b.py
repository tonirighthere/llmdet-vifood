_base_ = 'grounding_dino_swin_t_vifood54_e2b_align.py'

# ═══════════════════════════════════════════════════════════════════════
# E2b (G4, plan 9.11): như E2a + 2 loss LLM (caption ảnh chỉ từ ảnh + caption vùng R1/R2) — câu hỏi chính của G4
# ═══════════════════════════════════════════════════════════════════════
# Khác E2a ĐÚNG ở nhánh LLM: cùng dữ liệu (MD5), lr detector, batch 2 × 2, 16k iter, mốc 12k/15k, seed 0, chọn checkpoint
# theo mAP val 46 lớp base, test 54 tên sau strip_lmm.py. load_from = iter_2000.pth của bước căn chỉnh (detector vẫn là
# MM-GDINO). Hết VRAM: batch_size=1 accumulative_counts=4 max_iters=32000 mốc 24000/30000 (cùng số mẫu và số bước
# cập nhật) — ghi vào báo cáo nếu phải dùng.

model = dict(freeze_detector=False, freeze_lora=False)

max_iter = 16000
train_cfg = dict(max_iters=max_iter, val_interval=2000)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=max_iter, by_epoch=False, milestones=[12000, 15000], gamma=0.1)
]
default_hooks = dict(checkpoint=dict(interval=2000, max_keep_ckpts=1, save_best='coco/bbox_mAP', rule='greater'))
