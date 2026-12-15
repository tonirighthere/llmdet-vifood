_base_ = 'grounding_dino_swin_t_vifood54_e2a.py'

# ═══════════════════════════════════════════════════════════════════════
# E2b bước 1 (căn chỉnh, = Step 1 LLMDet, plan G4.5): detector MM-GDINO ĐỨNG YÊN + LoRA KHÓA, chỉ connector/projector học
# ═══════════════════════════════════════════════════════════════════════
# Cùng dữ liệu E2a (annotations_e2/, MD5 khóa). 2000 iter × batch 2. Detector không đổi -> không cần val.
# Bước 2: ..._e2b.py (load_from = iter_2000.pth của bước này, run_groundingcap.sh truyền).

num_region = 8
model = dict(lmm=_base_.lmm_path, num_region_caption=num_region, lmm_grad_ckpt=True, lmm_sparse_logits=True,
             freeze_detector=True, freeze_lora=True)

od_dataset = _base_.od_dataset
od_dataset['pipeline'][5]['num_region_caption'] = num_region
vg_dataset = _base_.vg_dataset
vg_dataset['pipeline'][-2]['num_region_caption'] = num_region
train_dataloader = dict(dataset=dict(_delete_=True, type='ConcatDataset', datasets=[od_dataset, vg_dataset]))

optim_wrapper = dict(paramwise_cfg=dict(custom_keys={
    'lmm': dict(lr_mult=2.0),        # 5e-5 × 2 = 1e-4 cho phần LLM như bài báo (detector 5e-5)
    'connector': dict(lr_mult=2.0),  # khớp cả region_connector
}))

max_iter = 2000
train_cfg = dict(max_iters=max_iter, val_interval=max_iter + 1)   # không val (detector không đổi)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.01, by_epoch=False, begin=0, end=200),
    dict(type='MultiStepLR', begin=0, end=max_iter, by_epoch=False, milestones=[max_iter], gamma=1.0)
]
default_hooks = dict(checkpoint=dict(interval=max_iter, max_keep_ckpts=1, save_best=None))
