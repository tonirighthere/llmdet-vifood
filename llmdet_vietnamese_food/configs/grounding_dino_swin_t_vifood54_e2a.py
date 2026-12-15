_base_ = 'grounding_dino_swin_t_vifood54_b1_od_en.py'

# ═══════════════════════════════════════════════════════════════════════
# E2a (G4, plan 9.11): LCS KHÔNG LLM — D1' (box người vẽ, 46 lớp base) + D2 (ảnh web 8 món novel, pseudo-box v3 + cụm)
# ═══════════════════════════════════════════════════════════════════════
# - Dữ liệu: scripts/vifood54/build_groundingcap.py -> annotations_e2/ (MD5 trong BUILD_E2_REPORT.md; E2b dùng ĐÚNG các file này).
#   OD: D1' (bỏ 588 ảnh có món novel), prompt tên lớp + negative từ label map 54 tên (ảnh D1' không có món novel -> tên
#   novel là negative đúng), RFS + class dropout tính lại. VG: D2, grounding text "<tên món>. <cụm>. ...", negative chỉ
#   trong neg_pool của từng ảnh (7 món novel khác + lớp dễ nhầm). Không RandomCrop ở VG (như B3).
# - Công thức B1-EN-lr: khởi tạo MM-GDINO Swin-T, lr 5e-5 ĐÚNG (tắt auto_scale_lr), batch 2 × tích lũy 2, 16k iter, mốc
#   12k/15k. Chọn checkpoint theo mAP val 46 lớp base; test 54 tên (AP_base / AP_novel bằng eval_ov.py).
# - R4: chạy 2 seed (randomness.seed=0 và 1 qua --cfg-options, run_groundingcap.sh e2a <seed>).

e2_dir = '../grounding_data/vifood54/annotations_e2/'
ov_dir = '../grounding_data/vifood54/annotations_ov_en/'
en_dir = '../grounding_data/vifood54/annotations_en/'

auto_scale_lr = dict(enable=False)   # lr đúng (bài học 30/11: batch 2/16 làm lr thực còn 1/8)
randomness = dict(seed=0)

od_pipeline = _base_.train_pipeline
od_pipeline[5]['class_drop_file'] = e2_dir + 'class_drop.json'
od_pipeline[5]['num_region_caption'] = 0   # lmm=None (E2b đặt 8 cho cả OD và VG)
od_dataset = _base_.train_dataset
od_dataset.update(ann_file=e2_dir + 'train_od_rfs.jsonl', label_map_file=e2_dir + 'label_map.json', pipeline=od_pipeline)

vg_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize', scales=_base_.train_scales, keep_ratio=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='SampleCaptionVariant'),
    dict(
        type='RandomSamplingNegPos2',
        tokenizer_name=_base_.lang_model_name,
        tokenizer_name2=_base_.lmm_path,
        lmm_max_token_length=_base_.lmm_max_token_length,
        num_region_caption=0,
        vg_negative_file=en_dir + 'taxonomy.json',   # chỉ dùng cho lớp dễ nhầm; tập negative = neg_pool của dòng
        max_tokens=256),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text', 'tags', 'contrast_conv',
                   'custom_entities', 'tokens_positive', 'dataset_mode', 'conversations', 'region_conversations'))
]
vg_dataset = dict(
    type='ODVGDataset',
    data_root='',
    ann_file=e2_dir + 'train_vg_d2.jsonl',
    data_prefix=dict(img='../'),
    filter_cfg=dict(filter_empty_gt=False),
    pipeline=vg_pipeline,
    return_classes=True,
    actual_dataset_mode='VG',
    use_short_cap=False,
    use_uniform_prompt=True,
    clean_caption=False,
    backend_args=None)

train_dataloader = dict(dataset=dict(_delete_=True, type='ConcatDataset', datasets=[od_dataset, vg_dataset]))

base_classes = (
    'steamed rice cakes', 'tapioca dumplings', 'thick noodle soup', 'square rice cake', 'steamed rice rolls',
    'mini savory pancakes', 'mini crispy pancakes', 'baguette sandwich', 'rice paper', 'cylindrical rice cake',
    'sizzling crepe', 'steamed savory cake', 'hue beef noodle soup', 'rice vermicelli', 'fermented fish noodle soup',
    'crab noodle soup', 'grilled pork noodle bowl', 'tofu and noodle platter', 'clear vegetable soup', 'pork offal congee',
    'vietnamese pork ham', 'whole crab', 'fried fish', 'fried rice', 'boiled chicken',
    'shredded salad', 'fresh spring rolls', 'roast pork', 'oyster', 'hu tieu noodles',
    'hotpot', 'quang noodles', 'squid', 'clams and scallops', 'pho noodle soup',
    'fresh herbs and greens', 'sliced beef', 'boiled vegetables', 'shrimp', 'sticky rice',
    'other dish', 'stir-fried vegetables', 'dipping sauce', 'roasted chicken', 'fried spring rolls',
    'dessert'
)
val_dataloader = dict(dataset=dict(metainfo=dict(classes=base_classes), ann_file=ov_dir + 'instances_val_base.json'))
val_evaluator = dict(ann_file=ov_dir + 'instances_val_base.json')
# test: 54 tên EN (kế thừa b1_od_en: annotations_en/instances_test.json)

default_hooks = dict(checkpoint=dict(interval=2000, max_keep_ckpts=1, save_best='coco/bbox_mAP', rule='greater'))
