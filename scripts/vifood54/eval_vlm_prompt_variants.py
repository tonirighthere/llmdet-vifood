#!/usr/bin/env python3
"""
scripts/vifood54/eval_vlm_prompt_variants.py
============================================
Biến thể của prompt do VLM chọn (T9), tính lại KHÔNG gọi Gemini, chỉ trên các ảnh test đã có kết quả VLM trong
`vlm_prompt_test.jsonl` (ảnh VLM lỗi bị bỏ, không thay bằng 54 tên như eval_vlm_prompt.py -> so sánh sạch).

  full54      đủ 54 tên
  vlm         các món VLM nêu trong `dishes` (như eval_vlm_prompt.py)
  vlm+map     + các tên trong `other` mà _to_class ánh xạ được về lớp (vd. "bánh giò nướng" -> bánh giò)
  vlm+map+kh  + "món ăn khác" nếu còn tên trong `other` không ánh xạ được
  vlm+all     + các lớp dễ nhầm với lớp đã chọn (danh sách cố định SIBLINGS, chọn TRƯỚC khi xem kết quả T9)
  oracle      các lớp có trong GT (trần trên)

mAP/AP50 trên tập ảnh này + bootstrap ghép cặp theo ảnh (cùng mẫu ảnh cho mọi prompt) so với full54.
Detector chạy một lần, dự đoán lưu ở --dets; chạy lại có --dets sẵn thì không cần GPU.

    cd llmdet_vietnamese_food
    PYTHONPATH=. python ../scripts/vifood54/eval_vlm_prompt_variants.py
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import os
import pickle
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'llmdet_vietnamese_food'))
sys.path.insert(0, HERE)

# cặp/nhóm lớp nhìn giống nhau (theo hiểu biết món ăn, chốt trước khi xem kết quả T9 để không khớp theo test)
SIBLINGS = [('bánh chưng', 'bánh tét'), ('ngao sò', 'ốc'), ('mì Quảng', 'cao lầu')]
KINDS = ['full54', 'vlm', 'vlm+map', 'vlm+map+kh', 'vlm+all', 'oracle']


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--gt', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations/instances_test.json'))
    p.add_argument('--model', default=None)
    p.add_argument('--vlm-cache', default=os.path.join(ROOT, 'grounding_data/vifood54/vlm_prompt_test.jsonl'))
    p.add_argument('--score-thr', type=float, default=0.05)
    p.add_argument('--dets', default=os.path.join(ROOT, 'llmdet_vietnamese_food/work_dirs/vifood54_en_t9_variants/dets.pkl'))
    p.add_argument('--bootstrap', type=int, default=500)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', default=os.path.join(ROOT, 'grounding_data/vifood54/EVAL_VLM_PROMPT_VARIANTS.md'))
    return p.parse_args()


def prompts_for(v: dict, gt_names: set[str], to_class) -> dict[str, list[str]]:
    base = set(v['dishes'])
    mapped, unknown = set(), False
    for o in v['other']:
        c = to_class(o)
        if c:
            mapped.add(c)
        else:
            unknown = True
    p_map = base | mapped
    p_kh = p_map | ({'món ăn khác'} if unknown else set())
    p_all = set(p_kh)
    for group in SIBLINGS:
        if p_all & set(group):
            p_all |= set(group)
    out = {'full54': None, 'vlm': base, 'vlm+map': p_map, 'vlm+map+kh': p_kh, 'vlm+all': p_all, 'oracle': gt_names}
    return {k: (sorted(s) if s else None) for k, s in out.items()}  # rỗng -> 54 tên


def main() -> None:
    args = parse_args()
    from pycocotools.coco import COCO
    import analyze_eval as ae

    with contextlib.redirect_stdout(io.StringIO()):
        gt_all = COCO(args.gt)
    id2name = {c['id']: c['name'] for c in gt_all.dataset['categories']}
    name2id = {v: k for k, v in id2name.items()}
    with open(args.vlm_cache, encoding='utf-8') as f:
        cache = {r['file_name']: r for r in map(json.loads, f) if not r.get('error')}
    images = [im for im in gt_all.loadImgs(sorted(gt_all.getImgIds())) if im['file_name'] in cache]

    # gt chỉ gồm các ảnh có kết quả VLM (bootstrap_map lấy mẫu trên gt.getImgIds())
    keep = {im['id'] for im in images}
    gt = COCO()
    gt.dataset = {'images': images, 'categories': gt_all.dataset['categories'],
                  'annotations': [a for a in gt_all.dataset['annotations'] if a['image_id'] in keep]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()

    import vifood54_vlm as vlm_mod
    prompts = {}
    for im in images:
        gt_names = {id2name[a['category_id']] for a in gt.imgToAnns[im['id']]}
        prompts[im['id']] = prompts_for(cache[im['file_name']], gt_names, vlm_mod._to_class)

    if os.path.exists(args.dets):
        with open(args.dets, 'rb') as f:
            dets = pickle.load(f)
    else:
        import vifood54_core as core
        model = args.model or next(iter(core.MODELS))
        dets = collections.defaultdict(list)
        for k, im in enumerate(images, 1):
            img = np.array(ImageOps.exif_transpose(Image.open(os.path.join(ROOT, im['file_name']))).convert('RGB'))
            memo = {}
            for kind in KINDS:
                key = tuple(prompts[im['id']][kind] or ())
                if key not in memo:
                    memo[key] = core.detect(img, model, args.score_thr, list(key) or None)
                for it in memo[key]:
                    x1, y1, x2, y2 = it['box']
                    dets[kind].append({'image_id': im['id'], 'category_id': name2id[it['name']],
                                       'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': it['score']})
            if k % 25 == 0:
                print(f'{k}/{len(images)}', flush=True)
        dets = dict(dets)
        os.makedirs(os.path.dirname(args.dets), exist_ok=True)
        with open(args.dets, 'wb') as f:
            pickle.dump(dets, f)

    n_cls = {k: np.mean([len(prompts[i][k]) if prompts[i][k] else 54 for i in prompts]) for k in KINDS}
    stats = {k: ae.coco_eval(gt, dets.get(k, [])).stats for k in KINDS}
    boot = {k: ae.bootstrap_map(gt, dets.get(k, []), args.bootstrap, seed=0, workers=args.workers) for k in KINDS}

    L = ['# Biến thể prompt do VLM chọn (T9, không gọi lại Gemini)', '',
         f'- {len(images)}/{len(gt_all.getImgIds())} ảnh test có kết quả VLM (phần còn lại lỗi 503/504/429, bị bỏ — '
         'khác EVAL_VLM_PROMPT.md, nơi ảnh lỗi dùng 54 tên)',
         f'- Bootstrap ghép cặp theo ảnh: {args.bootstrap} mẫu, cùng mẫu cho mọi prompt; Δ so với full54',
         f'- Nhóm dễ nhầm (vlm+all): {", ".join("/".join(g) for g in SIBLINGS)}', '',
         '| Prompt | số lớp TB/ảnh | mAP | AP50 | ΔmAP | 95% CI |', '|---|---|---|---|---|---|']
    for k in KINDS:
        d = boot[k] - boot['full54']
        lo, hi = np.percentile(d, [2.5, 97.5])
        L.append(f'| {k} | {n_cls[k]:.1f} | {stats[k][0]:.3f} | {stats[k][1]:.3f} | '
                 f'{stats[k][0] - stats["full54"][0]:+.3f} | {lo:+.3f} … {hi:+.3f} |')
    L += ['', '## So từng bước thêm (ΔmAP ghép cặp)', '', '| so sánh | ΔmAP | 95% CI |', '|---|---|---|']
    for a, b in [('vlm+map', 'vlm'), ('vlm+map+kh', 'vlm+map'), ('vlm+all', 'vlm+map+kh')]:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        L.append(f'| {a} − {b} | {stats[a][0] - stats[b][0]:+.3f} | {lo:+.3f} … {hi:+.3f} |')
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('->', args.out)


if __name__ == '__main__':
    main()
