#!/usr/bin/env python3
"""
scripts/vifood54/ov_siglip_rescore.py — chấm lại tên lớp cho box của detector OV bằng SigLIP zero-shot (không train).

Mỗi ảnh: gom dự đoán theo box (một box có điểm cho nhiều lớp), giữ --topb box điểm cao nhất, crop (đệm 10%) -> SigLIP
-> p(c) trên 54 lớp. obj = điểm cao nhất của box. Ba biến thể:
  v1  tên hoàn toàn do SigLIP: score(c) = obj * p(c), top-5 lớp
  v2  base giữ điểm detector; novel: score(c) = obj * p(c)
  v3  trộn hình học: score(c) = obj * sqrt(s_det(c)/obj * p(c)), detector thiếu lớp -> s_det = 0.01*obj; top-5 lớp
Chỉ dùng tên + mô tả bằng chữ của lớp -> vẫn là OV chuẩn (không dùng box/ảnh novel).

    python scripts/vifood54/ov_siglip_rescore.py --name OV_S1_EN \
        --pred llmdet_vietnamese_food/work_dirs/vifood54_ov_en_test_s1/preds.pkl \
        --gt grounding_data/vifood54/annotations_en/instances_test.json \
        --ov grounding_data/vifood54/annotations_ov_en/ov_classes.json --out grounding_data/vifood54/EVAL_OV_SIGLIP_EN.md
    --base-only: chỉ chấm AP trên lớp base (dùng cho val, nơi chọn biến thể).
Xác suất SigLIP cache cạnh preds.pkl (siglip_<text>_top<k>.npy) -> chạy lại không tốn GPU.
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
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siglip_util import ROOT, Siglip  # noqa: E402

LLM = os.path.join(ROOT, 'llmdet_vietnamese_food')


def group_boxes(preds, topb):
    boxes = []  # (img_id, abs_path, box_xyxy, obj, {cls: score})
    for r in preds:
        i = r['pred_instances']
        d = collections.defaultdict(dict)
        for b, s, l in zip(i['bboxes'].tolist(), i['scores'].tolist(), i['labels'].tolist()):
            k = tuple(round(x, 1) for x in b)
            d[k][int(l)] = max(s, d[k].get(int(l), 0))
        ub = sorted(d.items(), key=lambda kv: -max(kv[1].values()))[:topb]
        path = os.path.normpath(os.path.join(LLM, r['img_path']))
        for k, sc in ub:
            boxes.append((int(r['img_id']), path, k, max(sc.values()), sc))
    return boxes


def det(iid, b, c, s):
    return {'image_id': iid, 'category_id': int(c), 'bbox': [b[0], b[1], b[2] - b[0], b[3] - b[1]], 'score': float(s)}


def variants(boxes, PR, novel):
    out = {'goc': [det(iid, b, c, s) for (iid, _, b, _, sc) in boxes for c, s in sc.items()],
           'v1': [], 'v2': [], 'v3': []}
    for (iid, _, b, obj, sc), p in zip(boxes, PR):
        for c in np.argsort(-p)[:5]:
            out['v1'].append(det(iid, b, c, obj * p[c]))
        for c, s in sc.items():
            if c not in novel:
                out['v2'].append(det(iid, b, c, s))
        for c in novel:
            out['v2'].append(det(iid, b, c, obj * p[c]))
        comb = {c: obj * np.sqrt(max(sc.get(c, 0.01 * obj), 1e-6) / obj * p[c]) for c in range(len(p))}
        for c in sorted(comb, key=comb.get, reverse=True)[:5]:
            out['v3'].append(det(iid, b, c, comb[c]))
    return out


def ap(gt, ds, cats):
    if not ds:
        return [0.0] * 12
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(ds), 'bbox')
        e.params.catIds = cats
        e.evaluate(); e.accumulate(); e.summarize()
    return e.stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pred', required=True)
    p.add_argument('--gt', required=True)
    p.add_argument('--ov', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--text', default='name_def', choices=['name', 'name_def'])
    p.add_argument('--topb', type=int, default=40)
    p.add_argument('--base-only', action='store_true')
    p.add_argument('--out', default=None, help='file .md để nối thêm dòng kết quả')
    p.add_argument('--save', action='append', default=[],
                   help='lưu dets của biến thể ra json, lặp được (vd --save v2:a.json --save goc:b.json)')
    a = p.parse_args()

    novel = set(json.load(open(a.ov))['novel_ids'])
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.gt)
    cats = sorted(gt.getCatIds())
    base = [c for c in cats if c not in novel]
    nov = [c for c in cats if c in novel]
    boxes = group_boxes(pickle.load(open(a.pred, 'rb')), a.topb)
    cache = os.path.join(os.path.dirname(a.pred), f'siglip_{a.text}_top{a.topb}.npy')
    if os.path.exists(cache) and len(np.load(cache, mmap_mode='r')) == len(boxes):
        PR = np.load(cache)
    else:
        PR = Siglip(a.text).probs([(path, b) for (_, path, b, _, _) in boxes])
        np.save(cache, PR)
    res = variants(boxes, PR, novel)
    rows = []
    for k, ds in res.items():
        b = ap(gt, ds, base)
        if a.base_only:
            rows.append(f'| {a.name} | {a.text} | {k} | – | {b[0]:.3f} | – |')
        else:
            n, al = ap(gt, ds, nov), ap(gt, ds, cats)
            rows.append(f'| {a.name} | {a.text} | {k} | {n[0]:.3f} (AP50 {n[1]:.3f}) | {b[0]:.3f} | {al[0]:.3f} |')
        print(rows[-1], flush=True)
    for spec in a.save:
        k, path = spec.split(':', 1)
        with open(path, 'w') as f:
            json.dump([{**d, 'image_id': int(d['image_id']), 'category_id': int(d['category_id'])} for d in res[k]], f)
    if a.out:
        new = not os.path.exists(a.out)
        with open(a.out, 'a', encoding='utf-8') as f:
            if new:
                f.write('# SigLIP chấm lại tên lớp (OV chuẩn, không train)\n\n'
                        'goc = detector; v1 = tên do SigLIP; v2 = base giữ detector, novel do SigLIP; '
                        'v3 = trộn hình học. Văn bản: name = chỉ tên, name_def = tên + mô tả hình thái.\n\n'
                        '| mô hình | văn bản | biến thể | AP_novel | AP_base | mAP54 |\n|---|---|---|---|---|---|\n')
            f.write('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
