#!/usr/bin/env python3
"""
AP_base / AP_novel trên test ViFood-54 (prompt đủ 54 lớp, kiểu generalized open-vocabulary).

    python scripts/vifood54/eval_ov.py --pred B0=.../preds.pkl --pred OV_S1=.../preds.pkl ...
    # + so ghép cặp AP_novel / AP_base với một mốc (bootstrap theo ảnh, cùng mẫu cho mọi mô hình):
    python scripts/vifood54/eval_ov.py ... --bootstrap 300 --baseline OV_S1_EN
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from analyze_eval import coco_eval, load_dets, per_class_ap  # noqa: E402


def ap_subset(gt: COCO, dets: list[dict], cats: list[int] | None) -> COCOeval:
    if cats is None:
        return coco_eval(gt, dets)
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(dets) if dets else COCO(), 'bbox')
        ev.params.catIds = cats
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def bootstrap_paired(gt: COCO, runs: dict[str, list[dict]], cat_sets: dict[str, list[int]], n: int, seed: int
                     ) -> dict[str, dict[str, np.ndarray]]:
    """Lấy mẫu lại ảnh test có hoàn lại; MỖI mẫu đánh giá mọi mô hình -> so ghép cặp. Trả về {nhóm: {mô hình: (n,)}}."""
    import collections
    rng = np.random.default_rng(seed)
    img_ids = gt.getImgIds()
    by_img = {m: collections.defaultdict(list) for m in runs}
    for m, dets in runs.items():
        for d in dets:
            by_img[m][d['image_id']].append(d)
    out = {g: {m: np.zeros(n) for m in runs} for g in cat_sets}
    for k in range(n):
        pick = rng.choice(img_ids, size=len(img_ids), replace=True)
        images, anns = [], []
        for new_id, old_id in enumerate(pick):
            images.append({**gt.imgs[old_id], 'id': new_id})
            for a in gt.imgToAnns[old_id]:
                anns.append({**a, 'id': len(anns) + 1, 'image_id': new_id})
        g = COCO()
        g.dataset = {'images': images, 'annotations': anns, 'categories': gt.dataset['categories']}
        with contextlib.redirect_stdout(io.StringIO()):
            g.createIndex()
        for m in runs:
            ds = [{**d, 'image_id': new_id} for new_id, old_id in enumerate(pick) for d in by_img[m][old_id]]
            for grp, cats in cat_sets.items():
                out[grp][m][k] = ap_subset(g, ds, cats).stats[0]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--gt', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations/instances_test.json'))
    p.add_argument('--ov', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations_ov/ov_classes.json'))
    p.add_argument('--pred', action='append', required=True, help='TÊN=preds.pkl (TÊN có "*" = đã thấy lớp novel khi train)')
    p.add_argument('--out', default=os.path.join(ROOT, 'grounding_data/vifood54/EVAL_OV.md'))
    p.add_argument('--bootstrap', type=int, default=0, help='số mẫu bootstrap ghép cặp (0 = bỏ qua)')
    p.add_argument('--baseline', default=None, help='TÊN mô hình làm mốc so ghép cặp (mặc định: --pred đầu tiên)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(args.gt)
    names = {c['id']: c['name'] for c in gt.loadCats(gt.getCatIds())}
    novel = json.load(open(args.ov, encoding='utf-8'))['novel_ids']
    base = [c for c in gt.getCatIds() if c not in novel]

    rows, novel_rows, runs = [], {}, {}
    for spec in args.pred:
        name, path = spec.split('=', 1)
        dets = load_dets(path)
        runs[name] = dets
        ev_all = ap_subset(gt, dets, None)
        ev_b = ap_subset(gt, dets, base)
        ev_n = ap_subset(gt, dets, novel)
        rows.append((name, ev_all.stats[0], ev_b.stats[0], ev_n.stats[0], ev_n.stats[1], ev_n.stats[8]))
        novel_rows[name] = per_class_ap(ev_n, novel)

    n_novel_box = sum(1 for a in gt.dataset['annotations'] if a['category_id'] in novel)
    L = ['# Open-vocabulary trên test ViFood-54', '',
         f'- Novel ({len(novel)}, {n_novel_box} box test): ' + ', '.join(names[i] for i in novel),
         f'- Base: {len(base)} lớp. Prompt test đủ 54 tên (generalized): lớp novel phải thắng cả lớp base trong prompt.',
         '- `*` = đã thấy box lớp novel khi train (không phải OV, chỉ để làm trần trên).', '',
         '| Mô hình | mAP (54) | AP_base | AP_novel | AP50_novel | AR@100_novel |',
         '|---|---|---|---|---|---|']
    for name, a, b, n, n50, nar in rows:
        L.append(f'| {name} | {a:.3f} | {b:.3f} | {n:.3f} | {n50:.3f} | {nar:.3f} |')

    if args.bootstrap > 0:
        ref = args.baseline or rows[0][0]
        if ref not in runs:
            sys.exit(f'!! --baseline {ref} không có trong --pred')
        bs = bootstrap_paired(gt, runs, {'AP_novel': novel, 'AP_base': base}, args.bootstrap, args.seed)
        L += ['', f'## So ghép cặp với `{ref}` (bootstrap {args.bootstrap} mẫu theo ảnh test)', '',
              'Δ = mô hình − mốc trên CÙNG mẫu ảnh. "Phân biệt được" khi CI 95% của Δ không chứa 0.', '',
              '| Mô hình | AP_novel CI 95% | Δ AP_novel (CI 95%) | P(Δ>0) | Δ AP_base (CI 95%) |',
              '|---|---|---|---|---|']
        for name, *_ in rows:
            nv = bs['AP_novel'][name]
            lo, hi = np.percentile(nv, [2.5, 97.5])
            if name == ref:
                L.append(f'| {name} (mốc) | {lo:.3f}–{hi:.3f} | – | – | – |')
                continue
            dn = nv - bs['AP_novel'][ref]
            db = bs['AP_base'][name] - bs['AP_base'][ref]
            dl, dh = np.percentile(dn, [2.5, 97.5])
            bl, bh = np.percentile(db, [2.5, 97.5])
            L.append(f'| {name} | {lo:.3f}–{hi:.3f} | {dn.mean():+.3f} ({dl:+.3f}…{dh:+.3f}) | {(dn > 0).mean():.2f} | '
                     f'{db.mean():+.3f} ({bl:+.3f}…{bh:+.3f}) |')

    L += ['', '## AP theo lớp novel (AP / AP50)', '', '| lớp | ' + ' | '.join(novel_rows) + ' |',
          '|---|' + '---|' * len(novel_rows)]
    for c in novel:
        L.append(f'| {names[c]} | ' + ' | '.join(f'{novel_rows[m][c][0]:.3f} / {novel_rows[m][c][1]:.3f}'
                                                  for m in novel_rows) + ' |')
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
