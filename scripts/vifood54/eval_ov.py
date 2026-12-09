#!/usr/bin/env python3
"""
AP_base / AP_novel trên test ViFood-54 (prompt đủ 54 lớp, kiểu generalized open-vocabulary).

    python scripts/vifood54/eval_ov.py --pred B0=.../preds.pkl --pred OV_S1=.../preds.pkl ...
    # so ghép cặp AP_novel / AP_base với một mốc (bootstrap theo ảnh, cùng mẫu cho mọi mô hình; mặc định 1000 mẫu):
    python scripts/vifood54/eval_ov.py ... --baseline OV_S1_EN
    # Δ trong bảng = Δ thực tế trên toàn test (bản trước 12/2026 in nhầm trung bình bootstrap); CI = phân vị.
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
from fast_boot import CocoBoot, boot_aps, make_picks, paired_summary  # noqa: E402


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


def bootstrap_paired(gt: COCO, runs: dict[str, list[dict]], n: int, seed: int
                     ) -> tuple[dict[str, CocoBoot], dict[str, np.ndarray]]:
    """Mỗi mẫu ảnh (lấy có hoàn lại, CÙNG mẫu cho mọi mô hình) -> AP từng lớp. Trả về ({mô hình: CocoBoot}, {mô hình: (n, K)})."""
    picks = None
    cbs, boots = {}, {}
    for m, dets in runs.items():
        cbs[m] = CocoBoot(gt, dets)
        if picks is None:
            picks = make_picks(len(cbs[m].img_ids), n, seed)
        boots[m] = boot_aps(cbs[m], picks)
        print(f'bootstrap {m}: xong {n} mẫu', flush=True)
    return cbs, boots


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--gt', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations/instances_test.json'))
    p.add_argument('--ov', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations_ov/ov_classes.json'))
    p.add_argument('--pred', action='append', required=True, help='TÊN=preds.pkl (TÊN có "*" = đã thấy lớp novel khi train)')
    p.add_argument('--out', default=os.path.join(ROOT, 'grounding_data/vifood54/EVAL_OV.md'))
    p.add_argument('--bootstrap', type=int, default=1000, help='số mẫu bootstrap ghép cặp (0 = bỏ qua)')
    p.add_argument('--baseline', default=None, help='TÊN mô hình làm mốc so ghép cặp, nhiều mốc cách nhau dấu phẩy (mặc định: --pred đầu tiên)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save-boot', default='', help='lưu AP từng lớp của từng mẫu (.npz) để ghép bảng sau')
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
        refs = (args.baseline or rows[0][0]).split(',')
        for ref in refs:
            if ref not in runs:
                sys.exit(f'!! --baseline {ref} không có trong --pred')
        cbs, boots = bootstrap_paired(gt, runs, args.bootstrap, args.seed)

        def grp(m: str, cats: list[int]) -> tuple[float, np.ndarray]:
            cb = cbs[m]
            ix = [cb.cat_ids.index(c) for c in cats]
            return cb.mean_ap(cb.ap_per_cat(), cats), np.nanmean(boots[m][:, ix], axis=1)

        for ref in refs:
            L += ['', f'## So ghép cặp với `{ref}` (bootstrap {args.bootstrap} mẫu theo ảnh test, seed {args.seed})', '',
                  'Δ = AP mô hình − AP mốc trên toàn bộ test (Δ thực tế). CI 95% = phân vị 2,5–97,5 của Δ tính trên CÙNG',
                  'các mẫu ảnh cho mọi mô hình. "Phân biệt được" khi CI không chứa 0.', '',
                  '| Mô hình | AP_novel (CI 95%) | Δ AP_novel (CI 95%) | P(Δ>0) | Δ AP_base (CI 95%) | Kết luận novel |',
                  '|---|---|---|---|---|---|']
            ref_n, ref_nb = grp(ref, novel)
            ref_b, ref_bb = grp(ref, base)
            for name, *_ in rows:
                pn, nb = grp(name, novel)
                lo, hi = np.nanpercentile(nb, [2.5, 97.5])
                if name == ref:
                    L.append(f'| {name} (mốc) | {pn:.3f} ({lo:.3f}–{hi:.3f}) | – | – | – | – |')
                    continue
                pb, bb = grp(name, base)
                dn = paired_summary(pn, ref_n, nb, ref_nb)
                db = paired_summary(pb, ref_b, bb, ref_bb)
                verdict = 'cao hơn' if dn['lo'] > 0 else 'thấp hơn' if dn['hi'] < 0 else 'chưa phân biệt được'
                L.append(f"| {name} | {pn:.3f} ({lo:.3f}–{hi:.3f}) | {dn['delta']:+.3f} ({dn['lo']:+.3f}…{dn['hi']:+.3f}) | "
                         f"{dn['p_pos']:.2f} | {db['delta']:+.3f} ({db['lo']:+.3f}…{db['hi']:+.3f}) | {verdict} |")
        if args.save_boot:
            np.savez_compressed(args.save_boot, cat_ids=np.array(cbs[refs[0]].cat_ids),
                                **{f'boot_{m}': boots[m] for m in boots}, **{f'full_{m}': cbs[m].ap_per_cat() for m in cbs})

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
