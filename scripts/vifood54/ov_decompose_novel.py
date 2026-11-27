import sys, json, pickle, contextlib, io, collections
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
gt_path, pred_path, ov_path = sys.argv[1:4]
g = json.load(open(gt_path)); gt = COCO(gt_path)
novel = json.load(open(ov_path))['novel_ids']; names = {c['id']: c['name'] for c in g['categories']}
base = [c for c in names if c not in novel]
preds = pickle.load(open(pred_path, 'rb'))
dets = []
for r in preds:
    i = r['pred_instances']
    for b, s, l in zip(i['bboxes'].tolist(), i['scores'].tolist(), i['labels'].tolist()):
        dets.append({'image_id': int(r['img_id']), 'category_id': int(l), 'bbox': [b[0], b[1], b[2]-b[0], b[3]-b[1]], 'score': float(s)})
def ev(ds, cats):
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(ds), 'bbox'); e.params.catIds = cats; e.evaluate(); e.accumulate(); e.summarize()
    return e.stats
def show(t, ds):
    n = ev(ds, novel); b = ev(ds, base); print(f'{t:58s} AP_novel {n[0]:.3f} (AP50 {n[1]:.3f}, AR100 {n[8]:.3f}) | AP_base {b[0]:.3f}')
def iou(b, B):
    x1 = np.maximum(b[0], B[:, 0]); y1 = np.maximum(b[1], B[:, 1]); x2 = np.minimum(b[0]+b[2], B[:, 0]+B[:, 2]); y2 = np.minimum(b[1]+b[3], B[:, 1]+B[:, 3])
    inter = np.clip(x2-x1, 0, None)*np.clip(y2-y1, 0, None); return inter/(b[2]*b[3]+B[:, 2]*B[:, 3]-inter+1e-9)
show('0. goc', dets)
gt_by = collections.defaultdict(list); img_cls = collections.defaultdict(set)
for a in g['annotations']: gt_by[a['image_id']].append(a); img_cls[a['image_id']].add(a['category_id'])
show('1. chi giu lop co trong anh (tran chon lop muc anh)', [d for d in dets if d['category_id'] in img_cls[d['image_id']]])
# box-level: unique boxes with their max score, relabel to GT class if matched
ub = {}
for d in dets:
    k = (d['image_id'], tuple(round(x, 1) for x in d['bbox']))
    if k not in ub or d['score'] > ub[k]['score']: ub[k] = d
print('   so box khac nhau / anh:', len(ub)/len(preds))
d3 = {}
for d in dets:
    A = gt_by[d['image_id']]; nd = dict(d)
    if A:
        B = np.array([a['bbox'] for a in A]); io_ = iou(d['bbox'], B); j = int(io_.argmax())
        if io_[j] >= 0.5: nd['category_id'] = A[j]['category_id']
    k = (nd['image_id'], nd['category_id'], tuple(round(x, 1) for x in nd['bbox']))
    if k not in d3 or nd['score'] > d3[k]['score']: d3[k] = nd
show('2. sua dung ten cho box trung GT (tran goi ten muc box)', list(d3.values()))
# novel GT: is it localized? what is it called?
by_img = collections.defaultdict(list)
for d in ub.values(): by_img[d['image_id']].append(d)
best_by_cls = collections.defaultdict(dict)
for d in dets:
    k = (d['image_id'], tuple(round(x, 1) for x in d['bbox']))
    best_by_cls[k][d['category_id']] = max(d['score'], best_by_cls[k].get(d['category_id'], 0))
print('\nlop novel | #GT | co box IoU>=0.5 (bat ky diem) | box do diem>=0.3 | ten top-1 dung | ten novel trong top-3 | bi goi thanh (top-1)')
T = collections.Counter()
for c in novel:
    n = loc = loc3 = ok = top3 = 0; conf = collections.Counter()
    for img, A in gt_by.items():
        P = by_img.get(img, [])
        for a in A:
            if a['category_id'] != c: continue
            n += 1
            if not P: continue
            B = np.array([p['bbox'] for p in P]); io_ = iou(a['bbox'], B)
            cand = [P[j] for j in np.where(io_ >= 0.5)[0]]
            if not cand: continue
            loc += 1
            p = max(cand, key=lambda x: x['score'])
            loc3 += p['score'] >= 0.3
            k = (p['image_id'], tuple(round(x, 1) for x in p['bbox'])); sc = best_by_cls[k]
            rank = sorted(sc, key=sc.get, reverse=True)
            ok += rank[0] == c; top3 += c in rank[:3]; conf[names[rank[0]]] += rank[0] != c
    T.update(n=n, loc=loc, loc3=loc3, ok=ok, top3=top3)
    print(f'{names[c]:22s} | {n:3d} | {loc/n:.2f} | {loc3/n:.2f} | {ok/n:.2f} | {top3/n:.2f} | {conf.most_common(3)}')
print(f"{'TONG':22s} | {T['n']:3d} | {T['loc']/T['n']:.2f} | {T['loc3']/T['n']:.2f} | {T['ok']/T['n']:.2f} | {T['top3']/T['n']:.2f}")
