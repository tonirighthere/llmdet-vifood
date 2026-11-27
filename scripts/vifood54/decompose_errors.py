#!/usr/bin/env python3
"""
scripts/vifood54/decompose_errors.py
====================================
Phân rã lỗi của một preds.pkl (không cần GPU): điểm mất ở khâu khoanh hay khâu gọi tên?

    python scripts/vifood54/decompose_errors.py \
        grounding_data/vifood54/annotations_en/instances_test.json \
        llmdet_vietnamese_food/work_dirs/vifood54_en_test_b3b/preds.pkl

In ra: 0) mAP gốc; 1) mAP khi bỏ qua lớp (chỉ định vị); 2) mAP khi bỏ dự đoán của lớp không có trong ảnh
(trần của mọi bộ chọn lớp mức ảnh); 3) mAP khi sửa đúng nhãn cho box trùng GT (trần của mọi bộ phân loại crop);
4) mỗi box chỉ giữ lớp điểm cao nhất + độ chính xác tên; 5) mAP trung bình khi bỏ 5 lớp thấp nhất.
"""
import sys, json, pickle, contextlib, io, collections
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
gt_path, pred_path = sys.argv[1], sys.argv[2]
gt = COCO(gt_path)
preds = pickle.load(open(pred_path, 'rb'))
print('keys', list(preds[0].keys()), list(preds[0]['pred_instances'].keys()))
dets = []
for r in preds:
    inst = r['pred_instances']
    for b, s, l in zip(inst['bboxes'].tolist(), inst['scores'].tolist(), inst['labels'].tolist()):
        dets.append({'image_id': int(r['img_id']), 'category_id': int(l), 'bbox': [b[0], b[1], b[2]-b[0], b[3]-b[1]], 'score': float(s)})
cat_ids = sorted(gt.getCatIds()); names = {c['id']: c['name'] for c in gt.loadCats(cat_ids)}
print('n dets', len(dets), 'per img', len(dets)/len(preds), 'label range', min(d['category_id'] for d in dets), max(d['category_id'] for d in dets), 'cat ids', cat_ids[:3], cat_ids[-1])
off = cat_ids[0] - min(d['category_id'] for d in dets) if min(d['category_id'] for d in dets)==0 and cat_ids[0]!=0 else 0
for d in dets: d['category_id'] += off

def ev(g, ds, cats=None, quiet=True):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = g.loadRes(ds); e = COCOeval(g, dt, 'bbox')
        if cats is not None: e.params.catIds = cats
        e.evaluate(); e.accumulate(); e.summarize()
    return e
def show(tag, e): print(f'{tag:55s} mAP {e.stats[0]:.3f}  AP50 {e.stats[1]:.3f}  AP75 {e.stats[2]:.3f}  AR100 {e.stats[8]:.3f}')
def pc(e, cats):
    p = e.eval['precision']; out = {}
    for k, c in enumerate(cats):
        x = p[:, :, k, 0, -1]; out[c] = float(np.mean(x[x > -1])) if (x > -1).any() else float('nan')
    return out

e0 = ev(gt, dets); show('0. baseline (54 lop)', e0); ap0 = pc(e0, cat_ids)

# 1. class-agnostic
g = json.load(open(gt_path)); g1 = json.loads(json.dumps(g))
for a in g1['annotations']: a['category_id'] = 1
g1['categories'] = [{'id': 1, 'name': 'food'}]
G1 = COCO(); G1.dataset = g1
with contextlib.redirect_stdout(io.StringIO()): G1.createIndex()
best = {}
for d in dets:
    k = (d['image_id'], tuple(round(x, 1) for x in d['bbox']))
    if k not in best or d['score'] > best[k]['score']: best[k] = dict(d, category_id=1)
show('1. bo qua lop (chi dinh vi, moi box 1 lan)', ev(G1, list(best.values())))

# 2. oracle image-level class filter
img_cls = collections.defaultdict(set)
for a in g['annotations']: img_cls[a['image_id']].add(a['category_id'])
d2 = [d for d in dets if d['category_id'] in img_cls[d['image_id']]]
show('2. bo du doan cua lop khong co trong anh (hau xu ly)', ev(gt, d2))

# 3. oracle relabel: det matching a GT (IoU>=0.5) takes that GT's class
def iou(b, B):
    x1 = np.maximum(b[0], B[:, 0]); y1 = np.maximum(b[1], B[:, 1]); x2 = np.minimum(b[0]+b[2], B[:, 0]+B[:, 2]); y2 = np.minimum(b[1]+b[3], B[:, 1]+B[:, 3])
    inter = np.clip(x2-x1, 0, None)*np.clip(y2-y1, 0, None); return inter/(b[2]*b[3]+B[:, 2]*B[:, 3]-inter+1e-9)
gt_by = collections.defaultdict(list)
for a in g['annotations']: gt_by[a['image_id']].append(a)
d3 = {}
n_right = n_wrong = n_bg = 0
for d in dets:
    A = gt_by[d['image_id']]; nd = dict(d)
    if A:
        B = np.array([a['bbox'] for a in A]); io_ = iou(d['bbox'], B); j = int(io_.argmax())
        if io_[j] >= 0.5:
            if A[j]['category_id'] == d['category_id']: n_right += 1
            else: n_wrong += 1
            nd['category_id'] = A[j]['category_id']
        else: n_bg += 1
    k = (nd['image_id'], nd['category_id'], tuple(round(x, 1) for x in nd['bbox']))
    if k not in d3 or nd['score'] > d3[k]['score']: d3[k] = nd
show('3. sua nhan moi box trung GT (phan loai hoan hao)', ev(gt, list(d3.values())))

# 4. top-1 label per box (each query box keeps only best class)
b1 = {}
for d in dets:
    k = (d['image_id'], tuple(round(x, 1) for x in d['bbox']))
    if k not in b1 or d['score'] > b1[k]['score']: b1[k] = d
show('4. moi box chi giu lop diem cao nhat', ev(gt, list(b1.values())))
# top-1 accuracy of matched boxes at score>=0.3
ok = bad = 0; miss = collections.Counter(); tot = collections.Counter()
for d in b1.values():
    if d['score'] < 0.3: continue
    A = gt_by[d['image_id']]
    if not A: continue
    B = np.array([a['bbox'] for a in A]); io_ = iou(d['bbox'], B); j = int(io_.argmax())
    if io_[j] >= 0.5:
        if A[j]['category_id'] == d['category_id']: ok += 1
        else: bad += 1
print(f'   box score>=0.3 trung GT (IoU>=0.5): dung lop {ok}, sai lop {bad}  -> do chinh xac ten {ok/(ok+bad):.3f}')

# 5. drop worst classes
worst = sorted(cat_ids, key=lambda c: ap0[c])[:6]
print('   6 lop thap nhat:', [(names[c], round(ap0[c], 3)) for c in worst])
keep = [c for c in cat_ids if c not in worst[:5]]
print(f'5. mAP trung binh khi bo 5 lop thap nhat (49 lop): {np.mean([ap0[c] for c in keep]):.3f}')
# score distribution of true positives
tp_scores = []
for img, A in gt_by.items():
    pass
sc = np.array([d['score'] for d in dets]); print('   phan vi diem:', np.percentile(sc, [50, 90, 99, 99.9]).round(3))
