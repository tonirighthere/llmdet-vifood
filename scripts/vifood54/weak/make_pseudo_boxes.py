#!/usr/bin/env python3
"""
scripts/vifood54/weak/make_pseudo_boxes.py
==========================================
Nhãn mức ảnh + dự đoán của detector -> pseudo-box -> dữ liệu train OD (tương đương bước dựng LCS của LLMDet).

Đầu vào cho mỗi nguồn weak (build_weak_set.py): weak_<src>.jsonl, instances_weak_<src>.json và preds.pkl do
mmdet_test.py sinh khi chạy detector OV-S1 (chỉ học 46 lớp base) trên các ảnh đó với prompt đủ 54 tên.
Nhãn dự đoán của detector KHÔNG được tin (lớp novel nó chưa học); chỉ dùng box + điểm như đề xuất không phân lớp.

Chọn pseudo-box cho một ảnh (select_pseudo):
  1. bỏ dự đoán điểm < --min-score; gom cụm không phân lớp (IoU >= --nms-iou): mỗi cụm = 1 vùng, điểm = max.
  2. nguồn novel: vùng ứng viên = cụm có IoU < --iou-known với mọi box base người vẽ (món đã biết thì không phải novel).
     nguồn folder: mọi cụm là ứng viên; cụm detector tự tin là món base (>= --base-thr) không được làm cụm thêm và
     được giữ làm pseudo base.
  3. ảnh 1 nhãn: lấy cụm điểm cao nhất (bỏ ảnh nếu < --min-top), thêm cụm có điểm >= max(--abs-thr, --rel-thr x top),
     tối đa --max-per-image (ảnh có nhiều chén cùng món).
     ảnh nhiều nhãn novel: mỗi nhãn lấy cụm có điểm cao nhất CHO ĐÚNG nhãn đó (thành viên cụm có label = nhãn), tham lam.
  --siglip (C1, C2): mỗi cụm ứng viên crop -> SigLIP p(54 lớp); bỏ cụm mà nhãn ảnh không nằm trong top --sig-topk;
     chọn cụm theo điểm detector x p(nhãn); cụm thêm phải có SigLIP top-1 = nhãn và điểm detector >= --abs-thr, không
     nằm trong (>= --contain-thr diện tích) cụm đã chọn. Xác suất cache ở <ov-dir>/weak/siglip_probs_<kind>.npz.
  --drop-unlabeled (C3): ảnh novel có nhãn không chọn được pseudo-box -> bỏ khỏi train (món novel không bị học là nền).
     Nếu số ảnh bỏ > 10% train OV thì chỉ bỏ ảnh không có box base người vẽ.
Ảnh nguồn novel: pseudo-box được GỘP vào dòng OV train sẵn có (giữ box base). Ảnh nguồn folder: thêm dòng mới, kèm box
base detector tự tin (để món base trong ảnh không bị học thành nền).

    python scripts/vifood54/weak/make_pseudo_boxes.py \
        --src novel weak/weak_novel.jsonl weak/instances_weak_novel.json <work_dir>/preds.pkl \
        [--src folder weak/weak_folder.jsonl weak/instances_weak_folder.json <work_dir2>/preds.pkl] \
        [--oracle weak/weak_novel_oracle.jsonl]

Đầu ra trong annotations_ov_en/: train_od_pseudo.jsonl, train_od_rfs_pseudo.jsonl, class_drop_pseudo.json,
label_map_pseudo.json; báo cáo grounding_data/vifood54/PSEUDO_REPORT.md (có số đo so với box thật nếu --oracle).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pickle
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
from build_vifood54 import class_drop_probs, repeat_factors  # noqa: E402

EN = os.path.join(ROOT, 'grounding_data/vifood54/annotations_en')
OV = os.path.join(ROOT, 'grounding_data/vifood54/annotations_ov_en')


@dataclass
class Params:
    min_score: float = 0.05     # bỏ dự đoán quá yếu trước khi gom cụm
    nms_iou: float = 0.5        # gom cụm không phân lớp (cùng một đĩa được dự đoán với nhiều tên)
    iou_known: float = 0.5      # cụm trùng vùng đã biết (box base) -> không phải món novel
    base_thr: float = 0.4       # [folder] box base detector tự tin -> coi là vùng đã biết + thêm làm pseudo base
    min_top: float = 0.10       # cụm tốt nhất yếu hơn ngưỡng này -> bỏ ảnh (không đoán bừa)
    abs_thr: float = 0.25       # cụm thêm (nhiều chén cùng món) phải >= ngưỡng tuyệt đối này
    rel_thr: float = 0.6        # ... và >= rel_thr x điểm cụm tốt nhất
    max_per_image: int = 8      # ảnh nhiều miếng cùng món (bánh pía ~5,7 box/ảnh); thừa thì bị lọc bởi abs_thr, rel_thr
    sig_topk: int = 3           # [--siglip] nhãn ảnh phải nằm trong top-k của SigLIP để giữ cụm
    contain_thr: float = 0.8    # [--siglip] cụm thêm nằm trong cụm đã chọn (giao / diện tích cụm nhỏ) -> bỏ


@dataclass
class Cluster:
    box: np.ndarray                                   # (4,) xyxy của dự đoán điểm cao nhất
    score: float
    label_score: dict[int, float] = field(default_factory=dict)  # điểm cao nhất của từng nhãn trong cụm


# ───────────────────────────── hình học ─────────────────────────────

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N,4), b (M,4) xyxy -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = a[:, None, :].astype(np.float64)   # (N,1,4)
    b = b[None, :, :].astype(np.float64)   # (1,M,4)
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih                                                   # (N,M)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.clip(area_a + area_b - inter, 1e-9, None)


def cluster_preds(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_thr: float) -> list[Cluster]:
    """NMS không phân lớp nhưng giữ điểm theo từng nhãn của các dự đoán bị gộp. boxes (N,4), scores (N,), labels (N,)."""
    order = np.argsort(-scores, kind='stable')
    alive = np.ones(len(order), dtype=bool)
    ious = iou_matrix(boxes[order], boxes[order])
    out: list[Cluster] = []
    for i in range(len(order)):
        if not alive[i]:
            continue
        members = np.where(alive & (ious[i] >= iou_thr))[0]
        members = members[members >= i]
        alive[members] = False
        alive[i] = False
        c = Cluster(box=boxes[order[i]].copy(), score=float(scores[order[i]]))
        for m in np.concatenate([[i], members]):
            lab = int(labels[order[m]])
            c.label_score[lab] = max(c.label_score.get(lab, 0.0), float(scores[order[m]]))
        out.append(c)
    return out


# ───────────────────────────── chọn pseudo-box ─────────────────────────────

def contain_frac(a: np.ndarray, b: np.ndarray) -> float:
    """diện tích giao / diện tích box nhỏ hơn (a, b xyxy)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / max(small, 1e-9)


SigFn = Callable[[list['Cluster']], np.ndarray]   # cụm ứng viên -> (len, số lớp) xác suất SigLIP


def select_pseudo(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, known_boxes: Optional[np.ndarray],
                  targets: list[int], base_ids: set[int], prm: Params, sig: Optional[SigFn] = None
                  ) -> tuple[list[tuple[np.ndarray, int, float]], list[tuple[np.ndarray, int, float]], str]:
    """
    boxes (N,4) xyxy, scores (N,), labels (N,) = dự đoán của detector trên một ảnh weak.
    known_boxes (K,4) = box base người vẽ (nguồn novel). None = nguồn folder: không có box nào; nhãn ảnh đảm bảo món
      đích có mặt, ảnh crawl thường chụp món đích là chính -> cụm điểm cao nhất dành cho món đích, các cụm còn lại
      mà detector tự tin là món base (>= base_thr) thành pseudo base (để món base không bị học thành nền).
    Trả về (pseudo cho nhãn weak, pseudo base [chỉ nguồn folder], trạng thái).
    """
    keep = scores >= prm.min_score
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    clusters = cluster_preds(boxes, scores, labels, prm.nms_iou)
    folder = known_boxes is None

    def base_conf(c: Cluster) -> tuple[Optional[int], float]:
        return max(((l, sc) for l, sc in c.label_score.items() if l in base_ids and l not in targets),
                   key=lambda t: t[1], default=(None, 0.0))

    if not folder and len(known_boxes) and clusters:
        ov = iou_matrix(np.array([c.box for c in clusters]).reshape(-1, 4), known_boxes).max(1)
        cands = [c for c, o in zip(clusters, ov) if o < prm.iou_known]
    else:
        cands = list(clusters)
    if not cands:
        return [], [], 'không còn vùng ứng viên'

    out: list[tuple[np.ndarray, int, float]] = []
    used: set[int] = set()
    if sig is not None:
        P = sig(cands)
        rank_ok = [set(np.argsort(-P[i])[:prm.sig_topk].tolist()) for i in range(len(cands))]
        if len(targets) == 1:
            t = targets[0]
            valid = [i for i in range(len(cands)) if t in rank_ok[i]]
            if not valid:
                return [], [], 'SigLIP loại mọi cụm'
            order = sorted(valid, key=lambda i: -cands[i].score * P[i][t])
            top = cands[order[0]]
            if top.score < prm.min_top:
                return [], [], f'cụm tốt nhất {top.score:.2f} < min_top'
            out.append((top.box, t, top.score))
            used.add(order[0])
            for i in order[1:]:
                c = cands[i]
                if len(out) >= prm.max_per_image:
                    break
                if int(np.argmax(P[i])) != t or c.score < prm.abs_thr:
                    continue
                if any(contain_frac(c.box, b) >= prm.contain_thr for b, _, _ in out):
                    continue
                if folder and base_conf(c)[1] >= prm.base_thr:
                    continue
                out.append((c.box, t, c.score))
                used.add(i)
        else:
            pairs = sorted(((c.score * P[i][t], i, t) for i, c in enumerate(cands) for t in targets
                            if t in rank_ok[i] and c.score >= prm.min_top), reverse=True)
            used_t: set[int] = set()
            for sc, i, t in pairs:
                if i in used or t in used_t:
                    continue
                used.add(i)
                used_t.add(t)
                out.append((cands[i].box, t, cands[i].score))
    elif len(targets) == 1:
        t = targets[0]
        order = sorted(range(len(cands)), key=lambda i: -cands[i].score)
        top = cands[order[0]]
        if top.score < prm.min_top:
            return [], [], f'cụm tốt nhất {top.score:.2f} < min_top'
        out.append((top.box, t, top.score))
        used.add(order[0])
        thr = max(prm.abs_thr, prm.rel_thr * top.score)
        for i in order[1:]:
            c = cands[i]
            if len(out) >= prm.max_per_image or c.score < thr:
                break
            if folder and base_conf(c)[1] >= prm.base_thr:
                continue                     # nhiều khả năng là món base khác trong ảnh (chén nước chấm, rau...)
            out.append((c.box, t, c.score))
            used.add(i)
    else:
        # nhiều nhãn: ghép tham lam (nhãn, cụm) theo điểm của đúng nhãn đó
        pairs = sorted(((c.label_score.get(t, 0.0), i, t) for i, c in enumerate(cands) for t in targets), reverse=True)
        used_t: set[int] = set()
        for sc, i, t in pairs:
            if sc < prm.min_top or i in used or t in used_t:
                continue
            used.add(i)
            used_t.add(t)
            out.append((cands[i].box, t, sc))

    pseudo_base: list[tuple[np.ndarray, int, float]] = []
    if folder:
        for i, c in enumerate(cands):
            lab, sc = base_conf(c)
            if i not in used and lab is not None and sc >= prm.base_thr:
                pseudo_base.append((c.box, lab, sc))
    return out, pseudo_base, 'ok' if out else 'không nhãn nào đủ điểm'


# ───────────────────────────── đo so với box thật ─────────────────────────────

def match_stats(pred: list[tuple[np.ndarray, int]], gt: list[tuple[np.ndarray, int]], iou_thr: float = 0.5
                ) -> tuple[int, int, list[float]]:
    """Ghép tham lam cùng nhãn theo IoU. Trả về (số pseudo đúng, số GT được phủ, IoU của các cặp đúng)."""
    tp, ious_ok = 0, []
    used = set()
    for pb, pl in pred:
        best, bj = 0.0, -1
        for j, (gb, gl) in enumerate(gt):
            if j in used or gl != pl:
                continue
            v = float(iou_matrix(pb[None], gb[None])[0, 0])
            if v > best:
                best, bj = v, j
        if best >= iou_thr:
            used.add(bj)
            tp += 1
            ious_ok.append(best)
    return tp, len(used), ious_ok


# ───────────────────────────── I/O ─────────────────────────────

def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def to_np(x: Any) -> np.ndarray:
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def load_preds(pkl: str, coco_json: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """preds.pkl (DumpDetResults của mmdet) -> {filename: (boxes (N,4), scores (N,), labels (N,))}."""
    id2file = {im['id']: im['file_name'] for im in json.load(open(coco_json, encoding='utf-8'))['images']}
    with open(pkl, 'rb') as f:
        preds = pickle.load(f)
    out = {}
    for r in preds:
        inst = r['pred_instances']
        out[id2file[int(r['img_id'])]] = (to_np(inst['bboxes']).reshape(-1, 4).astype(np.float64),
                                          to_np(inst['scores']).reshape(-1).astype(np.float64),
                                          to_np(inst['labels']).reshape(-1).astype(np.int64))
    missing = set(id2file.values()) - set(out)
    if missing:
        sys.exit(f'!! preds.pkl thiếu {len(missing)} ảnh của {coco_json} (chạy mmdet_test sai ann_file?)')
    return out


def short_caption(insts: list[dict[str, Any]]) -> str:
    present = list(dict.fromkeys(i['category'] for i in insts))
    return ' . '.join(present) + ' .' if present else ''


def inst(box: np.ndarray, label: int, name: str, score: float) -> dict[str, Any]:
    return {'bbox': [round(float(v), 2) for v in box], 'label': int(label), 'category': name,
            'pseudo': True, 'score': round(float(score), 3)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--src', nargs=4, action='append', required=True, metavar=('KIND', 'WEAK', 'COCO', 'PREDS'),
                   help='KIND = novel | folder; có thể lặp lại')
    p.add_argument('--ov-dir', default=OV)
    p.add_argument('--label-map', default=os.path.join(EN, 'label_map.json'))
    p.add_argument('--oracle', default=None, help='weak_novel_oracle.jsonl -> đo precision / recall pseudo-box')
    p.add_argument('--report', default=os.path.join(ROOT, 'grounding_data/vifood54/PSEUDO_REPORT.md'))
    p.add_argument('--repeat-thr', type=float, default=0.05)
    p.add_argument('--head-cap', type=int, default=400)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--siglip', action='store_true', help='C1+C2: SigLIP xác nhận cụm ứng viên')
    p.add_argument('--drop-unlabeled', action='store_true', help='C3: bỏ ảnh novel không chọn được pseudo-box')
    for k, v in Params().__dict__.items():
        p.add_argument('--' + k.replace('_', '-'), type=type(v), default=v)
    args = p.parse_args()
    prm = Params(**{k: getattr(args, k) for k in Params().__dict__})

    label_map = {int(k): v for k, v in json.load(open(args.label_map, encoding='utf-8')).items()}
    ov_cls = json.load(open(os.path.join(args.ov_dir, 'ov_classes.json'), encoding='utf-8'))
    novel_ids = set(ov_cls['novel_ids'])
    base_ids = set(label_map) - novel_ids
    ov_rows = read_jsonl(os.path.join(args.ov_dir, 'train_od.jsonl'))
    by_file = {r['filename']: r for r in ov_rows}
    human = ov_rows[0]['conversations'][0] if ov_rows and ov_rows[0].get('conversations') else None

    status = collections.Counter()
    per_cls = collections.defaultdict(lambda: collections.Counter())
    pseudo_by_file: dict[str, list[tuple[np.ndarray, int, float]]] = {}
    new_rows: list[dict[str, Any]] = []
    targets_by_file: dict[str, list[int]] = {}
    for kind, weak_path, coco_path, pkl in args.src:
        if kind not in ('novel', 'folder'):
            sys.exit(f'!! KIND không hợp lệ: {kind}')
        preds = load_preds(pkl, coco_path)
        weak_rows = read_jsonl(weak_path)

        def known_of(w):
            return np.array([i['bbox'] for i in w['known_instances']], dtype=np.float64).reshape(-1, 4) \
                if kind == 'novel' else None

        sig_fn: dict[str, SigFn] = {}
        if args.siglip:
            # lượt 1: gom mọi cụm ứng viên (không phụ thuộc SigLIP) -> chạy SigLIP theo lô, cache theo (ảnh, box)
            req: dict[tuple[str, tuple], None] = {}
            for w in weak_rows:
                def collect(cands, f=w['filename']):
                    for c in cands:
                        req[(f, tuple(np.round(c.box, 2)))] = None
                    return np.zeros((len(cands), len(label_map)))
                b, s, l = preds[w['filename']]
                select_pseudo(b, s, l, known_of(w), w['label_ids'], base_ids, prm, sig=collect)
            keys = list(req)
            cache = os.path.join(args.ov_dir, 'weak', f'siglip_probs_{kind}.npz')
            P = None
            files = np.array([f for f, _ in keys])
            bxs = np.array([b for _, b in keys], dtype=np.float64).reshape(-1, 4)
            if os.path.exists(cache):
                z = np.load(cache)
                if z['files'].tolist() == files.tolist() and np.allclose(z['boxes'], bxs):
                    P = z['probs']
            if P is None:
                sys.path.insert(0, os.path.join(HERE, '..'))
                from siglip_util import Siglip
                P = Siglip('name_def').probs([(os.path.join(ROOT, f), b) for f, b in keys])
                np.savez(cache, files=files, boxes=bxs, probs=P)
            lut = {k: P[i] for i, k in enumerate(keys)}
            for w in weak_rows:
                sig_fn[w['filename']] = (lambda cands, f=w['filename']:
                                         np.stack([lut[(f, tuple(np.round(c.box, 2)))] for c in cands]))
            print(f'SigLIP: {len(keys)} cụm ứng viên ({kind})', flush=True)

        for w in weak_rows:
            boxes, scores, labels = preds[w['filename']]
            known = known_of(w)
            sel, pbase, st = select_pseudo(boxes, scores, labels, known, w['label_ids'], base_ids, prm,
                                           sig=sig_fn.get(w['filename']))
            status[f'{kind}: {st}'] += 1
            for t in w['label_ids']:
                per_cls[t]['images'] += 1
                per_cls[t]['images_with_pseudo'] += any(l == t for _, l, _ in sel)
            for _, l, _ in sel:
                per_cls[l]['boxes'] += 1
            if kind == 'novel':
                if w['filename'] not in by_file:
                    sys.exit(f'!! ảnh {w["filename"]} không có trong {args.ov_dir}/train_od.jsonl (split OV khác?)')
                pseudo_by_file[w['filename']] = sel
                targets_by_file[w['filename']] = list(w['label_ids'])
            elif sel:
                insts = [inst(b, l, label_map[l], s) for b, l, s in pbase + sel]
                row = {'filename': w['filename'], 'height': w['height'], 'width': w['width'],
                       'detection': {'instances': insts}}
                if human:
                    row['conversations'] = [human, {'from': 'gpt', 'value': short_caption(insts)}]
                new_rows.append(row)

    # C3: ảnh novel còn nhãn chưa có pseudo-box -> bỏ khỏi train
    drop_files: set[str] = set()
    drop_note = ''
    if args.drop_unlabeled:
        miss = {f for f, t in targets_by_file.items() if set(t) - {l for _, l, _ in pseudo_by_file.get(f, [])}}
        drop_files = miss
        if len(miss) > 0.1 * len(ov_rows):
            drop_files = {f for f in miss if not by_file[f]['detection']['instances']}
            drop_note = f' (vượt 10% train -> chỉ bỏ ảnh không có box base; ảnh thiếu pseudo: {len(miss)})'
    # gộp pseudo vào dòng OV train (giữ box base người vẽ)
    out_rows = []
    for r in ov_rows:
        if r['filename'] in drop_files:
            continue
        sel = pseudo_by_file.get(r['filename'])
        if sel:
            insts = r['detection']['instances'] + [inst(b, l, label_map[l], s) for b, l, s in sel]
            r = dict(r, detection={'instances': insts})
            if r.get('conversations'):
                r['conversations'] = [r['conversations'][0], {'from': 'gpt', 'value': short_caption(insts)}]
        out_rows.append(r)
    out_rows += new_rows

    # kiểm tra: box novel duy nhất được phép là pseudo
    leak = sum(1 for r in out_rows for i in r['detection']['instances'] if i['label'] in novel_ids and not i.get('pseudo'))
    assert leak == 0, f'rò rỉ {leak} box novel người vẽ vào dữ liệu train'

    # RFS + class dropout tính lại trên dữ liệu mới (giống make_ov_split.py)
    recs = [{'boxes': r['detection']['instances']} for r in out_rows]
    _, img_rep = repeat_factors(recs, len(label_map), args.repeat_thr)
    rng = random.Random(args.seed)
    rfs = []
    for r, rep in zip(out_rows, img_rep):
        n = int(math.floor(rep)) + (1 if rng.random() < rep - math.floor(rep) else 0)
        rfs.extend([r] * n)
    drop = class_drop_probs([{'boxes': r['detection']['instances']} for r in rfs], args.head_cap)
    used = sorted({i['label'] for r in out_rows for i in r['detection']['instances']})

    d = args.ov_dir
    write_jsonl(os.path.join(d, 'train_od_pseudo.jsonl'), out_rows)
    write_jsonl(os.path.join(d, 'train_od_rfs_pseudo.jsonl'), rfs)
    json.dump({str(k): v for k, v in drop.items()}, open(os.path.join(d, 'class_drop_pseudo.json'), 'w'), indent=2)
    json.dump({str(i): label_map[i] for i in used}, open(os.path.join(d, 'label_map_pseudo.json'), 'w',
                                                         encoding='utf-8'), ensure_ascii=False, indent=2)

    # ── báo cáo ──
    L = ['# Pseudo-box cho lớp novel', '',
         f'Tham số: {prm.__dict__}', '',
         f'- Chế độ: siglip={args.siglip}, drop_unlabeled={args.drop_unlabeled}',
         f'- Dòng train: {len(out_rows)} (thêm {len(new_rows)} ảnh ngoài, bỏ {len(drop_files)} ảnh novel thiếu pseudo'
         f'{drop_note}), sau RFS {len(rfs)}',
         f'- Lớp trong label_map_pseudo: {len(used)} (base {len(base_ids & set(used))}, '
         f'novel có pseudo {len(novel_ids & set(used))})', '', '## Trạng thái ảnh', '']
    L += [f'- {k}: {v}' for k, v in sorted(status.items())]
    oracle = {o['filename']: o['gt_novel'] for o in read_jsonl(args.oracle)} if args.oracle else None
    L += ['', '## Theo lớp', '']
    if oracle:
        L += ['| lớp | ảnh | ảnh có pseudo | pseudo-box | box thật | precision@0.5 | recall@0.5 | IoU TB (cặp đúng) |',
              '|---|---|---|---|---|---|---|---|']
        agg = collections.defaultdict(lambda: [0, 0, 0, 0, []])  # pseudo, gt, tp, covered, ious
        for f, gts in oracle.items():
            sel = pseudo_by_file.get(f, [])
            for c in {g['label'] for g in gts} | {l for _, l, _ in sel}:
                pr = [(b, l) for b, l, _ in sel if l == c]
                gt = [(np.array(g['bbox'], dtype=np.float64), g['label']) for g in gts if g['label'] == c]
                tp, cov, ious = match_stats(pr, gt)
                a = agg[c]
                a[0] += len(pr); a[1] += len(gt); a[2] += tp; a[3] += cov; a[4] += ious
        tot = [0, 0, 0, 0, []]
        for c in sorted(agg):
            a = agg[c]
            tot = [tot[0] + a[0], tot[1] + a[1], tot[2] + a[2], tot[3] + a[3], tot[4] + a[4]]
            L.append(f'| {label_map[c]} | {per_cls[c]["images"]} | {per_cls[c]["images_with_pseudo"]} | {a[0]} | {a[1]} | '
                     f'{a[2] / max(a[0], 1):.3f} | {a[3] / max(a[1], 1):.3f} | '
                     f'{(np.mean(a[4]) if a[4] else float("nan")):.3f} |')
        L.append(f'| **tổng** | | | {tot[0]} | {tot[1]} | {tot[2] / max(tot[0], 1):.3f} | {tot[3] / max(tot[1], 1):.3f} | '
                 f'{(np.mean(tot[4]) if tot[4] else float("nan")):.3f} |')
        L += ['', 'precision = tỉ lệ pseudo-box trùng box thật cùng lớp (IoU >= 0.5); recall = tỉ lệ box thật được phủ. '
              'Box thật CHỈ dùng để đo ở đây, không đưa vào train.']
    else:
        L += ['| lớp | ảnh | ảnh có pseudo | pseudo-box |', '|---|---|---|---|']
        for c in sorted(per_cls):
            L.append(f'| {label_map[c]} | {per_cls[c]["images"]} | {per_cls[c]["images_with_pseudo"]} | {per_cls[c]["boxes"]} |')
    with open(args.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(f'-> {d}/train_od_rfs_pseudo.jsonl, label_map_pseudo.json, class_drop_pseudo.json; {args.report}')


if __name__ == '__main__':
    main()
