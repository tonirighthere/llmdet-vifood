#!/usr/bin/env python3
"""G4 p4h — teacher MM-GDINO Swin-L khoanh box cho TỪNG cụm caption (D1, D2). Bước suy luận (GPU) tách khỏi bước chọn
(CPU): lưu mọi box điểm ≥ --keep-score của mọi cụm (kể cả cụm Gemma bác), để quy tắc chọn (plan mục 4, 9.4, 9.7) áp sau
mà không phải chạy lại GPU.

Ảnh đưa vào đã xoay theo EXIF (ImageOps.exif_transpose) -> toạ độ box khớp gói gán tay box_annot_100.jsonl.
Một prompt/ảnh: "<cụm 1> . <cụm 2> . ..." với tokens_positive từng cụm (như eval_grounding.py); nhãn dự đoán = chỉ số cụm.

    cd llmdet_vietnamese_food
    PYTHONPATH=. python ../scripts/vifood54/weak/phrase_pseudo_box.py infer --set D2 \\
        --phrases <phrases_v1>/phrases_D2.jsonl --out <dir>/teacher_D2.jsonl
Ra: teacher_<set>.jsonl {filename, width, height, phrases:[...], boxes:[[x1,y1,x2,y2,score,idx_cụm], ...]}. Chạy lại an toàn.

Bước chọn (CPU, quy tắc ghi trước — plan mục 4, 9.4 điểm 6, 9.7):
    python phrase_pseudo_box.py select-d2 --teacher teacher_D2.jsonl --phrases phrases_final_D2.jsonl \
        --d2 grounding_data/vifood54/crawl_d2 --out pseudo_D2.jsonl      # + đo P/R trên box_annot_100.jsonl
    python phrase_pseudo_box.py match-d1 --teacher teacher_D1.jsonl --phrases phrases_final_D1.jsonl \
        --ann grounding_data/vifood54/annotations_en/train_od.jsonl --out d1_phrase_gt.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import time
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CFG = os.path.join(ROOT, 'llmdet_vietnamese_food/configs/grounding_dino_swin_l_teacher.py')


def build_prompt(phrases: list[str]) -> tuple[str, list[list[list[int]]]]:
    """'a . b . c .' + tokens_positive (vị trí ký tự) cho từng cụm."""
    text, tp = '', []
    for p in phrases:
        s = len(text)
        text += p
        tp.append([[s, len(text)]])
        text += ' . '
    return text.strip(), tp


def cmd_infer(a: argparse.Namespace) -> None:
    import torch
    from mmdet.apis import init_detector
    from mmengine.dataset import Compose, pseudo_collate
    from PIL import Image, ImageOps

    rows = [json.loads(x) for x in open(a.phrases, encoding='utf-8') if x.strip()]
    name_of: dict[str, str] = {}
    if a.prepend_name:  # plan 9.9: thêm thực thể = tên lớp tiếng Anh (ngắn) ở đầu prompt
        name_of = {r['filename']: r['labels'][0] for r in jl(a.prepend_name)}
        rows = [r for r in rows if r['filename'] in name_of]
    done = {json.loads(x)['filename'] for x in open(a.out, encoding='utf-8') if x.strip()} if os.path.exists(a.out) else set()
    rows = [r for r in rows if r['filename'] not in done and r['phrases']][: a.limit or None]
    miss = [r['filename'] for r in rows if not os.path.exists(os.path.join(ROOT, r['filename']))]
    if miss:
        raise SystemExit(f'!! thiếu {len(miss)} ảnh, vd. {miss[:3]} (chạy setup_colab.sh / crawl_d2.sh status)')
    ckpt = a.ckpt or os.path.join(ROOT, 'huggingface/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth')
    model = init_detector(a.config, ckpt, device='cuda')
    model.eval()
    steps = [dict(t) for t in model.cfg.test_pipeline if t['type'] != 'LoadAnnotations']
    steps[0] = dict(type='mmdet.LoadImageFromNDArray')  # ảnh đã xoay EXIF, truyền mảng BGR
    steps[-1]['meta_keys'] = ('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor',
                              'text', 'custom_entities', 'tokens_positive')
    pipeline = Compose(steps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    print(f'teacher {os.path.basename(ckpt)}: {len(rows)} ảnh (đã có {len(done)}) -> {a.out}', flush=True)
    t0 = time.time()
    with open(a.out, 'a', encoding='utf-8') as f:
        for k, r in enumerate(rows, 1):
            phrases = [p['text'] for p in r['phrases']]
            if name_of and a.unit_prompt:  # plan 9.10: chỉ tên lớp + đồ đựng (khung "cả đĩa/tô")
                phrases = [name_of[r['filename']]] + list(UNIT_WORDS)
            elif name_of:
                phrases = [name_of[r['filename']]] + [p for p in phrases if p != name_of[r['filename']]]
            text, tp = build_prompt(phrases)
            im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, r['filename']))).convert('RGB')
            bgr = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])  # (H, W, 3) BGR như mmcv
            data = pipeline(dict(img=bgr, img_id=k, img_path=r['filename'], text=text, custom_entities=False,
                                 tokens_positive=tp))
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                pred = model.test_step(pseudo_collate([data]))[0].pred_instances
            b = pred.bboxes.float().cpu().numpy()      # (N, 4) xyxy theo ảnh gốc đã xoay
            s = pred.scores.float().cpu().numpy()      # (N,)
            l = pred.labels.cpu().numpy()              # (N,) chỉ số cụm
            keep = s >= a.keep_score
            boxes = [[round(float(x), 1) for x in bb] + [round(float(sc), 4), int(li)]
                     for bb, sc, li in zip(b[keep], s[keep], l[keep])]
            f.write(json.dumps({'filename': r['filename'], 'width': im.width, 'height': im.height,
                                'phrases': phrases, 'name_idx': 0 if name_of else None, 'boxes': boxes},
                               ensure_ascii=False) + '\n')
            if k % 200 == 0 or k == len(rows):
                f.flush()
                el = time.time() - t0
                print(f'{k}/{len(rows)} · {el / k:.2f}s/ảnh · còn ~{el / k * (len(rows) - k) / 60:.0f} phút', flush=True)


# ───────────────────────────── chọn box (CPU) ─────────────────────────────
SCORE_THR, NMS_IOU, MIN_BOX, MIN_BOX_RELAX, GATE, MATCH_IOU = 0.3, 0.5, 3, 2, 120, 0.5


def jl(p: str) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N,4), b (M,4) xyxy -> (N,M) — như make_pseudo_boxes.py."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = a[:, None, :].astype(np.float64), b[None, :, :].astype(np.float64)   # (N,1,4), (1,M,4)
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih                                                                 # (N,M)
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])  # noqa: E731
    return inter / np.clip(area(a) + area(b) - inter, 1e-9, None)


def nms_keep(boxes: np.ndarray, scores: np.ndarray, thr: float, prio: Optional[np.ndarray] = None) -> list[int]:
    """NMS không phân lớp: một đĩa thường được nhiều cụm khoanh trùng. Thứ tự giữ: ưu tiên (cụm tên món đích < cụm
    dish < cụm khác), rồi điểm — để box món đích không bị box thành phần điểm cao hơn đè mất."""
    prio = np.zeros(len(scores)) if prio is None else prio
    order, keep = list(np.lexsort((-scores, prio))), []
    while order:
        i = order.pop(0)
        keep.append(i)
        if order:
            ov = iou_matrix(boxes[[i]], boxes[order])[0]
            order = [j for j, o in zip(order, ov) if o < thr]
    return keep


def mentions(text: str, name: str) -> bool:
    return re.search(r'\b' + re.escape(name.lower()) + r's?\b', text.lower()) is not None


def kept_boxes(t: dict, allowed: set[str], kind: Optional[dict[str, str]] = None, name: str = ''
               ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """box teacher ≥ SCORE_THR của cụm được phép, sau NMS ưu tiên -> (boxes (K,4), scores (K,), cụm)."""
    rows = [b for b in t['boxes'] if b[4] >= SCORE_THR and t['phrases'][b[5]] in allowed]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0), []
    bx = np.array([r[:4] for r in rows], dtype=np.float64)   # (N,4)
    sc = np.array([r[4] for r in rows])                       # (N,)
    kind = kind or {}

    def pr(ph: str) -> int:
        if kind.get(ph) == 'dish':
            return 0 if name and mentions(ph, name) else 1
        return 2
    prio = np.array([pr(t['phrases'][r[5]]) for r in rows])
    keep = nms_keep(bx, sc, NMS_IOU, prio)
    return bx[keep], sc[keep], [t['phrases'][rows[i][5]] for i in keep]


# Tham số chọn box món đích = Params mặc định của make_pseudo_boxes.py (OV-S1P gốc: P 0,619 / R 0,606), KHÔNG dò lại.
MIN_SCORE, MIN_TOP, ABS_THR, REL_THR, MAX_PER_IMG = 0.05, 0.10, 0.25, 0.6, 8
# plan 9.10 — quy ước khung GT ViFood-54: món phức hợp dọn trong đồ đựng -> box = cả đĩa/tô; món từng chiếc -> box từng chiếc
UNIT_WORDS = ('plate', 'bowl')
IN_CONTAINER = {'com_tam', 'cao_lau', 'oc', 'sup_cua'}
UNIT_THR, UNIT_IOP = 0.3, 0.7


def to_container(tb: np.ndarray, unit: Optional[dict]) -> np.ndarray:
    """Box món đích (K,4) -> box đồ đựng nhỏ nhất chứa nó (≥ 70% diện tích box món nằm trong), điểm đồ đựng ≥ 0,3;
    không có thì giữ nguyên. Box trùng nhau sau khi đổi được gộp ở bước gọi."""
    if unit is None or not len(tb):
        return tb
    cb = np.array([b[:4] for b in unit['boxes'] if b[5] != 0 and b[4] >= UNIT_THR], dtype=np.float64).reshape(-1, 4)
    if not len(cb):
        return tb
    out = tb.copy()
    for k, b in enumerate(tb):
        iw = np.clip(np.minimum(b[2], cb[:, 2]) - np.maximum(b[0], cb[:, 0]), 0, None)
        ih = np.clip(np.minimum(b[3], cb[:, 3]) - np.maximum(b[1], cb[:, 1]), 0, None)
        iop = iw * ih / max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)          # (C,) phần box món nằm trong đồ đựng
        ok = np.where(iop >= UNIT_IOP)[0]
        if len(ok):
            areas = (cb[ok, 2] - cb[ok, 0]) * (cb[ok, 3] - cb[ok, 1])
            out[k] = cb[ok[int(np.argmin(areas))]]
    return out


def select_name(t: dict, allowed: set[str], kind: dict[str, str], unit: Optional[dict] = None
                ) -> tuple[np.ndarray, np.ndarray, list[str], set[int]]:
    """plan 9.9. Box món đích: box của thực thể tên lớp (điểm ≥ 0,05) -> NMS 0,5 -> cụm tốt nhất (≥ 0,10) + cụm thêm
    ≥ max(0,25; 0,6 × tốt nhất), tối đa 8. Box cụm khác: như 9.8 (≥ 0,3, chỉ cụm còn sau p4g), bị box đích đè nếu trùng.
    -> (boxes (K,4), scores (K,), nhãn cụm, chỉ số box đích)."""
    nm = t['phrases'][t['name_idx']]
    rows = [b for b in t['boxes'] if b[5] == t['name_idx'] and b[4] >= MIN_SCORE]
    tb = np.array([r[:4] for r in rows], dtype=np.float64).reshape(-1, 4)   # (N,4)
    ts = np.array([r[4] for r in rows])                                     # (N,)
    sel: list[int] = []
    if len(rows):
        keep = nms_keep(tb, ts, NMS_IOU)          # đã xếp theo điểm giảm dần
        if ts[keep[0]] >= MIN_TOP:
            thr = max(ABS_THR, REL_THR * ts[keep[0]])
            sel = [keep[0]] + [k for k in keep[1:] if ts[k] >= thr][: MAX_PER_IMG - 1]
    if sel and unit is not None:  # plan 9.10: món dọn trong đồ đựng -> khung cả đĩa/tô; gộp box trùng sau khi đổi
        tb = tb.copy()
        tb[sel] = to_container(tb[sel], unit)
        sel = [sel[j] for j in nms_keep(tb[sel], ts[sel], NMS_IOU)]
    ob, os_, op = kept_boxes(t, allowed - {nm}, kind)
    if sel and len(op):  # box cụm khác trùng box đích -> bỏ (box đích ưu tiên)
        ov = iou_matrix(ob, tb[sel]).max(1)
        k2 = [i for i in range(len(op)) if ov[i] < NMS_IOU]
        ob, os_, op = ob[k2], os_[k2], [op[i] for i in k2]
    bx = np.concatenate([tb[sel], ob]) if sel else ob
    sc = np.concatenate([ts[sel], os_]) if sel else os_
    return bx, sc, [nm] * len(sel) + op, set(range(len(sel)))


def match_stats(pred: list[np.ndarray], gt: list[np.ndarray]) -> tuple[int, int]:
    """ghép tham lam theo điểm (pred đã xếp giảm dần), IoU ≥ 0,5 — cùng lớp vì chỉ so món đích."""
    used, tp = set(), 0
    for pb in pred:
        if not gt:
            break
        ov = iou_matrix(pb[None], np.array(gt))[0]
        cand = [(v, j) for j, v in enumerate(ov) if j not in used and v >= MATCH_IOU]
        if cand:
            used.add(max(cand)[1])
            tp += 1
    return tp, len(used)


def cmd_select_d2(a: argparse.Namespace) -> None:
    d2 = os.path.abspath(a.d2)
    fin = {r['filename']: r for r in jl(os.path.join(d2, 'd2_final.jsonl'))}
    ph = {r['filename']: r for r in jl(a.phrases)}
    out_rows, stat = [], collections.defaultdict(collections.Counter)
    units = {r['filename']: r for r in jl(a.unit)} if a.unit else {}
    for t in jl(a.teacher):
        f = t['filename']
        if f not in fin or f not in ph:
            continue
        cls, name = fin[f]['class_dir'], fin[f]['labels'][0]
        kept = ph[f]['phrases']
        allowed = {p['text'] for p in kept}
        kind = {p['text']: p['kind'] for p in kept}
        bx, sc, pp = kept_boxes(t, allowed, kind, name)
        if t.get('name_idx') is not None:  # plan 9.9: món đích = thực thể tên lớp, chọn như OV-S1P gốc
            bx, sc, pp, tgt = select_name(t, allowed, kind, units.get(f) if cls in IN_CONTAINER else None)
            how = 'tên lớp' if tgt else 'không có'
            stat[cls]['ảnh'] += 1
            stat[cls][f'đích theo {how}'] += 1
            boxes = [{'bbox': [round(float(x), 1) for x in bx[i]], 'score': round(float(sc[i]), 4), 'phrase': pp[i],
                      'kind': 'name' if i in tgt else kind.get(pp[i], ''), 'target': i in tgt} for i in range(len(pp))]
            out_rows.append({'filename': f, 'class_dir': cls, 'label': name, 'width': t['width'],
                             'height': t['height'], 'n_box': len(boxes), 'has_target': bool(tgt), 'boxes': boxes})
            continue
        # món đích: box của cụm dish có tên món (biến thể B dùng đúng tên); không có -> box cụm dish điểm cao nhất
        tgt = [i for i, p in enumerate(pp) if kind.get(p) == 'dish' and mentions(p, name)]
        how = 'tên món'
        if not tgt:
            dish_i = [i for i, p in enumerate(pp) if kind.get(p) == 'dish']
            tgt = [max(dish_i, key=lambda i: sc[i])] if dish_i else []
            how = 'dish điểm cao nhất' if tgt else 'không có'
        stat[cls]['ảnh'] += 1
        stat[cls][f'đích theo {how}'] += 1
        boxes = [{'bbox': [round(float(x), 1) for x in bx[i]], 'score': round(float(sc[i]), 4), 'phrase': pp[i],
                  'kind': kind.get(pp[i], ''), 'target': i in tgt} for i in range(len(pp))]
        out_rows.append({'filename': f, 'class_dir': cls, 'label': name, 'width': t['width'], 'height': t['height'],
                         'n_box': len(boxes), 'has_target': bool(tgt), 'boxes': boxes})
    # lọc ≥ 3 box (bài báo); lớp nào tụt < 120 thì nới ≥ 2 cho riêng lớp đó (plan 9.4 điểm 6, ghi trước)
    min_of: dict[str, int] = {}
    for cls in sorted({r['class_dir'] for r in out_rows}):
        rs = [r for r in out_rows if r['class_dir'] == cls and r['has_target']]
        n3 = sum(r['n_box'] >= MIN_BOX for r in rs)
        min_of[cls] = MIN_BOX if n3 >= GATE else MIN_BOX_RELAX
        stat[cls]['≥3 box'] = n3
        stat[cls]['≥2 box'] = sum(r['n_box'] >= MIN_BOX_RELAX for r in rs)
    final = [r for r in out_rows if r['has_target'] and r['n_box'] >= min_of[r['class_dir']]]
    for r in final:
        stat[r['class_dir']]['giữ'] += 1
    with open(a.out, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in final)
    md5 = hashlib.md5(open(a.out, 'rb').read()).hexdigest()
    L = ['# Pseudo-box D2 (p4h)', '', f'Ngưỡng ghi trước: điểm ≥ {SCORE_THR}, NMS {NMS_IOU}, ≥ {MIN_BOX} box/ảnh '
         f'(nới ≥ {MIN_BOX_RELAX} cho lớp < {GATE} ảnh). MD5 `{os.path.basename(a.out)}`: `{md5}`', '',
         '| Lớp | ảnh | đích theo tên món | đích theo dish điểm cao nhất | đích theo tên lớp (9.9) | không có đích | ≥3 box | ≥2 box | '
         'ngưỡng dùng | **giữ** | cổng |', '|' + '---|' * 11]
    for cls in sorted(stat):
        s_ = stat[cls]
        L.append(f"| {cls} | {s_['ảnh']} | {s_['đích theo tên món']} | {s_['đích theo dish điểm cao nhất']} | "
                 f"{s_['đích theo tên lớp']} | "
                 f"{s_['đích theo không có']} | {s_['≥3 box']} | {s_['≥2 box']} | ≥{min_of.get(cls, MIN_BOX)} | "
                 f"**{s_['giữ']}** | {'ĐẠT' if s_['giữ'] >= GATE else 'THIẾU'} |")
    L.append(f'\nTổng giữ: **{len(final)}** ảnh, {sum(r["n_box"] for r in final)} box '
             f'({sum(sum(b["target"] for b in r["boxes"]) for r in final)} box món đích).')
    L += [''] + eval_pr(a, {r['filename']: r for r in out_rows})
    base = os.path.splitext(os.path.basename(a.out))[0]               # pseudo_D2_v2 -> PSEUDO_D2_v2_REPORT.md
    rep = os.path.join(os.path.dirname(os.path.abspath(a.out)), base.replace('pseudo_', 'PSEUDO_', 1) + '_REPORT.md')
    with open(rep, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def eval_pr(a: argparse.Namespace, pred_of: dict[str, dict]) -> list[str]:
    """P/R box món đích trên ảnh gán tay còn trong D2 cuối (in_final), TRƯỚC lọc ≥3 box; CI bootstrap theo ảnh."""
    gt_p = a.gt or os.path.join(os.path.abspath(a.d2), 'box_annot_100.jsonl')
    if not os.path.exists(gt_p):
        return [f'(chưa có {os.path.basename(gt_p)} -> chưa đo P/R)']
    per_img = []  # (lớp, tp, n_pred, covered, n_gt)
    for g in jl(gt_p):
        if g.get('in_final') is False or g['filename'] not in pred_of:
            continue
        r = pred_of[g['filename']]
        pred = [np.array(b['bbox']) for b in sorted(r['boxes'], key=lambda b: -b['score']) if b['target']]
        gt = [np.array(i['bbox']) for i in g['instances'] if i['label'] == r['class_dir']]
        tp, cov = match_stats(pred, gt)
        per_img.append((r['class_dir'], tp, len(pred), cov, len(gt)))
    if not per_img:
        return ['(không có ảnh gán tay nào trùng D2 cuối)']
    def pr(rows: list[tuple]) -> tuple[float, float]:
        return sum(x[1] for x in rows) / max(sum(x[2] for x in rows), 1), sum(x[3] for x in rows) / max(sum(x[4] for x in rows), 1)
    rng = random.Random(0)
    boot = [pr([per_img[rng.randrange(len(per_img))] for _ in per_img]) for _ in range(1000)]
    ci = lambda k: (np.percentile([b[k] for b in boot], 2.5), np.percentile([b[k] for b in boot], 97.5))  # noqa: E731
    P, R = pr(per_img)
    (pl, ph_), (rl, rh) = ci(0), ci(1)
    L = ['## Precision / recall box món đích (cùng lớp, IoU ≥ 0,5) trên ảnh gán tay', '',
         f'{len(per_img)} ảnh · **P = {P:.3f}** [{pl:.3f}; {ph_:.3f}] · **R = {R:.3f}** [{rl:.3f}; {rh:.3f}] · '
         f'cổng P ≥ 0,6 và R ≥ 0,5: **{"ĐẠT" if P >= 0.6 and R >= 0.5 else "CHƯA ĐẠT"}** · mốc OV-S1P gốc 0,619 / 0,606', '',
         '| Lớp | ảnh | box đích | box GT | P | R |', '|---|---|---|---|---|---|']
    for cls in sorted({x[0] for x in per_img}):
        rs = [x for x in per_img if x[0] == cls]
        p_, r_ = pr(rs)
        L.append(f'| {cls} | {len(rs)} | {sum(x[2] for x in rs)} | {sum(x[4] for x in rs)} | {p_:.2f} | {r_:.2f} |')
    L.append('\nTheo lớp chỉ để tham khảo (8–14 ảnh/lớp); cổng xét trên số tổng.')
    return L


def cmd_match_d1(a: argparse.Namespace) -> None:
    """D1: box teacher của từng cụm khớp box GT (IoU ≥ 0,5) -> region caption (R1). Cụm dish need_gt chỉ nhận khi khớp."""
    ann = {r['filename']: r for r in jl(a.ann)}
    ph = {r['filename']: r for r in jl(a.phrases)}
    n_img = n_match = n_dish_ok = n_dish = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        for t in jl(a.teacher):
            fn = t['filename']
            if fn not in ann or fn not in ph:
                continue
            insts = ann[fn]['detection']['instances']
            gt = np.array([i['bbox'] for i in insts], dtype=np.float64).reshape(-1, 4)   # (M,4)
            allowed = {p['text'] for p in ph[fn]['phrases']}
            kind = {p['text']: p['kind'] for p in ph[fn]['phrases']}
            bx, sc, pp = kept_boxes(t, allowed, kind)
            ov = iou_matrix(bx, gt)                                                       # (K,M)
            matches = []
            for k in range(len(pp)):
                j = int(np.argmax(ov[k])) if gt.size else -1
                if j >= 0 and ov[k, j] >= MATCH_IOU:
                    matches.append({'gt': j, 'category': insts[j]['category'], 'phrase': pp[k], 'kind': kind[pp[k]],
                                    'iou': round(float(ov[k, j]), 3), 'score': round(float(sc[k]), 4)})
            dish_all = {p['text'] for p in ph[fn]['phrases'] if p['kind'] == 'dish'}
            n_dish += len(dish_all)
            n_dish_ok += len({m['phrase'] for m in matches if m['kind'] == 'dish'})
            n_img += 1
            n_match += len(matches)
            f.write(json.dumps({'filename': fn, 'matches': matches}, ensure_ascii=False) + '\n')
    print(f'D1: {n_img} ảnh · {n_match} cặp cụm–box GT · cụm dish khớp box GT {n_dish_ok}/{n_dish} '
          f'({100 * n_dish_ok / max(n_dish, 1):.1f}%) -> {a.out}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('infer')
    i.add_argument('--set', choices=['D1', 'D2'], required=True)
    i.add_argument('--phrases', required=True, help='phrases_<set>.jsonl (TẤT CẢ cụm, trước khi lọc Gemma)')
    i.add_argument('--out', required=True)
    i.add_argument('--config', default=CFG)
    i.add_argument('--ckpt', default='')
    i.add_argument('--keep-score', type=float, default=0.1, help='lưu box ≥ điểm này (ngưỡng chọn 0,3 áp sau)')
    i.add_argument('--limit', type=int, default=0)
    i.add_argument('--unit-prompt', action='store_true', help='prompt = tên lớp + plate + bowl (plan 9.10)')
    i.add_argument('--prepend-name', default='', help='d2_final.jsonl: thêm tên lớp làm thực thể đầu prompt (plan 9.9)')
    sd = sub.add_parser('select-d2')
    sd.add_argument('--teacher', required=True)
    sd.add_argument('--phrases', required=True, help='phrases_final_D2.jsonl (sau Gemma + 9.7)')
    sd.add_argument('--d2', default=os.path.join(ROOT, 'grounding_data/vifood54/crawl_d2'))
    sd.add_argument('--out', required=True)
    sd.add_argument('--unit', default='', help='teacher_D2_unit.jsonl (plan 9.10: khung cả đĩa/tô cho món dọn trong đồ đựng)')
    sd.add_argument('--gt', default='', help='file box gán tay để đo P/R (mặc định <d2>/box_annot_100.jsonl)')
    m = sub.add_parser('match-d1')
    m.add_argument('--teacher', required=True)
    m.add_argument('--phrases', required=True, help='phrases_final_D1.jsonl')
    m.add_argument('--ann', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations_en/train_od.jsonl'))
    m.add_argument('--out', required=True)
    a = ap.parse_args()
    {'infer': cmd_infer, 'select-d2': cmd_select_d2, 'match-d1': cmd_match_d1}[a.cmd](a)


if __name__ == '__main__':
    main()
