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
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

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
                                'phrases': phrases, 'boxes': boxes}, ensure_ascii=False) + '\n')
            if k % 200 == 0 or k == len(rows):
                f.flush()
                el = time.time() - t0
                print(f'{k}/{len(rows)} · {el / k:.2f}s/ảnh · còn ~{el / k * (len(rows) - k) / 60:.0f} phút', flush=True)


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
    a = ap.parse_args()
    {'infer': cmd_infer}[a.cmd](a)


if __name__ == '__main__':
    main()
