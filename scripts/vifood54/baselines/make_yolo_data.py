#!/usr/bin/env python3
"""
scripts/vifood54/baselines/make_yolo_data.py
============================================
Mốc detector tập đóng (YOLO / RT-DETR của ultralytics) trên ĐÚNG split ViFood-54 (train 3138 / val 404 / test 414).
Mục đích: biết mAP ~0.39 của Grounding DINO là trần do dữ liệu hay do pipeline.

    python scripts/vifood54/baselines/make_yolo_data.py              # -> yolo_vifood54/ (ảnh symlink + nhãn + data.yaml)
    python scripts/vifood54/baselines/make_yolo_data.py --copy       # chép ảnh thay symlink (Colab / Windows)

Sau đó (GPU, xem RUNBOOK):
    yolo detect train data=yolo_vifood54/data.yaml model=yolo11m.pt imgsz=640 epochs=100 batch=16 project=yolo_runs name=y11m
    python scripts/vifood54/baselines/yolo_predict_pkl.py --weights yolo_runs/y11m/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
EN = os.path.join(ROOT, 'grounding_data/vifood54/annotations_en')
sys.path.insert(0, os.path.join(HERE, '..', 'weak'))
from build_weak_set import load_full_train  # noqa: E402


def yolo_line(label: int, box: list[float], w: int, h: int) -> str:
    """xyxy pixel -> 'cls cx cy bw bh' chuẩn hóa [0,1], cắt trong ảnh."""
    x1, y1, x2, y2 = (min(max(box[0], 0.0), w), min(max(box[1], 0.0), h), min(max(box[2], 0.0), w), min(max(box[3], 0.0), h))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        raise ValueError(f'box rỗng {box} trong ảnh {w}x{h}')
    return f'{label} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}'


def coco_to_rows(path: str) -> list[dict[str, Any]]:
    d = json.load(open(path, encoding='utf-8'))
    by_img: dict[int, list] = {im['id']: [] for im in d['images']}
    for a in d['annotations']:
        x, y, bw, bh = a['bbox']
        by_img[a['image_id']].append({'bbox': [x, y, x + bw, y + bh], 'label': a['category_id']})
    return [{'filename': im['file_name'], 'width': im['width'], 'height': im['height'],
             'detection': {'instances': by_img[im['id']]}} for im in d['images']]


def place(src: str, dst: str, copy: bool) -> None:
    if os.path.lexists(dst):
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.symlink(src, dst)
        except OSError:  # Windows không quyền symlink
            shutil.copy2(src, dst)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=os.path.join(ROOT, 'yolo_vifood54'))
    p.add_argument('--full-train', default=None)
    p.add_argument('--copy', action='store_true')
    args = p.parse_args()

    label_map = {int(k): v for k, v in json.load(open(os.path.join(EN, 'label_map.json'), encoding='utf-8')).items()}
    assert sorted(label_map) == list(range(len(label_map))), 'id lớp phải liên tục 0..53 (YOLO dùng chỉ số)'
    splits = {'train': load_full_train(args.full_train),
              'val': coco_to_rows(os.path.join(EN, 'instances_val.json')),
              'test': coco_to_rows(os.path.join(EN, 'instances_test.json'))}
    missing = 0
    for split, rows in splits.items():
        idir, ldir = os.path.join(args.out, 'images', split), os.path.join(args.out, 'labels', split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        names = [os.path.basename(r['filename']) for r in rows]
        assert len(set(names)) == len(names), f'{split}: trùng tên file ảnh'
        n_box = 0
        for r, name in zip(rows, names):
            src = os.path.join(ROOT, r['filename'])
            if not os.path.exists(src):
                missing += 1
                continue
            place(src, os.path.join(idir, name), args.copy)
            lines = [yolo_line(i['label'], i['bbox'], r['width'], r['height']) for i in r['detection']['instances']]
            n_box += len(lines)
            with open(os.path.join(ldir, os.path.splitext(name)[0] + '.txt'), 'w') as f:
                f.write('\n'.join(lines) + ('\n' if lines else ''))
        print(f'{split}: {len(rows)} ảnh, {n_box} box')
    with open(os.path.join(args.out, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(f'path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n')
        f.write(f'nc: {len(label_map)}\nnames:\n' + ''.join(f'  {i}: {json.dumps(label_map[i])}\n' for i in sorted(label_map)))
    if missing:
        sys.exit(f'!! thiếu {missing} ảnh trên đĩa (giải nén vifood54_dataset.zip vào gốc repo)')
    print(f'-> {args.out}/data.yaml')


if __name__ == '__main__':
    main()
