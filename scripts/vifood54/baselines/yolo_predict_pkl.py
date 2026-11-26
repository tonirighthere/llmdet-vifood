#!/usr/bin/env python3
"""
scripts/vifood54/baselines/yolo_predict_pkl.py
==============================================
Chạy model ultralytics (YOLO / RT-DETR) trên test ViFood-54 và ghi preds.pkl CÙNG định dạng với mmdet_test.py
-> dùng chung analyze_eval.py (mAP, AP theo tần suất lớp, bootstrap ghép cặp với B3b-EN).

    python scripts/vifood54/baselines/yolo_predict_pkl.py --weights yolo_runs/y11m/weights/best.pt \
        --out llmdet_vietnamese_food/work_dirs/vifood54_en_test_yolo/preds.pkl
    python scripts/vifood54/analyze_eval.py --gt grounding_data/vifood54/annotations_en/instances_test.json \
        --pred B3b_EN=llmdet_vietnamese_food/work_dirs/vifood54_en_test_b3b/preds.pkl \
        --pred YOLO11m=llmdet_vietnamese_food/work_dirs/vifood54_en_test_yolo/preds.pkl \
        --baseline B3b_EN --bootstrap 300 --out grounding_data/vifood54/EVAL_YOLO.md
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--gt', default=os.path.join(ROOT, 'grounding_data/vifood54/annotations_en/instances_test.json'))
    p.add_argument('--out', default=os.path.join(ROOT, 'llmdet_vietnamese_food/work_dirs/vifood54_en_test_yolo/preds.pkl'))
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.001, help='thấp để không cắt đường PR (như mmdet)')
    p.add_argument('--iou', type=float, default=0.6)
    p.add_argument('--max-det', type=int, default=300)
    p.add_argument('--device', default=None)
    args = p.parse_args()

    from ultralytics import YOLO  # pip install ultralytics
    model = YOLO(args.weights)
    gt = json.load(open(args.gt, encoding='utf-8'))
    out = []
    for im in gt['images']:
        r = model.predict(os.path.join(ROOT, im['file_name']), imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                          max_det=args.max_det, device=args.device, verbose=False)[0]
        b = r.boxes
        out.append({'img_id': im['id'], 'pred_instances': {
            'bboxes': b.xyxy.cpu().numpy().astype(np.float32),     # (N,4) xyxy, toạ độ ảnh gốc
            'scores': b.conf.cpu().numpy().astype(np.float32),     # (N,)
            'labels': b.cls.cpu().numpy().astype(np.int64)}})      # (N,) = id lớp 0..53 (data.yaml giữ đúng thứ tự)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(out, f)
    print(f'-> {args.out} ({len(out)} ảnh)')


if __name__ == '__main__':
    main()
