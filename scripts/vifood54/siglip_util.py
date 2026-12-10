#!/usr/bin/env python3
"""
scripts/vifood54/siglip_util.py — SigLIP zero-shot dùng chung cho chấm lại tên (ov_siglip_rescore.py) và chọn
pseudo-box (weak/make_pseudo_boxes.py --siglip).

Văn bản mỗi lớp (cột = id lớp trong annotations_en/label_map.json):
  name      "a photo of {tên EN}, a Vietnamese dish"
  name_def  "a photo of {tên EN}, a Vietnamese dish: {visual.definition trong taxonomy.json}"
Crop đệm 10% mỗi cạnh. Xác suất = softmax(logit_scale * cos) trên 54 lớp.
"""
from __future__ import annotations

import ast
import json
import os
from typing import Iterable, Sequence

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
EN = os.path.join(ROOT, 'grounding_data/vifood54/annotations_en')
MODEL = os.path.join(ROOT, 'huggingface/siglip-so400m-patch14-384')
PAD = 0.1


def class_texts(mode: str = 'name_def') -> list[str]:
    lm = {int(k): v for k, v in json.load(open(os.path.join(EN, 'label_map.json'), encoding='utf-8')).items()}
    tax = {int(c['id']): c for c in json.load(open(os.path.join(EN, 'taxonomy.json'), encoding='utf-8'))['classes']}
    out = []
    for i in range(len(lm)):
        v = tax.get(i, {}).get('visual') or {}
        if isinstance(v, str):
            try:
                v = ast.literal_eval(v)
            except Exception:
                v = {}
        d = (v or {}).get('definition', '') if mode == 'name_def' else ''
        out.append(f'a photo of {lm[i]}, a Vietnamese dish' + (f': {d}' if d else ''))
    return out


def crop(im, b: Sequence[float], pad: float = PAD):
    W, H = im.size
    w, h = b[2] - b[0], b[3] - b[1]
    c = im.crop((max(0, b[0] - pad * w), max(0, b[1] - pad * h), min(W, b[2] + pad * w), min(H, b[3] + pad * h)))
    if min(c.size) < 8:  # box suy biến (rộng/cao 1-3 px): processor đoán nhầm trục kênh -> phóng lên tối thiểu 8 px
        c = c.resize((max(8, c.size[0]), max(8, c.size[1])))
    return c


class Siglip:
    def __init__(self, text_mode: str = 'name_def', device: str = 'cuda'):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch, self.dev = torch, device
        self.model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(MODEL)
        with torch.no_grad():
            t = self.proc(text=class_texts(text_mode), padding='max_length', return_tensors='pt', truncation=True).to(device)
            self.tf = torch.nn.functional.normalize(self.model.get_text_features(**t).float(), dim=-1)
            self.scale = self.model.logit_scale.exp().float()

    def _encode(self, crops: list) -> np.ndarray:
        torch = self.torch
        pi = self.proc(images=crops, return_tensors='pt').to(self.dev)
        with torch.no_grad():
            f = self.model.get_image_features(pixel_values=pi['pixel_values'].half()).float()
            f = torch.nn.functional.normalize(f, dim=-1)
            return torch.softmax(self.scale * f @ self.tf.T, -1).cpu().numpy()

    def probs(self, items: Iterable[tuple[str, Sequence[float]]], bs: int = 128) -> np.ndarray:
        """items = [(đường dẫn ảnh tuyệt đối, box xyxy)] -> (N, 54). Ảnh liên tiếp trùng nhau chỉ mở một lần."""
        from PIL import Image
        out, batch, cur, im = [], [], None, None
        for path, b in items:
            if path != cur:
                cur, im = path, Image.open(path).convert('RGB')
            batch.append(crop(im, b))
            if len(batch) == bs:
                out.append(self._encode(batch)); batch = []
        if batch:
            out.append(self._encode(batch))
        return np.concatenate(out) if out else np.zeros((0, self.tf.shape[0]), dtype=np.float32)

    def probs_image(self, im, boxes: Sequence[Sequence[float]], bs: int = 64) -> np.ndarray:
        """Ảnh PIL đã mở (demo) + list box xyxy -> (N, 54)."""
        crops = [crop(im, b) for b in boxes]
        out = [self._encode(crops[i:i + bs]) for i in range(0, len(crops), bs)]
        return np.concatenate(out) if out else np.zeros((0, self.tf.shape[0]), dtype=np.float32)
