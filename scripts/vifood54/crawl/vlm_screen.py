#!/usr/bin/env python3
"""G4.1 bán tự động — bước 4: VLM (Qwen3-VL qua vLLM) sàng lọc ảnh D2 đã qua clean_crawl.py, để người duyệt nhanh.

VLM KHÔNG quyết định cuối: nó chỉ gợi ý keep / check / reject và xếp hạng; người duyệt trên trang review (make_review.py)
rồi apply_review.py chốt. Câu hỏi dạng trắc nghiệm, KHÔNG nói món cần kiểm là món nào (tránh VLM "chiều theo"):
lựa chọn = món đích + các món dễ nhầm (thứ tự xáo theo tên file, cố định) + "món khác" + "không phải đồ ăn", kèm định nghĩa
bằng chữ trong dish_specs.py.

    python scripts/vifood54/crawl/vlm_screen.py --manifest grounding_data/vifood54/crawl_d2/manifest.jsonl \\
        --out grounding_data/vifood54/crawl_d2/screen.jsonl          # cần server vLLM ở :8000

Chạy lại an toàn: ảnh đã có trong --out thì bỏ qua.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'captions'))
from dish_specs import DISHES  # noqa: E402
from gen_caption_imgonly import VLLMClient, append_jsonl, open_image, parse_json, read_jsonl  # noqa: E402

PHOTO = ('real_photo', 'drawing_or_render', 'collage_or_grid', 'screenshot_or_menu', 'other')
PROMPT = """You are screening web photos for a food-detection dataset. Look only at the image.
Which option best names the MAIN food in the image? Choose exactly one letter.
{options}
Definitions:
{defs}
Return ONLY one JSON object, no markdown:
{{"photo": "real_photo|drawing_or_render|collage_or_grid|screenshot_or_menu|other",
 "text_overlay": "none|small|large",
 "answer": "<one letter>",
 "evidence": ["<up to 4 short visible features that support your answer>"],
 "answer_is_main_subject": true,
 "quality": "good|ok|poor"}}
Rules: "large" text_overlay = text or logo covering a noticeable part of the food. "poor" quality = blurry, very dark,
tiny food or heavily cropped. Judge only what is visible; if unsure between options, pick the closest one."""


def build_options(cls: str, key: str) -> tuple[str, str, dict[str, str]]:
    """-> (khối lựa chọn, khối định nghĩa, chữ cái -> 'target' | tên món nhầm | 'other' | 'not_food')."""
    d = DISHES[cls]
    dishes = [(d.name, d.look, 'target')] + [(n, look, n) for n, look in d.confusables]
    random.Random(int(hashlib.md5(key.encode()).hexdigest()[:8], 16)).shuffle(dishes)  # xáo cố định theo ảnh
    letters = 'ABCDEFGH'
    opts, defs, lab = [], [], {}
    for i, (name, look, tag) in enumerate(dishes):
        opts.append(f'{letters[i]}. {name}')
        defs.append(f'- {name}: {look}')
        lab[letters[i]] = tag
    k = len(dishes)
    opts += [f'{letters[k]}. another food not listed above', f'{letters[k + 1]}. no food / not a food photo']
    lab[letters[k]], lab[letters[k + 1]] = 'other', 'not_food'
    return '\n'.join(opts), '\n'.join(defs), lab


def verdict(d: dict[str, Any], choice: str) -> tuple[str, list[str]]:
    """Gợi ý cho người duyệt: keep / check / reject + lý do (ngưỡng cố định, ghi trước)."""
    why: list[str] = []
    if d.get('photo') != 'real_photo':
        why.append(f"ảnh: {d.get('photo')}")
    if d.get('text_overlay') == 'large':
        why.append('chữ/logo che món')
    if choice != 'target':
        why.append(f'VLM chọn: {choice}')
    if d.get('quality') == 'poor':
        why.append('chất lượng kém')
    if why:
        return 'reject', why
    if d.get('answer_is_main_subject') is False:
        return 'check', ['món đích không phải chủ thể chính']
    if d.get('text_overlay') == 'small' or d.get('quality') == 'ok':
        return 'check', ['có chữ nhỏ' if d.get('text_overlay') == 'small' else 'chất lượng trung bình']
    return 'keep', []


def screen_one(vlm: VLLMClient, row: dict, max_side: int) -> dict[str, Any]:
    cls = row['class_dir']
    opts, defs, lab = build_options(cls, row['filename'])
    img = open_image(ROOT, row['filename'], max_side)
    d = None
    for t in range(2):
        d = parse_json(vlm.ask(img, PROMPT.format(options=opts, defs=defs), 300, 0.0 if t == 0 else 0.5))
        if d and str(d.get('answer', '')).strip()[:1].upper() in lab:
            break
    if not d:
        return {'filename': row['filename'], 'class_dir': cls, 'verdict': 'check', 'why': ['VLM trả JSON hỏng'],
                'choice': '', 'raw': None}
    choice = lab.get(str(d.get('answer', '')).strip()[:1].upper(), 'invalid')
    v, why = verdict(d, choice)
    return {'filename': row['filename'], 'class_dir': cls, 'verdict': v, 'why': why, 'choice': choice,
            'photo': d.get('photo'), 'text_overlay': d.get('text_overlay'), 'quality': d.get('quality'),
            'main': d.get('answer_is_main_subject'), 'evidence': [str(x)[:80] for x in (d.get('evidence') or [])][:4]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--max-side', type=int, default=896)
    a = ap.parse_args()
    rows = read_jsonl(a.manifest)
    done = {r['filename'] for r in read_jsonl(a.out)} if os.path.exists(a.out) else set()
    rows = [r for r in rows if r['filename'] not in done]
    vlm = VLLMClient(a.url)
    print(f'{vlm.model}: {len(rows)} ảnh cần sàng lọc (đã có {len(done)}) -> {a.out}', flush=True)
    t0, n_err = time.time(), 0
    cnt: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {ex.submit(screen_one, vlm, r, a.max_side): r['filename'] for r in rows}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
                cnt[res['verdict']] = cnt.get(res['verdict'], 0) + 1
                append_jsonl(a.out, res)
            except (OSError, RuntimeError, ValueError) as e:
                n_err += 1
                print(f'!! {futs[f]}: {type(e).__name__}: {str(e)[:120]}', flush=True)
            if k % 100 == 0 or k == len(rows):
                el = time.time() - t0
                print(f'{k}/{len(rows)} · {el / k:.2f}s/ảnh · còn ~{el / k * (len(rows) - k) / 60:.0f} phút · {cnt} · '
                      f'lỗi {n_err}', flush=True)


if __name__ == '__main__':
    main()
