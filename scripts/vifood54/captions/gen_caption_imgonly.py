"""Sinh caption mức ảnh kiểu GroundingCap (LLMDet, Hình 2) cho ViFood bằng VLM chạy qua vLLM.

Khác caption_v2.py: KHÔNG dùng box GT. Mỗi ảnh -> một JSON {dishes[], scene{}, caption} (~100-120 từ).
  Biến thể A: chỉ ảnh (đúng bài báo).
  Biến thể B: ảnh + nhãn mức ảnh ("ảnh có: ...") — hợp lệ trong giám sát yếu.

Lệnh:
  sample  -> chọn N ảnh pilot phủ đều các lớp (cố định seed), ghi danh sách filename
  run     -> sinh caption (song song, ghi từng dòng, chạy lại thì bỏ qua ảnh đã xong)
  report  -> thống kê cổng pilot + file CSV để soát tay

Ví dụ (máy chủ vLLM đã chạy ở :8000):
  P=scripts/vifood54/captions/gen_caption_imgonly.py
  python $P sample --n 100 --out $OUT/pilot_files.txt
  python $P run --variant A --files $OUT/pilot_files.txt --out $OUT/pilot_A.jsonl --workers 32
  python $P run --variant B --files $OUT/pilot_files.txt --out $OUT/pilot_B.jsonl --workers 32
  python $P report --inputs $OUT/pilot_A.jsonl $OUT/pilot_B.jsonl --md $OUT/PILOT_REPORT.md
"""
from __future__ import annotations

import argparse
import base64
import collections
import csv
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
ANN = os.path.join(ROOT, 'grounding_data/vifood54/annotations_en/train_od.jsonl')
OV_CLASSES = os.path.join(ROOT, 'grounding_data/vifood54/annotations_ov_en/ov_classes.json')
GENERIC = {'other dish', 'dessert'}  # tên lớp quá chung: không đưa vào gợi ý B, không tính "gọi sai tên"
_LOCK = threading.Lock()

PROMPT = """You are annotating a food photo to train an object detector. Describe ONLY what is visible.
Return ONLY one JSON object, no markdown, with this schema:
{"dishes": [{"phrase": "<2-6 word noun phrase naming one visible dish or food item, e.g. 'a bowl of beef noodle soup'>",
             "container": "<plate/bowl/basket/leaf/... or none>",
             "colors": ["<main colors>"],
             "components": ["<visible ingredients or toppings>"],
             "shape_arrangement": "<shape and how it is arranged>",
             "position": "<left/right/top/bottom/center/...>"}],
 "scene": {"surface": "<table/tray/...>", "utensils": ["<chopsticks/spoon/...>"], "background": "<short>"},
 "caption": "<one paragraph of 100-120 words describing every visible dish (container, colors, components, position) and the scene>"}
Rules:
- One entry per distinct dish or food item (at most 10). Repeated identical items = one entry, mention the count in the caption.
- No guesses about taste, smell, origin, cooking method, hidden ingredients or occasion.
- Never use words such as possibly, likely, probably, perhaps, suggests, indicating, appears to, seems, might, may be.
- Use plain English names. If you do not know a dish's name, describe it by its appearance instead of guessing a name."""

HINT_B = """
The image is known to contain these dishes: {names}.
Use exactly these names in "phrase" for the matching dishes. Other visible food items may be described by appearance."""

# Hậu xử lý theo bài báo: bỏ câu có từ suy đoán / cảm nhận (không kiểm chứng được bằng mắt)
SPEC = re.compile(r"\b(indicat\w*|suggest\w*|possibl\w*|likely|probabl\w*|perhaps|maybe|may be|might|could be|"
                  r"appears? to|seems?|presumabl\w*|typical\w*|traditional\w*|commonly|often served|"
                  r"delicious|tasty|flavou?r\w*|aroma\w*|fragran\w*|appetizing|mouth-?watering|inviting|evok\w*)\b", re.I)
SENT = re.compile(r'(?<=[.!?])\s+')
BAD_PHRASE = re.compile(r'^(the |a |an )?(image|photo|picture|background|table|food|dish|meal|scene)s?$', re.I)


# ───────────────────────────── tiện ích ─────────────────────────────

def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def append_jsonl(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _LOCK, open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def gt_names(row: dict) -> list[str]:
    """Tên lớp mức ảnh: từ box GT (D1) hoặc trường `labels` (ảnh crawl D2)."""
    names = row.get('labels') or [i['category'] for i in row.get('detection', {}).get('instances', [])]
    return list(dict.fromkeys(names))  # giữ thứ tự, bỏ trùng


def parse_json(text: str) -> Optional[dict]:
    text = re.sub(r'^```(json)?|```$', '', text.strip(), flags=re.M)
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def clean_caption(caption: str) -> tuple[str, list[str]]:
    keep, dropped = [], []
    for s in SENT.split(caption.strip()):
        (dropped if SPEC.search(s) else keep).append(s)
    return ' '.join(keep).strip(), dropped


def good_phrase(p: Any) -> bool:
    return isinstance(p, str) and 1 <= len(p.split()) <= 8 and not BAD_PHRASE.match(p.strip())


def open_image(root: str, filename: str, max_side: int):
    from PIL import Image, ImageOps
    path = filename if os.path.isabs(filename) else os.path.join(root, filename)
    img = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


class VLLMClient:
    """API /v1/chat/completions của `vllm serve`; an toàn đa luồng (vLLM tự gom lô)."""

    def __init__(self, url: str, model: Optional[str] = None, timeout: int = 600, retries: int = 3):
        self.base = url.rstrip('/')
        if not self.base.endswith('/v1'):
            self.base += '/v1'
        self.timeout, self.retries = timeout, retries
        if model is None:
            with urllib.request.urlopen(self.base + '/models', timeout=30) as r:
                model = json.load(r)['data'][0]['id']
        self.model = model

    def ask(self, img, text: str, max_tokens: int, temperature: float) -> str:
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=90)
        url = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
        body = json.dumps({
            'model': self.model, 'temperature': temperature, 'max_tokens': max_tokens,
            'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                                      {'type': 'text', 'text': text}]}],
        }).encode()
        last: Optional[Exception] = None
        for k in range(self.retries):
            try:
                rq = urllib.request.Request(self.base + '/chat/completions', data=body,
                                            headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(rq, timeout=self.timeout) as r:
                    return (json.load(r)['choices'][0]['message']['content'] or '').strip()
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last = e
                time.sleep(3 * (k + 1))
        raise RuntimeError(f'vLLM {self.base}: {last}')


# ───────────────────────────── sample ─────────────────────────────

def cmd_sample(a: argparse.Namespace) -> None:
    """Chọn N ảnh sao cho mỗi lớp có mặt ~N/54 lần (tham lam theo lớp hiếm trước)."""
    rows = [r for r in read_jsonl(a.ann) if gt_names(r)]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    by_cls: dict[str, list[str]] = collections.defaultdict(list)
    for r in rows:
        for n in gt_names(r):
            by_cls[n].append(r['filename'])
    picked: list[str] = []
    seen: set[str] = set()
    order = sorted(by_cls, key=lambda c: len(by_cls[c]))  # lớp hiếm trước
    while len(picked) < a.n:
        added = False
        for c in order:
            f = next((x for x in by_cls[c] if x not in seen), None)
            if f and len(picked) < a.n:
                picked.append(f)
                seen.add(f)
                added = True
        if not added:
            break
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fo:
        fo.write('\n'.join(picked) + '\n')
    cov = collections.Counter(n for r in rows if r['filename'] in seen for n in gt_names(r))
    print(f'{len(picked)} ảnh -> {a.out}; phủ {len(cov)}/{len(by_cls)} lớp; ít nhất {min(cov.values())} ảnh/lớp')


# ───────────────────────────── run ─────────────────────────────

def caption_one(vlm: VLLMClient, a: argparse.Namespace, row: dict) -> dict:
    names = [n for n in gt_names(row) if n not in GENERIC]
    prompt = PROMPT + (HINT_B.format(names=', '.join(names)) if a.variant == 'B' and names else '')
    img = open_image(a.root, row['filename'], a.max_side)
    best: Optional[dict] = None
    for t in range(1 + a.regen):  # lần đầu temperature 0; sinh lại khi hỏng / quá ngắn (bài báo: < 100 token)
        raw = vlm.ask(img, prompt, a.max_tokens, 0.0 if t == 0 else a.regen_temp)
        d = parse_json(raw)
        cap, dropped = clean_caption(str(d.get('caption', ''))) if d else ('', [])
        n_words = len(cap.split())
        cand = {'filename': row['filename'], 'variant': a.variant, 'model': vlm.model, 'try': t,
                'ok': d is not None and n_words >= a.min_words, 'n_words': n_words, 'caption': cap,
                'dropped': dropped, 'dishes': (d or {}).get('dishes', []), 'scene': (d or {}).get('scene', {}),
                'gt': gt_names(row), 'raw': None if d else raw[:2000]}
        if best is None or (cand['ok'], cand['n_words']) > (best['ok'], best['n_words']):
            best = cand
        if cand['ok']:
            break
    assert best is not None
    return best


def cmd_run(a: argparse.Namespace) -> None:
    rows = read_jsonl(a.ann)
    if a.files:
        want = [x.strip() for x in open(a.files, encoding='utf-8') if x.strip()]
        idx = {r['filename']: r for r in rows}
        miss = [f for f in want if f not in idx]
        if miss:
            raise SystemExit(f'{len(miss)} file trong --files không có trong {a.ann}, vd. {miss[0]}')
        rows = [idx[f] for f in want]
    if a.exclude_novel:  # giao thức OV sạch: bỏ hẳn ảnh có món novel
        novel = set(json.load(open(OV_CLASSES, encoding='utf-8'))['novel'])
        rows = [r for r in rows if not novel & set(gt_names(r))]
    done = {r['filename'] for r in read_jsonl(a.out)} if os.path.exists(a.out) else set()
    rows = [r for r in rows if r['filename'] not in done][: a.limit or None]
    vlm = VLLMClient(a.url, a.model)
    print(f'{vlm.model} · biến thể {a.variant} · {len(rows)} ảnh cần chạy (đã xong {len(done)}) -> {a.out}', flush=True)
    t0, n_err, n_bad = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {ex.submit(caption_one, vlm, a, r): r['filename'] for r in rows}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
                n_bad += not res['ok']
                append_jsonl(a.out, res)
            except (OSError, RuntimeError, ValueError) as e:  # ảnh lỗi: in ra, lần chạy sau tự làm lại
                n_err += 1
                print(f'!! {futs[f]}: {type(e).__name__}: {str(e)[:160]}', flush=True)
            if k % 25 == 0 or k == len(rows):
                el = time.time() - t0
                print(f'{k}/{len(rows)} · {el / k:.2f}s/ảnh · còn ~{el / k * (len(rows) - k) / 60:.0f} phút · '
                      f'không đạt {n_bad} · lỗi {n_err}', flush=True)


# ───────────────────────────── report ─────────────────────────────

def mentions(text: str, name: str) -> bool:
    return re.search(r'\b' + re.escape(name.lower()) + r's?\b', text.lower()) is not None


def cmd_report(a: argparse.Namespace) -> None:
    ov = json.load(open(OV_CLASSES, encoding='utf-8'))
    all_names = [n for n in ov['base'] + ov['novel'] if n not in GENERIC]
    novel = set(ov['novel'])
    lines = ['# Pilot caption mức ảnh (GroundingCap-style)', '',
             '| Biến thể | Ảnh | JSON hỏng | Đạt (≥ min từ) | Từ TB | Câu bị bỏ/ảnh | `dishes` dùng được | '
             'Gọi đúng tên GT | Gọi đúng tên novel | Gọi sai tên |', '|' + '---|' * 10]
    review: list[dict] = []
    for path in a.inputs:
        rows = read_jsonl(path)
        if not rows:
            continue
        v = rows[0]['variant']
        n = len(rows)
        bad_json = sum(r['raw'] is not None for r in rows)
        ok = sum(r['ok'] for r in rows)
        dishes = [d for r in rows for d in r['dishes'] if isinstance(d, dict)]
        good = sum(good_phrase(d.get('phrase')) for d in dishes)
        hit = tot = hit_nv = tot_nv = wrong = 0
        for r in rows:
            text = r['caption'] + ' ' + ' '.join(str(d.get('phrase', '')) for d in r['dishes'] if isinstance(d, dict))
            gt = [x for x in r['gt'] if x not in GENERIC]
            for g in gt:
                m = mentions(text, g)
                hit, tot = hit + m, tot + 1
                if g in novel:
                    hit_nv, tot_nv = hit_nv + m, tot_nv + 1
            wrong += any(mentions(text, x) and x not in gt for x in all_names)  # tên lớp ViFood khác có trong caption
            review.append({'variant': v, 'filename': r['filename'], 'gt': '; '.join(r['gt']),
                           'phrases': '; '.join(str(d.get('phrase', '')) for d in r['dishes'] if isinstance(d, dict)),
                           'caption': r['caption'], 'dropped': ' | '.join(r['dropped']),
                           'ok_tay': '', 'ghi_chu': ''})
        pct = lambda x, y: f'{100 * x / max(y, 1):.0f}%'  # noqa: E731
        lines.append(f'| {v} | {n} | {pct(bad_json, n)} | {pct(ok, n)} | {sum(r["n_words"] for r in rows) / n:.0f} | '
                     f'{sum(len(r["dropped"]) for r in rows) / n:.2f} | {pct(good, len(dishes))} | {pct(hit, tot)} | '
                     f'{pct(hit_nv, tot_nv)} ({tot_nv}) | {pct(wrong, n)} |')
    lines += ['', 'Ghi chú: "Gọi sai tên" = caption nhắc tên một lớp ViFood KHÔNG có trong ảnh (đối chiếu tự động, '
              'cần soát tay). Cổng (PLAN_LLM_GROUNDINGCAP.md §3): gọi sai ≤ 5% (B); ≥ 90% `dishes` dùng được; '
              'tỉ lệ chi tiết bị Gemma bác ≤ 10% (bước kiểm chứng riêng).',
              f'File soát tay: `{os.path.basename(a.csv)}` (điền cột ok_tay = 1/0).']
    with open(a.md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(a.csv, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(review[0]))
        w.writeheader()
        w.writerows(review)
    print('\n'.join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--ann', default=ANN)
    s.add_argument('--n', type=int, default=100)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--out', required=True)
    r = sub.add_parser('run')
    r.add_argument('--ann', default=ANN, help='jsonl có filename + detection.instances hoặc labels')
    r.add_argument('--root', default=ROOT, help='gốc của đường dẫn ảnh tương đối')
    r.add_argument('--files', help='chỉ chạy các ảnh trong danh sách này (pilot)')
    r.add_argument('--variant', choices=['A', 'B'], required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--url', default='http://localhost:8000')
    r.add_argument('--model')
    r.add_argument('--workers', type=int, default=32)
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--max-side', type=int, default=1280)
    r.add_argument('--max-tokens', type=int, default=900)
    r.add_argument('--min-words', type=int, default=75, help='~100 token; ngắn hơn thì sinh lại')
    r.add_argument('--regen', type=int, default=2)
    r.add_argument('--regen-temp', type=float, default=0.7)
    r.add_argument('--exclude-novel', action='store_true', help='bỏ 588 ảnh có món novel (giao thức E2)')
    p = sub.add_parser('report')
    p.add_argument('--inputs', nargs='+', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--csv', default='')
    a = ap.parse_args()
    if a.cmd == 'report' and not a.csv:
        a.csv = os.path.splitext(a.md)[0] + '_review.csv'
    {'sample': cmd_sample, 'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
