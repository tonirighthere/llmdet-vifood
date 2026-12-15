#!/usr/bin/env python3
"""G4 p4i — ghép D1' + D2 thành dữ liệu train DÙNG CHUNG cho E2a (không LLM) và E2b (có LLM). Quy tắc: plan mục 9.11.

D1' = ảnh train ViFood-54 (annotations_en/train_od.jsonl) KHÔNG có box novel nào (bỏ 588 ảnh) -> dòng OD (box người vẽ,
      46 lớp base; prompt tên lớp + negative từ label map 54 tên), RFS + class dropout tính lại trên D1'.
D2  = pseudo_D2_v3.jsonl (p4h, đã khóa) -> dòng VG: grounding text = "<tên món> . <cụm 1> . ..." (R3: mọi cụm có box),
      negative chỉ lấy trong `neg_pool` = 7 tên novel khác + lớp dễ nhầm của món đích (ảnh web không có nhãn base).
Cả hai: `conversations` = caption chỉ từ ảnh đã qua Gemma (phrases_final_*.jsonl, trường caption) cho loss LLM ảnh;
      caption vùng: D1 (R1) cụm khớp box GT -> mô tả box trong describe.jsonl -> tên lớp; D2 (R2) "<tên>: <cụm dish>".

    python scripts/vifood54/build_groundingcap.py \\
        --phrases-dir $VDRIVE/phrases_v1 --pseudo $VDRIVE/pseudo_v1/pseudo_D2_v3.jsonl \\
        --d1-match $VDRIVE/pseudo_v1/d1_phrase_gt.jsonl --out grounding_data/vifood54/annotations_e2
Ra: train_od.jsonl, train_od_rfs.jsonl, train_vg_d2.jsonl, label_map.json, class_drop.json, BUILD_E2_REPORT.md
(kèm MD5 — R5: E2a và E2b dùng đúng các file này). Dừng (exit 1) nếu kiểm rò rỉ khác 0.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from build_vifood54 import class_drop_probs, repeat_factors  # noqa: E402

G = os.path.join(ROOT, 'grounding_data/vifood54')
HUMAN_PROMPT = '<image>\nDescribe the image in detail.'
SENT = re.compile(r'(?<=[.!?])\s+')
# tên món novel + biến thể hay gặp trong caption VLM (kiểm rò rỉ tên novel vào D1'); ghi trước, không dò
NOVEL_PATTERNS = {
    'pyramid rice dumpling': [r'pyramid rice dumpling', r'banh gio', r'bánh giò'],
    'pia pastry': [r'pia pastr', r'banh pia', r'bánh pía', r'bánh bía'],
    'cao lau noodles': [r'cao lau', r'cao lầu'],
    'broken rice': [r'broken rice', r'com tam', r'cơm tấm'],
    'fermented pork': [r'fermented pork', r'nem chua'],
    'crab soup': [r'crab soup', r'sup cua', r'súp cua'],
    'sea snails': [r'sea snail', r'\bsnails?\b', r'\boc\b(?= )', r'\bốc\b'],
    'fried dough sticks': [r'fried dough stick', r'\bquay\b', r'quẩy', r'youtiao'],
}
NOVEL_RE = re.compile('|'.join(p for ps in NOVEL_PATTERNS.values() for p in ps), re.IGNORECASE)


def jl(path: str) -> list[dict]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jl(path: str, rows: list[dict]) -> str:
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def strip_novel_sentences(text: str) -> tuple[str, int]:
    """Bỏ câu có tên món novel (chỉ dùng cho D1'). Trả về (text mới, số câu bị bỏ)."""
    sents = [s for s in SENT.split((text or '').strip()) if s]
    keep = [s for s in sents if not NOVEL_RE.search(s)]
    return ' '.join(keep).strip(), len(sents) - len(keep)


def conv(caption: str) -> list[dict]:
    return [{'from': 'human', 'value': HUMAN_PROMPT}, {'from': 'gpt', 'value': caption}]


def describe_text(d: dict, name: str) -> Optional[str]:
    """R1 bậc 2: mô tả box (captions_v2/.../describe.jsonl) -> 'plate of <tên>, <màu 1>, <màu 2>'."""
    cont = (d.get('container') or '').strip()
    cols = [c.strip() for c in (d.get('colors') or []) if c and c.strip()][:2]
    if not cont and not cols:
        return None
    head = f'{cont} of {name}' if cont else name
    return ', '.join([head] + cols)


def build_d1(a: argparse.Namespace, names: list[str], novel_ids: set[int], stat: collections.Counter
             ) -> list[dict]:
    rows = jl(os.path.join(G, 'annotations_en/train_od.jsonl'))
    ph = {r['filename']: r for r in jl(os.path.join(a.phrases_dir, 'phrases_final_D1.jsonl'))}
    match = {r['filename']: r['matches'] for r in jl(a.d1_match)} if a.d1_match else {}
    desc = {r['filename']: r['dishes'] for r in jl(a.describe)} if os.path.exists(a.describe) else {}
    out = []
    for r in rows:
        insts = r['detection']['instances']
        if any(i['label'] in novel_ids for i in insts):
            stat['D1 bỏ: có món novel'] += 1
            continue
        fn = r['filename']
        p = ph.get(fn)
        cap, n_drop = strip_novel_sentences(p['caption'] if p else '')
        stat['D1 câu caption có tên novel (bỏ)'] += n_drop
        if not cap:  # pipeline luôn cần hội thoại ảnh -> câu tối thiểu từ tên lớp có box (ghi số lượng)
            cap = 'The image shows ' + ', '.join(dict.fromkeys(names[i['label']] for i in insts)) + '.'
            stat['D1 không có caption -> câu tên lớp'] += 1
        # R1: caption vùng theo từng box GT -> gom theo id lớp (dữ liệu OD khóa caption vùng theo lớp)
        best: dict[int, dict] = {}
        for m in match.get(fn, []):
            if m['gt'] not in best or (m['iou'], m['score']) > (best[m['gt']]['iou'], best[m['gt']]['score']):
                best[m['gt']] = m
        rc: dict[str, list[str]] = collections.defaultdict(list)
        for j, inst in enumerate(insts):
            lab, name = inst['label'], names[inst['label']]
            txt, src = None, 'tên lớp'
            if j in best and not NOVEL_RE.search(best[j]['phrase']):
                txt, src = best[j]['phrase'], 'cụm khớp box GT'
            elif str(lab) in desc.get(fn, {}):
                t = describe_text(desc[fn][str(lab)], name)
                if t and not NOVEL_RE.search(t):
                    txt, src = t, 'describe.jsonl'
            stat[f'D1 caption vùng: {src}'] += 1
            if txt and txt not in rc[str(lab)]:
                rc[str(lab)].append(txt)
        row = dict(r, conversations=conv(cap))
        if rc:
            row['region_captions'] = {k: (v[0] if len(v) == 1 else v) for k, v in rc.items()}
        out.append(row)
    stat['D1′ ảnh'] = len(out)
    return out


def build_d2(a: argparse.Namespace, names: list[str], novel: list[str], tax: dict[str, dict],
             stat: collections.Counter) -> list[dict]:
    ph = {r['filename']: r for r in jl(os.path.join(a.phrases_dir, 'phrases_final_D2.jsonl'))}
    out = []
    for r in jl(a.pseudo):
        name = r['label']
        if name not in novel:
            raise SystemExit(f'!! {r["filename"]}: nhãn "{name}" không phải tên novel trong label map')
        groups: dict[str, list[list[float]]] = collections.OrderedDict()
        groups[name] = []
        for b in r['boxes']:
            key = name if b['target'] else b['phrase']
            groups.setdefault(key, []).append(b['bbox'])
        if not groups[name]:
            raise SystemExit(f'!! {r["filename"]}: không có box món đích (pseudo_D2_v3 phải có)')
        text, regions = '', []
        p = ph.get(r['filename'], {})
        dish = [x['text'] for x in p.get('phrases', []) if x.get('kind') == 'dish']
        dish_named = ([d for d in dish if name in d.lower()] or [d for d in dish if name.split()[-1] in d.lower()]
                      or dish)
        for k, (phrase, boxes) in enumerate(groups.items()):
            s = len(text)
            text += phrase
            reg = {'bbox': boxes, 'phrase': phrase, 'tokens_positive': [[s, len(text)]]}
            if k == 0:  # R2: box món đích -> "<tên>: <cụm dish>" (cụm có tên món nếu có)
                reg['region_caption'] = f'{name}: {dish_named[0]}' if dish_named else name
                stat['D2 caption vùng món đích: ' + ('tên + cụm dish' if dish_named else 'chỉ tên')] += 1
            regions.append(reg)
            text += '. '
        conf = [c for c in tax[name].get('confusable', [])]
        pool = [n for n in novel if n != name] + [c for c in conf if c not in novel]
        cap = (p.get('caption') or '').strip()
        if not cap:
            cap = f'The image shows {name}.'
            stat['D2 không có caption -> câu tên món'] += 1
        stat[f'D2 ảnh {name}'] += 1
        stat['D2 box món đích'] += len(groups[name])
        stat['D2 box cụm khác'] += sum(len(v) for k, v in groups.items() if k != name)
        out.append({'filename': r['filename'], 'height': r['height'], 'width': r['width'],
                    'grounding': {'caption': text.strip(), 'regions': regions},
                    'neg_pool': pool, 'conversations': conv(cap)})
    stat['D2 ảnh'] = len(out)
    return out


def exif_fix(rows: list[dict], fix_dir: str, stat: collections.Counter) -> None:
    """Ảnh D2 có EXIF xoay -> lưu bản đã xoay (pseudo-box tính trên ảnh đã xoay) và trỏ filename sang đó."""
    from PIL import Image, ImageOps
    os.makedirs(fix_dir, exist_ok=True)
    for r in rows:
        src = os.path.join(ROOT, r['filename'])
        with Image.open(src) as im:
            if im.getexif().get(0x0112, 1) in (1, None):
                continue
            fixed = ImageOps.exif_transpose(im).convert('RGB')
        if (fixed.width, fixed.height) != (r['width'], r['height']):
            raise SystemExit(f'!! {r["filename"]}: kích thước sau xoay {fixed.size} khác pseudo-box')
        rel = os.path.relpath(os.path.join(fix_dir, r['filename'].replace('/', '__')), ROOT)
        if not os.path.exists(os.path.join(ROOT, rel)):
            fixed.save(os.path.join(ROOT, rel), quality=95)
        r['filename'] = rel
        stat['D2 ảnh EXIF xoay (đã lưu bản xoay)'] += 1


def leak_checks(d1: list[dict], d2: list[dict], novel_ids: set[int]) -> dict[str, int]:
    test_val = set()
    for s in ('val', 'test'):
        for im in json.load(open(os.path.join(G, f'annotations_en/instances_{s}.json'), encoding='utf-8'))['images']:
            test_val.add(os.path.basename(im['file_name']))
    d1_names = {os.path.basename(r['filename']) for r in d1}
    return {
        'box novel trong D1′': sum(i['label'] in novel_ids for r in d1 for i in r['detection']['instances']),
        'tên novel trong caption D1′': sum(bool(NOVEL_RE.search(r['conversations'][1]['value'])) for r in d1),
        'tên novel trong caption vùng D1′': sum(bool(NOVEL_RE.search(c if isinstance(c, str) else ' '.join(c)))
                                                for r in d1 for c in r.get('region_captions', {}).values()),
        'ảnh D1′ trùng tên ảnh val/test': len(d1_names & test_val),
        'ảnh D2 trùng tên ảnh val/test': sum(os.path.basename(r['filename']) in test_val for r in d2),
        'ảnh trùng giữa D1′ và D2': len(d1_names & {os.path.basename(r['filename']) for r in d2}),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phrases-dir', required=True, help='thư mục có phrases_final_D1.jsonl, phrases_final_D2.jsonl')
    ap.add_argument('--pseudo', required=True, help='pseudo_D2_v3.jsonl (p4h, đã khóa)')
    ap.add_argument('--d1-match', required=True, help='d1_phrase_gt.jsonl (phrase_pseudo_box.py match-d1)')
    ap.add_argument('--describe', default=os.path.join(G, 'captions_v2/full_Qwen3_VL_32B/describe.jsonl'))
    ap.add_argument('--out', default=os.path.join(G, 'annotations_e2'))
    ap.add_argument('--repeat-thr', type=float, default=0.05)
    ap.add_argument('--head-cap', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip-exif', action='store_true', help='chỉ để thử trên máy không có ảnh D2')
    a = ap.parse_args()

    tax_l = json.load(open(os.path.join(G, 'annotations_en/taxonomy.json'), encoding='utf-8'))['classes']
    names = [c['name'] for c in sorted(tax_l, key=lambda c: c['id'])]
    novel_ids = {c['id'] for c in tax_l if c['ov_split'] == 'novel'}
    novel = [names[i] for i in sorted(novel_ids)]
    tax = {c['name']: {'confusable': [o['name'] for o in c.get('confusable_with', [])]} for c in tax_l}
    stat: collections.Counter = collections.Counter()

    d1 = build_d1(a, names, novel_ids, stat)
    d2 = build_d2(a, names, novel, tax, stat)
    os.makedirs(a.out, exist_ok=True)
    if not a.skip_exif:
        exif_fix(d2, os.path.join(G, 'crawl_d2/exif_fixed'), stat)

    # RFS + class dropout trên D1' (như make_ov_split.py); D2 mỗi ảnh một lần (plan 9.11 điểm 5)
    recs = [{'boxes': r['detection']['instances']} for r in d1]
    _, img_rep = repeat_factors(recs, len(names), a.repeat_thr)
    rng = random.Random(a.seed)
    rfs = []
    for r, rep in zip(d1, img_rep):
        rfs.extend([r] * (int(math.floor(rep)) + (1 if rng.random() < rep - math.floor(rep) else 0)))
    drop = class_drop_probs([{'boxes': r['detection']['instances']} for r in rfs], a.head_cap)

    leaks = leak_checks(d1, d2, novel_ids)
    md5 = {
        'train_od.jsonl': write_jl(os.path.join(a.out, 'train_od.jsonl'), d1),
        'train_od_rfs.jsonl': write_jl(os.path.join(a.out, 'train_od_rfs.jsonl'), rfs),
        'train_vg_d2.jsonl': write_jl(os.path.join(a.out, 'train_vg_d2.jsonl'), d2),
    }
    json.dump({str(i): n for i, n in enumerate(names)}, open(os.path.join(a.out, 'label_map.json'), 'w',
                                                            encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump({str(k): v for k, v in drop.items()}, open(os.path.join(a.out, 'class_drop.json'), 'w'), indent=1)

    share = len(d2) / max(len(rfs) + len(d2), 1)
    L = ['# Dữ liệu E2 (p4i) — dùng chung cho E2a và E2b (plan 9.11)', '',
         f'- D1′: **{len(d1)}** ảnh (RFS → {len(rfs)} dòng OD); D2: **{len(d2)}** ảnh (dòng VG). '
         f'Tỉ lệ mẫu D2 khi trộn: {100 * share:.1f}%', f'- class dropout: {drop}', '',
         '## Kiểm rò rỉ (phải = 0)', '', '| Kiểm tra | Số |', '|---|---|']
    L += [f'| {k} | **{v}** |' for k, v in leaks.items()]
    L += ['', '## Thống kê', '', '| Mục | Số |', '|---|---|'] + [f'| {k} | {v} |' for k, v in sorted(stat.items())]
    L += ['', '## MD5 (R5)', ''] + [f'- `{k}`: `{v}`' for k, v in md5.items()]
    if a.skip_exif:
        L += ['', '!! chạy với --skip-exif: KHÔNG dùng để train']
    rep = '\n'.join(L) + '\n'
    open(os.path.join(a.out, 'BUILD_E2_REPORT.md'), 'w', encoding='utf-8').write(rep)
    print(rep)
    bad = {k: v for k, v in leaks.items() if v}
    if bad:
        raise SystemExit(f'!! rò rỉ khác 0: {bad}')


if __name__ == '__main__':
    main()
