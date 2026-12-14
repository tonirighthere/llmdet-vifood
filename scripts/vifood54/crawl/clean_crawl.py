#!/usr/bin/env python3
"""G4.1 — lọc ảnh món mới do nhóm tự thu (nhánh LCS, D2) theo quyết định Q7–Q9 trong sessions/PLAN_LLM_GROUNDINGCAP.md.

Đầu vào: thư mục RAW, mỗi lớp novel một thư mục con (tên ASCII, xem NOVEL), kèm `sources.csv` ở gốc RAW:
    filename,class,url,site,note          (filename = đường dẫn tương đối trong RAW, vd. com_tam/0001.jpg)

    python scripts/vifood54/crawl/clean_crawl.py --raw <RAW> [--out grounding_data/vifood54/crawl_d2]

Lọc (ngưỡng cố định, không dò): ảnh hỏng; cạnh ngắn < 200 px; ảnh đen trắng (độ bão hòa TB < 20); gần trùng
(dHash Hamming ≤ 6) với BẤT KỲ ảnh ViFood-54 nào (mọi thư mục ảnh gốc, gồm train/val/test) hoặc với ảnh khác trong D2 (giữ ảnh đầu tiên,
xét mọi lớp: một ảnh xuất hiện ở hai lớp thì cả hai bị bỏ vì nhãn mức ảnh không chắc). Ảnh thiếu dòng trong
sources.csv bị bỏ (phải ghi được nguồn).

Đầu ra (OUT):
    images/<lớp>/<tên gốc>       ảnh giữ lại (chép, không sửa)
    manifest.jsonl               {filename, class_dir, dish_vi, dish_en, label_id, width, height, src_url, site, note}
    filter_report.json           số ảnh bị bỏ theo lý do, theo lớp; danh sách trùng ViFood-54
    GATE_G41.md                  bảng cổng G4.1 (≥ 120 ảnh sạch mỗi lớp) — ĐẠT / CHƯA ĐẠT
    box_annot_sample.txt         100 ảnh (≈ đều theo lớp, seed 0) để gán box tay, chỉ dùng đo P/R pseudo-box
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import shutil
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'captions'))
from vinafood21_captions import VIFOOD_DIRS, hash_all, list_images, near_dups  # noqa: E402  (dHash + so trùng như VinaFood21)

# thư mục ASCII -> (tên Việt = tên lớp taxonomy, tên Anh = PROMPT_EN)
NOVEL: dict[str, tuple[str, str]] = {
    'banh_gio': ('bánh giò', 'pyramid rice dumpling'),
    'banh_pia': ('bánh pía', 'pia pastry'),
    'cao_lau': ('cao lầu', 'cao lau noodles'),
    'com_tam': ('cơm tấm', 'broken rice'),
    'nem_chua': ('nem chua', 'fermented pork'),
    'sup_cua': ('súp cua', 'crab soup'),
    'oc': ('ốc', 'sea snails'),
    'quay': ('quẩy', 'fried dough sticks'),
}
TAXONOMY = os.path.join(ROOT, 'scripts/vifood54/taxonomy.json')
MIN_SIDE, MIN_SAT, HAMMING, GATE, N_BOX = 200, 20.0, 6, 120, 100


def load_sources(raw: str) -> dict[str, dict[str, str]]:
    path = os.path.join(raw, 'sources.csv')
    if not os.path.exists(path):
        raise SystemExit(f'!! thiếu {path} (filename,class,url,site,note) — mỗi ảnh phải ghi được nguồn')
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    need = {'filename', 'class', 'url', 'site'}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f'!! sources.csv phải có cột {sorted(need)}')
    return {r['filename'].replace('\\', '/').strip(): r for r in rows}


def label_ids() -> dict[str, int]:
    with open(TAXONOMY, encoding='utf-8') as f:
        names = [c['name'] for c in json.load(f)['classes']]
    return {vi: names.index(vi) for vi, _ in NOVEL.values()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', default=os.path.join(ROOT, 'grounding_data/vifood54/crawl_d2'))
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true',
                    help='xóa OUT/images cũ rồi lọc lại từ đầu (khi đã thu thêm ảnh; quyết định duyệt tay giữ nguyên)')
    a = ap.parse_args()
    raw, out = os.path.abspath(a.raw), os.path.abspath(a.out)
    lab = label_ids()
    unknown = sorted({d for d in os.listdir(raw) if os.path.isdir(os.path.join(raw, d))} - set(NOVEL))
    if unknown:
        raise SystemExit(f'!! thư mục lớp lạ trong RAW: {unknown}; chỉ dùng {sorted(NOVEL)}')
    src = load_sources(raw)

    rep: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    cand: list[tuple[str, str]] = []  # (lớp, đường dẫn)
    for cls in NOVEL:
        for p in list_images(os.path.join(raw, cls)):
            rel = os.path.relpath(p, raw).replace(os.sep, '/')
            rep[cls]['thu được'] += 1
            if rel not in src:
                rep[cls]['bỏ: thiếu nguồn trong sources.csv'] += 1
                continue
            cand.append((cls, p))
    print(f'{len(cand)} ảnh có nguồn; băm dHash ...', flush=True)
    info: dict[str, tuple[Any, int, int, float]] = {p: (h, w, hh, s) for p, h, w, hh, s in
                                                    hash_all([p for _, p in cand], a.workers)}
    # ảnh ViFood-54 nằm ở nhiều thư mục (images/, vifood_2999_extracted/, nguồn thô): băm hết, như bước 0 VinaFood21
    vif = [p for d in VIFOOD_DIRS for p in list_images(os.path.join(ROOT, d))]
    if len(vif) < 3900:
        raise SystemExit(f'!! chỉ thấy {len(vif)} ảnh ViFood-54 trong {VIFOOD_DIRS} (cần ≥ 3.956 = train+val+test)')
    vif_hash = [r[1] for r in hash_all(vif, a.workers) if r[1] is not None]

    ok: list[tuple[str, str]] = []
    for cls, p in cand:
        h, w, hh, sat = info[p]
        if h is None:
            rep[cls]['bỏ: ảnh hỏng'] += 1
        elif min(w, hh) < MIN_SIDE:
            rep[cls][f'bỏ: cạnh ngắn < {MIN_SIDE}px'] += 1
        elif sat < MIN_SAT:
            rep[cls]['bỏ: ảnh đen trắng'] += 1
        else:
            ok.append((cls, p))
    vdup = near_dups([info[p][0] for _, p in ok], vif_hash, HAMMING)
    vdup_list = [os.path.relpath(ok[i][1], raw) for i in sorted(vdup)]
    for i in vdup:
        rep[ok[i][0]]['bỏ: trùng / gần trùng ảnh ViFood-54'] += 1
    ok = [x for i, x in enumerate(ok) if i not in vdup]

    # trùng nội bộ: nhóm theo dHash; nhóm khác lớp -> bỏ cả nhóm, cùng lớp -> giữ ảnh đầu tiên
    kept: list[tuple[str, str]] = []
    kept_h: list[int] = []
    kept_cls: list[str] = []
    for cls, p in ok:
        h = info[p][0]
        hit = near_dups([h], kept_h, HAMMING) if kept_h else set()
        if hit:
            j = next(i for i in range(len(kept_h)) if near_dups([kept_h[i]], [h], HAMMING))
            if kept_cls[j] != cls:
                rep[cls]['bỏ: trùng ảnh ở lớp khác (nhãn không chắc)'] += 1
                rep[kept_cls[j]]['bỏ: trùng ảnh ở lớp khác (nhãn không chắc)'] += 1
                kept_cls[j] = '__drop__'
            else:
                rep[cls]['bỏ: trùng nội bộ'] += 1
            continue
        kept.append((cls, p))
        kept_h.append(h)
        kept_cls.append(cls)
    kept = [(c, p) for (c, p), kc in zip(kept, kept_cls) if kc != '__drop__']

    if os.path.isdir(os.path.join(out, 'images')) and a.overwrite:
        shutil.rmtree(os.path.join(out, 'images'))
    if os.path.isdir(os.path.join(out, 'images')):
        raise SystemExit(f'!! {out}/images đã có: thêm --overwrite, đổi --out hoặc chuyển thư mục cũ đi')
    os.makedirs(out, exist_ok=True)
    rows = []
    for cls, p in kept:
        rel = os.path.relpath(p, raw).replace(os.sep, '/')
        dst = os.path.join(out, 'images', rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
        _, w, hh, _ = info[p]
        vi, en = NOVEL[cls]
        rows.append({'filename': os.path.relpath(dst, ROOT).replace(os.sep, '/'), 'class_dir': cls, 'dish_vi': vi,
                     'dish_en': en, 'label_id': lab[vi], 'width': w, 'height': hh,
                     'src_url': src[rel]['url'], 'site': src[rel]['site'], 'note': src[rel].get('note') or ''})
        rep[cls]['giữ'] += 1
    with open(os.path.join(out, 'manifest.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    with open(os.path.join(out, 'filter_report.json'), 'w', encoding='utf-8') as f:
        json.dump({'per_class': {c: dict(rep[c]) for c in NOVEL}, 'vifood_duplicates': vdup_list,
                   'params': {'min_side': MIN_SIDE, 'min_sat': MIN_SAT, 'hamming': HAMMING, 'gate': GATE}},
                  f, ensure_ascii=False, indent=1)

    # cổng G4.1
    lines = ['# Cổng G4.1 — ảnh món mới sạch sau lọc', '', f'Cổng: ≥ {GATE} ảnh mỗi lớp (ghi trước, Q8).', '',
             '| Lớp | thu được | trùng ViFood-54 | giữ | cổng |', '|---|---|---|---|---|']
    for c, (vi, _) in NOVEL.items():
        r = rep[c]
        kept_n = r['giữ']
        verdict = 'ĐẠT' if kept_n >= GATE else f'CHƯA ĐẠT (thiếu {GATE - kept_n})'
        lines.append(f"| {vi} | {r['thu được']} | {r['bỏ: trùng / gần trùng ảnh ViFood-54']} | {kept_n} | {verdict} |")
    passed = all(rep[c]['giữ'] >= GATE for c in NOVEL)
    lines += ['', f"**Kết luận: {'ĐẠT — sang G4.2/G4.3' if passed else 'CHƯA ĐẠT — thu thêm ảnh cho lớp thiếu'}**"]
    with open(os.path.join(out, 'GATE_G41.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    # 100 ảnh gán box tay: chia đều theo lớp, seed cố định, chọn SAU khi lọc
    rng = random.Random(a.seed)
    by = collections.defaultdict(list)
    for r in rows:
        by[r['class_dir']].append(r['filename'])
    per = {c: N_BOX // len(NOVEL) + (1 if i < N_BOX % len(NOVEL) else 0) for i, c in enumerate(NOVEL)}
    pick = []
    for c in NOVEL:
        fs = sorted(by[c])
        rng.shuffle(fs)
        pick += fs[:per[c]]
    with open(os.path.join(out, 'box_annot_sample.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(pick) + '\n')
    print('\n'.join(lines))
    print(f'giữ {len(rows)} ảnh -> {out}; {len(pick)} ảnh để gán box tay -> box_annot_sample.txt')


if __name__ == '__main__':
    main()
