#!/usr/bin/env python3
"""G4.1 bán tự động — bước 6: chốt D2 từ quyết định duyệt tay; đo độ khớp VLM ↔ người; cổng ≥ 120 ảnh/lớp.

Gộp quyết định: cùng một người duyệt -> file xuất MỚI NHẤT thắng; nhiều người -> ảnh bị BẤT KỲ ai loại thì loại
(ghi số ca bất đồng). Lớp chưa có file duyệt -> dừng (trừ --allow-unreviewed: dùng gợi ý VLM, chỉ để chạy thử).

    python scripts/vifood54/crawl/apply_review.py --d2 grounding_data/vifood54/crawl_d2

Ra (trong <d2>):
    d2_final.jsonl          {filename, labels:[dish_en], class_dir, dish_vi, label_id, width, height, src_url, site, note}
                            — dùng thẳng cho gen_caption_imgonly.py run --ann (trường labels = nhãn mức ảnh)
    GATE_G41_final.md       số ảnh giữ/lớp, cổng, độ khớp VLM-người
    box_annot_sample.txt    100 ảnh gán box tay, chọn lại TỪ tập đã duyệt (seed 0)
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from clean_crawl import GATE, N_BOX, NOVEL  # noqa: E402
from make_review import item_key  # noqa: E402


def gate_txt(n: int) -> str:
    return 'ĐẠT' if n >= GATE else f'THIẾU {GATE - n}'


def load_decisions(folder: str) -> tuple[dict[str, dict[str, int]], dict[str, list[str]], int]:
    """-> (lớp -> khóa -> 0/1, lớp -> người duyệt, số ảnh bất đồng giữa người duyệt)."""
    latest: dict[tuple[str, str], dict] = {}
    for p in sorted(glob.glob(os.path.join(folder, '*.json'))):
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        if d.get('cls') not in NOVEL or not isinstance(d.get('decisions'), dict) or not d.get('reviewer'):
            print(f'!! bỏ qua {os.path.basename(p)}: không đúng định dạng xuất của trang duyệt')
            continue
        k = (d['cls'], d['reviewer'].strip().lower())
        if k not in latest or d.get('exported_at', '') > latest[k].get('exported_at', ''):
            latest[k] = d
    out: dict[str, dict[str, int]] = collections.defaultdict(dict)
    who: dict[str, list[str]] = collections.defaultdict(list)
    conflicts = 0
    for (cls, rv), d in sorted(latest.items()):
        who[cls].append(rv)
        for key, v in d['decisions'].items():
            v = int(bool(v))
            if key in out[cls] and out[cls][key] != v:
                conflicts += 1
            out[cls][key] = min(out[cls].get(key, 1), v)  # có người loại -> loại
    return out, who, conflicts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--d2', default=os.path.join(ROOT, 'grounding_data/vifood54/crawl_d2'))
    ap.add_argument('--allow-unreviewed', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    d2 = os.path.abspath(a.d2)
    with open(os.path.join(d2, 'manifest.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(x) for x in f if x.strip()]
    scr: dict[str, dict] = {}
    sp = os.path.join(d2, 'screen.jsonl')
    if os.path.exists(sp):
        with open(sp, encoding='utf-8') as f:
            scr = {(d := json.loads(x))['filename']: d for x in f if x.strip()}
    dec, who, conflicts = load_decisions(os.path.join(d2, 'review', 'decisions'))
    # lớp chỉ có quyết định của người gán box (cvat_annot, một phần nhỏ ảnh) chưa tính là đã duyệt
    missing = [c for c in NOVEL if not any(not r.startswith('cvat') for r in who.get(c, []))]
    if missing and not a.allow_unreviewed:
        raise SystemExit(f'!! chưa có file duyệt cho {missing} trong {d2}/review/decisions/')

    final, stat = [], collections.defaultdict(collections.Counter)
    for r in rows:
        cls, key = r['class_dir'], item_key(r['filename'])
        vlm = scr.get(r['filename'], {}).get('verdict', 'check')
        vlm_keep = int(vlm != 'reject')
        if key in dec.get(cls, {}):
            keep = dec[cls][key]
        elif cls not in missing:  # ngoài nhóm duyệt (VLM reject, vượt --cap) hoặc ảnh mới: chưa ai xem -> không nhận
            stat[cls]['chưa duyệt (ảnh mới)'] += 1
            continue
        else:  # lớp chưa ai duyệt (chỉ --allow-unreviewed): dùng gợi ý VLM
            keep = vlm_keep
        s = stat[cls]
        s['tổng'] += 1
        s['giữ'] += keep
        s[f'VLM {vlm}'] += 1
        s['khớp VLM'] += int(keep == vlm_keep)
        s['VLM keep/check nhưng người loại'] += int(vlm_keep and not keep)
        s['VLM reject nhưng người giữ'] += int(not vlm_keep and keep)
        if keep:
            final.append({'filename': r['filename'], 'labels': [r['dish_en']], **{k: r.get(k) for k in (
                'class_dir', 'dish_vi', 'label_id', 'width', 'height', 'src_url', 'site', 'note')}})

    with open(os.path.join(d2, 'd2_final.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in final)
    lines = ['# Cổng G4.1 (sau duyệt tay) — D2 cuối', '', f'Cổng ghi trước (Q8): ≥ {GATE} ảnh/lớp. '
             'Nguồn quyết định: người duyệt (VLM chỉ gợi ý).', '',
             '| Lớp | người duyệt | sau lọc tự động | VLM keep/check/reject | giữ | khớp VLM–người | VLM giữ→người loại | '
             'VLM loại→người giữ | ngoài nhóm duyệt | cổng |', '|' + '---|' * 10]
    for c, (vi, _) in NOVEL.items():
        s = stat[c]
        n = max(s['tổng'], 1)
        lines.append(f"| {vi} | {', '.join(who.get(c, [])) or '— (VLM)'} | {s['tổng']} | "
                     f"{s['VLM keep']}/{s['VLM check']}/{s['VLM reject']} | **{s['giữ']}** | {100 * s['khớp VLM'] / n:.0f}% | "
                     f"{s['VLM keep/check nhưng người loại']} | {s['VLM reject nhưng người giữ']} | "
                     f"{s['chưa duyệt (ảnh mới)']} | {gate_txt(s['giữ'])} |")
    tot = sum(stat[c]['tổng'] for c in NOVEL)
    agree = sum(stat[c]['khớp VLM'] for c in NOVEL)
    passed = all(stat[c]['giữ'] >= GATE for c in NOVEL)
    lines += ['', f'Tổng giữ: **{len(final)}** ảnh · khớp VLM–người toàn bộ: {100 * agree / max(tot, 1):.1f}% · '
              f'ảnh hai người duyệt bất đồng: {conflicts}',
              f"**Kết luận: {'ĐẠT — sang caption D2 (p4f) và gán box 100 ảnh (p4c)' if passed else 'CHƯA ĐẠT — thu thêm ảnh cho lớp thiếu'}**"]
    if missing:
        lines.append(f'\n⚠ Lớp chưa duyệt tay (dùng gợi ý VLM, KHÔNG dùng cho train): {missing}')
    with open(os.path.join(d2, 'GATE_G41_final.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    rng = random.Random(a.seed)
    by = collections.defaultdict(list)
    for r in final:
        by[r['class_dir']].append(r['filename'])
    per = {c: N_BOX // len(NOVEL) + (1 if i < N_BOX % len(NOVEL) else 0) for i, c in enumerate(NOVEL)}
    pick: list[str] = []
    for c in NOVEL:
        fs = sorted(by[c])
        rng.shuffle(fs)
        pick += fs[:per[c]]
    with open(os.path.join(d2, 'box_annot_sample.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(pick) + '\n')
    print('\n'.join(lines))
    print(f'-> {d2}/d2_final.jsonl ({len(final)} ảnh), box_annot_sample.txt ({len(pick)} ảnh)')


if __name__ == '__main__':
    main()
