#!/usr/bin/env python3
"""G4.1/p4c — gói 100 ảnh D2 để gán box tay (CVAT / Label Studio) và nhập lại kết quả, chỉ để ĐO pseudo-box (p4h).

Quy ước (plan mục 4 + HUONG_DAN mục 6): chỉ vẽ box cho MÓN ĐÍCH của thư mục (mỗi chiếc/đĩa/tô một box, như ViFood-54);
nhãn = tên thư mục (banh_gio, ...). P/R tính như make_pseudo_boxes.py: cùng lớp, IoU ≥ 0,5. 100 ảnh này KHÔNG dùng để
chọn ngưỡng hay để train.

    python scripts/vifood54/crawl/annot100.py export --d2 grounding_data/vifood54/crawl_d2
        -> <d2>/annot100/annot100_images.zip (ảnh đã xoay theo EXIF, tên <lớp>__<file>), labels_cvat.json,
           labels_labelstudio.xml, manifest.json
    python scripts/vifood54/crawl/annot100.py import --d2 grounding_data/vifood54/crawl_d2 --coco <file COCO xuất ra>
        -> <d2>/box_annot_100.jsonl  {filename, width, height, instances:[{bbox:[x1,y1,x2,y2], label}]}
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import zipfile

from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from clean_crawl import NOVEL  # noqa: E402

COLORS = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6']


def flat_name(filename: str) -> str:
    p = filename.replace('\\', '/').split('/')
    return f'{p[-2]}__{os.path.splitext(p[-1])[0]}.jpg'


def pool_sample(d2: str, per_class: int, seed: int, cap: int, per_page: int) -> list[str]:
    """Gán box TRƯỚC khi duyệt xong (plan 9.5): rút ngẫu nhiên (seed cố định) per_class ảnh/món từ nhóm duyệt hiện tại,
    chỉ ảnh VLM keep/check. Sau duyệt, ảnh bị người loại sẽ bị bỏ khỏi phép đo P/R (import đánh dấu in_final)."""
    import random
    from make_review import item_key, select_pool, tier
    rows = [json.loads(x) for x in open(os.path.join(d2, 'manifest.jsonl'), encoding='utf-8') if x.strip()]
    scr = {(d := json.loads(x))['filename']: d for x in open(os.path.join(d2, 'screen.jsonl'), encoding='utf-8') if x.strip()}
    rng = random.Random(seed)
    out: list[str] = []
    for cls in NOVEL:
        items, by_key = [], {}
        for r in rows:
            if r['class_dir'] == cls and r['filename'] in scr:
                k = item_key(r['filename'])
                by_key[k] = r
                s_ = scr[r['filename']]
                items.append({'key': k, 'verdict': s_['verdict'], 'why': s_.get('why', []), 'choice': s_.get('choice', '')})
        pool = [by_key[it['key']]['filename'] for it in select_pool(items, by_key, cap, per_page)
                if tier(it) in ('keep', 'check')]
        pool.sort()
        rng.shuffle(pool)
        out += pool[:per_class]
    return out


def cmd_export(a: argparse.Namespace) -> None:
    d2 = os.path.abspath(a.d2)
    pack = 'annot_holdout' if a.holdout_per_class else 'annot100'
    if os.path.exists(os.path.join(d2, pack, 'manifest.json')) and not a.force:
        raise SystemExit('!! đã có gói gán box (annot100/manifest.json) — đang được gán, KHÔNG xuất lại '
                         '(sẽ đổi mẫu ảnh). Chỉ dùng --force nếu chắc chắn bỏ gói cũ.')
    if a.holdout_per_class:  # plan 9.10: tập đo GIỮ RIÊNG, rút từ D2 cuối, không trùng gói annot100
        import random
        used = {v['filename'] for v in json.load(open(os.path.join(d2, 'annot100', 'manifest.json'), encoding='utf-8')).values()}
        fin = [json.loads(x) for x in open(os.path.join(d2, 'd2_final.jsonl'), encoding='utf-8') if x.strip()]
        rng = random.Random(a.seed)
        files = []
        for cls in NOVEL:
            fs = sorted(r['filename'] for r in fin if r['class_dir'] == cls and r['filename'] not in used)
            rng.shuffle(fs)
            files += fs[:a.holdout_per_class]
    elif a.pool_per_class:
        files = pool_sample(d2, a.pool_per_class, a.seed, a.cap, a.per_page)
    else:
        with open(os.path.join(d2, 'box_annot_sample.txt'), encoding='utf-8') as f:
            files = [x.strip() for x in f if x.strip()]
    if not files:
        raise SystemExit('!! không chọn được ảnh nào (D2 cuối đã nằm hết trong gói annot100?)')
    if len(files) < 80 and not a.holdout_per_class:
        print(f'!! chỉ có {len(files)} ảnh được chọn (nhóm duyệt quá nhỏ, hoặc chưa chạy crawl_d2.sh apply?)')
    out = os.path.join(d2, pack)
    os.makedirs(out, exist_ok=True)
    man = {}
    with zipfile.ZipFile(os.path.join(out, f'{pack}_images.zip'), 'w', zipfile.ZIP_STORED) as z:
        for fn in files:
            im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, fn))).convert('RGB')
            name = flat_name(fn)
            tmp = os.path.join(out, '_tmp.jpg')
            im.save(tmp, quality=95)
            z.write(tmp, name)
            man[name] = {'filename': fn, 'width': im.width, 'height': im.height, 'label': fn.replace('\\', '/').split('/')[-2]}
        os.remove(tmp)
    with open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    labels = [{'name': c, 'color': COLORS[i], 'type': 'rectangle', 'attributes': []} for i, c in enumerate(NOVEL)]
    with open(os.path.join(out, 'labels_cvat.json'), 'w', encoding='utf-8') as f:
        json.dump(labels, f, indent=1)
    xml = ('<View>\n  <Image name="image" value="$image" zoom="true"/>\n  <RectangleLabels name="label" toName="image">\n'
           + ''.join(f'    <Label value="{c}" background="{COLORS[i]}"/>\n' for i, c in enumerate(NOVEL))
           + '  </RectangleLabels>\n</View>\n')
    with open(os.path.join(out, 'labels_labelstudio.xml'), 'w', encoding='utf-8') as f:
        f.write(xml)
    per = collections.Counter(v['label'] for v in man.values())
    print(f'{len(man)} ảnh -> {out}/{pack}_images.zip · theo lớp {dict(per)}')


def cmd_import(a: argparse.Namespace) -> None:
    d2 = os.path.abspath(a.d2)
    pack = a.pack
    with open(os.path.join(d2, pack, 'manifest.json'), encoding='utf-8') as f:
        man: dict[str, dict] = json.load(f)
    with open(a.coco, encoding='utf-8') as f:
        coco = json.load(f)
    cats = {c['id']: c['name'] for c in coco['categories']}
    bad_cat = sorted(set(cats.values()) - set(NOVEL))
    if bad_cat:
        raise SystemExit(f'!! nhãn lạ trong file COCO: {bad_cat}; chỉ dùng {list(NOVEL)}')
    img_of: dict[int, str] = {}
    for im in coco['images']:
        base = os.path.basename(im['file_name'].replace('\\', '/'))
        key = next((k for k in man if base.endswith(k)), None)  # Label Studio thêm tiền tố băm vào tên file
        if key is None:
            raise SystemExit(f'!! ảnh {im["file_name"]} không có trong gói xuất')
        if (im['width'], im['height']) != (man[key]['width'], man[key]['height']):
            raise SystemExit(f'!! {key}: kích thước {im["width"]}x{im["height"]} khác gói xuất '
                             f'{man[key]["width"]}x{man[key]["height"]} (đã đổi ảnh?)')
        img_of[im['id']] = key
    boxes: dict[str, list[dict]] = collections.defaultdict(list)
    wrong = 0
    for an in coco['annotations']:
        key = img_of[an['image_id']]
        x, y, w, h = an['bbox']
        lab = cats[an['category_id']]
        wrong += lab != man[key]['label']
        boxes[key].append({'bbox': [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)], 'label': lab})
    fin_p = os.path.join(d2, 'd2_final.jsonl')
    final = {json.loads(x)['filename'] for x in open(fin_p, encoding='utf-8') if x.strip()} if os.path.exists(fin_p) else None
    rows = [{'filename': v['filename'], 'width': v['width'], 'height': v['height'], 'instances': boxes.get(k, []),
             'in_final': None if final is None else v['filename'] in final}
            for k, v in man.items() if k in img_of.values()]
    empty = [r['filename'] for r in rows if not r['instances']]
    out_name = 'box_annot_100.jsonl' if pack == 'annot100' else f'box_{pack}.jsonl'
    with open(os.path.join(d2, out_name), 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    print(f'{len(rows)}/{len(man)} ảnh · {sum(len(r["instances"]) for r in rows)} box · ảnh không có box: {len(empty)} '
          f'· box mang nhãn khác thư mục: {wrong}')
    if final is None:
        print('!! chưa có d2_final.jsonl: chạy lại import sau `crawl_d2.sh apply` để đánh dấu in_final')
    else:
        print(f'ảnh còn trong D2 cuối (dùng đo P/R): {sum(r["in_final"] for r in rows)}/{len(rows)}')
    missing = [v for k, v in man.items() if k not in img_of.values()]
    if missing:
        per = collections.Counter(v['label'] for v in missing)
        print(f'!! {len(missing)} ảnh không có trong file COCO (bị xóa khỏi task / chưa gán) theo món: {dict(per)}')
        if a.missing_as_reject:
            # người gán box xác nhận ảnh SAI MÓN -> ghi thành quyết định duyệt "loại" (apply: có người loại thì loại)
            import datetime
            from make_review import item_key
            ddir = os.path.join(d2, 'review', 'decisions')
            os.makedirs(ddir, exist_ok=True)
            now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            for cls in per:
                dec = {item_key(v['filename']): 0 for v in missing if v['label'] == cls}
                with open(os.path.join(ddir, f'review_{cls}__cvat_annot.json'), 'w', encoding='utf-8') as f:
                    json.dump({'cls': cls, 'reviewer': 'cvat_annot', 'exported_at': now, 'n_items': len(dec),
                               'decisions': dec, 'changed': len(dec), 'note': 'ảnh người gán box xác nhận sai món'},
                              f, ensure_ascii=False, indent=1)
            print(f'   -> đã ghi quyết định LOẠI cho {len(missing)} ảnh vào {ddir}/review_<món>__cvat_annot.json')
    if empty:
        print('   ảnh không có box (kiểm lại: món đích thật sự không có trong ảnh?):', empty[:10])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('--d2', default=os.path.join(ROOT, 'grounding_data/vifood54/crawl_d2'))
    e.add_argument('--pool-per-class', type=int, default=0,
                   help='rút từ nhóm duyệt (VLM keep/check) thay vì box_annot_sample.txt, vd. 15 -> 120 ảnh')
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--holdout-per-class', type=int, default=0, help='tập đo giữ riêng (plan 9.10), vd. 6 -> 48 ảnh, seed 1')
    e.add_argument('--force', action='store_true')
    e.add_argument('--cap', type=int, default=260)
    e.add_argument('--per-page', type=int, default=3)
    i = sub.add_parser('import')
    i.add_argument('--d2', default=os.path.join(ROOT, 'grounding_data/vifood54/crawl_d2'))
    i.add_argument('--coco', required=True)
    i.add_argument('--pack', default='annot100', choices=['annot100', 'annot_holdout'])
    i.add_argument('--missing-as-reject', action='store_true',
                   help='ảnh bị người gán xóa khỏi task (sai món) -> ghi quyết định loại cho apply_review')
    a = ap.parse_args()
    {'export': cmd_export, 'import': cmd_import}[a.cmd](a)


if __name__ == '__main__':
    main()
