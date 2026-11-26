#!/usr/bin/env python3
"""
scripts/vifood54/weak/build_weak_set.py
=======================================
Dựng tập ảnh "chỉ có nhãn mức ảnh" (weak) cho thí nghiệm pseudo-box (tương đương LCS của LLMDet).

Hai nguồn:

  novel   Ảnh TRAIN của ViFood-54 có chứa lớp novel. Box novel bị bỏ (đúng giao thức OV), chỉ giữ:
          - tên lớp novel có trong ảnh (nhãn mức ảnh),
          - box base người vẽ (đã được phép dùng ở OV-S1) -> dùng để loại vùng đã biết khi chọn pseudo-box.
          Box novel thật chỉ ghi ra file *_oracle.jsonl để ĐO chất lượng pseudo-box, không bao giờ dùng khi train.

  folder  Ảnh ngoài (vd VinaFood21 / ảnh crawl), mỗi thư mục con = một món. Ảnh phải nằm TRONG repo
          (vd grounding_data/vifood54/images/weak/<món>/...). --class-map ánh xạ tên thư mục -> tên lớp EN của 54 lớp.
          Lọc ảnh trùng (dHash) với ảnh test/val/train để tránh rò rỉ.

    python scripts/vifood54/weak/build_weak_set.py novel
    python scripts/vifood54/weak/build_weak_set.py folder --root grounding_data/vifood54/images/weak \
        --class-map grounding_data/vifood54/weak_class_map.json [--keep novel|all]

Đầu ra (mặc định grounding_data/vifood54/annotations_ov_en/weak/):
  weak_<src>.jsonl            {filename, height, width, image_labels, label_ids, known_instances, source}
  instances_weak_<src>.json   COCO, để chạy detector (mmdet_test.py) sinh dự đoán trên các ảnh này
  weak_<src>_oracle.jsonl     (chỉ nguồn novel) box novel thật, để đo pseudo-box
  weak_<src>_dups.json        (chỉ nguồn folder) ảnh bị loại vì trùng
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Iterable, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
EN = os.path.join(ROOT, 'grounding_data/vifood54/annotations_en')
OV = os.path.join(ROOT, 'grounding_data/vifood54/annotations_ov_en')
IMG_EXT = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict[str, Any]]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def load_full_train(path: Optional[str]) -> list[dict[str, Any]]:
    """train_od.jsonl đầy đủ (còn box novel). Nếu thiếu: lấy bản không lặp từ một file *_rfs*.jsonl (RFS chỉ lặp dòng)."""
    cands = [path] if path else [os.path.join(EN, 'train_od.jsonl'), os.path.join(EN, 'train_od_rfs.jsonl'),
                                 os.path.join(EN, 'train_od_rfs_lmm_v2.jsonl'), os.path.join(EN, 'train_od_rfs_lmm.jsonl')]
    for c in cands:
        if c and os.path.exists(c):
            seen: dict[str, dict[str, Any]] = {}
            for r in read_jsonl(c):
                seen.setdefault(r['filename'], r)
            print(f'train đầy đủ: {c} -> {len(seen)} ảnh')
            return list(seen.values())
    sys.exit(f'!! không thấy train_od.jsonl trong {EN} (giải nén vifood54_dataset.zip)')


def coco_from_rows(rows: list[dict[str, Any]], categories: list[dict[str, Any]],
                   with_known: bool = True) -> dict[str, Any]:
    """COCO để mmdet_test.py chạy detector trên ảnh weak. Annotation chỉ là box base đã biết (không có box novel)."""
    images, anns = [], []
    for i, r in enumerate(rows):
        images.append({'id': i, 'file_name': r['filename'], 'width': r['width'], 'height': r['height']})
        for inst in (r['known_instances'] if with_known else []):
            x1, y1, x2, y2 = inst['bbox']
            anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': inst['label'],
                         'bbox': [x1, y1, x2 - x1, y2 - y1], 'area': (x2 - x1) * (y2 - y1), 'iscrowd': 0})
    return {'images': images, 'annotations': anns, 'categories': categories}


# ───────────────────────────── nguồn novel ─────────────────────────────

def build_novel(full: list[dict[str, Any]], novel_ids: set[int]) -> tuple[list[dict], list[dict]]:
    weak, oracle = [], []
    for r in full:
        insts = r['detection']['instances']
        nov = [i for i in insts if i['label'] in novel_ids]
        if not nov:
            continue
        labels = sorted({i['label'] for i in nov})
        names = {i['label']: i['category'] for i in nov}
        weak.append({'filename': r['filename'], 'height': r['height'], 'width': r['width'],
                     'image_labels': [names[k] for k in labels], 'label_ids': labels,
                     'known_instances': [i for i in insts if i['label'] not in novel_ids],
                     'source': 'novel'})
        oracle.append({'filename': r['filename'], 'gt_novel': nov})
    return weak, oracle


# ───────────────────────────── nguồn folder + dHash ─────────────────────────────

def dhash(path: str, size: int = 8) -> int:
    """Difference hash 64 bit (ảnh xám (size+1) x size, so pixel kề ngang)."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('L').resize((size + 1, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


_POP8 = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def hamming_min(query: np.ndarray, ref: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Với mỗi hash trong query (N,) uint64: khoảng cách Hamming nhỏ nhất tới ref (M,) và chỉ số tương ứng."""
    if ref.size == 0:
        return np.full(query.shape, 64, dtype=np.int32), np.full(query.shape, -1, dtype=np.int64)
    dmin = np.empty(query.shape, dtype=np.int32)
    amin = np.empty(query.shape, dtype=np.int64)
    for s in range(0, len(query), chunk):
        x = np.bitwise_xor(query[s:s + chunk, None], ref[None, :])          # (n, M) uint64
        d = _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)            # (n, M) đếm bit 1
        amin[s:s + chunk] = d.argmin(1)
        dmin[s:s + chunk] = d[np.arange(len(d)), amin[s:s + chunk]]
    return dmin, amin


def image_size(path: str) -> tuple[int, int]:
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size  # mmcv/cv2 cũng xoay theo EXIF khi đọc
    return w, h


def build_folder(root: str, class_map: dict[str, str], name2id: dict[str, int], novel_ids: set[int],
                 keep: str, ref_paths: list[str], max_ham: int) -> tuple[list[dict], list[dict], dict[str, Any]]:
    root_abs = os.path.abspath(os.path.join(ROOT, root) if not os.path.isabs(root) else root)
    if os.path.commonpath([root_abs, ROOT]) != ROOT:
        sys.exit(f'!! --root phải nằm trong repo ({ROOT}) để đường dẫn ảnh tương đối gốc repo như dữ liệu train')
    report: dict[str, Any] = {'unmapped_dirs': [], 'unknown_classes': {}, 'skipped_base': {}, 'unreadable': []}
    items: list[tuple[str, int, str]] = []
    for d in sorted(os.listdir(root_abs)):
        p = os.path.join(root_abs, d)
        if not os.path.isdir(p):
            continue
        if d not in class_map:
            report['unmapped_dirs'].append(d)
            continue
        cname = class_map[d]
        if cname not in name2id:
            report['unknown_classes'][d] = cname  # món ngoài 54 lớp: cần thêm vào taxonomy + tập test có box (giai đoạn 2)
            continue
        cid = name2id[cname]
        if keep == 'novel' and cid not in novel_ids:
            report['skipped_base'][d] = cname
            continue
        for dirpath, _, files in os.walk(p):
            for f in sorted(files):
                if f.lower().endswith(IMG_EXT):
                    items.append((os.path.join(dirpath, f), cid, cname))
    print(f'folder: {len(items)} ảnh thuộc lớp được giữ')

    ref_hash = []
    for rp in ref_paths:
        try:
            ref_hash.append(dhash(rp))
        except (OSError, ValueError):
            pass
    print(f'ảnh tham chiếu để lọc trùng: {len(ref_hash)}/{len(ref_paths)} đọc được')

    q_hash, ok_items = [], []
    for path, cid, cname in items:
        try:
            q_hash.append(dhash(path))
            ok_items.append((path, cid, cname))
        except (OSError, ValueError):
            report['unreadable'].append(os.path.relpath(path, ROOT))
    q = np.array(q_hash, dtype=np.uint64)
    ref = np.array(ref_hash, dtype=np.uint64)
    dmin, _ = hamming_min(q, ref)
    # trùng nội bộ (cùng ảnh tải 2 lần): giữ ảnh đầu tiên
    seen: list[int] = []
    weak, dups = [], []
    for k, (path, cid, cname) in enumerate(ok_items):
        rel = os.path.relpath(path, ROOT).replace(os.sep, '/')
        if dmin[k] <= max_ham:
            dups.append({'filename': rel, 'reason': 'trùng ảnh ViFood-54', 'hamming': int(dmin[k])})
            continue
        if seen:
            di, _ = hamming_min(q[k:k + 1], np.array(seen, dtype=np.uint64))
            if di[0] <= max_ham:
                dups.append({'filename': rel, 'reason': 'trùng trong thư mục weak', 'hamming': int(di[0])})
                continue
        seen.append(int(q[k]))
        w, h = image_size(path)
        weak.append({'filename': rel, 'height': h, 'width': w, 'image_labels': [cname], 'label_ids': [cid],
                     'known_instances': [], 'source': 'folder'})
    return weak, dups, report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('source', choices=['novel', 'folder'])
    p.add_argument('--out-dir', default=os.path.join(OV, 'weak'))
    p.add_argument('--ov', default=os.path.join(OV, 'ov_classes.json'))
    p.add_argument('--label-map', default=os.path.join(EN, 'label_map.json'))
    p.add_argument('--test', default=os.path.join(EN, 'instances_test.json'))
    p.add_argument('--val', default=os.path.join(EN, 'instances_val.json'))
    p.add_argument('--full-train', default=None, help='train_od.jsonl đầy đủ (mặc định annotations_en/train_od.jsonl)')
    p.add_argument('--root', help='[folder] thư mục ảnh, mỗi thư mục con một món, nằm trong repo')
    p.add_argument('--class-map', help='[folder] JSON {"tên_thư_mục": "tên lớp EN"}')
    p.add_argument('--keep', choices=['novel', 'all'], default='novel',
                   help='[folder] novel: chỉ giữ ảnh của lớp novel (thí nghiệm OV); all: giữ cả lớp base')
    p.add_argument('--max-hamming', type=int, default=6, help='[folder] dHash <= ngưỡng này coi là trùng')
    p.add_argument('--tag', default=None, help='hậu tố tên file (mặc định = source)')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or args.source
    ov = json.load(open(args.ov, encoding='utf-8'))
    novel_ids = set(ov['novel_ids'])
    label_map = {int(k): v for k, v in json.load(open(args.label_map, encoding='utf-8')).items()}
    name2id = {v: k for k, v in label_map.items()}
    categories = json.load(open(args.test, encoding='utf-8'))['categories']

    if args.source == 'novel':
        weak, oracle = build_novel(load_full_train(args.full_train), novel_ids)
        write_jsonl(os.path.join(args.out_dir, f'weak_{tag}_oracle.jsonl'), oracle)
        n_box = sum(len(o['gt_novel']) for o in oracle)
        per = {label_map[c]: sum(c in w['label_ids'] for w in weak) for c in sorted(novel_ids)}
        print(f'novel: {len(weak)} ảnh, {n_box} box novel thật (chỉ dùng để đo); ảnh / lớp: {per}')
        print(f'  ảnh có > 1 lớp novel: {sum(len(w["label_ids"]) > 1 for w in weak)}; '
              f'ảnh không có box base: {sum(not w["known_instances"] for w in weak)}')
    else:
        if not args.root or not args.class_map:
            sys.exit('!! folder cần --root và --class-map')
        class_map = json.load(open(args.class_map, encoding='utf-8'))
        refs: list[str] = []
        for js in (args.test, args.val):
            refs += [os.path.join(ROOT, im['file_name']) for im in json.load(open(js, encoding='utf-8'))['images']]
        refs += [os.path.join(ROOT, r['filename']) for r in load_full_train(args.full_train)]
        weak, dups, report = build_folder(args.root, class_map, name2id, novel_ids, args.keep, refs, args.max_hamming)
        json.dump({'duplicates': dups, **report}, open(os.path.join(args.out_dir, f'weak_{tag}_dups.json'), 'w',
                                                       encoding='utf-8'), ensure_ascii=False, indent=1)
        print(f'folder: giữ {len(weak)} ảnh, loại trùng {len(dups)}; thư mục chưa ánh xạ {report["unmapped_dirs"]}; '
              f'món ngoài 54 lớp (bỏ qua ở giai đoạn này) {report["unknown_classes"]}; '
              f'lớp base bị bỏ do --keep novel {sorted(set(report["skipped_base"].values()))}')

    write_jsonl(os.path.join(args.out_dir, f'weak_{tag}.jsonl'), weak)
    json.dump(coco_from_rows(weak, categories), open(os.path.join(args.out_dir, f'instances_weak_{tag}.json'), 'w',
                                                     encoding='utf-8'), ensure_ascii=False)
    print(f'-> {args.out_dir}/weak_{tag}.jsonl, instances_weak_{tag}.json')


if __name__ == '__main__':
    main()
