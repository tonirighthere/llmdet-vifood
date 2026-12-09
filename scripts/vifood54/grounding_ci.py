#!/usr/bin/env python3
"""CI bootstrap theo ảnh cho grounding (R@1, R@n theo kiểu prompt), từ file --dump của eval_grounding.py. Chỉ cần CPU.

    python scripts/vifood54/grounding_ci.py --dump g_test.jsonl [--dump g2.jsonl ...] --baseline B1_EN \\
        --out grounding_data/vifood54/EVAL_GROUNDING_CI.md

Đơn vị lấy mẫu là ẢNH (mọi entity, mọi kiểu prompt của ảnh đi cùng nhau), cùng mẫu cho mọi mô hình -> so ghép cặp.
Δ = giá trị trên toàn tập (Δ thực tế); CI 95% = phân vị 2,5–97,5 của Δ bootstrap.
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

KINDS = ['names', 'L1', 'L2', 'L2_taste']


def load(paths: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """-> {mô hình: {kind: mảng (n_img, 3) tổng [hit1, found, n_gt, n_entity] theo ảnh}}."""
    rows = [json.loads(l) for p in paths for l in open(p, encoding='utf-8') if l.strip()]
    n_img = max(r['img'] for r in rows) + 1
    out: dict[str, dict[str, np.ndarray]] = collections.defaultdict(dict)
    for r in rows:
        m = out[r['model']]
        if r['kind'] not in m:
            m[r['kind']] = np.zeros((n_img, 4))
        m[r['kind']][r['img']] += (r['hit1'], r['found'], r['n_gt'], 1)
    for m, d in out.items():  # cùng tập ảnh / entity giữa các mô hình mới so ghép cặp được
        for k, a in d.items():
            ref = next(iter(out.values()))[k]
            if not np.array_equal(a[:, 3], ref[:, 3]):
                raise SystemExit(f'!! {m}/{k}: số entity theo ảnh khác mô hình đầu tiên (khác tập test / --limit?)')
    return out


def metrics(a: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """a: (n_img, 4); w: (B, n_img) số lần ảnh được chọn. -> R@1, R@n (vô hướng hoặc (B,))."""
    if w is None:
        s = a.sum(0)
        return s[0] / s[3], s[1] / s[2]
    s = w @ a
    return s[:, 0] / s[:, 3], s[:, 1] / s[:, 2]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--dump', action='append', required=True)
    p.add_argument('--baseline', default=None)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    data = load(a.dump)
    models = list(data)
    ref = a.baseline or models[0]
    if ref not in data:
        raise SystemExit(f'!! --baseline {ref} không có trong dump: {models}')
    n_img = next(iter(data[ref].values())).shape[0]
    rng = np.random.default_rng(a.seed)
    w = np.stack([np.bincount(rng.integers(0, n_img, n_img), minlength=n_img) for _ in range(a.bootstrap)]).astype(float)
    kinds = [k for k in KINDS if k in data[ref]]
    L = [f'# CI grounding theo ảnh ({n_img} ảnh, bootstrap {a.bootstrap}, seed {a.seed})', '',
         'Mỗi ô: giá trị trên toàn tập (CI 95% phân vị). Δ = mô hình − mốc trên toàn tập; CI của Δ lấy trên cùng các mẫu ảnh.', '']
    for metric_i, metric in enumerate(['R@1', 'R@n']):
        L += [f'## {metric}', '', '| Mô hình | ' + ' | '.join(kinds) + ' |', '|---|' + '---|' * len(kinds)]
        for m in models:
            cells = []
            for k in kinds:
                v = metrics(data[m][k])[metric_i]
                b = metrics(data[m][k], w)[metric_i]
                lo, hi = np.percentile(b, [2.5, 97.5])
                cells.append(f'{v:.3f} ({lo:.3f}–{hi:.3f})')
            L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        L += ['', f'### Δ {metric} so với `{ref}`', '', '| Mô hình | ' + ' | '.join(kinds) + ' |', '|---|' + '---|' * len(kinds)]
        for m in models:
            if m == ref:
                continue
            cells = []
            for k in kinds:
                d = metrics(data[m][k])[metric_i] - metrics(data[ref][k])[metric_i]
                db = metrics(data[m][k], w)[metric_i] - metrics(data[ref][k], w)[metric_i]
                lo, hi = np.percentile(db, [2.5, 97.5])
                mark = ' ✓' if lo > 0 or hi < 0 else ''
                cells.append(f'{d:+.3f} ({lo:+.3f}…{hi:+.3f}){mark}')
            L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        L.append('')
    # hiệu ứng cụm hương vị (L2_taste − L2) trong cùng mô hình
    if 'L2' in kinds and 'L2_taste' in kinds:
        L += ['## Cụm hương vị: L2_taste − L2 (cùng mô hình, R@1)', '', '| Mô hình | Δ (CI 95%) |', '|---|---|']
        for m in models:
            d = metrics(data[m]['L2_taste'])[0] - metrics(data[m]['L2'])[0]
            db = metrics(data[m]['L2_taste'], w)[0] - metrics(data[m]['L2'], w)[0]
            lo, hi = np.percentile(db, [2.5, 97.5])
            L.append(f'| {m} | {d:+.3f} ({lo:+.3f}…{hi:+.3f}) |')
    L.append('\n✓ = CI của Δ không chứa 0.')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
