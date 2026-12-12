#!/usr/bin/env python3
"""Kiểm tra demo không cần giao diện (A2 + smoke test), chạy trên máy có GPU sau setup_colab.sh (NEED_SIGLIP=1):

    python scripts/vifood54/bench_demo.py --n 30 --out <RES>/logs/BENCH_DEMO.md

1. Nạp đúng các mô hình mà app dùng (vifood54_core.MODELS / OV_MODELS), báo checkpoint nào có / thiếu.
2. Độ trễ + VRAM đỉnh: detector tập đóng (prompt 54 lớp), detector OV, OV + SigLIP (detect_ov, như tab "Món mới").
3. Luồng chính không Gemini: 6 ảnh ví dụ, khoanh theo caption đã lưu -> so tên món tìm được với nhãn ảnh.
4. Đường dự phòng khi không có khóa Gemini (describe() phải trả lỗi, không treo).
Không gọi Gemini, không ghi gì vào work_dirs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLM = os.path.join(ROOT, 'llmdet_vietnamese_food')
sys.path.insert(0, LLM)
os.chdir(LLM)  # config dùng đường dẫn tương đối như khi chạy app
from mmengine.registry import init_default_scope  # noqa: E402

init_default_scope('mmdet')
import vifood54_core as core  # noqa: E402


def smi_used_mib() -> int:
    """VRAM cả GPU theo nvidia-smi (gồm CUDA context), MiB."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return -1


def mib(x: int) -> int:
    return int(x / 2 ** 20)


def find_model(prefix: str, table: dict[str, Any]) -> str:
    hits = [k for k in table if k.startswith(prefix)]
    if not hits:
        raise SystemExit(f'!! không có mô hình "{prefix}" (thiếu checkpoint?). Có: {list(table)}')
    return hits[0]


def bench(fn: Callable[[np.ndarray], Any], imgs: list[np.ndarray], warm: int = 2) -> tuple[float, float, int]:
    """-> (trung vị ms/ảnh, p90 ms/ảnh, VRAM đỉnh torch MiB) sau `warm` ảnh khởi động."""
    for im in imgs[:warm]:
        fn(im)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for im in imgs:
        t0 = time.perf_counter()
        fn(im)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90)), mib(torch.cuda.max_memory_allocated())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30, help='số ảnh test để đo')
    ap.add_argument('--closed', default='B3b-EN-lr')
    ap.add_argument('--ov', default='OV-S1P-EN-lr')
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('!! cần GPU')
    L: list[str] = [f'# Kiểm tra demo (bench_demo.py) — GPU {torch.cuda.get_device_name(0)}', '']

    # 1. checkpoint
    L += ['## 1. Checkpoint app thấy trên máy này', '', '| Mô hình | có file | checkpoint |', '|---|---|---|']
    for k, v in {**core._ALL_MODELS, **core._ALL_OV_MODELS}.items():
        L.append(f"| {k} | {'✓' if os.path.exists(v['ckpt']) else '✗'} | {os.path.relpath(v['ckpt'], ROOT)} |")
    L += ['', f'Mặc định tab chính: **{next(iter(core.MODELS))}**; tab Món mới: **{next(iter(core.OV_MODELS), "—")}**', '']

    with open(os.path.join(ROOT, 'grounding_data/vifood54/annotations_en/instances_test.json')) as f:
        files = [i['file_name'] for i in sorted(json.load(f)['images'], key=lambda i: i['id'])][:a.n]
    imgs = [np.array(Image.open(os.path.join(ROOT, fn)).convert('RGB')) for fn in files]

    # 2. độ trễ + VRAM
    mc, mo = find_model(a.closed, core.MODELS), find_model(a.ov, core.OV_MODELS)
    base = smi_used_mib()
    rows = []
    torch.cuda.reset_peak_memory_stats()
    core.load_model(mc)
    rows.append((f'Detector tập đóng {mc.split(":")[0]} (prompt 54 lớp)',
                 *bench(lambda im: core.detect(im, mc, a.thr), imgs), smi_used_mib()))
    core.load_model(mo)
    rows.append((f'Detector OV {mo.split(":")[0]} (prompt 54 lớp)',
                 *bench(lambda im: core.detect(im, mo, a.thr), imgs), smi_used_mib()))
    alloc0 = torch.cuda.memory_allocated()
    core.load_siglip()
    sig_w = mib(torch.cuda.memory_allocated() - alloc0)
    rows.append(('OV + SigLIP chấm lại tên (detect_ov, 40 vùng/ảnh)',
                 *bench(lambda im: core.detect_ov(im, mo, a.thr), imgs), smi_used_mib()))
    L += [f'## 2. Độ trễ và VRAM ({len(imgs)} ảnh test, sau 2 ảnh khởi động, ngưỡng {a.thr})', '',
          '| Bước | trung vị ms/ảnh | p90 ms/ảnh | VRAM đỉnh torch (MiB) | nvidia-smi sau bước (MiB) |',
          '|---|---|---|---|---|']
    L += [f'| {r[0]} | {r[1]:.0f} | {r[2]:.0f} | {r[3]} | {r[4]} |' for r in rows]
    L += ['', f'- nvidia-smi trước khi nạp mô hình: {base} MiB (gồm CUDA context)',
          f'- Trọng số SigLIP so400m fp16 trên GPU: **{sig_w} MiB**; SigLIP thêm vào độ trễ OV: '
          f'**{rows[2][1] - rows[1][1]:.0f} ms/ảnh** (trung vị)', '']

    # 3. luồng chính theo caption, không Gemini
    with open(os.path.join(LLM, 'demo_examples_vifood54.json'), encoding='utf-8') as f:
        ex = json.load(f)
    L += [f'## 3. Luồng chính không Gemini ({mc.split(":")[0]}, khoanh theo caption đã lưu)', '',
          '| ảnh | nhãn | tìm được (≥ ngưỡng) | thiếu | thừa | ms |', '|---|---|---|---|---|---|']
    ok = 0
    for fn, classes, cap in ex:
        im = np.array(Image.open(os.path.join(ROOT, fn)).convert('RGB'))
        t0 = time.perf_counter()
        _, items = core.ground(im, mc, cap, a.thr)
        ms = (time.perf_counter() - t0) * 1000
        found = {i['name'] for i in items if i['score'] >= a.thr}
        miss, extra = set(classes) - found, found - set(classes)
        ok += not miss and not extra
        L.append(f"| {os.path.basename(fn)[:28]} | {', '.join(classes)} | {', '.join(sorted(found)) or '—'} | "
                 f"{', '.join(sorted(miss)) or '—'} | {', '.join(sorted(extra)) or '—'} | {ms:.0f} |")
    L += ['', f'Đúng bộ món: **{ok}/{len(ex)}** ảnh (ảnh ví dụ được chọn sẵn, không đại diện độ chính xác chung).', '']

    # 4. dự phòng khi không có khóa
    import vifood54_vlm as vlm
    saved = {k: os.environ.pop(k) for k in ('GEMINI_API_KEY', 'GOOGLE_API_KEY') if k in os.environ}
    t0 = time.perf_counter()
    r = vlm.describe(imgs[0]) if vlm.load_api_key() is None else {'error': '(máy có file khóa .env/.gemini_key: bỏ qua)'}
    os.environ.update(saved)
    fb = core.detect(imgs[0], mc, a.thr)
    L += ['## 4. Dự phòng khi Gemini không dùng được', '',
          f"- describe() trả lỗi sau {(time.perf_counter() - t0) * 1000:.0f} ms: `{r['error']}`",
          f'- detector prompt 54 lớp vẫn chạy: {len(fb)} box trên ảnh đầu', '']

    text = '\n'.join(L)
    print(text)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
