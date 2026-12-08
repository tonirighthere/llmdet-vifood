#!/usr/bin/env python3
"""
Các phép đo còn chờ của báo cáo v2.3, CHỈ CẦN CPU (không train, không chạy detector): đọc preds.pkl đã có.

  T1  B0-LLMDet tách AP_base / AP_novel (giao thức OV 46/8)                   -> ov_night/EVAL_OV_EN_b0llmdet.md   (~1 phút)
  T2  CI ghép cặp B1-EN-lr − B1-EN (bootstrap 1000)                           -> EVAL_CI_B1_EN_lr_vs_B1_EN.md       (~30-60 phút, 8 tiến trình)
  T3  CI ghép cặp OV-S1P-EN-lr so với trần B1-EN-lr* (AP_novel/AP_base, 300)  -> ov_night/EVAL_CI_OV_S1P_EN_lr_vs_tran.md (~1-2 giờ)

Chạy từ gốc repo (Windows PowerShell hoặc Linux):
    python scripts/vifood54/run_pending_cpu.py --check            # chỉ kiểm tra đủ file chưa
    python scripts/vifood54/run_pending_cpu.py                    # chạy T1, T2, T3 (bỏ qua task đã có file kết quả)
    python scripts/vifood54/run_pending_cpu.py --only T1 --force
    python scripts/vifood54/run_pending_cpu.py --b1-lr <đường dẫn preds.pkl của B1-EN-lr> --ov-s1p-lr <...>
Cần: numpy, pycocotools (pip install numpy pycocotools).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
D = os.path.join(ROOT, 'grounding_data', 'vifood54')
W = os.path.join(ROOT, 'llmdet_vietnamese_food', 'work_dirs')
GT = os.path.join(D, 'annotations_en', 'instances_test.json')
OVC = os.path.join(D, 'annotations_ov_en', 'ov_classes.json')
S = os.path.join(ROOT, 'scripts', 'vifood54')


@dataclass
class Task:
    name: str
    desc: str
    inputs: list[str]
    out: str
    cmd: list[str]


def preds(dirname: str) -> str:
    return os.path.join(W, dirname, 'preds.pkl')


def build_tasks(a: argparse.Namespace) -> list[Task]:
    py = sys.executable
    t1_out = os.path.join(D, 'ov_night', 'EVAL_OV_EN_b0llmdet.md')
    t2_out = os.path.join(D, 'EVAL_CI_B1_EN_lr_vs_B1_EN.md')
    t3_out = os.path.join(D, 'ov_night', 'EVAL_CI_OV_S1P_EN_lr_vs_tran.md')
    return [
        Task('T1', 'B0-LLMDet: AP_base / AP_novel', [GT, OVC, a.b0, a.b0_llmdet], t1_out,
             [py, os.path.join(S, 'eval_ov.py'), '--gt', GT, '--ov', OVC,
              '--pred', f'B0_EN={a.b0}', '--pred', f'B0_LLMDet_EN={a.b0_llmdet}', '--out', t1_out]),
        Task('T2', 'CI: B1-EN-lr − B1-EN', [GT, a.b1, a.b1_lr], t2_out,
             [py, os.path.join(S, 'analyze_eval.py'), '--gt', GT,
              '--pred', f'B1_EN={a.b1}', '--pred', f'B1_EN_lr={a.b1_lr}', '--baseline', 'B1_EN',
              '--bootstrap', str(a.boot_closed), '--workers', str(a.workers), '--out', t2_out]),
        Task('T3', 'CI: OV-S1P-EN-lr so với trần B1-EN-lr*', [GT, OVC, a.ov_s1p_lr, a.b1_lr], t3_out,
             [py, os.path.join(S, 'eval_ov.py'), '--gt', GT, '--ov', OVC,
              '--pred', f'OV_S1P_EN_lr={a.ov_s1p_lr}', '--pred', f'B1_EN_lr*={a.b1_lr}',
              '--baseline', 'OV_S1P_EN_lr', '--bootstrap', str(a.boot_ov), '--out', t3_out]),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--b0', default=preds('vifood54_ov_en_test_b0'), help='preds MM-GDINO zero-shot (54 tên EN)')
    p.add_argument('--b0-llmdet', default=preds('vifood54_en_test_b0_llmdet'))
    p.add_argument('--b1', default=preds('vifood54_en_test_b1'))
    p.add_argument('--b1-lr', default=preds('vifood54_en_test_b1_lrfix'), help='preds B1-EN-lr (iter 10000)')
    p.add_argument('--ov-s1p-lr', default=preds('vifood54_ov_en_test_s1p_lr'), help='preds OV-S1P-EN-lr (iter 14000)')
    p.add_argument('--boot-closed', type=int, default=1000)
    p.add_argument('--boot-ov', type=int, default=300)
    p.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    p.add_argument('--only', nargs='+', choices=['T1', 'T2', 'T3'])
    p.add_argument('--force', action='store_true', help='chạy lại cả khi đã có file kết quả')
    p.add_argument('--check', action='store_true', help='chỉ kiểm tra file đầu vào')
    a = p.parse_args()

    tasks = [t for t in build_tasks(a) if not a.only or t.name in a.only]
    missing = sorted({f for t in tasks for f in t.inputs if not os.path.isfile(f)})
    for t in tasks:
        state = 'ĐÃ CÓ' if os.path.isfile(t.out) else 'chưa'
        print(f'[{t.name}] {t.desc}: kết quả {state} -> {os.path.relpath(t.out, ROOT)}')
    if missing:
        print('\nTHIẾU FILE (lấy từ server 191, giữ đúng đường dẫn tương đối, hoặc truyền --b1-lr/--ov-s1p-lr ...):')
        for f in missing:
            print('  ', os.path.relpath(f, ROOT))
    if a.check or missing:
        sys.exit(0 if not missing else 1)

    for t in tasks:
        if os.path.isfile(t.out) and not a.force:
            print(f'[{t.name}] bỏ qua (đã có, dùng --force để chạy lại)')
            continue
        os.makedirs(os.path.dirname(t.out), exist_ok=True)
        print(f'\n[{t.name}] {t.desc}\n  ' + ' '.join(t.cmd), flush=True)
        t0 = time.time()
        r = subprocess.run(t.cmd, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f'!! {t.name} lỗi (mã {r.returncode})')
        print(f'[{t.name}] xong sau {(time.time() - t0) / 60:.1f} phút -> {os.path.relpath(t.out, ROOT)}')
    print('\nXONG. Gửi các file .md ở trên để cập nhật báo cáo.')


if __name__ == '__main__':
    main()
