#!/usr/bin/env python3
"""Kiểm thử CPU cho pseudo-box / lọc trùng / chuyển nhãn YOLO.   python scripts/vifood54/weak/test_weak.py"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'baselines'))
from build_weak_set import dhash, hamming_min  # noqa: E402
from make_pseudo_boxes import Params, cluster_preds, contain_frac, iou_matrix, match_stats, select_pseudo  # noqa: E402

B = lambda *v: np.array(v, dtype=np.float64)  # noqa: E731


def test_iou() -> None:
    m = iou_matrix(B([0, 0, 10, 10], [20, 20, 30, 30]), B([0, 0, 10, 10], [5, 0, 15, 10]))
    assert m.shape == (2, 2)
    assert abs(m[0, 0] - 1) < 1e-9 and abs(m[0, 1] - 50 / 150) < 1e-9 and m[1, 0] == 0
    assert iou_matrix(np.zeros((0, 4)), B([0, 0, 1, 1])).shape == (0, 1)


def test_cluster_keeps_label_scores() -> None:
    # cùng một đĩa được dự đoán 2 tên khác nhau -> 1 cụm, nhớ điểm từng tên
    cs = cluster_preds(B([0, 0, 100, 100], [2, 2, 101, 99], [200, 200, 300, 300]),
                       np.array([0.6, 0.4, 0.3]), np.array([1, 9, 5]), 0.5)
    assert len(cs) == 2 and cs[0].score == 0.6 and cs[0].label_score == {1: 0.6, 9: 0.4}


def test_select_excludes_known_base() -> None:
    prm = Params()
    boxes = B([0, 0, 100, 100], [200, 0, 300, 100], [0, 200, 100, 300])
    scores = np.array([0.9, 0.5, 0.2])
    labels = np.array([3, 3, 3])          # nhãn detector không được tin
    known = B([0, 0, 100, 100])           # box base người vẽ trùng cụm điểm cao nhất
    sel, pb, st = select_pseudo(boxes, scores, labels, known, [9], {3}, prm)
    assert st == 'ok' and pb == []
    assert len(sel) == 1 and sel[0][1] == 9 and np.allclose(sel[0][0], [200, 0, 300, 100])  # 0.2 < max(0.25, 0.3)


def test_select_multi_instance_and_min_top() -> None:
    prm = Params()
    boxes = B([0, 0, 100, 100], [200, 0, 300, 100], [0, 200, 100, 300])
    sel, _, _ = select_pseudo(boxes, np.array([0.8, 0.7, 0.3]), np.zeros(3, int), np.zeros((0, 4)), [9], set(), prm)
    assert [round(s, 1) for _, _, s in sel] == [0.8, 0.7]            # 0.3 < 0.6 x 0.8
    sel, _, st = select_pseudo(boxes, np.array([0.08, 0.07, 0.06]), np.zeros(3, int), None, [9], set(), prm)
    assert sel == [] and 'min_top' in st


def test_select_multi_label() -> None:
    prm = Params()
    boxes = B([0, 0, 100, 100], [200, 0, 300, 100])
    sel, _, _ = select_pseudo(boxes, np.array([0.5, 0.4]), np.array([21, 27]), np.zeros((0, 4)), [21, 27], set(), prm)
    got = {l: tuple(b) for b, l, _ in sel}
    assert got == {21: (0, 0, 100, 100), 27: (200, 0, 300, 100)}


def test_select_folder_pseudo_base() -> None:
    prm = Params()
    # ảnh crawl "bánh pía": cụm lớn nhất bị detector gọi nhầm tên base nhưng vẫn là món đích; chén nước chấm tự tin -> base
    boxes = B([100, 100, 300, 300], [400, 50, 600, 200], [10, 300, 120, 460])
    sel, pb, st = select_pseudo(boxes, np.array([0.7, 0.5, 0.1]), np.array([12, 49, 3]), None, [9], {12, 49, 3}, prm)
    assert st == 'ok' and [(tuple(b), l) for b, l, _ in sel] == [((100, 100, 300, 300), 9)]
    assert [l for _, l, _ in pb] == [49]


def test_match_stats() -> None:
    tp, cov, ious = match_stats([(B(0, 0, 10, 10), 9), (B(50, 50, 60, 60), 9)], [(B(1, 1, 10, 10), 9), (B(0, 0, 9, 9), 3)])
    assert tp == 1 and cov == 1 and ious[0] > 0.8


def test_dhash_dup() -> None:
    from PIL import Image
    rng = np.random.default_rng(0)
    a = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        Image.fromarray(a).save(os.path.join(d, 'a.png'))
        Image.fromarray(a).resize((128, 128)).save(os.path.join(d, 'a_big.jpg'), quality=85)  # cùng ảnh, khác cỡ/nén
        Image.fromarray(255 - a).save(os.path.join(d, 'b.png'))
        h = [dhash(os.path.join(d, f)) for f in ('a.png', 'a_big.jpg', 'b.png')]
    q = np.array(h[1:], dtype=np.uint64)
    dmin, _ = hamming_min(q, np.array(h[:1], dtype=np.uint64))
    assert dmin[0] <= 6 < dmin[1], dmin


def test_yolo_line() -> None:
    from make_yolo_data import yolo_line
    assert yolo_line(3, [100, 50, 300, 250], 400, 500) == '3 0.500000 0.300000 0.500000 0.400000'
    assert yolo_line(0, [-5, -5, 50, 50], 100, 100).startswith('0 0.250000 0.250000 0.500000')


def test_select_siglip() -> None:
    # 3 cụm: A (điểm 0.6, SigLIP nói lớp 7), B (0.5, SigLIP top-1 = 3 = nhãn ảnh), C (0.4, top-1 = 3, nằm trong B)
    # D (0.3, top-1 = 3, tách biệt). Nhãn ảnh = 3 -> A bị loại (3 không trong top-1 khi sig_topk=1), chọn B, thêm D, bỏ C.
    boxes = np.array([[0, 0, 50, 50], [100, 100, 200, 200], [110, 110, 150, 150], [300, 300, 360, 360]], float)
    scores = np.array([0.6, 0.5, 0.4, 0.3])
    labels = np.array([7, 3, 3, 3])
    P = np.full((4, 10), 0.01)
    P[0, 7] = 0.9; P[1, 3] = 0.8; P[2, 3] = 0.7; P[3, 3] = 0.6
    lut = {tuple(b): P[i] for i, b in enumerate(boxes)}
    sig = lambda cands: np.stack([lut[tuple(c.box)] for c in cands])
    prm = Params(sig_topk=1, abs_thr=0.25)
    sel, _, st = select_pseudo(boxes, scores, labels, np.zeros((0, 4)), [3], set(range(10)) - {3}, prm, sig=sig)
    got = sorted(tuple(b) for b, _, _ in sel)
    assert st == 'ok' and got == [(100, 100, 200, 200), (300, 300, 360, 360)], (st, got)
    assert all(l == 3 for _, l, _ in sel)
    assert abs(contain_frac(boxes[1], boxes[2]) - 1.0) < 1e-9
    # SigLIP không xếp nhãn ảnh vào top-k của cụm nào -> bỏ ảnh
    sel, _, st = select_pseudo(boxes[:1], scores[:1], labels[:1], np.zeros((0, 4)), [3], set(), prm, sig=sig)
    assert sel == [] and 'SigLIP' in st


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k)
