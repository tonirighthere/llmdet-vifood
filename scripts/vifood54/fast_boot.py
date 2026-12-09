"""Bootstrap theo ảnh cho AP kiểu COCO, nhanh (~100 lần so với dựng lại COCOeval mỗi mẫu).

Ý tưởng: COCOeval.evaluate() ghép box theo từng cặp (ảnh, lớp) và không phụ thuộc ảnh khác, nên chạy MỘT lần trên tập
gốc. Một mẫu bootstrap (ảnh lấy có hoàn lại) chỉ cần nối lại kết quả ghép của các ảnh được chọn theo đúng thứ tự mẫu
rồi làm bước accumulate (sắp điểm, cộng dồn TP/FP, nội suy precision 101 điểm). Kết quả trùng khớp với cách chậm.
"""
from __future__ import annotations

import contextlib
import io
from typing import Optional

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class CocoBoot:
    """AP từng lớp (IoU .50:.95, area all, maxDet 100) trên tập gốc hoặc trên một mẫu ảnh bất kỳ."""

    def __init__(self, gt: COCO, dets: list[dict]):
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(dets) if dets else COCO(), 'bbox')
            ev.evaluate()
        p = ev.params
        self.cat_ids: list[int] = list(p.catIds)
        self.img_ids: list[int] = list(p.imgIds)
        self.rec_thrs = p.recThrs
        self.n_t = len(p.iouThrs)
        n_a, n_i, max_det = len(p.areaRng), len(p.imgIds), p.maxDets[-1]
        # theo lớp: danh sách theo ảnh (điểm (d,), khớp (T,d), bỏ qua (T,d), số GT không bỏ qua)
        self.per: list[list[Optional[tuple[np.ndarray, np.ndarray, np.ndarray, int]]]] = []
        for k in range(len(self.cat_ids)):
            row = []
            for i in range(n_i):
                e = ev.evalImgs[k * n_a * n_i + i]  # a = 0: area 'all'
                if e is None:
                    row.append(None)
                    continue
                row.append((np.asarray(e['dtScores'][:max_det], dtype=np.float64),
                            np.asarray(e['dtMatches'][:, :max_det]) > 0,
                            np.asarray(e['dtIgnore'][:, :max_det]).astype(bool),
                            int(np.count_nonzero(np.asarray(e['gtIgnore']) == 0))))
            self.per.append(row)

    def _ap(self, k: int, idx: np.ndarray) -> float:
        es = [self.per[k][i] for i in idx]
        es = [e for e in es if e is not None]
        npig = sum(e[3] for e in es)
        if npig == 0:
            return float('nan')  # lớp không có GT trong mẫu -> bị loại như COCO (-1)
        if not es or sum(len(e[0]) for e in es) == 0:
            return 0.0
        sc = np.concatenate([e[0] for e in es])
        order = np.argsort(-sc, kind='mergesort')
        dtm = np.concatenate([e[1] for e in es], axis=1)[:, order]
        dig = np.concatenate([e[2] for e in es], axis=1)[:, order]
        tp = np.cumsum(dtm & ~dig, axis=1, dtype=np.float64)
        fp = np.cumsum(~dtm & ~dig, axis=1, dtype=np.float64)
        q_all = np.zeros((self.n_t, len(self.rec_thrs)))
        for t in range(self.n_t):
            rc = tp[t] / npig
            pr = tp[t] / (fp[t] + tp[t] + np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1]  # precision đơn điệu như COCO
            ins = np.searchsorted(rc, self.rec_thrs, side='left')
            ok = ins < len(pr)
            q_all[t, ok] = pr[ins[ok]]
        return float(q_all.mean())

    def ap_per_cat(self, idx: Optional[np.ndarray] = None) -> np.ndarray:
        """idx: chỉ số ảnh (theo self.img_ids) của mẫu, có lặp; None = tập gốc. -> (K,) AP, nan = lớp không có GT."""
        if idx is None:
            idx = np.arange(len(self.img_ids))
        return np.array([self._ap(k, idx) for k in range(len(self.cat_ids))])

    def mean_ap(self, aps: np.ndarray, cats: Optional[list[int]] = None) -> float:
        sel = aps if cats is None else aps[[self.cat_ids.index(c) for c in cats]]
        return float(np.nanmean(sel)) if np.isfinite(sel).any() else float('nan')


def make_picks(n_img: int, n: int, seed: int) -> np.ndarray:
    """(n, n_img) chỉ số ảnh lấy có hoàn lại; cùng seed -> cùng mẫu cho mọi mô hình (so ghép cặp)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_img, size=(n, n_img))


def boot_aps(cb: CocoBoot, picks: np.ndarray) -> np.ndarray:
    """(n, K) AP từng lớp trên từng mẫu."""
    return np.stack([cb.ap_per_cat(p) for p in picks])


def paired_summary(point_a: float, point_b: float, boot_a: np.ndarray, boot_b: np.ndarray) -> dict[str, float]:
    """Δ = a − b: Δ thực tế trên tập gốc + CI 95% phân vị của Δ bootstrap + P(Δ>0)."""
    d = boot_a - boot_b
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {'delta': point_a - point_b, 'lo': float(lo), 'hi': float(hi), 'p_pos': float(np.nanmean(d > 0))}
