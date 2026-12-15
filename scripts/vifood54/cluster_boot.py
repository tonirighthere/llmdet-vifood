"""Bootstrap cụm theo nhóm ảnh gốc + đối chiếu fast_boot với COCOeval đầy đủ (nhận xét đợt 2, mục II.1–II.2).

Nhóm ảnh = trường 'group' trong annotations/split_manifest.json (cùng ảnh gốc Roboflow hoặc gần trùng dHash ≤ 4; cả
nhóm luôn nằm chung một split). Bootstrap cụm: lấy có hoàn lại các NHÓM của tập test rồi lấy mọi ảnh trong nhóm;
bootstrap ảnh: lấy có hoàn lại từng ảnh (cách đang dùng trong báo cáo). Cả hai dùng cùng mẫu cho mọi mô hình (so ghép cặp).
  python scripts/vifood54/cluster_boot.py --n 1000 --out grounding_data/vifood54/EVAL_CLUSTER_BOOT.md [--extra TÊN=preds.pkl ...]
"""
from __future__ import annotations
import argparse, collections, contextlib, io, json, os, pickle, sys, time
import multiprocessing as mp
import numpy as np
from pycocotools.coco import COCO
sys.path.insert(0, os.path.dirname(__file__))
import analyze_eval as ae
from fast_boot import CocoBoot, make_picks

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
W = R + '/llmdet_vietnamese_food/work_dirs/'
GT = R + '/grounding_data/vifood54/annotations_en/instances_test.json'
NOVEL = json.load(open(R + '/grounding_data/vifood54/annotations_ov_en/ov_classes.json'))['novel_ids']
VLM_CACHE = R + '/grounding_data/vifood54/vlm_prompt_test_full.jsonl'

MODELS = {  # tên: (nguồn, tập GT)
    'B0-MMGDINO-EN': ('vifood54_en_test_b0_mmgdino', 'full'), 'B0-LLMDet-EN': ('vifood54_en_test_b0_llmdet', 'full'),
    'B1 (VI)': ('vifood54_v2_test_b1_v2', 'full'), 'B1-EN': ('vifood54_en_test_b1', 'full'),
    'B1-L-EN': ('vifood54_en_test_b1_llmdet', 'full'), 'B3b-EN': ('vifood54_en_test_b3b', 'full'),
    'B3b-EN-lr': ('vifood54_en_test_b3b_lrfix', 'full'), 'B5b-fl-lr': ('vifood54_en_test_b5v2bfllr_best', 'full'),
    'B1-EN-lr@10k': ('vifood54_en_test_b1_lr', 'full'),
    'OV-S1-EN': ('vifood54_ov_en_test_s1', 'full'), 'OV-S1P-EN': ('vifood54_ov_en_test_s1p', 'full'),
    'OV-S1P-EN s2': ('vifood54_ov_en_test_s1p_s2', 'full'), 'OV-S1P-gốc-EN': ('vifood54_ov_en_test_s1p_goc', 'full'),
    'OV-W-EN': ('vifood54_ov_en_test_w', 'full'),
    'OV-S1-EN-lr': ('vifood54_ov_en_test_s1_lr', 'full'), 'OV-S1P-EN-lr': ('vifood54_ov_en_test_s1p_lr', 'full'),
    'VLM B3b-EN-lr full54': ('vlm:b3blr:full54', 'vlm'), 'VLM B3b-EN-lr vlm+map+kh': ('vlm:b3blr:vlm+map+kh', 'vlm'),
    'VLM B3b-EN full54': ('vlm:b3ben:full54', 'vlm'), 'VLM B3b-EN vlm+map+kh': ('vlm:b3ben:vlm+map+kh', 'vlm'),
    'VLM B1-EN-lr@10k full54': ('vlm:b1lr10k:full54', 'vlm'), 'VLM B1-EN-lr@10k vlm+map+kh': ('vlm:b1lr10k:vlm+map+kh', 'vlm'),
}
COMPS = [  # (nhóm, A, B, độ đo)
    ('Ngôn ngữ prompt', 'B1-EN', 'B1 (VI)', 'map'),
    ('Zero-shot: khởi tạo LLMDet', 'B0-LLMDet-EN', 'B0-MMGDINO-EN', 'map'),
    ('Khởi tạo LLMDet khi huấn luyện', 'B1-L-EN', 'B1-EN', 'map'),
    ('Caption (lr cũ)', 'B3b-EN', 'B1-EN', 'map'),
    ('Learning rate', 'B3b-EN-lr', 'B3b-EN', 'map'),
    ('Nhánh LLM (lr đúng)', 'B5b-fl-lr', 'B3b-EN-lr', 'map'),
    ('Pseudo-box (lr cũ)', 'OV-S1P-EN', 'OV-S1-EN', 'novel'),
    ('Pseudo-box (lr cũ)', 'OV-S1P-EN', 'OV-S1-EN', 'base'),
    ('Tên novel qua caption', 'OV-W-EN', 'OV-S1-EN', 'novel'),
    ('Lọc SigLIP (lr cũ)', 'OV-S1P-gốc-EN', 'OV-S1P-EN', 'novel'),
    ('Seed (lr cũ)', 'OV-S1P-EN s2', 'OV-S1P-EN', 'novel'),
    ('Pseudo-box (lr đúng)', 'OV-S1P-EN-lr', 'OV-S1-EN-lr', 'novel'),
    ('Pseudo-box (lr đúng)', 'OV-S1P-EN-lr', 'OV-S1-EN-lr', 'base'),
    ('Chọn prompt bằng VLM (414 ảnh)', 'VLM B3b-EN-lr vlm+map+kh', 'VLM B3b-EN-lr full54', 'map'),
    ('Chọn prompt bằng VLM (414 ảnh)', 'VLM B3b-EN vlm+map+kh', 'VLM B3b-EN full54', 'map'),
    ('Chọn prompt bằng VLM (414 ảnh)', 'VLM B1-EN-lr@10k vlm+map+kh', 'VLM B1-EN-lr@10k full54', 'map'),
]
_G = {}


def gts():
    with contextlib.redirect_stdout(io.StringIO()):
        full = COCO(GT)
    cache = {json.loads(l)['file_name'] for l in open(VLM_CACHE, encoding='utf-8') if not json.loads(l).get('error')}
    imgs = [im for im in full.loadImgs(sorted(full.getImgIds())) if im['file_name'] in cache]
    keep = {im['id'] for im in imgs}
    sub = COCO(); sub.dataset = {'images': imgs, 'categories': full.dataset['categories'],
                                 'annotations': [a for a in full.dataset['annotations'] if a['image_id'] in keep]}
    with contextlib.redirect_stdout(io.StringIO()):
        sub.createIndex()
    return {'full': full, 'vlm': sub}


def load(src):
    if src.startswith('vlm:'):
        _, f, k = src.split(':'); return pickle.load(open(W + f'vifood54_vlm_414/{f}.pkl', 'rb'))[k]
    return ae.load_dets(src if src.endswith(('.pkl', '.json')) else W + src + '/preds.pkl')


def picks_for(gt, n):
    man = json.load(open(R + '/grounding_data/vifood54/annotations/split_manifest.json'))
    ids = sorted(gt.getImgIds()); grp = [man[gt.imgs[i]['file_name']]['group'] for i in ids]
    members = collections.defaultdict(list)
    for k, g in enumerate(grp): members[g].append(k)
    groups = list(members.values())
    img = make_picks(len(ids), n, 0)
    rng = np.random.default_rng(1)
    clu = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]
    return img, clu, len(groups)


def work(name):
    src, g = _G['models'][name]
    gt = _G['gts'][g]; cb = CocoBoot(gt, load(src))
    img, clu, _ = _G['picks'][g]
    pt = cb.ap_per_cat()
    bi = np.stack([cb.ap_per_cat(p) for p in img]); bc = np.stack([cb.ap_per_cat(p) for p in clu])
    return name, cb.cat_ids, pt, bi, bc


def metric(cat_ids, aps, m):
    if m == 'map': sel = list(range(len(cat_ids)))
    elif m == 'novel7':  # 7 lớp novel, bỏ cơm tấm (id 27) — phân tích riêng lớp cơm tấm
        sel = [k for k, c in enumerate(cat_ids) if c in set(NOVEL) and c != 27]
    else:
        nov = set(NOVEL); sel = [k for k, c in enumerate(cat_ids) if (c in nov) == (m == 'novel')]
    a = aps[..., sel]
    with np.errstate(all='ignore'):
        return np.nanmean(a, axis=-1)


def check_fast_vs_slow(gtall, names, n_s):
    """mAP COCOeval đầy đủ (dựng lại cho từng mẫu) so với fast_boot trên cùng mẫu."""
    rows = []
    for name in names:
        src, g = MODELS[name]; gt = gtall[g]; dets = load(src)
        cb = CocoBoot(gt, dets)
        full_pt = float(ae.coco_eval(gt, dets).stats[0]); fast_pt = cb.mean_ap(cb.ap_per_cat())
        ids = sorted(gt.getImgIds()); img, clu, _ = picks_for(gt, n_s)
        by_img = collections.defaultdict(list)
        for d in dets: by_img[d['image_id']].append(d)
        ae._BOOT.update(gt=gt, by_img=by_img)
        diffs = []; t0 = time.time()
        for p in list(img) + list(clu):
            slow = ae._boot_one([ids[i] for i in p]); fast = cb.mean_ap(cb.ap_per_cat(p)); diffs.append(abs(slow - fast))
        rows.append((name, full_pt, fast_pt, len(diffs), max(diffs), time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1000); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--check', type=int, default=25)
    ap.add_argument('--extra', action='append', default=[], help='TÊN=preds.pkl (GT đủ 414 ảnh)')
    ap.add_argument('--comp', action='append', default=[], help='nhóm|A|B|map/novel/base')
    ap.add_argument('--only-extra', action='store_true')
    ap.add_argument('--dump', default='', help='ghi điểm (mAP, AP_novel, AP_base) và KTC của từng so sánh ra JSON')
    a = ap.parse_args()
    models = dict(MODELS)
    for e in a.extra: k, v = e.split('=', 1); models[k] = (v, 'full')
    comps = ([] if a.only_extra else COMPS) + [tuple(c.split('|')) for c in a.comp]
    need = sorted({x for c in comps for x in c[1:3]})
    g = gts(); _G.update(models=models, gts=g, picks={k: picks_for(v, a.n) for k, v in g.items()})
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = {r[0]: r[1:] for r in pool.imap_unordered(work, need)}
    L = ['# Bootstrap cụm theo nhóm ảnh gốc so với bootstrap theo ảnh', '',
         f'- Test: {len(g["full"].getImgIds())} ảnh, {_G["picks"]["full"][2]} nhóm ảnh gốc; mục VLM: '
         f'{len(g["vlm"].getImgIds())} ảnh, {_G["picks"]["vlm"][2]} nhóm.',
         f'- {a.n} mẫu mỗi cách, cùng mẫu cho mọi mô hình (ghép cặp). KTC 95% phân vị. Độ đo: mAP 54 lớp, AP_novel (8), AP_base (46).', '',
         '| So sánh | Độ đo | Δ (A − B) | KTC theo ảnh | KTC theo cụm | Độ rộng cụm / ảnh | Kết luận đổi? |', '|---|---|---|---|---|---|---|']
    for grp, A, B, m in comps:
        ca, pa, ia, ka = res[A]; cbb, pb, ib, kb = res[B]
        d = metric(ca, pa, m) - metric(cbb, pb, m)
        di = metric(ca, ia, m) - metric(cbb, ib, m); dc = metric(ca, ka, m) - metric(cbb, kb, m)
        li, hi = np.nanpercentile(di, [2.5, 97.5]); lc, hc = np.nanpercentile(dc, [2.5, 97.5])
        si = (li > 0) or (hi < 0); sc = (lc > 0) or (hc < 0)
        f = lambda x: f'{x:+.3f}'.replace('.', ',')
        L.append(f'| {grp}: {A} − {B} | {m} | {f(d)} | {f(li)} … {f(hi)} | {f(lc)} … {f(hc)} | '
                 f'{(hc - lc) / (hi - li):.2f}'.replace('.', ',') + f' | {"không" if si == sc else "CÓ"} |')
    if a.check:
        L += ['', '## Đối chiếu fast_boot với COCOeval đầy đủ', '',
              f'Mỗi mô hình: mAP trên tập gốc theo COCOeval và fast_boot; rồi {a.check} mẫu theo ảnh + {a.check} mẫu theo cụm, '
              'mỗi mẫu dựng lại COCOeval từ đầu (ảnh lặp được đổi id) và so với fast_boot.', '',
              '| Mô hình | mAP COCOeval | mAP fast_boot | số mẫu | sai khác lớn nhất | thời gian COCOeval (s) |', '|---|---|---|---|---|---|']
        for r in check_fast_vs_slow(g, ['B1-EN', 'B3b-EN-lr', 'OV-S1P-EN-lr', 'VLM B3b-EN-lr vlm+map+kh'], a.check):
            L.append(f'| {r[0]} | {r[1]:.6f} | {r[2]:.6f} | {r[3]} | {r[4]:.2e} | {r[5]:.0f} |')
    if a.dump:
        J = {'models': {n: {m: float(metric(res[n][0], res[n][1], m)) for m in ('map', 'novel', 'base', 'novel7')} for n in res}, 'comps': []}
        for grp, A, B, m in comps:
            ca, pa, ia, ka = res[A]; cbb, pb, ib, kb = res[B]
            di = metric(ca, ia, m) - metric(cbb, ib, m); dc = metric(ca, ka, m) - metric(cbb, kb, m)
            J['comps'].append({'grp': grp, 'A': A, 'B': B, 'm': m, 'd': float(metric(ca, pa, m) - metric(cbb, pb, m)),
                               'img': [float(x) for x in np.nanpercentile(di, [2.5, 97.5])], 'clu': [float(x) for x in np.nanpercentile(dc, [2.5, 97.5])],
                               'p_pos': float(np.nanmean(di > 0))})
        json.dump(J, open(a.dump, 'w'), ensure_ascii=False, indent=1)
    open(a.out, 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
