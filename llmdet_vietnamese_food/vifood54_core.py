#!/usr/bin/env python3
"""
vifood54_core.py
================
Lõi suy luận cho demo ViFood-54 (Pha 6), tách khỏi giao diện để test được:

- `detect(img, model, thr)`        prompt đủ 54 tên lớp (giống lúc đánh giá COCO)
- `ground(img, model, sentence)`   tìm món theo câu tiếng Việt: tên lớp / tên gọi khác trong câu được
                                   ghi tokens_positive, model khoanh box cho từng cụm (như eval_grounding)
- `Nutrition`                      dinh dưỡng theo nutrition_vifood54.json, hệ số khẩu phần theo nhóm món
                                   trong taxonomy (món nước, nước chấm, rau, món đĩa), theo số miếng hoặc diện tích box
- `draw(img, items)`               vẽ box + nhãn tiếng Việt có dấu (PIL, không dùng cv2.putText)

Taxonomy (`scripts/vifood54/taxonomy.json`) là nguồn tên lớp, tên gọi khác và nhóm món.
"""
import json
import os
import re
import sys
import threading

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TAXONOMY_PATH = os.path.join(ROOT, 'scripts/vifood54/taxonomy.json')
NUTRITION_PATH = os.path.join(HERE, 'nutrition_vifood54.json')
CONFIG = os.path.join(HERE, 'configs/grounding_dino_swin_t_vifood54_b1_od.py')        # prompt tên Việt
CONFIG_EN = os.path.join(HERE, 'configs/grounding_dino_swin_t_vifood54_b1_od_en.py')  # prompt tên Anh
FONT_BOLD_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FONT_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'

sys.path.insert(0, os.path.join(ROOT, 'scripts/vifood54/captions'))
from en_names import PROMPT_EN, VISUAL_EN  # noqa: E402  tên lớp Việt -> tên Anh đưa vào BERT (mô hình *-EN)

# Giao diện, taxonomy và dinh dưỡng luôn dùng tên Việt. Mô hình `lang='en'` chỉ khác ở chuỗi đưa vào BERT:
# detect() / ground() tự đổi tên Việt -> tên Anh (PROMPT_EN) rồi trả kết quả theo tên Việt.
_W = os.path.join(HERE, 'work_dirs')

# Bản sao checkpoint / trọng số trên ổ local (ổ mạng SMB hay treo): cùng đường dẫn tương đối theo ROOT.
# Đặt VIFOOD_LOCAL='' để tắt. Chép bằng /home/atin/sopsop_local/sync.sh.
LOCAL_ROOT = os.environ.get('VIFOOD_LOCAL', '/home/atin/sopsop_local')


def _local_ready():
    if not LOCAL_ROOT:
        return False
    if os.path.isfile(os.path.join(LOCAL_ROOT, '.sync_done')):
        return True
    log = os.path.join(LOCAL_ROOT, 'sync.log')
    if os.path.isfile(log):
        try:
            with open(log, 'rb') as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 512))
                return b'SYNC_DONE' in f.read()
        except OSError:
            return False
    return False


def local_path(p):
    """Đường dẫn trong ROOT -> bản sao local nếu đã chép xong (sync.sh ghi .sync_done hoặc SYNC_DONE trong sync.log),
    không thì giữ nguyên đường dẫn ổ mạng."""
    if not _local_ready() or not isinstance(p, str):
        return p
    ap = os.path.normpath(os.path.join(HERE, p))
    rel = os.path.relpath(ap, ROOT)
    if rel.startswith('..'):
        return p
    lp = os.path.join(LOCAL_ROOT, rel)
    if os.path.splitext(lp)[1]:
        ok = os.path.isfile(lp) and (not os.path.isfile(ap) or os.path.getsize(lp) == os.path.getsize(ap))
    else:
        ok = os.path.isfile(os.path.join(lp, 'config.json'))
    return lp + ('/' if ok and p.endswith('/') else '') if ok else p


def _best(run: str, default: str) -> str:
    """Checkpoint best hiện có của một run (mmengine xóa best cũ khi có best mới, vd B1-EN-lr 10k -> 16k)."""
    import glob
    hits = sorted(glob.glob(os.path.join(_W, run, 'best_coco_bbox_mAP_iter_*.pth')),
                  key=lambda p: int(p.rsplit('_', 1)[-1].split('.')[0]))  # iter lớn nhất = best mới nhất
    return hits[-1] if hits else os.path.join(_W, run, default)


_ALL_MODELS = {
    # learning rate đúng (tắt auto_scale_lr): bản dùng trong luận văn, xem sessions/2026-11-30_bao_cao_train_moi.md
    'B3b-EN-lr: OD + caption, tìm món theo câu tốt nhất (mặc định)': dict(
        ckpt=os.path.join(_W, 'vifood54_b3b_ft_en_lrfix/best_coco_bbox_mAP_iter_8000.pth'), config=CONFIG_EN, lang='en', cap=True),
    'B3b2-EN-lr: OD + caption từ B1-EN-lr (mAP 0,518 · câu L2 R@1 0,899)': dict(
        ckpt=_best('vifood54_b3b_ft_en_fromb1lr', 'best_coco_bbox_mAP_iter_5000.pth'), config=CONFIG_EN, lang='en', cap=True),
    'B1-EN-lr: chỉ OD, mAP cao nhất khi prompt là tên món': dict(
        ckpt=_best('vifood54_b1_od_en_lr', 'best_coco_bbox_mAP_iter_10000.pth'), config=CONFIG_EN, lang='en', cap=False),
    'B1ft-EN-lr: chỉ OD từ B1-EN-lr@10k (mAP 0,539, đối chứng cùng ngân sách)': dict(
        ckpt=_best('vifood54_b1ft_od_en_fromb1lr', 'best_coco_bbox_mAP_iter_7000.pth'), config=CONFIG_EN, lang='en', cap=False),
    'B5b-EN-lr: OD + caption + giám sát LLM (LLMDet)': dict(
        ckpt=os.path.join(_W, 'vifood54_b5_lmm_en_v2b_frozenlora_lrfix/best_det.pth'), config=CONFIG_EN, lang='en', cap=True),
    # learning rate cũ (×0,125), giữ để so sánh
    'B3b-EN (learning rate cũ)': dict(
        ckpt=os.path.join(_W, 'vifood54_b3b_ft_en/best_coco_bbox_mAP_iter_7000.pth'), config=CONFIG_EN, lang='en', cap=True),
    'B1-EN (learning rate cũ)': dict(
        ckpt=os.path.join(_W, 'vifood54_b1_od_en/best_coco_bbox_mAP_iter_16000.pth'), config=CONFIG_EN, lang='en', cap=False),
    # Các mô hình tiếng Việt (B1-v2, B3b) chỉ là thí nghiệm ban đầu, không đưa vào demo: pipeline dùng toàn tiếng Anh.
    'B0: zero-shot (chưa fine-tune, prompt tên tiếng Anh)': dict(
        ckpt=os.path.join(ROOT, 'huggingface/mm_grounding_dino/'
                                'grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'),
        config=CONFIG_EN, lang='en', cap=False),
}
# chỉ hiện mô hình có checkpoint trên máy này (thứ tự trên = thứ tự ưu tiên làm mặc định)
MODELS = {k: v for k, v in _ALL_MODELS.items() if os.path.exists(v['ckpt'])} or _ALL_MODELS

# Mô hình open-vocabulary (tab "Món mới (không có box người vẽ)"): 8 lớp novel không có box người vẽ lúc train.
# OV-S1*: từ vựng mở chuẩn (ảnh có món novel vẫn trong train, vùng món là nền). OV-S1P*: giám sát yếu (nhãn mức ảnh -> pseudo-box).
# Không đưa vào MODELS vì chúng không học box của 8 món novel.
_ALL_OV_MODELS = {
    'OV-S1P-EN-lr: giám sát yếu (biết ảnh có món mới, pseudo-box tự sinh, không có box người vẽ)': dict(
        ckpt=_best('vifood54_ov_s1p_od_en_lr', 'best_coco_bbox_mAP_iter_14000.pth'), config=CONFIG_EN, lang='en'),
    'OV-S1P-EN-lr (seed 2): giám sát yếu, pseudo-box lọc SigLIP': dict(
        ckpt=_best('vifood54_ov_s1p_od_en_lr_s2', 'best_coco_bbox_mAP_iter_16000.pth'), config=CONFIG_EN, lang='en'),
    'OV-S1P-gốc-EN-lr: giám sát yếu, pseudo-box bản gốc (không lọc SigLIP)': dict(
        ckpt=_best('vifood54_ov_goc_od_en_lr', 'best_coco_bbox_mAP_iter_16000.pth'), config=CONFIG_EN, lang='en'),
    'OV-S1P-gốc-EN-lr (seed 2): giám sát yếu, pseudo-box bản gốc (không lọc SigLIP)': dict(
        ckpt=_best('vifood54_ov_s1p_goc_od_en_lr_s2', 'best_coco_bbox_mAP_iter_16000.pth'), config=CONFIG_EN, lang='en'),
    'OV-S1-EN-lr: từ vựng mở chuẩn (chỉ học box 46 món cũ)': dict(
        ckpt=_best('vifood54_ov_s1_od_en_lr', 'best_coco_bbox_mAP_iter_16000.pth'), config=CONFIG_EN, lang='en'),
    'OV-S1P-EN (learning rate cũ)': dict(
        ckpt=os.path.join(_W, 'vifood54_ov_s1p_od_en/best_coco_bbox_mAP_iter_16000.pth'), config=CONFIG_EN, lang='en'),
    'OV-S1-EN (learning rate cũ)': dict(
        ckpt=os.path.join(_W, 'vifood54_ov_s1_od_en/best_coco_bbox_mAP_iter_14000.pth'), config=CONFIG_EN, lang='en'),
}
OV_MODELS = {k: v for k, v in _ALL_OV_MODELS.items() if os.path.exists(v['ckpt'])}
OV_CLASSES_PATH = os.path.join(ROOT, 'grounding_data/vifood54/annotations_ov_en/ov_classes.json')


def _spec(model_name):
    return MODELS.get(model_name) or OV_MODELS[model_name]


def is_en(model_name):
    return _spec(model_name)['lang'] == 'en'


def supports_caption(model_name):
    """True với mô hình đã học grounding caption (B3b*, B5b*); False với mô hình chỉ học OD (B1*, B0)."""
    return bool(_spec(model_name).get('cap', False))


with open(TAXONOMY_PATH, encoding='utf-8') as f:
    _TAX_DATA = json.load(f)
TAXONOMY = _TAX_DATA['classes']
SUPERCATEGORIES = _TAX_DATA.get('supercategories', {})
CLASS_NAMES = [c['name'] for c in TAXONOMY]
BY_NAME = {c['name']: c for c in TAXONOMY}

# tên lớp + tên gọi khác -> tên lớp; khớp cụm dài trước ('bún bò Huế' trước 'bún')
_SURFACE = {}
for c in TAXONOMY:
    for s in [c['name']] + c['aliases']:
        _SURFACE.setdefault(s.lower(), c['name'])
_SURFACE_RE = re.compile(
    r'(?<!\w)(' + '|'.join(re.escape(s) for s in sorted(_SURFACE, key=len, reverse=True)) + r')(?!\w)',
    re.IGNORECASE)

# tên Anh (PROMPT_EN, 54 tên khác nhau, không tên nào nằm trong tên khác) -> tên lớp: dùng khi câu viết bằng tiếng Anh
_EN2CLS = {v.lower(): k for k, v in PROMPT_EN.items()}


def _en_forms(name):
    """Dạng số ít / số nhiều Gemini hay viết: crepe(s), sandwich(es), pastry/pastries, sea snail(s), clam and scallop."""
    def _single(w):
        res = {w, w + 's', w + 'es'}
        if w.endswith('y'):
            res.add(w[:-1] + 'ies')
        if w.endswith('s') and not w.endswith('ss'):
            res.add(w[:-1])
        return res

    out = _single(name)
    if ' and ' in name:
        a, b = name.split(' and ', 1)
        for fa in _single(a):
            for fb in _single(b):
                out.add(f'{fa} and {fb}')
    return out


_EN_FORM2CLS = {}
for _n, _c in _EN2CLS.items():
    for _f in _en_forms(_n):
        _EN_FORM2CLS.setdefault(_f, _c)
_EN_RE = re.compile(
    r'(?<!\w)(' + '|'.join(re.escape(s) for s in sorted(_EN_FORM2CLS, key=len, reverse=True)) + r')(?!\w)', re.IGNORECASE)
_VI_CHARS = re.compile('[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]', re.IGNORECASE)


# ───────────────────────────── model ─────────────────────────────

_LOADED = {}
_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()


def is_loaded(name):
    return name in _LOADED


def _localize_cfg(node):
    """Đổi tại chỗ mọi chuỗi '.../huggingface/...' trong config sang bản local (nếu có)."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for k, v in list(items):
        if isinstance(v, str) and 'huggingface/' in v:
            node[k] = local_path(v)
        elif isinstance(v, (dict, list)):
            _localize_cfg(v)


def load_model(name):
    if name in _LOADED:
        return _LOADED[name]
    with _LOAD_LOCK:
        if name not in _LOADED:
            from mmdet.apis import init_detector
            from mmengine.dataset import Compose
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            from mmengine.config import Config
            cfg = Config.fromfile(_spec(name)['config'])
            _localize_cfg(cfg._cfg_dict)  # BERT '../huggingface/...' -> bản local nếu có
            model = init_detector(cfg, local_path(_spec(name)['ckpt']), device=device)
            steps = [dict(t) for t in model.cfg.test_dataloader.dataset.pipeline if t['type'] != 'LoadAnnotations']
            steps[0] = dict(type='LoadImageFromNDArray')
            steps[-1]['meta_keys'] = ('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor',
                                      'text', 'custom_entities', 'tokens_positive')
            _LOADED[name] = (model, Compose(steps))
    return _LOADED[name]


def _run(model_name, img_rgb, text, tokens_positive=None):
    from mmengine.dataset import pseudo_collate
    model, pipeline = load_model(model_name)
    data = dict(img=np.ascontiguousarray(img_rgb[:, :, ::-1]), img_id=0, text=text,
                custom_entities=tokens_positive is None)
    if tokens_positive is not None:
        data['tokens_positive'] = tokens_positive
    with _INFER_LOCK, torch.no_grad():
        pred = model.test_step(pseudo_collate([pipeline(data)]))[0].pred_instances
    return pred.bboxes.cpu().numpy(), pred.scores.cpu().numpy(), pred.labels.cpu().numpy()


def _nms(items, iou_thr=0.55):
    kept = []
    for it in sorted(items, key=lambda x: -x['score']):
        if all(it['name'] != k['name'] or _iou(it['box'], k['box']) <= iou_thr for k in kept):
            kept.append(it)
    return kept


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def detect(img_rgb, model_name, thr=0.3, classes=None, return_best=False):
    """Nhận diện với prompt là `classes` (tên Việt; mặc định đủ 54 lớp, giống lúc đánh giá).
    -> list {'name', 'box', 'score'}; return_best thêm dict tên lớp -> điểm box cao nhất."""
    classes = list(classes or CLASS_NAMES)
    prompt = [PROMPT_EN[c] for c in classes] if is_en(model_name) else classes
    boxes, scores, labels = _run(model_name, img_rgb, tuple(prompt))
    best = {}
    for s, l in zip(scores, labels):
        best[classes[int(l)]] = max(best.get(classes[int(l)], 0.0), float(s))
    items = _nms([{'name': classes[int(l)], 'box': [float(v) for v in b], 'score': float(s)}
                  for b, s, l in zip(boxes, scores, labels) if s >= thr])
    return (items, best) if return_best else items


MAX_OPEN = 8  # số món ngoài 54 lớp được tìm trong một ảnh


def _usable_open(extra, model_name, max_names=MAX_OPEN):
    """Món ngoài 54 lớp có đủ tên để đưa vào prompt (mô hình EN cần name_en)."""
    return [e for e in extra if e.get('name_vi') and (e.get('name_en') or not is_en(model_name))][:max_names]


SLACK = 2 / 3  # món Gemini đã thấy mà chưa khoanh đủ: nhận hộp trên đĩa còn trống từ 2/3 ngưỡng trở lên


def detect_open(img_rgb, model_name, extra, known_items=(), thr=0.3, max_names=MAX_OPEN, weak=None):
    """Món NGOÀI 54 lớp do VLM gọi tên (thử nghiệm từ vựng mở). extra: list {'name_vi', 'name_en'}.
    Prompt chỉ gồm các tên mới (mô hình EN dùng name_en) nên không có lớp đã học để cạnh tranh -> bỏ box trùng
    (IoU > 0.5) với món đã nhận diện trong known_items; để trống thì trả hết, settle_open() phân xử sau.
    weak: list để nhận thêm các hộp dưới ngưỡng nhưng còn trong mức nới SLACK, cho settle_open() dùng khi cần.
    -> list {'name' (tên Việt VLM đặt), 'box', 'score', 'open': True}."""
    extra = _usable_open(extra, model_name, max_names)
    if not extra:
        return []
    prompt = [e['name_en'].lower() if is_en(model_name) else e['name_vi'] for e in extra]
    boxes, scores, labels = _run(model_name, img_rgb, tuple(prompt))
    found = _nms([{'name': extra[int(l)]['name_vi'], 'box': [float(v) for v in b], 'score': float(s), 'open': True}
                  for b, s, l in zip(boxes, scores, labels) if s >= (thr if weak is None else thr * SLACK)])
    items = [it for it in found if it['score'] >= thr]
    if weak is not None:
        weak += [it for it in found if it['score'] < thr]
    items = _drop_enclosing(items)
    return [it for it in items if all(_iou(it['box'], k['box']) <= 0.5 for k in known_items)]


def settle_open(img_rgb, model_name, known_items, open_items, extra, iou_thr=0.5, weak=(), limits=None):
    """Ghép món trong 54 lớp với món ngoài 54 lớp khi hai bên cùng nhận một đĩa (IoU > iou_thr): đĩa đó chỉ giữ một tên.
    Không so thẳng điểm của hai lượt chạy: lượt món ngoài không có lớp đã học để cạnh tranh nên điểm cao hơn thực tế (cơm tấm
    0,49 thua "thịt kho tàu" 0,68 trên đúng đĩa cơm tấm). Khi có trùng thì chạy thêm một lượt với tên của cả hai bên trong
    cùng prompt và so điểm tại vùng đó.
      1. Món ngoài phải hơn mọi món đang giữ vùng đó mới được thay; nhiều món ngoài cùng một đĩa thì chỉ giữ món điểm cao nhất.
      2. Chọn xong hết mới dời món bị thay sang hộp kế tiếp của nó ('alt', do keep_counts giữ lại) nếu hộp đó còn trống và
         không lồng với hộp nào đang giữ; không có thì bỏ.
      3. Món còn thiếu so với những gì Gemini thấy thì nhận thêm hộp trong `weak` (dưới ngưỡng một chút) trên đĩa còn trống,
         xem fill_free(). -> list item."""
    def clash(a, b):
        return _iou(a['box'], b['box']) > iou_thr

    known = list(known_items)
    fights = [(o, [k for k in known if clash(k, o)]) for o in open_items]
    kept = [o for o, hit in fights if not hit]
    fights = [(o, hit) for o, hit in fights if hit]
    if not fights:
        return known + kept + fill_free(known + kept, weak, limits)
    extra = _usable_open(extra, model_name)
    names = list(dict.fromkeys(k['name'] for k in known))
    prompt = [PROMPT_EN[n] if is_en(model_name) else n for n in names]
    prompt += [e['name_en'].lower() if is_en(model_name) else e['name_vi'] for e in extra]
    names += [e['name_vi'] for e in extra]
    boxes, scores, labels = _run(model_name, img_rgb, tuple(prompt))

    def joint(it):
        return max((float(s) for b, s, l in zip(boxes, scores, labels)
                    if names[int(l)] == it['name'] and _iou(b, it['box']) > iou_thr), default=0.0)

    beaten = []
    for o, hit in sorted(fights, key=lambda f: -joint(f[0])):
        if any(joint(o) <= joint(k) for k in hit) or any(x['name'] != o['name'] and clash(x, o) for x in kept):
            continue
        kept.append(o)
        beaten += [k for k in hit if not any(k is b for b in beaten)]
    known = [k for k in known if not any(k is b for b in beaten)]
    for k in beaten:
        free = next((a for a in k.get('alt') or () if _is_free(a, known + kept, iou_thr)), None)
        if free is not None:
            known.append(free)
    return known + kept + fill_free(known + kept, weak, limits)


def _is_free(it, others, iou_thr=0.5, cover=0.8):
    """Hộp nằm trên một đĩa chưa ai nhận: không trùng (IoU) và không lồng (phủ >= cover hộp nhỏ hơn) với hộp nào đang giữ."""
    def nested(a, b):
        return _rect_inter_area(a, b) >= cover * max(min(_area(a), _area(b)), 1e-6)
    return not any(_iou(it['box'], x['box']) > iou_thr or nested(it['box'], x['box']) for x in others)


def fill_free(taken, weak, limits=None):
    """Hộp dưới ngưỡng được nhận thêm: chỉ trên đĩa còn trống và không vượt số phần Gemini đếm (`limits`: tên -> số; món ngoài
    54 lớp: 1). Món chưa có hộp nào được chọn chỗ trước, rồi mới tới món còn thiếu phần. -> list hộp thêm."""
    limits, out = limits or {}, []
    for first in (True, False):
        for it in sorted(weak, key=lambda x: -x['score']):
            have = sum(it['name'] == x['name'] for x in [*taken, *out])
            most = 1 if it.get('open') else limits.get(it['name'], 0)
            if have < most and (have == 0) is first and _is_free(it, [*taken, *out]):
                out.append(it)
    return out


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _drop_enclosing(items, cover=0.8):
    """Box cùng tên lồng nhau (nhánh món ngoài 54 lớp, không có số lượng từ VLM để giới hạn): box A chứa gần trọn
    (>= cover diện tích) >= 2 box cùng tên -> A là box gom cả nhóm (vd. 2 quả trứng), bỏ A; A chứa đúng 1 box -> box nhỏ
    chỉ là một phần của A, bỏ box nhỏ. _nms (IoU) không bắt được vì IoU giữa box lớn và box con thấp."""
    def inside(small, big):
        if small is big or small['name'] != big['name'] or _area(small['box']) >= _area(big['box']):
            return False
        a, c = small['box'], big['box']
        inter = max(0.0, min(a[2], c[2]) - max(a[0], c[0])) * max(0.0, min(a[3], c[3]) - max(a[1], c[1]))
        return inter >= cover * max(_area(a), 1e-6)
    drop = set()
    for i, big in enumerate(items):
        kids = [j for j, sm in enumerate(items) if inside(sm, big)]
        if len(kids) >= 2:
            drop.add(i)
        elif len(kids) == 1:
            drop.add(kids[0])
    return [it for k, it in enumerate(items) if k not in drop]


# ───────────────────────────── open-vocabulary + SigLIP ─────────────────────────────

def novel_names():
    """Tên Việt của 8 lớp novel (ov_classes.json, id theo label_map = thứ tự taxonomy)."""
    with open(OV_CLASSES_PATH, encoding='utf-8') as f:
        return {CLASS_NAMES[i] for i in json.load(f)['novel_ids']}


_SIGLIP = []


def is_siglip_loaded():
    return bool(_SIGLIP)


def load_siglip():
    """SigLIP so400m fp16 (trọng số ~1,7 GB VRAM; +1,1 s/ảnh trên L4, bench_demo 12/12), văn bản 54 lớp = tên EN + visual.definition (như lúc đo, name_def)."""
    if _SIGLIP:
        return _SIGLIP[0]
    with _LOAD_LOCK:
        if not _SIGLIP:
            sys.path.insert(0, os.path.join(ROOT, 'scripts/vifood54'))
            import siglip_util
            from siglip_util import Siglip
            siglip_util.MODEL = local_path(siglip_util.MODEL)
            _SIGLIP.append(Siglip('name_def', 'cuda' if torch.cuda.is_available() else 'cpu'))
    return _SIGLIP[0]


def detect_ov(img_rgb, model_name, thr=0.3, topb=40):
    """Detector OV (prompt đủ 54 tên EN, như lúc đánh giá) + SigLIP chấm lại tên, biến thể v3 của
    scripts/vifood54/ov_siglip_rescore.py (chốt trên val chỉ lớp base):
      gom dự đoán theo box, giữ `topb` box điểm cao nhất, obj = điểm cao nhất của box,
      score(c) = obj * sqrt(s_det(c)/obj * p_siglip(c)), detector thiếu lớp c -> s_det = 0.01*obj.
    Một lần chạy detector cho cả hai kết quả. -> (items_detector, items_siglip); mỗi item có 'name', 'box', 'score',
    'det_name', 'det_score', 'sig_name', 'sig_p', 'novel'."""
    from collections import defaultdict
    boxes, scores, labels = _run(model_name, img_rgb, tuple(PROMPT_EN[c] for c in CLASS_NAMES))
    d = defaultdict(dict)
    for b, s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        k = tuple(round(x, 1) for x in b)
        d[k][int(l)] = max(s, d[k].get(int(l), 0.0))
    ub = sorted(d.items(), key=lambda kv: -max(kv[1].values()))[:topb]
    if not ub:
        return [], []
    siglip = load_siglip()
    pil_im = Image.fromarray(img_rgb).convert('RGB')
    with _INFER_LOCK:
        P = siglip.probs_image(pil_im, [k for k, _ in ub])
    nov = novel_names()
    det_items, sig_items = [], []
    for (k, sc), p in zip(ub, P):
        obj = max(sc.values())
        dc = max(sc, key=sc.get)
        comb = obj * np.sqrt(np.maximum([sc.get(c, 0.01 * obj) for c in range(len(p))], 1e-6) / obj * p)
        c = int(np.argmax(comb))
        common = dict(box=list(k), det_name=CLASS_NAMES[dc], det_score=obj,
                      sig_name=CLASS_NAMES[int(np.argmax(p))], sig_p=float(p.max()))
        if obj >= thr:
            det_items.append(dict(common, name=CLASS_NAMES[dc], score=obj, novel=CLASS_NAMES[dc] in nov))
        # Ngưỡng hiển thị xét trên điểm box của detector (obj) như ảnh trái: điểm trộn luôn <= obj nên so điểm trộn với
        # cùng ngưỡng làm ảnh phải thường trống. SigLIP chỉ gọi lại tên cho đúng các box đó; score vẫn là điểm trộn.
        if obj >= thr:
            sig_items.append(dict(common, name=CLASS_NAMES[c], score=float(comb[c]), novel=CLASS_NAMES[c] in nov))
    return _nms_any(_nms(det_items)), _nms_any(_nms(sig_items))


def _nms_any(items, iou_thr=0.7):
    """Bỏ box gần trùng (IoU > iou_thr) với box điểm cao hơn dù khác tên: mỗi món chỉ hiện một tên."""
    kept = []
    for it in sorted(items, key=lambda x: -x['score']):
        if all(_iou(it['box'], k['box']) <= iou_thr for k in kept):
            kept.append(it)
    return kept


def parse_sentence(sentence):
    """Tìm tên lớp / tên gọi khác trong câu. -> list {'surface', 'name', 'span'} theo thứ tự xuất hiện."""
    out = []
    for m in _SURFACE_RE.finditer(sentence):
        out.append({'surface': m.group(0), 'name': _SURFACE[m.group(0).lower()], 'span': [m.start(), m.end()]})
    return out


def parse_sentence_en(sentence):
    """Câu tiếng Anh -> các cụm tên Anh của 54 lớp (PROMPT_EN), không phân biệt hoa thường."""
    return [{'surface': m.group(0), 'name': _EN_FORM2CLS[m.group(1).lower()], 'span': [m.start(), m.end()]}
            for m in _EN_RE.finditer(sentence)]


def is_english_text(sentence):
    """Câu không chứa chữ có dấu tiếng Việt (kể cả khi chưa khớp tên lớp EN)."""
    return bool(sentence and sentence.strip()) and not _VI_CHARS.search(sentence)


def is_english(sentence):
    """Câu tiếng Anh dùng được cho mô hình *-EN: không có chữ tiếng Việt và có ít nhất một tên Anh của lớp."""
    return is_english_text(sentence) and bool(parse_sentence_en(sentence))


def _dedup_entities(hits):
    """Gộp nhiều lần nhắc cùng một lớp thành một entity với danh sách span."""
    ents, spans = [], []
    for h in hits:
        k = next((j for j, e in enumerate(ents) if e['name'] == h['name']), None)
        if k is None:
            ents.append(h)
            spans.append([h['span']])
        else:
            spans[k].append(h['span'])
    return ents, spans


def ground(img_rgb, model_name, sentence, thr=0.3, top1_thr=0.1):
    """Tìm món theo câu. Mỗi lớp trong câu là một entity; luôn trả box điểm cao nhất của entity
    (nếu ≥ top1_thr) và thêm các box khác ≥ thr. -> (entities, items)."""
    if is_en(model_name) and is_english(sentence):
        # Câu tiếng Anh (caption_en của Gemini hoặc câu người dùng gõ): đưa nguyên câu vào BERT như lúc đánh giá
        # grounding (eval_grounding.py, R@1 L2 0,896 của B3b-EN-lr); mỗi lớp một entity, span = mọi lần tên Anh xuất hiện.
        ents, spans = _dedup_entities(parse_sentence_en(sentence))
        text = sentence
        return ents, _ground_run(img_rgb, model_name, text, spans, ents, thr, top1_thr=top1_thr)
    hits = parse_sentence(sentence)
    if not hits:
        return [], []
    ents, spans = _dedup_entities(hits)
    if is_en(model_name):
        # Mô hình EN không đọc được câu tiếng Việt: prompt = tên Anh của từng lớp trong câu
        # ("pho noodle soup. dipping sauce."), mỗi lớp một entity. (R@1 chỉ-tên của B3b-EN: 0.859.)
        text, spans = '', []
        for e in ents:
            name = PROMPT_EN[e['name']]
            spans.append([[len(text), len(text) + len(name)]])
            text += name + '. '
        text = text.strip()
    else:
        text = sentence if sentence.rstrip().endswith('.') else sentence.rstrip() + '.'
    return ents, _ground_run(img_rgb, model_name, text, spans, ents, thr, top1_thr=top1_thr)


def _ground_run(img_rgb, model_name, text, spans, ents, thr, top1_thr=0.1):
    boxes, scores, labels = _run(model_name, img_rgb, text, spans)
    items = []
    for j, e in enumerate(ents):
        idx = np.where(labels == j)[0]
        idx = idx[np.argsort(-scores[idx])]
        for rank, k in enumerate(idx):
            if (rank == 0 and scores[k] >= top1_thr) or scores[k] >= thr:
                items.append({'name': e['name'], 'surface': e['surface'], 'entity': j,
                              'box': [float(v) for v in boxes[k]], 'score': float(scores[k]), 'top1': rank == 0})
    return _nms(items)


# ───────────────────────────── dinh dưỡng ─────────────────────────────

class Nutrition:
    """Dinh dưỡng 1 khẩu phần chuẩn × hệ số theo số miếng, hoặc theo diện tích box và nhóm món."""

    # (ngưỡng tỉ lệ diện tích, hệ số, nhãn) theo thứ tự tăng dần
    SCALES = {
        'bowl': [(0.08, 0.6, 'Tô nhỏ'), (0.22, 1.0, 'Tô vừa'), (0.40, 1.4, 'Tô lớn'), (9, 1.8, 'Tô đại / nồi')],
        'dip': [(0.015, 0.5, 'Chén nhỏ'), (0.06, 1.0, '1 chén'), (9, 1.5, 'Bát chấm chung')],
        'side': [(0.05, 0.6, 'Đĩa nhỏ'), (0.18, 1.0, 'Đĩa vừa'), (9, 1.5, 'Đĩa / rổ lớn')],
        'plate': [(0.04, 0.5, 'Phần nhỏ'), (0.15, 1.0, 'Phần vừa'), (0.30, 1.5, 'Phần lớn'), (9, 2.0, 'Phần dùng chung')],
    }

    def __init__(self, path=NUTRITION_PATH):
        with open(path, encoding='utf-8') as f:
            self.db = json.load(f)['dishes']

    @staticmethod
    def kind(name):
        c = BY_NAME[name]
        if c['group'] == 'sauce':
            return 'dip'
        if c['supercategory'] in ('noodle_soup', 'soup_pot') or name == 'cháo lòng':
            return 'bowl'
        if c['supercategory'] == 'vegetable':
            return 'side'
        return 'plate'

    def _by_area(self, name, ratio):
        return next((s, l) for t, s, l in self.SCALES[self.kind(name)] if ratio < t)

    # Lượng từ đứng trước tên món trong caption: một hộp là một miếng hay cả đĩa
    _CUT = r'miếng|lát|khúc|khoanh|slice'
    _PIECE = rf'{_CUT}|chiếc|cái|con|cuốn|viên|quả|gói|thanh|ổ|cặp|xiên|khối|cây|piece'
    _LOOSE = r'phần|suất|serving|portion|dish'  # không rõ là đĩa hay miếng ('năm phần nem chua' = năm chiếc)
    _DISH = rf'đĩa|dĩa|mẹt|rổ|khay|mâm|tô|bát|chén|nồi|thố|hộp|đòn|plate|platter|tray|basket|bowl|{_LOOSE}'
    _MEASURE_VI = re.compile(rf'(?:(\w+)\s+)?({_PIECE}|{_DISH})\s+(?:(nhỏ|lớn|to|vừa|đầy)\s+)?$', re.IGNORECASE)
    _MEASURE_EN = re.compile(rf'(?:(\w+)\s+)?(?:(?:small|large|big|mini|full)\s+)*({_PIECE}|{_DISH})(?:e?s)?\s+of\s+$', re.IGNORECASE)
    _NUM = {w: n for n, ws in enumerate(('một a an one', 'hai two', 'ba three', 'bốn four', 'năm five', 'sáu six', 'bảy seven',
                                         'tám eight', 'chín nine', 'mười ten'), 1) for w in ws.split()}

    def measure(self, name, captions):
        """captions: (câu Việt, câu Anh). -> (lượng từ, tính từ chỉ cỡ, số lượng) của món trong câu đầu tiên có nói; số lượng 0
        là không rõ; ('', '', 0) khi câu không nói hoặc nói lẫn cả miếng lẫn đĩa."""
        for text, parse, rx in zip(captions, (parse_sentence, parse_sentence_en), (self._MEASURE_VI, self._MEASURE_EN)):
            seen = [m for h in parse(text or '') if h['name'] == name for m in [rx.search(text[:h['span'][0]])] if m]
            if seen:
                words = [m.group(2).lower() for m in seen]
                if len({bool(re.fullmatch(self._DISH, w)) for w in words}) > 1:
                    return '', '', 0
                nums = [int(w) if w.isdigit() else self._NUM.get(w, 0) for w in ((m.group(1) or '').lower() for m in seen)]
                size = (seen[0].group(3) or '').lower() if rx is self._MEASURE_VI else ''
                return words[0], size, sum(nums) if all(nums) else 0
        return '', '', 0

    @staticmethod
    def _apart(boxes, gap=0.25):
        """Mọi cặp hộp cách nhau rõ rệt (theo cạnh trung bình): các đĩa rời nhau; miếng trên cùng một đĩa hầu như luôn sát nhau."""
        def dist(a, b):
            dx, dy = max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3])
            return (dx * dx + dy * dy) ** 0.5 / max(1.0, (_area(a) ** 0.5 + _area(b) ** 0.5) / 2)
        return len(boxes) >= 2 and all(dist(a, b) >= gap for i, a in enumerate(boxes) for b in boxes[i + 1:])

    def _unit(self, e, boxes, measure):
        """-> 'piece' (mỗi hộp một miếng) | 'cut' (miếng cắt ra từ một cái) | 'dish' (mỗi hộp một đĩa) | None (không rõ).
        boxes: các hộp không lồng nhau."""
        (word, size, count), pieces, n = measure, e.get('pieces'), len(boxes)
        if e.get('piece_unit') == 'chén':  # bánh bèo: mỗi chén / đĩa nhỏ là một cái, trừ khi câu nói đĩa lớn
            return 'dish' if size in ('lớn', 'to', 'đầy') else 'piece' if n >= 3 or word in ('chén', 'bát', 'bowl') else 'dish' if word else None
        if e.get('piece_unit') == 'khoanh' and word in ('cái', 'chiếc', 'cây', 'đòn'):  # bánh tét còn nguyên đòn
            return 'dish'
        if word and not re.fullmatch(self._DISH, word):
            return 'cut' if re.fullmatch(self._CUT, word) else 'piece'
        if re.fullmatch(self._LOOSE, word) and (not pieces or not 0 < count < 5):
            word = ''
        if word:
            if n >= 2 and (count == 1 or n > max(2, 2 * (count or 2))):  # 'một đĩa bánh khọt' mà có 7 hộp: hộp là miếng
                return 'piece'
            return 'dish'
        return 'dish' if (pieces or 0) > 1 and self._apart(boxes) else None

    def portions(self, items, img_shape, captions=()):
        """Khẩu phần của mọi hộp trong ảnh, cùng thứ tự với `items` (món ngoài 54 lớp: None). Nhãn của ViFood-54 có hộp là cả
        đĩa, có hộp chỉ là một miếng, có đĩa chứa hộp miếng bên trong; coi mỗi hộp là một phần thì 7 cái bánh khọt ra 3.220 kcal.
          - Món đếm được ('pieces' trong bảng dinh dưỡng): hộp miếng = 1/pieces khẩu phần; món bán theo cái (pieces = 1) thì
            mỗi hộp một cái, không phụ thuộc ảnh chụp gần hay xa.
          - Món thái lát, nhiều con ('sliced'): gộp diện tích các hộp miếng rồi mới tra hệ số.
          - Còn lại, và hộp là cả đĩa: hệ số theo diện tích như portion()."""
        out = [None] * len(items)
        for name in dict.fromkeys(i['name'] for i in items if not i.get('open')):
            ks = [k for k, i in enumerate(items) if i['name'] == name and not i.get('open')]
            for k, p in zip(ks, self._class_portions(name, [items[k]['box'] for k in ks], img_shape, captions)):
                out[k] = p
        return out

    def _class_portions(self, name, boxes, img_shape, captions):
        e, n = self.db[name], len(boxes)
        pieces, area = e.get('pieces'), [_area(b) for b in boxes]
        ratio = [a / max(1.0, img_shape[0] * img_shape[1]) for a in area]
        role = [None] * n
        for i in sorted(range(n), key=lambda k: -area[k]):  # đĩa có hộp miếng cùng tên bên trong: chỉ tính một lần
            kids = [j for j in range(n) if role[i] is None and role[j] is None and area[j] < area[i]
                    and _rect_inter_area(boxes[i], boxes[j]) >= 0.8 * max(area[j], 1e-6)]
            if len(kids) >= (2 if pieces == 1 else 3):
                role[i] = 'skip'  # các miếng bên trong đã đủ để đếm
            elif kids:
                role[i] = 'dish'
                for j in kids:
                    role[j] = 'skip'
        rest = [k for k in range(n) if role[k] is None]
        measure = self.measure(name, captions)
        unit = self._unit(e, [boxes[k] for k in rest], measure)
        mid = sorted(area[k] for k in rest)[(len(rest) - 1) // 2] if rest else 0
        for k in rest:
            if pieces == 1:  # bán theo cái; 'năm lát bánh mì' thì gộp diện tích các lát
                role[k] = 'slice' if unit == 'cut' and len(rest) >= 2 else 'piece'
            elif pieces:  # hộp to hơn hẳn các hộp miếng (> 3 lần) là một đĩa đầy
                many = len(rest) >= 2 and area[k] <= 3 * mid
                role[k] = 'piece' if unit != 'dish' and (many or (len(rest) == 1 and unit and measure[2] == 1)) else 'dish'
            elif e.get('sliced') and unit != 'dish' and len(rest) >= 2 and (
                    unit or len(rest) >= 4 or ratio[k] < self.SCALES[self.kind(name)][0][0]):
                role[k] = 'slice'
            else:
                role[k] = 'dish'
        slices = [k for k in rest if role[k] == 'slice']
        out = []
        for k in range(n):
            if role[k] == 'skip':
                scale, label = 0.0, ''
            elif role[k] == 'piece' or (pieces == 1 and role[k] == 'dish'):  # đĩa bao một cái bánh mì: vẫn là một cái
                scale, label = 1 / pieces, f"Tính theo {e['piece_unit']}, khẩu phần {e['serving']}"
            elif role[k] == 'slice':
                scale, label = self._by_area(name, sum(ratio[j] for j in slices))
                scale /= len(slices)
            else:
                scale, label = self._by_area(name, ratio[k])
            out.append(self._portion(name, scale, label, ratio[k]))
        return out

    def portion(self, name, box, img_shape):
        """Một hộp là một phần: hệ số theo tỉ lệ diện tích hộp so với ảnh."""
        ratio = _area(box) / max(1.0, img_shape[0] * img_shape[1])
        return self._portion(name, *self._by_area(name, ratio), ratio)

    def _portion(self, name, scale, label, ratio):
        e = self.db[name]
        return {
            'name': name, 'name_vi': e['name_vi'], 'name_en': e['name_en'], 'serving': e['serving'],
            'portion_label': label, 'scale': scale, 'area_pct': round(ratio * 100, 1),
            'kcal': round(e['calories_kcal'] * scale, 1), 'protein_g': round(e['protein_g'] * scale, 1),
            'carbs_g': round(e['carbs_g'] * scale, 1), 'fat_g': round(e['fat_g'] * scale, 1),
            'estimated': e.get('estimated', False),
            'allergens': e.get('allergens', []),  # bản nháp theo thành phần điển hình, xem _notes của file dinh dưỡng
        }

    @staticmethod
    def summarize(portions):
        tot = {k: round(sum(p[k] for p in portions), 1) for k in ('kcal', 'protein_g', 'carbs_g', 'fat_g')}
        cal = {'protein': tot['protein_g'] * 4, 'carbs': tot['carbs_g'] * 4, 'fat': tot['fat_g'] * 9}
        s = max(sum(cal.values()), 1.0)
        tot['pct'] = {k: round(v / s * 100) for k, v in cal.items()}
        tot['allergens'] = {}  # chất gây dị ứng -> các món chứa nó
        for p in portions:
            for a in p.get('allergens', []):
                tot['allergens'].setdefault(a, [])
                if p['name'] not in tot['allergens'][a]:
                    tot['allergens'][a].append(p['name'])
        return tot


# ───────────────────────────── vẽ ─────────────────────────────

# Bảng 12 màu giàu tương phản (đủ tối để chữ trắng luôn rõ nét, hài hòa với tông bếp Việt)
PALETTE = [
    (27, 138, 90),    # Emerald herb
    (200, 62, 43),    # Chili terracotta
    (30, 107, 168),   # Indigo blue
    (184, 107, 14),   # Turmeric amber
    (125, 60, 152),   # Taro plum
    (15, 118, 110),   # Jade teal
    (180, 42, 92),    # Dragonfruit berry
    (85, 107, 47),    # Pandan olive
    (194, 89, 27),    # Roasted coral
    (52, 73, 94),     # Charcoal slate
    (142, 36, 170),   # Purple yam
    (0, 131, 143),    # Sea cyan
]
COLORS = PALETTE


def color_for(name):
    """Màu RGB cố định theo tên món để khớp đồng nhất giữa khung ảnh, bảng và thẻ mô tả."""
    idx = CLASS_NAMES.index(name) if name in BY_NAME else sum(ord(ch) for ch in name)
    return PALETTE[idx % len(PALETTE)]


def hex_color_for(name):
    r, g, b = color_for(name)
    return f'#{r:02x}{g:02x}{b:02x}'


def _rect_inter_area(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def _pick_badge_rect(x1, y1, x2, y2, bw, bh, W, H, placed):
    """Chọn vị trí nhãn không chồng lấn nhãn đã vẽ và luôn nằm gọn trong khung ảnh."""
    def clamp(x, y):
        cx = max(2, min(int(round(x)), max(2, W - bw - 2)))
        cy = max(2, min(int(round(y)), max(2, H - bh - 2)))
        return (cx, cy, cx + bw, cy + bh)

    candidates = [
        clamp(x1, y1 - bh - 4),
        clamp(x1 + 3, y1 + 3),
        clamp(x1 + 3, y2 - bh - 3),
        clamp(x1, y2 + 4),
        clamp(x2 - bw, y1 - bh - 4),
        clamp(x2 - bw - 3, y1 + 3),
    ]
    for step in range(1, 5):
        dy = step * (bh + 4)
        candidates.append(clamp(x1 + 3, y1 + 3 + dy))
        candidates.append(clamp(x1, y1 - bh - 4 - dy))

    for rect in candidates:
        if all(_rect_inter_area(rect, p) == 0 for p in placed):
            return rect
    return min(candidates, key=lambda r: sum(_rect_inter_area(r, p) for p in placed))


def draw(img_rgb, items, labels, *, show_corners=True, fill_alpha=14):
    """Vẽ bounding box sắc nét (viền kép + góc nhấn + nhãn bo tròn tránh chồng lấn)."""
    base = Image.fromarray(img_rgb).convert('RGBA')
    if not items:
        return np.array(base.convert('RGB'))
    overlay = Image.new('RGBA', base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    W, H = base.size
    short = min(W, H)
    size = max(13, min(26, round(short / 34)))
    lw = max(2, min(4, round(short / 240)))
    corner_len = max(8, min(22, round(short / 34)))
    radius = max(4, min(8, size // 3))

    font_path = FONT_BOLD_PATH if os.path.exists(FONT_BOLD_PATH) else FONT_PATH
    font = ImageFont.truetype(font_path, size) if os.path.exists(font_path) else ImageFont.load_default()

    # ImageDraw trên lớp RGBA ghi đè điểm ảnh (không pha màu): vẽ nền hay viền bóng của box sau sẽ xóa viền box trước
    # ở chỗ chồng nhau. Vẽ theo lượt: nền mọi box -> viền bóng mọi box -> viền màu + góc mọi box -> nhãn.
    boxes_meta = []
    for it, text in zip(items, labels):
        color = color_for(it['name'])
        x1 = max(1, min(max(1, W - 3), int(round(it['box'][0]))))
        y1 = max(1, min(max(1, H - 3), int(round(it['box'][1]))))
        x2 = max(x1 + 2, min(max(3, W - 1), int(round(it['box'][2]))))
        y2 = max(y1 + 2, min(max(3, H - 1), int(round(it['box'][3]))))
        boxes_meta.append((x1, y1, x2, y2, color, text))
    if fill_alpha > 0:
        fill_layer = Image.new('RGBA', base.size, (0, 0, 0, 0))  # nền mờ chồng nhau thì pha màu, không xóa nhau
        for x1, y1, x2, y2, color, _ in boxes_meta:
            one = Image.new('RGBA', base.size, (0, 0, 0, 0))
            ImageDraw.Draw(one).rectangle([x1, y1, x2, y2], fill=(*color, fill_alpha))
            fill_layer = Image.alpha_composite(fill_layer, one)
        overlay = Image.alpha_composite(overlay, fill_layer)
        d = ImageDraw.Draw(overlay)
    for x1, y1, x2, y2, color, _ in boxes_meta:
        d.rectangle([x1, y1, x2, y2], outline=(18, 14, 12, 120), width=lw + 2)
    for x1, y1, x2, y2, color, _ in boxes_meta:
        d.rectangle([x1, y1, x2, y2], outline=(*color, 240), width=lw)
        if show_corners:
            cl = min(corner_len, max(4, (x2 - x1) // 4), max(4, (y2 - y1) // 4))
            cw = lw + 2
            cc = (*color, 255)
            d.line([(x1, y1 + cl), (x1, y1), (x1 + cl, y1)], fill=cc, width=cw)
            d.line([(x2 - cl, y1), (x2, y1), (x2, y1 + cl)], fill=cc, width=cw)
            d.line([(x1, y2 - cl), (x1, y2), (x1 + cl, y2)], fill=cc, width=cw)
            d.line([(x2 - cl, y2), (x2, y2), (x2, y2 - cl)], fill=cc, width=cw)

    placed = []
    pad_x = max(7, size // 2)
    pad_y = max(4, size // 4)
    for x1, y1, x2, y2, color, text in boxes_meta:
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        bx1, by1, bx2, by2 = _pick_badge_rect(x1, y1, x2, y2, bw, bh, W, H, placed)
        placed.append((bx1, by1, bx2, by2))
        d.rounded_rectangle([bx1 + 1, by1 + 1, bx2 + 1, by2 + 1], radius=radius, fill=(18, 14, 12, 115))
        d.rounded_rectangle([bx1, by1, bx2, by2], radius=radius, fill=(*color, 238),
                            outline=(255, 255, 255, 110), width=1)
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        fg = (24, 20, 18, 255) if lum > 175 else (255, 255, 255, 255)
        d.text((bx1 + pad_x - tb[0], by1 + pad_y - tb[1]), text, fill=fg, font=font)

    return np.array(Image.alpha_composite(base, overlay).convert('RGB'))
