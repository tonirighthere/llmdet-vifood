#!/usr/bin/env python3
"""
app_vifood54.py
===============
Demo ViFood-54: Grounding DINO Swin-T fine-tune trên 54 món Việt.

  Nhận diện  Gemini liệt kê món và viết caption hình thái, detector khoanh hộp cho từng tên món, tính dinh dưỡng
             (caption có bản Việt và Anh, nút VI/EN để đổi; sửa bản nào thì Gemini dịch sang bản kia rồi khoanh lại, không gửi lại ảnh;
             chọn hoặc tắt Gemini trong Tùy chọn, tắt thì chỉ dùng detector 54 lớp)
  Tìm món    Tìm theo câu tiếng Việt / tiếng Anh ("tô phở ở bên trái và chén nước chấm có ớt")
  Món mới    8 món không có hộp người vẽ: tên detector tự gọi và tên sau khi SigLIP chấm lại
  54 món     Tra cứu món và dinh dưỡng

Giao diện "Đĩa men lam": HTML dựng ở đây, kiểu dáng ở ui/style.css, thao tác ở ui/app.js, phông trong ui/fonts (không cần
internet). Gradio chỉ giữ phần truyền ảnh, hàng đợi và bảng Tùy chọn; các nút thật nằm ẩn trong #bridge.

    cd llmdet_vietnamese_food && python app_vifood54.py      # http://localhost:7862
"""
import base64
import collections
import hashlib
import html
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.parse

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mmengine.registry import init_default_scope  # noqa: E402

init_default_scope('mmdet')
import vifood54_core as core  # noqa: E402
import vifood54_vlm as vlm_mod  # noqa: E402

UI = os.path.join(HERE, 'ui')
THUMB_DIR = os.path.join(tempfile.gettempdir(), 'vifood54_ui')  # ảnh nhỏ cắt từ dataset lúc khởi động
NUTRITION = core.Nutrition()
DEFAULT_MODEL = next(iter(core.MODELS))
DEFAULT_OV = next(iter(core.OV_MODELS), None)
NOVEL = core.novel_names()
MAX_TEXT_LEN = 2000
with open(os.path.join(HERE, 'demo_examples_vifood54.json'), encoding='utf-8') as f:
    EXAMPLES = [(os.path.join(core.ROOT, fn), classes) for fn, classes, _ in json.load(f)]


def _ov_examples():
    """Ảnh test đầu tiên (theo id) của từng lớp novel: không chọn ảnh đẹp."""
    try:
        with open(os.path.join(core.ROOT, 'grounding_data/vifood54/annotations_en/instances_test.json'),
                  encoding='utf-8') as f:
            g = json.load(f)
        with open(core.OV_CLASSES_PATH, encoding='utf-8') as f:
            nov = json.load(f)['novel_ids']
    except OSError:
        return []
    ims, seen = {i['id']: i['file_name'] for i in g['images']}, {}
    for a in sorted(g['annotations'], key=lambda x: x['image_id']):
        if a['category_id'] in nov:
            seen.setdefault(a['category_id'], a['image_id'])
    return [(os.path.join(core.ROOT, ims[seen[c]]), core.CLASS_NAMES[c]) for c in nov if c in seen]


OV_EXAMPLES = _ov_examples()

# Ảnh + câu mẫu trang Tìm món: 8 ảnh tập test (khác món với ảnh mẫu trang Nhận diện). 6 câu tiếng Anh rút gọn từ caption gốc
# của ảnh trong grounding_data/vifood54/annotations_en/claude_grounding_test_withL2.jsonl (giữ tên món và vị trí, bỏ phần tả);
# 2 câu tiếng Việt viết theo đúng ảnh.
_GROUND_SET = [
    ('pho_multi_dish_00353', 'phở, rau sống, thịt bò',
     'A large bowl of pho noodle soup is in the center. In the bottom right corner there is a basket of fresh herbs and '
     'greens. Three servings of sliced beef are in the center and at the bottom.'),
    ('com_tam_detail_00036', 'cơm tấm, heo quay, giò lụa',
     'A large plate of broken rice is in the center. In the center there is a plate of roast pork. In the top right corner '
     'is a plate of vietnamese pork ham.'),
    ('banh_mi_multi_dish_00073', 'bánh mì, giò lụa, rau sống',
     'Across the table there are several servings of vietnamese pork ham. On the left there are three pieces of baguette '
     'sandwich. At the top there is a plate of fresh herbs and greens.'),
    ('banh_cuon_detail_00048', 'bánh cuốn, bún thịt nướng',
     'Across the table there are three servings of steamed rice rolls. Two bowls of grilled pork noodle bowl are in the top '
     'left corner and in the bottom right corner.'),
    ('bun_rieu_detail_00086', 'bún riêu, quẩy, rau sống',
     'Three bowls of crab noodle soup are scattered across the table. On the left there is a basket of fresh herbs and '
     'greens. In the center there is a plate of fried dough sticks.'),
    ('goi_detail_00020', 'gà quay, gỏi, đồ chấm',
     'A large plate of roasted chicken is at the bottom. Two servings of shredded salad are in the top left corner and in '
     'the top right corner. In the bottom left corner there is a small bowl of dipping sauce.'),
    ('com_chien_multi_dish_00015', 'cơm chiên, cua', 'Ở chính giữa có một đĩa cơm chiên, phía trên là một con cua.'),
    ('xoi_xeo_multi_dish_00038', 'xôi, giò lụa', 'Hai phần xôi ở góc trên bên phải và phía dưới, một đĩa giò lụa ở góc dưới bên phải.'),
]
GROUND_EXAMPLES = [(os.path.join(core.ROOT, 'vifood_2999_extracted', fn + '.jpg'), names, cap) for fn, names, cap in _GROUND_SET]

# ───────────────────────────── tiện ích ─────────────────────────────

esc = html.escape


def num(x, d=2):
    """Số thập phân kiểu Việt (dấu phẩy)."""
    return f'{x:.{d}f}'.replace('.', ',')


def fmt_int(x):
    return f'{round(x):,}'.replace(',', '.')


def fmt_ms(ms):
    if ms < 1000:
        return f'{ms:.0f} ms'
    return f'{num(ms / 1000, 2 if ms < 2000 else 1)} s'


def short_model(name):
    return (name or '').split(':', 1)[0].strip()


def _clamp_thr(thr):
    try:
        return max(0.05, min(0.95, float(thr)))
    except (TypeError, ValueError):
        return 0.3


def _clean_text(text):
    return (text or '').strip()[:MAX_TEXT_LEN]


# ───────────────────────────── mảnh ghép HTML ─────────────────────────────

LAM, OT, NGHE, RAU = '#1D3BE0', '#D92D0F', '#FFC01F', '#12945A'
# (màu hộp, màu chữ trên nhãn): mỗi món trong một ảnh một màu, tương phản chữ >= 4,5:1
PALETTE = [('#0B8450', '#fff'), ('#D92D0F', '#fff'), ('#FF8A00', '#0B1437'), ('#7A3FF2', '#fff'), ('#007F9E', '#fff'),
           ('#E0246E', '#fff'), ('#FFC01F', '#0B1437'), ('#1D3BE0', '#fff'), ('#8A4B12', '#fff'), ('#4C5C1E', '#fff')]


def icon(paths):
    return (f"<svg viewBox='0 0 24 24' width='24' height='24' fill='none' stroke='currentColor' stroke-width='2.1' "
            f"stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{paths}</svg>")


IC_IMAGE = icon("<path d='M10.3 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v10l-3.1-3.1a2 2 0 0 0-2.814.014L6 21'/>"
                "<path d='m14 19.5 3-3 3 3'/><path d='M17 22v-5.5'/><circle cx='9' cy='9' r='2'/>")
IC_CAM = icon("<path d='M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z'/><circle cx='12' cy='13' r='3'/>")
IC_OPT = icon("<path d='M21 5h-7M10 5H3M21 12h-9M8 12H3M21 19h-5M12 19H3M14 3v4M8 10v4M16 17v4'/>")
IC_FIND = icon("<path d='m21 21-4.34-4.34'/><circle cx='11' cy='11' r='8'/>")
IC_EDIT = icon("<path d='M13 21h8M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 "
               ".623.622l4.353-1.32a2 2 0 0 0 .83-.497z'/>")
IC_UNDO = icon("<path d='M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/><path d='M3 3v5h5'/>")
IC_X = icon("<path d='M18 6 6 18M6 6l12 12'/>")
IC_WARN = icon("<path d='m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3M12 9v4M12 17h.01'/>")


def plate(inner='', cls='', arcs=None):
    """Chiếc đĩa men lam. arcs: list (tỉ lệ, màu) vẽ lên vành đĩa (đa lượng); không có thì vành là hoa văn lá."""
    g = ["<circle cx='250' cy='250' r='246' fill='#fff'/>"]
    if arcs:
        r, tot = 218, max(sum(a for a, _ in arcs), 1e-6)
        full, off = 2 * math.pi * r, 0.0
        g.append(f"<circle cx='250' cy='250' r='{r}' fill='none' stroke='#EEF2FD' stroke-width='40'/>")
        for v, col in arcs:
            seg = full * v / tot
            if seg > 9:
                g.append(f"<circle class='arc' cx='250' cy='250' r='{r}' fill='none' stroke='{col}' stroke-width='40' "
                         f"stroke-dasharray='{seg - 9:.1f} {full:.1f}' stroke-dashoffset='{-off - 4.5:.1f}' "
                         f"transform='rotate(-90 250 250)'/>")
            off += seg
        g.append(f"<circle cx='250' cy='250' r='180' fill='none' stroke='{LAM}' stroke-width='2.5'/>")
    else:
        g.append(f"<g fill='none' stroke='{LAM}'><circle cx='250' cy='250' r='236' stroke-width='7'/>"
                 "<circle cx='250' cy='250' r='225' stroke-width='1.8'/><circle cx='250' cy='250' r='172' stroke-width='1.8'/>"
                 "<circle cx='250' cy='250' r='166' stroke-width='4.5'/></g><g class='rim'>")
        for i in range(20):
            g.append(f"<g transform='rotate({18 * i} 250 250)'><path d='M250 34C262 44 262 58 250 70 238 58 238 44 250 34Z' fill='{LAM}'/>"
                     f"<path d='M250 40V66' stroke='#fff' stroke-width='1.6'/></g><g transform='rotate({18 * i + 9} 250 250)'>"
                     f"<path d='M232 62Q250 44 268 62' fill='none' stroke='{LAM}' stroke-width='3.4' stroke-linecap='round'/>"
                     f"<circle cx='250' cy='42' r='3.6' fill='{LAM}'/></g>")
        g.append('</g>')
    return (f"<div class='plate {cls}'><svg viewBox='0 0 500 500' aria-hidden='true'>{''.join(g)}</svg>"
            f"<div class='pc'>{inner}</div></div>")


def file_url(path):
    return 'gradio_api/file=' + urllib.parse.quote(path.replace(os.sep, '/'))


def thumb(path, box=None, size=280):
    """Ảnh vuông nhỏ (cắt theo box nếu có) để hiện trên đĩa; thiếu ảnh gốc thì trả ''."""
    if not os.path.exists(path):
        return ''
    out = os.path.join(THUMB_DIR, hashlib.sha1(f'{path}|{box}|{size}'.encode()).hexdigest()[:16] + '.jpg')
    if not os.path.exists(out):
        os.makedirs(THUMB_DIR, exist_ok=True)
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im = im.crop(box) if box else im
                ImageOps.fit(im, (size, size), Image.LANCZOS).save(out, quality=86)
        except OSError:
            return ''
    return file_url(out)


def data_uri(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def colors_for(names):
    """Tên món -> (chỉ số, màu hộp, màu chữ), theo thứ tự xuất hiện."""
    return {n: (i, *PALETTE[i % len(PALETTE)]) for i, n in enumerate(dict.fromkeys(names))}


def photo(image, items=(), cmap=None, text=lambda i: i['name']):
    """Ảnh + hộp. Mỗi món có tối đa 2 nhãn (nhiều hơn thì chỉ hộp điểm cao nhất), điểm hiện khi rê chuột."""
    h, w = image.shape[:2]
    cmap = cmap or colors_for(i['name'] for i in items)
    n, seen, boxes, tags = collections.Counter(i['name'] for i in items), set(), [], []
    order = sorted(range(len(items)), key=lambda k: -items[k]['score'])
    for k in order:
        it = items[k]
        d, c, ink = cmap[it['name']]
        x1, y1, x2, y2 = (max(0.0, min(v, m)) for v, m in zip(it['box'], (w, h, w, h)))
        css = f'--c:{c};--k:{ink}'
        boxes.append(((x2 - x1) * (y2 - y1), f"<div class='bx' data-d='{d}' data-b='{k}' style='{css};left:{x1 / w:.2%};"
                      f"top:{y1 / h:.2%};width:{(x2 - x1) / w:.2%};height:{(y2 - y1) / h:.2%}'></div>"))
        off = '' if n[it['name']] <= 2 or it['name'] not in seen else ' off'
        seen.add(it['name'])
        tags.append(f"<span class='tg{off}' data-d='{d}' data-b='{k}' style='{css}'>{esc(text(it))}<b>{num(it['score'])}</b></span>")
    boxes = ''.join(b for _, b in sorted(boxes, key=lambda t: -t[0]))  # hộp nhỏ vẽ sau để rê chuột tới được
    return (f"<div class='pic' style='--r:{w / h:.4f}'><img src='{data_uri(image)}' alt='Ảnh bữa ăn'>"
            f"{boxes}{''.join(tags)}</div>")


def highlight(sentence, cmap, missing=()):
    """Tô tên món trong câu cùng màu với hộp; món không tìm thấy thì gạch ngang."""
    hits = (core.parse_sentence_en if core.is_english(sentence) else core.parse_sentence)(sentence)
    out, pos = [], 0
    for h in hits:
        s, e = h['span']
        if s < pos:
            continue
        c = cmap.get(h['name'])
        miss = " class='miss'" if h['name'] in missing or not c else f" style='--c:{c[1]}'"
        out += [esc(sentence[pos:s]), f"<mark{miss}>{esc(sentence[s:e])}</mark>"]
        pos = e
    return ''.join(out) + esc(sentence[pos:])


def drop_plate():
    return plate(f"<button class='btn' data-act='choose'>{IC_IMAGE}Chọn ảnh</button>"
                 f"<button class='ib' data-act='cam' title='Chụp ảnh' aria-label='Chụp ảnh'>{IC_CAM}</button>", 'drop')


def circles(rows, names=False):
    """rows: (đường dẫn ảnh, tên). Thiếu ảnh thì bỏ qua."""
    out = []
    for i, (path, name) in enumerate(rows):
        t = thumb(path)
        if t:
            out.append(f"<button class='cir' data-act='pick' data-i='{i}' title='{esc(name)}' aria-label='{esc(name)}'>"
                       f"<img src='{t}' alt=''>{esc(name) if names else ''}</button>")
    return ''.join(out)


AGAIN = f"<button class='btn again' data-act='again'>{IC_IMAGE}Ảnh khác</button>"

# ───────────────────────────── màn hình ─────────────────────────────

# Góp ý GVHD: nêu giới hạn của phần dinh dưỡng và dị ứng ở mọi kết quả dinh dưỡng (bấm dòng cảnh báo để xem đủ)
LIMITS_TEXT = (
    'Dinh dưỡng chỉ mang tính minh họa: kcal và đa lượng lấy từ khẩu phần điển hình của món, '
    'khẩu phần suy từ số miếng hoặc diện tích box (không cân, không biết công thức thật, dầu mỡ, nước dùng). '
    'Cảnh báo dị ứng dựa trên thành phần thường gặp, có thể thiếu hoặc thừa. Không dùng cho chẩn đoán, '
    'chế độ ăn điều trị hay người có dị ứng nặng: hãy hỏi người bán / xem thành phần thực tế và tham khảo chuyên gia dinh dưỡng.'
)

ALLERGEN = {'giáp xác (tôm, cua)': 'tôm cua', 'cá / nước mắm': 'cá, nước mắm', 'gluten (lúa mì)': 'lúa mì',
            'nhuyễn thể (mực, ngao, sò, ốc, hàu)': 'mực, ốc, hàu'}


def scene(cls=''):
    """Thẻ mở của một màn hình. Dấu thời gian để Gradio luôn vẽ lại: HTML trùng hệt lần trước thì trình duyệt không nhận
    được tín hiệu đã xong và cứ quay mãi."""
    return f"<div class='sc{cls}' data-t='{time.time_ns()}'>"


def start_view():
    return (f"<div class='sc start'><div class='l'><h1 class='hi'>Mâm này<br>có gì?</h1>"
            f"<div class='cirs'>{circles([(p, ', '.join(c)) for p, c in EXAMPLES])}</div></div><div class='pan'>{drop_plate()}</div></div>")


def loading_view(image, word):
    disc = plate(f"<span class='hi w'>{word}</span>", 'load')
    return (f"<div class='sc'><div class='pan'><div class='pic' style='--r:{image.shape[1] / image.shape[0]:.4f}'>"
            f"<img src='{data_uri(image)}' alt='Ảnh bữa ăn'><i class='scan'></i></div></div>"
            f"<div class='side mid' style='--d:46rem'>{disc}</div>{AGAIN}</div>")


def caption_box(st):
    meta = ' · '.join(st['meta'])
    return (f"<button class='ib edit' data-act='edit' title='Sửa câu mô tả' aria-label='Sửa câu mô tả'>{IC_EDIT}</button>"
            f"<div class='cap'><textarea data-l='vi' aria-label='Câu tiếng Việt' spellcheck='false'>{esc(shown_caption(st, 'vi'))}</textarea>"
            f"<textarea data-l='en' aria-label='Câu tiếng Anh' spellcheck='false'>{esc(shown_caption(st, 'en'))}</textarea><div>"
            f"<button class='ib' data-act='close' title='Đóng' aria-label='Đóng'>{IC_X}</button>"
            f"<button class='ib' data-act='undo' title='Khôi phục' aria-label='Khôi phục'>{IC_UNDO}</button>"
            f"<button class='ve' data-act='lang' title='Đổi tiếng Việt / tiếng Anh' aria-label='Đổi tiếng Việt / tiếng Anh'><i>VI</i><i>EN</i></button>"
            f"<small>{esc(meta)}</small><button class='btn' data-act='recap'>Khoanh lại</button></div></div>")


def nutrition_view(items, cmap, shape, captions=()):
    """Đĩa kcal + đa lượng + danh sách món. Món ngoài 54 lớp hiện nhãn 'mới', không cộng vào tổng và được nêu tên ở dòng cuối."""
    if not items:
        return "<div class='side mid'><span class='hi none'>Không thấy món</span></div>"
    portions = [p for p in NUTRITION.portions(items, shape, captions) if p]
    s = NUTRITION.summarize(portions)
    macro = (('Đạm', 'protein', RAU), ('Tinh bột', 'carbs', NGHE), ('Béo', 'fat', OT))
    kcal = {n: round(sum(p['kcal'] for p in portions if p['name'] == n)) for n in cmap}  # tổng = cộng đúng các dòng đang hiện
    total = fmt_int(sum(kcal.values())) if portions else '–'
    disc = plate(f"<span class='hi n{' xl' if len(total) > 4 else ''}'>{total}</span><span class='u'>kcal</span>",
                 arcs=[(s['pct'][k], c) for _, k, c in macro] if portions else None)
    mc = ''.join(f"<div style='--c:{c}' title='{num(s[k + '_g'], 1)} g · {s['pct'][k]}% năng lượng'><i></i>{n}"
                 f"<b>{fmt_int(s[k + '_g']) if portions else '–'}<small>g</small></b></div>" for n, k, c in macro)
    rows = []
    for name, (d, c, _) in cmap.items():
        mine = [i for i in items if i['name'] == name]
        qs = [p for p in portions if p['name'] == name]
        n = sum(q['scale'] > 0 for q in qs) if qs else len(mine)  # hộp quanh đĩa đã có hộp từng miếng thì không đếm
        cnt = f'<small>×{n}</small>' if n > 1 else ''
        tip = ', '.join(dict.fromkeys(q['portion_label'] for q in qs if q['portion_label'])) or 'Món ngoài 54 lớp, chưa có dữ liệu dinh dưỡng'
        val = f'<b>{fmt_int(kcal[name])}</b>' if qs else '<b>–</b>'
        rows.append(f"<div class='row' data-d='{d}' style='--c:{c}' title='{esc(tip)}'><i></i>"
                    f"<span class='{'' if qs else 'new'}'>{esc(name)}</span>{cnt}{val}</div>")
    skipped = [n for n in cmap if any(i.get('open') and i['name'] == n for i in items)]
    if skipped:
        rows.append(f"<p class='nt'>Chưa tính kcal của {esc(', '.join(skipped))}</p>")
    al = ' · '.join(ALLERGEN.get(a, a) for a in s['allergens'])
    lim = (f"<details class='lim'><summary>{IC_WARN}<span>{f'<b>{esc(al)}</b>' if al else ''}<em>Ước tính, chỉ để tham khảo</em></span>"
           f"</summary><p>{LIMITS_TEXT}</p></details>")
    return (f"<div class='side'><div class='kc'>{disc}<div class='mc'>{mc}</div></div>"
            f"<div class='ds'>{''.join(rows)}</div>{lim}</div>")


def result_view(st):
    items, image = st['items'], st['image']
    cmap = colors_for(i['name'] for i in items)
    return (f"{scene()}<div class='pan'>{photo(image, items, cmap)}{caption_box(st)}</div>"
            f"{nutrition_view(items, cmap, image.shape, (st['caption_vi'], st['caption']))}{AGAIN}</div>")


def ground_view(image=None, items=(), cmap=None, label=lambda i: i['name']):
    side = f"<div class='col'>{circles([(p, n) for p, n, _ in GROUND_EXAMPLES])}</div>"
    if image is None:
        return f"{scene()}<div class='pan'>{drop_plate()}</div>{side}</div>"
    return (f"{scene()}<div class='pan'>{photo(image, items, cmap, label)}</div>"
            f"{side}{AGAIN}</div>")


def band(inner='', long=False):
    return (f"<div class='band{' long' if long else ''}'><div class='q' contenteditable='true' role='textbox' aria-label='Câu mô tả' spellcheck='false' "
            f"data-ph='Tô phở bên trái, chén nước chấm có ớt'>{inner}</div>"
            f"<button class='btn' data-act='find'>{IC_FIND}Tìm</button></div>")


# AP trên 175 hộp món mới của tập test (báo cáo, mục 4.7); trần = B1-EN-lr*, có hộp người vẽ cả 54 món
OV_BARS = [('Chưa học', 0.071, '#8E9CD0'), ('Giám sát yếu', 0.556, LAM), ('SigLIP', 0.608, OT), ('Trần', 0.618, '#0E1B66')]


def ov_view(image=None, det=(), sig=()):
    bars = ''.join(f"<div style='--c:{c}'><span>{n}<b>{num(v, 3)}</b></span><i style='width:{v / OV_BARS[-1][1]:.1%}'></i></div>"
                   for n, v, c in OV_BARS)
    if image is None:
        left, right = drop_plate(), plate()
    else:
        cmap = colors_for([i['name'] for i in det] + [i['name'] for i in sig])
        left, right = photo(image, det, cmap), photo(image, sig, cmap)
    return (f"{scene(' ov')}<div class='cirs'>{circles(OV_EXAMPLES, True)}</div><div class='r'>"
            f"<div class='pan'><span class='lb'>Detector</span>{left}</div><div class='pan'><span class='lb'>SigLIP</span>{right}</div>"
            f"<div class='bars'><h2 class='hi' title='AP trên 175 hộp món mới của tập test'>AP món mới</h2>{bars}</div></div>"
            f"{AGAIN if image is not None else ''}</div>")


def dish_data():
    """Dữ liệu trang 54 món cho ui/app.js (lọc và xem chi tiết ngay ở trình duyệt)."""
    with open(os.path.join(UI, 'dish_photos.json'), encoding='utf-8') as fh:
        photos = json.load(fh)
    out = []
    for c in core.TAXONOMY:
        n, e = c['name'], NUTRITION.db[c['name']]
        fn, box = photos.get(n, (None, None))
        group = core.SUPERCATEGORIES.get(c.get('supercategory', ''), {}).get('name', '')
        al = [ALLERGEN.get(a, a) for a in e.get('allergens', [])]
        out.append(dict(
            n=n, en=core.PROMPT_EN[n], k=fmt_int(e['calories_kcal']), s=e['serving'], m=[e['protein_g'], e['carbs_g'], e['fat_g']],
            a=al, v=c['visual']['definition'], t=thumb(os.path.join(core.ROOT, fn), tuple(box)) if fn else '', new=n in NOVEL,
            h=' '.join([n, core.PROMPT_EN[n], group, *c.get('aliases', []), *al, 'món mới' if n in NOVEL else ''])))
    return out


def dish_view(dishes):
    cells = ''.join(
        f"<button class='cir' data-act='dish' data-i='{i}'>"
        + (f"<img src='{d['t']}' alt='' loading='lazy'>" if d['t'] else "<span class='nop'></span>")
        + f"<span class='{'new' if d['new'] else ''}'>{esc(d['n'])}</span></button>" for i, d in enumerate(dishes))
    macro = ''.join(f"<div style='--c:{c}'>{n}<b><span></span><small>g</small></b></div>"
                    for n, c in (('Đạm', RAU), ('Tinh bột', NGHE), ('Béo', OT)))
    disc = plate().replace('</svg>', "</svg><img alt=''>", 1)
    return (f"<div class='sc dic'><div class='l'><label class='se'>{IC_FIND}<input id='dq' placeholder='Tìm món' autocomplete='off'></label>"
            f"<div class='grid'>{cells}</div></div><aside class='det'>{disc}<h2 class='hi'></h2>"
            f"<div class='hi n'><span></span><small>kcal</small></div><div class='m'>{macro}</div>"
            f"<div class='al'>{IC_WARN}<span></span></div></aside></div>")


# ───────────────────────────── xử lý: Nhận diện ─────────────────────────────

def _caption_for(vlm, model_name):
    """Caption đưa vào detector: mô hình *-EN dùng caption tiếng Anh của Gemini (nếu có), mô hình tiếng Việt dùng caption Việt."""
    if core.is_en(model_name) and vlm.get('caption_en'):
        return vlm['caption_en']
    return vlm.get('caption') or ''


def _need_image(image):
    if image is None or getattr(image, 'size', 0) == 0:
        raise gr.Error('Chọn ảnh trước.', title='Chưa có ảnh')


def _prep_image(image, max_side=1600):
    """Chuẩn hóa ảnh đầu vào thành mảng RGB uint8 và thu gọn cạnh dài > max_side để giữ box mượt và an toàn bộ nhớ."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        arr = np.asarray(Image.fromarray(arr).resize((nw, nh), Image.LANCZOS), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def _ensure_loaded(model_name, with_siglip=False):
    """Nạp mô hình trước khi đo giờ, để thời gian nạp lạnh không lẫn vào độ trễ suy luận."""
    if not core.is_loaded(model_name):
        core.load_model(model_name)
    if with_siglip and not core.is_siglip_loaded():
        core.load_siglip()


def _check_model(model_name, table_map):
    if model_name not in table_map:
        raise gr.Error('Mô hình được chọn không có sẵn trên máy này.', title='Mô hình không hợp lệ')


def _ground_caption(image, caption, dishes, thr, model_name, only_listed=False, cap_counts=True, top1_thr=0.1,
                    add_missing=True, weak=None):
    """Caption -> box. Mô hình *-EN có học caption nhận nguyên caption tiếng Anh; mô hình chỉ học OD tự chuyển sang
    prompt tên món để giữ R@1 cao; caption tiếng Việt đưa vào mô hình *-EN chỉ còn tên món.
    add_missing=False: không tự chèn thêm câu cho món trong `dishes` mà caption không nhắc (tránh Gemini liệt kê dư /
    lệch alias làm detector bị ép khoanh sai).
    weak: list để nhận thêm hộp dưới ngưỡng một chút của các món trong 54 lớp, cho core.settle_open() dùng khi còn thiếu."""
    def ground(text):
        low = 1 if weak is None else core.SLACK
        items = core.ground(image, model_name, text, thr * low, top1_thr=top1_thr * low)[1]
        if weak is not None:
            weak.extend(i for i in items if i['score'] < thr and core.BY_NAME.get(i['name'], {}).get('group') != 'catch_all')
            items = [i for i in items if i['score'] >= thr]
        return items

    en_model = core.is_en(model_name)
    has_cap = core.supports_caption(model_name)
    is_en_cap = en_model and core.is_english_text(caption)

    if not has_cap:
        if dishes:
            names = [d['name'] for d in dishes]
            prompt = '. '.join((core.PROMPT_EN[n] if en_model else n) for n in names) + '.'
            items = ground(prompt)
            if cap_counts:
                items = vlm_mod.keep_counts(items, dishes)
            warn = [f'{short_model(model_name)} chỉ học OD: tự chuyển sang prompt tên món (R@1 cao hơn caption dài)']
            return prompt, warn, items, en_model
        hits = core.parse_sentence_en(caption) if is_en_cap else core.parse_sentence(caption)
        if not hits:
            return '', [], [], en_model
        names = list(dict.fromkeys(h['name'] for h in hits))
        prompt = '. '.join((core.PROMPT_EN[n] if en_model else n) for n in names) + '.'
        items = ground(prompt)
        return prompt, [f'{short_model(model_name)} chỉ học OD: rút gọn về prompt tên món'], items, en_model

    use_en = en_model and (is_en_cap or (not caption.strip() and bool(dishes)))
    fill_dishes = dishes if add_missing else ()
    if use_en:
        caption, warnings = vlm_mod.prepare_caption_en(caption, fill_dishes)
        found = core.parse_sentence_en(caption)
    else:
        caption, warnings = vlm_mod.prepare_caption(caption, fill_dishes)
        found = core.parse_sentence(caption)
        if en_model and found:
            warnings = warnings + ['detector chỉ dùng tên món trong caption tiếng Việt (bỏ vị trí, hình thái)']
    if not found:
        return caption, warnings, [], use_en
    items = ground(caption)
    listed = {d['name'] for d in dishes}
    if only_listed and listed:  # tên lớp dùng để tả thành phần ("topped with shrimp") không thành một món riêng
        items = [i for i in items if i['name'] in listed]
    if cap_counts and dishes:
        items = vlm_mod.keep_counts(items, dishes)
    return caption, warnings, items, use_en


def _limits(vlm, captions):
    """Số phần Gemini thấy của mỗi món trong 54 lớp; câu nói rõ số lượng ('hai chiếc bánh xèo') thì theo câu."""
    return {d['name']: NUTRITION.measure(d['name'], captions)[2] or d['count'] for d in vlm.get('dishes') or []}


def _add_open(image, items, vlm, thr, model_name, weak=(), limits=None):
    """Thêm box cho món ngoài 54 lớp mà Gemini gọi tên (từ vựng mở, thử nghiệm); trùng đĩa với món đã có thì phân xử. Cuối cùng
    bù các món còn thiếu bằng hộp dưới ngưỡng một chút (`weak`: của món trong 54 lớp) trên đĩa còn trống."""
    extra, low = vlm.get('other_open') or [], []
    found = core.detect_open(image, model_name, extra, thr=thr, weak=low)
    return core.settle_open(image, model_name, items, found, extra, weak=[*low, *weak], limits=limits)


_PLURAL_WORDS = {'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'several', 'many', 'some',
                 'multiple'}


def _plural_en(name):
    if name.endswith('s'):
        return name
    if name.endswith('y') and name[-2:-1] not in 'aeiou':
        return name[:-1] + 'ies'
    if name.endswith(('x', 'ch', 'sh', 'o')):
        return name + 'es'
    return name + 's'


def _open_score(o, sent, key):
    """Tỉ lệ từ (dài > 2) trong tên riêng `o[key]` xuất hiện trong câu (cho phép số nhiều: egg/eggs)."""
    low = sent.lower()
    ws = [w for w in re.findall(r'\w+', (o.get(key) or '').lower()) if len(w) > 2]
    hit = sum(1 for w in ws if w in low or (len(w) > 4 and w[:-1] in low))
    return hit / max(len(ws), 1)


def _name_catch_all(vlm):
    """Caption Gemini gọi món bằng lớp gom ('other dish' / 'món ăn khác') nhưng lại đặt tên riêng cho chính món đó ở mục
    ngoài 54 lớp -> thay mỗi lần nhắc lớp gom bằng tên riêng. Khớp theo câu chứa lần nhắc đó (câu tả 'cherry tomatoes' ->
    tên 'cherry tomato'); có lần nhắc không khớp được
    thì giữ nguyên caption.
    Trả bản sao vlm (không sửa cache)."""
    opens = [o for o in vlm.get('other_open') or [] if o.get('name_vi')]
    if not opens:
        return vlm
    out = dict(vlm)
    for key, ckey, parse in (('name_en', 'caption_en', core.parse_sentence_en),
                             ('name_vi', 'caption', core.parse_sentence)):
        text = vlm.get(ckey) or ''
        hits = [h for h in parse(text) if core.BY_NAME.get(h['name'], {}).get('group') == 'catch_all']
        if not hits or any(not o.get(key) for o in opens):
            continue
        assign, used, starts = [], set(), []
        for h in hits:
            st = max(text.rfind(c, 0, h['span'][0]) for c in '.!?') + 1
            ends = [i for i in (text.find(c, h['span'][1]) for c in '.!?') if i >= 0]
            sent = (text[st:h['span'][0]] + ' ' + text[h['span'][1]:min(ends) if ends else len(text)])
            cand = [(_open_score(o, sent, key), k) for k, o in enumerate(opens) if k not in used]
            if len(hits) == 1:  # một lần nhắc tả nhiều món ("other dish ... corn, sweet potatoes, eggs") -> đủ các tên
                ks = [k for sc, k in cand if sc > 0]
            else:
                best = max(cand, default=(0, None))
                ks = [best[1]] if best[0] > 0 else []
            if not ks:
                assign = None
                break
            used.update(ks)
            assign.append(ks)
            starts.append(not text[st:h['span'][0]].strip())
        if assign is None:  # có lần nhắc không khớp được tên riêng nào -> không đoán, giữ nguyên caption
            continue
        parts, pos, verb_fix = [], 0, []
        for h, ks, at_start in zip(hits, assign, starts):
            a, b = h['span']
            names = [opens[k][key] for k in ks]
            if len(names) == 1:
                name = names[0]
                if key == 'name_en':
                    prev = re.findall(r'\w+', text[max(0, a - 20):a].lower())
                    if prev and (prev[-1] in _PLURAL_WORDS or (prev[-1].isdigit() and int(prev[-1]) > 1)):
                        name = _plural_en(name)
            else:
                name = ', '.join(names[:-1]) + (' and ' if key == 'name_en' else ' và ') + names[-1]
                if key == 'name_en' and text[b:b + 4] == ' is ':  # "corn, sweet potato and eggs is" -> are
                    verb_fix.append(b)
            if at_start:
                name = name[:1].upper() + name[1:]
            parts += [text[pos:a], name]
            pos = b
            if b in verb_fix:
                parts.append(' are')
                pos = b + 3
        parts.append(text[pos:])
        out[ckey] = ''.join(parts)
    return out


def _state(image, items, vlm, caption, model_name, det_ms):
    """Mọi thứ màn hình kết quả cần. caption: câu thật sự đưa vào detector (ô EN); caption_vi: cùng nội dung bằng tiếng
    Việt; opens: món ngoài 54 lớp đang tìm; meta: dòng nhỏ trong khung sửa câu."""
    if vlm.get('offline'):
        src = 'không dùng Gemini'
    elif vlm.get('error'):
        src = 'Gemini lỗi, dùng 54 món'
    else:
        src = f"Gemini {vlm_mod.MODELS.get(vlm.get('model'), '')} {'(đã lưu)' if vlm.get('cached') else fmt_ms(vlm.get('ms', 0))}"
    return dict(image=image, items=sorted(items, key=lambda i: -i['score']), vlm=vlm, caption=caption,
                caption_vi='' if vlm.get('offline') or vlm.get('error') else vlm.get('caption') or '',
                opens=vlm.get('other_open') or [],
                meta=[short_model(model_name), src, fmt_ms(det_ms)])


def name_dishes(image, gemini):
    """Bước 1: Gemini liệt kê món và viết caption. gemini: tên model; để trống thì không gửi ảnh ra ngoài."""
    if not gemini:
        return dict(dishes=[], other=[], other_open=[], caption='', caption_en='', description='',
                    model='—', ms=0, cached=False, error=None, offline=True)
    return vlm_mod.describe(image, gemini)


def locate(image, vlm, thr, model_name):
    """Bước 2: khoanh hộp theo caption; không có Gemini (tắt hoặc lỗi) thì dùng prompt đủ 54 tên."""
    _ensure_loaded(model_name)
    t0 = time.time()
    if vlm.get('offline') or vlm.get('error'):
        items = core.detect(image, model_name, thr)
        return _state(image, items, vlm, '', model_name, (time.time() - t0) * 1000)
    vlm = _name_catch_all(vlm)  # 'other dish' trong caption -> tên riêng Gemini đặt cho món ngoài 54 lớp
    raw_cap = _caption_for(vlm, model_name)
    # Ưu tiên đúng caption_en (hoặc caption VI với mô hình VI): nếu caption đã nhắc >= 1 món (hoặc đã có món ngoài 54 lớp
    # có thể khoanh) thì không tự chèn thêm câu từ `dishes`, tránh hallucination / lệch alias ép detector khoanh bậy.
    en_model = core.is_en(model_name)
    raw_has_dish = bool((core.parse_sentence_en if en_model and core.is_english_text(raw_cap) else core.parse_sentence)(raw_cap))
    usable_open = [o for o in vlm.get('other_open') or [] if o.get('name_vi') and (o.get('name_en') or not en_model)]
    weak: list[dict] = []
    caption, _, items, _ = _ground_caption(
        image, raw_cap, vlm['dishes'], thr, model_name, only_listed=True, cap_counts=True, top1_thr=thr,
        add_missing=not raw_has_dish and not usable_open, weak=weak)
    if not caption.strip() and raw_cap:  # caption không có món nào trong 54 lớp: vẫn hiện để người dùng xem / sửa
        caption = raw_cap
    if usable_open:
        # Gemini đã gọi tên riêng dùng được cho món ngoài 54 lớp -> lớp gom (món ăn khác / món tráng miệng) thường là
        # chính món đó bị liệt kê lần hai; box của nó dễ lệch (vd. khoanh lá trang trí) và cộng sai dinh dưỡng -> bỏ.
        items = [i for i in items if core.BY_NAME.get(i['name'], {}).get('group') != 'catch_all']
    items = _add_open(image, items, vlm, thr, model_name, weak, _limits(vlm, (vlm.get('caption'), caption)))
    return _state(image, items, vlm, caption, model_name, (time.time() - t0) * 1000)


def run_detect(image, thr, model_name, gemini=vlm_mod.CHOICES[0]):
    """Cả hai bước, không có màn chờ. -> dict trạng thái cho result_view()."""
    _need_image(image)
    _check_model(model_name, core.MODELS)
    image = _prep_image(image)
    return locate(image, name_dishes(image, gemini), _clamp_thr(thr), model_name)


_OPEN_HEAD_RE = re.compile(r'\b(?:bowl|plate|dish|serving|cup|pot|tray|basket|piece)s?\s+of\s+(.+?)'
                           r'(?=\s+(?:is|are)\b|[,.;!?]|$)', re.IGNORECASE)
_LABEL_RE = re.compile(r'\s*\(([^()]+)\)')


# Gemini hay liệt kê món ngoài 54 lớp mà không tả trong caption. Hai ô câu hiện thêm một câu nêu các món đó, để người dùng
# thấy món nào đang được tìm và xóa được tên không muốn tìm. Câu thêm này không bao giờ đưa vào detector hay gửi đi dịch.
_ALSO = {'vi': 'Ngoài ra có', 'en': 'Also on the table:'}
_ALSO_RE = {'vi': re.compile(r'(?<!\w)Ngoài ra có(?!\w)[ \t]*([^.!?\n]*)[.!?]?', re.IGNORECASE),
            'en': re.compile(r'(?<!\w)Also on the table:[ \t]*([^.!?\n]*)[.!?]?', re.IGNORECASE)}
_RICE_PART_RE = re.compile(r'\b(?:(?:white|flat|fresh|thin|thick)\s+)*rice (?:noodle|vermicelli|paper|cake|flour)s?\b', re.IGNORECASE)
_QTY_EN = r'(?:an?|the|some|one|two|three|four|five|six|seven|eight|nine|ten|several|many|\d+)'
_NAME_KEY = {'vi': 'name_vi', 'en': 'name_en'}


def _label(o, lang):
    """Tên món trong câu thêm: bỏ dấu câu nằm trong tên ('Dr. Pepper'), vì dấu phẩy và dấu chấm dùng để tách danh sách."""
    return ' '.join(re.sub(r'[.,!?\n]', ' ', o.get(_NAME_KEY[lang]) or '').split())


def _open_heads(text):
    """Câu tiếng Anh -> [(khớp nhãn trong ngoặc, tên)] của các món ngoài 54 lớp trong 'a bowl of ... is'."""
    heads = [(_LABEL_RE.search(m.group(1)), _LABEL_RE.sub('', m.group(1)).strip()) for m in _OPEN_HEAD_RE.finditer(text)]
    return [(label, name) for label, name in heads if name and not core.parse_sentence_en(name)]  # 54 lớp: ground() đã lo


def _mentions(text, o, lang):
    """Câu có gọi món ngoài 54 lớp `o` không. Tên khớp nguyên cụm, trừ khi chỉ là một phần của tên dài hơn thuộc 54 lớp
    ('cơm' trong 'cơm tấm') hay của sợi, bánh gạo ('white rice' trong 'white rice noodles'). Tiếng Anh còn nhận cách gọi gần
    đúng ở vị trí tên món ('a bowl of white rice' = 'steamed white rice') hoặc đủ mọi từ trong cùng một câu."""
    name, low = (o.get(_NAME_KEY[lang]) or '').strip().lower(), text.lower()
    if not name or not low:
        return False
    spans = [h['span'] for h in (core.parse_sentence if lang == 'vi' else core.parse_sentence_en)(low)]
    forms = {name}
    if lang == 'en':
        spans += [m.span() for m in _RICE_PART_RE.finditer(low)]
        forms.add(_plural_en(name))
    for f in forms:
        for m in re.finditer(rf'(?<!\w){re.escape(f)}(?!\w)', low):
            if not any(a <= m.start() and m.end() <= b and b - a > len(f) for a, b in spans):
                return True
    if lang == 'vi':
        return False
    if any(_open_score(o, n, 'name_en') > 0.6 for _, n in _open_heads(text)):
        return True
    rest = list(low)
    for a, b in spans:
        rest[a:b] = '#' * (b - a)
    words = [w for w in re.findall(r'\w+', name) if len(w) > 2 and w not in ('with', 'and', 'the')]
    return bool(words) and any(all({w, _plural_en(w), w[:-1] if w.endswith('s') else w} & toks for w in words)
                               for toks in (set(re.findall(r'\w+', s)) for s in re.split(r'[.!?]', ''.join(rest))))


def shown_caption(st, lang):
    """Câu hiện trong ô `lang`: câu mô tả + 'Ngoài ra có ...' cho các món đang tìm mà câu chưa nhắc."""
    text, other = (st['caption_vi'], st['caption']) if lang == 'vi' else (st['caption'], st['caption_vi'])
    text = text.strip()
    searched = [o for o in st['opens'] if o.get('name_vi') and o.get('name_en')][:core.MAX_OPEN]
    rest = dict.fromkeys(_label(o, lang) for o in searched if not _mentions(text, o, lang))
    if not rest or (not text and other):  # ô chưa dịch được thì để trống
        return text
    return f"{text}{'' if not text or text[-1] in '.!?' else '.'} {_ALSO[lang]} {', '.join(rest)}.".strip()


def _split_and(part, lang):
    """'A và B' -> [A, B]; không cắt chữ 'and' nằm trong tên của 54 lớp ('fresh herbs and greens')."""
    spans = [h['span'] for h in (core.parse_sentence if lang == 'vi' else core.parse_sentence_en)(part)]
    out, last = [], 0
    for m in re.finditer(r'\s+(?:và|and)\s+', part, re.IGNORECASE):
        if not any(a <= m.start() and m.end() <= b for a, b in spans):
            out.append(part[last:m.start()])
            last = m.end()
    return out + [part[last:]]


def _split_also(text, lang, st, known):
    """Tách câu thêm 'Ngoài ra có ...' do shown_caption() ghép vào -> (câu mô tả, các món đã biết còn trong câu thêm).
    Chỉ nhận mục trùng nguyên tên; mục khác (tên mới, tên bị sửa) thành câu riêng trong câu mô tả để được dịch và tìm như thường."""
    found = list(_ALSO_RE[lang].finditer(text))
    if len(found) <= len(_ALSO_RE[lang].findall(st['caption_vi' if lang == 'vi' else 'caption'])):
        return text, []  # câu mô tả vốn có sẵn cụm này, câu thêm đã bị xóa
    m, listed, more = found[-1], [], []

    def _known(part):
        same = [o for o in known if _label(o, lang).lower() == part.lower()]
        return [o for o in same if o in st['opens']] or same[:1]

    parts = []
    for part in (p.strip() for p in m.group(1).split(',')):
        parts += [part] if _known(part) else _split_and(part, lang)
    for part in parts:
        same = _known(part)
        listed += [o for o in same if o not in listed]
        if part and not same:
            if lang == 'vi':
                more.append(f'Có thêm {part}.')
            elif re.match(rf'{_QTY_EN}\b.*\s+of\s', part, re.IGNORECASE):  # đã có lượng từ: 'a bowl of ...'
                more.append(f'{part[0].upper()}{part[1:]} is on the table.')
            else:
                more.append(f"A serving of {re.sub(rf'^{_QTY_EN} ', '', part, flags=re.IGNORECASE)} is on the table.")
    return ' '.join(x for x in (text[:m.start()].strip(), *more, text[m.end():].strip()) if x), listed


def _open_from_caption(caption: str, known: list[dict[str, str]],
                       listed: list[dict[str, str]] = ()) -> tuple[str, list[dict[str, str]]]:
    """Món ngoài 54 lớp theo đúng caption người dùng sửa: 'A small bowl of pickled eggplants (cà pháo) is ...'.
    Tên trong ngoặc là nhãn hiển thị, được bỏ ra trước khi đưa caption vào detector. Món Gemini gọi tên mà người dùng đã
    xóa khỏi caption (và khỏi câu thêm, tức `listed`) thì không tìm nữa. -> (caption sạch, danh sách món cần tìm)."""
    clean = _LABEL_RE.sub('', caption)
    kept = [o for o in known if o in listed or _mentions(clean, o, 'en')]
    added: list[dict[str, str]] = []
    for label, name in _open_heads(caption):
        new = {'name_vi': label.group(1).strip() if label else name, 'name_en': name}
        if not any(_open_score(o, name, 'name_en') > 0.6 or _open_score(new, o['name_en'], 'name_en') == 1 for o in kept):
            added.append(new)
    return clean, added + kept


def _merge_open(text, lang, sure, listed, found):
    """Món đã biết còn trong câu (`sure`) + món Gemini trả khi dịch (`found`), mỗi món một lần."""
    key, out = _NAME_KEY[lang], []
    for s in sure:
        if s['name_vi'] == s['name_en']:  # thêm lúc không có Gemini nên chưa có tên Việt
            s = next((f for f in found if f['name_en'].lower() == s['name_en'].lower()), s)
        elif s not in listed:  # người dùng sửa 'thịt kho' thành 'thịt kho tàu': bỏ tên cũ
            longer = [f[key] for f in found if len(f[key]) > len(s[key]) and s[key].lower() in f[key].lower()]
            if longer and not _mentions(re.sub('|'.join(map(re.escape, longer)), '#', text, flags=re.IGNORECASE), s, lang):
                continue
        if s not in out:
            out.append(s)

    def _same(f, s):
        return (f['name_vi'].lower() == s['name_vi'].lower() or f['name_en'].lower() == s['name_en'].lower()
                or (_open_score(f, s['name_en'], 'name_en') == 1 and _open_score(s, f['name_en'], 'name_en') > 0.6))
    return out + [f for f in found if not any(_same(f, s) for s in out)]


_BOWL_VI = r'(?:đĩa|dĩa|bát|tô|chén|rổ|phần|nồi|niêu|thố|khay|mẹt|ly|cốc|hũ|suất)\s+(?:(?:nhỏ|lớn|to|đầy)\s+)?'


def _own_dish(f, texts, others):
    """Món Gemini kê thêm khi dịch có phải một món riêng không, hay chỉ là thành phần của món khác ('đậu cô ve' trong câu tả
    đĩa rau luộc). Là món riêng khi có lượng từ đi kèm ('một chén cà pháo') hoặc khi câu nhắc nó không gọi món nào khác.
    texts: [(câu, ngôn ngữ)], xét câu người dùng sửa trước rồi tới bản dịch."""
    for text, lang in texts:
        sents = [s for s in re.split(r'(?<=[.!?])\s+', text) if _mentions(s, f, lang)]
        name = re.escape(f[_NAME_KEY[lang]])
        for s in sents:
            head = (re.search(_BOWL_VI + name, s, re.IGNORECASE) if lang == 'vi'
                    else any(_open_score(f, n, 'name_en') > 0.6 for _, n in _open_heads(s)))
            rest = re.sub(name, '#', s, flags=re.IGNORECASE)
            named = (core.parse_sentence if lang == 'vi' else core.parse_sentence_en)(rest)
            if head or not (named or any(_mentions(rest, o, lang) for o in others)):
                return True
        if sents:
            return False
    return True


def _forget(text, gone, stay, lang):
    """Bỏ khỏi câu của ô kia những câu chỉ nói về món vừa bị xóa; câu còn nhắc món khác thì giữ."""
    parse = core.parse_sentence if lang == 'vi' else core.parse_sentence_en
    sents = re.split(r'(?<=[.!?])\s+', text)
    return ' '.join(s for s in sents if not any(_mentions(s, o, lang) for o in gone)
                    or any(_mentions(s, o, lang) for o in stay) or parse(s))


def pair_captions(text, lang, st, gemini):
    """Câu người dùng vừa sửa ở ô `lang` -> (câu tiếng Việt, câu tiếng Anh, món ngoài 54 lớp cần tìm, lỗi Gemini).
    Gemini chỉ dịch chữ sang ô còn lại. Tắt hoặc lỗi Gemini: sửa ô Anh vẫn dùng nguyên câu, sửa ô Việt chỉ còn tên các món
    đã biết; ô không dịch được thì để trống, không giữ bản cũ đã lệch nội dung. Món ngoài 54 lớp còn được nhắc trong câu hoặc
    trong câu thêm 'Ngoài ra có ...' thì luôn được tìm tiếp, kể cả khi Gemini dịch mà quên liệt kê."""
    known = [o for o in st['vlm'].get('other_open') or [] if o.get('name_vi') and o.get('name_en')]
    vi, en = st['caption_vi'], st['caption']
    if text == shown_caption(st, lang):  # không sửa gì, chỉ khoanh lại với mô hình / ngưỡng khác
        return vi, en, st['opens'], None
    body, listed = _split_also(text, lang, st, known)
    old = vi if lang == 'vi' else en
    if body.rstrip('.!? ') == old.strip().rstrip('.!? '):  # chỉ sửa câu thêm: câu mô tả giữ nguyên, khỏi dịch lại
        opens = [o for o in known if o in listed or (o in st['opens'] and _mentions(old, o, lang))]
        gone = [o for o in st['opens'] if o not in opens]
        return _forget(vi, gone, opens, 'vi') if lang == 'en' else vi, _forget(en, gone, opens, 'en') if lang == 'vi' else en, opens, None
    tr = dict(text='', other_open=[], error=None)
    if lang == 'en':
        en, opens = _open_from_caption(body, known, listed)
        if gemini and en:
            tr = vlm_mod.translate(en, 'vi', opens)
        sure = [o for o in opens if o in known]
        found = [f for f in tr['other_open'] if _own_dish(f, ((en, 'en'), (tr['text'], 'vi')), sure)]
        return tr['text'], en, _merge_open(en, 'en', sure, listed, found or [o for o in opens if o not in known]), tr['error']
    if gemini and body:
        tr = vlm_mod.translate(body, 'en', known)
    sure = [o for o in known if o in listed or _mentions(body, o, 'vi')]
    found = [f for f in tr['other_open'] if _own_dish(f, ((body, 'vi'), (tr['text'], 'en')), sure)]
    opens = _merge_open(body, 'vi', sure, listed, found)
    if tr['text']:
        return body, tr['text'], opens, None
    names = dict.fromkeys(core.PROMPT_EN[h['name']] for h in core.parse_sentence(body))
    return body, ' '.join(f'{n}.' for n in names), opens, tr['error']


def run_recaption(text, lang, thr, model_name, st, gemini=vlm_mod.CHOICES[0]):
    """Khoanh lại theo câu người dùng sửa (lang: 'vi' | 'en'); không gửi lại ảnh, không ép thêm món người dùng đã xóa.
    -> (trạng thái mới, lỗi Gemini hoặc None)."""
    _need_image(st and st.get('image'))
    _check_model(model_name, core.MODELS)
    thr, image, text = _clamp_thr(thr), st['image'], (text or '').strip()
    text = text if text == shown_caption(st, lang) else _clean_text(text)  # câu chưa sửa thì không cắt độ dài
    if not text:
        raise gr.Error('Câu cần có tên món.', title='Câu trống')
    vi, en, opens, error = pair_captions(text, lang, st, gemini)
    if not en and not opens:
        raise gr.Error('Câu chưa có tên món đã biết.', title='Không nhận ra món')
    named = {o['name_en'].lower() for o in opens}  # món đã có tên Việt thì bỏ bản cũ chỉ có tên Anh
    known = [o for o in st['vlm'].get('other_open') or []
             if o in opens or o.get('name_vi') != o.get('name_en') or (o.get('name_en') or '').lower() not in named]
    vlm = dict(st['vlm'], error=None, offline=False, caption=vi, other_open=opens + [o for o in known if o not in opens])
    _ensure_loaded(model_name)
    t0 = time.time()
    # Không truyền vlm['dishes'] để người dùng có thể xóa món sai hoặc đổi số lượng tự do trong caption
    caption, items, weak = en, [], []
    if en:
        caption, _, items, _ = _ground_caption(image, en, (), thr, model_name, only_listed=False, cap_counts=False, top1_thr=thr,
                                              weak=weak)
    items = _add_open(image, items, dict(vlm, other_open=opens), thr, model_name, weak, _limits(vlm, (vi, caption)))
    new = _state(image, items, vlm, caption or en, model_name, (time.time() - t0) * 1000)
    new['opens'] = opens  # vlm['other_open'] nhớ cả món đã bị xóa khỏi câu để giữ tên hai thứ tiếng khi thêm lại
    new['meta'][1] = 'theo câu đã sửa' if st['vlm'].get('error') or st['vlm'].get('offline') else st['meta'][1]
    return new, error


# ───────────────────────────── xử lý: Tìm món, Món mới ─────────────────────────────

def run_ground(image, sentence, thr, model_name):
    """-> (câu, entities, items)."""
    _need_image(image)
    _check_model(model_name, core.MODELS)
    sentence = _clean_text(sentence)
    if not sentence:
        raise gr.Error('Gõ câu có tên món.', title='Chưa có câu')
    if core.is_en(model_name) and core.is_english(sentence):
        sentence, _ = vlm_mod.prepare_caption_en(sentence)  # câu Anh dài quá 250 token BERT thì điểm ra NaN
    _ensure_loaded(model_name)
    ents, items = core.ground(_prep_image(image), model_name, sentence, _clamp_thr(thr))
    return sentence, ents, sorted(items, key=lambda i: -i['score'])


def run_ov(image, thr, model_name):
    """Món mới (không có box người vẽ): một lần chạy detector -> (tên detector tự gọi, tên sau khi SigLIP chấm lại)."""
    _need_image(image)
    if not model_name or model_name not in core.OV_MODELS:
        raise gr.Error('Máy này chưa có mô hình Món mới.', title='Thiếu mô hình')
    _ensure_loaded(model_name, with_siglip=True)
    return core.detect_ov(_prep_image(image), model_name, _clamp_thr(thr))


# ───────────────────────────── sự kiện ─────────────────────────────

def _load(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def _nth(rows, i):
    """Mục thứ i của danh sách ảnh mẫu (i là chuỗi do ui/app.js gửi)."""
    try:
        return rows[int(i)]
    except (TypeError, ValueError, IndexError):
        raise gr.Error('Không có ảnh mẫu này.') from None


def _quiet(e):
    """Lỗi bất ngờ -> thông báo ngắn trên giao diện, chi tiết ở log."""
    print(f'[app_vifood54] {type(e).__name__}: {e}', flush=True)
    return gr.Error('Có lỗi khi xử lý, thử lại.')


def on_detect(image, thr, model_name, gemini):
    """-> (màn hình, bước đang chạy, trạng thái, ô ảnh). Ô ảnh luôn được xóa để nhận ảnh kế tiếp."""
    _need_image(image)
    image = _prep_image(image)
    yield loading_view(image, 'Gọi tên' if gemini else 'Khoanh món'), '', None, None
    try:
        _check_model(model_name, core.MODELS)
        vlm = name_dishes(image, gemini)
        yield gr.skip(), 'Khoanh món', gr.skip(), gr.skip()
        st = locate(image, vlm, _clamp_thr(thr), model_name)
    except Exception as e:
        yield start_view(), '', None, None
        raise e if isinstance(e, gr.Error) else _quiet(e)
    if vlm.get('error'):
        print(f"[app_vifood54] {vlm['error']}", flush=True)
        gr.Warning('Gemini không trả lời, dùng 54 món có sẵn.', duration=5)
    yield result_view(st), '', st, None


def on_detect_pick(i, thr, model_name, gemini):
    yield from on_detect(_load(_nth(EXAMPLES, i)[0]), thr, model_name, gemini)


def on_recaption(value, thr, model_name, gemini, st):
    """value: 'vi' hoặc 'en' + dấu hai chấm + câu đã sửa (do ui/app.js gửi)."""
    lang, _, text = str(value or '').partition(':')
    st, error = run_recaption(text, 'vi' if lang == 'vi' else 'en', thr, model_name, st, gemini)
    if error:
        print(f'[app_vifood54] {error}', flush=True)
        gr.Warning('Gemini không trả lời, chưa dịch được câu.', duration=5)
    return result_view(st), st


def on_find(sentence, thr, model_name, image):
    """-> (câu đã tô màu, màn hình)."""
    sentence, ents, items = run_ground(image, sentence, thr, model_name)
    if not ents:
        raise gr.Error('Câu chưa có tên món nào trong 54 món.', title='Không nhận ra món')
    cmap = colors_for(e['name'] for e in ents)
    missing = {e['name'] for e in ents} - {i['name'] for i in items}
    label = (lambda i: i['name']) if core.is_english(sentence) else (lambda i: i['surface'])  # câu Anh vẫn hiện tên Việt
    return band(highlight(sentence, cmap, missing), len(sentence) > 90), ground_view(_prep_image(image), items, cmap, label)


def on_ground_image(image):
    _need_image(image)
    image = _prep_image(image)
    return ground_view(image), image, None


def on_ground_pick(i, thr, model_name):
    path, _, sentence = _nth(GROUND_EXAMPLES, i)
    image = _load(path)
    return *on_find(sentence, thr, model_name, image), image


def on_ov(image, thr, model_name):
    det, sig = run_ov(image, thr, model_name)
    return ov_view(_prep_image(image), det, sig), None


def on_ov_pick(i, thr, model_name):
    return on_ov(_load(_nth(OV_EXAMPLES, i)[0]), thr, model_name)[0]


# ───────────────────────────── giao diện ─────────────────────────────

def _read(name):
    with open(os.path.join(UI, name), encoding='utf-8') as fh:
        return fh.read()


def _fonts():
    """@font-face nhúng thẳng phông trong ui/fonts: demo chạy được khi máy không có internet."""
    vi = ('U+0102-0103,U+0110-0111,U+0128-0129,U+0168-0169,U+01A0-01A1,U+01AF-01B0,U+0300-0301,U+0303-0304,U+0308-0309,'
          'U+0323,U+0329,U+1EA0-1EF9,U+20AB')
    lat = 'U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2212'
    css = []
    for fam, stem, w in [('Phudu', 'phudu-{}-wght', '300 900')] + [
            ('Be Vietnam Pro', f'be-vietnam-pro-{{}}-{w}', w) for w in (400, 600, 700)]:
        for sub, rng in (('vietnamese', vi), ('latin', lat)):
            with open(os.path.join(UI, 'fonts', stem.format(sub) + '-normal.woff2'), 'rb') as fh:
                b = base64.b64encode(fh.read()).decode()
            css.append(f"@font-face{{font-family:'{fam}';font-weight:{w};font-display:swap;unicode-range:{rng};"
                       f"src:url(data:font/woff2;base64,{b}) format('woff2')}}")
    return ''.join(css)


NAV = ['Nhận diện', 'Tìm món', 'Món mới', '54 món']
TOP = ("<header class='top'><div class='logo'>ViFood<i>54</i></div><nav>"
       + ''.join(f"<button data-go='{i}'>{t}</button>" for i, t in enumerate(NAV, 1))
       + f"</nav><div class='act'><button class='ib' data-act='opts' title='Tùy chọn' aria-label='Tùy chọn'>{IC_OPT}</button></div></header>")
WHO = ("<div class='who'>Trịnh Đắc Trường · Trần Văn Tuân<br>GVHD: TS. Đào Thị Thúy Quỳnh</div>")

_C = gr.themes.Color(name='lam', c50='#f2f5fc', c100='#dfe6ff', c200='#c3cfff', c300='#98abfb', c400='#5f78f2', c500='#1d3be0',
                     c600='#1a34c6', c700='#152aa3', c800='#112180', c900='#0e1b66', c950='#0b1437')
THEME = gr.themes.Base(primary_hue=_C, secondary_hue=_C, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg,
                       font=['Be Vietnam Pro', 'system-ui', 'sans-serif'], font_mono=['ui-monospace', 'monospace'])

DISHES = dish_data()
HEAD = (f"<style>{_fonts()}{_read('style.css')}</style><script>window.VF_DISHES = "
        + json.dumps(DISHES, ensure_ascii=False).replace('<', '\\u003c') + f";</script><script>{_read('app.js')}</script>")
_JS1 = '(v, ...r) => [window.VF.v, ...r]'  # giá trị ui/app.js vừa gửi thay cho ô chữ ẩn


def _options(models, default, thr):
    m = gr.Dropdown([(short_model(k), k) for k in models], value=default, label='Mô hình', interactive=True)
    t = gr.Slider(0.1, 0.8, value=thr, step=0.05, label='Ngưỡng', interactive=True)
    return m, t


with gr.Blocks(head=HEAD, title='ViFood-54', theme=THEME, analytics_enabled=False) as demo:
    gr.HTML(TOP, elem_classes='vf')
    with gr.Column(elem_id='p1', elem_classes=['pg', 'vf']):
        d_view = gr.HTML(start_view())
    with gr.Column(elem_id='p2', elem_classes=['pg', 'vf']):
        g_band = gr.HTML(band())
        g_view = gr.HTML(ground_view())
    with gr.Column(elem_id='p3', elem_classes=['pg', 'vf']):
        o_view = gr.HTML(ov_view())
    with gr.Column(elem_id='p4', elem_classes=['pg', 'vf']):
        gr.HTML(dish_view(DISHES))

    with gr.Column(elem_id='opts'):
        with gr.Column(elem_id='o1'):
            d_model, d_thr = _options(core.MODELS, DEFAULT_MODEL, 0.3)
            d_vlm = gr.Dropdown([(vlm_mod.MODELS[m], m) for m in vlm_mod.CHOICES] + [('Tắt', '')], value=vlm_mod.CHOICES[0],
                                label='Gemini', interactive=True)
        with gr.Column(elem_id='o2'):
            g_model, g_thr = _options(core.MODELS, DEFAULT_MODEL, 0.35)
        with gr.Column(elem_id='o3'):
            o_model, o_thr = _options(core.OV_MODELS, DEFAULT_OV, 0.3)
        gr.HTML(WHO)

    with gr.Column(elem_id='bridge'):  # điều khiển thật, ui/app.js bấm hộ
        d_img, g_img, o_img = (gr.Image(type='numpy', sources=['upload'], elem_id=f'up{k}', height=120) for k in (1, 2, 3))
        msg = gr.Textbox(elem_id='msg')
        d_phase = gr.HTML(elem_id='phase')
        b_pick1, b_pick2, b_pick3, b_recap, b_find, b_new1, b_new2, b_new3 = (
            gr.Button(k, elem_id=k) for k in ('pick1', 'pick2', 'pick3', 'recap1', 'find2', 'again1', 'again2', 'again3'))
    d_state, g_state = gr.State(None), gr.State(None)

    quiet = dict(show_progress='hidden')
    d_out, d_opt = [d_view, d_phase, d_state, d_img], [d_thr, d_model, d_vlm]
    e1 = d_img.upload(on_detect, [d_img, *d_opt], d_out, **quiet)
    e2 = b_pick1.click(on_detect_pick, [msg, *d_opt], d_out, js=_JS1, **quiet)
    e3 = b_recap.click(on_recaption, [msg, d_thr, d_model, d_vlm, d_state], [d_view, d_state], js=_JS1, **quiet)
    b_new1.click(lambda: (start_view(), '', None, None), None, d_out, cancels=[e1, e2, e3], queue=False, **quiet)

    g_img.upload(on_ground_image, g_img, [g_view, g_state, g_img], **quiet)
    b_pick2.click(on_ground_pick, [msg, g_thr, g_model], [g_band, g_view, g_state], js=_JS1, **quiet)
    b_find.click(on_find, [msg, g_thr, g_model, g_state], [g_band, g_view], js=_JS1, **quiet)
    b_new2.click(lambda: (ground_view(), None), None, [g_view, g_state], queue=False, **quiet)

    o_img.upload(on_ov, [o_img, o_thr, o_model], [o_view, o_img], **quiet)
    b_pick3.click(on_ov_pick, [msg, o_thr, o_model], o_view, js=_JS1, **quiet)
    b_new3.click(ov_view, None, o_view, queue=False, **quiet)
    demo.load(None, None, None, js='() => { document.querySelector("#p4 .grid [data-i=\'39\']")?.click(); }')

if __name__ == '__main__':
    core.load_model(DEFAULT_MODEL)  # nạp sẵn model mặc định
    # TODO(security): giữ mặc định HOST=0.0.0.0 cho demo bảo vệ trên mạng LAN (dùng HOST=127.0.0.1 khi kiểm thử cục bộ)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get('HOST', '0.0.0.0'),
        server_port=int(os.environ.get('PORT', 7862)),
        share=os.environ.get('GRADIO_SHARE') == '1',  # Colab: GRADIO_SHARE=1 -> link *.gradio.live
        allowed_paths=[THUMB_DIR],
    )
