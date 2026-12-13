#!/usr/bin/env python3
"""
app_vifood54.py
===============
Demo ViFood-54: Grounding DINO Swin-T fine-tune trên 54 món Việt.

  Tab 1  Nhận diện & dinh dưỡng: Gemini liệt kê món và viết caption hình thái, detector khoanh box
         cho từng tên món trong caption (caption sửa được, khoanh lại không gọi Gemini)
  Tab 2  Tìm món theo câu tiếng Việt ("tô phở ở bên trái và chén nước chấm có ớt")
  Tab 3  Món mới không có box người vẽ: OV-S1P-EN-lr (giám sát yếu, nhãn mức ảnh) / OV-S1-EN-lr (từ vựng mở chuẩn),
         trái = detector, phải = + SigLIP gọi lại tên
  Tab 4  Kết quả thực nghiệm
  Tab 5  Từ điển 54 món & dinh dưỡng

Giao diện: theme "Bếp Việt" (đỏ ớt / xanh rau thơm / nền kem, font Be Vietnam Pro). Mỗi tab chia cột nhập và cột
kết quả; tùy chọn mô hình, ngưỡng và bảng chi tiết nằm trong mục gập để màn hình chính gọn.

    cd llmdet_vietnamese_food && python app_vifood54.py      # http://localhost:7862
"""
import html
import json
import os
import sys
import time

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mmengine.registry import init_default_scope  # noqa: E402

init_default_scope('mmdet')
import vifood54_core as core  # noqa: E402
import vifood54_vlm as vlm_mod  # noqa: E402

NUTRITION = core.Nutrition()
DEFAULT_MODEL = next(iter(core.MODELS))
with open(os.path.join(HERE, 'demo_examples_vifood54.json'), encoding='utf-8') as f:
    EXAMPLES = [(os.path.join(core.ROOT, fn), classes, caption) for fn, classes, caption in json.load(f)]
DEFAULT_OV = next(iter(core.OV_MODELS), None)
NOVEL = core.novel_names()


def _ov_examples():
    """Ảnh test đầu tiên (theo id) của từng lớp novel: không chọn ảnh đẹp."""
    try:
        with open(os.path.join(core.ROOT, 'grounding_data/vifood54/annotations_en/instances_test.json')) as f:
            g = json.load(f)
        with open(core.OV_CLASSES_PATH) as f:
            nov = json.load(f)['novel_ids']
    except OSError:
        return []
    ims, seen = {i['id']: i['file_name'] for i in g['images']}, {}
    for a in sorted(g['annotations'], key=lambda a: a['image_id']):
        if a['category_id'] in nov:
            seen.setdefault(a['category_id'], a['image_id'])
    return [os.path.join(core.ROOT, ims[seen[c]]) for c in nov if c in seen]


OV_EXAMPLES = _ov_examples()


# ───────────────────────────── tiện ích HTML ─────────────────────────────

def num(x, d=2):
    """Số thập phân kiểu Việt (dấu phẩy)."""
    return f'{x:.{d}f}'.replace('.', ',')


esc = html.escape


def status(*parts):
    """Dòng trạng thái gọn: mỗi phần là một nhãn nhỏ."""
    pills = ''.join(f"<span class='vf-pill'>{p}</span>" for p in parts if p)
    return f"<div class='vf-status'>{pills}</div>"


def table(headers, rows, align=None, cls=''):
    """Bảng HTML thống nhất kiểu dáng. align: chuỗi 'l'/'r'/'c' cho từng cột."""
    align = align or 'l' * len(headers)
    a = {'l': 'left', 'r': 'right', 'c': 'center'}
    th = ''.join(f"<th style='text-align:{a[al]}'>{h}</th>" for h, al in zip(headers, align))
    body = ''.join('<tr>' + ''.join(f"<td style='text-align:{a[al]}'>{c}</td>" for c, al in zip(r, align)) + '</tr>'
                   for r in rows)
    return f"<div class='vf-table-wrap'><table class='vf-table {cls}'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


def empty(text):
    return f"<div class='vf-empty'>{text}</div>"


def novel_tag(name):
    return f"<span class='vf-new'>mới</span> {esc(name)}" if name in NOVEL else esc(name)


# ───────────────────────────── dinh dưỡng ─────────────────────────────

NUTRI_EMPTY = empty('Tải ảnh bữa ăn lên rồi bấm <b>Nhận diện</b>: năng lượng, đạm, tinh bột, chất béo và '
                    'chất gây dị ứng của từng món sẽ hiện ở đây.')


# Mục 9 (góp ý GVHD): giới hạn của phần dinh dưỡng và dị ứng, hiện ở mọi kết quả dinh dưỡng và đầu trang
LIMITS_TEXT = ('Dinh dưỡng chỉ mang tính minh họa: kcal và đa lượng lấy từ khẩu phần điển hình của món, khẩu phần '
               'suy từ diện tích box (không cân, không biết công thức thật, dầu mỡ, nước dùng). Cảnh báo dị ứng dựa trên '
               'thành phần thường gặp, có thể thiếu hoặc thừa. Không dùng cho chẩn đoán, chế độ ăn điều trị hay người '
               'có dị ứng nặng: hãy hỏi người bán / xem thành phần thực tế và tham khảo chuyên gia dinh dưỡng.')
LIMITS_HTML = (f"<div style='background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;padding:8px 12px;"
               f"margin-top:8px;font-size:0.8rem;color:#334155'><b>Giới hạn:</b> {LIMITS_TEXT}</div>")

def nutrition_html(portions):
    if not portions:
        return empty('Không có món nào vượt ngưỡng tin cậy. Thử giảm ngưỡng trong <b>Tùy chọn</b>.')
    s = NUTRITION.summarize(portions)
    p = s['pct']
    kpis = f"""
    <div class='vf-kpis'>
      <div class='vf-kpi vf-kpi-main'><span>Năng lượng</span><b>{s['kcal']:.0f}</b><small>kcal</small></div>
      <div class='vf-kpi'><span><i class='vf-dot' style='background:#4a7c59'></i>Đạm</span><b>{num(s['protein_g'], 1)}</b><small>g · {p['protein']}%</small></div>
      <div class='vf-kpi'><span><i class='vf-dot' style='background:#e0a030'></i>Tinh bột</span><b>{num(s['carbs_g'], 1)}</b><small>g · {p['carbs']}%</small></div>
      <div class='vf-kpi'><span><i class='vf-dot' style='background:#b7472a'></i>Chất béo</span><b>{num(s['fat_g'], 1)}</b><small>g · {p['fat']}%</small></div>
    </div>
    <div class='vf-macro' title='Tỷ lệ năng lượng từ đạm / tinh bột / chất béo'>
      <i style='width:{p['protein']}%;background:#4a7c59'></i><i style='width:{p['carbs']}%;background:#e0a030'></i><i style='width:{p['fat']}%;background:#b7472a'></i>
    </div>"""
    rows = [(f"<b>{esc(q['name'])}</b><div class='vf-sub'>{esc(q['name_en'])}</div>",
             f"{esc(q['portion_label'])}<div class='vf-sub'>×{q['scale']} · {num(q['area_pct'], 1)}% ảnh</div>",
             f"<b>{q['kcal']}</b>{'*' if q['estimated'] else ''}", num(q['protein_g'], 1), num(q['carbs_g'], 1),
             num(q['fat_g'], 1), f"<span class='vf-score'>{num(q['score'])}</span>") for q in portions]
    dishes = table(['Món', 'Khẩu phần', 'kcal', 'Đạm', 'Carb', 'Béo', 'Điểm'], rows, 'llrrrrr')
    allergy = ''
    if s['allergens']:
        items = ''.join(f"<li><b>{esc(a)}</b>: {esc(', '.join(n))}</li>" for a, n in s['allergens'].items())
        allergy = (f"<div class='vf-alert'><b>Có thể chứa chất gây dị ứng</b> "
                   f"<span class='vf-sub'>(theo thành phần điển hình, chỉ để tham khảo)</span><ul>{items}</ul></div>")
    note = ("<p class='vf-note'>Khẩu phần suy từ diện tích box theo nhóm món (tô / đĩa / chén chấm / rau), không phải cân "
            "thật. * giá trị ước tính.</p>" + LIMITS_HTML)
    return f"<div class='vf-nutri'>{kpis}{dishes}{allergy}{note}</div>"


# ───────────────────────────── handlers ─────────────────────────────

def gemini_html(vlm, items, warnings):
    if vlm['error']:
        return f"<div class='vf-alert'>Gemini lỗi: {esc(vlm['error'])} Đã dùng prompt đủ 54 lớp, không có caption.</div>"
    found, best = {}, {}
    for i in items:
        found[i['name']] = found.get(i['name'], 0) + 1
        best[i['name']] = max(best.get(i['name'], 0), i['score'])
    when = 'cache' if vlm['cached'] else f"{num(vlm['ms'] / 1000, 1)} s"
    rows = [(esc(d['name']), esc(d.get('position') or '—'), d['count'], found.get(d['name'], 0),
             num(best[d['name']]) if d['name'] in best else "<span class='vf-sub'>không thấy</span>")
            for d in vlm['dishes']]
    out = [f"<p class='vf-desc'>{esc(vlm['description'])}</p>",
           table(['Món Gemini thấy', 'Vị trí', 'Gemini đếm', 'Box', 'Điểm cao nhất'], rows, 'llrrr'),
           f"<p class='vf-note'>{esc(vlm['model'])} · {when}</p>"]
    if vlm.get('caption') and vlm.get('caption_en'):
        out.append(f"<p class='vf-note'>Caption tiếng Việt: {esc(vlm['caption'])}</p>")
    if vlm['other']:
        n_open = {}
        for i in items:
            if i.get('open'):
                n_open[i['name']] = n_open.get(i['name'], 0) + 1
        out.append("<p class='vf-note'>Ngoài 54 lớp (khoanh thử theo tên Gemini đặt, chưa có dinh dưỡng): " + ', '.join(
            f"{esc(o)} ({n_open[o]} box)" if o in n_open else f"{esc(o)} (không thấy)" for o in vlm['other']) + '</p>')
    if warnings:
        out.append("<p class='vf-note'>Cảnh báo caption: " + esc('; '.join(warnings)) + '</p>')
    return ''.join(out)


def _caption_for(vlm, model_name):
    """Caption đưa vào detector: mô hình *-EN dùng caption tiếng Anh của Gemini (nếu có), mô hình tiếng Việt dùng caption Việt."""
    if core.is_en(model_name) and vlm.get('caption_en'):
        return vlm['caption_en']
    return vlm.get('caption') or ''


def _ground_caption(image, caption, dishes, thr, model_name, only_listed=False):
    """Caption -> box. Mô hình *-EN nhận nguyên caption tiếng Anh (như lúc đánh giá grounding); caption tiếng Việt
    đưa vào mô hình *-EN chỉ còn tên món (đổi sang tên Anh), mất vị trí và hình thái."""
    if core.is_en(model_name) and core.is_english(caption):
        caption, warnings = vlm_mod.prepare_caption_en(caption, dishes)
        found = core.parse_sentence_en(caption)
    else:
        caption, warnings = vlm_mod.prepare_caption(caption, dishes)
        found = core.parse_sentence(caption)
        if core.is_en(model_name) and found:
            warnings = warnings + ['mô hình tiếng Anh chỉ dùng tên món trong caption tiếng Việt (bỏ vị trí, hình thái)']
    if not found:
        return caption, warnings, []
    _, items = core.ground(image, model_name, caption, thr)
    listed = {d['name'] for d in dishes}
    if only_listed and listed:  # tên lớp dùng để tả thành phần ("topped with shrimp") không thành một món riêng
        items = [i for i in items if i['name'] in listed]
    return caption, warnings, vlm_mod.keep_counts(items, dishes)


def _add_open(image, items, vlm, thr, model_name):
    """Thêm box cho món ngoài 54 lớp mà Gemini gọi tên (từ vựng mở, thử nghiệm)."""
    return items + core.detect_open(image, model_name, vlm.get('other_open') or [], items, thr)


def _render(image, items, vlm, caption, warnings, timing):
    portions = [dict(NUTRITION.portion(i['name'], i['box'], image.shape), score=i['score'])
                for i in items if not i.get('open')]  # món ngoài 54 lớp chưa có dữ liệu dinh dưỡng
    vis = core.draw(image, items, [f"{i['name']}{' (mới)' if i.get('open') else ''} {i['score']:.2f}" for i in items])
    n = len({i['name'] for i in items})
    info = status(f'{n} món', f'{len(items)} box', *timing)
    return vis, nutrition_html(portions), info, gemini_html(vlm, items, warnings), caption, vlm


def _need_image(image):
    if image is None:
        raise gr.Error('Hãy tải ảnh lên trước.', title='Chưa có ảnh')


def run_detect(image, thr, model_name):
    """Gemini liệt kê món + viết caption hình thái -> detector khoanh box cho từng tên món trong caption
    (như eval_grounding), giữ tối đa số box Gemini đếm. Gemini lỗi -> prompt đủ 54 lớp."""
    _need_image(image)
    t0 = time.time()
    vlm = vlm_mod.describe(image)
    t1 = time.time()
    gem = 'Gemini: cache' if vlm['cached'] else f"Gemini {(t1 - t0) * 1000:.0f} ms"
    if vlm['error']:
        items = core.detect(image, model_name, thr)
        return _render(image, items, vlm, '', [], [f'{gem} (lỗi)', f'detector {(time.time() - t1) * 1000:.0f} ms',
                                                   'prompt 54 lớp'])
    caption, warnings, items = _ground_caption(image, _caption_for(vlm, model_name), vlm['dishes'], thr, model_name,
                                               only_listed=True)
    items = _add_open(image, items, vlm, thr, model_name)
    return _render(image, items, vlm, caption, warnings, [gem, f'detector {(time.time() - t1) * 1000:.0f} ms'])


def run_recaption(image, caption, thr, model_name, vlm):
    """Khoanh lại theo caption người dùng sửa, không gọi lại Gemini."""
    _need_image(image)
    vlm = vlm or dict(dishes=[], other=[], description='', model='—', ms=0, cached=True, error=None)
    t1 = time.time()
    caption, warnings, items = _ground_caption(image, caption, [] if vlm['error'] else vlm['dishes'], thr, model_name)
    items = _add_open(image, items, vlm, thr, model_name)
    vlm = dict(vlm, error=None)
    return _render(image, items, vlm, caption, warnings,
                   [f'detector {(time.time() - t1) * 1000:.0f} ms', 'theo caption đã sửa'])


def run_ground(image, sentence, thr, model_name):
    _need_image(image)
    if not sentence or not sentence.strip():
        raise gr.Error('Hãy nhập một câu có tên món.', title='Chưa có câu mô tả')
    t0 = time.time()
    ents, items = core.ground(image, model_name, sentence.strip(), thr)
    ms = (time.time() - t0) * 1000
    if not ents:
        known = ', '.join(core.CLASS_NAMES[:8])
        raise gr.Error(f'Câu chưa có tên món nào trong 54 lớp (ví dụ: {known}, ...). Xem tab Từ điển món.',
                       title='Không tìm thấy tên món')
    vis = core.draw(image, items, [f"{i['surface']} {i['score']:.2f}" for i in items])
    rows = []
    for j, e in enumerate(ents):
        mine = [i for i in items if i['entity'] == j]
        top = f"<span class='vf-score'>{num(mine[0]['score'])}</span>" if mine else "<span class='vf-sub'>không thấy</span>"
        rows.append((f"«{esc(e['surface'])}»", esc(e['name']), top, len(mine)))
    n_hit = sum(1 for j in range(len(ents)) if any(i['entity'] == j for i in items))
    info = status(f'{n_hit}/{len(ents)} cụm tìm thấy', f'{len(items)} box', f'{ms:.0f} ms')
    return vis, info, table(['Cụm trong câu', 'Lớp', 'Điểm cao nhất', 'Box'], rows, 'llrr')


def run_ov(image, thr, model_name):
    """Món mới (không có box người vẽ): cùng một lần chạy detector, trái = tên detector tự gọi, phải = + SigLIP gọi lại tên."""
    _need_image(image)
    if not model_name:
        raise gr.Error('Máy này chưa có checkpoint OV (work_dirs/vifood54_ov_s1p_od_en_lr).')
    t0 = time.time()
    det, sig = core.detect_ov(image, model_name, thr)
    ms = (time.time() - t0) * 1000
    lab = lambda items: [f"{'★ ' if i['novel'] else ''}{i['name']} {i['score']:.2f}" for i in items]  # noqa: E731
    rows = [(k, f"{novel_tag(i['det_name'])} <span class='vf-sub'>{num(i['det_score'])}</span>",
             f"{novel_tag(i['sig_name'])} <span class='vf-sub'>{num(i['sig_p'])}</span>",
             f"<b>{novel_tag(i['name'])}</b> <span class='vf-score'>{num(i['score'])}</span>"
             + (" <span class='vf-changed'>đổi tên</span>" if i['name'] != i['det_name'] else ''))
            for k, i in enumerate(sig, 1)]
    n_nov = sum(i['novel'] for i in sig)
    info = status(f'{n_nov} box món mới', f'detector {len(det)} box', f'+ SigLIP {len(sig)} box', f'{ms:.0f} ms')
    return (core.draw(image, det, lab(det)), core.draw(image, sig, lab(sig)), info,
            table(['#', 'Detector gọi là', 'SigLIP thấy giống nhất', 'Kết quả cuối'], rows, 'rlll'))


NOVEL = core.novel_names()


# ───────────────────────────── nội dung tĩnh ─────────────────────────────

HEADER = """
<div class='vf-hero'>
  <div class='vf-brand'>
    <div class='vf-logo'>VF</div>
    <div>
      <h1>ViFood-54</h1>
      <p>Nhận diện 54 món ăn Việt, tìm món theo câu mô tả và ước lượng dinh dưỡng</p>
    </div>
  </div>
  <div class='vf-stats'>
    <div title='Số lớp món ăn'><b>54</b><span>món ăn</span></div>
    <div title='B3b-EN-lr, tập test, câu mô tả mức L2'><b>0,896</b><span>R@1 tìm theo câu</span></div>
    <div title='OV-S1P-EN-lr, 8 món không có box lúc train'><b>0,556</b><span>AP món mới</span></div>
  </div>
</div>
"""

HOW_DETECT = """<p class='vf-help'>Gemini liệt kê món (trong 54 lớp) và viết caption mô tả hình thái; detector khoanh box
cho từng tên món trong caption. Ảnh được gửi tới Google Gemini API.</p>"""

HOW_GROUND = """<p class='vf-help'>Viết một câu có tên món hoặc tên gọi khác (<i>nước chấm</i>, <i>giò lụa</i>,
<i>nộm</i>). Mô hình khoanh box cho từng tên món. Với mô hình tiếng Anh (-EN), câu tiếng Anh dùng đúng tên Anh trong
tab Từ điển món được đưa nguyên vào mô hình, dùng cả vị trí, số lượng và đặc điểm; câu tiếng Việt chỉ còn tên món.</p>"""

OV_LEAD = ("<p class='vf-help'>8 món dưới đây <b>không có box nào lúc train</b>. Prompt luôn đủ 54 tên, nên món mới "
           "phải thắng cả 46 món đã học.</p><div class='vf-chips'>"
           + ''.join(f"<span class='vf-chip'>{esc(n)}</span>" for n in sorted(NOVEL)) + '</div>')

OV_ABOUT = ("<p>Trái: detector tự gọi tên. Phải: SigLIP (mô hình ảnh–chữ pretrain trên web, không train thêm) xem "
            "lại từng box và gọi lại tên theo tên + mô tả hình thái của món, trộn với điểm detector.</p>"
            + table(['Tập test, 175 box món mới', 'AP món mới', 'AP 46 món cũ'], [
                ('OV-S1-EN-lr · chỉ học 46 món', '0,071', '0,527'),
                ('<b>OV-S1P-EN-lr</b> · giám sát yếu (pseudo-box từ nhãn mức ảnh, lọc SigLIP)', '<b>0,556</b>', '0,520'),
                ('OV-S1P-gốc-EN-lr · giám sát yếu, pseudo-box không lọc', '0,495', '0,528'),
                ("<span class='vf-sub'>Trần: B1-EN-lr*, có box người vẽ cả 54 món</span>", '0,618', '0,530')],
                'lrr')
            + "<p class='vf-note'>OV-S1P-EN-lr đạt khoảng 90% trần (chênh −0,062, CI 95% −0,097…−0,023). "
              "Thêm SigLIP chấm lại tên: 0,556 → <b>0,608</b> (≈ 98% trần, chưa phân biệt được với trần). "
              "SigLIP thêm ~1,1 s/ảnh và ~1,7 GB VRAM trên GPU L4.</p>")


def _finding(title, value, text):
    return f"<div class='vf-finding'><span>{title}</span><b>{value}</b><p>{text}</p></div>"


RESULTS_HTML = (
    "<div class='vf-section'><h2>Bốn kết luận chính</h2><p class='vf-help'>Tập test ViFood-54: 414 ảnh, 1898 box, "
    "54 lớp, prompt tên tiếng Anh. CI 95% từ bootstrap ghép cặp.</p><div class='vf-findings'>"
    + _finding('Learning rate đúng', '+0,159 mAP', 'B1: 0,384 → 0,543 (CI +0,135…+0,186). Các run cũ chỉ train với '
               '1/8 learning rate dự định.')
    + _finding('Caption hình thái', 'R@1 0,612 → 0,830', 'Không đổi mAP khi prompt là tên món (+0,003) nhưng tăng mạnh '
               'khả năng tìm món theo câu. Không có caption, B1-EN-lr chỉ đạt 0,633 (B3b-EN-lr đạt 0,896).')
    + _finding('Giám sát LLM', '−0,016 mAP', 'B5b-EN-lr thấp hơn B3b-EN-lr (CI −0,027…−0,006); tìm món theo câu '
               'ngang nhau.')
    + _finding('Pseudo-box cho món mới', 'AP 0,071 → 0,556', 'Đạt khoảng 90% trần có box người vẽ (0,618); thêm '
               'SigLIP chấm lại tên đạt 0,608.')
    + "</div></div>"
    "<div class='vf-section'><h2>Phát hiện món (closed set)</h2>"
    + table(['Mô hình', 'Huấn luyện', 'mAP', 'AP50', 'Tìm theo câu L2 (R@1)'], [
        ('<b>B1-EN-lr</b>', 'chỉ OD (tên lớp + negative)', '<b>0,543</b>', '<b>0,663</b>', '0,633'),
        ('<b>B3b-EN-lr</b>', 'B1-EN rồi OD + caption hình thái', '0,438', '0,540', '<b>0,896</b>'),
        ('B5b-EN-lr', 'như B3b + giám sát LLM (LLMDet)', '0,422', '0,521', '0,897'),
        ("<span class='vf-sub'>B1-EN · lr cũ</span>", 'chỉ OD', '0,384', '0,475', '0,612'),
        ("<span class='vf-sub'>B3b-EN · lr cũ</span>", 'B1-EN rồi OD + caption', '0,387', '0,484', '0,830'),
        ("<span class='vf-sub'>B0-EN</span>", 'checkpoint gốc, không fine-tune', '0,084', '0,117', '–')], 'llrrr')
    + "<p class='vf-note'>B1-EN-lr &gt; B3b-EN-lr không phải so sánh phương pháp: B3b khởi tạo từ B1-EN cũ, còn "
      "B1-EN-lr train từ đầu với learning rate đúng.</p></div>"
    "<div class='vf-section'><h2>Món mới (open-vocabulary / giám sát yếu)</h2><p class='vf-help'>46 món học, 8 món "
    "không có box người vẽ lúc train, prompt đủ 54 tên.</p>"
    + table(['Mô hình', 'AP món mới', 'AP 46 món cũ'], [
        ('OV-S1-EN-lr · chỉ học 46 món', '0,071', '0,527'),
        ('<b>OV-S1P-EN-lr</b> · + pseudo-box từ nhãn mức ảnh (giám sát yếu)', '<b>0,556</b>', '0,520'),
        ('OV-S1P-gốc-EN-lr · pseudo-box không lọc', '0,495', '0,528'),
        ('<b>OV-S1P-EN-lr + SigLIP</b> · gọi lại tên', '<b>0,608</b>', '<b>0,552</b>'),
        ("<span class='vf-sub'>B1-EN-lr* · box người vẽ cả 54 món (trần)</span>", '0,618', '0,530'),
        ("<span class='vf-sub'>OV-S1-EN · lr cũ</span>", '0,090', '0,372'),
        ("<span class='vf-sub'>OV-S1-EN + SigLIP</span>", '0,414', '0,482'),
        ("<span class='vf-sub'>OV-S1P-EN · lr cũ</span>", '0,377', '0,376'),
        ('OV-S1P-EN + SigLIP', '0,564', '0,476')], 'lrr')
    + "</div>"
)

RESULTS_MORE = (
    "<ul class='vf-list'>"
    "<li>Pseudo-box: +0,484 AP món mới so với OV-S1-EN-lr (CI 95% +0,42…+0,57), AP món cũ không đổi.</li>"
    "<li>Learning rate đúng một mình không giúp món mới (0,090 → 0,071). Lỗi chính của OV-S1-EN là gọi sai tên: box "
    "đúng chỗ nhưng tên top-1 đúng chỉ 5%; SigLIP gọi lại tên sửa được phần lớn lỗi này.</li>"
    "<li>Từ hương vị (“thơm ngon”, “đậm đà”...) chèn vào câu không đổi kết quả (±0,01): mô hình chỉ dựa vào cái "
    "nhìn thấy.</li></ul>"
    "<h3>Các run tiếng Việt (learning rate cũ)</h3>"
    + table(['Mô hình', 'Huấn luyện', 'mAP', 'AP50', 'L2 (R@1)'], [
        ('B0', 'checkpoint gốc, không fine-tune', '0,015', '0,020', '0,302'),
        ('B1-v2', 'OD: tên lớp + negative', '0,315', '0,394', '0,363'),
        ('B3', 'OD + caption hình thái, từ đầu', '0,220', '0,279', '0,774'),
        ('B3b', 'B1-v2 rồi fine-tune OD + caption', '0,323', '0,405', '0,663')], 'llrrr')
    + "<p class='vf-note'>Negative trong prompt là yếu tố quyết định (0,015 → 0,315). Chi tiết: "
      "<code>sessions/2026-11-30_bao_cao_train_moi.md</code>.</p>"
)


def dictionary_rows():
    rows = []
    for c in core.TAXONOMY:
        e = NUTRITION.db[c['name']]
        rows.append([c['name'], core.PROMPT_EN[c['name']], c['visual']['definition'], e['serving'],  # tên Anh mô hình -EN dùng
                     f"{e['calories_kcal']}{'*' if e.get('estimated') else ''}", e['protein_g'], e['carbs_g'], e['fat_g']])
    return rows


# ───────────────────────────── theme & CSS ─────────────────────────────

CHILI = gr.themes.Color(name='chili', c50='#fbf1ee', c100='#f6dfd8', c200='#edbfb1', c300='#e09a85', c400='#d0725a',
                        c500='#b7472a', c600='#9f3c23', c700='#85321e', c800='#6b291a', c900='#552116', c950='#2f120c')
HERB = gr.themes.Color(name='herb', c50='#f0f6f2', c100='#dcebe1', c200='#b9d6c3', c300='#8fbb9e', c400='#669c78',
                       c500='#4a7c59', c600='#3d6749', c700='#32533c', c800='#284231', c900='#203528', c950='#111d16')

THEME = gr.themes.Base(
    primary_hue=CHILI, secondary_hue=HERB, neutral_hue=gr.themes.colors.stone, radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont('Be Vietnam Pro'), 'ui-sans-serif', 'system-ui', 'sans-serif'],
    font_mono=[gr.themes.GoogleFont('JetBrains Mono'), 'ui-monospace', 'monospace'],
).set(
    body_background_fill='#f7f4ee', body_background_fill_dark='*neutral_950',
    body_text_color='#2b2520', body_text_color_subdued='#7a6f66',
    block_background_fill='#ffffff', block_background_fill_dark='*neutral_900',
    block_border_width='1px', block_border_color='#ebe4d8', block_border_color_dark='*neutral_800',
    block_radius='14px', block_shadow='0 1px 2px rgba(60, 40, 20, 0.04)',
    block_label_background_fill='rgba(255, 255, 255, 0.92)', block_label_background_fill_dark='*neutral_900',
    block_label_border_width='0px', block_label_radius='0 0 10px 0',
    block_label_text_color='*neutral_500', block_label_text_weight='500',
    block_title_text_weight='600', panel_background_fill='#fbf8f3', panel_background_fill_dark='*neutral_900',
    panel_border_width='1px', panel_border_color='#ebe4d8',
    input_background_fill='#fffdf9', input_background_fill_dark='*neutral_800', input_border_color='#e3dbcd',
    input_radius='10px', input_shadow='none', input_shadow_focus='0 0 0 3px rgba(183, 71, 42, 0.15)',
    input_border_color_focus='*primary_400',
    button_large_radius='10px', button_large_padding='12px 20px', button_large_text_weight='600',
    button_primary_background_fill='*primary_500', button_primary_background_fill_hover='*primary_600',
    button_primary_text_color='#ffffff', button_primary_border_color='*primary_500',
    button_secondary_background_fill='#ffffff', button_secondary_background_fill_hover='*primary_50',
    button_secondary_border_color='#e3dbcd', button_secondary_text_color='*primary_700',
    slider_color='*primary_500', checkbox_label_background_fill='transparent',
    layout_gap='14px',
)

CSS = """
.gradio-container { max-width: 1240px !important; min-width: 0 !important; width: 100% !important; margin: 0 auto !important; padding-top: 18px !important; }
footer { opacity: .55; }

/* header */
.vf-hero { display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap;
  padding: 22px 26px; border-radius: 18px; color:#fff;
  background: radial-gradient(120% 140% at 0% 0%, #c75535 0%, #9f3c23 55%, #6b291a 100%); }
.vf-brand { display:flex; align-items:center; gap:16px; flex: 1 1 320px; min-width:0; }
.vf-brand > div { min-width:0; }
.vf-logo { flex: none; }
.vf-logo { width:50px; height:50px; border-radius:14px; display:grid; place-items:center; font-weight:800;
  letter-spacing:.5px; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); }
.vf-hero, .vf-hero * { color:#fff !important; }
.vf-hero h1 { margin:0 !important; font-size:1.55rem !important; font-weight:700; color:#fff !important; }
.vf-hero p { margin:2px 0 0 !important; opacity:.85; font-size:.95rem; }
.vf-stats { display:flex; gap:10px; flex-wrap:wrap; }
.vf-stats > div { min-width:108px; padding:10px 14px; border-radius:12px; background: rgba(255,255,255,.10);
  border:1px solid rgba(255,255,255,.18); }
.vf-stats b { display:block; font-size:1.3rem; font-weight:700; font-variant-numeric: tabular-nums; }
.vf-stats span { font-size:.75rem; opacity:.8; }

/* tabs */
.tab-wrapper { margin-top: 6px; }
button[role="tab"] { font-weight:600 !important; font-size:.95rem !important; padding: 10px 16px !important; }
button[role="tab"][aria-selected="true"] { color: var(--primary-600) !important; }

/* text helpers */
.vf-help { margin: 0 0 4px; color: var(--body-text-color-subdued); font-size:.9rem; line-height:1.55; }
.vf-note { margin: 10px 0 0; color: var(--body-text-color-subdued); font-size:.8rem; line-height:1.5; }
.vf-sub { color: var(--body-text-color-subdued); font-size:.8rem; }
.vf-desc { margin: 0 0 10px; line-height:1.6; }
.vf-empty { padding: 28px 20px; text-align:center; color: var(--body-text-color-subdued); font-size:.9rem;
  border:1px dashed var(--border-color-primary); border-radius:12px; line-height:1.6; }
.vf-section-title { font-weight:600; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;
  color: var(--body-text-color-subdued); margin: 2px 0 -4px; }

/* pills / chips */
.vf-status { display:flex; flex-wrap:wrap; gap:6px; min-height: 4px; }
.vf-pill { font-size:.78rem; font-weight:500; padding:4px 10px; border-radius:999px; background: var(--secondary-50);
  color: var(--secondary-700); border:1px solid var(--secondary-100); font-variant-numeric: tabular-nums; }
.vf-pill:first-child { background: var(--primary-50); color: var(--primary-700); border-color: var(--primary-100); }
.vf-chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
.vf-chip { font-size:.82rem; padding:4px 10px; border-radius:8px; background: var(--primary-50); color: var(--primary-700); }
.vf-new { font-size:.68rem; font-weight:700; text-transform:uppercase; padding:1px 6px; border-radius:6px;
  background: var(--primary-500); color:#fff; vertical-align: 1px; }
.vf-changed { font-size:.7rem; padding:1px 6px; border-radius:6px; background:#fdf3dc; color:#8a5a00; }
.vf-score { font-variant-numeric: tabular-nums; font-weight:600; color: var(--secondary-700); }

/* tables */
.vf-table-wrap { overflow-x:auto; }
.vf-table { width:100%; border-collapse:collapse; font-size:.88rem; border:none !important; margin:0 !important; }
.vf-table th, .vf-table td { border-left:none !important; border-right:none !important; border-top:none !important;
  background: transparent; }
.vf-table th { font-weight:600; font-size:.75rem; text-transform:uppercase; letter-spacing:.04em;
  color: var(--body-text-color-subdued); padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary); }
.vf-table td { padding: 9px 10px; border-bottom: 1px solid var(--border-color-primary); vertical-align: top;
  font-variant-numeric: tabular-nums; }
.vf-table tr { border: none !important; }
.vf-table tr:last-child td { border-bottom: none !important; }
.vf-table tbody tr:hover td { background: var(--background-fill-secondary); }

/* nutrition */
.vf-kpis { display:grid; grid-template-columns: 1.3fr 1fr 1fr 1fr; gap:10px; margin-bottom:10px; }
.vf-kpi { padding: 12px 14px; border-radius:12px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); }
.vf-kpi span { display:flex; align-items:center; gap:6px; font-size:.78rem; color: var(--body-text-color-subdued); }
.vf-kpi b { display:block; font-size:1.45rem; font-weight:700; line-height:1.25; font-variant-numeric: tabular-nums; }
.vf-kpi small { font-size:.75rem; color: var(--body-text-color-subdued); }
.vf-kpi-main { background: var(--primary-50); border-color: var(--primary-100); }
.vf-kpi-main b { color: var(--primary-600); font-size:1.75rem; }
.vf-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.vf-macro { display:flex; height:8px; border-radius:99px; overflow:hidden; margin: 0 0 14px; background: var(--border-color-primary); }
.vf-macro i { display:block; height:100%; }
.vf-alert { margin-top: 12px; padding: 10px 14px; border-radius:10px; font-size:.86rem; background:#fdf1ee;
  border:1px solid #f3d3c9; color:#6b291a; }
.vf-alert ul { margin: 6px 0 0 18px; padding:0; }

/* results */
.vf-section { margin-bottom: 26px; }
.vf-section h2 { font-size:1.1rem !important; margin: 0 0 6px !important; }
.vf-findings { display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-top:12px; }
.vf-finding { padding:16px; border-radius:14px; background: var(--block-background-fill);
  border:1px solid var(--border-color-primary); }
.vf-finding span { font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; color: var(--secondary-600); }
.vf-finding b { display:block; font-size:1.25rem; margin: 6px 0; color: var(--primary-600); font-variant-numeric: tabular-nums; }
.vf-finding p { margin:0; font-size:.85rem; line-height:1.55; color: var(--body-text-color-subdued); }
.vf-list { margin: 0 0 12px 18px; line-height:1.6; font-size:.9rem; }

#vf-run button, .vf-run { min-height: 46px; }
.vf-out-img img { object-fit: contain; }
.vf-dict, .vf-dict * { font-family: var(--font) !important; }
.vf-dict td, .vf-dict th { font-size: .86rem !important; }
@media (max-width: 900px) {
  .vf-row { flex-direction: column !important; }
  .vf-row > div { min-width: 0 !important; width: 100% !important; }
  .vf-hero { padding: 18px; }
  .gradio-container { max-width: 100vw !important; overflow-x: hidden; padding-left: 10px !important; padding-right: 10px !important; }
  .tabs, .tab-wrapper { min-width: 0 !important; width: 100% !important; max-width: 100%; }
  .tab-wrapper { overflow: hidden; }
  .tab-container { width: 100% !important; min-width: 0 !important; }
  [role="tablist"] { overflow-x: auto !important; flex-wrap: nowrap !important; scrollbar-width: none; max-width: 100%; }
  button[role="tab"] { flex: none; padding: 8px 12px !important; font-size: .88rem !important; }
  .vf-stats > div { flex: 1 1 90px; }
  .vf-findings { grid-template-columns: 1fr 1fr; }
  .vf-kpis { grid-template-columns: 1fr 1fr; }
  .vf-stats > div { min-width: 0; }
}
"""

SRC = ['upload', 'webcam', 'clipboard']


def options(models, default, thr, thr_label='Ngưỡng tin cậy'):
    """Mục gập: chọn mô hình và ngưỡng."""
    with gr.Accordion('Tùy chọn', open=False):
        m = gr.Dropdown(list(models), value=default, label='Mô hình', container=True)
        t = gr.Slider(0.1, 0.8, value=thr, step=0.05, label=thr_label)
    return m, t


# ───────────────────────────── giao diện ─────────────────────────────

with gr.Blocks(title='ViFood-54 · Nhận diện món Việt', theme=THEME, css=CSS) as demo:
    gr.HTML(HEADER)
    with gr.Tabs():
        # ── Tab 1 ──
        with gr.TabItem('Nhận diện & dinh dưỡng'):
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=4, min_width=320):
                    gr.HTML(HOW_DETECT)
                    d_img = gr.Image(type='numpy', label='Ảnh bữa ăn', sources=SRC, height=320)
                    d_btn = gr.Button('Nhận diện', variant='primary', size='lg', elem_classes='vf-run')
                    d_model, d_thr = options(core.MODELS, DEFAULT_MODEL, 0.3)
                    gr.Examples([[p] for p, _, _ in EXAMPLES], [d_img], label='Ảnh mẫu', examples_per_page=8)
                with gr.Column(scale=6, min_width=420):
                    d_info = gr.HTML(status())
                    d_out = gr.Image(type='numpy', label='Kết quả', interactive=False, height=420,
                                     elem_classes='vf-out-img')
                    d_html = gr.HTML(NUTRI_EMPTY)
                    with gr.Accordion('Gemini thấy gì · sửa caption rồi khoanh lại', open=False):
                        d_vlm = gr.HTML()
                        d_cap = gr.Textbox(label='Caption', lines=3, placeholder='Caption Gemini viết sẽ hiện ở đây (tiếng Anh với mô hình -EN)')
                        d_rebtn = gr.Button('Khoanh lại theo caption này', variant='secondary')
                    d_state = gr.State(None)
            outs = [d_out, d_html, d_info, d_vlm, d_cap, d_state]
            d_btn.click(run_detect, [d_img, d_thr, d_model], outs)
            d_rebtn.click(run_recaption, [d_img, d_cap, d_thr, d_model, d_state], outs)

        # ── Tab 2 ──
        with gr.TabItem('Tìm món theo câu'):
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=4, min_width=320):
                    gr.HTML(HOW_GROUND)
                    g_img = gr.Image(type='numpy', label='Ảnh bữa ăn', sources=SRC, height=320)
                    g_text = gr.Textbox(label='Câu mô tả', lines=3,
                                        value='Ở chính giữa có một tô phở, bên phải là chén nước chấm có lát ớt đỏ.')
                    g_btn = gr.Button('Tìm theo câu', variant='primary', size='lg', elem_classes='vf-run')
                    g_model, g_thr = options(core.MODELS, DEFAULT_MODEL, 0.35, 'Ngưỡng cho box thêm')
                    gr.Examples([[p, cap] for p, _, cap in EXAMPLES], [g_img, g_text], label='Ảnh và câu mẫu',
                                examples_per_page=4)
                with gr.Column(scale=6, min_width=420):
                    g_info = gr.HTML(status())
                    g_out = gr.Image(type='numpy', label='Kết quả', interactive=False, height=420,
                                     elem_classes='vf-out-img')
                    g_table = gr.HTML(empty('Mỗi tên món trong câu sẽ được khoanh box riêng; bảng đối chiếu hiện ở đây.'))
            g_btn.click(run_ground, [g_img, g_text, g_thr, g_model], [g_out, g_info, g_table])

        # ── Tab 3 ──
        with gr.TabItem('Món chưa từng học'):
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=4, min_width=320):
                    gr.HTML(OV_LEAD)
                    o_img = gr.Image(type='numpy', label='Ảnh có món mới', sources=SRC, height=300)
                    o_btn = gr.Button('Nhận diện', variant='primary', size='lg', elem_classes='vf-run')
                    o_model, o_thr = options(core.OV_MODELS, DEFAULT_OV, 0.3)
                    gr.Examples([[p] for p in OV_EXAMPLES], [o_img], label='Ảnh mẫu · ảnh test đầu tiên của mỗi món mới',
                                examples_per_page=8)
                with gr.Column(scale=7, min_width=480):
                    o_info = gr.HTML(status())
                    with gr.Row():
                        o_det = gr.Image(type='numpy', label='Detector tự gọi tên', interactive=False, height=340)
                        o_sig = gr.Image(type='numpy', label='+ SigLIP gọi lại tên  (★ món mới)', interactive=False,
                                         height=340)
                    with gr.Accordion('Chi tiết từng box', open=False):
                        o_table = gr.HTML(empty('Chưa có kết quả.'))
                    with gr.Accordion('Về thí nghiệm', open=False):
                        gr.HTML(OV_ABOUT)
            o_btn.click(run_ov, [o_img, o_thr, o_model], [o_det, o_sig, o_info, o_table])

        # ── Tab 4 ──
        with gr.TabItem('Kết quả thực nghiệm'):
            gr.HTML(RESULTS_HTML)
            with gr.Accordion('Thêm chi tiết', open=False):
                gr.HTML(RESULTS_MORE)

        # ── Tab 5 ──
        with gr.TabItem('Từ điển món'):
            gr.HTML("<p class='vf-help'>54 món, cách nhận biết bằng mắt và dinh dưỡng cho một khẩu phần chuẩn "
                    "(đạm, carb, béo tính bằng gam). * giá trị ước tính tham khảo.</p>")
            gr.Dataframe(dictionary_rows(), headers=['Món', 'Tiếng Anh', 'Nhận biết bằng mắt', 'Khẩu phần', 'kcal',
                                                     'Đạm', 'Carb', 'Béo'], elem_classes='vf-dict',
                         interactive=False, wrap=True, show_search='search', max_height=640,
                         column_widths=['12%', '15%', '38%', '13%', '6%', '6%', '5%', '5%'])

if __name__ == '__main__':
    core.load_model(DEFAULT_MODEL)  # nạp sẵn model mặc định
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7862)),
                share=os.environ.get('GRADIO_SHARE') == '1',  # Colab: GRADIO_SHARE=1 -> link *.gradio.live
                allowed_paths=[os.path.join(core.ROOT, 'grounding_data/vifood54/images'),
                               os.path.join(core.ROOT, 'vifood_2999_extracted')])
