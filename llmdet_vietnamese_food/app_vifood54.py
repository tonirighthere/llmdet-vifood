#!/usr/bin/env python3
"""
app_vifood54.py
===============
Demo ViFood-54: Grounding DINO Swin-T fine-tune trên 54 món Việt.

  Tab 1  Nhận diện & dinh dưỡng: Gemini liệt kê món và viết caption hình thái, detector khoanh box
         cho từng tên món trong caption (caption sửa được, khoanh lại không gọi Gemini; có tùy chọn
         chạy nhanh chỉ bằng detector 54 lớp không gửi ảnh ra ngoài)
  Tab 2  Tìm món theo câu tiếng Việt / tiếng Anh ("tô phở ở bên trái và chén nước chấm có ớt")
  Tab 3  Món mới (giám sát yếu): OV-S1P-EN-lr vs + SigLIP gọi lại tên
  Tab 4  Từ điển 54 món & dinh dưỡng (lọc theo nhóm, tìm kiếm và thẻ chi tiết từng món)

Giao diện: theme "Bếp Việt Editorial" (đỏ ớt / xanh rau thơm / nền kem ấm, font Be Vietnam Pro).

    cd llmdet_vietnamese_food && python app_vifood54.py      # http://localhost:7862
"""
import functools
import html
import json
import re
import os
import sys
import time

import gradio as gr
import numpy as np
from PIL import Image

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
MAX_TEXT_LEN = 2000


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

# ───────────────────────────── tiện ích HTML & định dạng ─────────────────────────────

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


def status(*parts):
    """Dòng trạng thái gọn: phần tử có thể là chuỗi hoặc tuple (nhãn, variant: accent|herb|warn|neutral)."""
    pills = []
    for p in parts:
        if not p:
            continue
        if isinstance(p, tuple):
            text, kind = p
        else:
            text, kind = p, 'neutral'
        pills.append(f"<span class='vf-pill vf-pill-{esc(kind)}'>{esc(str(text))}</span>")
    return f"<div class='vf-status'>{''.join(pills)}</div>"


def table(headers, rows, align=None, cls='', footer=None):
    """Bảng HTML thống nhất kiểu dáng. align: chuỗi 'l'/'r'/'c' cho từng cột."""
    align = align or 'l' * len(headers)
    a = {'l': 'left', 'r': 'right', 'c': 'center'}
    th = ''.join(f"<th style='text-align:{a[al]}'>{h}</th>" for h, al in zip(headers, align))
    body = ''.join(
        '<tr>' + ''.join(f"<td style='text-align:{a[al]}'>{c}</td>" for c, al in zip(r, align)) + '</tr>'
        for r in rows
    )
    tfoot = ''
    if footer:
        tfoot = '<tfoot><tr>' + ''.join(
            f"<td style='text-align:{a[al]}'>{c}</td>" for c, al in zip(footer, align)
        ) + '</tr></tfoot>'
    return (f"<div class='vf-table-wrap'><table class='vf-table {esc(cls)}'>"
            f"<thead><tr>{th}</tr></thead><tbody>{body}</tbody>{tfoot}</table></div>")


def empty(text, icon=''):
    ic = f"<div class='vf-empty-ic'>{icon}</div>" if icon else ''
    return f"<div class='vf-empty'>{ic}<div>{text}</div></div>"


def swatch(name, idx=None):
    """Chấm màu + số thứ tự khớp trực tiếp với bounding box trên ảnh."""
    col = core.hex_color_for(name)
    tag = f"<span class='vf-idx' style='background:{col}'>#{idx}</span>" if idx is not None else (
        f"<i class='vf-swatch' style='background:{col}'></i>"
    )
    return tag


def score_cell(score):
    pct = max(0, min(100, round(float(score) * 100)))
    return (f"<div class='vf-score-cell'><span class='vf-score'>{num(score)}</span>"
            f"<span class='vf-score-bar'><i style='width:{pct}%'></i></span></div>")


def novel_tag(name):
    return f"<span class='vf-new'>mới</span> {esc(name)}" if name in NOVEL else esc(name)


def _highlight_caption(text, is_en_caption=False):
    """Tô màu các tên món nhận diện được ngay trong câu caption/truy vấn."""
    if not text:
        return ''
    hits = core.parse_sentence_en(text) if is_en_caption else core.parse_sentence(text)
    if not hits:
        return esc(text)
    out, pos = [], 0
    for h in hits:
        s, e = h['span']
        if s < pos:
            continue
        if s > pos:
            out.append(esc(text[pos:s]))
        col = core.hex_color_for(h['name'])
        out.append(
            f"<mark class='vf-span' style='--span-col:{col}' title='{esc(h['name'])}'>"
            f"{esc(text[s:e])}<small>{esc(h['name'])}</small></mark>"
        )
        pos = e
    if pos < len(text):
        out.append(esc(text[pos:]))
    return ''.join(out)


# ───────────────────────────── SVG biểu tượng & biểu đồ ─────────────────────────────

LOGO_SVG = """
<svg width='30' height='30' viewBox='0 0 32 32' fill='none' aria-hidden='true'>
  <path d='M4 10V6.5A2.5 2.5 0 0 1 6.5 4H10M22 4h3.5A2.5 2.5 0 0 1 28 6.5V10M28 22v3.5a2.5 2.5 0 0 1-2.5 2.5H22M10 28H6.5A2.5 2.5 0 0 1 4 25.5V22'
        stroke='rgba(255,255,255,0.65)' stroke-width='1.8' stroke-linecap='round'/>
  <path d='M7.5 16.5h17a8.5 8.5 0 0 1-17 0Z' fill='rgba(255,255,255,0.92)'/>
  <path d='M12 25h8' stroke='rgba(255,255,255,0.92)' stroke-width='2' stroke-linecap='round'/>
  <path d='M12.5 12.5c0-1.4 1.2-1.8 1.2-3.2M16 12.5c0-1.4 1.2-1.8 1.2-3.2M19.5 12.5c0-1.4 1.2-1.8 1.2-3.2'
        stroke='#fff' stroke-width='1.6' stroke-linecap='round'/>
</svg>"""

ICON_INFO = """<svg width='15' height='15' viewBox='0 0 20 20' fill='currentColor' aria-hidden='true'>
  <path fill-rule='evenodd' d='M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a.75.75 0 000 1.5h.253a.25.25 0 01.244.304l-.459 2.066A1.75 1.75 0 0010.747 15H11a.75.75 0 000-1.5h-.253a.25.25 0 01-.244-.304l.459-2.066A1.75 1.75 0 009.253 9H9z' clip-rule='evenodd'/>
</svg>"""

ICON_WARN = """<svg width='16' height='16' viewBox='0 0 20 20' fill='currentColor' aria-hidden='true'>
  <path fill-rule='evenodd' d='M8.485 2.495c.673-1.167 2.357-1.167 3.03 0l6.28 10.875c.673 1.167-.17 2.625-1.516 2.625H3.72c-1.347 0-2.189-1.458-1.515-2.625L8.485 2.495zM10 5a.75.75 0 01.75.75v3.5a.75.75 0 01-1.5 0v-3.5A.75.75 0 0110 5zm0 9a1 1 0 100-2 1 1 0 000 2z' clip-rule='evenodd'/>
</svg>"""

ICON_BOWL = """<svg width='28' height='28' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.7' aria-hidden='true'>
  <path d='M3 12h18a9 9 0 0 1-18 0Z'/><path d='M8 21h8'/><path d='m15 5 4-2M12 6l6-3'/>
</svg>"""


def _macro_donut_svg(p_pct, c_pct, f_pct, kcal):
    """Biểu đồ vòng tròn tỷ lệ năng lượng Đạm / Tinh bột / Chất béo."""
    total = max(p_pct + c_pct + f_pct, 1)
    p, c, f = p_pct / total * 100, c_pct / total * 100, f_pct / total * 100
    r = 36
    circ = 2 * 3.14159265 * r
    seg_p = circ * p / 100
    seg_c = circ * c / 100
    seg_f = max(0.0, circ - seg_p - seg_c)
    off_c = -seg_p
    off_f = -(seg_p + seg_c)
    return f"""
    <div class='vf-donut-wrap' title='Phân bố năng lượng: Đạm {p_pct}% · Tinh bột {c_pct}% · Chất béo {f_pct}%'>
      <svg viewBox='0 0 100 100' class='vf-donut-svg' role='img' aria-label='Tỷ lệ đa lượng'>
        <circle cx='50' cy='50' r='{r}' fill='none' stroke='var(--border-color-primary)' stroke-width='11'/>
        <circle cx='50' cy='50' r='{r}' fill='none' stroke='#4a7c59' stroke-width='11'
                stroke-dasharray='{seg_p:.2f} {circ:.2f}' stroke-dashoffset='0' transform='rotate(-90 50 50)'/>
        <circle cx='50' cy='50' r='{r}' fill='none' stroke='#d9941e' stroke-width='11'
                stroke-dasharray='{seg_c:.2f} {circ:.2f}' stroke-dashoffset='{off_c:.2f}' transform='rotate(-90 50 50)'/>
        <circle cx='50' cy='50' r='{r}' fill='none' stroke='#b7472a' stroke-width='11'
                stroke-dasharray='{seg_f:.2f} {circ:.2f}' stroke-dashoffset='{off_f:.2f}' transform='rotate(-90 50 50)'/>
        <text x='50' y='48' text-anchor='middle' class='vf-donut-val'>{fmt_int(kcal)}</text>
        <text x='50' y='61' text-anchor='middle' class='vf-donut-unit'>kcal</text>
      </svg>
    </div>"""


# ───────────────────────────── dinh dưỡng (Mục 9 GVHD) ─────────────────────────────

NUTRI_EMPTY = empty(
    'Tải ảnh bữa ăn lên hoặc chọn ảnh mẫu bên trái rồi bấm <b>Nhận diện</b>: '
    'box món ăn, năng lượng, đạm, tinh bột, chất béo và cảnh báo dị ứng tham khảo sẽ hiện ở đây.',
    ICON_BOWL,
)

# Mục 9 (góp ý GVHD): giới hạn của phần dinh dưỡng và dị ứng, hiện ở mọi kết quả dinh dưỡng và đầu trang
LIMITS_TEXT = (
    'Dinh dưỡng chỉ mang tính minh họa: kcal và đa lượng lấy từ khẩu phần điển hình của món, '
    'khẩu phần suy từ diện tích box (không cân, không biết công thức thật, dầu mỡ, nước dùng). '
    'Cảnh báo dị ứng dựa trên thành phần thường gặp, có thể thiếu hoặc thừa. Không dùng cho chẩn đoán, '
    'chế độ ăn điều trị hay người có dị ứng nặng: hãy hỏi người bán / xem thành phần thực tế và tham khảo chuyên gia dinh dưỡng.'
)
LIMITS_HTML = (
    f"<details class='vf-limits'><summary>{ICON_INFO}<span><b>Ước tính minh họa</b> · khẩu phần suy từ diện tích box "
    f"theo nhóm món (tô / đĩa / chén chấm / rau), không phải cân thật. <u>Xem giới hạn</u></span></summary>"
    f"<div>{LIMITS_TEXT}</div></details>"
)


def nutrition_html(portions, open_names=()):
    open_names = list(dict.fromkeys(open_names))
    open_txt = ', '.join(esc(n) for n in open_names)
    if not portions and open_names:
        return empty(f'Chỉ thấy món ngoài 54 lớp (<b>{open_txt}</b>): đã khoanh box trên ảnh nhưng chưa có dữ liệu '
                     'dinh dưỡng cho các món này.')
    if not portions:
        return empty('Không có món nào vượt ngưỡng tin cậy. Thử giảm <b>Ngưỡng tin cậy</b> trong <b>Tùy chọn</b>.')
    s = NUTRITION.summarize(portions)
    p = s['pct']
    ref_pct = min(999, round(s['kcal'] / 2000 * 100))
    donut = _macro_donut_svg(p['protein'], p['carbs'], p['fat'], s['kcal'])

    kpis = f"""
    <div class='vf-nutri-top'>
      <div class='vf-kpis'>
        <div class='vf-kpi vf-kpi-main'>
          <span>Năng lượng ước tính</span>
          <b>{fmt_int(s['kcal'])} <small>kcal</small></b>
          <div class='vf-kpi-ref'>≈ {ref_pct}% mức 2.000 kcal/ngày</div>
        </div>
        <div class='vf-kpi vf-kpi-p'>
          <span><i class='vf-dot' style='background:#4a7c59'></i>Đạm (Protein)</span>
          <b>{num(s['protein_g'], 1)} <small>g</small></b>
          <div class='vf-kpi-ref'>{p['protein']}% năng lượng</div>
        </div>
        <div class='vf-kpi vf-kpi-c'>
          <span><i class='vf-dot' style='background:#d9941e'></i>Tinh bột (Carb)</span>
          <b>{num(s['carbs_g'], 1)} <small>g</small></b>
          <div class='vf-kpi-ref'>{p['carbs']}% năng lượng</div>
        </div>
        <div class='vf-kpi vf-kpi-f'>
          <span><i class='vf-dot' style='background:#b7472a'></i>Chất béo (Fat)</span>
          <b>{num(s['fat_g'], 1)} <small>g</small></b>
          <div class='vf-kpi-ref'>{p['fat']}% năng lượng</div>
        </div>
      </div>
      {donut}
    </div>
    <div class='vf-macro' title='Tỷ lệ năng lượng từ đạm / tinh bột / chất béo'>
      <i style='width:{p['protein']}%;background:#4a7c59'></i>
      <i style='width:{p['carbs']}%;background:#d9941e'></i>
      <i style='width:{p['fat']}%;background:#b7472a'></i>
    </div>"""

    groups = {}  # một dòng mỗi món (5 box nem chua -> 1 dòng ×5), số box giữ ở dạng chip
    for q in portions:
        groups.setdefault(q['name'], []).append(q)
    rows = []
    for name, qs in groups.items():
        q0, n = qs[0], len(qs)
        chips = ''.join(swatch(name, q.get('box_idx')) for q in qs)
        cnt = f" <span class='vf-count'>×{n}</span>" if n > 1 else ''
        name_col = (
            f"<div class='vf-dish-cell'><i class='vf-swatch' style='background:{core.hex_color_for(name)}'></i>"
            f"<div><b>{esc(name)}</b>{cnt}<div class='vf-sub'>{esc(q0['name_en'])}</div>"
            f"<div class='vf-idx-row'>{chips}</div></div></div>"  # dị ứng: chỉ ở khung cảnh báo bên dưới
        )
        if n == 1:
            portion = (f"<b>{esc(q0['portion_label'])}</b>"
                       f"<div class='vf-sub'>×{num(q0['scale'], 1)} · {num(q0['area_pct'], 1)}% ảnh</div>")
        else:
            labels = list(dict.fromkeys(q['portion_label'] for q in qs))
            each = f"mỗi phần {esc(labels[0])}" if len(labels) == 1 else 'nhiều cỡ khác nhau'
            portion = (f"<b>{n} phần</b><div class='vf-sub'>{each}</div>"
                       f"<div class='vf-sub'>tổng {num(sum(q['area_pct'] for q in qs), 1)}% ảnh</div>")
        rows.append((
            name_col,
            portion,
            f"<b>{fmt_int(sum(q['kcal'] for q in qs))}</b>",
            num(sum(q['protein_g'] for q in qs), 1),
            num(sum(q['carbs_g'] for q in qs), 1),
            num(sum(q['fat_g'] for q in qs), 1),
            score_cell(max(q['score'] for q in qs)),
        ))

    footer = (
        f"<b>Tổng cộng</b> <span class='vf-sub'>({len(portions)} phần · {len(groups)} món)</span>",
        "<span class='vf-sub'>Ước tính gộp</span>",
        f"<b>{fmt_int(s['kcal'])}</b>",
        f"<b>{num(s['protein_g'], 1)}</b>",
        f"<b>{num(s['carbs_g'], 1)}</b>",
        f"<b>{num(s['fat_g'], 1)}</b>",
        '—',
    )
    dishes = table(['Món (số box trên ảnh)', 'Khẩu phần', 'kcal', 'Đạm (g)', 'Carb (g)', 'Béo (g)', 'Điểm'],
                   rows, 'llrrrrr', footer=footer)

    allergy = ''
    if s['allergens']:
        items = ''.join(f"<li><b>{esc(a)}</b>: {esc(', '.join(n))}</li>" for a, n in s['allergens'].items())
        allergy = (f"<div class='vf-alert'>{ICON_WARN}<div><b>Có thể chứa chất gây dị ứng</b> "
                   f"<span class='vf-sub'>(theo thành phần điển hình, chỉ để tham khảo)</span>"
                   f"<ul>{items}</ul></div></div>")
    note = LIMITS_HTML
    if open_names:  # món ngoài 54 lớp không vào bảng và tổng
        note = (f"<p class='vf-note'>Chưa tính <b>{open_txt}</b> (món ngoài 54 lớp, chưa có dữ liệu dinh dưỡng).</p>"
                + note)
    return f"<div class='vf-nutri'>{kpis}{dishes}{allergy}{note}</div>"


# ───────────────────────────── handlers Tab 1 ─────────────────────────────

def gemini_html(vlm, items, warnings, used_caption='', used_is_en=False):
    if vlm.get('offline'):
        return ("<div class='vf-info-card'>Đang bật chế độ <b>Chỉ dùng detector 54 lớp</b> (không gửi ảnh tới Gemini). "
                "Bạn vẫn có thể gõ caption ở ô bên dưới rồi bấm <b>Khoanh lại theo caption này</b>.</div>")
    if vlm.get('error'):
        return (f"<div class='vf-alert'>{ICON_WARN}<div><b>Gemini không khả dụng:</b> {esc(vlm['error'])} "
                f"Hệ thống đã tự chuyển sang <b>prompt đủ 54 lớp</b> để đảm bảo kết quả khoanh vùng.</div></div>")
    found, best = {}, {}
    for i in items:
        found[i['name']] = found.get(i['name'], 0) + 1
        best[i['name']] = max(best.get(i['name'], 0), i['score'])
    when = 'từ bộ nhớ đệm (cache)' if vlm.get('cached') else fmt_ms(vlm.get('ms', 0))
    # Lớp gom (món ăn khác / món tráng miệng) bị bỏ vì Gemini đã đặt tên riêng cho món ngoài 54 lớp (xem run_detect)
    open_names = list(dict.fromkeys(o['name_vi'] for o in vlm.get('other_open') or [] if o.get('name_vi')))
    repl = ', '.join(esc(n) for n in open_names)

    def replaced(name):
        return bool(open_names) and name not in found and core.BY_NAME.get(name, {}).get('group') == 'catch_all'

    rows = []
    for d in vlm.get('dishes', []):
        cnt_found = found.get(d['name'], 0)
        if cnt_found == d['count']:
            badge = f"<span class='vf-match-ok'>{cnt_found}</span>"
        elif cnt_found > 0:
            badge = f"<span class='vf-match-part'>{cnt_found}</span>"
        else:
            badge = "<span class='vf-sub'>0</span>"
        if replaced(d['name']):
            badge = "<span class='vf-sub'>—</span>"
        rows.append((
            f"<div class='vf-dish-inline'>{swatch(d['name'])} <b>{esc(d['name'])}</b></div>",
            esc(d.get('position') or '—'),
            d['count'],
            badge,
            score_cell(best[d['name']]) if d['name'] in best else (
                f"<span class='vf-sub'>thay bằng tên riêng: {repl}</span>" if replaced(d['name'])
                else "<span class='vf-sub'>không thấy</span>"),
        ))
    out = []
    if vlm.get('description'):
        out.append(f"<div class='vf-quote'>{esc(vlm['description'])}</div>")
    if rows:
        out.append(table(['Món Gemini thấy', 'Vị trí', 'Gemini đếm', 'Box', 'Điểm cao nhất'], rows, 'llrrr'))
    out.append(f"<p class='vf-note'>Mô hình VLM: <b>{esc(str(vlm.get('model') or '—'))}</b> · {esc(when)}</p>")
    if vlm.get('caption') and vlm.get('caption_en'):
        out.append(
            f"<div class='vf-cap-preview'><span>Caption tiếng Việt của Gemini</span>"
            f"<p>{_highlight_caption(vlm['caption'], is_en_caption=False)}</p></div>"
        )
    if used_caption:
        lbl = 'Thực thể trong caption đang khoanh (tiếng Anh)' if used_is_en else 'Thực thể trong caption đang khoanh (tiếng Việt)'
        out.append(
            f"<div class='vf-cap-preview'><span>{lbl}</span>"
            f"<p>{_highlight_caption(used_caption, is_en_caption=used_is_en)}</p></div>"
        )
    cap_names = {h['name'] for h in core.parse_sentence(vlm.get('caption') or '')}
    if used_caption:
        cap_names |= {h['name'] for h in (core.parse_sentence_en(used_caption) if used_is_en
                                              else core.parse_sentence(used_caption))}
    gone = [n for n in core.CLASS_NAMES if n in cap_names and replaced(n)]
    if gone:
        out.append("<p class='vf-note'>" + ', '.join(f'<b>{esc(n)}</b>' for n in gone)
                   + f" trong caption là tên chung: không khoanh theo tên này mà thay bằng tên riêng Gemini đặt "
                   f"(<b>{repl}</b>), xem dòng <b>Ngoài 54 lớp</b>.</p>")
    if vlm.get('other'):
        n_open = {}
        for i in items:
            if i.get('open'):
                n_open[i['name']] = n_open.get(i['name'], 0) + 1
        out.append("<p class='vf-note'><b>Ngoài 54 lớp</b> (khoanh thử theo tên Gemini đặt, chưa có dinh dưỡng): " + ', '.join(
            f"{esc(o)} ({n_open[o]} box)" if o in n_open else f"{esc(o)} (không thấy)" for o in vlm['other']) + '</p>')
    if warnings:
        out.append("<p class='vf-note'><b>Lưu ý caption:</b> " + esc('; '.join(warnings)) + '</p>')
    return ''.join(out)


def _caption_for(vlm, model_name):
    """Caption đưa vào detector: mô hình *-EN dùng caption tiếng Anh của Gemini (nếu có), mô hình tiếng Việt dùng caption Việt."""
    if core.is_en(model_name) and vlm.get('caption_en'):
        return vlm['caption_en']
    return vlm.get('caption') or ''


def _need_image(image):
    if image is None or getattr(image, 'size', 0) == 0:
        raise gr.Error('Hãy tải ảnh bữa ăn lên trước (hoặc chọn một ảnh mẫu bên dưới).', title='Chưa có ảnh')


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
    """Nạp mô hình nếu chưa có trong RAM để tách riêng thời gian nạp lạnh khỏi độ trễ suy luận."""
    pills = []
    if not core.is_loaded(model_name):
        t0 = time.time()
        core.load_model(model_name)
        pills.append((f'Nạp mô hình {fmt_ms((time.time() - t0) * 1000)}', 'neutral'))
    if with_siglip and not core.is_siglip_loaded():
        t0 = time.time()
        core.load_siglip()
        pills.append((f'Nạp SigLIP {fmt_ms((time.time() - t0) * 1000)}', 'neutral'))
    return pills


def _check_model(model_name, table_map):
    if model_name not in table_map:
        raise gr.Error('Mô hình được chọn không có sẵn trên máy này.', title='Mô hình không hợp lệ')


def mode_pill(model_name, offline):
    if offline:
        src = 'Chỉ detector 54 lớp (cục bộ)'
    elif not core.supports_caption(model_name):
        src = 'Gemini + Tên món chuẩn (mô hình chỉ học OD)'
    elif core.is_en(model_name):
        src = 'Gemini + Caption hình thái (EN)'
    else:
        src = 'Gemini + Caption hình thái (VI)'
    return f"<div class='vf-active-mode'>Đang chọn: <b>{esc(short_model(model_name))}</b> · {esc(src)}</div>"


def _ground_caption(image, caption, dishes, thr, model_name, only_listed=False, cap_counts=True, top1_thr=0.1):
    """Caption -> box. Mô hình *-EN có học caption nhận nguyên caption tiếng Anh; mô hình chỉ học OD tự chuyển sang
    prompt tên món để giữ R@1 cao; caption tiếng Việt đưa vào mô hình *-EN chỉ còn tên món."""
    en_model = core.is_en(model_name)
    has_cap = core.supports_caption(model_name)
    is_en_cap = en_model and core.is_english_text(caption)

    if not has_cap:
        if dishes:
            names = [d['name'] for d in dishes]
            prompt = '. '.join((core.PROMPT_EN[n] if en_model else n) for n in names) + '.'
            _, items = core.ground(image, model_name, prompt, thr, top1_thr=top1_thr)
            if cap_counts:
                items = vlm_mod.keep_counts(items, dishes)
            warn = [f'{short_model(model_name)} chỉ học OD: tự chuyển sang prompt tên món (R@1 cao hơn caption dài)']
            return prompt, warn, items, en_model
        hits = core.parse_sentence_en(caption) if is_en_cap else core.parse_sentence(caption)
        if not hits:
            return '', [], [], en_model
        names = list(dict.fromkeys(h['name'] for h in hits))
        prompt = '. '.join((core.PROMPT_EN[n] if en_model else n) for n in names) + '.'
        _, items = core.ground(image, model_name, prompt, thr, top1_thr=top1_thr)
        return prompt, [f'{short_model(model_name)} chỉ học OD: rút gọn về prompt tên món'], items, en_model

    use_en = en_model and (is_en_cap or (not caption.strip() and bool(dishes)))
    if use_en:
        caption, warnings = vlm_mod.prepare_caption_en(caption, dishes)
        found = core.parse_sentence_en(caption)
    else:
        caption, warnings = vlm_mod.prepare_caption(caption, dishes)
        found = core.parse_sentence(caption)
        if en_model and found:
            warnings = warnings + ['detector chỉ dùng tên món trong caption tiếng Việt (bỏ vị trí, hình thái)']
    if not found:
        return caption, warnings, [], use_en
    _, items = core.ground(image, model_name, caption, thr, top1_thr=top1_thr)
    listed = {d['name'] for d in dishes}
    if only_listed and listed:  # tên lớp dùng để tả thành phần ("topped with shrimp") không thành một món riêng
        items = [i for i in items if i['name'] in listed]
    if cap_counts and dishes:
        items = vlm_mod.keep_counts(items, dishes)
    return caption, warnings, items, use_en


def _add_open(image, items, vlm, thr, model_name):
    """Thêm box cho món ngoài 54 lớp mà Gemini gọi tên (từ vựng mở, thử nghiệm)."""
    return items + core.detect_open(image, model_name, vlm.get('other_open') or [], items, thr)


def _render(image, items, vlm, caption, warnings, timing, used_is_en=False):
    items = sorted(items, key=lambda x: -x['score'])
    portions = []
    labels = []
    for k, i in enumerate(items, 1):
        suffix = ' (mới)' if i.get('open') else ''
        labels.append(f"#{k} {i['name']}{suffix} · {num(i['score'])}")
        if not i.get('open'):  # món ngoài 54 lớp chưa có dữ liệu dinh dưỡng
            portions.append(dict(NUTRITION.portion(i['name'], i['box'], image.shape), score=i['score'], box_idx=k))
    vis = core.draw(image, items, labels)
    n = len({i['name'] for i in items})
    keep = [timing[0]] + [t for t in timing[1:] if t[1] != 'neutral']  # mô hình + nguồn
    times = [t[0] for t in timing[1:] if t[1] == 'neutral']  # Gemini / nạp mô hình / detector -> 1 nhãn
    info = status(*keep, (f'{n} món · {len(items)} box', 'accent'), (' · '.join(times), 'neutral') if times else None)
    return vis, nutrition_html(portions, [i['name'] for i in items if i.get('open')]), info, gemini_html(vlm, items, warnings, caption, used_is_en), caption, vlm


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


def run_detect(image, thr, model_name, offline=False):
    """Gemini liệt kê món + viết caption hình thái -> detector khoanh box cho từng tên món trong caption."""
    _need_image(image)
    _check_model(model_name, core.MODELS)
    image = _prep_image(image)
    thr = _clamp_thr(thr)
    m_tag = (short_model(model_name), 'neutral')

    if offline:
        load_pills = _ensure_loaded(model_name)
        t0 = time.time()
        items = core.detect(image, model_name, thr)
        det_ms = (time.time() - t0) * 1000
        vlm = dict(dishes=[], other=[], other_open=[], caption='', caption_en='', description='',
                   model='—', ms=0, cached=False, error=None, offline=True)
        return _render(image, items, vlm, '', [],
                       [m_tag, ('Nguồn: Detector 54 lớp', 'herb'), *load_pills, (f'Detector {fmt_ms(det_ms)}', 'neutral')])

    vlm = vlm_mod.describe(image)
    load_pills = _ensure_loaded(model_name)
    if vlm['error']:
        t1 = time.time()
        items = core.detect(image, model_name, thr)
        det_ms = (time.time() - t1) * 1000
        return _render(image, items, vlm, '', [],
                       [m_tag, ('Dự phòng: Prompt 54 lớp', 'warn'), *load_pills, (f'Detector {fmt_ms(det_ms)}', 'neutral')])

    gem_src = 'Gemini (cache)' if vlm['cached'] else f"Gemini {fmt_ms(vlm['ms'])}"
    t1 = time.time()
    vlm = _name_catch_all(vlm)  # 'other dish' trong caption -> tên riêng Gemini đặt cho món ngoài 54 lớp
    raw_cap = _caption_for(vlm, model_name)
    caption, warnings, items, used_is_en = _ground_caption(
        image, raw_cap, vlm['dishes'], thr, model_name, only_listed=True, cap_counts=True, top1_thr=thr
    )
    if not caption.strip() and raw_cap:  # caption không có món nào trong 54 lớp: vẫn hiện để người dùng xem / sửa
        caption, used_is_en = raw_cap, core.is_en(model_name) and raw_cap == vlm.get('caption_en')
    if vlm.get('other_open'):
        # Gemini đã gọi tên riêng cho món ngoài 54 lớp -> lớp gom (món ăn khác / món tráng miệng) thường là chính món đó
        # bị liệt kê lần hai; box của nó dễ lệch (vd. khoanh lá trang trí) và cộng sai dinh dưỡng -> bỏ.
        items = [i for i in items if core.BY_NAME.get(i['name'], {}).get('group') != 'catch_all']
    items = _add_open(image, items, vlm, thr, model_name)
    det_ms = (time.time() - t1) * 1000
    if not core.supports_caption(model_name):
        src_pill = ('Nguồn: Gemini + Tên món (OD)', 'accent')
    else:
        src_pill = ('Nguồn: Gemini + Caption EN' if used_is_en else 'Nguồn: Gemini + Caption VI', 'accent')
    return _render(image, items, vlm, caption, warnings,
                   [m_tag, src_pill, (gem_src, 'neutral'), *load_pills, (f'Detector {fmt_ms(det_ms)}', 'neutral')],
                   used_is_en=used_is_en)


def run_recaption(image, caption, thr, model_name, vlm):
    """Khoanh lại theo caption người dùng sửa, không gọi lại Gemini và không ép thêm lại món người dùng đã xóa."""
    _need_image(image)
    _check_model(model_name, core.MODELS)
    image = _prep_image(image)
    thr = _clamp_thr(thr)
    caption = _clean_text(caption)
    if not caption:
        raise gr.Error('Hãy nhập caption có tên món (tiếng Anh hoặc tiếng Việt) trước khi khoanh lại.', title='Caption trống')
    vlm = dict(vlm or dict(dishes=[], other=[], other_open=[], description='', model='—', ms=0, cached=True), error=None, offline=False)
    load_pills = _ensure_loaded(model_name)
    t1 = time.time()
    # Không truyền vlm['dishes'] để người dùng có thể xóa món sai hoặc đổi số lượng tự do trong caption
    caption, warnings, items, used_is_en = _ground_caption(
        image, caption, (), thr, model_name, only_listed=False, cap_counts=False, top1_thr=thr
    )
    items = _add_open(image, items, vlm, thr, model_name)
    det_ms = (time.time() - t1) * 1000
    return _render(image, items, vlm, caption, warnings,
                   [(short_model(model_name), 'neutral'), ('Theo caption đã sửa', 'accent'),
                    *load_pills, (f'Detector {fmt_ms(det_ms)}', 'neutral')],
                   used_is_en=used_is_en)


def restore_caption(vlm, model_name, current_cap):
    if not vlm:
        return current_cap
    if not core.supports_caption(model_name) and vlm.get('dishes'):
        en_model = core.is_en(model_name)
        return '. '.join((core.PROMPT_EN[d['name']] if en_model else d['name']) for d in vlm['dishes']) + '.'
    orig = _caption_for(vlm, model_name)
    return orig or current_cap


def clear_detect_state():
    return None, ''


# ───────────────────────────── handlers Tab 2 ─────────────────────────────

def run_ground(image, sentence, thr, model_name):
    _need_image(image)
    _check_model(model_name, core.MODELS)
    image = _prep_image(image)
    thr = _clamp_thr(thr)
    sentence = _clean_text(sentence)
    if not sentence:
        raise gr.Error('Hãy nhập một câu mô tả có tên món.', title='Chưa có câu mô tả')
    if core.is_en(model_name) and core.is_english(sentence):
        sentence, _ = vlm_mod.prepare_caption_en(sentence)  # câu Anh dài quá 250 token BERT thì điểm ra NaN

    load_pills = _ensure_loaded(model_name)
    t0 = time.time()
    ents, items = core.ground(image, model_name, sentence, thr)
    ms = (time.time() - t0) * 1000
    is_en_sent = core.is_en(model_name) and core.is_english(sentence)

    if not ents:
        sample_aliases = '<i>nước chấm</i> → đồ chấm, <i>giò lụa</i> → chả giò, <i>nộm</i> → gỏi, <i>nước mắm</i> → đồ chấm'
        guide = empty(
            f'Chưa nhận ra tên món nào trong 54 lớp từ câu vừa nhập.<br>'
            f'Hãy thử dùng tên món hoặc tên gọi khác ({sample_aliases}) — xem đầy đủ ở tab <b>Từ điển món</b>.'
        )
        return image, status((short_model(model_name), 'neutral'), *load_pills, ('0 cụm khớp', 'warn')), guide

    items = sorted(items, key=lambda x: -x['score'])
    labels = [f"#{k} {i['surface']} · {num(i['score'])}" for k, i in enumerate(items, 1)]
    vis = core.draw(image, items, labels)

    # Xây dựng chuỗi prompt thực tế đưa vào mô hình để minh bạch
    if is_en_sent:
        mode_tag = ('Grounding câu EN nguyên bản (vị trí + hình thái)', 'accent')
        prompt_note = 'Đưa nguyên câu tiếng Anh vào BERT (kèm spans của từng món).'
    elif core.is_en(model_name):
        en_prompt = '. '.join(core.PROMPT_EN[e['name']] for e in ents) + '.'
        mode_tag = ('Trích xuất tên món VI → EN', 'herb')
        prompt_note = f'Prompt đưa vào mô hình {short_model(model_name)}: "{en_prompt}"'
    else:
        mode_tag = ('Grounding câu tiếng Việt', 'accent')
        prompt_note = 'Đưa nguyên câu tiếng Việt vào BERT.'

    query_card = (
        f"<div class='vf-query-card'>"
        f"<div class='vf-query-label'>Cụm món nhận diện được trong câu</div>"
        f"<div class='vf-query-text'>{_highlight_caption(sentence, is_en_caption=is_en_sent)}</div>"
        f"<div class='vf-sub'>{esc(prompt_note)}</div>"
        f"</div>"
    )

    rows = []
    for j, e in enumerate(ents):
        mine = [(k, i) for k, i in enumerate(items, 1) if i['entity'] == j]
        top = score_cell(mine[0][1]['score']) if mine else "<span class='vf-sub'>không thấy</span>"
        box_tags = ' '.join(swatch(e['name'], k) for k, _ in mine) if mine else "<span class='vf-sub'>—</span>"
        rows.append((
            f"<div class='vf-dish-inline'>{swatch(e['name'])} «{esc(e['surface'])}»</div>",
            novel_tag(e['name']),
            box_tags,
            top,
            len(mine),
        ))
    n_hit = sum(1 for j in range(len(ents)) if any(i['entity'] == j for i in items))
    times = [t[0] for t in load_pills] + [fmt_ms(ms)]
    info = status((short_model(model_name), 'neutral'), mode_tag,
                  (f'{n_hit}/{len(ents)} cụm · {len(items)} box', 'accent'), (' · '.join(times), 'neutral'))
    return vis, info, query_card + table(['Cụm trong câu', 'Lớp chuẩn', 'Box khớp', 'Điểm cao nhất', 'SL'], rows, 'lllrr')


# ───────────────────────────── handlers Tab 3 ─────────────────────────────

def run_ov(image, thr, model_name):
    """Món mới (không có box người vẽ): cùng một lần chạy detector, trái = tên detector tự gọi, phải = + SigLIP gọi lại tên."""
    _need_image(image)
    if not model_name or model_name not in core.OV_MODELS:
        raise gr.Error('Máy này chưa có checkpoint OV phù hợp.', title='Thiếu mô hình OV')
    image = _prep_image(image)
    thr = _clamp_thr(thr)
    load_pills = _ensure_loaded(model_name, with_siglip=True)
    t0 = time.time()
    det, sig = core.detect_ov(image, model_name, thr)
    ms = (time.time() - t0) * 1000

    det_labs = [f"#{k} {i['name']} · {num(i['score'])}" for k, i in enumerate(det, 1)]
    sig_labs = [f"#{k} {i['name']} · {num(i['score'])}" for k, i in enumerate(sig, 1)]

    renamed = [i for i in sig if i['name'] != i['det_name']]
    n_det_nov = sum(i['novel'] for i in det)
    n_sig_nov = sum(i['novel'] for i in sig)

    if renamed:
        diffs = ''.join(
            f"<span class='vf-diff-chip'>{esc(i['det_name'])} <b>→</b> {novel_tag(i['name'])}</span>"
            for i in renamed[:6]
        )
        summary_html = (
            f"<div class='vf-ov-summary'><b>SigLIP đã gọi lại tên cho {len(renamed)} box:</b>"
            f"<div class='vf-diff-chips'>{diffs}</div></div>"
        )
    elif sig:
        summary_html = (
            "<div class='vf-ov-summary vf-ov-same'><b>SigLIP đồng thuận với nhãn của detector</b> "
            "trên các box vượt ngưỡng (không có box bị đổi tên).</div>"
        )
    else:
        summary_html = ''

    if not sig:
        extra = (
            f' Detector tự gọi có <b>{len(det)}</b> box nhưng điểm trộn hình học '
            f'(<i>obj · √(s<sub>det</sub>/obj · p<sub>SigLIP</sub>)</i>) thấp hơn ngưỡng {num(thr)}.'
            if det else ''
        )
        tbl = empty(f'Không có box nào vượt ngưỡng sau bước trộn điểm.{extra} Thử giảm ngưỡng tin cậy trong <b>Tùy chọn</b>.')
    else:
        rows = []
        for k, i in enumerate(sig, 1):
            changed = " <span class='vf-changed'>đổi tên</span>" if i['name'] != i['det_name'] else ''
            rows.append((
                swatch(i['name'], k),
                f"{novel_tag(i['det_name'])} <span class='vf-sub'>{num(i['det_score'])}</span>",
                f"{novel_tag(i['sig_name'])} <span class='vf-sub'>{num(i['sig_p'])}</span>",
                f"<b>{novel_tag(i['name'])}</b> <span class='vf-score'>{num(i['score'])}</span>{changed}",
            ))
        tbl = table(['Box', 'Detector gọi là', 'SigLIP thấy giống nhất', 'Kết quả cuối'], rows, 'clll')

    times = [t[0] for t in load_pills] + [fmt_ms(ms)]
    info = status(
        (short_model(model_name), 'neutral'),
        (f'Detector {n_det_nov} món mới / {len(det)} box', 'herb'),
        (f'+ SigLIP {n_sig_nov} món mới / {len(sig)} box · đổi tên {len(renamed)}', 'accent'),
        (' · '.join(times), 'neutral'),
    )
    return core.draw(image, det, det_labs), core.draw(image, sig, sig_labs), info, summary_html, tbl


# ───────────────────────────── nội dung tĩnh ─────────────────────────────

HEADER = f"""
<div class='vf-hero'>
  <div class='vf-brand'>
    <div class='vf-logo'>{LOGO_SVG}</div>
    <div>
      <div class='vf-kicker'>ĐỒ ÁN TỐT NGHIỆP · THỊ GIÁC &amp; NGÔN NGỮ</div>
      <h1>ViFood-54</h1>
      <p>Nhận diện 54 món ăn Việt, tìm món theo câu mô tả và ước lượng dinh dưỡng minh họa</p>
    </div>
  </div>
  <div class='vf-stats'>
    <div title='Số lớp món ăn trong bộ dữ liệu ViFood-54'><b>54</b><span>lớp món Việt</span><small>46 cơ sở · 8 mới</small></div>
    <div title='B3b-EN-lr, tập test, câu mô tả mức L2'><b>0,896</b><span>R@1 tìm theo câu</span><small>B3b-EN-lr · Test</small></div>
    <div title='OV-S1P-EN-lr, 8 món không có box lúc train'><b>0,556</b><span>AP món mới</span><small>+SigLIP: 0,608</small></div>
  </div>
</div>
<div class='vf-top-notice'>{ICON_INFO}<span><b>Lưu ý minh họa:</b> Năng lượng, khẩu phần và cảnh báo dị ứng chỉ mang tính tham khảo từ diện tích box và thành phần điển hình; không thay thế tư vấn y tế hay dinh dưỡng chuyên môn.</span></div>
"""

HOW_DETECT = """<p class='vf-help'>Gemini gọi tên món, detector khoanh box theo caption. Ảnh được gửi tới Gemini API
(tắt trong <b>Tùy chọn</b>).</p>"""

HOW_GROUND = """<p class='vf-help'>Viết một câu có tên món (tiếng Việt hoặc tiếng Anh). Câu tiếng Anh dùng cả vị trí
và đặc điểm; câu tiếng Việt chỉ lấy tên món.</p>"""

OV_LEAD = (
    "<p class='vf-help'><b>8 món mới</b> không có box người vẽ lúc train: "
    + ', '.join(esc(n) for n in sorted(NOVEL)) + '.</p>'
)

OV_ABOUT = (
    "<p><b>Trái:</b> detector tự gọi tên. <b>Phải:</b> SigLIP (mô hình ảnh–chữ pretrain trên web, không train thêm) xem "
    "lại từng box và gọi lại tên theo tên + mô tả hình thái của món, trộn với điểm detector.</p>"
    + table(['Tập test, 175 box món mới', 'AP món mới', 'AP 46 món cũ'], [
        ('OV-S1-EN-lr · chỉ học 46 món', '0,071', '0,527'),
        ('<b>OV-S1P-EN-lr</b> · giám sát yếu (pseudo-box từ nhãn mức ảnh, lọc SigLIP)', '<b>0,556</b>', '0,520'),
        ('OV-S1P-gốc-EN-lr · giám sát yếu, pseudo-box không lọc', '0,495', '0,528'),
        ('<b>OV-S1P-EN-lr + SigLIP</b> · gọi lại tên', '<b>0,608</b>', '<b>0,552</b>'),
        ("<span class='vf-sub'>Trần: B1-EN-lr*, có box người vẽ cả 54 món</span>", '0,618', '0,530')],
        'lrr')
    + "<p class='vf-note'>OV-S1P-EN-lr đạt khoảng 90% trần (chênh −0,062, CI 95% −0,097…−0,023). "
      "Thêm SigLIP chấm lại tên: 0,556 → <b>0,608</b> (≈ 98% trần, chưa phân biệt được với trần). "
      "SigLIP thêm ~1,1 s/ảnh và ~1,7 GB VRAM trên GPU L4.</p>"
)


# ───────────────────────────── Tab 4: Từ điển 54 món ─────────────────────────────

_GROUP_LABELS = [('Tất cả nhóm (54)', 'all'), (f'Món mới · OV Novel ({len(NOVEL)})', 'novel')]
for _sc_key, _sc_info in core.SUPERCATEGORIES.items():
    _cnt = sum(1 for c in core.TAXONOMY if c.get('supercategory') == _sc_key)
    if _cnt:
        _GROUP_LABELS.append((f"{_sc_info['name'].capitalize()} ({_cnt})", _sc_key))


def filter_dictionary(group_key='all', query=''):
    q = (query or '').strip().lower()
    rows, names = [], []
    for c in core.TAXONOMY:
        name = c['name']
        if group_key == 'novel' and name not in NOVEL:
            continue
        if group_key not in ('all', 'novel') and c.get('supercategory') != group_key:
            continue
        e = NUTRITION.db[name]
        en_name = core.PROMPT_EN[name]
        sc_vi = core.SUPERCATEGORIES.get(c.get('supercategory', ''), {}).get('name', '')
        if q:
            hay = ' '.join([
                name, en_name, sc_vi, ' '.join(c.get('aliases', [])),
                c['visual']['definition'], e.get('serving', ''), e.get('note', ''),
                ' '.join(e.get('allergens', [])),
            ]).lower()
            if q not in hay:
                continue
        disp = name
        rows.append([
            disp, en_name, sc_vi, e['serving'],
            e['calories_kcal'],
            e['protein_g'], e['carbs_g'], e['fat_g'],
        ])
        names.append(name)
    return rows, names


def _source_line(e):
    """Nguồn số liệu dinh dưỡng của món (nutrition_vifood54.json -> source)."""
    src = e.get('source') or {}
    if src.get('nin_code'):
        return (f"<p class='vf-sub'>Nguồn: Bảng thành phần thực phẩm Việt Nam (Viện Dinh dưỡng), mã {esc(src['nin_code'])} "
                f"– {esc(src['nin_name'])}, {src['per_100g']['kcal']} kcal/100 g × {src['serving_g']} g "
                f"({esc(src['match'])}).</p>")
    return "<p class='vf-sub'>Không có trong Bảng thành phần thực phẩm Việt Nam: giá trị ước tính tham khảo.</p>"


def dish_detail_html(name):
    if not name or name not in core.BY_NAME:
        return empty('Chọn một món trong bảng bên trái để xem chi tiết đặc điểm nhận biết, tên gọi khác và dinh dưỡng.')
    c = core.BY_NAME[name]
    e = NUTRITION.db[name]
    en_name = core.PROMPT_EN[name]
    col = core.hex_color_for(name)
    sc_vi = core.SUPERCATEGORIES.get(c.get('supercategory', ''), {}).get('name', '')
    vis_en_def, vis_en_attrs = core.VISUAL_EN.get(name, ('', []))
    is_nov = name in NOVEL

    split_badge = (
        "<span class='vf-new'>Món mới (OV Novel)</span>" if is_nov
        else "<span class='vf-base-badge'>Món cơ sở (Base)</span>"
    )
    aliases = c.get('aliases') or []
    alias_html = ''.join(f"<span class='vf-alias-chip'>{esc(a)}</span>" for a in aliases) if aliases else "<span class='vf-sub'>Không có</span>"
    attrs = c['visual'].get('attrs') or []
    attr_html = ''.join(f"<li>{esc(a)}</li>" for a in attrs[:4])
    allergens = e.get('allergens') or []
    all_html = ''.join(f"<span class='vf-allergy-pill'>{esc(a)}</span>" for a in allergens) if allergens else (
        "<span class='vf-sub'>Chưa ghi nhận chất dị ứng điển hình (vẫn cần kiểm tra thành phần thực tế)</span>"
    )

    cal_p, cal_c, cal_f = e['protein_g'] * 4, e['carbs_g'] * 4, e['fat_g'] * 9
    tot_cal = max(cal_p + cal_c + cal_f, 1.0)
    pp, cp, fp = round(cal_p / tot_cal * 100), round(cal_c / tot_cal * 100), round(cal_f / tot_cal * 100)
    est_note = ''

    return f"""
    <div class='vf-dish-card' style='--dish-col:{col}'>
      <div class='vf-dish-head'>
        <div>
          <div class='vf-dish-badges'>{split_badge}<span class='vf-group-badge'>{esc(sc_vi)}</span></div>
          <h3>{esc(name.capitalize())}</h3>
          <div class='vf-dish-en'>BERT / Prompt EN: <code>{esc(en_name)}</code></div>
        </div>
        <div class='vf-dish-kcal'>
          <b>{fmt_int(e['calories_kcal'])}</b>
          <span>kcal / khẩu phần</span>
        </div>
      </div>

      <div class='vf-dish-sec'>
        <div class='vf-dish-lbl'>Tên gọi khác nhận diện trong Tab 2</div>
        <div class='vf-alias-wrap'>{alias_html}</div>
      </div>

      <div class='vf-dish-sec'>
        <div class='vf-dish-lbl'>Nhận biết bằng mắt</div>
        <p class='vf-dish-def'>{esc(c['visual']['definition'])}</p>
        {f"<p class='vf-sub' style='margin-top:4px'>EN: {esc(vis_en_def)}</p>" if vis_en_def else ''}
        {f"<ul class='vf-attr-list'>{attr_html}</ul>" if attr_html else ''}
      </div>

      <div class='vf-dish-sec'>
        <div class='vf-dish-lbl'>Dinh dưỡng 1 khẩu phần chuẩn: <b>{esc(e['serving'])}</b>{est_note}</div>
        <div class='vf-dish-macros'>
          <div><span>Đạm</span><b>{num(e['protein_g'], 1)} g</b></div>
          <div><span>Tinh bột</span><b>{num(e['carbs_g'], 1)} g</b></div>
          <div><span>Chất béo</span><b>{num(e['fat_g'], 1)} g</b></div>
        </div>
        <div class='vf-macro' style='margin:6px 0 8px'>
          <i style='width:{pp}%;background:#4a7c59'></i>
          <i style='width:{cp}%;background:#d9941e'></i>
          <i style='width:{fp}%;background:#b7472a'></i>
        </div>
        <p class='vf-sub'>{esc(e.get('note', ''))}</p>
        {_source_line(e)}
      </div>

      <div class='vf-dish-sec'>
        <div class='vf-dish-lbl'>Chất gây dị ứng thường gặp (tham khảo)</div>
        <div class='vf-alias-wrap'>{all_html}</div>
      </div>
    </div>"""


def on_dict_filter(group_key, query):
    rows, names = filter_dictionary(group_key, query)
    first = names[0] if names else None
    return rows, names, dish_detail_html(first)


def on_dict_select(evt: gr.SelectData, names_state):
    name = None
    if evt.row_value and len(evt.row_value) > 0:
        cand = str(evt.row_value[0]).strip()
        if cand in core.BY_NAME:
            name = cand
    if not name and names_state and evt.index is not None:
        r = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        if 0 <= r < len(names_state):
            name = names_state[r]
    return dish_detail_html(name)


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
    body_background_fill='#f6f2ea', body_background_fill_dark='*neutral_950',
    body_text_color='#27211c', body_text_color_subdued='#766b61',
    block_background_fill='#ffffff', block_background_fill_dark='*neutral_900',
    block_border_width='1px', block_border_color='#e7dfd2', block_border_color_dark='*neutral_800',
    block_radius='14px', block_shadow='0 2px 8px rgba(60, 40, 20, 0.04)',
    block_label_background_fill='rgba(255, 255, 255, 0.94)', block_label_background_fill_dark='*neutral_900',
    block_label_border_width='0px', block_label_radius='0 0 10px 0',
    block_label_text_color='*neutral_500', block_label_text_weight='500',
    block_title_text_weight='600', panel_background_fill='#faf6ef', panel_background_fill_dark='*neutral_900',
    panel_border_width='1px', panel_border_color='#e7dfd2',
    input_background_fill='#fffdf9', input_background_fill_dark='*neutral_800', input_border_color='#e0d7c7',
    input_radius='10px', input_shadow='none', input_shadow_focus='0 0 0 3px rgba(183, 71, 42, 0.16)',
    input_border_color_focus='*primary_400',
    button_large_radius='11px', button_large_padding='12px 20px', button_large_text_weight='600',
    button_primary_background_fill='*primary_500', button_primary_background_fill_hover='*primary_600',
    button_primary_text_color='#ffffff', button_primary_border_color='*primary_500',
    button_secondary_background_fill='#ffffff', button_secondary_background_fill_hover='*primary_50',
    button_secondary_border_color='#dfd5c5', button_secondary_text_color='*primary_700',
    slider_color='*primary_500', checkbox_label_background_fill='transparent',
    layout_gap='14px',
)

CSS = """
:root {
  --vf-surface-soft: #fbf7f0;
  --vf-surface-warn: #fdf3dc;
  --vf-text-warn: #805200;
  --vf-border-warn: #ecd6a2;
  --vf-alert-bg: #fdf1ee;
  --vf-alert-border: #f2cfc4;
  --vf-alert-text: #6b291a;
  --vf-limits-bg: #f6f1e7;
  --vf-limits-border: #e2d8c8;
  --vf-limits-text: #594f46;
}
.dark {
  --vf-surface-soft: #1f1b18;
  --vf-surface-warn: rgba(217, 148, 30, 0.14);
  --vf-text-warn: #f2c063;
  --vf-border-warn: rgba(217, 148, 30, 0.35);
  --vf-alert-bg: rgba(183, 71, 42, 0.14);
  --vf-alert-border: rgba(183, 71, 42, 0.38);
  --vf-alert-text: #f3b5a5;
  --vf-limits-bg: #1c1917;
  --vf-limits-border: #2e2925;
  --vf-limits-text: #c2b7ac;
}

.gradio-container { max-width: 1280px !important; min-width: 0 !important; width: 100% !important; margin: 0 auto !important; padding-top: 16px !important; }
footer { opacity: .55; }

/* header */
.vf-hero {
  display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap;
  padding: 22px 26px; border-radius: 18px 18px 0 0; color:#fff;
  background: radial-gradient(125% 160% at 0% 0%, #cf5b38 0%, #a33e24 55%, #662617 100%);
  box-shadow: 0 8px 24px rgba(102, 38, 23, 0.16);
}
.vf-hero, .vf-hero * { color:#fff !important; }
.vf-brand { display:flex; align-items:center; gap:16px; flex: 1 1 340px; min-width:0; }
.vf-brand > div { min-width:0; }
.vf-logo {
  flex: none; width:54px; height:54px; border-radius:15px; display:grid; place-items:center;
  background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.22);
}
.vf-kicker {
  display:inline-block; font-size:.68rem; font-weight:700; letter-spacing:.09em;
  padding:2px 8px; border-radius:999px; background:rgba(255,255,255,.16); margin-bottom:5px;
}
.vf-hero h1 { margin:0 !important; font-size:1.65rem !important; font-weight:800; letter-spacing:-.01em; line-height:1.15; }
.vf-hero p { margin:4px 0 0 !important; opacity:.88; font-size:.93rem; line-height:1.45; }
.vf-stats { display:flex; gap:10px; flex-wrap:wrap; }
.vf-stats > div {
  min-width:120px; padding:10px 14px; border-radius:13px;
  background: rgba(255,255,255,.11); border:1px solid rgba(255,255,255,.20);
  backdrop-filter: blur(4px);
}
.vf-stats b { display:block; font-size:1.35rem; font-weight:800; line-height:1.15; font-variant-numeric: tabular-nums; }
.vf-stats span { display:block; font-size:.77rem; font-weight:600; opacity:.92; margin-top:2px; }
.vf-stats small { display:block; font-size:.68rem; opacity:.72; margin-top:1px; }

.vf-top-notice {
  display:flex; align-items:flex-start; gap:8px; padding:9px 16px;
  border-radius: 0 0 14px 14px; margin-bottom: 6px;
  background: var(--vf-limits-bg); border: 1px solid var(--vf-limits-border); border-top: none;
  color: var(--vf-limits-text); font-size: .79rem; line-height: 1.45;
}
.vf-top-notice svg { flex:none; margin-top:2px; opacity:.85; }

/* tabs */
.tab-wrapper { margin-top: 4px; }
button[role="tab"] { font-weight:600 !important; font-size:.94rem !important; padding: 10px 16px !important; transition: color .15s ease; }
button[role="tab"][aria-selected="true"] { color: var(--primary-600) !important; }

/* text helpers */
.vf-help { margin: 0 0 4px; color: var(--body-text-color-subdued); font-size:.89rem; line-height:1.55; }
.vf-note { margin: 10px 0 0; color: var(--body-text-color-subdued); font-size:.8rem; line-height:1.5; }
.vf-sub { color: var(--body-text-color-subdued); font-size:.79rem; }
.vf-empty {
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:8px;
  padding: 28px 20px; text-align:center; color: var(--body-text-color-subdued); font-size:.9rem;
  border:1px dashed var(--border-color-primary); border-radius:12px; line-height:1.6;
  background: var(--vf-surface-soft);
}
.vf-empty-ic { opacity:.55; color: var(--primary-500); }
.vf-active-mode {
  display:inline-flex; align-items:center; gap:6px; padding:5px 10px; border-radius:8px;
  font-size:.79rem; color: var(--body-text-color-subdued);
  background: var(--vf-surface-soft); border:1px solid var(--border-color-primary);
}
.vf-active-mode b { color: var(--primary-600); }

/* examples gallery grid */
.vf-examples-grid .gallery { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; gap: 8px !important; }
.vf-ov-examples .gallery { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; gap: 8px !important; }

/* pills / chips / badges */
.vf-status { display:flex; flex-wrap:wrap; gap:6px; min-height: 6px; }
.vf-pill {
  font-size:.78rem; font-weight:600; padding:4px 10px; border-radius:999px;
  font-variant-numeric: tabular-nums; border:1px solid transparent;
}
.vf-pill-accent { background: var(--primary-50); color: var(--primary-700); border-color: var(--primary-200); }
.vf-pill-herb { background: var(--secondary-50); color: var(--secondary-700); border-color: var(--secondary-200); }
.vf-pill-warn { background: var(--vf-surface-warn); color: var(--vf-text-warn); border-color: var(--vf-border-warn); }
.vf-pill-neutral { background: var(--vf-surface-soft); color: var(--body-text-color-subdued); border-color: var(--border-color-primary); }

.vf-chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
.vf-chip { font-size:.82rem; font-weight:500; padding:4px 10px; border-radius:8px; background: var(--primary-50); color: var(--primary-700); border:1px solid var(--primary-100); }
.vf-new { font-size:.67rem; font-weight:700; text-transform:uppercase; padding:2px 6px; border-radius:6px; background: var(--primary-500); color:#fff; vertical-align: 1px; letter-spacing:.03em; }
.vf-base-badge { font-size:.67rem; font-weight:700; text-transform:uppercase; padding:2px 6px; border-radius:6px; background: var(--secondary-100); color: var(--secondary-700); }
.vf-group-badge { font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:6px; background: var(--vf-surface-soft); color: var(--body-text-color-subdued); border:1px solid var(--border-color-primary); }
.vf-changed { font-size:.7rem; font-weight:600; padding:2px 6px; border-radius:6px; background: var(--vf-surface-warn); color: var(--vf-text-warn); border:1px solid var(--vf-border-warn); }
.vf-tag-best { font-size:.68rem; font-weight:700; padding:2px 6px; border-radius:6px; background: var(--primary-50); color: var(--primary-700); margin-left:4px; }
.vf-tag-herb { font-size:.68rem; font-weight:700; padding:2px 6px; border-radius:6px; background: var(--secondary-50); color: var(--secondary-700); margin-left:4px; }

/* box swatch + score bar */
.vf-dish-cell { display:flex; align-items:flex-start; gap:8px; }
.vf-dish-inline { display:inline-flex; align-items:center; gap:6px; }
.vf-idx {
  flex:none; display:inline-flex; align-items:center; justify-content:center; min-width:24px; height:20px;
  padding:0 5px; border-radius:6px; color:#fff; font-size:.72rem; font-weight:700; margin-top:1px;
  font-variant-numeric: tabular-nums;
}
.vf-swatch { display:inline-block; width:10px; height:10px; border-radius:50%; flex:none; margin-top:4px; }
.vf-mini-tags { display:flex; flex-wrap:wrap; gap:4px; margin-top:4px; }
.vf-mini-tag { font-size:.69rem; padding:1px 6px; border-radius:5px; background: var(--vf-alert-bg); color: var(--vf-alert-text); border:1px solid var(--vf-alert-border); }

.vf-score-cell { display:inline-flex; flex-direction:column; align-items:flex-end; gap:3px; min-width:48px; }
.vf-score { font-variant-numeric: tabular-nums; font-weight:700; color: var(--secondary-700); font-size:.86rem; }
.vf-score-bar { width:46px; height:4px; border-radius:99px; background: var(--border-color-primary); overflow:hidden; display:block; }
.vf-score-bar i { display:block; height:100%; background: var(--secondary-500); border-radius:99px; }

/* tables */
.vf-table-wrap { overflow-x:auto; border:1px solid var(--border-color-primary); border-radius:12px; background: var(--block-background-fill); }
.vf-table { width:100%; border-collapse:collapse; font-size:.87rem; border:none !important; margin:0 !important; }
.vf-table th, .vf-table td { border-left:none !important; border-right:none !important; border-top:none !important; background: transparent; }
.vf-table th {
  font-weight:700; font-size:.73rem; text-transform:uppercase; letter-spacing:.04em;
  color: var(--body-text-color-subdued); padding: 9px 11px; border-bottom: 1px solid var(--border-color-primary);
  background: var(--vf-surface-soft);
}
.vf-table td { padding: 9px 11px; border-bottom: 1px solid var(--border-color-primary); vertical-align: top; font-variant-numeric: tabular-nums; }
.vf-table tbody tr:last-child td { border-bottom: none; }
.vf-table tbody tr:hover td { background: var(--vf-surface-soft); }
.vf-table tfoot td { padding: 10px 11px; border-top: 2px solid var(--border-color-primary); background: var(--vf-surface-soft); }

/* nutrition */
.vf-nutri-top { display:grid; grid-template-columns: 1fr 112px; gap:12px; align-items:stretch; margin-bottom:10px; }
.vf-kpis { display:grid; grid-template-columns: 1.35fr 1fr 1fr 1fr; gap:8px; }
.vf-kpi {
  padding: 11px 13px; border-radius:12px; background: var(--vf-surface-soft);
  border: 1px solid var(--border-color-primary); display:flex; flex-direction:column; justify-content:space-between;
}
.vf-kpi span { display:flex; align-items:center; gap:6px; font-size:.76rem; font-weight:500; color: var(--body-text-color-subdued); }
.vf-kpi b { display:block; font-size:1.38rem; font-weight:800; line-height:1.2; margin: 4px 0 2px; font-variant-numeric: tabular-nums; }
.vf-kpi b small { font-size:.78rem; font-weight:600; color: var(--body-text-color-subdued); }
.vf-kpi-ref { font-size:.72rem; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.vf-kpi-main { background: var(--primary-50); border-color: var(--primary-200); }
.vf-kpi-main b { color: var(--primary-600); font-size:1.65rem; }
.vf-kpi-p { border-top: 3px solid #4a7c59; }
.vf-kpi-c { border-top: 3px solid #d9941e; }
.vf-kpi-f { border-top: 3px solid #b7472a; }
.vf-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }

.vf-donut-wrap {
  display:grid; place-items:center; padding:8px; border-radius:12px;
  background: var(--vf-surface-soft); border:1px solid var(--border-color-primary);
}
.vf-donut-svg { width:92px; height:92px; }
.vf-donut-val { font-size:17px; font-weight:800; fill: currentColor; font-variant-numeric: tabular-nums; }
.vf-donut-unit { font-size:9.5px; fill: var(--body-text-color-subdued); }

.vf-macro { display:flex; height:8px; border-radius:99px; overflow:hidden; margin: 0 0 12px; background: var(--border-color-primary); gap:1px; }
.vf-macro i { display:block; height:100%; }

.vf-alert {
  display:flex; align-items:flex-start; gap:10px; margin-top: 12px; padding: 11px 14px; border-radius:12px;
  font-size:.86rem; background: var(--vf-alert-bg); border:1px solid var(--vf-alert-border); color: var(--vf-alert-text);
}
.vf-alert svg { flex:none; margin-top:2px; }
.vf-alert ul { margin: 6px 0 0 18px; padding:0; }

.vf-limits {
  display:flex; align-items:flex-start; gap:9px; margin-top:10px; padding:10px 13px; border-radius:10px;
  font-size:.79rem; line-height:1.5; background: var(--vf-limits-bg); border:1px solid var(--vf-limits-border);
  color: var(--vf-limits-text);
}
.vf-limits svg { flex:none; margin-top:2px; opacity:.8; }
details.vf-limits { display:block; }
details.vf-limits summary { display:flex; align-items:flex-start; gap:9px; cursor:pointer; list-style:none; }
details.vf-limits summary::-webkit-details-marker { display:none; }
details.vf-limits summary u { text-underline-offset:2px; white-space:nowrap; }
details.vf-limits[open] summary u { display:none; }
details.vf-limits > div { margin:8px 0 0 24px; }

/* bảng dinh dưỡng gộp theo món */
.vf-count { font-size:.78rem; font-weight:700; padding:1px 7px; border-radius:99px; margin-left:4px;
  background: var(--primary-50); color: var(--primary-700); border:1px solid var(--primary-200); }
.vf-idx-row { display:flex; flex-wrap:wrap; gap:3px; margin-top:5px; }
.vf-idx-row .vf-idx { min-width:22px; height:18px; font-size:.68rem; margin:0; }

/* ảnh mẫu Tab 1: lưới ảnh nhỏ có chú thích */
.vf-ex-gallery .grid-wrap { padding:0 !important; }
.vf-ex-gallery .grid-wrap.fixed-height { height:auto !important; min-height:0 !important; max-height:none !important; overflow:visible !important; }
.vf-ex-gallery .thumbnail-item { border-radius:10px !important; }
.vf-ex-gallery .caption-label { font-size:.72rem !important; white-space:normal !important; line-height:1.25; }

/* cột trái dính khi cuộn: chỉ khi đủ rộng để 2 cột đứng cạnh nhau (xếp chồng mà dính thì che cột phải) */
@media (min-width: 1280px) and (min-height: 760px) {
  .vf-sticky { position: sticky; top: 10px; align-self: flex-start; }
}

/* Gemini / Query / OV cards */
.vf-quote {
  padding:10px 14px; border-radius:10px; border-left:3px solid var(--primary-500);
  background: var(--vf-surface-soft); margin-bottom:10px; font-size:.9rem; line-height:1.55;
}
.vf-cap-preview, .vf-query-card, .vf-info-card {
  margin-top:10px; padding:11px 14px; border-radius:11px;
  background: var(--vf-surface-soft); border:1px solid var(--border-color-primary);
}
.vf-query-card { margin-top:0; margin-bottom:12px; }
.vf-cap-preview span, .vf-query-label { display:block; font-size:.74rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; color: var(--body-text-color-subdued); margin-bottom:5px; }
.vf-cap-preview p, .vf-query-text { margin:0; font-size:.91rem; line-height:1.75; }
.vf-span {
  display:inline-flex; align-items:baseline; gap:5px; padding:1px 7px; border-radius:7px;
  background: color-mix(in srgb, var(--span-col) 15%, transparent);
  border: 1px solid color-mix(in srgb, var(--span-col) 45%, transparent);
  color: inherit; font-weight:600;
}
.vf-span small { font-size:.69rem; font-weight:700; color: var(--span-col); opacity:.95; }
.vf-match-ok { color: var(--secondary-600); font-weight:700; }
.vf-match-part { color: #b9770e; font-weight:700; }

.vf-ov-summary {
  padding: 11px 14px; border-radius:12px; background: var(--secondary-50);
  border:1px solid var(--secondary-200); color: var(--secondary-800); font-size:.86rem;
}
.vf-ov-same { background: var(--vf-surface-soft); border-color: var(--border-color-primary); color: var(--body-text-color); }
.vf-diff-chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:7px; }
.vf-diff-chip { padding:4px 10px; border-radius:8px; background: var(--block-background-fill); border:1px solid var(--border-color-primary); font-size:.83rem; }

/* Tab 4 charts & results */
.vf-section { margin-bottom: 24px; }
.vf-section h2 { font-size:1.12rem !important; margin: 0 0 6px !important; }
.vf-findings { display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-top:12px; }
.vf-finding { padding:15px 16px; border-radius:14px; background: var(--block-background-fill); border:1px solid var(--border-color-primary); }
.vf-finding span { display:flex; justify-content:space-between; align-items:center; gap:6px; font-size:.75rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; color: var(--secondary-600); }
.vf-fbadge { font-style:normal; font-size:.66rem; padding:2px 6px; border-radius:99px; background: var(--primary-50); color: var(--primary-700); text-transform:none; letter-spacing:0; }
.vf-finding b { display:block; font-size:1.3rem; font-weight:800; margin: 6px 0; color: var(--primary-600); font-variant-numeric: tabular-nums; }
.vf-finding p { margin:0; font-size:.84rem; line-height:1.55; color: var(--body-text-color-subdued); }

.vf-charts-grid { display:grid; grid-template-columns: 1fr 1fr; gap:14px; margin-bottom:24px; }
.vf-chart-card { padding:16px 18px; border-radius:14px; background: var(--block-background-fill); border:1px solid var(--border-color-primary); }
.vf-chart-card h3 { margin:0 0 10px !important; font-size:.96rem !important; font-weight:700; }
.vf-chart-svg { width:100%; height:auto; display:block; }
.vf-list { margin: 0 0 12px 18px; line-height:1.65; font-size:.9rem; }

/* Tab 5 Dish Detail Card */
.vf-dish-card {
  padding:18px; border-radius:14px; background: var(--block-background-fill);
  border:1px solid var(--border-color-primary); border-top: 4px solid var(--dish-col);
}
.vf-dish-head { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; padding-bottom:12px; border-bottom:1px solid var(--border-color-primary); }
.vf-dish-badges { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:6px; }
.vf-dish-head h3 { margin:0 !important; font-size:1.28rem !important; font-weight:800; }
.vf-dish-en { font-size:.82rem; color: var(--body-text-color-subdued); margin-top:3px; }
.vf-dish-kcal { text-align:right; flex:none; padding:8px 12px; border-radius:11px; background: var(--primary-50); border:1px solid var(--primary-100); }
.vf-dish-kcal b { display:block; font-size:1.4rem; font-weight:800; color: var(--primary-600); line-height:1.1; font-variant-numeric: tabular-nums; }
.vf-dish-kcal span { font-size:.7rem; color: var(--body-text-color-subdued); }
.vf-dish-sec { margin-top:13px; }
.vf-dish-lbl { font-size:.74rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; color: var(--body-text-color-subdued); margin-bottom:6px; }
.vf-dish-def { margin:0; font-size:.89rem; line-height:1.55; }
.vf-attr-list { margin:6px 0 0 18px; padding:0; font-size:.83rem; color: var(--body-text-color-subdued); line-height:1.55; }
.vf-alias-wrap { display:flex; flex-wrap:wrap; gap:6px; }
.vf-alias-chip { font-size:.8rem; padding:3px 9px; border-radius:8px; background: var(--vf-surface-soft); border:1px solid var(--border-color-primary); }
.vf-allergy-pill { font-size:.78rem; font-weight:600; padding:3px 9px; border-radius:8px; background: var(--vf-alert-bg); border:1px solid var(--vf-alert-border); color: var(--vf-alert-text); }
.vf-dish-macros { display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; }
.vf-dish-macros > div { padding:8px 10px; border-radius:10px; background: var(--vf-surface-soft); border:1px solid var(--border-color-primary); }
.vf-dish-macros span { display:block; font-size:.73rem; color: var(--body-text-color-subdued); }
.vf-dish-macros b { font-size:1.05rem; font-weight:700; font-variant-numeric: tabular-nums; }

#vf-run button, .vf-run { min-height: 46px; }
.vf-out-img img { object-fit: contain; }
.vf-dict, .vf-dict * { font-family: var(--font) !important; }
.vf-dict td, .vf-dict th { font-size: .85rem !important; }

@media (max-width: 960px) {
  .vf-row { flex-direction: column !important; }
  .vf-row > div { min-width: 0 !important; width: 100% !important; }
  .vf-hero { padding: 18px; border-radius: 14px 14px 0 0; }
  .gradio-container { max-width: 100vw !important; overflow-x: hidden; padding-left: 10px !important; padding-right: 10px !important; }
  .tabs, .tab-wrapper { min-width: 0 !important; width: 100% !important; max-width: 100%; }
  .tab-wrapper { overflow: hidden; }
  .tab-container { width: 100% !important; min-width: 0 !important; }
  [role="tablist"] { overflow-x: auto !important; flex-wrap: nowrap !important; scrollbar-width: none; max-width: 100%; }
  button[role="tab"] { flex: none; padding: 8px 12px !important; font-size: .88rem !important; }
  .vf-stats > div { flex: 1 1 105px; min-width: 0; }
  .vf-findings { grid-template-columns: 1fr 1fr; }
  .vf-charts-grid { grid-template-columns: 1fr; }
  .vf-nutri-top { grid-template-columns: 1fr; }
  .vf-kpis { grid-template-columns: 1fr 1fr; }
  .vf-ov-pair { flex-direction: column !important; }
}
@media (max-width: 560px) {
  .vf-findings { grid-template-columns: 1fr; }
  .vf-examples-grid .gallery { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  .vf-ov-examples .gallery { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
}
"""

SRC = ['upload', 'webcam', 'clipboard']
# CSS tùy biến bị Gradio gắn tiền tố .contain nên không chạm được khung ngoài: overflow:hidden của nó chặn
# position:sticky (cột trái Tab 1) -> đổi sang clip (vẫn cắt tràn ngang) qua <head>.
STICKY_HEAD = ('<style>@media (min-width: 1280px) and (min-height: 760px) '
               '{ .gradio-container { overflow: clip !important; } }</style>')

NAV = ['Nhận diện & dinh dưỡng', 'Tìm món theo câu', 'Món mới (giám sát yếu)', 'Từ điển món']

SIDE_BRAND = f"""<div class='vf-side-brand'><div class='vf-side-logo'>{LOGO_SVG}</div>
<div><b>ViFood-54</b><span>Nhận diện món ăn Việt</span></div></div>"""

# Sidebar nằm ngoài .contain nên CSS tùy biến (bị Gradio gắn tiền tố .contain) không chạm tới -> đặt trong <head>.
FOOTER = ("<div class='vf-foot'><div><b>Đồ án tốt nghiệp</b> · Nghiên cứu mô hình thị giác–ngôn ngữ cho bài toán "
          "nhận diện và định vị món ăn Việt Nam trong ngữ cảnh từ vựng mở</div>"
          "<div><span>Trịnh Đắc Trường – Trần Văn Tuân</span><span>GVHD: TS. Đào Thị Thúy Quỳnh</span></div></div>")

# Nút "Paste from clipboard" của gr.Image cần navigator.clipboard, chỉ có trên HTTPS / localhost; demo chạy http qua
# LAN nên nút không chạy. Sự kiện paste (Ctrl+V) vẫn có ảnh trên http -> đưa ảnh vào ô ảnh của tab đang mở.
PASTE_HEAD = """<script>
(() => {
  const panel = () => [...document.querySelectorAll('[role=tabpanel]')].find(p => p.offsetParent);
  const imgBlock = () => { const p = panel(); if (!p) return null;
    const inp = p.querySelector('input[type=file][accept*="image"]');
    if (inp) return inp.closest('.block') || inp.parentElement;
    return [...p.querySelectorAll('.block')].find(b => b.querySelector('button[aria-label*="Remove"], button[aria-label*="Clear"]')
      && b.querySelector('input[type=file], img')) || null; };
  const note = (msg) => { let n = document.getElementById('vf-paste-note');
    if (!n) { n = document.createElement('div'); n.id = 'vf-paste-note';
      n.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:9999;padding:10px 16px;'
        + 'border-radius:10px;background:#a33e24;color:#fff;font-size:14px;box-shadow:0 6px 18px rgba(0,0,0,.3)';
      document.body.appendChild(n); }
    n.textContent = msg; n.style.display = 'block'; clearTimeout(n._t); n._t = setTimeout(() => n.style.display = 'none', 3500); };
  const put = async (file) => {
    let p = panel(), inp = p && p.querySelector('input[type=file][accept*="image"]');
    if (!inp && p) {  /* ô đang có ảnh: xóa ảnh cũ để hiện lại ô tải lên */
      const rm = p.querySelector('button[aria-label*="Remove"], button[aria-label*="Clear"]');
      if (rm) { rm.click(); for (let i = 0; i < 20 && !inp; i++) { await new Promise(r => setTimeout(r, 100));
        inp = p.querySelector('input[type=file][accept*="image"]'); } } }
    if (!inp) { note('Tab này không có ô ảnh để dán.'); return; }
    const dt = new DataTransfer();
    dt.items.add(new File([file], file.name || 'clipboard.png', { type: file.type || 'image/png' }));
    inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
  };
  document.addEventListener('paste', (e) => {
    const it = [...((e.clipboardData && e.clipboardData.items) || [])].find(i => i.type && i.type.startsWith('image/'));
    if (!it) return;  /* dán chữ vào ô câu mô tả: để mặc định */
    const f = it.getAsFile(); if (!f) return;
    e.preventDefault(); put(f);
  });
  /* không có clipboard API: nút dán của Gradio không chạy -> chặn và hướng dẫn Ctrl+V */
  document.addEventListener('click', (e) => {
    const b = e.target.closest('button[aria-label*="clipboard" i], button[title*="clipboard" i]');
    if (!b || (navigator.clipboard && navigator.clipboard.read)) return;
    e.preventDefault(); e.stopPropagation();
    note('Trình duyệt chặn đọc clipboard trên trang http: chép ảnh rồi nhấn Ctrl+V để dán.');
  }, true);
})();
</script>"""

SIDE_HEAD = """<style>
footer { display: none !important; }  /* thay footer mặc định của Gradio bằng FOOTER */
.vf-foot { margin: 28px 0 8px; padding-top: 14px; border-top: 1px solid var(--border-color-primary);
  font-size: .8rem; line-height: 1.55; opacity: .72; text-align: center; }
.vf-foot > div + div { display: flex; flex-wrap: wrap; justify-content: center; gap: 4px 28px; margin-top: 3px; }
.vf-main-tabs > .tab-wrapper { display: none !important; }
.vf-side-brand { display: flex; align-items: center; gap: 11px; margin: 2px 0 18px; }
.vf-side-logo { flex: none; width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center;
  background: radial-gradient(120% 140% at 0% 0%, #cf5b38 0%, #a33e24 60%, #662617 100%); }
.vf-side-logo svg { width: 26px; height: 26px; }
.vf-side-brand b { display: block; font-size: 1.22rem; font-weight: 800; line-height: 1.15; }
.vf-side-brand span { display: block; font-size: .76rem; opacity: .7; margin-top: 2px; }
button.vf-nav { justify-content: flex-start !important; text-align: left !important; width: 100% !important;
  min-height: 42px; margin-bottom: 4px; font-weight: 600 !important; }
button.vf-nav.secondary { background: transparent !important; border-color: transparent !important; box-shadow: none !important; }
button.vf-nav.secondary:hover { background: var(--background-fill-secondary) !important; }
/* sidebar mở trên màn rộng: nội dung bám sát sidebar, giãn hết phần còn lại thay vì căn giữa khung 1280px */
/* Gradio căn giữa main.app với max-width theo mốc màn hình (768/1024/1280/1536px) -> trống bên trái.
   Bỏ giới hạn đó; nội dung bám mép trái: đóng sidebar chừa chỗ nút mở, mở sidebar chừa đúng 250px. */
@media (min-width: 769px) {
  body:has(.vf-side) .gradio-container { max-width: none !important; width: auto !important;
    margin-left: 52px !important; margin-right: 12px !important; }
  body:has(.vf-side) main.app { max-width: 1600px !important; margin-left: 0 !important; margin-right: auto !important; }
  /* Gradio tự đệm .sidebar-parent khi sidebar mở (cộng dồn với lề ở trên) -> bỏ */
  body:has(.vf-side) .sidebar-parent { padding-left: 0 !important; padding-right: 0 !important; }
}
@media (min-width: 769px) {
  body:has(.vf-side.open) .gradio-container { margin-left: 258px !important; }
}
</style>
<script>
/* màn hình hẹp: sidebar của Gradio mở là che kín trang -> đóng lúc tải và sau khi chọn mục */
(() => {
  const narrow = () => window.innerWidth < 768;
  const close = () => { const b = document.querySelector('.vf-side.open .toggle-button')
    || (document.querySelector('.vf-side.open') && document.querySelector('.toggle-button')); if (b) b.click(); return !!b; };
  /* Gradio chèn head sau sự kiện load -> chạy ngay, đợi sidebar xuất hiện rồi đóng */
  if (narrow()) { let n = 0; const iv = setInterval(() => { if (close() || ++n > 50) clearInterval(iv); }, 200); }
  document.addEventListener('click', e => { if (narrow() && e.target.closest('button.vf-nav')) setTimeout(close, 60); });
})();
</script>"""


def options(models, default, thr, thr_label='Ngưỡng tin cậy'):
    """Mục gập: chọn mô hình và ngưỡng."""
    with gr.Accordion('Tùy chọn mô hình & ngưỡng', open=False):
        m = gr.Dropdown(list(models), value=default, label='Mô hình', container=True)
        t = gr.Slider(0.1, 0.8, value=thr, step=0.05, label=thr_label)
    return m, t


# ───────────────────────────── giao diện ─────────────────────────────

_PICKS = {}  # (phiên, tab) -> (thời điểm, ảnh mẫu vừa chọn); None khi người dùng tự tải / xóa ảnh


def _sid(request):
    return getattr(request, 'session_hash', None)


def _remember(request, tab, value):
    _PICKS[(_sid(request), tab)] = (time.time(), value)


def _empty(image):
    return image is None or getattr(image, 'size', 0) == 0


def _recall(request, tab, state):
    """Bấm chạy ngay sau khi chọn ảnh mẫu: ô ảnh có thể chưa kịp nhận ảnh -> lấy ảnh mẫu vừa chọn (State, hoặc bảng
    _PICKS ghi ngay đầu thao tác chọn; chờ tối đa 3 s nếu thao tác chọn đang chạy) thay vì báo lỗi chưa có ảnh."""
    if state:
        return state
    for _ in range(30):
        v = _PICKS.get((_sid(request), tab))
        if v is not None:
            return v[1] if time.time() - v[0] < 120 else None
        time.sleep(0.1)
    return None


def _load(path):
    return np.array(Image.open(path).convert('RGB')) if path and os.path.exists(path) else None


def _detect_pick(image, pick, thr, model_name, offline, request: gr.Request):
    if _empty(image):
        image = _load(_recall(request, 't1', pick))
    return run_detect(image, thr, model_name, offline)


def _ov_pick(image, pick, thr, model_name, request: gr.Request):
    if _empty(image):
        image = _load(_recall(request, 't3', pick))
    return run_ov(image, thr, model_name)


def _ground_with_pick(image, pick, sentence, thr, model_name, request: gr.Request):
    """Tab 2: ô ảnh chưa kịp nhận ảnh mẫu thì ô câu cũng chưa kịp nhận câu mẫu -> dùng cả hai."""
    if _empty(image):
        v = _recall(request, 't2', pick)
        if v:
            image, sentence = _load(v[0]), v[1]
    return run_ground(image, sentence, thr, model_name)


def _forget(tab):
    def f(request: gr.Request):
        _PICKS[(_sid(request), tab)] = (time.time(), None)
    return f


def _gallery_path(evt, fallback):
    """Ảnh mẫu được chọn: dùng bản Gradio đã chép sẵn vào thư mục tạm trên ổ local (đọc ảnh gốc trên ổ mạng mất vài
    giây); không có thì dùng đường dẫn gốc."""
    v = evt.value if isinstance(evt.value, dict) else {}
    img = v.get('image') if isinstance(v.get('image'), dict) else {}
    path = img.get('path')
    return path if path and os.path.exists(path) else fallback


_INIT_ROWS, _INIT_NAMES = filter_dictionary('all', '')
_EXAMPLE_LABELS = [', '.join(cls) for _, cls, _ in EXAMPLES]
# Ảnh + câu mẫu Tab 2: 8 ảnh tập test (khác món với ảnh mẫu Tab 1). 6 câu tiếng Anh là caption gốc của ảnh trong
# grounding_data/vifood54/annotations_en/claude_grounding_test_withL2.jsonl; 2 câu tiếng Việt viết theo đúng ảnh.
_GROUND_SET = [
    ('vifood_2999_extracted/pho_multi_dish_00353.jpg', 'phở, rau sống, thịt bò',
     'A large bowl of pho noodle soup is in the center, thin pinkish-brown meat slices. In the bottom right corner there '
     'is a basket of fresh herbs and greens, mixed with white bean sprouts. Three servings of sliced beef are in the '
     'center and at the bottom, thinly sliced.'),
    ('vifood_2999_extracted/com_tam_detail_00036.jpg', 'cơm tấm, heo quay, giò lụa',
     'A large plate of broken rice is in the center, with cucumber and tomato, dark-brown grilled pork chop. In the '
     'center there is a plate of roast pork, glossy with oil, cut into thick slices. In the top right corner is a plate '
     'of vietnamese pork ham, cut into slices or rounds.'),
    ('vifood_2999_extracted/banh_mi_multi_dish_00073.jpg', 'bánh mì, giò lụa, rau sống',
     'Across the table there are several servings of vietnamese pork ham, light pink pork roll, cut into slices or '
     'rounds. In the top left corner and on the left there are three pieces of baguette sandwich, green leaves and meat '
     'slices showing inside, long loaf with a golden-brown crust. At the top there is a plate of fresh herbs and greens, '
     'dark and light green leaves, many kinds of leaves.'),
    ('vifood_2999_extracted/banh_cuon_detail_00048.jpg', 'bánh cuốn, bún thịt nướng',
     'Across the table there are three servings of steamed rice rolls, lined up in a row on the plate, glossy white '
     'surface. Two bowls of grilled pork noodle bowl are in the top left corner and in the bottom right corner, '
     'sprinkled with roasted peanuts.'),
    ('vifood_2999_extracted/bun_rieu_detail_00086.jpg', 'bún riêu, quẩy, rau sống',
     'Three bowls of crab noodle soup are scattered across the table, golden fried tofu pieces. On the left there is a '
     'basket of fresh herbs and greens, many kinds of leaves, mixed with white bean sprouts. In the center there is a '
     'plate of fried dough sticks, long and puffy, two strips joined together.'),
    ('vifood_2999_extracted/goi_detail_00020.jpg', 'gà quay, gỏi, đồ chấm',
     'A large plate of roasted chicken is at the bottom, whole legs or large pieces. Two servings of shredded salad are '
     'in the top left corner and in the top right corner, colorful shredded vegetables. In the bottom left corner there '
     'is a small bowl of dipping sauce, red chili slices floating on top, reddish-brown or yellow liquid.'),
    ('vifood_2999_extracted/com_chien_multi_dish_00015.jpg', 'VI · cơm chiên, cua',
     'Ở chính giữa có một đĩa cơm chiên rắc hành lá, phía trên là một con cua vỏ đỏ cam, càng dài xòe ra.'),
    ('vifood_2999_extracted/xoi_xeo_multi_dish_00038.jpg', 'VI · xôi, giò lụa',
     'Hai phần xôi ở góc trên bên phải và phía dưới, rắc hành phi vàng; một đĩa giò lụa bọc lá chuối ở góc dưới bên phải.'),
]
_GROUND_EXAMPLES = [[os.path.join(core.ROOT, f), cap] for f, _, cap in _GROUND_SET]
_GROUND_LABELS = [lbl for _, lbl, _ in _GROUND_SET]

with gr.Blocks(head=STICKY_HEAD + SIDE_HEAD + PASTE_HEAD, title='ViFood-54 · Nhận diện món Việt', theme=THEME, css=CSS) as demo:
    with gr.Sidebar(open=True, width=250, elem_classes='vf-side'):
        gr.HTML(SIDE_BRAND)
        nav = [gr.Button(lbl, variant='primary' if k == 0 else 'secondary', elem_classes='vf-nav')
               for k, lbl in enumerate(NAV)]
    with gr.Tabs(selected='t1', elem_classes='vf-main-tabs') as main_tabs:
        # ── Tab 1 ──
        with gr.TabItem('Nhận diện & dinh dưỡng', id='t1'):
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=4, min_width=320, elem_classes='vf-sticky'):
                    gr.HTML(HOW_DETECT)
                    d_img = gr.Image(type='numpy', label='Ảnh bữa ăn', sources=SRC, height=280)
                    d_btn = gr.Button('Nhận diện & tính dinh dưỡng', variant='primary', size='lg', elem_classes='vf-run')
                    with gr.Accordion('Tùy chọn mô hình & ngưỡng', open=False):
                        d_model = gr.Dropdown(list(core.MODELS), value=DEFAULT_MODEL, label='Mô hình', container=True)
                        d_thr = gr.Slider(0.1, 0.8, value=0.3, step=0.05, label='Ngưỡng tin cậy')
                        d_offline = gr.Checkbox(
                            label='Chỉ dùng detector 54 lớp (nhanh ~0,25 s, không gửi ảnh tới Gemini)',
                            value=False,
                        )
                    d_examples = gr.Gallery(
                        [(p, lbl) for p, lbl in zip([e[0] for e in EXAMPLES], _EXAMPLE_LABELS)],
                        label='Ảnh mẫu · bấm để chọn', columns=3, height='auto', object_fit='cover',
                        allow_preview=False, show_download_button=False, show_share_button=False,
                        show_fullscreen_button=False, elem_classes='vf-ex-gallery',
                    )
                with gr.Column(scale=6, min_width=440):
                    d_info = gr.HTML(status((short_model(DEFAULT_MODEL), 'neutral'), ('Sẵn sàng nhận diện', 'herb')))
                    d_out = gr.Image(type='numpy', label='Kết quả khoanh vùng', interactive=False, height=410,
                                     elem_classes='vf-out-img')
                    d_html = gr.HTML(NUTRI_EMPTY)
                    with gr.Accordion('Gemini thấy gì · sửa caption rồi khoanh lại', open=False):
                        d_vlm = gr.HTML(empty('Kết quả phân tích món và caption của Gemini sẽ hiện ở đây sau khi nhận diện.'))
                        d_cap = gr.Textbox(
                            label='Caption đưa vào detector (có thể tự sửa bằng tiếng Anh hoặc tiếng Việt)',
                            lines=3,
                            placeholder='Caption tiếng Anh Gemini viết sẽ hiện ở đây; bạn có thể xóa món sai hoặc thêm món còn sót rồi bấm Khoanh lại.',
                        )
                        with gr.Row():
                            d_rebtn = gr.Button('Khoanh lại theo caption này', variant='secondary', scale=2)
                            d_restore = gr.Button('Khôi phục caption gốc', variant='secondary', scale=1)
                    d_state = gr.State(None)
                    d_pick = gr.State(None)
            outs = [d_out, d_html, d_info, d_vlm, d_cap, d_state]
            d_img.change(clear_detect_state, None, [d_state, d_cap], queue=False)

            def _pick_example(evt: gr.SelectData, request: gr.Request):
                path = _gallery_path(evt, EXAMPLES[evt.index][0])
                _remember(request, 't1', path)
                return path, path

            d_examples.select(_pick_example, None, [d_img, d_pick], queue=False)
            d_img.upload(lambda: None, None, d_pick, queue=False)
            d_img.upload(_forget('t1'), None, None, queue=False)
            d_img.clear(lambda: None, None, d_pick, queue=False)
            d_img.clear(_forget('t1'), None, None, queue=False)
            d_btn.click(_detect_pick, [d_img, d_pick, d_thr, d_model, d_offline], outs)
            d_rebtn.click(run_recaption, [d_img, d_cap, d_thr, d_model, d_state], outs)
            d_restore.click(restore_caption, [d_state, d_model, d_cap], d_cap)

        # ── Tab 2 ──
        with gr.TabItem('Tìm món theo câu', id='t2'):
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=4, min_width=320, elem_classes='vf-sticky'):
                    gr.HTML(HOW_GROUND)
                    g_img = gr.Image(type='numpy', label='Ảnh bữa ăn', sources=SRC, height=280)
                    g_text = gr.Textbox(
                        label='Câu mô tả (tiếng Việt hoặc tiếng Anh)',
                        lines=3,
                        value='Ở chính giữa có một tô phở, bên phải là chén nước chấm có lát ớt đỏ.',
                    )
                    g_btn = gr.Button('Tìm theo câu', variant='primary', size='lg', elem_classes='vf-run')
                    g_model, g_thr = options(core.MODELS, DEFAULT_MODEL, 0.35, 'Ngưỡng cho box thêm')
                    g_examples = gr.Gallery(
                        [(p, lbl) for (p, _), lbl in zip(_GROUND_EXAMPLES, _GROUND_LABELS)],
                        label='Ảnh + câu mẫu · bấm để chọn', columns=4, height='auto', object_fit='cover',
                        allow_preview=False, show_download_button=False, show_share_button=False,
                        show_fullscreen_button=False, elem_classes='vf-ex-gallery',
                    )
                with gr.Column(scale=6, min_width=440):
                    g_info = gr.HTML(status((short_model(DEFAULT_MODEL), 'neutral'), ('Sẵn sàng tìm theo câu', 'herb')))
                    g_out = gr.Image(type='numpy', label='Kết quả định vị', interactive=False, height=410,
                                     elem_classes='vf-out-img')
                    g_table = gr.HTML(empty('Mỗi tên món trong câu sẽ được tô màu khớp với box và bảng đối chiếu hiện ở đây.'))

            def _pick_ground(evt: gr.SelectData, request: gr.Request):
                path = _gallery_path(evt, _GROUND_EXAMPLES[evt.index][0])
                _remember(request, 't2', (path, _GROUND_EXAMPLES[evt.index][1]))
                return path, _GROUND_EXAMPLES[evt.index][1], (path, _GROUND_EXAMPLES[evt.index][1])

            g_pick = gr.State(None)
            g_examples.select(_pick_ground, None, [g_img, g_text, g_pick], queue=False)
            g_img.upload(lambda: None, None, g_pick, queue=False)
            g_img.upload(_forget('t2'), None, None, queue=False)
            g_img.clear(lambda: None, None, g_pick, queue=False)
            g_img.clear(_forget('t2'), None, None, queue=False)
            g_btn.click(_ground_with_pick, [g_img, g_pick, g_text, g_thr, g_model], [g_out, g_info, g_table])

        # ── Tab 3 ──
        with gr.TabItem('Món mới (giám sát yếu)', id='t3'):
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=4, min_width=320, elem_classes='vf-sticky'):
                    gr.HTML(OV_LEAD)
                    o_img = gr.Image(type='numpy', label='Ảnh có món mới', sources=SRC, height=280)
                    o_btn = gr.Button('Nhận diện & so sánh SigLIP', variant='primary', size='lg', elem_classes='vf-run')
                    o_model, o_thr = options(core.OV_MODELS, DEFAULT_OV, 0.3)
                    o_examples = gr.Gallery(
                        [(p, lbl) for p, lbl in OV_EXAMPLES],
                        label='Ảnh test đầu tiên của mỗi món mới · bấm để chọn', columns=4, height='auto',
                        object_fit='cover', allow_preview=False, show_download_button=False, show_share_button=False,
                        show_fullscreen_button=False, elem_classes='vf-ex-gallery',
                    )
                with gr.Column(scale=7, min_width=480):
                    o_info = gr.HTML(status((short_model(DEFAULT_OV or '—'), 'neutral'), ('So sánh Detector vs + SigLIP', 'herb')))
                    with gr.Row(elem_classes='vf-ov-pair'):
                        o_det = gr.Image(type='numpy', label='Detector tự gọi tên', interactive=False, height=340, elem_classes='vf-out-img')
                        o_sig = gr.Image(type='numpy', label='+ SigLIP gọi lại tên', interactive=False,
                                         height=340, elem_classes='vf-out-img')
                    o_summary = gr.HTML()
                    with gr.Accordion('Chi tiết từng box (Detector vs SigLIP)', open=True):
                        o_table = gr.HTML(empty('Chưa có kết quả. Chọn một ảnh món mới bên trái rồi bấm <b>Nhận diện & so sánh SigLIP</b>.'))
                    with gr.Accordion('Về thí nghiệm món mới', open=False):
                        gr.HTML(OV_ABOUT)

            def _pick_ov(evt: gr.SelectData, request: gr.Request):
                path = _gallery_path(evt, OV_EXAMPLES[evt.index][0])
                _remember(request, 't3', path)
                return path, path

            o_pick = gr.State(None)
            o_examples.select(_pick_ov, None, [o_img, o_pick], queue=False)
            o_img.upload(lambda: None, None, o_pick, queue=False)
            o_img.upload(_forget('t3'), None, None, queue=False)
            o_img.clear(lambda: None, None, o_pick, queue=False)
            o_img.clear(_forget('t3'), None, None, queue=False)
            o_btn.click(_ov_pick, [o_img, o_pick, o_thr, o_model], [o_det, o_sig, o_info, o_summary, o_table])

        # ── Tab 4 ──
        with gr.TabItem('Từ điển món', id='t4'):
            gr.HTML("<p class='vf-help'>Lọc, tìm theo tên gọi khác, bấm một dòng để xem chi tiết món.</p>")
            with gr.Row(elem_classes='vf-row'):
                dict_group = gr.Dropdown(_GROUP_LABELS, value='all', label='Nhóm món', scale=3)
                dict_search = gr.Textbox(
                    label='Tìm kiếm',
                    placeholder='Gõ tên món, tên gọi khác (nước chấm, giò lụa...), tên Anh hoặc nguyên liệu...',
                    scale=5,
                )
            with gr.Row(equal_height=False, elem_classes='vf-row'):
                with gr.Column(scale=6, min_width=440):
                    dict_df = gr.Dataframe(
                        _INIT_ROWS,
                        headers=['Món', 'Tiếng Anh', 'Nhóm', 'Khẩu phần', 'kcal', 'Đạm', 'Carb', 'Béo'],
                        elem_classes='vf-dict',
                        interactive=False,
                        wrap=True,
                        max_height=620,
                        column_widths=['16%', '18%', '16%', '18%', '8%', '8%', '8%', '8%'],
                    )
                with gr.Column(scale=4, min_width=320, elem_classes='vf-sticky'):
                    dict_detail = gr.HTML(dish_detail_html('phở'))
            dict_names = gr.State(_INIT_NAMES)
            dict_group.change(on_dict_filter, [dict_group, dict_search], [dict_df, dict_names, dict_detail])
            dict_search.input(on_dict_filter, [dict_group, dict_search], [dict_df, dict_names, dict_detail])
            dict_df.select(on_dict_select, [dict_names], dict_detail)

    gr.HTML(FOOTER)

    def _go(k):
        return [gr.Tabs(selected=f't{k + 1}')] + [
            gr.Button(variant='primary' if j == k else 'secondary') for j in range(len(NAV))]

    for _k, _b in enumerate(nav):
        _b.click(functools.partial(_go, _k), None, [main_tabs, *nav], show_progress='hidden')

if __name__ == '__main__':
    core.load_model(DEFAULT_MODEL)  # nạp sẵn model mặc định
    # TODO(security): giữ mặc định HOST=0.0.0.0 cho demo bảo vệ trên mạng LAN (dùng HOST=127.0.0.1 khi kiểm thử cục bộ)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get('HOST', '0.0.0.0'),
        server_port=int(os.environ.get('PORT', 7862)),
        share=os.environ.get('GRADIO_SHARE') == '1',  # Colab: GRADIO_SHARE=1 -> link *.gradio.live
        allowed_paths=[
            os.path.join(core.ROOT, 'grounding_data/vifood54/images'),
            os.path.join(core.ROOT, 'vifood_2999_extracted'),
        ],
    )
