#!/usr/bin/env python3
"""
app_vifood54.py
===============
Demo ViFood-54 (Pha 6): Grounding DINO Swin-T fine-tune trên 54 món Việt.

  Tab 1  Nhận diện 54 món + dinh dưỡng: Gemini liệt kê món và viết caption hình thái, detector khoanh box
         cho từng tên món trong caption (caption sửa được, khoanh lại không gọi Gemini)
  Tab 2  Tìm món theo câu tiếng Việt ("tô phở ở bên trái và chén nước chấm có ớt")
  Tab 3  Món mới không có box người vẽ: OV-S1P-EN-lr (giám sát yếu, nhãn mức ảnh) / OV-S1-EN-lr (từ vựng mở chuẩn),
         trái = detector, phải = + SigLIP gọi lại tên
  Tab 4  Kết quả thực nghiệm
  Tab 5  Từ điển 54 món & dinh dưỡng

    cd llmdet_vietnamese_food && python app_vifood54.py      # http://localhost:7862
"""
import json
import os
import sys
import time

import gradio as gr
import numpy as np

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


# ───────────────────────────── HTML kết quả ─────────────────────────────

# Mục 9 (góp ý GVHD): giới hạn của phần dinh dưỡng và dị ứng, hiện ở mọi kết quả dinh dưỡng và đầu trang
LIMITS_TEXT = ('Dinh dưỡng chỉ mang tính minh họa: kcal và đa lượng lấy từ khẩu phần điển hình của món, khẩu phần '
               'suy từ diện tích box (không cân, không biết công thức thật, dầu mỡ, nước dùng). Cảnh báo dị ứng dựa trên '
               'thành phần thường gặp, có thể thiếu hoặc thừa. Không dùng cho chẩn đoán, chế độ ăn điều trị hay người '
               'có dị ứng nặng: hãy hỏi người bán / xem thành phần thực tế và tham khảo chuyên gia dinh dưỡng.')
LIMITS_HTML = (f"<div style='background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;padding:8px 12px;"
               f"margin-top:8px;font-size:0.8rem;color:#334155'><b>Giới hạn:</b> {LIMITS_TEXT}</div>")

def nutrition_html(portions):
    if not portions:
        return "<div style='padding:16px;color:#64748b'>Không có món nào vượt ngưỡng tin cậy. Thử giảm ngưỡng.</div>"
    s = NUTRITION.summarize(portions)
    rows = ''.join(
        f"<tr><td><b>{p['name']}</b><br><small style='color:#64748b'>{p['name_en']}</small></td>"
        f"<td>{p['portion_label']} <small>(×{p['scale']}, {p['area_pct']}% ảnh)</small></td>"
        f"<td style='text-align:right'><b>{p['kcal']}</b>{' *' if p['estimated'] else ''}</td>"
        f"<td style='text-align:right'>{p['protein_g']}</td><td style='text-align:right'>{p['carbs_g']}</td>"
        f"<td style='text-align:right'>{p['fat_g']}</td><td style='text-align:right'>{p['score']:.2f}</td></tr>"
        for p in portions)
    allergy = ''.join(f"<li><b>{a}</b>: {', '.join(names)}</li>" for a, names in s['allergens'].items())
    allergy = (f"<div style='background:#fef2f2;border-left:4px solid #dc2626;border-radius:6px;padding:8px 12px;"
               f"margin:10px 0;font-size:0.9rem'><b>⚠️ Có thể chứa chất gây dị ứng</b> (theo thành phần điển hình của món, "
               f"chỉ để tham khảo):<ul style='margin:4px 0 0 18px'>{allergy}</ul></div>") if allergy else ''
    note = ("<p style='font-size:0.8rem;color:#64748b'>* giá trị ước tính tham khảo. Khẩu phần suy từ diện tích box "
            "theo nhóm món (tô / đĩa / chén chấm / rau), không phải cân thật.</p>" + LIMITS_HTML)
    return f"""
    <div style="font-family:system-ui,sans-serif">
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:12px">
        <div style="background:#fff7ed;border-radius:10px;padding:12px;text-align:center"><div>Năng lượng</div><div style="font-size:1.6rem;font-weight:800;color:#ea580c">{s['kcal']:.0f}</div><div>kcal</div></div>
        <div style="background:#f0fdf4;border-radius:10px;padding:12px;text-align:center"><div>Đạm</div><div style="font-size:1.6rem;font-weight:800;color:#16a34a">{s['protein_g']}</div><div>g ({s['pct']['protein']}%)</div></div>
        <div style="background:#fefce8;border-radius:10px;padding:12px;text-align:center"><div>Tinh bột</div><div style="font-size:1.6rem;font-weight:800;color:#ca8a04">{s['carbs_g']}</div><div>g ({s['pct']['carbs']}%)</div></div>
        <div style="background:#fef2f2;border-radius:10px;padding:12px;text-align:center"><div>Chất béo</div><div style="font-size:1.6rem;font-weight:800;color:#dc2626">{s['fat_g']}</div><div>g ({s['pct']['fat']}%)</div></div>
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:0.9rem">
        <thead><tr style="background:#f1f5f9;text-align:left"><th>Món</th><th>Khẩu phần</th><th style="text-align:right">kcal</th>
        <th style="text-align:right">Đạm g</th><th style="text-align:right">Carb g</th><th style="text-align:right">Béo g</th><th style="text-align:right">Điểm</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>{allergy}{note}
    </div>"""


# ───────────────────────────── handlers ─────────────────────────────

def gemini_md(vlm, items, caption, warnings):
    if vlm['error']:
        return f"**Gemini:** ⚠️ {vlm['error']} Đã dùng prompt đủ 54 lớp (không có caption)."
    found = {}
    for i in items:
        found[i['name']] = found.get(i['name'], 0) + 1
    when = 'cache' if vlm['cached'] else f"{vlm['ms'] / 1000:.1f} s"
    best = {}
    for i in items:
        best[i['name']] = max(best.get(i['name'], 0), i['score'])
    lines = [f"**Gemini** ({vlm['model']}, {when}): {vlm['description']}", '',
             '| Món Gemini thấy | Vị trí | Gemini đếm | Box detector | Điểm cao nhất |', '|---|---|---|---|---|']
    for d in vlm['dishes']:
        sc = best.get(d['name'])
        lines.append(f"| {d['name']} | {d.get('position') or '—'} | {d['count']} | {found.get(d['name'], 0)} | "
                     f"{f'{sc:.2f}' if sc else 'không tìm thấy'} |")
    if vlm['other']:
        n_open = {}
        for i in items:
            if i.get('open'):
                n_open[i['name']] = n_open.get(i['name'], 0) + 1
        lines.append('\nNgoài 54 lớp (khoanh thử theo tên Gemini đặt, chưa có dinh dưỡng): ' + ', '.join(
            f"{o} ({n_open[o]} box)" if o in n_open else f"{o} (không tìm thấy)" for o in vlm['other']))
    if warnings:
        lines.append('\nCảnh báo caption: ' + '; '.join(warnings))
    return '\n'.join(lines)


def _ground_caption(image, caption, dishes, thr, model_name):
    caption, warnings = vlm_mod.prepare_caption(caption, dishes)
    if not core.parse_sentence(caption):
        return caption, warnings, []
    _, items = core.ground(image, model_name, caption, thr)
    return caption, warnings, vlm_mod.keep_counts(items, dishes)


def _add_open(image, items, vlm, thr, model_name):
    """Thêm box cho món ngoài 54 lớp mà Gemini gọi tên (từ vựng mở, thử nghiệm)."""
    return items + core.detect_open(image, model_name, vlm.get('other_open') or [], items, thr)


def _render(image, items, vlm, caption, warnings, info):
    portions = [dict(NUTRITION.portion(i['name'], i['box'], image.shape), score=i['score'])
                for i in items if not i.get('open')]  # món ngoài 54 lớp chưa có dữ liệu dinh dưỡng
    vis = core.draw(image, items, [f"{i['name']}{' (mới)' if i.get('open') else ''} {i['score']:.2f}" for i in items])
    names = sorted({i['name'] for i in items})
    info += f" · {len(items)} box · {len(names)} món: {', '.join(names) or '—'}"
    return vis, nutrition_html(portions), info, gemini_md(vlm, items, caption, warnings), caption, vlm


def run_detect(image, thr, model_name):
    """Gemini liệt kê món + viết caption hình thái -> detector khoanh box cho từng tên món trong caption
    (như eval_grounding), giữ tối đa số box Gemini đếm. Gemini lỗi -> prompt đủ 54 lớp."""
    if image is None:
        return None, "<div style='color:#ef4444'>Hãy tải ảnh lên.</div>", '', '', '', None
    t0 = time.time()
    vlm = vlm_mod.describe(image)
    t1 = time.time()
    gem = 'Gemini cache' if vlm['cached'] else f"Gemini {(t1 - t0) * 1000:.0f} ms"
    if vlm['error']:
        items = core.detect(image, model_name, thr)
        return _render(image, items, vlm, '', [], f"⏱️ {gem} (lỗi) + detector {(time.time() - t1) * 1000:.0f} ms "
                                                 f"(prompt 54 lớp)")
    caption, warnings, items = _ground_caption(image, vlm['caption'], vlm['dishes'], thr, model_name)
    items = _add_open(image, items, vlm, thr, model_name)
    return _render(image, items, vlm, caption, warnings,
                   f"⏱️ {gem} + detector {(time.time() - t1) * 1000:.0f} ms (theo caption)")


def run_recaption(image, caption, thr, model_name, vlm):
    """Khoanh lại theo caption người dùng sửa, không gọi lại Gemini."""
    if image is None:
        return None, "<div style='color:#ef4444'>Hãy tải ảnh lên.</div>", '', '', caption, vlm
    vlm = vlm or dict(dishes=[], other=[], description='', model='—', ms=0, cached=True, error=None)
    t1 = time.time()
    caption, warnings, items = _ground_caption(image, caption, [] if vlm['error'] else vlm['dishes'], thr, model_name)
    items = _add_open(image, items, vlm, thr, model_name)
    vlm = dict(vlm, error=None)
    return _render(image, items, vlm, caption, warnings, f"⏱️ detector {(time.time() - t1) * 1000:.0f} ms (caption đã sửa)")


def run_ground(image, sentence, thr, model_name):
    if image is None:
        return None, "Hãy tải ảnh lên.", ''
    if not sentence or not sentence.strip():
        return image, "Hãy nhập một câu có tên món.", ''
    t0 = time.time()
    ents, items = core.ground(image, model_name, sentence.strip(), thr)
    ms = (time.time() - t0) * 1000
    if not ents:
        known = ', '.join(core.CLASS_NAMES[:12])
        return image, (f"Không tìm thấy tên món nào trong câu. Câu cần có tên món trong 54 lớp hoặc tên gọi khác "
                       f"(ví dụ: {known}, ...)."), ''
    vis = core.draw(image, items, [f"{i['surface']} {i['score']:.2f}" for i in items])
    lines = ['| Cụm trong câu | Lớp | Box điểm cao nhất | Số box |', '|---|---|---|---|']
    for j, e in enumerate(ents):
        mine = [i for i in items if i['entity'] == j]
        top = f"{mine[0]['score']:.2f}" if mine else 'không tìm thấy'
        lines.append(f"| {e['surface']} | {e['name']} | {top} | {len(mine)} |")
    return vis, '\n'.join(lines), f"⏱️ {ms:.0f} ms · {len(ents)} cụm tên món trong câu"


def run_ov(image, thr, model_name):
    """Món mới (không có box người vẽ): cùng một lần chạy detector, trái = tên detector tự gọi, phải = + SigLIP gọi lại tên."""
    if image is None:
        return None, None, 'Hãy tải ảnh lên.', ''
    if not model_name:
        return None, None, 'Máy này chưa có checkpoint OV (work_dirs/vifood54_ov_s1p_od_en_lr, vifood54_ov_s1_od_en_lr).', ''
    t0 = time.time()
    det, sig = core.detect_ov(image, model_name, thr)
    ms = (time.time() - t0) * 1000
    lab = lambda items: [f"{'★ ' if i['novel'] else ''}{i['name']} {i['score']:.2f}" for i in items]  # noqa: E731
    rows = ['| # | Detector gọi là (điểm) | SigLIP thấy giống nhất (xác suất) | **Kết quả cuối** (điểm) |',
            '|---|---|---|---|']
    for k, i in enumerate(sig, 1):
        star = lambda n: f"★ {n}" if n in NOVEL else n  # noqa: E731
        changed = ' ✏️' if i['name'] != i['det_name'] else ''
        rows.append(f"| {k} | {star(i['det_name'])} ({i['det_score']:.2f}) | {star(i['sig_name'])} ({i['sig_p']:.2f}) | "
                    f"**{star(i['name'])}** ({i['score']:.2f}){changed} |")
    n_nov = sum(i['novel'] for i in sig)
    info = (f"⏱️ {ms:.0f} ms (detector + SigLIP) · detector: {len(det)} box · + SigLIP: {len(sig)} box, "
            f"{n_nov} box món mới (★) · ✏️ = SigLIP đổi tên")
    return core.draw(image, det, lab(det)), core.draw(image, sig, lab(sig)), info, '\n'.join(rows)


NOVEL = core.novel_names()
OV_INTRO = f"""
**8 món mới** ({', '.join(sorted(NOVEL))}) **không có box người vẽ lúc train**; prompt luôn đủ 54 tên tiếng Anh, nên
món mới phải thắng cả 46 món đã học. Hai mức thông tin khác nhau, đọc kết quả theo đúng mức:
- **OV-S1-EN-lr — từ vựng mở chuẩn:** không có box, không có nhãn món mới; ảnh có món mới vẫn nằm trong tập train nhưng
  vùng món là nền (giống giao thức OV-COCO/LVIS).
- **OV-S1P-EN-lr — giám sát yếu:** biết **ảnh nào có món mới** (nhãn mức ảnh), box của món mới là pseudo-box do mô hình
  tự sinh. Đây **không** phải zero-shot: mô hình đã thấy tên và ảnh của món mới lúc train. Trái: detector tự gọi tên. Phải: SigLIP (mô hình ảnh–chữ pretrain trên web, không train thêm)
xem lại từng box và gọi lại tên theo **tên + mô tả hình thái** của món, trộn với điểm detector.

| Trên tập test (175 box món mới) | AP món mới | AP 46 món cũ |
|---|---:|---:|
| OV-S1-EN-lr (chỉ học 46 món) | 0,071 | 0,527 |
| **OV-S1P-EN-lr** — giám sát yếu (pseudo-box từ nhãn "ảnh có món X", lọc bằng SigLIP) | **0,556** | 0,520 |
| OV-S1P-gốc-EN-lr — giám sát yếu, pseudo-box không lọc | 0,495 | 0,528 |
| *Trần: B1-EN-lr\\*, có box người vẽ cho cả 54 món* | *0,618* | *0,530* |

Trong nhóm giám sát yếu, OV-S1P-EN-lr đạt khoảng 90% trần (chênh −0,062, CI 95% −0,097…−0,023). Bỏ bước lọc
pseudo-box bằng SigLIP thì còn 0,495. SigLIP chấm lại tên (cột phải): OV-S1-EN-lr 0,071 → 0,348;
OV-S1P-gốc-EN-lr 0,495 → 0,583; OV-S1P-EN-lr 0,556 → **0,608** (≈ 98% trần, chưa phân biệt được với trần).
SigLIP thêm khoảng 1,1 giây/ảnh và ~1,7 GB VRAM (đo trên GPU L4).
"""


# ───────────────────────────── nội dung tĩnh ─────────────────────────────

RESULTS_MD = """
## Kết quả trên tập test ViFood-54 (414 ảnh, 1898 box, 54 lớp, prompt tên tiếng Anh)

Các run cũ train với learning rate thực tế chỉ bằng 1/8 dự định (`auto_scale_lr` với batch 2). Bảng chính dùng bản
**learning rate đúng**; bản cũ giữ để so sánh phương pháp (mọi run cũ cùng mức learning rate).

| Mô hình | Huấn luyện | mAP | AP50 | Tìm món trong câu L2 (R@1) |
| :--- | :--- | :---: | :---: | :---: |
| **B1-EN-lr** | chỉ OD (tên lớp + negative), đủ 16k vòng, best vòng 14k | **0.543** | **0.663** | 0.633 |
| **B3b-EN-lr** | B1-EN rồi OD + caption hình thái | 0.438 | 0.540 | **0.896** |
| B5b-EN-lr | như B3b + giám sát LLM (LLMDet) | 0.422 | 0.521 | 0.897 |
| *B1-EN (learning rate cũ)* | chỉ OD | *0.384* | *0.475* | *0.612* |
| *B3b-EN (learning rate cũ)* | B1-EN rồi OD + caption | *0.387* | *0.484* | *0.830* |
| *B0-EN* | checkpoint gốc, không fine-tune | *0.084* | *0.117* | – |

- **Learning rate đúng** là thay đổi lớn nhất: B1 từ 0.384 lên 0.543 (CI 95% của hiệu +0.135…+0.186).
- **Caption hình thái** không đổi mAP khi prompt là tên món (B3b-EN − B1-EN = +0.003), nhưng tăng mạnh khả năng tìm món
  theo câu mô tả (L2 0.612 → 0.830). Train đúng learning rate mà không có caption (B1-EN-lr) vẫn chỉ đạt 0.633; B3b-EN-lr hơn +0.264 (CI +0.237…+0.290).
  Vì app khoanh món theo caption của Gemini, **B3b-EN-lr là mặc định** (chọn theo R@1 L2 trên val: 0.896 so với 0.649).
- **Giám sát LLM** không giúp: B5b-EN-lr thấp hơn B3b-EN-lr 0.016 mAP (CI −0.027…−0.006), tìm món theo câu ngang nhau.
- B1-EN-lr > B3b-EN-lr không phải so sánh phương pháp: B3b khởi tạo từ B1-EN cũ, còn B1-EN-lr train từ đầu với
  learning rate đúng.
- **Từ hương vị** ("thơm ngon", "đậm đà"...) chèn vào câu không đổi kết quả với model đã học caption (B3b-EN-lr −0.005,
  CI chứa 0); model chỉ học tên tăng nhẹ (+0.03).
- **Open-vocabulary** (46 món học / 8 món không có box nào lúc train, prompt đủ 54 tên tiếng Anh):

  | Mô hình | AP món mới | AP 46 món cũ |
  | :--- | :---: | :---: |
  | OV-S1-EN-lr (chỉ học 46 món) | 0.071 | 0.527 |
  | **OV-S1P-EN-lr** (+ pseudo-box từ nhãn mức ảnh, OV giám sát yếu) | **0.556** | 0.520 |
  | OV-S1P-gốc-EN-lr (pseudo-box không lọc) | 0.495 | 0.528 |
  | OV-S1P-EN-lr + SigLIP gọi lại tên | 0.608 | 0.552 |
  | *B1-EN-lr\\* (có box người vẽ cả 54 món, trần)* | *0.618* | *0.530* |
  | OV-S1-EN (learning rate cũ) | 0.090 | 0.372 |
  | OV-S1-EN + SigLIP gọi lại tên | 0.414 | 0.482 |
  | OV-S1P-EN (learning rate cũ) | 0.377 | 0.376 |
  | **OV-S1P-EN + SigLIP** | **0.564** | **0.476** |

  Pseudo-box: +0.484 AP món mới so với OV-S1-EN-lr (CI 95% +0.42…+0.57), AP món cũ không đổi, đạt khoảng 90% trần
  (chênh −0.062, CI −0.097…−0.023); thêm SigLIP: 0.608, chưa phân biệt được với trần.
  Learning rate đúng một mình không giúp món mới (0.090 → 0.071). Lỗi chính của OV-S1-EN là **gọi sai tên** (box đúng
  chỗ nhưng tên top-1 đúng chỉ 5%); SigLIP gọi lại tên sửa được phần lớn lỗi này.

<details><summary>Các run tiếng Việt (learning rate cũ)</summary>

| Mô hình | Huấn luyện | mAP | AP50 | L2 (R@1) |
| :--- | :--- | :---: | :---: | :---: |
| B0 | checkpoint gốc, không fine-tune | 0.015 | 0.020 | 0.302 |
| B1-v2 | OD: tên lớp + negative | 0.315 | 0.394 | 0.363 |
| B3 | OD + caption hình thái, từ đầu | 0.220 | 0.279 | 0.774 |
| B3b | B1-v2 rồi fine-tune OD + caption | 0.323 | 0.405 | 0.663 |

**Negative trong prompt** là yếu tố quyết định (0.015 → 0.315).
</details>

Chi tiết: `sessions/2026-11-30_bao_cao_train_moi.md`, `grounding_data/vifood54/EVAL_*.md`.
"""


def dictionary_md():
    rows = []
    for c in core.TAXONOMY:
        e = NUTRITION.db[c['name']]
        rows.append(f"| **{c['name']}** | {c['en']} | {c['visual']['definition']} | {e['serving']} | "
                    f"{e['calories_kcal']}{' *' if e.get('estimated') else ''} | {e['protein_g']} | {e['carbs_g']} | {e['fat_g']} |")
    return ('| Món | Tiếng Anh | Nhận biết bằng mắt | Khẩu phần chuẩn | kcal | Đạm g | Carb g | Béo g |\n'
            '| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |\n' + '\n'.join(rows) +
            '\n\n\\* giá trị ước tính tham khảo (nem rán, quẩy, món tráng miệng).')


# ───────────────────────────── giao diện ─────────────────────────────

with gr.Blocks(title='ViFood-54 · Grounding & Dinh dưỡng', theme=gr.themes.Soft()) as demo:
    gr.Markdown('# 🍜 ViFood-54: nhận diện 54 món Việt, tìm món theo câu & ước lượng dinh dưỡng\n'
                'Grounding DINO Swin-T fine-tune trên ViFood-54. Mô hình *-EN nhận tên món tiếng Anh; giao diện vẫn là tiếng Việt.\n\n'
                f'<small>⚠️ {LIMITS_TEXT}</small>')
    with gr.Tabs():
        with gr.TabItem('🍽️ Nhận diện 54 món'):
            with gr.Row():
                with gr.Column(scale=5):
                    d_img = gr.Image(type='numpy', label='Ảnh bữa ăn', sources=['upload', 'webcam', 'clipboard'])
                    gr.Markdown("<small>Ảnh được gửi lên Google Gemini API: Gemini liệt kê món (chọn trong 54 lớp) và "
                                "viết caption hình thái (số lượng, vị trí, đặc điểm nhìn thấy); detector khoanh box cho "
                                "từng tên món trong caption. Gemini lỗi thì dùng prompt đủ 54 lớp.</small>")
                    with gr.Row():
                        d_thr = gr.Slider(0.1, 0.8, value=0.3, step=0.05, label='Ngưỡng tin cậy')
                        d_model = gr.Dropdown(list(core.MODELS), value=DEFAULT_MODEL, label='Mô hình')
                    d_btn = gr.Button('Nhận diện', variant='primary')
                    gr.Examples([[p, 0.3, DEFAULT_MODEL] for p, _, _ in EXAMPLES], [d_img, d_thr, d_model])
                with gr.Column(scale=7):
                    d_info = gr.Markdown()
                    d_out = gr.Image(type='numpy', label='Kết quả')
                    d_cap = gr.Textbox(label='Caption Gemini viết (sửa được rồi khoanh lại)', lines=3)
                    d_rebtn = gr.Button('Khoanh lại theo caption này')
                    d_vlm = gr.Markdown()
                    d_html = gr.HTML()
                    d_state = gr.State(None)
            outs = [d_out, d_html, d_info, d_vlm, d_cap, d_state]
            d_btn.click(run_detect, [d_img, d_thr, d_model], outs)
            d_rebtn.click(run_recaption, [d_img, d_cap, d_thr, d_model, d_state], outs)

        with gr.TabItem('💬 Tìm món theo câu'):
            gr.Markdown('Viết một câu có tên món (hoặc tên gọi khác như *nước chấm*, *giò lụa*, *nộm*). Model khoanh '
                        'box cho từng tên món trong câu, dùng cả ngữ cảnh vị trí, số lượng và đặc điểm nhìn thấy.')
            with gr.Row():
                with gr.Column(scale=5):
                    g_img = gr.Image(type='numpy', label='Ảnh bữa ăn', sources=['upload', 'webcam', 'clipboard'])
                    g_text = gr.Textbox(label='Câu mô tả', lines=3,
                                        value='Ở chính giữa có một tô phở, bên phải là chén nước chấm có lát ớt đỏ.')
                    with gr.Row():
                        g_thr = gr.Slider(0.1, 0.8, value=0.35, step=0.05, label='Ngưỡng cho box thêm')
                        g_model = gr.Dropdown(list(core.MODELS), value=DEFAULT_MODEL, label='Mô hình')
                    g_btn = gr.Button('Tìm theo câu', variant='primary')
                    gr.Examples([[p, cap, 0.35, DEFAULT_MODEL] for p, _, cap in EXAMPLES], [g_img, g_text, g_thr, g_model])
                with gr.Column(scale=7):
                    g_info = gr.Markdown()
                    g_out = gr.Image(type='numpy', label='Kết quả')
                    g_table = gr.Markdown()
            g_btn.click(run_ground, [g_img, g_text, g_thr, g_model], [g_out, g_table, g_info])

        with gr.TabItem('🆕 Món mới (không có box người vẽ)'):
            gr.Markdown(OV_INTRO)
            with gr.Row():
                with gr.Column(scale=4):
                    o_img = gr.Image(type='numpy', label='Ảnh có món mới', sources=['upload', 'webcam', 'clipboard'])
                    with gr.Row():
                        o_thr = gr.Slider(0.1, 0.8, value=0.3, step=0.05, label='Ngưỡng tin cậy')
                        o_model = gr.Dropdown(list(core.OV_MODELS), value=DEFAULT_OV, label='Mô hình OV')
                    o_btn = gr.Button('Nhận diện', variant='primary')
                    gr.Examples([[p, 0.3, DEFAULT_OV] for p in OV_EXAMPLES], [o_img, o_thr, o_model],
                                label='Ảnh test đầu tiên của mỗi món mới (không chọn lọc)')
                with gr.Column(scale=8):
                    o_info = gr.Markdown()
                    with gr.Row():
                        o_det = gr.Image(type='numpy', label='Detector tự gọi tên')
                        o_sig = gr.Image(type='numpy', label='+ SigLIP gọi lại tên (★ = món mới)')
                    o_table = gr.Markdown()
            o_btn.click(run_ov, [o_img, o_thr, o_model], [o_det, o_sig, o_info, o_table])

        with gr.TabItem('📊 Kết quả thực nghiệm'):
            gr.Markdown(RESULTS_MD)

        with gr.TabItem('📖 Từ điển 54 món'):
            gr.Markdown(dictionary_md())

if __name__ == '__main__':
    core.load_model(DEFAULT_MODEL)  # nạp sẵn model mặc định
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7862)),
                share=os.environ.get('GRADIO_SHARE') == '1',  # Colab: GRADIO_SHARE=1 -> link *.gradio.live
                allowed_paths=[os.path.join(core.ROOT, 'grounding_data/vifood54/images'),
                               os.path.join(core.ROOT, 'vifood_2999_extracted')])
