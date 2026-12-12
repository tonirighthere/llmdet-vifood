"""v2.5 -> v2.6: kết quả Colab 10–11/12 (B1-EN-lr 16k, OV-S1P-gốc-EN-lr, SigLIP lr đúng, grounding CI, chọn theo val, 5.7 chạy lại)."""
from __future__ import annotations

import copy
import sys

import docx
from docx.document import Document
from docx.table import Table, _Row
from docx.text.paragraph import Paragraph

SRC, DST = sys.argv[1], sys.argv[2]
d: Document = docx.Document(SRC)
LOG: list[str] = []


# ───────────── tiện ích ─────────────

def par_with(key: str) -> Paragraph:
    hits = [p for p in d.paragraphs if key in p.text]
    assert len(hits) == 1, (key, len(hits))
    return hits[0]


def replace(p: Paragraph, old: str, new: str) -> None:
    """Thay chuỗi trong đoạn, giữ định dạng run: chữ mới nằm trong run đầu tiên chứa `old`."""
    text = p.text
    assert text.count(old) == 1, (old, text.count(old), text[:80])
    start = text.index(old)
    end = start + len(old)
    pos = 0
    first = True
    for r in p.runs:
        rs, re_ = pos, pos + len(r.text)
        pos = re_
        if re_ <= start or rs >= end:
            continue
        a, b = max(start, rs) - rs, min(end, re_) - rs
        if first:
            r.text = r.text[:a] + new + r.text[b:]
            first = False
        else:
            r.text = r.text[:a] + r.text[b:]
    assert new in p.text or new == '', (old, new)
    LOG.append(f'thay: {old[:50]!r} -> {new[:50]!r}')


def rep(key: str, old: str, new: str) -> None:
    replace(par_with(key), old, new)


def append_text(p: Paragraph, extra: str) -> None:
    p.runs[-1].text += extra
    LOG.append(f'thêm cuối đoạn: {extra[:60]!r}')


def new_par_after(anchor, template: Paragraph, parts: list[tuple[str, bool]]) -> Paragraph:
    """Chèn đoạn mới (copy pPr của template) sau anchor (Paragraph hoặc Table). parts = [(chữ, đậm)]."""
    el = copy.deepcopy(template._p)
    for child in list(el):
        if child.tag != docx.oxml.ns.qn('w:pPr'):
            el.remove(child)
    anchor_el = anchor._p if isinstance(anchor, Paragraph) else anchor._tbl
    anchor_el.addnext(el)
    p = Paragraph(el, template._parent)
    tmpl_run = template.runs[0]._r if template.runs else None
    for text, bold in parts:
        r = p.add_run(text)
        if tmpl_run is not None and tmpl_run.rPr is not None:
            r._r.insert(0, copy.deepcopy(tmpl_run.rPr))
        r.bold = bold if bold else None
    LOG.append(f'chèn đoạn: {"".join(t for t, _ in parts)[:60]!r}')
    return p


def set_cell(cell, text: str, bold: bool = False) -> None:
    ps = cell.paragraphs
    for extra in ps[1:]:
        extra._p.getparent().remove(extra._p)
    p = ps[0]
    runs = p.runs
    if runs:
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        runs[0].bold = True if bold else runs[0].bold
    else:
        p.add_run(text).bold = bold or None


def new_table_after(anchor, template: Table, rows: list[list[str]]) -> Table:
    """Bảng mới cùng kiểu với template (cùng số cột): hàng 0 = tiêu đề, còn lại = dữ liệu."""
    el = copy.deepcopy(template._tbl)
    anchor_el = anchor._p if isinstance(anchor, Paragraph) else anchor._tbl
    anchor_el.addnext(el)
    t = Table(el, template._parent)
    assert len(t.columns) == len(rows[0]), (len(t.columns), len(rows[0]))
    body_tmpl = copy.deepcopy(t.rows[1]._tr)
    for r in list(t.rows)[1:]:
        el.remove(r._tr)
    for j, txt in enumerate(rows[0]):
        set_cell(t.rows[0].cells[j], txt)
    for row in rows[1:]:
        tr = copy.deepcopy(body_tmpl)
        el.append(tr)
        rr = _Row(tr, t)
        for j, txt in enumerate(row):
            set_cell(rr.cells[j], txt)
    LOG.append(f'chèn bảng {len(rows)}x{len(rows[0])}: {rows[0][0]!r}')
    return t


def set_widths(t: Table, fracs: list[float]) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Emu
    grid = t._tbl.tblGrid
    cols = grid.findall(qn('w:gridCol'))
    total = sum(int(c.get(qn('w:w'))) for c in cols)
    ws = [int(total * f / sum(fracs)) for f in fracs]
    for c, w in zip(cols, ws):
        c.set(qn('w:w'), str(w))
    for r in t.rows:
        for c, w in zip(r.cells, ws):
            c.width = Emu(w * 635)  # twip -> EMU


def group_row(t: Table, before: int, text: str) -> None:
    """Chèn hàng tiêu đề nhóm (gộp hết cột, chữ đậm nghiêng) trước hàng `before`."""
    src = t.rows[before]._tr
    tr = copy.deepcopy(src)
    src.addprevious(tr)
    row = _Row(tr, t)
    cells = row.cells
    merged = cells[0].merge(cells[-1])
    set_cell(merged, text, bold=True)
    for r in merged.paragraphs[0].runs:
        r.italic = True
    LOG.append(f'hàng nhóm: {text!r}')


def find_table(first_cell: str, contains: str = '') -> Table:
    hits = [t for t in d.tables if t.rows[0].cells[0].text.strip() == first_cell
            and (not contains or any(contains in c.text for r in t.rows for c in r.cells))]
    assert len(hits) == 1, (first_cell, contains, len(hits))
    return hits[0]


def cell_rep(t: Table, row_key: str, col: int, new: str) -> None:
    rows = [r for r in t.rows if r.cells[0].text.strip() == row_key]
    assert len(rows) == 1, (row_key, len(rows))
    set_cell(rows[0].cells[col], new)
    LOG.append(f'ô [{row_key}][{col}] = {new}')


def move_row(t: Table, row_key: str, before_key: str) -> None:
    rows = {r.cells[0].text.strip(): r for r in t.rows}
    rows[before_key]._tr.addprevious(rows[row_key]._tr)



def add_row(t: Table, after_key: str, cells: list[str]) -> None:
    rows = [r for r in t.rows if r.cells[0].text.strip() == after_key]
    assert len(rows) == 1, (after_key, len(rows))
    tr = copy.deepcopy(rows[0]._tr)
    rows[0]._tr.addnext(tr)
    rr = _Row(tr, t)
    assert len(rr.cells) == len(cells), (len(rr.cells), len(cells))
    for c, txt in zip(rr.cells, cells):
        set_cell(c, txt)
    LOG.append(f'thêm hàng sau [{after_key}]: {cells[0]!r}')


def row_set(t: Table, row_key: str, cells: list[str]) -> None:
    rows = [r for r in t.rows if r.cells[0].text.strip() == row_key]
    assert len(rows) == 1, (row_key, len(rows))
    assert len(rows[0].cells) == len(cells)
    for c, txt in zip(rows[0].cells, cells):
        set_cell(c, txt)
    LOG.append(f'hàng [{row_key}] -> {cells[0]!r}')


def rewrite(key: str, new: str) -> Paragraph:
    p = par_with(key)
    replace(p, p.text, new)
    return p

# ═════════════ TÓM TẮT ═════════════
rep('Bộ dữ liệu ViFood-54 gồm 3.956 ảnh', 'detector đạt mAP 0,520', 'detector đạt mAP 0,543')
rep('Bộ dữ liệu ViFood-54 gồm 3.956 ảnh', '0,384 → 0,520', '0,384 → 0,543')
p = par_with('Ở bước 1, Gemini liệt kê món')
replace(p, 'trên 199 ảnh test có kết quả VLM.', 'trên 199 ảnh test có kết quả VLM (detector B3b-EN).')
append_text(p, ' Lợi ích này giảm khi detector mạnh lên: với hai detector learning rate đúng, prompt do VLM chọn thay đổi '
               'mAP +0,055 (B3b-EN-lr) và −0,048 (B1-EN-lr), khoảng tin cậy của cả hai đều chạm 0.')
p = par_with('Với món chưa từng có hộp bao (8 lớp novel)')
replace(p, '(+0,485, khoảng tin cậy +0,426 … +0,569), khoảng 94% mức của mô hình có đủ hộp bao;',
        '(+0,484, khoảng tin cậy +0,421 … +0,569), khoảng 90% mức của mô hình có đủ hộp bao (0,618);')
replace(p, 'không phải zero-shot.', 'không phải zero-shot. Ở learning rate đúng, bước lọc pseudo-box bằng SigLIP có ích '
        'rõ: bản không lọc chỉ đạt 0,495 (Δ −0,061, khoảng tin cậy −0,098 … −0,029), trong khi ở learning rate cũ hai '
        'bản ngang nhau.')
replace(p, 'cộng dồn được với pseudo-box (0,564).', 'cộng dồn được với pseudo-box (0,564). Với learning rate đúng, '
        'SigLIP đưa 0,071 lên 0,348 và 0,556 lên 0,608, khoảng 98% mô hình có đủ hộp bao (chênh lệch chưa phân biệt được).')

# ═════════════ 1.4 ═════════════
rep('Hệ thống ba bước không cần nhập prompt', 'tăng mAP khoảng 0,07 so với prompt đủ 54 tên.',
    'tăng mAP khoảng 0,07 so với prompt đủ 54 tên với detector B3b-EN, nhưng lợi ích này không còn phân biệt được với '
    'các detector learning rate đúng (mục 5.7).')
rep('Thí nghiệm từ vựng mở có giao thức rõ ràng', 'với learning rate đúng đạt 0,556, khoảng 94% mô hình có đủ hộp bao '
    '(chênh lệch với mô hình đó chưa phân biệt được).',
    'với learning rate đúng đạt 0,556, khoảng 90% mô hình có đủ hộp bao (0,618); thêm SigLIP chấm lại tên lúc suy luận '
    'đạt 0,608, chưa phân biệt được với mô hình đó.')
rep('Phát hiện và sửa lỗi cấu hình learning rate', '+0,136 mAP', '+0,160 mAP')

# ═════════════ 4.3.6 ═════════════
t = find_table('Mã', 'OV-S1P-EN-lr')
row_set(t, 'B1-EN-lr', ['B1-EN-lr', 'như B1-EN (MM-GDINO, chế độ OD, 54 lớp)',
        '16.000 vòng: 10.000 vòng đầu trên RTX 3090, huấn luyện tiếp (giữ optimizer và lịch lr) tới 16.000 trên L4; '
        'mAP val 0,545 / 0,542 / 0,559 / 0,558 ở vòng 10.000 / 12.000 / 14.000 / 16.000; checkpoint theo val: vòng 14.000'])
add_row(t, 'OV-S1P-EN-lr', ['OV-S1P-gốc-EN-lr', 'như OV-S1P-gốc-EN (pseudo-box không lọc, 1.453 hộp)',
        '16.000 vòng trên L4; checkpoint theo val (vòng 16.000)'])
t = find_table('Nhóm', 'Kiểm tra lại với lr đúng')
cell_rep(t, 'Kiểm tra lại với lr đúng', 1, 'B1-EN-lr, B3b-EN-lr, B5b-fl-lr, OV-S1-EN-lr, OV-S1P-EN-lr, OV-S1P-gốc-EN-lr, + SigLIP')
rep('B3b-EN-lr và B5b-fl-lr khởi tạo từ B1-EN (lr cũ), còn B1-EN-lr', 'B1-EN-lr (0,520)', 'B1-EN-lr (0,543)')

# ═════════════ 4.4 ═════════════
rep('Vì vậy OV-S1P không phải zero-shot', 'khoảng 94% trần', 'khoảng 90% trần')
t = find_table('Nhóm', 'Zero-shot hoàn toàn')
cell_rep(t, 'Giám sát yếu', 2, 'OV-W-EN (tên qua caption); OV-S1P-EN (hai seed), OV-S1P-gốc-EN, OV-S1P-EN-lr, '
         'OV-S1P-gốc-EN-lr (pseudo-box); các hàng + SigLIP của chúng')
append_text(par_with('Lưu ý về giao thức. Ở lần chạy đầu'),
            ' Ở learning rate đúng, cả hai bản cũng được huấn luyện (OV-S1P-EN-lr và OV-S1P-gốc-EN-lr, mục 5.6.2).')
rep('Thành phần này không có trong LLMDet', 'cho hai kết luận ngược nhau (mục 5.6)',
    'cho kết luận khác nhau tùy learning rate (mục 5.6.3)')

# ═════════════ 5.1 ═════════════
append_text(par_with('Phần cứng: 1 × NVIDIA RTX 3090'),
            ' Đợt 10–11/12 (B1-EN-lr huấn luyện tiếp tới 16.000 vòng, OV-S1P-gốc-EN-lr, SigLIP ở learning rate đúng, '
            'grounding có lưu kết quả từng cụm, chọn mô hình theo val) chạy trên Google Colab Pro+ với 1 × NVIDIA L4 24 GB, '
            'cùng PyTorch 2.10 và mmcv 2.2.0; sáu mô hình chấm lại trên môi trường này cho mAP trùng số đã báo cáo tới ba '
            'chữ số thập phân.')
rep('Thống kê: bootstrap theo ảnh 1.000 lần', 'Các so sánh có preds trên máy đã được chạy lại 1.000 lần ở bản này; so '
    'sánh từ vựng mở với learning rate đúng và SigLIP còn 300 lần (ghi rõ ở từng bảng), sẽ chạy lại khi có đủ preds.',
    'Ở bản này mọi so sánh dùng 1.000 lần, gồm cả từ vựng mở ở hai mức learning rate, SigLIP và grounding câu; riêng '
    'các biến thể prompt VLM dùng 500 lần.')
append_text(par_with('Đính chính so với bản 2.4'),
            ' Cập nhật ở bản 2.6: B1-EN-lr được huấn luyện đủ 16.000 vòng; checkpoint chọn theo val (vòng 14.000) cho mAP '
            '0,543 thay cho 0,520 của bản dừng ở vòng 10.000, và trần từ vựng mở tăng từ 0,593 lên 0,618. Vì vậy tỉ lệ '
            '"khoảng 94% trần" của OV-S1P-EN-lr đổi thành khoảng 90%, và chênh lệch với trần từ "chưa phân biệt được" '
            'thành "có ý nghĩa thống kê" (mục 5.6.2).')
t = find_table('#', 'D17')
row_set(t, 'D7', ['D7', 'Mô hình mặc định của ứng dụng', 'R@1 L2 trên val, quy tắc ghi trước (chênh dưới 0,01 thì dùng mAP val)',
                  'val', 'đã chọn lại: B3b-EN-lr (0,896 so với 0,649 của B1-EN-lr, mục 5.4)'])
cell_rep(t, 'D15', 4, 'dẫn thêm val: B1-EN-lr 0,559 (vòng 14.000) > B3b-EN-lr 0,463')
add_row(t, 'D17', ['D18', 'Checkpoint B1-EN-lr sau khi huấn luyện đủ 16.000 vòng', 'mAP val (vòng 14.000: 0,559)', 'val', 'giữ'])
add_row(t, 'D18', ['D19', 'Chạy lại mục 5.7 với B1-EN-lr và B3b-EN-lr', 'cùng 199 ảnh và cache Gemini, không chọn gì thêm',
                   'test', 'khai báo "khảo sát trên test"'])

# ═════════════ 5.2 ═════════════
t = find_table('Mô hình', 'B5-EN lần 1, vòng 4.000')
row_set(t, 'B1-EN-lr (vòng 10.000)', ['B1-EN-lr, vòng 10.000 (dừng sớm, bản 2.5)', 'Anh', '0,520', '0,638', '0,897', '0,749', '0,639'])
add_row(t, 'B1-EN-lr, vòng 10.000 (dừng sớm, bản 2.5)',
        ['B1-EN-lr, vòng 14.000 (đủ lịch, theo val)', 'Anh', '0,543', '0,663', '0,906', '0,766', '0,633'])
p = par_with('Mô hình tốt nhất phụ thuộc vào kiểu prompt.')
replace(p, 'mAP 0,520, R@1 theo tên 0,897.', 'mAP 0,543, R@1 theo tên 0,906.')
replace(p, 'còn B1-EN-lr chỉ đạt 0,639', 'còn B1-EN-lr chỉ đạt 0,633')
replace(p, 'B1-EN-lr dừng ở vòng 10.000/16.000, trước lần giảm learning rate đầu tiên, và mAP val còn đang tăng, nên 0,520 là cận dưới.',
        'B1-EN-lr được huấn luyện tiếp từ vòng 10.000 tới đủ 16.000 vòng; checkpoint vòng 14.000 (chọn theo val) đạt '
        '0,543, cao hơn bản dừng sớm 0,023. Grounding câu gần như không đổi (L2 R@1 −0,006, khoảng tin cậy chứa 0).')
rep('B1-EN-lr cao hơn B3b-EN-lr không phải so sánh phương pháp',
    'Ứng dụng và đánh giá end-to-end ở mục 5.7 vẫn dùng B3b-EN (0,387) vì được thực hiện trước đợt này; thay checkpoint '
    'chỉ cần chạy lại suy luận.',
    'Mục 5.7 đã được chạy lại với B1-EN-lr và B3b-EN-lr bằng kết quả Gemini đã lưu; ứng dụng dùng B3b-EN-lr làm mặc '
    'định, chọn theo grounding câu trên val (mục 5.4).')
t = find_table('So sánh', 'B1-L-EN − B1-EN (khởi tạo LLMDet)')
row_set(t, 'B1-EN-lr − B1-EN (chỉ khác lr)', ['B1-EN-lr − B1-EN (chỉ khác lr)', '+0,160', '+0,135 … +0,186', '1,00', 'cao hơn rõ'])
row_set(t, 'B3b-EN-lr − B1-EN-lr', ['B3b-EN-lr − B1-EN-lr', '−0,105', '−0,127 … −0,086', '0,00',
                                    'thấp hơn, nhưng khác điểm xuất phát: không dùng để kết luận về caption'])
t = find_table('Mô hình', 'AP75')
row_set(t, 'B1-EN-lr', ['B1-EN-lr (vòng 14.000)', '0,543', '0,663', '0,620', '0,431', '0,557', '0,856'])
append_text(par_with('Huấn luyện dài hơn có thể còn tăng thêm.'),
            ' Khi huấn luyện tiếp tới 16.000 vòng, mAP val của B1-EN-lr đạt 0,542 / 0,559 / 0,558 ở vòng 12.000 / 14.000 / '
            '16.000: đường val bão hòa sau lần giảm learning rate đầu tiên.')
rep('AP theo tần suất với learning rate đúng.', 'B1-EN-lr đạt 0,433 / 0,538 / 0,585 (hiếm / thường / phổ biến), tăng '
    '+0,138 / +0,135 / +0,136 so với B1-EN: lớp hiếm tăng không kém lớp phổ biến.',
    'B1-EN-lr (vòng 14.000) đạt 0,462 / 0,566 / 0,582 (hiếm / thường / phổ biến), tăng +0,167 / +0,163 / +0,134 so '
    'với B1-EN: lớp hiếm tăng nhiều nhất.')

# ═════════════ 5.4 ═════════════
p = par_with('Learning rate đúng một mình không đem lại grounding câu mô tả.')
replace(p, 'B1-EN-lr có mAP cao nhất (0,520) và tìm theo tên tốt nhất (0,897), nhưng L2 R@1 chỉ 0,639,',
        'B1-EN-lr có mAP cao nhất (0,543) và tìm theo tên tốt nhất (0,906), nhưng L2 R@1 chỉ 0,633,')
append_text(par_with('Từ hương vị không giúp định vị.'),
            ' Với khoảng tin cậy theo ảnh (bản 2.6), kết luận cần chính xác hơn: cụm hương vị tăng R@1 L2 khoảng +0,03 ở '
            'mô hình chỉ học tên (B1-EN +0,030, khoảng tin cậy +0,017 … +0,042; B1-EN-lr +0,036, +0,022 … +0,051) và không '
            'đổi ở mô hình đã học caption (B3b-EN-lr −0,005, −0,011 … +0,001). Mô hình học caption bỏ qua được thông tin '
            'không nhìn thấy; mô hình chỉ học tên được lợi nhỏ vì câu dài hơn tách tên món khỏi từ đứng sau.')
t = find_table('Mô hình', 'L2 + hương vị')
row_set(t, 'B3b-EN-lr', ['B3b-EN-lr', '0,865', '0,855', '0,896', '0,892', '0,857', '0,839', '0,867'])
row_set(t, 'B5b-fl-lr, best', ['B5b-fl-lr, best', '0,869', '0,858', '0,897', '0,896', '0,857', '0,838', '0,865'])
row_set(t, 'B1-EN-lr', ['B1-EN-lr, vòng 10.000', '0,897', '0,749', '0,639', '0,666', '0,878', '0,731', '0,651'])
add_row(t, 'B1-EN-lr, vòng 10.000', ['B1-EN-lr, vòng 14.000', '0,906', '0,766', '0,633', '0,669', '0,880', '0,742', '0,650'])

# 5.4: khoảng tin cậy grounding + chọn mô hình theo val
T4 = find_table('Mô hình', 'Hiếm (13 lớp)')
body = par_with('Một điểm đáng chú ý: B1-EN, chưa từng thấy caption')
anchor = par_with('Theo lớp (B1-EN → B3b-EN, L2 R@1).')
p1 = new_par_after(anchor, body, [
    ('Khoảng tin cậy của grounding câu. ', True),
    ('Bootstrap 1.000 lần theo ảnh test, mọi cụm của một ảnh đi cùng nhau; Δ là hiệu trên toàn tập, khoảng tin cậy là '
     'phân vị của Δ; hàng không ghi khoảng chỉ có hiệu điểm:', False)])
tg = new_table_after(p1, T4, [
    ['So sánh (R@1)', 'Tên', 'L1', 'L2'],
    ['B3b-EN-lr − B1-EN-lr (caption, cùng lr đúng, khác điểm xuất phát)', '−0,040 (−0,057 … −0,024)',
     '+0,089 (+0,067 … +0,110)', '+0,264 (+0,237 … +0,290)'],
    ['B5b-fl-lr − B3b-EN-lr (LLM, lr đúng)', '+0,004', '+0,003', '+0,000'],
    ['B1-EN-lr vòng 14.000 − vòng 10.000', '+0,008 (−0,005 … +0,022)', '+0,018 (+0,006 … +0,030)',
     '−0,006 (−0,016 … +0,003)'],
    ['B1-EN-lr − B1-EN (chỉ khác lr)', '+0,046 (+0,027 … +0,065)', '+0,050 (+0,033 … +0,067)', '+0,021 (+0,004 … +0,036)'],
    ['B1-L-EN − B1-EN (khởi tạo LLMDet)', '−0,021', '−0,115', '−0,031'],
])
p2 = new_par_after(tg, body, [
    ('Caption là yếu tố quyết định grounding câu mô tả (+0,264 ở L2, khoảng tin cậy cách xa 0), dù mô hình có caption '
     'thấp hơn 0,105 mAP theo tên món. Learning rate đúng chỉ tăng L2 +0,021 khi không có caption. Mô hình có LLM ngang '
     'đối chứng ở mọi mức câu (chênh không quá 0,004). Huấn luyện thêm 6.000 vòng giúp L1 (+0,018) nhưng không đổi L2. '
     'Khởi tạo LLMDet làm grounding kém hơn rõ ở L1 (−0,115).', False)])
p3 = new_par_after(p2, body, [
    ('Chọn mô hình mặc định cho ứng dụng theo val (D7). ', True),
    ('Ứng dụng khoanh món theo caption do Gemini viết (mục 6.2), nên tiêu chí ghi trước là R@1 L2 trên val (404 ảnh), '
     'chênh dưới 0,01 thì dùng mAP val:', False)])
tv = new_table_after(p3, T4, [
    ['Val (R@1)', 'Tên', 'L1', 'L2'],
    ['B1-EN-lr (vòng 14.000)', '0,910', '0,761', '0,649'],
    ['B3b-EN-lr', '0,884', '0,855', '0,896'],
    ['Δ B1-EN-lr − B3b-EN-lr', '+0,026 (+0,011 … +0,041)', '−0,094 (−0,116 … −0,073)', '−0,247 (−0,272 … −0,219)'],
])
new_par_after(tv, body, [
    ('B3b-EN-lr được chọn làm mô hình mặc định (chênh L2 0,247, khoảng tin cậy cách xa 0). Kết quả trên val khớp với '
     'test (0,896 so với 0,633), nhưng quyết định chỉ dựa vào val. B1-EN-lr được giữ làm lựa chọn khi prompt chỉ là tên '
     'món (R@1 tên +0,026 trên val).', False)])

# ═════════════ 5.6.1: CI 1.000 mẫu ═════════════
rep('So ghép cặp (bootstrap 300 lần theo ảnh test):', '300 lần', '1.000 lần')
t = find_table('So sánh', 'OV-S1P-gốc-EN − OV-S1P-EN')
row_set(t, 'OV-S1P-EN − OV-S1-EN', ['OV-S1P-EN − OV-S1-EN', '+0,287 (+0,231 … +0,364)', '+0,004 (−0,011 … +0,015)',
                                    'novel cao hơn rõ, base không đổi'])
row_set(t, 'OV-S1P-EN seed 2 − OV-S1-EN', ['OV-S1P-EN seed 2 − OV-S1-EN', '+0,285 (+0,230 … +0,357)',
                                           '−0,003 (−0,014 … +0,009)', 'như trên'])
row_set(t, 'OV-S1P-gốc-EN − OV-S1-EN', ['OV-S1P-gốc-EN − OV-S1-EN', '+0,296 (+0,235 … +0,370)',
                                        '−0,010 (−0,022 … +0,003)', 'như trên'])
row_set(t, 'OV-S1P-EN seed 2 − OV-S1P-EN', ['OV-S1P-EN seed 2 − OV-S1P-EN', '−0,003 (−0,025 … +0,013)',
                                            '−0,006 (−0,015 … +0,004)', 'lặp lại được'])
row_set(t, 'OV-S1P-gốc-EN − OV-S1P-EN', ['OV-S1P-gốc-EN − OV-S1P-EN', '+0,008 (−0,025 … +0,035)',
                                         '−0,013 (−0,023 … −0,001)', 'novel ngang nhau, base thấp hơn nhẹ'])
append_text(par_with('Bộ lọc SigLIP không phải điều kiện cần.'),
            ' Kết luận này chỉ đúng ở learning rate cũ; ở learning rate đúng, bản lọc cao hơn rõ (mục 5.6.2).')

# ═════════════ 5.6.2 ═════════════
t = find_table('Mô hình', 'B3b-EN-lr* (đã thấy hộp novel, không phải trần)')
row_set(t, 'B1-EN-lr* (trần, có hộp novel thật, vòng 10.000)',
        ['B1-EN-lr* (trần, có hộp novel thật, vòng 14.000)', '0,543', '0,530', '0,618', '0,770', '0,846'])
row_set(t, 'OV-S1P-EN-lr', ['OV-S1P-EN-lr (pseudo-box lọc SigLIP)', '0,525', '0,520', '0,556', '0,691', '0,835'])
add_row(t, 'OV-S1P-EN-lr (pseudo-box lọc SigLIP)', ['OV-S1P-gốc-EN-lr (pseudo-box không lọc)', '0,523', '0,528', '0,495',
                                                     '0,615', '0,851'])
t = find_table('Lớp novel', 'OV-S1P-EN (lr cũ)')
set_cell(t.rows[0].cells[3], 'OV-S1P-gốc-EN-lr')
set_cell(t.rows[0].cells[4], 'B1-EN-lr* (trần, vòng 14.000)')
NEW = {'bánh giò': ('0,530 / 0,735', '0,523 / 0,739'), 'bánh pía': ('0,728 / 0,928', '0,742 / 0,948'),
       'cao lầu': ('0,358 / 0,442', '0,543 / 0,684'), 'cơm tấm': ('0,111 / 0,135', '0,783 / 0,978'),
       'nem chua': ('0,358 / 0,518', '0,352 / 0,488'), 'súp cua': ('0,833 / 0,979', '0,847 / 1,000'),
       'ốc': ('0,413 / 0,467', '0,491 / 0,571'), 'quẩy': ('0,627 / 0,714', '0,661 / 0,749')}
for k, (g, c) in NEW.items():
    cell_rep(t, k, 3, g)
    cell_rep(t, k, 4, c)
rewrite('So ghép cặp với OV-S1-EN-lr (bootstrap 300 lần)',
        'So ghép cặp với OV-S1-EN-lr (bootstrap 1.000 lần): OV-S1P-EN-lr có Δ AP_novel +0,484 (+0,421 … +0,569) và '
        'Δ AP_base −0,007 (−0,026 … +0,013); OV-S1P-gốc-EN-lr có Δ AP_novel +0,423 (+0,362 … +0,506) và Δ AP_base +0,000 '
        '(−0,017 … +0,019). So với trần B1-EN-lr* (vòng 14.000): trần cao hơn OV-S1P-EN-lr 0,062 AP_novel (khoảng tin '
        'cậy +0,023 … +0,097, P(Δ > 0) = 1,00) và 0,010 AP_base (−0,005 … +0,026); cao hơn OV-S1P-gốc-EN-lr 0,123 AP_novel '
        '(+0,085 … +0,160).')
rep('Pseudo-box giúp nhiều hơn khi huấn luyện đủ:', '+0,485 so với +0,287', '+0,484 so với +0,287')
rewrite('OV-S1P-EN-lr đạt khoảng 94% AP_novel của trần',
        'OV-S1P-EN-lr đạt khoảng 90% AP_novel của trần (nhóm giám sát yếu) (0,556 / 0,618) mà không thấy hộp novel thật '
        'nào; mAP 54 lớp gần trần (0,525 so với 0,543). Ở bản 2.5, trần dừng ở vòng 10.000 (0,593) cho tỉ lệ 94% và '
        'khoảng tin cậy chứa 0; khi trần được huấn luyện đủ, chênh lệch 0,062 có ý nghĩa thống kê: pseudo-box chưa thay '
        'được hoàn toàn hộp người vẽ. Ở lr cũ, tỉ lệ này là 79%.')
p = par_with('7/8 lớp novel tăng so với bản lr cũ')
replace(p, 'OV-S1P-EN-lr vượt trần ở bánh giò, nem chua, quẩy và thua nhiều ở cơm tấm (0,497 so với 0,773).',
        'So với trần vòng 14.000, OV-S1P-EN-lr nhỉnh hơn ở bánh giò và nem chua, và thua nhiều nhất ở cơm tấm (0,497 so '
        'với 0,783) và cao lầu (0,439 so với 0,543).')
cmp = new_par_after(p, p, [
    ('Bộ lọc SigLIP có ích khi huấn luyện đúng. ', True),
    ('OV-S1P-gốc-EN-lr (1.453 pseudo-box, không bước nào dùng hộp thật) đạt AP_novel 0,495, thấp hơn bản lọc 0,061 '
     '(khoảng tin cậy −0,098 … −0,029), tức khoảng 80% trần; AP_base ngang nhau (+0,007, −0,012 … +0,026). Ở lr cũ hai '
     'bản ngang nhau (+0,008, khoảng tin cậy chứa 0): learning rate quá nhỏ đã che mất tác dụng của bước lọc. Gần như '
     'toàn bộ chênh lệch nằm ở cơm tấm (0,111 so với 0,497); bảy lớp còn lại chênh không quá 0,08 theo cả hai chiều '
     '(bánh pía, súp cua cao hơn ở bản gốc; cao lầu, ốc thấp hơn). Giả thuyết: pseudo-box cơm tấm của bản gốc có nhiều '
     'hộp khoanh sai vùng (mục 5.6.1), và detector được huấn luyện đủ học theo các hộp sai này, còn ở lr cũ mô hình chưa '
     'học đủ để bị ảnh hưởng. Bản gốc là kết quả giám sát yếu "sạch" (D11); bản lọc là phương pháp đã đăng ký trước. '
     'Mỗi bản một seed.', False)])

# ═════════════ 5.6.3 ═════════════
rep('SigLIP so400m (dùng nguyên bản, không huấn luyện)', 'cho hai kết luận ngược nhau:', 'cho hai kết luận khác nhau:')
p = par_with('Lọc pseudo-box khi huấn luyện (C1–C3)')
replace(p, 'không cần thiết.', 'không cần ở learning rate cũ, có ích ở learning rate đúng.')
replace(p, ' nhưng detector học ra như nhau (mục 5.6.1).',
        '; ở lr cũ detector học ra như nhau (mục 5.6.1), ở lr đúng bản lọc cao hơn bản gốc 0,061 AP_novel (mục 5.6.2).')
t = find_table('So sánh (bootstrap 300 lần)')
set_cell(t.rows[0].cells[0], 'So sánh (bootstrap 1.000 lần)')
row_set(t, 'OV-S1-EN + SigLIP − OV-S1-EN', ['OV-S1-EN + SigLIP − OV-S1-EN', '+0,325 (+0,273 … +0,427)', '+0,110 (+0,081 … +0,138)'])
row_set(t, 'OV-S1P-EN + SigLIP − OV-S1P-EN', ['OV-S1P-EN + SigLIP − OV-S1P-EN', '+0,187 (+0,133 … +0,247)', '+0,100 (+0,073 … +0,128)'])
row_set(t, 'OV-S1-EN + SigLIP − OV-S1P-EN', ['OV-S1-EN + SigLIP − OV-S1P-EN', '+0,037 (−0,032 … +0,133)', '+0,107 (+0,078 … +0,134)'])
row_set(t, 'OV-S1P-EN + SigLIP − OV-S1-EN', ['OV-S1P-EN + SigLIP − OV-S1-EN', '+0,475 (+0,421 … +0,561)', '+0,104 (+0,075 … +0,132)'])
rep('Chỉ riêng SigLIP, không cần dữ liệu nào của món mới', 'từ 0,090 lên 0,414', 'từ 0,090 lên 0,414 (+0,325)')
p = par_with('Hàng “+ SigLIP” là hệ detector + bộ phân loại ảnh–chữ')
replace(p, ' (chưa đo chính xác).', '; trên L4, chấm lại 414 ảnh test mất 550–575 giây kể cả nạp mô hình (khoảng 1,3 '
        'giây/ảnh cho 40 vùng), mức VRAM 1 GB là ước lượng, chưa đo chính xác.')
lrp = new_par_after(p, par_with('Phạm vi của kết luận. Món novel'), [
    ('Kiểm tra lại ở learning rate đúng. ', True),
    ('Cùng biến thể v3 và văn bản đã chốt trên val, áp nguyên cho ba detector lr đúng (bootstrap 1.000 lần, Δ so với '
     'cùng detector không SigLIP):', False)])
ts = new_table_after(lrp, find_table('Lớp novel', 'OV-S1P-EN seed 2'), [
    ['Detector (lr đúng)', 'AP_novel', '+ SigLIP name_def', 'Δ AP_novel', '+ SigLIP name', 'Δ AP_base (name_def)'],
    ['OV-S1-EN-lr (từ vựng mở chuẩn)', '0,071', '0,348', '+0,277 (+0,239 … +0,402)', '0,291', '+0,028 (+0,004 … +0,048)'],
    ['OV-S1P-EN-lr (giám sát yếu, lọc)', '0,556', '0,608', '+0,052 (+0,014 … +0,092)', '0,544', '+0,032 (+0,006 … +0,053)'],
    ['OV-S1P-gốc-EN-lr (giám sát yếu, không lọc)', '0,495', '0,583', '+0,089 (+0,053 … +0,133)', '0,528',
     '+0,024 (+0,000 … +0,046)'],
    ['B1-EN-lr* (trần, vòng 14.000)', '0,618', '–', '–', '–', '–'],
])
cp = par_with('SigLIP và pseudo-box cộng dồn được')
x = new_par_after(ts, cp, [('SigLIP tăng AP_novel ở mọi detector lr đúng, nhưng phần tăng nhỏ dần khi detector mạnh lên: '
                            '+0,277 khi không có dữ liệu món mới, +0,089 với pseudo-box không lọc, +0,052 với pseudo-box '
                            'lọc (ở lr cũ: +0,325 và +0,187). SigLIP bù phần detector còn thiếu.', False)])
x = new_par_after(x, cp, [('Với detector giám sát yếu, mô tả hình thái là điều kiện cần: chỉ dùng tên, SigLIP không tăng '
                           'AP_novel (OV-S1P-EN-lr −0,012, khoảng tin cậy −0,043 … +0,027; OV-S1P-gốc-EN-lr +0,034, '
                           '−0,001 … +0,072).', False)])
x = new_par_after(x, cp, [('OV-S1P-EN-lr + SigLIP (0,608) chưa phân biệt được với trần B1-EN-lr* (Δ −0,010, khoảng tin '
                           'cậy −0,051 … +0,036), khoảng 98% trần ở mức hệ thống. Sau SigLIP, bản lọc và bản không lọc '
                           'cũng không còn phân biệt được (−0,024, −0,051 … +0,005): chấm lại tên lúc suy luận bù phần lớn '
                           'lợi ích của việc lọc pseudo-box.', False)])
new_par_after(x, cp, [('Ở lr đúng, SigLIP tăng AP_base khoảng +0,03 (+0,10 ở lr cũ) và đưa mAP 54 lớp của OV-S1P-EN-lr từ '
                       '0,525 lên 0,560. Theo lớp, phần tăng tập trung ở ốc (0,446 → 0,698) và cơm tấm (0,497 → 0,579).',
                       False)])
p = par_with('Kết luận cho RQ6: có hai mức.')
replace(p, 'SigLIP chấm lại tên vùng (0,414)', 'SigLIP chấm lại tên vùng (0,414; 0,348 với lr đúng)')
replace(p, 'pseudo-box đưa detector lên 0,377 (hai seed) với lr cũ và 0,556 với lr đúng, khoảng 94% mức của mô hình có đủ hộp.',
        'pseudo-box đưa detector lên 0,377 (hai seed) với lr cũ và 0,556 với lr đúng (0,495 nếu không lọc), khoảng 90% '
        'mức của mô hình có đủ hộp (0,618); thêm SigLIP lúc suy luận đạt 0,608, chưa phân biệt được với mô hình đó.')

# ═════════════ 5.7 ═════════════
anchor = par_with('Chạy trộn trên đủ 414 ảnh.')
p57 = new_par_after(anchor, anchor, [
    ('Chạy lại với detector learning rate đúng (bản 2.6, D19). ', True),
    ('Cùng 199 ảnh và cùng kết quả Gemini đã lưu (không gọi lại dịch vụ), chỉ thay detector bằng B1-EN-lr (vòng 14.000) '
     'và B3b-EN-lr (bootstrap ghép cặp 500 mẫu, Δ so với full54 của cùng detector):', False)])
t57 = new_table_after(p57, find_table('So sánh', 'B1-L-EN − B1-EN (khởi tạo LLMDet)'), [
    ['Prompt', 'B1-EN-lr: mAP', 'Δ (khoảng tin cậy 95%)', 'B3b-EN-lr: mAP', 'Δ (khoảng tin cậy 95%)'],
    ['full54', '0,540', '–', '0,419', '–'],
    ['vlm', '0,487', '−0,053 (−0,101 … +0,002)', '0,471', '+0,052 (−0,012 … +0,101)'],
    ['vlm+map', '0,487', '−0,054 (−0,100 … +0,001)', '0,470', '+0,051 (−0,012 … +0,101)'],
    ['vlm+map+kh', '0,492', '−0,048 (−0,095 … +0,006)', '0,474', '+0,055 (−0,006 … +0,103)'],
    ['vlm+all', '0,495', '−0,045 (−0,088 … +0,011)', '0,473', '+0,054 (−0,006 … +0,100)'],
    ['oracle (trần trên)', '0,694', '+0,154 (+0,089 … +0,180)', '0,658', '+0,239 (+0,167 … +0,257)'],
])
new_par_after(t57, anchor, [
    ('Lợi ích về mAP của prompt do VLM chọn phụ thuộc vào detector. Với B3b-EN-lr, mức tăng gần bằng B3b-EN (+0,055 so '
     'với +0,072) nhưng khoảng tin cậy chạm 0. Với B1-EN-lr, prompt rút gọn làm giảm khoảng 0,05 (khoảng tin cậy cũng '
     'chạm 0): detector đã phân biệt tốt 54 lớp khi prompt đủ tên, nên bỏ bớt lớp chủ yếu làm mất các món VLM bỏ sót '
     '(recall 0,837). Trên 199 ảnh này, B1-EN-lr với prompt đủ 54 tên (0,540) cao hơn mọi cấu hình prompt VLM của cả hai '
     'detector. Khoảng cách tới oracle (+0,15 … +0,24) vẫn lớn, nên nút thắt của bước 1 là recall của VLM. Giá trị chính '
     'của bước 1 vì vậy là người dùng không cần nhập tên món, VLM viết caption cho bước khoanh theo câu, và gọi được món '
     'ngoài 54 lớp; lợi ích về mAP chỉ rõ với detector yếu.', False)])

# ═════════════ 6 ═════════════
rep('Ứng dụng web app_vifood54.py (Gradio, cổng 7862)', 'detector mặc định là B3b-EN,',
    'detector mặc định là B3b-EN-lr (chọn theo R@1 câu mô tả trên val, mục 5.4),')
rewrite('Danh sách mô hình trong ứng dụng.',
        'Danh sách mô hình trong ứng dụng. Ô chọn mô hình liệt kê theo thứ tự: B3b-EN-lr (mặc định, tìm món theo câu '
        'tốt nhất), B1-EN-lr (checkpoint best mới nhất, vòng 14.000; mAP cao nhất khi prompt là tên món), B5b-fl-lr (đã '
        'bỏ LLM), B3b-EN và B1-EN (learning rate cũ, để so sánh), B3b và B1-v2 (tiếng Việt), B0. Chỉ mô hình có file '
        'checkpoint trên máy mới hiện ra, và mô hình đầu tiên là mặc định. Với mô hình tiếng Anh, tên món tiếng Việt được '
        'đổi sang tên Anh qua bảng PROMPT_EN trước khi đưa vào BERT, và kết quả được đổi ngược lại tên Việt để hiển thị. '
        'Người dùng vì vậy không biết (và không cần biết) mô hình bên dưới dùng ngôn ngữ nào. File '
        'demo_examples_vifood54.json chứa 6 ảnh test làm ví dụ nhanh (bánh xèo + rau sống + đồ chấm, nem chua + rau sống, '
        'bánh bột lọc + đồ chấm, bánh khọt, bánh bèo, bánh tráng). Đây là các ảnh được chọn vì mô hình nhận đúng bộ món, '
        'nên không đại diện cho độ chính xác chung.')
append_text(par_with('Tab "Món mới (không có box người vẽ)"'),
            ' Ô chọn mô hình của tab có thêm OV-S1P-gốc-EN-lr (pseudo-box không lọc) và hai bản learning rate cũ; bảng giới '
            'thiệu dùng số của bản 2.6 (0,071 / 0,495 / 0,556, trần 0,618; với SigLIP 0,348 / 0,583 / 0,608).')
t = find_table('Thành phần', 'Gemini mô tả ảnh')
add_row(t, 'Tìm món theo câu', ['SigLIP so400m chấm lại tên, 40 vùng/ảnh (L4)', '~1,3 s/ảnh (414 ảnh: 550–575 s, gồm nạp mô hình)'])
p = par_with('Lưu ý về phạm vi kiểm thử.')
replace(p, 'Sau khi chuyển mô hình mặc định sang B3b-EN,', 'Sau khi chuyển mô hình mặc định sang B3b-EN rồi B3b-EN-lr,')
replace(p, 'với Gemini thật và B3b-EN.', 'với Gemini thật và B3b-EN-lr (kế hoạch: 20–30 ảnh test và ảnh chụp mới, ghi log '
        'thời gian, lỗi dịch vụ và ảnh chụp màn hình).')

# ═════════════ 7.1 ═════════════
p = par_with('Bước 1 — VLM khám phá món:')
replace(p, 'trên 199 ảnh test có kết quả VLM.', 'trên 199 ảnh test có kết quả VLM (detector B3b-EN); với detector '
        'learning rate đúng, mức thay đổi không còn phân biệt được (+0,055 với B3b-EN-lr, −0,048 với B1-EN-lr), nên giá trị '
        'chính của bước 1 là không cần nhập tên món, cung cấp caption cho bước khoanh theo câu và gọi được món ngoài danh mục.')
p = par_with('Bước 2 — detector:')
replace(p, 'đạt mAP 0,520 (cận dưới, dừng ở vòng 10.000)', 'đạt mAP 0,543 (huấn luyện đủ 16.000 vòng, checkpoint chọn theo val)')
replace(p, '(B1: 0,384 → 0,520)', '(B1: 0,384 → 0,543)')
replace(p, 'với câu mô tả dài, B3b-EN-lr đạt Recall@1 0,896.', 'với câu mô tả dài, B3b-EN-lr đạt Recall@1 0,896 (cao hơn '
        'B1-EN-lr 0,264, khoảng tin cậy +0,237 … +0,290) và là mô hình mặc định của ứng dụng, chọn theo val.')
p = par_with('Từ vựng mở: chỉ ra điểm nghẽn')
replace(p, 'và lên 0,556 với lr đúng, khoảng 94% mô hình có đủ hộp (nhóm giám sát yếu).',
        'và lên 0,556 với lr đúng, khoảng 90% mô hình có đủ hộp (0,618, nhóm giám sát yếu); ở lr đúng, bước lọc pseudo-box '
        'bằng SigLIP có ích rõ (bản không lọc 0,495).')
replace(p, 'cộng dồn với pseudo-box (0,564).', 'cộng dồn với pseudo-box (0,564); ở lr đúng: 0,071 → 0,348 và 0,556 → '
        '0,608, chưa phân biệt được với trần.')
t = find_table('Mã', 'Bằng chứng chính')
cell_rep(t, 'RQ1', 1, 'Có với detector yếu (+0,07 mAP với B3b-EN); với detector lr đúng không còn phân biệt được (+0,055 '
         'với B3b-EN-lr, −0,048 với B1-EN-lr). Giới hạn là recall của VLM (món bún, món kèm).')
cell_rep(t, 'RQ1', 2, '0,372 → 0,444 (B3b-EN); 0,419 → 0,474 (B3b-EN-lr); 0,540 → 0,492 (B1-EN-lr); oracle 0,633–0,694 (199 ảnh)')
cell_rep(t, 'RQ3', 2, 'B3: 0,220; B3b-EN − B1-EN: mAP +0,003 (khoảng tin cậy chứa 0), L2 R@1 0,612 → 0,830; B3b-EN-lr − '
         'B1-EN-lr: L2 R@1 +0,264 [+0,237; +0,290]')
cell_rep(t, 'RQ6', 1, 'Món không có dữ liệu: detector rất kém, hệ thống (VLM, SigLIP) bù phần lớn. Món chỉ có nhãn ảnh: '
         'pseudo-box đạt khoảng 79% trần (lr cũ) và 90% trần (lr đúng); thêm SigLIP lúc suy luận khoảng 98%, chưa phân biệt '
         'được với trần.')
cell_rep(t, 'RQ6', 2, 'AP_novel 0,090 / 0,089 / 0,071 (OV-S1, OV-W, OV-S1-lr); 0,414 / 0,348 (+SigLIP); 0,377 / 0,374 '
         '(pseudo-box, 2 seed); 0,556 (lr đúng; 0,495 không lọc), 0,608 (+SigLIP), trần 0,618')

# ═════════════ 7.2 ═════════════
rep('SigLIP làm tăng chi phí suy luận', 'độ trễ chưa được đo chính xác.',
    'độ trễ đo trên L4 khoảng 1,3 giây/ảnh; mức VRAM 1 GB là ước lượng, chưa đo chính xác.')
rewrite('Ứng dụng và đánh giá end-to-end chưa dùng mô hình tốt nhất',
        'Ứng dụng chưa được kiểm thử đầu–cuối với Gemini thật sau khi đổi mô hình mặc định sang B3b-EN-lr (mục 6.5); mục '
        '5.7 đã chạy lại với hai detector learning rate đúng nhưng vẫn chỉ trên 199 ảnh và kết quả Gemini cũ.')
append_text(par_with('Mỗi cấu hình chỉ chạy một seed'),
            ' Chênh lệch giữa bản lọc và bản không lọc ở lr đúng (0,061) lớn hơn nhiều mức dao động giữa hai seed ở lr cũ '
            '(0,003) nhưng chưa được lặp lại bằng seed thứ hai.')
rep('Learning rate hiệu dụng thấp hơn dự định 8 lần ở mọi run',
    'B1-EN-lr dừng ở vòng 10.000/16.000 nên 0,520 và trần OV 0,593 là cận dưới; ', '')
rewrite('Khoảng tin cậy: mọi so sánh detection',
        'Khoảng tin cậy: mọi so sánh detection (tập đóng, từ vựng mở, SigLIP) và grounding câu đều có khoảng tin cậy '
        'ghép cặp 1.000 mẫu theo ảnh; riêng các biến thể prompt VLM dùng 500 mẫu trên 199 ảnh. Các kết luận đều có khoảng '
        'tin cậy cách xa 0 hoặc chứa 0 rõ, trừ thay đổi do prompt VLM với detector lr đúng (chạm 0) và chênh lệch giữa '
        'OV-S1P-gốc-EN + SigLIP với OV-S1P-EN + SigLIP (−0,024, cận trên +0,005).')

# ═════════════ 7.3 ═════════════
t = find_table('Ưu tiên', 'Pseudo-box vòng 2')
row_set(t, '1', ['1', 'Đo VRAM khi thêm SigLIP; kiểm thử ứng dụng đầu–cuối với Gemini thật và B3b-EN-lr (20–30 ảnh)',
                 'SigLIP có đáng bật mặc định? Pipeline đầy đủ có ổn định?', '1 GPU, vài giờ'])
row_set(t, '2', ['2', 'Chạy lại mục 5.7 trên đủ 414 ảnh (gọi lại Gemini cho ảnh lỗi), với B1-EN-lr và B3b-EN-lr',
                 'Tác dụng của bước 1 với detector lr đúng khi có mẫu đầy đủ, không lệch?', 'API Gemini + suy luận'])
row_set(t, '3', ['3', 'B3b từ B1-EN-lr kèm đối chứng chỉ huấn luyện thêm OD cùng số vòng, rồi B5b',
                 'Caption và LLM có tác dụng gì khi chuỗi được huấn luyện đúng từ đầu?', '~2–3 đêm GPU'])
cell_rep(t, '5', 1, 'Pseudo-box vòng 2 và seed thứ hai cho cặp lọc / không lọc ở lr đúng; soát nhãn mức ảnh cơm tấm (lớp '
         'tạo ra gần hết chênh lệch); mở rộng sang ảnh crawl và món ngoài 54 lớp kèm tập test có hộp')

# ═════════════ Phụ lục ═════════════
t = find_table('Kết quả', 'run_ov_lr.sh, eval_b1_lr.sh')
add_row(t, 'SigLIP chấm lại tên + khoảng tin cậy', [
    'Đợt Colab 10–11/12: B1-EN-lr 16k, OV-S1P-gốc-EN-lr, SigLIP lr đúng, grounding CI, chọn theo val, 5.7 chạy lại',
    'colab/setup_colab.sh; colab/run_gvhd_colab.sh b1 | data2 | goc | siglip | grounding | val | vlm57 | ci | ci_old',
    'results_gvhd/EVAL_*.md (Drive)'])
append_text(par_with('Quá trình từ 15/09 đến 16/11/2026'),
            ' Đợt 10–11/12/2026 chạy trên Google Colab Pro+ (L4): huấn luyện tiếp B1-EN-lr tới 16.000 vòng, '
            'OV-S1P-gốc-EN-lr, SigLIP ở learning rate đúng, khoảng tin cậy cho grounding câu, chọn mô hình theo val và chạy '
            'lại mục 5.7 (sessions/KET_QUA_COLAB_1012.md, GHI_CHU_BAO_CAO_1112.md).')
t = find_table('Mô hình', 'Lr danh nghĩa → hiệu dụng')
row_set(t, 'B1-EN-lr', ['B1-EN-lr', 'B0', '16.000 (0–10.000 trên 3090, 10.000–16.000 trên L4)', '2 × 2', '5·10⁻⁵ → 5·10⁻⁵',
                        'vòng 14.000', '3090 + L4'])
add_row(t, 'OV-S1P-EN-lr', ['OV-S1P-gốc-EN-lr', 'B0', '16.000', '2 × 2', '5·10⁻⁵ → 5·10⁻⁵', 'vòng 16.000', 'L4 (Colab)'])
t = find_table('Việc', 'Vast.ai')
add_row(t, 'B5b, OV-S1-EN, OV-W-EN', ['B1-EN-lr 10.000 → 16.000, OV-S1P-gốc-EN-lr, SigLIP, grounding, khoảng tin cậy',
                                      '1 × NVIDIA L4 24 GB (Google Colab Pro+)',
                                      '~12 giờ GPU; mmcv 2.2.0 build một lần, lưu wheel trên Drive'])

# ═════════════ sót: 2.6, 4.1, 5.5 ═════════════
rep('So ghép cặp bootstrap: lấy mẫu có hoàn lại 414 ảnh test', ' (các run trên máy thuê dùng 300 lần)', '')
rep('Learning rate hiệu dụng nhỏ hơn giá trị ghi trong config.', 'tăng từ 0,384 lên 0,520 mAP', 'tăng từ 0,384 lên 0,543 mAP')
rep('So ghép cặp với B3b-EN (bootstrap theo ảnh', 'B1-EN, B5-EN, B5ft-EN: 1.000 mẫu; B5b: 300 mẫu', '1.000 mẫu')
t = find_table('Mô hình', '95% CI của Δ')
cell_rep(t, 'B1-EN', 4, '0,29')
cell_rep(t, 'B5ft-EN, vòng 5.000', 4, '0,89')

d.save(DST)
print('\n'.join(LOG))
print(len(LOG), 'thay đổi')
