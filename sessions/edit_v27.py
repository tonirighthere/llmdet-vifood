"""v2.6 -> v2.7: số đo VRAM/độ trễ SigLIP và kiểm tra demo (bench_demo, L4, 12/12)."""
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


# 5.6.3: chi phí SigLIP đo thật
p = par_with('Hàng “+ SigLIP” là hệ detector + bộ phân loại ảnh–chữ')
replace(p, p.text, 'Hàng “+ SigLIP” là hệ detector + bộ phân loại ảnh–chữ. Đo theo đúng luồng của ứng dụng (bench_demo.py, '
        'NVIDIA L4, 30 ảnh test): trọng số SigLIP so400m fp16 chiếm 1.692 MiB; detector OV + SigLIP có VRAM đỉnh 3.870 MiB '
        '(torch) so với 1.817 MiB khi chỉ có detector; độ trễ trung vị 1.335 ms/ảnh so với 224 ms/ảnh, tức SigLIP thêm '
        'khoảng 1,1 giây/ảnh cho 40 vùng.')
# 6: hiệu năng
t = find_table('Thành phần', 'Gemini mô tả ảnh')
row_set(t, 'SigLIP so400m chấm lại tên, 40 vùng/ảnh (L4)',
        ['SigLIP so400m chấm lại tên, 40 vùng/ảnh (L4)', '+1,1 s/ảnh (detector + SigLIP 1,34 s; detector 0,22 s); '
         'trọng số 1,7 GB, VRAM đỉnh ~3,9 GB'])
t = find_table('Thành phần', 'Gemini mô tả ảnh')
p = new_par_after(t, par_with('Vì LLM bị bỏ khi suy luận'), [
    ('Kiểm tra tự động trên L4 (12/12, bench_demo.py). ', True),
    ('Ứng dụng nhận đủ checkpoint của các mô hình -EN và OV ở learning rate đúng; mô hình mặc định là B3b-EN-lr. '
     'Detector tập đóng mất 222 ms/ảnh (trung vị, prompt 54 lớp), VRAM đỉnh 1.146 MiB. Khoanh theo caption đã lưu trên 6 '
     'ảnh ví dụ: đúng bộ món 6/6, 161–185 ms/ảnh (các ảnh này được chọn sẵn). Khi không có khóa Gemini, bước mô tả trả '
     'lỗi sau 0,37 giây và ứng dụng dùng prompt 54 lớp.', False)])
# 7.2
rep('SigLIP làm tăng chi phí suy luận', 'thêm khoảng 1 GB VRAM); độ trễ đo trên L4 khoảng 1,3 giây/ảnh; mức VRAM 1 GB là '
    'ước lượng, chưa đo chính xác.',
    'trọng số 1,7 GB VRAM, VRAM đỉnh cả hệ khoảng 3,9 GB); độ trễ thêm khoảng 1,1 giây/ảnh trên L4.')

d.save(DST)
print('\n'.join(LOG)); print(len(LOG), 'thay đổi')
