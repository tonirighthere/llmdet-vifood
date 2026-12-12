"""Cập nhật số liệu app_vifood54.py theo báo cáo v2.6 (chạy từ gốc repo: python patch_app_v26.py)."""
from __future__ import annotations

from pathlib import Path

P = Path('llmdet_vietnamese_food/app_vifood54.py')
s = P.read_text(encoding='utf-8')

EDITS: list[tuple[str, str]] = [
    # ── OV_INTRO ──
    ("| **OV-S1P-EN-lr** — giám sát yếu (pseudo-box từ nhãn \"ảnh có món X\", không vẽ box) | **0,556** | 0,520 |\n"
     "| *Trần: B1-EN-lr\\\\*, có box người vẽ cho cả 54 món* | *0,593* | *0,507* |",
     "| **OV-S1P-EN-lr** — giám sát yếu (pseudo-box từ nhãn \"ảnh có món X\", lọc bằng SigLIP) | **0,556** | 0,520 |\n"
     "| OV-S1P-gốc-EN-lr — giám sát yếu, pseudo-box không lọc | 0,495 | 0,528 |\n"
     "| *Trần: B1-EN-lr\\\\*, có box người vẽ cho cả 54 món* | *0,618* | *0,530* |"),
    ("Trong nhóm giám sát yếu, OV-S1P-EN-lr đạt khoảng 94% trần; chênh với trần +0,033 (CI 95% −0,005…+0,069), chưa phân biệt được.\n"
     "Tác dụng của SigLIP đo trên bản learning rate cũ: OV-S1-EN 0,090 → 0,414; OV-S1P-EN 0,377 → **0,564**\n"
     "(chưa đo trên bản learning rate đúng).",
     "Trong nhóm giám sát yếu, OV-S1P-EN-lr đạt khoảng 90% trần (chênh −0,062, CI 95% −0,097…−0,023). Bỏ bước lọc\n"
     "pseudo-box bằng SigLIP thì còn 0,495. SigLIP chấm lại tên (cột phải): OV-S1-EN-lr 0,071 → 0,348;\n"
     "OV-S1P-gốc-EN-lr 0,495 → 0,583; OV-S1P-EN-lr 0,556 → **0,608** (≈ 98% trần, chưa phân biệt được với trần).\n"
     "SigLIP thêm khoảng 1,3 giây/ảnh (GPU L4)."),
    # ── RESULTS_MD ──
    ("| **B1-EN-lr** | chỉ OD (tên lớp + negative) | **0.520** | **0.638** | 0.639 |",
     "| **B1-EN-lr** | chỉ OD (tên lớp + negative), đủ 16k vòng, best vòng 14k | **0.543** | **0.663** | 0.633 |"),
    ("- **Learning rate đúng** là thay đổi lớn nhất: B1 từ 0.384 lên 0.520 (CI 95% của hiệu +0.113…+0.162).",
     "- **Learning rate đúng** là thay đổi lớn nhất: B1 từ 0.384 lên 0.543 (CI 95% của hiệu +0.135…+0.186)."),
    ("Train đúng learning rate mà không có caption (B1-EN-lr) vẫn chỉ đạt 0.639.",
     "Train đúng learning rate mà không có caption (B1-EN-lr) vẫn chỉ đạt 0.633; B3b-EN-lr hơn +0.264 (CI +0.237…+0.290).\n"
     "  Vì app khoanh món theo caption của Gemini, **B3b-EN-lr là mặc định** (chọn theo R@1 L2 trên val: 0.896 so với 0.649)."),
    ("- **Từ hương vị** (\"thơm ngon\", \"đậm đà\"...) chèn vào câu không đổi kết quả (±0.01): model chỉ dựa vào cái nhìn thấy.",
     "- **Từ hương vị** (\"thơm ngon\", \"đậm đà\"...) chèn vào câu không đổi kết quả với model đã học caption (B3b-EN-lr −0.005,\n"
     "  CI chứa 0); model chỉ học tên tăng nhẹ (+0.03)."),
    ("  | *B1-EN-lr\\\\* (có box người vẽ cả 54 món, trần)* | *0.593* | *0.507* |",
     "  | OV-S1P-gốc-EN-lr (pseudo-box không lọc) | 0.495 | 0.528 |\n"
     "  | OV-S1P-EN-lr + SigLIP gọi lại tên | 0.608 | 0.552 |\n"
     "  | *B1-EN-lr\\\\* (có box người vẽ cả 54 món, trần)* | *0.618* | *0.530* |"),
    ("  Pseudo-box: +0.496 AP món mới so với OV-S1-EN-lr (CI 95% +0.43…+0.57), AP món cũ không đổi, đạt khoảng 94% trần.",
     "  Pseudo-box: +0.484 AP món mới so với OV-S1-EN-lr (CI 95% +0.42…+0.57), AP món cũ không đổi, đạt khoảng 90% trần\n"
     "  (chênh −0.062, CI −0.097…−0.023); thêm SigLIP: 0.608, chưa phân biệt được với trần."),
]
for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'!! không tìm thấy đúng 1 lần ({n}): {old[:70]!r}')
    s = s.replace(old, new)
P.write_text(s, encoding='utf-8')
print(f'OK: {len(EDITS)} chỗ đã cập nhật trong {P}')
